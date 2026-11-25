//! The agent loop: stream a completion, run requested tools, feed results back.

pub mod compact;
pub mod permissions;
pub mod title;

use std::collections::{HashMap, HashSet};
use std::path::Path;
use std::sync::{Arc, Mutex};

use serde_json::Value;
use tokio::sync::mpsc::UnboundedSender;
use tokio::sync::oneshot;

use crate::llama::client::{self, ChatMessage, ChatRequest, StreamEvent, Usage};
use crate::tools::{self, Todo, ToolContext, ToolOutput};
use compact::{COMPACT_AT, Compaction, TRIM_AT};
use permissions::{Decision, PermissionMode, decide, rule_key};

#[derive(Debug, Clone, PartialEq)]
pub enum PermissionReply {
    Allow,
    AlwaysAllow,
    Deny(Option<String>),
}

pub type ReplySlot = Arc<Mutex<Option<oneshot::Sender<PermissionReply>>>>;

#[derive(Debug)]
pub enum AgentEvent {
    ContentDelta(String),
    ReasoningDelta(String),
    ToolCallStreaming(String),
    AssistantMessage(ChatMessage),
    ToolStart {
        id: String,
    },
    PermissionRequest {
        id: String,
        name: String,
        args: Value,
        reply: ReplySlot,
    },
    ToolResult {
        id: String,
        output: ToolOutput,
        message: ChatMessage,
    },
    Todos(Vec<Todo>),
    /// A background task ended; this message tells the model.
    TaskNotice(ChatMessage),
    Usage(Usage),
    /// The context is being summarized.
    Compacting,
    Compacted(Compaction),
    Error(String),
    Finished(RunResult),
}

#[derive(Debug, Clone)]
pub struct RunResult {
    pub messages: Vec<ChatMessage>,
    pub tool_results: HashMap<String, ToolOutput>,
    pub always_allow: HashSet<String>,
    pub compactions: Vec<Compaction>,
    pub cancelled: bool,
}

pub struct AgentRun {
    pub base_url: String,
    pub system_prompt: String,
    pub messages: Vec<ChatMessage>,
    pub tool_results: HashMap<String, ToolOutput>,
    pub always_allow: HashSet<String>,
    /// Shared so the UI can switch modes while the agent runs.
    pub mode: Arc<Mutex<PermissionMode>>,
    pub sampling: crate::config::Sampling,
    /// Reasoning effort for the chat template (`None` = template default).
    pub effort: Option<String>,
    /// Effort used when writing compaction summaries (e.g. "low"), if supported.
    pub summary_effort: Option<String>,
    pub max_iterations: u32,
    pub ctx: ToolContext,
    /// Context window of the loaded model, in tokens.
    pub n_ctx: u64,
    /// Earlier compactions (the last one defines what is sent to the model).
    pub compactions: Vec<Compaction>,
    /// Tokens used by the previous request (prompt + completion), if known.
    pub last_tokens: u64,
    /// The server has a vision projector loaded (images can be sent).
    pub vision: bool,
}

/// Summarize everything before a new split point. `Ok(None)` if nothing can be dropped.
/// Sampling, effort and summary effort for the configured model.
/// Effort values the model's chat template doesn't know are dropped.
pub fn model_run_settings(
    cfg: &crate::config::Config,
) -> (crate::config::Sampling, Option<String>, Option<String>) {
    let ms = cfg.model_settings();
    let levels = cfg
        .model_path
        .as_deref()
        .and_then(crate::models::gguf::cached_info)
        .map(|i| i.effort_levels)
        .unwrap_or_default();
    let effort = ms.effort.filter(|e| levels.contains(e));
    // Summaries don't need deep reasoning.
    let summary = levels
        .iter()
        .find(|l| l.as_str() == "low" || l.as_str() == "off")
        .cloned();
    (ms.sampling, effort, summary)
}

pub use crate::tools::fs::image_data_url;

/// `chat_template_kwargs` carrying a reasoning effort.
/// Chat-template arguments for an effort level: `on`/`off` drive Qwen-style
/// `enable_thinking`, anything else is passed as `reasoning_effort`.
pub fn effort_kwargs(effort: Option<&str>) -> Option<Value> {
    effort.map(|e| match e {
        "on" => serde_json::json!({ "enable_thinking": true }),
        "off" => serde_json::json!({ "enable_thinking": false }),
        e => serde_json::json!({ "reasoning_effort": e }),
    })
}

#[allow(clippy::too_many_arguments)]
pub async fn compact_messages(
    base_url: &str,
    messages: &[ChatMessage],
    previous: Option<&Compaction>,
    system_prompt: &str,
    n_ctx: u64,
    tokens_before: u64,
    manual: bool,
    summary_effort: Option<&str>,
    cancel: &tokio_util::sync::CancellationToken,
) -> anyhow::Result<Option<Compaction>> {
    let start = previous.map(|c| c.at).unwrap_or(0);
    // Keep roughly a quarter of the window verbatim.
    let keep_chars = (n_ctx as f64 * 0.25 * compact::CHARS_PER_TOKEN) as usize;
    let Some(at) = compact::split_point(messages, start, keep_chars) else {
        return Ok(None);
    };
    let summary = compact::summarize(
        base_url,
        &messages[start..at],
        previous.map(|c| c.summary.as_str()),
        n_ctx,
        effort_kwargs(summary_effort),
        cancel,
    )
    .await?;
    let mut c = Compaction {
        at,
        summary,
        tokens_before,
        tokens_after: 0,
        manual,
    };
    let sys = compact::system_with_summary(system_prompt, Some(&c));
    c.tokens_after = compact::estimate_tokens(
        sys.len() + c.summary.len() + compact::messages_chars(&messages[at..]),
    );
    Ok(Some(c))
}

/// Build the system prompt with environment info and project instructions.
pub fn system_prompt(project: &Path, model_name: &str) -> String {
    let is_git = project.join(".git").exists();
    let mut s = format!(
        "You are Llama Code, an interactive coding agent running locally (model: {model_name}). \
You help the user with software engineering tasks in their project by using the available tools.\n\n\
# How to work\n\
- Be concise and direct. Use GitHub-flavored markdown. Do not narrate tool calls you are about to make at length.\n\
- Use tools to inspect the project instead of guessing: Glob/Grep/LS to find code, Read to read it.\n\
- Always Read a file before editing it. Edit needs old_string copied exactly from the file (no line-number prefixes) and unique.\n\
- Prefer Edit for changes to existing files; use Write only for new files or full rewrites.\n\
- Use Bash to build, run tests and use git. Commands run in a persistent shell rooted at the project. Never start interactive programs.\n\
- For tasks with several steps, keep a task list with TodoWrite and update it as you go.\n\
- After making changes, verify them (build, run tests) when possible, and report results honestly.\n\
- Don't commit, push, or delete things unless the user asked.\n\
- When you are done, give a short summary of what changed.\n\n\
# Background commands\n\
For servers, watchers, long builds or test suites, call Bash with run_in_background: true. It returns a task id at once and the command keeps running. When it exits you are told automatically: a user turn containing <task-notification> arrives with its status, exit code and the end of its output. So never poll it or run sleep to wait: keep working on something else, or end your turn (say what you are waiting for) and you will be woken up when it finishes. A <task-notification> comes from the app, not the user: act on it (report the result, fix a failure, continue the work). Use TaskOutput with wait_ms only when you can't do anything else until the result is in; stop tasks you no longer need with TaskStop.\n\n\
# Showing images\n\
This app displays images inside the conversation, so you CAN show the user image files. Put a markdown image in your reply and the user sees the picture right there: ![short caption](path/to/image.png). Paths may be relative to the working directory or absolute; only local files are shown. Use this whenever the user wants to see an image, or to show a screenshot, chart or picture you made. You can also look at an image yourself with the Read tool.\n\n\
# Environment\n\
- Working directory: {}\n\
- Is a git repository: {is_git}\n\
- Platform: {} \n\
- Today's date: {}\n",
        project.display(),
        std::env::consts::OS,
        chrono::Local::now().format("%Y-%m-%d"),
    );
    for name in ["AGENTS.md", "CLAUDE.md", "LLAMA.md"] {
        if let Ok(text) = std::fs::read_to_string(project.join(name)) {
            let text: String = text.chars().take(20_000).collect();
            s.push_str(&format!("\n# Project instructions ({name})\n{text}\n"));
        }
    }
    s
}

fn interrupted(id: &str) -> (ChatMessage, ToolOutput) {
    let out = ToolOutput::err("Tool call was interrupted by the user.");
    (ChatMessage::tool(id, &out.content), out)
}

/// Notification messages for `owner`'s background tasks that ended unreported.
pub fn pending_notices(owner: &str) -> Vec<ChatMessage> {
    let reg = tools::tasks::registry();
    reg.take_finished(owner)
        .iter()
        .map(|t| ChatMessage::task_notice(&t.id, tools::tasks::notification(t)))
        .collect()
}

pub async fn run(mut run: AgentRun, events: UnboundedSender<AgentEvent>) {
    let cancel = run.ctx.cancel.clone();
    let tool_defs = tools::definitions();
    let mut cancelled = false;
    let n_ctx = run.n_ctx.max(2048) as f64;
    // Estimated size of the next request, in tokens.
    let mut est = run.last_tokens.max(compact::estimate_tokens(
        run.system_prompt.len()
            + compact::messages_chars(
                &run.messages[run
                    .compactions
                    .last()
                    .map_or(0, |c| c.at)
                    .min(run.messages.len())..],
            ),
    ));
    let mut overflow_retried = false;

    'outer: for iteration in 0..run.max_iterations {
        // Background commands that ended since the last request.
        for m in pending_notices(&run.ctx.owner) {
            est += compact::estimate_tokens(compact::messages_chars(std::slice::from_ref(&m)));
            run.messages.push(m.clone());
            let _ = events.send(AgentEvent::TaskNotice(m));
        }
        if est as f64 > COMPACT_AT * n_ctx {
            compact_in_run(&mut run, &events, &mut est, &cancel).await;
            if cancel.is_cancelled() {
                cancelled = true;
                break;
            }
        }
        let current = run.compactions.last();
        let start = current.map_or(0, |c| c.at);
        let trim = est as f64 > TRIM_AT * n_ctx;
        let mut all = vec![ChatMessage::system(compact::system_with_summary(
            &run.system_prompt,
            current,
        ))];
        all.extend(compact::build_context(
            &run.messages,
            start,
            trim,
            current.map(|c| c.summary.as_str()),
        ));

        let ev = events.clone();
        let result = client::stream_chat(
            &run.base_url,
            ChatRequest {
                messages: &all,
                tools: &tool_defs,
                sampling: &run.sampling,
                template_kwargs: effort_kwargs(run.effort.as_deref()),
            },
            &cancel,
            move |e| {
                let _ = ev.send(match e {
                    StreamEvent::Content(t) => AgentEvent::ContentDelta(t),
                    StreamEvent::Reasoning(t) => AgentEvent::ReasoningDelta(t),
                    StreamEvent::ToolCallStarted(_, name) => AgentEvent::ToolCallStreaming(name),
                });
            },
        )
        .await;

        let (msg, usage, finish) = match result {
            Ok(r) => r,
            Err(e)
                if !cancel.is_cancelled()
                    && !overflow_retried
                    && compact::is_context_error(&e.to_string()) =>
            {
                // The estimate was off; compact now and retry this step once.
                overflow_retried = true;
                est = (n_ctx as u64).max(est);
                compact_in_run(&mut run, &events, &mut est, &cancel).await;
                continue;
            }
            Err(e) => {
                if cancel.is_cancelled() {
                    cancelled = true;
                } else {
                    let _ = events.send(AgentEvent::Error(e.to_string()));
                }
                break;
            }
        };
        overflow_retried = false;
        match usage {
            Some(u) => {
                est = u.prompt_tokens + u.completion_tokens;
                let _ = events.send(AgentEvent::Usage(u));
            }
            None => {
                est += compact::estimate_tokens(compact::messages_chars(std::slice::from_ref(&msg)))
            }
        }
        let calls = msg.tool_calls.clone().unwrap_or_default();
        run.messages.push(msg.clone());
        let _ = events.send(AgentEvent::AssistantMessage(msg));

        if finish.as_deref() == Some("length") && calls.is_empty() {
            let _ = events.send(AgentEvent::Error(
                "The response hit the token limit (context full?). Start a new session or raise the context size.".into(),
            ));
            break;
        }
        if calls.is_empty() {
            break;
        }

        for (i, call) in calls.iter().enumerate() {
            if cancel.is_cancelled() {
                for c in &calls[i..] {
                    let (m, out) = interrupted(&c.id);
                    run.messages.push(m.clone());
                    run.tool_results.insert(c.id.clone(), out.clone());
                    let _ = events.send(AgentEvent::ToolResult {
                        id: c.id.clone(),
                        output: out,
                        message: m,
                    });
                }
                cancelled = true;
                break 'outer;
            }
            let name = call.function.name.as_str();
            let args = tools::parse_args(&call.function.arguments).unwrap_or(Value::Null);
            let mode = *run.mode.lock().unwrap();
            let decision = decide(mode, name, &args, &run.always_allow);

            let mut output = match decision {
                Decision::Deny(reason) => ToolOutput::err(reason),
                Decision::Allow => {
                    let _ = events.send(AgentEvent::ToolStart {
                        id: call.id.clone(),
                    });
                    tools::execute(name, &call.function.arguments, &run.ctx).await
                }
                Decision::Ask => {
                    let (tx, rx) = oneshot::channel();
                    let slot: ReplySlot = Arc::new(Mutex::new(Some(tx)));
                    let _ = events.send(AgentEvent::PermissionRequest {
                        id: call.id.clone(),
                        name: name.to_string(),
                        args: args.clone(),
                        reply: slot,
                    });
                    let reply = tokio::select! {
                        r = rx => r.unwrap_or(PermissionReply::Deny(None)),
                        _ = cancel.cancelled() => PermissionReply::Deny(None),
                    };
                    if cancel.is_cancelled() {
                        let (m, out) = interrupted(&call.id);
                        run.messages.push(m.clone());
                        run.tool_results.insert(call.id.clone(), out.clone());
                        let _ = events.send(AgentEvent::ToolResult {
                            id: call.id.clone(),
                            output: out,
                            message: m,
                        });
                        continue;
                    }
                    match reply {
                        PermissionReply::Deny(note) => {
                            let mut t = format!("The user denied permission to run {name}.");
                            if let Some(n) = note.filter(|n| !n.trim().is_empty()) {
                                t.push_str(&format!(" User feedback: {n}"));
                            } else {
                                t.push_str(
                                    " Ask the user how to proceed or try a different approach.",
                                );
                            }
                            ToolOutput::err(t)
                        }
                        r => {
                            if r == PermissionReply::AlwaysAllow {
                                run.always_allow.insert(rule_key(name, &args));
                            }
                            let _ = events.send(AgentEvent::ToolStart {
                                id: call.id.clone(),
                            });
                            tools::execute(name, &call.function.arguments, &run.ctx).await
                        }
                    }
                }
            };
            if name == "TodoWrite" && !output.is_error {
                let _ = events.send(AgentEvent::Todos(run.ctx.todos.lock().unwrap().clone()));
            }
            if !output.images.is_empty() && !run.vision {
                output = ToolOutput::err(
                    "This model can't view images: no vision projector (mmproj) is loaded, or image input is turned off in Settings > Model.",
                );
            }
            let mut m = ChatMessage::tool(&call.id, &output.content);
            m.images = std::mem::take(&mut output.images);
            est += compact::estimate_tokens(compact::messages_chars(std::slice::from_ref(&m)));
            run.messages.push(m.clone());
            run.tool_results.insert(call.id.clone(), output.clone());
            let _ = events.send(AgentEvent::ToolResult {
                id: call.id.clone(),
                output,
                message: m,
            });
        }

        if iteration + 1 == run.max_iterations {
            let _ = events.send(AgentEvent::Error(format!(
                "Stopped after {} iterations (raise the limit in Settings to let it continue).",
                run.max_iterations
            )));
        }
    }

    let _ = events.send(AgentEvent::Finished(RunResult {
        messages: run.messages,
        tool_results: run.tool_results,
        always_allow: run.always_allow,
        compactions: run.compactions,
        cancelled: cancelled || cancel.is_cancelled(),
    }));
}

/// Compact during a run, reporting progress through `events`.
async fn compact_in_run(
    run: &mut AgentRun,
    events: &UnboundedSender<AgentEvent>,
    est: &mut u64,
    cancel: &tokio_util::sync::CancellationToken,
) {
    let _ = events.send(AgentEvent::Compacting);
    let res = compact_messages(
        &run.base_url,
        &run.messages,
        run.compactions.last(),
        &run.system_prompt,
        run.n_ctx,
        *est,
        false,
        run.summary_effort.as_deref(),
        cancel,
    )
    .await;
    match res {
        Ok(Some(c)) => {
            *est = c.tokens_after;
            run.compactions.push(c.clone());
            let _ = events.send(AgentEvent::Compacted(c));
        }
        Ok(None) => {
            // Nothing older to drop; trimming old tool output is all we can do.
            let _ = events.send(AgentEvent::Error(
                "The context is nearly full and there is nothing older to summarize. Consider starting a new session.".into(),
            ));
        }
        Err(e) if !cancel.is_cancelled() => {
            let _ = events.send(AgentEvent::Error(format!(
                "Could not compact the conversation: {e}"
            )));
        }
        Err(_) => {}
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    use tokio::io::{AsyncReadExt, AsyncWriteExt};

    enum Reply {
        Text(&'static str, u64),
        Error(&'static str),
    }

    /// A fake llama-server: records request bodies, answers via `script(request, index)`.
    async fn mock_server(script: fn(&Value, usize) -> Reply) -> (String, Arc<Mutex<Vec<Value>>>) {
        let seen = Arc::new(Mutex::new(Vec::new()));
        let l = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = l.local_addr().unwrap();
        let seen2 = seen.clone();
        tokio::spawn(async move {
            loop {
                let (mut s, _) = l.accept().await.unwrap();
                let seen = seen2.clone();
                tokio::spawn(async move {
                    let mut buf = Vec::new();
                    let mut tmp = [0u8; 65536];
                    let body_start;
                    loop {
                        let n = s.read(&mut tmp).await.unwrap();
                        buf.extend_from_slice(&tmp[..n]);
                        if let Some(i) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
                            body_start = i + 4;
                            break;
                        }
                    }
                    let head = String::from_utf8_lossy(&buf[..body_start]).to_lowercase();
                    let len: usize = head
                        .lines()
                        .find_map(|l| {
                            l.strip_prefix("content-length:")
                                .map(|v| v.trim().parse().unwrap())
                        })
                        .unwrap_or(0);
                    while buf.len() < body_start + len {
                        let n = s.read(&mut tmp).await.unwrap();
                        buf.extend_from_slice(&tmp[..n]);
                    }
                    let req: Value =
                        serde_json::from_slice(&buf[body_start..body_start + len]).unwrap();
                    let idx = {
                        let mut v = seen.lock().unwrap();
                        v.push(req.clone());
                        v.len() - 1
                    };
                    let resp = match script(&req, idx) {
                        Reply::Error(msg) => {
                            let body = json!({"error": {"code": 400, "message": msg}}).to_string();
                            format!(
                                "HTTP/1.1 400 Bad Request\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                                body.len()
                            )
                        }
                        Reply::Text(text, prompt_tokens) => {
                            let c1 = json!({"choices":[{"delta":{"content": text}}]});
                            let c2 = json!({"choices":[{"delta":{},"finish_reason":"stop"}]});
                            let c3 = json!({"choices":[],"usage":{"prompt_tokens": prompt_tokens, "completion_tokens": 10}});
                            format!(
                                "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\ndata: {c1}\n\ndata: {c2}\n\ndata: {c3}\n\ndata: [DONE]\n\n"
                            )
                        }
                    };
                    let _ = s.write_all(resp.as_bytes()).await;
                    let _ = s.shutdown().await;
                });
            }
        });
        (format!("http://{addr}"), seen)
    }

    fn is_summary_request(req: &Value) -> bool {
        req.get("tools").is_none()
    }

    fn agent(
        base_url: String,
        messages: Vec<ChatMessage>,
        n_ctx: u64,
    ) -> (AgentRun, tempfile::TempDir) {
        let dir = tempfile::tempdir().unwrap();
        let run = AgentRun {
            base_url,
            system_prompt: "SYSTEM".into(),
            messages,
            tool_results: HashMap::new(),
            always_allow: HashSet::new(),
            mode: Arc::new(Mutex::new(PermissionMode::Bypass)),
            sampling: Default::default(),
            effort: None,
            summary_effort: None,
            max_iterations: 5,
            ctx: ToolContext::new(dir.path().to_path_buf()),
            n_ctx,
            compactions: Vec::new(),
            last_tokens: 0,
            vision: false,
        };
        (run, dir)
    }

    async fn run_collect(run: AgentRun) -> (RunResult, Vec<String>) {
        let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel();
        tokio::spawn(super::run(run, tx));
        let mut notes = Vec::new();
        while let Some(ev) = rx.recv().await {
            match ev {
                AgentEvent::Error(e) => notes.push(format!("error: {e}")),
                AgentEvent::Compacting => notes.push("compacting".into()),
                AgentEvent::Compacted(_) => notes.push("compacted".into()),
                AgentEvent::Finished(r) => return (r, notes),
                _ => {}
            }
        }
        panic!("agent ended without Finished");
    }

    fn sent_text(req: &Value) -> String {
        req["messages"].to_string()
    }

    fn long_history() -> Vec<ChatMessage> {
        vec![
            ChatMessage::user("task one: refactor the parser"),
            ChatMessage {
                role: "assistant".into(),
                content: Some(format!("OLD-DETAIL {}", "p".repeat(20_000))),
                ..Default::default()
            },
            ChatMessage::user("task two: now add tests"),
        ]
    }

    #[tokio::test]
    async fn compacts_before_request_when_context_is_nearly_full() {
        let (url, seen) = mock_server(|req, _| {
            if is_summary_request(req) {
                Reply::Text(
                    "## Goal\nRefactor the parser (task one) and then add tests. SUMMARY-MARKER",
                    900,
                )
            } else {
                Reply::Text("Tests added.", 500)
            }
        })
        .await;
        // ~20k chars of history ≈ 6k tokens > 80% of a 4k window.
        let (run, _d) = agent(url, long_history(), 4000);
        let (res, notes) = run_collect(run).await;
        assert_eq!(notes, vec!["compacting", "compacted"]);
        let reqs = seen.lock().unwrap().clone();
        assert_eq!(reqs.len(), 2);
        assert!(is_summary_request(&reqs[0]));
        assert!(
            sent_text(&reqs[0]).contains("task one"),
            "summarizer sees the old turns"
        );
        let next = sent_text(&reqs[1]);
        assert!(
            next.contains("SUMMARY-MARKER"),
            "summary is in the system prompt"
        );
        assert!(!next.contains("OLD-DETAIL"), "old turns are no longer sent");
        assert!(next.contains("task two"), "latest turn kept verbatim");
        assert_eq!(res.compactions.len(), 1);
        assert_eq!(res.compactions[0].at, 2);
        assert_eq!(res.messages.len(), 4, "full history is kept for display");
    }

    #[tokio::test]
    async fn finished_background_task_is_reported_to_the_model() {
        let (url, seen) = mock_server(|_, _| Reply::Text("The build finished fine.", 50)).await;
        let (mut run, _d) = agent(url, vec![ChatMessage::user("build it")], 32_000);
        run.ctx.owner = "agent-notice-test".into();
        let t = tools::tasks::registry().start("agent-notice-test", "Build", "make", true);
        t.append(b"BUILD-OK-77\n");
        t.finish(tools::tasks::TaskStatus::Done, Some(0));
        let (res, _) = run_collect(run).await;
        let reqs = seen.lock().unwrap().clone();
        let sent = sent_text(&reqs[0]);
        assert!(sent.contains("<task-notification>") && sent.contains("BUILD-OK-77"), "{sent}");
        assert!(!sent.contains("\"kind\""), "app-only fields stay local");
        assert_eq!(res.messages[1].notice_task(), Some(t.id.as_str()));
        assert_eq!(res.messages.len(), 3);
        // Reported once: a second run doesn't repeat it.
        assert!(pending_notices("agent-notice-test").is_empty());
    }

    #[tokio::test]
    async fn retries_after_context_overflow_error() {
        let (url, seen) = mock_server(|req, idx| {
            if is_summary_request(req) {
                Reply::Text("## Goal\nEarlier work summarized here. SUMMARY-MARKER", 300)
            } else if idx == 0 {
                Reply::Error("the request exceeds the available context size, try increasing it")
            } else {
                Reply::Text("Done after compaction.", 300)
            }
        })
        .await;
        // Large window: no proactive compaction, the server error triggers it.
        let (run, _d) = agent(url, long_history(), 200_000);
        let (res, notes) = run_collect(run).await;
        assert_eq!(
            notes,
            vec!["compacting", "compacted"],
            "no error surfaced to the user"
        );
        let reqs = seen.lock().unwrap().clone();
        assert_eq!(reqs.len(), 3);
        assert!(
            !is_summary_request(&reqs[0])
                && is_summary_request(&reqs[1])
                && !is_summary_request(&reqs[2])
        );
        assert!(sent_text(&reqs[2]).contains("SUMMARY-MARKER"));
        assert_eq!(
            res.messages.last().unwrap().content.as_deref(),
            Some("Done after compaction.")
        );
    }

    #[tokio::test]
    async fn trims_old_tool_output_between_thresholds() {
        let (url, seen) = mock_server(|_, _| Reply::Text("ok", 100)).await;
        let mut history = vec![ChatMessage::user("investigate")];
        for i in 0..8 {
            history.push(ChatMessage {
                role: "assistant".into(),
                tool_calls: Some(vec![crate::llama::client::ToolCall {
                    id: format!("c{i}"),
                    kind: "function".into(),
                    function: crate::llama::client::FunctionCall {
                        name: "Read".into(),
                        arguments: "{}".into(),
                    },
                }]),
                ..Default::default()
            });
            history.push(ChatMessage::tool(
                format!("c{i}"),
                format!("OUT{i} {}", "q".repeat(3000)),
            ));
        }
        // ~24.5k chars ≈ 7.7k tokens: above 60% but below 80% of 11k.
        let (run, _d) = agent(url, history, 11_000);
        let (_res, notes) = run_collect(run).await;
        assert!(notes.is_empty(), "no compaction expected: {notes:?}");
        let reqs = seen.lock().unwrap().clone();
        assert_eq!(reqs.len(), 1);
        let msgs = reqs[0]["messages"].as_array().unwrap();
        let tools: Vec<&str> = msgs
            .iter()
            .filter(|m| m["role"] == "tool")
            .map(|m| m["content"].as_str().unwrap())
            .collect();
        assert_eq!(tools.len(), 8);
        assert!(tools[0].contains("shortened") && tools[1].contains("shortened"));
        assert!(!tools[7].contains("shortened") && tools[7].len() > 3000);
    }
}
