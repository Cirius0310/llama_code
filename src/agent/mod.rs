//! The agent loop: stream a completion, run requested tools, feed results back.

pub mod compact;
pub mod history;
pub mod ledger;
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
use compact::{Compaction, View, clear_target, compact_at, tokens_at};
use permissions::{Decision, PermissionMode, decide, rule_keys};

#[derive(Debug, Clone, PartialEq)]
pub enum PermissionReply {
    Allow,
    AlwaysAllow,
    Deny(Option<String>),
}

pub type ReplySlot = Arc<Mutex<Option<oneshot::Sender<PermissionReply>>>>;
/// Where the app sends the user's answers to AskUserQuestion.
pub type AnswerSlot = Arc<Mutex<Option<oneshot::Sender<tools::ask::QuestionReply>>>>;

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
    /// The model asked the user questions (AskUserQuestion); the run waits for
    /// the answers.
    Question {
        id: String,
        questions: Vec<tools::ask::Question>,
        reply: AnswerSlot,
    },
    ToolResult {
        id: String,
        output: ToolOutput,
        message: ChatMessage,
    },
    Todos(Vec<Todo>),
    /// A background task ended; this message tells the model.
    TaskNotice(ChatMessage),
    /// A note from the app to the model (e.g. after a reply was cut off).
    Note(ChatMessage),
    Usage(Usage),
    /// The context is being summarized.
    Compacting,
    Compacted(Compaction),
    /// Old tool outputs before this message index were cleared from the context.
    Cleared(usize),
    /// What the next request is made of (estimated), for the context menu.
    Context(compact::ContextInfo),
    Error(String),
    Finished(RunResult),
}

#[derive(Debug, Clone)]
pub struct RunResult {
    pub messages: Vec<ChatMessage>,
    pub tool_results: HashMap<String, ToolOutput>,
    pub always_allow: HashSet<String>,
    pub compactions: Vec<Compaction>,
    pub clear_before: usize,
    pub token_ratio: Option<f64>,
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
    /// The template's default effort (sizes the thinking budget when `effort` is `None`).
    pub default_effort: Option<String>,
    /// Effort used when writing compaction summaries (e.g. "low"), if supported.
    pub summary_effort: Option<String>,
    pub ctx: ToolContext,
    /// Context window of the loaded model, in tokens.
    pub n_ctx: u64,
    /// Earlier compactions (the last one defines what is sent to the model).
    pub compactions: Vec<Compaction>,
    /// Tool outputs before this message index are cleared from the context.
    pub clear_before: usize,
    /// Tokens per character measured on an earlier request, if any.
    pub token_ratio: Option<f64>,
    /// The server has a vision projector loaded (images can be sent).
    pub vision: bool,
}

/// What a run needs to know about the configured model's sampling and effort.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct RunSettings {
    pub sampling: crate::config::Sampling,
    /// Effort chosen for the model; `None` leaves it to the chat template.
    pub effort: Option<String>,
    /// The level the chat template uses when none is given.
    pub default_effort: Option<String>,
    pub summary_effort: Option<String>,
}

/// Sampling and effort settings for the configured model.
/// Effort values the model's chat template doesn't know are dropped.
pub fn model_run_settings(cfg: &crate::config::Config) -> RunSettings {
    let ms = cfg.model_settings();
    let info = cfg
        .model_path
        .as_deref()
        .and_then(crate::models::gguf::cached_info);
    let (levels, default_effort) = info
        .map(|i| (i.effort_levels, i.default_effort))
        .unwrap_or_default();
    RunSettings {
        effort: ms.effort.filter(|e| levels.contains(e)),
        summary_effort: summary_effort(&levels),
        default_effort,
        sampling: ms.sampling,
    }
}

/// Effort for compaction summaries: medium where the template has it. A summary
/// is permanent (whatever it gets wrong stays wrong), so it is worth some
/// thinking, but not the long deliberation of the highest levels. Templates
/// without a medium level get low; on/off templates get off.
fn summary_effort(levels: &[String]) -> Option<String> {
    ["medium", "low", "off"]
        .into_iter()
        .find(|l| levels.iter().any(|x| x == l))
        .map(String::from)
}

pub use crate::tools::fs::image_data_url;

/// Chat-template arguments for an effort level: `on`/`off` drive Qwen-style
/// `enable_thinking`, anything else is passed as `reasoning_effort`.
pub fn effort_kwargs(effort: Option<&str>) -> Option<Value> {
    effort.map(|e| match e {
        "on" => serde_json::json!({ "enable_thinking": true }),
        "off" => serde_json::json!({ "enable_thinking": false }),
        e => serde_json::json!({ "reasoning_effort": e }),
    })
}

/// Everything a compaction needs.
pub struct CompactJob<'a> {
    pub base_url: &'a str,
    pub system_prompt: &'a str,
    pub messages: &'a [ChatMessage],
    pub tool_results: &'a HashMap<String, ToolOutput>,
    /// The compaction in effect (the new one builds on it).
    pub previous: Option<&'a Compaction>,
    pub clear_before: usize,
    pub n_ctx: u64,
    /// Tokens per character.
    pub ratio: f64,
    pub tokens_before: u64,
    pub manual: bool,
    /// Compact even if it frees little (the server said the context overflowed).
    pub force: bool,
    pub focus: Option<&'a str>,
    pub summary_effort: Option<&'a str>,
    pub todos: &'a [Todo],
    /// Owner of the session's shell tasks (to list the running ones).
    pub owner: &'a str,
    pub project: &'a Path,
}

/// Characters of the tool definitions sent with every request.
pub fn tool_overhead() -> usize {
    serde_json::to_string(&tools::definitions()).map_or(0, |s| s.len())
}

/// Summarize everything before a new split point. `Ok(None)` if nothing can be dropped.
///
/// The split keeps about an eighth of the window verbatim (measured without the
/// thinking, which the kept messages lose), less when that would leave the
/// context above [`compact::after_target`]. The summary comes with a
/// ledger the app builds from the full history and with the current contents of
/// recently edited files, as far as they fit.
pub async fn compact_messages(
    job: CompactJob<'_>,
    cancel: &tokio_util::sync::CancellationToken,
) -> anyhow::Result<Option<Compaction>> {
    let start = job.previous.map_or(0, |c| c.at);
    let n = job.n_ctx as f64;
    let overhead = tool_overhead();
    let running: Vec<String> = tools::tasks::registry()
        .list(job.owner)
        .into_iter()
        .filter(|t| t.status == tools::tasks::TaskStatus::Running)
        .map(|t| format!("{}: `{}`", t.id, t.command))
        .collect();
    let user_budget = (n * 0.08 / job.ratio) as usize;
    let size = |c: &Compaction| {
        let view = View {
            compaction: Some(c),
            clear_before: job.clear_before,
            trim: false,
        };
        tokens_at(
            compact::request_chars(
                &compact::request_messages(job.system_prompt, job.messages, &view),
                overhead,
            ),
            job.ratio,
        )
    };
    let mut plan: Option<Compaction> = None;
    for keep in [0.12, 0.08, 0.04] {
        let keep_chars = (n * keep / job.ratio) as usize;
        let Some(at) = compact::split_point(job.messages, start, keep_chars) else {
            break;
        };
        if plan.as_ref().is_some_and(|p| p.at == at) {
            continue;
        }
        let c = Compaction {
            at,
            summary: compact::reserve_summary(),
            tokens_before: job.tokens_before,
            tokens_after: 0,
            manual: job.manual,
            ledger: ledger::build(
                &job.messages[..at],
                job.tool_results,
                job.todos,
                &running,
                user_budget,
                // Split inside a turn: that turn's work goes on in the kept part.
                job.messages
                    .get(at)
                    .is_some_and(|m| m.role != "user" || m.kind.is_some()),
            ),
            restored: Vec::new(),
            focus: job.focus.map(str::to_string),
            // The messages kept verbatim go without their thinking.
            thinking_before: job.messages.len(),
        };
        let fits = size(&c) as f64 <= compact::after_target() * n;
        plan = Some(c);
        if fits {
            break;
        }
    }
    let Some(mut c) = plan else {
        return Ok(None);
    };
    if !job.manual && !job.force {
        // Not worth a model call if it frees little, e.g. when the latest step
        // alone is what fills the context (trimming handles that).
        let current = tokens_at(
            compact::request_chars(
                &compact::request_messages(
                    job.system_prompt,
                    job.messages,
                    &View {
                        compaction: job.previous,
                        clear_before: job.clear_before,
                        trim: false,
                    },
                ),
                overhead,
            ),
            job.ratio,
        );
        if size(&c) as f64 > current as f64 - 0.05 * n {
            return Ok(None);
        }
    }
    let room = (compact::after_target() * n - size(&c) as f64).max(0.0);
    c.restored = ledger::restore_files(
        job.messages,
        c.at,
        job.tool_results,
        job.project,
        (n * 0.06 / job.ratio) as usize,
        (room / job.ratio) as usize,
    );
    c.summary = compact::summarize(
        job.base_url,
        &job.messages[start..c.at],
        job.previous.map(|p| p.summary.as_str()),
        job.n_ctx,
        job.ratio,
        job.focus,
        effort_kwargs(job.summary_effort),
        cancel,
    )
    .await?;
    c.tokens_after = size(&c);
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
- Use WebSearch to find things on the web (Google results with links and snippets) and WebFetch to read pages: documentation, issues, articles, or a URL the user gives you. Search when you don't know the address; fetch directly when you do (docs.rs, the project's repository, the package registry).\n\
- For tasks with several steps, keep a task list with TodoWrite and update it as you go.\n\
- When a decision is the user's to make (a choice between approaches, a preference, a requirement the request leaves open), ask with AskUserQuestion instead of guessing. Don't ask what you can find out yourself.\n\
- After making changes, verify them (build, run tests) when possible, and report results honestly.\n\
- Don't commit, push, or delete things unless the user asked.\n\
- When you are done, give a short summary of what changed.\n\n\
# Installing packages\n\
Never install packages into the system Python or other global environments. For Python, use a virtual environment in the project: reuse one that already exists (.venv, venv, env, or the one uv/poetry/pipenv manage), otherwise create one with `python3 -m venv .venv` (or `uv venv` if the project uses uv). Then install and run with that environment's own binaries, e.g. `.venv/bin/pip install requests` and `.venv/bin/python script.py`, since only the working directory carries over between Bash calls, so `source .venv/bin/activate` does not last. Do not use `sudo pip`, `pip install --user`, or `--break-system-packages`. For Node, install into the project (`npm install`), not with `-g`. If something truly has to be installed system-wide (apt, global tools), ask the user first.\n\n\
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

/// Estimated tokens of the next request before trimming. Trimming is decided on
/// this size, which doesn't shrink when trimming does, so it doesn't flip on and
/// off (each flip would make llama-server reprocess the prompt from that point).
fn untrimmed_estimate(run: &AgentRun, overhead: usize, ratio: f64) -> u64 {
    let view = View {
        compaction: run.compactions.last(),
        clear_before: run.clear_before,
        trim: false,
    };
    tokens_at(
        compact::request_chars(
            &compact::request_messages(&run.system_prompt, &run.messages, &view),
            overhead,
        ),
        ratio,
    )
}

/// Clear old tool outputs (keeping the newest few). With `must_fit`, only if
/// that brings the request under [`clear_target`].
fn try_clear(run: &mut AgentRun, overhead: usize, ratio: f64, n_ctx: f64, must_fit: bool) -> bool {
    let view = View {
        compaction: run.compactions.last(),
        clear_before: run.clear_before,
        trim: false,
    };
    let Some(at) = compact::next_clear_point(&run.messages, &view) else {
        return false;
    };
    let cleared = View {
        clear_before: at,
        ..view
    };
    let est = tokens_at(
        compact::request_chars(
            &compact::request_messages(&run.system_prompt, &run.messages, &cleared),
            overhead,
        ),
        ratio,
    );
    if must_fit && est as f64 > clear_target() * n_ctx {
        return false;
    }
    run.clear_before = at;
    true
}

/// The largest thinking budget of one response: about the longest useful thinking
/// seen in practice (13–17k tokens), well short of the 45–51k a model spends when
/// it drafts a whole program in its head and never acts.
const MAX_REASONING: u32 = 16_384;
const MIN_REASONING: u32 = 512;

/// Most thinking one response may do at an effort level. Only the highest levels
/// get [`MAX_REASONING`]: templates' lower levels often just ask for less thinking
/// (Qwen3.8's medium asks for nothing at all), and the model may not listen.
fn effort_cap(effort: Option<&str>) -> u32 {
    match effort {
        Some("none" | "minimal") => 2_048,
        Some("low") => 4_096,
        Some("medium") => 8_192,
        _ => MAX_REASONING,
    }
}

/// Thinking budget for a request of `prompt` tokens: half of what is left of the
/// window (the other half is for the answer that follows), at most the cap of the
/// effort level (`effort`: the level in use, the template's default if none was
/// chosen) and at least [`MIN_REASONING`]. `None` when thinking is off.
pub fn reasoning_budget(n_ctx: f64, prompt: u64, effort: Option<&str>) -> Option<u32> {
    if effort == Some("off") {
        return None;
    }
    let free = (n_ctx - prompt as f64).max(0.0);
    Some(((free / 2.0) as u32).clamp(MIN_REASONING, effort_cap(effort).max(MIN_REASONING)))
}

/// The note that tells the model its reply was cut off at the end of the window
/// (and discarded). `thinking_only`: it never got past thinking.
fn cut_off_note(tokens: u64, thinking_only: bool) -> ChatMessage {
    let n = thousands(tokens);
    if thinking_only {
        ChatMessage::note(
            &format!("Reply cut off after {n} tokens of thinking, before it did anything. Asked the model to act in smaller steps."),
            &format!("Your previous reply was cut off: you thought for {n} tokens without acting, until the context window was full, so that reply was discarded. Don't plan everything in advance. Take the next concrete step now with a tool call, and write each file as soon as you know its content."),
        )
    } else {
        ChatMessage::note(
            &format!("Reply cut off after {n} tokens at the end of the context window. Asked the model to continue in smaller steps."),
            &format!("Your previous reply was cut off after {n} tokens because it reached the end of the context window, so it was discarded and any tool call in it did not run. Continue in smaller steps: keep each reply short, and write a large file in parts (Write the first part, then add the rest with Edit)."),
        )
    }
}

/// 51234 -> "51,234".
fn thousands(n: u64) -> String {
    let s = n.to_string();
    let mut out = String::new();
    for (i, c) in s.chars().enumerate() {
        if i > 0 && (s.len() - i).is_multiple_of(3) {
            out.push(',');
        }
        out.push(c);
    }
    out
}

pub async fn run(mut run: AgentRun, events: UnboundedSender<AgentEvent>) {
    let cancel = run.ctx.cancel.clone();
    let tool_defs = tools::definitions();
    let overhead = serde_json::to_string(&tool_defs).map_or(0, |s| s.len());
    let mut ratio = run.token_ratio.unwrap_or_else(compact::default_ratio);
    let mut cancelled = false;
    let n_ctx = run.n_ctx.max(2048) as f64;
    let mut overflow_retried = false;
    // The last reply was cut off at the end of the window and retried; a second
    // cut-off in a row ends the run.
    let mut cut_off_retried = false;
    // The "context is full" warning is shown once per run.
    let mut warned_full = false;
    // Untrimmed estimate when compaction last failed. It isn't tried again until the
    // conversation has grown by a tenth of the window, so a failing summary doesn't
    // cost a model call before every step.
    let mut compact_failed_at: Option<u64> = None;

    // No cap on steps: a run ends when the model replies without tool calls, on an
    // error, or when the user stops it.
    'outer: loop {
        // Background commands that ended since the last request.
        for m in pending_notices(&run.ctx.owner) {
            run.messages.push(m.clone());
            let _ = events.send(AgentEvent::TaskNotice(m));
        }
        let mut est = untrimmed_estimate(&run, overhead, ratio);
        if est as f64 > compact_at() * n_ctx {
            // Cheapest first: drop old tool outputs if that is enough.
            if try_clear(&mut run, overhead, ratio, n_ctx, true) {
                let _ = events.send(AgentEvent::Cleared(run.clear_before));
            } else if retry_compaction(compact_failed_at, est, n_ctx) {
                let ok = shrink(&mut run, &events, est, overhead, ratio, n_ctx, &mut warned_full, false, &cancel).await;
                if cancel.is_cancelled() {
                    cancelled = true;
                    break;
                }
                compact_failed_at = (!ok).then_some(est);
            }
            est = untrimmed_estimate(&run, overhead, ratio);
        }
        // Old tool outputs are only shortened as a last resort, when clearing and
        // summarizing left the request above the compaction threshold: shortening
        // loses what the model was working from (an old Read it is about to edit).
        let view = View {
            compaction: run.compactions.last(),
            clear_before: run.clear_before,
            trim: est as f64 > compact_at() * n_ctx,
        };
        let all = compact::request_messages(&run.system_prompt, &run.messages, &view);
        let sent_chars = compact::request_chars(&all, overhead);
        let _ = events.send(AgentEvent::Context(compact::context_info(
            &all, overhead, ratio, &view,
        )));

        let ev = events.clone();
        let result = client::stream_chat(
            &run.base_url,
            ChatRequest {
                messages: &all,
                tools: &tool_defs,
                sampling: &run.sampling,
                template_kwargs: effort_kwargs(run.effort.as_deref()),
                reasoning_budget: reasoning_budget(
                    n_ctx,
                    tokens_at(sent_chars, ratio),
                    run.effort.as_deref().or(run.default_effort.as_deref()),
                ),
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
                // The estimate was off: this request filled the window. Correct
                // the ratio, compact now and retry this step once.
                overflow_retried = true;
                ratio = ratio.max(n_ctx / sent_chars.max(1) as f64).min(0.65);
                let ok = shrink(&mut run, &events, n_ctx as u64, overhead, ratio, n_ctx, &mut warned_full, true, &cancel).await;
                if !ok {
                    compact_failed_at = Some(untrimmed_estimate(&run, overhead, ratio));
                }
                continue;
            }
            Err(e) => {
                if cancel.is_cancelled() {
                    cancelled = true;
                    // Keep the text the user watched stream in (without tool calls,
                    // which never ran), marked as cut off.
                    if let Some(client::Interrupted(m)) = e.downcast_ref::<client::Interrupted>()
                        && let Some(text) = m.content.as_ref().filter(|t| !t.trim().is_empty())
                    {
                        let mut m = m.clone();
                        m.tool_calls = None;
                        m.content = Some(format!("{}\n\n[Interrupted by the user]", text.trim_end()));
                        run.messages.push(m.clone());
                        let _ = events.send(AgentEvent::AssistantMessage(m));
                    }
                } else {
                    let _ = events.send(AgentEvent::Error(e.to_string()));
                }
                break;
            }
        };
        overflow_retried = false;
        if let Some(u) = usage {
            if let Some(r) = compact::calibrate(u.prompt_tokens, sent_chars) {
                ratio = r;
            }
            let _ = events.send(AgentEvent::Usage(u));
        }
        if finish.as_deref() == Some("length") {
            // The reply filled the window. Keep it for the transcript but never send
            // it again (its thinking alone can be most of the window), drop tool
            // calls cut off mid-arguments, tell the model and try once more.
            let mut msg = msg;
            let thinking_only = msg.content.as_deref().is_none_or(|c| c.trim().is_empty())
                && msg.tool_calls.as_ref().is_none_or(|c| c.is_empty());
            let tokens = usage.map_or_else(
                || tokens_at(compact::messages_chars(std::slice::from_ref(&msg)), ratio),
                |u| u.completion_tokens,
            );
            msg.kind = Some(client::CUT_OFF.into());
            msg.tool_calls = None;
            run.messages.push(msg.clone());
            let _ = events.send(AgentEvent::AssistantMessage(msg));
            if cut_off_retried {
                let _ = events.send(AgentEvent::Error(format!(
                    "The reply was cut off again at the end of the context window ({} tokens). Ask for a smaller step, or try a lower effort.",
                    thousands(tokens)
                )));
                break;
            }
            cut_off_retried = true;
            let note = cut_off_note(tokens, thinking_only);
            run.messages.push(note.clone());
            let _ = events.send(AgentEvent::Note(note));
            continue;
        }
        cut_off_retried = false;
        let calls = msg.tool_calls.clone().unwrap_or_default();
        run.messages.push(msg.clone());
        let _ = events.send(AgentEvent::AssistantMessage(msg));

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

            let mut output = if name == tools::ask::NAME {
                match ask_user(&events, &call.id, &args, &cancel).await {
                    Some(out) => out,
                    None => {
                        // Stopped while waiting for the answers.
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
                }
            } else {
                match decision {
                    Decision::Deny(reason) => ToolOutput::err(reason),
                    Decision::Allow => {
                        let _ = events.send(AgentEvent::ToolStart {
                            id: call.id.clone(),
                        });
                        execute(&run, name, &call.function.arguments, &args).await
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
                                    run.always_allow.extend(rule_keys(name, &args));
                                }
                                let _ = events.send(AgentEvent::ToolStart {
                                    id: call.id.clone(),
                                });
                                execute(&run, name, &call.function.arguments, &args).await
                            }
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
            run.messages.push(m.clone());
            run.tool_results.insert(call.id.clone(), output.clone());
            let _ = events.send(AgentEvent::ToolResult {
                id: call.id.clone(),
                output,
                message: m,
            });
        }
    }

    let _ = events.send(AgentEvent::Finished(RunResult {
        messages: run.messages,
        tool_results: run.tool_results,
        always_allow: run.always_allow,
        compactions: run.compactions,
        clear_before: run.clear_before,
        token_ratio: Some(ratio),
        cancelled: cancelled || cancel.is_cancelled(),
    }));
}

/// Show the model's questions in the app and wait for the user's answers.
/// `None` when the run was stopped meanwhile.
async fn ask_user(
    events: &UnboundedSender<AgentEvent>,
    id: &str,
    args: &Value,
    cancel: &tokio_util::sync::CancellationToken,
) -> Option<ToolOutput> {
    let questions = match tools::ask::parse(args) {
        Ok(q) => q,
        Err(e) => return Some(ToolOutput::err(e)),
    };
    let (tx, rx) = oneshot::channel();
    let _ = events.send(AgentEvent::Question {
        id: id.to_string(),
        questions: questions.clone(),
        reply: Arc::new(Mutex::new(Some(tx))),
    });
    let reply = tokio::select! {
        r = rx => r.ok(),
        _ = cancel.cancelled() => None,
    };
    if cancel.is_cancelled() {
        return None;
    }
    Some(match reply {
        Some(tools::ask::QuestionReply::Answered(a)) => tools::ask::answered(&questions, &a),
        _ => tools::ask::dismissed(),
    })
}

/// Run a tool. History reads the conversation, which the agent loop owns.
async fn execute(run: &AgentRun, name: &str, raw_args: &str, args: &Value) -> ToolOutput {
    if name == "History" {
        return history::run(&run.messages, args);
    }
    tools::execute(name, raw_args, &run.ctx).await
}

/// Should a proactive compaction run, given the estimate when it last failed?
fn retry_compaction(failed_at: Option<u64>, est: u64, n_ctx: f64) -> bool {
    failed_at.is_none_or(|f| est as f64 >= f as f64 + 0.1 * n_ctx)
}

/// Summarize older turns during a run, reporting progress through `events`. If
/// nothing older can be summarized, old tool outputs are cleared as a last resort.
/// Returns whether the context was made smaller.
#[allow(clippy::too_many_arguments)]
async fn shrink(
    run: &mut AgentRun,
    events: &UnboundedSender<AgentEvent>,
    tokens_before: u64,
    overhead: usize,
    ratio: f64,
    n_ctx: f64,
    warned: &mut bool,
    force: bool,
    cancel: &tokio_util::sync::CancellationToken,
) -> bool {
    let _ = events.send(AgentEvent::Compacting);
    let todos = run.ctx.todos.lock().unwrap().clone();
    let res = compact_messages(
        CompactJob {
            base_url: &run.base_url,
            system_prompt: &run.system_prompt,
            messages: &run.messages,
            tool_results: &run.tool_results,
            previous: run.compactions.last(),
            clear_before: run.clear_before,
            n_ctx: run.n_ctx,
            ratio,
            tokens_before,
            manual: false,
            force,
            focus: None,
            summary_effort: run.summary_effort.as_deref(),
            todos: &todos,
            owner: &run.ctx.owner,
            project: &run.ctx.project,
        },
        cancel,
    )
    .await;
    match res {
        Ok(Some(c)) => {
            run.compactions.push(c.clone());
            let _ = events.send(AgentEvent::Compacted(c));
            true
        }
        Ok(None) => {
            if try_clear(run, overhead, ratio, n_ctx, false) {
                let _ = events.send(AgentEvent::Cleared(run.clear_before));
                return true;
            }
            if tokens_before as f64 > 0.95 * n_ctx && !*warned {
                // Only worth a word when the next request may really not fit.
                *warned = true;
                let _ = events.send(AgentEvent::Error(
                    "The context is nearly full and there is nothing older to summarize. Consider starting a new session.".into(),
                ));
            }
            false
        }
        Err(e) => {
            if !cancel.is_cancelled() {
                let _ = events.send(AgentEvent::Error(format!(
                    "Could not compact the conversation: {e}"
                )));
            }
            false
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    use tokio::io::{AsyncReadExt, AsyncWriteExt};

    enum Reply {
        Text(&'static str, u64),
        /// A tool call: name and JSON arguments.
        Call(&'static str, &'static str),
        Error(&'static str),
        /// Thinking (and maybe the start of a tool call: name, partial arguments)
        /// that ends at the token limit.
        CutOff(&'static str, Option<(&'static str, &'static str)>),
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
                        Reply::Call(name, args) => {
                            let c1 = json!({"choices":[{"delta":{"tool_calls":[{"index":0,"id":"call-h","type":"function","function":{"name":name,"arguments":args}}]}}]});
                            let c2 = json!({"choices":[{"delta":{},"finish_reason":"tool_calls"}]});
                            format!(
                                "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\ndata: {c1}\n\ndata: {c2}\n\ndata: [DONE]\n\n"
                            )
                        }
                        Reply::CutOff(thinking, call) => {
                            let mut chunks = vec![json!({"choices":[{"delta":{"reasoning_content": thinking}}]})];
                            if let Some((name, args)) = call {
                                chunks.push(json!({"choices":[{"delta":{"tool_calls":[{"index":0,"id":"call-cut","type":"function","function":{"name":name,"arguments":args}}]}}]}));
                            }
                            chunks.push(json!({"choices":[{"delta":{},"finish_reason":"length"}]}));
                            chunks.push(json!({"choices":[],"usage":{"prompt_tokens": 100, "completion_tokens": 51234}}));
                            let data: String = chunks.iter().map(|c| format!("data: {c}\n\n")).collect();
                            format!(
                                "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n{data}data: [DONE]\n\n"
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
            default_effort: None,
            summary_effort: None,
            ctx: ToolContext::new(dir.path().to_path_buf()),
            n_ctx,
            compactions: Vec::new(),
            clear_before: 0,
            token_ratio: None,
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
                AgentEvent::Cleared(_) => notes.push("cleared".into()),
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
                    "## Goal\nRefactor the parser (task one) and then add tests. SUMMARY-MARKER\n## Key facts\nNone.\n## Current state\nParser done.\n## Next steps\nAdd tests.",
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
        assert!(
            !next.contains(&"p".repeat(1000)),
            "old turns are no longer sent in full"
        );
        assert!(
            next.contains("Your reply: OLD-DETAIL"),
            "the ledger keeps the start of the old reply"
        );
        assert!(
            next.contains("<recorded-state>") && next.contains("> task one: refactor the parser"),
            "the app's ledger quotes earlier user messages"
        );
        assert!(next.contains("History tool"));
        assert!(next.contains("task two"), "latest turn kept verbatim");
        assert_eq!(res.compactions.len(), 1);
        assert_eq!(res.compactions[0].at, 2);
        assert_eq!(res.messages.len(), 4, "full history is kept for display");
    }

    #[tokio::test]
    async fn failed_compaction_is_not_retried_every_step() {
        let (url, seen) = mock_server(|req, _| {
            if is_summary_request(req) {
                Reply::Text("bad", 900) // rejected: too short, no sections
            } else if req["messages"]
                .as_array()
                .unwrap()
                .iter()
                .filter(|m| m["role"] == "tool")
                .count()
                < 3
            {
                Reply::Call("LS", "{}")
            } else {
                Reply::Text("Done.", 500)
            }
        })
        .await;
        let (run, _d) = agent(url, long_history(), 4000);
        let (res, notes) = run_collect(run).await;
        let reqs = seen.lock().unwrap().clone();
        let summaries = reqs.iter().filter(|r| is_summary_request(r)).count();
        assert_eq!(summaries, 2, "one summarize call (two attempts), not one per step");
        assert_eq!(reqs.len() - summaries, 4, "three tool steps and the final reply");
        assert_eq!(notes.iter().filter(|n| *n == "compacting").count(), 1, "{notes:?}");
        assert_eq!(res.messages.last().unwrap().content.as_deref(), Some("Done."));
        let summary_req = reqs.iter().find(|r| is_summary_request(r)).unwrap();
        assert!(summary_req["max_tokens"].as_u64().is_some_and(|t| t <= 8_192));
    }

    #[test]
    fn summaries_think_at_medium_effort_where_possible() {
        let l = |v: &[&str]| v.iter().map(|s| s.to_string()).collect::<Vec<_>>();
        assert_eq!(summary_effort(&l(&["xhigh", "medium", "low"])).as_deref(), Some("medium"));
        assert_eq!(summary_effort(&l(&["none", "low", "high"])).as_deref(), Some("low"));
        assert_eq!(summary_effort(&l(&["on", "off"])).as_deref(), Some("off"));
        assert_eq!(summary_effort(&[]), None);
    }

    #[test]
    fn compaction_retries_after_growth() {
        assert!(retry_compaction(None, 100, 1000.0));
        assert!(!retry_compaction(Some(900), 950, 1000.0));
        assert!(retry_compaction(Some(900), 1000, 1000.0));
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
                Reply::Text(
                    "## Goal\nEarlier work summarized here. SUMMARY-MARKER\n## Current state\nx\n## Next steps\ny",
                    300,
                )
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

    fn read_history(n: usize) -> Vec<ChatMessage> {
        let mut history = vec![ChatMessage::user("investigate")];
        for i in 0..n {
            history.push(ChatMessage {
                role: "assistant".into(),
                tool_calls: Some(vec![crate::llama::client::ToolCall {
                    id: format!("c{i}"),
                    kind: "function".into(),
                    function: crate::llama::client::FunctionCall {
                        name: "Read".into(),
                        arguments: format!(r#"{{"file_path":"f{i}.rs"}}"#),
                    },
                }]),
                ..Default::default()
            });
            history.push(ChatMessage::tool(
                format!("c{i}"),
                format!("OUT{i} {}", "q".repeat(3000)),
            ));
        }
        history
    }

    fn tool_contents(req: &Value) -> Vec<String> {
        req["messages"]
            .as_array()
            .unwrap()
            .iter()
            .filter(|m| m["role"] == "tool")
            .map(|m| m["content"].as_str().unwrap().to_string())
            .collect()
    }

    #[tokio::test]
    async fn does_not_trim_below_the_compaction_threshold() {
        let (url, seen) = mock_server(|_, _| Reply::Text("ok", 100)).await;
        let history = read_history(8);
        // About 70% full: old file contents stay, the model may be about to edit them.
        let n_ctx = (estimate_of(&history) as f64 / 0.7) as u64;
        let (run, _d) = agent(url, history, n_ctx);
        let (_res, notes) = run_collect(run).await;
        assert!(notes.is_empty(), "nothing to do yet: {notes:?}");
        let reqs = seen.lock().unwrap().clone();
        assert_eq!(reqs.len(), 1);
        let tools = tool_contents(&reqs[0]);
        assert_eq!(tools.len(), 8);
        assert!(tools.iter().all(|t| t.len() > 3000 && !t.contains("History(")));
    }

    #[tokio::test]
    async fn trims_as_a_last_resort_when_summarizing_fails() {
        let (url, seen) = mock_server(|req, _| {
            if is_summary_request(req) {
                Reply::Text("bad", 900) // rejected: no sections
            } else {
                Reply::Text("ok", 100)
            }
        })
        .await;
        // A long first message keeps clearing alone from being enough.
        let mut history = read_history(8);
        history[0] = ChatMessage::user(format!("investigate {}", "spec ".repeat(6000)));
        let n_ctx = (estimate_of(&history) as f64 / 0.9) as u64;
        let (run, _d) = agent(url, history, n_ctx);
        let (_res, notes) = run_collect(run).await;
        assert!(
            notes.contains(&"compacting".to_string())
                && notes.iter().any(|n| n.starts_with("error: Could not compact")),
            "{notes:?}"
        );
        let reqs = seen.lock().unwrap().clone();
        let main: Vec<&Value> = reqs.iter().filter(|r| !is_summary_request(r)).collect();
        assert_eq!(main.len(), 1);
        let tools = tool_contents(main[0]);
        assert!(tools[0].contains("cleared from context") && tools[0].contains("History(message=2)"));
        assert!(tools[7].len() > 3000, "newest outputs kept whole");
    }

    /// Estimated tokens of the first request for `history`, as the agent sees it.
    fn estimate_of(history: &[ChatMessage]) -> u64 {
        tokens_at(
            compact::request_chars(
                &compact::request_messages("SYSTEM", history, &View::default()),
                tool_overhead(),
            ),
            compact::default_ratio(),
        )
    }

    fn bash_history(n: usize) -> Vec<ChatMessage> {
        let mut history = vec![ChatMessage::user("build everything")];
        for i in 0..n {
            history.push(ChatMessage {
                role: "assistant".into(),
                tool_calls: Some(vec![crate::llama::client::ToolCall {
                    id: format!("c{i}"),
                    kind: "function".into(),
                    function: crate::llama::client::FunctionCall {
                        name: "Bash".into(),
                        arguments: format!(r#"{{"command":"make step{i}"}}"#),
                    },
                }]),
                ..Default::default()
            });
            history.push(ChatMessage::tool(
                format!("c{i}"),
                format!("STEP{i}-OUTPUT {}", "q".repeat(3000)),
            ));
        }
        history
    }

    #[tokio::test]
    async fn clears_old_tool_output_instead_of_summarizing_when_enough() {
        let (url, seen) = mock_server(|_, _| Reply::Text("ok", 100)).await;
        let history = bash_history(10);
        // 85% full; keeping only the 3 newest outputs brings it well under 60%.
        let n_ctx = (estimate_of(&history) as f64 / 0.85) as u64;
        let (run, _d) = agent(url, history, n_ctx);
        let (res, notes) = run_collect(run).await;
        assert_eq!(notes, vec!["cleared"], "no model summary needed");
        let reqs = seen.lock().unwrap().clone();
        assert_eq!(reqs.len(), 1);
        assert!(!is_summary_request(&reqs[0]));
        let msgs = reqs[0]["messages"].as_array().unwrap();
        let tools: Vec<&str> = msgs
            .iter()
            .filter(|m| m["role"] == "tool")
            .map(|m| m["content"].as_str().unwrap())
            .collect();
        assert!(tools[0].contains("make step0") && tools[0].contains("History(message=2)"));
        assert!(tools[0].len() < 300);
        assert!(tools[9].len() > 3000, "newest outputs kept");
        assert_eq!(res.clear_before, 16, "sticky state returned to the app");
        assert!(res.compactions.is_empty());
    }

    #[tokio::test]
    async fn history_tool_reads_the_full_conversation() {
        let (url, seen) = mock_server(|_, idx| {
            if idx == 0 {
                Reply::Call("History", r#"{"query":"pelican"}"#)
            } else {
                Reply::Text("The code word was PELICAN-9.", 100)
            }
        })
        .await;
        let history = vec![
            ChatMessage::user("Remember the code word PELICAN-9."),
            ChatMessage {
                role: "assistant".into(),
                content: Some("Noted.".into()),
                ..Default::default()
            },
            ChatMessage::user("What was the code word? Look it up."),
        ];
        let (run, _d) = agent(url, history, 32_000);
        let (res, _) = run_collect(run).await;
        let reqs = seen.lock().unwrap().clone();
        assert_eq!(reqs.len(), 2);
        let msgs = reqs[1]["messages"].as_array().unwrap();
        let result = msgs.iter().find(|m| m["role"] == "tool").unwrap()["content"]
            .as_str()
            .unwrap()
            .to_string();
        assert!(
            result.contains("message 0 (user): Remember the code word PELICAN-9."),
            "{result}"
        );
        assert!(!res.tool_results["call-h"].is_error);
    }

    const ASK: &str = r#"{"questions":[{"question":"Which database?","header":"Database","options":[{"label":"PostgreSQL"},{"label":"SQLite"}]}]}"#;

    /// Run the agent, answering its questions with `answer` (and failing on any
    /// permission prompt); with `None`, the run is stopped when they arrive.
    async fn run_answering(
        run: AgentRun,
        answer: Option<tools::ask::QuestionReply>,
    ) -> (RunResult, Vec<Vec<tools::ask::Question>>) {
        let cancel = run.ctx.cancel.clone();
        let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel();
        tokio::spawn(super::run(run, tx));
        let mut asked = Vec::new();
        while let Some(ev) = rx.recv().await {
            match ev {
                AgentEvent::Question { questions, reply, .. } => {
                    asked.push(questions);
                    match &answer {
                        Some(a) => {
                            let _ = reply.lock().unwrap().take().unwrap().send(a.clone());
                        }
                        None => cancel.cancel(),
                    }
                }
                AgentEvent::PermissionRequest { name, .. } => panic!("asked permission for {name}"),
                AgentEvent::Finished(r) => return (r, asked),
                _ => {}
            }
        }
        panic!("agent ended without Finished");
    }

    #[tokio::test]
    async fn questions_wait_for_the_users_answers() {
        let (url, seen) = mock_server(|_, idx| match idx {
            0 => Reply::Call(tools::ask::NAME, ASK),
            _ => Reply::Text("Using SQLite.", 100),
        })
        .await;
        let (mut run, _d) = agent(url, vec![ChatMessage::user("set up storage")], 32_000);
        // Asking is allowed in every mode, plan mode too, without a prompt.
        run.mode = Arc::new(Mutex::new(PermissionMode::Plan));
        let (res, asked) = run_answering(
            run,
            Some(tools::ask::QuestionReply::Answered(vec!["SQLite".into()])),
        )
        .await;
        assert_eq!(asked.len(), 1);
        assert_eq!(asked[0][0].header, "Database");
        let out = &res.tool_results["call-h"];
        assert!(!out.is_error);
        assert!(matches!(&out.display, Some(tools::Display::Answers { answers }) if answers[0].answer == "SQLite"));
        let reqs = seen.lock().unwrap().clone();
        assert!(sent_text(&reqs[1]).contains(r#"\"Which database?\"=\"SQLite\""#), "{}", sent_text(&reqs[1]));
        assert!(!res.cancelled);
    }

    #[tokio::test]
    async fn bad_questions_are_sent_back_and_stop_interrupts_waiting() {
        let (url, _) = mock_server(|_, idx| match idx {
            0 => Reply::Call(tools::ask::NAME, r#"{"questions":[{"question":"Sure?","options":["Yes"]}]}"#),
            _ => Reply::Text("ok", 10),
        })
        .await;
        let (run, _d) = agent(url, vec![ChatMessage::user("go")], 32_000);
        let (res, asked) = run_answering(run, Some(tools::ask::QuestionReply::Dismissed)).await;
        assert!(asked.is_empty(), "an invalid call isn't shown");
        assert!(res.tool_results["call-h"].content.contains("2 to 4 options"));

        let (url, _) = mock_server(|_, _| Reply::Call(tools::ask::NAME, ASK)).await;
        let (run, _d) = agent(url, vec![ChatMessage::user("go")], 32_000);
        let (res, asked) = run_answering(run, None).await;
        assert_eq!(asked.len(), 1);
        assert!(res.cancelled);
        assert!(res.tool_results["call-h"].content.contains("interrupted by the user"));
    }

    #[test]
    fn history_is_a_read_only_tool() {
        assert!(tools::is_read_only("History"));
        assert!(tools::definitions().iter().any(|d| d["function"]["name"] == "History"));
    }

    #[test]
    fn reasoning_budget_is_half_the_free_window() {
        // A fresh task in a 52k window: the full budget.
        assert_eq!(reasoning_budget(52_000.0, 4_000, None), Some(MAX_REASONING));
        // 70% full: half of the 15.6k left, so the answer keeps the other half.
        assert_eq!(reasoning_budget(52_000.0, 36_400, Some("xhigh")), Some(7_800));
        // Nearly or over full: a small floor (compaction comes first anyway).
        assert_eq!(reasoning_budget(52_000.0, 51_900, None), Some(MIN_REASONING));
        assert_eq!(reasoning_budget(52_000.0, 60_000, None), Some(MIN_REASONING));
        // Thinking off: no budget.
        assert_eq!(reasoning_budget(52_000.0, 4_000, Some("off")), None);
        // Lower effort levels think less: a lower cap, still half the free window
        // when that is less, never under the floor.
        assert_eq!(reasoning_budget(52_000.0, 4_000, Some("medium")), Some(8_192));
        assert_eq!(reasoning_budget(52_000.0, 4_000, Some("low")), Some(4_096));
        assert_eq!(reasoning_budget(52_000.0, 4_000, Some("minimal")), Some(2_048));
        assert_eq!(reasoning_budget(52_000.0, 4_000, Some("high")), Some(MAX_REASONING));
        assert_eq!(reasoning_budget(52_000.0, 4_000, Some("on")), Some(MAX_REASONING));
        assert_eq!(reasoning_budget(52_000.0, 46_000, Some("medium")), Some(3_000));
        assert_eq!(reasoning_budget(52_000.0, 51_900, Some("low")), Some(MIN_REASONING));
        assert_eq!(thousands(51_234), "51,234");
        assert_eq!(thousands(999), "999");
        assert_eq!(thousands(1_000_000), "1,000,000");
    }

    #[tokio::test]
    async fn cut_off_reply_is_kept_out_and_retried() {
        let (url, seen) = mock_server(|_, idx| match idx {
            0 => Reply::CutOff("PLANNING EVERYTHING IN MY HEAD", None),
            _ => Reply::Text("Wrote the files.", 120),
        })
        .await;
        let (run, _d) = agent(url, vec![ChatMessage::user("build a calculator")], 52_000);
        let (r, notes) = run_collect(run).await;
        assert!(notes.iter().all(|n| !n.starts_with("error")), "recovered: {notes:?}");
        let roles: Vec<(&str, Option<&str>)> =
            r.messages.iter().map(|m| (m.role.as_str(), m.kind.as_deref())).collect();
        assert_eq!(
            roles,
            [("user", None), ("assistant", Some(client::CUT_OFF)), ("user", Some(client::NOTE)), ("assistant", None)]
        );
        // The cut-off thinking stays in the transcript ...
        assert_eq!(r.messages[1].reasoning_content.as_deref(), Some("PLANNING EVERYTHING IN MY HEAD"));
        let note = r.messages[2].content.as_deref().unwrap();
        assert!(note.contains("51,234 tokens of thinking"), "{note}");
        // ... but the retry doesn't send it: only the note about it.
        let seen = seen.lock().unwrap();
        assert_eq!(seen.len(), 2);
        assert!(!sent_text(&seen[1]).contains("PLANNING"));
        assert!(sent_text(&seen[1]).contains("Your previous reply was cut off"));
        // Every request carries a thinking budget.
        for req in seen.iter() {
            assert_eq!(req["reasoning_budget_tokens"], MAX_REASONING);
            assert_eq!(req["reasoning_budget_message"], client::BUDGET_MESSAGE);
        }
    }

    #[tokio::test]
    async fn budget_follows_the_effort_or_the_template_default() {
        for (effort, default, budget) in [
            (Some("low"), Some("xhigh"), json!(4_096)),
            (None, Some("medium"), json!(8_192)),
            (None, Some("xhigh"), json!(MAX_REASONING)),
            (Some("off"), Some("xhigh"), Value::Null),
        ] {
            let (url, seen) = mock_server(|_, _| Reply::Text("Done.", 10)).await;
            let (mut run, _d) = agent(url, vec![ChatMessage::user("go")], 52_000);
            run.effort = effort.map(String::from);
            run.default_effort = default.map(String::from);
            run_collect(run).await;
            let seen = seen.lock().unwrap();
            assert_eq!(seen[0]["reasoning_budget_tokens"], budget, "{effort:?} / {default:?}");
        }
    }

    #[tokio::test]
    async fn second_cut_off_in_a_row_ends_the_run() {
        let (url, seen) = mock_server(|_, _| Reply::CutOff("again", None)).await;
        let (run, _d) = agent(url, vec![ChatMessage::user("go")], 52_000);
        let (r, notes) = run_collect(run).await;
        assert_eq!(seen.lock().unwrap().len(), 2, "one retry, then stop");
        assert!(
            notes.iter().any(|n| n.contains("cut off again") && n.contains("51,234 tokens")),
            "{notes:?}"
        );
        assert!(r.messages.iter().filter(|m| m.is_cut_off()).count() == 2);
    }

    #[tokio::test]
    async fn cut_off_tool_call_never_runs() {
        let (url, _seen) = mock_server(|_, idx| match idx {
            0 => Reply::CutOff("", Some(("Bash", r#"{"command":"touch made-by-cut-off"#))),
            _ => Reply::Text("Done.", 120),
        })
        .await;
        let (run, dir) = agent(url, vec![ChatMessage::user("go")], 52_000);
        let (r, notes) = run_collect(run).await;
        assert!(notes.iter().all(|n| !n.starts_with("error")), "{notes:?}");
        assert!(!dir.path().join("made-by-cut-off").exists(), "the cut-off call didn't run");
        assert!(r.tool_results.is_empty());
        assert!(r.messages[1].is_cut_off() && r.messages[1].tool_calls.is_none());
        let note = r.messages[2].content.as_deref().unwrap();
        assert!(note.contains("did not run"), "not thinking-only: {note}");
    }

    /// A long autonomous turn whose steps think a lot: `n` steps, each with
    /// `thinking` characters of reasoning and an output of `output` characters.
    fn thinking_history(n: usize, thinking: usize, output: usize) -> Vec<ChatMessage> {
        let mut history = bash_history(n);
        for (i, m) in history.iter_mut().filter(|m| m.role == "assistant").enumerate() {
            m.reasoning_content = Some(format!("THINK{i} {}", "r".repeat(thinking)));
        }
        for (i, m) in history.iter_mut().filter(|m| m.role == "tool").enumerate() {
            m.content = Some(format!("STEP{i}-OUTPUT {}", "q".repeat(output)));
        }
        history
    }

    #[tokio::test]
    async fn clearing_also_drops_old_thinking() {
        let (url, seen) = mock_server(|_, _| Reply::Text("ok", 100)).await;
        let history = thinking_history(10, 4000, 1500);
        let n_ctx = (estimate_of(&history) as f64 / 0.85) as u64;
        // Clearing the old outputs alone wouldn't be enough (it would take a summary).
        let mut outputs_only = history.clone();
        for m in outputs_only.iter_mut().take(15).filter(|m| m.role == "tool") {
            m.content = Some("x".repeat(200));
        }
        assert!(estimate_of(&outputs_only) as f64 > clear_target() * n_ctx as f64);

        let (run, _d) = agent(url, history, n_ctx);
        let (res, notes) = run_collect(run).await;
        assert_eq!(notes, vec!["cleared"], "no model summary needed");
        let sent = sent_text(&seen.lock().unwrap()[0]);
        assert!(!sent.contains("THINK0 ") && !sent.contains("THINK6 "), "old thinking dropped");
        assert!(sent.contains("THINK8 ") && sent.contains("THINK9 "), "the newest steps keep theirs");
        assert!(res.compactions.is_empty());
    }

    #[tokio::test]
    async fn compaction_keeps_recent_steps_without_their_thinking() {
        let (url, seen) = mock_server(|req, _| {
            if is_summary_request(req) {
                Reply::Text(
                    "## Goal\nBuild everything. SUMMARY-MARKER\n## Key facts\nNone.\n## Current state\nSteps done.\n## Next steps\nContinue.",
                    900,
                )
            } else {
                Reply::Text("Built.", 500)
            }
        })
        .await;
        // Small outputs (nothing worth clearing): only a summary can help.
        let history = thinking_history(12, 5000, 400);
        let len = history.len();
        let n_ctx = (estimate_of(&history) as f64 / 0.85) as u64;
        let (run, _d) = agent(url, history, n_ctx);
        let (res, notes) = run_collect(run).await;
        assert_eq!(notes, vec!["compacting", "compacted"]);
        let c = &res.compactions[0];
        assert_eq!(c.thinking_before, len);
        assert!(
            (c.tokens_after as f64) <= compact::after_target() * n_ctx as f64,
            "{} of {n_ctx} left",
            c.tokens_after
        );
        // Several recent steps are kept verbatim, measured without their thinking.
        assert!(len - c.at >= 6, "kept {} messages", len - c.at);
        let reqs = seen.lock().unwrap().clone();
        let next = sent_text(reqs.iter().rfind(|r| !is_summary_request(r)).unwrap());
        assert!(next.contains("SUMMARY-MARKER"));
        assert!(next.contains("make step11"), "latest step kept");
        assert!(!next.contains("THINK"), "kept steps go without their thinking");
    }
}
