//! The agent loop: stream a completion, run requested tools, feed results back.

pub mod permissions;

use std::collections::{HashMap, HashSet};
use std::path::Path;
use std::sync::{Arc, Mutex};

use serde_json::Value;
use tokio::sync::mpsc::UnboundedSender;
use tokio::sync::oneshot;

use crate::llama::client::{self, ChatMessage, ChatRequest, StreamEvent, Usage};
use crate::tools::{self, Todo, ToolContext, ToolOutput};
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
    Usage(Usage),
    Error(String),
    Finished(RunResult),
}

#[derive(Debug, Clone)]
pub struct RunResult {
    pub messages: Vec<ChatMessage>,
    pub tool_results: HashMap<String, ToolOutput>,
    pub always_allow: HashSet<String>,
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
    pub temperature: Option<f32>,
    pub max_iterations: u32,
    pub ctx: ToolContext,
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
- Use Bash to build, run tests and use git. Commands run in a persistent shell rooted at the project. Never start interactive programs or servers that don't exit.\n\
- For tasks with several steps, keep a task list with TodoWrite and update it as you go.\n\
- After making changes, verify them (build, run tests) when possible, and report results honestly.\n\
- Don't commit, push, or delete things unless the user asked.\n\
- When you are done, give a short summary of what changed.\n\n\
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

pub async fn run(mut run: AgentRun, events: UnboundedSender<AgentEvent>) {
    let cancel = run.ctx.cancel.clone();
    let tool_defs = tools::definitions();
    let mut cancelled = false;

    'outer: for iteration in 0..run.max_iterations {
        let mut all = Vec::with_capacity(run.messages.len() + 1);
        all.push(ChatMessage::system(&run.system_prompt));
        all.extend(run.messages.iter().cloned());

        let ev = events.clone();
        let result = client::stream_chat(
            &run.base_url,
            ChatRequest {
                messages: &all,
                tools: &tool_defs,
                temperature: run.temperature,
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
            Err(e) => {
                if cancel.is_cancelled() {
                    cancelled = true;
                } else {
                    let _ = events.send(AgentEvent::Error(e.to_string()));
                }
                break;
            }
        };
        if let Some(u) = usage {
            let _ = events.send(AgentEvent::Usage(u));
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

            let output = match decision {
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
            let m = ChatMessage::tool(&call.id, &output.content);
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
        cancelled: cancelled || cancel.is_cancelled(),
    }));
}
