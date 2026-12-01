//! Runs the subagent an Agent call asks for (`tools::subagent`): a child
//! [`AgentRun`] in the same server slot, with the main agent's system prompt,
//! tools and effort and the brief as its only message. llama-server saves the
//! main conversation to its RAM prompt cache while the subagent runs and brings
//! it back afterwards (`server::cache_ram_mib` sizes the cache for that).
//!
//! The child's events come back through the main run's channel as
//! [`AgentEvent::Subagent`]; its permission requests go up unchanged, so the app
//! asks the user as for any call. Its last reply becomes the Agent call's result.

use std::collections::{HashMap, HashSet};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use serde_json::Value;
use tokio::sync::mpsc::{UnboundedSender, unbounded_channel};

use super::{AgentEvent, AgentRun, SubUpdate};
use crate::llama::client::ChatMessage;
use crate::tools::subagent::{self, Role};
use crate::tools::{Display, SubagentRun, ToolOutput};

/// Run the subagent for Agent call `call_id` with `args`, `ratio` being the
/// main run's measured tokens per character. Returns the call's result and the
/// always-allow rules the child had at its end (the user may have granted some;
/// they hold for the main run too).
pub async fn run(
    parent: &AgentRun,
    args: &Value,
    ratio: f64,
    call_id: &str,
    events: &UnboundedSender<AgentEvent>,
) -> (ToolOutput, HashSet<String>) {
    let call = match subagent::parse(args) {
        Ok(c) => c,
        Err(e) => return (ToolOutput::err(e), HashSet::new()),
    };
    let mut ctx = parent.ctx.clone();
    // Its own working directory and task list: its `cd` or todo list doesn't
    // change the main agent's. The cancel token stays shared, so Stop ends both.
    let cwd = parent.ctx.cwd.lock().unwrap().clone();
    ctx.cwd = Arc::new(Mutex::new(cwd));
    ctx.todos = Arc::new(Mutex::new(Vec::new()));
    let child = AgentRun {
        endpoint: parent.endpoint.clone(),
        system_prompt: parent.system_prompt.clone(),
        messages: vec![ChatMessage::user(subagent::brief(&call))],
        tool_results: HashMap::new(),
        always_allow: parent.always_allow.clone(),
        mode: parent.mode.clone(),
        sampling: parent.sampling.clone(),
        effort: parent.effort.clone(),
        default_effort: parent.default_effort.clone(),
        summary_effort: parent.summary_effort.clone(),
        ctx,
        n_ctx: parent.n_ctx,
        compactions: Vec::new(),
        clear_before: 0,
        token_ratio: Some(ratio),
        vision: parent.vision,
        role: Role::Sub(call.kind),
        server: parent.server.clone(),
        images: parent.images,
    };
    let started = Instant::now();
    let (tx, mut rx) = unbounded_channel();
    let forward = async {
        let mut finished = None;
        let mut error = None;
        let mut tokens = 0;
        // A tool's progress (GenerateImage) shows as its status until the tool ends.
        let mut progressing = false;
        while let Some(ev) = rx.recv().await {
            let update = match ev {
                // Permission requests and llama-server's state are the app's to show.
                ev @ (AgentEvent::PermissionRequest { .. } | AgentEvent::Server(_)) => {
                    let _ = events.send(ev);
                    continue;
                }
                AgentEvent::AssistantMessage(m) | AgentEvent::Note(m) => SubUpdate::Message(m),
                AgentEvent::ToolStart { id } => SubUpdate::ToolStart(id),
                AgentEvent::ToolResult { id, output, message } => {
                    if std::mem::take(&mut progressing) {
                        let _ = events.send(AgentEvent::Subagent {
                            call: call_id.to_string(),
                            update: SubUpdate::Status(None),
                        });
                    }
                    SubUpdate::ToolResult {
                        id,
                        output: Box::new(output),
                        message,
                    }
                }
                AgentEvent::Usage(u) => {
                    tokens = u.prompt_tokens + u.completion_tokens;
                    SubUpdate::Usage(u)
                }
                AgentEvent::Compacting => SubUpdate::Status(Some("Compacting its context".into())),
                AgentEvent::ToolProgress { text, .. } => {
                    progressing = true;
                    SubUpdate::Status(Some(text))
                }
                AgentEvent::Compacted(_) | AgentEvent::Cleared(_) => SubUpdate::Status(None),
                AgentEvent::Error(e) => {
                    error = Some(e);
                    continue;
                }
                AgentEvent::Finished(r) => {
                    finished = Some(r);
                    continue;
                }
                // Streamed text, its own task list and context estimates stay
                // inside; questions, plans and notices never come from a subagent.
                _ => continue,
            };
            let _ = events.send(AgentEvent::Subagent {
                call: call_id.to_string(),
                update,
            });
        }
        (finished, error, tokens)
    };
    let ((), (finished, error, tokens)) = tokio::join!(super::run_boxed(child, tx), forward);
    let Some(r) = finished else {
        return (ToolOutput::err("The subagent ended without a result."), HashSet::new());
    };
    let report = subagent::report(&r.messages);
    let mut out = match (report, r.cancelled, error) {
        (Some(report), false, _) => ToolOutput::ok(report),
        (_, true, _) => ToolOutput::err(subagent::unfinished(
            "was interrupted by the user",
            &r.messages,
            &r.tool_results,
        )),
        (_, false, Some(e)) => ToolOutput::err(subagent::unfinished(
            &format!("stopped on an error ({e})"),
            &r.messages,
            &r.tool_results,
        )),
        (None, false, None) => ToolOutput::err(subagent::unfinished("ended", &r.messages, &r.tool_results)),
    };
    out.display = Some(Display::Subagent(Box::new(SubagentRun {
        agent: call.kind,
        description: call.description,
        messages: r.messages,
        tool_results: r.tool_results,
        compactions: r.compactions,
        tokens,
        elapsed_ms: started.elapsed().as_millis() as u64,
    })));
    (out, r.always_allow)
}
