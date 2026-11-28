//! A subagent in the transcript (an Agent call): its type, task and progress on
//! one line, the last few steps while it works, and everything it did (its tool
//! groups and its report) when opened. While it runs the steps come from
//! `RunState::subagents`; afterwards from the call's `Display::Subagent`.

use std::collections::{HashMap, HashSet};
use std::path::PathBuf;

use dioxus::prelude::*;

use super::blocks::{self, Block, RunView, Step, StepState};
use super::icons::{Icon, Spinner};
use super::state::use_app;
use super::transcript::{CompactedDivider, Elapsed, Markdown, Thinking, ToolGroup, elapsed_label};
use crate::agent::compact::Compaction;
use crate::llama::client::ChatMessage;
use crate::tools::subagent::{self, SubKind};
use crate::tools::{Display, ToolOutput};

/// Steps shown under a running subagent's line.
const PREVIEW_STEPS: usize = 3;

/// "34.5k" for a token count.
fn tokens_label(n: u64) -> String {
    if n >= 1000 {
        format!("{:.1}k", n as f64 / 1000.0)
    } else {
        n.to_string()
    }
}

fn uses_label(n: usize) -> String {
    if n == 1 { "1 tool use".into() } else { format!("{n} tool uses") }
}

/// What a subagent did so far, borrowed from its result or the live run.
struct Work<'a> {
    messages: &'a [ChatMessage],
    results: &'a HashMap<String, ToolOutput>,
    compactions: &'a [Compaction],
    running: &'a HashSet<String>,
    status: Option<String>,
    tokens: u64,
    /// How long it ran (once it has ended).
    elapsed_ms: Option<u64>,
}

#[component]
pub fn AgentRow(step: Step, dark: bool, project: PathBuf) -> Element {
    let app = use_app();
    let mut open = use_signal(|| std::env::var("LLAMA_CODE_EXPAND_TOOLS").is_ok());
    let call = subagent::parse(&step.args).ok();
    let kind = call.as_ref().map_or(SubKind::General, |c| c.kind);
    let description = call.as_ref().map(|c| c.description.clone()).unwrap_or_default();
    let prompt = call.as_ref().map(|c| c.prompt.clone()).unwrap_or_default();
    let run = app.run.read();
    let empty_results = HashMap::new();
    let no_running = HashSet::new();
    let live = run.subagents.get(&step.call.id);
    // What it did: the finished call's record, else what has come in so far.
    let Work { messages, results, compactions, running, status, tokens, elapsed_ms } =
        match (step.result.as_ref().and_then(|r| r.display.as_ref()), live) {
            (Some(Display::Subagent(sub)), _) => Work {
                messages: &sub.messages,
                results: &sub.tool_results,
                compactions: &sub.compactions,
                running: &no_running,
                status: None,
                tokens: sub.tokens,
                elapsed_ms: Some(sub.elapsed_ms),
            },
            (_, Some(l)) => Work {
                messages: &l.messages,
                results: &l.results,
                compactions: &[],
                running: &l.running,
                status: l.status.clone(),
                tokens: l.tokens,
                elapsed_ms: None,
            },
            _ => Work {
                messages: &[],
                results: &empty_results,
                compactions: &[],
                running: &no_running,
                status: None,
                tokens: 0,
                elapsed_ms: None,
            },
        };
    let active = matches!(step.state, StepState::Running | StepState::Queued | StepState::Waiting);
    // A permission prompt from one of its calls.
    let pending = run
        .waiting_on()
        .filter(|id| messages.iter().flat_map(|m| m.tool_calls.iter().flatten()).any(|c| c.id == *id));
    let waiting = active && pending.is_some();
    let sub_blocks = blocks::build_keyed(
        messages,
        results,
        compactions,
        &RunView { running: active, running_tools: running, pending },
    );
    let since = run.tool_started.get(&step.call.id).copied();
    drop(run);
    // Its steps, without images: their keys address the main conversation's.
    let sub_blocks: Vec<(String, Block)> = sub_blocks
        .into_iter()
        .map(|(k, b)| match b {
            Block::Tools(steps) => (
                k,
                Block::Tools(steps.into_iter().map(|s| Step { images: Vec::new(), ..s }).collect()),
            ),
            b => (k, b),
        })
        .collect();
    let steps: Vec<&Step> = sub_blocks
        .iter()
        .filter_map(|(_, b)| match b {
            Block::Tools(s) => Some(s),
            _ => None,
        })
        .flatten()
        .collect();
    let n = steps.len();
    let preview: Vec<(String, String)> = steps
        .iter()
        .skip(n.saturating_sub(PREVIEW_STEPS))
        .map(|s| {
            let dot = match s.state {
                StepState::Error => "err",
                StepState::Waiting => "wait",
                StepState::Running | StepState::Queued => "run",
                _ => "",
            };
            (s.title(), dot.to_string())
        })
        .collect();
    let mut meta = Vec::new();
    match step.state {
        _ if waiting => meta.push("waiting for permission".to_string()),
        StepState::Running | StepState::Queued | StepState::Waiting => {
            meta.push(status.clone().unwrap_or_else(|| uses_label(n)));
        }
        StepState::Done => {
            meta.push(uses_label(n));
            if tokens > 0 {
                meta.push(format!("{} tokens", tokens_label(tokens)));
            }
            if let Some(ms) = elapsed_ms {
                meta.push(elapsed_label(ms / 1000));
            }
        }
        StepState::Interrupted => meta.push(format!("stopped · {}", uses_label(n))),
        StepState::Error => meta.push(format!("ended early · {}", uses_label(n))),
    }
    let meta = meta.join(" · ");
    let error = step
        .result
        .as_ref()
        .filter(|r| r.is_error && step.state != StepState::Interrupted)
        .map(|r| r.content.clone());
    let n_blocks = sub_blocks.len();
    rsx! {
        div { class: if active { "agent-row active" } else { "agent-row" },
            button { class: if active { "muted-line active agent-head" } else { "muted-line agent-head" },
                onclick: move |_| open.set(!open()),
                if active && !waiting { Spinner {} } else if waiting { span { class: "step-dot wait" } } else { Icon { name: "agent", size: 16 } }
                span { class: "agent-kind", "{kind.label()}" }
                span { class: if active && !waiting { "tg-text agent-desc shimmer" } else { "tg-text agent-desc" }, "{description}" }
                span { class: "agent-meta", "{meta}" }
                if let Some(t) = since.filter(|_| active) { Elapsed { since: t } }
                Icon { name: if open() { "chevron-down" } else { "chevron-right" }, size: 14 }
            }
            if active && !open() && !preview.is_empty() {
                div { class: "agent-preview",
                    if n > PREVIEW_STEPS { div { class: "agent-more", "+{n - PREVIEW_STEPS} more" } }
                    for (i, (title, dot)) in preview.into_iter().enumerate() {
                        div { key: "{i}", class: "agent-step",
                            span { class: "step-dot {dot}" }
                            span { class: "agent-step-title", "{title}" }
                        }
                    }
                }
            }
            if open() {
                div { class: "agent-panel",
                    div { class: "agent-brief",
                        div { class: "agent-label", "Task" }
                        div { class: "agent-brief-text", "{prompt}" }
                    }
                    for (i, (key, b)) in sub_blocks.into_iter().enumerate() {
                        match b {
                            Block::Tools(steps) => rsx! { ToolGroup { key: "{key}", steps, since: None, dark } },
                            Block::Text(t) => rsx! {
                                div { key: "{key}", class: if i + 2 >= n_blocks && !active { "agent-report" } else { "agent-text" },
                                    Markdown { text: t, images: String::new(), dark, project: project.clone() }
                                }
                            },
                            Block::Thinking(t) => rsx! { Thinking { key: "{key}", text: t, live: false } },
                            Block::Compacted(c) => rsx! { CompactedDivider { key: "{key}", compaction: c, dark } },
                            _ => rsx! {},
                        }
                    }
                    if let Some(e) = error { div { class: "step-output err", pre { "{e}" } } }
                }
            }
        }
    }
}
