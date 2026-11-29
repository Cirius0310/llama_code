//! Agent: the model hands a task to a subagent, a helper that starts with a fresh
//! context, works through its own tool calls and returns only a report, so
//! searches and reads that would fill the main context stay out of it. The run
//! itself is `agent::subagent`; this module reads the call, says which tools each
//! kind may use, and words the subagent's brief and its report.
//!
//! A subagent gets the main agent's system prompt, tool list and effort unchanged
//! (llama-server then reuses the main conversation's cached start), so tools it
//! may not use are refused when called rather than left out of the list.

use std::collections::HashMap;

use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use super::ToolOutput;
use crate::llama::client::ChatMessage;

pub const NAME: &str = "Agent";

/// The report the main agent gets is cut here (~3.5k tokens).
pub const MAX_REPORT_CHARS: usize = 12_000;

/// Thinking budget per step of an Explore subagent: its steps are mostly
/// deciding what to search or read next.
pub const EXPLORE_THINKING_BUDGET: u32 = 4096;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SubKind {
    /// Read-only: finds things and reports.
    Explore,
    /// Every tool the main agent has (except the ones only it can use).
    General,
}

impl SubKind {
    pub fn parse(s: &str) -> Option<SubKind> {
        match s.trim().to_lowercase().as_str() {
            "explore" => Some(SubKind::Explore),
            "general" | "general-purpose" | "general_purpose" => Some(SubKind::General),
            _ => None,
        }
    }

    pub fn label(&self) -> &'static str {
        match self {
            SubKind::Explore => "Explore",
            SubKind::General => "General",
        }
    }

    /// Why a subagent of this kind may not use `tool`; `None` if it may.
    pub fn refusal(&self, tool: &str) -> Option<String> {
        Some(match tool {
            NAME => "Subagents can't start other subagents. Do this part of the task yourself.".into(),
            super::ask::NAME => "Subagents can't ask the user anything. Decide for yourself, or name the open question in your report.".into(),
            super::plan::NAME => "Subagents don't present plans for approval. Put your proposal in your report.".into(),
            "Write" | "Edit" if *self == SubKind::Explore => {
                "This Explore subagent is read-only and can't change files. Say in your report what should change instead.".into()
            }
            super::image::NAME if *self == SubKind::Explore => {
                "This Explore subagent is read-only and can't make images. Say in your report what image is needed instead.".into()
            }
            _ => return None,
        })
    }
}

/// Who a run works for: the user, or the main agent as one of its subagents.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Role {
    #[default]
    Main,
    Sub(SubKind),
}

impl Role {
    /// Why this run may not use `tool`; `None` if it may.
    pub fn refusal(&self, tool: &str) -> Option<String> {
        match self {
            Role::Main => None,
            Role::Sub(k) => k.refusal(tool),
        }
    }
}

pub fn definition() -> Value {
    super::tool(
        NAME,
        "Hand a task to a subagent: a helper that starts with an empty context, works with its own tool calls and returns only its report, so its searching and reading doesn't fill your context. Use it first for questions that span several files (how does X work, where is Y handled, what uses Z) instead of reading them yourself. Types: `explore` (read-only: finds code, explains how something works, answers questions about the project or the web) and `general` (can also edit files and run commands, for a self-contained task). The subagent knows nothing of this conversation: write a complete brief with the goal, what you already know (paths, names) and what the report should contain. Subagents run one at a time. Don't use one for a file you can read directly or a single search.",
        json!({"type":"object","properties":{
            "description":{"type":"string","description":"A short title for the task (3-6 words)"},
            "prompt":{"type":"string","description":"The complete brief for the subagent"},
            "subagent_type":{"type":"string","enum":["explore","general"],"description":"explore (read-only) or general"}
        },"required":["description","prompt","subagent_type"]}),
    )
}

/// A call, read: the kind, its short title and the brief.
#[derive(Debug, Clone, PartialEq)]
pub struct Call {
    pub kind: SubKind,
    pub description: String,
    pub prompt: String,
}

/// Read a call. The error tells the model what to fix.
pub fn parse(args: &Value) -> Result<Call, String> {
    let s = |k: &str| args.get(k).and_then(Value::as_str).map(str::trim).unwrap_or("");
    let prompt = s("prompt");
    if prompt.is_empty() {
        return Err(format!("{NAME}: `prompt` is missing. Write the complete brief for the subagent in `prompt`."));
    }
    let kind = match s("subagent_type") {
        "" => SubKind::General,
        t => SubKind::parse(t).ok_or_else(|| {
            format!("{NAME}: unknown subagent_type `{t}`. Use `explore` (read-only) or `general`.")
        })?,
    };
    let description = match s("description") {
        "" => prompt.lines().next().unwrap_or("").chars().take(60).collect(),
        d => d.to_string(),
    };
    Ok(Call { kind, description, prompt: prompt.to_string() })
}

/// The subagent's first message: what it is and how to report, then the task.
pub fn brief(call: &Call) -> String {
    let (who, rules) = match call.kind {
        SubKind::Explore => (
            "an Explore subagent: you find things and report, without changing anything",
            "- You are read-only: Write and Edit are refused, and the commands you run must not change anything (no builds that write files, no installs, no git commits).\n\
- Be quick: search with Grep and Glob, read only the parts of files you need, and stop once you can answer.\n",
        ),
        SubKind::General => (
            "a general-purpose subagent: you carry out the task below on your own",
            "- Make the changes the task asks for and verify them (build, run tests) where you can.\n",
        ),
    };
    format!(
        "<subagent>\n\
You are working as {who}, for the main agent, which gave you the task below. The user doesn't see this conversation: only your final reply goes back to the main agent, as your report.\n\
- Work on your own until the task is done. You can't ask anyone: AskUserQuestion, ExitPlanMode and Agent are not available to you.\n\
{rules}\
- When you are done, reply with your report and no tool calls. Keep it short (under 400 words unless the task asks for more): what you found or did, with file paths and line numbers, and anything left open.\n\
</subagent>\n\n\
Task: {}\n\n{}",
        call.description, call.prompt
    )
}

/// The report for the main agent from the subagent's conversation: its last
/// reply, cut to [`MAX_REPORT_CHARS`]. `None` when it ended without one.
pub fn report(messages: &[ChatMessage]) -> Option<String> {
    let last = messages.last().filter(|m| {
        m.role == "assistant" && !m.is_cut_off() && m.tool_calls.as_ref().is_none_or(|c| c.is_empty())
    })?;
    let text = last.content.as_deref().map(str::trim).filter(|t| !t.is_empty())?;
    Some(cut(text))
}

fn cut(text: &str) -> String {
    if text.chars().count() <= MAX_REPORT_CHARS {
        return text.to_string();
    }
    let kept: String = text.chars().take(MAX_REPORT_CHARS).collect();
    format!("{kept}\n\n[Report cut off at {MAX_REPORT_CHARS} characters.]")
}

/// What a subagent that ended without a report did, so the main agent can
/// carry on from there: `why` it ended, then its last tool calls.
pub fn unfinished(why: &str, messages: &[ChatMessage], results: &HashMap<String, ToolOutput>) -> String {
    let calls: Vec<String> = messages
        .iter()
        .flat_map(|m| m.tool_calls.iter().flatten())
        .map(|c| {
            let args = super::parse_args(&c.function.arguments).unwrap_or(Value::Null);
            let failed = results.get(&c.id).is_some_and(|r| r.is_error);
            format!(
                "- {} {}{}",
                c.function.name,
                super::summarize(&c.function.name, &args, None),
                if failed { " (failed)" } else { "" }
            )
        })
        .collect();
    let mut out = format!("The subagent {why} before writing its report.");
    if calls.is_empty() {
        out.push_str(" It made no tool calls.");
    } else {
        let skip = calls.len().saturating_sub(30);
        out.push_str(&format!(" Its tool calls ({}):\n", calls.len()));
        if skip > 0 {
            out.push_str(&format!("- … {skip} earlier ones\n"));
        }
        out.push_str(&calls[skip..].join("\n"));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::llama::client::{FunctionCall, ToolCall};

    #[test]
    fn reads_calls_and_says_what_to_fix() {
        let c = parse(&json!({"description":"Find the parser","prompt":"Where is X parsed?","subagent_type":"explore"})).unwrap();
        assert_eq!(c.kind, SubKind::Explore);
        assert_eq!(c.description, "Find the parser");
        let c = parse(&json!({"prompt":"Fix the test\nmore","subagent_type":"general-purpose"})).unwrap();
        assert_eq!((c.kind, c.description.as_str()), (SubKind::General, "Fix the test"));
        assert!(parse(&json!({"subagent_type":"explore"})).unwrap_err().contains("`prompt` is missing"));
        assert!(parse(&json!({"prompt":"x","subagent_type":"planner"})).unwrap_err().contains("unknown subagent_type"));
        let b = brief(&parse(&json!({"description":"Find it","prompt":"Look for X.","subagent_type":"explore"})).unwrap());
        assert!(b.starts_with("<subagent>") && b.ends_with("Task: Find it\n\nLook for X."), "{b}");
        assert!(b.contains("read-only"));
    }

    #[test]
    fn tools_each_kind_may_not_use() {
        for kind in [SubKind::Explore, SubKind::General] {
            for t in [NAME, super::super::ask::NAME, super::super::plan::NAME] {
                assert!(kind.refusal(t).is_some(), "{kind:?} {t}");
            }
            for t in ["Read", "Grep", "Glob", "LS", "Bash", "WebFetch", "WebSearch", "TodoWrite", "History"] {
                assert_eq!(kind.refusal(t), None, "{kind:?} {t}");
            }
        }
        assert!(SubKind::Explore.refusal("Edit").unwrap().contains("read-only"));
        assert!(SubKind::Explore.refusal("Write").is_some());
        assert_eq!(SubKind::General.refusal("Edit"), None);
        assert_eq!(Role::Main.refusal(NAME), None);
        assert!(Role::Sub(SubKind::General).refusal(NAME).is_some());
    }

    #[test]
    fn report_is_the_last_reply_cut_to_size() {
        let reply = |t: &str| ChatMessage { role: "assistant".into(), content: Some(t.into()), ..Default::default() };
        assert_eq!(report(&[ChatMessage::user("task"), reply("  Found it at a.rs:3. ")]).as_deref(), Some("Found it at a.rs:3."));
        let long = "x".repeat(MAX_REPORT_CHARS + 50);
        let r = report(&[reply(&long)]).unwrap();
        assert!(r.ends_with("[Report cut off at 12000 characters.]") && r.chars().count() < long.len() + 60);
        // Ended on a tool call, a cut-off reply or nothing.
        let mut call = reply("");
        call.tool_calls = Some(vec![ToolCall {
            id: "c1".into(),
            kind: "function".into(),
            function: FunctionCall { name: "Grep".into(), arguments: r#"{"pattern":"fn parse"}"#.into() },
        }]);
        assert_eq!(report(&[call.clone()]), None);
        let mut cut_off = reply("half a thou");
        cut_off.kind = Some(crate::llama::client::CUT_OFF.into());
        assert_eq!(report(&[cut_off]), None);
        assert_eq!(report(&[reply("   ")]), None);

        let mut results = HashMap::new();
        results.insert("c1".to_string(), ToolOutput::err("bad regex"));
        let u = unfinished("was stopped", &[ChatMessage::user("task"), call], &results);
        assert_eq!(u, "The subagent was stopped before writing its report. Its tool calls (1):\n- Grep fn parse (failed)");
    }
}
