//! ExitPlanMode: in plan mode the model explores, then presents a plan here. The
//! agent loop shows it for approval and waits (`agent::run`); approving switches
//! the permission mode and the model carries the plan out, and "keep planning"
//! sends the user's feedback back. This module reads the call, words the replies
//! and the notes that tell the model plan mode went on or off.

use serde_json::{Value, json};

use super::{Display, ToolOutput};
use crate::agent::permissions::PermissionMode;

pub const NAME: &str = "ExitPlanMode";

/// What the user did with the plan.
#[derive(Debug, Clone, PartialEq)]
pub enum PlanReply {
    /// Approved: carry it out in this permission mode.
    Approve(PermissionMode),
    /// Not approved; what to change, if the user said.
    KeepPlanning(Option<String>),
}

pub fn definition() -> Value {
    super::tool(
        NAME,
        "In plan mode, present your plan to the user for approval once you have explored enough to know what to do. Write the plan in markdown: what you will change (files, functions), in what order, and how you will verify it; concise, but specific enough to follow. The user either approves it (plan mode ends and you carry the plan out) or tells you what to change (revise it and call this again). Only use this in plan mode, and only for work that changes things: answer questions in your reply instead.",
        json!({"type":"object","properties":{
            "plan":{"type":"string","description":"The plan, in markdown"}
        },"required":["plan"]}),
    )
}

/// The plan in a call. The error tells the model what to fix.
pub fn parse(args: &Value) -> Result<String, String> {
    let plan = args
        .get("plan")
        .and_then(Value::as_str)
        .map(str::trim)
        .unwrap_or("");
    if plan.is_empty() {
        return Err(format!("{NAME}: `plan` is missing. Write the plan in markdown in `plan`."));
    }
    Ok(plan.to_string())
}

/// One-line summary of a call: the plan's first line, without markdown marks.
pub fn summary(args: &Value) -> String {
    let plan = parse(args).unwrap_or_default();
    plan.lines()
        .map(|l| l.trim().trim_start_matches(['#', '*', '-', ' ']).trim_end_matches(['*', ':']))
        .find(|l| !l.is_empty())
        .unwrap_or("")
        .to_string()
}

/// How the work goes on in `mode`, for the model.
fn mode_words(mode: PermissionMode) -> &'static str {
    match mode {
        PermissionMode::AcceptEdits => "file edits are applied without asking, and the user approves each command",
        PermissionMode::Bypass => "edits and commands run without asking",
        _ => "the user approves each edit and command",
    }
}

/// The reply for the model once the user approved the plan.
pub fn approved(mode: PermissionMode) -> ToolOutput {
    ToolOutput::ok(format!(
        "The user approved your plan. Plan mode is off: you can make changes now ({}). Carry out the plan, starting with the first step; for several steps, keep a task list with TodoWrite.",
        mode_words(mode)
    ))
    .with_display(Display::Plan { mode: Some(mode.key().to_string()), feedback: None })
}

/// The reply for the model when the user wants to keep planning.
pub fn kept_planning(feedback: Option<String>) -> ToolOutput {
    let feedback = feedback.map(|f| f.trim().to_string()).filter(|f| !f.is_empty());
    let text = match &feedback {
        Some(f) => format!(
            "The user didn't approve the plan and wants to keep planning. Their feedback: {f}\n\nPlan mode is still on: change nothing yet. Revise the plan with this in mind (look into anything it raises first), then call {NAME} again."
        ),
        None => format!(
            "The user didn't approve the plan and wants to keep planning. Plan mode is still on: change nothing yet. Don't call {NAME} again now: end your turn and wait for the user to say what to change."
        ),
    };
    ToolOutput::err(text).with_display(Display::Plan { mode: None, feedback })
}

/// The reply when the model presents a plan outside plan mode.
pub fn not_in_plan_mode() -> ToolOutput {
    ToolOutput::ok("Plan mode is off, so there is no plan to approve: go ahead with the work.")
}

/// Line the transcript shows when the model is told plan mode is on.
pub const ON_SUMMARY: &str = "Plan mode on: the model will propose a plan before changing anything";
/// Line the transcript shows when the model is told plan mode is off.
pub const OFF_SUMMARY: &str = "Plan mode off: the model may make changes again";

/// What the model is told when plan mode goes on.
pub fn on_text() -> String {
    format!(
        "Plan mode is on. The user wants to see and approve a plan before anything changes. Until they approve it, change nothing: no file edits (the app refuses them), and no commands that modify files or state, such as builds that write output, commits or installs. Read files, search the code and the web, run commands that only read (git log, ls, cargo tree; the user approves each command), and ask with AskUserQuestion where a decision is the user's. Then call {NAME} with your plan: what you will change and where, in what order, and how you will verify it. If the user only asked a question, answer it instead."
    )
}

/// What the model is told when plan mode goes off without an approved plan.
pub const OFF_TEXT: &str = "Plan mode is off: the user switched it off. You may edit files and run commands again, with the usual permissions.";

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reads_the_plan() {
        let args = json!({"plan": "  ## Plan: add a cache\n\n1. Edit `src/a.rs`\n"});
        assert_eq!(parse(&args).unwrap(), "## Plan: add a cache\n\n1. Edit `src/a.rs`");
        assert_eq!(summary(&args), "Plan: add a cache");
        assert_eq!(summary(&json!({"plan": "**Steps:**\n- one"})), "Steps");
        assert!(parse(&json!({})).unwrap_err().contains("missing"));
        assert!(parse(&json!({"plan": "  "})).is_err());
    }

    #[test]
    fn words_the_replies() {
        let ok = approved(PermissionMode::AcceptEdits);
        assert!(!ok.is_error);
        assert!(ok.content.contains("approved your plan") && ok.content.contains("without asking"), "{}", ok.content);
        assert_eq!(ok.display, Some(Display::Plan { mode: Some("accept_edits".into()), feedback: None }));
        let no = kept_planning(Some("  Also add a README. ".into()));
        assert!(no.is_error);
        assert!(no.content.contains("Their feedback: Also add a README.\n"), "{}", no.content);
        assert_eq!(no.display, Some(Display::Plan { mode: None, feedback: Some("Also add a README.".into()) }));
        let quiet = kept_planning(Some(" ".into()));
        assert!(quiet.content.contains("end your turn"), "{}", quiet.content);
        assert_eq!(quiet.display, Some(Display::Plan { mode: None, feedback: None }));
    }
}
