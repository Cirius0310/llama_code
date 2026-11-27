//! Plans the model presents in plan mode (ExitPlanMode): the plan itself in the
//! transcript (`PlanRow`), and above the composer the choice to carry it out,
//! in which permission mode, or to keep planning with feedback (`PlanCard`).

use std::path::PathBuf;

use dioxus::prelude::*;

use super::actions;
use super::blocks::{Step, StepState};
use super::icons::Icon;
use super::markdown::to_html_in;
use super::state::{use_app, use_core};
use crate::agent::permissions::PermissionMode;
use crate::tools::Display;
use crate::tools::plan::{self, PlanReply};

#[component]
pub fn PlanCard() -> Element {
    let app = use_app();
    let run = app.run.read();
    let Some(p) = run.plan.as_ref() else {
        return rsx! {};
    };
    let id = p.id.clone();
    drop(run);
    // Keyed by the call: a revised plan starts with no feedback typed.
    rsx! { PlanForm { key: "{id}" } }
}

/// The ways to approve a plan: the mode it is carried out in, with a label and
/// a hint. Bypass only for a user who was in it before plan mode.
fn approve_options(before: Option<PermissionMode>) -> Vec<(PermissionMode, &'static str, &'static str)> {
    let mut v = Vec::new();
    if before == Some(PermissionMode::Bypass) {
        v.push((PermissionMode::Bypass, "Yes, and bypass permissions", "Run everything without asking"));
    }
    v.push((PermissionMode::AcceptEdits, "Yes, and accept edits", "Edit files without asking; ask before commands"));
    v.push((PermissionMode::Ask, "Yes, and manually approve edits", "Ask before each edit and command"));
    v
}

/// How an approved plan goes on, for the transcript.
fn approved_label(mode: &str) -> &'static str {
    match PermissionMode::from_key(mode) {
        PermissionMode::AcceptEdits => "Approved · accept edits",
        PermissionMode::Bypass => "Approved · bypass permissions",
        _ => "Approved · manually approve edits",
    }
}

#[component]
fn PlanForm() -> Element {
    let app = use_app();
    let core = use_core();
    let mut feedback = use_signal(String::new);
    // Number keys choose, so the card takes the focus, unless the user is in
    // the middle of typing a message.
    use_hook(|| {
        document::eval(
            "setTimeout(() => { const a = document.activeElement; \
             if (!a || a === document.body || ((a.id === 'cmp-input') && !a.value)) \
             document.querySelector('.plan-card')?.focus(); }, 30)",
        );
    });
    let options = approve_options(app.config.read().mode_before_plan);
    let n = options.len();
    let approve = {
        let core = core.clone();
        move |m: PermissionMode| actions::reply_plan(app, &core, PlanReply::Approve(m))
    };
    let keep_planning = move || {
        let f = feedback.peek().trim().to_string();
        actions::reply_plan(app, &core, PlanReply::KeepPlanning((!f.is_empty()).then_some(f)));
    };
    let focus_feedback = "setTimeout(() => document.getElementById('plan-feedback')?.focus(), 0)";
    let modes: Vec<PermissionMode> = options.iter().map(|o| o.0).collect();
    rsx! {
        div { class: "ask-card plan-card", tabindex: "0",
            onkeydown: {
                let approve = approve.clone();
                move |e: KeyboardEvent| {
                    let Key::Character(c) = e.key() else { return };
                    let Ok(k) = c.parse::<usize>() else { return };
                    if (1..=n).contains(&k) {
                        e.prevent_default();
                        approve(modes[k - 1]);
                    } else if k == n + 1 {
                        e.prevent_default();
                        document::eval(focus_feedback);
                    }
                }
            },
            div { class: "ask-head",
                Icon { name: "plan", size: 17 }
                span { class: "ask-q", "Would you like to proceed?" }
            }
            div { class: "ask-hint", "Approving the plan above ends plan mode, and the model carries it out." }
            div { class: "ask-options",
                for (k, (m, label, hint)) in options.into_iter().enumerate() {
                    {
                        let approve = approve.clone();
                        rsx! {
                            button { key: "{m.key()}", class: "ask-option", "data-mode": m.key(),
                                onclick: move |_| approve(m),
                                span { class: "ask-num", "{k + 1}" }
                                span { class: "ask-text",
                                    span { class: "ask-label", "{label}" }
                                    span { class: "ask-desc", "{hint}" }
                                }
                            }
                        }
                    }
                }
                div { class: if feedback.read().trim().is_empty() { "ask-option other" } else { "ask-option other picked" },
                    onclick: move |_| { document::eval(focus_feedback); },
                    span { class: "ask-num", "{n + 1}" }
                    input { id: "plan-feedback", class: "ask-other",
                        placeholder: "No, keep planning: tell the model what to change",
                        oninput: move |e| feedback.set(e.value()),
                        onkeydown: {
                            let keep_planning = keep_planning.clone();
                            move |e: KeyboardEvent| {
                                e.stop_propagation();
                                if e.key() == Key::Enter {
                                    e.prevent_default();
                                    keep_planning();
                                }
                            }
                        },
                    }
                }
            }
            div { class: "ask-actions",
                span { class: "ask-keys", "Press a number to choose" }
                button { class: "btn ghost", title: "Don't approve; the model goes on planning",
                    onclick: {
                        let keep_planning = keep_planning.clone();
                        move |_| keep_planning()
                    },
                    "Keep planning"
                }
            }
        }
    }
}

/// A plan the model presented, with what became of it. The plan is open while
/// it waits and once approved; plans that weren't approved fold to their head.
#[component]
pub fn PlanRow(step: Step, dark: bool, project: PathBuf) -> Element {
    let text = plan::parse(&step.args).unwrap_or_default();
    let (mode, feedback) = match step.result.as_ref().and_then(|r| r.display.clone()) {
        Some(Display::Plan { mode, feedback }) => (mode, feedback),
        _ => (None, None),
    };
    let failed = step.state == StepState::Error && text.is_empty();
    let (dot, status) = match step.state {
        StepState::Waiting | StepState::Running | StepState::Queued => ("wait", "Waiting for your approval".to_string()),
        StepState::Done => match &mode {
            Some(m) => ("ok", approved_label(m).to_string()),
            None => ("", String::new()),
        },
        StepState::Interrupted => ("off", "Stopped".to_string()),
        StepState::Error if failed => ("err", "Couldn't present the plan".to_string()),
        StepState::Error => ("off", "Not approved · kept planning".to_string()),
    };
    // Follows the plan's state (a plan folds once it's turned down) until the
    // user opens or folds it.
    let mut toggled = use_signal(|| None::<bool>);
    let error = failed.then(|| step.result.as_ref().map(|r| r.content.clone()).unwrap_or_default());
    let html = to_html_in(&text, dark, Some(&project));
    let is_open = toggled().unwrap_or(dot != "off") && !text.is_empty();
    rsx! {
        div { class: "plan-row",
            div { class: if is_open { "plan-box open" } else { "plan-box" },
                button { class: "plan-head", title: if is_open { "Fold the plan" } else { "Show the plan" },
                    onclick: move |_| toggled.set(Some(!is_open)),
                    Icon { name: "plan", size: 16 }
                    span { class: "plan-title", "Plan" }
                    span { class: "plan-status {dot}",
                        match dot {
                            "ok" => rsx! { Icon { name: "check", size: 14 } },
                            "" => rsx! {},
                            d => rsx! { span { class: "step-dot {d}" } },
                        }
                        span { "{status}" }
                    }
                    span { class: if is_open { "plan-chevron open" } else { "plan-chevron" }, Icon { name: "chevron-down", size: 15 } }
                }
                if is_open {
                    div { class: "plan-body md", dangerous_inner_html: "{html}" }
                }
            }
            if let Some(f) = feedback {
                div { class: "ask-pairs",
                    div { class: "ask-pair", span { class: "ask-pair-q", "Keep planning" } span { class: "ask-pair-a", "{f}" } }
                }
            }
            if let Some(e) = error { div { class: "step-output err", pre { "{e}" } } }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bypass_is_offered_only_to_who_used_it() {
        let modes = |b| approve_options(b).into_iter().map(|o| o.0).collect::<Vec<_>>();
        assert_eq!(modes(None), [PermissionMode::AcceptEdits, PermissionMode::Ask]);
        assert_eq!(modes(Some(PermissionMode::Ask)), [PermissionMode::AcceptEdits, PermissionMode::Ask]);
        assert_eq!(
            modes(Some(PermissionMode::Bypass)),
            [PermissionMode::Bypass, PermissionMode::AcceptEdits, PermissionMode::Ask]
        );
        assert_eq!(approved_label("accept_edits"), "Approved · accept edits");
        assert_eq!(approved_label("ask"), "Approved · manually approve edits");
    }
}
