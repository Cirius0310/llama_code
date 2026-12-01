//! The model's questions (AskUserQuestion), shown above the composer: one
//! question at a time with its options, and "Other" for an answer of the user's
//! own. Picking an option of a single-choice question moves on to the next
//! unanswered question; the answers go out once every question has one.

use dioxus::prelude::*;

use super::actions;
use super::icons::Icon;
use super::state::use_app;
use crate::tools::ask::{Question, QuestionReply};

#[component]
pub fn QuestionCard() -> Element {
    let app = use_app();
    let run = app.run.read();
    let Some(q) = run.question.as_ref() else {
        return rsx! {};
    };
    let (id, questions) = (q.id.clone(), q.questions.clone());
    drop(run);
    // Keyed by the call: new questions start with nothing picked.
    rsx! { QuestionForm { key: "{id}", questions } }
}

/// What the user picked for one question.
#[derive(Clone, Default, PartialEq, Debug)]
struct Pick {
    /// Chosen options (indices into the question's options).
    options: Vec<usize>,
    /// "Other" is chosen; its text is `text`.
    other: bool,
    text: String,
    /// Confirmed (a single choice is confirmed by picking it).
    done: bool,
}

impl Pick {
    /// The answer as sent to the model: chosen labels in the question's order,
    /// then the user's own text.
    fn answer(&self, q: &Question) -> String {
        let mut parts: Vec<String> = q
            .options
            .iter()
            .enumerate()
            .filter(|(i, _)| self.options.contains(i))
            .map(|(_, o)| o.label.clone())
            .collect();
        let own = self.text.trim();
        if self.other && !own.is_empty() {
            parts.push(own.to_string());
        }
        parts.join(", ")
    }
}

/// The next question after `from` without a confirmed answer (wrapping around).
fn next_open(picks: &[Pick], from: usize) -> Option<usize> {
    let n = picks.len();
    (1..=n).map(|d| (from + d) % n).find(|&i| !picks[i].done)
}

#[component]
fn QuestionForm(questions: Vec<Question>) -> Element {
    let app = use_app();
    let n = questions.len().max(1);
    let mut tab = use_signal(|| 0usize);
    let mut picks = use_signal(|| vec![Pick::default(); n]);
    // Number keys pick options, so the card takes the focus, unless the user is
    // in the middle of typing a message.
    use_hook(|| {
        document::eval(
            "setTimeout(() => { const a = document.activeElement; \
             if (!a || a === document.body || ((a.id === 'cmp-input') && !a.value)) \
             document.querySelector('.ask-card')?.focus(); }, 30)",
        );
    });
    let Some(cur) = questions.len().checked_sub(1).map(|last| tab().min(last)) else {
        return rsx! {};
    };
    let q = questions[cur].clone();
    let pick = picks.read()[cur].clone();
    let all = questions.clone();
    // Confirm question `i` and move on to the next open one, or send the answers.
    let confirm = move |i: usize| {
        let now = {
            let mut p = picks.write();
            p[i].done = true;
            p.clone()
        };
        match next_open(&now, i) {
            Some(j) => tab.set(j),
            None => {
                let answers = all.iter().zip(&now).map(|(q, p)| p.answer(q)).collect();
                actions::reply_question(app, QuestionReply::Answered(answers));
            }
        }
    };
    let multi = q.multi_select;
    // Pick (single choice: and confirm) or toggle option `k`.
    let choose = {
        let mut confirm = confirm.clone();
        move |k: usize| {
            if multi {
                let mut p = picks.write();
                let o = &mut p[cur].options;
                match o.iter().position(|&x| x == k) {
                    Some(at) => {
                        o.remove(at);
                    }
                    None => o.push(k),
                }
                p[cur].done = false;
            } else {
                {
                    let mut p = picks.write();
                    p[cur].options = vec![k];
                    p[cur].other = false;
                }
                confirm(cur);
            }
        }
    };
    // Confirm the current answer, if there is one (Next / Submit, Enter).
    let confirm_current = {
        let mut confirm = confirm.clone();
        let q = q.clone();
        move || {
            if !picks.read()[cur].answer(&q).is_empty() {
                confirm(cur);
            }
        }
    };
    let can_confirm = !pick.answer(&q).is_empty();
    let last_open = next_open(&picks.read(), cur).is_none_or(|j| j == cur);
    let n_opts = q.options.len();
    let headers: Vec<(String, bool)> = questions
        .iter()
        .zip(picks.read().iter())
        .enumerate()
        .map(|(i, (q, p))| {
            let h = if q.header.trim().is_empty() { format!("Question {}", i + 1) } else { q.header.clone() };
            (h, p.done)
        })
        .collect();
    let other_id = format!("ask-other-{cur}");
    let other_focus = format!("setTimeout(() => document.getElementById('{other_id}')?.focus(), 0)");
    rsx! {
        div { class: "ask-card", tabindex: "0",
            onkeydown: {
                let mut choose = choose.clone();
                let mut confirm_current = confirm_current.clone();
                let other_focus = other_focus.clone();
                move |e: KeyboardEvent| match e.key() {
                    Key::Character(c) => {
                        let Ok(k) = c.parse::<usize>() else { return };
                        if (1..=n_opts).contains(&k) {
                            e.prevent_default();
                            choose(k - 1);
                        } else if k == n_opts + 1 {
                            e.prevent_default();
                            document::eval(&other_focus);
                        }
                    }
                    Key::Enter if multi => {
                        e.prevent_default();
                        confirm_current();
                    }
                    Key::ArrowRight if n > 1 => tab.set((cur + 1) % n),
                    Key::ArrowLeft if n > 1 => tab.set((cur + n - 1) % n),
                    _ => {}
                }
            },
            div { class: "ask-head",
                if n > 1 {
                    div { class: "ask-tabs",
                        for (i, (h, done)) in headers.into_iter().enumerate() {
                            button { key: "{i}", class: if i == cur { "ask-tab active" } else { "ask-tab" }, title: "{h}",
                                onclick: move |_| tab.set(i),
                                if done { Icon { name: "check", size: 13 } }
                                span { "{h}" }
                            }
                        }
                    }
                }
                span { class: "ask-q", "{q.question}" }
            }
            if multi { div { class: "ask-hint", "Choose all that apply" } }
            div { class: "ask-options",
                for (k, o) in q.options.iter().cloned().enumerate() {
                    {
                        let picked = pick.options.contains(&k);
                        let mut choose = choose.clone();
                        rsx! {
                            button { key: "{cur}-{k}", class: if picked { "ask-option picked" } else { "ask-option" },
                                onclick: move |_| choose(k),
                                if multi {
                                    span { class: "ask-check", if picked { Icon { name: "check", size: 12 } } }
                                } else {
                                    // A radio like Claude's; the number keys still choose.
                                    span { class: "ask-radio", title: "{k + 1}" }
                                }
                                span { class: "ask-text",
                                    span { class: "ask-label", "{o.label}" }
                                    if !o.description.is_empty() { span { class: "ask-desc", "{o.description}" } }
                                }
                            }
                        }
                    }
                }
                div { class: if pick.other { "ask-option other picked" } else { "ask-option other" },
                    onclick: move |_| { document::eval(&other_focus); },
                    if multi {
                        span { class: "ask-check",
                            onclick: move |e: MouseEvent| {
                                e.stop_propagation();
                                let mut p = picks.write();
                                p[cur].other = !p[cur].other;
                                p[cur].done = false;
                            },
                            if pick.other { Icon { name: "check", size: 12 } }
                        }
                    } else {
                        span { class: "ask-radio", title: "{n_opts + 1}" }
                    }
                    input { key: "{other_id}", id: "{other_id}", class: "ask-other",
                        placeholder: "Other: type your own answer",
                        initial_value: "{pick.text}",
                        oninput: move |e| {
                            let v = e.value();
                            let typed = !v.trim().is_empty();
                            let mut p = picks.write();
                            // Typing an answer chooses "Other" (in place of a
                            // single choice made before).
                            p[cur].other = typed;
                            if typed && !multi {
                                p[cur].options.clear();
                            }
                            p[cur].text = v;
                            p[cur].done = false;
                        },
                        onkeydown: {
                            let mut confirm_current = confirm_current.clone();
                            move |e: KeyboardEvent| {
                                e.stop_propagation();
                                if e.key() == Key::Enter {
                                    e.prevent_default();
                                    confirm_current();
                                }
                            }
                        },
                    }
                }
            }
            div { class: "ask-actions",
                span { class: "ask-keys", if multi { "Numbers check options · Enter to go on" } else { "Press a number to choose" } }
                button { class: "btn", title: "Tell the model you won't answer",
                    onclick: move |_| actions::reply_question(app, QuestionReply::Dismissed),
                    "Skip"
                }
                button { class: "btn primary", disabled: !can_confirm,
                    onclick: {
                        let mut confirm_current = confirm_current.clone();
                        move |_| confirm_current()
                    },
                    if last_open { "Submit" } else { "Next" }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tools::ask::Choice;

    fn question(multi: bool) -> Question {
        Question {
            question: "Which?".into(),
            header: String::new(),
            options: ["Auth", "Billing", "Search"]
                .into_iter()
                .map(|l| Choice { label: l.into(), description: String::new() })
                .collect(),
            multi_select: multi,
        }
    }

    #[test]
    fn answers_list_choices_in_order_then_own_text() {
        let q = question(true);
        let p = Pick { options: vec![2, 0], other: true, text: "  Export ".into(), done: false };
        assert_eq!(p.answer(&q), "Auth, Search, Export");
        let p = Pick { options: vec![], other: true, text: " ".into(), done: false };
        assert_eq!(p.answer(&q), "", "blank text is no answer");
        let p = Pick { options: vec![1], other: false, text: "ignored".into(), done: false };
        assert_eq!(p.answer(&q), "Billing");
    }

    #[test]
    fn next_open_question_wraps_around() {
        let mk = |done: &[bool]| -> Vec<Pick> {
            done.iter().map(|&d| Pick { done: d, ..Default::default() }).collect()
        };
        assert_eq!(next_open(&mk(&[true, false, false]), 0), Some(1));
        assert_eq!(next_open(&mk(&[false, true, true]), 2), Some(0));
        assert_eq!(next_open(&mk(&[true, true, true]), 1), None);
        assert_eq!(next_open(&mk(&[false]), 0), Some(0), "itself, if still open");
    }
}
