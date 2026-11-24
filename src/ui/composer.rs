//! Message input bar, queued messages, model / mode menus, context ring.

use std::path::PathBuf;

use dioxus::prelude::*;

use super::actions;
use super::icons::Icon;
use super::state::{ServerStatus, View, use_app, use_core};
use super::widgets::{MenuHeading, MenuItem, MenuSeparator, Popover, set_input_value};
use crate::agent::permissions::PermissionMode;
use crate::llama::server::model_alias;
use crate::models::download::{self, human_size};

/// Split "Qwen3-4B-Instruct-2507-Q4_K_M" into ("Qwen3-4B-Instruct-2507", "Q4_K_M").
pub fn split_quant(stem: &str) -> (String, String) {
    let re =
        regex::Regex::new(r"(?i)[-_.]((?:UD-)?(?:I?Q\d[\w]*|BF16|F16|F32|MXFP4\w*))$").unwrap();
    match re.captures(stem) {
        Some(c) => {
            let m = c.get(0).unwrap();
            (stem[..m.start()].to_string(), c[1].to_string())
        }
        None => (stem.to_string(), String::new()),
    }
}

fn mode_short(m: PermissionMode) -> &'static str {
    match m {
        PermissionMode::Ask => "Ask",
        PermissionMode::AcceptEdits => "Accept edits",
        PermissionMode::Plan => "Plan",
        PermissionMode::Bypass => "Bypass",
    }
}

fn mode_hint(m: PermissionMode) -> &'static str {
    match m {
        PermissionMode::Ask => "Ask before edits and commands",
        PermissionMode::AcceptEdits => "Edit files without asking",
        PermissionMode::Plan => "Read-only exploration",
        PermissionMode::Bypass => "Run everything without asking",
    }
}

#[component]
pub fn Composer() -> Element {
    let mut app = use_app();
    let core = use_core();
    let mut text = use_signal(String::new);
    let running = app.run.read().running;
    let queue = app.queue.read().clone();
    let core_a = core.clone();
    let core_b = core.clone();
    let rows = text.read().lines().count().clamp(1, 12);
    let can_send = !text.read().trim().is_empty();

    let mut submit = move |core: std::sync::Arc<super::state::Core>| {
        let t = text();
        if t.trim().is_empty() {
            return;
        }
        text.set(String::new());
        set_input_value("cmp-input", "");
        if app.run.read().running {
            app.queue.write().push(t);
        } else {
            actions::submit(app, core, t);
        }
    };
    let typed = text.read().trim().to_string();
    let slash_hits: Vec<(&str, &str)> = if typed.starts_with('/') && !typed.contains(' ') {
        actions::COMMANDS
            .iter()
            .copied()
            .filter(|(c, _)| c.starts_with(typed.as_str()))
            .collect()
    } else {
        Vec::new()
    };
    let core_c = core.clone();

    rsx! {
        div { class: "composer-wrap",
            if !slash_hits.is_empty() {
                div { class: "slash-menu",
                    for (cmd, desc) in slash_hits.into_iter() {
                        {
                            let core = core_c.clone();
                            rsx! {
                                button { key: "{cmd}", class: "slash-item",
                                    onclick: move |_| {
                                        text.set(String::new());
                                        set_input_value("cmp-input", "");
                                        if app.run.read().running {
                                            app.queue.write().push(cmd.to_string());
                                        } else {
                                            actions::submit(app, core.clone(), cmd.to_string());
                                        }
                                    },
                                    span { class: "slash-cmd", "{cmd}" }
                                    span { class: "slash-desc", "{desc}" }
                                }
                            }
                        }
                    }
                }
            }
            if !queue.is_empty() {
                div { class: "queued",
                    for (i, q) in queue.into_iter().enumerate() {
                        div { key: "{i}", class: "queued-item",
                            span { class: "queued-label", "Queued" }
                            span { class: "queued-text", "{q}" }
                            button { class: "queued-x", title: "Remove",
                                onclick: move |_| { if i < app.queue.read().len() { app.queue.write().remove(i); } },
                                Icon { name: "close", size: 13 }
                            }
                        }
                    }
                }
            }
            div { class: "composer",
                Popover { id: "attach-menu", placement: "above-left",
                    trigger: rsx! { button { class: "cmp-icon", title: "Add", Icon { name: "plus", size: 20 } } },
                    MenuItem { label: "Mention a file…", icon: "file", onclick: move |_| {
                        let project = app.session.read().project.clone();
                        spawn(async move {
                            if let Some(f) = rfd::AsyncFileDialog::new().set_directory(&project).pick_file().await {
                                let p = f.path().to_path_buf();
                                let shown = p.strip_prefix(&project).map(|r| r.to_path_buf()).unwrap_or(p);
                                let cur = text();
                                let sep = if cur.is_empty() || cur.ends_with(' ') { "" } else { " " };
                                let v = format!("{cur}{sep}@{} ", shown.display());
                                set_input_value("cmp-input", &v);
                                text.set(v);
                            }
                        });
                    } }
                    MenuItem { label: "Change project folder…", icon: "folder", onclick: move |_| actions::pick_project(app) }
                }
                textarea {
                    class: "cmp-input",
                    rows: "{rows}",
                    placeholder: if running { "Enter to queue" } else { "Describe a task or ask a question" },
                    id: "cmp-input",
                    autofocus: true,
                    oninput: move |e| text.set(e.value()),
                    onkeydown: move |e: KeyboardEvent| {
                        if e.key() == Key::Enter && !e.modifiers().shift() {
                            e.prevent_default();
                            submit(core_a.clone());
                        }
                    },
                }
                if running {
                    button { class: "cmp-icon stop", title: "Stop", onclick: move |_| actions::stop(app), Icon { name: "stop", size: 18 } }
                } else {
                    button { class: if can_send { "cmp-send ready" } else { "cmp-send" }, title: "Send", disabled: !can_send,
                        onclick: move |_| submit(core_b.clone()),
                        Icon { name: "arrow-up", size: 18 }
                    }
                }
            }
            div { class: "cmp-meta",
                ModelMenu {}
                ModeMenu {}
                ContextRing {}
            }
        }
    }
}

#[component]
fn ModelMenu() -> Element {
    let app = use_app();
    let rev = app.models_rev;
    let models = use_memo(move || {
        let _ = rev.read();
        download::local_models()
    });
    let current = app.config.read().model_path.clone();
    let (name, quant) = current
        .as_ref()
        .map(|p| split_quant(&model_alias(p)))
        .unwrap_or_else(|| ("Choose a model".into(), String::new()));
    let mut view = app.view;
    rsx! {
        Popover { id: "model-menu", placement: "above-right",
            trigger: rsx! {
                button { class: "meta-btn",
                    span { "{name}" }
                    if !quant.is_empty() { span { class: "meta-dim", "{quant}" } }
                }
            },
            MenuHeading { label: "Models on this computer" }
            for m in models.read().iter().cloned() {
                {
                    let (n, q) = split_quant(&m.name);
                    let path: PathBuf = m.path.clone();
                    let checked = current.as_ref() == Some(&m.path);
                    rsx! {
                        MenuItem { key: "{m.path.display()}", label: "{n}", hint: format!("{q}  {}", human_size(m.size)), checked,
                            onclick: move |_| actions::select_model(app, path.clone()) }
                    }
                }
            }
            MenuSeparator {}
            MenuItem { label: "Manage models…", icon: "box", onclick: move |_| view.set(View::Models) }
        }
    }
}

#[component]
fn ModeMenu() -> Element {
    let app = use_app();
    let core = use_core();
    let mode = app.config.read().permission_mode;
    rsx! {
        Popover { id: "mode-menu", placement: "above-right",
            trigger: rsx! { button { class: "meta-btn mode-{mode.key()}", "{mode_short(mode)}" } },
            MenuHeading { label: "Permissions" }
            for m in PermissionMode::ALL {
                {
                    let core = core.clone();
                    rsx! {
                        MenuItem { key: "{m.key()}", label: "{mode_short(m)}", hint: mode_hint(m), checked: m == mode,
                            onclick: move |_| {
                                let mut config = app.config;
                                *core.mode.lock().unwrap() = m;
                                config.write().permission_mode = m;
                                app.save_config();
                            }
                        }
                    }
                }
            }
        }
    }
}

#[component]
fn ContextRing() -> Element {
    let app = use_app();
    let usage = app.session.read().last_usage;
    let n_ctx = match &*app.server.read() {
        ServerStatus::Ready { n_ctx: Some(n), .. } => *n,
        _ => app.config.read().ctx_size as u64,
    };
    let running = app.run.read().running;
    let used = usage
        .map(|u| u.prompt_tokens + u.completion_tokens)
        .unwrap_or(0);
    let frac = (used as f64 / n_ctx.max(1) as f64).min(1.0);
    let r = 7.0;
    let circ = 2.0 * std::f64::consts::PI * r;
    let dash = circ * frac;
    let color = if frac > 0.85 {
        "var(--red)"
    } else {
        "var(--blue)"
    };
    let title = format!("Context: {used} / {n_ctx} tokens ({:.0}%)", frac * 100.0);
    let core = use_core();
    let compactions = app.session.read().compactions.len();
    let k = |n: u64| {
        if n >= 1000 {
            format!("{:.1}k", n as f64 / 1000.0)
        } else {
            n.to_string()
        }
    };
    let label = format!("{} of {} tokens ({:.0}%)", k(used), k(n_ctx), frac * 100.0);
    let auto_at = k((n_ctx as f64 * crate::agent::compact::COMPACT_AT) as u64);
    rsx! {
        Popover { id: "ctx-menu", placement: "above-right",
            trigger: rsx! {
                button { class: if running { "ctx-ring spinning" } else { "ctx-ring" }, title: "{title}",
                    svg { width: "18", height: "18", view_box: "0 0 18 18",
                        circle { cx: "9", cy: "9", r: "{r}", fill: "none", stroke: "var(--ring-track)", stroke_width: "2" }
                        circle { cx: "9", cy: "9", r: "{r}", fill: "none", stroke: "{color}", stroke_width: "2",
                            stroke_dasharray: "{dash} {circ}", stroke_linecap: "round", transform: "rotate(-90 9 9)" }
                    }
                }
            },
            MenuHeading { label: "Context" }
            div { class: "menu-note", "{label}" }
            div { class: "menu-note muted", "Compacts automatically at {auto_at} tokens" }
            if compactions > 0 {
                div { class: "menu-note muted", "Compacted {compactions} time(s) this session" }
            }
            MenuSeparator {}
            MenuItem { label: "Compact now", hint: "/compact",
                onclick: move |_| actions::compact_now(app, core.clone()) }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::split_quant;

    #[test]
    fn splits_quant_suffix() {
        assert_eq!(
            split_quant("Qwen3-4B-Instruct-2507-Q4_K_M"),
            ("Qwen3-4B-Instruct-2507".into(), "Q4_K_M".into())
        );
        assert_eq!(
            split_quant("model-UD-Q4_K_XL"),
            ("model".into(), "UD-Q4_K_XL".into())
        );
        assert_eq!(
            split_quant("gpt-oss-20b-F16"),
            ("gpt-oss-20b".into(), "F16".into())
        );
        assert_eq!(split_quant("plain"), ("plain".into(), String::new()));
    }
}
