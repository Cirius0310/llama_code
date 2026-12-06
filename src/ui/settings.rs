//! Settings dialog (modal), laid out like the Claude desktop settings:
//! search + section list on the left, rows of title / description / control on the right.

use dioxus::core::spawn_forever;
use dioxus::prelude::*;

use super::actions;
use super::composer::effort_label;
use super::icons::Icon;
use super::state::{AppState, ServerStatus, View, use_app, use_core};
use crate::agent::permissions::{PermissionMode, rule_label};
use crate::config::{
    AUTO_CTX_MIN, BrowserMode, KV_CACHE_TYPES, LlamaFrom, ModelSource, Sampling, model_key,
    recommended_sampling, recommended_sampling_no_thinking,
};
use crate::llama::build::{self, short};
use crate::models::download::find_mmproj;
use crate::models::gguf;
use crate::tools::{chrome, extension};
use super::transcript::CopyButton;

pub const SECTIONS: &[(&str, &str, &str)] = &[
    ("general", "General", "settings"),
    ("model", "Model", "box"),
    ("sampling", "Sampling", "list"),
    ("llama", "llama.cpp", "server"),
    ("strata", "Strata", "layers"),
    ("web", "Web", "globe"),
    ("images", "Images", "image"),
    ("permissions", "Permissions", "shield"),
    ("system", "System", "laptop"),
];

pub fn open(app: AppState, section: &'static str) {
    let mut s = app.settings;
    s.set(Some(section));
}

#[component]
pub fn SettingsDialog() -> Element {
    let app = use_app();
    let mut settings = app.settings;
    let Some(section) = *settings.read() else {
        return rsx! {};
    };
    let mut query = use_signal(String::new);
    let q = query.read().trim().to_lowercase();
    let searching = !q.is_empty();
    // llama.cpp's settings (build, server) don't apply to OpenRouter.
    let local = app.config.read().model_source == ModelSource::Local;
    let sections = SECTIONS.iter().copied().filter(move |(k, _, _)| local || *k != "llama");
    rsx! {
        div { class: "modal-backdrop", onclick: move |_| settings.set(None),
            div { class: "modal settings-modal", onclick: move |e: MouseEvent| e.stop_propagation(),
                onkeydown: move |e: KeyboardEvent| if e.key() == Key::Escape { settings.set(None) },
                div { class: "modal-head",
                    span { class: "modal-title", "Settings" }
                    button { class: "tb-btn small", title: "Close", onclick: move |_| settings.set(None), Icon { name: "close", size: 18 } }
                }
                div { class: "modal-body",
                    nav { class: "settings-nav",
                        div { class: "settings-search",
                            Icon { name: "search", size: 16 }
                            input { placeholder: "Search", id: "settings-search",
                                oninput: move |e| query.set(e.value()) }
                        }
                        for (key, label, icon) in sections {
                            button { key: "{key}",
                                class: if !searching && section == key { "settings-nav-item active" } else { "settings-nav-item" },
                                onclick: move |_| { query.set(String::new()); super::widgets::set_input_value("settings-search", ""); settings.set(Some(key)); },
                                Icon { name: icon, size: 17 }
                                span { "{label}" }
                            }
                        }
                    }
                    div { class: "settings-content",
                        if searching || section == "general" { GeneralSection { q: q.clone() } }
                        if searching || section == "model" { ModelSection { q: q.clone() } }
                        if searching || section == "sampling" { SamplingSection { q: q.clone() } }
                        if local && (searching || section == "llama") { LlamaSection { q: q.clone() } }
                        if searching || section == "strata" { StrataSection { q: q.clone() } }
                        if searching || section == "web" { WebSection { q: q.clone() } }
                        if searching || section == "images" { ImagesSection { q: q.clone() } }
                        if searching || section == "permissions" { PermissionsSection { q: q.clone() } }
                        if searching || section == "system" { SystemSection { q: q.clone() } }
                    }
                }
            }
        }
    }
}

fn matches(q: &str, title: &str, desc: &str) -> bool {
    q.is_empty() || title.to_lowercase().contains(q) || desc.to_lowercase().contains(q)
}

/// One settings row: title + description on the left, control on the right.
#[component]
fn Row(title: String, #[props(default)] desc: String, q: String, children: Element) -> Element {
    if !matches(&q, &title, &desc) {
        return rsx! {};
    }
    rsx! {
        div { class: "set-row",
            div { class: "set-text",
                div { class: "set-title", "{title}" }
                if !desc.is_empty() { div { class: "set-desc", "{desc}" } }
            }
            div { class: "set-control", {children} }
        }
    }
}

#[component]
fn Heading(title: String, q: String) -> Element {
    if !q.is_empty() {
        return rsx! {};
    }
    rsx! { h2 { class: "set-heading", "{title}" } }
}

#[component]
pub fn Toggle(on: bool, onchange: EventHandler<bool>, #[props(default)] id: String, #[props(default)] disabled: bool) -> Element {
    rsx! {
        button { class: if on { "toggle on" } else { "toggle" }, id: "{id}", role: "switch", disabled,
            "aria-checked": "{on}",
            onclick: move |_| onchange.call(!on),
            span { class: "toggle-knob" }
        }
    }
}

#[component]
fn GeneralSection(q: String) -> Element {
    let app = use_app();
    let core = use_core();
    let mut config = app.config;
    let cfg = config.read().clone();
    rsx! {
        Heading { title: "General", q: q.clone() }
        Row { title: "Theme", desc: "Colors of the app.", q: q.clone(),
            div { class: "segmented",
                for (key, label) in [("dark", "Dark"), ("light", "Light")] {
                    button { key: "{key}", class: if cfg.theme == key { "on" } else { "" },
                        onclick: move |_| { config.write().theme = key.into(); app.save_config(); },
                        "{label}"
                    }
                }
            }
        }
        Row { title: "Default permission mode", desc: "What the agent may do without asking. Also in the menu under the input.", q: q.clone(),
            div { class: "segmented",
                for m in PermissionMode::ALL {
                    {
                        let core = core.clone();
                        rsx! {
                            button { key: "{m.key()}", class: if m == cfg.permission_mode { "on" } else { "" },
                                onclick: move |_| super::actions::set_mode(app, &core, m),
                                "{m.label().split_whitespace().next().unwrap_or(\"\")}"
                            }
                        }
                    }
                }
            }
        }
        Row { title: "Check for llama.cpp updates on launch", desc: "Shows a banner when a newer llama.cpp is available.", q: q.clone(),
            Toggle { on: cfg.check_updates_on_launch, onchange: move |v| { config.write().check_updates_on_launch = v; app.save_config(); } }
        }
        Row { title: "Generate session titles", desc: "Ask the model for a short title after the first exchange. When off, sessions are named after their first message.", q: q.clone(),
            Toggle { on: cfg.auto_titles, id: "auto-titles-toggle", onchange: move |v| { config.write().auto_titles = v; app.save_config(); } }
        }
        Row { title: "Compatible drawing", desc: "Draw the window through XWayland on the CPU instead of on the GPU: slower on large screens, but works where GPU drawing leaves the window blank or flickering. Takes effect when the app starts again. If the window is blank, start it with “Llama Code (compatible drawing)” from the launcher's right-click menu.", q: q.clone(),
            Toggle { on: cfg.compatible_display, id: "compatible-display", onchange: move |v| { config.write().compatible_display = v; app.save_config(); } }
        }
    }
}

/// Parse an optional number from a text field ("" = unset).
fn opt<T: std::str::FromStr>(s: &str) -> Option<T> {
    let s = s.trim();
    if s.is_empty() { None } else { s.parse().ok() }
}

fn fmt<T: ToString>(v: Option<T>) -> String {
    v.map(|x| x.to_string()).unwrap_or_default()
}

/// Show `s` in the sampling fields. They are uncontrolled (`initial_value`): a
/// bound `value` is written again on re-renders, over what the user is typing.
fn show_sampling(s: &Sampling) {
    use super::widgets::set_input_value;
    set_input_value("s-temperature", &fmt(s.temperature));
    set_input_value("s-top_p", &fmt(s.top_p));
    set_input_value("s-top_k", &fmt(s.top_k));
    set_input_value("s-min_p", &fmt(s.min_p));
    set_input_value("s-repeat_penalty", &fmt(s.repeat_penalty));
    set_input_value("s-presence_penalty", &fmt(s.presence_penalty));
    set_input_value("s-max_tokens", &fmt(s.max_tokens));
    set_input_value("s-thinking_budget", &fmt(s.thinking_budget.filter(|n| *n > 0)));
}

#[component]
fn ModelSection(q: String) -> Element {
    let app = use_app();
    let core = use_core();
    let source = app.config.read().model_source;
    let busy = app.busy();
    rsx! {
        Heading { title: "Model", q: q.clone() }
        Row { title: "Model source", desc: "Local runs a GGUF model on this computer with llama.cpp. Strata runs a large mixture-of-experts model on this computer, shared between the graphics card, RAM and SSD. OpenRouter runs models on its servers through its API, paid per token (some models are free).", q: q.clone(),
            div { class: "segmented", id: "model-source",
                title: if busy { "Available when no run is active" } else { "" },
                for (s, label) in [(ModelSource::Local, "Local"), (ModelSource::Strata, "Strata"), (ModelSource::OpenRouter, "OpenRouter")] {
                    {
                        let core = core.clone();
                        rsx! {
                            button { key: "{label}", class: if source == s { "on" } else { "" }, disabled: busy,
                                onclick: move |_| actions::set_model_source(app, core.clone(), s),
                                "{label}"
                            }
                        }
                    }
                }
            }
        }
        match source {
            ModelSource::Local => rsx! { LocalModelSection { q: q.clone() } },
            ModelSource::OpenRouter => rsx! { OpenRouterSection { q: q.clone() } },
            ModelSource::Strata => rsx! { StrataModelSection { q: q.clone() } },
        }
    }
}

/// The Strata model in use (Settings → Model with Strata as the source).
#[component]
fn StrataModelSection(q: String) -> Element {
    let app = use_app();
    let core = use_core();
    let installed_strata = app.strata.read().status.as_ref().is_some_and(|s| s.installed());
    let m = app.strata_models.read().clone();
    let chosen = app.config.read().strata.model.clone();
    let busy = app.busy();
    if !installed_strata {
        return rsx! {
            Row { title: "Strata", desc: "Strata isn't installed yet.", q: q.clone(),
                button { class: "btn primary", id: "strata-model-install", onclick: move |_| open(app, "strata"), "Set up Strata" }
            }
        };
    }
    let title = |id: &str| m.catalog.as_ref().map(|c| c.title_of(id)).unwrap_or_else(|| crate::strata::catalog::title(id));
    let desc = match chosen.as_deref() {
        None => "No Strata model chosen yet.".to_string(),
        Some(id) => {
            let mut parts = vec![title(id)];
            if let Some(n) = crate::strata::model_context(id) {
                parts.push(format!("{} context", k_tokens(n)));
            }
            if m.installed.iter().any(|i| i.id == id && i.images) {
                parts.push("reads images".into());
            }
            if !m.installed.is_empty() && !m.installed.iter().any(|i| i.id == id) {
                parts.push("not installed any more".into());
            }
            parts.join(" · ")
        }
    };
    let options: Vec<(String, String)> = m.installed.iter().map(|i| (i.id.clone(), title(&i.id))).collect();
    rsx! {
        Row { title: "Strata model", desc: "{desc}", q: q.clone(),
            if !options.is_empty() {
                super::widgets::Popover { id: "strata-model-menu", placement: "below-right",
                    trigger: rsx! {
                        button { class: "btn", id: "strata-model", disabled: busy, "data-id": "{chosen.clone().unwrap_or_default()}",
                            title: if busy { "Available when no run is active" } else { "" },
                            {chosen.as_deref().filter(|c| options.iter().any(|(id, _)| id == c)).map(title).unwrap_or_else(|| "Choose a model".into())}
                            Icon { name: "chevron-down", size: 14 }
                        }
                    },
                    for (id, label) in options.iter().cloned() {
                        {
                            let core = core.clone();
                            let checked = chosen.as_deref() == Some(id.as_str());
                            rsx! {
                                super::widgets::MenuItem { key: "{id}", label: "{label}", checked,
                                    onclick: move |_| actions::use_strata_model(app, core.clone(), &id) }
                            }
                        }
                    }
                }
            }
            button { class: "btn", id: "strata-browse",
                onclick: move |_| {
                    let mut settings = app.settings;
                    settings.set(None);
                    let mut view = app.view;
                    view.set(View::Models);
                },
                "Browse…"
            }
        }
        if let Some(id) = chosen.clone().filter(|c| m.installed.iter().any(|i| &i.id == c)) {
            // Keyed by the model: its effects (the tune plan) start again for another.
            StrataModelSettingsRows { key: "{id}", q: q.clone(), id: id.clone() }
        }
        if q.is_empty() {
            p { class: "set-note",
                "Strata's updates and the model folder are in Settings → Strata."
            }
        }
    }
}

/// "32K" for 32768 tokens.
fn k_tokens(n: u64) -> String {
    if n.is_multiple_of(1024) { format!("{}K", n / 1024) } else { format!("{n}") }
}

/// The chosen Strata model's settings: how Strata sets it up (its setup runs again
/// when they change), what each start adds, and tuning.
#[component]
fn StrataModelSettingsRows(q: String, id: String) -> Element {
    use crate::config::StrataModelSettings;
    use crate::strata::tune::TunePlan;
    let app = use_app();
    let core = use_core();
    let mut config = app.config;
    let m = app.strata_models.read().clone();
    let ms = config.read().strata.models.get(&id).cloned().unwrap_or_default();
    let busy = app.live.read().is_some();
    let family = m.catalog.as_ref().and_then(|c| c.build_of(&id)).map(|(f, _)| f.id.clone());
    let flash = family.as_deref().is_some_and(crate::strata::catalog::is_flash_next);
    let setting_up = m.download.clone().filter(|d| d.again);
    let tune = m.tune.clone().filter(|t| t.id == id);
    let tuning = tune.as_ref().is_some_and(|t| t.running());
    // Strata's setup runs one at a time: a model downloading on the Models page
    // holds it too (a change made meanwhile would be saved but not set up).
    let downloading = m.download.as_ref().is_some_and(|d| d.running());
    let locked = busy || downloading || tuning;
    let lock_tip = if locked { "Available when no run, download, set-up or tune is active" } else { "" };
    // Ask Strata's tuner once per model whether it has anything to do.
    let plan_id = id.clone();
    use_effect(move || {
        if !app.strata_models.read().tune_plans.contains_key(&plan_id) {
            actions::strata_tune_plan(app, plan_id.clone());
        }
    });
    let set_up = {
        let id = id.clone();
        let core = core.clone();
        move |f: Box<dyn FnOnce(&mut StrataModelSettings)>| {
            f(config.write().strata.models.entry(id.clone()).or_default());
            app.save_config();
            actions::strata_set_up_again(app, core.clone(), id.clone());
        }
    };
    let set = {
        let id = id.clone();
        move |f: Box<dyn FnOnce(&mut StrataModelSettings)>| {
            f(config.write().strata.models.entry(id.clone()).or_default());
            app.save_config();
        }
    };
    let ctx_now = ms.context.or_else(|| crate::strata::model_context(&id));
    let vision_now = ms.vision.clone().or_else(|| crate::strata::model_vision(&id)).unwrap_or_else(|| "yes".into());
    let kv_now = ms.kv.clone().unwrap_or_else(|| "int8".into());
    let drafter_now = ms.drafter.clone().unwrap_or_else(|| "auto".into());
    let keep = crate::models::download::ram_total().map(crate::strata::server::ram_keep_gib).unwrap_or(8);
    let idle_now = ms.idle_unload_s.unwrap_or(0);
    let extra = ms.extra_args.clone().unwrap_or_default();
    // Options the server can't split into words (an unclosed quote) aren't passed.
    let extra_desc = if shlex::split(&extra).is_none() {
        "These can't be read (a quote isn't closed), so none of them are passed to the engine.".to_string()
    } else {
        "More options for Strata's engine, added to the model's own at every start, e.g. --pool-workers 6. Strata's log names any it doesn't know.".to_string()
    };
    let ctx_choices: Vec<u64> = {
        let mut v = vec![32768u64, 65536, 131072, 204800, 262144];
        if let Some(c) = ctx_now.filter(|c| !v.contains(c)) {
            v.push(c);
            v.sort();
        }
        v
    };
    let plan = m.tune_plans.get(&id).cloned();
    let tune_desc = match (&tune, &plan) {
        (Some(t), _) if t.running() => t.text.clone(),
        (Some(t), _) => match &t.result {
            Some(Ok(r)) if r.kept() => match &r.preset {
                Some(p) => format!("{} Saved as “{p}”, used at every start.", r.message),
                None => r.message.clone(),
            },
            Some(Ok(r)) => r.message.clone(),
            Some(Err(e)) => format!("Tuning failed: {e}"),
            None => String::new(),
        },
        (None, None) => "Asking Strata's tuner…".into(),
        (None, Some(Ok(TunePlan::Possible { minutes }))) => format!(
            "Strata measures this model's settings on this computer and keeps only real gains, as a preset it uses at every start. Quick takes up to {minutes} minutes, thorough up to 2 hours; the model can't answer meanwhile."
        ),
        (None, Some(Ok(TunePlan::NotNeeded(why)))) => why.clone(),
        (None, Some(Err(e))) => format!("Strata's tuner couldn't be asked: {e}"),
    };
    let can_tune = matches!(plan, Some(Ok(TunePlan::Possible { .. })));
    let core_q = core.clone();
    let core_t = core.clone();
    let retry_id = id.clone();
    let core_r = core.clone();
    rsx! {
        Row { title: "Context", desc: "How much of the conversation the model holds at once. More takes more graphics memory, so fewer experts fit on the card. Changing it sets the model up again (about a minute, nothing to download).", q: q.clone(),
            div { class: "segmented", id: "strata-context", title: "{lock_tip}",
                for n in ctx_choices.into_iter() {
                    {
                        let mut f = set_up.clone();
                        rsx! {
                            button { key: "{n}", class: if ctx_now == Some(n) { "on" } else { "" }, disabled: locked,
                                onclick: move |_| f(Box::new(move |s| s.context = Some(n))),
                                "{k_tokens(n)}"
                            }
                        }
                    }
                }
            }
        }
        Row { title: "Pictures", desc: "Let the model read images. On: Strata picks the reader (the processor on cards under 24 GB, the graphics card from 24 GB). Changing it sets the model up again.", q: q.clone(),
            div { class: "segmented", id: "strata-vision", title: "{lock_tip}",
                for (key, label) in [("no", "Off"), ("yes", "On"), ("gpu", "GPU"), ("cpu", "CPU")] {
                    {
                        let mut f = set_up.clone();
                        rsx! {
                            button { key: "{key}", class: if vision_now == key { "on" } else { "" }, disabled: locked,
                                onclick: move |_| f(Box::new(move |s| s.vision = Some(key.to_string()))),
                                "{label}"
                            }
                        }
                    }
                }
            }
        }
        if flash {
            Row { title: "KV format", desc: "How the conversation is kept in memory: 4-bit takes half of 8-bit's room, 8+4 is 8-bit keys and 4-bit values. Changing it sets the model up again.", q: q.clone(),
                div { class: "segmented", id: "strata-kv", title: "{lock_tip}",
                    for (key, label) in [("int8", "8-bit"), ("q4_0", "4-bit"), ("k8v4", "8+4")] {
                        {
                            let mut f = set_up.clone();
                            rsx! {
                                button { key: "{key}", class: if kv_now == key { "on" } else { "" }, disabled: locked,
                                    onclick: move |_| f(Box::new(move |s| s.kv = Some(key.to_string()))),
                                    "{label}"
                                }
                            }
                        }
                    }
                }
            }
            Row { title: "Drafting", desc: "A small helper guesses the next words and the model checks them, which writes faster with the same answers. Auto: Strata's choice. MTP is the model's own draft layer, DFlash2 a separate drafter. Changing it sets the model up again.", q: q.clone(),
                div { class: "segmented", id: "strata-drafter", title: "{lock_tip}",
                    for (key, label) in [("auto", "Auto"), ("mtp", "MTP"), ("dflash2", "DFlash2"), ("off", "Off")] {
                        {
                            let mut f = set_up.clone();
                            rsx! {
                                button { key: "{key}", class: if drafter_now == key { "on" } else { "" }, disabled: locked,
                                    onclick: move |_| f(Box::new(move |s| s.drafter = (key != "auto").then(|| key.to_string()))),
                                    "{label}"
                                }
                            }
                        }
                    }
                }
            }
        }
        if let Some(d) = setting_up.clone().filter(|_| q.is_empty()) {
            div { class: "strata-working", id: "strata-setting-up",
                div { class: "strata-working-line",
                    if d.running() {
                        span { class: "shimmer", "Setting the model up again: {d.step}" }
                        button { class: "btn small", onclick: move |_| actions::strata_cancel_download(), "Cancel" }
                    } else if let Some(e) = &d.error {
                        span { class: "error-text", "Setting the model up again failed: {e}" }
                        button { class: "btn small", onclick: move |_| actions::strata_set_up_again(app, core_r.clone(), retry_id.clone()), "Retry" }
                    } else {
                        span { class: "muted", "Stopped before it finished; the model keeps its settings of before until it is set up again." }
                    }
                }
                if let Some((label, done, total)) = d.file.clone().filter(|f| f.2 > 0 && d.running()) {
                    div { class: "progress", div { class: "progress-fill", style: "width: {done * 100 / total}%" } }
                    div { class: "set-desc", "{label}: {done * 100 / total}%" }
                }
            }
        }
        if let Some(e) = m.remove_error.clone().filter(|_| q.is_empty()) { div { class: "error-text", "{e}" } }
        Row { title: "Leave RAM for my work", desc: "Leaves {keep} GB of RAM free for other programs. Experts that don't fit beside it are read from the SSD, which is slower. Used from the next start.", q: q.clone(),
            {
                let mut f = set.clone();
                rsx! {
                    Toggle { on: ms.ram_keep, id: "strata-ram-keep",
                        onchange: move |v: bool| f(Box::new(move |s| s.ram_keep = v)) }
                }
            }
        }
        Row { title: "Unload when idle", desc: "Frees the graphics card and the model's RAM when no request came for that long; the next message loads it again.", q: q.clone(),
            div { class: "segmented", id: "strata-idle",
                for (secs, label) in [(0u64, "Never"), (600, "10 min"), (1800, "30 min"), (3600, "1 hour")] {
                    {
                        let mut f = set.clone();
                        rsx! {
                            button { key: "{secs}", class: if idle_now == secs { "on" } else { "" },
                                onclick: move |_| f(Box::new(move |s| s.idle_unload_s = (secs > 0).then_some(secs))),
                                "{label}"
                            }
                        }
                    }
                }
            }
        }
        Row { title: "Engine options", desc: "{extra_desc}", q: q.clone(),
            input { class: "input", id: "strata-extra-args", placeholder: "None", initial_value: "{extra}", spellcheck: false,
                onchange: {
                    let mut f = set.clone();
                    move |e: Event<FormData>| {
                        let v = e.value().trim().to_string();
                        f(Box::new(move |s| s.extra_args = (!v.is_empty()).then_some(v)));
                    }
                }
            }
        }
        Row { title: "Tune for this computer", desc: "{tune_desc}", q: q.clone(),
            if tuning {
                button { class: "btn", id: "strata-tune-cancel", onclick: move |_| actions::strata_tune_cancel(), "Stop" }
            } else if can_tune {
                button { class: "btn", id: "strata-tune-quick", disabled: locked, title: "{lock_tip}",
                    onclick: move |_| actions::strata_tune(app, core_q.clone(), "quick"), "Quick" }
                button { class: "btn", id: "strata-tune-thorough", disabled: locked, title: "{lock_tip}",
                    onclick: move |_| actions::strata_tune(app, core_t.clone(), "thorough"), "Thorough" }
            }
        }
    }
}

/// The key's state, as Settings shows it.
#[derive(Clone, Copy, PartialEq)]
enum KeyState {
    None,
    Saved,
    /// From `OPENROUTER_API_KEY`: shown, not editable here.
    Env,
}

fn key_state() -> KeyState {
    if crate::openrouter::key_from_env() {
        KeyState::Env
    } else if crate::openrouter::api_key().is_some() {
        KeyState::Saved
    } else {
        KeyState::None
    }
}

#[component]
fn OpenRouterSection(q: String) -> Element {
    use crate::openrouter;
    let app = use_app();
    let mut config = app.config;
    let mut settings = app.settings;
    let mut view = app.view;
    let cfg = config.read().clone();
    let mut keys = use_signal(key_state);
    // Bumped when a key is saved, so a replaced key is checked again.
    let mut key_rev = use_signal(|| 0u32);
    let mut draft = use_signal(String::new);
    let mut key_error = use_signal(|| None::<String>);
    let key_now = *keys.read();
    // Checked with OpenRouter whenever the key changes.
    let check = use_resource(move || async move {
        let _ = key_rev.read();
        if *keys.read() == KeyState::None {
            return None;
        }
        Some(
            tokio::spawn(openrouter::check_key())
                .await
                .map_err(|e| anyhow::anyhow!("{e}"))
                .and_then(|r| r)
                .map_err(|e| format!("{e:#}")),
        )
    });
    let checked = check.read().clone().flatten();
    let key_desc = match (key_now, &checked) {
        (KeyState::None, _) => "Needed to use OpenRouter. Create one at openrouter.ai/settings/keys.".to_string(),
        (KeyState::Env, _) | (KeyState::Saved, _) => {
            let from = if key_now == KeyState::Env {
                format!("From the {} environment variable.", openrouter::KEY_ENV)
            } else {
                "Saved on this computer, readable only by you.".to_string()
            };
            match &checked {
                None => format!("{from} Checking it…"),
                Some(Ok(info)) => format!("{from} {}.", info.describe()),
                Some(Err(e)) => format!("{from} {e}."),
            }
        }
    };
    let mut save = move || {
        let k = draft.read().clone();
        match openrouter::save_key(&k) {
            Ok(()) => {
                draft.set(String::new());
                super::widgets::set_input_value("or-key", "");
                key_error.set(None);
                keys.set(key_state());
                key_rev += 1;
            }
            Err(e) => key_error.set(Some(format!("{e:#}"))),
        }
    };
    let remove_key = move |_| {
        match openrouter::remove_key() {
            Ok(()) => key_error.set(None),
            Err(e) => key_error.set(Some(format!("{e:#}"))),
        }
        keys.set(key_state());
    };

    let id = cfg.openrouter.model.clone();
    let id2 = id.clone();
    let info = use_resource(use_reactive!(|id2| async move {
        let id = id2?;
        Some(
            tokio::spawn(async move { openrouter::model(&id).await })
                .await
                .map_err(|e| anyhow::anyhow!("{e}"))
                .and_then(|r| r)
                .map_err(|e| format!("{e:#}")),
        )
    }));
    let info = info.read().clone().flatten();
    let model_desc = match (&id, &info) {
        (None, _) => "OpenRouter's id for the model, e.g. qwen/qwen3-coder (see openrouter.ai/models).".to_string(),
        (Some(_), None) => "Looking it up…".to_string(),
        (Some(_), Some(Ok(m))) => m.describe(),
        (Some(_), Some(Err(e))) => e.clone(),
    };
    let window = match &info {
        Some(Ok(m)) if m.context_length > 0 => crate::agent::thousands(m.context_length),
        _ => "the model's".to_string(),
    };
    let ms = cfg.openrouter.model_settings();
    rsx! {
        Row { title: "API key", desc: "{key_desc}", q: q.clone(),
            if key_now != KeyState::Env {
                div { class: "set-buttons",
                    input { class: "input set-input mono", id: "or-key", r#type: "password", autocomplete: "off",
                        placeholder: if key_now == KeyState::Saved { "Paste a new key" } else { "sk-or-…" },
                        oninput: move |e| draft.set(e.value()),
                        onkeydown: move |e: KeyboardEvent| if e.key() == Key::Enter && !draft.read().trim().is_empty() { save() },
                    }
                    button { class: "btn", id: "or-key-save", disabled: draft.read().trim().is_empty(), onclick: move |_| save(), "Save" }
                    if key_now == KeyState::Saved {
                        button { class: "btn", id: "or-key-remove", onclick: remove_key, "Remove" }
                    }
                }
            }
        }
        if let Some(e) = key_error.read().clone() { div { class: "error-text", id: "or-key-error", "{e}" } }
        Row { title: "Model", desc: "{model_desc}", q: q.clone(),
            div { class: "set-buttons",
                input { class: "input set-input mono", id: "or-model", initial_value: "{id.clone().unwrap_or_default()}",
                    placeholder: "provider/model", spellcheck: "false",
                    onchange: move |e| actions::set_openrouter_model(app, &e.value()) }
                button { class: "btn", id: "or-browse", onclick: move |_| { settings.set(None); view.set(View::Models); }, "Browse…" }
            }
        }
        Row { title: "Context limit", desc: "Most of the model's context window to use. Every step sends the whole conversation and is paid per token, so a smaller window compacts sooner and costs less per step. Empty uses the whole window ({window} tokens).", q: q.clone(),
            input { class: "input set-input", id: "or-max-context", r#type: "number", min: "4096", initial_value: "{fmt(ms.max_context)}",
                placeholder: "Whole window", disabled: id.is_none(),
                onchange: move |e| {
                    let v = opt(&e.value());
                    if let Some(m) = config.write().api_model_settings_mut() {
                        m.max_context = v;
                    }
                    app.save_config();
                } }
        }
    }
}

#[component]
fn LocalModelSection(q: String) -> Element {
    let app = use_app();
    let core = use_core();
    let mut config = app.config;
    let mut view = app.view;
    let mut settings = app.settings;
    let mut server = app.server;
    let cfg = config.read().clone();
    let Some(model) = cfg.model_path.clone() else {
        return rsx! {
            Row { title: "No model selected", desc: "Download or choose one first.", q: q.clone(),
                button { class: "btn", onclick: move |_| { settings.set(None); view.set(View::Models); }, "Open Models" }
            }
        };
    };
    let name = model_key(&model);
    let ms = cfg.model_settings();
    let model_desc = match &ms.settings_from {
        Some(from) => format!(
            "{}. Server settings copied from {from}, the same base model.",
            model.display()
        ),
        None => model.display().to_string(),
    };
    let mmproj = find_mmproj(&model);
    let vision_desc = match &mmproj {
        Some(p) => format!("Loads {} so the model can read images.", p.file_name().unwrap().to_string_lossy()),
        None => "No vision projector (mmproj) next to this model. Add one on the Models page to enable image input.".into(),
    };
    let restart = move |_| {
        let core = core.clone();
        spawn(async move {
            let _ = tokio::spawn(async move { core.server.stop().await }).await;
            server.set(ServerStatus::Stopped);
        });
    };
    let upd = move |f: Box<dyn FnOnce(&mut crate::config::ModelSettings)>| {
        if let Some(ms) = config.write().model_settings_mut() {
            f(ms);
        }
        app.save_config();
    };
    let mut upd1 = upd;
    let mut upd2 = upd;
    let mut upd3 = upd;
    let mut upd4 = upd;
    let mut upd5 = upd;
    let mut upd6 = upd;
    let mut upd7 = upd;
    let mut upd8 = upd;
    let mut upd9 = upd;
    let m2 = model.clone();
    let info = use_resource(move || {
        let p = m2.clone();
        async move {
            tokio::task::spawn_blocking(move || gguf::cached_info(&p))
                .await
                .ok()
                .flatten()
        }
    });
    let info = info.read().clone().flatten();
    let has_mtp = info.as_ref().is_some_and(|i| i.mtp);
    // What "automatic" means for this model's minimum image tokens.
    let auto_min = crate::llama::server::image_min_tokens(
        info.as_ref().and_then(|i| i.architecture.as_deref()),
        &cfg.effective_extra_args(),
    );
    let kv = ms.kv_cache.clone().unwrap_or_else(|| "f16".into());
    let ctx_default = match cfg.ctx_size {
        0 => "Auto".to_string(),
        n => n.to_string(),
    };
    let min_placeholder = match auto_min {
        Some(n) => n.to_string(),
        None => "Model default".to_string(),
    };
    let min_desc = match auto_min {
        Some(n) => format!("--image-min-tokens. More tokens let the model read small text and detail; each image uses more context. Empty uses {n}, which this model family needs to read text reliably."),
        None => "--image-min-tokens. More tokens let the model read small text and detail; each image uses more context. Empty uses the model's default.".to_string(),
    };
    rsx! {
        Row { title: "{name}", desc: "{model_desc}", q: q.clone(),
            button { class: "btn", onclick: move |_| { settings.set(None); view.set(View::Models); }, "Change…" }
        }
        Row { title: "Context size", desc: "Tokens the model can see at once (-c). 0 picks the largest context that fits in VRAM next to the model's weights (at least {AUTO_CTX_MIN}). Empty uses the default ({ctx_default}).", q: q.clone(),
            input { class: "input set-input", id: "ctx-size", r#type: "number", min: "0", initial_value: "{fmt(ms.ctx_size)}", placeholder: "{ctx_default}",
                onchange: move |e| { let v = opt(&e.value()); upd1(Box::new(move |m| m.ctx_size = v)); } }
        }
        Row { title: "KV cache type", desc: "-ctk / -ctv. q8_0 halves the cache's VRAM at a small cost in precision, leaving room for more context or layers on the GPU.", q: q.clone(),
            div { class: "segmented", id: "kv-cache",
                for key in KV_CACHE_TYPES {
                    button { key: "{key}", class: if kv == key { "on" } else { "" },
                        onclick: move |_| upd8(Box::new(move |m| m.kv_cache = (key != "f16").then(|| key.to_string()))),
                        "{key}"
                    }
                }
            }
        }
        if has_mtp {
            Row { title: "Multi-token prediction", desc: "This model has an MTP head: it drafts the next few tokens and the model checks them all in one step (--spec-type draft-mtp). Faster replies, same output; uses a little more VRAM.", q: q.clone(),
                Toggle { on: ms.mtp, id: "mtp-toggle", onchange: move |v| upd9(Box::new(move |m| m.mtp = v)) }
            }
        }
        Row { title: "GPU layers", desc: "-ngl. -1 lets llama.cpp fit the model to free VRAM.", q: q.clone(),
            input { class: "input set-input", id: "gpu-layers", r#type: "number", initial_value: "{fmt(ms.n_gpu_layers)}", placeholder: "{cfg.n_gpu_layers}",
                onchange: move |e| { let v = opt(&e.value()); upd2(Box::new(move |m| m.n_gpu_layers = v)); } }
        }
        Row { title: "Extra llama-server arguments", desc: "Appended to the command line, e.g. -ub 128 or --n-cpu-moe 20. Leading NAME=value words set environment variables, e.g. GGML_OP_OFFLOAD_MIN_BATCH=384.", q: q.clone(),
            input { class: "input set-input wide mono", id: "extra-args", initial_value: "{ms.extra_args.clone().unwrap_or_else(|| cfg.extra_args.clone())}",
                onchange: move |e| { let v = e.value(); upd3(Box::new(move |m| m.extra_args = Some(v))); } }
        }
        Row { title: "Image input", desc: "{vision_desc}", q: q.clone(),
            Toggle { on: ms.vision && mmproj.is_some(), id: "vision-toggle",
                onchange: move |v| upd4(Box::new(move |m| m.vision = v)) }
        }
        Row { title: "Keep vision projector on CPU", desc: "Leaves its VRAM to the model. Image reading gets slower.", q: q.clone(),
            Toggle { on: ms.mmproj_on_cpu, onchange: move |v| upd5(Box::new(move |m| m.mmproj_on_cpu = v)) }
        }
        if mmproj.is_some() {
            Row { title: "Minimum image tokens", desc: "{min_desc}", q: q.clone(),
                input { class: "input set-input", id: "img-min-tokens", r#type: "number", min: "1", initial_value: "{fmt(ms.image_min_tokens)}", placeholder: "{min_placeholder}",
                    onchange: move |e| { let v = opt(&e.value()); upd6(Box::new(move |m| m.image_min_tokens = v)); } }
            }
            Row { title: "Maximum image tokens", desc: "--image-max-tokens. Caps the context one image can use; large images are scaled down to fit. Empty uses the model's default.", q: q.clone(),
                input { class: "input set-input", id: "img-max-tokens", r#type: "number", min: "1", initial_value: "{fmt(ms.image_max_tokens)}", placeholder: "Model default",
                    onchange: move |e| { let v = opt(&e.value()); upd7(Box::new(move |m| m.image_max_tokens = v)); } }
            }
        }
        Row { title: "Restart llama-server", desc: "Server settings apply the next time it starts.", q: q.clone(),
            button { class: "btn", onclick: restart, "Restart" }
        }
    }
}

#[component]
fn SamplingSection(q: String) -> Element {
    let app = use_app();
    let mut config = app.config;
    let cfg = config.read().clone();
    // The GGUF's metadata, for a local model.
    let path = cfg
        .model_path
        .clone()
        .filter(|_| cfg.model_source == ModelSource::Local);
    let info = use_resource(use_reactive!(|path| async move {
        let p = path?;
        tokio::task::spawn_blocking(move || gguf::cached_info(&p))
            .await
            .ok()
            .flatten()
    }));
    let Some(name) = cfg.model_name() else {
        return rsx! { Heading { title: "Sampling", q: q.clone() } };
    };
    let s = cfg.sampling();
    let info = info.read().clone().flatten();
    let file_defaults = info
        .as_ref()
        .map(|i| i.sampling.clone())
        .unwrap_or_default();
    // An OpenRouter model's levels come from OpenRouter's model list.
    let api_info = match cfg.model_source {
        ModelSource::OpenRouter => crate::openrouter::cached_model(&name),
        ModelSource::Local | ModelSource::Strata => None,
    };
    // A Strata model's levels are Strata's for its kind.
    let strata_levels = (cfg.model_source == ModelSource::Strata).then(|| crate::strata::effort_levels_of(Some(&name)));
    let effort_levels = match (&api_info, &strata_levels) {
        (Some(m), _) => m.effort_levels(),
        (None, Some((l, _))) => l.clone(),
        (None, None) => info.as_ref().map(|i| i.effort_levels.clone()).unwrap_or_default(),
    };
    let default_effort = match (&api_info, &strata_levels) {
        (Some(m), _) => m.default_effort.clone(),
        (None, Some((_, d))) => Some(d.clone()),
        (None, None) => info.as_ref().and_then(|i| i.default_effort.clone()),
    };
    let effective_effort = cfg.effort().filter(|e| effort_levels.contains(e)).or_else(|| default_effort.clone());
    let recommended = recommended_sampling(&name);
    let no_thinking = recommended_sampling_no_thinking(&name);
    let ph = |v: Option<String>| {
        v.map(|x| format!("model default ({x})"))
            .unwrap_or_else(|| "model default".into())
    };
    let set = move |f: Box<dyn FnOnce(&mut Sampling)>| {
        if let Some(s) = config.write().sampling_mut() {
            f(s);
        }
        app.save_config();
    };
    let (mut s1, mut s2, mut s3, mut s4, mut s5, mut s6, mut s7, mut s9) =
        (set, set, set, set, set, set, set, set);
    let (mut s10, mut s11) = (set, set);
    // A preset replaces the sampling values but keeps the output limit and the
    // thinking budget.
    let use_preset = move |r: Sampling| {
        move |_| {
            let r = r.clone();
            let mut set = set;
            set(Box::new(move |s| {
                let keep = (s.max_tokens, s.thinking_budget);
                *s = r;
                (s.max_tokens, s.thinking_budget) = keep;
            }));
            show_sampling(&config.read().sampling());
        }
    };
    // Without a limit, each OpenRouter provider applies its own.
    let (max_desc, max_placeholder) = match cfg.model_source {
        ModelSource::OpenRouter => (
            "Longest single response, thinking included. Empty leaves it to the provider.",
            "Provider's default",
        ),
        ModelSource::Local | ModelSource::Strata => ("Longest single response. Empty means no limit.", "No limit"),
    };
    // The thinking budget goes to llama-server and Strata; OpenRouter's models keep
    // their own limits per effort.
    let budget_on = s.thinking_budget != Some(0);
    let budget_placeholder = match effective_effort.as_deref() {
        Some("off") => "Automatic".to_string(),
        e => format!("Automatic ({})", crate::agent::thousands(crate::agent::effort_cap(e).into())),
    };
    let presets_desc = match (&recommended, &no_thinking) {
        (Some(_), Some(_)) => "Recommended values come from the model's vendor: one set for thinking, one for when thinking is off.",
        (Some(_), None) => "Recommended values come from the model's vendor.",
        _ => "No recommended values are known for this model.",
    };
    rsx! {
        Heading { title: "Sampling", q: q.clone() }
        if q.is_empty() {
            p { class: "set-note", "For {name}. Empty fields use the model's own defaults." }
        }
        Row { title: "Temperature", desc: "Randomness. Higher is more varied, lower more focused.", q: q.clone(),
            input { class: "input set-input", id: "s-temperature", r#type: "number", step: "0.05", initial_value: "{fmt(s.temperature)}",
                placeholder: "{ph(file_defaults.temperature.map(|v| v.to_string()))}",
                onchange: move |e| { let v = opt(&e.value()); s1(Box::new(move |s| s.temperature = v)); } }
        }
        Row { title: "Top P", desc: "Keep the most likely tokens up to this total probability. 1 disables it.", q: q.clone(),
            input { class: "input set-input", id: "s-top_p", r#type: "number", step: "0.05", initial_value: "{fmt(s.top_p)}",
                placeholder: "{ph(file_defaults.top_p.map(|v| v.to_string()))}",
                onchange: move |e| { let v = opt(&e.value()); s2(Box::new(move |s| s.top_p = v)); } }
        }
        Row { title: "Top K", desc: "Only consider the K most likely tokens. 0 disables it.", q: q.clone(),
            input { class: "input set-input", id: "s-top_k", r#type: "number", initial_value: "{fmt(s.top_k)}",
                placeholder: "{ph(file_defaults.top_k.map(|v| v.to_string()))}",
                onchange: move |e| { let v = opt(&e.value()); s3(Box::new(move |s| s.top_k = v)); } }
        }
        Row { title: "Min P", desc: "Drop tokens less likely than this fraction of the top token. 0 disables it.", q: q.clone(),
            input { class: "input set-input", id: "s-min_p", r#type: "number", step: "0.01", initial_value: "{fmt(s.min_p)}",
                placeholder: "{ph(file_defaults.min_p.map(|v| v.to_string()))}",
                onchange: move |e| { let v = opt(&e.value()); s4(Box::new(move |s| s.min_p = v)); } }
        }
        Row { title: "Repeat penalty", desc: "Discourage repeating recent tokens. 1 disables it.", q: q.clone(),
            input { class: "input set-input", id: "s-repeat_penalty", r#type: "number", step: "0.01", initial_value: "{fmt(s.repeat_penalty)}",
                placeholder: "{ph(file_defaults.repeat_penalty.map(|v| v.to_string()))}",
                onchange: move |e| { let v = opt(&e.value()); s5(Box::new(move |s| s.repeat_penalty = v)); } }
        }
        Row { title: "Presence penalty", desc: "Encourage new topics. 0 disables it.", q: q.clone(),
            input { class: "input set-input", id: "s-presence_penalty", r#type: "number", step: "0.1", initial_value: "{fmt(s.presence_penalty)}",
                placeholder: "model default",
                onchange: move |e| { let v = opt(&e.value()); s6(Box::new(move |s| s.presence_penalty = v)); } }
        }
        Row { title: "Max output tokens", desc: "{max_desc}", q: q.clone(),
            input { class: "input set-input", id: "s-max_tokens", r#type: "number", initial_value: "{fmt(s.max_tokens)}", placeholder: "{max_placeholder}",
                onchange: move |e| { let v = opt(&e.value()); s7(Box::new(move |s| s.max_tokens = v)); } }
        }
        if !effort_levels.is_empty() {
            Row { title: "Reasoning effort", desc: "How long the model thinks before answering. Also in the model menu.", q: q.clone(),
                // A few levels side by side; more (Inkling's seven) in a menu, which
                // fits beside the description.
                if effort_levels.len() <= 4 {
                    div { class: "segmented",
                        for l in effort_levels.into_iter() {
                            {
                                let on = effective_effort.as_deref() == Some(l.as_str());
                                let level = l.clone();
                                rsx! {
                                    button { key: "{l}", class: if on { "on" } else { "" },
                                        onclick: move |_| actions::set_effort(app, Some(level.clone())),
                                        "{effort_label(&l)}"
                                    }
                                }
                            }
                        }
                    }
                } else {
                    super::widgets::Popover { id: "effort-menu", placement: "float",
                        trigger: rsx! {
                            button { class: "btn", id: "s-effort", "data-level": "{effective_effort.clone().unwrap_or_default()}",
                                {effective_effort.as_deref().map(effort_label).unwrap_or_else(|| "Choose".into())}
                                Icon { name: "chevron-down", size: 14 }
                            }
                        },
                        for l in effort_levels.into_iter() {
                            {
                                let checked = effective_effort.as_deref() == Some(l.as_str());
                                let hint = if default_effort.as_deref() == Some(l.as_str()) { "default".to_string() } else { String::new() };
                                let level = l.clone();
                                rsx! {
                                    super::widgets::MenuItem { key: "{l}", label: effort_label(&l), checked, hint,
                                        onclick: move |_| actions::set_effort(app, Some(level.clone())) }
                                }
                            }
                        }
                    }
                }
            }
        }
        if cfg.model_source != ModelSource::OpenRouter {
            Row { title: "Thinking budget", q: q.clone(),
                desc: "Ends the model's thinking after this many tokens, so it moves on to act. Empty: automatic, less at lower reasoning effort. Never more than half of the context still free. Off: thinking has no limit.",
                if budget_on {
                    input { class: "input set-input", id: "s-thinking_budget", r#type: "number", min: "1", step: "1024",
                        initial_value: "{fmt(s.thinking_budget)}", placeholder: "{budget_placeholder}",
                        onchange: move |e| { let v = opt::<u32>(&e.value()).filter(|n| *n > 0); s10(Box::new(move |s| s.thinking_budget = v)); } }
                }
                Toggle { on: budget_on, id: "thinking-budget-toggle",
                    onchange: move |on: bool| s11(Box::new(move |s| s.thinking_budget = if on { None } else { Some(0) })) }
            }
        }
        Row { title: "Presets", desc: presets_desc, q: q.clone(),
            div { class: "set-buttons",
                match (recommended, no_thinking) {
                    (Some(r), Some(off)) => rsx! {
                        button { class: "btn", onclick: use_preset(r), "Recommended (thinking)" }
                        button { class: "btn", onclick: use_preset(off), "Recommended (thinking off)" }
                    },
                    (Some(r), None) => rsx! {
                        button { class: "btn", onclick: use_preset(r), "Use recommended" }
                    },
                    _ => rsx! {},
                }
                button { class: "btn", onclick: move |_| { s9(Box::new(|s| *s = Sampling::default())); show_sampling(&config.read().sampling()); }, "Reset to model defaults" }
            }
        }
    }
}

#[component]
fn LlamaSection(q: String) -> Element {
    let app = use_app();
    let core = use_core();
    let (b, log_tail) = {
        let r = app.build.read();
        let n = r.log.len();
        let tail = if r.show_log {
            r.log[n.saturating_sub(300)..].join("\n")
        } else {
            String::new()
        };
        (r.clone_without_log(), tail)
    };
    // Detecting the backend runs nvidia-smi, which can take a second or two.
    let backend = use_resource(|| async {
        tokio::task::spawn_blocking(|| build::detect_backend().label())
            .await
            .unwrap_or_default()
    });
    let backend = backend
        .read()
        .clone()
        .unwrap_or_else(|| "Detecting…".into());
    let mut build_sig = app.build;
    let from = super::actions::llama_from(&app);
    let official = from == LlamaFrom::Release;
    let installed = b
        .installed
        .as_deref()
        .map(short)
        .unwrap_or("not built")
        .to_string();
    // A build made here, shown as before official builds; an official one by its tag.
    let installed_desc = match &b.info {
        Some(i) if i.release || official => i.describe(),
        _ if official => "Not installed".to_string(),
        _ => format!("Commit {installed} · {backend}"),
    };
    let remote = b
        .remote
        .as_deref()
        .map(short)
        .unwrap_or("unknown")
        .to_string();
    let release_desc = match (&b.remote_tag, &b.remote_what) {
        (Some(tag), Some(what)) => format!("{tag} · {what}"),
        (Some(tag), None) => tag.clone(),
        _ => "Unknown (check for updates)".to_string(),
    };
    let up_to_date = b.installed.is_some() && b.installed == b.remote;
    let mut logs = use_signal(Vec::<String>::new);
    let status = match &*app.server.read() {
        ServerStatus::Stopped => "Stopped (starts with the next message)".to_string(),
        ServerStatus::Starting(s) => format!("Starting: {s}"),
        ServerStatus::Ready { model, n_ctx } => format!(
            "Running {model}{}",
            n_ctx.map(|n| format!(" · context {n}")).unwrap_or_default()
        ),
        ServerStatus::Paused { model, .. } => {
            format!("Paused while an image is made ({model} comes back by itself)")
        }
        ServerStatus::Error(e) => format!("Error: {e}"),
    };
    let downloaded = b.job == Some(LlamaFrom::Release) || (b.job.is_none() && official);
    rsx! {
        Heading { title: "llama.cpp", q: q.clone() }
        Row { title: "Get llama.cpp", desc: "Official builds come from llama.cpp's releases, made for your graphics card. Building from source needs Git, CMake, a C/C++ compiler and, for NVIDIA cards, the CUDA toolkit.", q: q.clone(),
            div { class: "segmented", id: "llama-from",
                for (f, label) in [(LlamaFrom::Release, "Official build"), (LlamaFrom::Source, "Build from source")] {
                    button { key: "{label}", class: if f == from { "on" } else { "" }, disabled: b.building,
                        onclick: move |_| super::actions::set_llama_from(app, f),
                        "{label}"
                    }
                }
            }
        }
        Row { title: "Installed build", desc: "{installed_desc}", q: q.clone(),
            button { class: "btn", disabled: b.checking, onclick: move |_| actions::check_updates(app),
                if b.checking { "Checking…" } else { "Check for updates" }
            }
        }
        if official {
            Row { title: "Latest release", desc: "{release_desc}", q: q.clone(),
                button { class: "btn primary", disabled: b.building, onclick: move |_| actions::start_build(app),
                    if b.building { "Downloading…" } else if up_to_date { "Download again" } else { "Download latest" }
                }
            }
        } else {
            Row { title: "Latest on master", desc: "Commit {remote}", q: q.clone(),
                button { class: "btn primary", disabled: b.building, onclick: move |_| actions::start_build(app),
                    if b.building { "Building…" } else if up_to_date { "Rebuild" } else { "Build latest" }
                }
            }
        }
        Row { title: if downloaded { "Download log" } else { "Build log" }, desc: if downloaded { "Output of the last download." } else { "Output of the last build." }, q: q.clone(),
            button { class: "btn", onclick: move |_| { let v = !build_sig.read().show_log; build_sig.write().show_log = v; },
                if b.show_log { "Hide" } else { "Show" }
            }
        }
        if let Some(e) = &b.error { div { class: "error-text", "{e}" } }
        if b.show_log && q.is_empty() { div { class: "log", pre { "{log_tail}" } } }
        Row { title: "llama-server", desc: "{status}", q: q.clone(),
            button { class: "btn",
                onclick: move |_| logs.set(core.server.logs(200)),
                "Show log"
            }
        }
        if !logs.read().is_empty() && q.is_empty() {
            div { class: "log", pre { "{logs.read().join(\"\\n\")}" } }
        }
    }
}

/// Image generation: the GenerateImage tool, the app's ComfyUI and MOSS-Image.
#[component]
fn ImagesSection(q: String) -> Element {
    use crate::comfy::models;
    use crate::config::ImageQuality;
    use crate::models::download::human_size;
    let app = use_app();
    let mut config = app.config;
    let cfg = config.read().images.clone();
    let (c, log_tail) = {
        let r = app.comfy.read();
        let n = r.log.len();
        let tail = if r.show_log { r.log[n.saturating_sub(300)..].join("\n") } else { String::new() };
        (r.clone_without_log(), tail)
    };
    let mut comfy = app.comfy;
    let working = c.working.is_some();
    // Files on disk change when a setup ends (it rewrites `comfy`).
    let missing = models::missing();
    let installed = match (&c.installed, &c.working) {
        (_, Some(w)) => format!("{w}…"),
        (Some(sha), None) => {
            let state = match &c.remote {
                Some(r) if r == sha => " · up to date",
                Some(_) => " · update available",
                None => "",
            };
            format!("Commit {}{state}", short(sha))
        }
        (None, None) => "Not installed".into(),
    };
    let remote = c.remote.as_deref().map(short).unwrap_or("unknown").to_string();
    let files = models::FILES
        .iter()
        .map(|f| format!("{} {}", f.label, human_size(f.approx_size)))
        .collect::<Vec<_>>()
        .join(", ");
    let model_state = match c.download {
        Some((done, total)) if total > 0 => format!(
            "Downloading {}% ({} of {})",
            done * 100 / total,
            human_size(done),
            human_size(total)
        ),
        _ if missing.is_empty() => "Downloaded".into(),
        _ if missing.len() == models::FILES.len() => "Not downloaded".into(),
        _ => format!("{} of {} files missing", missing.len(), models::FILES.len()),
    };
    let mut comfy_logs = use_signal(Vec::<String>::new);
    // The app's ComfyUI runs PyTorch's CUDA build (nvidia-smi is slow: off the UI thread).
    let gpus = use_resource(|| async { tokio::task::spawn_blocking(crate::llama::gpu::detect).await.ok() });
    let no_nvidia = gpus.read().clone().flatten().is_some_and(|g| g.nvidia.is_none()) && crate::comfy::external_url().is_none();
    let images_desc = if no_nvidia {
        "Lets the model make images with MOSS-Image, through a ComfyUI of the app's own. It needs an NVIDIA graphics card: the ComfyUI runs PyTorch's CUDA build, and this computer has no NVIDIA card."
    } else {
        "Lets the model make images with MOSS-Image, through a ComfyUI of the app's own. Turning it on installs ComfyUI with PyTorch (about 8 GB) and downloads the model (about 15 GB)."
    };
    rsx! {
        Heading { title: "Images", q: q.clone() }
        Row { title: "Image generation",
            desc: "{images_desc}",
            q: q.clone(),
            Toggle { on: cfg.enabled, id: "images-toggle", disabled: no_nvidia && !cfg.enabled,
                onchange: move |v: bool| {
                    config.write().images.enabled = v;
                    app.save_config();
                    let ready = crate::comfy::installed_sha().is_some() && models::missing().is_empty();
                    if v && !ready && crate::comfy::external_url().is_none() {
                        actions::comfy_setup(app, false);
                    }
                }
            }
        }
        if q.is_empty() {
            p { class: "set-note",
                "While an image is made, llama-server is paused to free the GPU; the model reloads afterwards and its conversation is restored. Each image takes a minute or more."
            }
        }
        Row { title: "ComfyUI", desc: "{installed}", q: q.clone(),
            button { class: "btn", id: "comfy-check", disabled: c.checking, onclick: move |_| actions::comfy_check(app),
                if c.checking { "Checking…" } else { "Check for updates" }
            }
        }
        Row { title: "Latest on master", desc: "Commit {remote}", q: q.clone(),
            button { class: "btn primary", id: "comfy-update", disabled: working,
                onclick: move |_| actions::comfy_setup(app, true),
                if c.installed.is_none() { "Install" } else { "Update now" }
            }
        }
        Row { title: "Update ComfyUI automatically",
            desc: "Checks for a newer ComfyUI at launch and once a day, and installs it in the background (never while an image is being made).",
            q: q.clone(),
            Toggle { on: cfg.auto_update, id: "images-auto-update",
                onchange: move |v: bool| { config.write().images.auto_update = v; app.save_config(); }
            }
        }
        Row { title: "Model", desc: "MOSS-Image SFT, int8 ({files}) · {model_state}", q: q.clone(),
            if !missing.is_empty() && !working {
                button { class: "btn", id: "comfy-download", onclick: move |_| actions::comfy_setup(app, false), "Download" }
            }
        }
        if let Some((done, total)) = c.download.filter(|d| d.1 > 0 && q.is_empty()) {
            div { class: "progress comfy-progress", div { class: "progress-fill", style: "width: {done * 100 / total}%" } }
        }
        Row { title: "Quality",
            desc: "Best: OpenMOSS's own settings (Euler, 50 steps, CFG 3, shift 5, layer 22 skipped on the negative branch, no negative prompt). Fast: ComfyUI's template (er_sde, 25 steps, CFG 2.5, a stock negative prompt), in about half the time.",
            q: q.clone(),
            div { class: "segmented", id: "image-quality",
                for (key, label) in [(ImageQuality::Best, "Best"), (ImageQuality::Fast, "Fast")] {
                    button { key: "{label}", class: if cfg.quality == key { "on" } else { "" },
                        onclick: move |_| { config.write().images.quality = key; app.save_config(); },
                        "{label}"
                    }
                }
            }
        }
        Row { title: "Setup log", desc: "Output of the last install, update or download.", q: q.clone(),
            button { class: "btn", id: "comfy-log-toggle", onclick: move |_| { let v = !comfy.read().show_log; comfy.write().show_log = v; },
                if c.show_log { "Hide" } else { "Show" }
            }
        }
        if let Some(e) = &c.error { div { class: "error-text", "{e}" } }
        if c.show_log && q.is_empty() { div { class: "log comfy-log", pre { "{log_tail}" } } }
        Row { title: "ComfyUI log", desc: "Output of ComfyUI while it made the last image.", q: q.clone(),
            button { class: "btn", onclick: move |_| comfy_logs.set(crate::comfy::server::logs(200)), "Show log" }
        }
        if !comfy_logs.read().is_empty() && q.is_empty() {
            div { class: "log", pre { "{comfy_logs.read().join(\"\\n\")}" } }
        }
    }
}

/// The free space where `dir` is (or would be: its nearest existing folder).
fn free_space_at(dir: &std::path::Path) -> Option<u64> {
    let mut d = dir.to_path_buf();
    while !d.is_dir() {
        d = d.parent()?.to_path_buf();
    }
    crate::models::download::disk_free(&d)
}

/// Strata, the app's own install of it: install, updates, the model folder.
#[component]
fn StrataSection(q: String) -> Element {
    use crate::models::download::human_size;
    let app = use_app();
    let mut config = app.config;
    let cfg = config.read().strata.clone();
    let (st, log_tail) = {
        let r = app.strata.read();
        let n = r.log.len();
        let tail = if r.show_log { r.log[n.saturating_sub(300)..].join("\n") } else { String::new() };
        (r.clone_without_log(), tail)
    };
    let mut strata = app.strata;
    let core = use_core();
    let mut strata_logs = use_signal(Vec::<String>::new);
    let mut confirm_remove = use_signal(|| false);
    let installed = st.status.as_ref().is_some_and(|s| s.installed());
    let working = st.working.is_some();
    let summary = match &st.status {
        None => "Reading…".to_string(),
        Some(s) => {
            let state = match &st.check {
                Some(c) if c.wanted() => " · update available",
                Some(_) if s.installed() => " · up to date",
                _ => "",
            };
            let problem = match (&s.engine, &s.engine_problem) {
                (None, Some(p)) if s.installed() => format!(". {p}"),
                _ => String::new(),
            };
            format!("{}{state}{problem}", s.summary())
        }
    };
    let folder = cfg.data_dir();
    let free = free_space_at(&folder).map(|b| format!(" · {} free", human_size(b))).unwrap_or_default();
    let folder_desc = format!(
        "{}{free}. Each model takes tens of GB, and parts of it are read from this disk while the model writes, so an SSD with room to spare is best.",
        folder.display()
    );
    let progress = st.progress.clone().filter(|p| p.2 > 0);
    // An update or removal waits while a run, a model download or a tune uses Strata.
    let in_use = actions::strata_in_use(app.live.read().is_some(), &app.strata_models.read());
    let in_use_tip = in_use.unwrap_or_default();
    let core_u = core.clone();
    let core_r = core.clone();
    rsx! {
        Heading { title: "Strata", q: q.clone() }
        if q.is_empty() {
            p { class: "set-note",
                "Strata runs large mixture-of-experts models, such as Qwen3.8-Flash-Next, Qwen3.6-35B-A3B, Inkling-2-Mini and Tencent Hy4-Flash, by sharing them between the graphics card, RAM and SSD. The app installs its own copy: Strata's tools and the engine for your graphics card (up to about 700 MB to download)."
            }
        }
        Row { title: "Version", desc: "{summary}", q: q.clone(),
            if installed {
                button { class: "btn", id: "strata-check", disabled: st.checking || working,
                    onclick: move |_| actions::strata_check(app),
                    if st.checking { "Checking…" } else { "Check for updates" }
                }
            } else if st.status.is_some() {
                button { class: "btn primary", id: "strata-install", disabled: working,
                    onclick: move |_| actions::strata_setup(app, core_u.clone(), false),
                    "Install"
                }
            }
        }
        if let Some(c) = st.check.as_ref().filter(|c| c.wanted()) {
            Row { title: "Update available", desc: "{c.summary()}", q: q.clone(),
                button { class: "btn primary", id: "strata-update", disabled: working || in_use.is_some(), title: "{in_use_tip}",
                    onclick: {
                        let core = core.clone();
                        move |_| actions::strata_setup(app, core.clone(), true)
                    },
                    "Update now"
                }
            }
        }
        if let Some(w) = st.working.clone().filter(|_| q.is_empty()) {
            div { class: "strata-working", id: "strata-working",
                div { class: "strata-working-line",
                    span { class: "shimmer", "{w}" }
                    if st.status.is_some() && w != "Removing Strata" {
                        button { class: "btn small", id: "strata-cancel", onclick: move |_| actions::strata_cancel(), "Cancel" }
                    }
                }
                if let Some((label, done, total)) = progress {
                    div { class: "progress", div { class: "progress-fill", style: "width: {done * 100 / total}%" } }
                    div { class: "set-desc", id: "strata-progress",
                        "{label}: {done * 100 / total}% ({human_size(done)} of {human_size(total)})"
                    }
                }
            }
        }
        Row { title: "Update Strata automatically",
            desc: "Checks Strata's signed update feed at launch and once a day, and installs a newer engine or tools in the background.",
            q: q.clone(),
            Toggle { on: cfg.auto_update, id: "strata-auto-update",
                onchange: move |v: bool| { config.write().strata.auto_update = v; app.save_config(); }
            }
        }
        Row { title: "Model folder", desc: "{folder_desc}", q: q.clone(),
            button { class: "btn", id: "strata-folder", onclick: move |_| actions::strata_pick_folder(app), "Change…" }
        }
        Row { title: "Setup log", desc: "Output of the last install or update.", q: q.clone(),
            button { class: "btn", id: "strata-log-toggle", onclick: move |_| { let v = !strata.read().show_log; strata.write().show_log = v; },
                if st.show_log { "Hide" } else { "Show" }
            }
        }
        Row { title: "Strata log", desc: "Output of the Strata server while it runs a model, or ran the last one.", q: q.clone(),
            button { class: "btn", id: "strata-server-log", onclick: move |_| strata_logs.set(core.strata.logs(200)), "Show log" }
        }
        if !strata_logs.read().is_empty() && q.is_empty() {
            div { class: "log strata-server-log", pre { "{strata_logs.read().join(\"\\n\")}" } }
        }
        if let Some(e) = &st.error { div { class: "error-text", id: "strata-error", "{e}" } }
        if let Some(n) = &st.note { p { class: "set-note", id: "strata-note", "{n}" } }
        if st.show_log && q.is_empty() { div { class: "log strata-log", pre { "{log_tail}" } } }
        if installed {
            Row { title: "Remove Strata",
                desc: "Removes Strata's tools and engines from this computer. Models in the model folder and their settings stay, and a reinstall finds them again.",
                q: q.clone(),
                if confirm_remove() {
                    button { class: "btn", onclick: move |_| confirm_remove.set(false), "Cancel" }
                    button { class: "btn danger-fill", id: "strata-remove-confirm", disabled: working || in_use.is_some(), title: "{in_use_tip}",
                        onclick: move |_| { confirm_remove.set(false); actions::strata_uninstall(app, core_r.clone()); },
                        "Remove"
                    }
                } else {
                    button { class: "btn", id: "strata-remove", disabled: working || in_use.is_some(), title: "{in_use_tip}", onclick: move |_| confirm_remove.set(true), "Remove…" }
                }
            }
        }
    }
}

/// The always-allow rules saved per project folder, each removable.
#[component]
fn PermissionsSection(q: String) -> Element {
    let app = use_app();
    let mut config = app.config;
    let allowed = config.read().allowed.clone();
    let home = dirs::home_dir();
    let shown = move |project: &str| match home.as_deref().and_then(|h| std::path::Path::new(project).strip_prefix(h).ok()) {
        Some(rest) => format!("~/{}", rest.display()),
        None => project.to_string(),
    };
    rsx! {
        Heading { title: "Permissions", q: q.clone() }
        if q.is_empty() {
            p { class: "set-note",
                "Commands, sites and web searches you chose to always allow, per project folder: the agent runs them there without asking. Remove one to be asked again. \"Allow all edits\" lasts only for its session."
            }
            if allowed.is_empty() {
                p { class: "set-note", id: "no-allow-rules",
                    "Nothing is always allowed yet. Choosing \"Always allow\" on a permission prompt adds it here."
                }
            }
        }
        for (project, rules) in allowed.into_iter() {
            div { key: "{project}", class: "allow-project",
                if q.is_empty() { h3 { class: "set-subheading", "{shown(&project)}" } }
                for rule in rules.into_iter() {
                    Row { key: "{rule}", title: rule_label(&rule), desc: rule.clone(), q: q.clone(),
                        button { class: "btn small allow-remove", "data-rule": "{rule}",
                            onclick: {
                                let project = project.clone();
                                move |_| {
                                    config.write().disallow(&project, &rule);
                                    app.save_config();
                                }
                            },
                            "Remove"
                        }
                    }
                }
            }
        }
    }
}

#[component]
fn WebSection(q: String) -> Element {
    let app = use_app();
    let mut config = app.config;
    let cfg = config.read().clone();
    let install = use_hook(chrome::find);
    let sandboxed = use_hook(chrome::sandboxed);
    // Asks KWin over D-Bus the first time: off the UI thread.
    let hidden = use_resource(|| async { tokio::task::spawn_blocking(extension::page_windows_hidden).await.unwrap_or(true) });
    let windows_show = hidden.read().is_some_and(|h| !h);
    // The extension's state, checked every 2 s while this is shown.
    let mut ext = use_signal(|| None::<Result<extension::Status, extension::Error>>);
    let mut set_up = use_signal(extension::is_set_up);
    let mut setup_error = use_signal(|| None::<String>);
    use_future(move || async move {
        loop {
            let s = extension::status().await;
            if ext.peek().as_ref() != Some(&s) {
                ext.set(Some(s));
            }
            let up = extension::is_set_up();
            if *set_up.peek() != up {
                set_up.set(up);
            }
            tokio::time::sleep(std::time::Duration::from_secs(2)).await;
        }
    });
    let mut set_mode = move |m: BrowserMode| {
        config.write().web_browser = m;
        app.save_config();
        if m == BrowserMode::Off {
            spawn_forever(chrome::shutdown());
        }
    };
    let folder = extension::extension_dir().display().to_string();
    let state = ext.read().clone();
    let (status, desc) = match &state {
        Some(Ok(s)) => (
            "connected",
            format!(
                "Connected to Chrome {}. Pages open in minimized windows of your Chrome and close once read. When Chrome is closed, Llama Code opens it minimized and closes it again after 5 idle minutes, unless you used it meanwhile.",
                extension::chrome_version(&s.user_agent).unwrap_or("")
            ),
        ),
        Some(Err(extension::Error::NotConnected(why))) if set_up() && why == "Chrome isn't running" => (
            "waiting",
            "Chrome isn't running. When a page needs it, Llama Code opens it minimized and closes it again after 5 idle minutes, unless you used it meanwhile.".to_string(),
        ),
        Some(Err(extension::Error::NotConnected(why))) if set_up() => (
            "waiting",
            format!("Not connected: {why}. Until it is, pages load in the separate Chrome."),
        ),
        _ if !set_up() => (
            "off",
            "Lets your Chrome load pages for the app: writes the extension's files and registers the app with Chrome.".to_string(),
        ),
        _ => ("waiting", "Checking…".to_string()),
    };
    rsx! {
        Heading { title: "Web", q: q.clone() }
        Row { title: "Load pages in a browser",
            desc: "When a page turns away plain requests or only works with JavaScript, WebFetch loads it in a browser. Your Chrome: your own Chrome, through the Llama Code extension, so pages see the browser you use, logged in. Separate: a hidden Chrome with a fresh profile, without your logins (also used while your Chrome isn't connected). Without a browser, WebFetch tries posing as Safari or a link preview. WebSearch uses Google in your Chrome, else Yahoo, Bing and DuckDuckGo.",
            q: q.clone(),
            div { class: "segmented", id: "web-browser",
                for (m, label) in [(BrowserMode::Yours, "Your Chrome"), (BrowserMode::Separate, "Separate"), (BrowserMode::Off, "Off")] {
                    button { key: "{label}", class: if cfg.web_browser == m { "on" } else { "" },
                        onclick: move |_| set_mode(m),
                        "{label}"
                    }
                }
            }
        }
        if install.is_none() {
            Row { title: "No Chrome found",
                desc: if sandboxed.is_empty() {
                    "Install Google Chrome or Chromium for pages that need a browser and for Google searches. Until then WebFetch tries without one, and WebSearch asks Yahoo, Bing and DuckDuckGo.".to_string()
                } else {
                    format!("{} is installed, but the app can't use a Flatpak or Snap browser yet: the sandbox keeps the extension's helper and the app's browser profile out. Install Google Chrome from google.com/chrome, or Chromium from your distribution's packages (on Ubuntu, Chromium is only a Snap). Until then WebFetch tries without a browser, and WebSearch asks Yahoo, Bing and DuckDuckGo.", crate::doctor::list(&sandboxed.iter().map(String::as_str).collect::<Vec<_>>()))
                },
                q: q.clone(),
            }
        } else if cfg.web_browser == BrowserMode::Yours {
            if windows_show {
                Row { title: "Show Chrome's page windows",
                    desc: "On this desktop (Wayland without KDE's KWin) the app can't keep the windows Chrome opens for pages out of sight. While this is off, pages load in the separate Chrome and searches go to Yahoo, Bing and DuckDuckGo; turned on, your Chrome is used and each page shows a window until it is read.",
                    q: q.clone(),
                    Toggle { on: cfg.show_page_windows, id: "show-page-windows",
                        onchange: move |v| { config.write().show_page_windows = v; app.save_config(); }
                    }
                }
            }
            Row { title: "Llama Code extension", desc: desc.clone(), q: q.clone(),
                if status == "connected" {
                    span { class: "ext-status", id: "ext-status", span { class: "dot dot-ok" } "Connected" }
                } else if set_up() {
                    span { class: "ext-status", id: "ext-status", span { class: "dot dot-idle" } "Not connected" }
                } else {
                    button { class: "btn", id: "ext-setup",
                        onclick: move |_| {
                            ext.set(None);
                            let r = std::env::current_exe().and_then(|exe| extension::set_up(&exe));
                            setup_error.set(r.err().map(|e| e.to_string()));
                            set_up.set(extension::is_set_up());
                        },
                        "Set up"
                    }
                }
            }
            if let Some(e) = setup_error() {
                p { class: "set-note err", "Setting up failed: {e}" }
            }
            if set_up() && status != "connected" && q.is_empty() {
                div { class: "set-steps", id: "ext-steps",
                    ol {
                        li { "In Chrome, open " code { "chrome://extensions" } " and turn on " b { "Developer mode" } " (top right)." }
                        li {
                            "Click " b { "Load unpacked" } " and choose this folder:"
                            div { class: "code-block set-path",
                                CopyButton { text: folder.clone() }
                                pre { "{folder}" }
                            }
                        }
                        li { "It connects within a few seconds; this page says so." }
                    }
                }
            }
        }
    }
}

/// Settings → System: what the app needs from this system (`crate::doctor`, as
/// `llama_code doctor` prints it) and the commands that install what is missing.
#[component]
fn SystemSection(q: String) -> Element {
    use crate::doctor::{self, Check, Level};
    let app = use_app();
    let mut rev = use_signal(|| 0u32);
    // nvidia-smi and the file checks take a moment: off the UI thread.
    let report = use_resource(move || async move {
        let _ = rev();
        tokio::task::spawn_blocking(|| {
            let gpus = crate::llama::gpu::detect();
            let mut graphics = gpus.describe();
            if let Some(m) = crate::llama::gpu::memory(crate::llama::build::server_binary().as_deref()) {
                graphics += &format!("; {} of graphics memory, {} free", doctor::gib(m.total_mib), doctor::gib(m.free_mib));
            }
            (doctor::system_line(), graphics, doctor::checks(&gpus), doctor::Distro::detect())
        })
        .await
        .ok()
    });
    let from = actions::llama_from(&app);
    let checking = report.read().is_none();
    let (system, graphics, checks, distro) = report.read().clone().flatten().unwrap_or_else(|| {
        ("Checking…".to_string(), String::new(), Vec::new(), doctor::Distro::Other)
    });
    let this = if graphics.is_empty() { system } else { format!("{system}. Graphics: {graphics}.") };
    let missing: Vec<Check> = checks.iter().filter(|c| !c.ok() && doctor::needed(c, from)).cloned().collect();
    let extras: Vec<Check> = checks.iter().filter(|c| !c.ok() && c.level == Level::Optional).cloned().collect();
    let command = |list: &[Check]| -> String {
        doctor::install_command(&distro, list).unwrap_or_else(|| {
            let names: Vec<&str> = list.iter().map(|c| c.name).collect();
            format!("Install {} from your distribution's packages.", doctor::list(&names))
        })
    };
    let (missing_cmd, extras_cmd) = (command(&missing), command(&extras));
    let source_title = if from == LlamaFrom::Source {
        "Building llama.cpp from source"
    } else {
        "Building llama.cpp from source (not in use)"
    };
    let groups = [("Needed", Level::Needed), (source_title, Level::SourceBuild), ("Optional", Level::Optional)];
    rsx! {
        Heading { title: "System", q: q.clone() }
        Row { title: "This computer", desc: "{this}", q: q.clone(),
            button { class: "btn", id: "system-recheck", disabled: checking, onclick: move |_| rev += 1,
                if checking { "Checking…" } else { "Check again" }
            }
        }
        if !missing.is_empty() && matches(&q, "Install what's missing", &missing_cmd) {
            div { class: "set-row", id: "system-missing",
                div { class: "set-text",
                    div { class: "set-title", "Install what's missing" }
                    div { class: "set-desc", code { class: "set-cmd", "{missing_cmd}" } }
                }
                div { class: "set-control", CopyText { text: missing_cmd.clone() } }
            }
        }
        for (title, level) in groups {
            Heading { title, q: q.clone() }
            for c in checks.iter().filter(|c| c.level == level).cloned() {
                {
                    let (badge, label) = match (c.ok(), doctor::needed(&c, from)) {
                        (true, _) => ("badge found", "Found"),
                        (false, true) => ("badge missing", "Missing"),
                        (false, false) => ("badge subtle", "Not installed"),
                    };
                    let desc = match &c.found {
                        Some(f) => format!("{}. {f}", capitalize(&c.purpose)),
                        None => format!("{}.", capitalize(&c.purpose)),
                    };
                    rsx! {
                        Row { key: "{c.name}", title: c.name.to_string(), desc, q: q.clone(),
                            span { class: "{badge}", "{label}" }
                        }
                    }
                }
            }
        }
        if !extras.is_empty() && matches(&q, "Optional extras", &extras_cmd) {
            div { class: "set-row", id: "system-extras",
                div { class: "set-text",
                    div { class: "set-title", "Optional extras" }
                    div { class: "set-desc", code { class: "set-cmd", "{extras_cmd}" } }
                }
                div { class: "set-control", CopyText { text: extras_cmd.clone() } }
            }
        }
    }
}

/// A "Copy" button for a command shown beside it.
#[component]
fn CopyText(text: String) -> Element {
    let mut copied = use_signal(|| false);
    rsx! {
        button { class: "btn",
            onclick: move |_| {
                let js = format!("navigator.clipboard.writeText({})", serde_json::to_string(&text).unwrap_or_default());
                document::eval(&js);
                copied.set(true);
            },
            if copied() { "Copied" } else { "Copy" }
        }
    }
}

fn capitalize(s: &str) -> String {
    let mut c = s.chars();
    match c.next() {
        Some(f) => f.to_uppercase().chain(c).collect(),
        None => String::new(),
    }
}
