//! The Models page's Strata tab: installing Strata when it isn't, the installed Strata
//! models, and Strata's catalog (every family and size, with Strata's fit for this
//! computer) to download from.

use std::collections::HashSet;

use dioxus::prelude::*;

use super::SectionHead;
use crate::models::download::{disk_free, human_size};
use crate::strata::catalog::{Build, Catalog, Group, Plan, RemovePlan};
use crate::ui::actions;
use crate::ui::icons::Icon;
use crate::ui::state::{ModelDownload, use_app, use_core};
use crate::ui::widgets::open_external;

/// Why a download waits during a run: Strata's setup sizes the model by the graphics
/// memory free when it starts, so the model in use is unloaded first.
const SETUP_WAITS: &str = "Available when no run or auto-tune is active: Strata sets a model up for the graphics memory that is free, so the model in use is unloaded first";

/// A question the tab asks before acting.
#[derive(Clone, PartialEq)]
enum Confirm {
    /// Download a size: Strata's plan once it came (`None` meanwhile).
    Download { title: String, plan: Option<Result<Plan, String>> },
    /// Delete an installed model: what goes, once Strata said.
    Remove { id: String, title: String, plan: Option<Result<RemovePlan, String>> },
}

#[component]
pub fn StrataTab() -> Element {
    let app = use_app();
    let st = app.strata.read().clone_without_log();
    // Read the catalog once Strata is installed, and again when the model folder changes.
    use_effect(move || {
        let installed = app.strata.read().status.as_ref().is_some_and(|s| s.installed());
        let dir = app.config.read().strata.data_dir();
        let m = app.strata_models.peek();
        if installed && !m.loading && m.dir.as_ref() != Some(&dir) {
            drop(m);
            actions::strata_load_models(app);
        }
    });
    let confirm = use_signal(|| None::<Confirm>);
    use_context_provider(|| confirm);
    match st.status.as_ref().map(|s| s.installed()) {
        None => rsx! { div { class: "working mp-pad", span { class: "spinner" } "Looking for Strata…" } },
        Some(false) => rsx! { Missing {} },
        Some(true) => rsx! {
            Summary {}
            DownloadRow {}
            InstalledModels {}
            Available {}
            ConfirmDialog {}
        },
    }
}

/// Strata isn't installed: install it here (as in Settings → Strata).
#[component]
fn Missing() -> Element {
    let app = use_app();
    let core = use_core();
    let st = app.strata.read().clone_without_log();
    let progress = st.progress.clone().filter(|p| p.2 > 0);
    rsx! {
        div { class: "mp-summary", id: "strata-missing",
            Icon { name: "layers", size: 16 }
            span { class: "mp-summary-main", "Strata isn't installed" }
            span { class: "muted", "Its tools and the engine for your graphics card, up to about 700 MB." }
            span { class: "curated-gap" }
            button { class: "btn small primary", id: "strata-tab-install", disabled: st.working.is_some(),
                onclick: move |_| actions::strata_setup(app, core.clone(), false),
                "Install"
            }
        }
        if let Some(w) = &st.working {
            div { class: "strata-working mp-pad",
                div { class: "strata-working-line", span { class: "shimmer", "{w}" } }
                if let Some((label, done, total)) = progress {
                    div { class: "progress", div { class: "progress-fill", style: "width: {done * 100 / total}%" } }
                    div { class: "row-sub", "{label}: {done * 100 / total}% ({human_size(done)} of {human_size(total)})" }
                }
            }
        }
        if let Some(e) = &st.error { div { class: "error-text mp-pad", "{e}" } }
    }
}

/// How many models and how much space, this computer, and the model folder.
#[component]
fn Summary() -> Element {
    let app = use_app();
    let m = app.strata_models.read().clone();
    let dir = app.config.read().strata.data_dir();
    let size: u64 = m.installed.iter().map(|i| i.bytes).sum();
    let what = match m.installed.len() {
        _ if m.catalog.is_none() && m.loading => "Reading Strata's catalog…".to_string(),
        0 => "No Strata models yet".to_string(),
        1 => format!("1 model · {}", human_size(size)),
        n => format!("{n} models · {}", human_size(size)),
    };
    let mut free_at = dir.clone();
    while !free_at.is_dir() {
        match free_at.parent() {
            Some(p) => free_at = p.to_path_buf(),
            None => break,
        }
    }
    let free = disk_free(&free_at).map(human_size);
    let pc = m.catalog.as_ref().map(Catalog::this_pc).unwrap_or_default();
    let rec = m.catalog.as_ref().and_then(|c| c.recommendation.clone());
    let open_dir = dir.clone();
    rsx! {
        div { class: "mp-summary", id: "strata-summary",
            Icon { name: "layers", size: 16 }
            span { class: "mp-summary-main", "{what}" }
            if let Some(f) = free { span { class: "muted", title: "{dir.display()}", "{f} free in the model folder" } }
            span { class: "curated-gap" }
            button { class: "btn small ghost", title: "{dir.display()}",
                onclick: move |_| {
                    let _ = std::fs::create_dir_all(&open_dir);
                    open_external(open_dir.clone());
                },
                Icon { name: "folder", size: 14 } "Open folder"
            }
            button { class: "btn small ghost", id: "strata-settings", title: "The model folder and updates: Settings → Strata",
                onclick: move |_| crate::ui::settings::open(app, "strata"),
                Icon { name: "settings", size: 14 } "Settings"
            }
            button { class: "btn small ghost", id: "strata-reload", title: "Read Strata's catalog again", disabled: m.loading,
                onclick: move |_| actions::strata_load_models(app),
                Icon { name: "refresh", size: 14 } "Refresh"
            }
        }
        if !pc.is_empty() {
            p { class: "muted strata-pc", id: "strata-pc",
                "This computer: {pc}."
                if let Some(r) = rec {
                    span { title: "{r.why}", " Strata recommends {r.title}." }
                }
            }
        }
        if let Some(e) = &m.error { div { class: "error-text mp-pad", id: "strata-catalog-error", "{e}" } }
    }
}

/// The model being downloaded and set up, or the one that stopped.
#[component]
fn DownloadRow() -> Element {
    let app = use_app();
    let core = use_core();
    let run_active = app.live.read().is_some() || app.tune.read().running();
    let mut models = app.strata_models;
    let Some(d) = models.read().download.clone() else { return rsx! {} };
    let pct = d.file.as_ref().filter(|f| f.2 > 0).map(|f| f.1 as f64 / f.2 as f64 * 100.0);
    let sub = if let Some(e) = &d.error {
        e.clone()
    } else if d.stopped {
        "Stopped. Download it again to go on where it stopped.".to_string()
    } else {
        match &d.file {
            Some((name, done, total)) if *total > 0 => format!(
                "{} · {name}: {} of {} ({:.0}%)",
                d.step,
                human_size(*done),
                human_size(*total),
                *done as f64 / *total as f64 * 100.0
            ),
            _ => d.step.clone(),
        }
    };
    let plan = d.plan.clone();
    rsx! {
        SectionHead { title: if d.again { "Setting up" } else { "Downloading" } }
        div { class: "mp-box rows", id: "strata-download",
            div { class: "row",
                div { class: "row-main",
                    div { class: "row-title", span { "{d.plan.title}" } }
                    div { class: "progress",
                        div { class: if d.running() { "progress-fill" } else { "progress-fill failed" }, style: "width: {pct.unwrap_or(0.0):.1}%" }
                    }
                    div { class: if d.error.is_some() { "row-sub error-sub" } else { "row-sub" }, id: "strata-download-sub", "{sub}" }
                }
                if d.running() {
                    button { class: "btn small", id: "strata-download-cancel", onclick: move |_| actions::strata_cancel_download(), "Cancel" }
                } else {
                    button { class: "btn small ghost", onclick: move |_| models.write().download = None, "Dismiss" }
                    button { class: "btn small primary", id: "strata-download-resume", disabled: run_active,
                        title: if run_active { SETUP_WAITS } else { "" },
                        onclick: move |_| actions::strata_download(app, core.clone(), plan.clone()), "Resume" }
                }
            }
        }
    }
}

/// The installed Strata models.
#[component]
fn InstalledModels() -> Element {
    let app = use_app();
    let core = use_core();
    let m = app.strata_models.read().clone();
    let (chosen, on_strata) = {
        let c = app.config.read();
        (c.strata.model.clone(), c.model_source == crate::config::ModelSource::Strata)
    };
    // A run in any session (the server has one model at a time).
    let running = app.live.read().is_some();
    let mut confirm = use_context::<Signal<Option<Confirm>>>();
    let Some(cat) = m.catalog.clone() else { return rsx! {} };
    rsx! {
        SectionHead { title: "Installed", note: if m.installed.is_empty() { String::new() } else { "Listed in the composer's model menu".to_string() } }
        div { class: "mp-box rows", id: "strata-installed",
            if m.installed.is_empty() {
                div { class: "mp-empty muted", "No Strata models yet. Download one below." }
            }
            for i in m.installed.iter().cloned() {
                {
                    let title = cat.title_of(&i.id);
                    let mut facts = vec![human_size(i.bytes)];
                    if let Some(c) = i.context {
                        facts.push(format!("{} context", ctx_label(c)));
                    }
                    if let Some(u) = &i.last_used {
                        facts.push(format!("last used {u}"));
                    }
                    let facts = facts.join(" · ");
                    let removing = m.removing.as_deref() == Some(i.id.as_str());
                    let active = on_strata && chosen.as_deref() == Some(i.id.as_str());
                    // Strata's tuner or setup working on it.
                    let working = m.tune.as_ref().is_some_and(|t| t.running() && t.id == i.id)
                        || m.download.as_ref().is_some_and(|d| {
                            d.running() && cat.build_of(&i.id).is_some_and(|(f, b)| f.id == d.plan.family && b.model == d.plan.model)
                        });
                    let id = i.id.clone();
                    let use_id = i.id.clone();
                    let t = title.clone();
                    let core = core.clone();
                    rsx! {
                        div { key: "{i.id}", class: if active { "row active" } else { "row" }, "data-id": "{i.id}",
                            div { class: "row-main",
                                div { class: "row-title", span { class: "mp-name", "{title}" } }
                                if i.ready {
                                    div { class: "row-sub", "{facts}" }
                                } else {
                                    div { class: "row-sub error-sub", "Files missing: {i.missing.join(\", \")}. Download it again to get them." }
                                }
                            }
                            if i.images { span { class: "tag", title: "Reads images", "Vision" } }
                            if active {
                                span { class: "badge", "Active" }
                            } else if i.ready {
                                button { class: "btn small primary strata-use", disabled: running,
                                    title: if running { "Available when no run is active" } else { "Run chats on this model" },
                                    onclick: move |_| actions::use_strata_model(app, core.clone(), &use_id),
                                    "Use"
                                }
                            }
                            if removing {
                                span { class: "muted small", "Deleting…" }
                            } else {
                                button { class: "mp-x strata-delete",
                                    title: if active && running { "A run is using it" } else if working { "Strata is tuning or setting it up" } else { "Delete…" },
                                    disabled: m.removing.is_some() || (active && running) || working,
                                    onclick: move |_| {
                                        confirm.set(Some(Confirm::Remove { id: id.clone(), title: t.clone(), plan: None }));
                                        let id = id.clone();
                                        let dir = app.config.peek().strata.data_dir();
                                        spawn(async move {
                                            let plan = tokio::spawn(async move { crate::strata::catalog::remove_plan(&id, &dir).await })
                                                .await
                                                .map_err(|e| e.to_string())
                                                .and_then(|r| r.map_err(|e| format!("{e:#}")));
                                            if let Some(Confirm::Remove { plan: p, .. }) = confirm.write().as_mut() {
                                                *p = Some(plan);
                                            }
                                        });
                                    },
                                    Icon { name: "trash", size: 15 }
                                }
                            }
                        }
                    }
                }
            }
        }
        if let Some(e) = &m.remove_error { div { class: "error-text mp-pad", "{e}" } }
    }
}

/// Strata's catalog, by model; the recommended model's group is open at first.
#[component]
fn Available() -> Element {
    let app = use_app();
    let m = app.strata_models.read().clone();
    let mut open = use_signal(|| None::<HashSet<String>>);
    let Some(cat) = m.catalog.clone() else {
        return if m.loading {
            rsx! { div { class: "working mp-pad", span { class: "spinner" } "Reading Strata's catalog…" } }
        } else {
            rsx! {}
        };
    };
    let groups = cat.groups();
    let first_open: HashSet<String> = groups
        .iter()
        .filter(|g| {
            g.families.iter().any(|(_, f)| {
                cat.recommendation.as_ref().is_some_and(|r| r.family == f.id)
                    || f.builds.iter().any(|b| b.installed)
            })
        })
        .map(|g| g.title.clone())
        .collect();
    let opened = open().unwrap_or(first_open);
    rsx! {
        SectionHead { title: "Available", note: "Strata's catalog, with its fit for this computer" }
        div { id: "strata-catalog",
            for g in groups.into_iter() {
                {
                    let is_open = opened.contains(&g.title);
                    let key = g.title.clone();
                    let count: usize = g.families.iter().map(|(_, f)| f.builds.len()).sum();
                    let toggle = opened.clone();
                    rsx! {
                        div { key: "{g.title}", class: "mp-box sv-group", "data-group": "{g.title}",
                            button { class: "sv-head",
                                onclick: move |_| {
                                    let mut s = toggle.clone();
                                    if !s.remove(&key) {
                                        s.insert(key.clone());
                                    }
                                    open.set(Some(s));
                                },
                                Icon { name: if is_open { "chevron-down" } else { "chevron-right" }, size: 14 }
                                div { class: "sv-head-main",
                                    span { class: "sv-title", "{g.title}" }
                                    span { class: "sv-about", "{g.about}" }
                                }
                                span { class: "tag", "{count} sizes" }
                            }
                            if is_open { GroupBody { group: g.clone(), catalog: cat.clone() } }
                        }
                    }
                }
            }
        }
    }
}

#[component]
fn GroupBody(group: Group, catalog: Catalog) -> Element {
    rsx! {
        div { class: "sv-row sv-cols",
            span {}
            span { class: "sv-num", "Download" }
            span { class: "sv-num", title: "RAM and graphics memory it needs together", "Memory" }
            span { "On this computer" }
            span {}
        }
        for (provider, f) in group.families.into_iter() {
            if let Some(p) = provider {
                div { key: "head-{f.id}", class: "sv-provider", "data-family": "{f.id}",
                    span { class: "sv-provider-name", "{p}" }
                    span { class: "sv-about", title: "{f.about}", "{f.about}" }
                }
            }
            for b in f.builds.iter().cloned() {
                BuildRow { key: "{f.id}/{b.model}", size: b, family_title: f.title.clone(), catalog: catalog.clone() }
            }
        }
    }
}

#[component]
fn BuildRow(size: Build, family_title: String, catalog: Catalog) -> Element {
    let app = use_app();
    let m = app.strata_models.read().clone();
    let mut confirm = use_context::<Signal<Option<Confirm>>>();
    let b = size;
    let recommended = catalog
        .recommendation
        .as_ref()
        .filter(|r| r.family == b.family && r.model == b.model)
        .map(|r| r.why.clone());
    let dl: Option<ModelDownload> = m
        .download
        .clone()
        .filter(|d| d.plan.family == b.family && d.plan.model == b.model);
    let busy = m.download.as_ref().is_some_and(|d| d.running());
    let run_active = app.live.read().is_some() || app.tune.read().running();
    let (fit_class, fit_text, fit_tip) = match b.fits {
        Some(true) => ("fit fit-good", "Fits", "Strata says this computer's RAM and graphics memory hold it"),
        Some(false) => ("fit fit-partial", "May run slower", "Strata says part of it would be read from the SSD while it writes"),
        None => ("fit", "", ""),
    };
    let memory = b.memory_gb.map(|g| format!("{g:.0} GB")).unwrap_or_default();
    let full = format!("{family_title} {}", b.model);
    let family = b.family.clone();
    let model = b.model.clone();
    rsx! {
        div { class: "sv-row", "data-family": "{b.family}", "data-model": "{b.model}",
            div { class: "sv-name",
                div { class: "sv-name-line",
                    span { class: "hf-quant-name", "{b.model}" }
                    if let Some(why) = recommended { span { class: "tag tag-ok", title: "{why}", "Recommended" } }
                    if b.experimental { span { class: "tag", "Experimental" } }
                }
                if !b.about.is_empty() { span { class: "sv-about", title: "{b.about}", "{b.about}" } }
            }
            span { class: "sv-num", title: "Download", "{b.download_gb:.1} GB" }
            span { class: "sv-num", title: "RAM and graphics memory it needs together", "{memory}" }
            span { class: "sv-fit", if !fit_text.is_empty() { span { class: fit_class, title: fit_tip, "{fit_text}" } } }
            div { class: "sv-act",
                if b.installed && dl.is_none() {
                    span { class: "muted small", "Installed" }
                } else if let Some(d) = dl.filter(|d| d.running()) {
                    {
                        let pct = d.file.as_ref().filter(|f| f.2 > 0).map(|f| f.1 * 100 / f.2).unwrap_or(0);
                        rsx! { span { class: "muted small", "Downloading {pct}%" } }
                    }
                } else {
                    button { class: "btn small primary strata-download",
                        disabled: busy || run_active,
                        title: if busy { "Another model is downloading" } else if run_active { SETUP_WAITS } else { "" },
                        onclick: move |_| {
                            confirm.set(Some(Confirm::Download { title: full.clone(), plan: None }));
                            let (family, model) = (family.clone(), model.clone());
                            let dir = app.config.peek().strata.data_dir();
                            spawn(async move {
                                let plan = tokio::spawn(async move { crate::strata::catalog::plan(&family, &model, &dir).await })
                                    .await
                                    .map_err(|e| e.to_string())
                                    .and_then(|r| r.map_err(|e| format!("{e:#}")));
                                if let Some(Confirm::Download { plan: p, .. }) = confirm.write().as_mut() {
                                    *p = Some(plan);
                                }
                            });
                        },
                        Icon { name: "download", size: 13 }
                        "Download"
                    }
                }
            }
        }
    }
}

/// Strata's contexts in tokens as people say them: 32768 → "32K", 131072 → "128K".
fn ctx_label(n: u64) -> String {
    if n >= 1 << 20 && n.is_multiple_of(1 << 20) {
        format!("{}M", n >> 20)
    } else if n.is_multiple_of(1024) {
        format!("{}K", n >> 10)
    } else {
        super::ctx_short(n)
    }
}

/// "Name: https://…" → (name, URL).
fn split_license(l: &str) -> (String, Option<String>) {
    match l.find("http") {
        Some(i) => (l[..i].trim().trim_end_matches(':').trim().to_string(), Some(l[i..].trim().to_string())),
        None => (l.to_string(), None),
    }
}

/// "Download …?" with Strata's plan, and "Delete …?" with what goes.
#[component]
fn ConfirmDialog() -> Element {
    let app = use_app();
    let core = use_core();
    let mut confirm = use_context::<Signal<Option<Confirm>>>();
    let Some(c) = confirm() else { return rsx! {} };
    let mut close = move || confirm.set(None);
    let dir = app.config.read().strata.data_dir();
    // The main button when it can be pressed, else Cancel: Escape then closes the dialog.
    document::eval("setTimeout(() => (document.querySelector('.confirm-modal .btn.danger-fill:not(:disabled)') || document.querySelector('.confirm-modal .btn'))?.focus(), 30)");
    let body = match c {
        Confirm::Download { title, plan } => {
            let ready = plan.clone().and_then(|p| p.ok());
            let run_active = app.live.read().is_some() || app.tune.read().running();
            let ok = ready.as_ref().is_some_and(|p| p.disk_short.is_none()) && !run_active;
            // Setup measures the graphics memory free when it starts.
            let loaded = !matches!(*app.server.read(), crate::ui::state::ServerStatus::Stopped)
                && app.config.read().model_source != crate::config::ModelSource::OpenRouter;
            rsx! {
                div { class: "confirm-title", "Download {title}?" }
                match plan.clone() {
                    None => rsx! { div { class: "working", span { class: "spinner" } "Asking Strata what it needs…" } },
                    Some(Err(e)) => rsx! { div { class: "error-text", "{e}" } },
                    Some(Ok(p)) => {
                        let left = p.download_left_gb.unwrap_or(p.download_gb);
                        let free = p.disk_free_gb.map(|f| format!(" ({f:.0} GB free)")).unwrap_or_default();
                        let mut facts = vec![format!("{} context", ctx_label(p.context))];
                        if p.images != "no" && !p.images.is_empty() {
                            facts.push("reads images".into());
                        }
                        let facts = facts.join(" · ");
                        let license = p.license.as_deref().map(split_license);
                        rsx! {
                            div { class: "confirm-text", id: "strata-plan",
                                "{left:.1} GB to download into {dir.display()}{free}. Setting it up needs about {p.disk_needed_gb:.0} GB of disk. {facts}."
                            }
                            if p.already_installed { div { class: "confirm-text", "It is installed already: this checks its files and gets what is missing." } }
                            if p.fits == Some(false) {
                                div { class: "confirm-text", "Strata says it may run slower on this computer: part of it is read from the SSD while it writes." }
                            }
                            if p.experimental { div { class: "confirm-text", "Strata marks it experimental." } }
                            if let Some((name, url)) = license {
                                div { class: "confirm-text", id: "strata-license",
                                    "License: "
                                    if let Some(u) = url {
                                        a { class: "link", href: "#", title: "{u}", onclick: move |e| { e.prevent_default(); super::open_url(u.clone()); }, "{name}" }
                                    } else {
                                        "{name}"
                                    }
                                }
                            }
                            if let Some(s) = &p.disk_short { div { class: "error-text", id: "strata-disk-short", "{s}" } }
                            if run_active {
                                div { class: "confirm-text", id: "strata-setup-waits", "{SETUP_WAITS}." }
                            } else if loaded {
                                div { class: "confirm-text", id: "strata-unloads",
                                    "The model in use is unloaded first: Strata sets the new one up for the graphics memory that is free. The next message loads it again."
                                }
                            }
                        }
                    }
                }
                div { class: "confirm-actions",
                    button { class: "btn", onclick: move |_| close(), "Cancel" }
                    button { class: "btn danger-fill", id: "strata-confirm-download", disabled: !ok,
                        onclick: move |_| {
                            if let Some(p) = ready.clone() {
                                actions::strata_download(app, core.clone(), p);
                            }
                            close();
                        },
                        "Download"
                    }
                }
            }
        }
        Confirm::Remove { id, title, plan } => {
            let ok = matches!(plan, Some(Ok(_)));
            rsx! {
                div { class: "confirm-title", "Delete {title}?" }
                match plan.clone() {
                    None => rsx! { div { class: "working", span { class: "spinner" } "Asking Strata what goes…" } },
                    Some(Err(e)) => rsx! { div { class: "error-text", "{e}" } },
                    Some(Ok(p)) => {
                        let files: Vec<(String, u64)> = p
                            .remove
                            .iter()
                            .map(|(f, b)| (std::path::Path::new(f).file_name().map(|n| n.to_string_lossy().to_string()).unwrap_or_else(|| f.clone()), *b))
                            .collect();
                        rsx! {
                            div { class: "confirm-text",
                                "This frees {human_size(p.bytes())}. Files another Strata model uses stay. You can download it again from this page."
                            }
                            div { class: "mp-files",
                                for (name, size) in files.into_iter() {
                                    div { key: "{name}", class: "mp-file",
                                        Icon { name: "file", size: 13 }
                                        span { class: "ellipsis", "{name}" }
                                        if size > 0 { span { class: "muted", "{human_size(size)}" } }
                                    }
                                }
                            }
                        }
                    }
                }
                div { class: "confirm-actions",
                    button { class: "btn", onclick: move |_| close(), "Cancel" }
                    button { class: "btn danger-fill", id: "strata-confirm-delete", disabled: !ok,
                        onclick: move |_| {
                            actions::strata_remove_model(app, core.clone(), id.clone());
                            close();
                        },
                        "Delete"
                    }
                }
            }
        }
    };
    rsx! {
        div { class: "modal-backdrop", onclick: move |_| close(),
            div { class: "modal confirm-modal", id: "strata-confirm", onclick: move |e: MouseEvent| e.stop_propagation(),
                onkeydown: move |e: KeyboardEvent| if e.key() == Key::Escape { close() },
                {body}
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{ctx_label, split_license};

    #[test]
    fn context_labels() {
        assert_eq!(ctx_label(32768), "32K");
        assert_eq!(ctx_label(131072), "128K");
        assert_eq!(ctx_label(204800), "200K");
        assert_eq!(ctx_label(1 << 20), "1M");
        assert_eq!(ctx_label(50000), "50K");
    }

    #[test]
    fn license_name_and_link() {
        assert_eq!(
            split_license("Thinking Machines Inkling-2-Mini: https://huggingface.co/thinkingmachines/Inkling-2-Mini"),
            ("Thinking Machines Inkling-2-Mini".into(), Some("https://huggingface.co/thinkingmachines/Inkling-2-Mini".into()))
        );
        assert_eq!(split_license("MIT"), ("MIT".into(), None));
    }
}
