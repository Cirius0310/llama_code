//! The "On this computer" tab: disk use, downloads in progress, the models here
//! (use, add vision, show, delete), unused files, and Hugging Face downloads.

use std::path::PathBuf;

use dioxus::prelude::*;

use super::{SectionHead, ctx_short};
use crate::models::download::{self, Leftover, LeftoverKind, LocalModel, human_size};
use crate::models::{gguf, hf};
use crate::ui::actions;
use crate::ui::composer::split_quant;
use crate::ui::icons::Icon;
use crate::ui::state::use_app;
use crate::ui::widgets::{MenuItem, MenuSeparator, Popover, open_external};

/// A model found on disk, with what its file says about it.
#[derive(Clone, PartialEq)]
pub(super) struct Installed {
    pub model: LocalModel,
    /// A vision projector sits next to it.
    pub vision: bool,
    pub info: Option<gguf::ModelInfo>,
    /// In the app's own models folder: it can be deleted here.
    pub ours: bool,
}

/// What a look at the disk found.
#[derive(Clone, PartialEq, Default)]
struct Scan {
    models: Vec<Installed>,
    leftovers: Vec<Leftover>,
    free: Option<u64>,
}

fn scan() -> Scan {
    let root = crate::config::models_dir();
    let models = download::local_models()
        .into_iter()
        .map(|m| Installed {
            vision: download::find_mmproj(&m.path).is_some(),
            info: gguf::cached_info(&m.path),
            ours: m.path.starts_with(&root),
            model: m,
        })
        .collect();
    Scan {
        models,
        leftovers: download::leftovers(),
        free: download::disk_free(&root),
    }
}

/// Files waiting for the user to confirm their deletion.
#[derive(Clone, PartialEq)]
struct PendingDelete {
    title: String,
    text: String,
    files: Vec<(PathBuf, u64)>,
    /// The model these files are, if they are one.
    model: Option<PathBuf>,
}

#[component]
pub fn LocalTab() -> Element {
    let app = use_app();
    let rev = app.models_rev;
    // Scanning model folders touches the disk: off the UI thread.
    let scanned = use_resource(move || {
        let _ = rev.read();
        async move { tokio::task::spawn_blocking(scan).await.unwrap_or_default() }
    });
    use_context_provider(|| Signal::new(None::<PendingDelete>));
    let s = scanned.read().clone();
    let done = s.is_some();
    let s = s.unwrap_or_default();
    let size: u64 = s.models.iter().map(|m| m.model.size).sum();
    rsx! {
        Summary { count: s.models.len(), size, free: s.free, done }
        Downloads {}
        Models { models: s.models, done }
        Leftovers { leftovers: s.leftovers }
        super::huggingface::HfBrowser {}
        DeleteDialog {}
    }
}

/// How many models, how much space, and the folder.
#[component]
fn Summary(count: usize, size: u64, free: Option<u64>, done: bool) -> Element {
    let app = use_app();
    let mut rev = app.models_rev;
    let what = match count {
        _ if !done => "Looking for models…".to_string(),
        0 => "No models yet".to_string(),
        1 => format!("1 model · {}", human_size(size)),
        n => format!("{n} models · {}", human_size(size)),
    };
    rsx! {
        div { class: "mp-summary", id: "local-summary",
            Icon { name: "laptop", size: 16 }
            span { class: "mp-summary-main", "{what}" }
            if let Some(f) = free { span { class: "muted", "{human_size(f)} free on this disk" } }
            span { class: "curated-gap" }
            button { class: "btn small ghost", title: "{crate::config::models_dir().display()}",
                onclick: move |_| {
                    let dir = crate::config::models_dir();
                    let _ = std::fs::create_dir_all(&dir);
                    open_external(dir);
                },
                Icon { name: "folder", size: 14 } "Open folder"
            }
            button { class: "btn small ghost", id: "local-rescan", title: "Look for models again", onclick: move |_| rev += 1,
                Icon { name: "refresh", size: 14 } "Rescan"
            }
        }
    }
}

#[component]
fn Downloads() -> Element {
    let app = use_app();
    let mut downloads = app.downloads;
    if downloads.read().is_empty() {
        return rsx! {};
    }
    let finished = downloads.read().iter().any(|d| d.done || d.error.is_some());
    rsx! {
        SectionHead { title: "Downloads",
            if finished {
                button { class: "btn small ghost", onclick: move |_| downloads.write().retain(|d| !d.done && d.error.is_none()), "Clear finished" }
            }
        }
        div { class: "mp-box rows", id: "mp-downloads",
            for d in downloads.read().iter().cloned() {
                {
                    let pct = if d.total > 0 { d.downloaded as f64 / d.total as f64 * 100.0 } else { 0.0 };
                    let cancel = d.cancel.clone();
                    let variant = d.variant.clone();
                    let (name, quant) = split_quant(&d.variant.label);
                    rsx! {
                        div { key: "{d.key}", class: "row",
                            div { class: "row-main",
                                div { class: "row-title", span { "{name}" } if !quant.is_empty() { span { class: "mp-quant", "{quant}" } } }
                                div { class: "progress", div { class: if d.error.is_some() { "progress-fill failed" } else { "progress-fill" }, style: "width: {pct:.1}%" } }
                                div { class: if d.error.is_some() { "row-sub error-sub" } else { "row-sub" },
                                    if d.done {
                                        "Done · {human_size(d.total)} · {d.variant.repo}"
                                    } else if let Some(e) = &d.error {
                                        "{e}"
                                    } else {
                                        "{human_size(d.downloaded)} of {human_size(d.total)} ({pct:.0}%) · {d.variant.repo}"
                                    }
                                }
                            }
                            if !d.done && d.error.is_none() {
                                button { class: "btn small", onclick: move |_| cancel.cancel(), "Cancel" }
                            } else if d.error.is_some() {
                                button { class: "btn small primary", onclick: move |_| actions::start_download(app, variant.clone()), "Resume" }
                            }
                        }
                    }
                }
            }
        }
    }
}

/// "262K context · MTP" and so on, from what the file says.
fn model_facts(m: &Installed) -> String {
    let mut parts = vec![human_size(m.model.size)];
    if let Some(c) = m.info.as_ref().and_then(|i| i.context_length) {
        parts.push(format!("{} context", ctx_short(c)));
    }
    if !m.ours {
        parts.push(format!("in the {}", m.model.source));
    }
    parts.join(" · ")
}

#[component]
fn Models(models: Vec<Installed>, done: bool) -> Element {
    let app = use_app();
    let mut pending = use_context::<Signal<Option<PendingDelete>>>();
    let (current, on_local) = {
        let cfg = app.config.read();
        (cfg.model_path.clone(), cfg.model_source == crate::config::ModelSource::Local)
    };
    let busy = app.live.read().is_some();
    let n = models.len();
    rsx! {
        SectionHead { title: "On this computer", note: if n > 0 { "Listed in the composer's model menu".to_string() } else { String::new() } }
        div { class: "mp-box rows", id: "local-models",
            if done && models.is_empty() {
                div { class: "mp-empty muted", "No models yet. Download one from Hugging Face below." }
            }
            for (i, m) in models.into_iter().enumerate() {
                {
                    let active = on_local && current.as_ref() == Some(&m.model.path);
                    let (name, quant) = split_quant(&m.model.name);
                    let path = m.model.path.clone();
                    let path_use = path.clone();
                    let row_key = path.display().to_string();
                    let folder = path.parent().map(|p| p.to_path_buf()).unwrap_or_default();
                    let repo = hf::repo_for_model(&path);
                    let repo_vision = repo.clone().filter(|_| !m.vision);
                    let facts = model_facts(&m);
                    let mtp = m.info.as_ref().is_some_and(|i| i.mtp);
                    let display = if quant.is_empty() { name.clone() } else { format!("{name} {quant}") };
                    let ours = m.ours;
                    rsx! {
                        div { key: "{row_key}", class: if active { "row active" } else { "row" }, "data-name": "{m.model.name}", title: "{row_key}",
                            div { class: "row-main",
                                div { class: "row-title",
                                    span { class: "mp-name", "{name}" }
                                    if !quant.is_empty() { span { class: "mp-quant", "{quant}" } }
                                }
                                div { class: "row-sub", "{facts}" }
                            }
                            if m.vision { span { class: "tag", title: "Has a vision projector: can read images", "Vision" } }
                            if mtp { span { class: "tag", title: "Has a multi-token prediction head: generates faster", "MTP" } }
                            if let Some(r) = repo_vision.clone() {
                                button { class: "btn small ghost", title: "Download the vision projector (mmproj) from {r}, so the model can read images",
                                    onclick: move |_| actions::start_mmproj_download(app, r.clone()),
                                    "Add vision"
                                }
                            }
                            if active {
                                span { class: "badge", "Active" }
                            } else {
                                button { class: "btn small primary", onclick: move |_| actions::select_model(app, path_use.clone()), "Use" }
                            }
                            Popover { id: "local-menu-{i}", placement: "float",
                                trigger: rsx! { button { class: "mp-more-btn", title: "More", Icon { name: "dots", size: 16 } } },
                                div { class: "menu-keys", tabindex: "0",
                                    MenuItem { label: "Show in folder", icon: "folder", onclick: move |_| open_external(folder.clone()) }
                                    if let Some(r) = repo.clone() {
                                        MenuItem { label: "Open on Hugging Face", icon: "external", onclick: move |_| super::open_url(hf::repo_url(&r)) }
                                    }
                                    if active {
                                        MenuItem { label: "Model settings…", icon: "settings", onclick: move |_| crate::ui::settings::open(app, "model") }
                                    }
                                    if ours {
                                        MenuSeparator {}
                                        MenuItem { label: "Delete…", icon: "trash", danger: true,
                                            // A run may be using it.
                                            disabled: active && busy,
                                            title: if active && busy { "A run is using it" } else { "" },
                                            onclick: move |_| {
                                                let files = download::delete_plan(&path);
                                                let total: u64 = files.iter().map(|(_, s)| s).sum();
                                                let mut text = format!("This frees {} on disk. You can download it again from Hugging Face.", human_size(total));
                                                if active {
                                                    text.push_str(" It is the model in use: choose another one afterwards.");
                                                }
                                                pending.set(Some(PendingDelete {
                                                    title: format!("Delete {display}?"),
                                                    text,
                                                    files,
                                                    model: Some(path.clone()),
                                                }));
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

/// Unfinished downloads and vision projectors without a model.
#[component]
fn Leftovers(leftovers: Vec<Leftover>) -> Element {
    let app = use_app();
    let mut pending = use_context::<Signal<Option<PendingDelete>>>();
    let mut error = use_signal(|| None::<String>);
    // Folders with a download going on: their files are in use.
    let busy = use_memo(move || {
        app.downloads
            .read()
            .iter()
            .filter(|d| !d.done && d.error.is_none())
            .map(|d| download::repo_dir(&d.variant.repo))
            .collect::<Vec<_>>()
    });
    let list: Vec<Leftover> = leftovers
        .into_iter()
        .filter(|l| !busy.read().iter().any(|d| l.path.parent() == Some(d.as_path())))
        .collect();
    if list.is_empty() {
        return rsx! {};
    }
    let total: u64 = list.iter().map(|l| l.size).sum();
    let all_files: Vec<(PathBuf, u64)> = list.iter().flat_map(|l| l.files().into_iter().map(|f| (f, 0))).collect();
    let n = list.len();
    rsx! {
        SectionHead { title: "Unused files", note: human_size(total), id: "leftovers-head",
            button { class: "btn small", id: "leftovers-delete-all",
                onclick: move |_| pending.set(Some(PendingDelete {
                    title: format!("Delete {n} unused file{}?", if n == 1 { "" } else { "s" }),
                    text: format!("This frees {} on disk. Unfinished downloads start over if you download them again.", human_size(total)),
                    files: all_files.clone(),
                    model: None,
                })),
                "Delete all"
            }
        }
        div { class: "mp-box rows", id: "leftovers",
            if let Some(e) = error() { div { class: "error-text mp-pad", "{e}" } }
            for l in list.into_iter() {
                {
                    let what = match l.kind {
                        LeftoverKind::Unfinished => "Unfinished download",
                        LeftoverKind::Projector => "Vision projector, no model left to use it",
                    };
                    let sub = [Some(what.to_string()), l.repo.clone(), Some(human_size(l.size))]
                        .into_iter()
                        .flatten()
                        .collect::<Vec<_>>()
                        .join(" · ");
                    let name = l.file_name();
                    let can_resume = l.kind == LeftoverKind::Unfinished && l.repo.is_some();
                    let l2 = l.clone();
                    let files: Vec<(PathBuf, u64)> = l.files().into_iter().map(|f| (f, 0)).collect();
                    let size = l.size;
                    let title = name.clone();
                    rsx! {
                        div { key: "{l.path.display()}", class: "row", "data-file": "{name}",
                            div { class: "row-main",
                                div { class: "row-title", "{name}" }
                                div { class: "row-sub", "{sub}" }
                            }
                            if can_resume {
                                button { class: "btn small", title: "Download the rest",
                                    onclick: move |_| {
                                        let l = l2.clone();
                                        error.set(None);
                                        spawn(async move {
                                            match resume_variant(&l).await {
                                                Ok(v) => actions::start_download(app, v),
                                                Err(e) => error.set(Some(e)),
                                            }
                                        });
                                    },
                                    "Resume"
                                }
                            }
                            button { class: "btn small ghost", title: "Delete",
                                onclick: move |_| pending.set(Some(PendingDelete {
                                    title: format!("Delete {title}?"),
                                    text: format!("This frees {} on disk.", human_size(size)),
                                    files: files.clone(),
                                    model: None,
                                })),
                                Icon { name: "trash", size: 14 }
                            }
                        }
                    }
                }
            }
        }
    }
}

/// The download an unfinished file belongs to, from its repo's files.
async fn resume_variant(l: &Leftover) -> Result<hf::Variant, String> {
    let repo = l.repo.clone().ok_or("No Hugging Face repo known for this file.")?;
    let want = l.file_name();
    let r2 = repo.clone();
    let files = tokio::spawn(async move { hf::repo_files(&r2).await })
        .await
        .map_err(|e| e.to_string())?
        .map_err(|e| format!("{e:#}"))?;
    let named = |path: &str| path.rsplit('/').next() == Some(want.as_str());
    files
        .variants
        .into_iter()
        .find(|v| v.files.iter().any(|f| named(&f.path)))
        .or_else(|| files.mmproj.iter().find(|f| named(&f.path)).map(|f| hf::mmproj_variant(&repo, f)))
        .ok_or_else(|| format!("{want} is no longer in {repo} on Hugging Face."))
}

/// "Delete …?" for the files in `PendingDelete`.
#[component]
fn DeleteDialog() -> Element {
    let app = use_app();
    let core = crate::ui::state::use_core();
    let mut pending = use_context::<Signal<Option<PendingDelete>>>();
    let mut error = use_signal(|| None::<String>);
    let mut working = use_signal(|| false);
    let Some(p) = pending() else { return rsx! {} };
    let mut close = move || {
        pending.set(None);
        error.set(None);
    };
    let files: Vec<PathBuf> = p.files.iter().map(|(f, _)| f.clone()).collect();
    let model = p.model.clone();
    let mut delete = move || {
        if working() {
            return;
        }
        working.set(true);
        let files = files.clone();
        let model = model.clone();
        let core = core.clone();
        spawn(async move {
            let res = tokio::task::spawn_blocking(move || download::delete_files(&files))
                .await
                .map_err(|e| e.to_string())
                .and_then(|r| r.map_err(|e| format!("{e:#}")));
            working.set(false);
            match res {
                Ok(()) => {
                    // The model in use is gone: nothing is selected until the user
                    // picks one, and llama-server lets go of it.
                    let mut config = app.config;
                    if model.is_some() && config.peek().model_path == model {
                        config.write().model_path = None;
                        app.save_config();
                        if !app.busy() {
                            actions::unload_model(app, core.clone());
                        }
                    }
                    let mut rev = app.models_rev;
                    rev += 1;
                    pending.set(None);
                    error.set(None);
                }
                Err(e) => error.set(Some(e)),
            }
        });
    };
    document::eval("setTimeout(() => document.querySelector('.confirm-modal .btn.danger-fill')?.focus(), 30)");
    let listed: Vec<(String, u64)> = p
        .files
        .iter()
        .map(|(f, s)| (f.file_name().map(|n| n.to_string_lossy().to_string()).unwrap_or_default(), *s))
        .collect();
    rsx! {
        div { class: "modal-backdrop", onclick: move |_| close(),
            div { class: "modal confirm-modal", id: "delete-files", onclick: move |e: MouseEvent| e.stop_propagation(),
                onkeydown: move |e: KeyboardEvent| if e.key() == Key::Escape { close() },
                div { class: "confirm-title", "{p.title}" }
                div { class: "confirm-text", "{p.text}" }
                div { class: "mp-files",
                    for (name, size) in listed.into_iter() {
                        div { key: "{name}", class: "mp-file",
                            Icon { name: "file", size: 13 }
                            span { class: "ellipsis", "{name}" }
                            if size > 0 { span { class: "muted", "{human_size(size)}" } }
                        }
                    }
                }
                if let Some(e) = error() { div { class: "error-text", "{e}" } }
                div { class: "confirm-actions",
                    button { class: "btn", onclick: move |_| close(), "Cancel" }
                    button { class: "btn danger-fill", disabled: working(), onclick: move |_| delete(), if working() { "Deleting…" } else { "Delete" } }
                }
            }
        }
    }
}
