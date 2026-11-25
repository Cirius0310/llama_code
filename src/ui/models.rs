//! Models page: local models, Hugging Face search and downloads.

use dioxus::prelude::*;

use super::actions;
use super::state::{use_app, use_core};
use crate::models::download::{self, human_size};
use crate::models::hf::{self, RepoInfo, Variant};

#[component]
pub fn ModelsView() -> Element {
    rsx! {
        div { class: "page",
            div { class: "page-inner",
                h1 { "Models" }
                p { class: "muted", "GGUF models run by llama.cpp on this machine." }
                Downloads {}
                LocalModels {}
                HfBrowser {}
            }
        }
    }
}

#[component]
fn LocalModels() -> Element {
    let app = use_app();
    let rev = app.models_rev;
    // Scanning model folders touches the disk: do it off the UI thread, with
    // whether each model has a vision projector.
    let scan = use_resource(move || {
        let _ = rev.read();
        async move {
            tokio::task::spawn_blocking(|| {
                download::local_models()
                    .into_iter()
                    .map(|m| {
                        let vision = download::find_mmproj(&m.path).is_some();
                        (m, vision)
                    })
                    .collect::<Vec<_>>()
            })
            .await
            .unwrap_or_default()
        }
    });
    let models = scan.read().clone().unwrap_or_default();
    let current = app.config.read().model_path.clone();
    let mut confirm = use_signal(|| None::<String>);
    let mut models_rev = app.models_rev;
    rsx! {
        section { class: "card",
            div { class: "card-head",
                h2 { "On this computer" }
                button { class: "btn small", onclick: move |_| *models_rev.write() += 1, "Rescan" }
            }
            if scan.read().is_some() && models.is_empty() {
                p { class: "muted", "No models yet — download one below." }
            }
            div { class: "rows",
                for (m, has_vision) in models.into_iter() {
                    {
                        let active = current.as_ref() == Some(&m.path);
                        let path = m.path.clone();
                        let path_del = m.path.clone();
                        let key = m.path.to_string_lossy().to_string();
                        let key2 = key.clone();
                        let deletable = m.source == "llama_code";
                        let repo = hf::repo_for_model(&m.path);
                        let confirming = confirm.read().as_deref() == Some(key.as_str());
                        rsx! {
                            div { key: "{key}", class: if active { "row active" } else { "row" },
                                div { class: "row-main",
                                    div { class: "row-title", "{m.name}" }
                                    div { class: "row-sub", "{human_size(m.size)} · {m.source} · {m.path.display()}" }
                                }
                                if has_vision {
                                    span { class: "badge subtle", title: "Has a vision projector: can read images", "Vision" }
                                } else if let Some(r) = repo {
                                    button { class: "btn small", title: "Download the vision projector (mmproj) from {r}",
                                        onclick: move |_| actions::start_mmproj_download(app, r.clone()),
                                        "Add vision"
                                    }
                                }
                                if active {
                                    span { class: "badge", "Active" }
                                } else {
                                    button { class: "btn small primary", onclick: move |_| actions::select_model(app, path.clone()), "Use" }
                                }
                                if deletable {
                                    if confirming {
                                        button { class: "btn small danger",
                                            onclick: move |_| {
                                                let _ = std::fs::remove_file(&path_del);
                                                confirm.set(None);
                                                *models_rev.write() += 1;
                                            },
                                            "Confirm delete"
                                        }
                                    } else {
                                        button { class: "btn small ghost", onclick: move |_| confirm.set(Some(key2.clone())), "Delete" }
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

#[component]
fn Downloads() -> Element {
    let app = use_app();
    let mut downloads = app.downloads;
    if downloads.read().is_empty() {
        return rsx! {};
    }
    rsx! {
        section { class: "card",
            div { class: "card-head",
                h2 { "Downloads" }
                button { class: "btn small ghost",
                    onclick: move |_| downloads.write().retain(|d| !d.done && d.error.is_none()),
                    "Clear finished"
                }
            }
            div { class: "rows",
                for d in downloads.read().iter().cloned() {
                    {
                        let pct = if d.total > 0 { d.downloaded as f64 / d.total as f64 * 100.0 } else { 0.0 };
                        let cancel = d.cancel.clone();
                        let variant = d.variant.clone();
                        rsx! {
                            div { key: "{d.key}", class: "row",
                                div { class: "row-main",
                                    div { class: "row-title", "{d.variant.label}" }
                                    div { class: "progress", div { class: "progress-fill", style: "width: {pct:.1}%" } }
                                    div { class: "row-sub",
                                        if d.done {
                                            "Done · {human_size(d.total)}"
                                        } else if let Some(e) = &d.error {
                                            "{e}"
                                        } else {
                                            "{human_size(d.downloaded)} / {human_size(d.total)} ({pct:.0}%)"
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
}

#[component]
fn HfBrowser() -> Element {
    let app = use_app();
    let core = use_core();
    let mut query = use_signal(String::new);
    let mut results = use_signal(Vec::<RepoInfo>::new);
    let mut selected = use_signal(|| None::<String>);
    let mut variants = use_signal(Vec::<Variant>::new);
    let mut loading = use_signal(|| false);
    let mut error = use_signal(|| None::<String>);
    let vram = core.vram_mib.get().copied().flatten().map(|m| m * 1024 * 1024);

    let mut do_search = move |q: String| {
        if q.trim().is_empty() {
            return;
        }
        loading.set(true);
        error.set(None);
        spawn(async move {
            match tokio::spawn(async move { hf::search(&q).await }).await {
                Ok(Ok(r)) => results.set(r),
                Ok(Err(e)) => error.set(Some(e.to_string())),
                Err(e) => error.set(Some(e.to_string())),
            }
            loading.set(false);
        });
    };
    let mut open_repo = move |repo: String| {
        selected.set(Some(repo.clone()));
        variants.set(Vec::new());
        loading.set(true);
        error.set(None);
        spawn(async move {
            match tokio::spawn(async move { hf::list_variants(&repo).await }).await {
                Ok(Ok(v)) => variants.set(v),
                Ok(Err(e)) => error.set(Some(e.to_string())),
                Err(e) => error.set(Some(e.to_string())),
            }
            loading.set(false);
        });
    };

    rsx! {
        section { class: "card",
            div { class: "card-head", h2 { "Download from Hugging Face" } }
            div { class: "search-row",
                input { class: "input", placeholder: "Search GGUF models, e.g. qwen coder",
                    oninput: move |e| query.set(e.value()),
                    onkeydown: move |e: KeyboardEvent| if e.key() == Key::Enter { do_search(query()) },
                }
                button { class: "btn primary", onclick: move |_| do_search(query()), "Search" }
            }
            div { class: "curated",
                span { class: "muted", "Suggested:" }
                for (repo, desc) in hf::CURATED.iter() {
                    button { class: "chip", title: "{desc}", onclick: move |_| open_repo(repo.to_string()),
                        "{repo.split('/').nth(1).unwrap_or(repo).trim_end_matches(\"-GGUF\")}"
                    }
                }
            }
            if let Some(e) = error() { div { class: "error-text", "{e}" } }
            if loading() { div { class: "working", span { class: "spinner" } "Loading…" } }
            if let Some(repo) = selected() {
                div { class: "variants",
                    div { class: "variants-head",
                        strong { "{repo}" }
                        button { class: "btn small ghost", onclick: move |_| selected.set(None), "Close" }
                    }
                    table { class: "table",
                        thead { tr { th { "Quantization" } th { "Size" } th { "Fit" } th {} } }
                        tbody {
                            for v in variants.read().iter().cloned() {
                                {
                                    let (fit_class, fit) = fit_hint(v.total_size, vram);
                                    rsx! {
                                        tr { key: "{v.label}",
                                            td { "{v.label}" if v.files.len() > 1 { span { class: "muted", " ({v.files.len()} parts)" } } }
                                            td { "{human_size(v.total_size)}" }
                                            td { span { class: "fit {fit_class}", "{fit}" } }
                                            td { button { class: "btn small", onclick: move |_| actions::start_download(app, v.clone()), "Download" } }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            } else {
                div { class: "rows",
                    for r in results.read().iter().cloned() {
                        div { key: "{r.id}", class: "row clickable", onclick: move |_| open_repo(r.id.clone()),
                            div { class: "row-main",
                                div { class: "row-title", "{r.id}" }
                                div { class: "row-sub", "{r.downloads} downloads · {r.likes} likes" }
                            }
                            span { class: "tool-chevron", "▸" }
                        }
                    }
                }
            }
        }
    }
}

fn fit_hint(size: u64, vram: Option<u64>) -> (&'static str, &'static str) {
    let Some(vram) = vram else {
        return ("fit-unknown", "—");
    };
    // Leave room for the KV cache and compute buffers.
    if (size as f64) < vram as f64 * 0.8 {
        ("fit-good", "Fits in VRAM")
    } else if (size as f64) < vram as f64 * 2.5 {
        ("fit-partial", "Partial offload")
    } else {
        ("fit-bad", "Very slow")
    }
}
