//! Hugging Face downloads: GGUF repos (trending until the user searches), and a
//! repo's quantizations with how each would run here.

use dioxus::prelude::*;

use super::{SectionHead, ctx_short};
use crate::models::download::{self, Fit, human_size};
use crate::models::hf::{self, RepoFiles, RepoInfo, RepoSort, Variant};
use crate::ui::actions;
use crate::ui::composer::split_quant;
use crate::ui::icons::Icon;
use crate::ui::state::use_app;

/// Wait this long after the last keystroke before searching.
const TYPING_PAUSE: std::time::Duration = std::time::Duration::from_millis(350);

/// "Updated 3 days ago".
fn updated_label(r: &RepoInfo) -> Option<String> {
    let t = r.updated()?.with_timezone(&chrono::Local);
    Some(format!("Updated {}", crate::ui::transcript::ago(t, chrono::Local::now())))
}

/// "27.3B parameters · 262K context · Updated 3 days ago".
fn repo_facts(r: &RepoInfo) -> String {
    [
        r.params().map(|p| format!("{} parameters", hf::params_label(p))),
        r.context().map(|c| format!("{} context", ctx_short(c))),
        updated_label(r),
    ]
    .into_iter()
    .flatten()
    .collect::<Vec<_>>()
    .join(" · ")
}

/// Repos with a model downloaded already (folder names in the models folder).
fn downloaded_repos() -> Vec<String> {
    download::local_models()
        .into_iter()
        .filter_map(|m| hf::repo_for_model(&m.path))
        .collect()
}

#[component]
pub fn HfBrowser() -> Element {
    let app = use_app();
    let mut query = use_signal(String::new);
    let mut sort = use_signal(RepoSort::default);
    let mut vision = use_signal(|| false);
    let mut selected = use_signal(|| None::<RepoInfo>);
    let results = use_resource(move || {
        let q = query();
        let s = sort();
        async move {
            // A new keystroke restarts this: only the pause after the last one searches.
            if !q.trim().is_empty() {
                tokio::time::sleep(TYPING_PAUSE).await;
            }
            tokio::spawn(async move { hf::search(&q, s).await })
                .await
                .map_err(|e| e.to_string())
                .and_then(|r| r.map_err(|e| format!("{e:#}")))
        }
    });
    let rev = app.models_rev;
    let have = use_resource(move || {
        let _ = rev.read();
        async move { tokio::task::spawn_blocking(downloaded_repos).await.unwrap_or_default() }
    });
    let have = have.read().clone().unwrap_or_default();
    let state = results.read().clone();
    let searching = !query.read().trim().is_empty();
    let chip = |on: bool| if on { "chip on" } else { "chip" };
    rsx! {
        SectionHead { title: "Download from Hugging Face", id: "hf-head" }
        div { class: "mp-box mp-browse", id: "hf",
            if let Some(repo) = selected() {
                RepoDetail { repo, on_back: move |_| selected.set(None) }
            } else {
                div { class: "mp-tools",
                    div { class: "mp-search",
                        Icon { name: "search", size: 16 }
                        input { class: "mp-search-input", id: "hf-search", placeholder: "Search GGUF models, e.g. qwen coder",
                            // Back from a repo: the search typed before (uncontrolled input).
                            onmounted: move |_| {
                                let q = query.peek().clone();
                                if !q.is_empty() {
                                    document::eval(&format!("document.getElementById('hf-search').value = {}", serde_json::to_string(&q).unwrap()));
                                }
                            },
                            oninput: move |e| query.set(e.value()) }
                    }
                    div { class: "mp-filters",
                        div { class: "segmented", id: "hf-sort",
                            for (s, label) in [(RepoSort::Trending, "Trending"), (RepoSort::Downloads, "Most downloads"), (RepoSort::Likes, "Most liked"), (RepoSort::Newest, "Newest")] {
                                button { key: "{label}", class: if sort() == s { "on" } else { "" }, onclick: move |_| sort.set(s), "{label}" }
                            }
                        }
                        span { class: "curated-gap" }
                        button { class: chip(vision()), id: "hf-vision", onclick: move |_| vision.toggle(), "Reads images" }
                    }
                }
                match state {
                    None => rsx! { div { class: "working mp-pad", span { class: "spinner" } if searching { "Searching…" } else { "Loading…" } } },
                    Some(Err(e)) => rsx! { div { class: "error-text mp-pad", "{e}" } },
                    Some(Ok(list)) => {
                        let list: Vec<RepoInfo> = list.into_iter().filter(|r| !vision() || r.vision()).collect();
                        rsx! {
                            if list.is_empty() {
                                div { class: "mp-empty muted", "Nothing found. Try other words." }
                            }
                            div { class: "rows hf-list", id: "hf-results",
                                for r in list.into_iter() {
                                    {
                                        let facts = repo_facts(&r);
                                        let downloaded = have.contains(&r.id);
                                        let r2 = r.clone();
                                        rsx! {
                                            div { key: "{r.id}", class: "row clickable", "data-id": "{r.id}", title: "{r.id}",
                                                onclick: move |_| selected.set(Some(r2.clone())),
                                                div { class: "row-main",
                                                    div { class: "row-title",
                                                        span { class: "mp-name", "{r.name()}" }
                                                        span { class: "or-maker", "{r.author()}" }
                                                    }
                                                    div { class: "row-sub", "{facts}" }
                                                }
                                                if r.vision() { span { class: "tag", title: "Reads images", "Vision" } }
                                                if downloaded { span { class: "tag tag-ok", title: "A model of this repo is on this computer", "Downloaded" } }
                                                span { class: "hf-stat", title: "{r.downloads} downloads", Icon { name: "download", size: 13 } "{hf::count_label(r.downloads)}" }
                                                span { class: "hf-stat", title: "{r.likes} likes", Icon { name: "heart", size: 13 } "{hf::count_label(r.likes)}" }
                                                Icon { name: "chevron-right", size: 16 }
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

/// A quantization's name without the model's: "Ternary-Bonsai-27B-PTQ1_0" in
/// the repo of "Ternary-Bonsai-27B" is "PTQ1_0"; else its quantization suffix.
fn variant_name(label: &str, model: &str) -> String {
    if !model.is_empty()
        && label.to_lowercase().starts_with(&model.to_lowercase())
        && let Some(rest) = label.get(model.len()..).map(|r| r.trim_start_matches(['-', '_', '.']))
        && !rest.is_empty()
    {
        return rest.to_string();
    }
    match split_quant(label) {
        (_, q) if !q.is_empty() => q,
        _ => label.to_string(),
    }
}

/// The best quantization to download: the largest that runs all on the GPU.
fn recommended(variants: &[Variant], vram: Option<u64>, ram: Option<u64>) -> Option<String> {
    variants
        .iter()
        .filter(|v| download::fit(v.loaded_size(), vram, ram) == Fit::Gpu)
        .max_by_key(|v| v.total_size)
        .map(|v| v.label.clone())
}

/// What a repo offers: every quantization with its size, how it would run here,
/// and its download.
#[component]
fn RepoDetail(repo: RepoInfo, on_back: EventHandler<MouseEvent>) -> Element {
    let app = use_app();
    let id = repo.id.clone();
    let files = use_resource(use_reactive!(|id| async move {
        tokio::spawn(async move { hf::repo_files(&id).await })
            .await
            .map_err(|e| e.to_string())
            .and_then(|r| r.map_err(|e| format!("{e:#}")))
    }));
    let mut with_vision = use_signal(|| true);
    let rev = app.models_rev;
    let dir = download::repo_dir(&repo.id);
    let dir2 = dir.clone();
    // A projector already downloaded for this repo.
    let have_projector = use_resource(move || {
        let _ = rev.read();
        let dir = dir2.clone();
        async move {
            tokio::task::spawn_blocking(move || {
                std::fs::read_dir(&dir)
                    .map(|d| {
                        d.flatten().any(|e| {
                            let n = e.file_name().to_string_lossy().to_lowercase();
                            n.ends_with(".gguf") && n.contains("mmproj")
                        })
                    })
                    .unwrap_or(false)
            })
            .await
            .unwrap_or(false)
        }
    });
    let have_projector = have_projector.read().unwrap_or(false);
    let vram = crate::llama::gpu::known_total_mib().map(|m| m * 1024 * 1024);
    let ram = download::ram_total();
    let current = app.config.read().model_path.clone();
    let on_local = app.config.read().model_source == crate::config::ModelSource::Local;
    let downloads = app.downloads.read().clone();
    let hw = match (vram, ram) {
        (Some(v), Some(r)) => format!("This computer: {} of GPU memory, {} of RAM.", human_size(v), human_size(r)),
        (None, Some(r)) => format!("No GPU memory found; {} of RAM.", human_size(r)),
        _ => String::new(),
    };
    let url = hf::repo_url(&repo.id);
    let stats = format!("{} downloads · {} likes", hf::count_label(repo.downloads), hf::count_label(repo.likes));
    let facts = repo_facts(&repo);
    let state = files.read().clone();
    rsx! {
        div { class: "hf-detail", id: "hf-detail", "data-id": "{repo.id}",
            div { class: "hf-detail-top",
                button { class: "btn small ghost", id: "hf-back", onclick: move |e| on_back.call(e), Icon { name: "back", size: 14 } "Results" }
                span { class: "curated-gap" }
                button { class: "btn small ghost", title: "{url}", onclick: move |_| super::open_url(url.clone()),
                    "Open on Hugging Face" Icon { name: "external", size: 13 }
                }
            }
            div { class: "hf-title",
                span { class: "hf-title-name", "{repo.name()}" }
                span { class: "or-maker", "{repo.author()}" }
                if repo.vision() { span { class: "tag", "Vision" } }
            }
            div { class: "row-sub hf-facts", if facts.is_empty() { "{stats}" } else { "{facts} · {stats}" } }
            if !hw.is_empty() { div { class: "hf-hw muted", "{hw}" } }
            match state {
                None => rsx! { div { class: "working", span { class: "spinner" } "Listing files…" } },
                Some(Err(e)) => rsx! { div { class: "error-text", "{e}" } },
                Some(Ok(RepoFiles { variants, mmproj })) => {
                    let best = recommended(&variants, vram, ram);
                    let projector = mmproj.first().cloned();
                    rsx! {
                        if let Some(p) = projector.clone() {
                            if have_projector {
                                div { class: "hf-vision muted", Icon { name: "check", size: 14 } "Vision projector downloaded: the model can read images." }
                            } else {
                                label { class: "hf-vision", id: "hf-with-vision",
                                    input { r#type: "checkbox", checked: with_vision(), onchange: move |e| with_vision.set(e.checked()) }
                                    span { "Also download the vision projector ({human_size(p.size)}), so the model can read images" }
                                }
                            }
                        }
                        if variants.is_empty() {
                            div { class: "mp-empty muted", "This repo has no GGUF model files." }
                        }
                        div { class: "hf-variants", id: "hf-variants",
                            for v in variants.into_iter() {
                                {
                                    let quant = variant_name(&v.label, repo.name());
                                    let fit = download::fit(v.loaded_size(), vram, ram);
                                    let (fit_class, fit_text, fit_tip) = match fit {
                                        Fit::Gpu => ("fit fit-good", "Fits on the GPU", "Runs all on the GPU, with room for the context"),
                                        Fit::Partial => ("fit fit-partial", "Partly on the CPU", "Some layers run from RAM: slower (mixture-of-experts models much less so)"),
                                        Fit::TooLarge => ("fit fit-bad", "Too large", "Bigger than GPU memory and RAM together"),
                                        Fit::Unknown => ("fit fit-unknown", "", ""),
                                    };
                                    // The n-gram table llama.cpp reads from disk as it goes.
                                    let fit_tip = if v.on_disk > 0 && !fit_text.is_empty() {
                                        format!("{fit_tip}. The {} n-gram table stays on disk; llama.cpp reads it as needed", human_size(v.on_disk))
                                    } else {
                                        fit_tip.to_string()
                                    };
                                    let first = v.files.first().map(|f| dir.join(f.path.rsplit('/').next().unwrap_or(&f.path)));
                                    let local = first.clone().filter(|p| p.is_file());
                                    let key = format!("{}/{}", v.repo, v.label);
                                    let dl = downloads.iter().find(|d| d.key == key).cloned();
                                    let is_best = best.as_deref() == Some(v.label.as_str());
                                    let active = on_local && local.is_some() && current == local;
                                    let v2 = v.clone();
                                    let projector = projector.clone().filter(|_| with_vision() && !have_projector);
                                    let repo_id = v.repo.clone();
                                    rsx! {
                                        div { key: "{v.label}", class: if active { "hf-variant active" } else { "hf-variant" }, "data-label": "{v.label}", title: "{v.label}",
                                            div { class: "hf-quant",
                                                span { class: "hf-quant-name", "{quant}" }
                                                if is_best { span { class: "tag tag-ok", title: "The largest that runs all on the GPU", "Best fit" } }
                                                if v.files.len() > 1 { span { class: "muted small", "{v.files.len()} parts" } }
                                                if v.on_disk > 0 {
                                                    span { class: "muted small hf-on-disk", title: "The n-gram table ({human_size(v.on_disk)}): llama.cpp reads it from disk as tokens need it, so it takes no GPU memory and little RAM",
                                                        "table read from disk"
                                                    }
                                                }
                                            }
                                            span { class: "hf-size", "{human_size(v.total_size)}" }
                                            span { class: "hf-fit", if !fit_text.is_empty() { span { class: fit_class, title: fit_tip, "{fit_text}" } } }
                                            div { class: "hf-act",
                                                if let Some(path) = local.clone().filter(|_| dl.as_ref().is_none_or(|d| d.done)) {
                                                    if active {
                                                        span { class: "badge", "Active" }
                                                    } else {
                                                        span { class: "muted small", "Downloaded" }
                                                        button { class: "btn small primary", onclick: move |_| actions::select_model(app, path.clone()), "Use" }
                                                    }
                                                } else if let Some(d) = dl.clone().filter(|d| !d.done && d.error.is_none()) {
                                                    {
                                                        let pct = if d.total > 0 { d.downloaded as f64 / d.total as f64 * 100.0 } else { 0.0 };
                                                        let cancel = d.cancel.clone();
                                                        rsx! {
                                                            div { class: "hf-progress", title: "{human_size(d.downloaded)} of {human_size(d.total)}",
                                                                div { class: "progress", div { class: "progress-fill", style: "width: {pct:.1}%" } }
                                                                span { class: "muted small", "{pct:.0}%" }
                                                            }
                                                            button { class: "btn small", onclick: move |_| cancel.cancel(), "Cancel" }
                                                        }
                                                    }
                                                } else {
                                                    if let Some(e) = dl.as_ref().and_then(|d| d.error.clone()) {
                                                        span { class: "error-sub small", title: "{e}", "Failed" }
                                                    }
                                                    button { class: "btn small primary hf-download",
                                                        title: if fit == Fit::TooLarge { "Bigger than this computer can run" } else { "" },
                                                        onclick: move |_| {
                                                            actions::start_download(app, v2.clone());
                                                            if let Some(p) = &projector {
                                                                actions::start_download(app, hf::mmproj_variant(&repo_id, p));
                                                            }
                                                        },
                                                        Icon { name: "download", size: 13 }
                                                        if dl.as_ref().is_some_and(|d| d.error.is_some()) { "Resume" } else { "Download" }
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
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn quantization_names() {
        assert_eq!(variant_name("Ternary-Bonsai-2.5-27B-PTQ1_0", "Ternary-Bonsai-2.5-27B"), "PTQ1_0");
        assert_eq!(variant_name("qwen3.8-27b-UD-Q4_K_XL", "Qwen3.8-27B"), "UD-Q4_K_XL");
        assert_eq!(variant_name("Q2_0-mtp", "Ternary-Bonsai-2.5-27B"), "Q2_0-mtp");
        assert_eq!(variant_name("Other-Q8_0", "Coder"), "Q8_0");
        assert_eq!(variant_name("weird", "Coder"), "weird");
    }

    #[test]
    fn recommends_the_largest_that_fits_the_gpu() {
        let gib = 1u64 << 30;
        let v = |label: &str, size: u64| Variant { repo: "r".into(), label: label.into(), files: Vec::new(), total_size: size, on_disk: 0 };
        let list = [v("m-Q2_K", 8 * gib), v("m-Q4_K_M", 13 * gib), v("m-Q8_0", 24 * gib)];
        assert_eq!(recommended(&list, Some(16 * gib), Some(64 * gib)).as_deref(), Some("m-Q4_K_M"));
        assert_eq!(recommended(&list, Some(8 * gib), Some(64 * gib)), None, "none fits all on the GPU");
        assert_eq!(recommended(&list, None, None), None);
    }
}
