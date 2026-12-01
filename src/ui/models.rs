//! Models page: local models, Hugging Face search and downloads; OpenRouter's models.

use dioxus::prelude::*;

use super::actions;
use super::state::{use_app, use_core};
use crate::config::ModelSource;
use crate::models::download::{self, human_size};
use crate::models::hf::{self, RepoInfo, Variant};
use crate::openrouter::{self, ModelInfo};

#[component]
pub fn ModelsView() -> Element {
    let app = use_app();
    // Opens on the source in use.
    let start = app.config.peek().model_source;
    let mut tab = use_signal(move || start);
    let t = tab();
    rsx! {
        div { class: "page",
            div { class: "page-inner",
                div { class: "page-head",
                    h1 { "Models" }
                    div { class: "segmented", id: "models-tab",
                        for (s, label) in [(ModelSource::Local, "On this computer"), (ModelSource::OpenRouter, "OpenRouter")] {
                            button { key: "{label}", class: if t == s { "on" } else { "" }, onclick: move |_| tab.set(s), "{label}" }
                        }
                    }
                }
                match t {
                    ModelSource::Local => rsx! {
                        p { class: "muted", "GGUF models run by llama.cpp on this machine." }
                        Downloads {}
                        LocalModels {}
                        HfBrowser {}
                    },
                    ModelSource::OpenRouter => rsx! {
                        p { class: "muted", "Models on OpenRouter's servers, paid per token (some are free). Only models that can use tools are listed: the agent needs them." }
                        OpenRouterModels {}
                    },
                }
            }
        }
    }
}

/// How the OpenRouter list is ordered.
#[derive(Clone, Copy, PartialEq)]
enum Sort {
    Newest,
    Cheapest,
    Context,
}

/// Rows shown at most (the full list is several hundred models).
const SHOWN_MAX: usize = 150;

/// 1,048,576 -> "1M", 262,144 -> "262K".
fn ctx_short(n: u64) -> String {
    if n >= 1_000_000 {
        let m = format!("{:.1}", n as f64 / 1e6);
        format!("{}M", m.trim_end_matches(".0"))
    } else {
        format!("{}K", (n as f64 / 1000.0).round())
    }
}

/// `models` that match every word of `query` (in the id or the name) and the
/// filters, in `sort` order.
fn filter_models(models: &[ModelInfo], query: &str, free: bool, images: bool, thinks: bool, sort: Sort) -> Vec<ModelInfo> {
    let words: Vec<String> = query.split_whitespace().map(str::to_lowercase).collect();
    let mut out: Vec<ModelInfo> = models
        .iter()
        .filter(|m| m.tools)
        .filter(|m| {
            let hay = format!("{} {}", m.id, m.name).to_lowercase();
            words.iter().all(|w| hay.contains(w.as_str()))
        })
        .filter(|m| (!free || m.free()) && (!images || m.vision) && (!thinks || m.reasoning))
        .cloned()
        .collect();
    let price = |m: &ModelInfo| match (m.prompt_price, m.completion_price) {
        (Some(p), Some(c)) => p + c,
        _ => f64::MAX,
    };
    match sort {
        Sort::Newest => out.sort_by_key(|m| std::cmp::Reverse(m.created)),
        Sort::Cheapest => out.sort_by(|a, b| price(a).total_cmp(&price(b))),
        Sort::Context => out.sort_by_key(|m| std::cmp::Reverse(m.context_length)),
    }
    out
}

#[component]
fn OpenRouterModels() -> Element {
    let app = use_app();
    let core = use_core();
    let mut refreshes = use_signal(|| 0u32);
    let list = use_resource(move || async move {
        // Refresh fetches the list again; otherwise the one saved today is used.
        let refresh = refreshes() > 0;
        tokio::spawn(async move { openrouter::models(refresh).await })
            .await
            .map_err(|e| e.to_string())
            .and_then(|r| r.map_err(|e| format!("{e:#}")))
    });
    let mut query = use_signal(String::new);
    let mut free = use_signal(|| false);
    let mut images = use_signal(|| false);
    let mut thinks = use_signal(|| false);
    let mut sort = use_signal(|| Sort::Newest);
    let (current, has_key) = {
        let cfg = app.config.read();
        let current = cfg
            .openrouter
            .model
            .clone()
            .filter(|_| cfg.model_source == ModelSource::OpenRouter);
        (current, openrouter::api_key().is_some())
    };
    let state = list.read().clone();
    let (all, error) = match &state {
        Some(Ok(m)) => (m.iter().filter(|m| m.tools).cloned().collect::<Vec<_>>(), None),
        Some(Err(e)) => (Vec::new(), Some(e.clone())),
        None => (Vec::new(), None),
    };
    let shown = filter_models(&all, &query.read(), free(), images(), thinks(), sort());
    let count = shown.len();
    let total = all.len();
    let chip = |on: bool| if on { "chip on" } else { "chip" };
    rsx! {
        section { class: "card",
            div { class: "card-head",
                h2 { "OpenRouter" }
                button { class: "btn small", id: "or-refresh", onclick: move |_| refreshes += 1, "Refresh" }
            }
            if !has_key {
                div { class: "row-note",
                    span { "Add your OpenRouter API key to run these models." }
                    button { class: "btn small", onclick: move |_| super::settings::open(app, "model"), "Open Settings" }
                }
            }
            div { class: "search-row",
                input { class: "input", id: "or-search", placeholder: "Search models, e.g. qwen coder",
                    oninput: move |e| query.set(e.value()) }
            }
            div { class: "curated",
                button { class: chip(free()), id: "or-free", onclick: move |_| free.toggle(), "Free" }
                button { class: chip(images()), id: "or-images", onclick: move |_| images.toggle(), "Reads images" }
                button { class: chip(thinks()), id: "or-thinks", onclick: move |_| thinks.toggle(), "Thinks" }
                span { class: "curated-gap" }
                div { class: "segmented", id: "or-sort",
                    for (s, label) in [(Sort::Newest, "Newest"), (Sort::Cheapest, "Cheapest"), (Sort::Context, "Most context")] {
                        button { key: "{label}", class: if sort() == s { "on" } else { "" }, onclick: move |_| sort.set(s), "{label}" }
                    }
                }
            }
            if let Some(e) = error { div { class: "error-text", "{e}" } }
            if state.is_none() { div { class: "working", span { class: "spinner" } "Loading OpenRouter's models…" } }
            if total > 0 { p { class: "muted list-count", id: "or-count", "{count} of {total} models" } }
            div { class: "rows", id: "or-models",
                for m in shown.into_iter().take(SHOWN_MAX) {
                    {
                        let active = current.as_deref() == Some(m.id.as_str());
                        let id = m.id.clone();
                        let core = core.clone();
                        let sub = [Some(m.id.clone()), (m.context_length > 0).then(|| format!("{} context", ctx_short(m.context_length))), m.price_line()]
                            .into_iter()
                            .flatten()
                            .collect::<Vec<_>>()
                            .join(" · ");
                        rsx! {
                            div { key: "{m.id}", class: if active { "row active" } else { "row" }, "data-id": "{m.id}",
                                div { class: "row-main",
                                    div { class: "row-title", "{m.name}" }
                                    div { class: "row-sub", "{sub}" }
                                }
                                if m.free() { span { class: "badge subtle", "Free" } }
                                if m.vision { span { class: "badge subtle", title: "Reads images", "Images" } }
                                if m.reasoning { span { class: "badge subtle", title: "Thinks before answering; effort can be set", "Thinks" } }
                                if active {
                                    span { class: "badge", "Active" }
                                } else {
                                    button { class: "btn small primary", onclick: move |_| actions::use_openrouter_model(app, core.clone(), &id), "Use" }
                                }
                            }
                        }
                    }
                }
            }
            if count > SHOWN_MAX {
                p { class: "muted list-count", "Showing the first {SHOWN_MAX}. Search or filter to narrow the list." }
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

#[cfg(test)]
mod tests {
    use super::*;

    fn model(id: &str, created: u64, price: Option<f64>, ctx: u64, vision: bool, reasoning: bool) -> ModelInfo {
        ModelInfo {
            id: id.into(),
            name: format!("Maker: {id}"),
            created,
            context_length: ctx,
            vision,
            tools: true,
            reasoning,
            prompt_price: price,
            completion_price: price,
            ..Default::default()
        }
    }

    #[test]
    fn filters_and_sorts_the_openrouter_list() {
        let list = vec![
            model("qwen/qwen3-coder", 3, Some(0.000001), 262_144, false, false),
            model("qwen/qwen3-coder:free", 2, Some(0.0), 262_144, false, true),
            model("anthropic/claude-sonnet", 5, Some(0.00001), 1_000_000, true, true),
            ModelInfo { tools: false, ..model("openai/no-tools", 9, Some(0.0), 8192, false, false) },
            model("router/auto", 1, None, 2_000_000, false, false),
        ];
        let ids = |v: Vec<ModelInfo>| v.into_iter().map(|m| m.id).collect::<Vec<_>>();
        assert_eq!(ids(filter_models(&list, "", false, false, false, Sort::Newest)),
            ["anthropic/claude-sonnet", "qwen/qwen3-coder", "qwen/qwen3-coder:free", "router/auto"], "tools only, newest first");
        assert_eq!(ids(filter_models(&list, "Coder QWEN", false, false, false, Sort::Newest)),
            ["qwen/qwen3-coder", "qwen/qwen3-coder:free"], "every word, any case");
        assert_eq!(ids(filter_models(&list, "", true, false, false, Sort::Newest)), ["qwen/qwen3-coder:free"]);
        assert_eq!(ids(filter_models(&list, "", false, true, true, Sort::Newest)), ["anthropic/claude-sonnet"]);
        assert_eq!(ids(filter_models(&list, "", false, false, false, Sort::Cheapest)),
            ["qwen/qwen3-coder:free", "qwen/qwen3-coder", "anthropic/claude-sonnet", "router/auto"], "no price last");
        assert_eq!(ids(filter_models(&list, "", false, false, false, Sort::Context))[0], "router/auto");
        assert_eq!(ctx_short(1_048_576), "1M");
        assert_eq!(ctx_short(2_000_000), "2M");
        assert_eq!(ctx_short(262_144), "262K");
        assert_eq!(ctx_short(1_500_000), "1.5M");
    }
}
