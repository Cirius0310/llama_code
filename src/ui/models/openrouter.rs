//! The OpenRouter tab: the key's state, the models in the composer's menu, and
//! OpenRouter's whole list (search, filters, makers, sort, details).

use std::sync::Arc;

use dioxus::prelude::*;

use super::{SectionHead, ctx_short};
use crate::config::ModelSource;
use crate::openrouter::{self, ModelInfo};
use crate::ui::actions;
use crate::ui::icons::Icon;
use crate::ui::state::{use_app, use_core};
use crate::ui::widgets::{MenuItem, MenuSeparator, Popover};

/// How the list is ordered.
#[derive(Clone, Copy, PartialEq, Debug)]
pub(super) enum Sort {
    Newest,
    Cheapest,
    Context,
}

/// Rows shown at first, and added by "Show more".
const PAGE: usize = 50;

/// What the list is narrowed to.
#[derive(Clone, PartialEq, Default)]
pub(super) struct Filter {
    pub query: String,
    pub free: bool,
    pub images: bool,
    pub thinks: bool,
    /// Only this maker's models ([`ModelInfo::maker`]).
    pub maker: Option<String>,
}

/// `models` that can use tools and match every word of the query (in the id or
/// the name) and the filters, in `sort` order.
pub(super) fn filter_models(models: &[ModelInfo], f: &Filter, sort: Sort) -> Vec<ModelInfo> {
    let words: Vec<String> = f.query.split_whitespace().map(str::to_lowercase).collect();
    let mut out: Vec<ModelInfo> = models
        .iter()
        .filter(|m| m.tools)
        .filter(|m| {
            let hay = format!("{} {}", m.id, m.name).to_lowercase();
            words.iter().all(|w| hay.contains(w.as_str()))
        })
        .filter(|m| (!f.free || m.free()) && (!f.images || m.vision) && (!f.thinks || m.reasoning))
        .filter(|m| f.maker.as_deref().is_none_or(|k| m.maker().eq_ignore_ascii_case(k)))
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

/// Makers of the models that can use tools, with how many each has: the most first.
pub(super) fn makers(models: &[ModelInfo]) -> Vec<(String, usize)> {
    let mut counts: std::collections::BTreeMap<String, (String, usize)> = Default::default();
    for m in models.iter().filter(|m| m.tools) {
        let name = m.maker();
        if name.is_empty() {
            continue;
        }
        counts.entry(name.to_lowercase()).or_insert_with(|| (name.to_string(), 0)).1 += 1;
    }
    let mut out: Vec<(String, usize)> = counts.into_values().collect();
    out.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.to_lowercase().cmp(&b.0.to_lowercase())));
    out
}

/// A price per token as dollars per million tokens: "$1.50", "$0.060", "Free";
/// "—" when OpenRouter gives none (routers set it per request).
pub(super) fn per_million(p: Option<f64>) -> String {
    match p {
        None => "—".into(),
        Some(0.0) => "Free".into(),
        Some(p) => {
            let m = p * 1e6;
            if m < 0.1 { format!("${m:.3}") } else { format!("${m:.2}") }
        }
    }
}

/// "Updated 2 hours ago", for when the list was fetched.
fn fetched_label() -> Option<String> {
    let at = openrouter::fetched_at()?;
    let t: chrono::DateTime<chrono::Local> = at.into();
    Some(format!("Updated {}", crate::ui::transcript::ago(t, chrono::Local::now())))
}

#[component]
pub fn OpenRouterTab() -> Element {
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
    let mut filter = use_signal(Filter::default);
    let mut sort = use_signal(|| Sort::Newest);
    let mut limit = use_signal(|| PAGE);
    let mut open = use_signal(|| None::<String>);
    let (current, on_api, menu) = {
        let cfg = app.config.read();
        (cfg.openrouter.model.clone(), cfg.model_source == ModelSource::OpenRouter, cfg.openrouter.recent.clone())
    };
    let state = list.read().clone();
    let all: Arc<Vec<ModelInfo>> = match &state {
        Some(Ok(m)) => m.clone(),
        _ => Arc::new(Vec::new()),
    };
    let error = match &state {
        Some(Err(e)) => Some(e.clone()),
        _ => None,
    };
    let loaded = matches!(state, Some(Ok(_)));
    let f = filter.read().clone();
    let shown = filter_models(&all, &f, sort());
    let count = shown.len();
    let total = all.iter().filter(|m| m.tools).count();
    let makers = makers(&all);
    let n_shown = limit().min(count);
    let chip = |on: bool| if on { "chip on" } else { "chip" };
    let mut set = move |change: &dyn Fn(&mut Filter)| {
        change(&mut filter.write());
        limit.set(PAGE);
    };
    let maker_label = f.maker.clone().unwrap_or_else(|| "All makers".into());
    let count_text = if f == Filter::default() {
        format!("{total} models")
    } else {
        format!("{count} of {total} models")
    };
    rsx! {
        Account {}
        InMenu { loaded }
        SectionHead { title: "All models", note: if loaded { fetched_label().unwrap_or_default() } else { String::new() },
            button { class: "btn small ghost", id: "or-refresh", title: "Fetch OpenRouter's list again",
                onclick: move |_| refreshes += 1,
                Icon { name: "refresh", size: 14 } "Refresh"
            }
        }
        div { class: "mp-box mp-browse",
            div { class: "mp-tools",
                div { class: "mp-search",
                    Icon { name: "search", size: 16 }
                    input { class: "mp-search-input", id: "or-search", placeholder: if total > 0 { format!("Search {total} models, e.g. qwen coder") } else { "Search models, e.g. qwen coder".to_string() },
                        oninput: move |e| { let q = e.value(); set(&|f| f.query = q.clone()); } }
                }
                div { class: "mp-filters",
                    button { class: chip(f.free), id: "or-free", onclick: move |_| set(&|f| f.free = !f.free), "Free" }
                    button { class: chip(f.images), id: "or-images", onclick: move |_| set(&|f| f.images = !f.images), "Reads images" }
                    button { class: chip(f.thinks), id: "or-thinks", onclick: move |_| set(&|f| f.thinks = !f.thinks), "Thinks" }
                    Popover { id: "or-maker-menu", placement: "float",
                        trigger: rsx! {
                            button { class: chip(f.maker.is_some()), id: "or-maker", "{maker_label}" Icon { name: "chevron-down", size: 13 } }
                        },
                        div { class: "menu-keys mp-maker-list", tabindex: "0",
                            MenuItem { label: "All makers", hint: "{total}", checked: f.maker.is_none(), onclick: move |_| set(&|f| f.maker = None) }
                            MenuSeparator {}
                            for (name, n) in makers.into_iter() {
                                {
                                    let checked = f.maker.as_deref().is_some_and(|m| m.eq_ignore_ascii_case(&name));
                                    let pick = name.clone();
                                    rsx! {
                                        MenuItem { key: "{name}", label: "{name}", hint: "{n}", checked,
                                            onclick: move |_| { let p = pick.clone(); set(&|f| f.maker = Some(p.clone())); } }
                                    }
                                }
                            }
                        }
                    }
                    span { class: "curated-gap" }
                    div { class: "segmented", id: "or-sort",
                        for (s, label) in [(Sort::Newest, "Newest"), (Sort::Cheapest, "Cheapest"), (Sort::Context, "Most context")] {
                            button { key: "{label}", class: if sort() == s { "on" } else { "" },
                                onclick: move |_| { sort.set(s); limit.set(PAGE); }, "{label}" }
                        }
                    }
                }
            }
            if let Some(e) = error { div { class: "error-text mp-pad", "{e}" } }
            if state.is_none() { div { class: "working mp-pad", span { class: "spinner" } "Loading OpenRouter's models…" } }
            if loaded {
                div { class: "or-colhead",
                    span { class: "or-colhead-name muted", id: "or-count", "{count_text}" }
                    span { class: "or-col", "Context" }
                    span { class: "or-col", title: "Dollars per million tokens sent", "Input" }
                    span { class: "or-col", title: "Dollars per million tokens written", "Output" }
                    span { class: "or-act" }
                }
            }
            div { class: "rows or-list", id: "or-models",
                for m in shown.into_iter().take(n_shown) {
                    {
                        let active = on_api && current.as_deref() == Some(m.id.as_str());
                        let listed = menu.contains(&m.id) || current.as_deref() == Some(m.id.as_str());
                        let expanded = open.read().as_deref() == Some(m.id.as_str());
                        let id = m.id.clone();
                        let id_use = m.id.clone();
                        let core = core.clone();
                        let class = match (active, expanded) {
                            (true, true) => "row or-row active open",
                            (true, false) => "row or-row active",
                            (false, true) => "row or-row open",
                            (false, false) => "row or-row",
                        };
                        rsx! {
                            div { key: "{m.id}", class: "or-item",
                                div { class, "data-id": "{m.id}", title: "{m.id}",
                                    onclick: move |_| {
                                        let now = open.peek().clone();
                                        open.set(if now.as_deref() == Some(id.as_str()) { None } else { Some(id.clone()) });
                                    },
                                    div { class: "row-main or-name-cell",
                                        span { class: "row-title", "{m.short_name()}" }
                                        span { class: "or-maker", "{m.maker()}" }
                                        if m.vision { span { class: "tag", title: "Reads images", "Images" } }
                                        if m.reasoning { span { class: "tag", title: "Thinks before answering; effort can be set", "Thinks" } }
                                        if listed && !active { span { class: "tag", title: "In the composer's model menu", "In menu" } }
                                    }
                                    span { class: "or-col", if m.context_length > 0 { "{ctx_short(m.context_length)}" } else { "—" } }
                                    span { class: if m.free() { "or-col or-free" } else { "or-col" }, "{per_million(m.prompt_price)}" }
                                    span { class: if m.free() { "or-col or-free" } else { "or-col" }, "{per_million(m.completion_price)}" }
                                    span { class: "or-act",
                                        if active {
                                            span { class: "badge", "Active" }
                                        } else {
                                            button { class: "btn small primary or-use", title: "Run on this model from now on",
                                                onclick: move |e: MouseEvent| { e.stop_propagation(); actions::use_openrouter_model(app, core.clone(), &id_use); },
                                                "Use"
                                            }
                                        }
                                    }
                                }
                                if expanded {
                                    Details { model: m.clone(), active, listed }
                                }
                            }
                        }
                    }
                }
            }
            if count > n_shown {
                div { class: "mp-more",
                    span { class: "muted", "Showing {n_shown} of {count}" }
                    button { class: "btn small", id: "or-more", onclick: move |_| limit += PAGE, "Show {PAGE.min(count - n_shown)} more" }
                }
            } else if loaded && count == 0 {
                div { class: "mp-empty muted", "No models match. Try fewer words or filters." }
            }
        }
    }
}

/// A model's details, under its row.
#[component]
fn Details(model: ModelInfo, active: bool, listed: bool) -> Element {
    let app = use_app();
    let core = use_core();
    let m = model;
    let added = chrono::DateTime::from_timestamp(m.created as i64, 0)
        .filter(|_| m.created > 1_000_000_000)
        .map(|t| t.with_timezone(&chrono::Local).format("%b %-d, %Y").to_string());
    let levels = m.effort_levels().iter().map(|l| crate::ui::composer::effort_label(l)).collect::<Vec<_>>().join(", ");
    let id_use = m.id.clone();
    let id_menu = m.id.clone();
    let id_copy = m.id.clone();
    rsx! {
        div { class: "or-details",
            if !m.description.is_empty() {
                p { class: "or-desc", "{m.description}" }
            }
            div { class: "or-facts",
                span { class: "or-fact",
                    code { "{m.id}" }
                    button { class: "or-copy", title: "Copy the id",
                        onclick: move |_| {
                            let js = format!("navigator.clipboard.writeText({})", serde_json::to_string(&id_copy).unwrap());
                            document::eval(&js);
                        },
                        Icon { name: "copy", size: 13 }
                    }
                }
                if m.context_length > 0 { span { class: "or-fact", "{crate::agent::thousands(m.context_length)} tokens of context" } }
                if let Some(n) = m.max_output { span { class: "or-fact", "Replies up to {crate::agent::thousands(n)} tokens" } }
                if let Some(c) = m.cache_read_price.filter(|c| *c > 0.0) { span { class: "or-fact", "Cached input {per_million(Some(c))} per million" } }
                if !levels.is_empty() { span { class: "or-fact", "Effort: {levels}" } }
                if let Some(a) = added { span { class: "or-fact", "Added {a}" } }
            }
            div { class: "or-detail-actions",
                if active {
                    span { class: "muted", "In use" }
                } else {
                    button { class: "btn small primary", onclick: move |_| actions::use_openrouter_model(app, core.clone(), &id_use), "Use this model" }
                }
                if listed {
                    if !active {
                        button { class: "btn small", onclick: move |_| actions::forget_openrouter_model(app, &id_menu), "Remove from menu" }
                    }
                } else {
                    button { class: "btn small", title: "List it in the composer's model menu without switching to it",
                        onclick: move |_| actions::remember_openrouter_model(app, &id_menu), "Add to menu" }
                }
            }
        }
    }
}

/// Whether the key works, and the credit left on it.
#[component]
fn Account() -> Element {
    let app = use_app();
    let key = use_resource(move || {
        // Checked again when Settings closes (the key may have changed there).
        let _ = (app.settings)();
        async move {
            openrouter::api_key()?;
            Some(
                tokio::spawn(openrouter::check_key())
                    .await
                    .map_err(|e| e.to_string())
                    .and_then(|r| r.map_err(|e| format!("{e:#}"))),
            )
        }
    });
    let open_settings = move |_| crate::ui::settings::open(app, "model");
    let state = key.read().clone();
    match state {
        Some(None) => rsx! {
            div { class: "row-note mp-banner",
                span { "Add your OpenRouter API key to run these models." }
                button { class: "btn small", onclick: open_settings, "Open Settings" }
            }
        },
        Some(Some(Err(e))) => rsx! {
            div { class: "mp-banner mp-banner-bad", id: "or-account",
                Icon { name: "close", size: 15 }
                span { class: "mp-banner-text", "{e}" }
                button { class: "btn small", onclick: open_settings, "Settings" }
            }
        },
        Some(Some(Ok(k))) => {
            let mut parts = vec!["Your API key works".to_string()];
            if k.is_free_tier {
                parts.push("free tier: free models only".into());
            }
            if let Some(left) = k.limit_remaining {
                parts.push(format!("${left:.2} left on this key"));
            }
            if k.usage > 0.0 {
                parts.push(format!("${:.2} spent with it", k.usage));
            }
            let text = parts.join(" · ");
            rsx! {
                div { class: "mp-banner", id: "or-account",
                    span { class: "dot dot-ok" }
                    span { class: "mp-banner-text", "{text}" }
                    button { class: "btn small", onclick: open_settings, "Settings" }
                }
            }
        }
        None => rsx! {
            div { class: "mp-banner", span { class: "spinner" } span { class: "mp-banner-text muted", "Checking your API key…" } }
        },
    }
}

/// The OpenRouter models in the composer's model menu, to use or take out.
#[component]
fn InMenu(loaded: bool) -> Element {
    let _ = loaded; // re-renders once the list (names, prices) is in
    let app = use_app();
    let core = use_core();
    let (ids, current, on_api) = {
        let cfg = app.config.read();
        let mut ids = cfg.openrouter.recent.clone();
        // The model chosen is listed in the menu even when it isn't among them.
        if let Some(m) = cfg.openrouter.model.as_ref().filter(|m| !ids.contains(m)) {
            ids.insert(0, m.clone());
        }
        (ids, cfg.openrouter.model.clone(), cfg.model_source == ModelSource::OpenRouter)
    };
    let n = ids.len();
    rsx! {
        SectionHead { title: "In your model menu", note: if n > 0 { format!("{n} of {}", crate::config::RECENT_API_MODELS) } else { String::new() } }
        div { class: "mp-box", id: "or-menu",
            if ids.is_empty() {
                div { class: "mp-empty muted", "Models you use or add are listed in the composer's model menu. Pick one below." }
            }
            for id in ids.into_iter() {
                {
                    let info = openrouter::cached_model(&id);
                    let active = on_api && current.as_deref() == Some(id.as_str());
                    let name = info.as_ref().map(|m| m.short_name().to_string()).unwrap_or_else(|| id.clone());
                    let sub = [
                        Some(id.clone()),
                        info.as_ref().filter(|m| m.context_length > 0).map(|m| format!("{} context", ctx_short(m.context_length))),
                        info.as_ref().and_then(|m| m.price_line()),
                    ]
                    .into_iter()
                    .flatten()
                    .collect::<Vec<_>>()
                    .join(" · ");
                    let id_use = id.clone();
                    let id_x = id.clone();
                    let core = core.clone();
                    rsx! {
                        div { key: "{id}", class: if active { "row active" } else { "row" }, "data-id": "{id}",
                            div { class: "row-main",
                                div { class: "row-title", "{name}" }
                                div { class: "row-sub", "{sub}" }
                            }
                            if active {
                                span { class: "badge", "Active" }
                            } else {
                                button { class: "btn small primary", onclick: move |_| actions::use_openrouter_model(app, core.clone(), &id_use), "Use" }
                                button { class: "mp-x", title: "Remove from the model menu",
                                    onclick: move |_| actions::forget_openrouter_model(app, &id_x),
                                    Icon { name: "close", size: 15 }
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

    fn model(id: &str, created: u64, price: Option<f64>, ctx: u64, vision: bool, reasoning: bool) -> ModelInfo {
        ModelInfo {
            id: id.into(),
            name: format!("{}: {id}", id.split('/').next().unwrap()),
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
        let all = Filter::default();
        assert_eq!(ids(filter_models(&list, &all, Sort::Newest)),
            ["anthropic/claude-sonnet", "qwen/qwen3-coder", "qwen/qwen3-coder:free", "router/auto"], "tools only, newest first");
        let q = |s: &str| Filter { query: s.into(), ..Default::default() };
        assert_eq!(ids(filter_models(&list, &q("Coder QWEN"), Sort::Newest)),
            ["qwen/qwen3-coder", "qwen/qwen3-coder:free"], "every word, any case");
        assert_eq!(ids(filter_models(&list, &Filter { free: true, ..all.clone() }, Sort::Newest)), ["qwen/qwen3-coder:free"]);
        assert_eq!(ids(filter_models(&list, &Filter { images: true, thinks: true, ..all.clone() }, Sort::Newest)), ["anthropic/claude-sonnet"]);
        assert_eq!(ids(filter_models(&list, &Filter { maker: Some("QWEN".into()), ..all.clone() }, Sort::Context)),
            ["qwen/qwen3-coder", "qwen/qwen3-coder:free"], "one maker");
        assert_eq!(ids(filter_models(&list, &all, Sort::Cheapest)),
            ["qwen/qwen3-coder:free", "qwen/qwen3-coder", "anthropic/claude-sonnet", "router/auto"], "no price last");
        assert_eq!(ids(filter_models(&list, &all, Sort::Context))[0], "router/auto");
        assert_eq!(makers(&list), [("qwen".to_string(), 2), ("anthropic".to_string(), 1), ("router".to_string(), 1)]);
        assert_eq!(per_million(Some(0.0)), "Free");
        assert_eq!(per_million(Some(0.0000015)), "$1.50");
        assert_eq!(per_million(Some(0.00000006)), "$0.060");
        assert_eq!(per_million(None), "—");
    }
}
