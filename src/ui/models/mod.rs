//! Models page: the models on this computer, Hugging Face downloads and unused
//! files (`local`, `huggingface`); OpenRouter's models (`openrouter`).

mod huggingface;
mod local;
mod openrouter;
mod strata;

use dioxus::prelude::*;

use super::state::use_app;
use crate::config::ModelSource;

/// The page's tabs: the model sources.
#[derive(Clone, Copy, PartialEq)]
enum Tab {
    Local,
    Strata,
    OpenRouter,
}

#[component]
pub fn ModelsView() -> Element {
    let app = use_app();
    // Opens on the source in use.
    let start = match app.config.peek().model_source {
        ModelSource::Local => Tab::Local,
        ModelSource::OpenRouter => Tab::OpenRouter,
        ModelSource::Strata => Tab::Strata,
    };
    let mut tab = use_signal(move || start);
    let t = tab();
    rsx! {
        div { class: "page models-page",
            div { class: "page-inner",
                div { class: "page-head",
                    h1 { "Models" }
                    div { class: "segmented", id: "models-tab",
                        for (s, label) in [(Tab::Local, "On this computer"), (Tab::Strata, "Strata"), (Tab::OpenRouter, "OpenRouter")] {
                            button { key: "{label}", class: if t == s { "on" } else { "" }, onclick: move |_| tab.set(s), "{label}" }
                        }
                    }
                }
                match t {
                    Tab::Local => rsx! {
                        p { class: "muted page-lede", "GGUF models that llama.cpp runs on this computer, and more to download from Hugging Face." }
                        local::LocalTab {}
                    },
                    Tab::Strata => rsx! {
                        p { class: "muted page-lede", "Large mixture-of-experts models that Strata runs on this computer, sharing each one between the graphics card, RAM and SSD." }
                        strata::StrataTab {}
                    },
                    Tab::OpenRouter => rsx! {
                        p { class: "muted page-lede", "Models on OpenRouter's servers, paid per token (some are free). Only models that can use tools are listed: the agent needs them." }
                        openrouter::OpenRouterTab {}
                    },
                }
            }
        }
    }
}

/// A section's title above its box, with a muted note and buttons at the right.
#[component]
fn SectionHead(title: String, #[props(default)] note: String, #[props(default)] id: String, children: Element) -> Element {
    rsx! {
        div { class: "mp-head", id: if id.is_empty() { None } else { Some(id) },
            h2 { "{title}" }
            if !note.is_empty() { span { class: "mp-note", "{note}" } }
            div { class: "mp-actions", {children} }
        }
    }
}

/// 1,048,576 -> "1M", 262,144 -> "262K".
fn ctx_short(n: u64) -> String {
    if n >= 1_000_000 {
        let m = format!("{:.1}", n as f64 / 1e6);
        format!("{}M", m.trim_end_matches(".0"))
    } else {
        format!("{}K", (n as f64 / 1000.0).round())
    }
}

/// Open a web page in the user's browser.
fn open_url(url: String) {
    super::widgets::open_external(std::path::PathBuf::from(url));
}

#[cfg(test)]
mod tests {
    use super::ctx_short;

    #[test]
    fn short_context_sizes() {
        assert_eq!(ctx_short(1_048_576), "1M");
        assert_eq!(ctx_short(2_000_000), "2M");
        assert_eq!(ctx_short(262_144), "262K");
        assert_eq!(ctx_short(1_500_000), "1.5M");
    }
}
