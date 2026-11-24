//! Right-hand panes (one visible at a time).

pub mod diff;
pub mod files;
pub mod info;
pub mod tasks;
pub mod terminal;

use dioxus::prelude::*;

use super::icons::Icon;
use super::state::{Pane, use_app};

#[component]
pub fn PaneHost() -> Element {
    let app = use_app();
    let pane = *app.pane.read();
    let tasks_open = *app.tasks_open.read();
    let mut wide = use_signal(|| false);
    let class = match (pane, wide()) {
        (_, true) => "pane wide",
        (Some(Pane::Info), _) => "pane narrow",
        _ => "pane",
    };
    rsx! {
        if let Some(pane) = pane {
            aside { class: "{class}",
                match pane {
                    Pane::Info => rsx! { info::InfoPane {} },
                    Pane::Diff => rsx! { diff::DiffPane { wide: wide() , on_expand: move |_| wide.set(!wide()) } },
                    Pane::Terminal => rsx! { terminal::TerminalPane { wide: wide(), on_expand: move |_| wide.set(!wide()) } },
                    Pane::Files => rsx! { files::FilesPane { wide: wide(), on_expand: move |_| wide.set(!wide()) } },
                }
            }
        }
        // The background tasks panel opens beside the pane.
        if tasks_open { tasks::TasksPanel {} }
    }
}

/// Header row shared by panes: title on the left, actions + expand + close on the right.
#[component]
pub fn PaneHeader(
    title: Element,
    #[props(default = VNode::empty())] actions: Element,
    wide: bool,
    on_expand: EventHandler<MouseEvent>,
) -> Element {
    let mut app = use_app();
    rsx! {
        div { class: "pane-head",
            div { class: "pane-title", {title} }
            div { class: "pane-actions",
                {actions}
                button { class: "tb-btn small", title: if wide { "Shrink" } else { "Expand" }, onclick: move |e| on_expand.call(e), Icon { name: "expand", size: 16 } }
                button { class: "tb-btn small", title: "Close", onclick: move |_| app.pane.set(None), Icon { name: "close", size: 17 } }
            }
        }
    }
}
