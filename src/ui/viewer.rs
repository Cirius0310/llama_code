//! Full-screen image viewer: pages through the images of the conversation.

use dioxus::prelude::*;

use super::icons::Icon;
use super::state::use_app;

#[component]
pub fn ImageViewer() -> Element {
    let app = use_app();
    let mut viewer = app.viewer;
    let Some((items, idx)) = viewer.read().clone() else {
        return rsx! {};
    };
    let Some(cur) = items.get(idx).cloned() else {
        return rsx! {};
    };
    let n = items.len();
    let mut go = move |d: isize| {
        if let Some((items, i)) = viewer.write().as_mut() {
            let next = *i as isize + d;
            if next >= 0 && (next as usize) < items.len() {
                *i = next as usize;
            }
        }
    };
    rsx! {
        div { class: "viewer", id: "image-viewer", tabindex: "0",
            onmounted: move |e| async move { let _ = e.data().set_focus(true).await; },
            onclick: move |_| viewer.set(None),
            onkeydown: move |e: KeyboardEvent| match e.key() {
                Key::Escape => { e.stop_propagation(); viewer.set(None) }
                Key::ArrowLeft => go(-1),
                Key::ArrowRight => go(1),
                _ => {}
            },
            button { class: "viewer-close", title: "Close (Esc)",
                onclick: move |e: MouseEvent| { e.stop_propagation(); viewer.set(None) },
                Icon { name: "close", size: 20 }
            }
            div { class: "viewer-stage",
                img { class: "viewer-img", src: "{cur.url}", alt: "{cur.name}",
                    onclick: move |e: MouseEvent| e.stop_propagation() }
            }
            div { class: "viewer-bar",
                // Keep keyboard focus on the viewer (a button that just got disabled drops it).
                onclick: move |e: MouseEvent| {
                    e.stop_propagation();
                    document::eval("setTimeout(() => document.getElementById('image-viewer')?.focus(), 0)");
                },
                span { class: "viewer-name", "{cur.name}" }
                if n > 1 {
                    div { class: "viewer-nav",
                        button { class: "viewer-arrow", title: "Previous", disabled: idx == 0,
                            onclick: move |_| go(-1), Icon { name: "back", size: 20 } }
                        span { class: "viewer-count", "{idx + 1} of {n}" }
                        button { class: "viewer-arrow", title: "Next", disabled: idx + 1 >= n,
                            onclick: move |_| go(1), Icon { name: "chevron-right", size: 20 } }
                    }
                }
            }
        }
    }
}
