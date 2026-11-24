//! Small shared widgets: popover menus.

use dioxus::prelude::*;

use super::icons::Icon;
use super::state::use_app;

/// Wrapper that shows `children` as a popover when `id` is the open menu.
#[component]
pub fn Popover(
    id: String,
    #[props(default = "below-left".to_string())] placement: String,
    trigger: Element,
    children: Element,
) -> Element {
    let app = use_app();
    let mut menu = app.menu;
    let open = menu.read().as_deref() == Some(id.as_str());
    let id2 = id.clone();
    rsx! {
        div { class: "popover-anchor",
            div { class: "popover-trigger",
                onclick: move |e: MouseEvent| {
                    e.stop_propagation();
                    let cur = menu.read().clone();
                    menu.set(if cur.as_deref() == Some(id2.as_str()) { None } else { Some(id2.clone()) });
                },
                {trigger}
            }
            if open {
                div { class: "menu {placement}", onclick: move |_| menu.set(None), {children} }
            }
        }
    }
}

#[component]
pub fn MenuItem(
    label: String,
    onclick: EventHandler<MouseEvent>,
    #[props(default)] hint: String,
    #[props(default)] checked: bool,
    #[props(default)] danger: bool,
    #[props(default)] icon: String,
) -> Element {
    rsx! {
        button { class: if danger { "menu-item danger" } else { "menu-item" },
            onclick: move |e| onclick.call(e),
            if !icon.is_empty() { Icon { name: icon.clone(), size: 16 } }
            span { class: "menu-label", "{label}" }
            if !hint.is_empty() { span { class: "menu-hint", "{hint}" } }
            if checked { span { class: "menu-check", Icon { name: "check", size: 15 } } }
        }
    }
}

/// Set an uncontrolled input's DOM value (inputs are not bound to signals while typing,
/// so fast typing and pastes are never overwritten by a re-render).
pub fn set_input_value(id: &str, value: &str) {
    let js = format!(
        "const e = document.getElementById({}); if (e) {{ e.value = {}; e.dispatchEvent(new Event('input', {{bubbles: true}})); }}",
        serde_json::to_string(id).unwrap(),
        serde_json::to_string(value).unwrap()
    );
    document::eval(&js);
}

#[component]
pub fn MenuSeparator() -> Element {
    rsx! { div { class: "menu-sep" } }
}

#[component]
pub fn MenuHeading(label: String) -> Element {
    rsx! { div { class: "menu-heading", "{label}" } }
}
