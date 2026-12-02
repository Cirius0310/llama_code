//! Small shared widgets: popover menus.

use dioxus::prelude::*;

use super::icons::Icon;
use super::state::use_app;

/// Run when the pointer enters a `.menu-sub`: its submenu opens to the right, or to
/// the left (`.flip`) when the window has no room there and the left has.
pub const SUBMENU_SIDE_JS: &str = "for (const s of document.querySelectorAll('.menu-sub')) {
    const m = s.querySelector(':scope > .submenu');
    if (!m) continue;
    const r = s.getBoundingClientRect();
    const w = m.offsetWidth + 10;
    s.classList.toggle('flip', r.right + w > innerWidth - 8 && r.left - w >= 8);
}";

/// Wrapper that shows `children` as a popover when `id` is the open menu.
///
/// Placement `float` puts the menu in a fixed layer below the trigger's right edge
/// (above it when there's no room), so scrolling containers can't clip it, and
/// focuses its first `tabindex` element for keyboard shortcuts.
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
    let placement2 = placement.clone();
    rsx! {
        div { class: if open { "popover-anchor open" } else { "popover-anchor" },
            div { class: "popover-trigger",
                onclick: move |e: MouseEvent| {
                    e.stop_propagation();
                    let cur = menu.read().clone();
                    let opening = cur.as_deref() != Some(id2.as_str());
                    menu.set(if opening { Some(id2.clone()) } else { None });
                    if opening && placement2 == "float" {
                        place_float(&id2);
                    }
                },
                {trigger}
            }
            if open {
                div { class: "menu {placement}", "data-menu": "{id}", onclick: move |_| menu.set(None), {children} }
            }
        }
    }
}

/// Position a `float` menu once it is rendered (it starts hidden).
fn place_float(id: &str) {
    let js = format!(
        "let n = 0; const place = () => {{
            const m = document.querySelector('[data-menu=' + CSS.escape({id}) + ']');
            if (!m) {{ if (n++ < 30) setTimeout(place, 16); return; }}
            const a = m.parentElement.querySelector('.popover-trigger').getBoundingClientRect();
            const r = m.getBoundingClientRect();
            let top = a.bottom + 6;
            if (top + r.height > innerHeight - 8) top = Math.max(8, a.top - 6 - r.height);
            const left = Math.max(8, Math.min(a.right - r.width, innerWidth - r.width - 8));
            m.style.top = top + 'px';
            m.style.left = left + 'px';
            m.style.visibility = 'visible';
            m.querySelector('[tabindex]')?.focus();
        }};
        place();",
        id = serde_json::to_string(id).unwrap()
    );
    document::eval(&js);
}

#[component]
pub fn MenuItem(
    label: String,
    onclick: EventHandler<MouseEvent>,
    #[props(default)] hint: String,
    /// A second line under the label, in the muted color (Claude's mode menu).
    #[props(default)] desc: String,
    #[props(default)] checked: bool,
    #[props(default)] danger: bool,
    #[props(default)] icon: String,
    #[props(default)] disabled: bool,
    /// Tooltip.
    #[props(default)] title: String,
) -> Element {
    rsx! {
        button { class: if danger { "menu-item danger" } else { "menu-item" }, disabled, title: "{title}",
            onclick: move |e| onclick.call(e),
            if !icon.is_empty() { Icon { name: icon.clone(), size: 16 } }
            if desc.is_empty() {
                span { class: "menu-label", "{label}" }
            } else {
                span { class: "menu-text",
                    span { class: "menu-label", "{label}" }
                    span { class: "menu-desc", "{desc}" }
                }
            }
            if checked { span { class: "menu-check", Icon { name: "check", size: 16 } } }
            if !hint.is_empty() { span { class: "menu-hint", "{hint}" } }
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

/// Open a file or folder in the desktop's default app. The opener is waited for
/// on a thread of its own, so it doesn't stay behind as a zombie process.
pub fn open_external(path: std::path::PathBuf) {
    std::thread::spawn(move || {
        let _ = std::process::Command::new("xdg-open")
            .arg(path)
            .stdin(std::process::Stdio::null())
            .status();
    });
}

#[component]
pub fn MenuSeparator() -> Element {
    rsx! { div { class: "menu-sep" } }
}

#[component]
pub fn MenuHeading(label: String) -> Element {
    rsx! { div { class: "menu-heading", "{label}" } }
}
