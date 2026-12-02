//! Custom title bar for the frameless window, plus edge resize handles.

use dioxus::desktop::tao::window::ResizeDirection;
use dioxus::desktop::use_window;
use dioxus::prelude::*;

use super::actions;
use super::icons::Icon;
use super::state::{Pane, ServerStatus, View, use_app, use_core};
use super::widgets::{MenuItem, MenuSeparator, Popover};

#[component]
pub fn TitleBar() -> Element {
    let mut app = use_app();
    let window = use_window();
    let w_drag = window.clone();
    let w_dbl = window.clone();
    let w_min = window.clone();
    let w_max = window.clone();
    let w_close = window.clone();
    let w_quit = window.clone();
    // The sidebar in its column (else hidden, or with no room beside the panes).
    let sidebar_open = app.sidebar_inline();
    let view = *app.view.read();
    let pane = app.shown_pane();
    // No session details on the New page (Claude hides the button there too).
    let in_session = !app.session.read().is_empty();
    let tasks_open = *app.tasks_open.read();
    let core = use_core();
    // Unloading is for a loaded model that no run is using (in any session).
    let running = app.live.read().is_some();
    let loaded = matches!(*app.server.read(), ServerStatus::Ready { .. });
    let source = app.config.read().model_source;
    let local = source != crate::config::ModelSource::OpenRouter;
    let (can_unload, unload_tip) = match (running, loaded) {
        (true, _) => (false, "A run is using the model: stop it first"),
        (false, false) => (false, "No model is loaded"),
        (false, true) if source == crate::config::ModelSource::Strata => {
            (true, "Stop Strata to free the GPU and memory; the model loads again with the next message")
        }
        (false, true) => (true, "Stop llama-server to free the GPU and memory; the model loads again with the next message"),
    };
    let title = match view {
        View::Chat => app.session.read().title.clone(),
        View::Models => "Models".to_string(),
    };
    let mut renaming = use_signal(|| None::<String>);
    let mut press_pending = use_signal(|| false);
    let can_back = app.nav.read().1 > 0;
    let can_fwd = {
        let n = app.nav.read();
        n.1 + 1 < n.0.len()
    };

    let pane_btn = move |p: Pane, icon: &'static str, tip: &'static str| {
        let active = pane == Some(p);
        rsx! {
            button { class: if active { "tb-btn active" } else { "tb-btn" }, title: "{tip}",
                onmousedown: move |e: MouseEvent| e.stop_propagation(),
                onclick: move |_| app.toggle_pane(p),
                Icon { name: icon, size: 19 }
            }
        }
    };

    rsx! {
        header { class: "titlebar",
            // Start the window-manager move only once the pointer moves with the button held,
            // so plain clicks and double-clicks (maximize) still reach the app.
            onmousedown: move |e: MouseEvent| {
                if e.trigger_button() == Some(dioxus::html::input_data::MouseButton::Primary) {
                    press_pending.set(true);
                }
            },
            onmousemove: move |e: MouseEvent| {
                if press_pending()
                    && e.held_buttons().contains(dioxus::html::input_data::MouseButton::Primary)
                {
                    press_pending.set(false);
                    w_drag.drag();
                }
            },
            onmouseup: move |_| press_pending.set(false),
            ondoubleclick: move |_| { press_pending.set(false); w_dbl.toggle_maximized(); },
            div { class: if sidebar_open { "tb-left" } else { "tb-left collapsed" },
                onmousedown: move |e: MouseEvent| e.stop_propagation(),
                Popover { id: "app-menu",
                    trigger: rsx! { button { class: "tb-btn", title: "Menu", Icon { name: "menu", size: 19 } } },
                    MenuItem { label: "New session", hint: "Ctrl+N", icon: "plus", onclick: move |_| { let p = app.session.read().project.clone(); actions::new_session(app, Some(p)); } }
                    MenuItem { label: "Open folder…", icon: "folder", onclick: move |_| actions::pick_project(app) }
                    MenuSeparator {}
                    MenuItem { label: "Models", icon: "box", onclick: move |_| app.view.set(View::Models) }
                    MenuItem { label: "Settings", icon: "settings", onclick: move |_| super::settings::open(app, "general") }
                    MenuItem { label: "Check for llama.cpp updates", icon: "refresh", onclick: move |_| actions::check_updates(app) }
                    MenuSeparator {}
                    MenuItem { label: "Toggle light / dark", onclick: move |_| {
                        let next = if app.config.read().theme == "dark" { "light" } else { "dark" };
                        app.config.write().theme = next.into();
                        app.save_config();
                    } }
                    MenuItem { label: "Quit", onclick: move |_| w_quit.close() }
                }
                button { class: "tb-btn", title: "Toggle sidebar",
                    onclick: move |_| app.toggle_sidebar(),
                    Icon { name: "sidebar", size: 19 }
                }
                button { class: "tb-btn", title: "Back", disabled: !can_back, onclick: move |_| actions::nav_step(app, -1), Icon { name: "back", size: 19 } }
                button { class: "tb-btn", title: "Forward", disabled: !can_fwd, onclick: move |_| actions::nav_step(app, 1), Icon { name: "forward", size: 19 } }
                if sidebar_open {
                    div { class: "tb-brand", Icon { name: "llama", size: 18 } span { "Llama Code" } }
                }
            }
            div { class: "tb-main",
                if let Some(text) = renaming() {
                    input { class: "tb-rename", initial_value: "{text}", autofocus: true,
                        onmousedown: move |e: MouseEvent| e.stop_propagation(),
                        oninput: move |e| renaming.set(Some(e.value())),
                        onkeydown: move |e: KeyboardEvent| {
                            if e.key() == Key::Enter {
                                if let Some(t) = renaming() { actions::rename_current(app, t); }
                                renaming.set(None);
                            } else if e.key() == Key::Escape {
                                renaming.set(None);
                            }
                        },
                        onblur: move |_| {
                            if let Some(t) = renaming() { actions::rename_current(app, t); }
                            renaming.set(None);
                        },
                    }
                } else {
                    div { class: "tb-title-wrap", onmousedown: move |e: MouseEvent| e.stop_propagation(),
                        Popover { id: "title-menu",
                            trigger: rsx! {
                                button { class: if view == View::Chat && app.session.read().is_empty() { "tb-title fresh" } else { "tb-title" },
                                    span { class: "tb-title-text", "{title}" }
                                    if view == View::Chat { Icon { name: "chevron-down", size: 16 } }
                                }
                            },
                            if view == View::Chat {
                                MenuItem { label: "Rename", onclick: move |_| { let t = app.session.read().title.clone(); renaming.set(Some(t)); } }
                                MenuItem { label: "Open project folder", icon: "folder", onclick: move |_| {
                                    let p = app.session.read().project.clone();
                                    crate::ui::widgets::open_external(p);
                                } }
                                MenuItem { label: "New session in this folder", icon: "plus", onclick: move |_| { let p = app.session.read().project.clone(); actions::new_session(app, Some(p)); } }
                                MenuSeparator {}
                                MenuItem { label: "Delete session", danger: true, onclick: move |_| { let id = app.session.read().id.clone(); actions::confirm_delete(app, &id); } }
                            }
                        }
                    }
                }
            }
            div { class: "tb-right", onmousedown: move |e: MouseEvent| e.stop_propagation(),
                if in_session { {pane_btn(Pane::Info, "list", "Session details")} }
                {pane_btn(Pane::Terminal, "terminal", "Terminal")}
                {pane_btn(Pane::Diff, "diff", "Changes")}
                {pane_btn(Pane::Files, "folder", "Files")}
                Popover { id: "more-menu", placement: "below-right",
                    trigger: rsx! { button { class: "tb-btn", title: "More", Icon { name: "dots", size: 19 } } },
                    if in_session {
                        MenuItem { label: "Session details", checked: pane == Some(Pane::Info), onclick: move |_| app.toggle_pane(Pane::Info) }
                    }
                    MenuItem { label: "Terminal", checked: pane == Some(Pane::Terminal), onclick: move |_| app.toggle_pane(Pane::Terminal) }
                    MenuItem { label: "Changes", checked: pane == Some(Pane::Diff), onclick: move |_| app.toggle_pane(Pane::Diff) }
                    MenuItem { label: "Files", checked: pane == Some(Pane::Files), onclick: move |_| app.toggle_pane(Pane::Files) }
                    MenuItem { label: "Background tasks", checked: tasks_open, onclick: move |_| { let o = *app.tasks_open.peek(); if o { app.tasks_open.set(false) } else { app.open_tasks(None) } } }
                    MenuSeparator {}
                    MenuItem { label: "Close pane", onclick: move |_| { app.pane.set(None); app.tasks_open.set(false); } }
                    // OpenRouter's models aren't loaded here: nothing to unload.
                    if local {
                        MenuSeparator {}
                        MenuItem { label: "Unload model", disabled: !can_unload, title: unload_tip,
                            onclick: move |_| actions::unload_model(app, core.clone()) }
                    }
                }
                div { class: "win-controls",
                    button { class: "win-btn", title: "Minimize", onclick: move |_| w_min.window.set_minimized(true), Icon { name: "minimize", size: 17 } }
                    button { class: "win-btn", title: "Maximize", onclick: move |_| w_max.toggle_maximized(), Icon { name: "maximize", size: 15 } }
                    button { class: "win-btn close", title: "Close", onclick: move |_| w_close.close(), Icon { name: "close", size: 17 } }
                }
            }
        }
    }
}

/// Invisible borders that start a native resize (the window has no decorations).
#[component]
pub fn ResizeHandles() -> Element {
    let window = use_window();
    let handle = move |class: &'static str, dir: ResizeDirection| {
        let w = window.clone();
        rsx! {
            div { class: "rz {class}",
                onmousedown: move |_| { let _ = w.window.drag_resize_window(dir); },
            }
        }
    };
    rsx! {
        {handle("rz-n", ResizeDirection::North)}
        {handle("rz-s", ResizeDirection::South)}
        {handle("rz-e", ResizeDirection::East)}
        {handle("rz-w", ResizeDirection::West)}
        {handle("rz-ne", ResizeDirection::NorthEast)}
        {handle("rz-nw", ResizeDirection::NorthWest)}
        {handle("rz-se", ResizeDirection::SouthEast)}
        {handle("rz-sw", ResizeDirection::SouthWest)}
    }
}
