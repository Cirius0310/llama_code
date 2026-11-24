//! Desktop UI (Dioxus).

mod actions;
mod automation;
mod blocks;
mod composer;
mod diffview;
mod highlight;
mod localimg;
mod icons;
mod markdown;
mod models;
mod panes;
mod permission;
mod settings;
mod sidebar;
mod state;
mod titlebar;
mod transcript;
mod viewer;
mod widgets;

use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use dioxus::desktop::{Config as DesktopConfig, LogicalSize, WindowBuilder};
use dioxus::prelude::*;

use crate::config::{Config, data_dir};
use crate::llama::build::{self, short};
use crate::session::Session;
use icons::Spinner;
use state::{AppState, BuildState, Core, Pane, ServerStatus, View, use_app};

const CSS: &str = include_str!("../../assets/style.css");

pub fn launch() {
    let cfg = DesktopConfig::new()
        .with_window(
            WindowBuilder::new()
                .with_title("Llama Code")
                .with_decorations(false)
                .with_inner_size(LogicalSize::new(1400.0, 900.0))
                .with_min_inner_size(LogicalSize::new(860.0, 560.0)),
        )
        .with_menu(None)
        // Let the webview receive dropped files (image attachments).
        .with_disable_drag_drop_handler(true)
        .with_background_color((31, 31, 31, 255))
        .with_data_directory(data_dir().join("webview"));
    dioxus::LaunchBuilder::desktop().with_cfg(cfg).launch(App);
}

#[component]
fn App() -> Element {
    let initial = use_hook(Config::load);
    let core = use_context_provider(|| {
        Arc::new(Core {
            server: Default::default(),
            mode: Arc::new(Mutex::new(initial.permission_mode)),
            tool_ctx: Default::default(),
            term_ctx: Default::default(),
            vram_mib: build::gpu_vram_mib(),
        })
    });
    let mut app = use_context_provider(|| {
        let project = initial
            .recent_projects
            .iter()
            .find(|p| p.is_dir())
            .cloned()
            .or_else(|| std::env::current_dir().ok())
            .unwrap_or_else(|| PathBuf::from("/"));
        AppState {
            config: Signal::new(initial.clone()),
            sessions: Signal::new(Session::list()),
            session: Signal::new(Session::new(project)),
            run: Signal::new(Default::default()),
            server: Signal::new(ServerStatus::Stopped),
            build: Signal::new(BuildState {
                installed: build::installed_sha(),
                ..Default::default()
            }),
            view: Signal::new(View::Chat),
            downloads: Signal::new(Vec::new()),
            models_rev: Signal::new(0),
            pane: Signal::new(
                std::env::var("LLAMA_CODE_PANE")
                    .ok()
                    .and_then(|p| Pane::from_key(&p)),
            ),
            sidebar_open: Signal::new(true),
            queue: Signal::new(Vec::new()),
            diff_focus: Signal::new(None),
            terminal: Signal::new(Vec::new()),
            tick: Signal::new(0),
            menu: Signal::new(None),
            settings: Signal::new(None),
            nav: Signal::new((Vec::new(), 0)),
            viewer: Signal::new(None),
        }
    });
    use_hook(move || {
        if app.config.read().check_updates_on_launch {
            actions::check_updates(app);
        }
        // Dev aid: send a prompt on startup (used for smoke-testing the GUI).
        if let Ok(prompt) = std::env::var("LLAMA_CODE_AUTOPROMPT") {
            actions::send_message(
                app,
                core.clone(),
                state::Draft {
                    text: prompt,
                    images: Vec::new(),
                },
            );
        }
    });
    automation::use_automation();
    localimg::use_local_images();
    // Clicking an image in a reply opens the viewer.
    use_hook(move || {
        spawn(async move {
            let mut ev = document::eval(
                "document.addEventListener('click', (e) => {
                   const img = e.target.closest && e.target.closest('.md img');
                   if (img) dioxus.send(img.getAttribute('src'));
                 });
                 await new Promise(() => {});",
            );
            while let Ok(src) = ev.recv::<String>().await {
                app.view_image_url(&src);
            }
        });
    });
    // Once-a-second tick while the agent runs, for elapsed timers.
    use_future(move || async move {
        loop {
            tokio::time::sleep(Duration::from_secs(1)).await;
            if app.run.peek().running {
                *app.tick.write() += 1;
            }
        }
    });

    let theme = app.config.read().theme.clone();
    let view = *app.view.read();
    let sidebar_open = *app.sidebar_open.read();
    let menu_open = app.menu.read().is_some();
    rsx! {
        style { {CSS} }
        div { class: "app theme-{theme}",
            onkeydown: move |e: KeyboardEvent| {
                if e.key() == Key::Escape { app.menu.set(None); }
                if e.modifiers().ctrl() && e.key() == Key::Character("n".into()) {
                    let p = app.session.read().project.clone();
                    actions::new_session(app, Some(p));
                }
            },
            titlebar::ResizeHandles {}
            titlebar::TitleBar {}
            div { class: "body",
                if sidebar_open { sidebar::Sidebar {} }
                main { class: "main",
                    Banner {}
                    match view {
                        View::Chat => rsx! { transcript::ChatView {} },
                        View::Models => rsx! { models::ModelsView {} },
                    }
                }
                panes::PaneHost {}
            }
            settings::SettingsDialog {}
            viewer::ImageViewer {}
            if menu_open {
                div { class: "menu-backdrop", onclick: move |_| app.menu.set(None) }
            }
        }
    }
}

#[component]
fn Banner() -> Element {
    let app = use_app();
    let mut b = app.build;
    let s = b.read().clone();
    let last = s.log.last().cloned().unwrap_or_default();
    let toggle_log = move |_| {
        let v = !b.read().show_log;
        b.write().show_log = v;
    };
    let log_tail: String = s
        .log
        .iter()
        .rev()
        .take(200)
        .rev()
        .cloned()
        .collect::<Vec<_>>()
        .join("\n");
    let content = if s.building {
        rsx! {
            div { class: "strip",
                Spinner {}
                span { class: "strip-text", "Building llama.cpp " span { class: "muted mono", "{last}" } }
                button { class: "btn small ghost", onclick: toggle_log, if s.show_log { "Hide log" } else { "Show log" } }
            }
        }
    } else if let Some(e) = &s.error {
        rsx! {
            div { class: "strip error",
                span { class: "strip-text", "{e}" }
                button { class: "btn small", onclick: move |_| actions::start_build(app), "Retry" }
                button { class: "btn small ghost", onclick: toggle_log, if s.show_log { "Hide log" } else { "Show log" } }
                button { class: "btn small ghost", onclick: move |_| b.write().error = None, "Dismiss" }
            }
        }
    } else if s.installed.is_none() {
        rsx! {
            div { class: "strip",
                span { class: "strip-text", "llama.cpp isn't built yet. Build the latest commit to run models." }
                button { class: "btn small primary", onclick: move |_| actions::start_build(app), "Build now" }
            }
        }
    } else if let (Some(r), Some(i)) = (&s.remote, &s.installed)
        && r != i
        && !s.dismissed
    {
        rsx! {
            div { class: "strip",
                span { class: "strip-text",
                    "llama.cpp update available "
                    span { class: "mono muted", "{short(i)} → {short(r)}" }
                }
                button { class: "btn small primary", onclick: move |_| actions::start_build(app), "Build update" }
                button { class: "btn small ghost", onclick: move |_| b.write().dismissed = true, "Later" }
            }
        }
    } else {
        rsx! {}
    };
    rsx! {
        {content}
        if s.show_log && !s.log.is_empty() {
            div { class: "strip-log", pre { "{log_tail}" } }
        }
    }
}
