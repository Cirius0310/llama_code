//! Desktop UI (Dioxus).

mod actions;
mod automation;
mod blocks;
mod composer;
mod diffview;
mod frameclock;
mod highlight;
mod localimg;
mod icons;
mod markdown;
mod models;
mod panes;
mod permission;
mod plan;
mod question;
mod secret;
mod presentation;
mod settings;
mod sidebar;
mod state;
mod subagent;
mod titlebar;
mod transcript;
mod vblank;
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

/// Activation requests from later launches (see `crate::single`).
static INSTANCE_LISTENER: Mutex<Option<std::os::unix::net::UnixListener>> = Mutex::new(None);

pub fn launch(listener: Option<std::os::unix::net::UnixListener>) {
    // Name the app for the window manager so the desktop matches the window to
    // the launcher installed by `install`.
    // On Wayland the app id is the program name; on X11 it becomes the WM_CLASS
    // instance name (the class is GTK's capitalized "Llama-code").
    glib::set_prgname(Some(crate::install::APP_ID));
    let native_wayland = frameclock::choose_backend();
    *INSTANCE_LISTENER.lock().unwrap() = listener;
    // No run has started yet, so no scratchpad or file history is in use.
    std::thread::spawn(|| {
        crate::scratch::prune();
        crate::file_history::prune();
    });
    let saved = Config::load().window;
    let (w, h) = saved.map_or((1400.0, 900.0), |s| (s.width, s.height));
    let mut window = WindowBuilder::new()
        .with_title("Llama Code")
        .with_decorations(false)
        .with_inner_size(LogicalSize::new(w.max(860.0), h.max(560.0)))
        .with_min_inner_size(LogicalSize::new(860.0, 560.0))
        .with_maximized(saved.is_some_and(|s| s.maximized));
    match dioxus::desktop::icon_from_memory(crate::install::ICON_256) {
        Ok(icon) => window = window.with_window_icon(Some(icon)),
        Err(e) => eprintln!("window icon: {e}"),
    }
    let cfg = DesktopConfig::new()
        .with_window(window)
        .with_menu(None)
        // Let the webview receive dropped files (image attachments).
        .with_disable_drag_drop_handler(true)
        .with_background_color((31, 31, 31, 255))
        .with_disable_dma_buf_on_wayland(!native_wayland)
        .with_data_directory(data_dir().join("webview"));
    dioxus::LaunchBuilder::desktop().with_cfg(cfg).launch(App);
}

#[component]
fn App() -> Element {
    let initial = use_hook(Config::load);
    let core = use_context_provider(|| {
        Arc::new(Core {
            server: Default::default(),
            strata: Default::default(),
            mode: Arc::new(Mutex::new(initial.permission_mode)),
            tool_ctx: Default::default(),
            term_ctx: Default::default(),
            vram_mib: Default::default(),
            prompts: Default::default(),
            tune_cancel: Default::default(),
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
        // Reopen the session that was open last time.
        let restored = initial
            .last_session
            .as_deref()
            .and_then(|id| Session::load(id).ok());
        let nav = restored
            .as_ref()
            .map_or((Vec::new(), 0), |s| (vec![s.id.clone()], 0));
        // With the error its last run ended with, as when it's opened from the sidebar.
        let opened = state::Parked::new(restored.unwrap_or_else(|| Session::new(project)));
        let session = Signal::new(opened.session);
        let run = Signal::new(opened.run);
        let live = Signal::new(None::<String>);
        let parked = Signal::new(None::<state::Parked>);
        let session_id = Memo::new(move || session.read().id.clone());
        AppState {
            config: Signal::new(initial.clone()),
            sessions: Signal::new(Session::list()),
            session,
            run,
            stream: Signal::new(Default::default()),
            running: Memo::new(move || run.read().running),
            live,
            parked,
            read_only: Memo::new(move || {
                live.read().as_ref().is_some_and(|id| *id != session_id())
            }),
            live_status: Memo::new(move || {
                let id = live.read().clone()?;
                let waiting = if id == session_id() {
                    run.read().waiting()
                } else {
                    parked
                        .read()
                        .as_ref()
                        .is_some_and(|p| p.session.id == id && p.run.waiting())
                };
                Some((id, waiting))
            }),
            session_id,
            server: Signal::new(ServerStatus::Stopped),
            build: Signal::new(BuildState {
                installed: build::installed_sha(),
                info: build::installed_info(),
                ..Default::default()
            }),
            comfy: Signal::new(state::ComfyState {
                installed: crate::comfy::installed_sha(),
                ..Default::default()
            }),
            strata: Signal::new(Default::default()),
            strata_models: Signal::new(Default::default()),
            tune: Signal::new(Default::default()),
            view: Signal::new(View::Chat),
            downloads: Signal::new(Vec::new()),
            models_rev: Signal::new(0),
            // Session details are open in sessions (`AppState::shown_pane` hides
            // them on the New page); LLAMA_CODE_PANE picks another pane, or "none".
            pane: Signal::new(match std::env::var("LLAMA_CODE_PANE") {
                Ok(p) if !p.is_empty() => Pane::from_key(&p),
                _ => Some(Pane::Info),
            }),
            sidebar_open: Signal::new(true),
            sidebar_overlay: Signal::new(false),
            width: Signal::new(Config::load().window.map_or(1400.0, |w| w.width)),
            queue: Signal::new(Vec::new()),
            diff_focus: Signal::new(None),
            terminal: Signal::new(Default::default()),
            tasks_rev: Signal::new(0),
            tasks_open: Signal::new(false),
            task_focus: Signal::new(None),
            clock: Signal::new(0),
            tick: Signal::new(0),
            menu: Signal::new(None),
            confirm_delete: Signal::new(None),
            settings: Signal::new(None),
            nav: Signal::new(nav),
            viewer: Signal::new(None),
        }
    });
    let core_wake = core.clone();
    {
        let core = core.clone();
        use_hook(move || {
            tokio::task::spawn_blocking(move || {
                let _ = core.vram_mib.set(build::gpu_vram_mib());
            });
        });
    }
    use_hook(move || {
        if app.config.read().check_updates_on_launch {
            actions::check_updates(app);
        }
        actions::comfy_auto_update(app);
        actions::strata_auto_update(app, core.clone());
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
    {
        let window = dioxus::desktop::use_window();
        use_hook(move || {
            use dioxus::desktop::tao::platform::unix::WindowExtUnix;
            frameclock::install(window.window.gtk_window());
        });
    }
    localimg::use_local_images();
    use_instance_and_window_state(app);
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
    // The window's width, as the page sees it (for what fits beside the panes).
    use_hook(move || {
        spawn(async move {
            let mut ev = document::eval(
                "const send = () => dioxus.send(window.innerWidth);
                 send();
                 window.addEventListener('resize', send);
                 await new Promise(() => {});",
            );
            while let Ok(w) = ev.recv::<f64>().await {
                let mut width = app.width;
                if *width.peek() != w {
                    width.set(w);
                }
            }
        });
    });
    // Whether the sidebar has room beside the panes, and whether even the panes
    // alone don't (memos: the root re-renders only when these change, not with
    // every change to the session).
    let fits = use_memo(move || app.sidebar_fits());
    let tight = use_memo(move || state::panes_tight(*app.width.read(), app.shown_pane(), *app.tasks_open.read()));
    // The sidebar shown over the content goes away when a session or page is
    // picked, and when the window has room for it again.
    use_effect(move || {
        let _ = (app.session_id)();
        let _ = app.view.read();
        let _ = fits();
        let mut overlay = app.sidebar_overlay;
        if *overlay.peek() {
            overlay.set(false);
        }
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

    // Shell tasks changed (debounced), and once a second while one runs.
    use_future(move || async move {
        let reg = crate::tools::tasks::registry();
        let mut rx = reg.subscribe();
        loop {
            tokio::select! {
                r = rx.changed() => if r.is_err() { break },
                _ = tokio::time::sleep(Duration::from_secs(1)), if reg.any_running() => {}
            }
            *app.tasks_rev.write() += 1;
            tokio::time::sleep(Duration::from_millis(120)).await;
        }
    });
    // Wake the agent when a background task of the open session ends while it's
    // idle (or, if another session's run is active, once that ends).
    {
        let core = core_wake;
        use_effect(move || {
            let _ = app.tasks_rev.read();
            let _ = (app.session_id)();
            if app.live.read().is_none() {
                actions::wake(app, core.clone());
            }
        });
    }
    use_future(move || async move {
        loop {
            tokio::time::sleep(Duration::from_secs(30)).await;
            *app.clock.write() += 1;
        }
    });

    let theme = app.config.read().theme.clone();
    let view = *app.view.read();
    let open = *app.sidebar_open.read();
    let sidebar_inline = open && fits();
    let sidebar_over = open && !fits() && *app.sidebar_overlay.read();
    let tight = tight();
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
            div { class: if tight { "body tight" } else { "body" },
                if sidebar_inline { sidebar::Sidebar {} }
                if sidebar_over {
                    div { class: "sidebar-scrim", onclick: move |_| app.sidebar_overlay.set(false) }
                    div { class: "sidebar-float", sidebar::Sidebar {} }
                }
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
            sidebar::ConfirmDelete {}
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
    // Settings that couldn't be read at startup (the file was moved aside).
    let mut config_error = use_signal(crate::config::load_error);
    if let Some(e) = config_error() {
        return rsx! {
            div { class: "strip error",
                span { class: "strip-text", "{e}" }
                button { class: "btn small ghost", onclick: move |_| config_error.set(None), "Dismiss" }
            }
        };
    }
    // Everything but the log (cloning thousands of log lines on each new line
    // of a build is slow); the log tail only when it's shown.
    let (s, last, log_tail) = {
        let r = b.read();
        let tail = if r.show_log {
            let n = r.log.len();
            r.log[n.saturating_sub(200)..].join("\n")
        } else {
            String::new()
        };
        (
            r.clone_without_log(),
            r.log.last().cloned().unwrap_or_default(),
            tail,
        )
    };
    let toggle_log = move |_| {
        let v = !b.read().show_log;
        b.write().show_log = v;
    };
    // OpenRouter runs without llama.cpp: no reminders to build or update it.
    let local = app.config.read().model_source == crate::config::ModelSource::Local;
    let official = actions::llama_from(&app) == crate::config::LlamaFrom::Release;
    let content = if s.building {
        let doing = if s.job == Some(crate::config::LlamaFrom::Release) { "Downloading llama.cpp" } else { "Building llama.cpp" };
        rsx! {
            div { class: "strip",
                Spinner { kind: "build" }
                span { class: "strip-text", span { class: "shimmer", "{doing}" } " " span { class: "muted mono", "{last}" } }
                button { class: "btn small ghost", onclick: toggle_log, if s.show_log { "Hide log" } else { "Show log" } }
            }
        }
    } else if let Some(e) = &s.error
        && s.offer_official
    {
        rsx! {
            div { class: "strip error",
                span { class: "strip-text", title: "{e}", "{e}" }
                button { class: "btn small primary", onclick: move |_| actions::use_official_build(app), "Use official build" }
                button { class: "btn small", onclick: move |_| actions::start_build(app), "Retry" }
                button { class: "btn small ghost", onclick: move |_| b.write().error = None, "Dismiss" }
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
    } else if s.installed.is_none() && local && official {
        let what = s.remote_what.as_deref().map(|w| format!(" ({w})")).unwrap_or_default();
        rsx! {
            div { class: "strip",
                span { class: "strip-text", "llama.cpp isn't installed yet. Download the official build for your graphics card{what} to run models." }
                button { class: "btn small primary", onclick: move |_| actions::start_build(app), "Download" }
            }
        }
    } else if s.installed.is_none() && local {
        rsx! {
            div { class: "strip",
                span { class: "strip-text", "llama.cpp isn't built yet. Build the latest commit to run models." }
                button { class: "btn small primary", onclick: move |_| actions::start_build(app), "Build now" }
            }
        }
    } else if let (Some(r), Some(i)) = (&s.remote, &s.installed)
        && r != i
        && !s.dismissed
        && local
    {
        let (from, to) = if official {
            (s.installed_label().unwrap_or_default(), s.remote_tag.clone().unwrap_or_else(|| short(r).to_string()))
        } else {
            (short(i).to_string(), short(r).to_string())
        };
        rsx! {
            div { class: "strip",
                span { class: "strip-text",
                    "llama.cpp update available "
                    span { class: "mono muted", "{from} → {to}" }
                }
                button { class: "btn small primary", onclick: move |_| actions::start_build(app), if official { "Download update" } else { "Build update" } }
                button { class: "btn small ghost", onclick: move |_| b.write().dismissed = true, "Later" }
            }
        }
    } else {
        rsx! {}
    };
    rsx! {
        {content}
        if s.show_log && !log_tail.is_empty() {
            div { class: "strip-log", pre { "{log_tail}" } }
        }
    }
}

/// Bring the window forward when the app is launched again, remember the open
/// session and the window size for next time.
fn use_instance_and_window_state(app: AppState) {
    let window = dioxus::desktop::use_window();
    // Later launches ask us to show the window.
    let w = window.clone();
    use_hook(move || {
        let Some(listener) = INSTANCE_LISTENER.lock().unwrap().take() else {
            return;
        };
        spawn(async move {
            if listener.set_nonblocking(true).is_err() {
                return;
            }
            let Ok(listener) = tokio::net::UnixListener::from_std(listener) else {
                return;
            };
            while let Ok((stream, _)) = listener.accept().await {
                if crate::single::serve_one(stream).await {
                    w.set_visible(true);
                    w.set_minimized(false);
                    w.set_focus();
                }
            }
        });
    });

    // Remember the session in view (a new, empty one isn't saved, so forget it).
    let current = use_memo(move || {
        let s = app.session.read();
        (!s.messages.is_empty()).then(|| s.id.clone())
    });
    use_effect(move || {
        let id = current();
        let mut config = app.config;
        if config.peek().last_session != id {
            config.write().last_session = id;
            app.save_config();
        }
    });

    // Window size: checked every couple of seconds, saved when it changed.
    use_future(move || {
        let window = window.clone();
        async move {
            loop {
                tokio::time::sleep(Duration::from_secs(2)).await;
                let w = &window.window;
                let maximized = w.is_maximized();
                let mut state = app.config.peek().window;
                if maximized {
                    // Keep the restored size; only note that it was maximized.
                    let base = state.unwrap_or(crate::config::WindowState {
                        width: 1400.0,
                        height: 900.0,
                        maximized: true,
                    });
                    state = Some(crate::config::WindowState { maximized: true, ..base });
                } else if !w.is_minimized() {
                    let size = w.inner_size().to_logical::<f64>(w.scale_factor());
                    state = Some(crate::config::WindowState {
                        width: size.width.round(),
                        height: size.height.round(),
                        maximized: false,
                    });
                }
                let mut config = app.config;
                if config.peek().window != state {
                    config.write().window = state;
                    app.save_config();
                }
            }
        }
    });
}
