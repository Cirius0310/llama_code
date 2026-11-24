//! UI actions that start background work and feed results back into signals.

use std::path::PathBuf;
use std::sync::Arc;

use dioxus::prelude::*;
use tokio_util::sync::CancellationToken;

use super::state::{
    AppState, Core, DownloadState, PendingPermission, RunState, ServerStatus, View,
};
use crate::agent::{self, AgentEvent, AgentRun, PermissionReply};
use crate::llama::build;
use crate::llama::client::ChatMessage;
use crate::llama::server::{ServerSpec, model_alias};
use crate::models::download;
use crate::models::hf::Variant;
use crate::session::Session;

pub fn send_message(app: AppState, core: Arc<Core>, text: String) {
    let text = text.trim().to_string();
    if text.is_empty() || app.run.read().running {
        return;
    }
    let mut session = app.session;
    let mut run = app.run;
    let mut server = app.server;
    let mut app = app;

    let project = session.read().project.clone();
    session
        .write()
        .messages
        .push(ChatMessage::user(with_file_refs(&text, &project)));
    let _ = session.write().save();
    app.refresh_sessions();

    let cancel = CancellationToken::new();
    *run.write() = RunState {
        running: true,
        started: Some(std::time::Instant::now()),
        status: Some("Preparing…".into()),
        cancel: Some(cancel.clone()),
        ..Default::default()
    };

    let cfg = app.config.read().clone();
    spawn(async move {
        let fail = move |msg: String| {
            let mut run = run;
            let mut w = run.write();
            w.running = false;
            w.status = None;
            w.error = Some(msg);
        };
        let Some(binary) = build::server_binary() else {
            fail("llama.cpp isn't built yet. Use “Build now” in the banner or Settings.".into());
            return;
        };
        let Some(spec) = ServerSpec::from_config(binary, &cfg) else {
            fail("No model selected. Pick or download one on the Models page.".into());
            return;
        };

        // Start (or reuse) llama-server, streaming status lines into the UI.
        let (stx, mut srx) = tokio::sync::mpsc::unbounded_channel::<String>();
        let core2 = core.clone();
        let spec2 = spec.clone();
        let ensure = tokio::spawn(async move {
            core2
                .server
                .ensure(&spec2, move |s| {
                    let _ = stx.send(s);
                })
                .await
        });
        while let Some(s) = srx.recv().await {
            server.set(ServerStatus::Starting(s.clone()));
            run.write().status = Some(s);
        }
        let info = match ensure.await {
            Ok(Ok(i)) => i,
            Ok(Err(e)) => {
                server.set(ServerStatus::Error(e.to_string()));
                fail(format!("Could not start llama-server: {e}"));
                return;
            }
            Err(e) => {
                fail(format!("Server task failed: {e}"));
                return;
            }
        };
        let model_name = model_alias(&info.model);
        server.set(ServerStatus::Ready {
            model: model_name.clone(),
            n_ctx: info.n_ctx,
        });
        if cancel.is_cancelled() {
            let mut w = run.write();
            w.running = false;
            w.status = None;
            return;
        }
        run.write().status = None;

        let snapshot = session.read().clone();
        let session_id = snapshot.id.clone();
        let mut ctx = core.tool_context(&snapshot.id, &snapshot.project);
        ctx.cancel = cancel.clone();
        let agent_run = AgentRun {
            base_url: info.base_url,
            system_prompt: agent::system_prompt(&snapshot.project, &model_name),
            messages: snapshot.messages,
            tool_results: snapshot.tool_results,
            always_allow: snapshot.always_allow,
            mode: core.mode.clone(),
            temperature: cfg.temperature,
            max_iterations: cfg.max_iterations,
            ctx,
        };
        session.write().model = Some(model_name);
        let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel();
        tokio::spawn(agent::run(agent_run, tx));

        while let Some(ev) = rx.recv().await {
            if session.read().id != session_id {
                // The user switched away; keep the run's results on disk only.
                if let AgentEvent::Finished(r) = ev {
                    if let Ok(mut s) = Session::load(&session_id) {
                        s.messages = r.messages;
                        s.tool_results = r.tool_results;
                        s.always_allow = r.always_allow;
                        let _ = s.save();
                    }
                    *run.write() = RunState::default();
                    app.refresh_sessions();
                    break;
                }
                continue;
            }
            match ev {
                AgentEvent::ContentDelta(t) => run.write().content.push_str(&t),
                AgentEvent::ReasoningDelta(t) => run.write().reasoning.push_str(&t),
                AgentEvent::ToolCallStreaming(name) => run.write().streaming_tool = Some(name),
                AgentEvent::AssistantMessage(m) => {
                    session.write().messages.push(m);
                    let mut w = run.write();
                    w.content.clear();
                    w.reasoning.clear();
                    w.streaming_tool = None;
                }
                AgentEvent::ToolStart { id } => {
                    let mut w = run.write();
                    w.tool_started.insert(id.clone(), std::time::Instant::now());
                    w.running_tools.insert(id);
                }
                AgentEvent::PermissionRequest {
                    id,
                    name,
                    args,
                    reply,
                } => {
                    run.write().pending = Some(PendingPermission {
                        id,
                        name,
                        args,
                        reply,
                    });
                }
                AgentEvent::ToolResult {
                    id,
                    output,
                    message,
                } => {
                    {
                        let mut w = run.write();
                        w.running_tools.remove(&id);
                        if w.pending.as_ref().is_some_and(|p| p.id == id) {
                            w.pending = None;
                        }
                    }
                    let mut s = session.write();
                    s.messages.push(message);
                    s.tool_results.insert(id, output);
                }
                AgentEvent::Todos(t) => session.write().todos = t,
                AgentEvent::Usage(u) => session.write().last_usage = Some(u),
                AgentEvent::Error(e) => run.write().error = Some(e),
                AgentEvent::Finished(r) => {
                    {
                        let mut s = session.write();
                        s.messages = r.messages;
                        s.tool_results = r.tool_results;
                        s.always_allow = r.always_allow;
                        let _ = s.save();
                    }
                    let mut w = run.write();
                    w.running = false;
                    w.pending = None;
                    w.content.clear();
                    w.reasoning.clear();
                    w.streaming_tool = None;
                    w.running_tools.clear();
                    w.cancel = None;
                    w.started = None;
                    let cancelled = r.cancelled;
                    drop(w);
                    app.refresh_sessions();
                    // Send the next queued message, unless the user pressed Stop.
                    if !cancelled && !app.queue.read().is_empty() {
                        let next = app.queue.write().remove(0);
                        send_message(app, core.clone(), next);
                    }
                    break;
                }
            }
        }
    });
}

/// Append a hint for `@path` mentions that point at existing files.
fn with_file_refs(text: &str, project: &std::path::Path) -> String {
    let refs: Vec<&str> = text
        .split_whitespace()
        .filter_map(|w| w.strip_prefix('@'))
        .map(|w| w.trim_end_matches([',', '.', ';', ':', ')']))
        .filter(|w| {
            let p = std::path::Path::new(w);
            if p.is_absolute() {
                p.is_file()
            } else {
                project.join(p).is_file()
            }
        })
        .collect();
    if refs.is_empty() {
        text.to_string()
    } else {
        format!(
            "{text}\n\n(Referenced files: {}. Read them before answering.)",
            refs.join(", ")
        )
    }
}

pub fn stop(app: AppState) {
    let mut run = app.run;
    let mut w = run.write();
    if let Some(c) = &w.cancel {
        c.cancel();
    }
    w.status = Some("Stopping…".into());
}

pub fn reply_permission(app: AppState, reply: PermissionReply) {
    let mut run = app.run;
    let pending = run.write().pending.take();
    if let Some(p) = pending
        && let Some(tx) = p.reply.lock().unwrap().take()
    {
        let _ = tx.send(reply);
    }
}

pub fn new_session(app: AppState, project: Option<PathBuf>) {
    if app.run.read().running {
        return;
    }
    let mut app = app;
    let project = project.unwrap_or_else(|| app.default_project());
    {
        let mut cfg = app.config.write();
        cfg.add_recent_project(project.clone());
    }
    app.save_config();
    app.session.set(Session::new(project));
    app.view.set(View::Chat);
    app.run.set(RunState::default());
}

pub fn open_session(app: AppState, id: &str) {
    if app.run.read().running {
        return;
    }
    let mut app = app;
    match Session::load(id) {
        Ok(s) => {
            push_nav(app, &s.id);
            app.session.set(s);
            app.run.set(RunState::default());
            app.view.set(View::Chat);
        }
        Err(e) => app.run.write().error = Some(format!("Could not open session: {e}")),
    }
}

pub fn delete_session(app: AppState, id: &str) {
    let mut app = app;
    let _ = Session::delete(id);
    if app.session.read().id == id {
        let project = app.session.read().project.clone();
        app.session.set(Session::new(project));
    }
    app.refresh_sessions();
}

/// Ask the OS for a folder, then use it for the current (empty) or a new session.
pub fn pick_project(app: AppState) {
    spawn(async move {
        let start = app.session.read().project.clone();
        let picked = rfd::AsyncFileDialog::new()
            .set_title("Choose a project folder")
            .set_directory(&start)
            .pick_folder()
            .await;
        let Some(folder) = picked else { return };
        let path = folder.path().to_path_buf();
        let mut app = app;
        if app.session.read().is_empty() && !app.run.read().running {
            app.session.write().project = path.clone();
            app.config.write().add_recent_project(path);
            app.save_config();
        } else {
            new_session(app, Some(path));
        }
    });
}

pub fn check_updates(app: AppState) {
    let mut build = app.build;
    if build.read().checking {
        return;
    }
    build.write().checking = true;
    build.write().installed = build::installed_sha();
    spawn(async move {
        let res = tokio::spawn(build::remote_head()).await;
        let mut w = build.write();
        w.checking = false;
        match res {
            Ok(Ok(sha)) => {
                w.remote = Some(sha);
                w.error = None;
            }
            Ok(Err(e)) => w.error = Some(format!("Update check failed: {e}")),
            Err(e) => w.error = Some(format!("Update check failed: {e}")),
        }
    });
}

pub fn start_build(app: AppState) {
    let mut build = app.build;
    if build.read().building {
        return;
    }
    {
        let mut w = build.write();
        w.building = true;
        w.error = None;
        w.log.clear();
        w.dismissed = false;
    }
    spawn(async move {
        let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel();
        let task = tokio::spawn(build::build_latest(tx, CancellationToken::new()));
        while let Some(line) = rx.recv().await {
            let mut w = build.write();
            w.log.push(line);
            let n = w.log.len();
            if n > 2000 {
                w.log.drain(..n - 2000);
            }
        }
        let result = task.await;
        let mut w = build.write();
        w.building = false;
        match result {
            Ok(Ok(sha)) => {
                w.installed = Some(sha.clone());
                w.remote = Some(sha);
                // llama-server restarts with the new binary on the next message
                // (the spec's binary path includes the commit).
            }
            Ok(Err(e)) => {
                w.error = Some(format!("Build failed: {e}"));
                w.show_log = true;
            }
            Err(e) => w.error = Some(format!("Build task failed: {e}")),
        }
    });
}

pub fn start_download(app: AppState, variant: Variant) {
    let key = format!("{}/{}", variant.repo, variant.label);
    let mut downloads = app.downloads;
    if downloads
        .read()
        .iter()
        .any(|d| d.key == key && !d.done && d.error.is_none())
    {
        return;
    }
    downloads.write().retain(|d| d.key != key);
    let cancel = CancellationToken::new();
    downloads.write().push(DownloadState {
        key: key.clone(),
        variant: variant.clone(),
        downloaded: 0,
        total: variant.total_size,
        error: None,
        done: false,
        cancel: cancel.clone(),
    });
    let mut models_rev = app.models_rev;
    let mut config = app.config;
    spawn(async move {
        let (ptx, mut prx) = tokio::sync::mpsc::unbounded_channel();
        let task = tokio::spawn(async move {
            download::download_variant(&variant, cancel, move |p| {
                let _ = ptx.send(p);
            })
            .await
        });
        while let Some(p) = prx.recv().await {
            if let Some(d) = downloads.write().iter_mut().find(|d| d.key == key) {
                d.downloaded = p.downloaded;
                d.total = p.total;
            }
        }
        let res = task.await;
        let mut list = downloads.write();
        let Some(d) = list.iter_mut().find(|d| d.key == key) else {
            return;
        };
        match res {
            Ok(Ok(path)) => {
                d.done = true;
                let no_model = config
                    .read()
                    .model_path
                    .as_ref()
                    .is_none_or(|p| !p.is_file());
                if no_model {
                    config.write().model_path = Some(path);
                    let _ = config.read().save();
                }
            }
            Ok(Err(e)) => d.error = Some(e.to_string()),
            Err(e) => d.error = Some(e.to_string()),
        }
        drop(list);
        *models_rev.write() += 1;
    });
}

pub fn select_model(app: AppState, path: PathBuf) {
    let mut config = app.config;
    config.write().model_path = Some(path);
    app.save_config();
}

fn push_nav(app: AppState, id: &str) {
    let mut nav = app.nav;
    let mut n = nav.write();
    if n.0.get(n.1).map(String::as_str) == Some(id) {
        return;
    }
    let keep = if n.0.is_empty() { 0 } else { n.1 + 1 };
    n.0.truncate(keep);
    n.0.push(id.to_string());
    n.1 = n.0.len() - 1;
}

/// Move back (-1) or forward (+1) through visited sessions.
pub fn nav_step(app: AppState, delta: i32) {
    if app.run.read().running {
        return;
    }
    let mut nav = app.nav;
    let target = {
        let n = nav.read();
        let i = n.1 as i64 + delta as i64;
        if i < 0 || i as usize >= n.0.len() {
            return;
        }
        (i as usize, n.0[i as usize].clone())
    };
    nav.write().1 = target.0;
    let mut app = app;
    match Session::load(&target.1) {
        Ok(s) => {
            app.session.set(s);
            app.run.set(RunState::default());
            app.view.set(View::Chat);
        }
        Err(_) => {
            nav.write().0.remove(target.0);
            let len = nav.read().0.len();
            nav.write().1 = target.0.min(len.saturating_sub(1));
        }
    }
}

pub fn rename_session(app: AppState, id: &str, title: String) {
    let title = title.trim().to_string();
    if title.is_empty() {
        return;
    }
    let mut app = app;
    if app.session.read().id == id {
        app.session.write().title = title;
        let _ = app.session.write().save();
    } else if let Ok(mut s) = Session::load(id) {
        s.title = title;
        let _ = s.save();
    }
    app.refresh_sessions();
}

pub fn rename_current(app: AppState, title: String) {
    let id = app.session.read().id.clone();
    rename_session(app, &id, title);
}
