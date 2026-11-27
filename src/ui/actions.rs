//! UI actions that start background work and feed results back into signals.

use std::path::PathBuf;
use std::sync::Arc;

use dioxus::prelude::*;
use dioxus::core::spawn_forever;
use tokio_util::sync::CancellationToken;

use super::state::{
    AppState, Core, DownloadState, Draft, PendingPermission, RunState, ServerStatus, View,
};
use crate::agent::{self, AgentEvent, AgentRun, PermissionReply};
use crate::llama::build;
use crate::llama::client::ChatMessage;
use crate::llama::server::{ServerSpec, model_alias};
use crate::models::download;
use crate::models::hf::Variant;
use crate::session::{Session, TitleKind};

/// Slash commands understood by the composer.
pub const COMMANDS: &[(&str, &str)] = &[
    ("/compact", "Summarize the conversation to free up context; add text to set a focus"),
    ("/clear", "Start a new session in this folder"),
];

/// Resolve "/comp" to "/compact" when unambiguous.
pub fn match_command(text: &str) -> Option<&'static str> {
    let t = text.trim();
    if !t.starts_with('/') || t.contains(char::is_whitespace) {
        return None;
    }
    if let Some((c, _)) = COMMANDS.iter().find(|(c, _)| *c == t) {
        return Some(c);
    }
    let hits: Vec<&str> = COMMANDS
        .iter()
        .map(|(c, _)| *c)
        .filter(|c| c.starts_with(t))
        .collect();
    (hits.len() == 1).then(|| hits[0])
}

/// Split "/compact focus text" into the command and its argument. Only
/// `/compact` takes an argument.
pub fn parse_command(text: &str) -> Option<(&'static str, String)> {
    let t = text.trim();
    let (head, rest) = t.split_once(char::is_whitespace).unwrap_or((t, ""));
    let cmd = match_command(head)?;
    let rest = rest.trim();
    if !rest.is_empty() && cmd != "/compact" {
        return None;
    }
    Some((cmd, rest.to_string()))
}

/// Why images can't be sent with the selected model, if they can't.
pub fn image_support_error(cfg: &crate::config::Config) -> Option<String> {
    let model = cfg.model_path.as_deref()?;
    if crate::models::download::find_mmproj(model).is_none() {
        return Some(format!(
            "{} can't read images: it has no vision projector (mmproj). Add one on the Models page.",
            model_alias(model)
        ));
    }
    if !cfg.model_settings().vision {
        return Some("Vision is turned off for this model in Settings → Model.".into());
    }
    None
}

/// Handle composer input: run a slash command or send it to the agent.
pub fn submit(app: AppState, core: Arc<Core>, draft: Draft) {
    if !draft.images.is_empty() {
        if let Some(e) = image_support_error(&app.config.read()) {
            let mut run = app.run;
            run.write().error = Some(e);
            return;
        }
        return send_message(app, core, draft);
    }
    let text = draft.text.clone();
    match parse_command(&text) {
        Some(("/compact", focus)) => compact_now(app, core, Some(focus).filter(|f| !f.is_empty())),
        Some(("/clear", _)) => {
            let p = app.session.read().project.clone();
            new_session(app, Some(p));
        }
        _ => send_message(app, core, draft),
    }
}

pub fn send_message(app: AppState, core: Arc<Core>, draft: Draft) {
    let text = draft.text.trim().to_string();
    if (text.is_empty() && draft.images.is_empty()) || app.run.read().running {
        return;
    }
    let mut session = app.session;
    let mut app = app;

    let project = session.read().project.clone();
    let mut msg = ChatMessage::user(with_file_refs(&text, &project));
    msg.images = draft.images;
    session.write().messages.push(msg);
    let _ = session.write().save();
    app.refresh_sessions();
    start_run(app, core);
}

/// A background task of the open session ended while the agent was idle: tell
/// the model and let it carry on (as Claude Code does).
pub fn wake(app: AppState, core: Arc<Core>) {
    if app.run.peek().running {
        return;
    }
    let id = app.session.peek().id.clone();
    if !crate::tools::tasks::registry().wake_pending(&id) {
        return;
    }
    let notices = agent::pending_notices(&id);
    if notices.is_empty() {
        return;
    }
    let mut session = app.session;
    session.write().messages.extend(notices);
    let _ = session.write().save();
    start_run(app, core);
}

/// How often streamed text is pushed to the view.
const STREAM_FLUSH: std::time::Duration = std::time::Duration::from_millis(40);

/// Streamed text received since the last flush to `AppState::stream`.
#[derive(Default)]
struct DeltaBuf {
    content: String,
    reasoning: String,
    last_flush: Option<std::time::Instant>,
}

impl DeltaBuf {
    fn is_empty(&self) -> bool {
        self.content.is_empty() && self.reasoning.is_empty()
    }

    /// Whether enough time passed since the last flush to show new text now.
    fn due(&self) -> bool {
        self.last_flush.is_none_or(|t| t.elapsed() >= STREAM_FLUSH)
    }

    fn deadline(&self) -> tokio::time::Instant {
        let at = self
            .last_flush
            .map_or_else(std::time::Instant::now, |t| t + STREAM_FLUSH);
        tokio::time::Instant::from_std(at)
    }

    /// Append the buffered text to the live reply (one signal write).
    fn flush(&mut self, app: AppState) {
        if self.is_empty() {
            return;
        }
        let (mut stream, mut run) = (app.stream, app.run);
        let started = {
            let mut s = stream.write();
            let started = (s.content.is_empty() && !self.content.is_empty())
                || (s.reasoning.is_empty() && !self.reasoning.is_empty());
            s.reasoning.push_str(&self.reasoning);
            s.content.push_str(&self.content);
            started
        };
        if started {
            run.write().new_phase();
        }
        self.content.clear();
        self.reasoning.clear();
        self.last_flush = Some(std::time::Instant::now());
    }
}

/// Send the next queued message, if any.
fn send_queued(app: AppState, core: Arc<Core>) {
    let mut queue = app.queue;
    if app.run.peek().running || queue.peek().is_empty() {
        return;
    }
    let next = queue.write().remove(0);
    submit(app, core, next);
}

/// Run the agent on the open session as it stands.
fn start_run(app: AppState, core: Arc<Core>) {
    let mut session = app.session;
    let mut run = app.run;
    let mut stream = app.stream;
    let mut app = app;
    let cancel = CancellationToken::new();
    *run.write() = RunState {
        running: true,
        started: Some(std::time::Instant::now()),
        phase: Some(std::time::Instant::now()),
        status: Some("Preparing…".into()),
        cancel: Some(cancel.clone()),
        ..Default::default()
    };
    stream.set(Default::default());

    let cfg = app.config.read().clone();
    // Not tied to the component that started it: leaving the chat view (e.g. for
    // the Models page) must not drop the run's event loop.
    spawn_forever(async move {
        let fail = move |msg: String| {
            let mut run = run;
            let mut w = run.write();
            w.running = false;
            w.status = None;
            w.cancel = None;
            w.error = Some(msg);
        };
        let info = match start_server(app, core.clone(), &cfg, &cancel).await {
            Ok(i) => i,
            Err(_) if cancel.is_cancelled() => {
                // Stopped while the model was loading: back to idle, no error.
                let mut w = run.write();
                w.running = false;
                w.status = None;
                w.cancel = None;
                return;
            }
            Err(e) => {
                fail(e);
                return;
            }
        };
        let model_name = model_alias(&info.model);
        server_ready(app, model_name.clone(), info.n_ctx);
        if cancel.is_cancelled() {
            let mut w = run.write();
            w.running = false;
            w.status = None;
            w.cancel = None;
            return;
        }
        {
            let mut w = run.write();
            w.status = None;
            w.new_phase();
        }

        let snapshot = session.read().clone();
        let session_id = snapshot.id.clone();
        let mut ctx = core.tool_context(&snapshot.id, &snapshot.project);
        ctx.cancel = cancel.clone();
        let cfg2 = cfg.clone();
        let settings = tokio::task::spawn_blocking(move || agent::model_run_settings(&cfg2))
            .await
            .unwrap_or_default();
        let agent_run = AgentRun {
            sampling: settings.sampling,
            effort: settings.effort,
            default_effort: settings.default_effort,
            summary_effort: settings.summary_effort,
            n_ctx: info.n_ctx.unwrap_or(cfg.ctx_estimate()),
            compactions: snapshot.compactions,
            clear_before: snapshot.clear_before,
            token_ratio: snapshot.token_ratio,
            vision: info.vision,
            base_url: info.base_url,
            system_prompt: core.system_prompt(&snapshot.id, &snapshot.project, &model_name),
            messages: snapshot.messages,
            tool_results: snapshot.tool_results,
            always_allow: snapshot.always_allow,
            mode: core.mode.clone(),
            ctx,
        };
        session.write().model = Some(model_name);
        let base_url = agent_run.base_url.clone();
        let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel();
        let agent_task = tokio::spawn(agent::run(agent_run, tx));

        let mut buf = DeltaBuf::default();
        let mut finished = false;
        loop {
            // Streamed text is shown in batches (STREAM_FLUSH apart), so a fast
            // model doesn't re-render the view once per token.
            let ev = if buf.is_empty() {
                rx.recv().await
            } else {
                tokio::select! {
                    ev = rx.recv() => ev,
                    _ = tokio::time::sleep_until(buf.deadline()) => {
                        buf.flush(app);
                        continue;
                    }
                }
            };
            let Some(ev) = ev else { break };
            match ev {
                AgentEvent::ContentDelta(t) => {
                    buf.content.push_str(&t);
                    if buf.due() {
                        buf.flush(app);
                    }
                    continue;
                }
                AgentEvent::ReasoningDelta(t) => {
                    buf.reasoning.push_str(&t);
                    if buf.due() {
                        buf.flush(app);
                    }
                    continue;
                }
                _ => buf.flush(app),
            }
            match ev {
                AgentEvent::ContentDelta(_) | AgentEvent::ReasoningDelta(_) => {}
                AgentEvent::ToolCallStreaming(name) => {
                    if stream.peek().tool.as_deref() != Some(name.as_str()) {
                        run.write().new_phase();
                        stream.write().tool = Some(name);
                    }
                }
                AgentEvent::AssistantMessage(m) => {
                    session.write().messages.push(m);
                    run.write().new_phase();
                    stream.set(Default::default());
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
                        if w.running_tools.is_empty() {
                            w.new_phase();
                        }
                        if w.pending.as_ref().is_some_and(|p| p.id == id) {
                            w.pending = None;
                        }
                    }
                    let mut s = session.write();
                    s.messages.push(message);
                    s.tool_results.insert(id, output);
                    // Keep the turn so far on disk: a crash or closing the window
                    // mid-run shouldn't lose it (its file edits are already made).
                    let _ = s.save();
                }
                AgentEvent::Todos(t) => session.write().todos = t,
                AgentEvent::TaskNotice(m) | AgentEvent::Note(m) => session.write().messages.push(m),
                AgentEvent::Usage(u) => {
                    let mut s = session.write();
                    s.last_usage = Some(u.keep_speed(s.last_usage));
                }
                AgentEvent::Compacting => {
                    let mut w = run.write();
                    w.new_phase();
                    w.status = Some("Compacting conversation".into());
                }
                AgentEvent::Compacted(c) => {
                    run.write().status = None;
                    let mut s = session.write();
                    s.last_usage = Some(
                        crate::llama::client::Usage::new(c.tokens_after, 0).keep_speed(s.last_usage),
                    );
                    s.compactions.push(c);
                }
                AgentEvent::Cleared(at) => {
                    run.write().status = None;
                    session.write().clear_before = at;
                }
                AgentEvent::Context(info) => {
                    // A compaction that turned out not to be worth it ends here.
                    if run.peek().status.as_deref() == Some("Compacting conversation") {
                        run.write().status = None;
                    }
                    session.write().context = Some(info);
                }
                AgentEvent::Error(e) => {
                    let mut w = run.write();
                    w.status = None;
                    w.error = Some(e);
                }
                AgentEvent::Finished(r) => {
                    finished = true;
                    {
                        let mut s = session.write();
                        s.messages = r.messages;
                        s.tool_results = r.tool_results;
                        s.always_allow = r.always_allow;
                        s.compactions = r.compactions;
                        s.clear_before = r.clear_before;
                        s.token_ratio = r.token_ratio;
                        let _ = s.save();
                    }
                    stream.set(Default::default());
                    let mut w = run.write();
                    w.running = false;
                    w.pending = None;
                    w.running_tools.clear();
                    w.cancel = None;
                    w.started = None;
                    w.phase = None;
                    let cancelled = r.cancelled;
                    drop(w);
                    app.refresh_sessions();
                    generate_title(app, session_id.clone(), base_url.clone());
                    // Send the next queued message, unless the user pressed Stop.
                    if !cancelled {
                        send_queued(app, core.clone());
                    }
                    break;
                }
            }
        }
        if !finished {
            // The agent ended without reporting back (it panicked): keep what it
            // produced so far and let the user carry on.
            let why = match agent_task.await {
                Err(e) if e.is_panic() => {
                    let p = e.into_panic();
                    p.downcast_ref::<String>()
                        .cloned()
                        .or_else(|| p.downcast_ref::<&str>().map(|s| s.to_string()))
                        .unwrap_or_else(|| "unknown error".into())
                }
                Err(e) => e.to_string(),
                Ok(()) => "it ended without a reply".into(),
            };
            if session.peek().id == session_id {
                let _ = session.write().save();
            }
            stream.set(Default::default());
            *run.write() = RunState {
                error: Some(format!("The agent stopped unexpectedly: {why}")),
                ..Default::default()
            };
            app.refresh_sessions();
        }
    });
}

/// Sessions with a title request in flight.
static TITLES_IN_FLIGHT: std::sync::Mutex<Vec<String>> = std::sync::Mutex::new(Vec::new());

/// Ask the model to name the session, in the background (Settings → General →
/// Generate session titles). Leaves the first-message title on failure, and never
/// replaces a title the user set.
fn generate_title(app: AppState, session_id: String, base_url: String) {
    if !app.config.read().auto_titles {
        return;
    }
    let snapshot = if app.session.read().id == session_id {
        app.session.read().clone()
    } else {
        match Session::load(&session_id) {
            Ok(s) => s,
            Err(_) => return,
        }
    };
    // Only greetings so far: try again after the next message.
    if !snapshot.wants_generated_title()
        || agent::title::title_input(&snapshot.messages).is_none()
    {
        return;
    }
    {
        let mut busy = TITLES_IN_FLIGHT.lock().unwrap();
        if busy.contains(&session_id) {
            return;
        }
        busy.push(session_id.clone());
    }
    spawn_forever(async move {
        let messages = snapshot.messages;
        let res = tokio::spawn(async move {
            agent::title::generate(&base_url, &messages, &CancellationToken::new()).await
        })
        .await;
        TITLES_IN_FLIGHT.lock().unwrap().retain(|i| i != &session_id);
        let title = match res {
            Ok(Ok(t)) => t,
            Ok(Err(e)) => {
                eprintln!("session title: {e}");
                None
            }
            Err(e) => {
                eprintln!("session title: {e}");
                None
            }
        };
        let apply = |s: &mut Session| {
            if s.title_kind != TitleKind::FirstMessage || s.is_empty() {
                return false;
            }
            s.title_attempts = s.title_attempts.saturating_add(1);
            if let Some(t) = &title {
                s.title = t.clone();
                s.title_kind = TitleKind::Generated;
            }
            true
        };
        let mut app = app;
        let mut session = app.session;
        if session.read().id == session_id {
            let mut s = session.write();
            if apply(&mut s) {
                let _ = s.save_meta();
            }
        } else if let Ok(mut s) = Session::load(&session_id)
            && apply(&mut s)
        {
            let _ = s.save_meta();
        }
        app.refresh_sessions();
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

/// Take message `idx` and everything after it out of the conversation.
pub fn rewind(app: AppState, idx: usize) {
    if app.run.read().running {
        return;
    }
    let mut session = app.session;
    {
        let mut s = session.write();
        if idx >= s.messages.len() {
            return;
        }
        let removed: Vec<String> = s.messages[idx..]
            .iter()
            .flat_map(|m| m.tool_calls.iter().flatten().map(|c| c.id.clone()))
            .collect();
        s.messages.truncate(idx);
        for id in removed {
            s.tool_results.remove(&id);
        }
        // A summary of messages that are still there stays valid.
        s.compactions.retain(|c| c.at <= idx);
        s.clear_before = s.clear_before.min(idx);
        s.context = None;
        s.last_usage = None;
        if s.messages.is_empty() {
            // Nothing left: empty sessions aren't kept on disk.
            let _ = crate::session::Session::delete(&s.id);
            s.title = "New session".into();
            s.title_kind = TitleKind::FirstMessage;
            s.title_attempts = 0;
        } else {
            let _ = s.save();
        }
    }
    let mut run = app.run;
    run.write().error = None;
    let mut app = app;
    app.refresh_sessions();
}

/// Replace message `idx` with `text` and continue the conversation from there.
pub fn edit_and_resend(app: AppState, core: Arc<Core>, idx: usize, text: String) {
    let images = app
        .session
        .read()
        .messages
        .get(idx)
        .map(|m| m.images.clone())
        .unwrap_or_default();
    if app.run.read().running || (text.trim().is_empty() && images.is_empty()) {
        return;
    }
    rewind(app, idx);
    send_message(app, core, Draft { text, images });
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
    let mut app = app;
    // The open session: just show it (also while it runs, e.g. coming back from
    // the Models page).
    if app.session.peek().id == id {
        app.view.set(View::Chat);
        return;
    }
    if app.run.read().running {
        return;
    }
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

/// Ask before deleting a session (the dialog calls `delete_session`).
pub fn confirm_delete(app: AppState, id: &str) {
    let mut app = app;
    app.menu.set(None);
    app.confirm_delete.set(Some(id.to_string()));
}

pub fn delete_session(app: AppState, id: &str) {
    let mut app = app;
    // The running session can't be deleted out from under the agent.
    if app.run.read().running && app.session.read().id == id {
        return;
    }
    let _ = Session::delete(id);
    if app.session.read().id == id {
        let project = app.session.read().project.clone();
        app.session.set(Session::new(project));
    }
    app.refresh_sessions();
}

/// Ask the OS for a folder, then use it for the current (empty) or a new session.
pub fn pick_project(app: AppState) {
    spawn_forever(async move {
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
    spawn_forever(async move {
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
    spawn_forever(async move {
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
    spawn_forever(async move {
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
    {
        let mut c = config.write();
        c.model_path = Some(path);
        // First use: store the recommended sampling for this model family.
        let _ = c.model_settings_mut();
    }
    app.save_config();
}

/// Find the repo's vision projector and download it like a model variant.
pub fn start_mmproj_download(app: AppState, repo: String) {
    spawn_forever(async move {
        let r2 = repo.clone();
        match tokio::spawn(async move { crate::models::hf::list_mmproj(&r2).await }).await {
            Ok(Ok(files)) => match files.into_iter().next() {
                Some(f) => start_download(
                    app,
                    Variant {
                        repo: repo.clone(),
                        label: f.path.trim_end_matches(".gguf").to_string(),
                        total_size: f.size,
                        files: vec![f],
                    },
                ),
                None => {
                    let mut run = app.run;
                    run.write().error = Some(format!("{repo} has no vision projector."));
                }
            },
            Ok(Err(e)) => {
                let mut run = app.run;
                run.write().error = Some(e.to_string());
            }
            Err(_) => {}
        }
    });
}

/// Set the reasoning effort of the selected model (`None` = template default).
pub fn set_effort(app: AppState, effort: Option<String>) {
    let mut config = app.config;
    if let Some(ms) = config.write().model_settings_mut() {
        ms.effort = effort;
    }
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
        let mut s = app.session.write();
        s.title = title;
        s.title_kind = TitleKind::Manual;
        let _ = s.save_meta();
    } else if let Ok(mut s) = Session::load(id) {
        s.title = title;
        s.title_kind = TitleKind::Manual;
        let _ = s.save_meta();
    }
    app.refresh_sessions();
}

/// Copy a session under a new id and open the copy.
pub fn fork_session(app: AppState, id: &str) {
    if app.run.read().running {
        return;
    }
    let mut app = app;
    let source = if app.session.read().id == id {
        Ok(app.session.read().clone())
    } else {
        Session::load(id)
    };
    match source {
        Ok(s) => {
            let mut f = s.fork();
            if let Err(e) = f.save() {
                app.run.write().error = Some(format!("Could not fork session: {e}"));
                return;
            }
            app.refresh_sessions();
            open_session(app, &f.id);
        }
        Err(e) => app.run.write().error = Some(format!("Could not fork session: {e}")),
    }
}

pub fn set_pinned(app: AppState, id: &str, pinned: bool) {
    let mut app = app;
    if app.session.read().id == id {
        app.session.write().pinned = pinned;
        let _ = app.session.read().save_meta();
    } else if let Ok(mut s) = Session::load(id) {
        s.pinned = pinned;
        let _ = s.save_meta();
    }
    app.refresh_sessions();
}

pub fn rename_current(app: AppState, title: String) {
    let id = app.session.read().id.clone();
    rename_session(app, &id, title);
}

/// Show the server as ready, and remember the context size if llama.cpp picked it.
fn server_ready(app: AppState, model: String, n_ctx: Option<u64>) {
    let mut server = app.server;
    server.set(ServerStatus::Ready { model, n_ctx });
    let Some(n) = n_ctx else { return };
    let mut config = app.config;
    // Checked on a copy first: writing the signal re-renders everything that reads it.
    if config.peek().clone().record_ctx(n) {
        config.write().record_ctx(n);
        app.save_config();
    }
}

/// Start (or reuse) llama-server for the configured model, streaming status lines
/// into the UI.
async fn start_server(
    app: AppState,
    core: Arc<Core>,
    cfg: &crate::config::Config,
    cancel: &CancellationToken,
) -> Result<crate::llama::server::ServerInfo, String> {
    let mut run = app.run;
    let mut server = app.server;
    let Some(binary) = build::server_binary() else {
        return Err("llama.cpp isn't built yet. Use “Build now” in the banner or Settings.".into());
    };
    let Some(spec) = ServerSpec::from_config(binary, cfg) else {
        return Err("No model selected. Pick or download one on the Models page.".into());
    };
    let (stx, mut srx) = tokio::sync::mpsc::unbounded_channel::<String>();
    let cancel = cancel.clone();
    let ensure = tokio::spawn(async move {
        core.server
            .ensure(&spec, &cancel, move |s| {
                let _ = stx.send(s);
            })
            .await
    });
    while let Some(s) = srx.recv().await {
        server.set(ServerStatus::Starting(s.clone()));
        let mut run = run.write();
        // Keep "Stopping…" up once Stop was pressed.
        if run.cancel.as_ref().is_none_or(|c| !c.is_cancelled()) {
            run.status = Some(s);
        }
    }
    match ensure.await {
        Ok(Ok(i)) => Ok(i),
        Ok(Err(e)) if crate::llama::server::is_cancelled(&e) => {
            server.set(ServerStatus::Stopped);
            Err("llama-server was stopped before the model finished loading.".into())
        }
        Ok(Err(e)) => {
            server.set(ServerStatus::Error(e.to_string()));
            Err(format!("Could not start llama-server: {e}"))
        }
        Err(e) => Err(format!("Server task failed: {e}")),
    }
}

/// Summarize the conversation now (the `/compact [focus]` command).
pub fn compact_now(app: AppState, core: Arc<Core>, focus: Option<String>) {
    if app.run.read().running {
        return;
    }
    let mut run = app.run;
    let mut session = app.session;
    let mut app = app;
    if session.read().messages.is_empty() {
        run.write().error = Some("Nothing to compact yet.".into());
        return;
    }
    let cancel = CancellationToken::new();
    *run.write() = RunState {
        running: true,
        started: Some(std::time::Instant::now()),
        phase: Some(std::time::Instant::now()),
        status: Some("Compacting conversation".into()),
        cancel: Some(cancel.clone()),
        ..Default::default()
    };
    let cfg = app.config.read().clone();
    spawn_forever(async move {
        let result: Result<Option<crate::agent::compact::Compaction>, String> = async {
            let info = start_server(app, core.clone(), &cfg, &cancel).await?;
            let model_name = model_alias(&info.model);
            server_ready(app, model_name.clone(), info.n_ctx);
            run.write().status = Some("Compacting conversation".into());
            let snap = session.read().clone();
            let n_ctx = info.n_ctx.unwrap_or(cfg.ctx_estimate());
            let cfg2 = cfg.clone();
            let summary_effort =
                tokio::task::spawn_blocking(move || agent::model_run_settings(&cfg2))
                    .await
                    .unwrap_or_default()
                    .summary_effort;
            let before = snap
                .last_usage
                .map_or(0, |u| u.prompt_tokens + u.completion_tokens);
            let system = core.system_prompt(&snap.id, &snap.project, &model_name);
            let owner = snap.id.clone();
            let todos = snap.todos.clone();
            let c2 = cancel.clone();
            tokio::spawn(async move {
                agent::compact_messages(
                    agent::CompactJob {
                        base_url: &info.base_url,
                        system_prompt: &system,
                        messages: &snap.messages,
                        tool_results: &snap.tool_results,
                        previous: snap.compactions.last(),
                        clear_before: snap.clear_before,
                        n_ctx,
                        ratio: snap
                            .token_ratio
                            .unwrap_or_else(crate::agent::compact::default_ratio),
                        tokens_before: before,
                        manual: true,
                        force: true,
                        focus: focus.as_deref(),
                        summary_effort: summary_effort.as_deref(),
                        todos: &todos,
                        owner: &owner,
                        project: &snap.project,
                    },
                    &c2,
                )
                .await
            })
            .await
            .map_err(|e| e.to_string())?
            .map_err(|e| format!("Could not compact the conversation: {e}"))
        }
        .await;
        let mut w = run.write();
        w.running = false;
        w.status = None;
        w.cancel = None;
        w.started = None;
        match result {
            Ok(Some(c)) => {
                drop(w);
                let mut s = session.write();
                s.last_usage = Some(crate::llama::client::Usage::new(c.tokens_after, 0).keep_speed(s.last_usage));
                s.compactions.push(c);
                let _ = s.save();
                drop(s);
                app.refresh_sessions();
            }
            Ok(None) => w.error = Some("Nothing older to summarize yet — the conversation is already as short as it can be.".into()),
            Err(_) if cancel.is_cancelled() => {}
            Err(e) => w.error = Some(e),
        }
        // Messages typed while compacting go out now.
        if !cancel.is_cancelled() {
            send_queued(app, core.clone());
        }
    });
}

#[cfg(test)]
mod tests {
    use super::{match_command, parse_command};

    #[test]
    fn slash_commands() {
        assert_eq!(match_command("/compact"), Some("/compact"));
        assert_eq!(match_command(" /comp "), Some("/compact"));
        assert_eq!(match_command("/c"), None, "ambiguous");
        assert_eq!(match_command("/compact now please"), None);
        assert_eq!(match_command("compact"), None);
        assert_eq!(parse_command(" /comp "), Some(("/compact", String::new())));
        assert_eq!(
            parse_command("/compact  the parser work "),
            Some(("/compact", "the parser work".into()))
        );
        assert_eq!(parse_command("/clear now"), None, "only /compact takes text");
        assert_eq!(parse_command("hello /compact"), None);
    }
}

#[cfg(test)]
mod vision_tests {
    use super::image_support_error;
    use crate::config::Config;

    #[test]
    fn image_support_depends_on_projector_and_setting() {
        let dir = tempfile::tempdir().unwrap();
        let model = dir.path().join("m-Q4_K_M.gguf");
        std::fs::write(&model, b"x").unwrap();
        let mut cfg = Config {
            model_path: Some(model.clone()),
            ..Default::default()
        };
        assert!(
            image_support_error(&cfg)
                .unwrap()
                .contains("no vision projector")
        );
        std::fs::write(dir.path().join("mmproj-F16.gguf"), b"x").unwrap();
        assert_eq!(image_support_error(&cfg), None);
        cfg.model_settings_mut().unwrap().vision = false;
        assert!(image_support_error(&cfg).unwrap().contains("turned off"));
    }
}
