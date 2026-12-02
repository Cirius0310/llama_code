//! UI actions that start background work and feed results back into signals.

use std::path::PathBuf;
use std::sync::Arc;

use dioxus::prelude::*;
use dioxus::core::spawn_forever;
use tokio_util::sync::CancellationToken;

use super::state::{
    AppState, Core, DownloadState, Draft, Parked, PendingPermission, PendingPlan, PendingQuestion, RunState,
    ServerStatus, StreamState, View,
};
use crate::agent::permissions::{self, PermissionMode};
use crate::agent::{self, AgentEvent, AgentRun, PermissionReply, SubUpdate};
use crate::config::LlamaFrom;
use crate::llama::build;
use crate::llama::client::{Api, ChatMessage, Target};
use crate::llama::server::{ServerSpec, model_alias};
use crate::models::download;
use crate::models::hf::Variant;
use crate::file_history;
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

/// The session a run works on, wherever its state is: in the open session's
/// signals while it's shown, in `AppState::parked` while the user looks at
/// another session.
#[derive(Clone)]
struct Live {
    app: AppState,
    id: String,
}

impl Live {
    /// The open session.
    fn shown(app: AppState) -> Live {
        let id = app.session.peek().id.clone();
        Live { app, id }
    }

    fn is_shown(&self) -> bool {
        self.app.session.peek().id == self.id
    }

    fn parked<R>(&self, f: impl FnOnce(&mut Parked) -> R) -> R {
        let mut parked = self.app.parked;
        let mut w = parked.write();
        match w.as_mut().filter(|p| p.session.id == self.id) {
            Some(p) => f(p),
            // Neither shown nor parked (it can't be: a running session can't be
            // deleted): the update goes nowhere.
            None => f(&mut Parked::new(Session::new(PathBuf::new()))),
        }
    }

    fn peek_parked<R>(&self, f: impl FnOnce(Option<&Parked>) -> R) -> R {
        let p = self.app.parked.peek();
        f(p.as_ref().filter(|p| p.session.id == self.id))
    }

    fn session<R>(&self, f: impl FnOnce(&mut Session) -> R) -> R {
        if self.is_shown() {
            let mut s = self.app.session;
            return f(&mut s.write());
        }
        self.parked(|p| f(&mut p.session))
    }

    fn run<R>(&self, f: impl FnOnce(&mut RunState) -> R) -> R {
        if self.is_shown() {
            let mut r = self.app.run;
            return f(&mut r.write());
        }
        self.parked(|p| f(&mut p.run))
    }

    fn stream<R>(&self, f: impl FnOnce(&mut StreamState) -> R) -> R {
        if self.is_shown() {
            let mut s = self.app.stream;
            return f(&mut s.write());
        }
        self.parked(|p| f(&mut p.stream))
    }

    fn queue<R>(&self, f: impl FnOnce(&mut Vec<Draft>) -> R) -> R {
        if self.is_shown() {
            let mut q = self.app.queue;
            return f(&mut q.write());
        }
        self.parked(|p| f(&mut p.queue))
    }

    /// Read the session without subscribing to it or marking it changed.
    fn peek_session<R>(&self, f: impl FnOnce(&Session) -> R) -> R {
        if self.is_shown() {
            return f(&self.app.session.peek());
        }
        self.peek_parked(|p| match p {
            Some(p) => f(&p.session),
            None => f(&Session::new(PathBuf::new())),
        })
    }

    fn peek_run<R>(&self, f: impl FnOnce(&RunState) -> R) -> R {
        if self.is_shown() {
            return f(&self.app.run.peek());
        }
        self.peek_parked(|p| match p {
            Some(p) => f(&p.run),
            None => f(&RunState::default()),
        })
    }

    fn peek_tool(&self) -> Option<String> {
        if self.is_shown() {
            return self.app.stream.peek().tool.clone();
        }
        self.peek_parked(|p| p.and_then(|p| p.stream.tool.clone()))
    }
}

/// Handle composer input: run a slash command or send it to the agent.
pub fn submit(app: AppState, core: Arc<Core>, draft: Draft) {
    submit_to(Live::shown(app), core, draft);
}

fn submit_to(live: Live, core: Arc<Core>, draft: Draft) {
    let app = live.app;
    if !draft.images.is_empty() {
        if let Some(e) = image_support_error(&app.config.peek()) {
            live.run(|r| r.error = Some(e));
            return;
        }
        return send_to(live, core, draft);
    }
    match parse_command(&draft.text) {
        Some(("/compact", focus)) => compact(live, core, Some(focus).filter(|f| !f.is_empty())),
        // A new session replaces the open one, so not for a session out of sight.
        Some(("/clear", _)) if live.is_shown() => {
            let p = live.peek_session(|s| s.project.clone());
            new_session(app, Some(p));
        }
        Some(("/clear", _)) => {}
        _ => send_to(live, core, draft),
    }
}

pub fn send_message(app: AppState, core: Arc<Core>, draft: Draft) {
    send_to(Live::shown(app), core, draft);
}

/// Add the user's message to `live`'s session and run the agent on it.
fn send_to(live: Live, core: Arc<Core>, draft: Draft) {
    let text = draft.text.trim().to_string();
    let mut app = live.app;
    if (text.is_empty() && draft.images.is_empty()) || app.busy() {
        return;
    }
    let project = live.peek_session(|s| s.project.clone());
    let mut msg = ChatMessage::user(with_file_refs(&text, &project));
    msg.images = draft.images;
    live.session(|s| {
        s.messages.push(msg);
        let _ = s.save();
    });
    app.refresh_sessions();
    start_run(live, core);
}

/// A background task of the open session ended while the agent was idle: tell
/// the model and let it carry on (as Claude Code does).
pub fn wake(app: AppState, core: Arc<Core>) {
    if app.busy() {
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
    let live = Live::shown(app);
    live.session(|s| {
        s.messages.extend(notices);
        let _ = s.save();
    });
    start_run(live, core);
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
    fn flush(&mut self, live: &Live) {
        if self.is_empty() {
            return;
        }
        let started = live.stream(|s| {
            let started = (s.content.is_empty() && !self.content.is_empty())
                || (s.reasoning.is_empty() && !self.reasoning.is_empty());
            s.reasoning.push_str(&self.reasoning);
            s.content.push_str(&self.content);
            started
        });
        if started {
            live.run(|r| r.new_phase());
        }
        self.content.clear();
        self.reasoning.clear();
        self.last_flush = Some(std::time::Instant::now());
    }
}

/// A run of `live` ended. Messages typed meanwhile go out now (unless the user
/// pressed Stop); otherwise the app is free for a run in any session.
fn run_ended(live: &Live, core: Arc<Core>, send_next: bool) {
    let mut app = live.app;
    app.live.set(None);
    // The error stays with the session: opening another one, or restarting the
    // app, doesn't lose it.
    let error = live.peek_run(|r| r.error.clone());
    set_session_error(live, error);
    if send_next && !app.busy() {
        let next = live.queue(|q| (!q.is_empty()).then(|| q.remove(0)));
        if let Some(next) = next {
            submit_to(live.clone(), core, next);
        }
    }
    if app.busy() {
        return;
    }
    // A parked session that's done is on disk; keep it only for an error or
    // queued messages to show when it's opened again.
    let drop_parked = live.peek_parked(|p| {
        p.is_some_and(|p| p.run.error.is_none() && p.queue.is_empty())
    });
    if drop_parked {
        app.parked.set(None);
    }
}

/// Keep `error` with `live`'s session, on disk too (saved only when it changes).
fn set_session_error(live: &Live, error: Option<String>) {
    if live.peek_session(|s| s.error != error) {
        live.session(|s| {
            s.error = error;
            let _ = s.save_meta();
        });
    }
}

/// Run the agent again on the open session as it stands: the error line's Retry,
/// after a run that ended with an error (a provider's refusal, a server that
/// didn't start).
pub fn retry(app: AppState, core: Arc<Core>) {
    if app.busy() || !app.session.peek().can_retry() {
        return;
    }
    start_run(Live::shown(app), core);
}

/// The run is over before the agent started (no server, or stopped while the
/// model loaded).
fn run_failed(live: &Live, core: Arc<Core>, error: Option<String>) {
    live.run(|w| {
        w.running = false;
        w.subagents.clear();
        w.status = None;
        w.cancel = None;
        w.started = None;
        w.phase = None;
        if error.is_some() {
            w.error = error;
        }
    });
    run_ended(live, core, false);
}

/// Run the agent on `live`'s session as it stands.
fn start_run(live: Live, core: Arc<Core>) {
    let mut app = live.app;
    app.live.set(Some(live.id.clone()));
    let cancel = CancellationToken::new();
    live.run(|r| {
        *r = RunState {
            running: true,
            started: Some(std::time::Instant::now()),
            phase: Some(std::time::Instant::now()),
            status: Some("Preparing…".into()),
            cancel: Some(cancel.clone()),
            ..Default::default()
        }
    });
    live.stream(|s| *s = Default::default());
    set_session_error(&live, None);

    let cfg = app.config.peek().clone();
    // Not tied to the component that started it: leaving the chat view (e.g. for
    // the Models page) must not drop the run's event loop.
    spawn_forever(async move {
        let info = match start_server(&live, core.clone(), &cfg, &cancel).await {
            Ok(i) => i,
            // Stopped while the model was loading: back to idle, no error.
            Err(_) if cancel.is_cancelled() => return run_failed(&live, core, None),
            Err(e) => return run_failed(&live, core, Some(e)),
        };
        let model_name = info.name.clone();
        target_ready(app, &info);
        if cancel.is_cancelled() {
            return run_failed(&live, core, None);
        }
        live.run(|w| {
            w.status = None;
            w.new_phase();
        });

        let snapshot = live.peek_session(|s| s.clone());
        let session_id = snapshot.id.clone();
        // The session keeps its own rules; the project's live in the config.
        let session_rules = snapshot.always_allow.clone();
        let mut ctx = core.tool_context(&snapshot.id, &snapshot.project);
        ctx.cancel = cancel.clone();
        crate::scratch::ensure(&snapshot.id);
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
            role: Default::default(),
            // GenerateImage pauses the app's llama-server; OpenRouter isn't the app's to pause.
            server: match info.endpoint.api {
                Api::Llama => Some(crate::llama::server::Pausable::Llama(core.server.clone())),
                Api::Strata => Some(crate::llama::server::Pausable::Strata(core.strata.clone())),
                Api::OpenRouter => None,
            },
            endpoint: info.endpoint,
            system_prompt: core.system_prompt(&snapshot.id, &snapshot.project, &model_name, cfg.images.enabled),
            messages: snapshot.messages,
            tool_results: snapshot.tool_results,
            always_allow: snapshot
                .always_allow
                .union(&cfg.allowed_in(&snapshot.project))
                .cloned()
                .collect(),
            mode: core.mode.clone(),
            ctx,
            images: cfg.images.enabled,
        };
        live.session(|s| s.model = Some(model_name.clone()));
        let endpoint = agent_run.endpoint.clone();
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
                        buf.flush(&live);
                        continue;
                    }
                }
            };
            let Some(ev) = ev else { break };
            match ev {
                AgentEvent::ContentDelta(t) => {
                    buf.content.push_str(&t);
                    if buf.due() {
                        buf.flush(&live);
                    }
                    continue;
                }
                AgentEvent::ReasoningDelta(t) => {
                    buf.reasoning.push_str(&t);
                    if buf.due() {
                        buf.flush(&live);
                    }
                    continue;
                }
                _ => buf.flush(&live),
            }
            match ev {
                AgentEvent::ContentDelta(_) | AgentEvent::ReasoningDelta(_) => {}
                AgentEvent::ToolCallStreaming(name) => {
                    if live.peek_tool().as_deref() != Some(name.as_str()) {
                        live.run(|r| r.new_phase());
                        live.stream(|s| s.tool = Some(name));
                    }
                }
                AgentEvent::AssistantMessage(m) => {
                    live.session(|s| s.messages.push(m));
                    live.run(|r| r.new_phase());
                    live.stream(|s| *s = Default::default());
                }
                AgentEvent::ToolStart { id } => live.run(|w| {
                    w.tool_started.insert(id.clone(), std::time::Instant::now());
                    w.running_tools.insert(id);
                }),
                AgentEvent::PermissionRequest {
                    id,
                    name,
                    args,
                    reply,
                } => live.run(|w| {
                    w.pending = Some(PendingPermission {
                        id,
                        name,
                        args,
                        reply,
                    })
                }),
                AgentEvent::Question {
                    id,
                    questions,
                    reply,
                } => live.run(|w| {
                    w.new_phase();
                    w.question = Some(PendingQuestion {
                        id,
                        questions,
                        reply,
                    })
                }),
                AgentEvent::PlanApproval { id, reply, .. } => live.run(|w| {
                    w.new_phase();
                    w.plan = Some(PendingPlan { id, reply })
                }),
                AgentEvent::ToolProgress { id, text } => live.run(|w| {
                    w.tool_progress.insert(id, text);
                }),
                AgentEvent::Server(change) => server_changed(live.app, &model_name, change),
                AgentEvent::ToolResult {
                    id,
                    output,
                    message,
                } => {
                    live.run(|w| {
                        w.running_tools.remove(&id);
                        w.tool_progress.remove(&id);
                        // A subagent's result has all it did.
                        w.subagents.remove(&id);
                        if w.running_tools.is_empty() {
                            w.new_phase();
                        }
                        if w.pending.as_ref().is_some_and(|p| p.id == id) {
                            w.pending = None;
                        }
                        if w.question.as_ref().is_some_and(|q| q.id == id) {
                            w.question = None;
                        }
                        if w.plan.as_ref().is_some_and(|p| p.id == id) {
                            w.plan = None;
                        }
                    });
                    live.session(|s| {
                        s.messages.push(message);
                        s.tool_results.insert(id, output);
                        // Keep the turn so far on disk: a crash or closing the window
                        // mid-run shouldn't lose it (its file edits are already made).
                        let _ = s.save();
                    });
                }
                AgentEvent::Subagent { call, update } => {
                    // Its requests are paid like the main agent's.
                    if let SubUpdate::Usage(u) = &update
                        && let Some(c) = u.cost
                    {
                        live.session(|s| s.cost += c);
                    }
                    live.run(|w| {
                    let s = w.subagents.entry(call).or_default();
                    match update {
                        SubUpdate::Message(m) => s.messages.push(m),
                        SubUpdate::ToolStart(id) => {
                            s.running.insert(id);
                        }
                        SubUpdate::ToolResult { id, output, message } => {
                            s.running.remove(&id);
                            s.messages.push(message);
                            s.results.insert(id.clone(), *output);
                            if w.pending.as_ref().is_some_and(|p| p.id == id) {
                                w.pending = None;
                            }
                        }
                        SubUpdate::Usage(u) => s.tokens = u.prompt_tokens + u.completion_tokens,
                        SubUpdate::Status(st) => s.status = st,
                    }
                    })
                }
                AgentEvent::Todos(t) => live.session(|s| s.todos = t),
                AgentEvent::TaskNotice(m) | AgentEvent::Note(m) => {
                    live.session(|s| s.messages.push(m))
                }
                AgentEvent::Usage(u) => live.session(|s| {
                    s.cost += u.cost.unwrap_or(0.0);
                    s.last_usage = Some(u.keep_speed(s.last_usage));
                }),
                AgentEvent::Compacting => live.run(|w| {
                    w.new_phase();
                    w.status = Some("Compacting conversation".into());
                }),
                AgentEvent::Compacted(c) => {
                    live.run(|w| w.status = None);
                    live.session(|s| {
                        s.last_usage = Some(
                            crate::llama::client::Usage::new(c.tokens_after, 0).keep_speed(s.last_usage),
                        );
                        s.cost += c.cost;
                        s.compactions.push(c);
                    });
                }
                AgentEvent::Cleared(at) => {
                    live.run(|w| w.status = None);
                    live.session(|s| s.clear_before = at);
                }
                AgentEvent::Context(info) => {
                    // A compaction that turned out not to be worth it ends here.
                    if live.peek_run(|r| r.status.as_deref() == Some("Compacting conversation")) {
                        live.run(|w| w.status = None);
                    }
                    live.session(|s| s.context = Some(info));
                }
                AgentEvent::Error(e) => live.run(|w| {
                    w.status = None;
                    w.error = Some(e);
                }),
                AgentEvent::Finished(r) => {
                    finished = true;
                    let cancelled = r.cancelled;
                    live.session(|s| {
                        s.messages = r.messages;
                        s.tool_results = r.tool_results;
                        s.always_allow = r
                            .always_allow
                            .into_iter()
                            .filter(|k| {
                                !permissions::kept_per_project(k) || session_rules.contains(k)
                            })
                            .collect();
                        s.compactions = r.compactions;
                        s.clear_before = r.clear_before;
                        s.token_ratio = r.token_ratio;
                        let _ = s.save();
                    });
                    live.stream(|s| *s = Default::default());
                    live.run(|w| {
                        w.running = false;
                        w.pending = None;
                        w.question = None;
                        w.plan = None;
                        w.running_tools.clear();
                        w.subagents.clear();
                        w.cancel = None;
                        w.started = None;
                        w.phase = None;
                    });
                    app.refresh_sessions();
                    generate_title(app, session_id.clone(), endpoint.clone());
                    // Send the next queued message, unless the user pressed Stop.
                    run_ended(&live, core.clone(), !cancelled);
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
            live.session(|s| {
                let _ = s.save();
            });
            live.stream(|s| *s = Default::default());
            live.run(|r| {
                *r = RunState {
                    error: Some(format!("The agent stopped unexpectedly: {why}")),
                    ..Default::default()
                }
            });
            app.refresh_sessions();
            run_ended(&live, core, false);
        }
    });
}

/// Sessions with a title request in flight.
static TITLES_IN_FLIGHT: std::sync::Mutex<Vec<String>> = std::sync::Mutex::new(Vec::new());

/// Ask the model to name the session, in the background (Settings → General →
/// Generate session titles). Leaves the first-message title on failure, and never
/// replaces a title the user set.
fn generate_title(app: AppState, session_id: String, endpoint: crate::llama::client::Endpoint) {
    if !app.config.peek().auto_titles {
        return;
    }
    let Some(snapshot) = session_copy(app, &session_id) else {
        return;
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
            agent::title::generate(&endpoint, &messages, &CancellationToken::new()).await
        })
        .await;
        TITLES_IN_FLIGHT.lock().unwrap().retain(|i| i != &session_id);
        let (title, cost) = match res {
            Ok(Ok(t)) => t,
            Ok(Err(e)) => {
                eprintln!("session title: {e}");
                (None, 0.0)
            }
            Err(e) => {
                eprintln!("session title: {e}");
                (None, 0.0)
            }
        };
        let mut app = app;
        update_session(app, &session_id, |s| {
            s.cost += cost;
            if s.title_kind != TitleKind::FirstMessage || s.is_empty() {
                return cost > 0.0;
            }
            s.title_attempts = s.title_attempts.saturating_add(1);
            if let Some(t) = &title {
                s.title = t.clone();
                s.title_kind = TitleKind::Generated;
            }
            true
        });
        app.refresh_sessions();
    });
}

/// A copy of session `id`: the open one, the parked one, or from disk.
fn session_copy(app: AppState, id: &str) -> Option<Session> {
    if app.session.peek().id == id {
        return Some(app.session.peek().clone());
    }
    if let Some(p) = app.parked.peek().as_ref().filter(|p| p.session.id == id) {
        return Some(p.session.clone());
    }
    Session::load(id).ok()
}

/// Change session `id` wherever it is (open, parked or only on disk) and save
/// its metadata when `f` says it changed something. A parked session is saved
/// again as its run goes on, so changing only its file would be undone.
fn update_session(app: AppState, id: &str, f: impl FnOnce(&mut Session) -> bool) {
    let (mut session, mut parked) = (app.session, app.parked);
    if session.peek().id == id {
        let mut s = session.write();
        if f(&mut s) {
            let _ = s.save_meta();
        }
    } else if parked.peek().as_ref().is_some_and(|p| p.session.id == id) {
        let mut w = parked.write();
        if let Some(p) = w.as_mut()
            && f(&mut p.session)
        {
            let _ = p.session.save_meta();
        }
    } else if let Ok(mut s) = Session::load(id)
        && f(&mut s)
    {
        let _ = s.save_meta();
    }
}

/// Show session `id` in place of the open one: the parked session if that's
/// the one, else what `load` gives. A running session isn't stopped by this: it
/// is parked, and its run goes on out of sight until it's shown again.
fn show_session(
    app: AppState,
    id: &str,
    load: impl FnOnce() -> anyhow::Result<Session>,
) -> anyhow::Result<()> {
    let mut app = app;
    if app.session.peek().id == id {
        return Ok(());
    }
    let next = if app.parked.peek().as_ref().is_some_and(|p| p.session.id == id) {
        app.parked.write().take().expect("checked above")
    } else {
        Parked::new(load()?)
    };
    let cur = app.session.peek().id.clone();
    let old = Parked {
        session: std::mem::replace(&mut *app.session.write(), next.session),
        run: std::mem::replace(&mut *app.run.write(), next.run),
        stream: std::mem::replace(&mut *app.stream.write(), next.stream),
        queue: std::mem::replace(&mut *app.queue.write(), next.queue),
    };
    if app.live.peek().as_deref() == Some(cur.as_str()) {
        app.parked.set(Some(old));
    }
    Ok(())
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

/// The files the agent's Write and Edit calls changed from message `idx` on
/// that differ now from how they were before: what rewinding there can restore.
pub fn files_to_restore(app: AppState, idx: usize) -> Vec<file_history::Backup> {
    let s = app.session.peek();
    let Some(after) = s.messages.get(idx..) else {
        return Vec::new();
    };
    let backups = file_history::first_backups(after, &s.tool_results);
    if backups.is_empty() {
        return backups;
    }
    file_history::changed(&file_history::dir(&s.id), backups)
}

/// Take message `idx` and everything after it out of the conversation, and
/// with `restore` put the files the agent changed since back as they were.
pub fn rewind(app: AppState, idx: usize, restore: bool) {
    if app.busy() {
        return;
    }
    let mut session = app.session;
    let mut failed = Vec::new();
    {
        let mut s = session.write();
        if idx >= s.messages.len() {
            return;
        }
        let history = file_history::dir(&s.id);
        if restore {
            let backups = file_history::first_backups(&s.messages[idx..], &s.tool_results);
            failed = file_history::restore(&history, &file_history::changed(&history, backups));
        }
        file_history::forget(&history, &s.messages[idx..], &s.tool_results);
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
        s.error = None;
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
    run.write().error = (!failed.is_empty()).then(|| {
        format!("Couldn't restore {}", failed.join("; "))
    });
    let mut app = app;
    app.refresh_sessions();
}

/// Replace message `idx` with `text` and continue the conversation from there,
/// with `restore` after putting the files the agent changed since back.
pub fn edit_and_resend(app: AppState, core: Arc<Core>, idx: usize, text: String, restore: bool) {
    let images = app
        .session
        .read()
        .messages
        .get(idx)
        .map(|m| m.images.clone())
        .unwrap_or_default();
    if app.busy() || (text.trim().is_empty() && images.is_empty()) {
        return;
    }
    rewind(app, idx, restore);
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
    let Some(p) = pending else { return };
    if reply == PermissionReply::AlwaysAllow {
        // Commands and sites are allowed for the project from now on (the
        // run adds them to its own rules).
        let rules: Vec<String> = permissions::rule_keys(&p.name, &p.args)
            .into_iter()
            .filter(|r| permissions::kept_per_project(r))
            .collect();
        let project = app.session.peek().project.clone();
        let mut config = app.config;
        let added = config.write().allow(&project, rules);
        if added {
            app.save_config();
        }
    }
    if let Some(tx) = p.reply.lock().unwrap().take() {
        let _ = tx.send(reply);
    }
}

pub fn reply_question(app: AppState, reply: crate::tools::ask::QuestionReply) {
    let mut run = app.run;
    let pending = run.write().question.take();
    if let Some(q) = pending
        && let Some(tx) = q.reply.lock().unwrap().take()
    {
        let _ = tx.send(reply);
    }
}

/// Approve the shown session's plan (switching to the chosen mode) or ask for
/// changes.
pub fn reply_plan(app: AppState, core: &Core, reply: crate::tools::plan::PlanReply) {
    let mut run = app.run;
    let pending = run.write().plan.take();
    let Some(p) = pending else { return };
    if let crate::tools::plan::PlanReply::Approve(m) = reply {
        set_mode(app, core, m);
    }
    if let Some(tx) = p.reply.lock().unwrap().take() {
        let _ = tx.send(reply);
    }
}

/// Switch the permission mode (running agents see it at their next tool call),
/// remembering the mode before plan mode so approving a plan can offer it.
pub fn set_mode(app: AppState, core: &Core, m: PermissionMode) {
    let mut config = app.config;
    let before = *core.mode.lock().unwrap();
    *core.mode.lock().unwrap() = m;
    {
        let mut cfg = config.write();
        if m == PermissionMode::Plan && before != PermissionMode::Plan {
            cfg.mode_before_plan = Some(before);
        }
        cfg.permission_mode = m;
    }
    app.save_config();
}

/// Open a new, empty session (also while another session runs: it goes on
/// out of sight).
pub fn new_session(app: AppState, project: Option<PathBuf>) {
    let mut app = app;
    let project = project.unwrap_or_else(|| app.default_project());
    if !crate::scratch::is_no_folder(&project) {
        app.config.write().add_recent_project(project.clone());
        app.save_config();
    }
    let s = empty_session(project);
    let id = s.id.clone();
    let _ = show_session(app, &id, move || Ok(s));
    app.view.set(View::Chat);
}

/// Show a session. Opening one while another runs is fine: the run goes on out
/// of sight, and the session shown can't start a run until it ends.
pub fn open_session(app: AppState, id: &str) {
    let mut app = app;
    match show_session(app, id, || Session::load(id)) {
        Ok(()) => {
            push_nav(app, id);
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
    if app.live.peek().as_deref() == Some(id) {
        return;
    }
    let _ = Session::delete(id);
    crate::scratch::remove(id);
    file_history::remove(id);
    if app.parked.peek().as_ref().is_some_and(|p| p.session.id == id) {
        app.parked.set(None);
    }
    // Rules allowed for a session without a folder were kept for its scratchpad.
    let key = crate::scratch::dir(id).to_string_lossy().to_string();
    if app.config.peek().allowed.contains_key(&key) {
        app.config.write().allowed.remove(&key);
        app.save_config();
    }
    if app.session.peek().id == id {
        let project = app.session.peek().project.clone();
        app.session.set(empty_session(project));
        app.run.set(RunState::default());
        app.queue.set(Vec::new());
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
        set_project(app, folder.path().to_path_buf());
    });
}

/// Work in `path`: the empty session shown takes it as its folder, else a new
/// session starts there. A scratchpad's path stands for "No folder".
pub fn set_project(mut app: AppState, path: PathBuf) {
    if !app.session.read().is_empty() || *app.running.peek() {
        new_session(app, Some(path));
    } else if crate::scratch::is_no_folder(&path) {
        let id = app.session.peek().id.clone();
        app.session.write().project = crate::scratch::ensure(&id);
    } else {
        app.session.write().project = path.clone();
        app.config.write().add_recent_project(path);
        app.save_config();
    }
}

/// Work without a project folder (the folder menu's "No folder").
pub fn set_no_folder(app: AppState) {
    set_project(app, crate::scratch::root());
}

/// A new, empty session in `project`. One without a folder works in its own
/// scratchpad, made at once so the Terminal and Files panes can open it.
fn empty_session(project: PathBuf) -> Session {
    if !crate::scratch::is_no_folder(&project) {
        return Session::new(project);
    }
    let mut s = Session::new(PathBuf::new());
    s.project = crate::scratch::ensure(&s.id);
    s
}

/// How a session's folder is named: its last part, or "No folder".
pub fn folder_name(path: &std::path::Path) -> String {
    if crate::scratch::is_no_folder(path) {
        return "No folder".into();
    }
    path.file_name()
        .map(|n| n.to_string_lossy().to_string())
        .unwrap_or_else(|| path.display().to_string())
}

/// How llama.cpp is got: Settings → llama.cpp, else official builds unless the
/// installed one was built here.
pub fn llama_from(app: &AppState) -> LlamaFrom {
    let setting = app.config.read().llama_cpp_from;
    build::method_with(setting, app.build.read().info.as_ref())
}

/// Settings → llama.cpp → Get llama.cpp. What the last check found was for the
/// other way, so it checks again (when automatic checks are on).
pub fn set_llama_from(app: AppState, from: LlamaFrom) {
    let mut config = app.config;
    config.write().llama_cpp_from = Some(from);
    app.save_config();
    let mut b = app.build;
    {
        let mut w = b.write();
        w.remote = None;
        w.remote_tag = None;
        w.remote_what = None;
        w.dismissed = false;
        if !w.building {
            w.error = None;
        }
    }
    if app.config.read().check_updates_on_launch {
        check_updates(app);
    }
}

pub fn check_updates(app: AppState) {
    let mut build = app.build;
    if build.read().checking {
        return;
    }
    let from = llama_from(&app);
    {
        let mut w = build.write();
        w.checking = true;
        w.installed = build::installed_sha();
        w.info = build::installed_info();
    }
    spawn_forever(async move {
        let res = match from {
            LlamaFrom::Source => tokio::spawn(build::remote_head()).await.map(|r| r.map(|sha| (sha, None))),
            LlamaFrom::Release => tokio::spawn(crate::llama::release::latest()).await.map(|r| r.map(|(rel, c)| (rel.commit(), Some((rel, c))))),
        };
        build.write().checking = false;
        // The way changed meanwhile: what was found is for the other one.
        if llama_from(&app) != from {
            check_updates(app);
            return;
        }
        let mut w = build.write();
        match res {
            Ok(Ok((sha, release))) => {
                w.remote = Some(sha);
                (w.remote_tag, w.remote_what) = match release {
                    Some((rel, c)) => {
                        // An update keeps the installed CUDA runtime when it can.
                        let keeps_runtime = w.info.as_ref().is_some_and(|i| i.release && i.backend == c.flavor.label());
                        let bytes = if keeps_runtime { c.main.size } else { c.size() };
                        (Some(rel.tag_name), Some(format!("{}, {} MB", c.flavor.label(), bytes.div_ceil(1_000_000))))
                    }
                    None => (None, None),
                };
                w.error = None;
            }
            Ok(Err(e)) => w.error = Some(format!("Update check failed: {e}")),
            Err(e) => w.error = Some(format!("Update check failed: {e}")),
        }
    });
}

/// Get the latest llama.cpp the chosen way: download the official build, or build
/// it from source.
pub fn start_build(app: AppState) {
    let mut build = app.build;
    if build.read().building {
        return;
    }
    let from = llama_from(&app);
    {
        let mut w = build.write();
        w.building = true;
        w.job = Some(from);
        w.error = None;
        w.offer_official = false;
        w.log.clear();
        w.dismissed = false;
    }
    spawn_forever(async move {
        let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel();
        let task = tokio::spawn(build::get_latest(from, tx, CancellationToken::new()));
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
        let what = match from {
            LlamaFrom::Release => "Download",
            LlamaFrom::Source => "Build",
        };
        match result {
            Ok(Ok(sha)) => {
                w.installed = Some(sha.clone());
                w.info = build::installed_info();
                w.remote = Some(sha);
                if from == LlamaFrom::Release {
                    w.remote_tag = w.info.as_ref().and_then(|i| i.tag.clone());
                    w.remote_what = None;
                }
                // llama-server restarts with the new binary on the next message
                // (the spec's binary path includes the commit).
            }
            Ok(Err(e)) => {
                w.error = Some(format!("{what} failed: {e}"));
                w.offer_official = from == LlamaFrom::Source && !crate::doctor::missing_for_source_build().is_empty();
                // Nothing ran when tools were missing: no log to show.
                w.show_log = !w.offer_official;
            }
            Err(e) => w.error = Some(format!("{what} task failed: {e}")),
        }
    });
}

/// The error's "Use official build": switch to official builds and get one.
pub fn use_official_build(app: AppState) {
    set_llama_from(app, LlamaFrom::Release);
    start_build(app);
}

/// Unload the model: stop llama-server (or Strata), which frees its GPU memory and
/// its RAM. The next message loads it again. Not while a run uses it.
pub fn unload_model(app: AppState, core: Arc<Core>) {
    if app.busy() {
        return;
    }
    let mut server = app.server;
    spawn_forever(async move {
        let _ = tokio::spawn(async move {
            core.server.stop().await;
            core.strata.stop().await;
        })
        .await;
        server.set(ServerStatus::Stopped);
    });
}

/// Where the run's requests go with Strata as the source: the app's Strata server
/// for the chosen model (started or reused; llama-server stopped first to free the
/// GPU), with Strata's status lines streamed into the UI.
async fn start_strata(
    live: &Live,
    core: Arc<Core>,
    cfg: &crate::config::Config,
    cancel: &CancellationToken,
) -> Result<Target, String> {
    let mut server = live.app.server;
    let Some(spec) = crate::strata::server::StrataSpec::from_config(cfg) else {
        return Err("No Strata model chosen. Pick one on the Models page (Strata tab).".into());
    };
    if live.app.strata_models.peek().tune.as_ref().is_some_and(|t| t.running()) {
        return Err("Strata is tuning the model. Wait for it to finish, or stop it in Settings → Model.".into());
    }
    if live.app.strata_models.peek().download.as_ref().is_some_and(|d| d.again && d.running()) {
        return Err("Strata is setting the model up again. Wait for it to finish (Settings → Model).".into());
    }
    let (stx, mut srx) = tokio::sync::mpsc::unbounded_channel::<String>();
    let cancel = cancel.clone();
    let spec2 = spec.clone();
    let ensure = tokio::spawn(async move {
        if core.server.busy() {
            let _ = stx.send("Stopping llama-server".into());
            core.server.stop().await;
        }
        let tx = stx.clone();
        core.strata
            .ensure(&spec2, &cancel, move |s| {
                let _ = tx.send(s);
            })
            .await
    });
    while let Some(s) = srx.recv().await {
        server.set(ServerStatus::Starting(s.clone()));
        live.run(|run| {
            if run.cancel.as_ref().is_none_or(|c| !c.is_cancelled()) {
                run.status = Some(s);
            }
        });
    }
    match ensure.await {
        Ok(Ok(info)) => Ok(crate::strata::server::target(&info, &spec.id)),
        Ok(Err(e)) if crate::llama::server::is_cancelled(&e) => {
            server.set(ServerStatus::Stopped);
            Err("Strata was stopped before the model finished loading.".into())
        }
        Ok(Err(e)) => {
            let msg = format!("{e:#}");
            server.set(ServerStatus::Error(msg.clone()));
            Err(msg)
        }
        Err(e) => {
            server.set(ServerStatus::Error(e.to_string()));
            Err(e.to_string())
        }
    }
}

/// Run on the installed Strata model `id` from now on (the Models page, the model
/// menu, Settings): it becomes the model and Strata the source.
pub fn use_strata_model(app: AppState, core: Arc<Core>, id: &str) {
    let mut config = app.config;
    let changed = config.peek().strata.model.as_deref() != Some(id);
    config.write().strata.model = Some(id.to_string());
    app.save_config();
    if config.peek().model_source == crate::config::ModelSource::Strata {
        // Another model: the server lets go of the old one before a run starts it.
        if changed && !app.busy() {
            unload_model(app, core);
        }
    } else {
        set_model_source(app, core, crate::config::ModelSource::Strata);
    }
}

/// Auto-tune llama-server for the selected model (Settings → Model): takes the GPU,
/// probes several settings (`llama::tune`) and saves the best in the model's
/// settings. Not while a run is active; runs started meanwhile are refused.
pub fn tune_start(app: AppState, core: Arc<Core>) {
    let mut tune = app.tune;
    if app.busy() || tune.peek().running() {
        return;
    }
    let cfg = app.config.peek().clone();
    let fail = |msg: String| {
        let mut tune = tune;
        tune.set(super::state::TuneState { error: Some(msg), ..Default::default() });
    };
    if app.strata_models.peek().tune.as_ref().is_some_and(|t| t.running()) {
        return fail("Strata is tuning a model and needs the graphics card. Wait for it to finish.".into());
    }
    if crate::llama::server::external_url().is_some() {
        return fail("The app uses another llama-server (LLAMA_CODE_SERVER_URL). Auto-tune needs to start its own.".into());
    }
    let Some(binary) = build::server_binary() else {
        return fail("llama.cpp isn't built yet.".into());
    };
    let Some(spec) = ServerSpec::from_config(binary, &cfg) else {
        return fail("No model selected.".into());
    };
    let key = crate::config::model_key(&spec.model);
    let cancel = CancellationToken::new();
    *core.tune_cancel.lock().unwrap() = Some(cancel.clone());
    tune.set(super::state::TuneState { model: Some(key.clone()), ..Default::default() });
    let mut server = app.server;
    server.set(ServerStatus::Starting("Auto-tuning".into()));
    let mut config = app.config;
    spawn_forever(async move {
        let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel::<String>();
        let c2 = core.clone();
        let cancel2 = cancel.clone();
        let task = tokio::spawn(async move {
            // A Strata model of before lets go of the GPU too.
            c2.strata.stop().await;
            let logs: crate::llama::server::Logs = Default::default();
            let _gpu = c2.server.lock_gpu(logs.clone()).await;
            let say = move |s: String| {
                let _ = tx.send(s);
            };
            crate::llama::tune::tune(&spec, logs, &cancel2, &say).await
        });
        while let Some(line) = rx.recv().await {
            if !line.starts_with("  ") {
                server.set(ServerStatus::Starting(format!("Auto-tuning: {line}")));
            }
            tune.write().log.push(line);
        }
        let res = task.await;
        *core.tune_cancel.lock().unwrap() = None;
        let mut w = tune.write();
        w.model = None;
        match res {
            Ok(Ok(t)) => {
                w.log.push(crate::llama::tune::summary(&t));
                config.write().set_tuning(&key, Some(t));
                app.save_config();
                // The field is uncontrolled: show the automatic size if it's open.
                super::widgets::set_input_value("ctx-size", "0");
            }
            Ok(Err(_)) if cancel.is_cancelled() => w.log.push("Stopped.".into()),
            Ok(Err(e)) => w.error = Some(format!("Auto-tune failed: {e:#}")),
            Err(e) => w.error = Some(format!("Auto-tune failed: {e}")),
        }
        server.set(ServerStatus::Stopped);
    });
}

/// Stop the auto-tuning in progress (its llama-server goes with it).
pub fn tune_stop(core: &Core) {
    if let Some(c) = core.tune_cancel.lock().unwrap().as_ref() {
        c.cancel();
    }
}

/// Forget the selected model's tuning: every weight back on the GPU.
pub fn tune_clear(app: AppState) {
    let mut config = app.config;
    let key = config.peek().model_path.as_deref().map(crate::config::model_key);
    if let Some(key) = key {
        config.write().set_tuning(&key, None);
        app.save_config();
    }
    let mut tune = app.tune;
    tune.set(Default::default());
}

/// Look up ComfyUI's latest commit (Settings → Images).
pub fn comfy_check(app: AppState) {
    let mut comfy = app.comfy;
    if comfy.read().checking {
        return;
    }
    comfy.write().checking = true;
    spawn_forever(async move {
        let res = tokio::spawn(crate::comfy::install::remote_head()).await;
        let mut w = comfy.write();
        w.checking = false;
        match res {
            Ok(Ok(sha)) => w.remote = Some(sha),
            Ok(Err(e)) => w.error = Some(format!("Update check failed: {e}")),
            Err(e) => w.error = Some(format!("Update check failed: {e}")),
        }
    });
}

/// Install ComfyUI (or update it, with `update`) and download the model files
/// that are missing, showing the log and progress in Settings → Images.
pub fn comfy_setup(app: AppState, update: bool) {
    let mut comfy = app.comfy;
    if comfy.read().working.is_some() {
        return;
    }
    {
        let mut w = comfy.write();
        w.working = Some(if update && w.installed.is_some() { "Updating ComfyUI" } else { "Setting up" }.into());
        w.error = None;
        w.log.clear();
        w.download = None;
    }
    spawn_forever(async move {
        let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel::<String>();
        let (ptx, mut prx) = tokio::sync::mpsc::unbounded_channel::<crate::comfy::models::Progress>();
        let task = tokio::spawn(async move {
            crate::comfy::setup(update, &tx, move |p| { let _ = ptx.send(p); }, &CancellationToken::new()).await
        });
        let label = || {
            crate::comfy::setup_status().map(|s| {
                let mut c = s.chars();
                c.next().map(|f| f.to_uppercase().chain(c).collect::<String>()).unwrap_or_default()
            })
        };
        loop {
            tokio::select! {
                line = rx.recv() => {
                    let Some(line) = line else { break };
                    let mut w = comfy.write();
                    w.log.push(line);
                    let n = w.log.len();
                    if n > 2000 {
                        w.log.drain(..n - 2000);
                    }
                    if let Some(l) = label() {
                        w.working = Some(l);
                    }
                }
                Some(p) = prx.recv() => {
                    let mut w = comfy.write();
                    w.download = Some((p.downloaded, p.total));
                    if let Some(l) = label() {
                        w.working = Some(l);
                    }
                }
            }
        }
        let result = task.await;
        let mut w = comfy.write();
        w.working = None;
        w.download = None;
        w.installed = crate::comfy::installed_sha();
        match result {
            Ok(Ok(())) => {
                if update {
                    w.remote = w.installed.clone();
                }
            }
            Ok(Err(e)) => {
                w.error = Some(format!("Image generation setup failed: {e:#}"));
                w.show_log = true;
            }
            Err(e) => w.error = Some(format!("Image generation setup failed: {e}")),
        }
    });
}

/// While image generation is on: finish a setup left undone (install or model
/// downloads) at launch, and with "Update ComfyUI automatically" install a newer
/// ComfyUI, checked at launch and once a day.
pub fn comfy_auto_update(app: AppState) {
    spawn_forever(async move {
        loop {
            let cfg = app.config.peek().images.clone();
            if cfg.enabled && crate::comfy::external_url().is_none() {
                let ready = crate::comfy::installed_sha().is_some() && crate::comfy::models::missing().is_empty();
                if !ready {
                    comfy_setup(app, false);
                } else if cfg.auto_update {
                    let mut comfy = app.comfy;
                    let remote = tokio::spawn(crate::comfy::install::remote_head()).await;
                    if let Ok(Ok(sha)) = remote {
                        let newer = crate::comfy::installed_sha().is_some_and(|i| i != sha);
                        comfy.write().remote = Some(sha);
                        if newer {
                            comfy_setup(app, true);
                        }
                    }
                }
            }
            tokio::time::sleep(std::time::Duration::from_secs(24 * 3600)).await;
        }
    });
}

/// Ask Strata's signed feed what an update would change (Settings → Strata).
pub fn strata_check(app: AppState) {
    let mut st = app.strata;
    if st.read().checking {
        return;
    }
    {
        let mut w = st.write();
        w.checking = true;
        w.error = None;
    }
    spawn_forever(async move {
        let res = tokio::spawn(crate::strata::install::check()).await;
        let mut w = st.write();
        w.checking = false;
        match res {
            Ok(Ok(c)) => w.check = Some(c),
            Ok(Err(e)) => w.error = Some(format!("Update check failed: {e:#}")),
            Err(e) => w.error = Some(format!("Update check failed: {e}")),
        }
    });
}

/// Stops the Strata install or update in progress.
static STRATA_CANCEL: std::sync::Mutex<Option<CancellationToken>> = std::sync::Mutex::new(None);

/// Why Strata's programs can't be updated or removed now, if they can't: a run (it
/// may be using Strata's server), a model download or set-up (Strata's setup runs
/// from them) or a tune. `run_active` is whether a run is active anywhere.
pub fn strata_in_use(run_active: bool, m: &super::state::StrataModels) -> Option<&'static str> {
    if run_active {
        Some("Available when no run is active")
    } else if m.download.as_ref().is_some_and(|d| d.running()) {
        Some("Available when no Strata model is downloading or being set up")
    } else if m.tune.as_ref().is_some_and(|t| t.running()) {
        Some("Available when Strata isn't tuning a model")
    } else {
        None
    }
}

/// Stop the app's Strata server (it lets go of the GPU and of Strata's files), and
/// show the source as idle when it is Strata.
async fn stop_strata_server(app: AppState, core: &Arc<Core>) {
    if !core.strata.busy() {
        return;
    }
    let c = core.clone();
    let _ = tokio::spawn(async move { c.strata.stop().await }).await;
    if app.config.peek().model_source == crate::config::ModelSource::Strata {
        let mut server = app.server;
        server.set(ServerStatus::Stopped);
    }
}

/// Install Strata (or with `update`, update it), showing the steps, the download
/// and the log in Settings → Strata. An update first stops a loaded Strata model, so
/// the next message starts it on the new engine; it waits while Strata is in use
/// ([`strata_in_use`]).
pub fn strata_setup(app: AppState, core: Arc<Core>, update: bool) {
    use crate::strata::control::Event;
    let mut st = app.strata;
    if st.read().working.is_some() {
        return;
    }
    if update && strata_in_use(app.busy(), &app.strata_models.peek()).is_some() {
        return;
    }
    let cancel = CancellationToken::new();
    *STRATA_CANCEL.lock().unwrap() = Some(cancel.clone());
    {
        let mut w = st.write();
        w.working = Some(if update { "Updating Strata" } else { "Installing Strata" }.into());
        w.error = None;
        w.note = None;
        w.log.clear();
        w.progress = None;
    }
    spawn_forever(async move {
        if update {
            stop_strata_server(app, &core).await;
        }
        let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel::<Event>();
        let stop = cancel.clone();
        let task = tokio::spawn(async move {
            let on = move |e| {
                let _ = tx.send(e);
            };
            if update {
                crate::strata::install::update(on, &stop).await
            } else {
                crate::strata::install::install(on, &stop).await
            }
        });
        while let Some(e) = rx.recv().await {
            let mut w = st.write();
            match e {
                Event::Phase(m) => {
                    w.log.push(m.clone());
                    w.working = Some(m);
                    w.progress = None;
                }
                Event::Progress { label, done, total } => w.progress = Some((label, done, total)),
                Event::Log(line) => w.log.push(line),
            }
            let n = w.log.len();
            if n > 2000 {
                w.log.drain(..n - 2000);
            }
        }
        let result = task.await;
        *STRATA_CANCEL.lock().unwrap() = None;
        let status = tokio::spawn(crate::strata::status()).await.unwrap_or_default();
        let mut w = st.write();
        w.working = None;
        w.progress = None;
        w.status = Some(status);
        let what = if update { "Strata's update" } else { "Strata's install" };
        let installed = w.status.as_ref().is_some_and(|s| s.installed());
        match result {
            Ok(Ok(())) => w.check = None,
            Ok(Err(_)) if cancel.is_cancelled() => w.note = Some(format!("{what} was stopped.")),
            Ok(Err(e)) => {
                w.error = Some(format!("{what} failed: {e:#}"));
                w.show_log = true;
            }
            Err(e) => w.error = Some(format!("{what} failed: {e}")),
        }
        drop(w);
        // The installed models again (the model menu lists them; a reinstall finds
        // those of before), and the tuner's plans of the new Control.
        if installed {
            let mut m = app.strata_models;
            m.write().tune_plans.clear();
            strata_load_models(app);
        }
    });
}

/// Stop the Strata install or update in progress.
pub fn strata_cancel() {
    if let Some(c) = STRATA_CANCEL.lock().unwrap().as_ref() {
        c.cancel();
    }
}

/// Remove Strata's programs (models and their settings stay). A loaded Strata
/// model is stopped first; not while Strata is in use ([`strata_in_use`]).
pub fn strata_uninstall(app: AppState, core: Arc<Core>) {
    let mut st = app.strata;
    if st.read().working.is_some() || strata_in_use(app.busy(), &app.strata_models.peek()).is_some() {
        return;
    }
    {
        let mut w = st.write();
        w.working = Some("Removing Strata".into());
        w.error = None;
        w.note = None;
    }
    spawn_forever(async move {
        stop_strata_server(app, &core).await;
        let res = crate::strata::install::uninstall().await;
        let status = tokio::spawn(crate::strata::status()).await.unwrap_or_default();
        let gone = !status.installed();
        {
            let mut w = st.write();
            w.working = None;
            w.check = None;
            w.status = Some(status);
            if let Err(e) = res {
                w.error = Some(format!("Couldn't remove Strata: {e:#}"));
            }
        }
        // Its models can't run without it: the model menu no longer offers them
        // (a reinstall lists them again).
        if gone {
            let mut m = app.strata_models;
            let mut w = m.write();
            w.installed.clear();
            w.tune_plans.clear();
            w.dir = None;
        }
    });
}

/// Ask the OS for the folder Strata's models go to.
pub fn strata_pick_folder(app: AppState) {
    spawn_forever(async move {
        let mut start = app.config.peek().strata.data_dir();
        while !start.is_dir() {
            match start.parent() {
                Some(p) => start = p.to_path_buf(),
                None => break,
            }
        }
        let picked = rfd::AsyncFileDialog::new()
            .set_title("Choose the folder for Strata's models")
            .set_directory(&start)
            .pick_folder()
            .await;
        if let Some(folder) = picked {
            strata_set_folder(app, folder.path().to_path_buf());
        }
    });
}

/// Put Strata's models in `path` from now on.
pub fn strata_set_folder(app: AppState, path: PathBuf) {
    let mut config = app.config;
    let default = crate::strata::default_data_dir();
    config.write().strata.data_dir = (path != default).then_some(path);
    app.save_config();
}

/// Read Strata's catalog and installed models (the Models page's Strata tab).
pub fn strata_load_models(app: AppState) {
    let mut m = app.strata_models;
    if m.peek().loading {
        return;
    }
    let dir = app.config.peek().strata.data_dir();
    m.write().loading = true;
    spawn_forever(async move {
        let d = dir.clone();
        let res = tokio::spawn(async move { crate::strata::catalog::read_all(&d).await }).await;
        let mut w = m.write();
        w.loading = false;
        w.dir = Some(dir);
        match res {
            Ok(Ok((catalog, installed))) => {
                w.catalog = Some(catalog);
                w.installed = installed;
                w.error = None;
            }
            Ok(Err(e)) => w.error = Some(format!("{e:#}")),
            Err(e) => w.error = Some(e.to_string()),
        }
    });
}

/// Stops the Strata model download in progress.
static STRATA_MODEL_CANCEL: std::sync::Mutex<Option<CancellationToken>> = std::sync::Mutex::new(None);

/// Download and set up a Strata model by its plan (one at a time), showing setup's
/// steps and downloads on the Models page. Started again, it resumes.
pub fn strata_download(app: AppState, core: Arc<Core>, plan: crate::strata::catalog::Plan) {
    strata_run_setup(app, core, plan, false);
}

/// Run Strata's setup for `plan`: a download, or with `again` an installed model set
/// up again with other settings (Settings → Model). Not while a run or llama.cpp's
/// auto-tune is active: setup
/// sizes the model by the graphics memory free when it starts (`effective_vram_gb` in
/// Strata's setup.py), so llama-server and Strata let go of the GPU first, else a
/// model loaded meanwhile would have it set up for a nearly full card.
fn strata_run_setup(app: AppState, core: Arc<Core>, plan: crate::strata::catalog::Plan, again: bool) {
    use crate::strata::control::Event;
    use super::state::ModelDownload;
    let mut m = app.strata_models;
    if m.peek().download.as_ref().is_some_and(|d| d.running()) || app.busy() || app.tune.peek().running() {
        return;
    }
    let cancel = CancellationToken::new();
    *STRATA_MODEL_CANCEL.lock().unwrap() = Some(cancel.clone());
    m.write().download = Some(ModelDownload {
        plan: plan.clone(),
        step: "Starting Strata's setup".into(),
        file: None,
        error: None,
        stopped: false,
        again,
    });
    let dir = app.config.peek().strata.data_dir();
    spawn_forever(async move {
        // The GPU free for setup's measure (the next message loads the model again).
        if core.server.busy() || core.strata.busy() {
            let c = core.clone();
            let _ = tokio::spawn(async move {
                c.server.stop().await;
                c.strata.stop().await;
            })
            .await;
            if app.config.peek().model_source != crate::config::ModelSource::OpenRouter {
                let mut server = app.server;
                server.set(ServerStatus::Stopped);
            }
        }
        let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel::<Event>();
        let stop = cancel.clone();
        let task = tokio::spawn(async move {
            let on = move |e| {
                let _ = tx.send(e);
            };
            crate::strata::download::install(&plan, &dir, on, &stop).await
        });
        while let Some(e) = rx.recv().await {
            let mut w = m.write();
            let Some(d) = w.download.as_mut() else { continue };
            match e {
                // setup's steps are lower case ("downloading Inkling-2-Mini SQ-15").
                Event::Phase(s) => d.step = capitalized(&s),
                Event::Progress { label, done, total } => d.file = Some((label, done, total)),
                Event::Log(_) => {}
            }
        }
        let result = task.await;
        *STRATA_MODEL_CANCEL.lock().unwrap() = None;
        {
            let mut w = m.write();
            match result {
                Ok(Ok(_)) => w.download = None,
                Ok(Err(_)) if cancel.is_cancelled() => {
                    if let Some(d) = w.download.as_mut() {
                        d.stopped = true;
                    }
                }
                Ok(Err(e)) => {
                    if let Some(d) = w.download.as_mut() {
                        d.error = Some(format!("{e:#}"));
                    }
                }
                Err(e) => {
                    if let Some(d) = w.download.as_mut() {
                        d.error = Some(e.to_string());
                    }
                }
            }
        }
        m.write().tune_plans.clear();
        strata_load_models(app);
    });
}

/// `s` with its first letter in upper case.
fn capitalized(s: &str) -> String {
    let mut c = s.chars();
    c.next().map(|f| f.to_uppercase().chain(c).collect()).unwrap_or_default()
}

/// Set the installed Strata model `id` up again with its chosen settings (Settings →
/// Model): Strata's own plan for them, then its setup. Strata lets go of the model
/// first. The next message starts it with the new settings.
pub fn strata_set_up_again(app: AppState, core: Arc<Core>, id: String) {
    let m = app.strata_models;
    if m.peek().download.as_ref().is_some_and(|d| d.running()) || app.busy() {
        return;
    }
    let Some((family, model)) = m
        .peek()
        .catalog
        .as_ref()
        .and_then(|c| c.build_of(&id).map(|(f, b)| (f.id.clone(), b.model.clone())))
    else {
        return;
    };
    let ms = app.config.peek().strata.models.get(&id).cloned().unwrap_or_default();
    let choices = crate::strata::catalog::Choices {
        context: ms.context,
        vision: ms.vision,
        kv: ms.kv,
        drafter: ms.drafter,
    };
    let dir = app.config.peek().strata.data_dir();
    let mut models = app.strata_models;
    models.write().remove_error = None;
    spawn_forever(async move {
        // Strata lets go of the model before its run config changes.
        let c = core.clone();
        let _ = tokio::spawn(async move { c.strata.stop().await }).await;
        if app.config.peek().model_source == crate::config::ModelSource::Strata {
            let mut server = app.server;
            server.set(ServerStatus::Stopped);
        }
        let planned = tokio::spawn(async move { crate::strata::catalog::plan_with(&family, &model, &choices, &dir).await }).await;
        match planned {
            Ok(Ok(plan)) if plan.disk_short.is_none() => strata_run_setup(app, core.clone(), plan, true),
            Ok(Ok(plan)) => models.write().remove_error = plan.disk_short,
            Ok(Err(e)) => models.write().remove_error = Some(format!("Strata couldn't plan the new settings: {e:#}")),
            Err(e) => models.write().remove_error = Some(e.to_string()),
        }
    });
}

/// Ask Strata's tuner whether the installed model `id` can be tuned (Settings → Model).
pub fn strata_tune_plan(app: AppState, id: String) {
    let mut m = app.strata_models;
    if m.peek().tune_plans.contains_key(&id) {
        return;
    }
    let mut cfg = app.config.peek().clone();
    cfg.strata.model = Some(id.clone());
    let Some(spec) = crate::strata::server::StrataSpec::from_config(&cfg) else { return };
    spawn_forever(async move {
        let res = tokio::spawn(async move { crate::strata::tune::plan(&spec).await }).await;
        let res = match res {
            Ok(r) => r.map_err(|e| format!("{e:#}")),
            Err(e) => Err(e.to_string()),
        };
        m.write().tune_plans.insert(id, res);
    });
}

/// Stops the Strata tune in progress.
static STRATA_TUNE_CANCEL: std::sync::Mutex<Option<CancellationToken>> = std::sync::Mutex::new(None);

/// Tune the chosen Strata model for this computer (`mode`: quick or thorough) with
/// Strata's tuner, which saves its result as a preset Strata applies at every start.
/// Strata and llama-server let go of the GPU first; runs are refused meanwhile.
pub fn strata_tune(app: AppState, core: Arc<Core>, mode: &'static str) {
    use super::state::StrataTune;
    let mut m = app.strata_models;
    if app.busy() || app.tune.peek().running() || m.peek().tune.as_ref().is_some_and(|t| t.running()) {
        return;
    }
    let cfg = app.config.peek().clone();
    let Some(spec) = crate::strata::server::StrataSpec::from_config(&cfg) else { return };
    let cancel = CancellationToken::new();
    *STRATA_TUNE_CANCEL.lock().unwrap() = Some(cancel.clone());
    m.write().tune = Some(StrataTune { id: spec.id.clone(), text: "Freeing the graphics card".into(), result: None });
    spawn_forever(async move {
        let c = core.clone();
        let _ = tokio::spawn(async move {
            c.strata.stop().await;
            c.server.stop().await;
        })
        .await;
        let mut server = app.server;
        server.set(ServerStatus::Stopped);
        let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel::<String>();
        let stop = cancel.clone();
        let task = tokio::spawn(async move {
            crate::strata::tune::run(&spec, mode, move |t| {
                let _ = tx.send(t);
            }, &stop)
            .await
        });
        while let Some(t) = rx.recv().await {
            if let Some(tune) = m.write().tune.as_mut() {
                tune.text = t;
            }
        }
        let res = match task.await {
            Ok(r) => r.map_err(|e| format!("{e:#}")),
            Err(e) => Err(e.to_string()),
        };
        *STRATA_TUNE_CANCEL.lock().unwrap() = None;
        if let Some(tune) = m.write().tune.as_mut() {
            tune.result = Some(res);
        }
    });
}

/// Stop the Strata tune in progress (its settings stay as they were).
pub fn strata_tune_cancel() {
    if let Some(c) = STRATA_TUNE_CANCEL.lock().unwrap().as_ref() {
        c.cancel();
    }
}

/// Stop the Strata model download in progress (it resumes when started again).
pub fn strata_cancel_download() {
    if let Some(c) = STRATA_MODEL_CANCEL.lock().unwrap().as_ref() {
        c.cancel();
    }
}

/// Delete an installed Strata model (its own files), then list the models again.
/// Strata lets go of it first when it is loaded; it stops being the chosen model.
pub fn strata_remove_model(app: AppState, core: Arc<Core>, id: String) {
    let mut m = app.strata_models;
    if m.peek().removing.is_some() {
        return;
    }
    {
        let mut w = m.write();
        w.removing = Some(id.clone());
        w.remove_error = None;
    }
    let dir = app.config.peek().strata.data_dir();
    let chosen = app.config.peek().strata.model.as_deref() == Some(id.as_str());
    spawn_forever(async move {
        if chosen {
            let c = core.clone();
            let _ = tokio::spawn(async move { c.strata.stop().await }).await;
            if app.config.peek().model_source == crate::config::ModelSource::Strata {
                let mut server = app.server;
                server.set(ServerStatus::Stopped);
            }
        }
        let id2 = id.clone();
        let res = tokio::spawn(async move { crate::strata::catalog::remove(&id2, &dir).await }).await;
        if chosen && matches!(res, Ok(Ok(()))) {
            let mut config = app.config;
            config.write().strata.model = None;
            app.save_config();
        }
        {
            let mut w = m.write();
            w.removing = None;
            match res {
                Ok(Ok(())) => {}
                Ok(Err(e)) => w.remove_error = Some(format!("Couldn't delete the model: {e:#}")),
                Err(e) => w.remove_error = Some(format!("Couldn't delete the model: {e}")),
            }
        }
        strata_load_models(app);
    });
}

/// With "Update Strata automatically": at launch and once a day, install a newer
/// Strata engine or Control when its signed feed offers one.
pub fn strata_auto_update(app: AppState, core: Arc<Core>) {
    spawn_forever(async move {
        // What is installed, and the installed models (the model menu lists them).
        let s = tokio::spawn(crate::strata::status()).await.unwrap_or_default();
        let installed = s.installed();
        let mut st = app.strata;
        st.write().status = Some(s);
        if installed {
            strata_load_models(app);
        }
        loop {
            let on = app.config.peek().strata.auto_update;
            // Not under a Strata model that is loaded (or paused for an image), nor
            // while Strata is in use: its update waits a day.
            let serving = app.config.peek().model_source == crate::config::ModelSource::Strata
                && matches!(*app.server.peek(), ServerStatus::Ready { .. } | ServerStatus::Starting(_) | ServerStatus::Paused { .. });
            if on
                && !serving
                && strata_in_use(app.busy(), &app.strata_models.peek()).is_none()
                && crate::strata::control().is_some()
                && app.strata.peek().working.is_none()
                && let Ok(Ok(c)) = tokio::spawn(crate::strata::install::check()).await
            {
                let wanted = c.wanted();
                let mut st = app.strata;
                st.write().check = Some(c);
                if wanted {
                    strata_setup(app, core.clone(), true);
                }
            }
            tokio::time::sleep(std::time::Duration::from_secs(24 * 3600)).await;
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
                    let mut c = config.write();
                    c.model_path = Some(path);
                    c.set_up_selected_model();
                    let _ = c.save();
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
        // Picking a local model means running it locally.
        c.model_source = crate::config::ModelSource::Local;
        // First use: store the recommended sampling for this model family, and the
        // server settings of the same base model if one is set up already.
        c.set_up_selected_model();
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
    config.write().set_effort(effort);
    app.save_config();
}

/// Settings → Model → Model source. Going to OpenRouter unloads the local model:
/// nothing uses its VRAM until the source is local again (and GenerateImage
/// needs the room).
pub fn set_model_source(app: AppState, core: Arc<Core>, source: crate::config::ModelSource) {
    let mut config = app.config;
    if config.peek().model_source == source {
        return;
    }
    let before = config.peek().model_source;
    config.write().model_source = source;
    app.save_config();
    if source != crate::config::ModelSource::Local || before == crate::config::ModelSource::Strata {
        // The model of before lets go of the GPU (OpenRouter needs none; Strata and
        // llama-server can't share it).
        unload_model(app, core);
    } else {
        let mut server = app.server;
        server.set(ServerStatus::Stopped);
    }
}

/// The OpenRouter model to use (its id, e.g. `qwen/qwen3-coder`); empty: none.
pub fn set_openrouter_model(app: AppState, id: &str) {
    let id = id.trim();
    let mut config = app.config;
    if config.peek().openrouter.model.as_deref() == Some(id).filter(|i| !i.is_empty()) {
        return;
    }
    if id.is_empty() {
        config.write().openrouter.model = None;
    } else {
        config.write().openrouter.choose(id);
    }
    app.save_config();
}

/// List the OpenRouter model `id` in the composer's model menu without switching
/// to it (the Models page).
pub fn remember_openrouter_model(app: AppState, id: &str) {
    let mut config = app.config;
    config.write().openrouter.remember(id);
    app.save_config();
}

/// Take the OpenRouter model `id` out of the composer's model menu. A model
/// chosen before but not in use (the source is local) is unset too: the menu
/// lists the chosen one even when it isn't among the recent ones.
pub fn forget_openrouter_model(app: AppState, id: &str) {
    let mut config = app.config;
    {
        let mut c = config.write();
        c.openrouter.forget(id);
        if c.model_source != crate::config::ModelSource::OpenRouter && c.openrouter.model.as_deref() == Some(id) {
            c.openrouter.model = None;
        }
    }
    app.save_config();
}

/// Run on the OpenRouter model `id` from now on (the Models page, the model menu):
/// it becomes the model and the source.
pub fn use_openrouter_model(app: AppState, core: Arc<Core>, id: &str) {
    let mut config = app.config;
    config.write().openrouter.choose(id);
    app.save_config();
    set_model_source(app, core, crate::config::ModelSource::OpenRouter);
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
    match show_session(app, &target.1, || Session::load(&target.1)) {
        Ok(()) => app.view.set(View::Chat),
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
    update_session(app, id, |s| {
        s.title = title;
        s.title_kind = TitleKind::Manual;
        true
    });
    app.refresh_sessions();
}

/// Copy a session under a new id and open the copy.
pub fn fork_session(app: AppState, id: &str) {
    // A copy of a turn still in progress would be half a turn.
    if app.live.peek().as_deref() == Some(id) {
        return;
    }
    let mut app = app;
    let source = session_copy(app, id).ok_or_else(|| anyhow::anyhow!("it wasn't found"));
    match source {
        Ok(s) => {
            let mut f = s.fork();
            file_history::copy_all(&s.id, &f.id);
            // Without a project folder the work is in the scratchpad: the fork
            // gets a copy of it as its own folder.
            if crate::scratch::is_no_folder(&s.project) {
                crate::scratch::copy(&s.id, &f.id);
                f.project = crate::scratch::dir(&f.id);
            }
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
    update_session(app, id, |s| {
        s.pinned = pinned;
        true
    });
    app.refresh_sessions();
}

pub fn rename_current(app: AppState, title: String) {
    let id = app.session.read().id.clone();
    rename_session(app, &id, title);
}

/// Show what a tool's pause did to llama-server (GenerateImage stops it while
/// ComfyUI has the GPU).
fn server_changed(app: AppState, model: &str, change: crate::llama::server::ServerChange) {
    use crate::llama::server::ServerChange;
    let mut server = app.server;
    match change {
        ServerChange::Paused => {
            let n_ctx = match &*server.peek() {
                ServerStatus::Ready { n_ctx, .. } => *n_ctx,
                _ => None,
            };
            server.set(ServerStatus::Paused { model: model.to_string(), n_ctx });
        }
        ServerChange::Loading(s) => server.set(ServerStatus::Starting(s)),
        ServerChange::Back { n_ctx } => server_ready(app, model.to_string(), n_ctx),
        ServerChange::Down(None) => server.set(ServerStatus::Stopped),
        ServerChange::Down(Some(e)) => server.set(ServerStatus::Error(e)),
    }
}

/// Show the run's model as ready; for llama-server, also remember the context
/// size if llama.cpp picked it.
fn target_ready(app: AppState, target: &Target) {
    if target.endpoint.api == Api::Llama {
        server_ready(app, target.name.clone(), target.n_ctx);
    } else {
        let mut server = app.server;
        server.set(ServerStatus::Ready {
            model: target.name.clone(),
            n_ctx: target.n_ctx,
        });
    }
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

/// Where the run's requests go: OpenRouter, or llama-server for the configured
/// model (started or reused, with its status lines streamed into the UI).
async fn start_server(
    live: &Live,
    core: Arc<Core>,
    cfg: &crate::config::Config,
    cancel: &CancellationToken,
) -> Result<Target, String> {
    let mut server = live.app.server;
    if cfg.model_source == crate::config::ModelSource::OpenRouter {
        let status = "Connecting to OpenRouter".to_string();
        server.set(ServerStatus::Starting(status.clone()));
        live.run(|run| run.status = Some(status));
        let connected = tokio::select! {
            r = crate::openrouter::connect(cfg) => r,
            _ = cancel.cancelled() => {
                server.set(ServerStatus::Stopped);
                return Err("Stopped before connecting to OpenRouter.".into());
            }
        };
        return connected.map_err(|e| {
            server.set(ServerStatus::Error(format!("{e:#}")));
            format!("{e:#}")
        });
    }
    if live.app.tune.peek().running() {
        return Err("Auto-tune is measuring the model. Wait for it to finish, or stop it in Settings → Model.".into());
    }
    if cfg.model_source == crate::config::ModelSource::Strata {
        return start_strata(live, core, cfg, cancel).await;
    }
    if live.app.strata_models.peek().tune.as_ref().is_some_and(|t| t.running()) {
        return Err("Strata is tuning a model and needs the graphics card. Wait for it to finish, or stop it in Settings → Model.".into());
    }
    // The GPU is llama-server's now: a Strata model of before lets go of it.
    if core.strata.busy() {
        let status = "Stopping Strata".to_string();
        server.set(ServerStatus::Starting(status.clone()));
        live.run(|run| run.status = Some(status));
        core.strata.stop().await;
    }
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
        live.run(|run| {
            // Keep "Stopping…" up once Stop was pressed.
            if run.cancel.as_ref().is_none_or(|c| !c.is_cancelled()) {
                run.status = Some(s);
            }
        });
    }
    match ensure.await {
        Ok(Ok(i)) => Ok(i.target()),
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
    compact(Live::shown(app), core, focus);
}

fn compact(live: Live, core: Arc<Core>, focus: Option<String>) {
    let mut app = live.app;
    if app.busy() {
        return;
    }
    if live.peek_session(|s| s.messages.is_empty()) {
        live.run(|r| r.error = Some("Nothing to compact yet.".into()));
        return;
    }
    app.live.set(Some(live.id.clone()));
    let cancel = CancellationToken::new();
    live.run(|r| {
        *r = RunState {
            running: true,
            started: Some(std::time::Instant::now()),
            phase: Some(std::time::Instant::now()),
            status: Some("Compacting conversation".into()),
            cancel: Some(cancel.clone()),
            ..Default::default()
        }
    });
    set_session_error(&live, None);
    let cfg = app.config.peek().clone();
    spawn_forever(async move {
        let result: Result<Option<crate::agent::compact::Compaction>, String> = async {
            let info = start_server(&live, core.clone(), &cfg, &cancel).await?;
            let model_name = info.name.clone();
            target_ready(app, &info);
            live.run(|r| r.status = Some("Compacting conversation".into()));
            let snap = live.peek_session(|s| s.clone());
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
            let system = core.system_prompt(&snap.id, &snap.project, &model_name, cfg.images.enabled);
            let owner = snap.id.clone();
            let todos = snap.todos.clone();
            let images = cfg.images.enabled;
            let c2 = cancel.clone();
            tokio::spawn(async move {
                agent::compact_messages(
                    agent::CompactJob {
                        endpoint: &info.endpoint,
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
                        images,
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
        let error = match result {
            Ok(Some(c)) => {
                live.session(|s| {
                    s.last_usage = Some(crate::llama::client::Usage::new(c.tokens_after, 0).keep_speed(s.last_usage));
                    s.cost += c.cost;
                    s.compactions.push(c);
                    let _ = s.save();
                });
                app.refresh_sessions();
                None
            }
            Ok(None) => Some("Nothing older to summarize yet — the conversation is already as short as it can be.".to_string()),
            Err(_) if cancel.is_cancelled() => None,
            Err(e) => Some(e),
        };
        live.run(|w| {
            w.running = false;
            w.status = None;
            w.cancel = None;
            w.started = None;
            if error.is_some() {
                w.error = error;
            }
        });
        // Messages typed while compacting go out now.
        run_ended(&live, core, !cancel.is_cancelled());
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
