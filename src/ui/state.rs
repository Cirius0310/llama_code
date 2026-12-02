//! Shared UI state (signals) and non-reactive core handles.

use std::collections::{HashMap, HashSet};
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::Instant;

use dioxus::prelude::*;
use serde_json::Value;
use tokio_util::sync::CancellationToken;

use crate::agent::{AnswerSlot, PlanSlot, ReplySlot};
use crate::agent::permissions::PermissionMode;
use crate::config::Config;
use crate::llama::server::ServerHandle;
use crate::models::hf::Variant;
use crate::session::{Session, SessionSummary};
use crate::tools::ToolContext;

/// Non-reactive state shared with background tasks.
pub struct Core {
    pub server: Arc<ServerHandle>,
    /// The app's Strata server, when Strata is the model source.
    pub strata: Arc<crate::strata::server::StrataHandle>,
    /// Permission mode read by running agents (can change mid-run).
    pub mode: Arc<Mutex<PermissionMode>>,
    /// Tool contexts per session (keeps Bash cwd and todos between turns).
    pub tool_ctx: Mutex<HashMap<String, ToolContext>>,
    /// Shell contexts for the Terminal pane, per tab.
    pub term_ctx: Mutex<HashMap<u64, ToolContext>>,
    /// GPU memory, detected in the background at startup (nvidia-smi is slow).
    pub vram_mib: std::sync::OnceLock<Option<u64>>,
    /// System prompt per session, built on its first run and reused after: one that
    /// changes (a new date, an edited CLAUDE.md) makes llama-server reprocess the
    /// whole conversation. Rebuilt when the model or project changes.
    pub prompts: Mutex<HashMap<String, SessionPrompt>>,
    /// Stops the auto-tuning in progress.
    pub tune_cancel: Mutex<Option<tokio_util::sync::CancellationToken>>,
}

pub struct SessionPrompt {
    model: String,
    project: PathBuf,
    /// Built with the image generation section (Settings → Images on).
    images: bool,
    text: String,
}

impl Core {
    /// The session's system prompt. Turning image generation on or off rebuilds it
    /// (the tool list changes then anyway).
    pub fn system_prompt(&self, session_id: &str, project: &std::path::Path, model: &str, images: bool) -> String {
        let mut map = self.prompts.lock().unwrap();
        if let Some(p) = map.get(session_id)
            && p.model == model
            && p.project == project
            && p.images == images
        {
            return p.text.clone();
        }
        let scratch = crate::scratch::dir(session_id);
        let text = crate::agent::system_prompt(project, model, Some(&scratch), images);
        map.insert(
            session_id.to_string(),
            SessionPrompt { model: model.to_string(), project: project.to_path_buf(), images, text: text.clone() },
        );
        text
    }

    pub fn tool_context(&self, session_id: &str, project: &std::path::Path) -> ToolContext {
        let mut map = self.tool_ctx.lock().unwrap();
        let ctx = map
            .entry(session_id.to_string())
            .or_insert_with(|| {
                let mut c = ToolContext::new(project.to_path_buf());
                c.owner = session_id.to_string();
                c.scratch = Some(crate::scratch::dir(session_id));
                c.history = Some(crate::file_history::dir(session_id));
                c.user_types_secrets = true;
                c
            });
        // Fresh cancel token per run; cwd/todos are shared.
        let mut c = ctx.clone();
        c.cancel = CancellationToken::new();
        c
    }

    pub fn terminal_context(&self, tab: u64, project: &std::path::Path) -> ToolContext {
        let mut map = self.term_ctx.lock().unwrap();
        let ctx = map.entry(tab).or_insert_with(|| {
            let mut c = ToolContext::new(project.to_path_buf());
            c.owner = term_owner(tab);
            c
        });
        let mut c = ctx.clone();
        c.cancel = CancellationToken::new();
        c
    }
}

/// Task owner name for a Terminal tab's commands.
pub fn term_owner(tab: u64) -> String {
    format!("term:{tab}")
}

#[derive(Clone, Copy, PartialEq, Debug)]
pub enum View {
    Chat,
    Models,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Pane {
    Info,
    Terminal,
    Diff,
    Files,
}

impl Pane {
    pub fn from_key(k: &str) -> Option<Pane> {
        match k {
            "info" => Some(Pane::Info),
            "terminal" => Some(Pane::Terminal),
            "diff" => Some(Pane::Diff),
            "files" => Some(Pane::Files),
            _ => None,
        }
    }
}

#[derive(Clone, PartialEq, Debug, Default)]
pub enum ServerStatus {
    #[default]
    Stopped,
    Starting(String),
    Ready {
        model: String,
        n_ctx: Option<u64>,
    },
    /// Stopped for a moment to free the GPU (GenerateImage); comes back by itself.
    Paused {
        model: String,
        n_ctx: Option<u64>,
    },
    Error(String),
}

/// The context window to show: the server's once it reports one, else what the
/// config knows. `(size, exact)`, where `exact` is false for the size llama.cpp
/// picked the last time; `None` for an automatic size never seen yet.
pub fn ctx_window(server: &ServerStatus, cfg: &Config) -> Option<(u64, bool)> {
    use crate::config::CtxGuess;
    if cfg.model_source == crate::config::ModelSource::Strata {
        // The context the model was set up with, until the server reports it.
        return match server {
            ServerStatus::Ready { n_ctx: Some(n), .. } | ServerStatus::Paused { n_ctx: Some(n), .. } => Some((*n, true)),
            _ => crate::strata::model_context(cfg.strata.model.as_deref()?).map(|n| (n, true)),
        };
    }
    if cfg.model_source == crate::config::ModelSource::OpenRouter {
        // The model's window (or the user's limit), from OpenRouter's list.
        return match server {
            ServerStatus::Ready { n_ctx: Some(n), .. } => Some((*n, true)),
            _ => {
                let m = crate::openrouter::cached_model(cfg.openrouter.model.as_deref()?)?;
                let limit = cfg.openrouter.model_settings().max_context;
                let n = limit.map_or(m.context_length, |l| l.min(m.context_length));
                (n > 0).then_some((n, true))
            }
        };
    }
    match (server, cfg.ctx_guess()) {
        (ServerStatus::Ready { n_ctx: Some(n), .. } | ServerStatus::Paused { n_ctx: Some(n), .. }, _) => {
            Some((*n, true))
        }
        (_, CtxGuess::Fixed(n)) => Some((n, true)),
        (_, CtxGuess::LastAuto(n)) => Some((n, false)),
        (_, CtxGuess::Auto) => None,
    }
}

pub struct PendingPermission {
    pub id: String,
    pub name: String,
    pub args: Value,
    pub reply: ReplySlot,
}

/// Questions the model asked (AskUserQuestion), waiting for the user.
pub struct PendingQuestion {
    pub id: String,
    pub questions: Vec<crate::tools::ask::Question>,
    pub reply: AnswerSlot,
}

/// A plan the model presented (ExitPlanMode), waiting for the user's approval.
/// The transcript shows the plan, from the call.
pub struct PendingPlan {
    pub id: String,
    pub reply: PlanSlot,
}

#[derive(Default)]
pub struct RunState {
    pub running: bool,
    pub started: Option<Instant>,
    /// When the current phase (thinking, writing, preparing a tool…) began.
    pub phase: Option<Instant>,
    pub running_tools: HashSet<String>,
    pub tool_started: HashMap<String, Instant>,
    pub pending: Option<PendingPermission>,
    pub question: Option<PendingQuestion>,
    pub plan: Option<PendingPlan>,
    pub status: Option<String>,
    pub error: Option<String>,
    pub cancel: Option<CancellationToken>,
    /// Subagents at work in this run, by the Agent call that started them (once
    /// the call has its result, the transcript reads that instead).
    pub subagents: HashMap<String, LiveSubagent>,
    /// What running tools report they are doing (GenerateImage: "Step 12/25"), by call.
    pub tool_progress: HashMap<String, String>,
}

/// What a running subagent has done so far.
#[derive(Default, Clone, PartialEq)]
pub struct LiveSubagent {
    pub messages: Vec<crate::llama::client::ChatMessage>,
    pub results: HashMap<String, crate::tools::ToolOutput>,
    pub running: HashSet<String>,
    /// What it is doing besides thinking and tools (e.g. compacting).
    pub status: Option<String>,
    /// Its context at its last request.
    pub tokens: u64,
}

impl RunState {
    pub fn new_phase(&mut self) {
        self.phase = Some(Instant::now());
    }

    /// The run waits for the user: a permission prompt, questions or a plan.
    pub fn waiting(&self) -> bool {
        self.pending.is_some() || self.question.is_some() || self.plan.is_some()
    }

    /// The tool call waiting for the user, if any.
    pub fn waiting_on(&self) -> Option<&str> {
        self.pending
            .as_ref()
            .map(|p| p.id.as_str())
            .or(self.question.as_ref().map(|q| q.id.as_str()))
            .or(self.plan.as_ref().map(|p| p.id.as_str()))
    }
}

/// A session's live state while another session is shown: the session whose run
/// goes on out of sight (or ended with an error to show when it's opened again).
pub struct Parked {
    pub session: Session,
    pub run: RunState,
    pub stream: StreamState,
    pub queue: Vec<Draft>,
}

impl Parked {
    /// A session opened from disk, with the error its last run ended with.
    pub fn new(session: Session) -> Self {
        Parked {
            run: RunState {
                error: session.error.clone(),
                ..Default::default()
            },
            session,
            stream: StreamState::default(),
            queue: Vec::new(),
        }
    }
}

/// The reply being generated right now. Kept apart from `RunState` so streamed
/// text only re-renders the live part of the transcript, not the whole view.
#[derive(Default, Clone, PartialEq)]
pub struct StreamState {
    pub content: String,
    pub reasoning: String,
    /// Tool call the model is writing the arguments of.
    pub tool: Option<String>,
}

#[derive(Default, Clone, PartialEq)]
pub struct BuildState {
    pub installed: Option<String>,
    /// The installed build's `BUILD_INFO` (official build or built here, backend).
    pub info: Option<crate::llama::build::BuildInfo>,
    /// The latest commit: on master, or of the latest official build.
    pub remote: Option<String>,
    /// The latest official build's tag and what it is ("CUDA 13.5", MB to download).
    pub remote_tag: Option<String>,
    pub remote_what: Option<String>,
    pub checking: bool,
    /// Building or downloading (`job` says which).
    pub building: bool,
    /// What the running or last job did: download an official build, or build.
    pub job: Option<crate::config::LlamaFrom>,
    pub log: Vec<String>,
    pub error: Option<String>,
    /// The build from source failed for want of tools: the error offers the
    /// official build.
    pub offer_official: bool,
    pub dismissed: bool,
    pub show_log: bool,
}

impl BuildState {
    /// The installed build, for footers: its tag for an official build, else the
    /// commit; `None` when there is none.
    pub fn installed_label(&self) -> Option<String> {
        let sha = self.installed.as_ref()?;
        Some(match &self.info {
            Some(i) if i.release && i.tag.is_some() => i.tag.clone().unwrap_or_default(),
            _ => crate::llama::build::short(sha).to_string(),
        })
    }

    /// A copy with an empty log (the log can be thousands of lines).
    pub fn clone_without_log(&self) -> BuildState {
        BuildState {
            installed: self.installed.clone(),
            info: self.info.clone(),
            remote: self.remote.clone(),
            remote_tag: self.remote_tag.clone(),
            remote_what: self.remote_what.clone(),
            checking: self.checking,
            building: self.building,
            job: self.job,
            log: Vec::new(),
            error: self.error.clone(),
            offer_official: self.offer_official,
            dismissed: self.dismissed,
            show_log: self.show_log,
        }
    }
}

/// Auto-tuning (Settings → Model → Auto-tune): what it is doing, what it said.
#[derive(Default, Clone, PartialEq)]
pub struct TuneState {
    /// The model (key) being tuned, while it runs.
    pub model: Option<String>,
    /// Progress lines of the current or last tuning.
    pub log: Vec<String>,
    pub error: Option<String>,
}

impl TuneState {
    pub fn running(&self) -> bool {
        self.model.is_some()
    }
}

/// The app's ComfyUI (Settings → Images): install, updates, model downloads.
#[derive(Default, Clone, PartialEq)]
pub struct ComfyState {
    pub installed: Option<String>,
    pub remote: Option<String>,
    pub checking: bool,
    /// What the setup in progress does ("Installing ComfyUI", "Downloading MOSS-Image").
    pub working: Option<String>,
    /// Model download progress (bytes done, total) while downloading.
    pub download: Option<(u64, u64)>,
    pub log: Vec<String>,
    pub error: Option<String>,
    pub show_log: bool,
}

impl ComfyState {
    /// A copy with an empty log.
    pub fn clone_without_log(&self) -> ComfyState {
        ComfyState {
            installed: self.installed.clone(),
            remote: self.remote.clone(),
            checking: self.checking,
            working: self.working.clone(),
            download: self.download,
            log: Vec::new(),
            error: self.error.clone(),
            show_log: self.show_log,
        }
    }
}

/// Settings → Strata: what is installed, and what an install or update is doing.
#[derive(Clone, Default, PartialEq)]
pub struct StrataState {
    /// What is installed (`None` until it was read once after launch).
    pub status: Option<crate::strata::Status>,
    /// What an update would change, from the last check.
    pub check: Option<crate::strata::UpdateCheck>,
    pub checking: bool,
    /// The step in progress ("Downloading engine 0.1.69 … (593 MB)").
    pub working: Option<String>,
    /// The download in progress: (label, bytes done, total).
    pub progress: Option<(String, u64, u64)>,
    pub log: Vec<String>,
    pub error: Option<String>,
    /// What happened last that isn't an error ("Strata's update was stopped.").
    pub note: Option<String>,
    pub show_log: bool,
}

impl StrataState {
    /// A copy with an empty log.
    pub fn clone_without_log(&self) -> StrataState {
        StrataState {
            log: Vec::new(),
            status: self.status.clone(),
            check: self.check.clone(),
            checking: self.checking,
            working: self.working.clone(),
            progress: self.progress.clone(),
            error: self.error.clone(),
            note: self.note.clone(),
            show_log: self.show_log,
        }
    }
}

/// The Models page's Strata tab: Strata's catalog, the installed models, and the
/// model download in progress (one at a time).
#[derive(Clone, Default, PartialEq)]
pub struct StrataModels {
    pub catalog: Option<crate::strata::catalog::Catalog>,
    pub installed: Vec<crate::strata::catalog::Installed>,
    pub loading: bool,
    /// Why the catalog couldn't be read.
    pub error: Option<String>,
    /// The model folder they were read for: read again when it changes.
    pub dir: Option<PathBuf>,
    pub download: Option<ModelDownload>,
    /// The installed model being deleted, and why the last deletion failed.
    pub removing: Option<String>,
    pub remove_error: Option<String>,
    /// Strata's tuning plan per installed model (`Err`: it couldn't be asked).
    pub tune_plans: HashMap<String, Result<crate::strata::tune::TunePlan, String>>,
    /// The tune in progress, or the last one's outcome.
    pub tune: Option<StrataTune>,
}

/// Tuning a Strata model for this computer (Settings → Model).
#[derive(Clone, PartialEq)]
pub struct StrataTune {
    pub id: String,
    /// The tuner's status line while it runs.
    pub text: String,
    /// How it ended (`None` while it runs).
    pub result: Option<Result<crate::strata::tune::TuneResult, String>>,
}

impl StrataTune {
    pub fn running(&self) -> bool {
        self.result.is_none()
    }
}

/// A Strata model being downloaded and set up.
#[derive(Clone, PartialEq)]
pub struct ModelDownload {
    pub plan: crate::strata::catalog::Plan,
    /// Setup's step in progress ("downloading Inkling-2-Mini SQ-15").
    pub step: String,
    /// The file downloading: (name, bytes done, total).
    pub file: Option<(String, u64, u64)>,
    pub error: Option<String>,
    /// Stopped by the user (it resumes when downloaded again).
    pub stopped: bool,
    /// An installed model set up again with other settings (Settings → Model).
    pub again: bool,
}

impl ModelDownload {
    pub fn running(&self) -> bool {
        self.error.is_none() && !self.stopped
    }
}

#[derive(Clone, PartialEq)]
pub struct DownloadState {
    pub key: String,
    pub variant: Variant,
    pub downloaded: u64,
    pub total: u64,
    pub error: Option<String>,
    pub done: bool,
    pub cancel: CancellationToken,
}

/// A message being composed or waiting in the queue.
#[derive(Clone, PartialEq, Default, Debug)]
pub struct Draft {
    pub text: String,
    /// Attached images as data URLs.
    pub images: Vec<String>,
}

#[derive(Clone, PartialEq)]
pub struct TermEntry {
    pub command: String,
    /// Prompt directory when the command was typed.
    pub cwd: String,
    /// `None` while the command runs.
    pub output: Option<crate::pty::Output>,
    pub is_error: bool,
}

#[derive(Clone, PartialEq)]
pub struct TermTab {
    pub id: u64,
    pub entries: Vec<TermEntry>,
    pub history: Vec<String>,
    pub running: bool,
}

#[derive(Clone, PartialEq)]
pub struct TermState {
    pub tabs: Vec<TermTab>,
    pub active: usize,
    next: u64,
}

impl Default for TermState {
    fn default() -> Self {
        let mut s = TermState {
            tabs: Vec::new(),
            active: 0,
            next: 1,
        };
        s.add();
        s
    }
}

impl TermState {
    pub fn add(&mut self) {
        self.tabs.push(TermTab {
            id: self.next,
            entries: Vec::new(),
            history: Vec::new(),
            running: false,
        });
        self.next += 1;
        self.active = self.tabs.len() - 1;
    }
    pub fn tab_mut(&mut self, id: u64) -> Option<&mut TermTab> {
        self.tabs.iter_mut().find(|t| t.id == id)
    }
}

#[derive(Clone, Copy)]
pub struct AppState {
    pub config: Signal<Config>,
    pub sessions: Signal<Vec<SessionSummary>>,
    pub session: Signal<Session>,
    pub run: Signal<RunState>,
    /// Text of the reply being generated (updated a few times a second).
    pub stream: Signal<StreamState>,
    /// `run.running`: the open session's run is active (for views that only need
    /// to know that).
    pub running: Memo<bool>,
    /// The session with the active run, shown or not. One run at a time: the
    /// server has a single slot.
    pub live: Signal<Option<String>>,
    /// The running session's state while the user looks at another session.
    pub parked: Signal<Option<Parked>>,
    /// Another session's run is active, so the open one can't start one.
    pub read_only: Memo<bool>,
    /// The session with the active run and whether it waits for the user.
    pub live_status: Memo<Option<(String, bool)>>,
    /// Id of the open session, for views that don't depend on its contents.
    pub session_id: Memo<String>,
    pub server: Signal<ServerStatus>,
    pub build: Signal<BuildState>,
    pub comfy: Signal<ComfyState>,
    pub strata: Signal<StrataState>,
    pub strata_models: Signal<StrataModels>,
    pub tune: Signal<TuneState>,
    pub view: Signal<View>,
    pub downloads: Signal<Vec<DownloadState>>,
    /// Bumped to make model lists rescan the disk.
    pub models_rev: Signal<u64>,
    pub pane: Signal<Option<Pane>>,
    pub sidebar_open: Signal<bool>,
    /// The sidebar shown over the content, opened with its button while the window
    /// has no room for it beside the panes ([`sidebar_fits`]).
    pub sidebar_overlay: Signal<bool>,
    /// The window's width in CSS pixels (the page reports it as it changes).
    pub width: Signal<f64>,
    /// Messages typed while the agent was busy; sent in order afterwards.
    pub queue: Signal<Vec<Draft>>,
    /// File to focus in the Diff pane.
    pub diff_focus: Signal<Option<String>>,
    pub terminal: Signal<TermState>,
    /// Bumped when shell tasks start, print or end.
    pub tasks_rev: Signal<u64>,
    /// The background tasks panel (shown beside the pane).
    pub tasks_open: Signal<bool>,
    /// Task to expand and scroll to in that panel.
    pub task_focus: Signal<Option<String>>,
    /// Bumped every 30 s (relative times like "5 minutes ago").
    pub clock: Signal<u64>,
    /// Bumped once per second while a run is active (drives elapsed timers).
    pub tick: Signal<u64>,
    /// Id of the open popover menu (one at a time).
    pub menu: Signal<Option<String>>,
    /// Session waiting for the user to confirm its deletion.
    pub confirm_delete: Signal<Option<String>>,
    /// Open settings dialog section, if any.
    pub settings: Signal<Option<&'static str>>,
    /// Visited session ids and the current position (back/forward).
    pub nav: Signal<(Vec<String>, usize)>,
    /// Full-screen image viewer: images to page through and the one shown.
    pub viewer: Signal<Option<(Vec<super::blocks::ViewImage>, usize)>>,
}

/// Widths of the window's columns, in CSS pixels (as in `style.css`): the sidebar,
/// the narrowest main column, and the narrowest of each right-hand pane.
pub const SIDEBAR_WIDTH: f64 = 288.0;
pub const MAIN_MIN: f64 = 440.0;
const INFO_MIN: f64 = 290.0;
const PANE_MIN: f64 = 360.0;
const TASKS_MIN: f64 = 330.0;

/// The narrowest the open panes get beside the main column.
fn panes_min(pane: Option<Pane>, tasks: bool) -> f64 {
    let pane = match pane {
        Some(Pane::Info) => INFO_MIN,
        Some(_) => PANE_MIN,
        None => 0.0,
    };
    pane + if tasks { TASKS_MIN } else { 0.0 }
}

/// The sidebar fits in a window `width` wide beside the main column and the open
/// panes. Where it doesn't, it steps aside (its button shows it over the content)
/// rather than pushing the panes past the window's edge.
pub fn sidebar_fits(width: f64, pane: Option<Pane>, tasks: bool) -> bool {
    width >= SIDEBAR_WIDTH + MAIN_MIN + panes_min(pane, tasks)
}

/// Even without the sidebar the panes don't fit at their narrowest (a pane and the
/// background tasks in a small window): they shrink further.
pub fn panes_tight(width: f64, pane: Option<Pane>, tasks: bool) -> bool {
    width < MAIN_MIN + panes_min(pane, tasks)
}

impl AppState {
    /// "Inkling-2-Mini SQ-15" for an installed Strata model's id, from Strata's
    /// catalog (re-rendered when the catalog is read).
    pub fn strata_title(&self, id: &str) -> String {
        match self.strata_models.read().catalog.as_ref() {
            Some(c) => c.title_of(id),
            None => crate::strata::catalog::title(id),
        }
    }

    /// A run is active in some session.
    pub fn busy(&self) -> bool {
        self.live.peek().is_some()
    }

    pub fn save_config(&self) {
        if let Err(e) = self.config.read().save() {
            eprintln!("failed to save config: {e}");
        }
    }

    pub fn refresh_sessions(&mut self) {
        self.sessions.set(Session::list());
    }

    pub fn default_project(&self) -> PathBuf {
        self.config
            .read()
            .recent_projects
            .iter()
            .find(|p| p.is_dir())
            .cloned()
            .or_else(dirs::home_dir)
            .unwrap_or_else(|| PathBuf::from("/"))
    }

    /// Open the image viewer on `key`, paging through every image in the conversation.
    pub fn view_image(&mut self, key: &str) {
        self.view_image_where(|v| v.key == key);
    }

    /// Open the viewer on the image with this URL (images in the model's replies).
    pub fn view_image_url(&mut self, url: &str) {
        // The webview may report an absolute URL for a relative src.
        let path = url.find("/localimg/").map(|i| &url[i..]).unwrap_or(url);
        // The file may have changed since the reply was drawn (its URL names an
        // older version): fall back to the same file.
        if !self.view_image_where(|v| v.url == path || v.url == url) {
            self.view_image_where(|v| super::localimg::same_file(&v.url, path));
        }
    }

    /// Open the viewer on the first image matching `pred`; false if none does.
    fn view_image_where(&mut self, pred: impl Fn(&super::blocks::ViewImage) -> bool) -> bool {
        let items = {
            let s = self.session.read();
            super::blocks::conversation_images(&s.messages, &s.tool_results, Some(&s.project))
        };
        if let Some(i) = items.iter().position(pred) {
            self.viewer.set(Some((items, i)));
            return true;
        }
        false
    }

    /// Open the background tasks panel, optionally on one task.
    pub fn open_tasks(&mut self, focus: Option<String>) {
        self.task_focus.set(focus);
        self.tasks_open.set(true);
    }

    /// The pane on screen. Session details show in sessions but not on the New
    /// page (an empty session), like Claude's; `pane` keeps the choice meanwhile.
    pub fn shown_pane(&self) -> Option<Pane> {
        let p = *self.pane.read();
        if p == Some(Pane::Info) && self.session.read().is_empty() {
            None
        } else {
            p
        }
    }

    /// Whether the sidebar has room beside the panes shown now.
    pub fn sidebar_fits(&self) -> bool {
        sidebar_fits(*self.width.read(), self.shown_pane(), *self.tasks_open.read())
    }

    /// The sidebar is in its column: open, and with room for it.
    pub fn sidebar_inline(&self) -> bool {
        *self.sidebar_open.read() && self.sidebar_fits()
    }

    /// The sidebar's button: shows or hides it, or with no room for it beside the
    /// panes, shows it over the content (and hides it again).
    pub fn toggle_sidebar(&mut self) {
        if *self.sidebar_open.peek() && !self.sidebar_fits() {
            let v = !*self.sidebar_overlay.peek();
            self.sidebar_overlay.set(v);
        } else {
            let v = !*self.sidebar_open.peek();
            self.sidebar_open.set(v);
            self.sidebar_overlay.set(false);
        }
    }

    pub fn toggle_pane(&mut self, p: Pane) {
        let cur = self.shown_pane();
        self.pane.set(if cur == Some(p) { None } else { Some(p) });
    }
}

pub fn use_app() -> AppState {
    use_context::<AppState>()
}

pub fn use_core() -> Arc<Core> {
    use_context::<Arc<Core>>()
}

#[cfg(test)]
mod tests {
    use super::{Pane, panes_tight, sidebar_fits};

    #[test]
    fn sidebar_steps_aside_when_panes_need_the_room() {
        // The smallest window (860): the sidebar fits alone, not beside a pane.
        assert!(sidebar_fits(860.0, None, false));
        assert!(!sidebar_fits(860.0, Some(Pane::Info), false));
        assert!(!panes_tight(860.0, Some(Pane::Info), false));
        // 1400 (the default size): Session details or the diff beside it, but not
        // the terminal and the background tasks too.
        assert!(sidebar_fits(1400.0, Some(Pane::Info), true));
        assert!(sidebar_fits(1400.0, Some(Pane::Diff), false));
        assert!(!sidebar_fits(1400.0, Some(Pane::Terminal), true));
        // A pane and the tasks in the smallest window shrink further.
        assert!(panes_tight(860.0, Some(Pane::Terminal), true));
        assert!(!panes_tight(1200.0, Some(Pane::Terminal), true));
    }

    use super::*;

    fn core() -> Core {
        Core {
            server: Default::default(),
            strata: Default::default(),
            mode: Arc::new(Mutex::new(PermissionMode::Ask)),
            tool_ctx: Default::default(),
            term_ctx: Default::default(),
            vram_mib: Default::default(),
            prompts: Default::default(),
            tune_cancel: Default::default(),
        }
    }

    #[test]
    fn system_prompt_is_fixed_per_session() {
        let dir = tempfile::tempdir().unwrap();
        let notes = dir.path().join("CLAUDE.md");
        std::fs::write(&notes, "first notes").unwrap();
        let core = core();
        let a = core.system_prompt("s1", dir.path(), "m", false);
        assert!(a.contains("first notes"));
        assert!(!a.contains("GenerateImage"), "no image section while image generation is off");
        std::fs::write(&notes, "second notes").unwrap();
        assert_eq!(core.system_prompt("s1", dir.path(), "m", false), a, "edits wait for the next session");
        // A new session, or another model (a new server: nothing cached), reads it again.
        assert!(core.system_prompt("s2", dir.path(), "m", false).contains("second notes"));
        assert!(core.system_prompt("s1", dir.path(), "other", false).contains("second notes"));
        // Turning image generation on adds its section (2 megapixels unless asked otherwise).
        let on = core.system_prompt("s1", dir.path(), "other", true);
        assert!(on.contains("# Making images") && on.contains("about 2 megapixels") && on.contains("aspect_ratio"), "{on}");
    }
}
