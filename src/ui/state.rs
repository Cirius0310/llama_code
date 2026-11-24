//! Shared UI state (signals) and non-reactive core handles.

use std::collections::{HashMap, HashSet};
use std::path::PathBuf;
use std::sync::{Arc, Mutex};

use dioxus::prelude::*;
use serde_json::Value;
use tokio_util::sync::CancellationToken;

use crate::agent::ReplySlot;
use crate::agent::permissions::PermissionMode;
use crate::config::Config;
use crate::llama::server::ServerHandle;
use crate::models::hf::Variant;
use crate::session::{Session, SessionSummary};
use crate::tools::ToolContext;

/// Non-reactive state shared with background tasks.
pub struct Core {
    pub server: ServerHandle,
    /// Permission mode read by running agents (can change mid-run).
    pub mode: Arc<Mutex<PermissionMode>>,
    /// Tool contexts per session (keeps Bash cwd and todos between turns).
    pub tool_ctx: Mutex<HashMap<String, ToolContext>>,
    pub vram_mib: Option<u64>,
}

impl Core {
    pub fn tool_context(&self, session_id: &str, project: &std::path::Path) -> ToolContext {
        let mut map = self.tool_ctx.lock().unwrap();
        let ctx = map
            .entry(session_id.to_string())
            .or_insert_with(|| ToolContext::new(project.to_path_buf()));
        // Fresh cancel token per run; cwd/todos are shared.
        let mut c = ctx.clone();
        c.cancel = CancellationToken::new();
        c
    }
}

#[derive(Clone, Copy, PartialEq, Debug)]
pub enum View {
    Chat,
    Models,
    Settings,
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
    Error(String),
}

pub struct PendingPermission {
    pub id: String,
    pub name: String,
    pub args: Value,
    pub reply: ReplySlot,
}

#[derive(Default)]
pub struct RunState {
    pub running: bool,
    pub content: String,
    pub reasoning: String,
    pub streaming_tool: Option<String>,
    pub running_tools: HashSet<String>,
    pub pending: Option<PendingPermission>,
    pub status: Option<String>,
    pub error: Option<String>,
    pub cancel: Option<CancellationToken>,
}

#[derive(Default, Clone, PartialEq)]
pub struct BuildState {
    pub installed: Option<String>,
    pub remote: Option<String>,
    pub checking: bool,
    pub building: bool,
    pub log: Vec<String>,
    pub error: Option<String>,
    pub dismissed: bool,
    pub show_log: bool,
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

#[derive(Clone, Copy)]
pub struct AppState {
    pub config: Signal<Config>,
    pub sessions: Signal<Vec<SessionSummary>>,
    pub session: Signal<Session>,
    pub run: Signal<RunState>,
    pub server: Signal<ServerStatus>,
    pub build: Signal<BuildState>,
    pub view: Signal<View>,
    pub downloads: Signal<Vec<DownloadState>>,
    /// Bumped to make the models page rescan the disk.
    pub models_rev: Signal<u64>,
}

impl AppState {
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
}

pub fn use_app() -> AppState {
    use_context::<AppState>()
}

pub fn use_core() -> Arc<Core> {
    use_context::<Arc<Core>>()
}
