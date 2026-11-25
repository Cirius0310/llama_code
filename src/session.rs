//! Persisted chat sessions.

use std::collections::{HashMap, HashSet};
use std::path::PathBuf;

use anyhow::Result;
use chrono::{DateTime, Local};
use serde::{Deserialize, Serialize};

use crate::config::sessions_dir;
use crate::llama::client::{ChatMessage, Usage};
use crate::tools::{Todo, ToolOutput};

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct Session {
    pub id: String,
    pub title: String,
    pub project: PathBuf,
    pub created: DateTime<Local>,
    pub updated: DateTime<Local>,
    /// Conversation in OpenAI format, excluding the system prompt.
    pub messages: Vec<ChatMessage>,
    /// Tool results keyed by tool_call_id (adds is_error and UI display data).
    #[serde(default)]
    pub tool_results: HashMap<String, ToolOutput>,
    #[serde(default)]
    pub todos: Vec<Todo>,
    #[serde(default)]
    pub always_allow: HashSet<String>,
    #[serde(default)]
    pub last_usage: Option<Usage>,
    /// Context compactions, oldest first (the last one is in effect).
    #[serde(default)]
    pub compactions: Vec<crate::agent::compact::Compaction>,
    #[serde(default)]
    pub model: Option<String>,
    /// Shown in the sidebar's Pinned group.
    #[serde(default)]
    pub pinned: bool,
    /// Where `title` came from.
    #[serde(default)]
    pub title_kind: TitleKind,
    /// Model calls made so far to write a title.
    #[serde(default)]
    pub title_attempts: u8,
    /// Tool outputs of messages before this index are cleared from the context.
    #[serde(default)]
    pub clear_before: usize,
    /// Tokens per character measured by the server (for context estimates).
    #[serde(default)]
    pub token_ratio: Option<f64>,
    /// What the last request was made of (estimated), for the context menu.
    #[serde(default)]
    pub context: Option<crate::agent::compact::ContextInfo>,
}

/// Where a session's title came from.
#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum TitleKind {
    /// The first user message (until the model names the session).
    #[default]
    FirstMessage,
    /// Written by the model.
    Generated,
    /// Renamed by the user; never replaced.
    Manual,
}

#[derive(Debug, Clone, PartialEq)]
pub struct SessionSummary {
    pub id: String,
    pub title: String,
    pub project: PathBuf,
    pub updated: DateTime<Local>,
    pub pinned: bool,
}

impl Session {
    pub fn new(project: PathBuf) -> Self {
        let now = Local::now();
        Self {
            id: uuid::Uuid::new_v4().to_string(),
            title: "New session".into(),
            project,
            created: now,
            updated: now,
            messages: Vec::new(),
            tool_results: HashMap::new(),
            todos: Vec::new(),
            always_allow: HashSet::new(),
            last_usage: None,
            compactions: Vec::new(),
            model: None,
            pinned: false,
            title_kind: TitleKind::FirstMessage,
            title_attempts: 0,
            clear_before: 0,
            token_ratio: None,
            context: None,
        }
    }

    /// Should the model be asked for a title now?
    pub fn wants_generated_title(&self) -> bool {
        self.title_kind == TitleKind::FirstMessage
            && self.title_attempts < crate::agent::title::MAX_ATTEMPTS
            && !self.is_empty()
    }

    /// A copy of this conversation under a new id, to continue it separately.
    pub fn fork(&self) -> Session {
        let now = Local::now();
        Session {
            id: uuid::Uuid::new_v4().to_string(),
            title: format!("{} (fork)", self.title),
            created: now,
            updated: now,
            pinned: false,
            ..self.clone()
        }
    }

    pub fn is_empty(&self) -> bool {
        self.messages.is_empty()
    }

    fn path(id: &str) -> PathBuf {
        sessions_dir().join(format!("{id}.json"))
    }

    pub fn save(&mut self) -> Result<()> {
        if self.is_empty() {
            return Ok(());
        }
        if self.title == "New session"
            && let Some(first) = self.messages.iter().find(|m| m.role == "user")
        {
            self.title = make_title(first.content.as_deref().unwrap_or(""));
        }
        self.updated = Local::now();
        self.write()
    }

    /// Save a change that isn't new activity (pin, rename): keeps `updated`, so the
    /// session keeps its place in the sidebar.
    pub fn save_meta(&self) -> Result<()> {
        if self.is_empty() {
            return Ok(());
        }
        self.write()
    }

    fn write(&self) -> Result<()> {
        std::fs::create_dir_all(sessions_dir())?;
        let tmp = Self::path(&self.id).with_extension("json.tmp");
        std::fs::write(&tmp, serde_json::to_vec_pretty(self)?)?;
        std::fs::rename(tmp, Self::path(&self.id))?;
        Ok(())
    }

    pub fn load(id: &str) -> Result<Session> {
        Ok(serde_json::from_slice(&std::fs::read(Self::path(id))?)?)
    }

    pub fn delete(id: &str) -> Result<()> {
        std::fs::remove_file(Self::path(id))?;
        Ok(())
    }

    pub fn list() -> Vec<SessionSummary> {
        let Ok(rd) = std::fs::read_dir(sessions_dir()) else {
            return Vec::new();
        };
        let mut out: Vec<SessionSummary> = rd
            .flatten()
            .filter(|e| e.path().extension().is_some_and(|x| x == "json"))
            .filter_map(|e| {
                let s: Session = serde_json::from_slice(&std::fs::read(e.path()).ok()?).ok()?;
                Some(SessionSummary {
                    id: s.id,
                    title: s.title,
                    project: s.project,
                    updated: s.updated,
                    pinned: s.pinned,
                })
            })
            .collect();
        out.sort_by_key(|s| std::cmp::Reverse(s.updated));
        out
    }
}

pub fn make_title(text: &str) -> String {
    let line = text
        .lines()
        .find(|l| !l.trim().is_empty())
        .unwrap_or("")
        .trim();
    let mut t: String = line.chars().take(60).collect();
    if line.chars().count() > 60 {
        t.push('…');
    }
    if t.is_empty() { "Untitled".into() } else { t }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fork_copies_the_conversation_under_a_new_id() {
        let mut s = Session::new(PathBuf::from("/tmp/p"));
        s.title = "Fix the parser".into();
        s.pinned = true;
        s.messages.push(ChatMessage::user("hello"));
        let f = s.fork();
        assert_ne!(f.id, s.id);
        assert_eq!(f.title, "Fix the parser (fork)");
        assert_eq!(f.messages, s.messages);
        assert_eq!(f.project, s.project);
        assert!(!f.pinned);
    }

    #[test]
    fn older_sessions_get_first_message_titles() {
        let json = r#"{"id":"a","title":"Hello!","project":"/tmp/p","created":"2026-11-24T10:00:00+00:00",
            "updated":"2026-11-24T10:00:00+00:00","messages":[{"role":"user","content":"Hello!"}]}"#;
        let s: Session = serde_json::from_str(json).unwrap();
        assert_eq!(s.title_kind, TitleKind::FirstMessage);
        assert!(s.wants_generated_title());
        let mut renamed = s.clone();
        renamed.title_kind = TitleKind::Manual;
        assert!(!renamed.wants_generated_title(), "a title the user set stays");
        let mut tried = s;
        tried.title_attempts = crate::agent::title::MAX_ATTEMPTS;
        assert!(!tried.wants_generated_title());
    }
}
