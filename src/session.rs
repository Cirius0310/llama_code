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
}

#[derive(Debug, Clone, PartialEq)]
pub struct SessionSummary {
    pub id: String,
    pub title: String,
    pub project: PathBuf,
    pub updated: DateTime<Local>,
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
