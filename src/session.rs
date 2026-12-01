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
    /// What this session's requests cost on OpenRouter so far, in US dollars (the
    /// agent's steps, subagents, summaries, the title).
    #[serde(default, skip_serializing_if = "is_zero")]
    pub cost: f64,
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
    /// The error the last run ended with (a provider's refusal, a server that
    /// didn't start): shown under the conversation, with Retry, until the next run.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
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
            cost: 0.0,
            compactions: Vec::new(),
            model: None,
            pinned: false,
            title_kind: TitleKind::FirstMessage,
            title_attempts: 0,
            clear_before: 0,
            token_ratio: None,
            context: None,
            error: None,
        }
    }

    /// Whether running the agent again on the conversation as it stands makes
    /// sense: the last message the model would see isn't a reply it finished.
    pub fn can_retry(&self) -> bool {
        let last = self
            .messages
            .iter()
            .rfind(|m| m.kind.as_deref() != Some(crate::llama::client::CUT_OFF));
        match last {
            None => false,
            Some(m) if m.role == "assistant" => m.tool_calls.as_ref().is_some_and(|c| !c.is_empty()),
            Some(_) => true,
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
            error: None,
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
        // Compact JSON: sessions with images are large, and pretty-printing them
        // costs time on every save.
        std::fs::write(&tmp, serde_json::to_vec(self)?)?;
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
        /// The fields the sidebar needs; serde skips the rest of the file
        /// (messages, images, tool output) without building it.
        #[derive(Deserialize)]
        struct Head {
            id: String,
            title: String,
            project: PathBuf,
            updated: DateTime<Local>,
            #[serde(default)]
            pinned: bool,
        }
        /// Summaries by file, valid while its modification time and size match.
        type Cache = HashMap<PathBuf, (std::time::SystemTime, u64, SessionSummary)>;
        static CACHE: std::sync::Mutex<Option<Cache>> = std::sync::Mutex::new(None);

        let Ok(rd) = std::fs::read_dir(sessions_dir()) else {
            return Vec::new();
        };
        let mut guard = CACHE.lock().unwrap();
        let old = guard.take().unwrap_or_default();
        let mut cache = Cache::new();
        let mut out = Vec::new();
        for e in rd.flatten() {
            let path = e.path();
            if path.extension().is_none_or(|x| x != "json") {
                continue;
            }
            let Ok(meta) = e.metadata() else { continue };
            let (mtime, len) = (meta.modified().unwrap_or(std::time::UNIX_EPOCH), meta.len());
            let summary = match old.get(&path) {
                Some((t, l, s)) if *t == mtime && *l == len => s.clone(),
                _ => {
                    let Some(h) = std::fs::read(&path)
                        .ok()
                        .and_then(|b| serde_json::from_slice::<Head>(&b).ok())
                    else {
                        continue;
                    };
                    SessionSummary {
                        id: h.id,
                        title: h.title,
                        project: h.project,
                        updated: h.updated,
                        pinned: h.pinned,
                    }
                }
            };
            cache.insert(path, (mtime, len, summary.clone()));
            out.push(summary);
        }
        *guard = Some(cache);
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

fn is_zero(v: &f64) -> bool {
    *v == 0.0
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
    fn retry_only_where_the_model_has_something_to_answer() {
        use crate::llama::client::{FunctionCall, ToolCall};
        let mut s = Session::new(PathBuf::from("/tmp/p"));
        assert!(!s.can_retry(), "nothing to answer");
        s.messages.push(ChatMessage::user("hello"));
        assert!(s.can_retry(), "the request for the user's message failed");
        let reply = |text: &str| ChatMessage {
            role: "assistant".into(),
            content: Some(text.into()),
            ..Default::default()
        };
        s.messages.push(reply("Hi!"));
        assert!(!s.can_retry(), "already answered");
        s.messages.last_mut().unwrap().kind = Some(crate::llama::client::CUT_OFF.into());
        assert!(s.can_retry(), "a cut-off reply isn't sent again");
        s.messages.pop();
        s.messages.push(ChatMessage {
            tool_calls: Some(vec![ToolCall {
                id: "c1".into(),
                kind: "function".into(),
                function: FunctionCall { name: "Read".into(), arguments: "{}".into() },
            }]),
            ..reply("")
        });
        s.messages.push(ChatMessage::tool("c1", "file"));
        assert!(s.can_retry(), "after a tool result");
        // Saved only when there is one.
        assert!(!serde_json::to_string(&s).unwrap().contains("\"error\""));
        s.error = Some("Provider returned error".into());
        let back: Session = serde_json::from_str(&serde_json::to_string(&s).unwrap()).unwrap();
        assert_eq!(back.error.as_deref(), Some("Provider returned error"));
        assert_eq!(s.fork().error, None);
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

    #[test]
    fn list_reads_summaries_and_notices_changes() {
        let dir = tempfile::tempdir().unwrap();
        // Only this test sets the sessions directory.
        unsafe { std::env::set_var("LLAMA_CODE_SESSIONS_DIR", dir.path()) };
        let mut a = Session::new(PathBuf::from("/tmp/p"));
        a.messages.push(ChatMessage::user("first question"));
        a.save().unwrap();
        let mut b = Session::new(PathBuf::from("/tmp/q"));
        b.messages.push(ChatMessage::user("second"));
        b.pinned = true;
        b.save().unwrap();
        std::fs::write(dir.path().join("broken.json"), "{not json").unwrap();
        let l = Session::list();
        assert_eq!(l.len(), 2);
        assert_eq!(l[0].id, b.id, "newest first");
        assert!(l[0].pinned);
        assert_eq!(l[1].title, "first question");
        // A rename is seen on the next listing (the file changed).
        a.title = "Renamed".into();
        a.save_meta().unwrap();
        let l = Session::list();
        assert!(l.iter().any(|s| s.id == a.id && s.title == "Renamed"), "{l:?}");
        Session::delete(&b.id).unwrap();
        assert_eq!(Session::list().len(), 1);
    }
}
