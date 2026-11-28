//! File history: copies of files as they were before the agent's Write and Edit
//! calls, so rewinding a conversation can put the code back too. Each call that
//! changed a file records its copy on its tool result (`ToolOutput::backup`);
//! the copies live in a folder per session (`<sessions>/file-history/<id>`),
//! deleted with the session, copied with a fork, and pruned at launch when their
//! session is gone. Changes made by shell commands aren't covered, nor files in
//! the scratchpad (nothing to restore there).

use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use crate::config::sessions_dir;
use crate::llama::client::ChatMessage;
use crate::tools::{Display, ToolOutput};

/// Files bigger than this aren't copied (rewinding can't restore them).
pub const MAX_BACKUP_BYTES: u64 = 64 * 1024 * 1024;

/// How a file was before a tool call changed it.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct Backup {
    /// The file the call changed (absolute).
    pub path: PathBuf,
    /// Name of the copy of its earlier contents in the session's folder; `None`
    /// when the file didn't exist (restoring deletes it).
    pub copy: Option<String>,
}

/// The folder that holds every session's file history.
pub fn root() -> PathBuf {
    sessions_dir().join("file-history")
}

/// The file history of session `id` (not created here).
pub fn dir(id: &str) -> PathBuf {
    root().join(id)
}

fn valid_id(id: &str) -> bool {
    !id.is_empty() && !id.contains(['/', '\\']) && !id.starts_with('.')
}

/// Record how `path` is now, before a change: `before` is its contents, or
/// `None` if it doesn't exist. `None` when the copy can't be written (the
/// change goes ahead anyway; rewinding just can't undo it).
pub async fn save(dir: &Path, path: &Path, before: Option<&[u8]>) -> Option<Backup> {
    let Some(bytes) = before else {
        return Some(Backup {
            path: path.to_path_buf(),
            copy: None,
        });
    };
    if bytes.len() as u64 > MAX_BACKUP_BYTES {
        return None;
    }
    let name = uuid::Uuid::new_v4().simple().to_string();
    let written = async {
        tokio::fs::create_dir_all(dir).await?;
        tokio::fs::write(dir.join(&name), bytes).await
    };
    match written.await {
        Ok(()) => Some(Backup {
            path: path.to_path_buf(),
            copy: Some(name),
        }),
        Err(e) => {
            eprintln!("file history {}: {e}", dir.display());
            None
        }
    }
}

/// The contents of `path` for [`save`]: `Ok(None)` if nothing is there, an
/// error if it isn't a regular file or is too big to copy.
pub async fn current(path: &Path) -> std::io::Result<Option<Vec<u8>>> {
    match tokio::fs::metadata(path).await {
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
            // A dangling symlink: writing to it creates its target.
            if tokio::fs::symlink_metadata(path).await.is_ok() {
                return Err(std::io::Error::other("dangling symlink"));
            }
            Ok(None)
        }
        Err(e) => Err(e),
        Ok(m) if !m.is_file() => Err(std::io::Error::other("not a regular file")),
        Ok(m) if m.len() > MAX_BACKUP_BYTES => Err(std::io::Error::other("too big")),
        Ok(_) => tokio::fs::read(path).await.map(Some),
    }
}

/// Delete the copy a backup holds (a change that didn't happen after all).
pub fn discard(dir: &Path, backup: &Backup) {
    if let Some(name) = &backup.copy
        && valid_id(name)
    {
        let _ = std::fs::remove_file(dir.join(name));
    }
}

/// The tool calls made in `messages`, in order.
fn call_ids(messages: &[ChatMessage]) -> impl Iterator<Item = &str> {
    messages
        .iter()
        .flat_map(|m| m.tool_calls.iter().flatten().map(|c| c.id.as_str()))
}

/// The backups of the tool calls in `messages`, in order, with those of the
/// calls a subagent made (kept in its Agent call's result) where it ran.
fn backups<'a>(messages: &'a [ChatMessage], results: &'a HashMap<String, ToolOutput>, out: &mut Vec<&'a Backup>) {
    for id in call_ids(messages) {
        let Some(r) = results.get(id) else { continue };
        if let Some(Display::Subagent(sub)) = &r.display {
            backups(&sub.messages, &sub.tool_results, out);
        }
        if let Some(b) = &r.backup {
            out.push(b);
        }
    }
}

/// The files the tool calls in `messages` changed, each with its earliest
/// backup: how it was before the first of those changes.
pub fn first_backups(messages: &[ChatMessage], results: &HashMap<String, ToolOutput>) -> Vec<Backup> {
    let mut all = Vec::new();
    backups(messages, results, &mut all);
    let mut seen = HashSet::new();
    all.into_iter()
        .filter(|b| seen.insert(b.path.clone()))
        .cloned()
        .collect()
}

/// Whether `backup.path` is still as the backup recorded it.
fn unchanged(dir: &Path, backup: &Backup) -> bool {
    match &backup.copy {
        None => std::fs::symlink_metadata(&backup.path).is_err(),
        Some(name) => match (std::fs::read(&backup.path), std::fs::read(dir.join(name))) {
            (Ok(now), Ok(then)) => now == then,
            _ => false,
        },
    }
}

/// Of `backups`, the ones whose file differs now from how it was (restoring
/// the rest would change nothing). A backup whose copy is missing is left out.
pub fn changed(dir: &Path, backups: Vec<Backup>) -> Vec<Backup> {
    backups
        .into_iter()
        .filter(|b| b.copy.as_ref().is_none_or(|n| dir.join(n).is_file()))
        .filter(|b| !unchanged(dir, b))
        .collect()
}

/// Put the files back as the backups recorded them: write the copies, delete
/// files that didn't exist. Returns a line for each file that couldn't be.
pub fn restore(dir: &Path, backups: &[Backup]) -> Vec<String> {
    let mut failed = Vec::new();
    for b in backups {
        let res = match &b.copy {
            None => match std::fs::remove_file(&b.path) {
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(()),
                r => r,
            },
            Some(name) => std::fs::read(dir.join(name)).and_then(|bytes| {
                if let Some(parent) = b.path.parent() {
                    std::fs::create_dir_all(parent)?;
                }
                std::fs::write(&b.path, bytes)
            }),
        };
        if let Err(e) = res {
            failed.push(format!("{}: {e}", b.path.display()));
        }
    }
    failed
}

/// Delete the copies held by the results of the tool calls in `messages`
/// (messages taken out of the conversation).
pub fn forget(dir: &Path, messages: &[ChatMessage], results: &HashMap<String, ToolOutput>) {
    let mut all = Vec::new();
    backups(messages, results, &mut all);
    for b in all {
        discard(dir, b);
    }
}

/// Give session `to` (a fork of `from`) its own copies. Copies never change
/// once written, so hard links do where they can.
pub fn copy_all(from: &str, to: &str) {
    if !valid_id(from) || !valid_id(to) {
        return;
    }
    let Ok(entries) = std::fs::read_dir(dir(from)) else {
        return;
    };
    let target = dir(to);
    if let Err(e) = std::fs::create_dir_all(&target) {
        eprintln!("file history {}: {e}", target.display());
        return;
    }
    for e in entries.flatten() {
        let dest = target.join(e.file_name());
        if std::fs::hard_link(e.path(), &dest).is_err() {
            let _ = std::fs::copy(e.path(), &dest);
        }
    }
}

/// Delete session `id`'s file history.
pub fn remove(id: &str) {
    if valid_id(id) {
        let _ = std::fs::remove_dir_all(dir(id));
    }
}

/// Delete the file histories whose session is gone. Run at start, before any run.
pub fn prune() {
    crate::scratch::prune_orphans(&root());
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::llama::client::{FunctionCall, ToolCall};

    fn call(id: &str) -> ChatMessage {
        ChatMessage {
            role: "assistant".into(),
            tool_calls: Some(vec![ToolCall {
                id: id.into(),
                kind: "function".into(),
                function: FunctionCall {
                    name: "Edit".into(),
                    arguments: "{}".into(),
                },
            }]),
            ..Default::default()
        }
    }

    fn result(backup: Option<Backup>) -> ToolOutput {
        let mut out = ToolOutput::ok("ok");
        out.backup = backup;
        out
    }

    #[tokio::test]
    async fn restores_the_files_as_they_were_before_the_first_change() {
        let tmp = tempfile::tempdir().unwrap();
        let hist = tmp.path().join("history");
        let a = tmp.path().join("a.txt");
        let new = tmp.path().join("sub/new.txt");
        std::fs::write(&a, "one").unwrap();

        // Two changes to a.txt and a new file, then a change made by hand.
        let b1 = save(&hist, &a, Some(b"one")).await.unwrap();
        std::fs::write(&a, "two").unwrap();
        let b2 = save(&hist, &a, Some(b"two")).await.unwrap();
        std::fs::write(&a, "three").unwrap();
        let b3 = save(&hist, &new, None).await.unwrap();
        std::fs::create_dir_all(new.parent().unwrap()).unwrap();
        std::fs::write(&new, "made").unwrap();

        let messages = vec![
            ChatMessage::user("change things"),
            call("c1"),
            ChatMessage::tool("c1", "ok"),
            call("c2"),
            ChatMessage::tool("c2", "ok"),
            call("c3"),
            ChatMessage::tool("c3", "ok"),
            call("bash"),
            ChatMessage::tool("bash", "ok"),
        ];
        let results: HashMap<String, ToolOutput> = [
            ("c1", result(Some(b1.clone()))),
            ("c2", result(Some(b2.clone()))),
            ("c3", result(Some(b3.clone()))),
            ("bash", result(None)),
        ]
        .into_iter()
        .map(|(k, v)| (k.to_string(), v))
        .collect();

        let first = first_backups(&messages, &results);
        assert_eq!(first, vec![b1.clone(), b3.clone()], "earliest backup per file");
        // From the second change on, a.txt goes back to "two".
        assert_eq!(first_backups(&messages[3..], &results), vec![b2.clone(), b3.clone()]);

        assert_eq!(changed(&hist, first.clone()).len(), 2);
        assert!(restore(&hist, &first).is_empty());
        assert_eq!(std::fs::read_to_string(&a).unwrap(), "one");
        assert!(!new.exists(), "a file the agent created is deleted");
        assert!(changed(&hist, first.clone()).is_empty(), "nothing left to restore");

        forget(&hist, &messages, &results);
        assert_eq!(std::fs::read_dir(&hist).unwrap().count(), 0, "copies deleted");
    }

    #[tokio::test]
    async fn a_subagents_changes_are_restored_too() {
        let tmp = tempfile::tempdir().unwrap();
        let hist = tmp.path().join("history");
        let a = tmp.path().join("a.txt");
        std::fs::write(&a, "one").unwrap();
        let b1 = save(&hist, &a, Some(b"one")).await.unwrap();
        std::fs::write(&a, "two").unwrap();
        // The subagent changed a.txt again, inside its Agent call's result.
        let b2 = save(&hist, &a, Some(b"two")).await.unwrap();
        std::fs::write(&a, "three").unwrap();
        let mut agent = ToolOutput::ok("report");
        agent.display = Some(Display::Subagent(Box::new(crate::tools::SubagentRun {
            agent: crate::tools::subagent::SubKind::General,
            description: "Change a".into(),
            messages: vec![ChatMessage::user("brief"), call("s1"), ChatMessage::tool("s1", "ok")],
            tool_results: [("s1".to_string(), result(Some(b2.clone())))].into_iter().collect(),
            compactions: Vec::new(),
            tokens: 0,
            elapsed_ms: 0,
        })));
        let messages = vec![
            ChatMessage::user("one"),
            call("c1"),
            ChatMessage::tool("c1", "ok"),
            ChatMessage::user("two"),
            call("agent"),
            ChatMessage::tool("agent", "report"),
        ];
        let results: HashMap<String, ToolOutput> =
            [("c1".to_string(), result(Some(b1.clone()))), ("agent".to_string(), agent)].into_iter().collect();
        assert_eq!(first_backups(&messages, &results), vec![b1]);
        // Rewinding to the second message restores what the subagent changed.
        let since = first_backups(&messages[3..], &results);
        assert_eq!(since, vec![b2]);
        assert!(restore(&hist, &since).is_empty());
        assert_eq!(std::fs::read_to_string(&a).unwrap(), "two");
        forget(&hist, &messages[3..], &results);
        assert_eq!(std::fs::read_dir(&hist).unwrap().count(), 1, "only the first copy is left");
    }

    #[tokio::test]
    async fn files_back_as_they_were_need_no_restoring() {
        let tmp = tempfile::tempdir().unwrap();
        let hist = tmp.path().join("history");
        let a = tmp.path().join("a.txt");
        std::fs::write(&a, "same").unwrap();
        let b = save(&hist, &a, Some(b"same")).await.unwrap();
        assert!(changed(&hist, vec![b.clone()]).is_empty());
        std::fs::write(&a, "different").unwrap();
        assert_eq!(changed(&hist, vec![b.clone()]), vec![b.clone()]);
        // A copy that went missing can't be restored, so it isn't offered.
        discard(&hist, &b);
        assert!(changed(&hist, vec![b]).is_empty());
        // A file that didn't exist and still doesn't.
        let gone = Backup { path: tmp.path().join("gone.txt"), copy: None };
        assert!(changed(&hist, vec![gone]).is_empty());
    }

    #[tokio::test]
    async fn current_contents_for_backups() {
        let tmp = tempfile::tempdir().unwrap();
        let f = tmp.path().join("f.txt");
        assert_eq!(current(&f).await.unwrap(), None, "missing file");
        std::fs::write(&f, "x").unwrap();
        assert_eq!(current(&f).await.unwrap(), Some(b"x".to_vec()));
        assert!(current(tmp.path()).await.is_err(), "a folder");
        std::os::unix::fs::symlink(tmp.path().join("nowhere"), tmp.path().join("link")).unwrap();
        assert!(current(&tmp.path().join("link")).await.is_err(), "dangling link");
    }
}
