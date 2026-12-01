//! Changes pane: git working-tree diff (or this session's edits outside git).

use std::path::Path;
use std::process::Stdio;

use dioxus::prelude::*;
use tokio::process::Command;

use super::PaneHeader;
use crate::tools::Display;
use crate::ui::diffview::{DiffBlock, parse_unified, stats};
use crate::ui::icons::Icon;
use crate::ui::state::use_app;

#[derive(Debug, Clone, PartialEq)]
pub struct FileDiff {
    pub path: String,
    pub diff: String,
    pub added: usize,
    pub removed: usize,
    pub status: &'static str,
}

async fn git(project: &Path, args: &[&str]) -> Option<String> {
    let out = Command::new("git")
        .arg("-C")
        .arg(project)
        .args(args)
        .stdin(Stdio::null())
        .output()
        .await
        .ok()?;
    out.status
        .success()
        .then(|| String::from_utf8_lossy(&out.stdout).to_string())
}

pub async fn git_branch(project: &Path) -> Option<String> {
    git(project, &["rev-parse", "--abbrev-ref", "HEAD"])
        .await
        .map(|s| s.trim().to_string())
}

/// The branch checked out in `project` and its local branches, or None outside
/// a git repository. A scratchpad ("No folder") is never treated as one, even
/// when the sessions folder sits inside a repository.
pub async fn git_branches(project: &Path) -> Option<(String, Vec<String>)> {
    if crate::scratch::is_no_folder(project) {
        return None;
    }
    // Works before the first commit too; empty while HEAD is detached.
    let current = match git(project, &["branch", "--show-current"]).await?.trim() {
        "" => git(project, &["rev-parse", "--short", "HEAD"]).await?.trim().to_string(),
        b => b.to_string(),
    };
    let list = git(project, &["branch", "--format=%(refname:short)"]).await?;
    let mut branches: Vec<String> = list
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty() && !l.starts_with('('))
        .map(String::from)
        .collect();
    if branches.is_empty() {
        // A repository with no commits yet still has its branch name.
        branches.push(current.clone());
    }
    Some((current, branches))
}

/// Check out `branch` in `project`; git's own message when it refuses (changes
/// that would be overwritten, for one).
pub async fn git_switch(project: &Path, branch: &str) -> Result<(), String> {
    let out = Command::new("git")
        .arg("-C")
        .arg(project)
        .args(["switch", "--", branch])
        .stdin(Stdio::null())
        .output()
        .await
        .map_err(|e| e.to_string())?;
    if out.status.success() {
        return Ok(());
    }
    let err = String::from_utf8_lossy(&out.stderr);
    let msg = err
        .lines()
        .map(|l| l.trim().trim_start_matches("error:").trim_start_matches("fatal:").trim())
        .filter(|l| !l.is_empty() && !l.starts_with("hint:"))
        .collect::<Vec<_>>()
        .join(" ");
    Err(if msg.is_empty() { "git switch failed".into() } else { msg })
}

/// Split a multi-file `git diff` into per-file diffs.
pub fn split_git_diff(text: &str) -> Vec<FileDiff> {
    let mut out = Vec::new();
    let mut cur: Option<(String, String, &'static str)> = None;
    let flush = |cur: &mut Option<(String, String, &'static str)>, out: &mut Vec<FileDiff>| {
        if let Some((path, diff, status)) = cur.take() {
            let (a, d) = stats(&parse_unified(&diff));
            out.push(FileDiff {
                path,
                diff,
                added: a,
                removed: d,
                status,
            });
        }
    };
    for line in text.lines() {
        if let Some(rest) = line.strip_prefix("diff --git ") {
            flush(&mut cur, &mut out);
            let path = rest.rsplit(" b/").next().unwrap_or(rest).to_string();
            cur = Some((path, String::new(), "M"));
            continue;
        }
        if let Some(c) = cur.as_mut() {
            if line.starts_with("new file") {
                c.2 = "A";
            } else if line.starts_with("deleted file") {
                c.2 = "D";
            }
            c.1.push_str(line);
            c.1.push('\n');
        }
    }
    flush(&mut cur, &mut out);
    out
}

/// Working-tree changes vs HEAD, including untracked files. None if not a git repo.
pub async fn git_changes(project: &Path) -> Option<Vec<FileDiff>> {
    git(project, &["rev-parse", "--is-inside-work-tree"]).await?;
    let tracked = match git(project, &["diff", "HEAD", "--no-color", "--no-ext-diff"]).await {
        Some(t) => t,
        None => git(project, &["diff", "--no-color", "--no-ext-diff"])
            .await
            .unwrap_or_default(),
    };
    let mut files = split_git_diff(&tracked);
    let untracked = git(project, &["ls-files", "--others", "--exclude-standard"])
        .await
        .unwrap_or_default();
    for rel in untracked.lines().filter(|l| !l.is_empty()).take(200) {
        let path = project.join(rel);
        // Big or binary new files would only flood the pane (and the UI).
        let small = std::fs::metadata(&path).is_ok_and(|m| m.len() <= 1_000_000);
        let content = small
            .then(|| std::fs::read(&path).ok())
            .flatten()
            .filter(|b| !b.iter().take(8192).any(|&c| c == 0))
            .map(|b| String::from_utf8_lossy(&b).to_string());
        let Some(content) = content else {
            files.push(FileDiff {
                path: rel.to_string(),
                diff: String::new(),
                added: 0,
                removed: 0,
                status: "A",
            });
            continue;
        };
        let diff = crate::tools::fs::unified_diff(rel, "", &content);
        let (a, d) = stats(&parse_unified(&diff));
        files.push(FileDiff {
            path: rel.to_string(),
            diff,
            added: a,
            removed: d,
            status: "A",
        });
    }
    Some(files)
}

/// The edits made by the tool calls in `messages`, in order, with those a
/// subagent made (kept in its Agent call's result).
fn edits_in(
    messages: &[crate::llama::client::ChatMessage],
    results: &std::collections::HashMap<String, crate::tools::ToolOutput>,
    out: &mut Vec<FileDiff>,
) {
    for c in messages.iter().flat_map(|m| m.tool_calls.iter().flatten()) {
        match results.get(&c.id).and_then(|r| r.display.as_ref()) {
            Some(Display::Diff { path, diff }) => {
                let (a, d) = stats(&parse_unified(diff));
                out.push(FileDiff {
                    path: path.clone(),
                    diff: diff.clone(),
                    added: a,
                    removed: d,
                    status: "M",
                });
            }
            Some(Display::Subagent(sub)) => edits_in(&sub.messages, &sub.tool_results, out),
            _ => {}
        }
    }
}

#[component]
pub fn DiffPane(wide: bool, on_expand: EventHandler<MouseEvent>) -> Element {
    let app = use_app();
    let dark = app.config.read().theme != "light";
    let mut rev = use_signal(|| 0u64);
    // Edits the agent made in this session (shown when the project isn't a git repo).
    let session_edits = use_memo(move || {
        let s = app.session.read();
        let mut v = Vec::new();
        edits_in(&s.messages, &s.tool_results, &mut v);
        v
    });
    // What the git query depends on, so other session updates don't re-run it.
    let msg_count = use_memo(move || app.session.read().messages.len());
    let project = use_memo(move || app.session.read().project.clone());
    let data = use_resource(move || {
        let _ = rev.read();
        // Re-run when the conversation changes (new edits) or the project switches.
        let _ = msg_count();
        let p = project();
        async move {
            tokio::spawn(async move {
                let branch = git_branch(&p).await;
                let changes = git_changes(&p).await;
                (branch, changes)
            })
            .await
            .unwrap_or((None, None))
        }
    });
    let focus = app.diff_focus.read().clone();
    // The focus is for this visit: next time the pane opens, every file shows.
    use_drop(move || {
        let mut f = app.diff_focus;
        f.set(None);
    });
    let (branch, files, is_git) = match data.read().clone() {
        Some((b, Some(f))) => (b, f, true),
        Some((_, None)) => (None, session_edits(), false),
        None => (None, Vec::new(), true),
    };
    let loading = data.read().is_none();
    let title = if is_git {
        rsx! { span { "{branch.clone().unwrap_or_else(|| \"HEAD\".into())}" } span { class: "muted", " → " } span { "working tree" } }
    } else {
        rsx! { span { "Session changes" } }
    };
    rsx! {
        PaneHeader { title, wide, on_expand,
            actions: rsx! { button { class: "tb-btn small", title: "Refresh", onclick: move |_| *rev.write() += 1, Icon { name: "refresh", size: 16 } } },
        }
        div { class: "pane-body diff-body",
            if loading {
                div { class: "pane-empty", "Loading…" }
            } else if files.is_empty() {
                div { class: "pane-empty", "No changes to show" }
            } else {
                for f in files.into_iter() {
                    DiffFile { key: "{f.path}", open: focus.as_deref().is_none_or(|x| x == f.path || f.path.ends_with(x)), file: f, dark }
                }
            }
        }
    }
}

#[component]
fn DiffFile(file: FileDiff, open: bool, dark: bool) -> Element {
    let mut is_open = use_signal(move || open);
    // Clicking an edit chip for this file (while the pane is open) expands it.
    use_effect(use_reactive!(|open| is_open.set(open)));
    rsx! {
        div { class: "diff-file",
            button { class: "diff-file-head", onclick: move |_| is_open.set(!is_open()),
                Icon { name: if is_open() { "chevron-down" } else { "chevron-right" }, size: 14 }
                span { class: "status-{file.status}", "{file.status}" }
                span { class: "ellipsis", "{file.path}" }
                span { class: "plus", "+{file.added}" }
                span { class: "minus", "-{file.removed}" }
            }
            if is_open() {
                DiffBlock { diff: file.diff.clone(), path: file.path.clone(), dark, max_height: 100000 }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn splits_multi_file_diff() {
        let t = "diff --git a/a.rs b/a.rs\nindex 1..2 100644\n--- a/a.rs\n+++ b/a.rs\n@@ -1 +1 @@\n-x\n+y\ndiff --git a/b.rs b/b.rs\nnew file mode 100644\n--- /dev/null\n+++ b/b.rs\n@@ -0,0 +1,2 @@\n+1\n+2\n";
        let f = split_git_diff(t);
        assert_eq!(f.len(), 2);
        assert_eq!(f[0].path, "a.rs");
        assert_eq!((f[0].added, f[0].removed), (1, 1));
        assert_eq!(f[1].status, "A");
        assert_eq!(f[1].added, 2);
    }
}
