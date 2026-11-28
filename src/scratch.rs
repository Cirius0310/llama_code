//! Scratchpad: a folder per session for the model's temporary files (scripts it
//! writes to try something, intermediate output, screenshots), so they stay out
//! of the project. The system prompt names it, Write and Edit inside it never ask
//! for permission (`permissions::decide_call`), and it is deleted with its
//! session. It lives next to the sessions, so it follows `LLAMA_CODE_SESSIONS_DIR`.

use std::path::{Component, Path, PathBuf};

use crate::config::sessions_dir;

/// The folder that holds every session's scratchpad.
pub fn root() -> PathBuf {
    sessions_dir().join("scratch")
}

/// The scratchpad of session `id` (not created here).
pub fn dir(id: &str) -> PathBuf {
    root().join(id)
}

/// Create session `id`'s scratchpad if it isn't there yet.
pub fn ensure(id: &str) -> PathBuf {
    let d = dir(id);
    if let Err(e) = std::fs::create_dir_all(&d) {
        eprintln!("scratchpad {}: {e}", d.display());
    }
    d
}

/// Delete session `id`'s scratchpad and everything in it.
pub fn remove(id: &str) {
    if id.is_empty() || id.contains(['/', '\\']) || id.starts_with('.') {
        return;
    }
    let _ = std::fs::remove_dir_all(dir(id));
}

/// Delete the scratchpads whose session is gone (deleted while the folder
/// couldn't be removed, or never saved). Run at start, before any run.
pub fn prune() {
    prune_orphans(&root());
}

/// Delete the folders in `root` (named after sessions) whose session is gone.
pub fn prune_orphans(root: &Path) {
    let Ok(entries) = std::fs::read_dir(root) else {
        return;
    };
    let sessions = sessions_dir();
    for e in entries.flatten() {
        let name = e.file_name().to_string_lossy().to_string();
        if !sessions.join(format!("{name}.json")).exists() {
            let _ = std::fs::remove_dir_all(e.path());
        }
    }
}

/// Whether writing to `path` stays inside `dir`: no `..`, and with symlinks
/// resolved (a link in the scratchpad must not let a write reach the project).
/// `path` must be absolute.
pub fn contains(dir: &Path, path: &Path) -> bool {
    if !path.is_absolute() || path.components().any(|c| c == Component::ParentDir) {
        return false;
    }
    let Ok(dir) = dir.canonicalize() else {
        return false;
    };
    // Walk up to the deepest part of the path that exists, resolve it, and put
    // the parts that don't exist yet back on.
    let mut existing = path;
    let mut missing = Vec::new();
    loop {
        if let Ok(real) = existing.canonicalize() {
            let full = missing.iter().rev().fold(real, |p, c| p.join(c));
            return full.starts_with(&dir) && full != dir;
        }
        // A dangling symlink: writing to it would create its target, wherever
        // that is.
        if existing.symlink_metadata().is_ok() {
            return false;
        }
        match (existing.parent(), existing.file_name()) {
            (Some(parent), Some(name)) => {
                missing.push(name.to_os_string());
                existing = parent;
            }
            _ => return false,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn contains_resolves_links_and_refuses_dot_dot() {
        let tmp = tempfile::tempdir().unwrap();
        let scratch = tmp.path().join("scratch");
        let project = tmp.path().join("project");
        std::fs::create_dir_all(&scratch).unwrap();
        std::fs::create_dir_all(&project).unwrap();

        assert!(contains(&scratch, &scratch.join("probe.py")));
        assert!(contains(&scratch, &scratch.join("new/deeper/out.txt")), "folders that don't exist yet");
        assert!(contains(&scratch, &scratch.join("./x.txt")));
        assert!(!contains(&scratch, &scratch), "the folder itself is no file");
        assert!(!contains(&scratch, &project.join("main.rs")));
        assert!(!contains(&scratch, &scratch.join("../project/main.rs")));
        assert!(!contains(&scratch, &scratch.join("sub/../x.txt")), "no `..` at all");
        assert!(!contains(&scratch, Path::new("relative/x.txt")));
        assert!(!contains(&tmp.path().join("missing"), &tmp.path().join("missing/x")));

        // A link to the project, a link to a file there, and a dangling link
        // whose target would be created in the project.
        std::os::unix::fs::symlink(&project, scratch.join("proj")).unwrap();
        std::fs::write(project.join("lib.rs"), "").unwrap();
        std::os::unix::fs::symlink(project.join("lib.rs"), scratch.join("lib.rs")).unwrap();
        std::os::unix::fs::symlink(project.join("new.rs"), scratch.join("new.rs")).unwrap();
        assert!(!contains(&scratch, &scratch.join("proj/main.rs")));
        assert!(!contains(&scratch, &scratch.join("proj/sub/main.rs")));
        assert!(!contains(&scratch, &scratch.join("lib.rs")));
        assert!(!contains(&scratch, &scratch.join("new.rs")));

        // The scratchpad reached through a link is still the scratchpad.
        std::os::unix::fs::symlink(&scratch, tmp.path().join("alias")).unwrap();
        assert!(contains(&scratch, &tmp.path().join("alias/x.txt")));
    }
}
