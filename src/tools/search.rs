//! Glob and Grep tools (gitignore-aware).

use std::path::{Path, PathBuf};
use std::time::SystemTime;

use globset::{GlobBuilder, GlobMatcher};
use serde_json::Value;

use super::{ToolContext, ToolOutput};

const MAX_GLOB_RESULTS: usize = 200;
const MAX_GREP_FILE_BYTES: u64 = 2 * 1024 * 1024;

fn walker(root: &Path) -> ignore::Walk {
    ignore::WalkBuilder::new(root)
        .hidden(false)
        .git_ignore(true)
        .git_global(true)
        .git_exclude(true)
        .require_git(false)
        .filter_entry(|e| e.file_name() != ".git")
        .build()
}

fn matcher(pattern: &str) -> Result<GlobMatcher, globset::Error> {
    // `*` stays within one directory (`src/*.rs` is not `src/a/b.rs`); `**` crosses them.
    Ok(GlobBuilder::new(pattern)
        .literal_separator(true)
        .build()?
        .compile_matcher())
}

/// A glob relative to `root`: drops a leading `./`, and the root itself from an
/// absolute pattern under it (`/abs/proj/src/*.rs` → `src/*.rs`).
fn relative_pattern(pattern: &str, root: &Path) -> String {
    let mut p = pattern.trim();
    while let Some(rest) = p.strip_prefix("./") {
        p = rest;
    }
    if p.starts_with('/') {
        let root = root.to_string_lossy();
        let root = root.trim_end_matches('/');
        if let Some(rest) = p.strip_prefix(root).and_then(|r| r.strip_prefix('/')) {
            return rest.to_string();
        }
    }
    p.to_string()
}

/// Does `path` (under `root`) match: its relative path, or for a pattern without a
/// slash, its file name anywhere.
fn glob_hit(m: &GlobMatcher, by_name: bool, root: &Path, path: &Path) -> bool {
    let rel = path.strip_prefix(root).unwrap_or(path);
    m.is_match(rel) || (by_name && path.file_name().is_some_and(|n| m.is_match(n)))
}

fn search_root(args: &Value, ctx: &ToolContext) -> PathBuf {
    match args
        .get("path")
        .and_then(|v| v.as_str())
        .filter(|s| !s.is_empty())
    {
        Some(p) => ctx.resolve(p),
        None => ctx.project.clone(),
    }
}

pub async fn glob(args: &Value, ctx: &ToolContext) -> ToolOutput {
    let Some(pattern) = args.get("pattern").and_then(|v| v.as_str()) else {
        return ToolOutput::err("Missing `pattern`");
    };
    let root = search_root(args, ctx);
    let pattern = relative_pattern(pattern, &root);
    let ctx2 = ctx.clone();
    tokio::task::spawn_blocking(move || {
        // Patterns without a slash match file names anywhere (like `*.rs`).
        let m = match matcher(&pattern) {
            Ok(m) => m,
            Err(e) => return ToolOutput::err(format!("Invalid glob: {e}")),
        };
        let match_name = !pattern.contains('/');
        let mut hits: Vec<(SystemTime, PathBuf)> = Vec::new();
        for entry in walker(&root).flatten() {
            if ctx2.cancel.is_cancelled() {
                return ToolOutput::err("Search interrupted by the user");
            }
            if !entry.file_type().map(|t| t.is_file()).unwrap_or(false) {
                continue;
            }
            if glob_hit(&m, match_name, &root, entry.path()) {
                let mtime = entry
                    .metadata()
                    .ok()
                    .and_then(|md| md.modified().ok())
                    .unwrap_or(SystemTime::UNIX_EPOCH);
                hits.push((mtime, entry.path().to_path_buf()));
            }
        }
        hits.sort_by_key(|h| std::cmp::Reverse(h.0));
        if hits.is_empty() {
            return ToolOutput::ok("No files found");
        }
        let total = hits.len();
        let mut out: Vec<String> = hits
            .into_iter()
            .take(MAX_GLOB_RESULTS)
            .map(|(_, p)| ctx2.display_path(&p))
            .collect();
        if total > MAX_GLOB_RESULTS {
            out.push(format!(
                "... {} more (narrow the pattern)",
                total - MAX_GLOB_RESULTS
            ));
        }
        ToolOutput::ok(out.join("\n"))
    })
    .await
    .unwrap_or_else(|e| ToolOutput::err(format!("glob failed: {e}")))
}

/// Longest line Grep prints; longer ones (minified code, logs) are cut.
const MAX_LINE_CHARS: usize = 400;
/// Lines of `content` output before Grep stops.
const MAX_CONTENT_LINES: usize = 1000;
/// Files listed by `files_with_matches` / `count` before Grep stops.
const MAX_FILES: usize = 500;

fn clip_line(line: &str) -> std::borrow::Cow<'_, str> {
    match line.char_indices().nth(MAX_LINE_CHARS) {
        Some((i, _)) => format!("{}… [line cut]", &line[..i]).into(),
        None => line.into(),
    }
}

pub async fn grep(args: &Value, ctx: &ToolContext) -> ToolOutput {
    let Some(pattern) = args.get("pattern").and_then(|v| v.as_str()) else {
        return ToolOutput::err("Missing `pattern`");
    };
    let ci = args
        .get("case_insensitive")
        .and_then(|v| v.as_bool())
        .unwrap_or(false);
    let re = match regex::RegexBuilder::new(pattern)
        .case_insensitive(ci)
        .build()
    {
        Ok(r) => r,
        Err(e) => return ToolOutput::err(format!("Invalid regex: {e}")),
    };
    let mode = args
        .get("output_mode")
        .and_then(|v| v.as_str())
        .unwrap_or("files_with_matches")
        .to_string();
    let context = args.get("context").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
    let root = search_root(args, ctx);
    let file_glob = match args
        .get("glob")
        .and_then(|v| v.as_str())
        .filter(|s| !s.is_empty())
    {
        Some(g) => {
            let g = relative_pattern(g, &root);
            match matcher(&g) {
                Ok(m) => Some((m, !g.contains('/'))),
                Err(e) => return ToolOutput::err(format!("Invalid glob: {e}")),
            }
        }
        None => None,
    };
    let ctx2 = ctx.clone();

    tokio::task::spawn_blocking(move || {
        // Files are searched as the walk finds them (no full listing first).
        let files: Box<dyn Iterator<Item = PathBuf>> = if root.is_file() {
            Box::new(std::iter::once(root.clone()))
        } else {
            let root2 = root.clone();
            Box::new(
                walker(&root)
                    .flatten()
                    .filter(|e| e.file_type().map(|t| t.is_file()).unwrap_or(false))
                    .filter(move |e| match &file_glob {
                        None => true,
                        Some((m, by_name)) => glob_hit(m, *by_name, &root2, e.path()),
                    })
                    .map(|e| e.into_path()),
            )
        };

        let mut out = Vec::new();
        let mut matched_files = 0usize;
        let mut lines_out = 0usize;
        'files: for f in files {
            if ctx2.cancel.is_cancelled() {
                return ToolOutput::err("Search interrupted by the user");
            }
            if f.metadata()
                .map(|m| m.len() > MAX_GREP_FILE_BYTES)
                .unwrap_or(true)
            {
                continue;
            }
            let Ok(bytes) = std::fs::read(&f) else {
                continue;
            };
            if bytes.iter().take(8192).any(|&b| b == 0) {
                continue;
            }
            let text = String::from_utf8_lossy(&bytes);
            let shown = ctx2.display_path(&f);
            match mode.as_str() {
                "count" => {
                    let n = text.lines().filter(|l| re.is_match(l)).count();
                    if n > 0 {
                        matched_files += 1;
                        out.push(format!("{shown}:{n}"));
                    }
                }
                "content" => {
                    let lines: Vec<&str> = text.lines().collect();
                    let hits = lines
                        .iter()
                        .enumerate()
                        .filter(|(_, l)| re.is_match(l))
                        .map(|(i, _)| i);
                    let mut last_printed: Option<usize> = None;
                    for h in hits {
                        let start = h.saturating_sub(context);
                        let end = h.saturating_add(context).min(lines.len() - 1);
                        if let Some(lp) = last_printed
                            && start > lp + 1
                        {
                            out.push("--".into());
                        }
                        for (i, line) in lines.iter().enumerate().take(end + 1).skip(start) {
                            if last_printed.is_some_and(|lp| i <= lp) {
                                continue;
                            }
                            let sep = if i == h { ':' } else { '-' };
                            out.push(format!("{shown}{sep}{}{sep}{}", i + 1, clip_line(line)));
                            last_printed = Some(i);
                            lines_out += 1;
                            if lines_out >= MAX_CONTENT_LINES {
                                out.push("... output limit reached; narrow the search".into());
                                break 'files;
                            }
                        }
                    }
                    if last_printed.is_some() {
                        matched_files += 1;
                    }
                }
                _ => {
                    // One matching line is enough.
                    if text.lines().any(|l| re.is_match(l)) {
                        matched_files += 1;
                        out.push(shown);
                    }
                }
            }
            if mode != "content" && matched_files >= MAX_FILES {
                out.push("... more files match; narrow the search".into());
                break;
            }
        }
        if out.is_empty() {
            ToolOutput::ok("No matches found")
        } else {
            ToolOutput::ok(out.join("\n"))
        }
    })
    .await
    .unwrap_or_else(|e| ToolOutput::err(format!("grep failed: {e}")))
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn setup() -> (tempfile::TempDir, ToolContext) {
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path();
        std::fs::create_dir_all(p.join("src")).unwrap();
        std::fs::create_dir_all(p.join("target")).unwrap();
        std::fs::write(p.join(".gitignore"), "target/\n").unwrap();
        std::fs::write(
            p.join("src/main.rs"),
            "fn main() {\n    println!(\"hello\");\n}\n",
        )
        .unwrap();
        std::fs::write(p.join("src/lib.rs"), "pub fn hello() {}\n").unwrap();
        std::fs::write(p.join("target/out.rs"), "fn hello() {}\n").unwrap();
        let ctx = ToolContext::new(p.to_path_buf());
        (dir, ctx)
    }

    #[tokio::test]
    async fn glob_respects_gitignore() {
        let (_d, ctx) = setup();
        let out = glob(&json!({"pattern":"**/*.rs"}), &ctx).await;
        assert!(out.content.contains("src/main.rs"));
        assert!(!out.content.contains("target/out.rs"));
        let out = glob(&json!({"pattern":"*.rs"}), &ctx).await;
        assert!(out.content.contains("src/lib.rs"));
    }

    #[tokio::test]
    async fn grep_modes() {
        let (_d, ctx) = setup();
        let out = grep(&json!({"pattern":"hello"}), &ctx).await;
        assert!(out.content.contains("src/main.rs") && out.content.contains("src/lib.rs"));
        assert!(!out.content.contains("target"));
        let out = grep(&json!({"pattern":"println","output_mode":"content"}), &ctx).await;
        assert_eq!(out.content, "src/main.rs:2:    println!(\"hello\");");
        let out = grep(&json!({"pattern":"HELLO","case_insensitive":true,"output_mode":"count","glob":"main.rs"}), &ctx).await;
        assert_eq!(out.content, "src/main.rs:1");
    }

    #[tokio::test]
    async fn grep_huge_context_does_not_overflow() {
        let (_d, ctx) = setup();
        let out = grep(
            &json!({"pattern":"println","output_mode":"content","context":u64::MAX,"glob":"main.rs"}),
            &ctx,
        )
        .await;
        assert!(!out.is_error, "{}", out.content);
        assert!(out.content.contains("src/main.rs:2:"), "{}", out.content);
        assert!(out.content.contains("src/main.rs-3-}"), "{}", out.content);
    }

    #[tokio::test]
    async fn glob_paths_relative_absolute_and_single_level() {
        let (d, ctx) = setup();
        std::fs::create_dir_all(d.path().join("src/deep")).unwrap();
        std::fs::write(d.path().join("src/deep/x.rs"), "").unwrap();
        let out = glob(&json!({"pattern":"./src/*.rs"}), &ctx).await;
        assert!(out.content.contains("src/main.rs"), "{}", out.content);
        assert!(!out.content.contains("deep"), "`*` stays in one directory: {}", out.content);
        let abs = format!("{}/src/**/*.rs", d.path().display());
        let out = glob(&json!({"pattern": abs}), &ctx).await;
        assert!(out.content.contains("src/deep/x.rs") && out.content.contains("src/lib.rs"), "{}", out.content);
    }

    #[tokio::test]
    async fn grep_cuts_long_lines_and_stops_at_the_limit() {
        let (d, ctx) = setup();
        let long = "x".repeat(5000);
        let many: String = (0..3000).map(|i| format!("match {i}\n")).collect();
        std::fs::write(d.path().join("min.js"), format!("{long}match{long}\n")).unwrap();
        std::fs::write(d.path().join("log.txt"), many).unwrap();
        let out = grep(&json!({"pattern":"match","output_mode":"content","glob":"min.js"}), &ctx).await;
        assert!(out.content.contains("[line cut]") && out.content.len() < 1000, "{}", out.content.len());
        let out = grep(&json!({"pattern":"match","output_mode":"content","glob":"log.txt"}), &ctx).await;
        assert_eq!(out.content.lines().count(), MAX_CONTENT_LINES + 1);
        assert!(out.content.ends_with("narrow the search"));
    }

    #[tokio::test]
    async fn search_stops_when_cancelled() {
        let (_d, ctx) = setup();
        ctx.cancel.cancel();
        assert!(grep(&json!({"pattern":"hello"}), &ctx).await.is_error);
        assert!(glob(&json!({"pattern":"*.rs"}), &ctx).await.is_error);
    }
}
