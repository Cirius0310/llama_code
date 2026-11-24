//! Read, Write, Edit and LS tools.

use serde_json::Value;
use similar::TextDiff;

use super::{Display, ToolContext, ToolOutput};

const DEFAULT_LIMIT: usize = 2000;
const MAX_LINE_CHARS: usize = 2000;

fn arg_str<'a>(args: &'a Value, key: &str) -> Option<&'a str> {
    args.get(key).and_then(|v| v.as_str())
}

fn arg_usize(args: &Value, key: &str) -> Option<usize> {
    args.get(key).and_then(|v| {
        v.as_u64()
            .map(|n| n as usize)
            .or_else(|| v.as_str().and_then(|s| s.parse().ok()))
    })
}

pub fn unified_diff(path: &str, old: &str, new: &str) -> String {
    TextDiff::from_lines(old, new)
        .unified_diff()
        .context_radius(3)
        .header(&format!("a/{path}"), &format!("b/{path}"))
        .to_string()
}

pub async fn read(args: &Value, ctx: &ToolContext) -> ToolOutput {
    let Some(p) = arg_str(args, "file_path") else {
        return ToolOutput::err("Missing `file_path`");
    };
    let path = ctx.resolve(p);
    if path.is_dir() {
        return ToolOutput::err(format!("{} is a directory; use LS instead", path.display()));
    }
    let bytes = match tokio::fs::read(&path).await {
        Ok(b) => b,
        Err(e) => return ToolOutput::err(format!("Cannot read {}: {e}", path.display())),
    };
    if bytes.iter().take(8192).any(|&b| b == 0) {
        return ToolOutput::err(format!("{} looks like a binary file", path.display()));
    }
    let text = String::from_utf8_lossy(&bytes);
    if text.is_empty() {
        return ToolOutput::ok("(file is empty)");
    }
    let offset = arg_usize(args, "offset").unwrap_or(1).max(1);
    let limit = arg_usize(args, "limit").unwrap_or(DEFAULT_LIMIT).max(1);
    let total = text.lines().count();
    let mut out = String::new();
    for (i, line) in text.lines().enumerate().skip(offset - 1).take(limit) {
        let line: String = if line.chars().count() > MAX_LINE_CHARS {
            line.chars().take(MAX_LINE_CHARS).collect::<String>() + "…"
        } else {
            line.to_string()
        };
        out.push_str(&format!("{}\t{}\n", i + 1, line));
    }
    if out.is_empty() {
        return ToolOutput::err(format!(
            "offset {offset} is past the end of the file ({total} lines)"
        ));
    }
    let shown_end = (offset - 1 + limit).min(total);
    if shown_end < total {
        out.push_str(&format!(
            "\n[showing lines {offset}-{shown_end} of {total}; use offset/limit to read more]\n"
        ));
    }
    ToolOutput::ok(out)
}

pub async fn write(args: &Value, ctx: &ToolContext) -> ToolOutput {
    let (Some(p), Some(content)) = (arg_str(args, "file_path"), arg_str(args, "content")) else {
        return ToolOutput::err("Missing `file_path` or `content`");
    };
    let path = ctx.resolve(p);
    let old = tokio::fs::read_to_string(&path).await.unwrap_or_default();
    let existed = path.exists();
    if let Some(parent) = path.parent()
        && let Err(e) = tokio::fs::create_dir_all(parent).await
    {
        return ToolOutput::err(format!("Cannot create {}: {e}", parent.display()));
    }
    if let Err(e) = tokio::fs::write(&path, content).await {
        return ToolOutput::err(format!("Cannot write {}: {e}", path.display()));
    }
    let shown = ctx.display_path(&path);
    let lines = content.lines().count();
    let msg = if existed {
        format!("Overwrote {shown} ({lines} lines)")
    } else {
        format!("Created {shown} ({lines} lines)")
    };
    ToolOutput::ok(msg).with_display(Display::Diff {
        diff: unified_diff(&shown, &old, content),
        path: shown,
    })
}

pub async fn edit(args: &Value, ctx: &ToolContext) -> ToolOutput {
    let (Some(p), Some(old_s), Some(new_s)) = (
        arg_str(args, "file_path"),
        arg_str(args, "old_string"),
        arg_str(args, "new_string"),
    ) else {
        return ToolOutput::err("Missing `file_path`, `old_string` or `new_string`");
    };
    let replace_all = args
        .get("replace_all")
        .and_then(|v| v.as_bool())
        .unwrap_or(false);
    let path = ctx.resolve(p);
    let shown = ctx.display_path(&path);
    let old = match tokio::fs::read_to_string(&path).await {
        Ok(t) => t,
        Err(e) => return ToolOutput::err(format!("Cannot read {shown}: {e}")),
    };
    if old_s.is_empty() {
        return ToolOutput::err("old_string is empty; use Write to create files");
    }
    if old_s == new_s {
        return ToolOutput::err("old_string and new_string are identical");
    }
    let count = old.matches(old_s).count();
    if count == 0 {
        return ToolOutput::err(format!(
            "old_string not found in {shown}. Read the file again and copy the exact text (without line-number prefixes)."
        ));
    }
    if count > 1 && !replace_all {
        return ToolOutput::err(format!(
            "old_string occurs {count} times in {shown}. Add surrounding context to make it unique, or set replace_all."
        ));
    }
    let new = if replace_all {
        old.replace(old_s, new_s)
    } else {
        old.replacen(old_s, new_s, 1)
    };
    if let Err(e) = tokio::fs::write(&path, &new).await {
        return ToolOutput::err(format!("Cannot write {shown}: {e}"));
    }
    let n = if replace_all { count } else { 1 };
    ToolOutput::ok(format!(
        "Edited {shown} ({n} replacement{})",
        if n == 1 { "" } else { "s" }
    ))
    .with_display(Display::Diff {
        diff: unified_diff(&shown, &old, &new),
        path: shown,
    })
}

pub async fn ls(args: &Value, ctx: &ToolContext) -> ToolOutput {
    let path = ctx.resolve(
        arg_str(args, "path")
            .filter(|s| !s.is_empty())
            .unwrap_or("."),
    );
    let mut rd = match tokio::fs::read_dir(&path).await {
        Ok(r) => r,
        Err(e) => return ToolOutput::err(format!("Cannot list {}: {e}", path.display())),
    };
    let mut entries = Vec::new();
    while let Ok(Some(e)) = rd.next_entry().await {
        let name = e.file_name().to_string_lossy().to_string();
        let meta = e.metadata().await.ok();
        let is_dir = meta.as_ref().map(|m| m.is_dir()).unwrap_or(false);
        let size = meta.as_ref().map(|m| m.len()).unwrap_or(0);
        entries.push((is_dir, name, size));
    }
    entries.sort_by(|a, b| {
        b.0.cmp(&a.0)
            .then(a.1.to_lowercase().cmp(&b.1.to_lowercase()))
    });
    let total = entries.len();
    let mut out = format!("{}:\n", path.display());
    for (is_dir, name, size) in entries.into_iter().take(500) {
        if is_dir {
            out.push_str(&format!("  {name}/\n"));
        } else {
            out.push_str(&format!("  {name}  ({size} B)\n"));
        }
    }
    if total > 500 {
        out.push_str(&format!("  ... {} more entries\n", total - 500));
    }
    ToolOutput::ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn ctx() -> (tempfile::TempDir, ToolContext) {
        let dir = tempfile::tempdir().unwrap();
        let ctx = ToolContext::new(dir.path().to_path_buf());
        (dir, ctx)
    }

    #[tokio::test]
    async fn read_with_offset_and_limit() {
        let (dir, ctx) = ctx();
        std::fs::write(dir.path().join("a.txt"), "one\ntwo\nthree\nfour\n").unwrap();
        let out = read(&json!({"file_path":"a.txt","offset":2,"limit":2}), &ctx).await;
        assert!(!out.is_error);
        assert!(out.content.starts_with("2\ttwo\n3\tthree\n"));
        assert!(out.content.contains("showing lines 2-3 of 4"));
    }

    #[tokio::test]
    async fn edit_requires_unique_match() {
        let (dir, ctx) = ctx();
        let f = dir.path().join("b.rs");
        std::fs::write(&f, "let x = 1;\nlet x = 1;\n").unwrap();
        let out = edit(
            &json!({"file_path":"b.rs","old_string":"let x = 1;","new_string":"let y = 2;"}),
            &ctx,
        )
        .await;
        assert!(out.is_error);
        assert!(out.content.contains("2 times"));

        let out = edit(
            &json!({"file_path":"b.rs","old_string":"let x = 1;","new_string":"let y = 2;","replace_all":true}),
            &ctx,
        )
        .await;
        assert!(!out.is_error, "{}", out.content);
        assert_eq!(
            std::fs::read_to_string(&f).unwrap(),
            "let y = 2;\nlet y = 2;\n"
        );
        assert!(matches!(out.display, Some(Display::Diff { .. })));
    }

    #[tokio::test]
    async fn edit_missing_string_errors() {
        let (dir, ctx) = ctx();
        std::fs::write(dir.path().join("c.txt"), "hello").unwrap();
        let out = edit(
            &json!({"file_path":"c.txt","old_string":"bye","new_string":"x"}),
            &ctx,
        )
        .await;
        assert!(out.is_error);
    }

    #[tokio::test]
    async fn write_creates_parent_dirs() {
        let (dir, ctx) = ctx();
        let out = write(&json!({"file_path":"x/y/z.txt","content":"hi\n"}), &ctx).await;
        assert!(!out.is_error);
        assert_eq!(
            std::fs::read_to_string(dir.path().join("x/y/z.txt")).unwrap(),
            "hi\n"
        );
    }
}
