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

/// Above this many bytes (old + new) no diff is computed: it is only for display.
const MAX_DIFF_BYTES: usize = 4 * 1024 * 1024;

pub fn unified_diff(path: &str, old: &str, new: &str) -> String {
    if old.len() + new.len() > MAX_DIFF_BYTES {
        return String::new();
    }
    // A deadline keeps a pathological diff (a rewritten generated file) from
    // stalling: past it, the diff is coarser but still correct.
    TextDiff::configure()
        .deadline(std::time::Instant::now() + std::time::Duration::from_millis(500))
        .diff_lines(old, new)
        .unified_diff()
        .context_radius(3)
        .header(&format!("a/{path}"), &format!("b/{path}"))
        .to_string()
}

/// Largest image Read will hand to the model.
pub const MAX_IMAGE_BYTES: u64 = 20 * 1024 * 1024;

/// MIME type for image files the model can look at.
pub fn image_mime(path: &std::path::Path) -> Option<&'static str> {
    let ext = path.extension()?.to_str()?.to_lowercase();
    Some(match ext.as_str() {
        "png" => "image/png",
        "jpg" | "jpeg" => "image/jpeg",
        "webp" => "image/webp",
        "gif" => "image/gif",
        "bmp" => "image/bmp",
        _ => return None,
    })
}

/// Data URL for an image file.
pub fn image_data_url(path: &std::path::Path) -> anyhow::Result<String> {
    use base64::Engine;
    let Some(mime) = image_mime(path) else {
        anyhow::bail!("unsupported image type: {}", path.display());
    };
    let bytes = std::fs::read(path)?;
    Ok(format!(
        "data:{mime};base64,{}",
        base64::engine::general_purpose::STANDARD.encode(bytes)
    ))
}

/// A path as a markdown link destination (in `<…>` when it has spaces).
pub(crate) fn markdown_dest(path: &str) -> String {
    if path.contains(char::is_whitespace) { format!("<{path}>") } else { path.to_string() }
}

async fn read_image(path: &std::path::Path) -> ToolOutput {
    let size = match tokio::fs::metadata(path).await {
        Ok(m) => m.len(),
        Err(e) => return ToolOutput::err(format!("Cannot read {}: {e}", path.display())),
    };
    if size > MAX_IMAGE_BYTES {
        return ToolOutput::err(format!(
            "{} is {} MB; images over 20 MB can't be viewed",
            path.display(),
            size / (1024 * 1024)
        ));
    }
    let p = path.to_path_buf();
    match tokio::task::spawn_blocking(move || image_data_url(&p)).await {
        Ok(Ok(url)) => ToolOutput {
            content: format!(
                "Image {} ({} KB). It is attached to this result; look at it to answer. Only you see it here: to show it to the user, put ![caption]({}) in your reply.",
                path.display(),
                size.div_ceil(1024),
                markdown_dest(&path.display().to_string())
            ),
            is_error: false,
            display: Some(Display::Image {
                path: path.display().to_string(),
            }),
            images: vec![url],
            backup: None,
        },
        Ok(Err(e)) => ToolOutput::err(format!("Cannot read {}: {e}", path.display())),
        Err(e) => ToolOutput::err(e.to_string()),
    }
}

/// Files up to this size are read whole (to count their lines); larger ones are
/// read only up to the requested lines.
const MAX_WHOLE_READ: u64 = 16 * 1024 * 1024;

fn numbered_line(n: usize, line: &str) -> String {
    let line: String = if line.chars().count() > MAX_LINE_CHARS {
        line.chars().take(MAX_LINE_CHARS).collect::<String>() + "…"
    } else {
        line.to_string()
    };
    format!("{n}\t{line}\n")
}

/// Read lines `offset..offset+limit` of a large file without loading all of it.
async fn read_large(path: &std::path::Path, size: u64, args: &Value) -> ToolOutput {
    use std::io::BufRead;
    let offset = arg_usize(args, "offset").unwrap_or(1).max(1);
    let limit = arg_usize(args, "limit").unwrap_or(DEFAULT_LIMIT).max(1);
    let p = path.to_path_buf();
    let res = tokio::task::spawn_blocking(move || -> std::io::Result<(String, bool, bool)> {
        let mut r = std::io::BufReader::new(std::fs::File::open(&p)?);
        let mut buf = Vec::new();
        let (mut out, mut n, mut binary) = (String::new(), 0usize, false);
        loop {
            buf.clear();
            if r.read_until(b'\n', &mut buf)? == 0 {
                return Ok((out, false, binary));
            }
            n += 1;
            if n == 1 && buf.iter().take(8192).any(|&b| b == 0) {
                binary = true;
                return Ok((out, false, binary));
            }
            if n < offset {
                continue;
            }
            let line = String::from_utf8_lossy(&buf);
            out.push_str(&numbered_line(n, line.trim_end_matches(['\n', '\r'])));
            if n - offset + 1 >= limit {
                return Ok((out, true, binary));
            }
        }
    })
    .await;
    match res {
        Ok(Ok((_, _, true))) => {
            ToolOutput::err(format!("{} looks like a binary file", path.display()))
        }
        Ok(Ok((out, _, _))) if out.is_empty() => {
            ToolOutput::err(format!("offset {offset} is past the end of the file"))
        }
        Ok(Ok((mut out, more, _))) => {
            if more {
                out.push_str(&format!(
                    "\n[large file ({} MB): showing lines {offset}-{}; use offset/limit to read more]\n",
                    size / (1024 * 1024),
                    offset + limit - 1
                ));
            }
            ToolOutput::ok(out)
        }
        Ok(Err(e)) => ToolOutput::err(format!("Cannot read {}: {e}", path.display())),
        Err(e) => ToolOutput::err(e.to_string()),
    }
}

pub async fn read(args: &Value, ctx: &ToolContext) -> ToolOutput {
    let Some(p) = arg_str(args, "file_path") else {
        return ToolOutput::err("Missing `file_path`");
    };
    let path = ctx.resolve(p);
    if path.is_dir() {
        return ToolOutput::err(format!("{} is a directory; use LS instead", path.display()));
    }
    if image_mime(&path).is_some() {
        return read_image(&path).await;
    }
    let meta = match tokio::fs::metadata(&path).await {
        Ok(m) => m,
        Err(e) => return ToolOutput::err(format!("Cannot read {}: {e}", path.display())),
    };
    if !meta.is_file() {
        // A FIFO or device would block or never end.
        return ToolOutput::err(format!(
            "{} is not a regular file (device, FIFO or socket)",
            path.display()
        ));
    }
    if meta.len() > MAX_WHOLE_READ {
        return read_large(&path, meta.len(), args).await;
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
        out.push_str(&numbered_line(i + 1, line));
    }
    if out.is_empty() {
        return ToolOutput::err(format!(
            "offset {offset} is past the end of the file ({total} lines)"
        ));
    }
    let shown_end = (offset - 1).saturating_add(limit).min(total);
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
    let existed = path.exists();
    // The old text is only for the diff shown in the app.
    let old = match tokio::fs::metadata(&path).await {
        Ok(m) if m.is_file() && (m.len() as usize) <= MAX_DIFF_BYTES => {
            tokio::fs::read_to_string(&path).await.unwrap_or_default()
        }
        _ => String::new(),
    };
    if let Some(parent) = path.parent()
        && let Err(e) = tokio::fs::create_dir_all(parent).await
    {
        return ToolOutput::err(format!("Cannot create {}: {e}", parent.display()));
    }
    let backup = match history_dir(ctx, &path) {
        Some(dir) => match crate::file_history::current(&path).await {
            Ok(before) => crate::file_history::save(dir, &path, before.as_deref()).await,
            Err(_) => None,
        },
        None => None,
    };
    if let Err(e) = tokio::fs::write(&path, content).await {
        if let (Some(dir), Some(b)) = (ctx.history.as_deref(), &backup) {
            crate::file_history::discard(dir, b);
        }
        return ToolOutput::err(format!("Cannot write {}: {e}", path.display()));
    }
    let shown = ctx.display_path(&path);
    let lines = content.lines().count();
    let msg = if existed {
        format!("Overwrote {shown} ({lines} lines)")
    } else {
        format!("Created {shown} ({lines} lines)")
    };
    let mut out = ToolOutput::ok(msg).with_display(Display::Diff {
        diff: unified_diff(&shown, &old, content),
        path: shown,
    });
    out.backup = backup;
    out
}

/// Where a Write or Edit to `path` keeps a copy of the file first: the
/// session's file history, unless the file is in the scratchpad (of a session
/// with a project folder: without one, the scratchpad holds its work).
pub(crate) fn history_dir<'a>(ctx: &'a ToolContext, path: &std::path::Path) -> Option<&'a std::path::Path> {
    let dir = ctx.history.as_deref()?;
    match ctx.scratch.as_deref() {
        Some(scratch) if scratch != ctx.project && crate::scratch::contains(scratch, path) => None,
        _ => Some(dir),
    }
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
    // Work on bytes so non-UTF-8 bytes elsewhere in the file survive the edit unchanged.
    let old = match tokio::fs::read(&path).await {
        Ok(b) => b,
        Err(e) => return ToolOutput::err(format!("Cannot read {shown}: {e}")),
    };
    if old_s.is_empty() {
        return ToolOutput::err("old_string is empty; use Write to create files");
    }
    if old_s == new_s {
        return ToolOutput::err("old_string and new_string are identical");
    }
    let (old_s, new_s) = match_line_endings(&old, old_s, new_s);
    let count = find_all(&old, old_s.as_bytes()).len();
    if count == 0 {
        let text = String::from_utf8_lossy(&old);
        return ToolOutput::err(match closest_match(&text, &old_s) {
            Some((first, last)) => {
                let shown_lines: String = text
                    .lines()
                    .enumerate()
                    .skip(first)
                    .take(last + 1 - first)
                    .map(|(i, l)| numbered_line(i + 1, l))
                    .collect();
                format!(
                    "old_string not found in {shown}. The closest match is lines {}-{}, which currently read:\n{shown_lines}Copy the exact text from these lines (without the line-number prefixes) and try again.",
                    first + 1,
                    last + 1
                )
            }
            None => format!(
                "old_string not found in {shown}. Read the file again and copy the exact text (without line-number prefixes)."
            ),
        });
    }
    if count > 1 && !replace_all {
        return ToolOutput::err(format!(
            "old_string occurs {count} times in {shown}. Add surrounding context to make it unique, or set replace_all."
        ));
    }
    let new = replace_bytes(&old, old_s.as_bytes(), new_s.as_bytes(), replace_all);
    let backup = match history_dir(ctx, &path) {
        Some(dir) => crate::file_history::save(dir, &path, Some(&old)).await,
        None => None,
    };
    if let Err(e) = tokio::fs::write(&path, &new).await {
        if let (Some(dir), Some(b)) = (ctx.history.as_deref(), &backup) {
            crate::file_history::discard(dir, b);
        }
        return ToolOutput::err(format!("Cannot write {shown}: {e}"));
    }
    let n = if replace_all { count } else { 1 };
    let mut out = ToolOutput::ok(format!(
        "Edited {shown} ({n} replacement{})",
        if n == 1 { "" } else { "s" }
    ))
    .with_display(Display::Diff {
        diff: unified_diff(
            &shown,
            &String::from_utf8_lossy(&old),
            &String::from_utf8_lossy(&new),
        ),
        path: shown,
    });
    out.backup = backup;
    out
}

/// The lines of `file` that an `old_string` not found in it was most likely meant
/// to match: the stretch holding most of its lines, compared without indentation,
/// in any order (a model writing from memory drops, adds and rewords lines).
/// Returns the first and last line index, or `None` if no stretch has at least
/// half of its meaningful lines.
fn closest_match(file: &str, old: &str) -> Option<(usize, usize)> {
    /// Lines shown at most.
    const MAX_SHOWN: usize = 60;
    let want: std::collections::HashSet<&str> = old
        .lines()
        .map(str::trim)
        .filter(|l| l.len() > 2)
        .collect();
    let have: Vec<&str> = file.lines().map(str::trim).collect();
    let n = old.lines().count();
    if want.is_empty() || n > 400 || have.len() > 100_000 {
        return None;
    }
    // Windows a bit longer than old_string, so missing lines don't cut it short.
    let span = n + n / 4 + 2;
    let hits: Vec<bool> = have.iter().map(|l| want.contains(l)).collect();
    let mut best: Option<(usize, usize)> = None; // (distinct lines matched, start)
    for s in (0..have.len()).filter(|&s| hits[s]) {
        let end = (s + span).min(have.len());
        let matched: std::collections::HashSet<&str> =
            (s..end).filter(|&i| hits[i]).map(|i| have[i]).collect();
        if best.is_none_or(|(b, _)| matched.len() > b) {
            best = Some((matched.len(), s));
        }
    }
    let (score, s) = best?;
    if score * 2 < want.len() {
        return None;
    }
    let end = (s + span).min(have.len());
    let last = (s..end).rev().find(|&i| hits[i])?;
    Some((s, last.min(s + MAX_SHOWN - 1)))
}

/// Read strips `\r`, so a multi-line `old_string` copied from its output has bare `\n`. When it
/// doesn't match as given and the file uses CRLF, retry with CRLF in both strings.
fn match_line_endings<'a>(
    file: &[u8],
    old_s: &'a str,
    new_s: &'a str,
) -> (std::borrow::Cow<'a, str>, std::borrow::Cow<'a, str>) {
    use std::borrow::Cow;
    let crlf = |s: &str| s.replace("\r\n", "\n").replace('\n', "\r\n");
    if old_s.contains('\n')
        && find_all(file, old_s.as_bytes()).is_empty()
        && file.windows(2).any(|w| w == b"\r\n")
    {
        return (Cow::Owned(crlf(old_s)), Cow::Owned(crlf(new_s)));
    }
    (Cow::Borrowed(old_s), Cow::Borrowed(new_s))
}

/// Start offsets of the non-overlapping occurrences of `needle` in `hay`.
fn find_all(hay: &[u8], needle: &[u8]) -> Vec<usize> {
    let mut out = Vec::new();
    if needle.is_empty() {
        return out;
    }
    let mut i = 0;
    while i + needle.len() <= hay.len() {
        if &hay[i..i + needle.len()] == needle {
            out.push(i);
            i += needle.len();
        } else {
            i += 1;
        }
    }
    out
}

fn replace_bytes(hay: &[u8], from: &[u8], to: &[u8], all: bool) -> Vec<u8> {
    let mut out = Vec::with_capacity(hay.len());
    let mut last = 0;
    for start in find_all(hay, from) {
        out.extend_from_slice(&hay[last..start]);
        out.extend_from_slice(to);
        last = start + from.len();
        if !all {
            break;
        }
    }
    out.extend_from_slice(&hay[last..]);
    out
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
    async fn write_and_edit_keep_a_copy_for_rewinding() {
        let (dir, mut ctx) = ctx();
        let hist = dir.path().join(".history");
        let scratch = dir.path().join(".scratch");
        std::fs::create_dir_all(&scratch).unwrap();
        ctx.history = Some(hist.clone());
        ctx.scratch = Some(scratch.clone());
        let copy = |b: &crate::file_history::Backup| {
            b.copy.as_ref().map(|n| std::fs::read_to_string(hist.join(n)).unwrap())
        };

        let out = write(&json!({"file_path":"a.txt","content":"one\n"}), &ctx).await;
        let b = out.backup.expect("backup of a new file");
        assert_eq!(b.path, dir.path().join("a.txt"));
        assert_eq!(b.copy, None, "didn't exist before");

        let out = edit(&json!({"file_path":"a.txt","old_string":"one","new_string":"two"}), &ctx).await;
        assert_eq!(copy(&out.backup.unwrap()).as_deref(), Some("one\n"));
        let out = write(&json!({"file_path":"a.txt","content":"three\n"}), &ctx).await;
        assert_eq!(copy(&out.backup.unwrap()).as_deref(), Some("two\n"));

        // A failed edit changes nothing and keeps no copy.
        let before = std::fs::read_dir(&hist).unwrap().count();
        let out = edit(&json!({"file_path":"a.txt","old_string":"nope","new_string":"x"}), &ctx).await;
        assert!(out.is_error && out.backup.is_none());
        assert_eq!(std::fs::read_dir(&hist).unwrap().count(), before);

        // Nothing to restore in the scratchpad.
        let p = scratch.join("try.py").display().to_string();
        let out = write(&json!({"file_path": p, "content":"print(1)"}), &ctx).await;
        assert!(!out.is_error && out.backup.is_none());
        // A backup travels with the session's tool results.
        let saved = serde_json::to_string(&edit(&json!({"file_path":"a.txt","old_string":"three","new_string":"four"}), &ctx).await).unwrap();
        let back: ToolOutput = serde_json::from_str(&saved).unwrap();
        assert!(back.backup.is_some_and(|b| b.copy.is_some()));
        let plain: ToolOutput = serde_json::from_str(r#"{"content":"x","is_error":false,"display":null}"#).unwrap();
        assert!(plain.backup.is_none(), "older sessions load");
    }

    #[tokio::test]
    async fn read_returns_images_as_attachments() {
        let (dir, ctx) = ctx();
        // 1x1 PNG
        let png = [
            0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a, 0, 0, 0, 0x0d, 0x49, 0x48, 0x44, 0x52,
            0, 0, 0, 1, 0, 0, 0, 1, 8, 6, 0, 0, 0, 0x1f, 0x15, 0xc4, 0x89, 0, 0, 0, 0x0d, 0x49,
            0x44, 0x41, 0x54, 0x78, 0x9c, 0x63, 0, 1, 0, 0, 5, 0, 1, 0x0d, 0x0a, 0x2d, 0xb4, 0, 0,
            0, 0, 0x49, 0x45, 0x4e, 0x44, 0xae, 0x42, 0x60, 0x82,
        ];
        std::fs::write(dir.path().join("dot.PNG"), png).unwrap();
        let out = read(&json!({"file_path":"dot.PNG"}), &ctx).await;
        assert!(!out.is_error, "{}", out.content);
        assert_eq!(out.images.len(), 1);
        assert!(out.images[0].starts_with("data:image/png;base64,iVBOR"));
        assert!(matches!(out.display, Some(Display::Image { .. })));
        // The model is told how to show the image to the user.
        let shown = format!("![caption]({})", dir.path().join("dot.PNG").display());
        assert!(out.content.contains(&shown), "{}", out.content);
        assert_eq!(markdown_dest("/a b/c.png"), "</a b/c.png>");
        // The image is not stored with the result (it lives on the message).
        let back: ToolOutput = serde_json::from_str(&serde_json::to_string(&out).unwrap()).unwrap();
        assert!(back.images.is_empty());
    }

    #[tokio::test]
    async fn edit_matches_crlf_files_and_keeps_bad_bytes() {
        let (dir, ctx) = ctx();
        let f = dir.path().join("win.txt");
        let mut body = b"alpha\r\nbeta\r\ngamma\r\n\xff\r\n".to_vec();
        std::fs::write(&f, &body).unwrap();
        // Copied from Read output, which has no `\r`.
        let out = edit(
            &json!({"file_path":"win.txt","old_string":"alpha\nbeta","new_string":"one\ntwo"}),
            &ctx,
        )
        .await;
        assert!(!out.is_error, "{}", out.content);
        body = b"one\r\ntwo\r\ngamma\r\n\xff\r\n".to_vec();
        assert_eq!(std::fs::read(&f).unwrap(), body, "CRLF kept, invalid byte untouched");
    }

    #[tokio::test]
    async fn read_with_huge_limit_does_not_overflow() {
        let (dir, ctx) = ctx();
        std::fs::write(dir.path().join("a.txt"), "one\ntwo\n").unwrap();
        let out = read(
            &json!({"file_path":"a.txt","offset":2,"limit":u64::MAX}),
            &ctx,
        )
        .await;
        assert!(!out.is_error, "{}", out.content);
        assert!(out.content.contains("2\ttwo"), "{}", out.content);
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
    async fn missed_edit_shows_the_closest_lines() {
        let (dir, ctx) = ctx();
        let body = "def other():\n    pass\n\ndef lock(self):\n    cleared = self.board.clear_lines(x)\n    self.board.lock(cells)\n    lines = self.board.check_lines()\n    if lines:\n        self.flash = 20\n    self.piece = self.next_piece\n\ndef tail():\n    pass\n";
        std::fs::write(dir.path().join("t.py"), body).unwrap();
        // Written from memory: a reworded line, a missing one, an invented one.
        let old = "def lock(self):\n    cleared = self.board.clear_lines(x)\n    self.board.lock(cells)\n    if lines:\n        self.flash = 25\n        self.combo += 1\n    self.piece = self.next_piece";
        let out = edit(&json!({"file_path":"t.py","old_string":old,"new_string":"x"}), &ctx).await;
        assert!(out.is_error);
        assert!(out.content.contains("closest match is lines 4-10"), "{}", out.content);
        assert!(out.content.contains("7\t    lines = self.board.check_lines()"), "{}", out.content);
        assert!(!out.content.contains("def tail"), "{}", out.content);
        // Only indentation differs: the real line is shown.
        let out = edit(&json!({"file_path":"t.py","old_string":"self.flash = 20","new_string":"x"}), &ctx).await;
        assert!(!out.is_error, "a substring still matches: {}", out.content);
        let out = edit(&json!({"file_path":"t.py","old_string":"  def other():","new_string":"x"}), &ctx).await;
        assert!(out.content.contains("lines 1-1") && out.content.contains("1\tdef other():"), "{}", out.content);
        // Nothing alike: the plain message.
        let out = edit(&json!({"file_path":"t.py","old_string":"fn main() {}","new_string":"x"}), &ctx).await;
        assert!(out.content.contains("Read the file again") && !out.content.contains("closest"));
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

    #[tokio::test]
    async fn read_refuses_fifos_and_pages_large_files() {
        let (dir, ctx) = ctx();
        let fifo = dir.path().join("pipe");
        let c = std::ffi::CString::new(fifo.to_str().unwrap()).unwrap();
        // SAFETY: plain libc call with a valid C string.
        assert_eq!(unsafe { libc::mkfifo(c.as_ptr(), 0o644) }, 0);
        let out = read(&json!({"file_path":"pipe"}), &ctx).await;
        assert!(out.is_error && out.content.contains("not a regular file"), "{}", out.content);

        let big = dir.path().join("big.log");
        let line = format!("{}\n", "y".repeat(99));
        let n = (MAX_WHOLE_READ as usize / line.len()) + 10;
        std::fs::write(&big, line.repeat(n)).unwrap();
        let out = read(&json!({"file_path":"big.log","offset":5,"limit":3}), &ctx).await;
        assert!(!out.is_error, "{}", out.content);
        assert!(out.content.starts_with("5\ty"), "{}", &out.content[..40]);
        assert!(out.content.contains("7\ty") && !out.content.contains("8\ty"));
        assert!(out.content.contains("large file"), "{}", out.content);
    }
}
