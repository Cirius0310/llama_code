//! Lets the webview show image files from disk (images the model puts in its
//! replies with markdown). Files are served under `/localimg/<encoded path>`;
//! only image types are served.

use std::path::{Path, PathBuf};

use dioxus::desktop::use_asset_handler;
use dioxus::desktop::wry::http::Response;

use crate::tools::fs::{MAX_IMAGE_BYTES, image_mime};

pub const ROUTE: &str = "localimg";

fn encode(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for b in s.bytes() {
        if b.is_ascii_alphanumeric() || b"-_.~/".contains(&b) {
            out.push(b as char);
        } else {
            out.push_str(&format!("%{b:02X}"));
        }
    }
    out
}

fn decode(s: &str) -> Option<String> {
    let bytes = s.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'%' {
            let hex = std::str::from_utf8(bytes.get(i + 1..i + 3)?).ok()?;
            out.push(u8::from_str_radix(hex, 16).ok()?);
            i += 3;
        } else {
            out.push(bytes[i]);
            i += 1;
        }
    }
    String::from_utf8(out).ok()
}

/// The image file a markdown image destination points at, if it is one on disk.
/// Relative paths resolve against `project`; `file://` and `~/` are understood.
pub fn resolve(dest: &str, project: Option<&Path>) -> Option<PathBuf> {
    let dest = dest.trim();
    if dest.is_empty() || dest.contains("://") && !dest.starts_with("file://") {
        return None;
    }
    let raw = dest.strip_prefix("file://").unwrap_or(dest);
    let candidates = [Some(raw.to_string()), decode(raw)];
    candidates.into_iter().flatten().find_map(|p| {
        let path = if let Some(rest) = p.strip_prefix("~/") {
            dirs::home_dir()?.join(rest)
        } else if Path::new(&p).is_absolute() {
            PathBuf::from(&p)
        } else {
            let direct = project?.join(&p);
            if direct.is_file() {
                direct
            } else {
                // Models often drop the folder part; find the file in the project.
                find_in_project(project?, &p)?
            }
        };
        (image_mime(&path).is_some() && path.is_file()).then_some(path)
    })
}

/// A file in `project` whose path ends with `rel` (closest to the root wins).
/// Results are cached briefly: this runs on every redraw while text streams.
fn find_in_project(project: &Path, rel: &str) -> Option<PathBuf> {
    use std::collections::HashMap;
    use std::sync::Mutex;
    use std::time::{Duration, Instant};
    type Cache = HashMap<(PathBuf, String), (Instant, Option<PathBuf>)>;
    static CACHE: Mutex<Option<Cache>> = Mutex::new(None);

    let rel = rel.trim_start_matches("./");
    image_mime(Path::new(rel))?;
    let key = (project.to_path_buf(), rel.to_string());
    if let Some((t, hit)) = CACHE.lock().unwrap().get_or_insert_default().get(&key)
        && t.elapsed() < Duration::from_secs(3)
    {
        return hit.clone();
    }
    let hit = ignore::WalkBuilder::new(project)
        .max_depth(Some(8))
        .build()
        .flatten()
        .filter(|e| e.file_type().is_some_and(|t| t.is_file()))
        .map(|e| e.into_path())
        .filter(|p| p.ends_with(rel))
        .take(50)
        .min_by_key(|p| p.components().count());
    CACHE
        .lock()
        .unwrap()
        .get_or_insert_default()
        .insert(key, (Instant::now(), hit.clone()));
    hit
}

/// URL the webview loads a local image from.
///
/// It carries a version of the file (modification time, size, inode): the webview
/// caches images by URL, so without it a screenshot rewritten under the same name
/// kept showing the old picture. A changed file gets a new URL and is loaded again.
pub fn url_for(path: &Path) -> String {
    use std::os::unix::fs::MetadataExt;
    let base = format!("/{ROUTE}{}", encode(&path.to_string_lossy()));
    match std::fs::metadata(path) {
        Ok(m) => format!(
            "{base}?v={:x}.{:x}-{:x}-{:x}",
            m.mtime(),
            m.mtime_nsec(),
            m.size(),
            m.ino()
        ),
        Err(_) => base,
    }
}

/// Whether two image URLs show the same file (whatever version each one names).
pub fn same_file(a: &str, b: &str) -> bool {
    match (path_from_url(a), path_from_url(b)) {
        (Some(x), Some(y)) => x == y,
        _ => a == b,
    }
}

/// The file behind a `/localimg/...` URL.
pub fn path_from_url(url: &str) -> Option<PathBuf> {
    let rest = url.split(&format!("/{ROUTE}/")).nth(1)?;
    let rest = rest.split(['?', '#']).next()?;
    Some(PathBuf::from(format!("/{}", decode(rest)?)))
}

/// Register the `/localimg/` handler (call once, in the root component).
pub fn use_local_images() {
    use_asset_handler(ROUTE, |request, responder| {
        let path = path_from_url(request.uri().path());
        std::thread::spawn(move || {
            let not_found = || {
                Response::builder()
                    .status(404)
                    .body(Vec::new())
                    .unwrap()
            };
            let resp = match path.as_deref().and_then(|p| Some((p, image_mime(p)?))) {
                Some((p, mime))
                    if std::fs::metadata(p).is_ok_and(|m| m.is_file() && m.len() <= MAX_IMAGE_BYTES) =>
                {
                    match std::fs::read(p) {
                        Ok(bytes) => Response::builder()
                            .header("Content-Type", mime)
                            .header("Cache-Control", "no-cache")
                            .body(bytes)
                            .unwrap(),
                        Err(_) => not_found(),
                    }
                }
                _ => not_found(),
            };
            responder.respond(resp);
        });
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn urls_round_trip_and_resolve() {
        let p = Path::new("/tmp/my shots/über #1.png");
        let url = url_for(p);
        assert!(url.starts_with("/localimg/tmp/my%20shots/"), "{url}");
        assert_eq!(path_from_url(&url).as_deref(), Some(p));
        assert_eq!(
            path_from_url(&format!("dioxus://index.html{url}")).as_deref(),
            Some(p)
        );

        let dir = tempfile::tempdir().unwrap();
        std::fs::create_dir(dir.path().join("out")).unwrap();
        std::fs::write(dir.path().join("out/chart one.png"), b"x").unwrap();
        std::fs::write(dir.path().join("notes.txt"), b"x").unwrap();
        let proj = Some(dir.path());
        let want = dir.path().join("out/chart one.png");
        assert_eq!(resolve("out/chart one.png", proj), Some(want.clone()));
        assert_eq!(resolve("out/chart%20one.png", proj), Some(want.clone()));
        let abs = format!("file://{}", want.display());
        assert_eq!(resolve(&abs, None), Some(want));
        assert_eq!(resolve("notes.txt", proj), None, "not an image");
        assert_eq!(resolve("missing.png", proj), None);
        // The folder part may be missing: the file is found in the project.
        assert_eq!(resolve("chart one.png", proj), Some(dir.path().join("out/chart one.png")));
        assert_eq!(resolve("https://example.com/a.png", proj), None);
    }

    #[test]
    fn rewritten_file_gets_a_new_url() {
        use std::time::{Duration, SystemTime};
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path().join("shot.png");
        let write = |bytes: &[u8], secs: u64| {
            std::fs::write(&p, bytes).unwrap();
            let f = std::fs::File::options().write(true).open(&p).unwrap();
            f.set_modified(SystemTime::UNIX_EPOCH + Duration::from_secs(secs)).unwrap();
        };
        write(b"first", 1_000);
        let a = url_for(&p);
        assert_eq!(url_for(&p), a, "same file, same URL");
        // Same name, new picture (here the same size, so only the time differs).
        write(b"secon", 2_000);
        let b = url_for(&p);
        assert_ne!(a, b);
        assert!(a.contains("?v=") && b.starts_with(a.split('?').next().unwrap()), "{a} {b}");
        // The version doesn't change which file is served.
        assert_eq!(path_from_url(&a).as_deref(), Some(p.as_path()));
        assert_eq!(path_from_url(&b).as_deref(), Some(p.as_path()));
        assert!(same_file(&a, &b));
        assert!(!same_file(&a, &url_for(&dir.path().join("other.png"))));
        // A missing file still gets a URL (it 404s).
        assert_eq!(url_for(&dir.path().join("gone.png")), "/localimg".to_string() + &encode(&dir.path().join("gone.png").to_string_lossy()));
    }
}
