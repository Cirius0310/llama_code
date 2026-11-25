//! Lets the webview show image files from disk (images the model puts in its
//! replies with markdown). Files are served under `/localimg/<encoded path>`;
//! only image types are served.
//!
//! A finished reply keeps copies of its images (`snapshot`): models often write
//! screenshots to the same file names again, and each reply should keep showing
//! the images it was written about.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use pulldown_cmark::{Event, Parser, Tag};
use sha2::{Digest, Sha256};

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

/// Image address in a reply → its copy in the image store (`ChatMessage::shots`).
pub type Shots = BTreeMap<String, String>;

/// Like `resolve`, preferring the reply's copy of the image when it has one.
pub fn resolve_in(dest: &str, project: Option<&Path>, shots: Option<&Shots>) -> Option<PathBuf> {
    shots
        .and_then(|s| s.get(dest.trim()))
        .map(PathBuf::from)
        .filter(|p| p.is_file())
        .or_else(|| resolve(dest, project))
}

/// Where copies of reply images are kept (named by content, so shared), next to
/// the sessions that show them.
fn store_dir() -> PathBuf {
    crate::config::sessions_dir().join("images")
}

/// Copy the local images `md` shows into the image store.
pub fn snapshot(md: &str, project: &Path) -> Shots {
    snapshot_into(md, project, &store_dir())
}

fn snapshot_into(md: &str, project: &Path, store: &Path) -> Shots {
    let mut out = Shots::new();
    for ev in Parser::new_ext(md, super::markdown::options()) {
        let Event::Start(Tag::Image { dest_url, .. }) = ev else {
            continue;
        };
        let dest = dest_url.trim().to_string();
        if out.contains_key(&dest) {
            continue;
        }
        if let Some(copy) = resolve(&dest, Some(project)).and_then(|p| store_copy(&p, store)) {
            out.insert(dest, copy.display().to_string());
        }
    }
    out
}

fn store_copy(path: &Path, store: &Path) -> Option<PathBuf> {
    if std::fs::metadata(path).ok()?.len() > MAX_IMAGE_BYTES {
        return None;
    }
    let bytes = std::fs::read(path).ok()?;
    let hash: String = Sha256::digest(&bytes)[..16]
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect();
    let ext = path.extension()?.to_string_lossy().to_ascii_lowercase();
    let dest = store.join(format!("{hash}.{ext}"));
    if !dest.is_file() {
        std::fs::create_dir_all(store).ok()?;
        let tmp = store.join(format!(".{hash}.{}.tmp", std::process::id()));
        std::fs::write(&tmp, &bytes).ok()?;
        std::fs::rename(&tmp, &dest).ok()?;
    }
    Some(dest)
}

/// URL the webview loads a local image from. It names the file's version, so an
/// image written again under the same name isn't shown from the webview's cache.
pub fn url_for(path: &Path) -> String {
    let version = std::fs::metadata(path)
        .ok()
        .and_then(|m| {
            let t = m.modified().ok()?.duration_since(std::time::UNIX_EPOCH).ok()?;
            Some(format!("?v={}-{}", t.as_nanos(), m.len()))
        })
        .unwrap_or_default();
    format!("/{ROUTE}{}{version}", encode(&path.to_string_lossy()))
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
        assert!(!url.contains('?'), "no version for a missing file: {url}");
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
    fn rewritten_images_get_new_urls_and_replies_keep_their_copies() {
        let dir = tempfile::tempdir().unwrap();
        let (proj, store) = (dir.path().join("p"), dir.path().join("store"));
        std::fs::create_dir_all(proj.join("shots")).unwrap();
        let shot = proj.join("shots/01.png");
        std::fs::write(&shot, b"first").unwrap();
        let md = "Look: ![one](shots/01.png) ![again](shots/01.png) ![gone](nope.png)";
        let first = snapshot_into(md, &proj, &store);
        assert_eq!(first.len(), 1, "{first:?}");
        let url1 = url_for(&shot);
        assert!(url1.contains("?v="), "{url1}");
        // The model writes a new screenshot under the same name.
        std::thread::sleep(std::time::Duration::from_millis(10));
        std::fs::write(&shot, b"second!").unwrap();
        assert_ne!(url_for(&shot), url1, "a rewritten file gets a new URL");
        assert_eq!(path_from_url(&url_for(&shot)).as_deref(), Some(shot.as_path()));
        let second = snapshot_into(md, &proj, &store);
        let (a, b) = (&first["shots/01.png"], &second["shots/01.png"]);
        assert_ne!(a, b);
        assert_eq!(std::fs::read(a).unwrap(), b"first");
        assert_eq!(std::fs::read(b).unwrap(), b"second!");
        // Each reply shows its own copy; without one, the file on disk.
        assert_eq!(resolve_in("shots/01.png", Some(&proj), Some(&first)), Some(PathBuf::from(a)));
        assert_eq!(resolve_in("shots/01.png", Some(&proj), None), Some(shot.clone()));
        // Same content is stored once.
        assert_eq!(snapshot_into(md, &proj, &store), second);
        assert_eq!(std::fs::read_dir(&store).unwrap().count(), 2);
    }
}
