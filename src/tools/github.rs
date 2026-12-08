//! Where a GitHub file is, when the address WebFetch was given isn't there.
//!
//! Models guess files' addresses in repositories: a folder short
//! (`drivers/input/uinput.c` for `drivers/input/misc/uinput.c`), the wrong one
//! (`src/` for `common/`), a branch named like a tag (`10.0` for `wine-10.0`). In
//! the user's sessions these were 5 of the 17 WebFetch errors, each one costing
//! a search. On a 404 for a raw GitHub file, GitHub's API (no login: 60 requests
//! an hour, plenty for errors) says where files of that name are, and which
//! branches and tags are like the one asked for.
//!
//! The parent folder's tree is asked first (`<ref>:<folder>`: 140 KB in Linux,
//! whose whole tree is 21 MB), then the whole repository's.
//! `LLAMA_CODE_GITHUB_API_URL` and `LLAMA_CODE_GITHUB_RAW_URL` put a stand-in in
//! GitHub's place (tests).

use std::time::Duration;

use futures::StreamExt;
use serde_json::Value;
use url::Url;

const API: &str = "https://api.github.com";
const RAW: &str = "https://raw.githubusercontent.com";
/// Longest the answer may take.
const TIMEOUT: Duration = Duration::from_secs(20);
/// Largest API answer read (Linux's whole tree is 21 MB).
const MAX_ANSWER: usize = 32 << 20;
/// Files and refs named at most.
const SHOWN: usize = 5;
/// Entries of a folder named at most.
const FOLDER_SHOWN: usize = 30;

fn base(var: &str, default: &str) -> String {
    std::env::var(var)
        .ok()
        .filter(|s| !s.trim().is_empty())
        .unwrap_or_else(|| default.to_string())
        .trim_end_matches('/')
        .to_string()
}

fn api_base() -> String {
    base("LLAMA_CODE_GITHUB_API_URL", API)
}

fn raw_base() -> String {
    base("LLAMA_CODE_GITHUB_RAW_URL", RAW)
}

/// A file in a repository, as a raw address names it.
#[derive(Debug, Clone, PartialEq)]
pub struct RawFile {
    pub owner: String,
    pub repo: String,
    /// Branch, tag or commit: the first part after the repository (a branch
    /// with slashes in its name is told apart with the repository's branches).
    pub rref: String,
    pub path: String,
}

/// The file a raw GitHub address names: `<raw>/<owner>/<repo>/<ref>/<path>`,
/// or `<raw>/<owner>/<repo>/refs/heads/<branch>/<path>` (GitHub's Raw button).
pub fn raw_file(url: &Url) -> Option<RawFile> {
    raw_file_on(url, &raw_base())
}

fn raw_file_on(url: &Url, raw: &str) -> Option<RawFile> {
    let rest = url.as_str().strip_prefix(raw)?.strip_prefix('/')?;
    let rest = rest.split(['?', '#']).next()?;
    let parts: Vec<String> = rest.split('/').map(decode).collect();
    let skip = if parts.get(2).is_some_and(|p| p == "refs") && parts.get(3).is_some_and(|p| p == "heads" || p == "tags") {
        4
    } else {
        2
    };
    let (owner, repo, rref) = (parts.first()?, parts.get(1)?, parts.get(skip)?);
    let path = parts.get(skip + 1..)?.join("/");
    if owner.is_empty() || repo.is_empty() || rref.is_empty() || path.is_empty() || path.ends_with('/') {
        return None;
    }
    Some(RawFile {
        owner: owner.clone(),
        repo: repo.clone(),
        rref: rref.clone(),
        path,
    })
}

/// A percent-encoded part of a URL path, decoded (`+` stays a plus).
pub(super) fn decode(s: &str) -> String {
    url::form_urlencoded::parse(format!("x={}", s.replace('+', "%2B")).as_bytes())
        .next()
        .map(|(_, v)| v.into_owned())
        .unwrap_or_else(|| s.to_string())
}

/// Percent-encode for a URL path; `/` and `:` stay (folders, `<ref>:<folder>`).
fn encode(s: &str) -> String {
    s.bytes()
        .map(|b| {
            if b.is_ascii_alphanumeric() || b"-._~/:".contains(&b) {
                (b as char).to_string()
            } else {
                format!("%{b:02X}")
            }
        })
        .collect()
}

/// What to tell the model about a raw GitHub address that answered 404: where
/// files of that name are, or which branches and tags are like the one asked
/// for. `None` when it isn't a GitHub file or GitHub's API didn't answer.
pub async fn not_found(url: &Url) -> Option<String> {
    let file = raw_file(url)?;
    tokio::time::timeout(TIMEOUT, hint(file)).await.ok().flatten()
}

/// An answer of GitHub's API.
enum Answer {
    Found(Value),
    /// 404 and the like: no such repository, ref or folder.
    Missing,
    /// No answer, a rate limit, or something unexpected.
    Unavailable,
}

/// Ask GitHub's API; `path` is encoded already (`encode`), with any query.
async fn api(path: &str) -> Answer {
    let Ok(client) = super::web::CLIENT.as_ref() else {
        return Answer::Unavailable;
    };
    let url = format!("{}{path}", api_base());
    let Ok(resp) = client
        .get(url.as_str())
        .header("accept", "application/vnd.github+json")
        .header("x-github-api-version", "2022-11-28")
        .send()
        .await
    else {
        return Answer::Unavailable;
    };
    match resp.status().as_u16() {
        200 => {}
        // 409: an empty repository; 422: a ref that isn't one.
        404 | 409 | 422 => return Answer::Missing,
        _ => return Answer::Unavailable,
    }
    let mut body = Vec::new();
    let mut stream = resp.bytes_stream();
    while let Some(chunk) = stream.next().await {
        let Ok(chunk) = chunk else { return Answer::Unavailable };
        body.extend_from_slice(&chunk);
        if body.len() > MAX_ANSWER {
            return Answer::Unavailable;
        }
    }
    serde_json::from_slice(&body).map_or(Answer::Unavailable, Answer::Found)
}

/// The tree of `rref`, or of its `folder`, with everything under it.
async fn tree(full: &str, rref: &str, folder: Option<&str>) -> Answer {
    // A ref's own slashes are encoded; a folder's separate its parts.
    let rref = encode(rref).replace('/', "%2F");
    let at = match folder {
        Some(f) => format!("{rref}:{}", encode(f)),
        None => rref,
    };
    api(&format!("/repos/{}/git/trees/{at}?recursive=1", encode(full))).await
}

/// What a look for the file in one ref found.
#[derive(Debug, PartialEq)]
enum Search {
    /// Files with its name or one like it (`named`), best first, as paths from
    /// the repository's top.
    Files(Vec<String>),
    /// None like it: the entries of the folder asked for (`None`: no such
    /// folder), and whether GitHub's list of the repository's files was cut short.
    NoFile { folder: Option<Vec<String>>, cut: bool },
    /// The file is there after all.
    There,
    /// No such branch, tag or commit.
    NoRef,
    Unavailable,
}

async fn search(full: &str, rref: &str, path: &str) -> Search {
    let (dir, name) = path.rsplit_once('/').unwrap_or(("", path));
    if !dir.is_empty() {
        match tree(full, rref, Some(dir)).await {
            Answer::Found(t) => {
                let files = named(&t, dir, name);
                if files.iter().any(|f| f == path) {
                    return Search::There;
                }
                // Only a file of its very name ends the look here: one merely
                // like it may stand beside the real one elsewhere.
                if files.iter().any(|f| file_name(f) == name) {
                    return Search::Files(rank(files, path));
                }
            }
            // No such folder (or ref): the whole tree says which.
            Answer::Missing => {}
            Answer::Unavailable => return Search::Unavailable,
        }
    }
    match tree(full, rref, None).await {
        Answer::Found(t) => look_in(&t, path),
        Answer::Missing => Search::NoRef,
        Answer::Unavailable => Search::Unavailable,
    }
}

/// Look for `path`'s file in a whole repository's tree.
fn look_in(tree: &Value, path: &str) -> Search {
    let (dir, name) = path.rsplit_once('/').unwrap_or(("", path));
    let files = named(tree, "", name);
    if files.iter().any(|f| f == path) {
        return Search::There;
    }
    if !files.is_empty() {
        return Search::Files(rank(files, path));
    }
    Search::NoFile {
        folder: folder_entries(tree, dir),
        cut: tree["truncated"].as_bool().unwrap_or(false),
    }
}

fn file_name(path: &str) -> &str {
    path.rsplit('/').next().unwrap_or(path)
}

/// Files in `tree` (under `base`) named `name`, case aside, or like it: the
/// same extension, and one name the other's start (`signal_x86_64.c` for
/// `signal.c`, `SunLightShadow.js` for `SunLightShadows.js`).
fn named(tree: &Value, base: &str, name: &str) -> Vec<String> {
    let blobs = tree["tree"].as_array().into_iter().flatten().filter(|e| e["type"] == "blob");
    blobs
        .filter_map(|e| e["path"].as_str())
        .filter(|p| alike(file_name(p), name))
        .map(|p| if base.is_empty() { p.to_string() } else { format!("{base}/{p}") })
        .collect()
}

fn alike(found: &str, wanted: &str) -> bool {
    if found.eq_ignore_ascii_case(wanted) {
        return true;
    }
    let split = |n: &str| -> (String, String) {
        let n = n.to_lowercase();
        match n.rsplit_once('.') {
            Some((stem, ext)) if !stem.is_empty() => (stem.to_string(), ext.to_string()),
            _ => (n, String::new()),
        }
    };
    let ((a, ax), (b, bx)) = (split(found), split(wanted));
    ax == bx && a.len().min(b.len()) >= 4 && (a.starts_with(&b) || b.starts_with(&a))
}

/// Best first: the most folders in common with the path asked for, then its
/// very name, then the name that starts the most like it, then the shortest.
fn rank(mut files: Vec<String>, path: &str) -> Vec<String> {
    let (dirs, name) = path.rsplit_once('/').unwrap_or(("", path));
    let wanted: Vec<&str> = dirs.split('/').filter(|d| !d.is_empty()).collect();
    let common = |f: &str| f.split('/').filter(|d| wanted.contains(d)).count();
    let lower = name.to_lowercase();
    let start = |f: &str| file_name(f).to_lowercase().chars().zip(lower.chars()).take_while(|(x, y)| x == y).count();
    files.sort_by(|a, b| {
        common(b)
            .cmp(&common(a))
            .then((file_name(b) == name).cmp(&(file_name(a) == name)))
            .then(start(b).cmp(&start(a)))
            .then(a.len().cmp(&b.len()))
            .then(a.cmp(b))
    });
    files
}

/// The entries directly in `dir` (folders with a `/`), or `None` if the tree
/// has no such folder.
fn folder_entries(tree: &Value, dir: &str) -> Option<Vec<String>> {
    let entries = tree["tree"].as_array()?;
    let prefix = if dir.is_empty() { String::new() } else { format!("{dir}/") };
    if !dir.is_empty() && !entries.iter().any(|e| e["type"] == "tree" && e["path"] == dir) {
        return None;
    }
    Some(
        entries
            .iter()
            .filter_map(|e| {
                let rest = e["path"].as_str()?.strip_prefix(&prefix)?;
                (!rest.contains('/')).then(|| if e["type"] == "tree" { format!("{rest}/") } else { rest.to_string() })
            })
            .collect(),
    )
}

/// The repository's branches and tags, by name.
async fn refs(full: &str) -> Vec<String> {
    let mut names = Vec::new();
    for kind in ["heads", "tags"] {
        if let Answer::Found(Value::Array(a)) = api(&format!("/repos/{}/git/matching-refs/{kind}", encode(full))).await {
            let prefix = format!("refs/{kind}/");
            names.extend(a.iter().filter_map(|r| r["ref"].as_str()?.strip_prefix(&prefix).map(str::to_string)));
        }
    }
    names
}

/// Branches and tags whose names hold `wanted`: those that are it with a prefix
/// (`wine-10.0`, `v10.0` for `10.0`) first, then the shortest.
fn similar_refs(names: &[String], wanted: &str) -> Vec<String> {
    let w = wanted.to_lowercase();
    let mut like: Vec<&String> = names.iter().filter(|n| n.to_lowercase().contains(&w)).collect();
    like.sort_by(|a, b| prefixed(b, wanted).cmp(&prefixed(a, wanted)).then(a.len().cmp(&b.len())).then(a.cmp(b)));
    like.into_iter().take(SHOWN).cloned().collect()
}

/// `name` is `wanted` with a prefix that ends at a separator or a `v`.
fn prefixed(name: &str, wanted: &str) -> bool {
    let (n, w) = (name.to_lowercase(), wanted.to_lowercase());
    n.len() > w.len()
        && n.ends_with(&w)
        && n[..n.len() - w.len()].ends_with(['-', '_', '/', '.', 'v'])
}

fn raw_url(full: &str, rref: &str, path: &str) -> String {
    let s = format!("{}/{full}/{rref}/{path}", raw_base());
    Url::parse(&s).map(|u| u.to_string()).unwrap_or(s)
}

async fn hint(mut f: RawFile) -> Option<String> {
    let asked = format!("{}/{}", f.owner, f.repo);
    let repo = match api(&format!("/repos/{}", encode(&asked))).await {
        Answer::Found(v) => v,
        Answer::Missing => return Some(format!("There is no public GitHub repository {asked}.")),
        Answer::Unavailable => return None,
    };
    let full = repo["full_name"].as_str().unwrap_or(&asked).to_string();
    let default = repo["default_branch"].as_str().unwrap_or("main").to_string();
    let mut said = Vec::new();
    if !full.eq_ignore_ascii_case(&asked) {
        said.push(format!("The repository is now {full}."));
    }
    let mut found = search(&full, &f.rref, &f.path).await;
    let mut ref_changed = false;
    if found == Search::NoRef {
        let names = refs(&full).await;
        let whole = format!("{}/{}", f.rref, f.path);
        // A branch or tag with slashes ("release/1.2") reads as a ref and folders.
        let slashed = names
            .iter()
            .filter(|n| n.contains('/') && whole.starts_with(&format!("{n}/")))
            .max_by_key(|n| n.len());
        if let Some(name) = slashed {
            f.path = whole[name.len() + 1..].to_string();
            f.rref = name.clone();
        } else {
            let like = similar_refs(&names, &f.rref);
            let mut s = format!("{full} has no branch or tag \"{}\" (its default branch is {default}).", f.rref);
            if !like.is_empty() {
                s.push_str(&format!(" Branches and tags like it: {}.", like.join(", ")));
            }
            said.push(s);
            f.rref = like.iter().find(|n| prefixed(n, &f.rref)).cloned().unwrap_or(default);
            ref_changed = true;
        }
        found = search(&full, &f.rref, &f.path).await;
    }
    let name = f.path.rsplit('/').next().unwrap_or(&f.path).to_string();
    match found {
        Search::Files(files) => {
            if !ref_changed {
                said.push(format!("{full} has no {} at {}.", f.path, f.rref));
            }
            let list: Vec<String> = files.iter().take(SHOWN).map(|p| format!("{p} ({})", raw_url(&full, &f.rref, p))).collect();
            let more = match files.len().saturating_sub(SHOWN) {
                0 => String::new(),
                n => format!(" (and {n} more)"),
            };
            let named = if files.iter().take(SHOWN).all(|p| file_name(p) == name) { "named" } else { "named like" };
            said.push(format!("Files {named} {name} at {}: {}{more}.", f.rref, list.join(", ")));
        }
        // The address asked for named another ref: the file is at the one found.
        Search::There if ref_changed => said.push(format!("It is at {}: {}", f.rref, raw_url(&full, &f.rref, &f.path))),
        Search::There => {}
        Search::NoFile { folder, cut } => {
            let mut s = format!("{full} has no file named {name} at {}", f.rref);
            if cut {
                s.push_str(" in the part of it GitHub lists (the repository is too large to list whole)");
            }
            s.push('.');
            let dir = f.path.rsplit_once('/').map_or("", |(d, _)| d);
            match folder {
                Some(entries) if !dir.is_empty() && !entries.is_empty() => {
                    let more = if entries.len() > FOLDER_SHOWN { ", …" } else { "" };
                    let shown: Vec<&str> = entries.iter().take(FOLDER_SHOWN).map(String::as_str).collect();
                    s.push_str(&format!(" The folder {dir}/ has: {}{more}.", shown.join(", ")));
                }
                None if !dir.is_empty() && !cut => s.push_str(&format!(" There is no folder {dir}/.")),
                _ => {}
            }
            said.push(s);
        }
        Search::NoRef | Search::Unavailable => {}
    }
    (!said.is_empty()).then(|| said.join(" "))
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn url(s: &str) -> Url {
        Url::parse(s).unwrap()
    }

    #[test]
    fn raw_addresses_name_a_file() {
        let f = raw_file_on(&url("https://raw.githubusercontent.com/torvalds/linux/master/drivers/input/uinput.c"), RAW).unwrap();
        assert_eq!((f.owner.as_str(), f.repo.as_str(), f.rref.as_str(), f.path.as_str()), ("torvalds", "linux", "master", "drivers/input/uinput.c"));
        // GitHub's Raw button.
        let f = raw_file_on(&url("https://raw.githubusercontent.com/o/r/refs/heads/main/src/a%20b+c.rs?token=x"), RAW).unwrap();
        assert_eq!((f.rref.as_str(), f.path.as_str()), ("main", "src/a b+c.rs"));
        assert_eq!(raw_file_on(&url("https://raw.githubusercontent.com/o/r/main"), RAW), None);
        assert_eq!(raw_file_on(&url("https://example.com/o/r/main/a.c"), RAW), None);
        // A stand-in's address.
        let f = raw_file_on(&url("http://127.0.0.1:9/raw/o/r/v1/a.c"), "http://127.0.0.1:9/raw").unwrap();
        assert_eq!((f.repo.as_str(), f.path.as_str()), ("r", "a.c"));
    }

    fn tree(paths: &[&str], truncated: bool) -> Value {
        let entries: Vec<Value> = paths
            .iter()
            .map(|p| match p.strip_suffix('/') {
                Some(d) => json!({"path": d, "type": "tree"}),
                None => json!({"path": p, "type": "blob"}),
            })
            .collect();
        json!({"tree": entries, "truncated": truncated})
    }

    #[test]
    fn files_of_the_name_are_found_best_first() {
        let t = tree(&["dlls/", "dlls/ntdll/", "dlls/ntdll/unix/", "dlls/ntdll/unix/signal.c", "server/", "server/signal.c", "README"], false);
        assert_eq!(
            look_in(&t, "ntdll/unix/signal.c"),
            Search::Files(vec!["dlls/ntdll/unix/signal.c".into(), "server/signal.c".into()])
        );
        assert_eq!(look_in(&t, "server/signal.c"), Search::There);
        // A folder's tree gives paths from that folder.
        let sub = tree(&["misc/", "misc/uinput.c", "joystick/"], false);
        assert_eq!(named(&sub, "drivers/input", "uinput.c"), ["drivers/input/misc/uinput.c"]);
        assert_eq!(named(&t, "", "readme"), ["README"]);
        // Names like it, in the folders asked for, come before the very name elsewhere
        // (Wine 10.0 has no ntdll/unix/signal.c: one per processor).
        let wine = tree(&["dlls/ntdll/unix/signal_x86_64.c", "dlls/ntdll/unix/signal_i386.c", "dlls/ntdll/unix/signal.h", "server/signal.c", "dlls/ntdll/unix/sig.c"], false);
        assert_eq!(
            look_in(&wine, "ntdll/unix/signal.c"),
            Search::Files(vec!["dlls/ntdll/unix/signal_i386.c".into(), "dlls/ntdll/unix/signal_x86_64.c".into(), "server/signal.c".into()])
        );
        let three = tree(&["lights/SunLight.js", "lights/SunLightShadow.js"], false);
        assert_eq!(look_in(&three, "lights/SunLightShadows.js"), Search::Files(vec!["lights/SunLightShadow.js".into(), "lights/SunLight.js".into()]));
        assert!(alike("SunLightShadow.js", "SunLightShadows.js") && !alike("Sun.js", "SunLight.js") && !alike("signal.h", "signal.c"));
    }

    #[test]
    fn a_missing_file_shows_its_folder() {
        let t = tree(&["src/", "src/main.rs", "src/web/", "src/web/mod.rs"], false);
        assert_eq!(
            look_in(&t, "src/fetch.rs"),
            Search::NoFile { folder: Some(vec!["main.rs".into(), "web/".into()]), cut: false }
        );
        assert_eq!(look_in(&t, "lib/fetch.rs"), Search::NoFile { folder: None, cut: false });
        assert_eq!(look_in(&tree(&[], true), "a/b.c"), Search::NoFile { folder: None, cut: true });
    }

    #[test]
    fn refs_like_the_one_asked_for() {
        let names: Vec<String> = ["master", "wine-10.0-rc1", "wine-10.0", "wine-110.0", "stable-10.0", "wine-10.01"].map(String::from).to_vec();
        assert_eq!(similar_refs(&names, "10.0"), ["wine-10.0", "stable-10.0", "wine-10.01", "wine-110.0", "wine-10.0-rc1"]);
        assert!(prefixed("v1.2", "1.2") && prefixed("release/1.2", "1.2") && !prefixed("v11.2", "1.2") && !prefixed("1.2", "1.2"));
    }

    #[test]
    fn api_paths_are_encoded() {
        assert_eq!(encode("main:src/a b?x"), "main:src/a%20b%3Fx");
    }
}
