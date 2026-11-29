//! Hugging Face Hub API: search GGUF repos and list their quantizations.

use std::collections::BTreeMap;
use std::sync::{LazyLock, Mutex, OnceLock};
use std::time::{Duration, Instant};

use anyhow::{Result, bail};
use serde::Deserialize;

/// The Hub, or `LLAMA_CODE_HF_URL` (a stand-in for tests).
fn hub() -> String {
    std::env::var("LLAMA_CODE_HF_URL")
        .ok()
        .map(|u| u.trim_end_matches('/').to_string())
        .filter(|u| !u.is_empty())
        .unwrap_or_else(|| "https://huggingface.co".into())
}

/// How long a looked-up token is reused before checking again (so logging in
/// with `huggingface-cli` while the app runs still takes effect).
const TOKEN_TTL: Duration = Duration::from_secs(60);

/// HF token from `HF_TOKEN` or the huggingface-cli cache, used for gated repos.
/// Cached: parallel downloads ask for it on every chunk request.
pub fn token() -> Option<String> {
    static CACHE: Mutex<Option<(Instant, Option<String>)>> = Mutex::new(None);
    let mut cache = CACHE.lock().unwrap();
    if let Some((at, t)) = cache.as_ref()
        && at.elapsed() < TOKEN_TTL
    {
        return t.clone();
    }
    let t = read_token();
    *cache = Some((Instant::now(), t.clone()));
    t
}

fn read_token() -> Option<String> {
    if let Ok(t) = std::env::var("HF_TOKEN")
        && !t.trim().is_empty()
    {
        return Some(t.trim().to_string());
    }
    let path = dirs::home_dir()?.join(".cache/huggingface/token");
    std::fs::read_to_string(path)
        .ok()
        .map(|t| t.trim().to_string())
        .filter(|t| !t.is_empty())
}

/// Shared HTTP client (one connection pool). The timeouts make a stalled
/// connection fail, so downloads retry or resume instead of hanging forever.
pub fn client() -> reqwest::Client {
    static CLIENT: OnceLock<reqwest::Client> = OnceLock::new();
    CLIENT
        .get_or_init(|| {
            reqwest::Client::builder()
                .user_agent(concat!("llama_code/", env!("CARGO_PKG_VERSION")))
                .connect_timeout(Duration::from_secs(15))
                .read_timeout(Duration::from_secs(30))
                .build()
                .expect("http client")
        })
        .clone()
}

/// Client for the ranged requests of a parallel download. HTTP/1.1 only: over
/// HTTP/2 the CDN multiplexes every range onto one TCP connection, which is no
/// faster than a single stream (27 MB/s for 8 ranges, against 72 MB/s over 8
/// HTTP/1.1 connections, measured on Hugging Face's CDN).
pub fn download_client() -> reqwest::Client {
    static CLIENT: OnceLock<reqwest::Client> = OnceLock::new();
    CLIENT
        .get_or_init(|| {
            reqwest::Client::builder()
                .user_agent(concat!("llama_code/", env!("CARGO_PKG_VERSION")))
                .connect_timeout(Duration::from_secs(15))
                .read_timeout(Duration::from_secs(30))
                .http1_only()
                .pool_max_idle_per_host(32)
                .build()
                .expect("http client")
        })
        .clone()
}

/// GET on the download client, with the user's token (dropped on the redirect to
/// the CDN, which is another host).
pub fn download_get(url: &str) -> reqwest::RequestBuilder {
    authed(download_client().get(url))
}

fn authed(req: reqwest::RequestBuilder) -> reqwest::RequestBuilder {
    match token() {
        Some(t) => req.bearer_auth(t),
        None => req,
    }
}

#[derive(Debug, Clone, Deserialize, PartialEq)]
pub struct RepoInfo {
    pub id: String,
    #[serde(default)]
    pub downloads: u64,
    #[serde(default)]
    pub likes: u64,
}

pub async fn search(query: &str) -> Result<Vec<RepoInfo>> {
    let resp = authed(client().get(format!("{}/api/models", hub())).query(&[
        ("search", query),
        ("filter", "gguf"),
        ("sort", "downloads"),
        ("direction", "-1"),
        ("limit", "40"),
    ]))
    .send()
    .await?;
    if !resp.status().is_success() {
        bail!("HF search failed: {}", resp.status());
    }
    Ok(resp.json().await?)
}

#[derive(Debug, Clone, Deserialize)]
struct TreeEntry {
    #[serde(rename = "type")]
    kind: String,
    path: String,
    #[serde(default)]
    size: u64,
    #[serde(default)]
    lfs: Option<LfsInfo>,
}

#[derive(Debug, Clone, Deserialize)]
struct LfsInfo {
    size: u64,
    /// SHA-256 of the file's contents.
    #[serde(default)]
    oid: Option<String>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct RemoteFile {
    pub path: String,
    pub size: u64,
    /// SHA-256 (hex) from the Hub, to check the download.
    pub sha256: Option<String>,
}

/// One downloadable model variant (a quantization), possibly split into shards.
#[derive(Debug, Clone, PartialEq)]
pub struct Variant {
    pub repo: String,
    pub label: String,
    pub files: Vec<RemoteFile>,
    pub total_size: u64,
}

pub async fn list_variants(repo: &str) -> Result<Vec<Variant>> {
    Ok(group_variants(repo, list_gguf_files(repo).await?))
}

/// Vision projector files in a repo, best first (F16, BF16, Q8, others).
pub async fn list_mmproj(repo: &str) -> Result<Vec<RemoteFile>> {
    let mut v: Vec<RemoteFile> = list_gguf_files(repo)
        .await?
        .into_iter()
        .filter(|f| {
            f.path
                .rsplit('/')
                .next()
                .unwrap_or("")
                .to_lowercase()
                .contains("mmproj")
        })
        .collect();
    v.sort_by_key(|f| mmproj_rank(&f.path));
    Ok(v)
}

pub fn mmproj_rank(path: &str) -> u8 {
    let n = path.rsplit('/').next().unwrap_or(path).to_lowercase();
    if n.contains("bf16") {
        1
    } else if n.contains("f16") {
        0
    } else if n.contains("q8") {
        2
    } else {
        3
    }
}

/// Hugging Face repo a local model came from, judging by its folder.
pub fn repo_for_model(path: &std::path::Path) -> Option<String> {
    for dir in path.ancestors().skip(1) {
        let name = dir.file_name()?.to_string_lossy().to_string();
        if let Some(rest) = name.strip_prefix("models--") {
            return Some(rest.replacen("--", "/", 1));
        }
        if name.contains("__") && dir.parent().is_some_and(|p| p.ends_with("models")) {
            return Some(name.replacen("__", "/", 1));
        }
    }
    None
}

async fn list_gguf_files(repo: &str) -> Result<Vec<RemoteFile>> {
    Ok(list_files(repo)
        .await?
        .into_iter()
        .filter(|f| f.path.to_lowercase().ends_with(".gguf"))
        .collect())
}

/// Every file in `repo` (main branch), with sizes and SHA-256 sums of LFS files.
pub async fn list_files(repo: &str) -> Result<Vec<RemoteFile>> {
    let resp = authed(
        client()
            .get(format!("{}/api/models/{repo}/tree/main", hub()))
            .query(&[("recursive", "true")]),
    )
    .send()
    .await?;
    if !resp.status().is_success() {
        bail!("could not list files of {repo}: {}", resp.status());
    }
    let entries: Vec<TreeEntry> = resp.json().await?;
    let files: Vec<RemoteFile> = entries
        .into_iter()
        .filter(|e| e.kind == "file")
        .map(|e| RemoteFile {
            size: e.lfs.as_ref().map(|l| l.size).unwrap_or(e.size),
            sha256: e
                .lfs
                .and_then(|l| l.oid)
                .filter(|o| o.len() == 64 && o.bytes().all(|b| b.is_ascii_hexdigit())),
            path: e.path,
        })
        .collect();
    Ok(files)
}

/// Group shard files (`name-00001-of-00003.gguf`) and skip vision projectors.
pub fn group_variants(repo: &str, files: Vec<RemoteFile>) -> Vec<Variant> {
    static SHARD: LazyLock<regex::Regex> =
        LazyLock::new(|| regex::Regex::new(r"(?i)-(\d{5})-of-(\d{5})\.gguf$").unwrap());
    let shard = &*SHARD;
    let mut groups: BTreeMap<String, Vec<RemoteFile>> = BTreeMap::new();
    for f in files {
        let name = f.path.rsplit('/').next().unwrap_or(&f.path).to_lowercase();
        if name.starts_with("mmproj") || name.contains("-mmproj") {
            continue;
        }
        let key = shard.replace(&f.path, "").to_string();
        let key = key.trim_end_matches(".gguf").to_string();
        groups.entry(key).or_default().push(f);
    }
    let mut out: Vec<Variant> = groups
        .into_iter()
        .map(|(key, mut files)| {
            files.sort_by(|a, b| a.path.cmp(&b.path));
            let label = key.rsplit('/').next().unwrap_or(&key).to_string();
            Variant {
                repo: repo.to_string(),
                total_size: files.iter().map(|f| f.size).sum(),
                label,
                files,
            }
        })
        .collect();
    out.sort_by_key(|v| v.total_size);
    out
}

pub fn file_url(repo: &str, path: &str) -> String {
    format!("{}/{repo}/resolve/main/{path}", hub())
}

pub fn authed_get(url: &str) -> reqwest::RequestBuilder {
    authed(client().get(url))
}

/// Coder models that work well with tool calling in llama.cpp.
pub const CURATED: &[(&str, &str)] = &[
    (
        "unsloth/Qwen3-Coder-30B-A3B-Instruct-GGUF",
        "MoE 30B/3B active, strong agentic coder",
    ),
    (
        "unsloth/Qwen3-4B-Instruct-2507-GGUF",
        "Small and fast, good for testing",
    ),
    (
        "unsloth/Devstral-Small-2507-GGUF",
        "24B dense, built for coding agents",
    ),
    (
        "unsloth/gpt-oss-20b-GGUF",
        "MoE 21B, native tool use + reasoning",
    ),
    ("Qwen/Qwen2.5-Coder-14B-Instruct-GGUF", "14B dense coder"),
];

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn repo_from_local_paths() {
        use std::path::Path;
        assert_eq!(
            repo_for_model(Path::new(
                "/home/u/.local/share/llama_code/models/unsloth__Inkling-2-Mini-GGUF/x.gguf"
            ))
            .as_deref(),
            Some("unsloth/Inkling-2-Mini-GGUF")
        );
        assert_eq!(
            repo_for_model(Path::new(
                "/home/u/.cache/huggingface/hub/models--Qwen--Qwen3-4B-GGUF/snapshots/abc/q.gguf"
            ))
            .as_deref(),
            Some("Qwen/Qwen3-4B-GGUF")
        );
        assert_eq!(repo_for_model(Path::new("/tmp/m.gguf")), None);
        assert!(mmproj_rank("mmproj-F16.gguf") < mmproj_rank("mmproj-BF16.gguf"));
        assert!(mmproj_rank("mmproj-BF16.gguf") < mmproj_rank("mmproj-Q8_0.gguf"));
    }

    #[test]
    fn groups_shards_and_skips_mmproj() {
        let files = vec![
            RemoteFile {
                path: "Q8_0/m-Q8_0-00001-of-00002.gguf".into(),
                size: 10,
                sha256: None,
            },
            RemoteFile {
                path: "Q8_0/m-Q8_0-00002-of-00002.gguf".into(),
                size: 5,
                sha256: None,
            },
            RemoteFile {
                path: "m-Q4_K_M.gguf".into(),
                size: 7,
                sha256: None,
            },
            RemoteFile {
                path: "mmproj-F16.gguf".into(),
                size: 1,
                sha256: None,
            },
        ];
        let v = group_variants("r", files);
        assert_eq!(v.len(), 2);
        assert_eq!(v[0].label, "m-Q4_K_M");
        assert_eq!(v[1].label, "m-Q8_0");
        assert_eq!(v[1].files.len(), 2);
        assert_eq!(v[1].total_size, 15);
    }
}
