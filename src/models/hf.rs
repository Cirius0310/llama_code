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

/// A repo in the Hub's search results.
#[derive(Debug, Clone, Deserialize, PartialEq, Default)]
#[serde(rename_all = "camelCase")]
pub struct RepoInfo {
    pub id: String,
    #[serde(default)]
    pub downloads: u64,
    #[serde(default)]
    pub likes: u64,
    /// When the repo last changed (ISO 8601).
    #[serde(default)]
    pub last_modified: Option<String>,
    #[serde(default)]
    pub created_at: Option<String>,
    #[serde(default, rename = "pipeline_tag")]
    pub pipeline_tag: Option<String>,
    #[serde(default)]
    pub tags: Vec<String>,
    /// What the Hub read from the repo's GGUF files.
    #[serde(default)]
    pub gguf: Option<GgufSummary>,
}

/// The Hub's summary of a repo's GGUF files.
#[derive(Debug, Clone, Deserialize, PartialEq, Default)]
pub struct GgufSummary {
    /// Parameters.
    #[serde(default)]
    pub total: Option<u64>,
    /// Trained context, in tokens.
    #[serde(default)]
    pub context_length: Option<u64>,
}

impl RepoInfo {
    /// "unsloth/Qwen3-8B-GGUF" -> "unsloth".
    pub fn author(&self) -> &str {
        self.id.split_once('/').map_or("", |(a, _)| a)
    }

    /// "unsloth/Qwen3-8B-GGUF" -> "Qwen3-8B".
    pub fn name(&self) -> &str {
        let n = self.id.split_once('/').map_or(self.id.as_str(), |(_, n)| n);
        for suffix in ["-GGUF", "_GGUF", "-gguf", "_gguf", ".GGUF", "-Gguf"] {
            if let Some(stripped) = n.strip_suffix(suffix) {
                return stripped;
            }
        }
        n
    }

    pub fn params(&self) -> Option<u64> {
        self.gguf.as_ref()?.total.filter(|n| *n > 0)
    }

    pub fn context(&self) -> Option<u64> {
        self.gguf.as_ref()?.context_length.filter(|n| *n > 0)
    }

    /// Reads images (its models take image input).
    pub fn vision(&self) -> bool {
        self.pipeline_tag.as_deref() == Some("image-text-to-text")
            || self.tags.iter().any(|t| t == "image-text-to-text" || t == "vision")
    }

    /// When it last changed (or was made).
    pub fn updated(&self) -> Option<chrono::DateTime<chrono::Utc>> {
        let t = self.last_modified.as_deref().or(self.created_at.as_deref())?;
        chrono::DateTime::parse_from_rfc3339(t).ok().map(|t| t.to_utc())
    }
}

/// How search results are ordered.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum RepoSort {
    /// What people are downloading and liking lately.
    #[default]
    Trending,
    Downloads,
    Likes,
    Newest,
}

impl RepoSort {
    fn key(self) -> &'static str {
        match self {
            RepoSort::Trending => "trendingScore",
            RepoSort::Downloads => "downloads",
            RepoSort::Likes => "likes",
            RepoSort::Newest => "createdAt",
        }
    }
}

/// GGUF repos matching `query` (all of them when it is empty), in `sort` order.
pub async fn search(query: &str, sort: RepoSort) -> Result<Vec<RepoInfo>> {
    let mut params = vec![
        ("filter", "gguf"),
        ("sort", sort.key()),
        ("direction", "-1"),
        ("limit", "40"),
    ];
    let query = query.trim();
    if !query.is_empty() {
        params.push(("search", query));
    }
    // Only what the page shows (the GGUF summary has the chat template too).
    for field in ["downloads", "likes", "lastModified", "createdAt", "pipeline_tag", "tags", "gguf"] {
        params.push(("expand[]", field));
    }
    let resp = authed(client().get(format!("{}/api/models", hub())).query(&params))
        .send()
        .await?;
    if !resp.status().is_success() {
        bail!("Hugging Face search failed: {}", resp.status());
    }
    Ok(resp.json().await?)
}

/// The repo's page on the Hub.
pub fn repo_url(repo: &str) -> String {
    format!("{}/{repo}", hub())
}

/// 27_320_697_856 -> "27.3B", 600_000_000 -> "600M".
pub fn params_label(n: u64) -> String {
    let f = n as f64;
    if f >= 1e9 {
        let v = format!("{:.1}", f / 1e9);
        format!("{}B", v.trim_end_matches(".0"))
    } else {
        format!("{:.0}M", f / 1e6)
    }
}

/// 8_584_848 -> "8.6M", 7294 -> "7.3K", 512 -> "512".
pub fn count_label(n: u64) -> String {
    let f = n as f64;
    let short = |v: f64, unit: &str| {
        let s = if v < 10.0 { format!("{v:.1}") } else { format!("{v:.0}") };
        format!("{}{unit}", s.trim_end_matches(".0"))
    };
    if f >= 1e6 {
        short(f / 1e6, "M")
    } else if f >= 1e3 {
        short(f / 1e3, "K")
    } else {
        n.to_string()
    }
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
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Variant {
    pub repo: String,
    pub label: String,
    pub files: Vec<RemoteFile>,
    pub total_size: u64,
    /// Bytes llama.cpp reads from disk as needed instead of loading them: a split
    /// file holding only a per-layer embedding table over 4 GiB (Qwen4's n-gram
    /// table). Found by [`repo_files`]; 0 elsewhere.
    pub on_disk: u64,
}

impl Variant {
    /// What has to fit in GPU memory and RAM.
    pub fn loaded_size(&self) -> u64 {
        self.total_size.saturating_sub(self.on_disk)
    }
}

pub async fn list_variants(repo: &str) -> Result<Vec<Variant>> {
    Ok(group_variants(repo, list_gguf_files(repo).await?))
}

/// A repo's downloadable models and its vision projectors (best first).
#[derive(Debug, Clone, PartialEq, Default)]
pub struct RepoFiles {
    pub variants: Vec<Variant>,
    pub mmproj: Vec<RemoteFile>,
}

pub async fn repo_files(repo: &str) -> Result<RepoFiles> {
    let files = list_gguf_files(repo).await?;
    let mut mmproj: Vec<RemoteFile> = files.iter().filter(|f| is_mmproj(&f.path)).cloned().collect();
    mmproj.sort_by_key(|f| mmproj_rank(repo, &f.path));
    let mut variants = group_variants(repo, files);
    let on_disk = futures::future::join_all(variants.iter().map(on_disk_bytes)).await;
    for (v, n) in variants.iter_mut().zip(on_disk) {
        v.on_disk = n;
    }
    Ok(RepoFiles { variants, mmproj })
}

/// [`Variant::on_disk`]: the last file of a split variant when its header shows
/// only the per-layer embedding table (Unsloth's Qwen4 quants: `-00002-of-00002`).
/// Reads the first 64 KiB of that file; answers are kept for the session, and a
/// failed read counts nothing.
async fn on_disk_bytes(v: &Variant) -> u64 {
    static SEEN: LazyLock<Mutex<std::collections::HashMap<String, bool>>> = LazyLock::new(Default::default);
    let Some(f) = v.files.last().filter(|f| v.files.len() > 1 && f.size > crate::models::gguf::LAZY_TABLE_MIN)
    else {
        return 0;
    };
    let url = file_url(&v.repo, &f.path);
    let known = SEEN.lock().unwrap().get(&url).copied();
    let table = match known {
        Some(t) => t,
        None => {
            let head = tokio::time::timeout(Duration::from_secs(10), file_head(&url, 64 << 10)).await;
            let Ok(Ok(head)) = head else { return 0 };
            let t = crate::models::gguf::holds_only_per_layer_table(&head);
            SEEN.lock().unwrap().insert(url, t);
            t
        }
    };
    if table { f.size } else { 0 }
}

/// The first `n` bytes of the file at `url` (fewer if it is shorter). Stops
/// reading after `n` even when the server ignores the range.
async fn file_head(url: &str, n: usize) -> Result<Vec<u8>> {
    let mut resp = authed_get(url)
        .header(reqwest::header::RANGE, format!("bytes=0-{}", n - 1))
        .send()
        .await?
        .error_for_status()?;
    let mut out = Vec::with_capacity(n);
    while out.len() < n {
        match resp.chunk().await? {
            Some(c) => out.extend_from_slice(&c),
            None => break,
        }
    }
    out.truncate(n);
    Ok(out)
}

fn is_mmproj(path: &str) -> bool {
    path.rsplit('/').next().unwrap_or("").to_lowercase().contains("mmproj")
}

/// A vision projector file as something to download like a model.
pub fn mmproj_variant(repo: &str, f: &RemoteFile) -> Variant {
    Variant {
        repo: repo.to_string(),
        label: f.path.trim_end_matches(".gguf").to_string(),
        total_size: f.size,
        files: vec![f.clone()],
        ..Default::default()
    }
}

/// Vision projector files in a repo, best first (F16, BF16, Q8, others; BF16
/// first for models that want it, [`crate::models::download::prefers_bf16_projector`]).
pub async fn list_mmproj(repo: &str) -> Result<Vec<RemoteFile>> {
    let mut v: Vec<RemoteFile> = list_gguf_files(repo)
        .await?
        .into_iter()
        .filter(|f| is_mmproj(&f.path))
        .collect();
    v.sort_by_key(|f| mmproj_rank(repo, &f.path));
    Ok(v)
}

/// Order of a projector file of `repo` among its others (lowest first).
pub fn mmproj_rank(repo: &str, path: &str) -> u8 {
    let n = path.rsplit('/').next().unwrap_or(path).to_lowercase();
    let bf16_first = crate::models::download::prefers_bf16_projector(repo);
    if n.contains("bf16") {
        if bf16_first { 0 } else { 1 }
    } else if n.contains("f16") {
        if bf16_first { 1 } else { 0 }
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

/// Group shard files (`name-00001-of-00003.gguf`) and skip vision projectors and
/// MTP heads on their own (Unsloth's `MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf`: the quants
/// carry that head already, and it is no model by itself).
pub fn group_variants(repo: &str, files: Vec<RemoteFile>) -> Vec<Variant> {
    static SHARD: LazyLock<regex::Regex> =
        LazyLock::new(|| regex::Regex::new(r"(?i)-(\d{5})-of-(\d{5})\.gguf$").unwrap());
    let shard = &*SHARD;
    let mut groups: BTreeMap<String, Vec<RemoteFile>> = BTreeMap::new();
    for f in files {
        let name = f.path.rsplit('/').next().unwrap_or(&f.path).to_lowercase();
        if name.starts_with("mmproj") || name.contains("-mmproj") || name.starts_with("mtp-") {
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
                ..Default::default()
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
        let r = |path| mmproj_rank("unsloth/Qwen3.5-9B-GGUF", path);
        assert!(r("mmproj-F16.gguf") < r("mmproj-BF16.gguf"));
        assert!(r("mmproj-BF16.gguf") < r("mmproj-Q8_0.gguf"));
        // Qwen4's projector in its own precision.
        let r = |path| mmproj_rank("unsloth/Qwen4-35B-A3B-GGUF", path);
        assert!(r("mmproj-BF16.gguf") < r("mmproj-F16.gguf"));
        assert!(r("mmproj-F16.gguf") < r("mmproj-F32.gguf"));
    }

    #[test]
    fn reads_search_results() {
        let json = r#"[{"id":"unsloth/Qwen3.8-27B-GGUF","downloads":8584848,"likes":7294,
            "lastModified":"2026-11-12T02:15:52.000Z","pipeline_tag":"image-text-to-text",
            "gguf":{"total":27320697856,"architecture":"qwen35","context_length":262144,"chat_template":"..."},
            "tags":["gguf"]},{"id":"someone/tiny_gguf"}]"#;
        let r: Vec<RepoInfo> = serde_json::from_str(json).unwrap();
        assert_eq!(r[0].author(), "unsloth");
        assert_eq!(r[0].name(), "Qwen3.8-27B");
        assert_eq!(r[0].params(), Some(27_320_697_856));
        assert_eq!(r[0].context(), Some(262_144));
        assert!(r[0].vision());
        assert_eq!(r[0].updated().unwrap().to_rfc3339(), "2026-11-12T02:15:52+00:00");
        assert_eq!(r[1].name(), "tiny");
        assert_eq!((r[1].params(), r[1].updated(), r[1].vision()), (None, None, false));
        assert_eq!(params_label(27_320_697_856), "27.3B");
        assert_eq!(params_label(8_000_000_000), "8B");
        assert_eq!(params_label(600_000_000), "600M");
        assert_eq!(count_label(8_584_848), "8.6M");
        assert_eq!(count_label(17_294), "17K");
        assert_eq!(count_label(7_294), "7.3K");
        assert_eq!(count_label(512), "512");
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
            // An MTP head on its own, no model.
            RemoteFile {
                path: "MTP/mtp-m-Q8_0.gguf".into(),
                size: 2,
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
