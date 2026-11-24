//! Hugging Face Hub API: search GGUF repos and list their quantizations.

use std::collections::BTreeMap;

use anyhow::{Result, bail};
use serde::Deserialize;

const HUB: &str = "https://huggingface.co";

/// HF token from `HF_TOKEN` or the huggingface-cli cache, used for gated repos.
pub fn token() -> Option<String> {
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

pub fn client() -> reqwest::Client {
    reqwest::Client::builder()
        .user_agent(concat!("llama_code/", env!("CARGO_PKG_VERSION")))
        .build()
        .expect("http client")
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
    let resp = authed(client().get(format!("{HUB}/api/models")).query(&[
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
}

#[derive(Debug, Clone, PartialEq)]
pub struct RemoteFile {
    pub path: String,
    pub size: u64,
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
    let resp = authed(
        client()
            .get(format!("{HUB}/api/models/{repo}/tree/main"))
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
        .filter(|e| e.kind == "file" && e.path.to_lowercase().ends_with(".gguf"))
        .map(|e| RemoteFile {
            size: e.lfs.map(|l| l.size).unwrap_or(e.size),
            path: e.path,
        })
        .collect();
    Ok(group_variants(repo, files))
}

/// Group shard files (`name-00001-of-00003.gguf`) and skip vision projectors.
pub fn group_variants(repo: &str, files: Vec<RemoteFile>) -> Vec<Variant> {
    let shard = regex::Regex::new(r"(?i)-(\d{5})-of-(\d{5})\.gguf$").unwrap();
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
    format!("{HUB}/{repo}/resolve/main/{path}")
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
    fn groups_shards_and_skips_mmproj() {
        let files = vec![
            RemoteFile {
                path: "Q8_0/m-Q8_0-00001-of-00002.gguf".into(),
                size: 10,
            },
            RemoteFile {
                path: "Q8_0/m-Q8_0-00002-of-00002.gguf".into(),
                size: 5,
            },
            RemoteFile {
                path: "m-Q4_K_M.gguf".into(),
                size: 7,
            },
            RemoteFile {
                path: "mmproj-F16.gguf".into(),
                size: 1,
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
