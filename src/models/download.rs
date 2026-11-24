//! Resumable GGUF downloads and local model discovery.

use std::path::{Path, PathBuf};

use anyhow::{Result, bail};
use futures::StreamExt;
use tokio::io::AsyncWriteExt;
use tokio_util::sync::CancellationToken;

use super::hf::{self, Variant};
use crate::config::models_dir;

#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Progress {
    pub downloaded: u64,
    pub total: u64,
}

/// Local directory for a repo: `models/<owner>__<name>/`.
pub fn repo_dir(repo: &str) -> PathBuf {
    models_dir().join(repo.replace('/', "__"))
}

/// Download every shard of `variant`. Returns the path of the first shard
/// (llama.cpp loads the remaining shards automatically).
pub async fn download_variant(
    variant: &Variant,
    cancel: CancellationToken,
    mut on_progress: impl FnMut(Progress),
) -> Result<PathBuf> {
    let dir = repo_dir(&variant.repo);
    tokio::fs::create_dir_all(&dir).await?;
    let total = variant.total_size;
    let mut done_before = 0u64;
    let mut first = None;
    for f in &variant.files {
        let name = f.path.rsplit('/').next().unwrap_or(&f.path);
        let dest = dir.join(name);
        first.get_or_insert_with(|| dest.clone());
        download_file(
            &hf::file_url(&variant.repo, &f.path),
            &dest,
            f.size,
            &cancel,
            |n| {
                on_progress(Progress {
                    downloaded: done_before + n,
                    total,
                })
            },
        )
        .await?;
        done_before += f.size;
    }
    on_progress(Progress {
        downloaded: total,
        total,
    });
    first.ok_or_else(|| anyhow::anyhow!("variant has no files"))
}

/// Download `url` to `dest`, resuming from `dest.part` if present.
pub async fn download_file(
    url: &str,
    dest: &Path,
    expected: u64,
    cancel: &CancellationToken,
    mut on_progress: impl FnMut(u64),
) -> Result<()> {
    if let Ok(meta) = tokio::fs::metadata(dest).await
        && (expected == 0 || meta.len() == expected)
    {
        on_progress(meta.len());
        return Ok(());
    }
    let part = dest.with_extension("gguf.part");
    let mut have = tokio::fs::metadata(&part)
        .await
        .map(|m| m.len())
        .unwrap_or(0);

    let mut req = hf::authed_get(url);
    if have > 0 {
        req = req.header("Range", format!("bytes={have}-"));
    }
    let resp = tokio::select! {
        r = req.send() => r?,
        _ = cancel.cancelled() => bail!("cancelled"),
    };
    let status = resp.status();
    if status.as_u16() == 416 && have == expected {
        tokio::fs::rename(&part, dest).await?;
        return Ok(());
    }
    if !status.is_success() {
        bail!("download failed: HTTP {status} for {url}");
    }
    let resumed = status.as_u16() == 206;
    if !resumed {
        have = 0;
    }
    let mut file = tokio::fs::OpenOptions::new()
        .create(true)
        .write(true)
        .append(resumed)
        .truncate(!resumed)
        .open(&part)
        .await?;
    on_progress(have);

    let mut stream = resp.bytes_stream();
    let mut last_report = std::time::Instant::now();
    loop {
        let next = tokio::select! {
            n = stream.next() => n,
            _ = cancel.cancelled() => {
                file.flush().await?;
                bail!("cancelled");
            }
        };
        let Some(chunk) = next else { break };
        let chunk = chunk?;
        file.write_all(&chunk).await?;
        have += chunk.len() as u64;
        if last_report.elapsed().as_millis() > 200 {
            on_progress(have);
            last_report = std::time::Instant::now();
        }
    }
    file.flush().await?;
    drop(file);
    if expected > 0 && have != expected {
        bail!("download incomplete: got {have} of {expected} bytes (will resume on retry)");
    }
    tokio::fs::rename(&part, dest).await?;
    on_progress(have);
    Ok(())
}

#[derive(Debug, Clone, PartialEq)]
pub struct LocalModel {
    pub path: PathBuf,
    pub name: String,
    pub size: u64,
    pub source: String,
}

fn is_loadable_gguf(path: &Path) -> bool {
    let name = path
        .file_name()
        .map(|n| n.to_string_lossy().to_lowercase())
        .unwrap_or_default();
    if !name.ends_with(".gguf") || name.starts_with("mmproj") || name.contains("-mmproj") {
        return false;
    }
    // Only the first shard of split models is loadable.
    let shard = regex::Regex::new(r"-(\d{5})-of-\d{5}\.gguf$").unwrap();
    match shard.captures(&name) {
        Some(c) => &c[1] == "00001",
        None => true,
    }
}

fn shard_total_size(first: &Path) -> u64 {
    let name = first.file_name().unwrap().to_string_lossy().to_string();
    let re = regex::Regex::new(r"-00001-of-(\d{5})\.gguf$").unwrap();
    let Some(c) = re.captures(&name) else {
        return std::fs::metadata(first).map(|m| m.len()).unwrap_or(0);
    };
    let n: u32 = c[1].parse().unwrap_or(1);
    let prefix = &name[..c.get(0).unwrap().start()];
    (1..=n)
        .map(|i| {
            first
                .with_file_name(format!("{prefix}-{i:05}-of-{n:05}.gguf"))
                .metadata()
                .map(|m| m.len())
                .unwrap_or(0)
        })
        .sum()
}

/// Find GGUF models in our models dir and the Hugging Face hub cache.
pub fn local_models() -> Vec<LocalModel> {
    let mut out = Vec::new();
    let mut roots = vec![(models_dir(), "llama_code".to_string())];
    if let Some(home) = dirs::home_dir() {
        roots.push((home.join(".cache/huggingface/hub"), "HF cache".into()));
        roots.push((home.join(".cache/llama.cpp"), "llama.cpp cache".into()));
    }
    for (root, source) in roots {
        if !root.is_dir() {
            continue;
        }
        let walker = ignore::WalkBuilder::new(&root)
            .standard_filters(false)
            .follow_links(true)
            .max_depth(Some(6))
            .build();
        for entry in walker.flatten() {
            let path = entry.path();
            if !path.is_file() || !is_loadable_gguf(path) {
                continue;
            }
            // HF cache: skip the content-addressed blobs, use snapshot names.
            if path.components().any(|c| c.as_os_str() == "blobs") {
                continue;
            }
            let name = path.file_stem().unwrap().to_string_lossy().to_string();
            out.push(LocalModel {
                size: shard_total_size(path),
                path: path.to_path_buf(),
                name,
                source: source.clone(),
            });
        }
    }
    out.sort_by_key(|a| a.name.to_lowercase());
    out.dedup_by(|a, b| a.path == b.path);
    out
}

pub fn human_size(bytes: u64) -> String {
    const UNITS: [&str; 5] = ["B", "KB", "MB", "GB", "TB"];
    let mut v = bytes as f64;
    let mut u = 0;
    while v >= 1024.0 && u < UNITS.len() - 1 {
        v /= 1024.0;
        u += 1;
    }
    if u == 0 {
        format!("{bytes} B")
    } else {
        format!("{v:.1} {}", UNITS[u])
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn loadable_names() {
        assert!(is_loadable_gguf(Path::new("a/m-Q4_K_M.gguf")));
        assert!(is_loadable_gguf(Path::new("a/m-00001-of-00003.gguf")));
        assert!(!is_loadable_gguf(Path::new("a/m-00002-of-00003.gguf")));
        assert!(!is_loadable_gguf(Path::new("a/mmproj-F16.gguf")));
        assert!(!is_loadable_gguf(Path::new("a/m.gguf.part")));
    }

    #[test]
    fn sizes() {
        assert_eq!(human_size(512), "512 B");
        assert_eq!(human_size(1536), "1.5 KB");
    }
}
