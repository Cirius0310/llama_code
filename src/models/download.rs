//! Resumable GGUF downloads and local model discovery.

use std::path::{Path, PathBuf};

use anyhow::{Result, bail};
use futures::StreamExt;
use std::io::Write as _;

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

/// Size of each ranged request in a parallel download.
const CHUNK_SIZE: u64 = 64 * 1024 * 1024;
/// Parallel connections per file (Hugging Face's CDN limits per-connection speed).
const CONNECTIONS: usize = 8;

/// Download `url` to `dest`, resuming from `dest.part` if present. Large files are
/// fetched as 64 MiB ranges over several connections.
pub async fn download_file(
    url: &str,
    dest: &Path,
    expected: u64,
    cancel: &CancellationToken,
    on_progress: impl FnMut(u64),
) -> Result<()> {
    if let Ok(meta) = tokio::fs::metadata(dest).await
        && (expected == 0 || meta.len() == expected)
    {
        let mut on_progress = on_progress;
        on_progress(meta.len());
        return Ok(());
    }
    if expected >= 2 * CHUNK_SIZE && supports_ranges(url).await {
        download_parallel(
            url,
            dest,
            expected,
            cancel,
            on_progress,
            CHUNK_SIZE,
            CONNECTIONS,
        )
        .await
    } else {
        download_single(url, dest, expected, cancel, on_progress).await
    }
}

async fn supports_ranges(url: &str) -> bool {
    match hf::authed_get(url)
        .header("Range", "bytes=0-0")
        .send()
        .await
    {
        Ok(r) => r.status().as_u16() == 206,
        Err(_) => false,
    }
}

fn part_path(dest: &Path) -> PathBuf {
    let mut name = dest.file_name().unwrap_or_default().to_os_string();
    name.push(".part");
    dest.with_file_name(name)
}

fn chunks_path(dest: &Path) -> PathBuf {
    let mut name = dest.file_name().unwrap_or_default().to_os_string();
    name.push(".part.chunks");
    dest.with_file_name(name)
}

/// Chunked download over `workers` connections. Finished chunk indices are appended
/// to `<file>.part.chunks`, so an interrupted download resumes where it stopped
/// (a `.part` left by a single-stream download counts as a finished prefix).
async fn download_parallel(
    url: &str,
    dest: &Path,
    expected: u64,
    cancel: &CancellationToken,
    mut on_progress: impl FnMut(u64),
    chunk: u64,
    workers: usize,
) -> Result<()> {
    use std::collections::{HashSet, VecDeque};
    use std::os::unix::fs::FileExt;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicU64, Ordering};

    let part = part_path(dest);
    let state = chunks_path(dest);
    let n_chunks = expected.div_ceil(chunk) as usize;
    let chunk_len = move |i: usize| chunk.min(expected - i as u64 * chunk);

    let mut done: HashSet<usize> = HashSet::new();
    match std::fs::read_to_string(&state) {
        Ok(text) => done.extend(
            text.lines()
                .filter_map(|l| l.trim().parse::<usize>().ok())
                .filter(|&i| i < n_chunks),
        ),
        Err(_) => {
            // Sequential .part from an older single-connection download.
            let have = std::fs::metadata(&part).map(|m| m.len()).unwrap_or(0);
            done.extend((0..n_chunks).filter(|&i| (i as u64 + 1) * chunk <= have.min(expected)));
            if have == expected {
                done.insert(n_chunks - 1);
            }
            let list: String = done.iter().map(|i| format!("{i}\n")).collect();
            std::fs::write(&state, list)?;
        }
    }

    let file = std::fs::OpenOptions::new()
        .create(true)
        .truncate(false)
        .write(true)
        .open(&part)?;
    file.set_len(expected)?;
    let file = Arc::new(file);
    let state_file = Arc::new(std::sync::Mutex::new(
        std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(&state)?,
    ));
    let downloaded = Arc::new(AtomicU64::new(done.iter().map(|&i| chunk_len(i)).sum()));
    let queue: Arc<std::sync::Mutex<VecDeque<usize>>> = Arc::new(std::sync::Mutex::new(
        (0..n_chunks).filter(|i| !done.contains(i)).collect(),
    ));
    let stop = cancel.child_token();

    let mut tasks = Vec::new();
    for _ in 0..workers.min(queue.lock().unwrap().len().max(1)) {
        let (url, file, state_file, downloaded, queue, stop) = (
            url.to_string(),
            file.clone(),
            state_file.clone(),
            downloaded.clone(),
            queue.clone(),
            stop.clone(),
        );
        tasks.push(tokio::spawn(async move {
            loop {
                let Some(i) = queue.lock().unwrap().pop_front() else { return Ok(()) };
                let start = i as u64 * chunk;
                let end = start + chunk_len(i) - 1;
                let mut attempt = 0;
                loop {
                    let mut got = 0u64;
                    let res: Result<()> = async {
                        let resp = tokio::select! {
                            r = hf::authed_get(&url).header("Range", format!("bytes={start}-{end}")).send() => r?,
                            _ = stop.cancelled() => bail!("cancelled"),
                        };
                        if resp.status().as_u16() != 206 {
                            bail!("HTTP {} for range {start}-{end}", resp.status());
                        }
                        let mut stream = resp.bytes_stream();
                        loop {
                            let next = tokio::select! {
                                n = stream.next() => n,
                                _ = stop.cancelled() => bail!("cancelled"),
                            };
                            let Some(bytes) = next else { break };
                            let bytes = bytes?;
                            if got + bytes.len() as u64 > end - start + 1 {
                                bail!("server sent more data than requested");
                            }
                            file.write_all_at(&bytes, start + got)?;
                            got += bytes.len() as u64;
                            downloaded.fetch_add(bytes.len() as u64, Ordering::Relaxed);
                        }
                        if got != end - start + 1 {
                            bail!("range {start}-{end} ended early ({got} bytes)");
                        }
                        Ok(())
                    }
                    .await;
                    match res {
                        Ok(()) => {
                            writeln!(state_file.lock().unwrap(), "{i}")?;
                            break;
                        }
                        Err(e) => {
                            downloaded.fetch_sub(got, Ordering::Relaxed);
                            attempt += 1;
                            if stop.is_cancelled() || attempt >= 4 {
                                stop.cancel();
                                return Err(e);
                            }
                            tokio::time::sleep(std::time::Duration::from_millis(500 * attempt)).await;
                        }
                    }
                }
            }
        }));
    }

    let mut join = futures::future::join_all(tasks);
    let results = loop {
        tokio::select! {
            r = &mut join => break r,
            _ = tokio::time::sleep(std::time::Duration::from_millis(200)) => {
                on_progress(downloaded.load(Ordering::Relaxed));
            }
        }
    };
    let mut first_err = None;
    for r in results {
        match r {
            Ok(Ok(())) => {}
            Ok(Err(e)) => {
                first_err.get_or_insert(e);
            }
            Err(e) => {
                first_err.get_or_insert(anyhow::anyhow!("download task failed: {e}"));
            }
        }
    }
    if let Some(e) = first_err {
        if cancel.is_cancelled() {
            bail!("cancelled");
        }
        return Err(e.context("download interrupted (will resume on retry)"));
    }
    file.sync_all()?;
    drop(file);
    tokio::fs::rename(&part, dest).await?;
    let _ = tokio::fs::remove_file(&state).await;
    on_progress(expected);
    Ok(())
}

/// Single-connection download with Range resume.
async fn download_single(
    url: &str,
    dest: &Path,
    expected: u64,
    cancel: &CancellationToken,
    mut on_progress: impl FnMut(u64),
) -> Result<()> {
    let part = part_path(dest);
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

/// Download the best vision projector of `repo` next to its models.
pub async fn download_mmproj(
    repo: &str,
    cancel: CancellationToken,
    on_progress: impl FnMut(Progress),
) -> Result<PathBuf> {
    let files = hf::list_mmproj(repo).await?;
    let Some(f) = files.into_iter().next() else {
        bail!("{repo} has no vision projector (mmproj) file");
    };
    let v = Variant {
        repo: repo.to_string(),
        label: f.path.trim_end_matches(".gguf").to_string(),
        total_size: f.size,
        files: vec![f],
    };
    download_variant(&v, cancel, on_progress).await
}

/// Vision projector next to a model file (same folder), if any.
pub fn find_mmproj(model: &Path) -> Option<PathBuf> {
    let dir = model.parent()?;
    let mut found: Vec<PathBuf> = std::fs::read_dir(dir)
        .ok()?
        .flatten()
        .map(|e| e.path())
        .filter(|p| {
            let n = p
                .file_name()
                .map(|n| n.to_string_lossy().to_lowercase())
                .unwrap_or_default();
            n.ends_with(".gguf") && n.contains("mmproj")
        })
        .collect();
    // Prefer full precision, then 8-bit.
    let rank = |p: &PathBuf| {
        let n = p.file_name().unwrap().to_string_lossy().to_lowercase();
        if n.contains("f16") && !n.contains("bf16") {
            0
        } else if n.contains("bf16") {
            1
        } else if n.contains("q8") {
            2
        } else {
            3
        }
    };
    found.sort_by_key(rank);
    found.into_iter().next()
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

    /// Minimal HTTP server with Range support serving `data`.
    async fn range_server(data: std::sync::Arc<Vec<u8>>) -> String {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        let l = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = l.local_addr().unwrap();
        tokio::spawn(async move {
            loop {
                let (mut s, _) = l.accept().await.unwrap();
                let data = data.clone();
                tokio::spawn(async move {
                    let mut buf = vec![0u8; 4096];
                    let n = s.read(&mut buf).await.unwrap_or(0);
                    let req = String::from_utf8_lossy(&buf[..n]).to_string();
                    let range = req.lines().find_map(|l| {
                        l.to_lowercase()
                            .strip_prefix("range: bytes=")
                            .map(String::from)
                    });
                    let (status, body) = match range {
                        Some(r) => {
                            let (a, b) = r.trim().split_once('-').unwrap();
                            let a: usize = a.parse().unwrap();
                            let b: usize = b.parse::<usize>().unwrap().min(data.len() - 1);
                            ("206 Partial Content", data[a..=b].to_vec())
                        }
                        None => ("200 OK", data.to_vec()),
                    };
                    let head = format!(
                        "HTTP/1.1 {status}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                        body.len()
                    );
                    let _ = s.write_all(head.as_bytes()).await;
                    let _ = s.write_all(&body).await;
                });
            }
        });
        format!("http://{addr}/model.gguf")
    }

    fn sample(n: usize) -> Vec<u8> {
        (0..n).map(|i| (i * 31 % 251) as u8).collect()
    }

    #[tokio::test]
    async fn parallel_download_is_byte_exact() {
        let data = std::sync::Arc::new(sample(1_000_003));
        let url = range_server(data.clone()).await;
        let dir = tempfile::tempdir().unwrap();
        let dest = dir.path().join("m.gguf");
        let mut last = 0;
        download_parallel(
            &url,
            &dest,
            data.len() as u64,
            &CancellationToken::new(),
            |n| last = n,
            65_536,
            4,
        )
        .await
        .unwrap();
        assert_eq!(std::fs::read(&dest).unwrap(), *data);
        assert_eq!(last, data.len() as u64);
        assert!(!part_path(&dest).exists() && !chunks_path(&dest).exists());
    }

    #[tokio::test]
    async fn parallel_download_resumes_from_prefix_and_state() {
        let data = std::sync::Arc::new(sample(700_000));
        let url = range_server(data.clone()).await;
        let dir = tempfile::tempdir().unwrap();

        // A .part from a single-connection download: first 300_000 bytes valid.
        let dest = dir.path().join("a.gguf");
        std::fs::write(part_path(&dest), &data[..300_000]).unwrap();
        download_parallel(
            &url,
            &dest,
            data.len() as u64,
            &CancellationToken::new(),
            |_| {},
            65_536,
            3,
        )
        .await
        .unwrap();
        assert_eq!(std::fs::read(&dest).unwrap(), *data);

        // A chunk-state file: chunks 0 and 2 are done (their bytes already in .part).
        let dest = dir.path().join("b.gguf");
        let mut partial = vec![0u8; data.len()];
        partial[..65_536].copy_from_slice(&data[..65_536]);
        partial[131_072..196_608].copy_from_slice(&data[131_072..196_608]);
        std::fs::write(part_path(&dest), &partial).unwrap();
        std::fs::write(chunks_path(&dest), "0\n2\n").unwrap();
        let mut first = None;
        download_parallel(
            &url,
            &dest,
            data.len() as u64,
            &CancellationToken::new(),
            |n| {
                first.get_or_insert(n);
            },
            65_536,
            3,
        )
        .await
        .unwrap();
        assert_eq!(std::fs::read(&dest).unwrap(), *data);
        assert!(
            first.unwrap() >= 131_072,
            "progress starts from completed chunks"
        );
    }

    #[test]
    fn sizes() {
        assert_eq!(human_size(512), "512 B");
        assert_eq!(human_size(1536), "1.5 KB");
    }
}
