//! Resumable GGUF downloads and local model discovery.

use std::collections::HashSet;
use std::path::{Path, PathBuf};
use std::sync::LazyLock;

use anyhow::{Result, bail};
use futures::StreamExt;
use regex::Regex;
use std::io::Write as _;

use tokio::io::AsyncWriteExt;
use tokio_util::sync::CancellationToken;

use super::gguf;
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
        // A file that was already complete was checked when it was downloaded.
        let had = tokio::fs::metadata(&dest)
            .await
            .is_ok_and(|m| m.len() == f.size);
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
        if let Some(want) = f.sha256.as_deref().filter(|_| !had) {
            let p = dest.clone();
            let got = tokio::task::spawn_blocking(move || sha256_file(&p)).await??;
            if !got.eq_ignore_ascii_case(want) {
                let _ = tokio::fs::remove_file(&dest).await;
                anyhow::bail!(
                    "{name} was corrupted while downloading (checksum mismatch); it was removed, download it again"
                );
            }
        }
        done_before += f.size;
    }
    on_progress(Progress {
        downloaded: total,
        total,
    });
    first.ok_or_else(|| anyhow::anyhow!("variant has no files"))
}

/// SHA-256 of a file, as lowercase hex.
pub fn sha256_file(path: &Path) -> Result<String> {
    use sha2::Digest;
    use std::io::Read;
    let mut f = std::fs::File::open(path)?;
    let mut h = sha2::Sha256::new();
    let mut buf = vec![0u8; 1 << 20];
    loop {
        let n = f.read(&mut buf)?;
        if n == 0 {
            break;
        }
        h.update(&buf[..n]);
    }
    Ok(h.finalize().iter().map(|b| format!("{b:02x}")).collect())
}

/// Size of each ranged request in a parallel download. `.part.chunks` files count
/// in these, so changing it would misread downloads left half done.
const CHUNK_SIZE: u64 = 64 * 1024 * 1024;
/// Parallel connections per file (Hugging Face's CDN limits per-connection speed
/// to ~18 MB/s; 16 connections reached ~87 MB/s where 8 reached ~57).
const CONNECTIONS: usize = 16;
/// Received bytes are written to disk in pieces of this size, off the async threads.
const WRITE_BUF: usize = 4 * 1024 * 1024;

/// Write `data` at `offset` of `file` on a blocking thread.
async fn write_at(file: &std::sync::Arc<std::fs::File>, offset: u64, data: Vec<u8>) -> Result<()> {
    use std::os::unix::fs::FileExt;
    let file = file.clone();
    tokio::task::spawn_blocking(move || file.write_all_at(&data, offset)).await??;
    Ok(())
}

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

/// Chunks of a parallel download that are already done.
///
/// `state` is the `.part.chunks` file (finished chunk indices, one per line) and
/// `part_len` the size of `.part` (`None` if missing). The parallel path sizes
/// `.part` to `expected` up front, so a state file next to a missing or wrongly
/// sized `.part` is stale and ignored; a `.part` without state is the
/// sequential prefix of a single-connection download.
fn completed_chunks(
    state: Option<&str>,
    part_len: Option<u64>,
    expected: u64,
    chunk: u64,
) -> HashSet<usize> {
    let n_chunks = expected.div_ceil(chunk) as usize;
    let have = part_len.unwrap_or(0);
    if let Some(text) = state
        && have == expected
    {
        return text
            .lines()
            .filter_map(|l| l.trim().parse::<usize>().ok())
            .filter(|&i| i < n_chunks)
            .collect();
    }
    if have > expected {
        // Not a prefix of this file (e.g. the remote file changed): start over.
        return HashSet::new();
    }
    let mut done: HashSet<usize> = (0..n_chunks)
        .filter(|&i| (i as u64 + 1) * chunk <= have)
        .collect();
    if have == expected && n_chunks > 0 {
        done.insert(n_chunks - 1);
    }
    done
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
    use std::collections::VecDeque;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicU64, Ordering};

    let part = part_path(dest);
    let state = chunks_path(dest);
    let n_chunks = expected.div_ceil(chunk) as usize;
    let chunk_len = move |i: usize| chunk.min(expected - i as u64 * chunk);

    let state_text = std::fs::read_to_string(&state).ok();
    let part_len = std::fs::metadata(&part).ok().map(|m| m.len());
    let done = completed_chunks(state_text.as_deref(), part_len, expected, chunk);
    // Rewrite the state so it matches what we trust (drops stale entries).
    let list: String = done.iter().map(|i| format!("{i}\n")).collect();
    std::fs::write(&state, list)?;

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
                            r = hf::download_get(&url).header("Range", format!("bytes={start}-{end}")).send() => r?,
                            _ = stop.cancelled() => bail!("cancelled"),
                        };
                        if resp.status().as_u16() != 206 {
                            bail!("HTTP {} for range {start}-{end}", resp.status());
                        }
                        let mut stream = resp.bytes_stream();
                        // Bytes received but not yet written start at `start + written`.
                        let mut buf = Vec::with_capacity(WRITE_BUF);
                        let mut written = 0u64;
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
                            buf.extend_from_slice(&bytes);
                            got += bytes.len() as u64;
                            downloaded.fetch_add(bytes.len() as u64, Ordering::Relaxed);
                            if buf.len() >= WRITE_BUF {
                                let data = std::mem::replace(&mut buf, Vec::with_capacity(WRITE_BUF));
                                let n = data.len() as u64;
                                write_at(&file, start + written, data).await?;
                                written += n;
                            }
                        }
                        if got != end - start + 1 {
                            bail!("range {start}-{end} ended early ({got} bytes)");
                        }
                        write_at(&file, start + written, buf).await?;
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
    // A `.part` from a parallel download is full-size with holes where chunks are
    // missing, so it is no prefix to resume from (and must never be renamed into
    // the model as is): start over.
    if tokio::fs::metadata(chunks_path(dest)).await.is_ok() {
        let _ = tokio::fs::remove_file(&part).await;
        let _ = tokio::fs::remove_file(chunks_path(dest)).await;
    }
    let mut have = tokio::fs::metadata(&part)
        .await
        .map(|m| m.len())
        .unwrap_or(0);
    if expected > 0 && have > expected {
        // Longer than the file: not a prefix of it.
        tokio::fs::remove_file(&part).await?;
        have = 0;
    }

    let mut resp;
    loop {
        let mut req = hf::authed_get(url);
        if have > 0 {
            req = req.header("Range", format!("bytes={have}-"));
        }
        resp = tokio::select! {
            r = req.send() => r?,
            _ = cancel.cancelled() => bail!("cancelled"),
        };
        if resp.status().as_u16() != 416 || have == 0 {
            break;
        }
        // Range not satisfiable: the server has no bytes past `have`.
        if have == expected {
            tokio::fs::rename(&part, dest).await?;
            on_progress(have);
            return Ok(());
        }
        // Our `.part` doesn't fit the remote file: download it again from the start.
        tokio::fs::remove_file(&part).await?;
        have = 0;
    }
    let status = resp.status();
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
        ..Default::default()
    };
    download_variant(&v, cancel, on_progress).await
}

static SHARD_SUFFIX: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"-\d{5}-of-\d{5}$").unwrap());
static FIRST_SHARD: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"-(\d{5})-of-\d{5}\.gguf$").unwrap());
static SHARD_COUNT: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"-00001-of-(\d{5})\.gguf$").unwrap());
/// A trailing quantization / precision tag (`-Q4_K_M`, `-UD-Q4_K_XL`, `.F16`, ...).
static QUANT_SUFFIX: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(^|[-._])(ud[-_])?(i?q\d[a-z0-9_]*|bf16|f16|f32|fp16|fp32)$").unwrap()
});
static MMPROJ_TAG: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"^mmproj([-._]|$)|[-._]mmproj").unwrap());

/// Model name a GGUF file belongs to, without shard, quantization and `mmproj`
/// tags, lowercased: `mmproj-Qwen3.5-9B-F16.gguf` and `Qwen3.5-9B-UD-Q4_K_XL.gguf`
/// both give `qwen3.5-9b`. Empty for generic names like `mmproj-F16.gguf`.
fn base_name(path: &Path) -> String {
    let stem = path
        .file_name()
        .map(|n| n.to_string_lossy().to_lowercase())
        .unwrap_or_default();
    let stem = stem.strip_suffix(".gguf").unwrap_or(&stem);
    let mut s = SHARD_SUFFIX.replace(stem, "").to_string();
    s = MMPROJ_TAG.replace_all(&s, "").to_string();
    loop {
        let next = QUANT_SUFFIX.replace(&s, "").to_string();
        if next == s {
            return s;
        }
        s = next;
    }
}

/// Whether projector base name `proj` names the model with base name `model`
/// (equal, or a prefix ending at a word boundary: `gemma-3-27b-it` fits
/// `gemma-3-27b-it-qat`, but `qwen3-8b` doesn't fit `qwen3-80b`).
fn same_model(proj: &str, model: &str) -> bool {
    !proj.is_empty()
        && (model == proj
            || model
                .strip_prefix(proj)
                .is_some_and(|rest| rest.starts_with(['-', '.', '_'])))
}

/// Vision projector next to a model file (same folder), if any.
pub fn find_mmproj(model: &Path) -> Option<PathBuf> {
    let dir = model.parent()?;
    let found: Vec<PathBuf> = std::fs::read_dir(dir)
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
    pick_mmproj(model, found)
}

/// Choose the projector for `model` among the projectors in its folder. A single
/// one is used as is; with several, only those named after the model qualify, or
/// generic ones (`mmproj-F16.gguf`) when every projector there is generic (one
/// model's projector in several precisions).
fn pick_mmproj(model: &Path, mut found: Vec<PathBuf>) -> Option<PathBuf> {
    if found.len() > 1 {
        let model_base = base_name(model);
        let bases: Vec<String> = found.iter().map(|p| base_name(p)).collect();
        if bases.iter().any(|b| !b.is_empty()) {
            found = found
                .into_iter()
                .zip(&bases)
                .filter(|(_, b)| same_model(b, &model_base))
                .map(|(p, _)| p)
                .collect();
        }
    }
    // Prefer full precision (BF16 first for models that want it), then 8-bit.
    let bf16_first = prefers_bf16_projector(&base_name(model));
    let rank = |p: &PathBuf| {
        let n = p.file_name().unwrap().to_string_lossy().to_lowercase();
        if n.contains("f16") && !n.contains("bf16") {
            if bf16_first { 1 } else { 0 }
        } else if n.contains("bf16") {
            if bf16_first { 0 } else { 1 }
        } else if n.contains("q8") {
            2
        } else {
            3
        }
    };
    found.sort_by_key(rank);
    found.into_iter().next()
}

/// Models (by repo or model name) whose vision projector is best taken in BF16,
/// its precision in the checkpoint, rather than F16: Qwen4 (asked for by the user
/// on 2026-12-03).
pub fn prefers_bf16_projector(name: &str) -> bool {
    crate::config::is_qwen4(&name.to_lowercase())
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
    // Nor an MTP head on its own (`mtp-Qwen4-35B-A3B-Q8_0.gguf`).
    if !name.ends_with(".gguf") || name.starts_with("mmproj") || name.contains("-mmproj") || name.starts_with("mtp-") {
        return false;
    }
    // Only the first shard of split models is loadable.
    match FIRST_SHARD.captures(&name) {
        Some(c) => &c[1] == "00001",
        None => true,
    }
}

/// The model among `candidates` with the same base model as `model`: the same
/// network dimensions ([`gguf::ModelShape`]) and a total size within 5% (the same
/// quantization level, so about the same VRAM). The closest in size wins. Only the
/// headers of models that close in size are read.
pub fn same_base_model<'a>(model: &Path, candidates: &'a [LocalModel]) -> Option<&'a LocalModel> {
    let size = shard_total_size(model);
    let mut near: Vec<&LocalModel> = candidates
        .iter()
        .filter(|c| c.path != model && size > 0 && c.size.abs_diff(size) * 20 <= size)
        .collect();
    if near.is_empty() {
        return None;
    }
    let shape = gguf::cached_info(model)?.shape?;
    near.sort_by_key(|c| c.size.abs_diff(size));
    near.into_iter()
        .find(|c| gguf::cached_info(&c.path).and_then(|i| i.shape).as_ref() == Some(&shape))
}

fn shard_total_size(first: &Path) -> u64 {
    let name = first.file_name().unwrap().to_string_lossy().to_string();
    let Some(c) = SHARD_COUNT.captures(&name) else {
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

/// A file in the app's models folder that no model uses.
#[derive(Debug, Clone, PartialEq)]
pub struct Leftover {
    pub path: PathBuf,
    /// Files that go with it (a `.part`'s `.part.chunks`).
    pub extra: Vec<PathBuf>,
    /// Space it takes on disk.
    pub size: u64,
    pub kind: LeftoverKind,
    /// The Hugging Face repo it came from (its folder's name).
    pub repo: Option<String>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LeftoverKind {
    /// A download that never finished (`<file>.gguf.part`).
    Unfinished,
    /// A vision projector in a folder with no model left.
    Projector,
}

impl Leftover {
    /// The file it would be once finished ("Qwen3-8B-Q4_K_M.gguf"), or its own name.
    pub fn file_name(&self) -> String {
        let n = self.path.file_name().map(|n| n.to_string_lossy().to_string()).unwrap_or_default();
        n.strip_suffix(".part").map(String::from).unwrap_or(n)
    }

    /// Every file to delete.
    pub fn files(&self) -> Vec<PathBuf> {
        std::iter::once(self.path.clone()).chain(self.extra.iter().cloned()).collect()
    }
}

/// Space a file takes on disk: unfinished downloads are sparse (their length is
/// the whole file's).
fn disk_size(meta: &std::fs::Metadata) -> u64 {
    use std::os::unix::fs::MetadataExt;
    meta.len().min(meta.blocks() * 512)
}

/// Unfinished downloads and vision projectors without a model in the app's
/// models folder.
pub fn leftovers() -> Vec<Leftover> {
    leftovers_in(&models_dir())
}

pub fn leftovers_in(root: &Path) -> Vec<Leftover> {
    let mut out = Vec::new();
    let Ok(dirs) = std::fs::read_dir(root) else {
        return out;
    };
    let mut dirs: Vec<PathBuf> = dirs.flatten().map(|e| e.path()).filter(|p| p.is_dir()).collect();
    dirs.sort();
    for dir in dirs {
        let repo = dir
            .file_name()
            .map(|n| n.to_string_lossy().replacen("__", "/", 1))
            .filter(|r| r.contains('/'));
        let Ok(entries) = std::fs::read_dir(&dir) else { continue };
        let mut files: Vec<(PathBuf, std::fs::Metadata)> = entries
            .flatten()
            .filter_map(|e| Some((e.path(), e.metadata().ok()?)))
            .filter(|(_, m)| m.is_file())
            .collect();
        files.sort_by(|a, b| a.0.cmp(&b.0));
        let has_model = files.iter().any(|(p, _)| is_loadable_gguf(p));
        for (path, meta) in &files {
            let name = path.file_name().unwrap().to_string_lossy().to_lowercase();
            if name.ends_with(".gguf.part") {
                let chunks = PathBuf::from(format!("{}.chunks", path.display()));
                let extra: Vec<PathBuf> = files.iter().filter(|(p, _)| *p == chunks).map(|(p, _)| p.clone()).collect();
                let size = disk_size(meta)
                    + files.iter().filter(|(p, _)| extra.contains(p)).map(|(_, m)| disk_size(m)).sum::<u64>();
                out.push(Leftover { path: path.clone(), extra, size, kind: LeftoverKind::Unfinished, repo: repo.clone() });
            } else if !has_model && name.ends_with(".gguf") && name.contains("mmproj") {
                out.push(Leftover {
                    path: path.clone(),
                    extra: Vec::new(),
                    size: meta.len(),
                    kind: LeftoverKind::Projector,
                    repo: repo.clone(),
                });
            }
        }
    }
    out
}

/// What deleting the model at `path` removes, with sizes: every shard of it, and
/// the vision projectors in its folder when no other model there is left to use
/// them. Empty for a model outside the app's models folder.
pub fn delete_plan(path: &Path) -> Vec<(PathBuf, u64)> {
    delete_plan_in(&models_dir(), path)
}

fn delete_plan_in(root: &Path, path: &Path) -> Vec<(PathBuf, u64)> {
    let Some(dir) = path.parent().filter(|d| d.starts_with(root) && *d != root) else {
        return Vec::new();
    };
    let Ok(entries) = std::fs::read_dir(dir) else { return Vec::new() };
    let files: Vec<PathBuf> = entries.flatten().map(|e| e.path()).filter(|p| p.is_file()).collect();
    let name = path.file_name().unwrap_or_default().to_string_lossy().to_string();
    // The model's shards: `<prefix>-0000k-of-0000n.gguf`.
    let shard_prefix = SHARD_COUNT
        .captures(&name)
        .map(|c| (name[..c.get(0).unwrap().start()].to_string(), c[1].to_string()));
    let is_ours = |p: &PathBuf| {
        let n = p.file_name().unwrap_or_default().to_string_lossy();
        match &shard_prefix {
            Some((prefix, count)) => n.starts_with(&format!("{prefix}-")) && n.ends_with(&format!("-of-{count}.gguf")),
            None => *p == path,
        }
    };
    let mut plan: Vec<PathBuf> = files.iter().filter(|p| is_ours(p)).cloned().collect();
    if plan.is_empty() {
        return Vec::new();
    }
    let others = files.iter().any(|p| !is_ours(p) && is_loadable_gguf(p));
    if !others {
        plan.extend(files.iter().filter(|p| {
            let n = p.file_name().unwrap_or_default().to_string_lossy().to_lowercase();
            n.ends_with(".gguf") && n.contains("mmproj")
        }).cloned());
    }
    plan.sort();
    plan.into_iter()
        .map(|p| {
            let size = std::fs::metadata(&p).map(|m| m.len()).unwrap_or(0);
            (p, size)
        })
        .collect()
}

/// Delete these files of the app's models folder, then their folders if that
/// left them empty. Files elsewhere are refused.
pub fn delete_files(files: &[PathBuf]) -> Result<()> {
    delete_files_in(&models_dir(), files)
}

fn delete_files_in(root: &Path, files: &[PathBuf]) -> Result<()> {
    let root = root.canonicalize().unwrap_or_else(|_| root.to_path_buf());
    let mut dirs = Vec::new();
    for f in files {
        let real = f.canonicalize().unwrap_or_else(|_| f.clone());
        let Some(dir) = real.parent().filter(|d| d.starts_with(&root) && *d != root) else {
            bail!("{} isn't in the app's models folder", f.display());
        };
        if !dirs.iter().any(|d: &PathBuf| d == dir) {
            dirs.push(dir.to_path_buf());
        }
        match std::fs::remove_file(&real) {
            Err(e) if e.kind() != std::io::ErrorKind::NotFound => {
                bail!("couldn't delete {}: {e}", f.display())
            }
            _ => {}
        }
    }
    for d in dirs {
        // Only removes it when empty.
        let _ = std::fs::remove_dir(d);
    }
    Ok(())
}

/// Free space on the disk holding `path`, in bytes.
pub fn disk_free(path: &Path) -> Option<u64> {
    use std::os::unix::ffi::OsStrExt;
    let mut p = path.to_path_buf();
    while !p.exists() {
        p = p.parent()?.to_path_buf();
    }
    let c = std::ffi::CString::new(p.as_os_str().as_bytes()).ok()?;
    let mut st: libc::statvfs = unsafe { std::mem::zeroed() };
    // SAFETY: `c` is a valid C string and `st` a valid buffer for the call.
    if unsafe { libc::statvfs(c.as_ptr(), &mut st) } != 0 {
        return None;
    }
    Some(st.f_bavail as u64 * st.f_frsize as u64)
}

/// This computer's memory, in bytes.
pub fn ram_total() -> Option<u64> {
    let text = std::fs::read_to_string("/proc/meminfo").ok()?;
    let kib: u64 = text
        .lines()
        .find_map(|l| l.strip_prefix("MemTotal:"))?
        .split_whitespace()
        .next()?
        .parse()
        .ok()?;
    Some(kib * 1024)
}

/// How a model file of `size` bytes would run here, with `vram` bytes of GPU
/// memory and `ram` of memory.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Fit {
    /// All on the GPU, with room left for the context.
    Gpu,
    /// Part of it in RAM: slower (MoE models less so).
    Partial,
    /// Bigger than GPU and RAM can hold together.
    TooLarge,
    /// No GPU memory known.
    Unknown,
}

pub fn fit(size: u64, vram: Option<u64>, ram: Option<u64>) -> Fit {
    let Some(vram) = vram.filter(|v| *v > 0) else {
        return Fit::Unknown;
    };
    let size = size as f64;
    // Leave room for the KV cache and compute buffers.
    if size <= vram as f64 * 0.85 {
        Fit::Gpu
    } else if size <= vram as f64 + ram.map_or(0.0, |r| r as f64 * 0.6) {
        Fit::Partial
    } else {
        Fit::TooLarge
    }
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
    fn finds_leftovers() {
        let root = tempfile::tempdir().unwrap();
        let mk = |rel: &str, len: usize| {
            let p = root.path().join(rel);
            std::fs::create_dir_all(p.parent().unwrap()).unwrap();
            std::fs::write(&p, vec![1u8; len]).unwrap();
            p
        };
        // A model with its projector and a stray unfinished download beside it.
        mk("a__Kept-GGUF/kept-Q4_K_M.gguf", 10);
        mk("a__Kept-GGUF/mmproj-F16.gguf", 4);
        let part = mk("a__Kept-GGUF/kept-IQ3_S.gguf.part", 8192);
        let chunks = mk("a__Kept-GGUF/kept-IQ3_S.gguf.part.chunks", 3);
        // A projector whose model was deleted.
        let orphan = mk("b__Gone-GGUF/mmproj-F16.gguf", 6);
        let l = leftovers_in(root.path());
        assert_eq!(l.len(), 2, "{l:?}");
        assert_eq!(l[0].kind, LeftoverKind::Unfinished);
        assert_eq!(l[0].files(), vec![part, chunks]);
        assert_eq!(l[0].file_name(), "kept-IQ3_S.gguf");
        assert_eq!(l[0].repo.as_deref(), Some("a/Kept-GGUF"));
        assert!(l[0].size >= 8192);
        assert_eq!(l[1].kind, LeftoverKind::Projector);
        assert_eq!(l[1].path, orphan);
        assert_eq!(l[1].repo.as_deref(), Some("b/Gone-GGUF"));
    }

    #[test]
    fn deleting_a_model_takes_its_shards_and_unused_projector() {
        let root = tempfile::tempdir().unwrap();
        let mk = |rel: &str| {
            let p = root.path().join(rel);
            std::fs::create_dir_all(p.parent().unwrap()).unwrap();
            std::fs::write(&p, b"x").unwrap();
            p
        };
        let names = |plan: Vec<(PathBuf, u64)>| {
            plan.into_iter().map(|(p, _)| p.file_name().unwrap().to_string_lossy().to_string()).collect::<Vec<_>>()
        };
        // Two models share a folder: the projector stays with the other one.
        let q4 = mk("r__M-GGUF/m-Q4_K_M.gguf");
        let q8 = mk("r__M-GGUF/m-Q8_0-00001-of-00002.gguf");
        mk("r__M-GGUF/m-Q8_0-00002-of-00002.gguf");
        mk("r__M-GGUF/mmproj-F16.gguf");
        assert_eq!(names(delete_plan_in(root.path(), &q8)), ["m-Q8_0-00001-of-00002.gguf", "m-Q8_0-00002-of-00002.gguf"]);
        let plan: Vec<PathBuf> = delete_plan_in(root.path(), &q8).into_iter().map(|(p, _)| p).collect();
        delete_files_in(root.path(), &plan).unwrap();
        // The last one takes the projector, and the folder goes too.
        assert_eq!(names(delete_plan_in(root.path(), &q4)), ["m-Q4_K_M.gguf", "mmproj-F16.gguf"]);
        let plan: Vec<PathBuf> = delete_plan_in(root.path(), &q4).into_iter().map(|(p, _)| p).collect();
        delete_files_in(root.path(), &plan).unwrap();
        assert!(!root.path().join("r__M-GGUF").exists());
        // Nothing outside the models folder.
        let outside = tempfile::NamedTempFile::new().unwrap();
        assert!(delete_plan_in(root.path(), outside.path()).is_empty());
        assert!(delete_files_in(root.path(), &[outside.path().to_path_buf()]).is_err());
        assert!(outside.path().exists());
    }

    #[test]
    fn fit_on_this_computer() {
        let gib = 1u64 << 30;
        assert_eq!(fit(12 * gib, Some(16 * gib), Some(64 * gib)), Fit::Gpu);
        assert_eq!(fit(26 * gib, Some(16 * gib), Some(64 * gib)), Fit::Partial);
        assert_eq!(fit(80 * gib, Some(16 * gib), Some(64 * gib)), Fit::TooLarge);
        assert_eq!(fit(1, None, Some(64 * gib)), Fit::Unknown);
        assert!(disk_free(Path::new("/tmp/surely/not/here")).is_some());
    }

    #[test]
    fn loadable_names() {
        assert!(is_loadable_gguf(Path::new("a/m-Q4_K_M.gguf")));
        assert!(is_loadable_gguf(Path::new("a/m-00001-of-00003.gguf")));
        assert!(!is_loadable_gguf(Path::new("a/m-00002-of-00003.gguf")));
        assert!(!is_loadable_gguf(Path::new("a/mmproj-F16.gguf")));
        assert!(!is_loadable_gguf(Path::new("a/mtp-Qwen4-35B-A3B-Q8_0.gguf")));
        assert!(is_loadable_gguf(Path::new("a/Qwen3.8-27B-IQ3_S-mtp.gguf")));
        assert!(!is_loadable_gguf(Path::new("a/m.gguf.part")));
    }

    /// Minimal HTTP server with Range support serving `data`.
    async fn range_server(data: std::sync::Arc<Vec<u8>>) -> String {
        range_server_counting(data, std::time::Duration::ZERO).await.0
    }

    /// `range_server` that waits `delay` before each answer and counts the most
    /// connections it served at once.
    async fn range_server_counting(
        data: std::sync::Arc<Vec<u8>>,
        delay: std::time::Duration,
    ) -> (String, std::sync::Arc<std::sync::atomic::AtomicUsize>) {
        use std::sync::atomic::{AtomicUsize, Ordering};
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        let l = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = l.local_addr().unwrap();
        let open = std::sync::Arc::new(AtomicUsize::new(0));
        let most = std::sync::Arc::new(AtomicUsize::new(0));
        let most2 = most.clone();
        tokio::spawn(async move {
            loop {
                let (mut s, _) = l.accept().await.unwrap();
                let data = data.clone();
                let (open, most) = (open.clone(), most2.clone());
                tokio::spawn(async move {
                    let now = open.fetch_add(1, Ordering::SeqCst) + 1;
                    most.fetch_max(now, Ordering::SeqCst);
                    tokio::time::sleep(delay).await;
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
                            let b: usize = b.parse::<usize>().unwrap_or(usize::MAX);
                            let b = b.min(data.len() - 1);
                            if a >= data.len() {
                                ("416 Range Not Satisfiable", Vec::new())
                            } else {
                                ("206 Partial Content", data[a..=b].to_vec())
                            }
                        }
                        None => ("200 OK", data.to_vec()),
                    };
                    let head = format!(
                        "HTTP/1.1 {status}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                        body.len()
                    );
                    let _ = s.write_all(head.as_bytes()).await;
                    let _ = s.write_all(&body).await;
                    open.fetch_sub(1, Ordering::SeqCst);
                });
            }
        });
        (format!("http://{addr}/model.gguf"), most)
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
    async fn parallel_download_uses_its_connections_at_once() {
        // Chunks bigger than the write buffer, so writes happen mid-range too.
        let data = std::sync::Arc::new(sample(3 * WRITE_BUF + 12_345));
        let (url, most) =
            range_server_counting(data.clone(), std::time::Duration::from_millis(100)).await;
        let dir = tempfile::tempdir().unwrap();
        let dest = dir.path().join("m.gguf");
        let chunk = (WRITE_BUF + WRITE_BUF / 2) as u64;
        download_parallel(
            &url,
            &dest,
            data.len() as u64,
            &CancellationToken::new(),
            |_| {},
            chunk,
            3,
        )
        .await
        .unwrap();
        assert_eq!(std::fs::read(&dest).unwrap(), *data);
        assert_eq!(most.load(std::sync::atomic::Ordering::SeqCst), 3);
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
    fn completed_chunks_trusts_state_only_with_full_size_part() {
        let set = |v: &[usize]| v.iter().copied().collect::<HashSet<usize>>();
        // 10 bytes in chunks of 4: chunks 0, 1, 2 (2 bytes).
        assert_eq!(
            completed_chunks(Some("0\n2\n"), Some(10), 10, 4),
            set(&[0, 2])
        );
        // Out-of-range entries are dropped.
        assert_eq!(completed_chunks(Some("1\n7\n"), Some(10), 10, 4), set(&[1]));
        // Stale state: `.part` missing or short. A short `.part` is a prefix.
        assert_eq!(completed_chunks(Some("0\n1\n2\n"), None, 10, 4), set(&[]));
        assert_eq!(
            completed_chunks(Some("0\n1\n2\n"), Some(5), 10, 4),
            set(&[0])
        );
        // No state: sequential prefix of a single-connection download.
        assert_eq!(completed_chunks(None, Some(9), 10, 4), set(&[0, 1]));
        assert_eq!(completed_chunks(None, Some(10), 10, 4), set(&[0, 1, 2]));
        // Longer than the file: nothing to keep.
        assert_eq!(completed_chunks(None, Some(12), 10, 4), set(&[]));
        assert_eq!(completed_chunks(Some("0\n"), Some(12), 10, 4), set(&[]));
    }

    #[tokio::test]
    async fn single_download_discards_parallel_part() {
        let data = std::sync::Arc::new(sample(50_000));
        let url = range_server(data.clone()).await;
        let dir = tempfile::tempdir().unwrap();
        let dest = dir.path().join("m.gguf");
        // A full-size `.part` with holes left by an interrupted parallel download:
        // resuming at its length would get a 416 and must not rename it into place.
        std::fs::write(part_path(&dest), vec![0u8; data.len()]).unwrap();
        std::fs::write(chunks_path(&dest), "0\n").unwrap();
        download_single(
            &url,
            &dest,
            data.len() as u64,
            &CancellationToken::new(),
            |_| {},
        )
        .await
        .unwrap();
        assert_eq!(std::fs::read(&dest).unwrap(), *data);
        assert!(!part_path(&dest).exists() && !chunks_path(&dest).exists());
    }

    #[tokio::test]
    async fn single_download_restarts_oversized_part() {
        let data = std::sync::Arc::new(sample(20_000));
        let url = range_server(data.clone()).await;
        let dir = tempfile::tempdir().unwrap();
        let dest = dir.path().join("m.gguf");
        std::fs::write(part_path(&dest), vec![7u8; 30_000]).unwrap();
        download_single(
            &url,
            &dest,
            data.len() as u64,
            &CancellationToken::new(),
            |_| {},
        )
        .await
        .unwrap();
        assert_eq!(std::fs::read(&dest).unwrap(), *data);
    }

    #[tokio::test]
    async fn single_download_finishes_complete_part_on_416() {
        let data = std::sync::Arc::new(sample(20_000));
        let url = range_server(data.clone()).await;
        let dir = tempfile::tempdir().unwrap();
        let dest = dir.path().join("m.gguf");
        std::fs::write(part_path(&dest), &*data).unwrap();
        download_single(
            &url,
            &dest,
            data.len() as u64,
            &CancellationToken::new(),
            |_| {},
        )
        .await
        .unwrap();
        assert_eq!(std::fs::read(&dest).unwrap(), *data);
        assert!(!part_path(&dest).exists());
    }

    #[test]
    fn model_base_names() {
        let b = |n: &str| base_name(Path::new(n));
        assert_eq!(b("Qwen3.5-9B-Q8_0.gguf"), "qwen3.5-9b");
        assert_eq!(b("Qwen3.5-9B-UD-Q4_K_XL.gguf"), "qwen3.5-9b");
        assert_eq!(b("mmproj-Qwen3.5-9B-F16.gguf"), "qwen3.5-9b");
        assert_eq!(b("Qwen3.5-9B-mmproj-bf16.gguf"), "qwen3.5-9b");
        assert_eq!(b("big-IQ4_XS-00001-of-00003.gguf"), "big");
        assert_eq!(b("mmproj-F16.gguf"), "");
        assert!(same_model("gemma-3-27b-it", "gemma-3-27b-it-qat"));
        assert!(!same_model("qwen3-8b", "qwen3-80b"));
        assert!(!same_model("", "qwen3-8b"));
    }

    #[test]
    fn mmproj_matches_the_model() {
        let dir = tempfile::tempdir().unwrap();
        let touch = |sub: &str, names: &[&str]| {
            let d = dir.path().join(sub);
            std::fs::create_dir_all(&d).unwrap();
            for n in names {
                std::fs::write(d.join(n), b"").unwrap();
            }
            d
        };
        let name =
            |p: Option<PathBuf>| p.map(|p| p.file_name().unwrap().to_string_lossy().to_string());

        // One projector: used whatever its name.
        let d = touch("one", &["Model-Q4_K_M.gguf", "mmproj-F16.gguf"]);
        assert_eq!(
            name(find_mmproj(&d.join("Model-Q4_K_M.gguf"))).as_deref(),
            Some("mmproj-F16.gguf")
        );

        // One model's projector in several precisions: best precision.
        let d = touch(
            "prec",
            &[
                "M-Q8_0.gguf",
                "mmproj-BF16.gguf",
                "mmproj-F16.gguf",
                "mmproj-F32.gguf",
            ],
        );
        assert_eq!(
            name(find_mmproj(&d.join("M-Q8_0.gguf"))).as_deref(),
            Some("mmproj-F16.gguf")
        );
        // Qwen4 takes its projector in BF16, as in the checkpoint.
        let d = touch(
            "qwen4",
            &[
                "Qwen4-35B-A3B-UD-Q8_K_XL-00001-of-00002.gguf",
                "Qwen4-35B-A3B-UD-Q8_K_XL-00002-of-00002.gguf",
                "mmproj-BF16.gguf",
                "mmproj-F16.gguf",
            ],
        );
        assert_eq!(
            name(find_mmproj(&d.join("Qwen4-35B-A3B-UD-Q8_K_XL-00001-of-00002.gguf"))).as_deref(),
            Some("mmproj-BF16.gguf")
        );

        // A shared folder: the projector named after the model, or none.
        let d = touch(
            "shared",
            &[
                "Qwen3.5-9B-Q8_0.gguf",
                "gemma-3-27b-it-qat-Q4_0.gguf",
                "Other-7B-Q4_K_M.gguf",
                "mmproj-Qwen3.5-9B-Q8_0.gguf",
                "mmproj-Qwen3.5-9B-F16.gguf",
                "mmproj-gemma-3-27b-it-F16.gguf",
            ],
        );
        assert_eq!(
            name(find_mmproj(&d.join("Qwen3.5-9B-Q8_0.gguf"))).as_deref(),
            Some("mmproj-Qwen3.5-9B-F16.gguf")
        );
        assert_eq!(
            name(find_mmproj(&d.join("gemma-3-27b-it-qat-Q4_0.gguf"))).as_deref(),
            Some("mmproj-gemma-3-27b-it-F16.gguf")
        );
        assert_eq!(find_mmproj(&d.join("Other-7B-Q4_K_M.gguf")), None);
    }

    #[test]
    fn sha256_of_a_file() {
        let dir = tempfile::tempdir().unwrap();
        let f = dir.path().join("x");
        std::fs::write(&f, "abc").unwrap();
        assert_eq!(
            sha256_file(&f).unwrap(),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
    }

    #[test]
    fn sizes() {
        assert_eq!(human_size(512), "512 B");
        assert_eq!(human_size(1536), "1.5 KB");
    }
}
