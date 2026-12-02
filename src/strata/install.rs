//! Installing, updating and removing Strata. The steps of Strata's own `install.sh`,
//! without running it: the release's Control bundle is checked against the release's
//! manifest (size and SHA-256), unpacked, and checked again by verifying Strata's
//! signed update feed with that bundle before it is used. The engine for this
//! computer's graphics card then comes through Control (`strata update`), which checks
//! each package's signature and test-starts it.

use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use anyhow::{Context as _, Result, anyhow, bail};
use futures::StreamExt;
use serde_json::{Value, json};
use sha2::Digest;
use tokio::io::AsyncWriteExt;
use tokio_util::sync::CancellationToken;

use super::control::{self, Event};
use super::{Control, UpdateCheck, plain_name};

/// One line of the release's `install-manifest.txt`:
/// `<platform> <version> <file> <sha256> <size>`.
#[derive(Debug, Clone, PartialEq)]
pub struct ManifestEntry {
    pub platform: String,
    pub version: String,
    pub file: String,
    pub sha256: String,
    pub size: u64,
}

/// The Control bundle the manifest offers for `platform`.
pub fn manifest_entry(text: &str, platform: &str) -> Option<ManifestEntry> {
    text.lines().find_map(|line| {
        let f: Vec<&str> = line.split_whitespace().collect();
        if f.len() < 4 || f[0] != platform {
            return None;
        }
        let sha = f[3].to_ascii_lowercase();
        let ok = plain_name(f[1])
            && plain_name(f[2])
            && sha.len() == 64
            && sha.chars().all(|c| c.is_ascii_hexdigit());
        ok.then(|| ManifestEntry {
            platform: f[0].into(),
            version: f[1].into(),
            file: f[2].into(),
            sha256: sha,
            size: f.get(4).and_then(|s| s.parse().ok()).unwrap_or(0),
        })
    })
}

fn http() -> Result<reqwest::Client> {
    Ok(reqwest::Client::builder()
        .user_agent(concat!("llama_code/", env!("CARGO_PKG_VERSION")))
        .connect_timeout(Duration::from_secs(15))
        .read_timeout(Duration::from_secs(60))
        .build()?)
}

/// The Control bundle the release offers for this computer.
pub async fn release_control() -> Result<ManifestEntry> {
    let platform = super::platform().ok_or_else(|| anyhow!("Strata has no build for this computer ({} {})", std::env::consts::OS, std::env::consts::ARCH))?;
    let url = format!("{}/install-manifest.txt", super::release_url());
    let text = http()?
        .get(&url)
        .send()
        .await
        .and_then(|r| r.error_for_status())
        .with_context(|| format!("couldn't read Strata's release ({url})"))?
        .text()
        .await?;
    manifest_entry(&text, platform).ok_or_else(|| anyhow!("Strata's latest release has no Control for {platform}"))
}

/// Download `url` to `dest`, checking its size and SHA-256 as it arrives.
async fn download(
    url: &str,
    dest: &Path,
    entry: &ManifestEntry,
    label: &str,
    on: &mut impl FnMut(Event),
    cancel: &CancellationToken,
) -> Result<()> {
    if let Some(parent) = dest.parent() {
        tokio::fs::create_dir_all(parent).await?;
    }
    let resp = tokio::select! {
        r = http()?.get(url).send() => r.and_then(|r| r.error_for_status()).with_context(|| format!("couldn't download {url}"))?,
        _ = cancel.cancelled() => bail!("cancelled"),
    };
    let total = resp.content_length().filter(|n| *n > 0).unwrap_or(entry.size);
    let mut file = tokio::fs::File::create(dest).await?;
    let mut hash = sha2::Sha256::new();
    let mut done = 0u64;
    let mut stream = resp.bytes_stream();
    let mut last = Instant::now();
    on(Event::Progress { label: label.into(), done: 0, total });
    loop {
        let chunk = tokio::select! {
            c = stream.next() => c,
            _ = cancel.cancelled() => {
                drop(file);
                let _ = tokio::fs::remove_file(dest).await;
                bail!("cancelled");
            }
        };
        let Some(chunk) = chunk else { break };
        let chunk = chunk.with_context(|| format!("the download of {url} stopped"))?;
        hash.update(&chunk);
        file.write_all(&chunk).await?;
        done += chunk.len() as u64;
        if last.elapsed() >= Duration::from_millis(200) {
            last = Instant::now();
            on(Event::Progress { label: label.into(), done, total });
        }
    }
    file.flush().await?;
    drop(file);
    on(Event::Progress { label: label.into(), done, total });
    let got: String = hash.finalize().iter().map(|b| format!("{b:02x}")).collect();
    if (entry.size > 0 && done != entry.size) || got != entry.sha256 {
        let _ = tokio::fs::remove_file(dest).await;
        bail!(
            "the download doesn't match Strata's release (size {done}, SHA-256 {got}; expected {} and {}), so nothing was installed",
            entry.size,
            entry.sha256
        );
    }
    Ok(())
}

/// Unpack a `.tar.gz` into `dest` (an empty folder).
async fn untar(archive: &Path, dest: &Path, cancel: &CancellationToken) -> Result<()> {
    tokio::fs::create_dir_all(dest).await?;
    let mut child = tokio::process::Command::new("tar")
        .arg("-xzf")
        .arg(archive)
        .arg("-C")
        .arg(dest)
        .arg("--no-same-owner")
        .stdin(std::process::Stdio::null())
        .stderr(std::process::Stdio::piped())
        .kill_on_drop(true)
        .spawn()
        .context("couldn't run tar")?;
    let status = tokio::select! {
        s = child.wait() => s?,
        _ = cancel.cancelled() => bail!("cancelled"),
    };
    if !status.success() {
        let mut err = String::new();
        if let Some(mut e) = child.stderr.take() {
            use tokio::io::AsyncReadExt;
            let _ = e.read_to_string(&mut err).await;
        }
        bail!("couldn't unpack Strata's Control (is the disk full?): {}", err.trim());
    }
    Ok(())
}

/// The bundle's root in an unpacked archive: the folder itself, or its only folder
/// (an archive with one top folder), whichever has `bin/strata`.
fn bundle_root(unpacked: &Path) -> Option<PathBuf> {
    if unpacked.join("bin/strata").is_file() {
        return Some(unpacked.to_path_buf());
    }
    let dirs: Vec<PathBuf> = std::fs::read_dir(unpacked)
        .ok()?
        .filter_map(|e| e.ok())
        .map(|e| e.path())
        .filter(|p| p.is_dir())
        .collect();
    match dirs.as_slice() {
        [one] if one.join("bin/strata").is_file() => Some(one.clone()),
        _ => None,
    }
}

/// Make `version` (in `<components>/control/<folder>`) the Control in use, with the
/// pointer `strata update` writes for its own Control updates.
fn activate(components: &Path, version: &str, folder: &str, sha256: &str) -> Result<()> {
    let pointer = components.join("control").join("active.json");
    let body = json!({ "version": version, "folder": folder, "sha256": sha256 }).to_string();
    crate::config::write_atomic(&pointer, body.as_bytes())
}

/// Install the release's Control bundle: download, check, unpack, verify the signed
/// feed with it, then make it the one in use. Callers hold [`super::LOCK`].
pub async fn install_control(on: &mut impl FnMut(Event), cancel: &CancellationToken) -> Result<Control> {
    on(Event::Phase("Reading Strata's latest release".into()));
    let entry = release_control().await?;
    let label = format!("Strata Control {}", entry.version);
    on(Event::Phase(format!(
        "Downloading {label} ({})",
        crate::models::download::human_size(entry.size)
    )));
    let archive = super::downloads_dir().join(format!("{}.part", entry.file));
    let url = format!("{}/{}", super::release_url(), entry.file);
    download(&url, &archive, &entry, &label, on, cancel).await?;

    let components = super::components_dir();
    let stage = components.join("control").join(format!("{}.incoming", entry.version));
    let _ = tokio::fs::remove_dir_all(&stage).await;
    on(Event::Phase(format!("Unpacking {label}")));
    let unpacked = async {
        untar(&archive, &stage, cancel).await?;
        bundle_root(&stage).ok_or_else(|| anyhow!("the archive doesn't look like Strata's Control (no bin/strata), so nothing was installed"))
    }
    .await;
    let _ = tokio::fs::remove_file(&archive).await;
    let root = match unpacked {
        Ok(r) => r,
        Err(e) => {
            let _ = tokio::fs::remove_dir_all(&stage).await;
            return Err(e);
        }
    };

    on(Event::Phase("Checking the release's signature".into()));
    let staged = Control { dir: root.clone(), version: entry.version.clone() };
    let check = control::json_with(
        &staged,
        &["update", "--check", "--no-engine", "--output", "json"],
        true,
        Duration::from_secs(300),
    )
    .await;
    if let Err(e) = check {
        let _ = tokio::fs::remove_dir_all(&stage).await;
        bail!("Strata's signed update feed couldn't be verified, so nothing was installed: {e:#}");
    }

    let final_dir = components.join("control").join(&entry.version);
    let _ = tokio::fs::remove_dir_all(&final_dir).await;
    tokio::fs::rename(&root, &final_dir).await?;
    let _ = tokio::fs::remove_dir_all(&stage).await;
    activate(&components, &entry.version, &entry.version, &entry.sha256)?;
    on(Event::Phase(format!("{label} is installed")));
    super::control().ok_or_else(|| anyhow!("Strata's Control was installed but can't be found"))
}

/// Install Strata: Control, then the engine for this computer's graphics card.
/// Takes [`super::LOCK`].
pub async fn install(mut on: impl FnMut(Event), cancel: &CancellationToken) -> Result<()> {
    let _lock = super::LOCK.lock().await;
    let c = match super::control() {
        Some(c) => c,
        None => install_control(&mut on, cancel).await?,
    };
    engine_update(&c, false, &mut on, cancel).await.map(|_| ())
}

/// `strata update` (with Control unless `engine_only`), reporting its events.
async fn engine_update(c: &Control, with_control: bool, on: &mut impl FnMut(Event), cancel: &CancellationToken) -> Result<Value> {
    let mut args = vec!["update", "--output", "jsonl", "--yes"];
    if !with_control {
        args.push("--no-control");
    }
    let v = control::jsonl(c, &args, true, &mut *on, cancel).await?;
    // Each component's result: an engine that failed its test start is an error.
    for r in v.get("results").and_then(Value::as_array).into_iter().flatten() {
        if r.get("status").and_then(Value::as_str) == Some("failed") {
            let what = r.get("component").and_then(Value::as_str).unwrap_or("component");
            let why = control::error_message(r)
                .or_else(|| r.get("detail").and_then(Value::as_str).map(String::from))
                .unwrap_or_else(|| "it failed".into());
            bail!("Strata's {what} update failed: {why}");
        }
    }
    Ok(v)
}

/// Update Strata (Control and engine) to what its signed feed offers; installs it
/// when it isn't. Takes [`super::LOCK`].
pub async fn update(mut on: impl FnMut(Event), cancel: &CancellationToken) -> Result<()> {
    let _lock = super::LOCK.lock().await;
    let c = match super::control() {
        Some(c) => c,
        None => install_control(&mut on, cancel).await?,
    };
    engine_update(&c, true, &mut on, cancel).await.map(|_| ())
}

/// What an update would change (reads Strata's signed feed; downloads nothing).
pub async fn check() -> Result<UpdateCheck> {
    let c = super::control().ok_or_else(|| anyhow!("Strata isn't installed"))?;
    let v = control::json_with(&c, &["update", "--check", "--output", "json"], true, Duration::from_secs(120)).await?;
    Ok(super::parse_update_check(&v))
}

/// The folders [`uninstall`] removes: Strata's programs (Control and engines) and
/// unfinished downloads. Models, their run configs and Strata's settings stay, so a
/// reinstall finds them again.
pub fn program_dirs() -> Vec<PathBuf> {
    vec![super::components_dir(), super::downloads_dir()]
}

/// Remove Strata's programs. Takes [`super::LOCK`].
pub async fn uninstall() -> Result<()> {
    let _lock = super::LOCK.lock().await;
    for dir in program_dirs() {
        match tokio::fs::remove_dir_all(&dir).await {
            Ok(()) => {}
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
            Err(e) => return Err(anyhow!("couldn't remove {}: {e}", dir.display())),
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    const MANIFEST: &str = "linux-x86_64 0.1.70 strata-control-0.1.70-linux-x86_64.tar.gz f38d85bd5bd19393808e2bd0c7867e34c4fed968065371d77f37c11c451eeb6a 94828716\r\n\
macos-arm64 0.1.70 strata-control-0.1.70-macos-arm64.tar.gz 89038142753a78a0307527ff2724900cdee77d56960f8fd0c1f9be81ee8ce2d6 46002375\n";

    #[test]
    fn manifest_line_for_this_platform() {
        let e = manifest_entry(MANIFEST, "linux-x86_64").unwrap();
        assert_eq!(e.version, "0.1.70");
        assert_eq!(e.file, "strata-control-0.1.70-linux-x86_64.tar.gz");
        assert_eq!(e.size, 94828716);
        assert_eq!(e.sha256.len(), 64);
        assert_eq!(manifest_entry(MANIFEST, "linux-aarch64"), None);
        // Names that would leave the folder, or a broken checksum, are refused.
        let bad = "linux-x86_64 0.1.70 ../x.tar.gz f38d85bd5bd19393808e2bd0c7867e34c4fed968065371d77f37c11c451eeb6a 1\n";
        assert_eq!(manifest_entry(bad, "linux-x86_64"), None);
        let bad = "linux-x86_64 0.1.70 x.tar.gz nothex 1\n";
        assert_eq!(manifest_entry(bad, "linux-x86_64"), None);
    }

    #[test]
    fn bundle_root_with_or_without_a_top_folder() {
        let dir = tempfile::tempdir().unwrap();
        let flat = dir.path().join("flat");
        std::fs::create_dir_all(flat.join("bin")).unwrap();
        std::fs::write(flat.join("bin/strata"), "").unwrap();
        assert_eq!(bundle_root(&flat), Some(flat.clone()));
        let nested = dir.path().join("nested");
        std::fs::create_dir_all(nested.join("strata-control/bin")).unwrap();
        std::fs::write(nested.join("strata-control/bin/strata"), "").unwrap();
        assert_eq!(bundle_root(&nested), Some(nested.join("strata-control")));
        let empty = dir.path().join("empty");
        std::fs::create_dir_all(&empty).unwrap();
        assert_eq!(bundle_root(&empty), None);
    }

    #[test]
    fn activated_control_is_found() {
        let dir = tempfile::tempdir().unwrap();
        let comp = dir.path();
        std::fs::create_dir_all(comp.join("control/0.1.70/bin")).unwrap();
        std::fs::write(comp.join("control/0.1.70/bin/strata"), "").unwrap();
        activate(comp, "0.1.70", "0.1.70", "ab").unwrap();
        let text = std::fs::read_to_string(comp.join("control/active.json")).unwrap();
        let v: Value = serde_json::from_str(&text).unwrap();
        assert_eq!(v["folder"], "0.1.70");
        assert_eq!(super::super::control_in(comp).unwrap().version, "0.1.70");
    }
}
