//! Official llama.cpp builds: ggml-org's GitHub releases (one per master commit,
//! tagged `bNNNNN`) carry llama-server for Linux built for CUDA, Vulkan and the
//! CPU. Installing one needs no compiler, CMake or CUDA toolkit, which is why it is
//! the default for new installs (`build::method`). It goes into the same
//! `builds/<commit>/` layout as a build from source: the archive's files side by
//! side (llama-server finds its libraries next to it, RUNPATH `$ORIGIN`), and
//! `source=release` in `BUILD_INFO`.
//!
//! A CUDA build also needs the CUDA runtime (libcudart, cuBLAS), a second archive
//! of about 450 MB; an update copies it from the installed build when the CUDA
//! version is the same (`CUDART_LIST` names its files). The ROCm build needs ROCm's
//! runtime installed (it isn't in the archive), so it is tried only with that; and
//! every GPU build must show its device in `llama-server --list-devices`, else the
//! next build in [`choices`] is tried (ROCm → Vulkan → CPU).
//! `LLAMA_CODE_LLAMA_RELEASES_URL` points the release list at a stand-in (tests).

use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use anyhow::{Context, Result, anyhow, bail};
use futures::StreamExt;
use serde::Deserialize;
use sha2::Digest;
use tokio::io::AsyncWriteExt;
use tokio::sync::mpsc::UnboundedSender;
use tokio_util::sync::CancellationToken;

use super::build::{self, builds_dir};
use super::gpu::{Gpus, Nvidia};

pub const RELEASES_URL: &str = "https://api.github.com/repos/ggml-org/llama.cpp/releases?per_page=20";

/// The file in a build's folder that lists the CUDA runtime's files.
const CUDART_LIST: &str = "CUDART_FILES";

fn releases_url() -> String {
    std::env::var("LLAMA_CODE_LLAMA_RELEASES_URL")
        .ok()
        .filter(|v| !v.is_empty())
        .unwrap_or_else(|| RELEASES_URL.into())
}

#[derive(Debug, Clone, Deserialize, PartialEq)]
pub struct Release {
    pub tag_name: String,
    /// The commit the tag points at (GitHub fills in its SHA).
    #[serde(default)]
    pub target_commitish: String,
    #[serde(default)]
    pub draft: bool,
    #[serde(default)]
    pub assets: Vec<Asset>,
}

impl Release {
    /// The commit this release was built from: the installed build's folder name.
    pub fn commit(&self) -> String {
        let c = &self.target_commitish;
        if c.len() == 40 && c.chars().all(|ch| ch.is_ascii_hexdigit()) {
            c.clone()
        } else {
            self.tag_name.clone()
        }
    }
}

#[derive(Debug, Clone, Deserialize, PartialEq)]
pub struct Asset {
    pub name: String,
    pub browser_download_url: String,
    #[serde(default)]
    pub size: u64,
    /// "sha256:<hex>" (GitHub computes it for each upload).
    #[serde(default)]
    pub digest: Option<String>,
}

/// Which build: ordered from the least to the most wanted.
#[derive(Debug, Clone, Copy, PartialEq, PartialOrd)]
pub enum Flavor {
    Cpu,
    Vulkan,
    Rocm(u32, u32),
    Cuda(u32, u32),
}

impl Flavor {
    pub fn label(&self) -> String {
        match self {
            Flavor::Cpu => "CPU".into(),
            Flavor::Vulkan => "Vulkan".into(),
            Flavor::Rocm(a, b) => format!("ROCm {a}.{b}"),
            Flavor::Cuda(a, b) => format!("CUDA {a}.{b}"),
        }
    }

    /// How llama-server names this build's devices (`CUDA0`, `ROCm0`, `Vulkan0`).
    fn device_backend(&self) -> Option<&'static str> {
        match self {
            Flavor::Cpu => None,
            Flavor::Vulkan => Some("Vulkan"),
            Flavor::Rocm(..) => Some("ROCm"),
            Flavor::Cuda(..) => Some("CUDA"),
        }
    }
}

/// What to download from one release for this computer.
#[derive(Debug, Clone, PartialEq)]
pub struct Choice {
    pub flavor: Flavor,
    pub main: Asset,
    /// The CUDA runtime, for CUDA builds.
    pub cudart: Option<Asset>,
}

impl Choice {
    /// Bytes to download (the CUDA runtime counted too).
    pub fn size(&self) -> u64 {
        self.main.size + self.cudart.as_ref().map_or(0, |c| c.size)
    }
}

/// The release assets' name for this processor.
pub fn arch() -> Option<&'static str> {
    match std::env::consts::ARCH {
        "x86_64" => Some("x64"),
        "aarch64" => Some("arm64"),
        _ => None,
    }
}

/// The builds `release` has for this computer, the most wanted first: CUDA when
/// there is an NVIDIA card and a CUDA build its driver runs (the newest CUDA version
/// up to the driver's, else one of the same major version; CUDA 13 left out cards
/// older than compute capability 7.5); ROCm for an AMD card ROCm knows, with ROCm's
/// runtime installed; Vulkan for any card with a Vulkan loader; the CPU build.
pub fn choices(release: &Release, gpus: &Gpus, arch: &str) -> Vec<Choice> {
    let tag = &release.tag_name;
    let find = |name: &str| release.assets.iter().find(|a| a.name == name).cloned();
    let mut v = Vec::new();
    if let Some(n) = &gpus.nvidia
        && let Some((a, b)) = cuda_version(release, n, arch)
        && let Some(main) = find(&format!("llama-{tag}-bin-ubuntu-cuda-{a}.{b}-{arch}.tar.gz"))
        && let Some(cudart) = find(&format!("cudart-llama-{tag}-bin-ubuntu-cuda-{a}.{b}-{arch}.tar.gz"))
    {
        v.push(Choice { flavor: Flavor::Cuda(a, b), main, cudart: Some(cudart) });
    }
    if gpus.rocm_usable()
        && let Some((a, b)) = versions(release, "rocm", arch).first().copied()
        && let Some(main) = find(&format!("llama-{tag}-bin-ubuntu-rocm-{a}.{b}-{arch}.tar.gz"))
    {
        v.push(Choice { flavor: Flavor::Rocm(a, b), main, cudart: None });
    }
    if gpus.vulkan_loader
        && (gpus.nvidia.is_some() || !gpus.others.is_empty())
        && let Some(main) = find(&format!("llama-{tag}-bin-ubuntu-vulkan-{arch}.tar.gz"))
    {
        v.push(Choice { flavor: Flavor::Vulkan, main, cudart: None });
    }
    if let Some(main) = find(&format!("llama-{tag}-bin-ubuntu-{arch}.tar.gz")) {
        v.push(Choice { flavor: Flavor::Cpu, main, cudart: None });
    }
    v
}

/// The build to take from `release`: the first of [`choices`].
pub fn choose(release: &Release, gpus: &Gpus, arch: &str) -> Option<Choice> {
    choices(release, gpus, arch).into_iter().next()
}

/// The versions of `kind` builds ("cuda", "rocm") in `release`, newest first.
fn versions(release: &Release, kind: &str, arch: &str) -> Vec<(u32, u32)> {
    let prefix = format!("llama-{}-bin-ubuntu-{kind}-", release.tag_name);
    let suffix = format!("-{arch}.tar.gz");
    let mut v: Vec<(u32, u32)> = release
        .assets
        .iter()
        .filter_map(|a| a.name.strip_prefix(&prefix)?.strip_suffix(&suffix))
        .filter_map(|v| {
            let (a, b) = v.split_once('.')?;
            Some((a.parse().ok()?, b.parse().ok()?))
        })
        .collect();
    v.sort();
    v.reverse();
    v
}

fn cuda_version(release: &Release, n: &Nvidia, arch: &str) -> Option<(u32, u32)> {
    let driver = n.driver_cuda?;
    let versions: Vec<(u32, u32)> = versions(release, "cuda", arch)
        .into_iter()
        .filter(|v| !(v.0 >= 13 && n.min_compute.is_some_and(|c| c < (7, 5))))
        .collect();
    versions
        .iter()
        .find(|v| **v <= driver)
        .or_else(|| versions.iter().find(|v| v.0 == driver.0))
        .copied()
}

/// The newest release with the best build this computer can run. A release is
/// published while its builds are still uploading, so the newest may have only some.
pub fn best(releases: &[Release], gpus: &Gpus, arch: &str) -> Option<(Release, Choice)> {
    let choices: Vec<(&Release, Choice)> = releases
        .iter()
        .filter(|r| !r.draft)
        .filter_map(|r| choose(r, gpus, arch).map(|c| (r, c)))
        .collect();
    let top = choices
        .iter()
        .map(|(_, c)| c.flavor)
        .fold(None, |m: Option<Flavor>, f| if m.is_some_and(|m| m >= f) { m } else { Some(f) })?;
    choices
        .into_iter()
        .find(|(_, c)| c.flavor == top)
        .map(|(r, c)| (r.clone(), c))
}

fn http() -> Result<reqwest::Client> {
    Ok(reqwest::Client::builder()
        .user_agent(concat!("llama_code/", env!("CARGO_PKG_VERSION")))
        .connect_timeout(Duration::from_secs(15))
        .read_timeout(Duration::from_secs(60))
        .build()?)
}

/// llama.cpp's recent releases, newest first.
pub async fn releases() -> Result<Vec<Release>> {
    let url = releases_url();
    let resp = http()?
        .get(&url)
        .header("Accept", "application/vnd.github+json")
        .send()
        .await
        .with_context(|| format!("couldn't reach {url} (no network?)"))?;
    let status = resp.status();
    if status == reqwest::StatusCode::FORBIDDEN || status == reqwest::StatusCode::TOO_MANY_REQUESTS {
        bail!("GitHub refused the request for llama.cpp's releases ({status}; it allows 60 an hour without an account), try again later");
    }
    let resp = resp.error_for_status().with_context(|| format!("couldn't read llama.cpp's releases ({url})"))?;
    resp.json().await.context("llama.cpp's release list wasn't what the app expects")
}

/// The release and build to install for this computer (reads the release list).
pub async fn latest() -> Result<(Release, Choice)> {
    let arch = arch().ok_or_else(|| anyhow!("llama.cpp has no official build for this processor ({})", std::env::consts::ARCH))?;
    let gpus = tokio::task::spawn_blocking(super::gpu::detect).await?;
    let releases = releases().await?;
    best(&releases, &gpus, arch)
        .ok_or_else(|| anyhow!("llama.cpp's recent releases have no Linux build for {arch}; build it from source instead (Settings → llama.cpp)"))
}

/// Download and install the latest official build for this computer, and switch
/// `builds/current` to it. A GPU build whose device llama-server doesn't see gives
/// way to the next of [`choices`]. Returns the commit.
pub async fn install_latest(log: UnboundedSender<String>, cancel: CancellationToken) -> Result<String> {
    let arch = arch().ok_or_else(|| anyhow!("llama.cpp has no official build for this processor ({})", std::env::consts::ARCH))?;
    let gpus = tokio::task::spawn_blocking(super::gpu::detect).await?;
    let _ = log.send(format!("Graphics: {}", gpus.describe()));
    let releases = releases().await?;
    let (release, _) = best(&releases, &gpus, arch)
        .ok_or_else(|| anyhow!("llama.cpp's recent releases have no Linux build for {arch}; build it from source instead (Settings → llama.cpp)"))?;
    let all = choices(&release, &gpus, arch);
    for (i, choice) in all.iter().enumerate() {
        match install_choice(&release, choice, &log, &cancel).await {
            Err(e) if e.downcast_ref::<NoDevice>().is_some() && i + 1 < all.len() => {
                let _ = log.send(format!("{e}; trying the {} build instead", all[i + 1].flavor.label()));
            }
            r => return r,
        }
    }
    unreachable!("best() found a build, so there is one to install")
}

/// A GPU build that sees no GPU (ROCm's libraries missing or another version, the
/// card not one the build was made for, a driver that doesn't answer).
#[derive(Debug)]
struct NoDevice(String);

impl std::fmt::Display for NoDevice {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for NoDevice {}

/// Download, check and install one build of `release`.
async fn install_choice(release: &Release, choice: &Choice, log: &UnboundedSender<String>, cancel: &CancellationToken) -> Result<String> {
    let sha = release.commit();
    let tag = &release.tag_name;
    let _ = log.send(format!("Official build {tag} (commit {}) for {}", build::short(&sha), choice.flavor.label()));

    let work = builds_dir().join(format!(".download-{tag}"));
    if work.exists() {
        std::fs::remove_dir_all(&work)?;
    }
    let files = work.join("files");
    std::fs::create_dir_all(&files)?;
    let result = async {
        let archive = work.join(&choice.main.name);
        download(&choice.main, &archive, log, cancel).await?;
        untar(&archive, &files, cancel).await?;
        let _ = std::fs::remove_file(&archive);
        if let Some(cudart) = &choice.cudart {
            let cuda = choice.flavor.label();
            let names = match reusable_cudart(&cuda) {
                Some((dir, names)) => {
                    let _ = log.send(format!("Using the CUDA runtime of the installed build ({cuda})"));
                    for n in &names {
                        if std::fs::hard_link(dir.join(n), files.join(n)).is_err() {
                            std::fs::copy(dir.join(n), files.join(n))?;
                        }
                    }
                    names
                }
                None => {
                    let archive = work.join(&cudart.name);
                    download(cudart, &archive, log, cancel).await?;
                    let rt = work.join("cudart");
                    untar(&archive, &rt, cancel).await?;
                    let _ = std::fs::remove_file(&archive);
                    let mut names = Vec::new();
                    for e in std::fs::read_dir(&rt)?.flatten() {
                        let name = e.file_name().to_string_lossy().to_string();
                        std::fs::rename(e.path(), files.join(&name))?;
                        names.push(name);
                    }
                    names.sort();
                    names
                }
            };
            std::fs::write(files.join(CUDART_LIST), names.join("\n") + "\n")?;
        }
        let server = files.join("llama-server");
        if !server.is_file() {
            bail!("the official build {tag} has no llama-server");
        }
        let _ = log.send("Checking that llama-server runs here".into());
        let version = server_version(&server).await?;
        let _ = log.send(version);
        check_devices(&server, choice.flavor, log).await?;
        std::fs::write(
            files.join("BUILD_INFO"),
            format!(
                "commit={sha}\nbackend={}\nsource=release\ntag={tag}\nbuilt_at={}\n",
                choice.flavor.label(),
                chrono::Local::now().to_rfc3339()
            ),
        )?;
        build::put_build(&sha, &files)?;
        let _ = log.send(format!("Installed llama-server {tag} ({})", choice.flavor.label()));
        Ok(sha.clone())
    }
    .await;
    let _ = std::fs::remove_dir_all(&work);
    result
}

/// A GPU build must list a device of its own backend (`CUDA0`, `ROCm0`, `Vulkan0`).
async fn check_devices(server: &Path, flavor: Flavor, log: &UnboundedSender<String>) -> Result<()> {
    let Some(want) = flavor.device_backend() else { return Ok(()) };
    let server = server.to_path_buf();
    let devices = tokio::task::spawn_blocking(move || super::gpu::list_devices(&server, Duration::from_secs(60))).await??;
    let ours: Vec<&super::gpu::Device> = devices.iter().filter(|d| d.backend == want).collect();
    if ours.is_empty() {
        return Err(NoDevice(format!("the {} build sees no graphics card", flavor.label())).into());
    }
    for d in ours {
        let _ = log.send(format!("Sees {}: {} ({} MiB)", d.backend, d.name, d.total_mib));
    }
    Ok(())
}

/// The installed build's CUDA runtime, when it is an official build for the same
/// CUDA version: its folder and the runtime's file names.
fn reusable_cudart(cuda: &str) -> Option<(PathBuf, Vec<String>)> {
    let info = build::installed_info()?;
    if !info.release || info.backend != cuda {
        return None;
    }
    let dir = builds_dir().join(&info.commit);
    let names: Vec<String> = std::fs::read_to_string(dir.join(CUDART_LIST))
        .ok()?
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty() && !l.contains('/'))
        .map(String::from)
        .collect();
    (!names.is_empty() && names.iter().all(|n| dir.join(n).exists())).then_some((dir, names))
}

/// `llama-server --version`'s version line; fails when the binary doesn't run here
/// (a library missing, a C library too old).
async fn server_version(server: &Path) -> Result<String> {
    let out = tokio::time::timeout(
        Duration::from_secs(60),
        tokio::process::Command::new(server)
            .arg("--version")
            .stdin(std::process::Stdio::null())
            .kill_on_drop(true)
            .output(),
    )
    .await
    .map_err(|_| anyhow!("llama-server --version didn't answer within a minute"))?
    .context("couldn't run the downloaded llama-server")?;
    let text = format!("{}{}", String::from_utf8_lossy(&out.stdout), String::from_utf8_lossy(&out.stderr));
    if !out.status.success() {
        bail!("the downloaded llama-server doesn't run on this computer: {}", text.trim());
    }
    Ok(text
        .lines()
        .find(|l| l.starts_with("version:"))
        .unwrap_or_else(|| text.lines().next().unwrap_or(""))
        .trim()
        .to_string())
}

fn mb(bytes: u64) -> u64 {
    (bytes + 500_000) / 1_000_000
}

/// Download `asset` to `dest`, checking its size and GitHub's SHA-256 as it arrives.
async fn download(asset: &Asset, dest: &Path, log: &UnboundedSender<String>, cancel: &CancellationToken) -> Result<()> {
    let url = &asset.browser_download_url;
    let resp = tokio::select! {
        r = http()?.get(url).send() => r.and_then(|r| r.error_for_status()).with_context(|| format!("couldn't download {}", asset.name))?,
        _ = cancel.cancelled() => bail!("cancelled"),
    };
    let total = resp.content_length().filter(|n| *n > 0).unwrap_or(asset.size);
    let mut file = tokio::fs::File::create(dest).await?;
    let mut hash = sha2::Sha256::new();
    let mut done = 0u64;
    let mut stream = resp.bytes_stream();
    let mut last = Instant::now();
    let _ = log.send(format!("Downloading {} ({} MB)", asset.name, mb(total)));
    loop {
        let chunk = tokio::select! {
            c = stream.next() => c,
            _ = cancel.cancelled() => bail!("cancelled"),
        };
        let Some(chunk) = chunk else { break };
        let chunk = chunk.with_context(|| format!("the download of {} stopped", asset.name))?;
        hash.update(&chunk);
        file.write_all(&chunk).await?;
        done += chunk.len() as u64;
        if last.elapsed() >= Duration::from_secs(1) {
            last = Instant::now();
            let pct = (done * 100).checked_div(total).unwrap_or(0);
            let _ = log.send(format!("{}: {} of {} MB ({pct}%)", asset.name, mb(done), mb(total)));
        }
    }
    file.flush().await?;
    drop(file);
    if asset.size > 0 && done != asset.size {
        bail!("the download of {} stopped early ({done} of {} bytes)", asset.name, asset.size);
    }
    if let Some(want) = asset.digest.as_deref().and_then(|d| d.strip_prefix("sha256:")) {
        let got: String = hash.finalize().iter().map(|b| format!("{b:02x}")).collect();
        if !got.eq_ignore_ascii_case(want) {
            bail!("{} doesn't match its checksum on GitHub (SHA-256 {got}, expected {want}), so nothing was installed", asset.name);
        }
    }
    Ok(())
}

/// Unpack a release `.tar.gz` (one top folder) into `dest`.
async fn untar(archive: &Path, dest: &Path, cancel: &CancellationToken) -> Result<()> {
    tokio::fs::create_dir_all(dest).await?;
    let mut child = tokio::process::Command::new("tar")
        .arg("-xzf")
        .arg(archive)
        .arg("-C")
        .arg(dest)
        .args(["--strip-components=1", "--no-same-owner"])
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
        bail!("couldn't unpack {} (is the disk full?): {}", archive.display(), err.trim());
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn asset(name: &str) -> Asset {
        Asset { name: name.into(), browser_download_url: format!("https://x/{name}"), size: 1, digest: None }
    }

    fn release(tag: &str, kinds: &[&str]) -> Release {
        let mut assets = Vec::new();
        for k in kinds {
            match *k {
                "cpu" => assets.push(asset(&format!("llama-{tag}-bin-ubuntu-x64.tar.gz"))),
                "vulkan" => assets.push(asset(&format!("llama-{tag}-bin-ubuntu-vulkan-x64.tar.gz"))),
                "rocm" => assets.push(asset(&format!("llama-{tag}-bin-ubuntu-rocm-10.0-x64.tar.gz"))),
                v => {
                    assets.push(asset(&format!("llama-{tag}-bin-ubuntu-cuda-{v}-x64.tar.gz")));
                    assets.push(asset(&format!("cudart-llama-{tag}-bin-ubuntu-cuda-{v}-x64.tar.gz")));
                }
            }
        }
        assets.push(asset(&format!("llama-{tag}-bin-ubuntu-cuda-13.5-arm64.tar.gz")));
        assets.push(asset(&format!("llama-{tag}-bin-win-cuda-13.5-x64.zip")));
        Release { tag_name: tag.into(), target_commitish: "a".repeat(40), draft: false, assets }
    }

    fn nvidia(driver: (u32, u32), cc: (u32, u32)) -> Gpus {
        Gpus {
            nvidia: Some(Nvidia { name: "x".into(), driver_cuda: Some(driver), min_compute: Some(cc), vram_mib: None }),
            others: Vec::new(),
            vulkan_loader: true,
            ..Default::default()
        }
    }

    #[test]
    fn picks_the_cuda_build_the_driver_runs() {
        let r = release("b100", &["cpu", "vulkan", "12.8", "13.5"]);
        let flavor = |g: &Gpus| choose(&r, g, "x64").map(|c| c.flavor);
        assert_eq!(flavor(&nvidia((13, 5), (8, 9))), Some(Flavor::Cuda(13, 5)));
        // A 13.0 driver: the newest build up to it.
        assert_eq!(flavor(&nvidia((13, 0), (8, 9))), Some(Flavor::Cuda(12, 8)));
        // A 12.4 driver runs CUDA 12.8 builds (minor version compatibility).
        assert_eq!(flavor(&nvidia((12, 4), (8, 6))), Some(Flavor::Cuda(12, 8)));
        // CUDA 13 doesn't support a Pascal card.
        assert_eq!(flavor(&nvidia((13, 5), (6, 1))), Some(Flavor::Cuda(12, 8)));
        // A driver too old for any CUDA build: Vulkan.
        assert_eq!(flavor(&nvidia((11, 8), (8, 6))), Some(Flavor::Vulkan));
        let c = choose(&r, &nvidia((13, 5), (8, 9)), "x64").unwrap();
        assert_eq!(c.main.name, "llama-b100-bin-ubuntu-cuda-13.5-x64.tar.gz");
        assert_eq!(c.cudart.unwrap().name, "cudart-llama-b100-bin-ubuntu-cuda-13.5-x64.tar.gz");
    }

    #[test]
    fn other_cards_get_vulkan_and_no_card_the_cpu_build() {
        let r = release("b100", &["cpu", "vulkan", "13.5"]);
        let amd = Gpus { others: vec!["AMD"], vulkan_loader: true, ..Default::default() };
        assert_eq!(choose(&r, &amd, "x64").unwrap().flavor, Flavor::Vulkan);
        let no_loader = Gpus { vulkan_loader: false, ..amd.clone() };
        assert_eq!(choose(&r, &no_loader, "x64").unwrap().flavor, Flavor::Cpu);
        assert_eq!(choose(&r, &Gpus::default(), "x64").unwrap().flavor, Flavor::Cpu);
        // Nothing for this processor.
        assert_eq!(choose(&r, &Gpus::default(), "s390x"), None);
    }

    #[test]
    fn rocm_needs_its_runtime_and_falls_back_to_vulkan() {
        let r = release("b100", &["cpu", "vulkan", "rocm", "13.5"]);
        let flavors = |g: &Gpus| choices(&r, g, "x64").iter().map(|c| c.flavor).collect::<Vec<_>>();
        let rocm = Gpus { others: vec!["AMD"], gfx: vec!["gfx1100".into()], rocm: Some("/opt/rocm/lib".into()), vulkan_loader: true, ..Default::default() };
        assert_eq!(flavors(&rocm), vec![Flavor::Rocm(10, 0), Flavor::Vulkan, Flavor::Cpu]);
        assert_eq!(choose(&r, &rocm, "x64").unwrap().main.name, "llama-b100-bin-ubuntu-rocm-10.0-x64.tar.gz");
        // Without ROCm's runtime, or a card ROCm doesn't know: Vulkan.
        assert_eq!(flavors(&Gpus { rocm: None, ..rocm.clone() }), vec![Flavor::Vulkan, Flavor::Cpu]);
        assert_eq!(flavors(&Gpus { gfx: Vec::new(), ..rocm.clone() }), vec![Flavor::Vulkan, Flavor::Cpu]);
        // NVIDIA: CUDA, then Vulkan on the same card, then the CPU.
        assert_eq!(flavors(&nvidia((13, 5), (8, 9))), vec![Flavor::Cuda(13, 5), Flavor::Vulkan, Flavor::Cpu]);
        assert_eq!(Flavor::Rocm(10, 0).label(), "ROCm 10.0");
    }

    #[test]
    fn takes_the_newest_release_with_the_best_build() {
        // b102 is still uploading: only its CPU build is there.
        let rs = vec![release("b102", &["cpu"]), release("b101", &["cpu", "13.5"]), release("b100", &["cpu", "13.5"])];
        let (r, c) = best(&rs, &nvidia((13, 5), (8, 9)), "x64").unwrap();
        assert_eq!((r.tag_name.as_str(), c.flavor), ("b101", Flavor::Cuda(13, 5)));
        // Without a GPU the newest one does.
        let (r, _) = best(&rs, &Gpus::default(), "x64").unwrap();
        assert_eq!(r.tag_name, "b102");
        // A CUDA build without its runtime archive isn't complete.
        let mut partial = release("b103", &["cpu", "13.5"]);
        partial.assets.retain(|a| !a.name.starts_with("cudart"));
        let rs = vec![partial, release("b101", &["cpu", "13.5"])];
        assert_eq!(best(&rs, &nvidia((13, 5), (8, 9)), "x64").unwrap().0.tag_name, "b101");
        let mut draft = release("b104", &["cpu", "13.5"]);
        draft.draft = true;
        assert_eq!(best(&[draft], &Gpus::default(), "x64"), None);
    }

    #[test]
    fn reads_github_release_json() {
        let json = r#"[{"tag_name":"b12927","target_commitish":"76500211950d5337bc5750df4dd98e8584ed1384","draft":false,"prerelease":true,
            "assets":[{"name":"llama-b12927-bin-ubuntu-x64.tar.gz","browser_download_url":"https://github.com/x","size":23722322,
            "digest":"sha256:df45"}]},{"tag_name":"b12926","target_commitish":"master","assets":[]}]"#;
        let rs: Vec<Release> = serde_json::from_str(json).unwrap();
        assert_eq!(rs[0].commit(), "76500211950d5337bc5750df4dd98e8584ed1384");
        assert_eq!(rs[0].assets[0].digest.as_deref(), Some("sha256:df45"));
        // Not a SHA: the tag names the build.
        assert_eq!(rs[1].commit(), "b12926");
    }
}
