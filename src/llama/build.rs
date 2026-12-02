//! Keeps a llama.cpp build in sync with the latest upstream commit.
//!
//! Layout under the data dir:
//!   llama.cpp/        git checkout of ggml-org/llama.cpp
//!   build/            incremental CMake build directory
//!   builds/<sha>/     installed llama-server for a given commit (built here, or an
//!                     official build from `release.rs` with its libraries)
//!   builds/current -> <sha>

use std::path::{Path, PathBuf};
use std::process::Stdio;

use anyhow::{Context, Result, anyhow, bail};
use tokio::io::BufReader;
use tokio::process::Command;
use tokio::sync::mpsc::UnboundedSender;
use tokio_util::sync::CancellationToken;

use crate::config::{LlamaFrom, data_dir};
use crate::llama::server::for_each_line;

pub const REPO_URL: &str = "https://github.com/ggml-org/llama.cpp";
pub const BRANCH: &str = "master";

fn checkout_dir() -> PathBuf {
    data_dir().join("llama.cpp")
}
fn build_dir() -> PathBuf {
    data_dir().join("build")
}
pub(crate) fn builds_dir() -> PathBuf {
    data_dir().join("builds")
}

/// What `BUILD_INFO` in a build's folder says.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct BuildInfo {
    pub commit: String,
    /// "CUDA (sm_89)" for a build from source, "CUDA 13.5" for an official build.
    pub backend: String,
    /// An official build (`release.rs`), not built here.
    pub release: bool,
    /// The release's tag (`b12927`), for official builds.
    pub tag: Option<String>,
}

impl BuildInfo {
    /// For people: "b12927 · CUDA 13.5 · official build", or "commit 1a2b3c4 ·
    /// CUDA (sm_89) · built here".
    pub fn describe(&self) -> String {
        match (&self.tag, self.release) {
            (Some(tag), true) => format!("{tag} · {} · official build", self.backend),
            _ => format!("commit {} · {} · built here", short(&self.commit), self.backend),
        }
    }
}

pub(crate) fn parse_build_info(commit: &str, text: &str) -> BuildInfo {
    let mut info = BuildInfo { commit: commit.to_string(), ..Default::default() };
    for line in text.lines() {
        match line.split_once('=') {
            Some(("backend", v)) => info.backend = v.trim().to_string(),
            Some(("source", v)) => info.release = v.trim() == "release",
            Some(("tag", v)) => info.tag = Some(v.trim().to_string()),
            _ => {}
        }
    }
    info
}

/// The installed build's `BUILD_INFO` (`builds/current`).
pub fn installed_info() -> Option<BuildInfo> {
    let sha = installed_sha()?;
    let text = std::fs::read_to_string(builds_dir().join(&sha).join("BUILD_INFO")).unwrap_or_default();
    Some(parse_build_info(&sha, &text))
}

/// How llama.cpp is got: the setting, else an official build unless the installed
/// one was built here (installs from before official builds keep building).
pub fn method(setting: Option<LlamaFrom>) -> LlamaFrom {
    method_with(setting, installed_info().as_ref())
}

/// [`method`] with the installed build's info at hand.
pub fn method_with(setting: Option<LlamaFrom>, installed: Option<&BuildInfo>) -> LlamaFrom {
    setting.unwrap_or(match installed {
        Some(i) if !i.release => LlamaFrom::Source,
        _ => LlamaFrom::Release,
    })
}

/// Get the latest llama.cpp the chosen way. Returns the installed commit.
pub async fn get_latest(from: LlamaFrom, log: UnboundedSender<String>, cancel: CancellationToken) -> Result<String> {
    match from {
        LlamaFrom::Release => super::release::install_latest(log, cancel).await,
        LlamaFrom::Source => build_latest(log, cancel).await,
    }
}

#[derive(Debug, Clone, PartialEq)]
pub enum Backend {
    Cuda { nvcc: PathBuf, arch: Option<String> },
    /// AMD cards through ROCm: `hipconfig`, and the cards' gfx targets.
    Hip { hipconfig: PathBuf, targets: String },
    Vulkan,
    Cpu,
}

impl Backend {
    /// The backend without details like the CUDA architecture.
    pub fn kind(&self) -> &'static str {
        match self {
            Backend::Cuda { .. } => "CUDA",
            Backend::Hip { .. } => "ROCm",
            Backend::Vulkan => "Vulkan",
            Backend::Cpu => "CPU",
        }
    }

    pub fn label(&self) -> String {
        match self {
            Backend::Cuda { arch, .. } => match arch {
                Some(a) => format!("CUDA (sm_{a})"),
                None => "CUDA".into(),
            },
            Backend::Hip { targets, .. } => format!("ROCm ({})", targets.replace(';', ", ")),
            Backend::Vulkan => "Vulkan".into(),
            Backend::Cpu => "CPU".into(),
        }
    }
}

pub(crate) fn which(bin: &str) -> Option<PathBuf> {
    std::env::var_os("PATH").and_then(|paths| {
        std::env::split_paths(&paths)
            .map(|p| p.join(bin))
            .find(|p| p.is_file())
    })
}

/// `hipconfig` (ROCm's), on the PATH or in `/opt/rocm/bin`.
pub(crate) fn hipconfig() -> Option<PathBuf> {
    which("hipconfig").or_else(|| {
        let p = PathBuf::from("/opt/rocm/bin/hipconfig");
        p.is_file().then_some(p)
    })
}

/// The Vulkan headers and `glslc`, which a Vulkan build needs.
pub(crate) fn vulkan_sdk() -> bool {
    let headers = ["/usr/include/vulkan/vulkan.h", "/usr/local/include/vulkan/vulkan.h"].iter().any(|p| Path::new(p).exists())
        || std::process::Command::new("pkg-config").args(["--exists", "vulkan"]).status().is_ok_and(|s| s.success());
    which("glslc").is_some() && headers
}

/// Pick the best available GPU backend for this machine: CUDA with the CUDA
/// toolkit (unless the only cards are AMD's), ROCm with `hipconfig` and an AMD card
/// ROCm knows, Vulkan with its headers, else the CPU.
pub fn detect_backend() -> Backend {
    let nvcc = which("nvcc").or_else(|| {
        let p = PathBuf::from("/usr/local/cuda/bin/nvcc");
        p.is_file().then_some(p)
    });
    let gpus = super::gpu::detect();
    let hip = hipconfig().filter(|_| !gpus.gfx.is_empty());
    if let Some(hipconfig) = hip.clone()
        && (nvcc.is_none() || gpus.nvidia.is_none())
    {
        return Backend::Hip { hipconfig, targets: gpus.gfx.join(";") };
    }
    if let Some(nvcc) = nvcc {
        let arch = std::process::Command::new("nvidia-smi")
            .args(["--query-gpu=compute_cap", "--format=csv,noheader"])
            .output()
            .ok()
            .and_then(|o| String::from_utf8(o.stdout).ok())
            .and_then(|s| {
                let mut caps: Vec<String> = s
                    .lines()
                    .map(|l| l.trim().replace('.', ""))
                    .filter(|l| !l.is_empty() && l.chars().all(|c| c.is_ascii_digit()))
                    .collect();
                caps.sort();
                caps.dedup();
                (!caps.is_empty()).then(|| caps.join(";"))
            });
        return Backend::Cuda { nvcc, arch };
    }
    if vulkan_sdk() {
        return Backend::Vulkan;
    }
    Backend::Cpu
}


/// Commit SHA of the currently installed build.
pub fn installed_sha() -> Option<String> {
    let target = std::fs::read_link(builds_dir().join("current")).ok()?;
    let name = target.file_name()?.to_string_lossy().to_string();
    builds_dir()
        .join(&name)
        .join("llama-server")
        .is_file()
        .then_some(name)
}

/// Path of the installed llama-server binary, if any.
pub fn server_binary() -> Option<PathBuf> {
    if let Ok(p) = std::env::var("LLAMA_CODE_SERVER_BIN") {
        return Some(PathBuf::from(p));
    }
    // Resolve the `current` symlink so the path changes when a new build is installed,
    // which makes a running server restart with the new binary.
    let p = builds_dir().join("current").join("llama-server");
    p.canonicalize().ok().filter(|p| p.is_file())
}

/// Latest commit on the upstream branch (via `git ls-remote`, no API rate limits).
pub async fn remote_head() -> Result<String> {
    ls_remote(REPO_URL, BRANCH).await
}

/// Latest commit on `branch` of the repo at `url` (also ComfyUI's, `crate::comfy`).
pub(crate) async fn ls_remote(url: &str, branch: &str) -> Result<String> {
    let out = tokio::time::timeout(
        std::time::Duration::from_secs(30),
        Command::new("git")
            .args(["ls-remote", url, &format!("refs/heads/{branch}")])
            .stdin(Stdio::null())
            .env("GIT_TERMINAL_PROMPT", "0")
            .kill_on_drop(true)
            .output(),
    )
    .await
    .map_err(|_| anyhow!("git ls-remote timed out (no network?)"))?
    .context("running git ls-remote")?;
    if !out.status.success() {
        bail!(
            "git ls-remote failed: {}",
            String::from_utf8_lossy(&out.stderr).trim()
        );
    }
    let text = String::from_utf8_lossy(&out.stdout);
    text.split_whitespace()
        .next()
        .map(|s| s.to_string())
        .ok_or_else(|| anyhow!("empty ls-remote output"))
}

/// Process groups of build commands that are running (killed when the app exits).
static BUILD_GROUPS: std::sync::Mutex<Vec<i32>> = std::sync::Mutex::new(Vec::new());

fn kill_build_groups() {
    if let Ok(groups) = BUILD_GROUPS.try_lock() {
        for &g in groups.iter() {
            // SAFETY: plain libc call; a negative pid targets the group.
            unsafe {
                libc::kill(-g, libc::SIGKILL);
            }
        }
    }
}

/// Run a command, forwarding each output line to `log`. Fails on non-zero exit.
///
/// The command gets its own process group, so cancelling (or quitting the app)
/// stops what it started too (ninja, nvcc, compilers, git helpers).
pub(crate) async fn run_logged(
    cmd: &mut Command,
    log: &UnboundedSender<String>,
    cancel: &CancellationToken,
) -> Result<()> {
    static AT_EXIT: std::sync::Once = std::sync::Once::new();
    AT_EXIT.call_once(|| {
        extern "C" fn on_exit() {
            kill_build_groups();
        }
        // SAFETY: registering a plain extern "C" function with libc.
        unsafe {
            libc::atexit(on_exit);
        }
    });
    let _ = log.send(format!("$ {:?}", cmd.as_std()));
    cmd.stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .env("GIT_TERMINAL_PROMPT", "0")
        .process_group(0)
        .kill_on_drop(true);
    // SAFETY: prctl is async-signal-safe and only affects the child. The command
    // dies with the app even if the app is killed.
    unsafe {
        cmd.pre_exec(|| {
            libc::prctl(libc::PR_SET_PDEATHSIG, libc::SIGKILL);
            Ok(())
        });
    }
    let mut child = cmd.spawn().context("spawning build command")?;
    let pgid = child.id().map(|p| p as i32);
    if let Some(g) = pgid {
        BUILD_GROUPS.lock().unwrap().push(g);
    }
    let forget = move || {
        if let Some(g) = pgid {
            BUILD_GROUPS.lock().unwrap().retain(|&x| x != g);
        }
    };
    let stdout = child.stdout.take().unwrap();
    let stderr = child.stderr.take().unwrap();
    let l1 = log.clone();
    let l2 = log.clone();
    let t1 = tokio::spawn(async move {
        for_each_line(BufReader::new(stdout), |line| {
            let _ = l1.send(line);
        })
        .await;
    });
    let t2 = tokio::spawn(async move {
        for_each_line(BufReader::new(stderr), |line| {
            let _ = l2.send(line);
        })
        .await;
    });
    let status = tokio::select! {
        s = child.wait() => s,
        _ = cancel.cancelled() => {
            if let Some(g) = pgid {
                // SAFETY: plain libc call on the group we created.
                unsafe { libc::kill(-g, libc::SIGKILL); }
            }
            let _ = child.wait().await;
            forget();
            bail!("build cancelled");
        }
    };
    forget();
    let status = status?;
    let _ = t1.await;
    let _ = t2.await;
    if !status.success() {
        bail!("command failed with {status}");
    }
    Ok(())
}

/// Parallel compile jobs: one per CPU, but no more than memory allows (CUDA and
/// HIP template code takes a couple of GB per compiler).
fn build_jobs(cpus: usize, mem_gib: Option<u64>, cuda: bool) -> usize {
    let per_job = if cuda { 3 } else { 1 };
    match mem_gib {
        Some(m) => cpus.min((m / per_job).max(1) as usize).max(1),
        None => cpus.max(1),
    }
}

/// Total memory in GiB, from /proc/meminfo.
pub(crate) fn mem_total_gib() -> Option<u64> {
    let text = std::fs::read_to_string("/proc/meminfo").ok()?;
    let kb: u64 = text
        .lines()
        .find(|l| l.starts_with("MemTotal:"))?
        .split_whitespace()
        .nth(1)?
        .parse()
        .ok()?;
    Some(kb / (1024 * 1024))
}

pub(crate) async fn git_output(args: &[&str], dir: &Path) -> Result<String> {
    let out = Command::new("git")
        .args(args)
        .current_dir(dir)
        .stdin(Stdio::null())
        .env("GIT_TERMINAL_PROMPT", "0")
        .output()
        .await?;
    if !out.status.success() {
        bail!("git {:?}: {}", args, String::from_utf8_lossy(&out.stderr));
    }
    Ok(String::from_utf8_lossy(&out.stdout).trim().to_string())
}

/// Fetch the latest commit, build llama-server, install it and switch `current` to it.
/// Returns the installed commit SHA.
pub async fn build_latest(
    log: UnboundedSender<String>,
    cancel: CancellationToken,
) -> Result<String> {
    let src = checkout_dir();
    let missing = crate::doctor::missing_for_source_build();
    if !missing.is_empty() {
        let names: Vec<&str> = missing
            .iter()
            .map(|c| if c.pkg == crate::doctor::Pkg::Compiler { "a C/C++ compiler" } else { c.name })
            .collect();
        let how = crate::doctor::install_command(&crate::doctor::Distro::detect(), &missing)
            .map(|c| format!(" (install with `{c}`)"))
            .unwrap_or_default();
        bail!("building llama.cpp needs {}{how}", crate::doctor::list(&names));
    }
    std::fs::create_dir_all(data_dir())?;

    if !src.join(".git").is_dir() {
        let _ = log.send(format!("Cloning {REPO_URL} ..."));
        run_logged(
            // Only the latest commit: the full history is hundreds of MB.
            Command::new("git").args([
                "clone",
                "--depth",
                "1",
                "--branch",
                BRANCH,
                REPO_URL,
                &src.to_string_lossy(),
            ]),
            &log,
            &cancel,
        )
        .await?;
    } else {
        let _ = log.send("Fetching latest commits ...".into());
        run_logged(
            Command::new("git")
                .args(["fetch", "--depth", "1", "origin", BRANCH])
                .current_dir(&src),
            &log,
            &cancel,
        )
        .await?;
        run_logged(
            Command::new("git")
                .args([
                    "checkout",
                    "--force",
                    "--detach",
                    &format!("origin/{BRANCH}"),
                ])
                .current_dir(&src),
            &log,
            &cancel,
        )
        .await?;
    }
    let sha = git_output(&["rev-parse", "HEAD"], &src).await?;
    let _ = log.send(format!("Building commit {sha}"));

    let backend = detect_backend();
    let _ = log.send(format!("Backend: {}", backend.label()));

    // Reconfigure from scratch when the backend changed since the last build.
    let bdir = build_dir();
    let marker = bdir.join(".llama_code_backend");
    let label = backend.label();
    if bdir.exists() && backend_changed(std::fs::read_to_string(&marker).ok().as_deref(), &backend)
    {
        let _ = log.send("Backend changed, clearing build directory".into());
        std::fs::remove_dir_all(&bdir)?;
    }
    std::fs::create_dir_all(&bdir)?;

    let mut configure = Command::new("cmake");
    configure.args([
        "-S",
        &src.to_string_lossy(),
        "-B",
        &bdir.to_string_lossy(),
        "-DCMAKE_BUILD_TYPE=Release",
        "-DBUILD_SHARED_LIBS=OFF",
        "-DLLAMA_BUILD_TESTS=OFF",
        "-DLLAMA_BUILD_EXAMPLES=OFF",
        "-DLLAMA_BUILD_TOOLS=ON",
        "-DLLAMA_BUILD_SERVER=ON",
    ]);
    if which("ninja").is_some() {
        configure.args(["-G", "Ninja"]);
    }
    match &backend {
        Backend::Cuda { nvcc, arch } => {
            configure.env("CUDACXX", nvcc).arg("-DGGML_CUDA=ON");
            if let Some(a) = arch {
                configure.arg(format!("-DCMAKE_CUDA_ARCHITECTURES={a}"));
            }
        }
        Backend::Hip { hipconfig, targets } => {
            // As llama.cpp's build docs: ROCm's clang and HIP's root from hipconfig.
            let ask = |flag: &str| {
                std::process::Command::new(hipconfig)
                    .arg(flag)
                    .output()
                    .ok()
                    .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
                    .filter(|s| !s.is_empty())
            };
            if let Some(llvm) = ask("-l") {
                configure.env("HIPCXX", Path::new(&llvm).join("clang"));
            }
            if let Some(root) = ask("-R") {
                configure.env("HIP_PATH", root);
            }
            configure.arg("-DGGML_HIP=ON").arg(format!("-DGPU_TARGETS={targets}"));
        }
        Backend::Vulkan => {
            configure.arg("-DGGML_VULKAN=ON");
        }
        Backend::Cpu => {}
    }
    run_logged(&mut configure, &log, &cancel).await?;
    std::fs::write(&marker, &label)?;

    let cpus = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4);
    let jobs = build_jobs(
        cpus,
        mem_total_gib(),
        matches!(backend, Backend::Cuda { .. } | Backend::Hip { .. }),
    );
    let _ = log.send(format!("Compiling with {jobs} jobs"));
    let jobs = jobs.to_string();
    run_logged(
        Command::new("cmake").args([
            "--build",
            &bdir.to_string_lossy(),
            "--config",
            "Release",
            "--target",
            "llama-server",
            "-j",
            &jobs,
        ]),
        &log,
        &cancel,
    )
    .await?;

    let built = bdir.join("bin").join("llama-server");
    if !built.is_file() {
        bail!("build finished but {} is missing", built.display());
    }

    // Install into builds/<sha>/ and atomically repoint `current`.
    let staging = builds_dir().join(format!(".staging-{sha}"));
    if staging.exists() {
        std::fs::remove_dir_all(&staging)?;
    }
    std::fs::create_dir_all(&staging)?;
    std::fs::copy(&built, staging.join("llama-server"))?;
    std::fs::write(
        staging.join("BUILD_INFO"),
        format!(
            "commit={sha}\nbackend={label}\nbuilt_at={}\n",
            chrono::Local::now().to_rfc3339()
        ),
    )?;
    put_build(&sha, &staging)?;
    let _ = log.send(format!(
        "Installed llama-server {}",
        &sha[..sha.len().min(10)]
    ));
    Ok(sha)
}

/// Make the folder `files` (llama-server, BUILD_INFO, libraries) the build for
/// `sha`: moved to `builds/<sha>` (replacing one there), `current` repointed to it
/// atomically, and older builds pruned (the previous one is kept as a fallback).
pub(crate) fn put_build(sha: &str, files: &Path) -> Result<()> {
    let builds = builds_dir();
    let dest = builds.join(sha);
    let previous = installed_sha();
    if dest.exists() {
        // A running llama-server keeps its open files; the folder can go.
        let old = builds.join(format!(".old-{sha}"));
        let _ = std::fs::remove_dir_all(&old);
        std::fs::rename(&dest, &old)?;
        let _ = std::fs::remove_dir_all(&old);
    }
    std::fs::rename(files, &dest).with_context(|| format!("moving the build to {}", dest.display()))?;
    let link_tmp = builds.join(".current.tmp");
    let _ = std::fs::remove_file(&link_tmp);
    std::os::unix::fs::symlink(sha, &link_tmp)?;
    std::fs::rename(&link_tmp, builds.join("current"))?;
    prune_builds(sha, previous.as_deref().filter(|p| *p != sha));
    Ok(())
}

/// Whether the build dir (whose marker holds the label of the backend it was
/// configured for) must be cleared for `backend`. Only the kind counts: a failed
/// `nvidia-smi` call (no CUDA arch) must not wipe a CUDA build, and CMake picks
/// up a changed `-DCMAKE_CUDA_ARCHITECTURES` on reconfigure.
fn backend_changed(marker: Option<&str>, backend: &Backend) -> bool {
    let Some(marker) = marker else { return true };
    let kind = marker.split(" (").next().unwrap_or("").trim();
    kind != backend.kind()
}

/// Keep only the current build and the one before it (as a fallback).
fn prune_builds(current: &str, previous: Option<&str>) {
    let Ok(entries) = std::fs::read_dir(builds_dir()) else {
        return;
    };
    for e in entries.flatten() {
        let name = e.file_name().to_string_lossy().to_string();
        if name == "current" || name.starts_with('.') || name == current {
            continue;
        }
        if Some(name.as_str()) == previous {
            continue;
        }
        if e.path().is_dir() {
            let _ = std::fs::remove_dir_all(e.path());
        }
    }
}

/// Short form of a commit SHA for display.
pub fn short(sha: &str) -> &str {
    &sha[..sha.len().min(7)]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn backend_change_ignores_cuda_arch() {
        let cuda = |arch: Option<&str>| Backend::Cuda {
            nvcc: PathBuf::from("/usr/bin/nvcc"),
            arch: arch.map(String::from),
        };
        assert!(!backend_changed(Some("CUDA (sm_86)"), &cuda(None)));
        assert!(!backend_changed(Some("CUDA"), &cuda(Some("86"))));
        assert!(!backend_changed(Some("CUDA (sm_86)"), &cuda(Some("86"))));
        assert!(!backend_changed(Some("CUDA (sm_86)"), &cuda(Some("89"))));
        assert!(backend_changed(Some("CUDA (sm_86)"), &Backend::Vulkan));
        assert!(backend_changed(Some("CPU"), &cuda(Some("86"))));
        let hip = Backend::Hip { hipconfig: PathBuf::from("/opt/rocm/bin/hipconfig"), targets: "gfx1100;gfx1030".into() };
        assert_eq!(hip.label(), "ROCm (gfx1100, gfx1030)");
        assert!(!backend_changed(Some("ROCm (gfx1100)"), &hip));
        assert!(backend_changed(Some("Vulkan"), &hip));
        assert!(!backend_changed(Some("Vulkan"), &Backend::Vulkan));
        assert!(backend_changed(None, &Backend::Cpu));
    }

    #[test]
    fn build_info_and_method() {
        let official = parse_build_info("abc", "commit=abc\nbackend=CUDA 13.5\nsource=release\ntag=b12927\nbuilt_at=x\n");
        assert!(official.release);
        assert_eq!(official.describe(), "b12927 · CUDA 13.5 · official build");
        let here = parse_build_info("1a2b3c4d5e", "commit=1a2b3c4d5e\nbackend=CUDA (sm_89)\nbuilt_at=x\n");
        assert!(!here.release);
        assert_eq!(here.describe(), "commit 1a2b3c4 · CUDA (sm_89) · built here");
        // Unset: whatever is installed decides, official builds for new installs.
        assert_eq!(method_with(None, Some(&here)), LlamaFrom::Source);
        assert_eq!(method_with(None, Some(&official)), LlamaFrom::Release);
        assert_eq!(method_with(None, None), LlamaFrom::Release);
        assert_eq!(method_with(Some(LlamaFrom::Source), Some(&official)), LlamaFrom::Source);
        assert_eq!(method_with(Some(LlamaFrom::Release), Some(&here)), LlamaFrom::Release);
    }

    #[test]
    fn build_jobs_fit_memory() {
        assert_eq!(build_jobs(32, Some(31), true), 10);
        assert_eq!(build_jobs(8, Some(64), true), 8);
        assert_eq!(build_jobs(32, Some(15), false), 15);
        assert_eq!(build_jobs(4, Some(1), true), 1);
        assert_eq!(build_jobs(6, None, true), 6);
    }

    #[tokio::test]
    async fn cancelling_a_build_step_stops_what_it_started() {
        let (tx, _rx) = tokio::sync::mpsc::unbounded_channel();
        let cancel = CancellationToken::new();
        let c = cancel.clone();
        tokio::spawn(async move {
            tokio::time::sleep(std::time::Duration::from_millis(300)).await;
            c.cancel();
        });
        let res = run_logged(
            Command::new("bash").args(["-c", "sleep 3171 & sleep 3171; wait"]),
            &tx,
            &cancel,
        )
        .await;
        assert!(res.is_err());
        tokio::time::sleep(std::time::Duration::from_millis(200)).await;
        let left = std::process::Command::new("pgrep")
            .args(["-f", "^sleep 3171$"])
            .output()
            .unwrap();
        assert!(left.stdout.is_empty(), "grandchildren left running");
    }
}
