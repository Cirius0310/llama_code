//! Keeps a llama.cpp build in sync with the latest upstream commit.
//!
//! Layout under the data dir:
//!   llama.cpp/        git checkout of ggml-org/llama.cpp
//!   build/            incremental CMake build directory
//!   builds/<sha>/     installed llama-server for a given commit
//!   builds/current -> <sha>

use std::path::{Path, PathBuf};
use std::process::Stdio;

use anyhow::{Context, Result, anyhow, bail};
use tokio::io::BufReader;
use tokio::process::Command;
use tokio::sync::mpsc::UnboundedSender;
use tokio_util::sync::CancellationToken;

use crate::config::data_dir;
use crate::llama::server::for_each_line;

pub const REPO_URL: &str = "https://github.com/ggml-org/llama.cpp";
pub const BRANCH: &str = "master";

fn checkout_dir() -> PathBuf {
    data_dir().join("llama.cpp")
}
fn build_dir() -> PathBuf {
    data_dir().join("build")
}
fn builds_dir() -> PathBuf {
    data_dir().join("builds")
}

#[derive(Debug, Clone, PartialEq)]
pub enum Backend {
    Cuda { nvcc: PathBuf, arch: Option<String> },
    Vulkan,
    Cpu,
}

impl Backend {
    /// The backend without details like the CUDA architecture.
    pub fn kind(&self) -> &'static str {
        match self {
            Backend::Cuda { .. } => "CUDA",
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
            Backend::Vulkan => "Vulkan".into(),
            Backend::Cpu => "CPU".into(),
        }
    }
}

fn which(bin: &str) -> Option<PathBuf> {
    std::env::var_os("PATH").and_then(|paths| {
        std::env::split_paths(&paths)
            .map(|p| p.join(bin))
            .find(|p| p.is_file())
    })
}

/// Pick the best available GPU backend for this machine.
pub fn detect_backend() -> Backend {
    let nvcc = which("nvcc").or_else(|| {
        let p = PathBuf::from("/usr/local/cuda/bin/nvcc");
        p.is_file().then_some(p)
    });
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
    if which("glslc").is_some() && Path::new("/usr/include/vulkan/vulkan.h").exists() {
        return Backend::Vulkan;
    }
    Backend::Cpu
}

/// Total VRAM of the first GPU in MiB, if nvidia-smi is available.
pub fn gpu_vram_mib() -> Option<u64> {
    let out = std::process::Command::new("nvidia-smi")
        .args(["--query-gpu=memory.total", "--format=csv,noheader,nounits"])
        .output()
        .ok()?;
    String::from_utf8(out.stdout)
        .ok()?
        .lines()
        .next()?
        .trim()
        .parse()
        .ok()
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
    let out = Command::new("git")
        .args(["ls-remote", REPO_URL, &format!("refs/heads/{BRANCH}")])
        .stdin(Stdio::null())
        .output()
        .await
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

/// Run a command, forwarding each output line to `log`. Fails on non-zero exit.
async fn run_logged(
    cmd: &mut Command,
    log: &UnboundedSender<String>,
    cancel: &CancellationToken,
) -> Result<()> {
    let _ = log.send(format!("$ {:?}", cmd.as_std()));
    cmd.stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .kill_on_drop(true);
    let mut child = cmd.spawn().context("spawning build command")?;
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
        s = child.wait() => s?,
        _ = cancel.cancelled() => {
            let _ = child.kill().await;
            bail!("build cancelled");
        }
    };
    let _ = t1.await;
    let _ = t2.await;
    if !status.success() {
        bail!("command failed with {status}");
    }
    Ok(())
}

async fn git_output(args: &[&str], dir: &Path) -> Result<String> {
    let out = Command::new("git")
        .args(args)
        .current_dir(dir)
        .stdin(Stdio::null())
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
    std::fs::create_dir_all(data_dir())?;

    if !src.join(".git").is_dir() {
        let _ = log.send(format!("Cloning {REPO_URL} ..."));
        run_logged(
            Command::new("git").args([
                "clone",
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
                .args(["fetch", "origin", BRANCH])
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
        Backend::Vulkan => {
            configure.arg("-DGGML_VULKAN=ON");
        }
        Backend::Cpu => {}
    }
    run_logged(&mut configure, &log, &cancel).await?;
    std::fs::write(&marker, &label)?;

    let jobs = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4)
        .to_string();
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
    let dest = builds_dir().join(&sha);
    std::fs::create_dir_all(&dest)?;
    let tmp = dest.join("llama-server.tmp");
    std::fs::copy(&built, &tmp)?;
    std::fs::rename(&tmp, dest.join("llama-server"))?;
    std::fs::write(
        dest.join("BUILD_INFO"),
        format!(
            "commit={sha}\nbackend={label}\nbuilt_at={}\n",
            chrono::Local::now().to_rfc3339()
        ),
    )?;
    let previous = installed_sha();
    let link_tmp = builds_dir().join(".current.tmp");
    let _ = std::fs::remove_file(&link_tmp);
    std::os::unix::fs::symlink(&sha, &link_tmp)?;
    std::fs::rename(&link_tmp, builds_dir().join("current"))?;
    let _ = log.send(format!(
        "Installed llama-server {}",
        &sha[..sha.len().min(10)]
    ));

    prune_builds(&sha, previous.as_deref());
    Ok(sha)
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
        assert!(!backend_changed(Some("Vulkan"), &Backend::Vulkan));
        assert!(backend_changed(None, &Backend::Cpu));
    }
}
