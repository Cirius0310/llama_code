//! Installing and updating the app's ComfyUI: git checkout, Python environment,
//! PyTorch for the driver's CUDA, ComfyUI's requirements.

use std::path::Path;

use anyhow::{Context, Result, bail};
use tokio::process::Command;
use tokio::sync::mpsc::UnboundedSender;
use tokio_util::sync::CancellationToken;

use super::{BRANCH, checkout_dir, python, repo_url, root, venv_dir};
use crate::llama::build::{git_output, ls_remote, run_logged, which};

/// Latest commit of ComfyUI's master branch.
pub async fn remote_head() -> Result<String> {
    ls_remote(&repo_url(), BRANCH).await
}

/// PyTorch's wheel index for the CUDA version the driver supports, from
/// `nvidia-smi`'s banner ("CUDA Version: 13.0", or "CUDA UMD Version: 13.5" on
/// newer drivers). `None`: no NVIDIA driver, or one too old for PyTorch's builds.
pub fn torch_index(nvidia_smi: &str) -> Option<&'static str> {
    static RE: std::sync::LazyLock<regex::Regex> = std::sync::LazyLock::new(|| {
        regex::Regex::new(r"CUDA (?:UMD )?Version:\s*(\d+)\.(\d+)").unwrap()
    });
    let c = RE.captures(nvidia_smi)?;
    let v = (c[1].parse::<u32>().ok()?, c[2].parse::<u32>().ok()?);
    match v {
        v if v >= (13, 0) => Some("cu130"),
        v if v >= (12, 8) => Some("cu128"),
        v if v >= (12, 6) => Some("cu126"),
        _ => None,
    }
}

/// The wheel index to install PyTorch from: `LLAMA_CODE_COMFY_TORCH` ("skip" leaves
/// PyTorch out, for tests), else the one for this machine's driver.
fn wanted_torch() -> Result<Option<String>> {
    if let Ok(v) = std::env::var("LLAMA_CODE_COMFY_TORCH")
        && !v.is_empty()
    {
        return Ok((v != "skip").then_some(v));
    }
    let out = std::process::Command::new("nvidia-smi")
        .output()
        .context("image generation needs an NVIDIA GPU (nvidia-smi didn't run)")?;
    let text = String::from_utf8_lossy(&out.stdout);
    match torch_index(&text) {
        Some(i) => Ok(Some(i.to_string())),
        None => bail!("the NVIDIA driver is too old for PyTorch (it needs CUDA 12.6 or newer)"),
    }
}

/// uv, if installed: it makes the environment and installs packages much faster
/// than pip, and fetches a Python 3.13 if the system has none.
fn uv() -> Option<std::path::PathBuf> {
    which("uv").or_else(|| {
        let home = dirs::home_dir()?;
        [".local/bin/uv", ".cargo/bin/uv"]
            .iter()
            .map(|p| home.join(p))
            .find(|p| p.is_file())
    })
}

/// `pip install` into the environment.
fn pip_install() -> Command {
    match uv() {
        Some(uv) => {
            let mut c = Command::new(uv);
            c.args(["pip", "install", "--python"]).arg(python());
            c
        }
        None => {
            let mut c = Command::new(python());
            c.args(["-m", "pip", "install", "--disable-pip-version-check"]);
            c
        }
    }
}

fn sha256_hex(data: &[u8]) -> String {
    use sha2::Digest;
    sha2::Sha256::digest(data).iter().map(|b| format!("{b:02x}")).collect()
}

/// Whether the requirements file `text` still has to be installed, given the
/// hash recorded after the last install (`marker`).
pub fn requirements_changed(text: &[u8], marker: Option<&str>) -> bool {
    marker.map(str::trim) != Some(sha256_hex(text).as_str())
}

const REQ_MARKER: &str = ".requirements.sha256";
const TORCH_MARKER: &str = ".torch-index";

async fn install_requirements(log: &UnboundedSender<String>, cancel: &CancellationToken) -> Result<()> {
    let req = checkout_dir().join("requirements.txt");
    let text = std::fs::read(&req).context("reading ComfyUI's requirements.txt")?;
    let marker = venv_dir().join(REQ_MARKER);
    if !requirements_changed(&text, std::fs::read_to_string(&marker).ok().as_deref()) {
        let _ = log.send("ComfyUI's requirements are installed".into());
        return Ok(());
    }
    let _ = log.send("Installing ComfyUI's requirements ...".into());
    run_logged(pip_install().arg("-r").arg(&req), log, cancel).await?;
    std::fs::write(&marker, sha256_hex(&text))?;
    Ok(())
}

async fn ensure_venv(log: &UnboundedSender<String>, cancel: &CancellationToken) -> Result<()> {
    if python().exists() {
        return Ok(());
    }
    let venv = venv_dir();
    let _ = std::fs::remove_dir_all(&venv);
    let _ = log.send("Creating the Python environment ...".into());
    match uv() {
        // --seed: pip too, in case uv is gone later.
        Some(uv) => {
            run_logged(
                Command::new(uv).args(["venv", "--seed", "--python", "3.13"]).arg(&venv),
                log,
                cancel,
            )
            .await?
        }
        None => {
            if which("python3").is_none() {
                bail!("image generation needs Python 3 (python3 wasn't found), or uv");
            }
            run_logged(Command::new("python3").args(["-m", "venv"]).arg(&venv), log, cancel).await?
        }
    }
    Ok(())
}

async fn ensure_torch(log: &UnboundedSender<String>, cancel: &CancellationToken) -> Result<()> {
    let Some(index) = wanted_torch()? else {
        return Ok(());
    };
    let marker = venv_dir().join(TORCH_MARKER);
    if std::fs::read_to_string(&marker).ok().as_deref().map(str::trim) == Some(index.as_str()) {
        return Ok(());
    }
    let _ = log.send(format!("Installing PyTorch ({index}) ..."));
    run_logged(
        pip_install()
            .args(["torch", "torchvision", "torchaudio", "--index-url"])
            .arg(format!("https://download.pytorch.org/whl/{index}")),
        log,
        cancel,
    )
    .await?;
    std::fs::write(&marker, &index)?;
    Ok(())
}

/// Clone ComfyUI, or move the checkout to the latest commit.
async fn sync_checkout(log: &UnboundedSender<String>, cancel: &CancellationToken) -> Result<String> {
    let src = checkout_dir();
    let url = repo_url();
    if !src.join(".git").is_dir() {
        let _ = std::fs::remove_dir_all(&src);
        let _ = log.send(format!("Cloning {url} ..."));
        run_logged(
            Command::new("git")
                .args(["clone", "--depth", "1", "--branch", BRANCH])
                .arg(&url)
                .arg(&src),
            log,
            cancel,
        )
        .await?;
    } else {
        let _ = log.send("Fetching ComfyUI's latest commit ...".into());
        run_logged(
            Command::new("git")
                .args(["fetch", "--depth", "1", "origin", BRANCH])
                .current_dir(&src),
            log,
            cancel,
        )
        .await?;
        checkout(&src, &format!("origin/{BRANCH}"), log, cancel).await?;
    }
    git_output(&["rev-parse", "HEAD"], &src).await
}

async fn checkout(src: &Path, rev: &str, log: &UnboundedSender<String>, cancel: &CancellationToken) -> Result<()> {
    run_logged(
        Command::new("git")
            .args(["checkout", "--force", "--detach", rev])
            .current_dir(src),
        log,
        cancel,
    )
    .await
}

/// Install ComfyUI, or update it to the latest commit. Returns the installed commit.
/// An update that fails puts the previous commit back, so a working install stays
/// working. Callers hold [`super::LOCK`].
pub async fn install_or_update(log: &UnboundedSender<String>, cancel: &CancellationToken) -> Result<String> {
    std::fs::create_dir_all(root())?;
    let previous = super::installed_sha();
    let sha = sync_checkout(log, cancel).await?;
    let setup = async {
        ensure_venv(log, cancel).await?;
        ensure_torch(log, cancel).await?;
        install_requirements(log, cancel).await
    };
    if let Err(e) = setup.await {
        if let Some(prev) = previous.as_deref().filter(|p| *p != sha) {
            let _ = log.send(format!("Update failed: {e:#}"));
            let _ = log.send(format!("Going back to ComfyUI {}", crate::llama::build::short(prev)));
            let back = CancellationToken::new();
            // Its commit may be gone from the shallow clone: fetch it again.
            let src = checkout_dir();
            if checkout(&src, prev, log, &back).await.is_err() {
                let _ = run_logged(
                    Command::new("git")
                        .args(["fetch", "--depth", "1", "origin", prev])
                        .current_dir(&src),
                    log,
                    &back,
                )
                .await;
                let _ = checkout(&src, prev, log, &back).await;
            }
            let _ = install_requirements(log, &back).await;
        }
        return Err(e);
    }
    std::fs::write(root().join("INSTALLED"), &sha)?;
    let _ = log.send(format!("ComfyUI {} is installed", crate::llama::build::short(&sha)));
    Ok(sha)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn torch_index_follows_the_driver() {
        let banner = |v: &str| format!("| NVIDIA-SMI 580.82  Driver Version: 580.82  {v} |");
        assert_eq!(torch_index(&banner("CUDA Version: 13.0")), Some("cu130"));
        assert_eq!(torch_index(&banner("CUDA UMD Version: 13.5")), Some("cu130"));
        assert_eq!(torch_index(&banner("CUDA Version: 12.9")), Some("cu128"));
        assert_eq!(torch_index(&banner("CUDA Version: 12.8")), Some("cu128"));
        assert_eq!(torch_index(&banner("CUDA Version: 12.6")), Some("cu126"));
        assert_eq!(torch_index(&banner("CUDA Version: 12.4")), None);
        assert_eq!(torch_index("command not found"), None);
    }

    #[test]
    fn requirements_install_again_only_when_they_change() {
        let text = b"torch\nnumpy>=1.25.0\n";
        assert!(requirements_changed(text, None));
        let marker = sha256_hex(text);
        assert!(!requirements_changed(text, Some(&marker)));
        assert!(!requirements_changed(text, Some(&format!("{marker}\n"))));
        assert!(requirements_changed(b"torch\nnumpy>=2\n", Some(&marker)));
    }
}
