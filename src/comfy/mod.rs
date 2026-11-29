//! The app's own ComfyUI, behind the GenerateImage tool (`tools::image`): MOSS-Image SFT
//! (int8 convrot files from `Comfy-Org/MOSS-Image`). Installed, updated and started by
//! the app; never someone else's ComfyUI.
//!
//! Layout under `<data>/comfyui` (or `LLAMA_CODE_COMFY_DIR`):
//!   ComfyUI/   git checkout of Comfy-Org/ComfyUI (master), kept clean
//!   venv/      its Python environment (PyTorch for the driver's CUDA)
//!   base/      ComfyUI's `--base-directory`: models/, output/, input/, user/, temp/
//!   INSTALLED  the commit of the last install or update that finished

pub mod client;
pub mod install;
pub mod models;
pub mod server;
pub mod workflow;

use std::path::PathBuf;
use std::sync::Mutex;

use crate::config::data_dir;

pub const REPO_URL: &str = "https://github.com/Comfy-Org/ComfyUI";
pub const BRANCH: &str = "master";

/// Repository to install from: ComfyUI's, or `LLAMA_CODE_COMFY_REPO` (tests).
pub fn repo_url() -> String {
    std::env::var("LLAMA_CODE_COMFY_REPO")
        .ok()
        .filter(|u| !u.is_empty())
        .unwrap_or_else(|| REPO_URL.into())
}

pub fn root() -> PathBuf {
    match std::env::var_os("LLAMA_CODE_COMFY_DIR") {
        Some(d) if !d.is_empty() => PathBuf::from(d),
        _ => data_dir().join("comfyui"),
    }
}

pub fn checkout_dir() -> PathBuf {
    root().join("ComfyUI")
}

pub fn venv_dir() -> PathBuf {
    root().join("venv")
}

pub fn base_dir() -> PathBuf {
    root().join("base")
}

pub fn python() -> PathBuf {
    venv_dir().join("bin").join("python")
}

/// A ComfyUI that is already running, to use instead of starting the app's own:
/// `LLAMA_CODE_COMFY_URL` (tests and development). Install and models then don't matter.
pub fn external_url() -> Option<String> {
    std::env::var("LLAMA_CODE_COMFY_URL")
        .ok()
        .map(|u| u.trim_end_matches('/').to_string())
        .filter(|u| !u.is_empty())
}

/// Commit of the installed ComfyUI, if an install finished.
pub fn installed_sha() -> Option<String> {
    let sha = std::fs::read_to_string(root().join("INSTALLED")).ok()?;
    let sha = sha.trim();
    (!sha.is_empty() && checkout_dir().join("main.py").is_file() && python().exists())
        .then(|| sha.to_string())
}

/// Held while ComfyUI runs, installs or updates: an update never changes the files
/// under a running ComfyUI, and two images are never made at once.
pub static LOCK: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());

/// What the setup in progress is doing ("Downloading the model (40%)"), for the
/// tool's answer while it isn't ready. `None` when nothing is being set up.
static SETUP: Mutex<Option<String>> = Mutex::new(None);

pub fn set_setup_status(s: Option<String>) {
    *SETUP.lock().unwrap() = s;
}

pub fn setup_status() -> Option<String> {
    SETUP.lock().unwrap().clone()
}

/// Why an image can't be made yet, if it can't.
pub fn not_ready() -> Option<String> {
    if external_url().is_some() {
        return None;
    }
    let busy = setup_status().map(|s| format!(" ({s})")).unwrap_or_default();
    if installed_sha().is_none() {
        return Some(format!(
            "Image generation isn't ready: ComfyUI isn't installed yet{busy}. The user can install it in Settings → Images."
        ));
    }
    let missing = models::missing();
    if !missing.is_empty() {
        let names: Vec<&str> = missing.iter().map(|f| f.label).collect();
        return Some(format!(
            "Image generation isn't ready: the {} {} not downloaded yet{busy}. The user can download {} in Settings → Images.",
            names.join(" and "),
            if missing.len() == 1 { "is" } else { "are" },
            if missing.len() == 1 { "it" } else { "them" },
        ));
    }
    None
}

/// Make an image: start ComfyUI (or use [`external_url`]), run MOSS-Image's graph,
/// stop ComfyUI again. Returns the PNG. Callers hold [`LOCK`] and have freed the GPU.
pub async fn make_image(
    req: &workflow::Request,
    mut progress: impl FnMut(String),
    cancel: &tokio_util::sync::CancellationToken,
) -> anyhow::Result<Vec<u8>> {
    let graph = workflow::graph(req, &format!("llama_code/{}", uuid::Uuid::new_v4()));
    if let Some(url) = external_url() {
        return client::generate(&url, &graph, progress, cancel).await;
    }
    progress("Starting ComfyUI".into());
    let comfy = server::Comfy::start(cancel).await?;
    let made = client::generate(&comfy.url, &graph, &mut progress, cancel).await;
    comfy.stop().await;
    made
}

/// Clears the setup status when the setup ends, however it ends.
struct SetupGuard;

impl Drop for SetupGuard {
    fn drop(&mut self) {
        set_setup_status(None);
    }
}

/// Install ComfyUI (or, with `update`, update it to the latest commit), then
/// download the model files that are missing. Takes [`LOCK`], so it waits for an
/// image being made and never runs under one.
pub async fn setup(
    update: bool,
    log: &tokio::sync::mpsc::UnboundedSender<String>,
    mut on_download: impl FnMut(models::Progress),
    cancel: &tokio_util::sync::CancellationToken,
) -> anyhow::Result<()> {
    let _lock = LOCK.lock().await;
    let _guard = SetupGuard;
    if update || installed_sha().is_none() {
        set_setup_status(Some(if installed_sha().is_some() { "updating ComfyUI" } else { "installing ComfyUI" }.into()));
        install::install_or_update(log, cancel).await?;
    }
    if !models::missing().is_empty() {
        set_setup_status(Some("downloading the model".into()));
        let _ = log.send(format!("Downloading MOSS-Image from {} ...", models::REPO));
        models::download_missing(cancel, |p| {
            if let Some(pct) = (p.downloaded * 100).checked_div(p.total) {
                set_setup_status(Some(format!("downloading the model, {pct}%")));
            }
            on_download(p)
        })
        .await?;
        let _ = log.send("MOSS-Image is downloaded".into());
    }
    Ok(())
}
