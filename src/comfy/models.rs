//! MOSS-Image's files for ComfyUI: downloaded from `Comfy-Org/MOSS-Image` into the
//! app's ComfyUI `models/` folders.

use std::path::PathBuf;

use anyhow::{Result, anyhow, bail};
use tokio_util::sync::CancellationToken;

use crate::models::{download, hf};

pub const REPO: &str = "Comfy-Org/MOSS-Image";

#[derive(Debug, PartialEq)]
pub struct ModelFile {
    /// Path in [`REPO`].
    pub path: &'static str,
    /// ComfyUI's models folder it goes in.
    pub folder: &'static str,
    /// What it is, for messages ("text encoder").
    pub label: &'static str,
    /// Its size, to show before the Hub was asked.
    pub approx_size: u64,
}

impl ModelFile {
    pub fn name(&self) -> &'static str {
        self.path.rsplit('/').next().unwrap_or(self.path)
    }

    pub fn local_path(&self) -> PathBuf {
        super::base_dir().join("models").join(self.folder).join(self.name())
    }
}

pub const DIFFUSION_MODEL: ModelFile = ModelFile {
    path: "diffusion_models/moss_image_sft_int8_convrot.safetensors",
    folder: "diffusion_models",
    label: "image model",
    approx_size: 5_410_000_000,
};
pub const TEXT_ENCODER: ModelFile = ModelFile {
    path: "text_encoders/qwen3.5_9b_int8_convrot.safetensors",
    folder: "text_encoders",
    label: "text encoder",
    approx_size: 9_750_000_000,
};
pub const VAE: ModelFile = ModelFile {
    path: "vae/flux2-vae_small.safetensors",
    folder: "vae",
    label: "VAE",
    approx_size: 250_000_000,
};

pub const FILES: [&ModelFile; 3] = [&DIFFUSION_MODEL, &TEXT_ENCODER, &VAE];

/// Files not downloaded yet (a download left half done counts as missing).
pub fn missing() -> Vec<&'static ModelFile> {
    FILES.into_iter().filter(|f| !f.local_path().is_file()).collect()
}

/// Download progress over all the files that were missing.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Progress {
    pub downloaded: u64,
    pub total: u64,
}

/// Download the missing files (resuming ones left half done), checking each
/// against the Hub's SHA-256.
pub async fn download_missing(cancel: &CancellationToken, mut on_progress: impl FnMut(Progress)) -> Result<()> {
    let todo = missing();
    if todo.is_empty() {
        return Ok(());
    }
    let remote = hf::list_files(REPO).await?;
    let mut plan = Vec::new();
    for f in todo {
        let r = remote
            .iter()
            .find(|r| r.path == f.path)
            .ok_or_else(|| anyhow!("{} is no longer in {REPO}", f.path))?;
        plan.push((f, r.clone()));
    }
    let total: u64 = plan.iter().map(|(_, r)| r.size).sum();
    let mut done = 0u64;
    for (f, r) in plan {
        let dest = f.local_path();
        tokio::fs::create_dir_all(dest.parent().unwrap()).await?;
        download::download_file(&hf::file_url(REPO, &r.path), &dest, r.size, cancel, |n| {
            on_progress(Progress {
                downloaded: done + n,
                total,
            })
        })
        .await?;
        if let Some(want) = r.sha256.clone() {
            let p = dest.clone();
            let got = tokio::task::spawn_blocking(move || download::sha256_file(&p)).await??;
            if !got.eq_ignore_ascii_case(&want) {
                let _ = tokio::fs::remove_file(&dest).await;
                bail!(
                    "{} was corrupted while downloading (checksum mismatch); it was removed, download it again",
                    f.name()
                );
            }
        }
        done += r.size;
    }
    on_progress(Progress { downloaded: total, total });
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn files_go_in_comfyuis_model_folders() {
        assert_eq!(DIFFUSION_MODEL.name(), "moss_image_sft_int8_convrot.safetensors");
        for f in FILES {
            assert!(f.path.starts_with(&format!("{}/", f.folder)), "{}", f.path);
            assert!(f.local_path().ends_with(format!("base/models/{}/{}", f.folder, f.name())));
        }
    }
}
