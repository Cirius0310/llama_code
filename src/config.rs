use std::path::PathBuf;

use anyhow::Result;
use serde::{Deserialize, Serialize};

use crate::agent::permissions::PermissionMode;

/// Root directory for app data: llama.cpp checkout, builds, models, sessions.
pub fn data_dir() -> PathBuf {
    if let Ok(dir) = std::env::var("LLAMA_CODE_DATA_DIR") {
        return PathBuf::from(dir);
    }
    dirs::data_dir()
        .unwrap_or_else(|| PathBuf::from("."))
        .join("llama_code")
}

pub fn config_path() -> PathBuf {
    if let Ok(dir) = std::env::var("LLAMA_CODE_CONFIG_DIR") {
        return PathBuf::from(dir).join("config.toml");
    }
    dirs::config_dir()
        .unwrap_or_else(|| PathBuf::from("."))
        .join("llama_code")
        .join("config.toml")
}

pub fn models_dir() -> PathBuf {
    data_dir().join("models")
}

pub fn sessions_dir() -> PathBuf {
    if let Ok(dir) = std::env::var("LLAMA_CODE_SESSIONS_DIR") {
        return PathBuf::from(dir);
    }
    data_dir().join("sessions")
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(default)]
pub struct Config {
    /// Path to the GGUF model loaded by llama-server.
    pub model_path: Option<PathBuf>,
    /// Context size passed as `-c`.
    pub ctx_size: u32,
    /// GPU layers passed as `-ngl`; negative = let llama.cpp fit the model to VRAM.
    pub n_gpu_layers: i32,
    /// Extra raw arguments appended to the llama-server command line.
    pub extra_args: String,
    /// Sampling temperature; `None` uses the model/server default.
    pub temperature: Option<f32>,
    pub permission_mode: PermissionMode,
    pub max_iterations: u32,
    pub recent_projects: Vec<PathBuf>,
    pub theme: String,
    /// Check llama.cpp master for new commits on launch.
    pub check_updates_on_launch: bool,
}

impl Default for Config {
    fn default() -> Self {
        Self {
            model_path: None,
            ctx_size: 32768,
            n_gpu_layers: -1,
            extra_args: String::new(),
            temperature: None,
            permission_mode: PermissionMode::Ask,
            max_iterations: 60,
            recent_projects: Vec::new(),
            theme: "dark".into(),
            check_updates_on_launch: true,
        }
    }
}

impl Config {
    pub fn load() -> Self {
        let path = config_path();
        match std::fs::read_to_string(&path) {
            Ok(text) => toml::from_str(&text).unwrap_or_else(|e| {
                eprintln!("warning: could not parse {}: {e}", path.display());
                Config::default()
            }),
            Err(_) => Config::default(),
        }
    }

    pub fn save(&self) -> Result<()> {
        let path = config_path();
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        std::fs::write(&path, toml::to_string_pretty(self)?)?;
        Ok(())
    }

    pub fn add_recent_project(&mut self, dir: PathBuf) {
        self.recent_projects.retain(|p| p != &dir);
        self.recent_projects.insert(0, dir);
        self.recent_projects.truncate(12);
    }
}
