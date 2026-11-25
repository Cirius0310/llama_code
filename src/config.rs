use std::collections::BTreeMap;
use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};

use anyhow::{Context, Result};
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
    pub permission_mode: PermissionMode,
    pub max_iterations: u32,
    pub recent_projects: Vec<PathBuf>,
    pub theme: String,
    /// Check llama.cpp master for new commits on launch.
    pub check_updates_on_launch: bool,
    /// Ask the model for a short session title after the first exchange.
    pub auto_titles: bool,
    /// Session that was open when the app was last used (reopened on launch).
    pub last_session: Option<String>,
    /// Window size and state from the last run.
    pub window: Option<WindowState>,
    /// Per-model settings, keyed by model file name (without `.gguf`).
    pub models: BTreeMap<String, ModelSettings>,
}

/// Window geometry remembered between launches (logical pixels).
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq)]
pub struct WindowState {
    pub width: f64,
    pub height: f64,
    pub maximized: bool,
}

/// Sampling parameters sent with each request. `None` = use the model's own
/// defaults (GGUF metadata) or llama-server's.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Default)]
#[serde(default)]
pub struct Sampling {
    pub temperature: Option<f32>,
    pub top_p: Option<f32>,
    pub top_k: Option<i32>,
    pub min_p: Option<f32>,
    pub repeat_penalty: Option<f32>,
    pub presence_penalty: Option<f32>,
    /// Maximum tokens per response; `None` = no limit.
    pub max_tokens: Option<u32>,
}

/// Settings that belong to one model.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(default)]
pub struct ModelSettings {
    pub sampling: Sampling,
    /// Reasoning effort passed to the chat template (`None` = template default).
    pub effort: Option<String>,
    /// Overrides of the global server settings.
    pub ctx_size: Option<u32>,
    pub n_gpu_layers: Option<i32>,
    pub extra_args: Option<String>,
    /// Load the vision projector (mmproj) when one is next to the model.
    pub vision: bool,
    /// Keep the projector in system RAM to leave VRAM for the model.
    pub mmproj_on_cpu: bool,
    /// Image token budget per image (`--image-min-tokens` / `--image-max-tokens`)
    /// for vision models with dynamic resolution. `None` = automatic.
    pub image_min_tokens: Option<u32>,
    pub image_max_tokens: Option<u32>,
}

impl Default for ModelSettings {
    fn default() -> Self {
        Self {
            sampling: Sampling::default(),
            effort: None,
            ctx_size: None,
            n_gpu_layers: None,
            extra_args: None,
            vision: true,
            mmproj_on_cpu: false,
            image_min_tokens: None,
            image_max_tokens: None,
        }
    }
}

/// Vendor-recommended sampling for model families we know.
pub fn recommended_sampling(model: &str) -> Option<Sampling> {
    let m = model.to_lowercase();
    let s = |t: f32, p: f32, k: i32, mp: f32| Sampling {
        temperature: Some(t),
        top_p: Some(p),
        top_k: Some(k),
        min_p: Some(mp),
        ..Default::default()
    };
    if m.contains("inkling") || m.contains("gpt-oss") {
        Some(s(1.0, 1.0, 0, 0.0))
    } else if m.contains("qwen3.5") || m.contains("qwen3_5") {
        // Thinking mode, precise coding tasks.
        Some(s(0.6, 0.95, 20, 0.0))
    } else if m.contains("qwen3") && m.contains("coder") {
        Some(Sampling {
            repeat_penalty: Some(1.05),
            ..s(0.7, 0.8, 20, 0.0)
        })
    } else if m.contains("qwen3") && m.contains("thinking") {
        Some(s(0.6, 0.95, 20, 0.0))
    } else if m.contains("qwen3") {
        Some(s(0.7, 0.8, 20, 0.0))
    } else if m.contains("devstral") {
        Some(Sampling {
            temperature: Some(0.15),
            ..Default::default()
        })
    } else {
        None
    }
}

pub fn model_key(path: &std::path::Path) -> String {
    path.file_stem()
        .map(|s| s.to_string_lossy().to_string())
        .unwrap_or_default()
}

impl Default for Config {
    fn default() -> Self {
        Self {
            model_path: None,
            ctx_size: 65536,
            n_gpu_layers: -1,
            extra_args: String::new(),
            permission_mode: PermissionMode::Ask,
            max_iterations: 60,
            recent_projects: Vec::new(),
            theme: "dark".into(),
            check_updates_on_launch: true,
            auto_titles: true,
            last_session: None,
            window: None,
            models: BTreeMap::new(),
        }
    }
}

/// Why the config file could not be read at startup, if it couldn't.
static LOAD_ERROR: Mutex<Option<String>> = Mutex::new(None);

/// The error from the last config file that failed to parse (it was moved to
/// `config.toml.bad` and defaults were used instead).
pub fn load_error() -> Option<String> {
    LOAD_ERROR.lock().unwrap().clone()
}

/// Write `bytes` to `path` via a temporary file in the same directory and a rename,
/// so readers never see a half-written file and a running binary can be replaced.
pub fn write_atomic(path: &Path, bytes: &[u8]) -> Result<()> {
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    let parent = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    std::fs::create_dir_all(parent)?;
    let mut name = std::ffi::OsString::from(".");
    name.push(path.file_name().unwrap_or_default());
    name.push(format!(
        ".tmp-{}-{}",
        std::process::id(),
        COUNTER.fetch_add(1, Ordering::Relaxed)
    ));
    let tmp = parent.join(name);
    let res = (|| -> Result<()> {
        let mut f =
            std::fs::File::create(&tmp).with_context(|| format!("writing {}", tmp.display()))?;
        f.write_all(bytes)
            .and_then(|_| f.sync_all())
            .with_context(|| format!("writing {}", tmp.display()))?;
        std::fs::rename(&tmp, path).with_context(|| format!("writing {}", path.display()))?;
        Ok(())
    })();
    if res.is_err() {
        let _ = std::fs::remove_file(&tmp);
    }
    res
}

/// Path a config file that failed to parse is moved to.
fn bad_path(path: &Path) -> PathBuf {
    let mut name = path.file_name().unwrap_or_default().to_os_string();
    name.push(".bad");
    path.with_file_name(name)
}

impl Config {
    pub fn load() -> Self {
        let (cfg, err) = Self::load_from(&config_path());
        if let Some(e) = err {
            eprintln!("warning: {e}");
            *LOAD_ERROR.lock().unwrap() = Some(e);
        }
        cfg
    }

    /// Read the config at `path`. A file that doesn't parse is moved aside to
    /// `<name>.bad` (so saving the defaults can't overwrite it) and the error returned.
    pub fn load_from(path: &Path) -> (Self, Option<String>) {
        let Ok(text) = std::fs::read_to_string(path) else {
            return (Config::default(), None);
        };
        match toml::from_str(&text) {
            Ok(cfg) => (cfg, None),
            Err(e) => {
                let bad = bad_path(path);
                let moved = match std::fs::rename(path, &bad) {
                    Ok(()) => format!("it was moved to {}", bad.display()),
                    Err(re) => format!("moving it to {} failed: {re}", bad.display()),
                };
                let msg = format!(
                    "Could not read settings from {}; using defaults ({moved}).\n{e}",
                    path.display()
                );
                (Config::default(), Some(msg))
            }
        }
    }

    pub fn save(&self) -> Result<()> {
        self.save_to(&config_path())
    }

    pub fn save_to(&self, path: &Path) -> Result<()> {
        write_atomic(path, toml::to_string_pretty(self)?.as_bytes())
    }

    /// Settings of the selected model (defaults if it has none yet).
    pub fn model_settings(&self) -> ModelSettings {
        self.model_path
            .as_deref()
            .and_then(|p| self.models.get(&model_key(p)).cloned())
            .unwrap_or_else(|| self.new_model_settings())
    }

    fn new_model_settings(&self) -> ModelSettings {
        let name = self
            .model_path
            .as_deref()
            .map(model_key)
            .unwrap_or_default();
        ModelSettings {
            sampling: recommended_sampling(&name).unwrap_or_default(),
            ..Default::default()
        }
    }

    /// Mutable settings of the selected model, created with recommended values.
    pub fn model_settings_mut(&mut self) -> Option<&mut ModelSettings> {
        let key = model_key(self.model_path.as_deref()?);
        let fresh = self.new_model_settings();
        Some(self.models.entry(key).or_insert(fresh))
    }

    pub fn effective_ctx(&self) -> u32 {
        self.model_settings().ctx_size.unwrap_or(self.ctx_size)
    }

    pub fn effective_gpu_layers(&self) -> i32 {
        self.model_settings()
            .n_gpu_layers
            .unwrap_or(self.n_gpu_layers)
    }

    pub fn effective_extra_args(&self) -> String {
        self.model_settings()
            .extra_args
            .unwrap_or_else(|| self.extra_args.clone())
    }

    pub fn add_recent_project(&mut self, dir: PathBuf) {
        self.recent_projects.retain(|p| p != &dir);
        self.recent_projects.insert(0, dir);
        self.recent_projects.truncate(12);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn per_model_settings_and_presets() {
        let mut c = Config {
            model_path: Some(PathBuf::from("/m/Inkling-2-Mini-UD-Q4_K_M.gguf")),
            ..Default::default()
        };
        // Unconfigured model: recommended sampling, global server settings.
        assert_eq!(c.model_settings().sampling.top_k, Some(0));
        assert_eq!(c.effective_ctx(), 65536);
        let m = c.model_settings_mut().unwrap();
        m.ctx_size = Some(131072);
        m.extra_args = Some("-ub 128".into());
        m.effort = Some("low".into());
        assert_eq!(c.effective_ctx(), 131072);
        assert_eq!(c.effective_extra_args(), "-ub 128");
        // Round-trips through TOML.
        let back: Config = toml::from_str(&toml::to_string_pretty(&c).unwrap()).unwrap();
        assert_eq!(back, c);
        // Another model keeps the global values.
        c.model_path = Some(PathBuf::from("/m/other.gguf"));
        assert_eq!(c.effective_ctx(), 65536);
        assert_eq!(c.model_settings().sampling, Sampling::default());
    }

    #[test]
    fn bad_config_is_moved_aside_not_overwritten() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("config.toml");
        let broken = "ctx_size = \"not a number\"\n[[[\n";
        std::fs::write(&path, broken).unwrap();
        let (cfg, err) = Config::load_from(&path);
        assert_eq!(cfg, Config::default());
        let err = err.expect("parse error reported");
        assert!(err.contains("config.toml.bad"), "{err}");
        let bad = dir.path().join("config.toml.bad");
        assert_eq!(std::fs::read_to_string(&bad).unwrap(), broken);
        assert!(!path.exists());
        // Saving the defaults afterwards leaves the broken file alone.
        cfg.save_to(&path).unwrap();
        assert_eq!(std::fs::read_to_string(&bad).unwrap(), broken);
        let (again, err) = Config::load_from(&path);
        assert_eq!((again, err), (Config::default(), None));
        // No temp files left behind.
        let names: Vec<_> = std::fs::read_dir(dir.path())
            .unwrap()
            .map(|e| e.unwrap().file_name().to_string_lossy().to_string())
            .collect();
        assert_eq!(names.len(), 2, "{names:?}");
    }

    #[test]
    fn missing_config_is_not_an_error() {
        let dir = tempfile::tempdir().unwrap();
        let (cfg, err) = Config::load_from(&dir.path().join("config.toml"));
        assert_eq!((cfg, err), (Config::default(), None));
    }
}
