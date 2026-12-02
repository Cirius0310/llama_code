use std::collections::{BTreeMap, BTreeSet, HashSet};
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
    /// Context size passed as `-c`; 0 = automatic (see [`AUTO_CTX_MIN`]).
    pub ctx_size: u32,
    /// GPU layers passed as `-ngl`; negative = let llama.cpp fit the model to VRAM.
    pub n_gpu_layers: i32,
    /// Extra raw arguments appended to the llama-server command line.
    pub extra_args: String,
    pub permission_mode: PermissionMode,
    /// The mode before plan mode was turned on (offered when approving a plan).
    pub mode_before_plan: Option<PermissionMode>,
    pub recent_projects: Vec<PathBuf>,
    pub theme: String,
    /// Check for a newer llama.cpp on launch (a release, or a commit on master when
    /// it is built from source).
    pub check_updates_on_launch: bool,
    /// How the app gets llama.cpp (Settings → llama.cpp). Unset: an official build,
    /// unless the installed one was built here (`llama::build::method`).
    pub llama_cpp_from: Option<LlamaFrom>,
    /// Ask the model for a short session title after the first exchange.
    pub auto_titles: bool,
    /// Session that was open when the app was last used (reopened on launch).
    pub last_session: Option<String>,
    /// Window size and state from the last run.
    pub window: Option<WindowState>,
    /// Per-model settings, keyed by model file name (without `.gguf`).
    pub models: BTreeMap<String, ModelSettings>,
    /// Context size llama.cpp picked the last time it chose one automatically, per
    /// model (keyed like `models`). It changes with free VRAM, so this is only
    /// what the app shows until the server reports the size again.
    pub last_auto_ctx: BTreeMap<String, u64>,
    /// Where WebFetch loads pages when plain requests aren't enough.
    pub web_browser: BrowserMode,
    /// "Always allow" rules for commands and the web (`Bash(cargo)`,
    /// `WebFetch(docs.rs)`, `WebSearch`; `permissions::kept_per_project`), per
    /// project folder. "Allow all edits" stays with its session.
    pub allowed: BTreeMap<String, BTreeSet<String>>,
    /// Image generation (the GenerateImage tool, through the app's own ComfyUI).
    pub images: ImageSettings,
    /// Where the model runs: the app's own llama-server, or OpenRouter.
    pub model_source: ModelSource,
    pub openrouter: OpenRouterSettings,
    /// Strata, the app's own install of it (`crate::strata`, Settings → Strata).
    pub strata: StrataSettings,
}

/// Settings → llama.cpp → Get llama.cpp.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
pub enum LlamaFrom {
    /// ggml-org's official builds for this computer's GPU (`llama::release`).
    #[serde(rename = "release")]
    Release,
    /// Compiled here from master (`llama::build::build_latest`).
    #[serde(rename = "source")]
    Source,
}

/// Settings → Model → Model source.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, Default)]
pub enum ModelSource {
    /// A GGUF model on llama-server, which the app builds and starts.
    #[default]
    #[serde(rename = "local")]
    Local,
    /// A model on OpenRouter's API (`crate::openrouter`), paid per token.
    #[serde(rename = "openrouter")]
    OpenRouter,
    /// A model installed with the app's Strata (`crate::strata`), served by Strata.
    #[serde(rename = "strata")]
    Strata,
}

/// The model used through OpenRouter. The API key isn't here: it has a file of
/// its own (`openrouter::api_key`).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Default)]
#[serde(default)]
pub struct OpenRouterSettings {
    /// OpenRouter's model id, e.g. `qwen/qwen3-coder`.
    pub model: Option<String>,
    /// Per-model settings, keyed by model id.
    pub models: BTreeMap<String, ApiModelSettings>,
    /// Models used lately, the latest first (the composer's model menu lists them).
    pub recent: Vec<String>,
}

/// How many OpenRouter models the composer's menu remembers.
pub const RECENT_API_MODELS: usize = 8;

impl OpenRouterSettings {
    /// Make `id` the model, and the first of the recent ones.
    pub fn choose(&mut self, id: &str) {
        self.model = Some(id.to_string());
        self.recent.retain(|r| r != id);
        self.recent.insert(0, id.to_string());
        self.recent.truncate(RECENT_API_MODELS);
    }

    /// List `id` in the model menu without using it yet (at the top).
    pub fn remember(&mut self, id: &str) {
        if !self.recent.iter().any(|r| r == id) {
            self.recent.insert(0, id.to_string());
            self.recent.truncate(RECENT_API_MODELS);
        }
    }

    /// Take `id` out of the model menu (the model in use stays listed there).
    pub fn forget(&mut self, id: &str) {
        self.recent.retain(|r| r != id);
    }

    /// Settings of the selected model (defaults if it has none yet).
    pub fn model_settings(&self) -> ApiModelSettings {
        self.model
            .as_ref()
            .and_then(|m| self.models.get(m).cloned())
            .unwrap_or_default()
    }
}

/// Settings of one OpenRouter model.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Default)]
#[serde(default)]
pub struct ApiModelSettings {
    /// `None` = the model's defaults (OpenRouter passes on the provider's).
    pub sampling: Sampling,
    /// Reasoning effort (`None` = the model's default).
    pub effort: Option<String>,
    /// Most of the model's context window to use: every step sends the whole
    /// conversation and is paid per token, so a smaller window compacts sooner and
    /// costs less per step. `None` = the model's whole window.
    pub max_context: Option<u64>,
}

/// Settings → Images: the GenerateImage tool and the ComfyUI behind it (`crate::comfy`).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(default)]
pub struct ImageSettings {
    /// Offer the GenerateImage tool to the model (installs ComfyUI and the model).
    pub enabled: bool,
    /// Update ComfyUI by itself when a newer commit is out (checked at launch and daily).
    pub auto_update: bool,
    pub quality: ImageQuality,
}

impl Default for ImageSettings {
    fn default() -> Self {
        Self {
            enabled: false,
            auto_update: true,
            quality: ImageQuality::Best,
        }
    }
}

/// Settings → Strata (`crate::strata`).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(default)]
pub struct StrataSettings {
    /// Where Strata's model files go (`None`: [`crate::strata::default_data_dir`]).
    /// They are large (tens of GB each) and read while the model writes.
    pub data_dir: Option<PathBuf>,
    /// Install a newer Strata engine or Control by itself (checked at launch and daily).
    pub auto_update: bool,
    /// The installed model in use, by Strata's id (`inkling-2-mini-sq-15`).
    pub model: Option<String>,
    /// Per-model settings, keyed by Strata's id.
    pub models: BTreeMap<String, StrataModelSettings>,
}

impl Default for StrataSettings {
    fn default() -> Self {
        Self {
            data_dir: None,
            auto_update: true,
            model: None,
            models: BTreeMap::new(),
        }
    }
}

/// Settings of one Strata model.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Default)]
#[serde(default)]
pub struct StrataModelSettings {
    /// `None` = Strata's defaults for the model (its model card's).
    pub sampling: Sampling,
    /// Reasoning effort (`None` = the model's default).
    pub effort: Option<String>,
    /// How Strata sets the model up (its setup runs again when they change; `None`:
    /// Strata's choice): the context in tokens, pictures (`yes`, `gpu`, `cpu`, `no`),
    /// and for Qwen3.8-Flash-Next the KV format (`int8`, `q4_0`, `k8v4`) and drafter
    /// (`mtp`, `dflash2`, `off`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub context: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub vision: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub kv: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub drafter: Option<String>,
    /// Leave RAM free for the user's own work (`STRATA_RAM_KEEP_GIB`, as Strata's
    /// app does): experts that don't fit beside it are read from the SSD.
    pub ram_keep: bool,
    /// Unload the engine after this many seconds without requests (`None`: never).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub idle_unload_s: Option<u64>,
    /// More engine options, added to the model's own at every start.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub extra_args: Option<String>,
}

impl StrataSettings {
    /// The folder model files go to.
    pub fn data_dir(&self) -> PathBuf {
        self.data_dir.clone().unwrap_or_else(crate::strata::default_data_dir)
    }

    /// Settings of the model in use.
    pub fn model_settings(&self) -> StrataModelSettings {
        self.model
            .as_ref()
            .and_then(|m| self.models.get(m).cloned())
            .unwrap_or_default()
    }

    pub fn model_settings_mut(&mut self) -> Option<&mut StrataModelSettings> {
        let id = self.model.clone()?;
        Some(self.models.entry(id).or_default())
    }
}

/// Sampling preset for MOSS-Image (`comfy::workflow`).
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, Default)]
#[serde(rename_all = "snake_case")]
pub enum ImageQuality {
    /// ComfyUI's template: er_sde, 25 steps, CFG 2.5, the guide's negative prompt.
    Fast,
    /// OpenMOSS's own settings: Euler, 50 steps, CFG 3, shift 5, block 22 skipped on
    /// the negative branch, no negative prompt.
    #[default]
    Best,
}

/// Where WebFetch loads pages that turn away plain requests or need JavaScript.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, Default)]
#[serde(rename_all = "snake_case")]
pub enum BrowserMode {
    /// The user's own running Chrome, through the Llama Code extension
    /// (`tools/extension.rs`); the separate one while it isn't connected.
    /// ("profile" was a copy of the user's profile, which this replaced.)
    #[default]
    #[serde(alias = "profile")]
    Yours,
    /// A hidden Chrome of the app's own with a fresh profile, without the user's logins.
    Separate,
    /// No browser: such pages are reported as blocked.
    Off,
}

/// The context window as known before the server reports it ([`Config::ctx_guess`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CtxGuess {
    /// A fixed size (`-c`).
    Fixed(u64),
    /// Automatic: the size llama.cpp picked the last time.
    LastAuto(u64),
    /// Automatic, and never seen for this model.
    Auto,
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
    /// Draft tokens with the model's multi-token prediction head, if it has one
    /// (`--spec-type draft-mtp`).
    pub mtp: bool,
    /// KV cache type for keys and values (`-ctk`/`-ctv`), e.g. `q8_0`. `None` = f16.
    pub kv_cache: Option<String>,
    /// The model whose server settings these started from: one with the same base
    /// model, set up before this one was first used ([`ModelSettings::with_server_settings_of`]).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub settings_from: Option<String>,
    /// What auto-tuning chose for this model file (Settings → Model → Auto-tune).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tuning: Option<Tuning>,
}

/// The result of auto-tuning (`llama::tune`): which weights stay in system RAM so
/// the context can grow while generation and prompt reading keep at least half of
/// the speed they have with every weight on the GPU, and what was measured.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Default)]
#[serde(default)]
pub struct Tuning {
    /// `-ot` value that keeps those tensors in RAM (`None`: all fit on the GPU).
    pub cpu_tensors: Option<String>,
    /// The layers whose FFN or expert weights those are.
    pub cpu_layers: Vec<u32>,
    pub cpu_mib: u64,
    /// `-fitt` (MiB of VRAM left free), measured when the extra arguments set none.
    pub fit_target_mib: Option<u32>,
    /// Context and speeds (tokens/s) with the tuning, as measured.
    pub n_ctx: u64,
    pub gen_tps: f64,
    pub prompt_tps: f64,
    /// The same with every weight on the GPU.
    pub full_n_ctx: u64,
    pub full_gen_tps: f64,
    pub full_prompt_tps: f64,
    /// Generation speed as a share of full speed, per kind of text measured.
    pub gen_shares: Vec<f64>,
    /// The trained context was reached.
    pub max_ctx: bool,
    /// When (RFC 3339) and with which llama.cpp build it was measured.
    pub tuned_at: String,
    pub llama_cpp: Option<String>,
    /// The server settings it was measured with ([`Config::tuning_fingerprint`]).
    pub settings: String,
}

impl ModelSettings {
    /// These settings with the server settings (context, KV cache, GPU layers, extra
    /// arguments, vision projector, MTP) of `key`'s settings `other`. A fine-tune or
    /// abliterated copy needs the same VRAM as its base model: without them it would
    /// get the global defaults, and a fixed context that doesn't fit moves layers to
    /// the CPU (Qwen3.8 27B: 9 instead of 100 tokens/s).
    pub fn with_server_settings_of(self, key: &str, other: &ModelSettings) -> Self {
        Self {
            ctx_size: other.ctx_size,
            n_gpu_layers: other.n_gpu_layers,
            extra_args: other.extra_args.clone(),
            vision: other.vision,
            mmproj_on_cpu: other.mmproj_on_cpu,
            image_min_tokens: other.image_min_tokens,
            image_max_tokens: other.image_max_tokens,
            mtp: other.mtp,
            kv_cache: other.kv_cache.clone(),
            settings_from: Some(key.to_string()),
            ..self
        }
    }
}

/// KV cache types offered in the settings (llama.cpp names). f16 is the default.
pub const KV_CACHE_TYPES: [&str; 2] = ["f16", "q8_0"];

/// With an automatic context size, llama.cpp picks the largest context that keeps
/// the whole model in VRAM, but never less than this (an agent's system prompt and
/// tools alone take several thousand tokens); below it, layers move to the CPU.
pub const AUTO_CTX_MIN: u32 = 16384;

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
            mtp: true,
            kv_cache: None,
            settings_from: None,
            tuning: None,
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
    } else if qwen3_minor(&m) == Some(8) {
        // Qwen3.8's model card, thinking mode (see `recommended_sampling_no_thinking`).
        Some(Sampling {
            presence_penalty: Some(0.0),
            repeat_penalty: Some(1.0),
            ..s(1.0, 0.95, 20, 0.0)
        })
    } else if qwen3_minor(&m).is_some_and(|v| v >= 5) {
        // Qwen3.5 and later (3.6, 3.8, ...): thinking mode, precise coding tasks.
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

/// Vendor-recommended sampling with thinking switched off, for families that
/// recommend a different set then. [`recommended_sampling`] is for thinking.
pub fn recommended_sampling_no_thinking(model: &str) -> Option<Sampling> {
    // Qwen3.8's model card, instruct (non-thinking) mode.
    (qwen3_minor(&model.to_lowercase()) == Some(8)).then_some(Sampling {
        temperature: Some(0.7),
        top_p: Some(0.8),
        top_k: Some(20),
        min_p: Some(0.0),
        presence_penalty: Some(1.5),
        repeat_penalty: Some(1.0),
        max_tokens: None,
    })
}

/// The minor version in a Qwen3.x model name (`qwen3.8-27b` → 8, `qwen3_5` → 5).
fn qwen3_minor(name: &str) -> Option<u32> {
    let re = regex::Regex::new(r"qwen3[._](\d+)").unwrap();
    re.captures(name)?[1].parse().ok()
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
            mode_before_plan: None,
            recent_projects: Vec::new(),
            theme: "dark".into(),
            check_updates_on_launch: true,
            llama_cpp_from: None,
            auto_titles: true,
            last_session: None,
            window: None,
            models: BTreeMap::new(),
            last_auto_ctx: BTreeMap::new(),
            web_browser: BrowserMode::Yours,
            allowed: BTreeMap::new(),
            images: ImageSettings::default(),
            model_source: ModelSource::Local,
            openrouter: OpenRouterSettings::default(),
            strata: StrataSettings::default(),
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

    /// First use of the selected model: store its settings, starting from the server
    /// settings of a model already set up here with the same base model, if any.
    pub fn set_up_selected_model(&mut self) {
        if self.model_path.as_deref().is_some_and(|p| !self.models.contains_key(&model_key(p))) {
            let set_up: Vec<_> = crate::models::download::local_models()
                .into_iter()
                .filter(|m| self.models.contains_key(&model_key(&m.path)))
                .collect();
            self.set_up_selected_model_from(&set_up);
        }
    }

    /// [`Config::set_up_selected_model`] with the set-up models to choose from.
    fn set_up_selected_model_from(&mut self, set_up: &[crate::models::download::LocalModel]) {
        let Some(path) = self.model_path.clone() else {
            return;
        };
        let key = model_key(&path);
        if self.models.contains_key(&key) {
            return;
        }
        let fresh = self.new_model_settings();
        let ms = match crate::models::download::same_base_model(&path, set_up)
            .map(|m| model_key(&m.path))
            .and_then(|k| self.models.get(&k).map(|ms| (k, ms)))
        {
            Some((k, other)) => fresh.with_server_settings_of(&k, other),
            None => fresh,
        };
        self.models.insert(key, ms);
    }

    /// Mutable settings of the selected model, created with recommended values.
    /// Settings of the selected OpenRouter model, created when it has none yet.
    pub fn api_model_settings_mut(&mut self) -> Option<&mut ApiModelSettings> {
        let id = self.openrouter.model.clone()?;
        Some(self.openrouter.models.entry(id).or_default())
    }

    /// Sampling of the model in use (local or OpenRouter, by [`ModelSource`]).
    pub fn sampling(&self) -> Sampling {
        match self.model_source {
            ModelSource::Local => self.model_settings().sampling,
            ModelSource::OpenRouter => self.openrouter.model_settings().sampling,
            ModelSource::Strata => self.strata.model_settings().sampling,
        }
    }

    pub fn sampling_mut(&mut self) -> Option<&mut Sampling> {
        match self.model_source {
            ModelSource::Local => self.model_settings_mut().map(|m| &mut m.sampling),
            ModelSource::OpenRouter => self.api_model_settings_mut().map(|m| &mut m.sampling),
            ModelSource::Strata => self.strata.model_settings_mut().map(|m| &mut m.sampling),
        }
    }

    /// Reasoning effort chosen for the model in use (`None`: its default).
    pub fn effort(&self) -> Option<String> {
        match self.model_source {
            ModelSource::Local => self.model_settings().effort,
            ModelSource::OpenRouter => self.openrouter.model_settings().effort,
            ModelSource::Strata => self.strata.model_settings().effort,
        }
    }

    pub fn set_effort(&mut self, effort: Option<String>) {
        let slot = match self.model_source {
            ModelSource::Local => self.model_settings_mut().map(|m| &mut m.effort),
            ModelSource::OpenRouter => self.api_model_settings_mut().map(|m| &mut m.effort),
            ModelSource::Strata => self.strata.model_settings_mut().map(|m| &mut m.effort),
        };
        if let Some(e) = slot {
            *e = effort;
        }
    }

    /// The name of the model in use, for the UI (`None`: none chosen).
    pub fn model_name(&self) -> Option<String> {
        match self.model_source {
            ModelSource::Local => self.model_path.as_deref().map(model_key),
            ModelSource::OpenRouter => self.openrouter.model.clone(),
            ModelSource::Strata => self.strata.model.clone(),
        }
    }

    pub fn model_settings_mut(&mut self) -> Option<&mut ModelSettings> {
        let key = model_key(self.model_path.as_deref()?);
        let fresh = self.new_model_settings();
        Some(self.models.entry(key).or_insert(fresh))
    }

    /// Store (or with `None`, drop) the auto-tuning result of the model `key`. A
    /// tuning means an automatic context size: what it measured is the context
    /// llama.cpp picks with it.
    pub fn set_tuning(&mut self, key: &str, mut tuning: Option<Tuning>) {
        let selected = self.model_path.as_deref().map(model_key).is_some_and(|k| k == key);
        if let Some(t) = tuning.as_mut().filter(|_| selected) {
            t.settings = self.tuning_fingerprint();
        }
        let ms = if selected {
            self.model_settings_mut().expect("a selected model")
        } else {
            self.models.entry(key.to_string()).or_default()
        };
        if let Some(t) = &tuning {
            ms.ctx_size = Some(0);
            let n = t.n_ctx;
            ms.tuning = tuning;
            self.last_auto_ctx.insert(key.to_string(), n);
        } else {
            ms.tuning = None;
        }
    }

    /// The selected model's settings that change what a tuning measured: VRAM per
    /// token, weights, buffers. A tuning made with others is out of date.
    pub fn tuning_fingerprint(&self) -> String {
        let ms = self.model_settings();
        format!(
            "kv={} mtp={} vision={} mmproj_on_cpu={} ngl={} extra={}",
            ms.kv_cache.as_deref().unwrap_or("f16"),
            ms.mtp,
            ms.vision,
            ms.mmproj_on_cpu,
            self.effective_gpu_layers(),
            self.effective_extra_args().split_whitespace().collect::<Vec<_>>().join(" ")
        )
    }

    /// The selected model's tuning was made with other server settings.
    pub fn tuning_outdated(&self) -> bool {
        self.model_settings().tuning.is_some_and(|t| t.settings != self.tuning_fingerprint())
    }

    pub fn effective_ctx(&self) -> u32 {
        self.model_settings().ctx_size.unwrap_or(self.ctx_size)
    }

    /// What is known about the context window before the server reports it.
    pub fn ctx_guess(&self) -> CtxGuess {
        match self.effective_ctx() {
            0 => self
                .model_path
                .as_deref()
                .and_then(|p| self.last_auto_ctx.get(&model_key(p)).copied())
                .map_or(CtxGuess::Auto, CtxGuess::LastAuto),
            n => CtxGuess::Fixed(n as u64),
        }
    }

    /// Context size to assume before the server reports the real one.
    pub fn ctx_estimate(&self) -> u64 {
        match self.ctx_guess() {
            CtxGuess::Fixed(n) | CtxGuess::LastAuto(n) => n,
            CtxGuess::Auto => AUTO_CTX_MIN as u64,
        }
    }

    /// Remember the context size the server reported, if llama.cpp chose it
    /// (automatic size). Returns whether that changed the config.
    pub fn record_ctx(&mut self, n_ctx: u64) -> bool {
        if self.effective_ctx() != 0 {
            return false;
        }
        let Some(key) = self.model_path.as_deref().map(model_key) else {
            return false;
        };
        self.last_auto_ctx.insert(key, n_ctx) != Some(n_ctx)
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

    /// The always-allow rules saved for `project`.
    pub fn allowed_in(&self, project: &Path) -> HashSet<String> {
        self.allowed
            .get(project.to_string_lossy().as_ref())
            .map(|rules| rules.iter().cloned().collect())
            .unwrap_or_default()
    }

    /// Save always-allow rules for `project`. False if it had them all already.
    pub fn allow(&mut self, project: &Path, rules: impl IntoIterator<Item = String>) -> bool {
        let mut rules = rules.into_iter().peekable();
        if rules.peek().is_none() {
            return false;
        }
        let saved = self
            .allowed
            .entry(project.to_string_lossy().to_string())
            .or_default();
        let mut added = false;
        for r in rules {
            added |= saved.insert(r);
        }
        added
    }

    /// Remove an always-allow rule of `project` (a key of `allowed`).
    pub fn disallow(&mut self, project: &str, rule: &str) {
        if let Some(rules) = self.allowed.get_mut(project) {
            rules.remove(rule);
            if rules.is_empty() {
                self.allowed.remove(project);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn openrouter_menu_list() {
        let mut o = OpenRouterSettings::default();
        o.choose("a/one");
        o.remember("b/two");
        o.remember("a/one");
        assert_eq!(o.recent, ["b/two", "a/one"], "listed once, the new one first");
        assert_eq!(o.model.as_deref(), Some("a/one"), "remembering doesn't switch models");
        o.forget("b/two");
        assert_eq!(o.recent, ["a/one"]);
        for i in 0..20 {
            o.remember(&format!("m/{i}"));
        }
        assert_eq!(o.recent.len(), RECENT_API_MODELS);
    }

    #[test]
    fn always_allow_rules_are_kept_per_project() {
        let tmp = tempfile::tempdir().unwrap();
        let file = tmp.path().join("config.toml");
        let (a, b) = (Path::new("/work/a"), Path::new("/work/b"));
        let mut cfg = Config::default();
        assert!(cfg.allow(a, ["Bash(cargo)".to_string(), "WebFetch(docs.rs)".to_string()]));
        assert!(!cfg.allow(a, ["Bash(cargo)".to_string()]), "already there");
        assert!(!cfg.allow(b, Vec::<String>::new()));
        assert!(cfg.allowed_in(b).is_empty());
        cfg.save_to(&file).unwrap();
        let (loaded, err) = Config::load_from(&file);
        assert!(err.is_none(), "{err:?}");
        assert_eq!(
            loaded.allowed_in(a),
            HashSet::from(["Bash(cargo)".to_string(), "WebFetch(docs.rs)".to_string()])
        );
        let mut cfg = loaded;
        cfg.disallow("/work/a", "Bash(cargo)");
        cfg.disallow("/work/a", "WebFetch(docs.rs)");
        assert!(cfg.allowed.is_empty(), "a project without rules is dropped");
    }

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
    fn newer_qwen3_releases_get_the_coding_preset() {
        for name in ["Qwen3.5-9B-Q8_0", "Qwen3.6-35B-A3B-Q8_0", "qwen3_5-4b"] {
            let s = recommended_sampling(name).unwrap();
            assert_eq!((s.temperature, s.top_p, s.top_k), (Some(0.6), Some(0.95), Some(20)), "{name}");
            assert_eq!(recommended_sampling_no_thinking(name), None, "{name}");
        }
        // Qwen3.8 recommends one set for thinking and one with thinking off.
        let name = "Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp";
        let s = recommended_sampling(name).unwrap();
        assert_eq!(
            (s.temperature, s.top_p, s.top_k, s.min_p, s.presence_penalty, s.repeat_penalty),
            (Some(1.0), Some(0.95), Some(20), Some(0.0), Some(0.0), Some(1.0))
        );
        let s = recommended_sampling_no_thinking(name).unwrap();
        assert_eq!(
            (s.temperature, s.top_p, s.top_k, s.min_p, s.presence_penalty, s.repeat_penalty),
            (Some(0.7), Some(0.8), Some(20), Some(0.0), Some(1.5), Some(1.0))
        );
        // Older Qwen3 models keep their own presets.
        assert_eq!(recommended_sampling("Qwen3-8B-Q4_K_M").unwrap().temperature, Some(0.7));
        assert_eq!(recommended_sampling("Qwen3-Coder-30B").unwrap().repeat_penalty, Some(1.05));
    }

    #[test]
    fn model_settings_from_older_configs_get_mtp_on() {
        let c: Config = toml::from_str("ctx_size = 0\n[models.m]\nvision = true\n").unwrap();
        let m = &c.models["m"];
        assert!(m.mtp);
        assert_eq!(m.kv_cache, None);
        assert_eq!(c.ctx_estimate(), AUTO_CTX_MIN as u64);
    }

    #[test]
    fn automatic_context_remembers_the_size_llama_cpp_picked() {
        let mut c: Config = toml::from_str("model_path = \"/m/Qwen-Q4.gguf\"\nctx_size = 0\n").unwrap();
        assert_eq!(c.ctx_guess(), CtxGuess::Auto);
        assert!(c.record_ctx(52_736));
        assert!(!c.record_ctx(52_736), "same size: nothing to save");
        assert_eq!(c.ctx_guess(), CtxGuess::LastAuto(52_736));
        assert_eq!(c.ctx_estimate(), 52_736);
        // Kept across saves, per model.
        let c2: Config = toml::from_str(&toml::to_string(&c).unwrap()).unwrap();
        assert_eq!(c2.ctx_guess(), CtxGuess::LastAuto(52_736));
        let mut other = c2.clone();
        other.model_path = Some("/m/Other.gguf".into());
        assert_eq!(other.ctx_guess(), CtxGuess::Auto);
        // A fixed size is what it is; reported sizes aren't recorded then.
        let mut fixed = c2;
        fixed.models.entry("Qwen-Q4".into()).or_default().ctx_size = Some(16_384);
        assert_eq!(fixed.ctx_guess(), CtxGuess::Fixed(16_384));
        assert!(!fixed.record_ctx(16_384));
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

    #[test]
    fn new_model_starts_from_the_server_settings_of_its_base_model() {
        use crate::models::download::LocalModel;
        let dir = tempfile::tempdir().unwrap();
        // A GGUF header padded to `size` bytes (sparse).
        let model = |name: &str, arch: &str, layers: u32, size: u64| {
            let path = dir.path().join(name);
            std::fs::write(&path, crate::models::gguf::test_header(arch, layers, 5120)).unwrap();
            std::fs::File::options().write(true).open(&path).unwrap().set_len(size).unwrap();
            LocalModel { name: model_key(&path), path, size, source: String::new() }
        };
        let tuned = model("Qwen3.8-27B-IQ3_S.gguf", "qwen35", 64, 12_000_000);
        let other_arch = model("Other-27B-IQ3_S.gguf", "llama", 64, 12_000_000);
        let abliterated = model("Qwen3.8-27B-Abliterated-IQ3_S.gguf", "qwen35", 64, 12_100_000);
        let bigger_quant = model("Qwen3.8-27B-Q8_0.gguf", "qwen35", 64, 28_000_000);
        let smaller_model = model("Qwen3.8-9B-IQ3_S.gguf", "qwen35", 32, 12_000_000);

        let mut c = Config { ctx_size: 65536, ..Default::default() };
        let tuned_settings = ModelSettings {
            ctx_size: Some(0),
            extra_args: Some("-fitt 700 -ub 256".into()),
            mmproj_on_cpu: true,
            kv_cache: Some("q8_0".into()),
            effort: Some("low".into()),
            sampling: Sampling { temperature: Some(0.1), ..Default::default() },
            ..Default::default()
        };
        c.models.insert(model_key(&tuned.path), tuned_settings.clone());
        c.models.insert(model_key(&other_arch.path), ModelSettings { ctx_size: Some(4096), ..Default::default() });
        let set_up = [tuned.clone(), other_arch.clone()];

        c.model_path = Some(abliterated.path.clone());
        c.set_up_selected_model_from(&set_up);
        let ms = c.model_settings();
        assert_eq!(c.effective_ctx(), 0);
        assert_eq!(ms.extra_args.as_deref(), Some("-fitt 700 -ub 256"));
        assert!(ms.mmproj_on_cpu);
        assert_eq!(ms.kv_cache.as_deref(), Some("q8_0"));
        assert_eq!(ms.settings_from.as_deref(), Some("Qwen3.8-27B-IQ3_S"));
        // Sampling and effort stay this model's own (the family's recommendation).
        assert_eq!(ms.sampling, recommended_sampling("qwen3.8").unwrap());
        assert_eq!(ms.effort, None);
        // Kept across saves; models set up already are left alone.
        let c2: Config = toml::from_str(&toml::to_string(&c).unwrap()).unwrap();
        assert_eq!(c2.model_settings(), ms);
        c.set_up_selected_model_from(&[]);
        assert_eq!(c.model_settings(), ms);
        assert_eq!(c.models[&model_key(&tuned.path)], tuned_settings);

        // A different quantization (size) or base model (shape) starts from the defaults.
        for m in [&bigger_quant, &smaller_model] {
            c.model_path = Some(m.path.clone());
            c.set_up_selected_model_from(&set_up);
            assert_eq!(c.model_settings().settings_from, None, "{}", m.name);
            assert_eq!(c.effective_ctx(), 65536, "{}", m.name);
        }
        // The settings file of a model without the note doesn't mention it.
        assert!(!toml::to_string(&c.models[&model_key(&tuned.path)]).unwrap().contains("settings_from"));
    }

    #[test]
    fn tuning_is_kept_per_model_and_reaches_the_server() {
        let mut c = Config {
            model_path: Some(PathBuf::from("/m/Qwen3.8-27B-IQ3_S.gguf")),
            ..Default::default()
        };
        c.model_settings_mut().unwrap().ctx_size = Some(32_768);
        let t = Tuning {
            cpu_tensors: Some(r"blk\.(3|7)\.ffn_(up|gate|gate_up|down)\.=CPU".into()),
            cpu_layers: vec![3, 7],
            cpu_mib: 270,
            fit_target_mib: Some(704),
            n_ctx: 61_184,
            gen_tps: 80.1,
            full_n_ctx: 54_528,
            full_gen_tps: 108.4,
            ..Default::default()
        };
        c.set_tuning("Qwen3.8-27B-IQ3_S", Some(t.clone()));
        // A tuning means an automatic context; the app shows what it measured until
        // the server says otherwise.
        assert_eq!(c.effective_ctx(), 0);
        assert_eq!(c.ctx_guess(), CtxGuess::LastAuto(61_184));
        let back: Config = toml::from_str(&toml::to_string_pretty(&c).unwrap()).unwrap();
        // Stored with the server settings it was made with.
        assert_eq!(back.model_settings().tuning, Some(Tuning { settings: back.tuning_fingerprint(), ..t.clone() }));
        assert!(back.tuning_fingerprint().starts_with("kv=f16 mtp=true"), "{}", back.tuning_fingerprint());
        let spec = crate::llama::server::ServerSpec::from_config(PathBuf::from("/bin/llama-server"), &back).unwrap();
        assert_eq!(spec.cpu_tensors, t.cpu_tensors);
        assert_eq!(spec.fit_target_mib, Some(704));
        // Measurements belong to the file: a copy of the same base model gets the
        // server settings but no tuning.
        let copy = ModelSettings::default().with_server_settings_of("Qwen3.8-27B-IQ3_S", &back.model_settings());
        assert_eq!((copy.ctx_size, copy.tuning), (Some(0), None));
        // Changing a server setting it was measured with makes it out of date.
        assert!(!back.tuning_outdated());
        let mut changed = back.clone();
        changed.model_settings_mut().unwrap().kv_cache = Some("q4_0".into());
        assert!(changed.tuning_outdated());
        let mut changed = back.clone();
        changed.model_settings_mut().unwrap().extra_args = Some("-ub 128".into());
        assert!(changed.tuning_outdated());
        changed.model_settings_mut().unwrap().sampling.temperature = Some(0.3);
        changed.model_settings_mut().unwrap().extra_args = None;
        assert!(!changed.tuning_outdated(), "sampling doesn't matter");
        // Undo.
        c.set_tuning("Qwen3.8-27B-IQ3_S", None);
        assert_eq!(c.model_settings().tuning, None);
        let spec = crate::llama::server::ServerSpec::from_config(PathBuf::from("/bin/llama-server"), &c).unwrap();
        assert_eq!((spec.cpu_tensors, spec.fit_target_mib), (None, None));
        // Another model's tuning can be stored while it isn't selected.
        c.set_tuning("Other", Some(t));
        assert!(c.models["Other"].tuning.is_some());
        assert!(!toml::to_string(&c.model_settings()).unwrap().contains("tuning"));
    }
}
