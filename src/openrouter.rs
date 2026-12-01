//! OpenRouter as the model source (Settings → Model → Model source): the API key,
//! OpenRouter's model list (context window, images, reasoning options, prices), and
//! the [`Target`] a run sends its requests to. The requests themselves are
//! `llama::client`'s, with [`Api::OpenRouter`].

use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::{Duration, SystemTime};

use anyhow::{Context, Result, anyhow, bail};
use serde_json::Value;

use crate::config::{ApiModelSettings, Config};
use crate::llama::client::{Api, Endpoint, Target};

pub const DEFAULT_URL: &str = "https://openrouter.ai/api/v1";

/// The API's address: `LLAMA_CODE_OPENROUTER_URL` (tests point it at a stand-in),
/// else OpenRouter's.
pub fn base_url() -> String {
    std::env::var("LLAMA_CODE_OPENROUTER_URL")
        .ok()
        .map(|u| u.trim_end_matches('/').to_string())
        .filter(|u| !u.is_empty())
        .unwrap_or_else(|| DEFAULT_URL.into())
}

// ---------------------------------------------------------------- API key

/// Environment variable that, when set, is used instead of the saved key.
pub const KEY_ENV: &str = "OPENROUTER_API_KEY";

/// The saved key's file, next to `config.toml` (so `LLAMA_CODE_CONFIG_DIR` moves
/// it too) and readable only by the user. Not in the config itself: that file is
/// shown, copied and pasted around more freely.
pub fn key_path() -> PathBuf {
    crate::config::config_path().with_file_name("openrouter-key")
}

/// The key comes from [`KEY_ENV`] rather than the saved file.
pub fn key_from_env() -> bool {
    env_key().is_some()
}

fn env_key() -> Option<String> {
    std::env::var(KEY_ENV)
        .ok()
        .map(|k| k.trim().to_string())
        .filter(|k| !k.is_empty())
}

/// The API key: [`KEY_ENV`] if set, else the saved one.
pub fn api_key() -> Option<String> {
    env_key().or_else(|| {
        std::fs::read_to_string(key_path())
            .ok()
            .map(|k| k.trim().to_string())
            .filter(|k| !k.is_empty())
    })
}

/// Save `key` (only the user can read the file, also while it is written).
pub fn save_key(key: &str) -> Result<()> {
    use std::io::Write as _;
    use std::os::unix::fs::OpenOptionsExt as _;
    let key = key.trim();
    if key.is_empty() || key.chars().any(char::is_whitespace) {
        bail!("that doesn't look like an API key");
    }
    let path = key_path();
    let dir = path.parent().context("config directory")?;
    std::fs::create_dir_all(dir)?;
    let tmp = dir.join(format!(".openrouter-key.{}", std::process::id()));
    let mut f = std::fs::OpenOptions::new()
        .write(true)
        .create(true)
        .truncate(true)
        .mode(0o600)
        .open(&tmp)?;
    f.write_all(key.as_bytes())?;
    f.sync_all()?;
    std::fs::rename(&tmp, &path)?;
    Ok(())
}

/// Forget the saved key.
pub fn remove_key() -> Result<()> {
    match std::fs::remove_file(key_path()) {
        Err(e) if e.kind() != std::io::ErrorKind::NotFound => Err(e.into()),
        _ => Ok(()),
    }
}

/// What OpenRouter says about the key in use (`GET /key`).
#[derive(Debug, Clone, PartialEq, Default)]
pub struct KeyInfo {
    /// Credit left under the key's own spending limit (`None`: the key has no limit).
    pub limit_remaining: Option<f64>,
    /// Credits spent with the key so far.
    pub usage: f64,
    /// The account never bought credits: free models only, with lower rate limits.
    pub is_free_tier: bool,
}

impl KeyInfo {
    fn parse(v: &Value) -> Self {
        let d = v.get("data").unwrap_or(v);
        Self {
            limit_remaining: d.get("limit_remaining").and_then(Value::as_f64),
            usage: d.get("usage").and_then(Value::as_f64).unwrap_or(0.0),
            is_free_tier: d.get("is_free_tier").and_then(Value::as_bool).unwrap_or(false),
        }
    }

    /// One line for Settings, e.g. "Works · free tier" or "Works · $4.20 left on this key".
    pub fn describe(&self) -> String {
        let mut s = "Works".to_string();
        if self.is_free_tier {
            s.push_str(" · free tier: free models only");
        }
        if let Some(left) = self.limit_remaining {
            s.push_str(&format!(" · ${left:.2} left on this key"));
        }
        s
    }
}

/// Ask OpenRouter whether the key in use works.
pub async fn check_key() -> Result<KeyInfo> {
    let key = api_key().ok_or_else(|| anyhow!("no key"))?;
    let resp = reqwest::Client::new()
        .get(format!("{}/key", base_url()))
        .bearer_auth(key)
        .timeout(Duration::from_secs(20))
        .send()
        .await
        .context("reaching OpenRouter")?;
    let status = resp.status();
    let v: Value = resp.json().await.unwrap_or_default();
    if !status.is_success() {
        let msg = v.pointer("/error/message").and_then(Value::as_str).unwrap_or("");
        bail!("OpenRouter refused the key ({status}{}{msg})", if msg.is_empty() { "" } else { ": " });
    }
    Ok(KeyInfo::parse(&v))
}

// ---------------------------------------------------------------- models

/// Effort levels from least to most thinking (OpenRouter's names).
pub const EFFORT_ORDER: [&str; 7] = ["none", "minimal", "low", "medium", "high", "xhigh", "max"];

/// What OpenRouter's model list says about one model.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct ModelInfo {
    /// e.g. `qwen/qwen3-coder`.
    pub id: String,
    /// e.g. "Qwen: Qwen3 Coder".
    pub name: String,
    /// When OpenRouter added it (Unix time).
    pub created: u64,
    pub context_length: u64,
    /// Most tokens one reply may have, if the model has a limit of its own.
    pub max_output: Option<u64>,
    /// Takes images.
    pub vision: bool,
    /// Takes tools (the agent needs them).
    pub tools: bool,
    /// Takes the `reasoning` parameter.
    pub reasoning: bool,
    /// Effort levels the model lists (`reasoning.supported_efforts`); empty when
    /// it lists none.
    pub efforts: Vec<String>,
    pub default_effort: Option<String>,
    /// Always thinks: an effort of "none" would be refused.
    pub mandatory_reasoning: bool,
    /// US dollars per token (`None`: not given, or set per request by a router).
    pub prompt_price: Option<f64>,
    pub completion_price: Option<f64>,
    pub cache_read_price: Option<f64>,
    /// OpenRouter's description (Markdown).
    pub description: String,
}

impl ModelInfo {
    /// One entry of `GET /models`' `data`.
    pub fn parse(v: &Value) -> Option<Self> {
        let id = v.get("id")?.as_str()?.to_string();
        let strings = |p: &str| -> Vec<String> {
            v.pointer(p)
                .and_then(Value::as_array)
                .map(|a| a.iter().filter_map(|x| x.as_str().map(String::from)).collect())
                .unwrap_or_default()
        };
        let params = strings("/supported_parameters");
        let price = |k: &str| {
            v.pointer(&format!("/pricing/{k}"))
                .and_then(|p| match p {
                    Value::String(s) => s.parse::<f64>().ok(),
                    p => p.as_f64(),
                })
                .filter(|p| *p >= 0.0)
        };
        let context_length = v
            .get("context_length")
            .and_then(Value::as_u64)
            .or_else(|| v.pointer("/top_provider/context_length").and_then(Value::as_u64))
            .unwrap_or(0);
        Some(Self {
            name: v.get("name").and_then(Value::as_str).unwrap_or(&id).to_string(),
            created: v.get("created").and_then(Value::as_u64).unwrap_or(0),
            context_length,
            max_output: v.pointer("/top_provider/max_completion_tokens").and_then(Value::as_u64),
            vision: strings("/architecture/input_modalities").iter().any(|m| m == "image"),
            tools: params.iter().any(|p| p == "tools"),
            reasoning: params.iter().any(|p| p == "reasoning" || p == "include_reasoning"),
            efforts: strings("/reasoning/supported_efforts"),
            default_effort: v
                .pointer("/reasoning/default_effort")
                .and_then(Value::as_str)
                .map(String::from),
            mandatory_reasoning: v
                .pointer("/reasoning/mandatory")
                .and_then(Value::as_bool)
                .unwrap_or(false),
            prompt_price: price("prompt"),
            completion_price: price("completion"),
            cache_read_price: price("input_cache_read"),
            description: v.get("description").and_then(Value::as_str).unwrap_or("").trim().to_string(),
            id,
        })
    }

    /// The name without its provider ("Qwen: Qwen3 Coder" -> "Qwen3 Coder").
    pub fn short_name(&self) -> &str {
        self.name.split_once(": ").map_or(&self.name, |(_, n)| n)
    }

    /// Who makes it: the name's prefix ("Qwen: Qwen3 Coder" -> "Qwen"), else the
    /// id's ("qwen/qwen3-coder" -> "qwen").
    pub fn maker(&self) -> &str {
        match self.name.split_once(": ") {
            Some((m, _)) => m,
            None => self.id.split_once('/').map_or("", |(m, _)| m.trim_start_matches('~')),
        }
    }

    /// Free to use (`:free` models): no price per token.
    pub fn free(&self) -> bool {
        self.prompt_price == Some(0.0) && self.completion_price == Some(0.0)
    }

    /// One line for Settings: name, context, price, images.
    pub fn describe(&self) -> String {
        let mut parts = vec![self.name.clone()];
        if self.context_length > 0 {
            parts.push(format!("{} tokens of context", crate::agent::thousands(self.context_length)));
        }
        if let Some(p) = self.price_line() {
            parts.push(p);
        }
        if self.vision {
            parts.push("reads images".into());
        }
        if !self.tools {
            parts.push("can't use tools (the agent needs them)".into());
        }
        parts.join(" · ")
    }

    /// "free", or "$1.00 in, $2.00 out per million tokens" (`None`: no price given).
    pub fn price_line(&self) -> Option<String> {
        let per_m = |p: f64| {
            let m = p * 1e6;
            if m < 0.1 { format!("${m:.3}") } else { format!("${m:.2}") }
        };
        match (self.prompt_price, self.completion_price) {
            _ if self.free() => Some("free".into()),
            (Some(p), Some(c)) => Some(format!("{} in, {} out per million tokens", per_m(p), per_m(c))),
            _ => None,
        }
    }

    /// Effort levels to offer: the model's own list, else the common three for a
    /// model that thinks.
    pub fn effort_levels(&self) -> Vec<String> {
        if !self.efforts.is_empty() {
            let mut l = self.efforts.clone();
            l.sort_by_key(|e| EFFORT_ORDER.iter().position(|o| o == e).unwrap_or(EFFORT_ORDER.len()));
            l
        } else if self.reasoning {
            ["low", "medium", "high"].map(String::from).to_vec()
        } else {
            Vec::new()
        }
    }

    /// The effort that thinks least, for requests that need no thinking (titles):
    /// "none" where the model can switch it off, else its lowest level. `None`:
    /// the model doesn't take an effort.
    pub fn least_effort(&self) -> Option<String> {
        if !self.reasoning {
            return None;
        }
        let none_ok = if self.efforts.is_empty() {
            !self.mandatory_reasoning
        } else {
            self.efforts.iter().any(|e| e == "none")
        };
        let least = if none_ok {
            "none"
        } else {
            EFFORT_ORDER[1..]
                .iter()
                .find(|e| self.efforts.iter().any(|x| x == *e))
                .copied()
                .unwrap_or("low")
        };
        Some(least.to_string())
    }
}

/// The model list after one fetch.
struct Fetched {
    at: SystemTime,
    models: Arc<Vec<ModelInfo>>,
}

/// The list in memory (also read back from [`cache_path`]).
static CACHE: Mutex<Option<Fetched>> = Mutex::new(None);

/// A list this old is fetched again before use.
const FRESH_FOR: Duration = Duration::from_secs(24 * 3600);

/// OpenRouter's reply to `GET /models`, as last fetched. `None` when the address
/// is overridden (a test's stand-in): its list stays in memory, away from the
/// real one in the user's data folder.
fn cache_path() -> Option<PathBuf> {
    (base_url() == DEFAULT_URL)
        .then(|| crate::config::data_dir().join("openrouter").join("models.json"))
}

fn parse_list(v: &Value) -> Result<Vec<ModelInfo>> {
    let data = v
        .get("data")
        .and_then(Value::as_array)
        .ok_or_else(|| anyhow!("no model list in OpenRouter's reply"))?;
    Ok(data.iter().filter_map(ModelInfo::parse).collect())
}

/// The list in memory, else the one saved on disk (put in memory), with when it was fetched.
fn cached() -> Option<(SystemTime, Arc<Vec<ModelInfo>>)> {
    let mut cache = CACHE.lock().unwrap();
    if cache.is_none() {
        let path = cache_path()?;
        let at = std::fs::metadata(&path).and_then(|m| m.modified()).ok()?;
        let v: Value = serde_json::from_slice(&std::fs::read(&path).ok()?).ok()?;
        let models = Arc::new(parse_list(&v).ok()?);
        *cache = Some(Fetched { at, models });
    }
    cache.as_ref().map(|f| (f.at, f.models.clone()))
}

async fn fetch() -> Result<Arc<Vec<ModelInfo>>> {
    let mut req = reqwest::Client::new()
        .get(format!("{}/models", base_url()))
        .timeout(Duration::from_secs(30));
    // The list doesn't need the key; with it, it leaves out what the key can't use.
    if let Some(k) = api_key() {
        req = req.bearer_auth(k);
    }
    let resp = req.send().await.context("fetching OpenRouter's model list")?;
    let status = resp.status();
    let bytes = resp.bytes().await?;
    if !status.is_success() {
        bail!("OpenRouter's model list: {status}: {}", String::from_utf8_lossy(&bytes));
    }
    let v: Value = serde_json::from_slice(&bytes).context("OpenRouter's model list")?;
    let models = Arc::new(parse_list(&v)?);
    if let Some(path) = cache_path()
        && let Err(e) = crate::config::write_atomic(&path, &bytes)
    {
        eprintln!("openrouter: saving the model list to {} failed: {e}", path.display());
    }
    *CACHE.lock().unwrap() = Some(Fetched {
        at: SystemTime::now(),
        models: models.clone(),
    });
    Ok(models)
}

/// OpenRouter's models: the saved list while it is under a day old (or `refresh`
/// is false and fetching fails), else a fresh one.
pub async fn models(refresh: bool) -> Result<Arc<Vec<ModelInfo>>> {
    let saved = cached();
    let fresh = saved
        .as_ref()
        .is_some_and(|(at, _)| at.elapsed().is_ok_and(|age| age < FRESH_FOR));
    if fresh && !refresh {
        return Ok(saved.unwrap().1);
    }
    match fetch().await {
        Ok(m) => Ok(m),
        Err(e) => match saved {
            Some((_, m)) if !refresh => Ok(m),
            _ => Err(e),
        },
    }
}

/// `id` in `list`. A variant (`:free`, `:nitro`, …) not listed on its own is
/// described by its base model.
fn find(list: &[ModelInfo], id: &str) -> Option<ModelInfo> {
    let base = id.split_once(':').map_or(id, |(b, _)| b);
    list.iter()
        .find(|m| m.id == id)
        .or_else(|| list.iter().find(|m| m.id == base))
        .cloned()
}

/// When the list in use was fetched.
pub fn fetched_at() -> Option<SystemTime> {
    Some(cached()?.0)
}

/// What the saved list says about `id`, without fetching.
pub fn cached_model(id: &str) -> Option<ModelInfo> {
    find(&cached()?.1, id)
}

/// What OpenRouter says about `id` (fetching the list if it is old or doesn't
/// have the model).
pub async fn model(id: &str) -> Result<ModelInfo> {
    if let Some(m) = find(&models(false).await?, id) {
        return Ok(m);
    }
    find(&models(true).await?, id).ok_or_else(|| anyhow!("OpenRouter has no model “{id}”"))
}

// ---------------------------------------------------------------- runs

/// Where a run on `cfg`'s OpenRouter model sends its requests.
pub async fn connect(cfg: &Config) -> Result<Target> {
    let id = cfg
        .openrouter
        .model
        .as_deref()
        .ok_or_else(|| anyhow!("No OpenRouter model selected. Pick one in Settings → Model."))?;
    connect_to(id, &cfg.openrouter.model_settings()).await
}

/// Where a run on the model `id` sends its requests.
pub async fn connect_to(id: &str, settings: &ApiModelSettings) -> Result<Target> {
    let key = api_key().ok_or_else(|| {
        anyhow!("No OpenRouter API key. Add one in Settings → Model, or set {KEY_ENV}.")
    })?;
    let info = model(id).await?;
    if !info.tools {
        bail!("{id} can't use tools on OpenRouter, and the agent needs them. Pick another model.");
    }
    let n_ctx = match settings.max_context {
        Some(m) if info.context_length > 0 => m.min(info.context_length),
        Some(m) => m,
        None => info.context_length,
    };
    Ok(Target {
        endpoint: Endpoint {
            api: Api::OpenRouter,
            base_url: base_url(),
            model: id.to_string(),
            key: Some(key),
            least_effort: info.least_effort(),
        },
        n_ctx: (n_ctx > 0).then_some(n_ctx),
        vision: info.vision,
        name: id.to_string(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn sample() -> Value {
        json!({"data": [
            {
                "id": "anthropic/claude-sonnet-4.5",
                "name": "Anthropic: Claude Sonnet 4.5",
                "context_length": 1000000,
                "architecture": {"input_modalities": ["text", "image"], "output_modalities": ["text"]},
                "top_provider": {"context_length": 1000000, "max_completion_tokens": 64000},
                "pricing": {"prompt": "0.000003", "completion": "0.000015", "input_cache_read": "0.0000003"},
                "supported_parameters": ["tools", "tool_choice", "reasoning", "include_reasoning", "max_tokens"]
            },
            {
                "id": "openai/gpt-5",
                "name": "OpenAI: GPT-5",
                "context_length": 400000,
                "architecture": {"input_modalities": ["text", "image", "file"]},
                "pricing": {"prompt": "0.00000125", "completion": "0.00001"},
                "supported_parameters": ["tools", "reasoning"],
                "reasoning": {"supported_efforts": ["high", "minimal", "low", "medium"], "default_effort": "medium", "mandatory": true}
            },
            {
                "id": "qwen/qwen3-coder",
                "name": "Qwen: Qwen3 Coder",
                "context_length": 262144,
                "architecture": {"input_modalities": ["text"]},
                "pricing": {"prompt": "0.0000002", "completion": "0.0000008"},
                "supported_parameters": ["tools", "temperature", "top_k"]
            },
            {
                "id": "openrouter/auto",
                "context_length": 2000000,
                "pricing": {"prompt": "-1", "completion": "-1"},
                "supported_parameters": []
            },
            {"name": "no id"}
        ]})
    }

    #[test]
    fn parses_the_model_list() {
        let list = parse_list(&sample()).unwrap();
        assert_eq!(list.len(), 4, "entries without an id are skipped");
        let claude = &list[0];
        assert_eq!(claude.context_length, 1_000_000);
        assert_eq!(claude.max_output, Some(64_000));
        assert!(claude.vision && claude.tools && claude.reasoning);
        assert_eq!(claude.prompt_price, Some(0.000003));
        assert_eq!(claude.cache_read_price, Some(0.0000003));
        assert_eq!(claude.effort_levels(), ["low", "medium", "high"]);
        assert_eq!(claude.least_effort().as_deref(), Some("none"));

        let gpt = &list[1];
        assert_eq!(gpt.effort_levels(), ["minimal", "low", "medium", "high"], "least to most");
        assert_eq!(gpt.default_effort.as_deref(), Some("medium"));
        assert_eq!(gpt.least_effort().as_deref(), Some("minimal"), "it can't stop thinking");

        let qwen = &list[2];
        assert!(!qwen.vision && qwen.tools && !qwen.reasoning);
        assert!(qwen.effort_levels().is_empty());
        assert_eq!(qwen.least_effort(), None, "no effort for a model that doesn't think");

        let auto = &list[3];
        assert_eq!(auto.prompt_price, None, "a router's price is per request");
        assert_eq!(auto.name, "openrouter/auto");
    }

    #[test]
    fn variants_are_described_by_their_base_model() {
        let list = parse_list(&sample()).unwrap();
        assert_eq!(find(&list, "qwen/qwen3-coder:nitro").unwrap().id, "qwen/qwen3-coder");
        assert!(find(&list, "qwen/qwen3-coder-plus").is_none());
    }
}
