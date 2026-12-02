//! Strata's model catalog, install plans and installed models, as its own tool server
//! (`super::mcp`) reports them: every family and size Strata's setup offers (also
//! ones its signed feed adds later), with whether each fits this computer.

use std::time::Duration;

use anyhow::{Result, anyhow, bail};
use serde_json::{Value, json};

/// One size (build) of a family, e.g. Qwen3.8-Flash-Next Q2_0.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Build {
    pub family: String,
    /// Strata's name for the size: `Q2_0`, `SQ-15`, `UD-Q4_K_XL`.
    pub model: String,
    /// The installed model's id when it is installed: `q2_0`, `inkling-2-mini-sq-15`.
    pub id: String,
    pub about: String,
    pub download_gb: f64,
    /// RAM and graphics memory the weights need together (Strata's estimate).
    pub memory_gb: Option<f64>,
    /// Strata's verdict for this computer: fits, or may run slower (`None`: unknown).
    pub fits: Option<bool>,
    pub installed: bool,
    pub experimental: bool,
    pub images: bool,
}

/// A family: one maker's files of one model (`qwen`, `unsloth`, `inkling-2-mini`).
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Family {
    pub id: String,
    pub title: String,
    pub about: String,
    pub experimental: bool,
    pub builds: Vec<Build>,
}

/// The model Strata recommends for this computer.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Recommendation {
    pub family: String,
    pub model: String,
    pub title: String,
    pub why: String,
}

#[derive(Debug, Clone, PartialEq, Default)]
pub struct Catalog {
    pub families: Vec<Family>,
    pub recommendation: Option<Recommendation>,
    /// This computer as Strata sees it: RAM, and the cards it can use.
    pub ram_gb: Option<f64>,
    pub gpus: Vec<(String, f64)>,
}

/// A model on the Models page with its families: Qwen3.8-Flash-Next's versions from
/// several providers together, every other family on its own.
#[derive(Debug, Clone, PartialEq)]
pub struct Group {
    pub title: String,
    pub about: String,
    /// The families, each with its provider's name when the group has several.
    pub families: Vec<(Option<&'static str>, Family)>,
}

/// Where a family goes: its model, its provider, its place. Strata recommends
/// ISTA-DASLab's files first, then Unsloth's, then Gyro, then the others.
fn placement(family: &str) -> Option<(&'static str, &'static str, u32)> {
    const FLASH: &str = "Qwen3.8-Flash-Next";
    Some(match family {
        "qwen" => (FLASH, "ISTA-DASLab", 0),
        "coder" => (FLASH, "ISTA-DASLab · Coder", 1),
        "unsloth" => (FLASH, "Unsloth", 2),
        "gyro" => (FLASH, "Gyro (agentionai)", 3),
        "swift" => (FLASH, "Swift 1.5 (UkisAI)", 4),
        "nvfp4" => (FLASH, "NVFP4 (NVIDIA cards)", 5),
        _ => return None,
    })
}

impl Catalog {
    /// The families grouped by model, Qwen3.8-Flash-Next first, then the others in
    /// Strata's order.
    pub fn groups(&self) -> Vec<Group> {
        let mut flash: Vec<(u32, &'static str, Family)> = Vec::new();
        let mut rest = Vec::new();
        for f in &self.families {
            match placement(&f.id) {
                Some((_, provider, order)) => flash.push((order, provider, f.clone())),
                None => rest.push(Group { title: f.title.clone(), about: f.about.clone(), families: vec![(None, f.clone())] }),
            }
        }
        flash.sort_by_key(|(o, _, _)| *o);
        let mut groups = Vec::new();
        if !flash.is_empty() {
            groups.push(Group {
                title: "Qwen3.8-Flash-Next".into(),
                about: "Qwen's large mixture-of-experts model, in versions from several providers.".into(),
                families: flash.into_iter().map(|(_, p, f)| (Some(p), f)).collect(),
            });
        }
        groups.extend(rest);
        groups
    }

    #[cfg(test)]
    pub fn build(&self, family: &str, model: &str) -> Option<&Build> {
        self.families
            .iter()
            .find(|f| f.id == family)?
            .builds
            .iter()
            .find(|b| b.model == model)
    }

    /// "NVIDIA GeForce RTX 4080 SUPER (16 GB) · 63 GB of RAM".
    pub fn this_pc(&self) -> String {
        let mut parts: Vec<String> = self
            .gpus
            .iter()
            .map(|(n, v)| format!("{n} ({v:.0} GB)"))
            .collect();
        if let Some(r) = self.ram_gb {
            parts.push(format!("{r:.0} GB of RAM"));
        }
        parts.join(" · ")
    }
}

fn text(v: &Value, k: &str) -> String {
    v.get(k).and_then(Value::as_str).unwrap_or_default().to_string()
}

fn flag(v: &Value, k: &str) -> bool {
    v.get(k).and_then(Value::as_bool).unwrap_or(false)
}

/// The answer of `strata_models`.
pub fn parse_catalog(v: &Value) -> Catalog {
    let families = v
        .get("families")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .map(|f| {
            let id = text(f, "family");
            Family {
                builds: f
                    .get("sizes")
                    .and_then(Value::as_array)
                    .into_iter()
                    .flatten()
                    .map(|s| Build {
                        family: id.clone(),
                        model: text(s, "model"),
                        id: text(s, "id"),
                        about: text(s, "about"),
                        download_gb: s.get("download_gb").and_then(Value::as_f64).unwrap_or(0.0),
                        memory_gb: s.get("memory_gb").and_then(Value::as_f64),
                        fits: s.get("on_this_pc").and_then(Value::as_str).map(|w| w == "fits"),
                        installed: flag(s, "installed"),
                        experimental: flag(s, "experimental"),
                        images: flag(s, "images"),
                    })
                    .collect(),
                id,
                title: text(f, "title"),
                about: text(f, "about"),
                experimental: flag(f, "experimental"),
            }
        })
        .collect();
    let recommendation = v
        .get("recommendation")
        .filter(|r| r.get("model").and_then(Value::as_str).is_some())
        .map(|r| Recommendation {
            family: text(r, "family"),
            model: text(r, "model"),
            title: text(r, "title"),
            why: text(r, "why"),
        });
    let pc = v.get("this_pc").cloned().unwrap_or(Value::Null);
    let gpus = pc
        .get("gpus")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .filter(|g| g.get("usable").and_then(Value::as_bool) != Some(false))
        .map(|g| (text(g, "name"), g.get("vram_gb").and_then(Value::as_f64).unwrap_or(0.0)))
        .collect();
    Catalog {
        families,
        recommendation,
        ram_gb: pc.get("ram_gb").and_then(Value::as_f64),
        gpus,
    }
}

/// What installing a size would do, from Strata's own plan.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Plan {
    pub title: String,
    pub family: String,
    pub model: String,
    pub context: u64,
    /// `yes`, `no`, `gpu`, `cpu`.
    pub images: String,
    pub download_gb: f64,
    /// What is still to download (`None`: unknown).
    pub download_left_gb: Option<f64>,
    pub disk_needed_gb: f64,
    pub disk_free_gb: Option<f64>,
    /// Why the disk is too small, in Strata's words.
    pub disk_short: Option<String>,
    pub already_installed: bool,
    pub fits: Option<bool>,
    /// The model's license, as "name: URL".
    pub license: Option<String>,
    pub experimental: bool,
    /// setup.py's arguments for this install (Strata's own choice of context, images…).
    pub args: Vec<String>,
}

/// setup.py's arguments in a plan's `setup_command` (`./setup.sh --yes --no-start …`).
pub fn setup_args(command: &str) -> Result<Vec<String>> {
    let words = shlex::split(command).ok_or_else(|| anyhow!("Strata's plan has an unreadable setup command"))?;
    let mut it = words.into_iter();
    match it.next().as_deref() {
        Some(first) if first.ends_with("setup.sh") || first.ends_with("START-HERE.bat") => {}
        _ => bail!("Strata's plan has an unexpected setup command: {command}"),
    }
    let args: Vec<String> = it.collect();
    if !args.iter().any(|a| a == "--family") || !args.iter().any(|a| a == "--model") {
        bail!("Strata's plan names no model: {command}");
    }
    Ok(args)
}

/// The answer of `strata_install` without `confirm`.
pub fn parse_plan(v: &Value) -> Result<Plan> {
    let p = v.get("plan").ok_or_else(|| anyhow!("Strata gave no install plan"))?;
    let num = |k: &str| p.get(k).and_then(Value::as_f64);
    Ok(Plan {
        title: text(p, "title"),
        family: text(p, "family"),
        model: text(p, "model"),
        context: p.get("context").and_then(Value::as_u64).unwrap_or(0),
        images: text(p, "images"),
        download_gb: num("download_gb").unwrap_or(0.0),
        download_left_gb: num("download_left_gb"),
        disk_needed_gb: num("disk_needed_gb").unwrap_or(0.0),
        disk_free_gb: num("disk_free_gb"),
        disk_short: p.get("disk_short").and_then(Value::as_str).map(String::from),
        already_installed: flag(p, "already_installed"),
        fits: p.get("ram").and_then(Value::as_str).map(|w| w == "fits"),
        license: p.get("license").and_then(Value::as_str).map(String::from),
        experimental: flag(p, "experimental"),
        args: setup_args(&text(p, "setup_command"))?,
    })
}

/// A model installed on this computer.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Installed {
    /// Strata's id: `q2_0`, `inkling-2-mini-sq-15`.
    pub id: String,
    /// Bytes its own files take on disk.
    pub bytes: u64,
    /// Context it was set up with.
    pub context: Option<u64>,
    pub images: bool,
    /// Its files are all there (else `missing` names what isn't).
    pub ready: bool,
    pub missing: Vec<String>,
    /// Its run config (`strata-<id>.json`).
    pub config: Option<String>,
    /// When it was last used, as Strata wrote it.
    pub last_used: Option<String>,
}

/// The installed models in `strata_status`'s answer.
pub fn parse_installed(v: &Value) -> Vec<Installed> {
    let inst = v.get("installed").cloned().unwrap_or(Value::Null);
    let usage = inst.get("usage").and_then(|u| u.get("models")).cloned().unwrap_or(Value::Null);
    inst.get("models")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .filter_map(|m| {
            let id = [text(m, "model"), text(m, "id")].into_iter().find(|t| !t.is_empty())?;
            let bytes = m
                .get("disk_bytes")
                .and_then(Value::as_u64)
                .or_else(|| usage.get(&id)?.get("bytes")?.as_u64())
                .unwrap_or(0);
            Some(Installed {
                bytes,
                context: m.get("context").and_then(Value::as_u64),
                images: match m.get("images") {
                    Some(Value::Bool(b)) => *b,
                    Some(Value::String(s)) => !matches!(s.as_str(), "no" | "off" | ""),
                    _ => false,
                },
                ready: m.get("ready").and_then(Value::as_bool).unwrap_or(true),
                missing: m
                    .get("missing_files")
                    .and_then(Value::as_array)
                    .into_iter()
                    .flatten()
                    .filter_map(|f| f.as_str().map(String::from).or_else(|| f.get("name")?.as_str().map(String::from)))
                    .collect(),
                config: m.get("config").and_then(Value::as_str).map(String::from),
                last_used: m.get("last_used").and_then(Value::as_str).map(String::from),
                id,
            })
        })
        .collect()
}

impl Catalog {
    /// The size an installed model is (by Strata's id).
    pub fn build_of(&self, id: &str) -> Option<(&Family, &Build)> {
        self.families
            .iter()
            .find_map(|f| f.builds.iter().find(|b| b.id == id).map(|b| (f, b)))
    }

    /// "Inkling-2-Mini SQ-15" for an installed model's id (the id when unknown).
    pub fn title_of(&self, id: &str) -> String {
        match self.build_of(id) {
            Some((f, b)) => format!("{} {}", f.title, b.model),
            None => id.to_string(),
        }
    }
}

/// What deleting an installed model removes and keeps.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct RemovePlan {
    pub id: String,
    /// The files and folders it removes, with their sizes.
    pub remove: Vec<(String, u64)>,
    /// What stays because another model uses it.
    pub keep: Vec<String>,
}

impl RemovePlan {
    pub fn bytes(&self) -> u64 {
        self.remove.iter().map(|(_, b)| b).sum()
    }
}

fn paths_with_sizes(v: Option<&Value>) -> Vec<(String, u64)> {
    v.and_then(Value::as_array)
        .into_iter()
        .flatten()
        .filter_map(|e| match e {
            Value::String(s) => Some((s.clone(), 0)),
            Value::Object(_) => {
                let path = ["path", "name", "file"].iter().find_map(|k| e.get(*k).and_then(Value::as_str))?;
                let bytes = e.get("bytes").or_else(|| e.get("size")).and_then(Value::as_u64).unwrap_or(0);
                Some((path.to_string(), bytes))
            }
            _ => None,
        })
        .collect()
}

/// The answer of `strata_remove` without `confirm`.
pub fn parse_remove_plan(id: &str, v: &Value) -> RemovePlan {
    let p = v.get("plan").unwrap_or(v);
    RemovePlan {
        id: id.to_string(),
        remove: paths_with_sizes(p.get("remove").or_else(|| p.get("removes")).or_else(|| p.get("delete"))),
        keep: paths_with_sizes(p.get("keep").or_else(|| p.get("kept"))).into_iter().map(|(p, _)| p).collect(),
    }
}

/// Write Strata's model folder into its settings file, where its tools and setup
/// read it, keeping the file's other settings.
pub fn share_data_dir(dir: &std::path::Path) -> Result<()> {
    write_data_dir(&super::settings_file(), dir)
}

/// Set `data_dir` in the settings file `path`, keeping its other keys.
fn write_data_dir(path: &std::path::Path, dir: &std::path::Path) -> Result<()> {
    let mut v: Value = std::fs::read_to_string(path)
        .ok()
        .and_then(|t| serde_json::from_str(t.trim_start_matches('\u{feff}')).ok())
        .filter(Value::is_object)
        .unwrap_or_else(|| json!({}));
    let dir = dir.display().to_string();
    if v.get("data_dir").and_then(Value::as_str) == Some(dir.as_str()) {
        return Ok(());
    }
    v["data_dir"] = Value::String(dir);
    crate::config::write_atomic(path, serde_json::to_string_pretty(&v)?.as_bytes())
}

const TIMEOUT: Duration = Duration::from_secs(120);

/// Every family and size, with what fits this computer (models stored in `data_dir`).
pub async fn catalog(data_dir: &std::path::Path) -> Result<Catalog> {
    share_data_dir(data_dir)?;
    let v = super::mcp::call_once("strata_models", json!({}), TIMEOUT).await?;
    let cat = parse_catalog(&v);
    *LAST.lock().unwrap() = Some(cat.clone());
    Ok(cat)
}

/// The catalog read last (for model names where no catalog is at hand).
static LAST: std::sync::Mutex<Option<Catalog>> = std::sync::Mutex::new(None);

/// "Inkling-2-Mini SQ-15" for an installed model's id, from the catalog read last
/// (the id until one was read).
pub fn title(id: &str) -> String {
    match LAST.lock().unwrap().as_ref() {
        Some(c) => c.title_of(id),
        None => id.to_string(),
    }
}

/// The catalog and the installed models, read with one start of Strata's tools.
pub async fn read_all(data_dir: &std::path::Path) -> Result<(Catalog, Vec<Installed>)> {
    share_data_dir(data_dir)?;
    let c = super::control().ok_or_else(|| anyhow!("Strata isn't installed"))?;
    let mut mcp = super::mcp::Mcp::start(&c).await?;
    let cat = parse_catalog(&mcp.call("strata_models", json!({}), TIMEOUT).await?);
    let inst = parse_installed(&mcp.call("strata_status", json!({ "hardware": false }), TIMEOUT).await?);
    *LAST.lock().unwrap() = Some(cat.clone());
    Ok((cat, inst))
}

/// The installed models.
pub async fn installed(data_dir: &std::path::Path) -> Result<Vec<Installed>> {
    share_data_dir(data_dir)?;
    let v = super::mcp::call_once("strata_status", json!({ "hardware": false }), TIMEOUT).await?;
    Ok(parse_installed(&v))
}

/// Strata's plan for installing `model` of `family` into `data_dir`.
pub async fn plan(family: &str, model: &str, data_dir: &std::path::Path) -> Result<Plan> {
    plan_with(family, model, &Choices::default(), data_dir).await
}

/// How a model is set up, where the user chose (`None`: Strata's choice).
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Choices {
    pub context: Option<u64>,
    /// `yes`, `gpu`, `cpu` or `no`.
    pub vision: Option<String>,
    /// `int8`, `q4_0` or `k8v4` (Qwen3.8-Flash-Next).
    pub kv: Option<String>,
    /// `mtp`, `dflash2` or `off` (Qwen3.8-Flash-Next).
    pub drafter: Option<String>,
}

impl Choices {
    /// `strata_install`'s arguments for them.
    pub fn args(&self, family: &str, model: &str) -> Value {
        let mut a = json!({ "family": family, "model": model });
        if let Some(c) = self.context {
            a["context"] = json!(c);
        }
        if let Some(v) = &self.vision {
            a["vision"] = json!(v);
        }
        if let Some(k) = &self.kv {
            a["kv"] = json!(k);
        }
        match self.drafter.as_deref() {
            Some("off") => a["mtp"] = json!("off"),
            Some(d @ ("mtp" | "dflash2")) => a["drafter"] = json!(d),
            _ => {}
        }
        a
    }
}

/// Strata's plan for setting `model` of `family` up with `choices` (an installed one
/// is set up again: files it has are kept, new ones downloaded).
pub async fn plan_with(family: &str, model: &str, choices: &Choices, data_dir: &std::path::Path) -> Result<Plan> {
    share_data_dir(data_dir)?;
    let v = super::mcp::call_once("strata_install", choices.args(family, model), TIMEOUT).await?;
    parse_plan(&v)
}

/// Qwen3.8-Flash-Next's families: their KV format and drafter can be chosen.
pub fn is_flash_next(family: &str) -> bool {
    matches!(family, "qwen" | "coder" | "unsloth" | "gyro" | "swift" | "nvfp4")
}

/// What deleting the installed model `id` would remove.
pub async fn remove_plan(id: &str, data_dir: &std::path::Path) -> Result<RemovePlan> {
    share_data_dir(data_dir)?;
    let v = super::mcp::call_once("strata_remove", json!({ "model": id }), TIMEOUT).await?;
    Ok(parse_remove_plan(id, &v))
}

/// Delete the installed model `id` (its own files; nothing another model uses).
pub async fn remove(id: &str, data_dir: &std::path::Path) -> Result<()> {
    share_data_dir(data_dir)?;
    let _lock = super::LOCK.lock().await;
    super::mcp::call_once("strata_remove", json!({ "model": id, "confirm": true }), TIMEOUT).await?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `strata_models` as Strata 0.2.23 answered on this project's test PC (cut down).
    fn models_answer() -> Value {
        json!({
            "families": [
                {"family": "qwen", "title": "Qwen3.8-Flash-Next", "about": "the original model", "experimental": false, "images": true,
                 "sizes": [{"model": "Q2_0", "id": "q2_0", "about": "2-bit, the fastest", "download_gb": 66.4, "memory_gb": 35.0,
                            "on_this_pc": "fits", "installed": false, "experimental": false, "images": true}]},
                {"family": "swift", "title": "Swift 1.5", "about": "thinks much shorter", "sizes": [
                    {"model": "IQ2_XS", "id": "swift-iq2_xs", "download_gb": 68.0, "on_this_pc": "fits", "installed": false}]},
                {"family": "unsloth", "title": "Qwen3.8-Flash-Next (Unsloth)", "about": "1- to 8-bit", "sizes": [
                    {"model": "Q8_0", "id": "unsloth-q8_0", "download_gb": 188.2, "memory_gb": 129.3, "on_this_pc": "may run slower", "installed": false}]},
                {"family": "inkling-2-mini", "title": "Inkling-2-Mini", "about": "a fast MoE", "sizes": [
                    {"model": "SQ-15", "id": "inkling-2-mini-sq-15", "download_gb": 15.5, "memory_gb": 14.35, "on_this_pc": "fits", "installed": true}]},
                {"family": "qwen36", "title": "Qwen3.6-35B-A3B", "about": "a smaller cousin", "sizes": [
                    {"model": "UD-Q4_K_XL", "id": "qwen36-ud-q4_k_xl", "download_gb": 22.9, "on_this_pc": "fits"}]},
                {"family": "coder", "title": "Qwen3.8-Flash-Next Coder", "about": "half the experts", "sizes": [
                    {"model": "IQ1_M", "id": "coder-iq1_m", "download_gb": 58.4, "on_this_pc": "fits"}]}
            ],
            "recommendation": {"family": "qwen", "model": "IQ3_S", "title": "Qwen3.8-Flash-Next IQ3_S", "context": 131072, "why": "the 64 GB tier"},
            "this_pc": {"ram_gb": 62.7, "gpus": [{"index": 0, "name": "NVIDIA GeForce RTX 4080 SUPER", "vram_gb": 16.0, "usable": true}]}
        })
    }

    #[test]
    fn catalog_and_groups() {
        let c = parse_catalog(&models_answer());
        assert_eq!(c.families.len(), 6);
        let q8 = c.build("unsloth", "Q8_0").unwrap();
        assert_eq!(q8.fits, Some(false));
        assert_eq!(q8.memory_gb, Some(129.3));
        assert_eq!(c.build("qwen", "Q2_0").unwrap().fits, Some(true));
        assert!(c.build("inkling-2-mini", "SQ-15").unwrap().installed);
        assert_eq!(c.recommendation.as_ref().unwrap().title, "Qwen3.8-Flash-Next IQ3_S");
        assert_eq!(c.this_pc(), "NVIDIA GeForce RTX 4080 SUPER (16 GB) · 63 GB of RAM");
        assert_eq!(c.title_of("inkling-2-mini-sq-15"), "Inkling-2-Mini SQ-15");
        assert_eq!(c.title_of("custom-thing"), "custom-thing");

        // Qwen3.8-Flash-Next's versions together, providers in Strata's order; the
        // other models after, as Strata lists them.
        let g = c.groups();
        let titles: Vec<&str> = g.iter().map(|g| g.title.as_str()).collect();
        assert_eq!(titles, ["Qwen3.8-Flash-Next", "Inkling-2-Mini", "Qwen3.6-35B-A3B"]);
        let providers: Vec<_> = g[0].families.iter().map(|(p, f)| (p.unwrap(), f.id.as_str())).collect();
        assert_eq!(
            providers,
            [("ISTA-DASLab", "qwen"), ("ISTA-DASLab · Coder", "coder"), ("Unsloth", "unsloth"), ("Swift 1.5 (UkisAI)", "swift")]
        );
        assert_eq!(g[1].families[0].0, None);
    }

    #[test]
    fn set_up_choices_as_strata_takes_them() {
        let c = Choices { context: Some(65536), vision: Some("cpu".into()), kv: Some("q4_0".into()), drafter: Some("off".into()) };
        assert_eq!(
            c.args("qwen", "Q2_0"),
            json!({"family": "qwen", "model": "Q2_0", "context": 65536, "vision": "cpu", "kv": "q4_0", "mtp": "off"})
        );
        let d = Choices { drafter: Some("dflash2".into()), ..Default::default() };
        assert_eq!(d.args("qwen", "Q2_0"), json!({"family": "qwen", "model": "Q2_0", "drafter": "dflash2"}));
        assert_eq!(Choices::default().args("inkling-2-mini", "SQ-15"), json!({"family": "inkling-2-mini", "model": "SQ-15"}));
        assert!(is_flash_next("unsloth") && !is_flash_next("qwen36") && !is_flash_next("inkling-2-mini"));
    }

    #[test]
    fn install_plan() {
        let v = json!({"summary": "Plan: …", "plan": {
            "title": "Inkling-2-Mini SQ-15", "family": "inkling-2-mini", "model": "SQ-15", "context": 32768, "images": "yes",
            "download_gb": 15.5, "download_left_gb": 15.5, "ram": "fits", "disk_free_gb": 860.6, "disk_needed_gb": 24,
            "disk_short": null, "already_installed": false,
            "setup_command": "./setup.sh --yes --no-start --family inkling-2-mini --model SQ-15 --context 32768 --vision yes",
            "license": "Thinking Machines Inkling-2-Mini: https://huggingface.co/thinkingmachines/Inkling-2-Mini"}});
        let p = parse_plan(&v).unwrap();
        assert_eq!(p.args, ["--yes", "--no-start", "--family", "inkling-2-mini", "--model", "SQ-15", "--context", "32768", "--vision", "yes"]);
        assert_eq!(p.fits, Some(true));
        assert_eq!(p.disk_short, None);
        assert_eq!(p.disk_needed_gb, 24.0);
        assert!(p.license.unwrap().contains("huggingface.co/thinkingmachines"));
        assert!(setup_args("rm -rf / --family x --model y").is_err());
        assert!(setup_args("./setup.sh --yes").is_err(), "no model named");
    }

    #[test]
    fn installed_and_removal() {
        let st = json!({"installed": {"models": [{"model": "inkling-2-mini-sq-15", "config": "strata-inkling-2-mini-sq-15.json",
            "context": 32768, "images": "on", "ready": true, "missing_files": [], "disk_bytes": 14348316672u64,
            "last_used": "2026-12-02 00:25"}], "usage": {"models": {}}}});
        let i = parse_installed(&st);
        assert_eq!(i.len(), 1);
        assert_eq!(i[0].id, "inkling-2-mini-sq-15");
        assert_eq!(i[0].bytes, 14348316672);
        assert!(i[0].images && i[0].ready);
        assert_eq!(i[0].context, Some(32768));
        let rm = json!({"plan": {"model": "inkling-2-mini-sq-15", "remove": [
            {"path": "/d/models/inkling-2-mini/Inkling-2-Mini-SQ-15.strata", "kind": "file", "bytes": 14348316672u64},
            {"path": "/i/strata-inkling-2-mini-sq-15.json", "kind": "file", "bytes": 1502}], "keep": [], "bytes": 14348318174u64}});
        let p = parse_remove_plan("inkling-2-mini-sq-15", &rm);
        assert_eq!(p.remove.len(), 2);
        assert_eq!(p.bytes(), 14348318174);
        assert!(p.keep.is_empty());
    }

    #[test]
    fn data_dir_goes_into_strata_settings() {
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("app-settings.json");
        write_data_dir(&file, std::path::Path::new("/media/ssd/strata")).unwrap();
        let v: Value = serde_json::from_str(&std::fs::read_to_string(&file).unwrap()).unwrap();
        assert_eq!(v["data_dir"], "/media/ssd/strata");
        std::fs::write(&file, r#"{"installs": ["/x"], "data_dir": "/old"}"#).unwrap();
        write_data_dir(&file, std::path::Path::new("/media/ssd/strata")).unwrap();
        let v: Value = serde_json::from_str(&std::fs::read_to_string(&file).unwrap()).unwrap();
        assert_eq!(v["data_dir"], "/media/ssd/strata");
        assert_eq!(v["installs"][0], "/x", "Strata's other settings stay");
    }
}
