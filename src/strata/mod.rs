//! Strata (github.com/niko1221/strata): an inference engine for large mixture-of-experts
//! models that splits them across the graphics card, RAM and SSD. The app installs and
//! drives Strata's own Control bundle (a private Python with `setup.py`, the `strata`
//! CLI and `tools/strata_mcp.py`), the way Strata's desktop app does, and never uses a
//! Strata installed elsewhere.
//!
//! Layout under `<data>/strata` (or `LLAMA_CODE_STRATA_DIR`):
//!   components/        `STRATA_COMPONENTS_DIR`: `control/<version>/` with
//!                      `control/active.json` naming the Control in use (the pointer
//!                      `strata update` writes too), `engine/<package>/`
//!   install/           `STRATA_INSTALL_DIR`: the run configs setup writes
//!   xdg/               config, data, state and cache homes for Control's processes
//!                      (profiles, presets, runtime state), so nothing lands in
//!                      `~/.config`, `~/.local` or `~/Documents`
//!   app-settings.json  `STRATA_SETTINGS_FILE` (it also keeps Control in "app mode",
//!                      where it never adopts another Strata install)
//!   downloads/         the Control archive while it downloads
//!
//! Model files go to the Strata data folder (`StrataSettings::data_dir`, Settings →
//! Strata), by default `<data>/strata/data`.

pub mod catalog;
pub mod control;
pub mod download;
pub mod install;
pub mod mcp;
pub mod server;
pub mod tune;

use std::path::{Path, PathBuf};

use serde_json::Value;

use crate::config::data_dir;

/// Where Strata's releases are: the files of its latest GitHub release.
pub const RELEASE_URL: &str = "https://github.com/Niko1221/Strata/releases/latest/download";

/// The release folder to install from: Strata's, or `LLAMA_CODE_STRATA_RELEASE_URL` (tests).
pub fn release_url() -> String {
    std::env::var("LLAMA_CODE_STRATA_RELEASE_URL")
        .ok()
        .map(|u| u.trim_end_matches('/').to_string())
        .filter(|u| !u.is_empty())
        .unwrap_or_else(|| RELEASE_URL.into())
}

/// The release folder was replaced (tests): Control then reads its feed there too.
pub fn release_overridden() -> bool {
    release_url() != RELEASE_URL
}

pub fn root() -> PathBuf {
    match std::env::var_os("LLAMA_CODE_STRATA_DIR") {
        Some(d) if !d.is_empty() => PathBuf::from(d),
        _ => data_dir().join("strata"),
    }
}

pub fn components_dir() -> PathBuf {
    root().join("components")
}

pub fn install_dir() -> PathBuf {
    root().join("install")
}

pub fn settings_file() -> PathBuf {
    root().join("app-settings.json")
}

pub fn downloads_dir() -> PathBuf {
    root().join("downloads")
}

/// The XDG home of `kind` ("config", "data", "state", "cache", "documents") for Control.
pub fn xdg_dir(kind: &str) -> PathBuf {
    root().join("xdg").join(kind)
}

/// Where model files go when the user chose no folder.
pub fn default_data_dir() -> PathBuf {
    root().join("data")
}

/// Strata's name for this computer's platform, as its release files use it.
pub fn platform() -> Option<&'static str> {
    match (std::env::consts::OS, std::env::consts::ARCH) {
        ("linux", "x86_64") => Some("linux-x86_64"),
        ("linux", "aarch64") => Some("linux-aarch64"),
        _ => None,
    }
}

/// An installed Control bundle.
#[derive(Debug, Clone, PartialEq)]
pub struct Control {
    pub dir: PathBuf,
    /// Control's version (`0.1.70`), not Strata's (`0.2.23`).
    pub version: String,
}

impl Control {
    /// The `strata` launcher, which starts the bundle's own Python.
    pub fn launcher(&self) -> PathBuf {
        self.dir.join("bin").join("strata")
    }
}

/// The Control in use, if Strata is installed.
pub fn control() -> Option<Control> {
    control_in(&components_dir())
}

/// The Control that `<components>/control/active.json` names, if it is whole.
pub fn control_in(components: &Path) -> Option<Control> {
    let text = std::fs::read_to_string(components.join("control").join("active.json")).ok()?;
    let v: Value = serde_json::from_str(text.trim_start_matches('\u{feff}')).ok()?;
    let folder = v.get("folder")?.as_str()?;
    let version = v.get("version")?.as_str()?;
    if !plain_name(folder) || version.is_empty() {
        return None;
    }
    let dir = components.join("control").join(folder);
    dir.join("bin").join("strata").is_file().then(|| Control {
        dir,
        version: version.to_string(),
    })
}

/// A file or folder name that stays where it is put: no separators, no `..`.
pub fn plain_name(s: &str) -> bool {
    !s.is_empty()
        && s != "."
        && s != ".."
        && s.chars().all(|c| c.is_ascii_alphanumeric() || "._+-".contains(c))
}

/// Held while Strata installs, updates or is removed: two of them never run at once,
/// and Control's files never change under another of its commands.
pub static LOCK: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());

/// The `arch` an installed model's run config names (`inkling2_loop`, `hy4flash`,
/// `qwen35moe`…), which decides the thinking levels its template takes.
pub fn model_arch(id: &str) -> Option<String> {
    static CACHE: std::sync::Mutex<Option<std::collections::HashMap<String, Option<String>>>> = std::sync::Mutex::new(None);
    let mut cache = CACHE.lock().unwrap();
    let map = cache.get_or_insert_with(Default::default);
    if let Some(a) = map.get(id) {
        return a.clone();
    }
    let arch = std::fs::read_to_string(install_dir().join(format!("strata-{id}.json")))
        .ok()
        .and_then(|t| serde_json::from_str::<Value>(&t).ok())
        .and_then(|v| v.get("arch").and_then(Value::as_str).map(String::from));
    if arch.is_some() {
        map.insert(id.to_string(), arch.clone());
    }
    arch
}

/// The context an installed model was set up with (`--max-context` in its run config).
pub fn model_context(id: &str) -> Option<u64> {
    let v: Value = serde_json::from_str(&std::fs::read_to_string(install_dir().join(format!("strata-{id}.json"))).ok()?).ok()?;
    let args = v.get("args")?.as_array()?;
    let i = args.iter().position(|a| a.as_str() == Some("--max-context"))?;
    args.get(i + 1)?.as_str()?.parse().ok()
}

/// How an installed model reads pictures, from its run config: `no` (no picture
/// reader), `cpu` or `gpu` (the reader it names), else `yes`.
pub fn model_vision(id: &str) -> Option<String> {
    let v: Value = serde_json::from_str(&std::fs::read_to_string(install_dir().join(format!("strata-{id}.json"))).ok()?).ok()?;
    let args: Vec<&str> = v.get("args")?.as_array()?.iter().filter_map(Value::as_str).collect();
    if !args.iter().any(|a| *a == "--vision" || *a == "--mmproj") {
        return Some("no".into());
    }
    let reader = args.iter().position(|a| *a == "--vision-reader").and_then(|i| args.get(i + 1)).copied();
    Some(match reader {
        Some(r @ ("cpu" | "gpu")) => r.to_string(),
        _ => "yes".into(),
    })
}

/// The thinking levels Strata takes for a model of `arch`, in Strata's names, and
/// the one it uses when a request names none. Inkling-2-Mini is trained with a
/// number (Strata maps the names); Hy4-Flash's template knows no thinking, high and
/// max; the Qwen models none, low, medium and high.
pub fn effort_levels(arch: Option<&str>) -> (Vec<String>, String) {
    let (levels, default): (&[&str], &str) = match arch {
        Some(a) if a.starts_with("inkling") => (&["none", "minimal", "low", "medium", "high", "xhigh", "max"], "low"),
        Some(a) if a.starts_with("hy4") => (&["none", "high", "max"], "high"),
        _ => (&["none", "low", "medium", "high"], "high"),
    };
    (levels.iter().map(|l| l.to_string()).collect(), default.to_string())
}

/// [`effort_levels`] of the installed model `id`.
pub fn effort_levels_of(id: Option<&str>) -> (Vec<String>, String) {
    effort_levels(id.and_then(model_arch).as_deref())
}

/// The engine package this computer would start.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Engine {
    pub version: String,
    /// `cuda`, `hip`, `sycl` or `metal`.
    pub backend: String,
    /// The package's variant, e.g. `cuda13`.
    pub variant: Option<String>,
}

impl Engine {
    /// "0.1.69 (CUDA 13)".
    pub fn label(&self) -> String {
        let kind = match self.variant.as_deref() {
            Some(v) if v.starts_with("cuda") => format!("CUDA {}", &v[4..]),
            Some(v) if !v.is_empty() => format!("{} {v}", self.backend.to_uppercase()),
            _ => self.backend.to_uppercase(),
        };
        format!("{} ({})", self.version, kind.trim())
    }
}

/// What is installed, read from the disk and Control (no network).
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Status {
    /// Control's version, `None` when Strata isn't installed.
    pub control: Option<String>,
    /// Strata's own version (the app and Terminal number), from `strata --version`.
    pub strata: Option<String>,
    /// The engine a start would use.
    pub engine: Option<Engine>,
    /// Why no engine would start, when Control is installed but none would.
    pub engine_problem: Option<String>,
}

impl Status {
    pub fn installed(&self) -> bool {
        self.control.is_some()
    }

    /// "Strata 0.2.23 · engine 0.1.69 (CUDA 13)".
    pub fn summary(&self) -> String {
        let Some(control) = &self.control else {
            return "Not installed".into();
        };
        let version = match &self.strata {
            Some(v) => format!("Strata {v} (Control {control})"),
            None => format!("Control {control}"),
        };
        match &self.engine {
            Some(e) => format!("{version} · engine {}", e.label()),
            None => format!("{version} · no engine"),
        }
    }
}

/// Strata's version from `strata --version` ("strata 0.2.23 (build 0.1.70; …)").
pub fn parse_version(out: &str) -> Option<String> {
    let rest = out.trim().strip_prefix("strata ")?;
    let v = rest.split_whitespace().next()?;
    v.chars().next()?.is_ascii_digit().then(|| v.to_string())
}

/// The engine part of `strata components engine --output json`.
pub fn parse_engine(v: &Value) -> (Option<Engine>, Option<String>) {
    let usable = v.get("usable").and_then(Value::as_bool).unwrap_or(false);
    let engine = v.get("engine").filter(|e| e.is_object() && usable).map(|e| Engine {
        version: e["version"].as_str().unwrap_or_default().to_string(),
        backend: e["backend"].as_str().unwrap_or_default().to_string(),
        variant: e["variant"].as_str().filter(|s| !s.is_empty()).map(String::from),
    });
    if engine.is_some() {
        return (engine, None);
    }
    let problem = v
        .get("notice")
        .and_then(Value::as_str)
        .map(String::from)
        .or_else(|| {
            v.get("problems")?.as_array()?.first().map(|p| match p {
                Value::String(s) => s.clone(),
                p => p["problem"].as_str().unwrap_or("the engine can't be used").to_string(),
            })
        })
        .unwrap_or_else(|| "No engine is installed yet.".into());
    (None, Some(problem))
}

/// What is installed now.
pub async fn status() -> Status {
    let Some(c) = control() else {
        return Status::default();
    };
    let mut status = Status {
        control: Some(c.version.clone()),
        ..Default::default()
    };
    let timeout = std::time::Duration::from_secs(60);
    if let Ok(out) = control::text(&c, &["--version"], timeout).await {
        status.strata = parse_version(&out);
    }
    match control::json(&c, &["components", "engine", "--output", "json"], timeout).await {
        Ok(v) => (status.engine, status.engine_problem) = parse_engine(&v),
        Err(e) => status.engine_problem = Some(format!("{e:#}")),
    }
    status
}

/// One component in an update check.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Offer {
    /// Strata's word: `install` (none here yet), `available`, `current`,
    /// `none-for-this-pc`, `wrong-make`, `not-in-feed`.
    pub status: String,
    pub installed: Option<String>,
    pub offered: Option<String>,
    pub download_bytes: u64,
    /// Why nothing is offered, in Strata's words.
    pub problem: Option<String>,
}

impl Offer {
    /// An update would install or replace it.
    pub fn wanted(&self) -> bool {
        matches!(self.status.as_str(), "install" | "available")
    }
}

/// What `strata update` would change.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct UpdateCheck {
    pub engine: Offer,
    pub control: Offer,
}

impl UpdateCheck {
    pub fn wanted(&self) -> bool {
        self.engine.wanted() || self.control.wanted()
    }

    /// "Engine 0.1.70 (593 MB)" or "Up to date".
    pub fn summary(&self) -> String {
        let mut parts = Vec::new();
        for (name, o) in [("Engine", &self.engine), ("Control", &self.control)] {
            if o.wanted() {
                let v = o.offered.as_deref().unwrap_or("?");
                parts.push(format!("{name} {v} ({})", crate::models::download::human_size(o.download_bytes)));
            }
        }
        if parts.is_empty() {
            match self.engine.problem.as_deref() {
                Some(p) if self.engine.status != "current" => format!("Up to date. No engine: {p}"),
                _ => "Up to date".into(),
            }
        } else {
            format!("Available: {}", parts.join(", "))
        }
    }
}

fn version_of(v: &Value) -> Option<String> {
    match v {
        Value::String(s) if !s.is_empty() => Some(s.clone()),
        Value::Object(_) => v["version"].as_str().map(String::from),
        _ => None,
    }
}

/// `strata update --check --output json`.
pub fn parse_update_check(v: &Value) -> UpdateCheck {
    let offer = |o: &Value| Offer {
        status: o["status"].as_str().unwrap_or_default().to_string(),
        installed: version_of(&o["installed"]),
        offered: version_of(&o["offered"]),
        download_bytes: o["download_bytes"].as_u64().unwrap_or(0),
        problem: o["problem"].as_str().map(String::from).or_else(|| {
            let reasons = o["reasons"].as_array()?;
            (!o["offered"].is_object() && !reasons.is_empty())
                .then(|| reasons.iter().filter_map(Value::as_str).collect::<Vec<_>>().join("; "))
        }),
    };
    UpdateCheck {
        engine: offer(&v["engine"]),
        control: offer(&v["control"]),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn active_control_must_be_whole_and_inside() {
        let dir = tempfile::tempdir().unwrap();
        let comp = dir.path();
        assert_eq!(control_in(comp), None);
        std::fs::create_dir_all(comp.join("control/0.1.70/bin")).unwrap();
        std::fs::write(comp.join("control/active.json"), r#"{"version":"0.1.70","folder":"0.1.70"}"#).unwrap();
        // No launcher yet: not whole.
        assert_eq!(control_in(comp), None);
        std::fs::write(comp.join("control/0.1.70/bin/strata"), "#!/bin/sh\n").unwrap();
        let c = control_in(comp).unwrap();
        assert_eq!(c.version, "0.1.70");
        assert_eq!(c.launcher(), comp.join("control/0.1.70/bin/strata"));
        // With a byte order mark, as Windows tools write it.
        std::fs::write(comp.join("control/active.json"), "\u{feff}{\"version\":\"0.1.70\",\"folder\":\"0.1.70\"}").unwrap();
        assert!(control_in(comp).is_some());
        for folder in ["..", "../x", "a/b", ""] {
            let text = json!({"version": "1", "folder": folder}).to_string();
            std::fs::write(comp.join("control/active.json"), text).unwrap();
            assert_eq!(control_in(comp), None, "{folder}");
        }
    }

    #[test]
    fn thinking_levels_by_arch() {
        let (l, d) = effort_levels(Some("inkling2_loop"));
        assert_eq!(l, ["none", "minimal", "low", "medium", "high", "xhigh", "max"]);
        assert_eq!(d, "low");
        assert_eq!(effort_levels(Some("hy4flash")), (vec!["none".into(), "high".into(), "max".into()], "high".into()));
        let (l, d) = effort_levels(Some("qwen35moe"));
        assert_eq!((l.len(), d.as_str()), (4, "high"));
        assert_eq!(effort_levels(None).1, "high");
    }

    #[test]
    fn version_line() {
        assert_eq!(
            parse_version("strata 0.2.23 (build 0.1.70; python 3.12.15 at /x/python3.12)\n").as_deref(),
            Some("0.2.23")
        );
        assert_eq!(parse_version("strata: no usable Python found."), None);
        assert_eq!(parse_version(""), None);
    }

    #[test]
    fn engine_in_use() {
        let v = json!({"usable": true, "problems": [], "notice": null,
            "engine": {"version": "0.1.69", "backend": "cuda", "variant": "cuda13"}});
        let (e, p) = parse_engine(&v);
        let e = e.unwrap();
        assert_eq!(e.label(), "0.1.69 (CUDA 13)");
        assert_eq!(p, None);
        let none = json!({"usable": false, "engine": null, "problems": [], "notice": "No engine for this PC was found."});
        assert_eq!(parse_engine(&none), (None, Some("No engine for this PC was found.".into())));
        let broken = json!({"usable": false, "problems": [{"folder": "x", "problem": "a file is missing"}]});
        assert_eq!(parse_engine(&broken).1.as_deref(), Some("a file is missing"));
        let hip = Engine { version: "0.1.69".into(), backend: "hip".into(), variant: Some("rx9070".into()) };
        assert_eq!(hip.label(), "0.1.69 (HIP rx9070)");
    }

    #[test]
    fn update_check_as_strata_reports_it() {
        // Recorded from Strata 0.2.23 on this project's test PC (an RTX 4080 SUPER).
        let v = json!({"schema_version": 1, "ok": true,
            "engine": {"installed": null, "offered": {"version": "0.1.69", "variant": "cuda13"},
                "reasons": ["0.1.69 linux-x86_64-sycl is a sycl engine, this PC needs cuda"],
                "status": "install", "download_bytes": 593430761u64, "problem": null},
            "control": {"installed": "0.1.70", "offered": "0.1.70", "status": "current", "download_bytes": 94828716u64}});
        let c = parse_update_check(&v);
        assert!(c.wanted());
        assert_eq!(c.engine.offered.as_deref(), Some("0.1.69"));
        assert_eq!(c.engine.installed, None);
        assert_eq!(c.engine.problem, None, "reasons about other packages are no problem");
        assert!(!c.control.wanted());
        assert!(c.summary().starts_with("Available: Engine 0.1.69 ("), "{}", c.summary());

        let current = json!({"engine": {"installed": {"version": "0.1.69"}, "offered": {"version": "0.1.69"}, "status": "current"},
            "control": {"installed": "0.1.70", "offered": "0.1.70", "status": "current"}});
        let c = parse_update_check(&current);
        assert!(!c.wanted());
        assert_eq!(c.engine.installed.as_deref(), Some("0.1.69"));
        assert_eq!(c.summary(), "Up to date");

        let none = json!({"engine": {"installed": null, "offered": null, "status": "none-for-this-pc",
            "reasons": ["0.1.69 linux-x86_64-cuda-cuda13 is a cuda engine, this PC needs hip"]},
            "control": {"status": "current"}});
        let c = parse_update_check(&none);
        assert!(!c.wanted());
        assert!(c.summary().contains("this PC needs hip"), "{}", c.summary());
    }

    #[test]
    fn status_summary() {
        assert_eq!(Status::default().summary(), "Not installed");
        let s = Status {
            control: Some("0.1.70".into()),
            strata: Some("0.2.23".into()),
            engine: Some(Engine { version: "0.1.69".into(), backend: "cuda".into(), variant: Some("cuda13".into()) }),
            engine_problem: None,
        };
        assert_eq!(s.summary(), "Strata 0.2.23 (Control 0.1.70) · engine 0.1.69 (CUDA 13)");
    }
}
