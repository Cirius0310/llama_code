//! Tuning a Strata model for this computer with Strata's own tuner (`strata tune
//! auto`): it measures the model's settings, tries single changes, keeps only real
//! gains and saves them as a preset that Strata's server applies at every start of
//! the same model with the same choices. The app tunes the run config it serves
//! (`server::write_serving_config`), so the preset matches its starts. Some models
//! need none (Inkling-2-Mini places itself): Strata's plan says so.

use std::time::Duration;

use anyhow::{Context as _, Result, anyhow, bail};
use serde_json::Value;
use tokio_util::sync::CancellationToken;

use super::control;
use super::server::{StrataSpec, write_serving_config};

/// `quick` (about 20 minutes) or `thorough` (up to 2 hours).
pub const MODES: [&str; 2] = ["quick", "thorough"];

/// What a tune would do, or why there is none.
#[derive(Debug, Clone, PartialEq)]
pub enum TunePlan {
    /// Up to this many minutes for `quick` (the tuner's time budget; its own
    /// estimate fell well short on the test PC: 2 minutes said, 15 taken).
    Possible { minutes: u64 },
    /// Strata's reason ("Inkling-2-Mini needs no tuning: …").
    NotNeeded(String),
}

/// `strata tune auto --plan --output json`'s answer.
pub fn parse_plan(v: &Value) -> Result<TunePlan> {
    if v.get("ok").and_then(Value::as_bool) == Some(false) {
        return Ok(TunePlan::NotNeeded(control::error_message(v).unwrap_or_else(|| "Strata can't tune this model.".into())));
    }
    let p = v.get("plan").ok_or_else(|| anyhow!("Strata's tuner gave no plan"))?;
    let minutes = p
        .get("budget_minutes")
        .and_then(Value::as_u64)
        .or_else(|| p.get("minutes").and_then(Value::as_u64))
        .unwrap_or(20);
    Ok(TunePlan::Possible { minutes })
}

/// How the tune ended, in Strata's words.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct TuneResult {
    /// `improved`, `default_confirmed`, `cancelled`, `base_failed`…
    pub outcome: String,
    pub message: String,
    /// The preset it saved (applied at every start).
    pub preset: Option<String>,
}

impl TuneResult {
    pub fn kept(&self) -> bool {
        matches!(self.outcome.as_str(), "improved" | "default_confirmed")
    }
}

/// `strata tune auto --output json`'s answer.
pub fn parse_result(v: &Value) -> TuneResult {
    let r = v.get("result").unwrap_or(v);
    let text = |k: &str| r.get(k).and_then(Value::as_str).unwrap_or_default().to_string();
    TuneResult {
        outcome: text("outcome"),
        message: text("message"),
        preset: r.get("preset").and_then(|p| p.get("name")).and_then(Value::as_str).map(String::from),
    }
}

/// The line the tuner's status file shows now ("Finding the fastest settings for
/// your PC… about 14 minutes left").
pub fn status_text(v: &Value) -> Option<String> {
    ["text", "message"]
        .iter()
        .find_map(|k| v.get(*k).and_then(Value::as_str).filter(|s| !s.is_empty()))
        .map(String::from)
}

const ARGS: [&str; 4] = ["--use", "coding", "--output", "json"];

/// Whether Strata's tuner has anything to do for the model of `spec`.
pub async fn plan(spec: &StrataSpec) -> Result<TunePlan> {
    let c = super::control().ok_or_else(|| anyhow!("Strata isn't installed"))?;
    let config = write_serving_config(spec)?.display().to_string();
    let mut args = vec!["tune", "auto", &config, "--plan", "--mode", "quick"];
    args.extend(ARGS);
    let (code, out, err) = control::output_of(control::command(&c, &args, false), Duration::from_secs(120)).await?;
    match control::last_object(&out) {
        Some(v) => parse_plan(&v),
        None => bail!("Strata's tuner didn't answer (exit {code:?}): {}", err.lines().last().unwrap_or_default()),
    }
}

/// Tune the model of `spec` (`mode`: `quick` or `thorough`), reporting the tuner's
/// status line. The GPU must be free: no Strata or llama-server running. Cancelling
/// stops it the way Ctrl+C does, which leaves the settings as they were.
pub async fn run(spec: &StrataSpec, mode: &str, mut on: impl FnMut(String), cancel: &CancellationToken) -> Result<TuneResult> {
    if !MODES.contains(&mode) {
        bail!("unknown tuning mode {mode}");
    }
    let c = super::control().ok_or_else(|| anyhow!("Strata isn't installed"))?;
    let config = write_serving_config(spec)?.display().to_string();
    let status = super::root().join("serving").join(format!("tune-{}.json", spec.id));
    let _ = std::fs::remove_file(&status);
    let status_s = status.display().to_string();
    let mut args = vec!["tune", "auto", &config, "--mode", mode, "--status-file", &status_s];
    args.extend(ARGS);
    let mut cmd = control::command(&c, &args, false);
    // SAFETY: prctl is async-signal-safe and only affects the child; the tuner
    // stops its engines when it ends.
    unsafe {
        cmd.pre_exec(|| {
            libc::prctl(libc::PR_SET_PDEATHSIG, libc::SIGINT);
            Ok(())
        });
    }
    let mut child = cmd.spawn().context("couldn't start Strata's tuner")?;
    let mut out = child.stdout.take().expect("piped");
    let mut err = child.stderr.take().expect("piped");
    let reader = tokio::spawn(async move {
        use tokio::io::AsyncReadExt;
        let (mut o, mut e) = (Vec::new(), Vec::new());
        let _ = tokio::join!(out.read_to_end(&mut o), err.read_to_end(&mut e));
        (String::from_utf8_lossy(&o).into_owned(), String::from_utf8_lossy(&e).into_owned())
    });
    let mut last = String::new();
    let mut stopping = false;
    let status_code = loop {
        tokio::select! {
            s = child.wait() => break s?,
            _ = tokio::time::sleep(Duration::from_millis(700)) => {
                if let Some(t) = std::fs::read_to_string(&status)
                    .ok()
                    .and_then(|t| serde_json::from_str::<Value>(&t).ok())
                    .and_then(|v| status_text(&v))
                    .filter(|t| *t != last)
                {
                    last = t.clone();
                    on(t);
                }
            }
            _ = cancel.cancelled(), if !stopping => {
                stopping = true;
                on("Stopping the tune".into());
                if let Some(pid) = child.id() {
                    // SAFETY: kill(2) on our own child: Ctrl+C for the tuner.
                    unsafe {
                        libc::kill(pid as i32, libc::SIGINT);
                    }
                }
            }
        }
    };
    let (stdout, stderr) = reader.await.unwrap_or_default();
    let _ = std::fs::remove_file(&status);
    match control::last_object(&stdout) {
        Some(v) if v.get("ok").and_then(Value::as_bool) == Some(false) => {
            bail!("{}", control::error_message(&v).unwrap_or_else(|| "Strata's tuner failed".into()))
        }
        Some(v) => Ok(parse_result(&v)),
        None => bail!(
            "Strata's tuner stopped (exit {}){}",
            status_code.code().map_or("by a signal".into(), |c| c.to_string()),
            stderr.lines().rfind(|l| !l.trim().is_empty()).map(|l| format!(": {l}")).unwrap_or_default()
        ),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn plans_as_strata_answers() {
        // Recorded from Strata 0.2.23 for Inkling-2-Mini SQ-15.
        let no = json!({"schema_version": 1, "ok": false, "error": {"code": 2,
            "message": "Inkling-2-Mini needs no tuning: its speed and memory placement are set automatically by strata-inkling."}});
        assert_eq!(
            parse_plan(&no).unwrap(),
            TunePlan::NotNeeded("Inkling-2-Mini needs no tuning: its speed and memory placement are set automatically by strata-inkling.".into())
        );
        // Recorded for Qwen3.6-35B-A3B UD-Q4_K_XL.
        let yes = json!({"schema_version": 1, "ok": true, "plan": {"mode": "quick", "engine_runs": 1, "run_minutes": 2.5,
            "minutes": 2, "budget_minutes": 20, "try": [], "left_out": []}});
        assert_eq!(parse_plan(&yes).unwrap(), TunePlan::Possible { minutes: 20 });
    }

    #[test]
    fn results_and_status() {
        let done = json!({"schema_version": 1, "ok": true, "result": {"outcome": "improved", "message": "12% faster",
            "preset": {"id": "p1", "name": "qwen36 UD-Q4_K_XL 128K"}}});
        let r = parse_result(&done);
        assert!(r.kept());
        assert_eq!(r.preset.as_deref(), Some("qwen36 UD-Q4_K_XL 128K"));
        let stopped = json!({"ok": true, "result": {"outcome": "cancelled", "message": "Stopped. Your settings were not changed.", "preset": null}});
        assert!(!parse_result(&stopped).kept());
        let st = json!({"stage": "measure", "message": "Measuring your settings", "text": "Finding the fastest settings for your PC… about 14 minutes left"});
        assert_eq!(status_text(&st).as_deref(), Some("Finding the fastest settings for your PC… about 14 minutes left"));
        assert_eq!(status_text(&json!({"message": "Starting"})).as_deref(), Some("Starting"));
    }
}
