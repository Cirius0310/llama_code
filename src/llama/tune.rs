//! Auto-tuning of llama-server: the largest context the GPU can hold while
//! generation and prompt reading keep at least half the speed they have with every
//! weight on the GPU ([`SPEED_FLOOR`]). It works from the model file's layout and
//! measurements alone, for any model.
//!
//! The context is what llama.cpp's `--fit` picks: it shrinks the context from the
//! trained one until everything fits in VRAM. To give it more room the tuner keeps
//! the FFN weights (MoE: the expert weights) of some layers in system RAM with
//! `-ot`. Every decoding step then reads those bytes on the CPU, so the time per
//! step grows in proportion to them (Qwen3.8 27B with MTP drafting on a Ryzen
//! 5700X3D: 30 ms per step at full speed, +0.036 ms per MiB; 776 MiB took the
//! context from 54k to 72k at 52% of full speed). After measuring full speed and
//! one probe the tuner predicts how many tensors keep the speed floor, then loads
//! that and its neighbours to confirm. llama.cpp's own placement (whole layers,
//! with their attention and recurrent state) cost 74% of the speed for 5 layers,
//! and turning MTP drafting off 55%, so neither is used. The KV cache type is
//! left alone: it trades precision, not speed.

use std::collections::BTreeMap;
use std::future::Future;
use std::time::Duration;

use anyhow::{Context, Result, bail};
use serde_json::{Value, json};
use tokio_util::sync::CancellationToken;

use super::server::{Logs, Server, ServerSpec, is_cancelled, split_args};
use crate::config::Tuning;
use crate::models::gguf::Layout;

/// The least share of full speed, for generation and for prompt reading, a tuning
/// keeps.
pub const SPEED_FLOOR: f64 = 0.5;

/// VRAM to leave free at peak use (for the desktop and other programs) when the
/// tuner sets `-fitt` itself. llama.cpp's default target is 1024 MiB, about 300 of
/// which go to buffers `--fit` doesn't plan for (CUDA's pool grows on the first
/// requests).
pub const RESERVE_MIB: u64 = 384;

/// `-fitt` the probes use when the tuner manages it: llama.cpp's default.
const PROBE_FIT_TARGET: u32 = 1024;

/// Most llama-server starts one tuning may take.
const MAX_PROBES: usize = 10;

/// Prompt tokens read to measure prompt speed, the tokens of each prompt
/// generation continues, and the tokens generated from each.
const PP_TOKENS: usize = 8192;
const GEN_PROMPT: usize = 1024;
const GEN_TOKENS: u32 = 256;

/// Text the benchmark reads: source code. Its tokens repeat if there are too few.
const CORPUS: &str = concat!(include_str!("../agent/compact.rs"), include_str!("client.rs"));

/// The kinds of text generation is measured on, each against full speed on the
/// same text: what an agent's model writes. How many drafted tokens a step accepts
/// differs between them (Qwen3.8 27B: 1.9 per step on prose, 3.3 on JSON), which
/// could change what the weights in RAM cost, so each must keep the floor.
pub const SAMPLES: [&str; 3] = ["code", "prose", "JSON"];

fn sample_text(kind: &str) -> String {
    match kind {
        "code" => include_str!("../agent/compact.rs").to_string(),
        "prose" => crate::agent::system_prompt(std::path::Path::new("/project"), "model", None, true),
        _ => serde_json::to_string_pretty(&crate::tools::definitions(true)).unwrap_or_default(),
    }
}

const MIB: f64 = 1024.0 * 1024.0;

/// What one step of moving weights to RAM moves.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UnitKind {
    /// A dense layer's feed-forward weights (`ffn_up/gate/down`).
    Ffn,
    /// An MoE layer's expert weights (`ffn_*_exps`); its shared parts stay.
    Experts,
}

/// A weight tensor (or the tensors of one name and layer, such as a weight and
/// its bias) that can move to RAM in one step: `ffn_<part>` of `layer`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Unit {
    pub layer: u32,
    /// `up`, `gate`, `down` or `gate_up`.
    pub part: String,
    pub bytes: u64,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Units {
    pub kind: UnitKind,
    /// Layer by layer, the layers with the most weight first (each layer in RAM
    /// costs a round trip to the CPU per step, so the fewer layers for the bytes
    /// the better; the time per byte is about the same), and in each layer its
    /// largest tensor first. Moving the first `k` moves whole layers and at most
    /// part of one more.
    pub list: Vec<Unit>,
}

impl Units {
    /// MiB the first `k` units hold.
    pub fn mib(&self, k: usize) -> f64 {
        self.list[..k].iter().map(|u| u.bytes).sum::<u64>() as f64 / MIB
    }

    /// How many units the first `n` layers have.
    pub fn whole_layers(&self, n: usize) -> usize {
        let mut seen = Vec::new();
        for (i, u) in self.list.iter().enumerate() {
            if !seen.contains(&u.layer) {
                if seen.len() == n {
                    return i;
                }
                seen.push(u.layer);
            }
        }
        self.list.len()
    }

    /// "5 layers' FFN weights and part of 1 more (729 MiB)".
    pub fn describe(&self, k: usize) -> String {
        let layers = self.layers(k);
        let full = layers
            .iter()
            .filter(|&&l| self.list[..k].iter().filter(|u| u.layer == l).count() == self.list.iter().filter(|u| u.layer == l).count())
            .count();
        let what = match self.kind {
            UnitKind::Ffn => "FFN",
            UnitKind::Experts => "expert",
        };
        let partial = layers.len() - full;
        let of = |n: usize| if n == 1 { "layer's" } else { "layers'" };
        let head = match (full, partial) {
            (0, p) => format!("part of {p} {} {what} weights", of(p)),
            (f, 0) => format!("{f} {} {what} weights", of(f)),
            (f, p) => format!("{f} {} {what} weights and part of {p} more", of(f)),
        };
        format!("{head} ({:.0} MiB)", self.mib(k))
    }

    /// The layers the first `k` units belong to.
    pub fn layers(&self, k: usize) -> Vec<u32> {
        let mut l: Vec<u32> = self.list[..k].iter().map(|u| u.layer).collect();
        l.sort_unstable();
        l.dedup();
        l
    }

    /// The `-ot` value that keeps the first `k` units in RAM (`None` for 0).
    pub fn pattern(&self, k: usize) -> Option<String> {
        if k == 0 {
            return None;
        }
        // Each layer's parts in RAM; layers with the same parts share an entry.
        let mut parts: BTreeMap<u32, Vec<&str>> = BTreeMap::new();
        for u in &self.list[..k] {
            parts.entry(u.layer).or_default().push(&u.part);
        }
        let all = |layer: u32| self.list.iter().filter(|u| u.layer == layer).count();
        let mut groups: BTreeMap<String, Vec<u32>> = BTreeMap::new();
        for (layer, mut p) in parts {
            let key = if p.len() == all(layer) {
                "up|gate|gate_up|down".to_string()
            } else {
                p.sort_unstable();
                p.join("|")
            };
            groups.entry(key).or_default().push(layer);
        }
        let suffix = match self.kind {
            UnitKind::Ffn => r"\.",
            UnitKind::Experts => "_(ch|)exps",
        };
        // llama.cpp matches with regex_search: the dots around the layer number
        // keep `blk\.3\.` from matching block 13 or 37. Entries are comma-separated.
        let mut entries: Vec<(Vec<u32>, String)> = groups.into_iter().map(|(p, l)| (l, p)).collect();
        entries.sort_by(|a, b| b.0.len().cmp(&a.0.len()).then(a.0.cmp(&b.0)));
        Some(
            entries
                .iter()
                .map(|(layers, p)| {
                    let alt = layers.iter().map(|l| l.to_string()).collect::<Vec<_>>().join("|");
                    format!(r"blk\.({alt})\.ffn_({p}){suffix}=CPU")
                })
                .collect::<Vec<_>>()
                .join(","),
        )
    }
}

/// The units of a model: the FFN tensors of each layer (or the expert tensors if
/// the model has experts). Multi-token prediction layers are left out: they run
/// once per drafted token, so in RAM they would cost far more than other layers.
pub fn units(layout: &Layout) -> Units {
    let kind = if layout.experts > 0 { UnitKind::Experts } else { UnitKind::Ffn };
    let re = match kind {
        UnitKind::Ffn => regex::Regex::new(r"^blk\.(\d+)\.ffn_(up|gate|gate_up|down)\."),
        UnitKind::Experts => regex::Regex::new(r"^blk\.(\d+)\.ffn_(up|gate|gate_up|down)_(ch)?exps"),
    }
    .unwrap();
    let main_layers = layout.block_count.saturating_sub(layout.nextn_layers);
    let mut per_part: BTreeMap<(u32, String), u64> = BTreeMap::new();
    for t in &layout.tensors {
        if let Some(c) = re.captures(&t.name)
            && let Ok(layer) = c[1].parse::<u32>()
            && (layer as u64) < main_layers
        {
            *per_part.entry((layer, c[2].to_string())).or_default() += t.bytes;
        }
    }
    let mut per_layer: BTreeMap<u32, u64> = BTreeMap::new();
    for ((layer, _), b) in &per_part {
        *per_layer.entry(*layer).or_default() += b;
    }
    let mut list: Vec<Unit> = per_part
        .into_iter()
        .filter(|(_, b)| *b > 0)
        .map(|((layer, part), bytes)| Unit { layer, part, bytes })
        .collect();
    list.sort_by(|a, b| {
        per_layer[&b.layer]
            .cmp(&per_layer[&a.layer])
            .then(a.layer.cmp(&b.layer))
            .then(b.bytes.cmp(&a.bytes))
            .then(a.part.cmp(&b.part))
    });
    Units { kind, list }
}

/// One generation run: tokens made, the time it took, and with speculative
/// decoding the tokens drafted and accepted.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct GenRun {
    pub tokens: f64,
    pub ms: f64,
    pub drafted: f64,
    pub accepted: f64,
}

impl GenRun {
    pub fn tps(&self) -> f64 {
        self.tokens * 1000.0 / self.ms
    }

    /// Decoding steps: each makes one token plus the drafted ones it accepted.
    pub fn steps(&self) -> f64 {
        (self.tokens - self.accepted).max(1.0)
    }

    pub fn ms_per_step(&self) -> f64 {
        self.ms / self.steps()
    }

    /// Tokens checked per step (the one it makes and the drafted ones).
    pub fn batch(&self) -> f64 {
        1.0 + self.drafted / self.steps()
    }
}

/// One measured configuration.
#[derive(Debug, Clone, PartialEq)]
pub struct Probe {
    /// Units kept in RAM.
    pub units: usize,
    /// The context `--fit` picked.
    pub n_ctx: u64,
    /// Tokens per second generating (over all the texts) and reading a prompt.
    pub gen_tps: f64,
    pub prompt_tps: f64,
    /// Generating each kind of text ([`SAMPLES`]): drafting works better on some,
    /// which changes how much the weights in RAM cost.
    pub gen_kinds: Vec<GenRun>,
    /// Share of drafted tokens accepted, with speculative decoding.
    pub accept: Option<f64>,
    /// VRAM left free after the measurement (MiB; the least over the GPUs).
    pub free_mib: Option<u64>,
}

/// How a configuration went.
#[derive(Debug, Clone, PartialEq)]
pub enum Trial {
    Measured(Probe),
    /// llama-server didn't start (the model didn't fit), with why.
    NoFit(String),
}

/// What [`search`] found.
#[derive(Debug, Clone, PartialEq)]
pub struct Search {
    /// Every weight on the GPU.
    pub reference: Probe,
    pub chosen: Probe,
    /// Everything measured, in order.
    pub probes: Vec<Probe>,
}

/// `p`'s generation speed as a share of `reference`'s, per kind of text (or over
/// all of them if they weren't measured apart): the ratio of their times per
/// decoding step. Tokens per second would also count how many drafted tokens each
/// run happened to accept, which differs between two greedy runs once the
/// arithmetic changes a little and their texts part ways (on Qwen3.8 27B, JSON
/// went from 3.3 tokens per step to 2.7 or 3.4); weights in RAM only change the
/// time per step (30 ms per step at full speed for code, prose and JSON alike).
fn gen_shares(reference: &Probe, p: &Probe) -> Vec<f64> {
    if reference.gen_kinds.is_empty() || reference.gen_kinds.len() != p.gen_kinds.len() {
        return vec![p.gen_tps / reference.gen_tps];
    }
    reference.gen_kinds.iter().zip(&p.gen_kinds).map(|(full, now)| full.ms_per_step() / now.ms_per_step()).collect()
}

/// The share of full speed `p` keeps for the kind of text that keeps the least.
fn gen_share(reference: &Probe, p: &Probe) -> f64 {
    gen_shares(reference, p).into_iter().fold(f64::INFINITY, f64::min)
}

/// Whether `p` generates every kind of text, and reads prompts, at
/// [`SPEED_FLOOR`] of `reference`'s speed or more.
fn keeps_floor(reference: &Probe, p: &Probe) -> bool {
    gen_shares(reference, p).iter().all(|s| *s >= SPEED_FLOOR) && p.prompt_tps >= SPEED_FLOOR * reference.prompt_tps
}

/// Whether `p` reached the trained context.
fn at_max(p: &Probe, n_ctx_train: Option<u64>) -> bool {
    n_ctx_train.is_some_and(|t| p.n_ctx >= t)
}

/// How many units to try after the reference and a first probe at `p1`: the time
/// per token grows linearly with the bytes in RAM, so the speed floor is reached
/// at a predictable number of bytes; and if the context grows towards the trained
/// one, no more than reach it.
pub fn predict(units: &Units, reference: &Probe, p1: &Probe, n_ctx_train: Option<u64>) -> usize {
    let n = units.list.len();
    let m1 = units.mib(p1.units);
    if m1 <= 0.0 {
        return p1.units;
    }
    // Seconds per token (or per prompt token) added per MiB in RAM, and the MiB
    // that would take each speed to the floor.
    let budget = |full: f64, now: f64| {
        let per_mib = (1.0 / now - 1.0 / full) / m1;
        if per_mib > 0.0 { (1.0 / SPEED_FLOOR - 1.0) / full / per_mib } else { f64::INFINITY }
    };
    // Generation by time per step (see `gen_shares`); the kind of text that lost
    // the most sets the limit.
    let gen_mib = if reference.gen_kinds.len() == p1.gen_kinds.len() && !p1.gen_kinds.is_empty() {
        reference
            .gen_kinds
            .iter()
            .zip(&p1.gen_kinds)
            .map(|(f, n)| budget(1.0 / f.ms_per_step(), 1.0 / n.ms_per_step()))
            .fold(f64::INFINITY, f64::min)
    } else {
        budget(reference.gen_tps, p1.gen_tps)
    };
    let speed_mib = gen_mib.min(budget(reference.prompt_tps, p1.prompt_tps));
    let k_speed = (0..=n).take_while(|&k| units.mib(k) <= speed_mib).last().unwrap_or(0);
    let k_ctx = match n_ctx_train {
        Some(t) if p1.n_ctx > reference.n_ctx => {
            let per_mib = (p1.n_ctx - reference.n_ctx) as f64 / m1;
            let need = t.saturating_sub(reference.n_ctx) as f64 / per_mib;
            (0..=n).find(|&k| units.mib(k) >= need).unwrap_or(n)
        }
        _ => n,
    };
    k_speed.min(k_ctx)
}

/// Find how many units to keep in RAM: the most that keep the speed floor, or the
/// fewest that reach the trained context. `trial(k)` starts llama-server with the
/// first `k` units in RAM and measures it.
pub async fn search<F, Fut>(units: &Units, n_ctx_train: Option<u64>, mut trial: F, say: &(dyn Fn(String) + Sync)) -> Result<Search>
where
    F: FnMut(usize) -> Fut,
    Fut: Future<Output = Result<Trial>>,
{
    let n = units.list.len();
    let mut tried: BTreeMap<usize, Trial> = BTreeMap::new();
    let mut order: Vec<usize> = Vec::new();
    let mut run = async |k: usize, tried: &mut BTreeMap<usize, Trial>, order: &mut Vec<usize>| -> Result<Trial> {
        let t = trial(k).await?;
        tried.insert(k, t.clone());
        order.push(k);
        Ok(t)
    };
    let reference = match run(0, &mut tried, &mut order).await? {
        Trial::Measured(p) => p,
        Trial::NoFit(why) => bail!("llama-server didn't start with the model's own settings: {why}"),
    };
    let done = |chosen: Probe, tried: &BTreeMap<usize, Trial>, order: &[usize], reference: &Probe| Search {
        reference: reference.clone(),
        chosen,
        probes: order
            .iter()
            .filter_map(|k| match tried.get(k) {
                Some(Trial::Measured(p)) => Some(p.clone()),
                _ => None,
            })
            .collect(),
    };
    if n == 0 || at_max(&reference, n_ctx_train) {
        say(if n == 0 {
            "No weights of this model can move to system RAM.".into()
        } else {
            "The whole trained context fits with every weight on the GPU.".into()
        });
        return Ok(done(reference.clone(), &tried, &order, &reference));
    }

    // A first probe with two layers in RAM shows the cost per byte. If the model
    // doesn't fit that way (MoE models llama.cpp itself spread over RAM), double
    // until it does.
    let mut k = units.whole_layers(2);
    let p1 = loop {
        match run(k, &mut tried, &mut order).await? {
            Trial::Measured(p) => break p,
            Trial::NoFit(_) if k < n => k = (k * 2).min(n),
            Trial::NoFit(why) => bail!("llama-server didn't start even with {n} layers' weights in RAM: {why}"),
        }
    };
    let k = predict(units, &reference, &p1, n_ctx_train).clamp(1, n);
    say(format!("Predicted: {} in RAM.", units.describe(k)));

    // Find the edge: with `lower(k)` (too slow, or the trained context reached
    // already, so fewer units would do), the first k where it holds. Below the
    // edge lie configurations with room to grow (and those that didn't fit), above
    // it ones that cost too much or more than needed. Tried first: the prediction,
    // then its neighbour on the far side (usually the edge). After that, while the
    // edge is where speed runs out, each probe predicts it again from the latest one
    // (closer to the edge, so more exact: the time per step is linear in the
    // bytes); otherwise, or when that falls outside what is left, the middle is
    // tried (a context that tops out at the trained one says little about where).
    let lower = |t: &Trial| match t {
        Trial::Measured(p) => !keeps_floor(&reference, p) || at_max(p, n_ctx_train),
        Trial::NoFit(_) => false,
    };
    let (mut lo, mut hi) = (0, n + 1);
    for (j, t) in &tried {
        if lower(t) { hi = hi.min(*j) } else { lo = lo.max(*j) }
    }
    let first = k;
    let mut latest: Option<Probe> = None;
    let mut probed_first = false;
    while hi - lo > 1 && order.len() < MAX_PROBES {
        let inside = |j: usize| j > lo && j < hi && !tried.contains_key(&j);
        let speed_edge = matches!(tried.get(&hi), Some(Trial::Measured(p)) if !keeps_floor(&reference, p));
        let again = latest.as_ref().filter(|_| speed_edge).map(|p| predict(units, &reference, p, None));
        let next = if latest.is_none() && inside(first) {
            probed_first = true;
            first
        } else if probed_first && latest.as_ref().is_some_and(|p| p.units == first) {
            // The neighbour on the far side of the prediction.
            let j = if lower(&tried[&first]) { first - 1 } else { first + 1 };
            if inside(j) { j } else { (lo + hi) / 2 }
        } else {
            match again {
                Some(j) if inside(j) => j,
                _ => (lo + hi) / 2,
            }
        };
        let t = run(next, &mut tried, &mut order).await?;
        if lower(&t) { hi = next } else { lo = next }
        latest = match t {
            Trial::Measured(p) => Some(p),
            Trial::NoFit(_) => Some(Probe { units: next, n_ctx: 0, gen_tps: 0.0, prompt_tps: 0.0, gen_kinds: Vec::new(), accept: None, free_mib: None }),
        };
    }

    let measured: Vec<&Probe> = order
        .iter()
        .filter_map(|k| match tried.get(k) {
            Some(Trial::Measured(p)) => Some(p),
            _ => None,
        })
        .collect();
    let good: Vec<&Probe> = measured.into_iter().filter(|p| keeps_floor(&reference, p)).collect();
    let chosen = match good.iter().filter(|p| at_max(p, n_ctx_train)).min_by_key(|p| p.units) {
        Some(p) => (*p).clone(),
        None => good.iter().max_by_key(|p| p.units).map(|p| (*p).clone()).unwrap_or_else(|| reference.clone()),
    };
    Ok(done(chosen, &tried, &order, &reference))
}

/// Progress of a tuning, for the UI and the CLI.
pub type Say<'a> = &'a (dyn Fn(String) + Sync);

/// Tune `spec`'s model: measure it with every weight on the GPU, then with some
/// layers' weights in RAM, and return the settings that keep the most context at
/// [`SPEED_FLOOR`]. Each probe starts llama-server, so the GPU must be free (see
/// `ServerHandle::lock_gpu`); its output goes to `logs`.
pub async fn tune(spec: &ServerSpec, logs: Logs, cancel: &CancellationToken, say: Say<'_>) -> Result<Tuning> {
    let extra = split_args(&spec.extra_args)?;
    if extra.iter().any(|a| a == "-c" || a == "--ctx-size" || a.starts_with("--ctx-size=")) {
        bail!("The extra arguments fix the context size (-c). Remove it to auto-tune.");
    }
    say("Reading the model's layout".into());
    let path = spec.model.clone();
    let layout = tokio::task::spawn_blocking(move || crate::models::gguf::layout(&path))
        .await?
        .context("reading the model's tensors")?;
    let units = units(&layout);
    // The tuner's own -fitt only when the extra arguments set none, and not with the
    // vision projector on the GPU: llama-server adds the projector's worst case to
    // the target, so the VRAM left after a text-only benchmark says nothing about it.
    let manage_margin = !extra.iter().any(|a| a == "-fitt" || a == "--fit-target" || a.starts_with("--fit-target="))
        && (spec.mmproj.is_none() || spec.mmproj_on_cpu);
    let base = ServerSpec {
        ctx_size: 0,
        cpu_tensors: None,
        fit_target_mib: manage_margin.then_some(PROBE_FIT_TARGET),
        ..spec.clone()
    };
    // Full speed, once measured: later probes are reported against it.
    let reference = std::sync::OnceLock::<Probe>::new();
    let trial = |k: usize, fit: Option<u32>| {
        let mut s = ServerSpec { cpu_tensors: units.pattern(k), ..base.clone() };
        if fit.is_some() {
            s.fit_target_mib = fit;
        }
        let (logs, units, reference) = (logs.clone(), &units, &reference);
        async move {
            say(if k == 0 {
                "Measuring full speed: every weight on the GPU".to_string()
            } else {
                format!("Trying {} in RAM", units.describe(k))
            });
            let t = probe(&s, k, logs, cancel, say).await?;
            if let Trial::Measured(p) = &t {
                if std::env::var_os("LLAMA_CODE_TUNE_TRACE").is_some() {
                    for (k, v) in SAMPLES.iter().zip(&p.gen_kinds) {
                        say(format!(
                            "    {k}: {:.1} tokens/s, {:.0} steps of {:.2} ms checking {:.2} tokens, making {:.2}",
                            v.tps(),
                            v.steps(),
                            v.ms_per_step(),
                            v.batch(),
                            v.tokens / v.steps()
                        ));
                    }
                }
                let free = p.free_mib.map(|f| format!(", {f} MiB of VRAM free")).unwrap_or_default();
                say(match reference.get() {
                    None => format!(
                        "  {} tokens of context, generating {:.1} tokens/s, reading {:.0} tokens/s{free}",
                        p.n_ctx, p.gen_tps, p.prompt_tps
                    ),
                    Some(r) => format!(
                        "  {} tokens of context, generating at {:.0}% of full speed, reading at {:.0}%{free}",
                        p.n_ctx,
                        (gen_share(r, p) * 100.0).floor(),
                        (p.prompt_tps / r.prompt_tps * 100.0).floor()
                    ),
                });
                let _ = reference.set(p.clone());
            }
            Ok(t)
        }
    };
    let found = search(&units, layout.context_length, |k| trial(k, None), say).await?;
    let mut chosen = found.chosen.clone();
    let mut chosen_fit = None;
    if manage_margin
        && let Some(free) = chosen.free_mib
    {
        let target = fit_target(free);
        if target.abs_diff(PROBE_FIT_TARGET) >= 64 {
            say(format!("Leaving {target} MiB of VRAM to --fit instead of {PROBE_FIT_TARGET}, to keep {RESERVE_MIB} MiB free"));
            if let Trial::Measured(p) = trial(chosen.units, Some(target)).await?
                && p.free_mib.is_some_and(|f| f >= RESERVE_MIB / 2)
                && keeps_floor(&found.reference, &p)
            {
                chosen = p;
                chosen_fit = Some(target);
            }
        } else {
            chosen_fit = Some(PROBE_FIT_TARGET);
        }
    }
    let k = chosen.units;
    Ok(Tuning {
        cpu_tensors: units.pattern(k),
        cpu_layers: units.layers(k),
        cpu_mib: units.mib(k).round() as u64,
        fit_target_mib: chosen_fit,
        n_ctx: chosen.n_ctx,
        // Speed at full speed's acceptance (see `gen_shares`).
        gen_tps: round1(found.reference.gen_tps * gen_share(&found.reference, &chosen).min(1.0)),
        prompt_tps: round1(chosen.prompt_tps),
        full_n_ctx: found.reference.n_ctx,
        full_gen_tps: round1(found.reference.gen_tps),
        full_prompt_tps: round1(found.reference.prompt_tps),
        gen_shares: gen_shares(&found.reference, &chosen).iter().map(|s| (s * 1000.0).floor() / 1000.0).collect(),
        max_ctx: at_max(&chosen, layout.context_length),
        tuned_at: chrono::Local::now().to_rfc3339_opts(chrono::SecondsFormat::Secs, false),
        llama_cpp: super::build::installed_sha(),
        // Filled in by `Config::set_tuning`, which knows the settings.
        settings: String::new(),
    })
}

/// The `-fitt` that leaves [`RESERVE_MIB`] free at peak use, given what was free
/// after a probe with [`PROBE_FIT_TARGET`]: the difference went to buffers `--fit`
/// doesn't plan for. In steps of 64 MiB, rounded up.
fn fit_target(free_mib: u64) -> u32 {
    let unplanned = (PROBE_FIT_TARGET as u64).saturating_sub(free_mib);
    ((unplanned + RESERVE_MIB).div_ceil(64) * 64) as u32
}

fn round1(x: f64) -> f64 {
    (x * 10.0).round() / 10.0
}

/// Start llama-server for `spec`, measure it, stop it.
async fn probe(spec: &ServerSpec, units: usize, logs: Logs, cancel: &CancellationToken, say: Say<'_>) -> Result<Trial> {
    logs.lock().unwrap().clear();
    let server = match Server::start(spec, None, logs.clone(), cancel, |s| {
        if s.starts_with("Loading") {
            say(format!("  {s}"));
        }
    })
    .await
    {
        Ok(s) => s,
        Err(e) if is_cancelled(&e) => return Err(e),
        Err(e) => return Ok(Trial::NoFit(format!("{e:#}"))),
    };
    let base = server.base_url();
    let n_ctx = server.n_ctx.unwrap_or(0);
    let measured = tokio::select! {
        r = measure(&base, n_ctx) => r,
        _ = cancel.cancelled() => Err(anyhow::Error::new(super::server::Cancelled)),
    };
    // VRAM after the requests: CUDA's pool has grown to what they need by then.
    let free_mib = gpu_free_mib().await;
    server.stop().await;
    let m = measured?;
    Ok(Trial::Measured(Probe {
        units,
        n_ctx,
        gen_tps: m.gen_tps,
        prompt_tps: m.prompt_tps,
        gen_kinds: m.gen_kinds,
        accept: m.accept,
        free_mib,
    }))
}

/// What [`measure`] measured.
struct Measured {
    gen_tps: f64,
    gen_kinds: Vec<GenRun>,
    prompt_tps: f64,
    accept: Option<f64>,
}

/// Generation speed on each of the [`SAMPLES`] (greedy, so every probe makes the
/// same tokens unless the arithmetic differs), prompt speed (the better of two
/// reads, as the first can include warm-up; one if it took over 15 s), and the
/// draft acceptance.
async fn measure(base: &str, n_ctx: u64) -> Result<Measured> {
    let client = reqwest::Client::new();
    let post = async |path: &str, body: Value| -> Result<Value> {
        let resp = client
            .post(format!("{base}{path}"))
            .json(&body)
            .timeout(Duration::from_secs(600))
            .send()
            .await?;
        let status = resp.status();
        let v: Value = resp.json().await.unwrap_or_default();
        if !status.is_success() {
            bail!("{path}: {status} {}", v.pointer("/error/message").and_then(|m| m.as_str()).unwrap_or(""));
        }
        Ok(v)
    };
    let tokenize = async |text: &str| -> Result<Vec<Value>> {
        let t = post("/tokenize", json!({ "content": text }))
            .await?
            .get("tokens")
            .and_then(|t| t.as_array())
            .cloned()
            .unwrap_or_default();
        if t.is_empty() {
            bail!("/tokenize returned no tokens");
        }
        Ok(t)
    };
    let corpus = tokenize(CORPUS).await?;
    let pp_n = PP_TOKENS.min(n_ctx as usize / 2).max(256);
    let tokens: Vec<Value> = corpus.iter().cycle().take(pp_n).cloned().collect();
    let num = |t: &Value, k: &str| t.get(k).and_then(|v| v.as_f64()).unwrap_or(0.0);

    let (mut gen_n, mut gen_ms, mut drafted, mut accepted) = (0.0, 0.0, 0.0, 0.0);
    let mut kinds = Vec::new();
    for kind in SAMPLES {
        // A window from the middle of the text (all of it if it's short).
        let t = tokenize(&sample_text(kind)).await?;
        let start = t.len().saturating_sub(GEN_PROMPT) / 2;
        let prompt = &t[start..(start + GEN_PROMPT).min(t.len())];
        let r = post(
            "/completion",
            json!({
                "prompt": prompt,
                "n_predict": GEN_TOKENS,
                "temperature": 0.0,
                "ignore_eos": true,
                "cache_prompt": false,
            }),
        )
        .await?;
        let t = r.get("timings").cloned().unwrap_or_default();
        let run = GenRun {
            tokens: num(&t, "predicted_n"),
            ms: num(&t, "predicted_ms"),
            drafted: num(&t, "draft_n"),
            accepted: num(&t, "draft_n_accepted"),
        };
        if run.ms <= 0.0 {
            bail!("llama-server reported no timings");
        }
        kinds.push(run);
        gen_n += run.tokens;
        gen_ms += run.ms;
        drafted += run.drafted;
        accepted += run.accepted;
    }
    let mut prompt_tps: f64 = 0.0;
    for i in 0..2 {
        // A second read only when the first was quick: with weights in RAM a slow
        // model's first read takes long enough that warm-up doesn't matter.
        if i == 1 && prompt_tps > 0.0 && pp_n as f64 / prompt_tps > 15.0 {
            break;
        }
        let r = post(
            "/completion",
            json!({ "prompt": tokens[..pp_n], "n_predict": 1, "cache_prompt": false }),
        )
        .await?;
        let t = r.get("timings").cloned().unwrap_or_default();
        let (n, ms) = (num(&t, "prompt_n"), num(&t, "prompt_ms"));
        if ms > 0.0 {
            prompt_tps = prompt_tps.max(n * 1000.0 / ms);
        }
    }
    if gen_ms <= 0.0 || prompt_tps <= 0.0 {
        bail!("llama-server reported no timings");
    }
    Ok(Measured { gen_tps: gen_n * 1000.0 / gen_ms, gen_kinds: kinds, prompt_tps, accept: (drafted > 0.0).then(|| accepted / drafted) })
}

/// Free VRAM in MiB, the least over the GPUs (NVIDIA only).
async fn gpu_free_mib() -> Option<u64> {
    let out = tokio::process::Command::new("nvidia-smi")
        .args(["--query-gpu=memory.free", "--format=csv,noheader,nounits"])
        .output()
        .await
        .ok()?;
    String::from_utf8_lossy(&out.stdout)
        .lines()
        .filter_map(|l| l.trim().parse::<u64>().ok())
        .min()
}

/// Measure `spec`'s model with the first `ks` units in RAM, each in turn, without
/// searching (`llama_code tune --probe`, for looking into a tuning).
pub async fn probe_units(spec: &ServerSpec, ks: &[usize], cancel: &CancellationToken, say: Say<'_>) -> Result<Vec<Trial>> {
    let path = spec.model.clone();
    let layout = tokio::task::spawn_blocking(move || crate::models::gguf::layout(&path)).await??;
    let units = units(&layout);
    let mut out = Vec::new();
    for &k in ks {
        let k = k.min(units.list.len());
        say(format!("{k} units: {}", if k == 0 { "every weight on the GPU".into() } else { units.describe(k) }));
        let s = ServerSpec { ctx_size: 0, cpu_tensors: units.pattern(k), fit_target_mib: None, ..spec.clone() };
        let t = probe(&s, k, Default::default(), cancel, say).await?;
        if let Trial::Measured(p) = &t {
            say(format!("  {} tokens of context, generating {:.1} tokens/s, reading {:.0} tokens/s", p.n_ctx, p.gen_tps, p.prompt_tps));
            for (kind, v) in SAMPLES.iter().zip(&p.gen_kinds) {
                say(format!(
                    "    {kind}: {:.1} tokens/s, {:.0} steps of {:.2} ms checking {:.2} tokens, making {:.2}",
                    v.tps(),
                    v.steps(),
                    v.ms_per_step(),
                    v.batch(),
                    v.tokens / v.steps()
                ));
            }
        }
        out.push(t);
    }
    Ok(out)
}

/// One line on what a tuning does and costs, for Settings and the CLI.
pub fn summary(t: &Tuning) -> String {
    let pct = |a: f64, b: f64| if b > 0.0 { (a / b * 100.0).round() as u64 } else { 0 };
    let tokens = |n: u64| crate::agent::thousands(n);
    if t.cpu_layers.is_empty() {
        return format!(
            "Every weight stays on the GPU: {} tokens of context{}, generating {:.1} tokens/s.",
            tokens(t.n_ctx),
            if t.max_ctx { " (the model's maximum)" } else { "" },
            t.gen_tps
        );
    }
    let gain = pct(t.n_ctx as f64, t.full_n_ctx as f64).saturating_sub(100);
    let what = if t.cpu_tensors.as_deref().is_some_and(|p| p.contains("exps")) { "expert" } else { "FFN" };
    // The kind of text that keeps the least of full speed, if measured apart.
    let share = match t.gen_shares.iter().cloned().reduce(f64::min) {
        Some(s) => (s * 100.0).floor() as u64,
        None => pct(t.gen_tps, t.full_gen_tps),
    };
    let shares = format!("{share}% of {:.1}", t.full_gen_tps);
    format!(
        "{} tokens of context instead of {} (+{gain}%){}. Generating {:.1} tokens/s ({shares}), reading prompts at {:.0} tokens/s ({}%). {} MiB of {what} weights, from {} layer{}, stay in system RAM.",
        tokens(t.n_ctx),
        tokens(t.full_n_ctx),
        if t.max_ctx { ", the model's maximum" } else { "" },
        t.gen_tps,
        t.prompt_tps,
        pct(t.prompt_tps, t.full_prompt_tps),
        t.cpu_mib,
        t.cpu_layers.len(),
        if t.cpu_layers.len() == 1 { "" } else { "s" },
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::models::gguf::Tensor;

    fn t(name: &str, mib: u64) -> Tensor {
        Tensor { name: name.into(), bytes: mib << 20 }
    }

    /// A hybrid model like Qwen3.8: layers 0-3 with FFN weights of different sizes,
    /// attention tensors, and an MTP layer 4 with the largest FFN.
    fn dense() -> Layout {
        let mut tensors = vec![t("token_embd.weight", 300), t("output.weight", 600)];
        for (l, (up, gate, down)) in [(10, 10, 12), (30, 30, 36), (20, 20, 24), (30, 30, 36), (70, 70, 70)].into_iter().enumerate() {
            tensors.push(t(&format!("blk.{l}.attn_qkv.weight"), 20));
            tensors.push(t(&format!("blk.{l}.ffn_up.weight"), up));
            tensors.push(t(&format!("blk.{l}.ffn_gate.weight"), gate));
            tensors.push(t(&format!("blk.{l}.ffn_down.weight"), down));
        }
        Layout { block_count: 5, nextn_layers: 1, experts: 0, context_length: Some(262_144), tensors }
    }

    fn names(u: &Units) -> Vec<String> {
        u.list.iter().map(|u| format!("{}.{}", u.layer, u.part)).collect()
    }

    /// Which of `names` the `-ot` value sends to the CPU, matched the way llama.cpp
    /// does (regex_search, entries split at commas).
    fn matched(ot: &str, names: &[&str]) -> Vec<String> {
        let res: Vec<regex::Regex> = ot
            .split(',')
            .map(|e| regex::Regex::new(e.strip_suffix("=CPU").unwrap()).unwrap())
            .collect();
        names.iter().filter(|n| res.iter().any(|r| r.is_match(n))).map(|n| n.to_string()).collect()
    }

    #[test]
    fn units_go_layer_by_layer_largest_first_without_mtp_layers() {
        let u = units(&dense());
        assert_eq!(u.kind, UnitKind::Ffn);
        // Layers 1 and 3 tie (96 MiB): lower index first. The MTP layer 4 is left out.
        assert_eq!(
            names(&u),
            ["1.down", "1.gate", "1.up", "3.down", "3.gate", "3.up", "2.down", "2.gate", "2.up", "0.down", "0.gate", "0.up"]
        );
        assert_eq!(u.whole_layers(2), 6);
        assert_eq!(u.whole_layers(9), 12);
        assert_eq!(u.mib(4), 132.0);
        assert_eq!(u.describe(6), "2 layers' FFN weights (192 MiB)");
        assert_eq!(u.describe(4), "1 layer's FFN weights and part of 1 more (132 MiB)");
        assert_eq!(u.describe(1), "part of 1 layer's FFN weights (36 MiB)");
    }

    #[test]
    fn patterns_match_exactly_the_tensors_in_ram() {
        let u = units(&dense());
        assert_eq!(u.pattern(0), None);
        let all: Vec<String> = dense().tensors.iter().map(|t| t.name.clone()).collect();
        let mut more: Vec<&str> = all.iter().map(|s| s.as_str()).collect();
        // Blocks whose numbers start like the tuned ones must not match.
        more.extend(["blk.13.ffn_up.weight", "blk.31.ffn_down.weight", "blk.1.ffn_up.bias"]);
        let ot = u.pattern(4).unwrap();
        assert_eq!(ot, r"blk\.(1)\.ffn_(up|gate|gate_up|down)\.=CPU,blk\.(3)\.ffn_(down)\.=CPU");
        assert_eq!(
            matched(&ot, &more),
            ["blk.1.ffn_up.weight", "blk.1.ffn_gate.weight", "blk.1.ffn_down.weight", "blk.3.ffn_down.weight", "blk.1.ffn_up.bias"]
        );
        // Whole layers share one entry; a partial one gets its own.
        let ot = u.pattern(8).unwrap();
        assert_eq!(ot, r"blk\.(1|3)\.ffn_(up|gate|gate_up|down)\.=CPU,blk\.(2)\.ffn_(down|gate)\.=CPU");
        assert_eq!(matched(&ot, &more).len(), 9, "8 weights and the bias of one");
        assert_eq!(u.layers(8), [1, 2, 3]);
    }

    #[test]
    fn moe_models_move_expert_tensors() {
        let layout = Layout {
            block_count: 2,
            experts: 128,
            tensors: vec![
                t("blk.0.ffn_gate_up_exps.weight", 400),
                t("blk.0.ffn_down_exps.weight", 200),
                t("blk.0.ffn_down_shexp.weight", 5),
                t("blk.0.ffn_gate_inp.weight", 1),
                t("blk.1.ffn_up_exps.weight", 200),
                t("blk.1.ffn_gate_exps.weight", 200),
                t("blk.1.ffn_down_exps.weight", 200),
            ],
            ..Default::default()
        };
        let u = units(&layout);
        assert_eq!(u.kind, UnitKind::Experts);
        assert_eq!(names(&u), ["0.gate_up", "0.down", "1.down", "1.gate", "1.up"]);
        let ot = u.pattern(5).unwrap();
        assert_eq!(ot, r"blk\.(0|1)\.ffn_(up|gate|gate_up|down)_(ch|)exps=CPU");
        let names: Vec<&str> = layout.tensors.iter().map(|t| t.name.as_str()).collect();
        assert_eq!(matched(&ot, &names).len(), 5, "shared experts and the router stay on the GPU");
        assert_eq!(matched(&u.pattern(1).unwrap(), &names), ["blk.0.ffn_gate_up_exps.weight"]);
        assert!(u.describe(2).starts_with("1 layer's expert weights"));
    }

    fn probe(units: usize, n_ctx: u64, gen_tps: f64, prompt_tps: f64) -> Probe {
        Probe { units, n_ctx, gen_tps, prompt_tps, gen_kinds: Vec::new(), accept: None, free_mib: None }
    }

    /// A machine where each MiB in RAM adds `gen_ms`/`pp_ms` milliseconds per
    /// 1000 tokens and frees room for `ctx_per_mib` tokens.
    fn machine(units: &Units, k: usize, gen_ms: f64, pp_ms: f64, ctx_per_mib: f64, max: u64) -> Probe {
        let m = units.mib(k);
        let tg = 1000.0 / (10.0 + gen_ms * m / 1000.0);
        let pp = 1000.0 / (0.5 + pp_ms * m / 1000.0);
        probe(k, (50_000.0 + ctx_per_mib * m).min(max as f64) as u64, tg, pp)
    }

    async fn run_search(units: &Units, max: u64, f: impl Fn(usize) -> Trial) -> (Search, Vec<usize>) {
        let seen = std::sync::Mutex::new(Vec::new());
        let s = search(
            units,
            Some(max),
            |k| {
                seen.lock().unwrap().push(k);
                let t = f(k);
                async move { Ok(t) }
            },
            &|_| {},
        )
        .await
        .unwrap();
        (s, seen.into_inner().unwrap())
    }

    #[tokio::test]
    async fn search_finds_the_most_weight_that_keeps_half_speed() {
        let u = units(&dense());
        // 10 ms per token at full speed, +20 ms per GiB: half speed at 512 MiB, more
        // than all 4 layers (324 MiB) hold. With +40 ms per GiB, at 256 MiB.
        let (s, tried) = run_search(&u, 262_144, |k| Trial::Measured(machine(&u, k, 40.0 * 1000.0 / 1024.0, 0.0, 30.0, 262_144))).await;
        assert_eq!(s.reference.units, 0);
        // 6 units (two layers) first; the prediction (the most units within 256 MiB:
        // 9, three layers, 252 MiB) keeps half speed, the next one doesn't.
        assert_eq!(tried, [0, 6, 9, 10]);
        assert_eq!(s.chosen.units, 9);
        assert!(s.chosen.gen_tps >= 0.5 * s.reference.gen_tps);
        assert_eq!(s.probes.len(), 4);

        // Prompt speed can be what limits: +2 ms per GiB on 0.5 ms per token.
        let (s, _) = run_search(&u, 262_144, |k| Trial::Measured(machine(&u, k, 1.0, 2.0 * 1000.0 / 1024.0, 30.0, 262_144))).await;
        assert_eq!(u.mib(s.chosen.units).min(256.0), u.mib(s.chosen.units));
        assert!(u.mib(s.chosen.units + 1) > 256.0);
    }

    #[tokio::test]
    async fn search_stops_at_the_trained_context_with_the_fewest_units() {
        let u = units(&dense());
        // Cheap offload, but the context tops out at 56,000 (200 MiB at 30 tokens/MiB).
        let (s, tried) = run_search(&u, 56_000, |k| Trial::Measured(machine(&u, k, 1.0, 0.0, 30.0, 56_000))).await;
        assert_eq!(s.chosen.n_ctx, 56_000);
        assert!(u.mib(s.chosen.units) >= 200.0 && u.mib(s.chosen.units - 1) < 200.0, "{tried:?}");
        // Reached already with every weight on the GPU: nothing else is tried.
        let (s, tried) = run_search(&u, 40_000, |k| Trial::Measured(machine(&u, k, 1.0, 0.0, 30.0, 40_000))).await;
        assert_eq!((s.chosen.units, tried), (0, vec![0]));
    }

    #[tokio::test]
    async fn search_steps_down_from_a_prediction_that_is_too_slow_and_up_past_no_fit() {
        let u = units(&dense());
        // Linear up to 2 layers, then each unit costs three times as much: the
        // prediction from the first probe overshoots and the walk comes back down.
        let costly = |k: usize| {
            let extra = u.mib(k) + 2.0 * (u.mib(k) - u.mib(6)).max(0.0);
            let tg = 1000.0 / (10.0 + 0.04 * extra);
            Trial::Measured(probe(k, 50_000 + k as u64 * 1000, tg, 2000.0))
        };
        let (s, tried) = run_search(&u, 262_144, costly).await;
        let ok = |k: usize| matches!(costly(k), Trial::Measured(p) if p.gen_tps >= 50.0);
        assert!(ok(s.chosen.units) && !ok(s.chosen.units + 1), "{tried:?}");
        assert_eq!(tried, [0, 6, 8, 7], "the prediction, then its neighbour");
        // Six times the cost past two layers: the prediction overshoots by several
        // units, and predicting again from the latest probe finds the edge.
        let harsh = |k: usize| {
            let extra = u.mib(k) + 5.0 * (u.mib(k) - u.mib(6)).max(0.0);
            Trial::Measured(probe(k, 50_000 + k as u64 * 1000, 1000.0 / (10.0 + 0.04 * extra), 2000.0))
        };
        let (s, tried) = run_search(&u, 262_144, harsh).await;
        let ok = |k: usize| matches!(harsh(k), Trial::Measured(p) if p.gen_tps >= 50.0);
        assert!(ok(s.chosen.units) && !ok(s.chosen.units + 1), "{tried:?}");
        assert!(tried.len() <= 6, "{tried:?}");
        assert!(tried.len() <= MAX_PROBES);

        // Doesn't start with fewer than 8 units in RAM (a model llama.cpp spread
        // over RAM itself): the first probe doubles until it does.
        let (s, tried) = run_search(&u, 262_144, |k| {
            if (1..8).contains(&k) { Trial::NoFit("out of memory".into()) } else { Trial::Measured(machine(&u, k, 1.0, 0.0, 30.0, 262_144)) }
        })
        .await;
        assert_eq!(&tried[..3], [0, 6, 12]);
        assert_eq!(s.chosen.units, 12);
    }

    #[test]
    fn fit_target_keeps_the_reserve_free() {
        // Qwen3.8 27B: ~307 MiB beyond --fit's plan, so 717 of 1024 free.
        assert_eq!(fit_target(717), 704);
        // Little left: more margin. Nothing taken: the reserve alone.
        assert_eq!(fit_target(200), 1216);
        assert_eq!(fit_target(1024), 384);
        assert_eq!(fit_target(5000), 384);
    }

    /// A llama-server stand-in: context and speeds depend on how many layers the
    /// `-ot` value names (each costs 18% of generation speed and frees room for
    /// 4,000 tokens); it logs its arguments next to itself.
    fn fake_server(dir: &std::path::Path) -> std::path::PathBuf {
        use std::os::unix::fs::PermissionsExt;
        let bin = dir.join("llama-server");
        std::fs::write(
            &bin,
            r#"#!/usr/bin/env python3
import sys, os, re, json, http.server
a = sys.argv[1:]
port = int(a[a.index('--port') + 1])
ot = a[a.index('-ot') + 1] if '-ot' in a else ''
layers = len(set(n for g in re.findall(r'blk\\\.\(([0-9|]+)\)', ot) for n in g.split('|')))
with open(os.path.join(os.path.dirname(os.path.abspath(sys.argv[0])), 'args.log'), 'a') as f:
    f.write(' '.join(a) + '\n')
tg, pp, n_ctx = 100 / (1 + 0.18 * layers), 2000 / (1 + 0.05 * layers), 50000 + 4000 * layers
class H(http.server.BaseHTTPRequestHandler):
    def log_message(self, *x): pass
    def reply(self, body):
        b = json.dumps(body).encode()
        self.send_response(200); self.send_header('Content-Length', str(len(b))); self.end_headers(); self.wfile.write(b)
    def do_GET(self):
        self.reply({'status': 'ok'} if self.path == '/health' else {'default_generation_settings': {'n_ctx': n_ctx}})
    def do_POST(self):
        req = json.loads(self.rfile.read(int(self.headers.get('Content-Length', 0))) or b'{}')
        if self.path == '/tokenize':
            return self.reply({'tokens': list(range(len(req['content']) // 4))})
        n = req['n_predict']
        if n == 1:
            t = {'prompt_n': len(req['prompt']), 'prompt_ms': len(req['prompt']) / pp * 1000, 'predicted_n': 1, 'predicted_ms': 1}
        else:
            t = {'prompt_n': len(req['prompt']), 'prompt_ms': 1, 'predicted_n': n, 'predicted_ms': n / tg * 1000, 'draft_n': n, 'draft_n_accepted': n * 3 // 4}
        self.reply({'content': '', 'timings': t})
http.server.ThreadingHTTPServer(('127.0.0.1', port), H).serve_forever()
"#,
        )
        .unwrap();
        std::fs::set_permissions(&bin, std::fs::Permissions::from_mode(0o755)).unwrap();
        bin
    }

    #[tokio::test]
    async fn tune_measures_real_servers_and_returns_their_settings() {
        let dir = tempfile::tempdir().unwrap();
        let model = dir.path().join("m.gguf");
        let mut tensors = Vec::new();
        let names: Vec<String> = (0..8)
            .flat_map(|l| ["up", "gate", "down"].map(|p| format!("blk.{l}.ffn_{p}.weight")))
            .collect();
        for n in &names {
            tensors.push((n.as_str(), 1u64 << 20));
        }
        crate::models::gguf::write_test_model(&model, "llama", 8, 0, 0, 131_072, &tensors);
        let slots = dir.path().join("slots");
        let spec = ServerSpec {
            binary: fake_server(dir.path()),
            model,
            ctx_size: 32_768,
            n_gpu_layers: -1,
            extra_args: format!("-fitt 700 --slot-save-path {}", slots.display()),
            mmproj: None,
            mmproj_on_cpu: false,
            image_min_tokens: None,
            image_max_tokens: None,
            mtp: false,
            kv_cache: Some("q8_0".into()),
            // An earlier tuning doesn't count as full speed.
            cpu_tensors: Some(r"blk\.(0)\.ffn_(up|gate|gate_up|down)\.=CPU".into()),
            fit_target_mib: None,
        };
        let said = std::sync::Mutex::new(Vec::new());
        let t = tune(&spec, Default::default(), &CancellationToken::new(), &|s| said.lock().unwrap().push(s))
            .await
            .unwrap();
        // 5 layers: 100 / 1.9 = 52.6 tokens/s; a 6th (even in part) is below 50.
        assert_eq!(t.cpu_layers.len(), 5, "{:#?}", said.lock().unwrap());
        assert_eq!((t.n_ctx, t.full_n_ctx), (70_000, 50_000));
        assert_eq!((t.gen_tps, t.full_gen_tps), (52.6, 100.0));
        assert_eq!(t.full_prompt_tps, 2000.0);
        assert_eq!(t.cpu_mib, 15);
        assert_eq!(t.fit_target_mib, None, "the extra arguments set -fitt");
        assert!(!t.max_ctx);
        let args = std::fs::read_to_string(dir.path().join("args.log")).unwrap();
        let runs: Vec<&str> = args.lines().collect();
        // The first run has no -ot; every run picks its own context and keeps the
        // user's arguments.
        assert!(!runs[0].contains("-ot"), "{}", runs[0]);
        assert!(runs.iter().all(|r| r.contains("-fitc 16384") && r.contains("-fitt 700") && !r.contains(" -c ")), "{args}");
        assert!(runs.iter().any(|r| r.contains(t.cpu_tensors.as_deref().unwrap())));
        assert!(runs.len() <= MAX_PROBES);
        let said = said.into_inner().unwrap();
        assert_eq!(said[..2], ["Reading the model's layout", "Measuring full speed: every weight on the GPU"]);
        assert!(said.iter().any(|l| l.contains("70000 tokens of context")), "{said:#?}");
        assert!(summary(&t).starts_with("70,000 tokens of context instead of 50,000 (+40%). Generating 52.6 tokens/s (52% of 100.0)"), "{}", summary(&t));

        // A context fixed in the extra arguments leaves nothing to tune.
        let fixed = ServerSpec { extra_args: "-c 8192".into(), ..spec };
        let e = tune(&fixed, Default::default(), &CancellationToken::new(), &|_| {}).await.unwrap_err();
        assert!(e.to_string().contains("-c"), "{e}");
    }

    #[tokio::test]
    async fn search_bisects_to_the_fewest_units_that_reach_the_trained_context() {
        // 20 equal MoE layers (3 expert tensors each). It doesn't start with fewer
        // than 30 tensors in RAM; from 40 on the trained context (262,144) fits,
        // and speed stays above the floor throughout.
        let tensors: Vec<Tensor> = (0..20)
            .flat_map(|l| ["up", "gate", "down"].map(|p| t(&format!("blk.{l}.ffn_{p}_exps.weight"), 100)))
            .collect();
        let u = units(&Layout { block_count: 20, experts: 64, tensors, ..Default::default() });
        let (s, tried) = run_search(&u, 262_144, |k| match k {
            0 => Trial::Measured(probe(0, 16_384, 30.0, 250.0)),
            1..30 => Trial::NoFit("out of memory".into()),
            _ => Trial::Measured(probe(k, (100_000 + (k as u64 - 30) * 17_000).min(262_144), 30.0 - k as f64 * 0.2, 240.0)),
        })
        .await;
        assert_eq!(s.chosen.units, 40, "{tried:?}");
        assert_eq!(s.chosen.n_ctx, 262_144);
        assert!(tried.len() <= MAX_PROBES, "{tried:?}");
    }

    #[test]
    fn prediction_is_linear_in_the_bytes_in_ram() {
        let u = units(&dense());
        let reference = probe(0, 50_000, 100.0, 2000.0);
        // Two layers (192 MiB) took generation to 80 tokens/s: 0.0025 s more per
        // token, 13 µs per MiB, so half speed at 768 MiB: everything.
        assert_eq!(predict(&u, &reference, &probe(6, 60_000, 80.0, 1900.0), None), 12);
        // At 50 tokens/s already: those two layers are the limit.
        assert_eq!(predict(&u, &reference, &probe(6, 60_000, 50.0, 1900.0), None), 6);
        // The context grows 52 tokens per MiB: 56,000 is reached at 115 MiB.
        assert_eq!(predict(&u, &reference, &probe(6, 60_000, 99.0, 2000.0), Some(56_000)), 4);
        // Per kind of text, the one that lost the most speed sets the limit, and each
        // must keep the floor however fast the others are.
        let tps = |v: &[f64]| v.iter().map(|t| GenRun { tokens: *t, ms: 1000.0, ..Default::default() }).collect::<Vec<_>>();
        let r = Probe { gen_kinds: tps(&[100.0, 100.0]), ..reference.clone() };
        let p = Probe { gen_kinds: tps(&[80.0, 50.0]), ..probe(6, 60_000, 65.0, 1900.0) };
        assert_eq!(predict(&u, &r, &p, None), 6);
        assert!(!keeps_floor(&r, &Probe { gen_kinds: tps(&[90.0, 49.0]), ..probe(3, 0, 70.0, 2000.0) }));
        assert!(keeps_floor(&r, &Probe { gen_kinds: tps(&[60.0, 50.0]), ..probe(3, 0, 55.0, 1000.0) }));
        assert!(!keeps_floor(&r, &Probe { gen_kinds: tps(&[60.0, 50.0]), ..probe(3, 0, 55.0, 999.0) }), "prompt speed too");
    }
}
