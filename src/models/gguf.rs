//! Minimal GGUF metadata reader (header key/values only; tensor data is never read).

use std::collections::HashMap;
use std::io::{BufReader, Read, Seek};
use std::path::Path;

use anyhow::{Result, bail};

#[derive(Debug, Clone, PartialEq)]
pub enum MetaValue {
    Int(i64),
    Float(f64),
    Bool(bool),
    Str(String),
    /// Arrays are skipped; only their length is kept.
    Array(u64),
}

impl MetaValue {
    pub fn as_f64(&self) -> Option<f64> {
        match self {
            MetaValue::Int(i) => Some(*i as f64),
            MetaValue::Float(f) => Some(*f),
            _ => None,
        }
    }
    pub fn as_str(&self) -> Option<&str> {
        match self {
            MetaValue::Str(s) => Some(s),
            _ => None,
        }
    }
}

fn read_u32(r: &mut impl Read) -> Result<u32> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b)?;
    Ok(u32::from_le_bytes(b))
}

fn read_u64(r: &mut impl Read) -> Result<u64> {
    let mut b = [0u8; 8];
    r.read_exact(&mut b)?;
    Ok(u64::from_le_bytes(b))
}

fn read_string(r: &mut impl Read, keep: bool) -> Result<String> {
    let len = read_u64(r)?;
    if len > 64 * 1024 * 1024 {
        bail!("implausible string length {len}");
    }
    if keep {
        let mut buf = vec![0u8; len as usize];
        r.read_exact(&mut buf)?;
        Ok(String::from_utf8_lossy(&buf).into_owned())
    } else {
        std::io::copy(&mut r.take(len), &mut std::io::sink())?;
        Ok(String::new())
    }
}

fn scalar_size(ty: u32) -> Option<u64> {
    Some(match ty {
        0 | 1 | 7 => 1,
        2 | 3 => 2,
        4..=6 => 4,
        10..=12 => 8,
        _ => return None,
    })
}

fn read_value(r: &mut impl Read, ty: u32) -> Result<MetaValue> {
    let mut b8 = [0u8; 8];
    Ok(match ty {
        0 => {
            r.read_exact(&mut b8[..1])?;
            MetaValue::Int(b8[0] as i64)
        }
        1 => {
            r.read_exact(&mut b8[..1])?;
            MetaValue::Int(b8[0] as i8 as i64)
        }
        2 => {
            r.read_exact(&mut b8[..2])?;
            MetaValue::Int(u16::from_le_bytes([b8[0], b8[1]]) as i64)
        }
        3 => {
            r.read_exact(&mut b8[..2])?;
            MetaValue::Int(i16::from_le_bytes([b8[0], b8[1]]) as i64)
        }
        4 => MetaValue::Int(read_u32(r)? as i64),
        5 => MetaValue::Int(read_u32(r)? as i32 as i64),
        6 => MetaValue::Float(f32::from_bits(read_u32(r)?) as f64),
        7 => {
            r.read_exact(&mut b8[..1])?;
            MetaValue::Bool(b8[0] != 0)
        }
        8 => MetaValue::Str(read_string(r, true)?),
        10 => MetaValue::Int(read_u64(r)? as i64),
        11 => MetaValue::Int(read_u64(r)? as i64),
        12 => MetaValue::Float(f64::from_bits(read_u64(r)?)),
        9 => {
            let elem = read_u32(r)?;
            let n = read_u64(r)?;
            match scalar_size(elem) {
                Some(sz) => {
                    let Some(len) = n.checked_mul(sz) else {
                        bail!("GGUF array too large ({n} elements)");
                    };
                    let skipped = std::io::copy(&mut r.take(len), &mut std::io::sink())?;
                    if skipped < len {
                        bail!("GGUF file ends inside an array");
                    }
                }
                None if elem == 8 => {
                    for _ in 0..n {
                        read_string(r, false)?;
                    }
                }
                None => bail!("unsupported nested array type {elem}"),
            }
            MetaValue::Array(n)
        }
        t => bail!("unknown GGUF value type {t}"),
    })
}

/// A tensor record of the header: its name and where its data starts, relative to
/// the data section.
struct TensorRecord {
    name: String,
    offset: u64,
}

/// What [`read_header`] reads.
struct Header {
    meta: HashMap<String, MetaValue>,
    tensors: Vec<TensorRecord>,
    /// File offset of the data section, if the whole tensor list was read.
    data_start: Option<u64>,
}

/// Metadata key/values and the tensor records that follow them in the header (a few
/// hundred short records, cheap to read). A header that ends inside the tensor list
/// yields the records read so far.
fn read_header(path: &Path) -> Result<Header> {
    let mut r = BufReader::with_capacity(1 << 20, std::fs::File::open(path)?);
    let mut magic = [0u8; 4];
    r.read_exact(&mut magic)?;
    if &magic != b"GGUF" {
        bail!("{} is not a GGUF file", path.display());
    }
    let version = read_u32(&mut r)?;
    if version < 2 {
        bail!("GGUF version {version} is not supported");
    }
    let n_tensors = read_u64(&mut r)?;
    let n_kv = read_u64(&mut r)?;
    let mut meta = HashMap::new();
    for _ in 0..n_kv {
        let key = read_string(&mut r, true)?;
        let ty = read_u32(&mut r)?;
        meta.insert(key, read_value(&mut r, ty)?);
    }
    let mut tensors = Vec::new();
    let mut complete = true;
    let read_info = |r: &mut BufReader<std::fs::File>| -> Result<TensorRecord> {
        let name = read_string(r, true)?;
        let n_dims = read_u32(r)?;
        if n_dims > 8 {
            bail!("implausible tensor rank {n_dims}");
        }
        for _ in 0..n_dims {
            read_u64(r)?;
        }
        read_u32(r)?; // type
        let offset = read_u64(r)?;
        Ok(TensorRecord { name, offset })
    };
    for _ in 0..n_tensors.min(1 << 20) {
        match read_info(&mut r) {
            Ok(t) => tensors.push(t),
            Err(_) => {
                complete = false;
                break;
            }
        }
    }
    // Where the header ends (BufReader accounts for what it has buffered).
    let pos = r.stream_position()?;
    let align = meta
        .get("general.alignment")
        .and_then(|v| v.as_f64())
        .map(|a| a as u64)
        .filter(|a| *a > 0)
        .unwrap_or(32);
    let data_start = (complete && tensors.len() as u64 == n_tensors).then(|| pos.div_ceil(align) * align);
    Ok(Header { meta, tensors, data_start })
}

/// Whether the model carries a multi-token prediction (MTP / NextN) head that
/// llama-server can draft with (`--spec-type draft-mtp`). Same test as llama.cpp's:
/// the last block has the NextN projection. Quantizers often strip these tensors
/// but keep `nextn_predict_layers` in the metadata, so the key alone isn't enough.
fn has_mtp_head(meta: &HashMap<String, MetaValue>, arch: Option<&str>, tensors: &[TensorRecord]) -> bool {
    let Some(blocks) = arch
        .and_then(|a| meta.get(&format!("{a}.block_count")))
        .and_then(|v| v.as_f64())
    else {
        return false;
    };
    let want = format!("blk.{}.nextn.eh_proj.weight", (blocks as u64).saturating_sub(1));
    tensors.iter().any(|t| t.name == want)
}

/// What the app needs to know about a model file.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct ModelInfo {
    pub architecture: Option<String>,
    pub context_length: Option<u64>,
    /// Reasoning-effort levels the chat template understands (empty = none).
    pub effort_levels: Vec<String>,
    /// Default effort used by the template when none is given.
    pub default_effort: Option<String>,
    /// Sampling defaults embedded in the file (`general.sampling.*`).
    pub sampling: crate::config::Sampling,
    /// The file has a multi-token prediction head for speculative decoding.
    pub mtp: bool,
    /// The network's dimensions, the same for every quantization and fine-tune of
    /// one base model.
    pub shape: Option<ModelShape>,
}

/// Dimensions that tell base models apart: fine-tunes, abliterated copies and
/// quantizations of one model share them.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct ModelShape {
    pub architecture: String,
    /// Blocks without the multi-token prediction ones (quantizers keep or strip those).
    pub layers: u64,
    pub embedding: u64,
    pub experts: u64,
}

fn model_shape(meta: &HashMap<String, MetaValue>, arch: Option<&str>) -> Option<ModelShape> {
    let arch = arch?;
    let num = |k: &str| meta.get(&format!("{arch}.{k}")).and_then(|v| v.as_f64()).map(|v| v as u64);
    Some(ModelShape {
        architecture: arch.to_string(),
        layers: num("block_count")?.saturating_sub(num("nextn_predict_layers").unwrap_or(0)),
        embedding: num("embedding_length")?,
        experts: num("expert_count").unwrap_or(0),
    })
}

pub fn model_info(path: &Path) -> Result<ModelInfo> {
    let Header { meta, tensors, .. } = read_header(path)?;
    let arch = meta
        .get("general.architecture")
        .and_then(|v| v.as_str())
        .map(String::from);
    let ctx = arch
        .as_ref()
        .and_then(|a| meta.get(&format!("{a}.context_length")))
        .and_then(|v| v.as_f64())
        .map(|v| v as u64);
    let template = meta
        .get("tokenizer.chat_template")
        .and_then(|v| v.as_str())
        .unwrap_or("");
    let (effort_levels, default_effort) = effort_levels(template);
    let f = |k: &str| {
        meta.get(&format!("general.sampling.{k}"))
            .and_then(|v| v.as_f64())
    };
    let sampling = crate::config::Sampling {
        temperature: f("temp").map(|v| v as f32),
        top_p: f("top_p").map(|v| v as f32),
        top_k: f("top_k").map(|v| v as i32),
        min_p: f("min_p").map(|v| v as f32),
        repeat_penalty: f("penalty_repeat").map(|v| v as f32),
        ..Default::default()
    };
    let mtp = has_mtp_head(&meta, arch.as_deref(), &tensors);
    Ok(ModelInfo {
        mtp,
        shape: model_shape(&meta, arch.as_deref()),
        architecture: arch,
        context_length: ctx,
        effort_levels,
        default_effort,
        sampling,
    })
}

/// A weight tensor and its size in the file.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Tensor {
    pub name: String,
    pub bytes: u64,
}

/// How a model's weights are laid out, for deciding which of them can live in
/// system RAM (`llama::tune`).
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Layout {
    /// Blocks in the file, multi-token prediction ones included.
    pub block_count: u64,
    /// Trailing blocks that are multi-token prediction heads (`nextn_predict_layers`).
    pub nextn_layers: u64,
    /// Experts per MoE layer (0 = dense).
    pub experts: u64,
    /// The context the model was trained for.
    pub context_length: Option<u64>,
    pub tensors: Vec<Tensor>,
}

/// Tensor sizes of a model file. Each size is the distance to the next tensor's
/// data (alignment padding included), the last one's to the end of the file.
pub fn layout(path: &Path) -> Result<Layout> {
    let Header { meta, tensors, data_start } = read_header(path)?;
    let Some(data_start) = data_start else {
        bail!("{}: the tensor list is incomplete", path.display());
    };
    let file_len = std::fs::metadata(path)?.len();
    let data_len = file_len.saturating_sub(data_start);
    let arch = meta.get("general.architecture").and_then(|v| v.as_str()).unwrap_or("");
    let num = |k: &str| meta.get(&format!("{arch}.{k}")).and_then(|v| v.as_f64()).map(|v| v as u64);
    let mut order: Vec<usize> = (0..tensors.len()).collect();
    order.sort_by_key(|&i| tensors[i].offset);
    let mut bytes = vec![0u64; tensors.len()];
    for (j, &i) in order.iter().enumerate() {
        let end = order.get(j + 1).map_or(data_len, |&n| tensors[n].offset);
        bytes[i] = end.saturating_sub(tensors[i].offset);
    }
    Ok(Layout {
        block_count: num("block_count").unwrap_or(0),
        nextn_layers: num("nextn_predict_layers").unwrap_or(0),
        experts: num("expert_count").unwrap_or(0),
        context_length: num("context_length"),
        tensors: tensors
            .into_iter()
            .zip(bytes)
            .map(|(t, bytes)| Tensor { name: t.name, bytes })
            .collect(),
    })
}

/// `model_info` cached per path (reading metadata scans the tokenizer tables).
pub fn cached_info(path: &Path) -> Option<ModelInfo> {
    use std::sync::{Mutex, OnceLock};
    static CACHE: OnceLock<Mutex<HashMap<std::path::PathBuf, ModelInfo>>> = OnceLock::new();
    let cache = CACHE.get_or_init(Default::default);
    if let Some(i) = cache.lock().unwrap().get(path) {
        return Some(i.clone());
    }
    let info = model_info(path).ok()?;
    cache
        .lock()
        .unwrap()
        .insert(path.to_path_buf(), info.clone());
    Some(info)
}

/// Order of effort levels from least to most thinking (unknown ones in the middle).
fn effort_rank(level: &str) -> u8 {
    match level {
        "off" | "none" => 0,
        "minimal" => 1,
        "low" => 2,
        "medium" => 3,
        "high" => 5,
        "xhigh" => 6,
        "max" => 7,
        _ => 4,
    }
}

/// Find the reasoning-effort levels a chat template accepts.
pub fn effort_levels(template: &str) -> (Vec<String>, Option<String>) {
    if !template.contains("reasoning_effort") {
        // Qwen3-style on/off switch. llama-server passes enable_thinking=true unless told
        // otherwise, so "on" is the default.
        if template.contains("enable_thinking") {
            return (vec!["off".into(), "on".into()], Some("on".into()));
        }
        return (Vec::new(), None);
    }
    // Inkling-style: {%- set effort_map = {"none": 0.0, "low": 0.2, ...} -%}
    if let Some(start) = template.find("effort_map") {
        let rest = &template[start..];
        if let (Some(a), Some(b)) = (rest.find('{'), rest.find('}')) {
            let body = &rest[a + 1..b];
            let re = regex::Regex::new(r#"["']([A-Za-z_]+)["']\s*:\s*([0-9.]+)"#).unwrap();
            let pairs: Vec<(String, f64)> = re
                .captures_iter(body)
                .map(|c| (c[1].to_string(), c[2].parse().unwrap_or(0.0)))
                .collect();
            if !pairs.is_empty() {
                // Default: the numeric fallback in the template, mapped to the nearest level.
                let def = regex::Regex::new(r"else\s+([0-9.]+)\s*-?%?\}")
                    .unwrap()
                    .captures(template)
                    .and_then(|c| c[1].parse::<f64>().ok())
                    .and_then(|d| {
                        pairs
                            .iter()
                            .filter(|(_, v)| (*v - d).abs() < 1e-6)
                            .map(|(k, _)| k.clone())
                            .next()
                    });
                return (pairs.into_iter().map(|p| p.0).collect(), def);
            }
        }
    }
    // Qwen3.8 style: an allow-list (`reasoning_effort not in ('xhigh', 'medium', 'low')`)
    // with a default (`reasoning_effort|default('xhigh')`), plus `enable_thinking`
    // to switch thinking off entirely.
    let list = regex::Regex::new(r"reasoning_effort\s+not\s+in\s*[(\[]([^)\]]*)[)\]]").unwrap();
    if let Some(c) = list.captures(template) {
        let quoted = regex::Regex::new(r#"["']([A-Za-z_]+)["']"#).unwrap();
        let mut levels: Vec<String> = quoted
            .captures_iter(&c[1])
            .map(|q| q[1].to_string())
            .collect();
        if !levels.is_empty() {
            let def = regex::Regex::new(r#"reasoning_effort\s*\|\s*default\(\s*["']([A-Za-z_]+)["']"#)
                .unwrap()
                .captures(template)
                .map(|d| d[1].to_string())
                .filter(|d| levels.contains(d));
            if template.contains("enable_thinking") && !levels.iter().any(|l| l == "off") {
                levels.push("off".into());
            }
            levels.sort_by_key(|l| effort_rank(l));
            levels.dedup();
            return (levels, def);
        }
    }
    // gpt-oss style: reasoning_effort low / medium / high, default medium.
    (
        vec!["low".into(), "medium".into(), "high".into()],
        Some("medium".into()),
    )
}

/// A GGUF header with an architecture and the dimensions in [`ModelShape`], for tests.
#[cfg(test)]
pub fn test_header(arch: &str, layers: u32, embedding: u32) -> Vec<u8> {
    let mut b = Vec::new();
    b.extend(b"GGUF");
    b.extend(3u32.to_le_bytes());
    b.extend(0u64.to_le_bytes());
    b.extend(3u64.to_le_bytes());
    let key = |b: &mut Vec<u8>, k: &str, ty: u32| {
        b.extend((k.len() as u64).to_le_bytes());
        b.extend(k.as_bytes());
        b.extend(ty.to_le_bytes());
    };
    key(&mut b, "general.architecture", 8);
    b.extend((arch.len() as u64).to_le_bytes());
    b.extend(arch.as_bytes());
    key(&mut b, &format!("{arch}.block_count"), 4);
    b.extend(layers.to_le_bytes());
    key(&mut b, &format!("{arch}.embedding_length"), 4);
    b.extend(embedding.to_le_bytes());
    b
}

/// Write a GGUF file with `arch` metadata (`block_count`, `nextn_predict_layers`,
/// `expert_count`, `context_length` when not 0) and tensors of the given sizes in
/// this order; the data is sparse (zeros).
#[cfg(test)]
pub fn write_test_model(path: &Path, arch: &str, blocks: u32, nextn: u32, experts: u32, ctx: u32, tensors: &[(&str, u64)]) {
    let mut kvs: Vec<(String, u32)> = vec![(format!("{arch}.block_count"), blocks)];
    for (k, v) in [("nextn_predict_layers", nextn), ("expert_count", experts), ("context_length", ctx)] {
        if v > 0 {
            kvs.push((format!("{arch}.{k}"), v));
        }
    }
    let mut b = Vec::new();
    b.extend(b"GGUF");
    b.extend(3u32.to_le_bytes());
    b.extend((tensors.len() as u64).to_le_bytes());
    b.extend((1 + kvs.len() as u64).to_le_bytes());
    let s = |b: &mut Vec<u8>, t: &str| {
        b.extend((t.len() as u64).to_le_bytes());
        b.extend(t.as_bytes());
    };
    s(&mut b, "general.architecture");
    b.extend(8u32.to_le_bytes());
    s(&mut b, arch);
    for (k, v) in &kvs {
        s(&mut b, k);
        b.extend(4u32.to_le_bytes());
        b.extend(v.to_le_bytes());
    }
    let mut offset = 0u64;
    for (name, bytes) in tensors {
        s(&mut b, name);
        b.extend(1u32.to_le_bytes());
        b.extend(bytes.to_le_bytes());
        b.extend(24u32.to_le_bytes()); // i8: one byte per element
        b.extend(offset.to_le_bytes());
        offset += bytes.div_ceil(32) * 32;
    }
    let data_start = (b.len() as u64).div_ceil(32) * 32;
    std::fs::write(path, &b).unwrap();
    std::fs::File::options().write(true).open(path).unwrap().set_len(data_start + offset).unwrap();
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn huge_array_is_an_error_not_an_overflow() {
        // Array of u64 (type 10) with 2^62 elements: n * 8 overflows u64.
        let mut buf = Vec::new();
        buf.extend_from_slice(&10u32.to_le_bytes());
        buf.extend_from_slice(&(1u64 << 62).to_le_bytes());
        let err = read_value(&mut buf.as_slice(), 9).unwrap_err();
        assert!(err.to_string().contains("too large"), "{err}");
        // A short array body is reported, not silently accepted.
        let mut buf = Vec::new();
        buf.extend_from_slice(&4u32.to_le_bytes());
        buf.extend_from_slice(&3u64.to_le_bytes());
        buf.extend_from_slice(&[0u8; 5]);
        assert!(read_value(&mut buf.as_slice(), 9).is_err());
    }

    fn kv_str(buf: &mut Vec<u8>, key: &str, val: &str) {
        buf.extend((key.len() as u64).to_le_bytes());
        buf.extend(key.as_bytes());
        buf.extend(8u32.to_le_bytes());
        buf.extend((val.len() as u64).to_le_bytes());
        buf.extend(val.as_bytes());
    }

    #[test]
    fn reads_metadata_and_skips_arrays() {
        let mut b = Vec::new();
        b.extend(b"GGUF");
        b.extend(3u32.to_le_bytes());
        b.extend(0u64.to_le_bytes());
        b.extend(5u64.to_le_bytes());
        kv_str(&mut b, "general.architecture", "inkling2_loop");
        // string array (tokens)
        let key = "tokenizer.ggml.tokens";
        b.extend((key.len() as u64).to_le_bytes());
        b.extend(key.as_bytes());
        b.extend(9u32.to_le_bytes());
        b.extend(8u32.to_le_bytes());
        b.extend(2u64.to_le_bytes());
        for t in ["a", "bc"] {
            b.extend((t.len() as u64).to_le_bytes());
            b.extend(t.as_bytes());
        }
        // u32 context length
        let key = "inkling2_loop.context_length";
        b.extend((key.len() as u64).to_le_bytes());
        b.extend(key.as_bytes());
        b.extend(4u32.to_le_bytes());
        b.extend(1048576u32.to_le_bytes());
        // f32 temperature
        let key = "general.sampling.temp";
        b.extend((key.len() as u64).to_le_bytes());
        b.extend(key.as_bytes());
        b.extend(6u32.to_le_bytes());
        b.extend(1.0f32.to_bits().to_le_bytes());
        kv_str(
            &mut b,
            "tokenizer.chat_template",
            r#"{%- set effort_map = {"none": 0.0, "low": 0.2, "high": 0.9} -%}{%- set eff = reasoning_effort if reasoning_effort is defined else 0.9 -%}"#,
        );
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path().join("m.gguf");
        std::fs::write(&p, &b).unwrap();
        let info = model_info(&p).unwrap();
        assert_eq!(info.architecture.as_deref(), Some("inkling2_loop"));
        assert_eq!(info.context_length, Some(1048576));
        assert_eq!(info.effort_levels, vec!["none", "low", "high"]);
        assert_eq!(info.default_effort.as_deref(), Some("high"));
        assert_eq!(info.sampling.temperature, Some(1.0));
    }

    #[test]
    fn templates_without_effort() {
        assert_eq!(effort_levels("{{ messages }}"), (vec![], None));
        let (l, d) =
            effort_levels("{% if reasoning_effort %}Reasoning: {{ reasoning_effort }}{% endif %}");
        assert_eq!(l, vec!["low", "medium", "high"]);
        assert_eq!(d.as_deref(), Some("medium"));
        let (l, d) = effort_levels(
            "{%- if enable_thinking is defined and enable_thinking is true %}<think>{% endif %}",
        );
        assert_eq!(l, vec!["off", "on"]);
        assert_eq!(d.as_deref(), Some("on"));
    }

    #[test]
    fn qwen38_effort_allow_list() {
        // Excerpt of Qwen3.8's template: thinking can be switched off, and the
        // template rejects any effort outside its list (so "high" would fail).
        let t = r#"{%- if enable_thinking is undefined or enable_thinking is true %}
    {%- set resolved_reasoning_effort = reasoning_effort|default('xhigh') %}
    {%- if resolved_reasoning_effort not in ('xhigh', 'medium', 'low') %}
        {{- raise_exception('Unexpected reasoning effort ' ~ reasoning_effort) }}
    {%- endif %}{%- endif %}"#;
        let (l, d) = effort_levels(t);
        assert_eq!(l, vec!["off", "low", "medium", "xhigh"]);
        assert_eq!(d.as_deref(), Some("xhigh"));
    }

    /// A GGUF header with `n_blocks` blocks and the given tensor names.
    fn header_with_tensors(n_blocks: u32, nextn_key: bool, tensors: &[&str]) -> Vec<u8> {
        let mut b = Vec::new();
        b.extend(b"GGUF");
        b.extend(3u32.to_le_bytes());
        b.extend((tensors.len() as u64).to_le_bytes());
        b.extend((2 + nextn_key as u64).to_le_bytes());
        kv_str(&mut b, "general.architecture", "qwen35");
        let mut kv_u32 = |key: &str, v: u32| {
            b.extend((key.len() as u64).to_le_bytes());
            b.extend(key.as_bytes());
            b.extend(4u32.to_le_bytes());
            b.extend(v.to_le_bytes());
        };
        kv_u32("qwen35.block_count", n_blocks);
        if nextn_key {
            kv_u32("qwen35.nextn_predict_layers", 1);
        }
        for t in tensors {
            b.extend((t.len() as u64).to_le_bytes());
            b.extend(t.as_bytes());
            b.extend(2u32.to_le_bytes()); // 2 dims
            b.extend(10240u64.to_le_bytes());
            b.extend(5120u64.to_le_bytes());
            b.extend(14u32.to_le_bytes()); // type
            b.extend(0u64.to_le_bytes()); // offset
        }
        b
    }

    #[test]
    fn detects_mtp_head_from_tensors() {
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path().join("m.gguf");
        let with = header_with_tensors(
            65,
            true,
            &["token_embd.weight", "blk.0.attn_q.weight", "blk.64.nextn.eh_proj.weight"],
        );
        std::fs::write(&p, &with).unwrap();
        assert!(model_info(&p).unwrap().mtp);
        // The metadata key alone (MTP tensors stripped by the quantizer) isn't enough.
        std::fs::write(&p, header_with_tensors(64, true, &["blk.63.attn_q.weight"])).unwrap();
        assert!(!model_info(&p).unwrap().mtp);
        // NextN tensors in a block other than the last one don't count either.
        std::fs::write(&p, header_with_tensors(65, false, &["blk.3.nextn.eh_proj.weight"])).unwrap();
        assert!(!model_info(&p).unwrap().mtp);
        // A header cut off inside the tensor list still reads its metadata.
        std::fs::write(&p, &with[..with.len() - 20]).unwrap();
        let info = model_info(&p).unwrap();
        assert_eq!(info.architecture.as_deref(), Some("qwen35"));
        assert!(!info.mtp);
    }

    #[test]
    fn layout_gives_tensor_sizes_from_their_offsets() {
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path().join("m.gguf");
        let tensors = [("token_embd.weight", 1000), ("blk.0.ffn_up.weight", 4096), ("blk.0.ffn_down.weight", 64), ("output.weight", 33)];
        write_test_model(&p, "llama", 1, 0, 0, 131072, &tensors);
        let l = layout(&p).unwrap();
        assert_eq!((l.block_count, l.nextn_layers, l.experts, l.context_length), (1, 0, 0, Some(131072)));
        let sizes: Vec<_> = l.tensors.iter().map(|t| (t.name.as_str(), t.bytes)).collect();
        // Padded to the 32-byte alignment, except the last one (to the end of the file).
        assert_eq!(sizes, [("token_embd.weight", 1024), ("blk.0.ffn_up.weight", 4096), ("blk.0.ffn_down.weight", 64), ("output.weight", 64)]);
        // model_info still reads the same file.
        assert_eq!(model_info(&p).unwrap().context_length, Some(131072));
        // A file cut off inside the tensor list has no layout.
        let bytes = std::fs::read(&p).unwrap();
        std::fs::write(&p, &bytes[..bytes.len().min(150)]).unwrap();
        assert!(layout(&p).is_err());
    }
}
