//! Minimal GGUF metadata reader (header key/values only; tensor data is never read).

use std::collections::HashMap;
use std::io::{BufReader, Read};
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

/// Read all metadata key/values from a GGUF file.
pub fn read_metadata(path: &Path) -> Result<HashMap<String, MetaValue>> {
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
    let _tensors = read_u64(&mut r)?;
    let n_kv = read_u64(&mut r)?;
    let mut out = HashMap::new();
    for _ in 0..n_kv {
        let key = read_string(&mut r, true)?;
        let ty = read_u32(&mut r)?;
        out.insert(key, read_value(&mut r, ty)?);
    }
    Ok(out)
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
}

pub fn model_info(path: &Path) -> Result<ModelInfo> {
    let meta = read_metadata(path)?;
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
    Ok(ModelInfo {
        architecture: arch,
        context_length: ctx,
        effort_levels,
        default_effort,
        sampling,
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
    // gpt-oss style: reasoning_effort low / medium / high, default medium.
    (
        vec!["low".into(), "medium".into(), "high".into()],
        Some("medium".into()),
    )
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
}
