//! GenerateImage: the model makes an image with MOSS-Image through the app's own
//! ComfyUI (`crate::comfy`). Offered only while Settings → Images is on. The GPU
//! can't hold llama-server and the image model at once, so llama-server is paused
//! (its slot saved to disk) while the image is made, and comes back afterwards.

use std::path::{Path, PathBuf};
use std::time::Instant;

use serde_json::{Value, json};

use super::{Display, ToolContext, ToolOutput, tool};
use crate::comfy::{self, workflow};
use crate::llama::server::{ServerChange, ServerHandle, ServerInfo};

/// What [`run`] reports while it works.
#[derive(Debug, Clone, PartialEq)]
pub enum Report {
    /// What it is doing ("Step 12/25").
    Progress(String),
    /// What happened to llama-server.
    Server(ServerChange),
}

pub const NAME: &str = "GenerateImage";

pub fn definition() -> Value {
    tool(
        NAME,
        "Generate an image from a text description with a local image model (MOSS-Image) and save it as a PNG. \
Each image takes a minute or more: you are paused while it is made. Write the prompt as a detailed English caption, \
not a few keywords: the subject, composition and camera angle, style or medium, lighting, colors and mood. Put any text \
that should appear in the image in double quotes, with a newline where its lines break. You see the image afterwards; \
only you see it there: to show it to the user, put ![caption](path) in your reply.",
        json!({"type":"object","properties":{
            "prompt":{"type":"string","description":"Detailed English caption of the image"},
            "file_path":{"type":"string","description":"Where to save the PNG (absolute or relative to the project). Default: a new file in the scratchpad"},
            "aspect_ratio":{"type":"string","description":"Shape of the image as width:height, e.g. 1:1, 4:3, 3:4, 16:9, 9:16 (default 1:1). Without width and height the image is about 2 megapixels in this shape"},
            "width":{"type":"integer","description":"Width in pixels, a multiple of 16 from 512 to 2048. Only when the user asks for a size"},
            "height":{"type":"integer","description":"Height in pixels, a multiple of 16 from 512 to 2048. Only when the user asks for a size"},
            "negative_prompt":{"type":"string","description":"What the image should not show (default: none)"},
            "seed":{"type":"integer","description":"Seed, to make the same image again (default: random)"}
        },"required":["prompt"]}),
    )
}

/// Pixels of an image when the size isn't given: 2 megapixels (MOSS-Image works
/// best at 1 to 2; the user wants 2).
pub const DEFAULT_PIXELS: u32 = 2 * 1024 * 1024;

/// An aspect ratio given as "16:9" (also "16/9", "16x9" or "1.78"), as width over height.
pub fn parse_ratio(s: &str) -> Option<f64> {
    let s = s.trim();
    let r = match s.split_once([':', '/', 'x', '×']) {
        Some((w, h)) => w.trim().parse::<f64>().ok()? / h.trim().parse::<f64>().ok()?,
        None => s.parse().ok()?,
    };
    (r.is_finite() && r > 0.0).then_some(r)
}

/// Width and height for the model: multiples of 16 from 512 to 2048. What isn't
/// given comes from `ratio` (width over height, else square) and about 2 megapixels:
/// 1456×1456, 1936×1088 at 16:9, 1248×1680 at 3:4.
pub fn fit_size(width: Option<u32>, height: Option<u32>, ratio: Option<f64>) -> (u32, u32) {
    let fit = |v: f64| ((v.round() as u32).clamp(512, 2048) + 8) / 16 * 16;
    let fit = |v: f64| fit(v).min(2048);
    let pixels = DEFAULT_PIXELS as f64;
    let ratio = ratio.map(|r| r.clamp(0.25, 4.0));
    match (width, height) {
        (Some(w), Some(h)) => (fit(w as f64), fit(h as f64)),
        (Some(w), None) => {
            let w = fit(w as f64);
            (w, fit(ratio.map_or(pixels / w as f64, |r| w as f64 / r)))
        }
        (None, Some(h)) => {
            let h = fit(h as f64);
            (fit(ratio.map_or(pixels / h as f64, |r| h as f64 * r)), h)
        }
        (None, None) => {
            let r = ratio.unwrap_or(1.0);
            (fit((pixels * r).sqrt()), fit((pixels / r).sqrt()))
        }
    }
}

/// A random seed (below 2^53, so it shows the same everywhere).
pub fn random_seed() -> u64 {
    (uuid::Uuid::new_v4().as_u128() as u64) & ((1 << 53) - 1)
}

#[derive(Debug, Clone, PartialEq)]
pub struct Call {
    pub prompt: String,
    /// `None`: the preset's (`workflow::default_negative`).
    pub negative: Option<String>,
    pub width: u32,
    pub height: u32,
    pub seed: u64,
    pub file_path: Option<String>,
}

pub fn parse(args: &Value) -> Result<Call, String> {
    let text = |k: &str| args.get(k).and_then(Value::as_str).map(str::trim).filter(|s| !s.is_empty());
    let num = |k: &str| {
        args.get(k).and_then(|v| v.as_u64().or_else(|| v.as_f64().map(|f| f as u64)).or_else(|| v.as_str()?.trim().parse().ok()))
    };
    let prompt = text("prompt").ok_or("Missing `prompt`: describe the image.")?;
    let ratio = match text("aspect_ratio") {
        Some(r) => Some(parse_ratio(r).ok_or_else(|| format!("Can't read aspect_ratio {r:?}: give it as width:height, e.g. 16:9."))?),
        None => None,
    };
    let (width, height) = fit_size(num("width").map(|v| v as u32), num("height").map(|v| v as u32), ratio);
    Ok(Call {
        prompt: prompt.to_string(),
        negative: text("negative_prompt").map(String::from),
        width,
        height,
        seed: num("seed").unwrap_or_else(random_seed),
        file_path: text("file_path").map(String::from),
    })
}

/// A file name from the first words of the prompt ("a-red-apple-on-a").
pub fn slug(prompt: &str) -> String {
    let mut s = String::new();
    for word in prompt.split(|c: char| !c.is_alphanumeric()).filter(|w| !w.is_empty()).take(6) {
        let w = word.to_lowercase();
        if !s.is_empty() && s.len() + w.len() >= 40 {
            break;
        }
        if !s.is_empty() {
            s.push('-');
        }
        s.push_str(&w);
    }
    if s.is_empty() { "image".into() } else { s }
}

/// Where the image goes: `file_path` (as a .png), or a new file in the scratchpad's
/// `images` folder (the project's when there is no scratchpad).
pub fn destination(call: &Call, ctx: &ToolContext) -> PathBuf {
    if let Some(p) = &call.file_path {
        let path = ctx.resolve(p);
        let png = path.extension().is_some_and(|e| e.eq_ignore_ascii_case("png"));
        return if png { path } else { path.with_extension("png") };
    }
    let dir = ctx.scratch.clone().unwrap_or_else(|| ctx.project.clone()).join("images");
    let base = slug(&call.prompt);
    (1..)
        .map(|n| dir.join(if n == 1 { format!("{base}.png") } else { format!("{base}-{n}.png") }))
        .find(|p| !p.exists())
        .unwrap()
}

/// The one line the permission card and the CLI show for a call.
pub fn summary(args: &Value) -> String {
    match parse(args) {
        Ok(c) => format!("{}×{}: {}", c.width, c.height, c.prompt),
        Err(_) => String::new(),
    }
}

fn pause_status(s: &str) -> Option<String> {
    Some(match s {
        s if s.starts_with("Starting llama-server") => "Reloading the language model".into(),
        s if s.starts_with("Loading model") => "Reloading the language model".into(),
        s if s.starts_with("Restoring") => s.to_string(),
        _ => return None,
    })
}

/// Make the image. `server`: the app's llama-server, paused meanwhile (`None`, or an
/// external one: left running). Returns the result and, after a pause, where
/// llama-server runs again (its port is taken back unless something else took it).
pub async fn run(
    args: &Value,
    ctx: &ToolContext,
    server: Option<&ServerHandle>,
    vision: bool,
    report: &(dyn Fn(Report) + Send + Sync),
) -> (ToolOutput, Option<ServerInfo>) {
    let progress = |s: String| report(Report::Progress(s));
    let cfg = crate::config::Config::load();
    if !cfg.images.enabled && comfy::external_url().is_none() {
        return (ToolOutput::err("Image generation is turned off (Settings → Images)."), None);
    }
    let call = match parse(args) {
        Ok(c) => c,
        Err(e) => return (ToolOutput::err(e), None),
    };
    if let Some(why) = comfy::not_ready() {
        return (ToolOutput::err(why), None);
    }
    let dest = destination(&call, ctx);
    let req = workflow::Request {
        prompt: call.prompt.clone(),
        negative: call.negative.clone().unwrap_or_else(|| workflow::default_negative(cfg.images.quality).into()),
        width: call.width,
        height: call.height,
        seed: call.seed,
        quality: cfg.images.quality,
    };
    let started = Instant::now();

    let lock = match comfy::LOCK.try_lock() {
        Ok(l) => l,
        Err(_) => {
            progress("Waiting for the ComfyUI setup to finish".into());
            tokio::select! {
                l = comfy::LOCK.lock() => l,
                _ = ctx.cancel.cancelled() => return (ToolOutput::err("Tool call was interrupted by the user."), None),
            }
        }
    };
    let paused = match server {
        Some(s) => {
            progress("Pausing llama-server to free the GPU".into());
            let paused = s.suspend().await;
            if paused {
                report(Report::Server(ServerChange::Paused));
            }
            paused
        }
        None => false,
    };
    let made = comfy::make_image(&req, &progress, &ctx.cancel).await;
    drop(lock);
    let out = match made {
        Ok(png) => save(&call, &dest, &png, ctx, vision, started).await,
        Err(e) if ctx.cancel.is_cancelled() || crate::llama::server::is_cancelled(&e) => {
            ToolOutput::err("Tool call was interrupted by the user.")
        }
        Err(e) => ToolOutput::err(format!("Image generation failed: {e:#}")),
    };
    // The model's next request needs llama-server back. A stopped run leaves that
    // to the next message (`ServerHandle::ensure` restores it then).
    if !paused {
        return (out, None);
    }
    let Some(s) = server.filter(|_| !ctx.cancel.is_cancelled()) else {
        report(Report::Server(ServerChange::Down(None)));
        return (out, None);
    };
    progress("Reloading the language model".into());
    let back = s
        .resume(&ctx.cancel, |st| {
            if let Some(p) = pause_status(&st) {
                progress(p)
            }
            report(Report::Server(ServerChange::Loading(st)));
        })
        .await;
    match back {
        Ok(info) => {
            match &info {
                Some(i) => report(Report::Server(ServerChange::Back { n_ctx: i.n_ctx })),
                None => report(Report::Server(ServerChange::Down(None))),
            }
            (out, info)
        }
        Err(e) if crate::llama::server::is_cancelled(&e) => {
            report(Report::Server(ServerChange::Down(None)));
            (out, None)
        }
        Err(e) => {
            report(Report::Server(ServerChange::Down(Some(format!("{e:#}")))));
            let mut out = out;
            out.is_error = true;
            out.content = format!("{} But llama-server didn't come back after it: {e:#}", out.content);
            out.images.clear();
            (out, None)
        }
    }
}

/// Write the PNG to `dest` (keeping a copy of a file it replaces) and word the result.
async fn save(call: &Call, dest: &Path, png: &[u8], ctx: &ToolContext, vision: bool, started: Instant) -> ToolOutput {
    if let Some(parent) = dest.parent()
        && let Err(e) = tokio::fs::create_dir_all(parent).await
    {
        return ToolOutput::err(format!("Cannot create {}: {e}", parent.display()));
    }
    let backup = match super::fs::history_dir(ctx, dest) {
        Some(dir) => match crate::file_history::current(dest).await {
            Ok(before) => crate::file_history::save(dir, dest, before.as_deref()).await,
            Err(_) => None,
        },
        None => None,
    };
    if let Err(e) = tokio::fs::write(dest, png).await {
        if let (Some(dir), Some(b)) = (ctx.history.as_deref(), &backup) {
            crate::file_history::discard(dir, b);
        }
        return ToolOutput::err(format!("Cannot write {}: {e}", dest.display()));
    }
    let shown = ctx.display_path(dest);
    let secs = started.elapsed().as_secs();
    let mut text = format!(
        "Generated a {}×{} image (seed {}) in {secs} s and saved it to {shown}.",
        call.width, call.height, call.seed
    );
    let mut images = Vec::new();
    if vision {
        use base64::Engine as _;
        images.push(format!("data:image/png;base64,{}", base64::engine::general_purpose::STANDARD.encode(png)));
        text.push_str(" It is attached to this result so you can check it.");
    }
    text.push_str(&format!(
        " Only you see it here: to show it to the user, put ![caption]({}) in your reply.",
        super::fs::markdown_dest(&shown)
    ));
    ToolOutput {
        content: text,
        is_error: false,
        display: Some(Display::Image {
            path: dest.display().to_string(),
        }),
        images,
        backup,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sizes_fit_the_model() {
        // About 2 megapixels in the shape asked for, unless a size is given.
        assert_eq!(fit_size(None, None, None), (1456, 1456));
        assert_eq!(fit_size(None, None, Some(16.0 / 9.0)), (1936, 1088));
        assert_eq!(fit_size(None, None, Some(9.0 / 16.0)), (1088, 1936));
        assert_eq!(fit_size(None, None, Some(3.0 / 4.0)), (1248, 1680));
        assert_eq!(fit_size(None, None, Some(4.0 / 3.0)), (1680, 1248));
        assert_eq!(fit_size(None, None, Some(3.0 / 2.0)), (1776, 1184));
        assert_eq!(fit_size(None, None, Some(21.0 / 9.0)), (2048, 944));
        for r in [1.0, 16.0 / 9.0, 3.0 / 4.0, 4.0 / 3.0, 3.0 / 2.0, 2.0 / 3.0, 9.0 / 16.0] {
            let (w, h) = fit_size(None, None, Some(r));
            let mp = (w * h) as f64 / DEFAULT_PIXELS as f64;
            assert!((0.95..1.06).contains(&mp), "{w}×{h} at {r}");
            assert!(((w as f64 / h as f64) / r - 1.0).abs() < 0.02, "{w}×{h} at {r}");
        }
        // One side given: the other from the shape, or for about 2 megapixels.
        assert_eq!(fit_size(Some(1920), None, None), (1920, 1088));
        assert_eq!(fit_size(None, Some(1248), None), (1680, 1248));
        assert_eq!(fit_size(Some(1024), None, Some(1.0)), (1024, 1024));
        assert_eq!(fit_size(Some(512), None, None), (512, 2048));
        // Both given: as given, fitted.
        assert_eq!(fit_size(Some(1920), Some(1080), Some(1.0)), (1920, 1088));
        assert_eq!(fit_size(Some(100), Some(5000), None), (512, 2048));
        assert_eq!(fit_size(Some(2047), Some(513), None), (2048, 512));
    }

    #[test]
    fn aspect_ratios_are_read() {
        assert_eq!(parse_ratio("16:9"), Some(16.0 / 9.0));
        assert_eq!(parse_ratio(" 3 / 4 "), Some(0.75));
        assert_eq!(parse_ratio("4x3"), Some(4.0 / 3.0));
        assert_eq!(parse_ratio("1.5"), Some(1.5));
        assert_eq!(parse_ratio("wide"), None);
        assert_eq!(parse_ratio("1:0"), None);
        let c = parse(&json!({"prompt": "x", "aspect_ratio": "16:9"})).unwrap();
        assert_eq!((c.width, c.height), (1936, 1088));
        assert!(parse(&json!({"prompt": "x", "aspect_ratio": "wide"})).unwrap_err().contains("16:9"));
    }

    #[test]
    fn calls_are_read_with_defaults() {
        let c = parse(&json!({"prompt": " A red apple ", "width": "768", "seed": 7})).unwrap();
        assert_eq!(c.prompt, "A red apple");
        assert_eq!((c.width, c.height, c.seed), (768, 2048, 7), "the other side makes ~2 MP, at most 2048");
        assert_eq!(c.negative, None, "the preset's own");
        assert_eq!(c.file_path, None);
        assert!(parse(&json!({"prompt": "  "})).is_err());
        assert!(parse(&json!({})).is_err());
        let c = parse(&json!({"prompt": "x", "negative_prompt": "blur", "width": 640.0})).unwrap();
        assert_eq!((c.negative.as_deref(), c.width), (Some("blur"), 640));
        assert!(random_seed() < 1 << 53);
    }

    #[test]
    fn images_go_to_the_scratchpad_unless_a_path_is_given() {
        let dir = tempfile::tempdir().unwrap();
        let project = dir.path().join("project");
        let scratch = dir.path().join("scratch");
        let mut ctx = ToolContext::new(project.clone());
        ctx.scratch = Some(scratch.clone());
        let call = |p: Option<&str>| Call {
            prompt: "A red apple, on a wooden table!".into(),
            negative: None,
            width: 1024,
            height: 1024,
            seed: 1,
            file_path: p.map(String::from),
        };
        let first = destination(&call(None), &ctx);
        assert_eq!(first, scratch.join("images/a-red-apple-on-a-wooden.png"));
        std::fs::create_dir_all(first.parent().unwrap()).unwrap();
        std::fs::write(&first, b"x").unwrap();
        assert_eq!(destination(&call(None), &ctx), scratch.join("images/a-red-apple-on-a-wooden-2.png"));
        assert_eq!(destination(&call(Some("art/logo.png")), &ctx), project.join("art/logo.png"));
        assert_eq!(destination(&call(Some("art/logo.jpg")), &ctx), project.join("art/logo.png"));
        ctx.scratch = None;
        assert_eq!(destination(&call(None), &ctx), project.join("images/a-red-apple-on-a-wooden.png"));
    }

    #[test]
    fn slugs_come_from_the_first_words() {
        assert_eq!(slug("Cinematic photo: a cat"), "cinematic-photo-a-cat");
        assert_eq!(slug("!!!"), "image");
        assert!(slug("supercalifragilistic expialidocious wonderful extraordinary words").len() <= 40);
    }
}
