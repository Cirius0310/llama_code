//! MOSS-Image's text-to-image graph in ComfyUI's API format, without the prompt
//! rewriter of ComfyUI's template (the agent's model writes the full caption itself).
//! Two presets: OpenMOSS's own settings (`pipeline_moss_image.py` defaults, as in
//! OpenMOSS's ComfyUI workflow) and the faster ones of ComfyUI's template.

use serde_json::{Value, json};

use super::models::{DIFFUSION_MODEL, TEXT_ENCODER, VAE};
use crate::config::ImageQuality;

/// The negative prompt MOSS-Image's guide and ComfyUI's template use (the Fast
/// preset's default; OpenMOSS's pipeline uses none).
pub const FAST_NEGATIVE: &str = "nsfw, worst quality, bad anatomy, watermark, jpeg artifact";

/// The negative prompt a preset uses when the model gives none.
pub fn default_negative(q: ImageQuality) -> &'static str {
    match q {
        ImageQuality::Fast => FAST_NEGATIVE,
        ImageQuality::Best => "",
    }
}

/// The node whose output is the image.
pub const OUTPUT_NODE: &str = "9";

#[derive(Debug, Clone, PartialEq)]
pub struct Request {
    pub prompt: String,
    pub negative: String,
    pub width: u32,
    pub height: u32,
    pub seed: u64,
    pub quality: ImageQuality,
}

/// How a preset samples.
pub struct Sampling {
    pub steps: u32,
    pub cfg: f64,
    pub sampler: &'static str,
    pub scheduler: &'static str,
    /// The timestep shift set on the model (`None`: ComfyUI's default for
    /// MOSS-Image, which is 5 too).
    pub shift: Option<f64>,
    /// DiT block skipped on the negative branch (`SkipLayerGuidanceDiTSimple`), for
    /// every step.
    pub skip_layer: Option<u32>,
}

pub fn sampling(q: ImageQuality) -> Sampling {
    match q {
        // ComfyUI's template (kijai's faster settings).
        ImageQuality::Fast => Sampling {
            steps: 25,
            cfg: 2.5,
            sampler: "er_sde",
            scheduler: "simple",
            shift: None,
            skip_layer: None,
        },
        // OpenMOSS's defaults: flow-matching Euler (sgm_uniform, as OpenMOSS's
        // ComfyUI workflow), 50 steps, plain CFG 3, shift 5, block 22 skipped on the
        // negative branch at every step, an empty negative prompt.
        ImageQuality::Best => Sampling {
            steps: 50,
            cfg: 3.0,
            sampler: "euler",
            scheduler: "sgm_uniform",
            shift: Some(5.0),
            skip_layer: Some(22),
        },
    }
}

/// The graph for `req`; the image is saved under `prefix` in ComfyUI's output folder.
pub fn graph(req: &Request, prefix: &str) -> Value {
    let s = sampling(req.quality);
    let mut g = json!({
        "1": {"class_type": "UNETLoader", "inputs": {
            "unet_name": DIFFUSION_MODEL.name(), "weight_dtype": "default"}},
        "2": {"class_type": "CLIPLoader", "inputs": {
            "clip_name": TEXT_ENCODER.name(), "type": "moss_image", "device": "default"}},
        "3": {"class_type": "VAELoader", "inputs": {"vae_name": VAE.name()}},
        "4": {"class_type": "CLIPTextEncode", "inputs": {"text": req.prompt, "clip": ["2", 0]}},
        "5": {"class_type": "CLIPTextEncode", "inputs": {"text": req.negative, "clip": ["2", 0]}},
        "6": {"class_type": "EmptyFlux2LatentImage", "inputs": {
            "width": req.width, "height": req.height, "batch_size": 1}},
        "7": {"class_type": "KSampler", "inputs": {
            "model": ["1", 0],
            "seed": req.seed,
            "steps": s.steps,
            "cfg": s.cfg,
            "sampler_name": s.sampler,
            "scheduler": s.scheduler,
            "positive": ["4", 0],
            "negative": ["5", 0],
            "latent_image": ["6", 0],
            "denoise": 1.0}},
        "8": {"class_type": "VAEDecode", "inputs": {"samples": ["7", 0], "vae": ["3", 0]}},
        "9": {"class_type": "SaveImage", "inputs": {"images": ["8", 0], "filename_prefix": prefix}},
    });
    // The model on its way to the sampler: loader → shift → layer skipping.
    let mut model = json!(["1", 0]);
    if let Some(shift) = s.shift {
        g["11"] = json!({"class_type": "ModelSamplingAuraFlow", "inputs": {"model": model, "shift": shift}});
        model = json!(["11", 0]);
    }
    if let Some(layer) = s.skip_layer {
        g["10"] = json!({"class_type": "SkipLayerGuidanceDiTSimple", "inputs": {
            "model": model, "double_layers": "", "single_layers": layer.to_string(),
            "start_percent": 0.0, "end_percent": 1.0}});
        model = json!(["10", 0]);
    }
    g["7"]["inputs"]["model"] = model;
    g
}

/// What ComfyUI is doing while it runs `node` of the graph.
pub fn stage(node: &str) -> Option<&'static str> {
    Some(match node {
        "2" => "Loading the text encoder",
        "4" | "5" => "Reading the prompt",
        "1" | "10" | "11" => "Loading the image model",
        "7" => "Drawing",
        "3" | "8" => "Decoding the image",
        "9" => "Saving the image",
        _ => return None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn req(quality: ImageQuality) -> Request {
        Request {
            prompt: "A red apple".into(),
            negative: default_negative(quality).into(),
            width: 1024,
            height: 768,
            seed: 42,
            quality,
        }
    }

    /// Every link points at a node of the graph.
    fn links_ok(g: &Value) {
        for (id, node) in g.as_object().unwrap() {
            for (name, v) in node["inputs"].as_object().unwrap() {
                if let Some(l) = v.as_array() {
                    let target = l[0].as_str().unwrap();
                    assert!(g.get(target).is_some(), "{id}.{name} -> missing node {target}");
                }
            }
        }
    }

    #[test]
    fn fast_graph_follows_comfyuis_template() {
        let g = graph(&req(ImageQuality::Fast), "llama_code/x");
        links_ok(&g);
        assert_eq!(g["1"]["inputs"]["unet_name"], "moss_image_sft_int8_convrot.safetensors");
        assert_eq!(g["2"]["inputs"]["clip_name"], "qwen3.5_9b_int8_convrot.safetensors");
        assert_eq!(g["2"]["inputs"]["type"], "moss_image");
        assert_eq!(g["3"]["inputs"]["vae_name"], "flux2-vae_small.safetensors");
        assert_eq!(g["6"]["inputs"]["width"], 1024);
        assert_eq!(g["6"]["inputs"]["height"], 768);
        let k = &g["7"]["inputs"];
        assert_eq!((k["steps"].as_u64(), k["cfg"].as_f64()), (Some(25), Some(2.5)));
        assert_eq!((k["sampler_name"].as_str(), k["scheduler"].as_str()), (Some("er_sde"), Some("simple")));
        assert_eq!(k["seed"], 42);
        assert_eq!(k["model"], json!(["1", 0]));
        assert!(g.get("10").is_none() && g.get("11").is_none());
        assert_eq!(g["5"]["inputs"]["text"], FAST_NEGATIVE);
        assert_eq!(g[OUTPUT_NODE]["class_type"], "SaveImage");
        assert_eq!(g[OUTPUT_NODE]["inputs"]["filename_prefix"], "llama_code/x");
    }

    #[test]
    fn best_graph_uses_the_official_settings() {
        let g = graph(&req(ImageQuality::Best), "p");
        links_ok(&g);
        let k = &g["7"]["inputs"];
        assert_eq!((k["steps"].as_u64(), k["cfg"].as_f64()), (Some(50), Some(3.0)));
        assert_eq!((k["sampler_name"].as_str(), k["scheduler"].as_str()), (Some("euler"), Some("sgm_uniform")));
        // Loader → shift 5 → block 22 skipped on the negative branch, at every step → sampler.
        assert_eq!(g["11"]["class_type"], "ModelSamplingAuraFlow");
        assert_eq!((g["11"]["inputs"]["model"].clone(), g["11"]["inputs"]["shift"].as_f64()), (json!(["1", 0]), Some(5.0)));
        assert_eq!(g["10"]["class_type"], "SkipLayerGuidanceDiTSimple");
        assert_eq!(g["10"]["inputs"]["model"], json!(["11", 0]));
        assert_eq!(g["10"]["inputs"]["single_layers"], "22");
        assert_eq!(g["10"]["inputs"]["double_layers"], "");
        assert_eq!((g["10"]["inputs"]["start_percent"].as_f64(), g["10"]["inputs"]["end_percent"].as_f64()), (Some(0.0), Some(1.0)));
        assert_eq!(k["model"], json!(["10", 0]));
        // No negative prompt, as OpenMOSS's pipeline.
        assert_eq!(g["5"]["inputs"]["text"], "");
    }

    #[test]
    fn stages_name_what_comfyui_does() {
        assert_eq!(stage("7"), Some("Drawing"));
        assert_eq!(stage("2"), Some("Loading the text encoder"));
        assert_eq!(stage("99"), None);
    }
}
