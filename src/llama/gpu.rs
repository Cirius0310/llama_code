//! What graphics this computer has, as far as getting llama.cpp goes: an NVIDIA
//! card (the driver's CUDA version and the cards' compute capability, from
//! `nvidia-smi`), other cards (AMD, Intel: vendor ids in sysfs) and whether a
//! Vulkan loader is installed. `LLAMA_CODE_GPU` stands in for the detection
//! (tests): `none`, `vulkan`, or `nvidia:<driver CUDA>:<compute capability>`,
//! e.g. `nvidia:13.0:8.9`.

use std::path::Path;

#[derive(Debug, Clone, PartialEq, Default)]
pub struct Gpus {
    pub nvidia: Option<Nvidia>,
    /// Cards of other vendors ("AMD", "Intel"), from sysfs.
    pub others: Vec<&'static str>,
    /// `libvulkan.so.1` is installed (Vulkan builds of llama.cpp need it).
    pub vulkan_loader: bool,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Nvidia {
    /// The first card's name, e.g. "NVIDIA GeForce RTX 4080 SUPER".
    pub name: String,
    /// The newest CUDA version the driver supports, from `nvidia-smi`'s banner.
    pub driver_cuda: Option<(u32, u32)>,
    /// The lowest compute capability among the cards, e.g. (8, 9).
    pub min_compute: Option<(u32, u32)>,
    /// The first card's memory in MiB.
    pub vram_mib: Option<u64>,
}

impl Gpus {
    /// A short description for people, e.g. "NVIDIA GeForce RTX 4080 SUPER, 16 GB,
    /// driver supports CUDA 13.5".
    pub fn describe(&self) -> String {
        if let Some(n) = &self.nvidia {
            let mut s = n.name.clone();
            if let Some(m) = n.vram_mib {
                s += &format!(", {} GB", (m + 512) / 1024);
            }
            if let Some((a, b)) = n.driver_cuda {
                s += &format!(", driver supports CUDA {a}.{b}");
            }
            return s;
        }
        if !self.others.is_empty() {
            let mut names = self.others.clone();
            names.dedup();
            let vulkan = if self.vulkan_loader { "Vulkan" } else { "no Vulkan loader" };
            return format!("{} graphics ({vulkan})", names.join(" and "));
        }
        "none found (models run on the CPU)".into()
    }
}

/// Detect the graphics (runs `nvidia-smi`, which can take a second: call it off
/// the UI thread).
pub fn detect() -> Gpus {
    if let Ok(v) = std::env::var("LLAMA_CODE_GPU")
        && !v.is_empty()
    {
        return from_override(&v);
    }
    let nvidia = nvidia_smi();
    let mut others = Vec::new();
    if let Ok(dir) = std::fs::read_dir("/sys/class/drm") {
        for e in dir.flatten() {
            let name = e.file_name().to_string_lossy().to_string();
            // card0, card1 (not card0-DP-1, renderD128).
            if !name.starts_with("card") || name.contains('-') {
                continue;
            }
            if let Ok(v) = std::fs::read_to_string(e.path().join("device/vendor"))
                && let Some(vendor) = vendor_name(v.trim())
            {
                others.push(vendor);
            }
        }
    }
    others.sort();
    others.dedup();
    Gpus { nvidia, others, vulkan_loader: vulkan_loader() }
}

/// AMD and Intel by their PCI vendor ids (NVIDIA comes from nvidia-smi).
fn vendor_name(id: &str) -> Option<&'static str> {
    match id {
        "0x1002" => Some("AMD"),
        "0x8086" => Some("Intel"),
        _ => None,
    }
}

fn from_override(v: &str) -> Gpus {
    let mut parts = v.split(':');
    match parts.next() {
        Some("nvidia") => {
            let cuda = parts.next().and_then(parse_version);
            let cc = parts.next().and_then(parse_version);
            Gpus {
                nvidia: Some(Nvidia { name: "NVIDIA (LLAMA_CODE_GPU)".into(), driver_cuda: cuda, min_compute: cc, vram_mib: None }),
                others: Vec::new(),
                vulkan_loader: true,
            }
        }
        Some("vulkan") => Gpus { nvidia: None, others: vec!["AMD"], vulkan_loader: true },
        _ => Gpus::default(),
    }
}

fn parse_version(s: &str) -> Option<(u32, u32)> {
    let (a, b) = s.trim().split_once('.')?;
    Some((a.parse().ok()?, b.parse().ok()?))
}

fn nvidia_smi() -> Option<Nvidia> {
    let out = std::process::Command::new("nvidia-smi")
        .args(["--query-gpu=name,compute_cap,memory.total", "--format=csv,noheader,nounits"])
        .output()
        .ok()
        .filter(|o| o.status.success())?;
    let text = String::from_utf8_lossy(&out.stdout).to_string();
    let banner = std::process::Command::new("nvidia-smi")
        .output()
        .map(|o| String::from_utf8_lossy(&o.stdout).to_string())
        .unwrap_or_default();
    parse_nvidia(&text, &banner)
}

/// `nvidia-smi --query-gpu=name,compute_cap,memory.total` lines and its banner
/// ("CUDA Version: 13.0", or "CUDA UMD Version: 13.5" on newer drivers).
pub(crate) fn parse_nvidia(query: &str, banner: &str) -> Option<Nvidia> {
    static RE: std::sync::LazyLock<regex::Regex> =
        std::sync::LazyLock::new(|| regex::Regex::new(r"CUDA (?:UMD )?Version:\s*(\d+)\.(\d+)").unwrap());
    let rows: Vec<Vec<&str>> = query
        .lines()
        .map(|l| l.split(',').map(str::trim).collect::<Vec<_>>())
        .filter(|r| r.len() >= 3 && !r[0].is_empty())
        .collect();
    let first = rows.first()?;
    let min_compute = rows.iter().filter_map(|r| parse_version(r[1])).min();
    let driver_cuda = RE
        .captures(banner)
        .and_then(|c| Some((c[1].parse().ok()?, c[2].parse().ok()?)));
    Some(Nvidia {
        name: first[0].to_string(),
        driver_cuda,
        min_compute,
        vram_mib: first[2].parse().ok(),
    })
}

/// Whether the Vulkan loader (`libvulkan.so.1`) is installed.
fn vulkan_loader() -> bool {
    const DIRS: &[&str] = &[
        "/usr/lib/x86_64-linux-gnu",
        "/usr/lib/aarch64-linux-gnu",
        "/usr/lib64",
        "/usr/lib",
        "/lib/x86_64-linux-gnu",
        "/lib64",
    ];
    DIRS.iter().any(|d| Path::new(d).join("libvulkan.so.1").exists())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reads_nvidia_smi() {
        let banner = "| NVIDIA-SMI 620.73.04   KMD Version: 620.73.04   CUDA UMD Version: 13.5 |";
        let n = parse_nvidia("NVIDIA GeForce RTX 4080 SUPER, 8.9, 16376\n", banner).unwrap();
        assert_eq!(n.name, "NVIDIA GeForce RTX 4080 SUPER");
        assert_eq!(n.driver_cuda, Some((13, 5)));
        assert_eq!(n.min_compute, Some((8, 9)));
        assert_eq!(n.vram_mib, Some(16376));
        // Two cards: the older one decides what CUDA builds can run.
        let n = parse_nvidia("NVIDIA GeForce RTX 3090, 8.6, 24576\nNVIDIA GeForce GTX 1080, 6.1, 8192\n", "CUDA Version: 12.4").unwrap();
        assert_eq!(n.min_compute, Some((6, 1)));
        assert_eq!(n.driver_cuda, Some((12, 4)));
        assert!(parse_nvidia("", banner).is_none());
    }

    #[test]
    fn override_stands_in_for_detection() {
        let g = from_override("nvidia:13.0:7.5");
        let n = g.nvidia.unwrap();
        assert_eq!((n.driver_cuda, n.min_compute), (Some((13, 0)), Some((7, 5))));
        assert!(from_override("vulkan").vulkan_loader);
        assert_eq!(from_override("none"), Gpus::default());
    }

    #[test]
    fn describes_the_graphics() {
        let g = Gpus { nvidia: parse_nvidia("NVIDIA GeForce RTX 4080 SUPER, 8.9, 16376", "CUDA Version: 13.0"), ..Default::default() };
        assert_eq!(g.describe(), "NVIDIA GeForce RTX 4080 SUPER, 16 GB, driver supports CUDA 13.0");
        let g = Gpus { nvidia: None, others: vec!["AMD"], vulkan_loader: true };
        assert_eq!(g.describe(), "AMD graphics (Vulkan)");
        assert_eq!(Gpus::default().describe(), "none found (models run on the CPU)");
    }
}
