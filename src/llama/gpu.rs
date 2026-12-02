//! What graphics this computer has, as far as llama.cpp goes: an NVIDIA card (the
//! driver's CUDA version and the cards' compute capability, from `nvidia-smi`),
//! AMD and Intel cards (vendor ids in sysfs; AMD's gfx targets from the KFD
//! topology ROCm uses), whether the ROCm runtime and a Vulkan loader are
//! installed, and how much graphics memory there is ([`memory`]: `nvidia-smi`,
//! amdgpu's sysfs files, else what the installed llama-server reports).
//!
//! `LLAMA_CODE_GPU` stands in for the detection (tests): `none`, `vulkan`,
//! `amd:<gfx>[:rocm]` (e.g. `amd:gfx1100:rocm`) or `nvidia:<driver CUDA>:<compute
//! capability>` (e.g. `nvidia:13.0:8.9`). With anything but `nvidia`, memory comes
//! from llama-server only.

use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

#[derive(Debug, Clone, PartialEq, Default)]
pub struct Gpus {
    pub nvidia: Option<Nvidia>,
    /// Cards of other vendors ("AMD", "Intel"), from sysfs.
    pub others: Vec<&'static str>,
    /// AMD cards' gfx targets (`gfx1100`), from the KFD topology.
    pub gfx: Vec<String>,
    /// The folder with the ROCm runtime (`libamdhip64.so.*`), when installed.
    pub rocm: Option<PathBuf>,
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
    /// driver supports CUDA 13.5" or "AMD graphics (gfx1100; ROCm, Vulkan)".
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
            let mut has = Vec::new();
            if self.rocm.is_some() && !self.gfx.is_empty() {
                has.push("ROCm");
            }
            has.push(if self.vulkan_loader { "Vulkan" } else { "no Vulkan loader" });
            let gfx = if self.gfx.is_empty() { String::new() } else { format!("{}; ", self.gfx.join(", ")) };
            return format!("{} graphics ({gfx}{})", names.join(" and "), has.join(", "));
        }
        "none found (models run on the CPU)".into()
    }

    /// Whether llama.cpp's ROCm (HIP) build can be tried: an AMD card ROCm knows
    /// and the runtime installed.
    pub fn rocm_usable(&self) -> bool {
        self.rocm.is_some() && !self.gfx.is_empty()
    }
}

/// The override's value, if one is set.
fn overridden() -> Option<String> {
    std::env::var("LLAMA_CODE_GPU").ok().filter(|v| !v.is_empty())
}

/// Detect the graphics (runs `nvidia-smi`, which can take a second: call it off
/// the UI thread).
pub fn detect() -> Gpus {
    if let Some(v) = overridden() {
        return from_override(&v);
    }
    let root = Path::new("/");
    let others = sysfs_vendors(root);
    let gfx = kfd_targets(root);
    let rocm = if others.contains(&"AMD") { rocm_lib_dir(root) } else { None };
    Gpus { nvidia: nvidia_smi(), others, gfx, rocm, vulkan_loader: vulkan_loader() }
}

/// AMD and Intel cards in sysfs (NVIDIA comes from nvidia-smi).
fn sysfs_vendors(root: &Path) -> Vec<&'static str> {
    let mut v: Vec<&'static str> = drm_cards(root)
        .iter()
        .filter_map(|dev| std::fs::read_to_string(dev.join("vendor")).ok())
        .filter_map(|id| vendor_name(id.trim()))
        .collect();
    v.sort();
    v.dedup();
    v
}

/// The `device` folders of the DRM cards (card0, card1; not card0-DP-1, renderD128).
fn drm_cards(root: &Path) -> Vec<PathBuf> {
    let Ok(dir) = std::fs::read_dir(root.join("sys/class/drm")) else { return Vec::new() };
    let mut v: Vec<PathBuf> = dir
        .flatten()
        .filter(|e| {
            let n = e.file_name().to_string_lossy().to_string();
            n.starts_with("card") && !n.contains('-')
        })
        .map(|e| e.path().join("device"))
        .collect();
    v.sort();
    v
}

fn vendor_name(id: &str) -> Option<&'static str> {
    match id {
        "0x1002" => Some("AMD"),
        "0x8086" => Some("Intel"),
        _ => None,
    }
}

/// AMD gfx targets from the KFD topology (`gfx_target_version 110000` → `gfx1100`).
fn kfd_targets(root: &Path) -> Vec<String> {
    let Ok(dir) = std::fs::read_dir(root.join("sys/class/kfd/kfd/topology/nodes")) else { return Vec::new() };
    let mut v: Vec<String> = dir
        .flatten()
        .filter_map(|e| std::fs::read_to_string(e.path().join("properties")).ok())
        .filter_map(|text| {
            text.lines()
                .find_map(|l| l.strip_prefix("gfx_target_version "))
                .and_then(|n| n.trim().parse::<u32>().ok())
                .and_then(gfx_name)
        })
        .collect();
    v.sort();
    v.dedup();
    v
}

/// KFD's target version as LLVM names it: major, minor, then the stepping in hex
/// (90010 → gfx90a). 0 is a CPU node.
pub(crate) fn gfx_name(version: u32) -> Option<String> {
    (version > 0).then(|| format!("gfx{}{}{:x}", version / 10000, (version / 100) % 100, version % 100))
}

/// Where the ROCm runtime is: `/opt/rocm*/lib`, else the distribution's library
/// folders (Debian, Fedora and Arch package ROCm there).
fn rocm_lib_dir(root: &Path) -> Option<PathBuf> {
    let mut dirs: Vec<PathBuf> = vec![root.join("opt/rocm/lib")];
    if let Ok(opt) = std::fs::read_dir(root.join("opt")) {
        let mut versioned: Vec<PathBuf> = opt
            .flatten()
            .filter(|e| e.file_name().to_string_lossy().starts_with("rocm-"))
            .map(|e| e.path().join("lib"))
            .collect();
        versioned.sort();
        versioned.reverse();
        dirs.extend(versioned);
    }
    dirs.extend(["usr/lib/x86_64-linux-gnu", "usr/lib64", "usr/lib"].map(|d| root.join(d)));
    dirs.into_iter().find(|d| {
        std::fs::read_dir(d).is_ok_and(|rd| rd.flatten().any(|e| e.file_name().to_string_lossy().starts_with("libamdhip64.so.")))
    })
}

/// The ROCm runtime's folder for a ROCm build's `llama-server` (one with
/// `libggml-hip.so` beside it), for `LD_LIBRARY_PATH`: the runtime isn't in the
/// build, and `/opt/rocm/lib` is often not in the linker's cache.
pub fn rocm_library_path(server: &Path) -> Option<std::ffi::OsString> {
    let dir = server.parent()?;
    if !dir.join("libggml-hip.so").exists() {
        return None;
    }
    let rocm = rocm_lib_dir(Path::new("/"))?;
    let mut paths = vec![rocm];
    if let Some(old) = std::env::var_os("LD_LIBRARY_PATH") {
        paths.extend(std::env::split_paths(&old));
    }
    std::env::join_paths(paths).ok()
}

fn from_override(v: &str) -> Gpus {
    let mut parts = v.split(':');
    match parts.next() {
        Some("nvidia") => {
            let cuda = parts.next().and_then(parse_version);
            let cc = parts.next().and_then(parse_version);
            Gpus {
                nvidia: Some(Nvidia { name: "NVIDIA (LLAMA_CODE_GPU)".into(), driver_cuda: cuda, min_compute: cc, vram_mib: None }),
                vulkan_loader: true,
                ..Default::default()
            }
        }
        Some("vulkan") => Gpus { others: vec!["AMD"], vulkan_loader: true, ..Default::default() },
        Some("amd") => {
            let gfx: Vec<String> = parts.next().map(String::from).into_iter().collect();
            let rocm = (parts.next() == Some("rocm")).then(|| PathBuf::from("/opt/rocm/lib"));
            Gpus { others: vec!["AMD"], gfx, rocm, vulkan_loader: true, ..Default::default() }
        }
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

/// Graphics memory in MiB: the card's total, and what is free now.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Memory {
    pub total_mib: u64,
    pub free_mib: u64,
}

/// The graphics memory: `nvidia-smi` (the first card's total, the least free of
/// any), amdgpu's sysfs files (the card with the most), else `server
/// --list-devices` (any backend: Vulkan for Intel, ROCm, ...). Blocking.
pub fn memory(server: Option<&Path>) -> Option<Memory> {
    let fake = overridden().is_some_and(|v| !v.starts_with("nvidia"));
    let vendor = if fake { None } else { nvidia_memory().or_else(|| amd_memory(Path::new("/"))) };
    vendor.or_else(|| {
        let devices = list_devices(server?, Duration::from_secs(30)).ok()?;
        devices.iter().max_by_key(|d| d.total_mib).map(|d| Memory { total_mib: d.total_mib, free_mib: d.free_mib })
    })
}

/// The total graphics memory found last (MiB), for views (the Models page's fit).
static KNOWN_TOTAL: std::sync::Mutex<Option<u64>> = std::sync::Mutex::new(None);

pub fn known_total_mib() -> Option<u64> {
    *KNOWN_TOTAL.lock().unwrap()
}

/// Detect the graphics memory again (at launch, and after llama.cpp is installed).
/// Blocking.
pub fn refresh_known_total(server: Option<&Path>) {
    let total = memory(server).map(|m| m.total_mib);
    *KNOWN_TOTAL.lock().unwrap() = total;
}

fn nvidia_memory() -> Option<Memory> {
    let out = std::process::Command::new("nvidia-smi")
        .args(["--query-gpu=memory.total,memory.free", "--format=csv,noheader,nounits"])
        .output()
        .ok()
        .filter(|o| o.status.success())?;
    parse_nvidia_memory(&String::from_utf8_lossy(&out.stdout))
}

pub(crate) fn parse_nvidia_memory(text: &str) -> Option<Memory> {
    let rows: Vec<(u64, u64)> = text
        .lines()
        .filter_map(|l| {
            let (t, f) = l.split_once(',')?;
            Some((t.trim().parse().ok()?, f.trim().parse().ok()?))
        })
        .collect();
    let total_mib = rows.first()?.0;
    let free_mib = rows.iter().map(|r| r.1).min()?;
    Some(Memory { total_mib, free_mib })
}

/// amdgpu's `mem_info_vram_total`/`_used` (bytes), for the card with the most
/// memory; integrated GPUs' small carve-outs (under 2 GiB) don't count.
fn amd_memory(root: &Path) -> Option<Memory> {
    let read = |p: PathBuf| std::fs::read_to_string(p).ok().and_then(|s| s.trim().parse::<u64>().ok());
    drm_cards(root)
        .into_iter()
        .filter(|dev| std::fs::read_to_string(dev.join("vendor")).is_ok_and(|v| v.trim() == "0x1002"))
        .filter_map(|dev| {
            let total = read(dev.join("mem_info_vram_total"))?;
            let used = read(dev.join("mem_info_vram_used")).unwrap_or(0);
            Some(Memory { total_mib: total >> 20, free_mib: total.saturating_sub(used) >> 20 })
        })
        .filter(|m| m.total_mib >= 2048)
        .max_by_key(|m| m.total_mib)
}

/// A device llama-server can use, as `--list-devices` prints it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Device {
    /// "CUDA", "ROCm", "Vulkan", ...
    pub backend: String,
    pub name: String,
    pub total_mib: u64,
    pub free_mib: u64,
}

/// `llama-server --list-devices`' lines: `  Vulkan0: AMD Radeon RX 7900 XTX (RADV
/// NAVI31) (24560 MiB, 23000 MiB free)`.
pub fn parse_devices(text: &str) -> Vec<Device> {
    static RE: std::sync::LazyLock<regex::Regex> = std::sync::LazyLock::new(|| {
        regex::Regex::new(r"^\s*([A-Za-z]+)\d+: (.*) \((\d+) MiB, (\d+) MiB free\)\s*$").unwrap()
    });
    text.lines()
        .filter_map(|l| RE.captures(l))
        .filter_map(|c| {
            Some(Device {
                backend: c[1].to_string(),
                name: c[2].to_string(),
                total_mib: c[3].parse().ok()?,
                free_mib: c[4].parse().ok()?,
            })
        })
        .collect()
}

/// Run `server --list-devices` (ROCm's libraries on the path for a ROCm build),
/// stopping it after `timeout`. Blocking.
pub fn list_devices(server: &Path, timeout: Duration) -> anyhow::Result<Vec<Device>> {
    use std::io::Read;
    let mut cmd = std::process::Command::new(server);
    cmd.arg("--list-devices")
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped());
    if let Some(p) = rocm_library_path(server) {
        cmd.env("LD_LIBRARY_PATH", p);
    }
    let mut child = cmd.spawn()?;
    let mut out = child.stdout.take().unwrap();
    let mut err = child.stderr.take().unwrap();
    let reader = std::thread::spawn(move || {
        let mut s = String::new();
        let _ = out.read_to_string(&mut s);
        let mut e = String::new();
        let _ = err.read_to_string(&mut e);
        s + &e
    });
    let start = Instant::now();
    loop {
        if child.try_wait()?.is_some() {
            break;
        }
        if start.elapsed() > timeout {
            let _ = child.kill();
            let _ = child.wait();
            anyhow::bail!("llama-server --list-devices didn't answer within {} s", timeout.as_secs());
        }
        std::thread::sleep(Duration::from_millis(50));
    }
    let text = reader.join().unwrap_or_default();
    Ok(parse_devices(&text))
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
        let m = parse_nvidia_memory("24576, 20000\n8192, 6000\n").unwrap();
        assert_eq!(m, Memory { total_mib: 24576, free_mib: 6000 });
    }

    #[test]
    fn override_stands_in_for_detection() {
        let g = from_override("nvidia:13.0:7.5");
        let n = g.nvidia.unwrap();
        assert_eq!((n.driver_cuda, n.min_compute), (Some((13, 0)), Some((7, 5))));
        assert!(from_override("vulkan").vulkan_loader);
        assert_eq!(from_override("none"), Gpus::default());
        let amd = from_override("amd:gfx1100:rocm");
        assert_eq!(amd.gfx, vec!["gfx1100"]);
        assert!(amd.rocm_usable());
        assert!(!from_override("amd:gfx1100").rocm_usable());
    }

    #[test]
    fn describes_the_graphics() {
        let g = Gpus { nvidia: parse_nvidia("NVIDIA GeForce RTX 4080 SUPER, 8.9, 16376", "CUDA Version: 13.0"), ..Default::default() };
        assert_eq!(g.describe(), "NVIDIA GeForce RTX 4080 SUPER, 16 GB, driver supports CUDA 13.0");
        let g = Gpus { others: vec!["AMD"], vulkan_loader: true, ..Default::default() };
        assert_eq!(g.describe(), "AMD graphics (Vulkan)");
        assert_eq!(from_override("amd:gfx1100:rocm").describe(), "AMD graphics (gfx1100; ROCm, Vulkan)");
        assert_eq!(Gpus::default().describe(), "none found (models run on the CPU)");
    }

    #[test]
    fn names_gfx_targets() {
        assert_eq!(gfx_name(110000).as_deref(), Some("gfx1100"));
        assert_eq!(gfx_name(100300).as_deref(), Some("gfx1030"));
        assert_eq!(gfx_name(120001).as_deref(), Some("gfx1201"));
        assert_eq!(gfx_name(90010).as_deref(), Some("gfx90a"));
        assert_eq!(gfx_name(90402).as_deref(), Some("gfx942"));
        assert_eq!(gfx_name(0), None);
    }

    /// A fake root with an AMD card (24 GiB, 4 GiB used), its iGPU, the KFD nodes
    /// and ROCm in /opt.
    fn amd_root() -> tempfile::TempDir {
        let root = tempfile::tempdir().unwrap();
        let w = |p: &str, s: &str| {
            let p = root.path().join(p);
            std::fs::create_dir_all(p.parent().unwrap()).unwrap();
            std::fs::write(p, s).unwrap();
        };
        w("sys/class/drm/card1/device/vendor", "0x1002\n");
        w("sys/class/drm/card1/device/mem_info_vram_total", &format!("{}\n", 24u64 << 30));
        w("sys/class/drm/card1/device/mem_info_vram_used", &format!("{}\n", 4u64 << 30));
        w("sys/class/drm/card0/device/vendor", "0x1002\n");
        w("sys/class/drm/card0/device/mem_info_vram_total", &format!("{}\n", 512u64 << 20));
        w("sys/class/drm/card0-DP-1/enabled", "enabled\n");
        w("sys/class/kfd/kfd/topology/nodes/0/properties", "cpu_cores_count 16\ngfx_target_version 0\n");
        w("sys/class/kfd/kfd/topology/nodes/1/properties", "simd_count 192\ngfx_target_version 110000\n");
        w("sys/class/kfd/kfd/topology/nodes/2/properties", "gfx_target_version 110003\n");
        w("opt/rocm-7.1.0/lib/libamdhip64.so.7", "");
        root
    }

    #[test]
    fn reads_amd_cards_from_sysfs() {
        let root = amd_root();
        assert_eq!(sysfs_vendors(root.path()), vec!["AMD"]);
        assert_eq!(kfd_targets(root.path()), vec!["gfx1100", "gfx1103"]);
        assert_eq!(rocm_lib_dir(root.path()), Some(root.path().join("opt/rocm-7.1.0/lib")));
        // The discrete card, not the integrated one.
        assert_eq!(amd_memory(root.path()), Some(Memory { total_mib: 24 << 10, free_mib: 20 << 10 }));
        let empty = tempfile::tempdir().unwrap();
        assert_eq!(rocm_lib_dir(empty.path()), None);
        assert_eq!(amd_memory(empty.path()), None);
    }

    #[test]
    fn reads_list_devices() {
        let text = "load_backend: loaded Vulkan backend\nAvailable devices:\n  Vulkan0: AMD Radeon RX 7900 XTX (RADV NAVI31) (24560 MiB, 23000 MiB free)\n  Vulkan1: Intel(R) Graphics (RPL-S) (31000 MiB, 30000 MiB free)\n";
        let d = parse_devices(text);
        assert_eq!(d.len(), 2);
        assert_eq!(d[0], Device { backend: "Vulkan".into(), name: "AMD Radeon RX 7900 XTX (RADV NAVI31)".into(), total_mib: 24560, free_mib: 23000 });
        let d = parse_devices("Available devices:\n  ROCm0: AMD Radeon RX 7900 XTX (24560 MiB, 24000 MiB free)\n");
        assert_eq!(d[0].backend, "ROCm");
        assert!(parse_devices("Available devices:\n").is_empty());
    }
}
