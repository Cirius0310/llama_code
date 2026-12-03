//! What the app needs from the system and how to install what is missing, for
//! this distribution's package manager: `llama_code doctor`, Settings → System,
//! and the check before building llama.cpp from source (`build_latest`).

use std::path::{Path, PathBuf};

use crate::config::LlamaFrom;
use crate::llama::build::which;
use crate::llama::gpu::Gpus;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Level {
    /// The app needs it.
    Needed,
    /// Building llama.cpp from source needs it (only then).
    SourceBuild,
    /// A feature needs it.
    Optional,
}

/// Something to install, named per distribution in [`packages`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Pkg {
    Bash,
    Git,
    Cmake,
    Compiler,
    Ninja,
    CudaToolkit,
    VulkanDev,
    Rocm,
    Chromium,
    Pdftotext,
    Python,
    XdgUtils,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Check {
    pub name: &'static str,
    /// Where it was found (a path, a version); `None` when it is missing.
    pub found: Option<String>,
    /// What it is for, as a sentence fragment ("the agent's Bash tool").
    pub purpose: String,
    pub level: Level,
    pub pkg: Pkg,
}

impl Check {
    pub fn ok(&self) -> bool {
        self.found.is_some()
    }
}

fn found(path: Option<PathBuf>) -> Option<String> {
    path.map(|p| p.display().to_string())
}

fn first_of(names: &[&str]) -> Option<PathBuf> {
    names.iter().find_map(|n| which(n))
}

fn nvcc() -> Option<PathBuf> {
    which("nvcc").or_else(|| {
        let p = PathBuf::from("/usr/local/cuda/bin/nvcc");
        p.is_file().then_some(p)
    })
}

fn git() -> Check {
    Check { name: "Git", found: found(which("git")), purpose: "the Diff pane and branch menu, ComfyUI, and builds from source".into(), level: Level::Needed, pkg: Pkg::Git }
}

fn cmake() -> Check {
    Check { name: "CMake", found: found(which("cmake")), purpose: "configures the llama.cpp build".into(), level: Level::SourceBuild, pkg: Pkg::Cmake }
}

fn compiler() -> Check {
    let c = first_of(&["cc", "gcc", "clang"]);
    let cxx = first_of(&["c++", "g++", "clang++"]);
    let found = match (c, cxx) {
        (Some(_), Some(cxx)) => Some(cxx.display().to_string()),
        _ => None,
    };
    Check { name: "C/C++ compiler", found, purpose: "compiles llama.cpp".into(), level: Level::SourceBuild, pkg: Pkg::Compiler }
}

/// The checks, for the chosen way of getting llama.cpp and this computer's graphics
/// (which decide the source build's GPU toolkit).
pub fn checks(gpus: &Gpus) -> Vec<Check> {
    let mut v = vec![
        Check { name: "Bash", found: found(which("bash")), purpose: "runs the agent's commands".into(), level: Level::Needed, pkg: Pkg::Bash },
        git(),
        cmake(),
        compiler(),
        Check { name: "Ninja", found: found(which("ninja")), purpose: "makes builds from source faster (CMake's own Makefiles work too)".into(), level: Level::Optional, pkg: Pkg::Ninja },
    ];
    if gpus.nvidia.is_some() {
        v.push(Check { name: "CUDA toolkit", found: found(nvcc()), purpose: "builds llama.cpp for NVIDIA cards (without it the build is for Vulkan or the CPU)".into(), level: Level::SourceBuild, pkg: Pkg::CudaToolkit });
    } else if !gpus.others.is_empty() {
        let found = which("glslc").filter(|_| crate::llama::build::vulkan_sdk());
        v.push(Check { name: "Vulkan headers and glslc", found: found.map(|p| p.display().to_string()), purpose: "builds llama.cpp for the graphics card (without them the build is for the CPU)".into(), level: Level::SourceBuild, pkg: Pkg::VulkanDev });
    }
    if !gpus.gfx.is_empty() {
        let found = gpus.rocm.as_ref().map(|d| match crate::llama::build::hipconfig() {
            Some(h) => format!("{} (HIP SDK: {})", d.display(), h.display()),
            None => d.display().to_string(),
        });
        v.push(Check { name: "ROCm", found, purpose: "lets llama.cpp use ROCm instead of Vulkan on this AMD card (official builds need ROCm 7's runtime; builds from source its HIP SDK)".into(), level: Level::Optional, pkg: Pkg::Rocm });
    }
    let chrome = crate::tools::chrome::find().map(|i| match i.brand {
        Some(b) => format!("{} ({b})", i.exe.display()),
        None => i.exe.display().to_string(),
    });
    v.extend([
        Check { name: "Chrome or Chromium", found: chrome.clone(), purpose: chrome_purpose(chrome.is_none(), &crate::tools::chrome::sandboxed()), level: Level::Optional, pkg: Pkg::Chromium },
        Check { name: "pdftotext", found: found(which("pdftotext")), purpose: "WebFetch reads PDFs with it".into(), level: Level::Optional, pkg: Pkg::Pdftotext },
        Check { name: "Python 3 or uv", found: found(first_of(&["uv", "python3"])), purpose: "image generation (the app's own ComfyUI)".into(), level: Level::Optional, pkg: Pkg::Python },
        Check { name: "xdg-open", found: found(which("xdg-open")), purpose: "opens links and files in other apps".into(), level: Level::Optional, pkg: Pkg::XdgUtils },
    ]);
    v
}

/// What Chrome is for, and the Flatpak or Snap browsers found when no other is.
fn chrome_purpose(missing: bool, sandboxed: &[String]) -> String {
    let what = "Google searches, and pages that need a browser";
    if missing && !sandboxed.is_empty() {
        format!("{what} (found {}, which the app can't use yet: the sandbox keeps the extension's helper and the app's browser profile out)", list(&sandboxed.iter().map(String::as_str).collect::<Vec<_>>()))
    } else {
        what.into()
    }
}

/// Whether `c` must be there for llama.cpp got the way `from` says.
pub fn needed(c: &Check, from: LlamaFrom) -> bool {
    match c.level {
        Level::Needed => true,
        Level::SourceBuild => from == LlamaFrom::Source,
        Level::Optional => false,
    }
}

/// What a build from source can't do without (no `nvidia-smi`: a missing CUDA
/// toolkit only means a build for Vulkan or the CPU).
pub fn missing_for_source_build() -> Vec<Check> {
    [git(), cmake(), compiler()].into_iter().filter(|c| !c.ok()).collect()
}

/// "a, b and c".
pub fn list(names: &[&str]) -> String {
    match names {
        [] => String::new(),
        [one] => one.to_string(),
        [rest @ .., last] => format!("{} and {last}", rest.join(", ")),
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Distro {
    Debian,
    Ubuntu,
    Fedora,
    Arch,
    Suse,
    Other,
}

impl Distro {
    pub fn detect() -> Distro {
        let text = std::fs::read_to_string("/etc/os-release")
            .or_else(|_| std::fs::read_to_string("/usr/lib/os-release"))
            .unwrap_or_default();
        Distro::parse(&text)
    }

    /// From os-release's `ID` and `ID_LIKE`.
    pub fn parse(os_release: &str) -> Distro {
        let field = |k: &str| {
            os_release
                .lines()
                .find_map(|l| l.strip_prefix(&format!("{k}=")))
                .map(|v| v.trim().trim_matches('"').to_lowercase())
                .unwrap_or_default()
        };
        let id = field("ID");
        let like = field("ID_LIKE");
        let words: Vec<&str> = std::iter::once(id.as_str()).chain(like.split_whitespace()).collect();
        let has = |w: &str| words.contains(&w);
        if has("ubuntu") {
            Distro::Ubuntu
        } else if has("debian") {
            Distro::Debian
        } else if has("fedora") || has("rhel") || has("centos") {
            Distro::Fedora
        } else if has("arch") {
            Distro::Arch
        } else if words.iter().any(|w| w.starts_with("opensuse") || *w == "suse" || *w == "sles") {
            Distro::Suse
        } else {
            Distro::Other
        }
    }
}

/// The distribution's packages for `pkg` (`None`: not in its repositories).
pub fn packages(d: &Distro, pkg: Pkg) -> Option<&'static [&'static str]> {
    use Distro::*;
    use Pkg::*;
    Some(match (pkg, d) {
        (_, Other) => return None,
        (Bash, _) => &["bash"],
        (Git, _) => &["git"],
        (Cmake, _) => &["cmake"],
        (Compiler, Debian | Ubuntu) => &["build-essential"],
        (Compiler, Arch) => &["base-devel"],
        (Compiler, Fedora | Suse) => &["gcc", "gcc-c++", "make"],
        (Ninja, Debian | Ubuntu | Fedora) => &["ninja-build"],
        (Ninja, Arch | Suse) => &["ninja"],
        (CudaToolkit, Debian | Ubuntu) => &["nvidia-cuda-toolkit"],
        (CudaToolkit, Arch) => &["cuda"],
        // NVIDIA's own repository (developer.nvidia.com/cuda-downloads).
        (CudaToolkit, Fedora | Suse) => return None,
        (VulkanDev, Debian | Ubuntu) => &["libvulkan-dev", "glslc"],
        (VulkanDev, Fedora) => &["vulkan-headers", "vulkan-loader-devel", "glslc"],
        (VulkanDev, Arch) => &["vulkan-headers", "vulkan-icd-loader", "shaderc"],
        (VulkanDev, Suse) => &["vulkan-devel", "shaderc"],
        // Several GB, and the version matters (official builds need ROCm 7): AMD's
        // own instructions, not one line among the extras.
        (Rocm, _) => return None,
        // Ubuntu's Chromium is a snap, which the extension can't reach.
        (Chromium, Ubuntu) => return None,
        (Chromium, _) => &["chromium"],
        (Pdftotext, Debian | Ubuntu | Fedora) => &["poppler-utils"],
        (Pdftotext, Arch) => &["poppler"],
        (Pdftotext, Suse) => &["poppler-tools"],
        (Python, Debian | Ubuntu) => &["python3", "python3-venv"],
        (Python, Arch) => &["python"],
        (Python, Fedora | Suse) => &["python3"],
        (XdgUtils, _) => &["xdg-utils"],
    })
}

/// The command that installs what `checks` lack (the missing ones whose packages
/// this distribution has), e.g. `sudo apt install cmake build-essential`.
pub fn install_command(d: &Distro, checks: &[Check]) -> Option<String> {
    let mut pkgs: Vec<&str> = Vec::new();
    for c in checks.iter().filter(|c| !c.ok()) {
        for p in packages(d, c.pkg).unwrap_or(&[]) {
            if !pkgs.contains(p) {
                pkgs.push(p);
            }
        }
    }
    if pkgs.is_empty() {
        return None;
    }
    let pm = match d {
        Distro::Debian | Distro::Ubuntu => "sudo apt install",
        Distro::Fedora => "sudo dnf install",
        Distro::Arch => "sudo pacman -S --needed",
        Distro::Suse => "sudo zypper install",
        Distro::Other => return None,
    };
    Some(format!("{pm} {}", pkgs.join(" ")))
}

/// The system in a line: "Debian GNU/Linux 13 (trixie), KDE on Wayland".
pub fn system_line() -> String {
    let text = std::fs::read_to_string("/etc/os-release").unwrap_or_default();
    let name = text
        .lines()
        .find_map(|l| l.strip_prefix("PRETTY_NAME="))
        .map(|v| v.trim().trim_matches('"').to_string())
        .unwrap_or_else(|| "Linux".into());
    let env = |k: &str| std::env::var(k).ok().filter(|v| !v.is_empty());
    let session = if env("WAYLAND_DISPLAY").is_some() {
        "Wayland"
    } else if env("DISPLAY").is_some() {
        "X11"
    } else {
        "no display"
    };
    match env("XDG_CURRENT_DESKTOP") {
        Some(desk) => format!("{name}, {} on {session}", desk.replace(':', "/")),
        None => format!("{name}, {session}"),
    }
}

/// Free space on the disk that holds `path` (or its nearest existing folder).
pub fn free_bytes(path: &Path) -> Option<u64> {
    use std::os::unix::ffi::OsStrExt;
    let dir = path.ancestors().find(|p| p.exists())?;
    let c = std::ffi::CString::new(dir.as_os_str().as_bytes()).ok()?;
    // SAFETY: statvfs fills the struct we pass; the path is a valid C string.
    unsafe {
        let mut s: libc::statvfs = std::mem::zeroed();
        (libc::statvfs(c.as_ptr(), &mut s) == 0).then(|| s.f_bavail as u64 * s.f_frsize as u64)
    }
}

/// MiB as GiB with one decimal ("16.0 GiB"), as graphics memory is counted.
pub fn gib(mib: u64) -> String {
    format!("{:.1} GiB", mib as f64 / 1024.0)
}

pub fn gb(bytes: u64) -> String {
    let g = bytes as f64 / 1e9;
    if g >= 1000.0 { format!("{:.1} TB", g / 1000.0) } else { format!("{g:.0} GB") }
}

/// Print the report (`llama_code doctor`). Whether everything needed is there.
pub fn print_report(from: LlamaFrom) -> bool {
    let gpus = crate::llama::gpu::detect();
    let checks = checks(&gpus);
    let distro = Distro::detect();
    let row = |k: &str, v: String| println!("{k:<12}{v}");
    println!("Llama Code {}\n", env!("CARGO_PKG_VERSION"));
    row("System", system_line());
    row("Graphics", gpus.describe());
    let server = crate::llama::build::server_binary();
    if let Some(m) = crate::llama::gpu::memory(server.as_deref()) {
        row("GPU memory", format!("{}, {} free", gib(m.total_mib), gib(m.free_mib)));
    }
    let how = match from {
        LlamaFrom::Release => "official builds",
        LlamaFrom::Source => "built from source",
    };
    let installed = crate::llama::build::installed_info()
        .map(|i| i.describe())
        .unwrap_or_else(|| "not installed yet".into());
    row("llama.cpp", format!("{installed} (gets {how}: Settings → llama.cpp)"));
    if let Some(g) = crate::llama::build::mem_total_gib() {
        row("Memory", format!("{g} GiB"));
    }
    let data = crate::config::data_dir();
    if let Some(free) = free_bytes(&data) {
        row("Disk", format!("{} free for {}", gb(free), data.display()));
    }
    let groups = [
        ("Needed", Level::Needed),
        (
            if from == LlamaFrom::Source {
                "Building llama.cpp from source"
            } else {
                "Building llama.cpp from source (not in use: the app downloads official builds)"
            },
            Level::SourceBuild,
        ),
        ("Optional", Level::Optional),
    ];
    for (title, level) in groups {
        println!("\n{title}");
        for c in checks.iter().filter(|c| c.level == level) {
            let mark = match (c.ok(), needed(c, from)) {
                (true, _) => "✓",
                (false, true) => "✗",
                (false, false) => "-",
            };
            let what = c.found.clone().unwrap_or_else(|| "not found".into());
            println!("  {mark} {:<26}{what}\n      {}", c.name, c.purpose);
        }
    }
    let missing: Vec<Check> = checks.iter().filter(|c| !c.ok() && needed(c, from)).cloned().collect();
    let extras: Vec<Check> = checks.iter().filter(|c| !c.ok() && !needed(c, from) && c.level == Level::Optional).cloned().collect();
    let say = |what: &str, list: &[Check]| {
        if list.is_empty() {
            return;
        }
        match install_command(&distro, list) {
            Some(cmd) => println!("\n{what}:\n  {cmd}"),
            None => {
                let names: Vec<&str> = list.iter().map(|c| c.name).collect();
                println!("\n{what}: {} (from your distribution's packages)", self::list(&names));
            }
        }
    };
    say("To install what's missing", &missing);
    say("Optional extras", &extras);
    if missing.is_empty() {
        println!("\nEverything the app needs is here.");
    }
    missing.is_empty()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn check(name: &'static str, pkg: Pkg, ok: bool) -> Check {
        Check { name, found: ok.then(|| "/usr/bin/x".into()), purpose: "".into(), level: Level::Optional, pkg }
    }

    #[test]
    fn reads_the_distribution() {
        assert_eq!(Distro::parse("NAME=\"Debian GNU/Linux\"\nID=debian\n"), Distro::Debian);
        assert_eq!(Distro::parse("ID=ubuntu\nID_LIKE=debian\n"), Distro::Ubuntu);
        assert_eq!(Distro::parse("ID=linuxmint\nID_LIKE=\"ubuntu debian\"\n"), Distro::Ubuntu);
        assert_eq!(Distro::parse("ID=pop\nID_LIKE=\"ubuntu debian\"\n"), Distro::Ubuntu);
        assert_eq!(Distro::parse("ID=fedora\n"), Distro::Fedora);
        assert_eq!(Distro::parse("ID=\"rocky\"\nID_LIKE=\"rhel centos fedora\"\n"), Distro::Fedora);
        assert_eq!(Distro::parse("ID=arch\n"), Distro::Arch);
        assert_eq!(Distro::parse("ID=endeavouros\nID_LIKE=arch\n"), Distro::Arch);
        assert_eq!(Distro::parse("ID=cachyos\nID_LIKE=arch\n"), Distro::Arch);
        assert_eq!(Distro::parse("ID=\"opensuse-tumbleweed\"\nID_LIKE=\"opensuse suse\"\n"), Distro::Suse);
        assert_eq!(Distro::parse("ID=nixos\n"), Distro::Other);
        assert_eq!(Distro::parse(""), Distro::Other);
    }

    #[test]
    fn install_command_names_only_what_is_missing() {
        let checks = [
            check("CMake", Pkg::Cmake, false),
            check("C/C++ compiler", Pkg::Compiler, false),
            check("Git", Pkg::Git, true),
            check("pdftotext", Pkg::Pdftotext, false),
        ];
        assert_eq!(install_command(&Distro::Debian, &checks).unwrap(), "sudo apt install cmake build-essential poppler-utils");
        assert_eq!(install_command(&Distro::Fedora, &checks).unwrap(), "sudo dnf install cmake gcc gcc-c++ make poppler-utils");
        assert_eq!(install_command(&Distro::Arch, &checks).unwrap(), "sudo pacman -S --needed cmake base-devel poppler");
        assert_eq!(install_command(&Distro::Suse, &checks).unwrap(), "sudo zypper install cmake gcc gcc-c++ make poppler-tools");
        assert_eq!(install_command(&Distro::Other, &checks), None);
        // Nothing missing, or nothing the repositories have.
        assert_eq!(install_command(&Distro::Debian, &checks[2..3]), None);
        assert_eq!(install_command(&Distro::Fedora, &[check("CUDA toolkit", Pkg::CudaToolkit, false)]), None);
        assert_eq!(install_command(&Distro::Ubuntu, &[check("Chrome or Chromium", Pkg::Chromium, false)]), None);
    }

    #[test]
    fn source_build_tools_are_needed_only_for_source_builds() {
        let cmake = Check { level: Level::SourceBuild, ..check("CMake", Pkg::Cmake, false) };
        assert!(needed(&cmake, LlamaFrom::Source));
        assert!(!needed(&cmake, LlamaFrom::Release));
        let bash = Check { level: Level::Needed, ..check("Bash", Pkg::Bash, true) };
        assert!(needed(&bash, LlamaFrom::Release));
        assert!(!needed(&check("pdftotext", Pkg::Pdftotext, false), LlamaFrom::Source));
    }

    #[test]
    fn chrome_check_names_sandboxed_browsers() {
        assert_eq!(chrome_purpose(false, &["Chromium (Snap)".into()]), "Google searches, and pages that need a browser");
        let p = chrome_purpose(true, &["Chromium (Snap)".into(), "Brave (Flatpak)".into()]);
        assert!(p.contains("found Chromium (Snap) and Brave (Flatpak), which the app can't use yet"), "{p}");
    }

    #[test]
    fn lists_names() {
        assert_eq!(list(&["CMake"]), "CMake");
        assert_eq!(list(&["Git", "CMake", "a C/C++ compiler"]), "Git, CMake and a C/C++ compiler");
        assert_eq!(gb(1_234_000_000_000), "1.2 TB");
        assert_eq!(gb(52_000_000_000), "52 GB");
        assert_eq!(gib(16376), "16.0 GiB");
    }
}
