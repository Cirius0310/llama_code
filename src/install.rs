//! Desktop integration: install the binary, icon and a `.desktop` launcher so the
//! app shows up in the application menu (KDE, GNOME, ...).

use std::path::{Path, PathBuf};

use anyhow::{Context, Result};

use crate::config::write_atomic;

/// Name used for the installed binary, icon, desktop file and window class.
pub const APP_ID: &str = "llama-code";

pub const ICON_SVG: &[u8] = include_bytes!("../assets/icons/llama-code.svg");
const ICON_PNGS: &[(u32, &[u8])] = &[
    (16, include_bytes!("../assets/icons/llama-code-16.png")),
    (32, include_bytes!("../assets/icons/llama-code-32.png")),
    (48, include_bytes!("../assets/icons/llama-code-48.png")),
    (64, include_bytes!("../assets/icons/llama-code-64.png")),
    (128, include_bytes!("../assets/icons/llama-code-128.png")),
    (256, include_bytes!("../assets/icons/llama-code-256.png")),
    (512, include_bytes!("../assets/icons/llama-code-512.png")),
];
/// Window icon.
pub const ICON_256: &[u8] = include_bytes!("../assets/icons/llama-code-256.png");

/// Where things go: `~/.local/bin` and `~/.local/share` by default.
pub struct Targets {
    pub bin_dir: PathBuf,
    pub data_dir: PathBuf,
}

impl Targets {
    pub fn user() -> Result<Self> {
        let home = dirs::home_dir().context("no home directory")?;
        Ok(Self {
            bin_dir: dirs::executable_dir().unwrap_or_else(|| home.join(".local/bin")),
            data_dir: dirs::data_dir().unwrap_or_else(|| home.join(".local/share")),
        })
    }
    pub fn binary(&self) -> PathBuf {
        self.bin_dir.join(APP_ID)
    }
    pub fn desktop_file(&self) -> PathBuf {
        self.data_dir
            .join("applications")
            .join(format!("{APP_ID}.desktop"))
    }
    fn icon_files(&self) -> Vec<(PathBuf, &'static [u8])> {
        let hicolor = self.data_dir.join("icons/hicolor");
        let mut v: Vec<(PathBuf, &'static [u8])> = ICON_PNGS
            .iter()
            .map(|(s, bytes)| (hicolor.join(format!("{s}x{s}/apps/{APP_ID}.png")), *bytes))
            .collect();
        v.push((
            hicolor.join(format!("scalable/apps/{APP_ID}.svg")),
            ICON_SVG,
        ));
        v
    }
}

pub fn desktop_entry(binary: &Path) -> String {
    format!(
        "[Desktop Entry]
Type=Application
Name=Llama Code
GenericName=Coding Agent
Comment=Local coding agent powered by llama.cpp
Exec={}
Icon={APP_ID}
Terminal=false
Categories=Development;IDE;
Keywords=llama;llm;ai;agent;code;
StartupNotify=true
StartupWMClass={APP_ID}
Actions=compatible-drawing;

[Desktop Action compatible-drawing]
Name=Llama Code (compatible drawing)
Exec={} --compatible-display
",
        binary.display(),
        binary.display()
    )
}

/// Copy `exe` and write the icon and launcher. Returns the files written.
pub fn install_to(exe: &Path, t: &Targets) -> Result<Vec<PathBuf>> {
    use std::os::unix::fs::PermissionsExt;
    let mut written = Vec::new();
    let bin = t.binary();
    if std::fs::canonicalize(exe).ok() != std::fs::canonicalize(&bin).ok() {
        let bytes = std::fs::read(exe).with_context(|| format!("reading {}", exe.display()))?;
        write_atomic(&bin, &bytes)?;
    }
    std::fs::set_permissions(&bin, std::fs::Permissions::from_mode(0o755))?;
    written.push(bin.clone());
    for (path, bytes) in t.icon_files() {
        write_atomic(&path, bytes)?;
        written.push(path);
    }
    let desktop = t.desktop_file();
    write_atomic(&desktop, desktop_entry(&bin).as_bytes())?;
    written.push(desktop);
    Ok(written)
}

/// Remove what `install_to` wrote. Returns the files removed.
pub fn uninstall_from(t: &Targets) -> Vec<PathBuf> {
    let mut paths = vec![t.binary(), t.desktop_file()];
    paths.extend(t.icon_files().into_iter().map(|(p, _)| p));
    paths
        .into_iter()
        .filter(|p| std::fs::remove_file(p).is_ok())
        .collect()
}

/// Tell the desktop about new or removed launchers and icons (best effort).
fn refresh_caches(t: &Targets) {
    let quiet = |cmd: &str, args: &[&str]| {
        let _ = std::process::Command::new(cmd)
            .args(args)
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .status();
    };
    let apps = t.data_dir.join("applications");
    let icons = t.data_dir.join("icons/hicolor");
    quiet("update-desktop-database", &[&apps.to_string_lossy()]);
    quiet(
        "gtk-update-icon-cache",
        &["-f", "-t", &icons.to_string_lossy()],
    );
    quiet("kbuildsycoca6", &["--noincremental"]);
    quiet("kbuildsycoca5", &["--noincremental"]);
}

/// Where distribution packages (.deb, .rpm) put the binary.
pub const PACKAGED_BINARY: &str = "/usr/bin/llama-code";

pub fn install() -> Result<()> {
    let t = Targets::user()?;
    let exe = std::env::current_exe()?;
    // A copy in ~/.local/bin would hide the package's binary and its updates.
    if exe == Path::new(PACKAGED_BINARY) {
        println!("Llama Code is installed by your package manager: its launcher is in the application menu already.");
        println!("To set up the Chrome extension, run `{APP_ID} setup-chrome` or use Settings → Web.");
        return Ok(());
    }
    let mut written = install_to(&exe, &t)?;
    refresh_caches(&t);
    // Chrome's side of "Your Chrome" (Settings > Web): the extension's files and
    // the native host, run from the installed binary.
    if crate::tools::chrome::find().is_some() {
        match crate::tools::extension::set_up(&t.binary()) {
            Ok(dir) => written.push(dir),
            Err(e) => eprintln!("warning: setting up the Chrome extension failed: {e}"),
        }
    }
    println!("Installed Llama Code:");
    for p in &written {
        println!("  {}", p.display());
    }
    let on_path =
        std::env::var_os("PATH").is_some_and(|p| std::env::split_paths(&p).any(|d| d == t.bin_dir));
    if !on_path {
        println!(
            "Note: {} is not on your PATH; the menu launcher works anyway.",
            t.bin_dir.display()
        );
    }
    println!("Open it from your application menu (Development > Llama Code) or run `{APP_ID}`.");
    Ok(())
}

pub fn uninstall() -> Result<()> {
    let t = Targets::user()?;
    let mut removed = uninstall_from(&t);
    removed.extend(crate::tools::extension::remove());
    refresh_caches(&t);
    if removed.is_empty() {
        println!("Nothing to remove.");
    } else {
        println!("Removed:");
        for p in removed {
            println!("  {}", p.display());
        }
        println!("Settings, sessions and models were kept.");
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn packaged_launcher_matches_the_installed_one() {
        // packaging/llama-code.desktop goes into the .deb and .rpm.
        let packaged = include_str!("../packaging/llama-code.desktop");
        assert_eq!(packaged, desktop_entry(Path::new(APP_ID)));
        // The right-click action for a window that stays blank.
        let installed = desktop_entry(Path::new("/home/u/.local/bin/llama-code"));
        assert!(installed.contains("Actions=compatible-drawing;\n"), "{installed}");
        assert!(installed.contains("[Desktop Action compatible-drawing]\nName=Llama Code (compatible drawing)\nExec=/home/u/.local/bin/llama-code --compatible-display\n"), "{installed}");
    }

    #[test]
    fn compatible_drawing_flag_parses() {
        use clap::Parser;
        let cli = crate::cli::Cli::try_parse_from(["llama-code", "--compatible-display"]).unwrap();
        assert!(cli.compatible_display && cli.command.is_none());
        assert!(!crate::cli::Cli::try_parse_from(["llama-code"]).unwrap().compatible_display);
    }

    #[test]
    fn installs_and_uninstalls_launcher() {
        let dir = tempfile::tempdir().unwrap();
        let exe = dir.path().join("build/llama_code");
        std::fs::create_dir_all(exe.parent().unwrap()).unwrap();
        std::fs::write(&exe, b"#!/bin/sh\n").unwrap();
        let t = Targets {
            bin_dir: dir.path().join("bin"),
            data_dir: dir.path().join("share"),
        };
        let written = install_to(&exe, &t).unwrap();
        assert_eq!(written.len(), 1 + ICON_PNGS.len() + 1 + 1);
        assert_eq!(std::fs::read(t.binary()).unwrap(), b"#!/bin/sh\n");
        let entry = std::fs::read_to_string(t.desktop_file()).unwrap();
        assert!(entry.contains(&format!("Exec={}", t.binary().display())));
        assert!(entry.contains("Icon=llama-code") && entry.contains("StartupWMClass=llama-code"));
        assert!(
            t.data_dir
                .join("icons/hicolor/256x256/apps/llama-code.png")
                .is_file()
        );
        // Installing again (e.g. from the installed binary itself) is fine.
        install_to(&t.binary(), &t).unwrap();
        let removed = uninstall_from(&t);
        assert_eq!(removed.len(), written.len());
        assert!(!t.desktop_file().exists() && !t.binary().exists());
    }
}
