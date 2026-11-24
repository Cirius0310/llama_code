//! Files pane: gitignore-aware project tree with a read-only viewer.

use std::path::{Path, PathBuf};

use dioxus::prelude::*;

use super::PaneHeader;
use crate::ui::diffview::CodeBlock;
use crate::ui::highlight;
use crate::ui::icons::Icon;
use crate::ui::state::use_app;

fn list_dir(dir: &Path) -> Vec<(bool, PathBuf)> {
    let mut out: Vec<(bool, PathBuf)> = ignore::WalkBuilder::new(dir)
        .max_depth(Some(1))
        .hidden(false)
        .require_git(false)
        .filter_entry(|e| e.file_name() != ".git")
        .build()
        .flatten()
        .filter(|e| e.depth() == 1)
        .map(|e| (e.file_type().is_some_and(|t| t.is_dir()), e.into_path()))
        .collect();
    out.sort_by(|a, b| {
        b.0.cmp(&a.0).then_with(|| {
            a.1.file_name()
                .map(|n| n.to_ascii_lowercase())
                .cmp(&b.1.file_name().map(|n| n.to_ascii_lowercase()))
        })
    });
    out
}

#[component]
pub fn FilesPane(wide: bool, on_expand: EventHandler<MouseEvent>) -> Element {
    let app = use_app();
    let dark = app.config.read().theme != "light";
    let project = app.session.read().project.clone();
    let mut selected = use_signal(|| None::<PathBuf>);
    let name = project
        .file_name()
        .map(|n| n.to_string_lossy().to_string())
        .unwrap_or_else(|| "/".into());

    if let Some(file) = selected() {
        let rel = file
            .strip_prefix(&project)
            .unwrap_or(&file)
            .display()
            .to_string();
        let content = match std::fs::read(&file) {
            Ok(b) if b.len() > 2_000_000 => Err("File is too large to preview".to_string()),
            Ok(b) if b.iter().take(8192).any(|&c| c == 0) => Err("Binary file".to_string()),
            Ok(b) => Ok(String::from_utf8_lossy(&b).to_string()),
            Err(e) => Err(e.to_string()),
        };
        return rsx! {
            PaneHeader {
                title: rsx! {
                    button { class: "tb-btn small", title: "Back to files", onclick: move |_| selected.set(None), Icon { name: "back", size: 16 } }
                    span { class: "ellipsis", "{rel}" }
                },
                wide, on_expand,
            }
            div { class: "pane-body",
                match content {
                    Ok(text) => rsx! { CodeBlock { code: text, hint: highlight::hint_for_path(&rel), dark, max_height: 100000 } },
                    Err(e) => rsx! { div { class: "pane-empty", "{e}" } },
                }
            }
        };
    }

    rsx! {
        PaneHeader { title: rsx! { span { "{name}" } }, wide, on_expand }
        div { class: "pane-body tree",
            TreeDir { dir: project.clone(), depth: 0, on_open: move |p| selected.set(Some(p)) }
        }
    }
}

#[component]
fn TreeDir(dir: PathBuf, depth: usize, on_open: EventHandler<PathBuf>) -> Element {
    let entries = list_dir(&dir);
    rsx! {
        for (is_dir, path) in entries.into_iter() {
            TreeNode { key: "{path.display()}", path, is_dir, depth, on_open }
        }
    }
}

#[component]
fn TreeNode(path: PathBuf, is_dir: bool, depth: usize, on_open: EventHandler<PathBuf>) -> Element {
    let mut open = use_signal(|| false);
    let name = path
        .file_name()
        .map(|n| n.to_string_lossy().to_string())
        .unwrap_or_default();
    let pad = 10 + depth * 16;
    let p2 = path.clone();
    rsx! {
        button { class: "tree-row", style: "padding-left: {pad}px",
            onclick: move |_| if is_dir { open.set(!open()) } else { on_open.call(p2.clone()) },
            if is_dir {
                Icon { name: if open() { "chevron-down" } else { "chevron-right" }, size: 13 }
                Icon { name: "folder", size: 15 }
            } else {
                span { class: "tree-spacer" }
                Icon { name: "file", size: 15 }
            }
            span { class: "ellipsis", "{name}" }
        }
        if is_dir && open() {
            TreeDir { dir: path.clone(), depth: depth + 1, on_open }
        }
    }
}
