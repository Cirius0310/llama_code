//! Files pane: open files in tabs (markdown rendered, with an outline), next to
//! a gitignore-aware project tree with a filter (`?text` searches file contents).

use std::path::{Path, PathBuf};

use dioxus::prelude::*;

use super::PaneHeader;
use crate::ui::diffview::CodeBlock;
use crate::ui::highlight;
use crate::ui::icons::Icon;
use crate::ui::markdown;
use crate::ui::state::use_app;
use crate::ui::widgets::{MenuItem, Popover, set_input_value};

/// Files listed when filtering (the walk stops after this many).
const MAX_WALK: usize = 20_000;
const MAX_RESULTS: usize = 200;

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

fn project_files(project: &Path) -> impl Iterator<Item = PathBuf> {
    ignore::WalkBuilder::new(project)
        .hidden(false)
        .require_git(false)
        .filter_entry(|e| e.file_name() != ".git")
        .build()
        .flatten()
        .filter(|e| e.file_type().is_some_and(|t| t.is_file()))
        .map(|e| e.into_path())
        .take(MAX_WALK)
}

/// Files whose path contains every word of `query` (case-insensitive), shortest first.
pub fn filter_files(project: &Path, query: &str) -> Vec<PathBuf> {
    let words: Vec<String> = query.split_whitespace().map(str::to_lowercase).collect();
    let mut hits: Vec<PathBuf> = project_files(project)
        .filter(|p| {
            let rel = p
                .strip_prefix(project)
                .unwrap_or(p)
                .to_string_lossy()
                .to_lowercase();
            words.iter().all(|w| rel.contains(w))
        })
        .collect();
    // Matches in the file name first, then shorter paths.
    let last = words.last().cloned().unwrap_or_default();
    hits.sort_by_key(|p| {
        let name = p
            .file_name()
            .map(|n| n.to_string_lossy().to_lowercase())
            .unwrap_or_default();
        (!name.contains(&last), p.components().count(), p.clone())
    });
    hits.truncate(MAX_RESULTS);
    hits
}

/// Text files containing `needle` (case-insensitive) and how many lines match.
/// Largest file shown in the viewer or searched.
const MAX_PREVIEW: u64 = 2_000_000;

/// A file's text for the viewer, or why it isn't shown. Checks the size before
/// reading, so clicking a model or a video doesn't load gigabytes.
fn read_preview(file: &Path) -> Result<String, String> {
    let meta = std::fs::metadata(file).map_err(|e| e.to_string())?;
    if !meta.is_file() {
        return Err("Not a regular file".into());
    }
    if meta.len() > MAX_PREVIEW {
        return Err("File is too large to preview".into());
    }
    let b = std::fs::read(file).map_err(|e| e.to_string())?;
    if b.iter().take(8192).any(|&c| c == 0) {
        return Err("Binary file".into());
    }
    Ok(String::from_utf8_lossy(&b).to_string())
}

pub fn search_contents(project: &Path, needle: &str) -> Vec<(PathBuf, usize)> {
    let needle = needle.to_lowercase();
    if needle.is_empty() {
        return Vec::new();
    }
    let mut out = Vec::new();
    for p in project_files(project) {
        if std::fs::metadata(&p).map_or(true, |m| m.len() > MAX_PREVIEW) {
            continue;
        }
        let Ok(bytes) = std::fs::read(&p) else {
            continue;
        };
        if bytes.iter().take(8192).any(|&b| b == 0) {
            continue;
        }
        let n = String::from_utf8_lossy(&bytes)
            .lines()
            .filter(|l| l.to_lowercase().contains(&needle))
            .count();
        if n > 0 {
            out.push((p, n));
            if out.len() >= MAX_RESULTS {
                break;
            }
        }
    }
    out
}

/// Markdown headings: (level, text).
pub fn outline(md: &str) -> Vec<(u8, String)> {
    use pulldown_cmark::{Event, Parser, Tag, TagEnd};
    let mut out = Vec::new();
    let mut cur: Option<(u8, String)> = None;
    for ev in Parser::new_ext(md, markdown::options()) {
        match ev {
            Event::Start(Tag::Heading { level, .. }) => cur = Some((level as u8, String::new())),
            Event::Text(t) | Event::Code(t) => {
                if let Some((_, s)) = cur.as_mut() {
                    s.push_str(&t);
                }
            }
            Event::End(TagEnd::Heading(_)) => out.extend(cur.take()),
            _ => {}
        }
    }
    out
}

fn is_markdown(p: &Path) -> bool {
    p.extension()
        .is_some_and(|e| e.eq_ignore_ascii_case("md") || e.eq_ignore_ascii_case("markdown"))
}

fn file_name(p: &Path) -> String {
    p.file_name()
        .map(|n| n.to_string_lossy().to_string())
        .unwrap_or_default()
}

#[component]
pub fn FilesPane(wide: bool, on_expand: EventHandler<MouseEvent>) -> Element {
    let mut app = use_app();
    let project = app.session.read().project.clone();
    let mut tabs = use_signal(Vec::<PathBuf>::new);
    let mut active = use_signal(|| None::<PathBuf>);
    let open_file = move |p: PathBuf| {
        if !tabs.read().contains(&p) {
            tabs.write().push(p.clone());
        }
        active.set(Some(p));
    };
    let mut close_file = move |p: PathBuf| {
        let mut t = tabs.write();
        if let Some(i) = t.iter().position(|x| *x == p) {
            t.remove(i);
            if active.read().as_ref() == Some(&p) {
                active.set(t.get(i).or(t.get(i.saturating_sub(1))).cloned());
            }
        }
    };
    let name = file_name(&project);
    let name = if name.is_empty() { "/".to_string() } else { name };

    let Some(file) = active() else {
        return rsx! {
            PaneHeader { title: rsx! { span { "{name}" } }, wide, on_expand }
            div { class: "pane-body files-only",
                FileBrowser { project: project.clone(), selected: None::<PathBuf>, on_open: open_file }
            }
        };
    };

    let open_tabs = tabs.read().clone();
    rsx! {
        div { class: "pane-head file-tabs-head",
            div { class: "file-tabs",
                for t in open_tabs.into_iter() {
                    div { key: "{t.display()}", class: if t == file { "file-tab active" } else { "file-tab" },
                        title: "{t.display()}",
                        onclick: {
                            let t = t.clone();
                            move |_| active.set(Some(t.clone()))
                        },
                        span { class: "ellipsis", "{file_name(&t)}" }
                        button { class: "file-tab-x", title: "Close file",
                            onclick: {
                                let t = t.clone();
                                move |e: MouseEvent| { e.stop_propagation(); close_file(t.clone()) }
                            },
                            Icon { name: "close", size: 13 }
                        }
                    }
                }
            }
            div { class: "pane-actions",
                button { class: "tb-btn small", title: if wide { "Shrink" } else { "Expand" }, onclick: move |e| on_expand.call(e), Icon { name: "expand", size: 16 } }
                button { class: "tb-btn small", title: "Close", onclick: move |_| app.pane.set(None), Icon { name: "close", size: 17 } }
            }
        }
        div { class: "files-split",
            FileView { key: "{file.display()}", file: file.clone(), project: project.clone() }
            div { class: "files-side",
                FileBrowser { project: project.clone(), selected: Some(file.clone()), on_open: open_file }
            }
        }
    }
}

#[component]
fn FileView(file: PathBuf, project: PathBuf) -> Element {
    let app = use_app();
    let dark = app.config.read().theme != "light";
    let md = is_markdown(&file);
    let mut source = use_signal(|| false);
    let mut show_outline = use_signal(|| true);
    let rel = file
        .strip_prefix(&project)
        .unwrap_or(&file)
        .display()
        .to_string();
    // Read again only when the file (or its modification time) changes, not on
    // every render.
    let stamp = std::fs::metadata(&file).and_then(|m| m.modified()).ok();
    let shown = file.clone();
    let content = use_memo(use_reactive!(|(shown, stamp)| {
        let _ = stamp;
        read_preview(&shown)
    }))();
    let headings = match (&content, md) {
        (Ok(t), true) => outline(t),
        _ => Vec::new(),
    };
    let base = file.parent().map(Path::to_path_buf).unwrap_or(project.clone());
    let path_str = file.display().to_string();
    let f2 = file.clone();
    let f3 = file.clone();
    rsx! {
        div { class: "file-view",
            div { class: "file-bar",
                span { class: "file-path ellipsis", title: "{file.display()}", "{rel}" }
                div { class: "pane-actions",
                    if md {
                        button { class: if source() { "tb-btn small on" } else { "tb-btn small" },
                            title: if source() { "Show preview" } else { "Show source" },
                            onclick: move |_| source.set(!source()),
                            Icon { name: "code", size: 16 }
                        }
                        if !source() && !headings.is_empty() {
                            button { class: if show_outline() { "tb-btn small on" } else { "tb-btn small" },
                                title: "Outline", onclick: move |_| show_outline.set(!show_outline()),
                                Icon { name: "outline", size: 16 }
                            }
                        }
                    }
                    Popover { id: "file-menu", placement: "below-right",
                        trigger: rsx! { button { class: "tb-btn small", title: "More", Icon { name: "dots", size: 17 } } },
                        MenuItem { label: "Copy path", onclick: move |_| {
                            document::eval(&format!("navigator.clipboard.writeText({})", serde_json::to_string(&path_str).unwrap_or_default()));
                        } }
                        MenuItem { label: "Open in default app", onclick: move |_| { crate::ui::widgets::open_external(f2.clone()); } }
                        MenuItem { label: "Show in folder", onclick: move |_| {
                            if let Some(d) = f3.parent() { crate::ui::widgets::open_external(d.to_path_buf()); }
                        } }
                    }
                }
            }
            div { class: "file-content",
                match content {
                    Err(e) => rsx! { div { class: "pane-empty", "{e}" } },
                    Ok(text) if md && !source() => rsx! {
                        if show_outline() && !headings.is_empty() {
                            nav { class: "outline",
                                div { class: "outline-rail",
                                    for (i, (lvl, _)) in headings.iter().enumerate() {
                                        span { key: "{i}", class: "outline-dash l{lvl}" }
                                    }
                                }
                                div { class: "outline-list",
                                    for (i, (lvl, h)) in headings.iter().cloned().enumerate() {
                                        button { key: "{i}", class: "outline-item l{lvl}",
                                            onclick: move |_| {
                                                document::eval(&format!(
                                                    "document.querySelectorAll('.file-md :is(h1,h2,h3,h4,h5,h6)')[{i}]?.scrollIntoView({{block: 'start', behavior: 'smooth'}})"
                                                ));
                                            },
                                            "{h}"
                                        }
                                    }
                                }
                            }
                        }
                        div { class: "md file-md", dangerous_inner_html: markdown::to_html_in(&text, dark, Some(&base), None) }
                    },
                    Ok(text) => rsx! { CodeBlock { code: text, hint: highlight::hint_for_path(&rel), dark, max_height: 100000 } },
                }
            }
        }
    }
}

/// Filter box above either the tree or the matching files.
#[component]
fn FileBrowser(project: PathBuf, selected: Option<PathBuf>, on_open: EventHandler<PathBuf>) -> Element {
    let mut query = use_signal(String::new);
    let p2 = project.clone();
    // Re-run when the query or the project changes.
    let results = use_resource(use_reactive!(|p2| {
        let q = query();
        let p = p2.clone();
        async move {
            let q = q.trim().to_string();
            if q.is_empty() {
                return None;
            }
            // Content search reads the whole project: wait for typing to pause
            // (a newer query drops this future before the scan starts).
            if q.starts_with('?') {
                tokio::time::sleep(std::time::Duration::from_millis(250)).await;
            }
            tokio::task::spawn_blocking(move || match q.strip_prefix('?') {
                Some(text) => search_contents(&p, text.trim()),
                None => filter_files(&p, &q).into_iter().map(|f| (f, 0)).collect(),
            })
            .await
            .ok()
        }
    }));
    let q = query();
    rsx! {
        div { class: "files-filter",
            Icon { name: "search", size: 15 }
            input { id: "files-filter", placeholder: "Filter, or ? to search in files", spellcheck: false,
                oninput: move |e| query.set(e.value()),
                onkeydown: move |e: KeyboardEvent| if e.key() == Key::Escape {
                    set_input_value("files-filter", "");
                    query.set(String::new());
                },
            }
        }
        div { class: "tree",
            if q.trim().is_empty() {
                TreeDir { dir: project.clone(), depth: 0, selected: selected.clone(), on_open }
            } else {
                match results.read().clone() {
                    Some(Some(list)) if list.is_empty() => rsx! { div { class: "tree-note", "No matching files" } },
                    Some(Some(list)) => rsx! {
                        for (path, n) in list.into_iter() {
                            button { key: "{path.display()}",
                                class: if selected.as_ref() == Some(&path) { "tree-row hit selected" } else { "tree-row hit" },
                                title: "{path.display()}",
                                onclick: {
                                    let path = path.clone();
                                    move |_| on_open.call(path.clone())
                                },
                                Icon { name: "file", size: 15 }
                                span { class: "ellipsis", "{file_name(&path)}" }
                                span { class: "tree-dir ellipsis",
                                    "{path.parent().and_then(|d| d.strip_prefix(&project).ok()).map(|d| d.display().to_string()).unwrap_or_default()}"
                                }
                                if n > 0 { span { class: "tree-count", "{n}" } }
                            }
                        }
                    },
                    _ => rsx! { div { class: "tree-note", "Searching…" } },
                }
            }
        }
    }
}

#[component]
fn TreeDir(dir: PathBuf, depth: usize, selected: Option<PathBuf>, on_open: EventHandler<PathBuf>) -> Element {
    let entries = list_dir(&dir);
    rsx! {
        for (is_dir, path) in entries.into_iter() {
            TreeNode { key: "{path.display()}", path, is_dir, depth, selected: selected.clone(), on_open }
        }
    }
}

#[component]
fn TreeNode(path: PathBuf, is_dir: bool, depth: usize, selected: Option<PathBuf>, on_open: EventHandler<PathBuf>) -> Element {
    // Folders on the way to the open file start expanded.
    let contains_selected = is_dir && selected.as_ref().is_some_and(|s| s.starts_with(&path));
    let mut open = use_signal(move || contains_selected);
    let name = file_name(&path);
    let pad = 8 + depth * 14;
    let is_sel = selected.as_ref() == Some(&path);
    let p2 = path.clone();
    rsx! {
        button { class: if is_sel { "tree-row selected" } else { "tree-row" }, style: "padding-left: {pad}px",
            onclick: move |_| if is_dir { open.set(!open()) } else { on_open.call(p2.clone()) },
            if is_dir {
                Icon { name: if open() { "chevron-down" } else { "chevron-right" }, size: 13 }
            } else {
                span { class: "tree-spacer" }
                Icon { name: "file", size: 15 }
            }
            span { class: "ellipsis", "{name}" }
        }
        if is_dir && open() {
            TreeDir { dir: path.clone(), depth: depth + 1, selected: selected.clone(), on_open }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn filters_searches_and_outlines() {
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path();
        std::fs::create_dir_all(p.join("src/ui")).unwrap();
        std::fs::write(p.join("src/ui/files.rs"), "fn tree() {}\n// TODO tree\n").unwrap();
        std::fs::write(p.join("src/main.rs"), "fn main() {}\n").unwrap();
        std::fs::write(p.join("README.md"), "# Title\n\nText\n\n## Install `it`\n").unwrap();
        let names = |v: Vec<PathBuf>| v.iter().map(|x| file_name(x)).collect::<Vec<_>>();
        assert_eq!(names(filter_files(p, "files")), ["files.rs"]);
        assert_eq!(names(filter_files(p, "src rs")), ["main.rs", "files.rs"]);
        let found = search_contents(p, "TREE");
        assert_eq!(found.len(), 1);
        assert_eq!(found[0].1, 2);
        assert_eq!(
            outline(&std::fs::read_to_string(p.join("README.md")).unwrap()),
            [(1, "Title".to_string()), (2, "Install it".to_string())]
        );
    }
}
