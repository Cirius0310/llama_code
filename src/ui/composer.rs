//! Message input bar, queued messages, model / mode menus, context ring.

use std::path::PathBuf;

use dioxus::prelude::*;

use super::actions;
use super::icons::Icon;
use super::state::{Draft, View, use_app, use_core};
use super::widgets::{MenuHeading, MenuItem, MenuSeparator, Popover, set_input_value};
use crate::agent::permissions::PermissionMode;
use crate::config::ModelSource;
use crate::llama::server::model_alias;
use crate::models::download::{self, human_size};

/// Split "Qwen3-4B-Instruct-2507-Q4_K_M" into ("Qwen3-4B-Instruct-2507", "Q4_K_M").
pub fn split_quant(stem: &str) -> (String, String) {
    // A split model's first file: `…-UD-Q8_K_XL-00001-of-00002`.
    let shard = regex::Regex::new(r"-\d{5}-of-\d{5}$").unwrap();
    let stem = shard.find(stem).map_or(stem, |m| &stem[..m.start()]);
    let re =
        regex::Regex::new(r"(?i)[-_.]((?:UD-)?(?:I?Q\d[\w]*|BF16|F16|F32|MXFP4\w*)(?:[-_.]mtp)?)$")
            .unwrap();
    match re.captures(stem) {
        Some(c) => {
            let m = c.get(0).unwrap();
            (stem[..m.start()].to_string(), c[1].to_string())
        }
        None => (stem.to_string(), String::new()),
    }
}

fn mode_short(m: PermissionMode) -> &'static str {
    match m {
        PermissionMode::Ask => "Ask",
        PermissionMode::AcceptEdits => "Accept edits",
        PermissionMode::Plan => "Plan",
        PermissionMode::Bypass => "Bypass permissions",
    }
}

fn mode_hint(m: PermissionMode) -> &'static str {
    match m {
        PermissionMode::Ask => "Ask before edits and commands",
        PermissionMode::AcceptEdits => "Edit files without asking",
        PermissionMode::Plan => "Explore, then propose a plan to approve",
        PermissionMode::Bypass => "Run everything without asking",
    }
}

/// JS that forwards pasted or dropped image files to Rust as data URLs.
const IMAGE_INPUT_JS: &str = r#"
// The composer is mounted again after visiting other pages: install the page
// listeners once, and point them at the newest composer's channel.
window.__lcSendImage = (url) => dioxus.send(url);
if (!window.__lcComposerInstalled) {
  window.__lcComposerInstalled = true;
  const send = (file) => {
      if (!file || !file.type || !file.type.startsWith('image/')) return false;
      const r = new FileReader();
      r.onload = () => window.__lcSendImage(r.result);
      r.readAsDataURL(file);
      return true;
  };
  const handleFiles = (files, e) => {
      let any = false;
      for (const f of files) { if (send(f)) any = true; }
      if (any) e.preventDefault();
  };
  document.addEventListener('paste', (e) => {
      if (!e.target.closest || !e.target.closest('.composer')) return;
      handleFiles(e.clipboardData ? e.clipboardData.files : [], e);
  }, true);
  document.addEventListener('dragover', (e) => {
      if (e.target.closest && e.target.closest('.composer-wrap')) { e.preventDefault(); document.querySelector('.composer')?.classList.add('dropping'); }
  }, true);
  document.addEventListener('dragleave', () => document.querySelector('.composer')?.classList.remove('dropping'), true);
  document.addEventListener('drop', (e) => {
      document.querySelector('.composer')?.classList.remove('dropping');
      if (!e.target.closest || !e.target.closest('.composer-wrap')) return;
      handleFiles(e.dataTransfer ? e.dataTransfer.files : [], e);
  }, true);
  // Grow the input with its content, wrapped lines included (up to the CSS max-height).
  const fit = () => {
      const t = document.getElementById('cmp-input');
      if (!t) return;
      t.style.height = 'auto';
      t.style.height = t.scrollHeight + 'px';
  };
  document.addEventListener('input', (e) => { if (e.target.id === 'cmp-input') fit(); }, true);
  new ResizeObserver(fit).observe(document.body);
}
await new Promise(() => {});
"#;

/// Largest image accepted (as a data URL).
const MAX_IMAGE_BYTES: usize = 20 * 1024 * 1024;

#[component]
pub fn Composer() -> Element {
    let mut app = use_app();
    let core = use_core();
    let mut text = use_signal(String::new);
    let mut images = use_signal(Vec::<String>::new);
    let running = (app.running)();
    // Another session's run is active: this one can be typed in, not sent.
    let read_only = (app.read_only)();
    let queue = app.queue.read().clone();
    let core_a = core.clone();
    let core_b = core.clone();
    let can_send =
        !read_only && (!text.read().trim().is_empty() || !images.read().is_empty());

    // Each session keeps its own unsent text and images: a message drafted in a
    // read-only session mustn't go to the running one when the user switches.
    let mut drafts = use_signal(std::collections::HashMap::<String, Draft>::new);
    let mut draft_of = use_signal(|| app.session_id.peek().clone());
    use_effect(move || {
        let id = (app.session_id)();
        let left = draft_of.peek().clone();
        if id == left {
            return;
        }
        let draft = Draft {
            text: text.peek().clone(),
            images: images.peek().clone(),
        };
        let next = {
            let mut d = drafts.write();
            if draft.text.trim().is_empty() && draft.images.is_empty() {
                d.remove(&left);
            } else {
                d.insert(left, draft);
            }
            d.remove(&id).unwrap_or_default()
        };
        set_input_value("cmp-input", &next.text);
        text.set(next.text);
        images.set(next.images);
        draft_of.set(id);
    });

    // Paste / drag-and-drop listener (installed once).
    use_hook(move || {
        spawn(async move {
            let mut ev = document::eval(IMAGE_INPUT_JS);
            while let Ok(url) = ev.recv::<String>().await {
                if url.len() > MAX_IMAGE_BYTES {
                    app.run.write().error = Some("That image is larger than 20 MB.".into());
                } else if url.starts_with("data:image/") {
                    images.write().push(url);
                }
            }
        });
    });

    let mut submit = move |core: std::sync::Arc<super::state::Core>| {
        let draft = Draft {
            text: text(),
            images: images(),
        };
        if draft.text.trim().is_empty() && draft.images.is_empty() {
            return;
        }
        // Kept in the composer until the other session's run ends.
        if *app.read_only.peek() {
            return;
        }
        if !draft.images.is_empty()
            && let Some(e) = actions::image_support_error(&app.config.read())
        {
            app.run.write().error = Some(e);
            return;
        }
        text.set(String::new());
        images.set(Vec::new());
        set_input_value("cmp-input", "");
        if app.run.read().running {
            app.queue.write().push(draft);
        } else {
            actions::submit(app, core, draft);
        }
    };
    let typed = text.read().trim().to_string();
    let slash_hits: Vec<(&str, &str)> =
        if typed.starts_with('/') && !typed.contains(' ') && images.read().is_empty() {
            actions::COMMANDS
                .iter()
                .copied()
                .filter(|(c, _)| c.starts_with(typed.as_str()))
                .collect()
        } else {
            Vec::new()
        };
    let core_c = core.clone();
    let attached = images.read().clone();

    rsx! {
        div { class: "composer-wrap",
            if !slash_hits.is_empty() {
                div { class: "slash-menu",
                    for (cmd, desc) in slash_hits.into_iter() {
                        {
                            let core = core_c.clone();
                            rsx! {
                                button { key: "{cmd}", class: "slash-item",
                                    onclick: move |_| {
                                        text.set(String::new());
                                        set_input_value("cmp-input", "");
                                        let d = Draft { text: cmd.to_string(), images: Vec::new() };
                                        if *app.read_only.peek() {
                                            return;
                                        }
                                        if app.run.read().running {
                                            app.queue.write().push(d);
                                        } else {
                                            actions::submit(app, core.clone(), d);
                                        }
                                    },
                                    // Like Claude's list: the name after the slash typed, its
                                    // description beside the highlighted one.
                                    span { class: "slash-cmd", "{cmd.trim_start_matches('/')}" }
                                    span { class: "slash-desc", "{desc}" }
                                }
                            }
                        }
                    }
                }
            }
            if !queue.is_empty() {
                div { class: "queued",
                    for (i, q) in queue.into_iter().enumerate() {
                        div { key: "{i}", class: "queued-item",
                            span { class: "queued-label", "Queued" }
                            if !q.images.is_empty() {
                                span { class: "queued-label", Icon { name: "image", size: 14 } "{q.images.len()}" }
                            }
                            span { class: "queued-text", "{q.text}" }
                            button { class: "queued-x", title: "Remove",
                                onclick: move |_| { if i < app.queue.read().len() { app.queue.write().remove(i); } },
                                Icon { name: "close", size: 13 }
                            }
                        }
                    }
                }
            }
            div { class: "composer",
                if !attached.is_empty() {
                    div { class: "attachments",
                        for (i, url) in attached.into_iter().enumerate() {
                            div { key: "{i}", class: "attachment",
                                img { src: "{url}", alt: "attached image", title: "Open image",
                                    onclick: move |_| {
                                        let items: Vec<super::blocks::ViewImage> = images
                                            .read()
                                            .iter()
                                            .enumerate()
                                            .map(|(k, u)| super::blocks::ViewImage { key: format!("d{k}"), name: "Attached image".into(), url: u.clone() })
                                            .collect();
                                        let mut viewer = app.viewer;
                                        viewer.set(Some((items, i)));
                                    } }
                                button { class: "attachment-x", title: "Remove image",
                                    onclick: move |_| { if i < images.read().len() { images.write().remove(i); } },
                                    Icon { name: "close", size: 12 }
                                }
                            }
                        }
                    }
                }
                div { class: "composer-row",
                    Popover { id: "attach-menu", placement: "above-left",
                        trigger: rsx! { button { class: "cmp-icon", title: "Add", Icon { name: "plus", size: 20 } } },
                        MenuItem { label: "Add images…", icon: "image", onclick: move |_| {
                            spawn(async move {
                                let Some(files) = rfd::AsyncFileDialog::new()
                                    .add_filter("Images", &["png", "jpg", "jpeg", "webp", "gif", "bmp"])
                                    .pick_files()
                                    .await
                                else { return };
                                for f in files {
                                    let p = f.path().to_path_buf();
                                    match tokio::task::spawn_blocking(move || crate::agent::image_data_url(&p)).await {
                                        Ok(Ok(url)) if url.len() <= MAX_IMAGE_BYTES => images.write().push(url),
                                        Ok(Ok(_)) => app.run.write().error = Some("That image is larger than 20 MB.".into()),
                                        Ok(Err(e)) => app.run.write().error = Some(e.to_string()),
                                        Err(e) => app.run.write().error = Some(e.to_string()),
                                    }
                                }
                            });
                        } }
                        MenuItem { label: "Mention a file…", icon: "file", onclick: move |_| {
                            let project = app.session.read().project.clone();
                            spawn(async move {
                                if let Some(f) = rfd::AsyncFileDialog::new().set_directory(&project).pick_file().await {
                                    let p = f.path().to_path_buf();
                                    let shown = p.strip_prefix(&project).map(|r| r.to_path_buf()).unwrap_or(p);
                                    let cur = text();
                                    let sep = if cur.is_empty() || cur.ends_with(' ') { "" } else { " " };
                                    let v = format!("{cur}{sep}@{} ", shown.display());
                                    set_input_value("cmp-input", &v);
                                    text.set(v);
                                }
                            });
                        } }
                        MenuItem { label: "Change project folder…", icon: "folder", onclick: move |_| actions::pick_project(app) }
                    }
                    textarea {
                        class: "cmp-input",
                        rows: "1",
                        placeholder: if running { "Enter to queue" } else if read_only { "Write your next message; send it once the other session finishes" } else { "Describe a task or ask a question" },
                        id: "cmp-input",
                        autofocus: true,
                        oninput: move |e| text.set(e.value()),
                        onkeydown: move |e: KeyboardEvent| {
                            if e.key() == Key::Enter && !e.modifiers().shift() {
                                e.prevent_default();
                                submit(core_a.clone());
                            }
                        },
                    }
                    if running {
                        button { class: "cmp-icon stop", title: "Stop", onclick: move |_| actions::stop(app), Icon { name: "stop", size: 18 } }
                    } else {
                        button { class: if can_send { "cmp-send has-tip ready" } else { "cmp-send has-tip" }, "aria-label": "Send", disabled: !can_send,
                            onclick: move |_| submit(core_b.clone()),
                            Icon { name: "enter", size: 19 }
                            span { class: "tip send-tip",
                                span { class: "send-row", span { "Send" } span { class: "kbd", Icon { name: "enter", size: 13 } } }
                                span { class: "send-row muted", span { "New line" } span { class: "keys", span { class: "kbd", "Shift" } span { class: "kbd", Icon { name: "enter", size: 13 } } } }
                            }
                        }
                    }
                }
            }
            div { class: "cmp-meta",
                FolderMenu {}
                ModelMenu {}
                ModeMenu {}
                ContextRing {}
            }
        }
    }
}

/// One row of the folder menu.
#[derive(Clone, Debug, PartialEq)]
enum FolderChoice {
    NoFolder,
    Folder(PathBuf),
}

/// The rows the folder menu lists for `query`: "No folder" and the recent
/// folders (the current one first if it fell off the list) whose name or path
/// contains it, and a typed path to an existing folder.
fn folder_choices(current: &std::path::Path, recent: &[PathBuf], query: &str, home: Option<&std::path::Path>) -> Vec<FolderChoice> {
    let q = query.trim().to_lowercase();
    let mut folders: Vec<PathBuf> = Vec::new();
    if !crate::scratch::is_no_folder(current) && !recent.iter().any(|p| p == current) {
        folders.push(current.to_path_buf());
    }
    folders.extend(recent.iter().filter(|p| p.is_dir()).cloned());
    let mut out: Vec<FolderChoice> = Vec::new();
    if q.is_empty() || "no folder".contains(&q) {
        out.push(FolderChoice::NoFolder);
    }
    out.extend(
        folders
            .into_iter()
            .filter(|p| q.is_empty() || p.to_string_lossy().to_lowercase().contains(&q))
            .map(FolderChoice::Folder),
    );
    // "/some/path" or "~/code/x" typed out.
    let typed = query.trim();
    let typed = match (typed.strip_prefix('~'), home) {
        (Some(rest), Some(h)) => Some(h.join(rest.trim_start_matches('/'))),
        _ if typed.starts_with('/') => Some(PathBuf::from(typed)),
        _ => None,
    };
    if let Some(p) = typed.filter(|p| p.is_dir()) {
        // Without a trailing slash or "/./".
        let p: PathBuf = p.components().collect();
        if !out.contains(&FolderChoice::Folder(p.clone())) {
            out.push(FolderChoice::Folder(p));
        }
    }
    out
}

/// A new session's folder at the left of the row under the composer, with
/// Claude's menu: a search field, "No folder", the recent folders, "Open
/// folder…" and, in a git repository, the branch to work on.
#[component]
fn FolderMenu() -> Element {
    let app = use_app();
    let mut menu = app.menu;
    let mut query = use_signal(String::new);
    let mut branch_rev = use_signal(|| 0u32);
    let mut switching = use_signal(|| false);
    let (empty, project) = {
        let s = app.session.read();
        (s.is_empty(), s.project.clone())
    };
    let p2 = project.clone();
    let git = use_resource(use_reactive!(|p2| {
        let _ = branch_rev();
        let p = p2.clone();
        async move { super::panes::diff::git_branches(&p).await }
    }));
    if !empty || (app.running)() {
        return rsx! {};
    }
    let open = menu.read().as_deref() == Some("folder-menu");
    let path = project.display().to_string();
    let name = actions::folder_name(&project);
    let no_folder = crate::scratch::is_no_folder(&project);
    // Only read the disk while the menu is open.
    let choices = if open {
        let recent = app.config.read().recent_projects.clone();
        folder_choices(&project, &recent, &query.read(), dirs::home_dir().as_deref())
    } else {
        Vec::new()
    };
    let searching = !query.read().trim().is_empty();
    // Enter picks the first match of a search.
    let first = choices.first().cloned().filter(|_| searching);
    let show_no_folder = choices.contains(&FolderChoice::NoFolder);
    let folders: Vec<PathBuf> = choices
        .iter()
        .filter_map(|c| match c {
            FolderChoice::Folder(p) => Some(p.clone()),
            FolderChoice::NoFolder => None,
        })
        .collect();
    let pick = move |c: FolderChoice| match c {
        FolderChoice::NoFolder => actions::set_no_folder(app),
        FolderChoice::Folder(p) => actions::set_project(app, p),
    };
    let git = git.read().clone().flatten();
    // Another session's run working in this folder: its checkout stays put.
    let busy = switching()
        || (app.live.read().is_some()
            && app.parked.read().as_ref().is_some_and(|p| p.session.project == project));
    let tip = if busy {
        "A session is running in this folder"
    } else {
        "Switch the folder's checkout to this branch"
    };
    rsx! {
        div { class: "meta-folder-wrap",
            Popover { id: "folder-menu", placement: "above-left",
                trigger: rsx! {
                    button { class: "meta-btn meta-folder", id: "folder-btn", title: "{path}",
                        onclick: move |_| {
                            query.set(String::new());
                            document::eval("setTimeout(() => document.getElementById('folder-search')?.focus(), 30)");
                        },
                        Icon { name: "folder", size: 16 }
                        span { "{name}" }
                        Icon { name: "chevron-down", size: 14 }
                    }
                },
                div { class: "folder-menu",
                    div { class: "folder-search-row", onclick: move |e: MouseEvent| e.stop_propagation(),
                        input { class: "folder-search", id: "folder-search", placeholder: "Search folders…",
                            autocomplete: "off", spellcheck: "false",
                            oninput: move |e| query.set(e.value()),
                            onkeydown: move |e: KeyboardEvent| {
                                if e.key() == Key::Enter {
                                    e.prevent_default();
                                    if let Some(c) = first.clone() {
                                        menu.set(None);
                                        pick(c);
                                    }
                                }
                            },
                        }
                    }
                    if choices.is_empty() {
                        div { class: "menu-note muted folder-none", "No matching folders" }
                    }
                    if show_no_folder {
                        MenuItem { label: "No folder", checked: no_folder,
                            title: "Work in this session's own folder, deleted with it",
                            onclick: move |_| pick(FolderChoice::NoFolder) }
                    }
                    if !searching && !folders.is_empty() {
                        MenuSeparator {}
                        MenuHeading { label: "Recent" }
                    }
                    for p in folders.into_iter() {
                        {
                            let label = actions::folder_name(&p);
                            let title = p.display().to_string();
                            let checked = p == project;
                            rsx! {
                                MenuItem { key: "{title}", label, title, checked,
                                    onclick: move |_| pick(FolderChoice::Folder(p.clone())) }
                            }
                        }
                    }
                    MenuSeparator {}
                    MenuItem { label: "Open folder…", onclick: move |_| actions::pick_project(app) }
                    if let Some((current, branches)) = git {
                        MenuSeparator {}
                        div { class: "menu-sub folder-branch", onmouseenter: move |_| { document::eval(super::widgets::SUBMENU_SIDE_JS); },
                            div { class: "menu-item sub-trigger", onclick: move |e: MouseEvent| e.stop_propagation(),
                                span { class: "menu-label", "Branch" }
                                span { class: "folder-branch-name", "{current}" }
                                Icon { name: "chevron-right", size: 16 }
                            }
                            div { class: "submenu",
                                for b in branches.into_iter() {
                                    {
                                        let checked = b == current;
                                        let project = project.clone();
                                        let branch = b.clone();
                                        rsx! {
                                            MenuItem { key: "{b}", label: "{b}", checked, disabled: busy && !checked,
                                                title: if checked { "" } else { tip },
                                                onclick: move |_| {
                                                    if checked || busy { return; }
                                                    let (project, branch) = (project.clone(), branch.clone());
                                                    switching.set(true);
                                                    spawn(async move {
                                                        if let Err(e) = super::panes::diff::git_switch(&project, &branch).await {
                                                            let mut run = app.run;
                                                            run.write().error = Some(format!("Could not switch to {branch}: {e}"));
                                                        }
                                                        switching.set(false);
                                                        branch_rev += 1;
                                                    });
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

/// "xhigh" -> "Extra high".
pub fn effort_label(level: &str) -> String {
    match level {
        "xhigh" => "Extra high".into(),
        "none" => "None".into(),
        "on" => "On".into(),
        "off" => "Off".into(),
        l => {
            let mut c = l.chars();
            c.next()
                .map(|f| f.to_uppercase().collect::<String>() + c.as_str())
                .unwrap_or_default()
        }
    }
}

#[component]
fn ModelMenu() -> Element {
    let app = use_app();
    let core = use_core();
    let rev = app.models_rev;
    let models = use_resource(move || {
        let _ = rev.read();
        async move {
            tokio::task::spawn_blocking(download::local_models)
                .await
                .unwrap_or_default()
        }
    });
    let (source, current, api_model, mut api_recent, chosen_effort, strata_model) = {
        let cfg = app.config.read();
        (
            cfg.model_source,
            cfg.model_path.clone(),
            cfg.openrouter.model.clone(),
            cfg.openrouter.recent.clone(),
            cfg.effort(),
            cfg.strata.model.clone(),
        )
    };
    let on_api = source == ModelSource::OpenRouter;
    let on_strata = source == ModelSource::Strata;
    // The installed Strata models (read at launch when Strata is installed).
    let strata_models: Vec<(String, String)> = {
        let m = app.strata_models.read();
        m.installed
            .iter()
            .filter(|i| i.ready)
            .map(|i| (i.id.clone(), m.catalog.as_ref().map(|c| c.title_of(&i.id)).unwrap_or_else(|| crate::strata::catalog::title(&i.id))))
            .collect()
    };
    // The model in use is listed even if it isn't among the recent ones.
    if let Some(m) = api_model.as_ref().filter(|m| !api_recent.contains(m)) {
        api_recent.insert(0, m.clone());
    }
    let cur2 = current.clone().filter(|_| !on_api && !on_strata);
    // Re-read when the selected model changes.
    let info = use_resource(use_reactive!(|cur2| {
        let p = cur2.clone();
        async move {
            let p = p?;
            tokio::task::spawn_blocking(move || crate::models::gguf::cached_info(&p))
                .await
                .ok()
                .flatten()
        }
    }));
    let info = info.read().clone().flatten();
    // An OpenRouter model's name and effort levels come from OpenRouter's list.
    let api_info = api_model
        .as_deref()
        .filter(|_| on_api)
        .and_then(crate::openrouter::cached_model);
    // A Strata model's levels are Strata's for its kind.
    let strata_levels = on_strata.then(|| crate::strata::effort_levels_of(strata_model.as_deref()));
    let levels = match (&api_info, &strata_levels) {
        (Some(m), _) => m.effort_levels(),
        (None, Some((l, _))) => l.clone(),
        (None, None) if on_api => Vec::new(),
        (None, None) => info.as_ref().map(|i| i.effort_levels.clone()).unwrap_or_default(),
    };
    let default_effort = match (&api_info, &strata_levels) {
        (Some(m), _) => m.default_effort.clone(),
        (None, Some((_, d))) => Some(d.clone()),
        (None, None) => info.as_ref().and_then(|i| i.default_effort.clone()),
    };
    let chosen = chosen_effort.filter(|e| levels.contains(e));
    // Qwen-style templates only switch thinking on or off.
    let is_switch = levels == ["off", "on"];
    let effective = chosen.clone().or_else(|| default_effort.clone());
    let api_name = |id: &str| {
        crate::openrouter::cached_model(id)
            .map(|m| m.short_name().to_string())
            .unwrap_or_else(|| id.rsplit('/').next().unwrap_or(id).to_string())
    };
    let name = match (on_api, &api_model, &current) {
        _ if on_strata => match strata_model.as_deref() {
            Some(id) => strata_models.iter().find(|(i, _)| i == id).map(|(_, t)| t.clone()).unwrap_or_else(|| crate::strata::catalog::title(id)),
            None => "Choose a model".into(),
        },
        (true, Some(id), _) => api_name(id),
        (false, _, Some(p)) => split_quant(&model_alias(p)).0,
        _ => "Choose a model".into(),
    };
    let mut view = app.view;
    let mut menu = app.menu;
    let list: Vec<download::LocalModel> = models.read().clone().unwrap_or_default();
    let n_local = list.len();
    let n_strata = strata_models.len();
    let list_keys = list.clone();
    let strata_keys: Vec<String> = strata_models.iter().map(|(id, _)| id.clone()).collect();
    let api_keys = api_recent.clone();
    let core_keys = core.clone();
    rsx! {
        Popover { id: "model-menu", placement: "above-right",
            trigger: rsx! {
                button { class: "meta-btn", id: "model-btn",
                    onclick: move |_| { document::eval("setTimeout(() => document.querySelector('.model-menu-keys')?.focus(), 30)"); },
                    span { "{name}" }
                    if let Some(e) = effective.clone().filter(|e| e != "off" && e != "none") {
                        span { class: "meta-dim", if e == "on" { "Thinking" } else { "{effort_label(&e)}" } }
                    }
                }
            },
            div { class: "model-menu-keys", tabindex: "0",
                onkeydown: move |e: KeyboardEvent| {
                    if let Key::Character(c) = e.key()
                        && let Ok(n) = c.parse::<usize>()
                        && n >= 1
                    {
                        if let Some(m) = list_keys.get(n - 1) {
                            actions::select_model(app, m.path.clone());
                            menu.set(None);
                        } else if let Some(id) = strata_keys.get(n - 1 - list_keys.len()) {
                            actions::use_strata_model(app, core_keys.clone(), id);
                            menu.set(None);
                        } else if let Some(id) = api_keys.get(n - 1 - list_keys.len() - strata_keys.len()) {
                            actions::use_openrouter_model(app, core_keys.clone(), id);
                            menu.set(None);
                        }
                    }
                },
                for (i, m) in list.into_iter().enumerate() {
                    {
                        let (n, q) = split_quant(&m.name);
                        let path: PathBuf = m.path.clone();
                        let checked = !on_api && !on_strata && current.as_ref() == Some(&m.path);
                        rsx! {
                            button { key: "{m.path.display()}", class: "model-row", title: "{m.path.display()} · {human_size(m.size)}",
                                onclick: move |_| actions::select_model(app, path.clone()),
                                span { class: "model-row-name", "{n}" }
                                if !q.is_empty() { span { class: "model-row-quant", "{q}" } }
                                span { class: "model-row-right",
                                    if checked { Icon { name: "check", size: 20 } } else if i < 9 { "{i + 1}" }
                                }
                            }
                        }
                    }
                }
                if !strata_models.is_empty() {
                    if n_local > 0 { MenuSeparator {} }
                    MenuHeading { label: "Strata" }
                    for (j, (id, label)) in strata_models.into_iter().enumerate() {
                        {
                            let i = n_local + j;
                            let checked = on_strata && strata_model.as_deref() == Some(id.as_str());
                            let core = core.clone();
                            let id2 = id.clone();
                            rsx! {
                                button { key: "strata:{id}", class: "model-row strata-model-row", title: "{label} with Strata",
                                    onclick: move |_| actions::use_strata_model(app, core.clone(), &id2),
                                    span { class: "model-row-name", "{label}" }
                                    span { class: "model-row-right",
                                        if checked { Icon { name: "check", size: 20 } } else if i < 9 { "{i + 1}" }
                                    }
                                }
                            }
                        }
                    }
                }
                if !api_recent.is_empty() {
                    if n_local + n_strata > 0 { MenuSeparator {} }
                    MenuHeading { label: "OpenRouter" }
                    for (j, id) in api_recent.into_iter().enumerate() {
                        {
                            let i = n_local + n_strata + j;
                            let checked = on_api && api_model.as_deref() == Some(id.as_str());
                            let label = api_name(&id);
                            let core = core.clone();
                            let id2 = id.clone();
                            rsx! {
                                button { key: "or:{id}", class: "model-row api-model-row", title: "{id} on OpenRouter",
                                    onclick: move |_| actions::use_openrouter_model(app, core.clone(), &id2),
                                    span { class: "model-row-name", "{label}" }
                                    span { class: "model-row-right",
                                        if checked { Icon { name: "check", size: 20 } } else if i < 9 { "{i + 1}" }
                                    }
                                }
                            }
                        }
                    }
                }
                div { class: "menu-sep" }
                if !levels.is_empty() {
                    div { class: "menu-sub", onmouseenter: move |_| { document::eval(super::widgets::SUBMENU_SIDE_JS); },
                        div { class: "model-row sub-trigger", onclick: move |e: MouseEvent| e.stop_propagation(),
                            span { class: "model-row-name", if is_switch { "Thinking" } else { "Effort" } }
                            span { class: "model-row-right dim", "{effective.clone().map(|e| effort_label(&e)).unwrap_or_default()}" Icon { name: "chevron-right", size: 16 } }
                        }
                        div { class: "submenu",
                            for l in levels.clone().into_iter() {
                                {
                                    let checked = effective.as_deref() == Some(l.as_str());
                                    let is_default = default_effort.as_deref() == Some(l.as_str());
                                    let level = l.clone();
                                    rsx! {
                                        button { key: "{l}", class: "model-row",
                                            onclick: move |_| actions::set_effort(app, Some(level.clone())),
                                            span { class: "model-row-name", "{effort_label(&l)}" }
                                            if is_default { span { class: "model-row-quant", "default" } }
                                            span { class: "model-row-right", if checked { Icon { name: "check", size: 18 } } }
                                        }
                                    }
                                }
                            }
                        }
                    }
                    div { class: "menu-sep" }
                }
                button { class: "model-row",
                    onclick: move |_| view.set(View::Models),
                    span { class: "model-row-name", if on_api { "Browse models…" } else { "Download models…" } }
                    span { class: "model-row-right dim", Icon { name: "chevron-right", size: 16 } }
                }
            }
        }
    }
}

#[component]
fn ModeMenu() -> Element {
    let app = use_app();
    let core = use_core();
    let mode = app.config.read().permission_mode;
    rsx! {
        Popover { id: "mode-menu", placement: "above-right",
            trigger: rsx! {
                button { class: "meta-btn mode-{mode.key()}",
                    onclick: move |_| { document::eval("setTimeout(() => document.querySelector('.mode-menu-keys')?.focus(), 30)"); },
                    "{mode_short(mode)}"
                }
            },
            // Like Claude's: the number of a mode picks it.
            div { class: "menu-keys mode-menu-keys", tabindex: "0",
                onkeydown: {
                    let core = core.clone();
                    let mut menu = app.menu;
                    move |e: KeyboardEvent| {
                        if let Key::Character(c) = e.key()
                            && let Ok(n) = c.parse::<usize>()
                            && n >= 1
                            && let Some(&m) = PermissionMode::ALL.get(n - 1)
                        {
                            e.prevent_default();
                            menu.set(None);
                            actions::set_mode(app, &core, m);
                        }
                    }
                },
                MenuHeading { label: "Mode" }
                for (i, m) in PermissionMode::ALL.into_iter().enumerate() {
                    {
                        let core = core.clone();
                        rsx! {
                            MenuItem { key: "{m.key()}", label: "{mode_short(m)}", desc: mode_hint(m), hint: "{i + 1}", checked: m == mode,
                                onclick: move |_| actions::set_mode(app, &core, m)
                            }
                        }
                    }
                }
            }
        }
    }
}

#[component]
fn ContextRing() -> Element {
    let app = use_app();
    // Only what the ring shows, so other session changes don't re-render it.
    let ring = use_memo(move || {
        let s = app.session.read();
        (
            s.last_usage,
            s.compactions.len(),
            s.compactions
                .last()
                .map(|c| c.tokens_before.saturating_sub(c.tokens_after)),
            s.context.clone(),
        )
    });
    let (usage, compactions, freed, info) = ring();
    let window = crate::ui::state::ctx_window(&app.server.read(), &app.config.read());
    let running = (app.running)();
    let used = usage
        .map(|u| u.prompt_tokens + u.completion_tokens)
        .unwrap_or(0);
    let frac = window.map_or(0.0, |(n, _)| (used as f64 / n.max(1) as f64).min(1.0));
    let r = 7.0;
    let circ = 2.0 * std::f64::consts::PI * r;
    let dash = circ * frac;
    let color = if frac > 0.85 {
        "var(--red)"
    } else {
        "var(--blue)"
    };
    let core = use_core();
    let k = |n: u64| {
        if n >= 1000 {
            format!("{:.1}k", n as f64 / 1000.0)
        } else {
            n.to_string()
        }
    };
    let pct = frac * 100.0;
    // An automatic size is only known once the model loads; until then the ring
    // uses the size llama.cpp picked last time (marked "~"), if there was one.
    let (title, label, size_note) = match window {
        Some((n, exact)) => {
            let approx = if exact { "" } else { "~" };
            (
                format!("Context: {used} / {approx}{n} tokens ({pct:.0}%)"),
                format!("{} of {approx}{} tokens ({pct:.0}%)", k(used), k(n)),
                (!exact).then_some("Automatic size: what llama.cpp picked last time. It is set again when the model loads."),
            )
        }
        None => (
            format!("Context: {used} tokens (automatic size)"),
            format!("{} tokens", k(used)),
            Some("Automatic size: llama.cpp picks it when the model loads."),
        ),
    };
    let compact_at = crate::agent::compact::compact_at();
    let auto_at = match window {
        Some((n, exact)) => format!(
            "{}{} tokens",
            if exact { "" } else { "~" },
            k((n as f64 * compact_at) as u64)
        ),
        None => format!("{:.0}% of the window", compact_at * 100.0),
    };
    let rows: Vec<(&str, String)> = info
        .as_ref()
        .map(|i| {
            [
                ("System and tools", i.system),
                ("Summary and notes", i.memory),
                ("Conversation", i.conversation),
                ("Tool outputs", i.tool_outputs),
            ]
            .into_iter()
            .filter(|(_, v)| *v > 0)
            .map(|(l, v)| (l, format!("~{}", k(v))))
            .collect()
        })
        .unwrap_or_default();
    let saving = info.as_ref().and_then(|i| {
        if i.cleared {
            Some("Old tool output cleared to save space")
        } else if i.trimmed {
            Some("Old tool output shortened to save space")
        } else {
            None
        }
    });
    let compacted_note = match (compactions, freed) {
        (0, _) => None,
        (n, Some(f)) if f > 0 => Some(format!(
            "Compacted {n} time(s) this session · last freed ~{}",
            k(f)
        )),
        (n, _) => Some(format!("Compacted {n} time(s) this session")),
    };
    rsx! {
        Popover { id: "ctx-menu", placement: "above-right",
            trigger: rsx! {
                button { class: if running { "ctx-ring spinning" } else { "ctx-ring" }, title: "{title}",
                    svg { width: "18", height: "18", view_box: "0 0 18 18",
                        circle { cx: "9", cy: "9", r: "{r}", fill: "none", stroke: "var(--ring-track)", stroke_width: "2" }
                        circle { cx: "9", cy: "9", r: "{r}", fill: "none", stroke: "{color}", stroke_width: "2",
                            stroke_dasharray: "{dash} {circ}", stroke_linecap: "round", transform: "rotate(-90 9 9)" }
                    }
                }
            },
            MenuHeading { label: "Context" }
            div { class: "menu-note", id: "ctx-label", "{label}" }
            if let Some(n) = size_note {
                div { class: "menu-note muted", "{n}" }
            }
            if !rows.is_empty() {
                div { class: "ctx-rows",
                    for (label, value) in rows.into_iter() {
                        div { key: "{label}", class: "ctx-row",
                            span { class: "muted", "{label}" }
                            span { class: "ctx-val", "{value}" }
                        }
                    }
                }
            }
            if let Some(n) = saving {
                div { class: "menu-note muted ctx-saving", "{n}" }
            }
            div { class: "menu-note muted", "Compacts automatically at {auto_at}" }
            if let Some(n) = compacted_note {
                div { class: "menu-note muted", "{n}" }
            }
            MenuSeparator {}
            MenuItem { label: "Compact now", hint: "/compact",
                onclick: move |_| actions::compact_now(app, core.clone(), None) }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{FolderChoice, folder_choices, split_quant};

    #[test]
    fn folder_menu_lists_and_searches_folders() {
        let tmp = tempfile::tempdir().unwrap();
        let [a, b, gone] = ["alpha", "beta", "gone"].map(|n| tmp.path().join(n));
        std::fs::create_dir_all(&a).unwrap();
        std::fs::create_dir_all(&b).unwrap();
        let names = |v: Vec<FolderChoice>| -> Vec<String> {
            v.into_iter()
                .map(|c| match c {
                    FolderChoice::NoFolder => "-".into(),
                    FolderChoice::Folder(p) => p.file_name().unwrap().to_string_lossy().to_string(),
                })
                .collect()
        };
        let recent = vec![a.clone(), gone.clone(), b.clone()];
        // Folders that are gone are left out; the current one is listed even
        // when it isn't among the recent ones.
        assert_eq!(names(folder_choices(&a, &recent, "", None)), ["-", "alpha", "beta"]);
        let other = tmp.path().join("other");
        std::fs::create_dir_all(&other).unwrap();
        assert_eq!(names(folder_choices(&other, &recent, "", None)), ["-", "other", "alpha", "beta"]);
        // Search by name or path, any case; "No folder" matches its own name.
        assert_eq!(names(folder_choices(&a, &recent, "BET", None)), ["beta"]);
        assert_eq!(names(folder_choices(&a, &recent, "no f", None)), ["-"]);
        assert!(folder_choices(&a, &recent, "zzz", None).is_empty());
        // A typed path to a folder, also from the home folder.
        std::fs::create_dir_all(tmp.path().join("deep/er")).unwrap();
        let typed = format!("{}/deep/er/", tmp.path().display());
        assert_eq!(
            folder_choices(&a, &recent, &typed, None),
            [FolderChoice::Folder(tmp.path().join("deep/er"))]
        );
        assert_eq!(
            folder_choices(&a, &recent, "~/deep", Some(tmp.path())),
            [FolderChoice::Folder(tmp.path().join("deep"))]
        );
        // Already listed: not twice.
        assert_eq!(folder_choices(&a, &recent, &b.display().to_string(), None).len(), 1);
    }

    #[test]
    fn splits_quant_suffix() {
        assert_eq!(
            split_quant("Qwen3-4B-Instruct-2507-Q4_K_M"),
            ("Qwen3-4B-Instruct-2507".into(), "Q4_K_M".into())
        );
        assert_eq!(
            split_quant("model-UD-Q4_K_XL"),
            ("model".into(), "UD-Q4_K_XL".into())
        );
        assert_eq!(
            split_quant("gpt-oss-20b-F16"),
            ("gpt-oss-20b".into(), "F16".into())
        );
        assert_eq!(
            split_quant("Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp"),
            ("Qwen3.8-27B-GSQ-RCO".into(), "IQ3_S-mtp".into())
        );
        assert_eq!(split_quant("plain"), ("plain".into(), String::new()));
        assert_eq!(
            split_quant("Qwen4-35B-A3B-UD-Q8_K_XL-00001-of-00002"),
            ("Qwen4-35B-A3B".into(), "UD-Q8_K_XL".into())
        );
    }
}
