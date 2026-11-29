//! Terminal pane: shell tabs that run commands in the project, each in a
//! pseudo-terminal (`crate::pty`): while one runs, its screen is drawn live and
//! the keys typed go to it (prompts, passwords, REPLs, editors). History (Up/Down)
//! and Ctrl+L (clear) at the prompt; Interrupt stops a command outright.

use std::path::Path;

use std::time::Duration;

use dioxus::prelude::*;
use dioxus::core::spawn_forever;
use serde_json::Value;

use super::PaneHeader;
use crate::pty;
use crate::tools::tasks::{TaskStatus, registry};
use crate::ui::icons::Icon;
use crate::ui::state::{AppState, Core, TermEntry, term_owner, use_app, use_core};
use crate::ui::widgets::{MenuItem, MenuSeparator, Popover, set_input_value};

/// Focus the prompt (or, while a command runs, the element that takes Ctrl+C).
const FOCUS_INPUT: &str = "setTimeout(() => (document.getElementById('term-keys') || document.getElementById('term-input'))?.focus(), 0)";
/// Focus the prompt once it is on screen (it is hidden while a command runs and
/// shows again after a render, which can take a while on a busy machine), trying
/// for about a second. After a command ends (`force` false) only if nothing else
/// took the focus meanwhile, e.g. the message box.
fn focus_prompt(force: bool) -> String {
    format!(
        "(function f(n) {{ const i = document.getElementById('term-input'); const a = document.activeElement; \
         if (!{force} && a && a !== document.body && a !== i && a.id !== 'term-keys') return; \
         if (i && i.offsetParent) i.focus(); else if (n > 0) setTimeout(() => f(n - 1), 30); }})(30)"
    )
}

/// Reports the pane's size in character cells (`["size", cols, rows]`, measured
/// with `#term-measure`; one row is left for the command line above the output)
/// and text that reaches the key catcher without a keydown the pane handles:
/// pastes and composed characters (`["text", s]`). The catcher is emptied at once.
const TERM_JS: &str = r#"
window.__termCleanup?.();
let observed = null, last = '';
const measure = () => {
  const s = document.querySelector('.term-scroll'), m = document.getElementById('term-measure');
  const inner = s?.querySelector('.term-inner');
  if (!s || !m || !inner) return;
  const r = m.getBoundingClientRect();
  if (!r.width || !r.height) return;
  const cs = getComputedStyle(inner);
  const w = inner.clientWidth - parseFloat(cs.paddingLeft) - parseFloat(cs.paddingRight);
  const h = s.clientHeight - parseFloat(cs.paddingTop) - parseFloat(cs.paddingBottom);
  const cols = Math.floor(w / (r.width / 10)), rows = Math.floor(h / r.height) - 1;
  const key = cols + 'x' + rows;
  if (key !== last) { last = key; dioxus.send(['size', cols, rows]); }
};
const ro = new ResizeObserver(measure);
const attach = () => {
  const s = document.querySelector('.term-scroll');
  if (s && s !== observed) { if (observed) ro.unobserve(observed); ro.observe(s); observed = s; }
  measure();
};
const take = e => {
  const t = e.target;
  if (t?.id !== 'term-keys' || e.isComposing) return;
  const v = t.value;
  t.value = '';
  if (v) dioxus.send(['text', v]);
};
document.addEventListener('input', take, true);
document.addEventListener('compositionend', take, true);
const timer = setInterval(attach, 1000);
attach();
window.__termCleanup = () => {
  document.removeEventListener('input', take, true);
  document.removeEventListener('compositionend', take, true);
  ro.disconnect();
  clearInterval(timer);
};
await new Promise(() => {});
"#;

/// The control character for Ctrl+`c`.
fn control_byte(c: char) -> Option<u8> {
    Some(match c {
        'a'..='z' => c as u8 - b'a' + 1,
        'A'..='Z' => c as u8 - b'A' + 1,
        '@' | ' ' | '2' => 0,
        '[' | '3' => 0x1b,
        '\\' | '4' => 0x1c,
        ']' | '5' => 0x1d,
        '^' | '6' => 0x1e,
        '_' | '-' | '7' | '/' => 0x1f,
        '?' | '8' => 0x7f,
        _ => return None,
    })
}

/// What a terminal sends for a key (xterm's encoding), or `None` to leave the key
/// to the webview: Ctrl+V, Ctrl+Shift+V and Shift+Insert paste (the text comes
/// back through `TERM_JS`), Ctrl+Shift+C copies, lone modifiers, dead keys.
pub fn key_bytes(key: &Key, m: Modifiers, app_cursor: bool) -> Option<Vec<u8>> {
    let (ctrl, alt, shift) = (m.ctrl(), m.alt(), m.shift());
    if m.meta() {
        return None;
    }
    // xterm's modifier parameter: 1 + Shift 1 + Alt 2 + Ctrl 4.
    let mods = 1 + u8::from(shift) + 2 * u8::from(alt) + 4 * u8::from(ctrl);
    let cursor = |c: char| match (mods, app_cursor) {
        (1, false) => format!("\x1b[{c}"),
        (1, true) => format!("\x1bO{c}"),
        _ => format!("\x1b[1;{mods}{c}"),
    };
    let tilde = |n: u8| if mods == 1 { format!("\x1b[{n}~") } else { format!("\x1b[{n};{mods}~") };
    let ss3 = |c: char| if mods == 1 { format!("\x1bO{c}") } else { format!("\x1b[1;{mods}{c}") };
    let with_alt = |b: &[u8]| if alt { [&[0x1b], b].concat() } else { b.to_vec() };
    let seq = match key {
        Key::Enter => return Some(with_alt(b"\r")),
        Key::Backspace => return Some(with_alt(if ctrl { b"\x08" } else { b"\x7f" })),
        Key::Tab if shift => "\x1b[Z".to_string(),
        Key::Tab => return Some(with_alt(b"\t")),
        Key::Escape => "\x1b".to_string(),
        Key::ArrowUp => cursor('A'),
        Key::ArrowDown => cursor('B'),
        Key::ArrowRight => cursor('C'),
        Key::ArrowLeft => cursor('D'),
        Key::Home => cursor('H'),
        Key::End => cursor('F'),
        Key::Insert if shift => return None,
        Key::Insert => tilde(2),
        Key::Delete => tilde(3),
        Key::PageUp => tilde(5),
        Key::PageDown => tilde(6),
        Key::F1 => ss3('P'),
        Key::F2 => ss3('Q'),
        Key::F3 => ss3('R'),
        Key::F4 => ss3('S'),
        Key::F5 => tilde(15),
        Key::F6 => tilde(17),
        Key::F7 => tilde(18),
        Key::F8 => tilde(19),
        Key::F9 => tilde(20),
        Key::F10 => tilde(21),
        Key::F11 => tilde(23),
        Key::F12 => tilde(24),
        Key::Character(s) => {
            let mut chars = s.chars();
            let only = match (chars.next(), chars.next()) {
                (Some(c), None) => Some(c),
                _ => None,
            };
            if ctrl {
                let c = only?;
                if c.eq_ignore_ascii_case(&'v') || (shift && c.eq_ignore_ascii_case(&'c')) {
                    return None;
                }
                return match control_byte(c) {
                    Some(b) => Some(with_alt(&[b])),
                    // AltGr reports Ctrl+Alt on some systems: the character itself.
                    None if alt => Some(s.as_bytes().to_vec()),
                    None => None,
                };
            }
            return Some(with_alt(s.as_bytes()));
        }
        _ => return None,
    };
    Some(seq.into_bytes())
}

/// `user@host`, as a shell prompt shows it.
fn user_host() -> String {
    let user = std::env::var("USER").unwrap_or_else(|_| "user".into());
    let mut buf = [0u8; 256];
    // SAFETY: the buffer is valid for its length; gethostname NUL-terminates on success.
    let host = if unsafe { libc::gethostname(buf.as_mut_ptr().cast(), buf.len()) } == 0 {
        let end = buf.iter().position(|&b| b == 0).unwrap_or(buf.len());
        String::from_utf8_lossy(&buf[..end]).to_string()
    } else {
        "localhost".into()
    };
    format!("{user}@{host}")
}

/// Directory as a prompt shows it (`~` for the home folder).
pub fn prompt_path(p: &Path) -> String {
    if let Some(home) = dirs::home_dir()
        && let Ok(rest) = p.strip_prefix(&home)
    {
        return if rest.as_os_str().is_empty() {
            "~".into()
        } else {
            format!("~/{}", rest.display())
        };
    }
    p.display().to_string()
}

fn base_name(p: &Path) -> String {
    p.file_name()
        .map(|n| n.to_string_lossy().to_string())
        .unwrap_or_else(|| "/".into())
}

#[component]
fn Prompt(who: String, cwd: String) -> Element {
    rsx! {
        span { class: "t-user", "{who}" }
        span { ":" }
        span { class: "t-path", "{cwd}" }
        span { "$ " }
    }
}

#[component]
pub fn TerminalPane(wide: bool, on_expand: EventHandler<MouseEvent>) -> Element {
    let app = use_app();
    let core = use_core();
    let mut term = app.terminal;
    let mut input = use_signal(String::new);
    let mut hist_pos = use_signal(|| None::<usize>);
    let who = use_hook(user_host);
    // The pane's size and pasted text, from the webview.
    use_future(move || async move {
        let mut ev = document::eval(TERM_JS);
        while let Ok(msg) = ev.recv::<Value>().await {
            let num = |i: usize| msg[i].as_u64().unwrap_or(0).min(u16::MAX as u64) as u16;
            match msg[0].as_str() {
                Some("size") => pty::set_size(num(2), num(1)),
                Some("text") => {
                    let state = term.peek();
                    let id = state.tabs.get(state.active).map(|t| t.id);
                    if let (Some(id), Some(text)) = (id, msg[1].as_str())
                        && let Some(p) = pty::session(&term_owner(id))
                    {
                        p.paste(text);
                    }
                }
                _ => {}
            }
        }
    });
    let project = app.session.read().project.clone();

    // Copy only the tab on screen (and the tab ids), not every tab's history.
    let (active, tab, tab_ids) = {
        let state = term.read();
        let active = state.active.min(state.tabs.len().saturating_sub(1));
        let ids: Vec<u64> = state.tabs.iter().map(|t| t.id).collect();
        (active, state.tabs.get(active).cloned(), ids)
    };
    let Some(tab) = tab else {
        return rsx! {};
    };
    let tab_id = tab.id;
    let cwd_of = {
        let core = core.clone();
        let project = project.clone();
        move |id: u64| {
            core.terminal_context(id, &project)
                .cwd
                .lock()
                .unwrap()
                .clone()
        }
    };
    let cwd = cwd_of(tab_id);
    let tab_names: Vec<(u64, String)> = tab_ids
        .iter()
        .map(|&id| (id, base_name(&cwd_of(id))))
        .collect();
    let busy = tab.running;

    let stop = move || {
        if let Some(t) = registry().latest(&term_owner(tab_id)) {
            t.request_stop();
        }
        document::eval(FOCUS_INPUT);
    };
    let mut clear = move || {
        if let Some(t) = term.write().tab_mut(tab_id) {
            t.entries.clear();
        }
    };
    let run_cmd = {
        let core = core.clone();
        move || {
            let cmd = input().trim().to_string();
            if busy {
                return;
            }
            input.set(String::new());
            hist_pos.set(None);
            set_input_value("term-input", "");
            if cmd.is_empty() {
                return;
            }
            if cmd == "clear" {
                clear();
                return;
            }
            let ctx = core.terminal_context(tab_id, &app.session.read().project);
            let shown_cwd = prompt_path(&ctx.cwd.lock().unwrap());
            if let Some(t) = term.write().tab_mut(tab_id) {
                t.entries.push(TermEntry {
                    command: cmd.clone(),
                    cwd: shown_cwd,
                    output: None,
                    is_error: false,
                });
                if t.history.last() != Some(&cmd) {
                    t.history.push(cmd.clone());
                }
                t.running = true;
            }
            spawn_forever(async move {
                let res = tokio::spawn(async move { pty::run(&cmd, &ctx).await }).await;
                let (lines, err) = match res {
                    Ok(f) => (f.lines, f.is_error),
                    Err(e) => (vec![pty::text_line(&e.to_string())], true),
                };
                if let Some(t) = term.write().tab_mut(tab_id) {
                    if let Some(last) = t.entries.last_mut() {
                        last.output = Some(pty::Output::from_lines(&lines));
                        last.is_error = err;
                    }
                    t.running = false;
                }
                document::eval(&focus_prompt(false));
            });
        }
    };
    let history = tab.history.clone();
    let mut recall = move |up: bool| {
        if history.is_empty() {
            return;
        }
        let pos = match (hist_pos(), up) {
            (None, true) => Some(history.len() - 1),
            (None, false) => None,
            (Some(p), true) => Some(p.saturating_sub(1)),
            (Some(p), false) if p + 1 < history.len() => Some(p + 1),
            (Some(_), false) => None,
        };
        hist_pos.set(pos);
        let text = pos.map(|p| history[p].clone()).unwrap_or_default();
        set_input_value("term-input", &text);
        input.set(text);
    };
    let n_tabs = tab_names.len();

    rsx! {
        PaneHeader {
            title: rsx! {
                span { class: "term-title", "Terminal" }
                div { class: "term-tabs",
                    for (i, (id, name)) in tab_names.into_iter().enumerate() {
                        div { key: "{id}", class: if i == active { "term-tab active" } else { "term-tab" },
                            onclick: move |_| { term.write().active = i; document::eval(FOCUS_INPUT); },
                            span { class: "term-cwd", "{name}" }
                            if n_tabs > 1 {
                                button { class: "term-tab-x", title: "Close tab",
                                    onclick: {
                                        let core = core.clone();
                                        move |e: MouseEvent| {
                                            e.stop_propagation();
                                            close_tab(app, &core, id);
                                        }
                                    },
                                    Icon { name: "close", size: 12 }
                                }
                            }
                        }
                    }
                    button { class: "tb-btn small", title: "New terminal",
                        onclick: move |_| { term.write().add(); document::eval(FOCUS_INPUT); },
                        Icon { name: "plus", size: 16 }
                    }
                }
            },
            wide, on_expand,
            actions: rsx! {
                if busy {
                    button { class: "tb-btn small", title: "Interrupt", onclick: move |_| stop(), Icon { name: "stop", size: 15 } }
                }
                Popover { id: "term-menu", placement: "below-right",
                    trigger: rsx! { button { class: "tb-btn small", title: "More", Icon { name: "dots", size: 17 } } },
                    MenuItem { label: "Clear", hint: "Ctrl+L", onclick: move |_| clear() }
                    if busy {
                        MenuItem { label: "Interrupt", hint: "Ctrl+C", onclick: move |_| stop() }
                    }
                    MenuSeparator {}
                    MenuItem { label: "New terminal", onclick: move |_| term.write().add() }
                    if n_tabs > 1 {
                        MenuItem { label: "Close terminal", onclick: {
                            let core = core.clone();
                            move |_| close_tab(app, &core, tab_id)
                        } }
                    }
                }
            },
        }
        div { class: "pane-body term",
            onclick: move |_| { document::eval(&format!("if (!String(getSelection())) {FOCUS_INPUT}")); },
            div { class: "term-scroll",
                div { class: "term-inner",
                    for (i, e) in tab.entries.iter().cloned().enumerate() {
                        div { key: "{tab_id}-{i}", class: "term-entry",
                            div { class: "term-cmd", Prompt { who: who.clone(), cwd: e.cwd.clone() } "{e.command}" }
                            match e.output {
                                None => rsx! { LiveOutput { tab_id } },
                                Some(o) if o.is_empty() => rsx! {},
                                Some(o) => rsx! { FinishedOutput { output: o, err: e.is_error } },
                            }
                        }
                    }
                    span { class: "term-measure", id: "term-measure", "MMMMMMMMMM" }
                    div { class: if busy { "term-input-row hidden" } else { "term-input-row" },
                        Prompt { who: who.clone(), cwd: prompt_path(&cwd) }
                        input { class: "term-input", id: "term-input", key: "{tab_id}",
                            spellcheck: false, autocomplete: "off",
                            oninput: move |e| input.set(e.value()),
                            onkeydown: {
                                let mut run_cmd = run_cmd.clone();
                                move |e: KeyboardEvent| {
                                    let ctrl = e.modifiers().ctrl();
                                    match e.key() {
                                        Key::Enter => run_cmd(),
                                        Key::ArrowUp => { e.prevent_default(); recall(true) }
                                        Key::ArrowDown => { e.prevent_default(); recall(false) }
                                        Key::Character(c) if ctrl && c.eq_ignore_ascii_case("l") => { e.prevent_default(); clear() }
                                        _ => {}
                                    }
                                }
                            },
                        }
                    }
                }
            }
            // Keys for the running command (the prompt is hidden then); text
            // that arrives without a keydown handled here (pastes, composed
            // characters) is sent by TERM_JS.
            if busy {
                textarea { class: "term-keys", id: "term-keys", tabindex: "0",
                    autocomplete: "off", spellcheck: "false", rows: "1",
                    onmounted: move |e| async move { let _ = e.data().set_focus(true).await; },
                    onkeydown: move |e: KeyboardEvent| {
                        if e.is_composing() {
                            return;
                        }
                        let Some(p) = pty::session(&term_owner(tab_id)) else { return };
                        if let Some(bytes) = key_bytes(&e.key(), e.modifiers(), p.application_cursor()) {
                            e.prevent_default();
                            p.write(&bytes);
                        }
                    },
                }
            }
        }
    }
}

/// The running command's screen, redrawn when it changes (at most once per
/// 8 ms); only the lines that changed are redrawn.
#[component]
fn LiveOutput(tab_id: u64) -> Element {
    let mut rev = use_signal(|| 0u64);
    use_future(move || async move {
        let mut rx = pty::subscribe();
        while rx.changed().await.is_ok() {
            *rev.write() += 1;
            tokio::time::sleep(Duration::from_millis(8)).await;
        }
    });
    let _ = rev.read();
    let Some(p) = pty::session(&term_owner(tab_id)) else {
        // Starting.
        return rsx! { span { class: "term-running" } };
    };
    let view = p.view(pty::LIVE_LINES);
    rsx! {
        pre { class: if view.alternate { "term-out term-live alt" } else { "term-out term-live" },
            for (n, line) in view.lines {
                TermRow { key: "{n}", line }
            }
        }
    }
}

#[component]
fn TermRow(line: pty::Line) -> Element {
    rsx! {
        div { class: "term-row",
            for r in line {
                if r.cursor {
                    span { class: "term-running term-cursor", "{r.text}" }
                } else if r.style.is_empty() {
                    "{r.text}"
                } else {
                    span { style: "{r.style}", "{r.text}" }
                }
            }
        }
    }
}

/// A finished command's output (not redrawn unless it is another output).
#[component]
fn FinishedOutput(output: pty::Output, err: bool) -> Element {
    rsx! {
        pre { class: if err { "term-out err" } else { "term-out" },
            for r in output.0.iter() {
                if r.style.is_empty() {
                    "{r.text}"
                } else {
                    span { style: "{r.style}", "{r.text}" }
                }
            }
        }
    }
}

/// Close a terminal tab (stopping what runs in it).
fn close_tab(app: AppState, core: &Core, id: u64) {
    if let Some(t) = registry().latest(&term_owner(id))
        && t.status() == TaskStatus::Running
    {
        t.request_stop();
    }
    core.term_ctx.lock().unwrap().remove(&id);
    let mut term = app.terminal;
    let mut s = term.write();
    if s.tabs.len() <= 1 {
        return;
    }
    if let Some(i) = s.tabs.iter().position(|t| t.id == id) {
        s.tabs.remove(i);
        if s.active >= s.tabs.len() || s.active > i {
            s.active = s.active.saturating_sub(1).min(s.tabs.len() - 1);
        }
    }
    document::eval(&focus_prompt(true));
}

#[cfg(test)]
mod tests {
    use super::*;

    fn bytes(key: Key, m: Modifiers) -> Option<Vec<u8>> {
        key_bytes(&key, m, false)
    }

    fn ch(c: &str) -> Key {
        Key::Character(c.into())
    }

    #[test]
    fn keys_as_a_terminal_sends_them() {
        let none = Modifiers::empty();
        assert_eq!(bytes(ch("a"), none).unwrap(), b"a");
        assert_eq!(bytes(ch("A"), Modifiers::SHIFT).unwrap(), b"A");
        assert_eq!(bytes(ch("ç"), none).unwrap(), "ç".as_bytes());
        assert_eq!(bytes(Key::Enter, none).unwrap(), b"\r");
        assert_eq!(bytes(Key::Backspace, none).unwrap(), b"\x7f");
        assert_eq!(bytes(Key::Tab, none).unwrap(), b"\t");
        assert_eq!(bytes(Key::Tab, Modifiers::SHIFT).unwrap(), b"\x1b[Z");
        assert_eq!(bytes(Key::Escape, none).unwrap(), b"\x1b");
        assert_eq!(bytes(Key::ArrowUp, none).unwrap(), b"\x1b[A");
        assert_eq!(key_bytes(&Key::ArrowUp, none, true).unwrap(), b"\x1bOA");
        assert_eq!(bytes(Key::ArrowLeft, Modifiers::CONTROL).unwrap(), b"\x1b[1;5D");
        assert_eq!(bytes(Key::Delete, none).unwrap(), b"\x1b[3~");
        assert_eq!(bytes(Key::PageDown, Modifiers::SHIFT).unwrap(), b"\x1b[6;2~");
        assert_eq!(bytes(Key::F1, none).unwrap(), b"\x1bOP");
        assert_eq!(bytes(Key::F12, none).unwrap(), b"\x1b[24~");
    }

    #[test]
    fn control_and_alt() {
        assert_eq!(bytes(ch("c"), Modifiers::CONTROL).unwrap(), [3]);
        assert_eq!(bytes(ch("d"), Modifiers::CONTROL).unwrap(), [4]);
        assert_eq!(bytes(ch("l"), Modifiers::CONTROL).unwrap(), [12]);
        assert_eq!(bytes(ch(" "), Modifiers::CONTROL).unwrap(), [0]);
        assert_eq!(bytes(ch("["), Modifiers::CONTROL).unwrap(), [0x1b]);
        assert_eq!(bytes(ch("b"), Modifiers::ALT).unwrap(), b"\x1bb");
        assert_eq!(bytes(Key::Backspace, Modifiers::ALT).unwrap(), b"\x1b\x7f");
        // AltGr as Ctrl+Alt: the character itself.
        assert_eq!(bytes(ch("€"), Modifiers::CONTROL | Modifiers::ALT).unwrap(), "€".as_bytes());
    }

    #[test]
    fn leaves_paste_copy_and_lone_keys_to_the_webview() {
        assert_eq!(bytes(ch("v"), Modifiers::CONTROL), None);
        assert_eq!(bytes(ch("V"), Modifiers::CONTROL | Modifiers::SHIFT), None);
        assert_eq!(bytes(ch("C"), Modifiers::CONTROL | Modifiers::SHIFT), None);
        assert_eq!(bytes(Key::Insert, Modifiers::SHIFT), None);
        assert_eq!(bytes(Key::Shift, Modifiers::SHIFT), None);
        assert_eq!(bytes(Key::Dead, Modifiers::empty()), None);
        assert_eq!(bytes(ch("a"), Modifiers::META), None);
    }
}
