//! KWin (KDE Plasma) scripting over D-Bus, for the windows Chrome opens for
//! WebFetch's pages: Chrome can't minimize its own windows on Wayland, KWin can.
//! Without KWin (other desktops, the GUI tests' openbox) these do nothing and
//! Chrome's own window states are all there is.

use std::path::Path;

use glib::{ToVariant, VariantTy};

/// The title of the page every page window shows first (`page.html`).
pub const PAGE_TITLE: &str = "Llama Code: loading a page";

fn bus() -> Option<gio::DBusConnection> {
    // The GUI tests' Chromes are on Xvfb but would reach the user's session bus.
    if std::env::var_os("LLAMA_CODE_NO_KWIN").is_some() {
        return None;
    }
    let conn = gio::bus_get_sync(gio::BusType::Session, gio::Cancellable::NONE).ok()?;
    let has = conn
        .call_sync(
            Some("org.freedesktop.DBus"),
            "/org/freedesktop/DBus",
            "org.freedesktop.DBus",
            "NameHasOwner",
            Some(&("org.kde.KWin",).to_variant()),
            Some(VariantTy::new("(b)").unwrap()),
            gio::DBusCallFlags::NONE,
            2000,
            gio::Cancellable::NONE,
        )
        .ok()?
        .get::<(bool,)>()?
        .0;
    has.then_some(conn)
}

/// KWin is the session's window manager (and scripting isn't turned off).
pub fn available() -> bool {
    bus().is_some()
}

fn call(conn: &gio::DBusConnection, path: &str, iface: &str, method: &str, args: Option<glib::Variant>, reply: Option<&str>) -> Option<glib::Variant> {
    conn.call_sync(
        Some("org.kde.KWin"),
        path,
        iface,
        method,
        args.as_ref(),
        reply.and_then(|r| VariantTy::new(r).ok()),
        gio::DBusCallFlags::NONE,
        3000,
        gio::Cancellable::NONE,
    )
    .ok()
}

/// Load and run a KWin script under `name` (replacing one of that name).
/// Returns whether KWin took it.
pub fn run_script(dir: &Path, name: &str, source: &str) -> bool {
    let Some(conn) = bus() else { return false };
    let file = dir.join(format!("{name}.js"));
    if std::fs::write(&file, source).is_err() {
        return false;
    }
    unload(&conn, name);
    let id = call(
        &conn,
        "/Scripting",
        "org.kde.kwin.Scripting",
        "loadScript",
        Some((file.to_string_lossy().as_ref(), name).to_variant()),
        Some("(i)"),
    )
    .and_then(|v| v.get::<(i32,)>())
    .map(|v| v.0)
    .unwrap_or(-1);
    if id < 0 {
        return false;
    }
    call(&conn, &format!("/Scripting/Script{id}"), "org.kde.kwin.Script", "run", None, None).is_some()
}

fn unload(conn: &gio::DBusConnection, name: &str) {
    let _ = call(conn, "/Scripting", "org.kde.kwin.Scripting", "unloadScript", Some((name,).to_variant()), Some("(b)"));
}

/// Unload a script `run_script` loaded, and remove its file.
pub fn stop_script(dir: &Path, name: &str) {
    if let Some(conn) = bus() {
        unload(&conn, name);
    }
    let _ = std::fs::remove_file(dir.join(format!("{name}.js")));
}

/// Run a script that does its work at once, then unload it.
pub fn run_once(dir: &Path, name: &str, source: &str) {
    if run_script(dir, name, source) {
        stop_script(dir, name);
    }
}

/// Quote a string for a JavaScript source.
fn js(s: &str) -> String {
    serde_json::to_string(s).unwrap_or_else(|_| "\"\"".into())
}

/// The script that keeps Chrome's (`pid`) page windows minimized while it runs:
/// those titled `PAGE_TITLE` (as they open), and with `adopt`, everything the
/// Chrome the app just opened shows in its first seconds.
pub fn keep_minimized_script(pid: u32, adopt: bool) -> String {
    format!(
        r#"// Llama Code: keeps the windows Chrome opens for the app's pages minimized.
const pid = {pid};
const marker = {marker};
const adoptUntil = {adopt} ? Date.now() + 6000 : 0;
function check(w) {{
  if (w.pid !== pid || w.minimized) return;
  if (String(w.caption).indexOf(marker) >= 0 || Date.now() < adoptUntil) w.minimized = true;
}}
function watch(w) {{
  if (w.pid !== pid) return;
  check(w);
  w.captionChanged.connect(() => check(w));
}}
workspace.windowAdded.connect(watch);
for (const w of workspace.windowList()) watch(w);
"#,
        marker = js(PAGE_TITLE),
    )
}

/// A one-off script that brings up Chrome's (`pid`) minimized windows titled
/// `title` (a page showing a bot check), without focusing them.
pub fn raise_script(pid: u32, title: &str) -> String {
    format!(
        r#"// Llama Code: brings up a page window that wants the user (a bot check).
for (const w of workspace.windowList()) {{
  if (w.pid === {pid} && w.minimized && String(w.caption).indexOf({title}) === 0) w.minimized = false;
}}
"#,
        title = js(title),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scripts_name_the_chrome_and_quote_titles() {
        let s = keep_minimized_script(4242, true);
        assert!(s.contains("const pid = 4242;") && s.contains("\"Llama Code: loading a page\"") && s.contains("true ? Date.now()"));
        assert!(keep_minimized_script(7, false).contains("false ? Date.now()"));
        let r = raise_script(4242, "Just a \"moment\"...");
        assert!(r.contains(r#"indexOf("Just a \"moment\"...")"#), "{r}");
    }
}
