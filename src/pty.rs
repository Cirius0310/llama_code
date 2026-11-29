//! The Terminal pane's commands run in a pseudo-terminal, so programs that read
//! the keyboard work there: prompts, passwords (`sudo`), REPLs, editors, `htop`.
//! A `vt100` parser keeps the screen; the pane draws it ([`Pty::view`]) and sends
//! what is typed ([`Pty::write`], [`Pty::paste`]). Each command still runs in its
//! own `bash -c` in the tab's working directory, like the Bash tool.

use std::collections::HashMap;
use std::io::Write;
use std::num::NonZeroU16;
use std::os::fd::{AsRawFd, FromRawFd, OwnedFd};
use std::os::unix::process::ExitStatusExt;
use std::process::Stdio;
use std::rc::Rc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::path::{Path, PathBuf};
use std::sync::{Arc, LazyLock, Mutex, mpsc};
use std::time::{Duration, Instant};

use tokio::sync::{oneshot, watch};
use tokio_util::sync::CancellationToken;

use crate::tools::ToolContext;
use crate::tools::bash::{self, kill_group};
use crate::tools::tasks::{Task, TaskStatus, registry};

/// Lines kept above the screen while a command runs.
const SCROLLBACK: usize = 5000;
/// Lines the pane draws while a command runs (the end of its output).
pub const LIVE_LINES: usize = 400;

/// Cells that look the same, drawn as one piece: `style` is inline CSS ("" for
/// plain text); `cursor` marks the cell under the cursor.
#[derive(Clone, PartialEq, Debug, Default)]
pub struct Run {
    pub text: String,
    pub style: String,
    pub cursor: bool,
}

pub type Line = Vec<Run>;

/// Lines with their numbers (see [`View`]).
type Numbered = Vec<(usize, Line)>;

/// A line of plain text (notes such as "[exit code 1]").
pub fn text_line(text: &str) -> Line {
    vec![Run { text: text.to_string(), ..Default::default() }]
}

pub fn plain_text(lines: &[Line]) -> String {
    lines
        .iter()
        .map(|l| l.iter().map(|r| r.text.as_str()).collect::<String>())
        .collect::<Vec<_>>()
        .join("\n")
}

/// A finished command's output, ready to draw: runs of plain text joined across
/// lines (newlines included), styled runs apart. Equal when it is the same output,
/// so the pane doesn't redraw old outputs.
#[derive(Clone, Debug, Default)]
pub struct Output(pub Rc<Vec<Run>>);

impl PartialEq for Output {
    fn eq(&self, other: &Self) -> bool {
        Rc::ptr_eq(&self.0, &other.0)
    }
}

impl Output {
    pub fn from_lines(lines: &[Line]) -> Self {
        let mut runs: Vec<Run> = Vec::new();
        let mut push = |text: &str, style: &str| match runs.last_mut() {
            Some(last) if last.style == style => last.text.push_str(text),
            _ => runs.push(Run { text: text.to_string(), style: style.to_string(), cursor: false }),
        };
        for (i, line) in lines.iter().enumerate() {
            if i > 0 {
                push("\n", "");
            }
            for r in line {
                push(&r.text, &r.style);
            }
        }
        Output(Rc::new(runs))
    }

    pub fn is_empty(&self) -> bool {
        self.0.iter().all(|r| r.text.is_empty())
    }
}

/// What the terminal answers on its own (`replies`): cursor position and device
/// attribute queries (prompt_toolkit, vim and others ask, and some wait for the
/// answer). `dropped` counts lines gone from the top of the scrollback, so lines
/// keep their numbers once it is full.
#[derive(Default)]
struct Replies {
    replies: Vec<u8>,
    dropped: usize,
}

impl vt100::Callbacks for Replies {
    fn on_scroll(&mut self, _: vt100::capture::RowContents<'_>, alternate_screen: bool) {
        if !alternate_screen {
            self.dropped += 1;
        }
    }

    fn unhandled_csi(
        &mut self,
        screen: &mut vt100::Screen,
        i1: Option<u8>,
        _i2: Option<u8>,
        params: &[&[u16]],
        c: char,
    ) {
        let first = params.first().and_then(|p| p.first()).copied().unwrap_or(0);
        match (i1, c, first) {
            (None, 'n', 6) => {
                let (row, col) = screen.cursor_position();
                self.replies.extend(format!("\x1b[{};{}R", row + 1, col + 1).bytes());
            }
            (None, 'n', 5) => self.replies.extend(b"\x1b[0n"),
            (None, 'c', 0) => self.replies.extend(b"\x1b[?62;22c"),
            (Some(b'>'), 'c', 0) => self.replies.extend(b"\x1b[>1;10;0c"),
            _ => {}
        }
    }
}

type Parser = vt100::Parser<Replies>;

/// A screen whose first row stands for the command line, as in a terminal where
/// the command was typed on the row above its output (Python's REPL starts by
/// going up a row and back down). Not drawn unless something was written there.
fn new_parser(rows: u16, cols: u16) -> Parser {
    let mut p = vt100::Parser::new_with_callbacks(nz(rows), nz(cols), SCROLLBACK, Replies::default());
    p.process(b"\r\n");
    p
}

/// A command running in a pseudo-terminal: one of the Terminal pane's (keyed by
/// its tab, `term:<tab>`) or one the model started with Bash `interactive`
/// (keyed by its task id).
pub struct Pty {
    pub task: Arc<Task>,
    key: String,
    master: OwnedFd,
    /// The terminal's device (`/dev/pts/N`), to see who reads it.
    pts: PathBuf,
    pid: Option<u32>,
    input: mpsc::Sender<Vec<u8>>,
    parser: Mutex<Parser>,
    /// The user typed Ctrl+C (an exit by SIGINT then needs no note).
    interrupted: AtomicBool,
    last_output: Mutex<Instant>,
    last_input: Mutex<Instant>,
    /// The first line (numbered as in [`View`]) the model hasn't seen in full.
    reported: Mutex<usize>,
    /// Every line it left (numbered, notes last) and whether it failed.
    finished: Mutex<Option<(Numbered, bool)>>,
    ended: watch::Sender<bool>,
    secret: watch::Sender<Secret>,
}

/// What the pane is showing while a command runs: the end of its output with a
/// number per line (stable while lines scroll, for keyed redraws).
pub struct View {
    pub lines: Vec<(usize, Line)>,
    /// A full-screen program (alternate screen): draw every row, nothing above.
    pub alternate: bool,
}

/// How a command waits for the keyboard.
#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Waiting {
    /// A line of input (a question, `read`, `input()`).
    Line,
    /// A line typed without echo: a password.
    Password,
    /// It reads keys itself (menus, REPLs, editors, pagers).
    Keys,
}

/// The user's part in a password prompt of the model's command.
#[derive(Clone, Copy, PartialEq, Debug, Default)]
pub enum Secret {
    #[default]
    None,
    /// The password card is up; the model's call waits for the user.
    Asking,
    /// The user chose not to type one: the model hears about the prompt.
    Skipped,
}

/// Why [`Pty::settle`] returned.
#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Settled {
    Ended,
    Waiting(Waiting),
    /// Nothing new printed for [`QUIET_LONG`], and it doesn't look like waiting
    /// for input (it may be working, or reading in a way not seen here).
    Quiet,
    /// Still printing when the time ran out.
    Running,
}

/// Output quiet this long before a command counts as waiting for input.
const QUIET: Duration = Duration::from_millis(700);
/// Quiet this long, the model hears back anyway.
pub const QUIET_LONG: Duration = Duration::from_secs(15);
/// Lines in one report to the model (the end of them).
const REPORT_LINES: usize = 300;

/// The keys [`named_key`] knows, for the model.
pub const KEY_NAMES: &str = "Enter, Tab, Shift+Tab, Escape, Backspace, Delete, Up, Down, Left, Right, Home, End, PageUp, PageDown, Space, and Ctrl+letter (Ctrl+C, Ctrl+D, ...)";

/// What a terminal sends for a key named by the model ("Enter", "Down", "Ctrl+C").
pub fn named_key(name: &str, app_cursor: bool) -> Option<Vec<u8>> {
    let lower = name.trim().to_ascii_lowercase().replace([' ', '_'], "");
    let lower = lower.strip_prefix("arrow").unwrap_or(&lower);
    let cursor = |c: char| if app_cursor { format!("\x1bO{c}") } else { format!("\x1b[{c}") };
    let seq = match lower {
        "enter" | "return" => "\r".to_string(),
        "tab" => "\t".to_string(),
        "shift+tab" | "backtab" => "\x1b[Z".to_string(),
        "escape" | "esc" => "\x1b".to_string(),
        "backspace" => "\x7f".to_string(),
        "delete" | "del" => "\x1b[3~".to_string(),
        "up" => cursor('A'),
        "down" => cursor('B'),
        "right" => cursor('C'),
        "left" => cursor('D'),
        "home" => cursor('H'),
        "end" => cursor('F'),
        "pageup" => "\x1b[5~".to_string(),
        "pagedown" => "\x1b[6~".to_string(),
        "space" => " ".to_string(),
        _ => {
            let rest = lower.strip_prefix("ctrl+").or_else(|| lower.strip_prefix("ctrl-"))?;
            let mut chars = rest.chars();
            let c = match (chars.next(), chars.next()) {
                (Some(c), None) => c,
                _ => return None,
            };
            let b = match c {
                'a'..='z' => c as u8 - b'a' + 1,
                '[' => 0x1b,
                '\\' => 0x1c,
                ']' => 0x1d,
                '@' | ' ' => 0,
                _ => return None,
            };
            return Some(vec![b]);
        }
    };
    Some(seq.into_bytes())
}

impl Pty {
    /// Send bytes to the program (keys as a terminal encodes them).
    pub fn write(&self, bytes: &[u8]) {
        if bytes == [3] {
            self.interrupted.store(true, Ordering::SeqCst);
        }
        *self.last_input.lock().unwrap() = Instant::now();
        let _ = self.input.send(bytes.to_vec());
    }

    /// Send pasted (or composed) text: newlines as Enter, inside bracketed-paste
    /// markers when the program asked for them.
    pub fn paste(&self, text: &str) {
        let text = text.replace("\r\n", "\r").replace('\n', "\r");
        if self.parser.lock().unwrap().screen().bracketed_paste() && text.chars().count() > 1 {
            self.write(format!("\x1b[200~{text}\x1b[201~").as_bytes());
        } else {
            self.write(text.as_bytes());
        }
    }

    /// Arrow keys are sent as `ESC O x` instead of `ESC [ x` (less, vim, readline ask).
    pub fn application_cursor(&self) -> bool {
        self.parser.lock().unwrap().screen().application_cursor()
    }

    fn resize(&self, rows: u16, cols: u16) {
        self.parser.lock().unwrap().set_size(nz(rows), nz(cols));
        let ws = libc::winsize { ws_row: rows, ws_col: cols, ws_xpixel: 0, ws_ypixel: 0 };
        // SAFETY: TIOCSWINSZ reads a winsize from the pointer; the fd is our master.
        unsafe {
            libc::ioctl(self.master.as_raw_fd(), libc::TIOCSWINSZ, &ws);
        }
    }

    /// Kill the command and whatever has the terminal now (an interactive shell
    /// started inside puts its jobs in groups of their own).
    fn kill(&self) {
        // SAFETY: plain libc calls on our own fd and process groups.
        unsafe {
            let fg = libc::tcgetpgrp(self.master.as_raw_fd());
            if fg > 0 {
                libc::kill(-fg, libc::SIGKILL);
            }
        }
        kill_group(self.pid);
    }

    pub fn view(&self, max: usize) -> View {
        let mut parser = self.parser.lock().unwrap();
        let (screen, cb) = parser.screen_and_callbacks_mut();
        let alternate = screen.alternate_screen();
        let lines = lines_from(screen, cb.dropped, 0, Some(max), true);
        View { lines, alternate }
    }

    /// The last `n` lines on screen as text (for the permission card).
    pub fn tail_text(&self, n: usize) -> String {
        let lines: Vec<Line> = self.view(n).lines.into_iter().map(|(_, l)| l).collect();
        plain_text(&lines).trim_end().to_string()
    }

    /// Everything the command left on the screen and above it.
    fn final_lines(&self) -> Vec<(usize, Line)> {
        let mut parser = self.parser.lock().unwrap();
        if parser.screen().alternate_screen() {
            // Killed inside a full-screen program: show the normal screen.
            parser.process(b"\x1b[?1049l");
        }
        let (screen, cb) = parser.screen_and_callbacks_mut();
        let mut lines = lines_from(screen, cb.dropped, 0, None, false);
        while lines.last().is_some_and(|(_, l)| l.is_empty()) {
            lines.pop();
        }
        lines
    }

    /// Keep the task's output (Tasks pane, TaskOutput) to the screen's text.
    fn mirror(&self) {
        let lines: Vec<Line> = self.view(400).lines.into_iter().map(|(_, l)| l).collect();
        self.task.set_output(plain_text(&lines).trim_end());
    }

    /// Whether the command is waiting for the keyboard: the terminal's mode says
    /// a program reads keys itself or reads a password, or a process of the
    /// command is blocked reading the terminal.
    pub fn waiting(&self) -> Option<Waiting> {
        // SAFETY: tcgetattr fills the struct; on a pty master it reports the
        // terminal's mode as set by the program.
        let mut t: libc::termios = unsafe { std::mem::zeroed() };
        if unsafe { libc::tcgetattr(self.master.as_raw_fd(), &mut t) } != 0 {
            return None;
        }
        if t.c_lflag & libc::ICANON == 0 {
            return Some(Waiting::Keys);
        }
        if t.c_lflag & libc::ECHO == 0 {
            return Some(Waiting::Password);
        }
        self.reading_terminal().then_some(Waiting::Line)
    }

    /// A process of this command's session sleeps in `read` on the terminal.
    fn reading_terminal(&self) -> bool {
        let Some(sid) = self.pid else { return false };
        let Ok(dir) = std::fs::read_dir("/proc") else { return false };
        for e in dir.flatten() {
            let Some(pid) = e.file_name().to_str().and_then(|n| n.parse::<u32>().ok()) else { continue };
            let Ok(stat) = std::fs::read_to_string(format!("/proc/{pid}/stat")) else { continue };
            // After the command name: state, ppid, pgrp, session.
            let Some(rest) = stat.rfind(')').map(|i| &stat[i + 1..]) else { continue };
            let f: Vec<&str> = rest.split_whitespace().take(4).collect();
            if f.len() < 4 || f[3].parse::<u32>() != Ok(sid) || f[0] != "S" {
                continue;
            }
            let Ok(call) = std::fs::read_to_string(format!("/proc/{pid}/syscall")) else { continue };
            let mut it = call.split_whitespace();
            let (Some(nr), Some(fd)) = (it.next(), it.next()) else { continue };
            if nr.parse::<i64>() != Ok(libc::SYS_read) {
                continue;
            }
            let Ok(fd) = u64::from_str_radix(fd.trim_start_matches("0x"), 16) else { continue };
            if let Ok(target) = std::fs::read_link(format!("/proc/{pid}/fd/{fd}"))
                && (target == self.pts || target == Path::new("/dev/tty"))
            {
                return true;
            }
        }
        false
    }

    /// Wait until the command ends, waits for input, stays quiet for
    /// [`QUIET_LONG`] or `timeout` passes. `None`: cancelled.
    pub async fn settle(&self, timeout: Duration, cancel: &CancellationToken) -> Option<Settled> {
        let start = Instant::now();
        let mut ended = self.ended.subscribe();
        loop {
            if *ended.borrow() {
                return Some(Settled::Ended);
            }
            let last = (*self.last_output.lock().unwrap()).max(*self.last_input.lock().unwrap());
            if last.elapsed() >= QUIET
                && let Some(w) = self.waiting()
            {
                return Some(Settled::Waiting(w));
            }
            if last.max(start).elapsed() >= QUIET_LONG {
                return Some(Settled::Quiet);
            }
            if start.elapsed() >= timeout {
                return Some(Settled::Running);
            }
            tokio::select! {
                _ = ended.changed() => {}
                _ = tokio::time::sleep(Duration::from_millis(150)) => {}
                _ = cancel.cancelled() => return None,
            }
        }
    }

    /// Show the user the password card for this command (see [`asking_secret`]).
    pub fn ask_secret(&self) {
        self.secret.send_replace(Secret::Asking);
        SECRETS.send_modify(|r| *r = r.wrapping_add(1));
    }

    /// The user typed the password: it goes to the command and Enter after it,
    /// never through the model.
    pub fn send_secret(&self, secret: &str) {
        self.write(format!("{secret}\r").as_bytes());
        self.set_secret(Secret::None);
    }

    /// The user won't type a password here.
    pub fn skip_secret(&self) {
        self.set_secret(Secret::Skipped);
    }

    fn set_secret(&self, s: Secret) {
        self.secret.send_replace(s);
        SECRETS.send_modify(|r| *r = r.wrapping_add(1));
    }

    pub fn secret_state(&self) -> Secret {
        *self.secret.borrow()
    }

    /// Until the user has typed the password or skipped it.
    pub async fn secret_answered(&self) {
        let mut rx = self.secret.subscribe();
        let _ = rx.wait_for(|s| *s != Secret::Asking).await;
    }

    pub async fn wait_end(&self) {
        let mut ended = self.ended.subscribe();
        let _ = ended.wait_for(|e| *e).await;
    }

    /// Whether it failed, once it has ended.
    pub fn failed(&self) -> Option<bool> {
        self.finished.lock().unwrap().as_ref().map(|(_, e)| *e)
    }

    /// What the model sees: the lines printed since its last look (the line the
    /// cursor was on is shown again, with what was typed there since), or a
    /// full-screen program's screen.
    pub fn report(&self) -> String {
        let from = *self.reported.lock().unwrap();
        let (lines, next, alternate) = match &*self.finished.lock().unwrap() {
            Some((all, _)) => (all.iter().filter(|(n, _)| *n >= from).cloned().collect::<Vec<_>>(), usize::MAX, false),
            None => {
                let mut parser = self.parser.lock().unwrap();
                let (screen, cb) = parser.screen_and_callbacks_mut();
                let dropped = cb.dropped;
                let alternate = screen.alternate_screen();
                let (crow, _) = screen.cursor_position();
                let next = if alternate { from } else { dropped + screen.scrollback_len() + usize::from(crow) };
                let mut lines = lines_from(screen, dropped, if alternate { 0 } else { from }, Some(REPORT_LINES), false);
                while lines.last().is_some_and(|(_, l)| l.is_empty()) {
                    lines.pop();
                }
                (lines, next, alternate)
            }
        };
        *self.reported.lock().unwrap() = next;
        let mut text = String::new();
        if alternate {
            text.push_str("[A full-screen program; its screen now:]\n");
        } else if lines.first().is_some_and(|(n, _)| *n > from) {
            text.push_str("[… earlier lines not shown …]\n");
        }
        let lines: Vec<Line> = lines.into_iter().map(|(_, l)| l).collect();
        text.push_str(&plain_text(&lines));
        text
    }
}

/// Main-screen lines numbered from the first one ever printed (`dropped` of them
/// are gone from the scrollback), from line `from` on, the last `max` at most;
/// a full-screen program's rows instead. The screen's rows end at the last
/// written one, or the cursor's (`cursor`: marked). The hidden command-line row
/// (line 0) is left out while empty.
fn lines_from(screen: &mut vt100::Screen, dropped: usize, from: usize, max: Option<usize>, cursor: bool) -> Vec<(usize, Line)> {
    let rows = screen.size().0.get();
    let alternate = screen.alternate_screen();
    let (crow, ccol) = screen.cursor_position();
    let mark = cursor && !screen.hide_cursor();
    let mut grid: Vec<Line> = (0..rows)
        .map(|r| line_at(screen, r, (mark && r == crow).then_some(ccol)))
        .collect();
    if alternate {
        return grid.into_iter().enumerate().collect();
    }
    let keep = grid
        .iter()
        .rposition(|l| !l.is_empty())
        .map_or(0, |i| i + 1)
        .max(if cursor { usize::from(crow) + 1 } else { 0 });
    grid.truncate(keep);
    let back = screen.scrollback_len();
    let end = dropped + back + grid.len();
    let mut from = from.max(dropped);
    if let Some(m) = max {
        from = from.max(end.saturating_sub(m));
    }
    let skip = from - dropped;
    let mut lines: Vec<(usize, Line)> = if skip < back {
        scrollback_lines(screen, skip)
            .into_iter()
            .enumerate()
            .map(|(i, l)| (from + i, l))
            .collect()
    } else {
        Vec::new()
    };
    lines.extend(
        grid.into_iter()
            .enumerate()
            .map(|(i, l)| (dropped + back + i, l))
            .filter(|(n, _)| *n >= from),
    );
    if lines.first().is_some_and(|(n, l)| *n == 0 && l.is_empty()) {
        lines.remove(0);
    }
    lines
}

fn nz(n: u16) -> NonZeroU16 {
    NonZeroU16::new(n.max(1)).unwrap()
}

/// Scrollback lines from `from` on (oldest first), read a screenful at a time.
fn scrollback_lines(screen: &mut vt100::Screen, from: usize) -> Vec<Line> {
    let len = screen.scrollback_len();
    let rows = usize::from(screen.size().0.get());
    let mut out = Vec::with_capacity(len.saturating_sub(from));
    let mut k = from;
    while k < len {
        let offset = len - k;
        screen.set_scrollback(offset);
        let n = offset.min(rows);
        out.extend((0..n).map(|r| line_at(screen, r as u16, None)));
        k += n;
    }
    screen.set_scrollback(0);
    out
}

/// How a cell looks, compared before building its CSS.
#[derive(Clone, Copy, PartialEq)]
struct Look {
    fg: vt100::Color,
    bg: vt100::Color,
    bold: bool,
    dim: bool,
    italic: bool,
    underline: bool,
    inverse: bool,
}

impl Look {
    fn of(c: &vt100::Cell) -> Self {
        Look {
            fg: c.fgcolor(),
            bg: c.bgcolor(),
            bold: c.bold(),
            dim: c.dim(),
            italic: c.italic(),
            underline: c.underline(),
            inverse: c.inverse(),
        }
    }

    fn css(&self) -> String {
        let (mut fg, mut bg) = (color_css(self.fg), color_css(self.bg));
        if self.inverse {
            let f = bg.take().unwrap_or_else(|| "var(--bg)".into());
            bg = Some(fg.take().unwrap_or_else(|| "currentColor".into()));
            fg = Some(f);
        }
        let mut css = String::new();
        if let Some(f) = fg {
            css += &format!("color:{f};");
        }
        if let Some(b) = bg {
            css += &format!("background:{b};");
        }
        if self.bold {
            css += "font-weight:700;";
        }
        if self.dim {
            css += "opacity:.6;";
        }
        if self.italic {
            css += "font-style:italic;";
        }
        if self.underline {
            css += "text-decoration:underline;";
        }
        css
    }
}

/// CSS for a terminal color (`None`: the default). The 16 basic colors come from
/// the theme (`--ansi-N` in style.css), the rest are the standard xterm ones.
pub fn color_css(c: vt100::Color) -> Option<String> {
    match c {
        vt100::Color::Default => None,
        vt100::Color::Idx(n) if n < 16 => Some(format!("var(--ansi-{n})")),
        vt100::Color::Idx(n) if n < 232 => {
            let level = |v: u8| if v == 0 { 0 } else { 55 + v * 40 };
            let n = n - 16;
            Some(format!("#{:02x}{:02x}{:02x}", level(n / 36), level(n / 6 % 6), level(n % 6)))
        }
        vt100::Color::Idx(n) => {
            let g = 8 + (n - 232) * 10;
            Some(format!("#{g:02x}{g:02x}{g:02x}"))
        }
        vt100::Color::Rgb(r, g, b) => Some(format!("#{r:02x}{g:02x}{b:02x}")),
    }
}

/// One screen row as runs, without the blank cells at its end (up to the cursor).
fn line_at(screen: &vt100::Screen, row: u16, cursor: Option<u16>) -> Line {
    let cols = screen.size().1.get();
    let shows = |c: &vt100::Cell| {
        (c.has_contents() && c.contents() != " ") || c.bgcolor() != vt100::Color::Default || c.inverse()
    };
    let mut end = (0..cols)
        .rev()
        .find(|&c| screen.cell(row, c).is_some_and(shows))
        .map_or(0, |c| c + 1);
    if let Some(c) = cursor {
        end = end.max(c.min(cols - 1) + 1);
    }
    let mut line: Line = Vec::new();
    let mut look: Option<Look> = None;
    for col in 0..end {
        let Some(cell) = screen.cell(row, col) else { break };
        if cell.is_wide_continuation() {
            continue;
        }
        let text = if cell.has_contents() { cell.contents() } else { " " };
        let at_cursor = cursor == Some(col);
        let l = Look::of(cell);
        match line.last_mut() {
            Some(r) if !at_cursor && !r.cursor && look == Some(l) => r.text.push_str(text),
            _ => {
                line.push(Run { text: text.to_string(), style: l.css(), cursor: at_cursor });
                look = Some(l);
            }
        }
        if at_cursor {
            // The next cell starts a run of its own.
            look = None;
        }
    }
    line
}

static SESSIONS: LazyLock<Mutex<HashMap<String, Arc<Pty>>>> = LazyLock::new(Default::default);
static SIZE: Mutex<(u16, u16)> = Mutex::new((24, 80));
static REV: LazyLock<watch::Sender<u64>> = LazyLock::new(|| watch::channel(0).0);
/// Changes when a password card comes up or goes.
static SECRETS: LazyLock<watch::Sender<u64>> = LazyLock::new(|| watch::channel(0).0);

/// The model's commands of `owner` (a session) waiting for the user to type a
/// password, oldest first.
pub fn asking_secret(owner: &str) -> Vec<Arc<Pty>> {
    let mut v: Vec<Arc<Pty>> = SESSIONS
        .lock()
        .unwrap()
        .values()
        .filter(|p| p.task.owner == owner && p.secret_state() == Secret::Asking)
        .cloned()
        .collect();
    v.sort_by_key(|p| p.task.started);
    v
}

/// Changes when a password card should come up or go.
pub fn subscribe_secrets() -> watch::Receiver<u64> {
    SECRETS.subscribe()
}

/// The command running in a terminal tab (`term:<tab>`), or the model's
/// interactive command with this task id, if it is running.
pub fn session(key: &str) -> Option<Arc<Pty>> {
    SESSIONS.lock().unwrap().get(key).cloned()
}

/// Changes whenever a terminal's screen changes.
pub fn subscribe() -> watch::Receiver<u64> {
    REV.subscribe()
}

fn bump() {
    REV.send_modify(|r| *r = r.wrapping_add(1));
}

/// The pane's size in character cells; running commands are resized (SIGWINCH).
pub fn set_size(rows: u16, cols: u16) {
    let size = (rows.clamp(2, 500), cols.clamp(10, 1000));
    {
        let mut s = SIZE.lock().unwrap();
        if *s == size {
            return;
        }
        *s = size;
    }
    for p in SESSIONS.lock().unwrap().values() {
        p.resize(size.0, size.1);
    }
    bump();
}

/// How a command ended, for the pane.
pub struct Finished {
    pub lines: Vec<Line>,
    pub is_error: bool,
}

fn open_pty(rows: u16, cols: u16) -> std::io::Result<(OwnedFd, OwnedFd)> {
    let (mut master, mut slave) = (-1, -1);
    let ws = libc::winsize { ws_row: rows, ws_col: cols, ws_xpixel: 0, ws_ypixel: 0 };
    // SAFETY: openpty writes two fds; the name and termios pointers may be null.
    let r = unsafe { libc::openpty(&mut master, &mut slave, std::ptr::null_mut(), std::ptr::null(), &ws) };
    if r != 0 {
        return Err(std::io::Error::last_os_error());
    }
    // SAFETY: both fds were just opened and are owned by nobody else.
    let fds = unsafe { (OwnedFd::from_raw_fd(master), OwnedFd::from_raw_fd(slave)) };
    for fd in [&fds.0, &fds.1] {
        // SAFETY: setting close-on-exec on our own fd, so commands don't inherit it.
        unsafe {
            libc::fcntl(fd.as_raw_fd(), libc::F_SETFD, libc::FD_CLOEXEC);
        }
    }
    Ok(fds)
}

/// The device name of a pty's other end.
fn pts_name(master: &OwnedFd) -> PathBuf {
    let mut buf = [0u8; 128];
    // SAFETY: ptsname_r writes a NUL-terminated name into the buffer.
    if unsafe { libc::ptsname_r(master.as_raw_fd(), buf.as_mut_ptr().cast(), buf.len()) } != 0 {
        return PathBuf::new();
    }
    let end = buf.iter().position(|&b| b == 0).unwrap_or(0);
    PathBuf::from(String::from_utf8_lossy(&buf[..end]).to_string())
}

/// Run `command` in a new pseudo-terminal (the session's controlling terminal)
/// until it ends or the user stops its task; the tab's directory follows a `cd`.
pub async fn run(command: &str, ctx: &ToolContext) -> Finished {
    let title = command.lines().next().unwrap_or("").trim().to_string();
    match spawn(command, ctx, &title, false) {
        Ok(pty) => {
            pty.wait_end().await;
            let (lines, is_error) = pty.finished.lock().unwrap().take().unwrap_or_default();
            Finished { lines: lines.into_iter().map(|(_, l)| l).collect(), is_error }
        }
        Err(e) => Finished { lines: vec![text_line(&format!("Failed to start bash: {e}"))], is_error: true },
    }
}

/// Start `command` in a new pseudo-terminal, whose screen and input go through
/// the returned [`Pty`] until it ends. `model`: for the model (Bash
/// `interactive`): its task is listed like a background one and pagers print
/// everything; else for the Terminal pane, whose working directory follows a `cd`.
pub fn spawn(command: &str, ctx: &ToolContext, title: &str, model: bool) -> Result<Arc<Pty>, String> {
    let cwd = {
        let c = ctx.cwd.lock().unwrap().clone();
        if c.is_dir() { c } else { ctx.project.clone() }
    };
    let (rows, cols) = *SIZE.lock().unwrap();
    let (master, slave) = open_pty(rows, cols).map_err(|e| e.to_string())?;
    let fds = (|| Ok::<_, std::io::Error>((master.try_clone()?, master.try_clone()?, slave.try_clone()?, slave.try_clone()?)))();
    let (reader_fd, writer_fd, slave_in, slave_out) = fds.map_err(|_| "could not duplicate the terminal".to_string())?;
    let cwd_file = (!model).then(|| std::env::temp_dir().join(format!("llama-code-cwd-{}", uuid::Uuid::new_v4())));
    let script = match &cwd_file {
        Some(_) => format!("trap 'printf %s \"$PWD\" > \"$__LLAMA_CODE_CWD_FILE\" 2>/dev/null' EXIT\n{command}\n"),
        None => format!("{command}\n"),
    };
    let mut cmd = bash::shell_base(script, &cwd);
    if let Some(f) = &cwd_file {
        cmd.env("__LLAMA_CODE_CWD_FILE", f);
    }
    if model {
        cmd.env("PAGER", "cat").env("GIT_PAGER", "cat");
    }
    cmd.env("TERM", "xterm-256color")
        .env("COLORTERM", "truecolor")
        .stdin(Stdio::from(slave_in))
        .stdout(Stdio::from(slave_out))
        .stderr(Stdio::from(slave));
    // SAFETY: only async-signal-safe calls between fork and exec. A new session
    // whose controlling terminal is the pty (stdin): /dev/tty works (sudo, ssh)
    // and Ctrl+C reaches the program as SIGINT.
    unsafe {
        cmd.pre_exec(|| {
            if libc::setsid() < 0 || libc::ioctl(0, libc::TIOCSCTTY, 0) < 0 {
                return Err(std::io::Error::last_os_error());
            }
            Ok(())
        });
    }
    let spawned = cmd.spawn();
    // Our copies of the terminal's other end: reading sees EOF once the command's are gone.
    drop(cmd);
    let child = spawned.map_err(|e| e.to_string())?;
    let task = registry().start(&ctx.owner, title, command, model);
    if model {
        task.set_interactive();
    }
    let pid = child.id();
    task.set_pgid(pid);

    let (input, input_rx) = mpsc::channel::<Vec<u8>>();
    let now = Instant::now();
    let pty = Arc::new(Pty {
        key: if model { task.id.clone() } else { ctx.owner.clone() },
        task,
        pts: pts_name(&master),
        master,
        pid,
        input,
        parser: Mutex::new(new_parser(rows, cols)),
        interrupted: AtomicBool::new(false),
        last_output: Mutex::new(now),
        last_input: Mutex::new(now),
        // Line 0 is the command line's row.
        reported: Mutex::new(1),
        finished: Mutex::new(None),
        ended: watch::channel(false).0,
        secret: watch::channel(Secret::None).0,
    });
    std::thread::spawn(move || write_loop(writer_fd, input_rx));
    let stop_reading = Arc::new(AtomicBool::new(false));
    let (done_tx, done_rx) = oneshot::channel();
    {
        let (pty, stop) = (pty.clone(), stop_reading.clone());
        std::thread::spawn(move || {
            read_loop(&pty, reader_fd, &stop);
            let _ = done_tx.send(());
        });
    }
    SESSIONS.lock().unwrap().insert(pty.key.clone(), pty.clone());
    bump();
    tokio::spawn(supervise(pty.clone(), child, done_rx, stop_reading, cwd_file, ctx.cwd.clone()));
    Ok(pty)
}

/// Wait for the command to end (or be stopped), then keep what it left.
async fn supervise(
    pty: Arc<Pty>,
    mut child: tokio::process::Child,
    done_rx: oneshot::Receiver<()>,
    stop_reading: Arc<AtomicBool>,
    cwd_file: Option<PathBuf>,
    cwd: Arc<Mutex<PathBuf>>,
) {
    let model = cwd_file.is_none();
    let mut tick = tokio::time::interval(Duration::from_millis(500));
    let (status, stopped) = loop {
        tokio::select! {
            s = child.wait() => break (s.ok(), false),
            _ = pty.task.stop.cancelled() => {
                pty.kill();
                let _ = child.wait().await;
                break (None, true);
            }
            _ = tick.tick(), if model => pty.mirror(),
        }
    };
    // Processes the command left running keep the terminal open.
    let mut left_running = false;
    if tokio::time::timeout(Duration::from_secs(2), done_rx).await.is_err() {
        pty.kill();
        left_running = !stopped;
        stop_reading.store(true, Ordering::SeqCst);
    }
    if let Some(f) = &cwd_file {
        if let Ok(new_cwd) = std::fs::read_to_string(f) {
            let new_cwd = PathBuf::from(new_cwd.trim_end_matches('\n'));
            if new_cwd.is_dir() {
                *cwd.lock().unwrap() = new_cwd;
            }
        }
        let _ = std::fs::remove_file(f);
    }

    let mut lines = pty.final_lines();
    let code = status.and_then(|s| s.code());
    let signal = status.and_then(|s| s.signal());
    let interrupted = pty.interrupted.load(Ordering::SeqCst);
    let (note, how) = if stopped {
        (Some("Command stopped by the user.".to_string()), TaskStatus::Stopped)
    } else {
        match (code, signal) {
            (Some(0), _) => (None, TaskStatus::Done),
            // Ctrl+C: the terminal already shows ^C.
            (Some(130), _) | (None, Some(libc::SIGINT)) if interrupted => (None, TaskStatus::Failed),
            (Some(c), _) => (Some(format!("[exit code {c}]")), TaskStatus::Failed),
            (None, s) => (Some(format!("[terminated by {}]", bash::signal_name(s))), TaskStatus::Failed),
        }
    };
    let mut next = lines.last().map_or(1, |(n, _)| n + 1);
    let mut add = |text: &str| {
        lines.push((next, text_line(text)));
        next += 1;
    };
    if left_running {
        add("[processes the command left running were stopped]");
    }
    if let Some(n) = note {
        add(&n);
    }
    let plain: Vec<Line> = lines.iter().map(|(_, l)| l.clone()).collect();
    pty.task.set_output(&plain_text(&plain));
    *pty.finished.lock().unwrap() = Some((lines, how != TaskStatus::Done));
    SESSIONS.lock().unwrap().remove(&pty.key);
    pty.task.finish(how, code);
    pty.ended.send_replace(true);
    if pty.secret_state() == Secret::Asking {
        pty.set_secret(Secret::None);
    }
    bump();
}

fn read_loop(pty: &Pty, fd: OwnedFd, stop: &AtomicBool) {
    let mut buf = vec![0u8; 64 * 1024];
    let mut pfd = libc::pollfd { fd: fd.as_raw_fd(), events: libc::POLLIN, revents: 0 };
    while !stop.load(Ordering::SeqCst) {
        pfd.revents = 0;
        // SAFETY: one valid pollfd; a timeout so `stop` is checked.
        let r = unsafe { libc::poll(&mut pfd, 1, 100) };
        if r == 0 {
            continue;
        }
        if r < 0 {
            if std::io::Error::last_os_error().kind() == std::io::ErrorKind::Interrupted {
                continue;
            }
            break;
        }
        // SAFETY: reading into our buffer from our fd.
        let n = unsafe { libc::read(fd.as_raw_fd(), buf.as_mut_ptr().cast(), buf.len()) };
        if n < 0 && std::io::Error::last_os_error().kind() == std::io::ErrorKind::Interrupted {
            continue;
        }
        // 0 or EIO: nothing holds the terminal's other end any more.
        if n <= 0 {
            break;
        }
        *pty.last_output.lock().unwrap() = Instant::now();
        let replies = {
            let mut p = pty.parser.lock().unwrap();
            p.process(&buf[..n as usize]);
            std::mem::take(&mut p.callbacks_mut().replies)
        };
        if !replies.is_empty() {
            pty.write(&replies);
        }
        bump();
    }
}

fn write_loop(fd: OwnedFd, rx: mpsc::Receiver<Vec<u8>>) {
    let mut f = std::fs::File::from(fd);
    for bytes in rx {
        if f.write_all(&bytes).is_err() {
            break;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ctx() -> (tempfile::TempDir, ToolContext) {
        let dir = tempfile::tempdir().unwrap();
        let mut c = ToolContext::new(dir.path().to_path_buf());
        c.owner = format!("term-test:{}", uuid::Uuid::new_v4());
        (dir, c)
    }

    async fn wait_for(owner: &str, text: &str) {
        for _ in 0..200 {
            if let Some(p) = session(owner) {
                let v = p.view(100);
                if plain_text(&v.lines.into_iter().map(|(_, l)| l).collect::<Vec<_>>()).contains(text) {
                    return;
                }
            }
            tokio::time::sleep(Duration::from_millis(25)).await;
        }
        panic!("never showed {text:?}");
    }

    /// A pty with no command, fed by hand.
    fn test_pty(rows: u16, cols: u16) -> (Pty, OwnedFd) {
        let (master, slave) = open_pty(rows, cols).unwrap();
        let now = Instant::now();
        let pty = Pty {
            task: registry().start("term-test:hand", "t", "t", false),
            key: String::new(),
            pts: pts_name(&master),
            master,
            pid: None,
            input: mpsc::channel().0,
            parser: Mutex::new(new_parser(rows, cols)),
            interrupted: AtomicBool::new(false),
            last_output: Mutex::new(now),
            last_input: Mutex::new(now),
            reported: Mutex::new(1),
            finished: Mutex::new(None),
            ended: watch::channel(false).0,
            secret: watch::channel(Secret::None).0,
        };
        (pty, slave)
    }

    #[tokio::test]
    async fn runs_in_a_terminal_with_colors() {
        let (_d, c) = ctx();
        let out = run("test -t 0 && test -t 1 && printf '\\e[31mred\\e[0m plain\\n'", &c).await;
        assert!(!out.is_error);
        assert_eq!(plain_text(&out.lines), "red plain");
        assert_eq!(out.lines[0][0], Run { text: "red".into(), style: "color:var(--ansi-1);".into(), cursor: false });
        assert_eq!(out.lines[0][1].text, " plain");
    }

    #[tokio::test]
    async fn answers_prompts() {
        let (_d, c) = ctx();
        let owner = c.owner.clone();
        let typing = tokio::spawn(async move {
            wait_for(&owner, "name? ").await;
            let p = session(&owner).unwrap();
            // The cursor sits after the prompt.
            let v = p.view(10);
            let last = &v.lines.last().unwrap().1;
            assert!(last.last().unwrap().cursor, "{last:?}");
            p.write(b"llama\r");
        });
        let out = run("read -p 'name? ' n; echo \"hello [$n]\"", &c).await;
        typing.await.unwrap();
        assert_eq!(plain_text(&out.lines), "name? llama\nhello [llama]");
    }

    #[tokio::test]
    async fn ctrl_c_interrupts_without_a_note() {
        let (_d, c) = ctx();
        let owner = c.owner.clone();
        tokio::spawn(async move {
            wait_for(&owner, "go").await;
            session(&owner).unwrap().write(&[3]);
        });
        let out = run("echo go; sleep 30", &c).await;
        assert!(out.is_error);
        assert_eq!(plain_text(&out.lines), "go\n^C");
    }

    #[tokio::test]
    async fn stopping_kills_it() {
        let (_d, c) = ctx();
        let owner = c.owner.clone();
        tokio::spawn(async move {
            wait_for(&owner, "go").await;
            registry().latest(&owner).unwrap().request_stop();
        });
        let out = run("trap '' INT; echo go; sleep 30", &c).await;
        assert!(out.is_error);
        assert_eq!(plain_text(&out.lines), "go\nCommand stopped by the user.");
    }

    #[tokio::test]
    async fn the_command_line_row_shows_only_when_written() {
        let (_d, c) = ctx();
        // Up a row and back down (Python's REPL), a leading empty line, `clear`.
        let out = run("printf '\\e[1A\\n>>> '; echo; echo; echo x", &c).await;
        assert_eq!(plain_text(&out.lines), ">>>\n\nx");
        let out = run("clear; echo top", &c).await;
        assert_eq!(plain_text(&out.lines), "top");
    }

    #[tokio::test]
    async fn exit_codes_cd_and_size() {
        let (d, c) = ctx();
        std::fs::create_dir(d.path().join("sub")).unwrap();
        let out = run("cd sub; stty size; exit 3", &c).await;
        assert!(out.is_error);
        let (rows, cols) = *SIZE.lock().unwrap();
        assert_eq!(plain_text(&out.lines), format!("{rows} {cols}\n[exit code 3]"));
        assert_eq!(*c.cwd.lock().unwrap(), d.path().join("sub"));
    }

    #[tokio::test]
    async fn full_screen_programs_leave_the_normal_screen() {
        let (_d, c) = ctx();
        let owner = c.owner.clone();
        tokio::spawn(async move {
            wait_for(&owner, "inside").await;
            let p = session(&owner).unwrap();
            let v = p.view(100);
            assert!(v.alternate);
            assert_eq!(v.lines.len(), usize::from(SIZE.lock().unwrap().0));
            p.write(b"\r");
        });
        let out = run("echo before; printf '\\e[?1049h'; echo inside; read x; printf '\\e[?1049l'; echo after", &c).await;
        assert_eq!(plain_text(&out.lines), "before\nafter");
    }

    #[tokio::test]
    async fn answers_cursor_position_queries() {
        let (_d, c) = ctx();
        // Ask where the cursor is and print the answer (read stops at the R; no
        // echo, or the answer could show up before read turns echo off).
        let out = run("stty -echo; printf 'ab\\e[6n'; IFS= read -rs -d R pos; stty echo; printf '\\n%s\\n' \"${pos#*[}\"", &c).await;
        assert_eq!(plain_text(&out.lines), "ab\n2;3");
    }

    #[test]
    fn long_output_keeps_the_end_and_numbers_lines() {
        let (pty, _slave) = test_pty(5, 20);
        let text: String = (1..=30).map(|i| format!("line {i}\r\n")).collect();
        pty.parser.lock().unwrap().process(text.as_bytes());
        let v = pty.view(8);
        let nums: Vec<usize> = v.lines.iter().map(|(n, _)| *n).collect();
        // Line 0 is the command line's row.
        assert_eq!(nums, (24..32).collect::<Vec<_>>());
        assert_eq!(v.lines[0].1[0].text, "line 24");
        // The empty last row holds the cursor.
        assert!(v.lines[7].1[0].cursor);
        let all = pty.final_lines();
        assert_eq!(all.len(), 30);
        assert_eq!(all[0].0, 1);
        assert_eq!(plain_text(&[all[0].1.clone(), all[1].1.clone()]), "line 1\nline 2");
        pty.task.finish(TaskStatus::Done, Some(0));
    }

    #[tokio::test]
    async fn floods_stay_fast_and_keep_the_end() {
        let (_d, c) = ctx();
        let owner = c.owner.clone();
        let watch = tokio::spawn(async move {
            // Lines keep their numbers past the scrollback's capacity.
            let mut last = (0, String::new());
            for _ in 0..400 {
                if let Some(p) = session(&owner) {
                    let v = p.view(50);
                    if let Some((n, l)) = v.lines.iter().rev().find(|(_, l)| !l.is_empty() && !l.iter().any(|r| r.cursor)) {
                        if let Ok(k) = l[0].text.parse::<usize>() {
                            assert_eq!(*n, k, "line {k} numbered {n}");
                        }
                        last = (*n, l[0].text.clone());
                    }
                }
                tokio::time::sleep(Duration::from_millis(5)).await;
            }
            last
        });
        let t = std::time::Instant::now();
        let out = run("seq 1 200000", &c).await;
        assert!(t.elapsed() < Duration::from_secs(10), "took {:?}", t.elapsed());
        assert_eq!(out.lines.len(), SCROLLBACK + usize::from(SIZE.lock().unwrap().0) - 1);
        assert_eq!(out.lines.last().unwrap()[0].text, "200000");
        let _ = watch.await.unwrap();
    }

    #[test]
    fn output_joins_plain_text() {
        let lines = vec![
            text_line("a"),
            vec![Run { text: "b".into(), style: "color:red;".into(), cursor: false }, Run { text: " c".into(), ..Default::default() }],
            vec![],
            text_line("d"),
        ];
        let out = Output::from_lines(&lines);
        let texts: Vec<(&str, &str)> = out.0.iter().map(|r| (r.text.as_str(), r.style.as_str())).collect();
        assert_eq!(texts, [("a\n", ""), ("b", "color:red;"), (" c\n\nd", "")]);
        assert!(Output::from_lines(&[]).is_empty());
    }

    #[test]
    fn named_keys() {
        assert_eq!(named_key("Enter", false).unwrap(), b"\r");
        assert_eq!(named_key("down", false).unwrap(), b"\x1b[B");
        assert_eq!(named_key("ArrowDown", true).unwrap(), b"\x1bOB");
        assert_eq!(named_key("Ctrl+C", false).unwrap(), [3]);
        assert_eq!(named_key("ctrl-d", false).unwrap(), [4]);
        assert_eq!(named_key("Shift+Tab", false).unwrap(), b"\x1b[Z");
        assert_eq!(named_key("Space", false).unwrap(), b" ");
        assert_eq!(named_key("Hyper+Q", false), None);
        assert_eq!(named_key("Ctrl+CC", false), None);
    }

    #[test]
    fn colors() {
        assert_eq!(color_css(vt100::Color::Default), None);
        assert_eq!(color_css(vt100::Color::Idx(9)).unwrap(), "var(--ansi-9)");
        assert_eq!(color_css(vt100::Color::Idx(196)).unwrap(), "#ff0000");
        assert_eq!(color_css(vt100::Color::Idx(16)).unwrap(), "#000000");
        assert_eq!(color_css(vt100::Color::Idx(244)).unwrap(), "#808080");
        assert_eq!(color_css(vt100::Color::Rgb(1, 2, 255)).unwrap(), "#0102ff");
    }
}
