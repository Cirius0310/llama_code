//! Wayland presentation feedback (`wp_presentation`) for the window: the
//! compositor reports when each frame reached the screen, with the display's
//! vblank counter.
//!
//! Used to measure what the user actually sees (the automation bridge's
//! `/present`): at a steady refresh rate every vblank shows a new frame, so the
//! counter of consecutive presented frames goes up by exactly one.
//!
//! GTK 3 doesn't bind the protocol, so the interface descriptions libwayland
//! needs are built here (from presentation-time.xml) and bound on GTK's own
//! connection; the events are dispatched by GTK's main loop.

use std::collections::VecDeque;
use std::ffi::{CStr, c_char, c_int, c_void};
use std::sync::Mutex;
use std::sync::atomic::{AtomicU32, AtomicUsize, Ordering};

use super::frameclock::Wl;

#[repr(C)]
struct WlMessage {
    name: *const c_char,
    signature: *const c_char,
    types: *const *const WlInterface,
}

#[repr(C)]
struct WlInterface {
    name: *const c_char,
    version: c_int,
    method_count: c_int,
    methods: *const WlMessage,
    event_count: c_int,
    events: *const WlMessage,
}

/// The two interfaces, built once (they point at libwayland's own
/// `wl_surface`/`wl_output` descriptions, so they can't be plain statics).
struct Interfaces {
    presentation: *const WlInterface,
    feedback: *const WlInterface,
}

fn interfaces(wl: &Wl) -> Option<Interfaces> {
    static BUILT: Mutex<Option<(usize, usize)>> = Mutex::new(None);
    let mut built = BUILT.lock().unwrap_or_else(|e| e.into_inner());
    if let Some((p, f)) = *built {
        return Some(Interfaces { presentation: p as *const _, feedback: f as *const _ });
    }
    let surface = wl.sym(c"wl_surface_interface")?;
    let output = wl.sym(c"wl_output_interface")?;
    // presentation_time_types[] of the generated code:
    // 7 × NULL, &wl_surface_interface, &wp_presentation_feedback_interface, &wl_output_interface.
    let types: &'static mut [*const WlInterface] = Box::leak(Box::new([
        std::ptr::null(),
        std::ptr::null(),
        std::ptr::null(),
        std::ptr::null(),
        std::ptr::null(),
        std::ptr::null(),
        std::ptr::null(),
        surface.cast(),
        std::ptr::null(), // the feedback interface, filled in below
        output.cast(),
    ]));
    let t = types.as_ptr();
    let msg = |name: &'static CStr, sig: &'static CStr, at: usize| WlMessage {
        name: name.as_ptr(),
        signature: sig.as_ptr(),
        // SAFETY: `at` is within `types` (10 entries).
        types: unsafe { t.add(at) },
    };
    let fb_events: &'static [WlMessage] = Box::leak(Box::new([
        msg(c"sync_output", c"o", 9),
        msg(c"presented", c"uuuuuuu", 0),
        msg(c"discarded", c"", 0),
    ]));
    let feedback: &'static WlInterface = Box::leak(Box::new(WlInterface {
        name: c"wp_presentation_feedback".as_ptr(),
        version: 1,
        method_count: 0,
        methods: std::ptr::null(),
        event_count: 3,
        events: fb_events.as_ptr(),
    }));
    types[8] = feedback;
    let requests: &'static [WlMessage] = Box::leak(Box::new([msg(c"destroy", c"", 0), msg(c"feedback", c"on", 7)]));
    let events: &'static [WlMessage] = Box::leak(Box::new([msg(c"clock_id", c"u", 0)]));
    let presentation: &'static WlInterface = Box::leak(Box::new(WlInterface {
        name: c"wp_presentation".as_ptr(),
        version: 1,
        method_count: 2,
        methods: requests.as_ptr(),
        event_count: 1,
        events: events.as_ptr(),
    }));
    *built = Some((presentation as *const _ as usize, feedback as *const _ as usize));
    Some(Interfaces { presentation, feedback })
}

/// The bound `wp_presentation` (0 until the compositor announced it).
static PRESENTATION: AtomicUsize = AtomicUsize::new(0);
/// The clock presentation times are in (`clock_id`); CLOCK_MONOTONIC is 1.
static CLOCK: AtomicU32 = AtomicU32::new(u32::MAX);

/// One frame on screen: vblank counter, time (ns), refresh period (ns), flags.
#[derive(Clone, Copy)]
pub struct Presented {
    pub seq: u64,
    pub ns: u64,
    pub refresh: u32,
    pub flags: u32,
    /// When the frame was committed (ns; 0 if unknown).
    pub committed: u64,
}

struct Stats {
    presented: VecDeque<Presented>,
    discarded: u64,
    /// Commit times of frames whose feedback hasn't arrived yet, oldest first.
    commits: VecDeque<u64>,
}

static STATS: Mutex<Stats> = Mutex::new(Stats {
    presented: VecDeque::new(),
    discarded: 0,
    commits: VecDeque::new(),
});

/// Note that a frame carrying feedback was committed now.
pub fn note_commit(ns: u64) {
    if PRESENTATION.load(Ordering::Relaxed) == 0 {
        return;
    }
    let mut s = STATS.lock().unwrap_or_else(|e| e.into_inner());
    if s.commits.len() >= 64 {
        s.commits.pop_front();
    }
    s.commits.push_back(ns);
}

/// Frames presented and discarded since the last call.
pub fn take() -> (Vec<Presented>, u64) {
    let mut s = STATS.lock().unwrap_or_else(|e| e.into_inner());
    let out = s.presented.drain(..).collect();
    (out, std::mem::take(&mut s.discarded))
}

#[repr(C)]
struct RegistryListener {
    global: unsafe extern "C" fn(*mut c_void, *mut c_void, u32, *const c_char, u32),
    global_remove: unsafe extern "C" fn(*mut c_void, *mut c_void, u32),
}

#[repr(C)]
struct PresentationListener {
    clock_id: unsafe extern "C" fn(*mut c_void, *mut c_void, u32),
}

#[repr(C)]
struct FeedbackListener {
    sync_output: unsafe extern "C" fn(*mut c_void, *mut c_void, *mut c_void),
    presented: unsafe extern "C" fn(*mut c_void, *mut c_void, u32, u32, u32, u32, u32, u32, u32),
    discarded: unsafe extern "C" fn(*mut c_void, *mut c_void),
}

static REGISTRY_LISTENER: RegistryListener = RegistryListener { global, global_remove };
static PRESENTATION_LISTENER: PresentationListener = PresentationListener { clock_id };
static FEEDBACK_LISTENER: FeedbackListener = FeedbackListener { sync_output, presented, discarded };

unsafe extern "C" fn global(_data: *mut c_void, registry: *mut c_void, name: u32, interface: *const c_char, _version: u32) {
    // SAFETY: libwayland passes a NUL-terminated interface name.
    if interface.is_null() || unsafe { CStr::from_ptr(interface) } != c"wp_presentation" {
        return;
    }
    let Some(wl) = Wl::load() else { return };
    let Some(ifaces) = interfaces(wl) else { return };
    // SAFETY: wl_registry.bind (what libwayland's inline wl_registry_bind does),
    // at version 1 of our description of the interface.
    unsafe {
        let p = (wl.marshal_flags)(
            registry,
            0,
            ifaces.presentation.cast(),
            1,
            0,
            name,
            (*ifaces.presentation).name,
            1u32,
            std::ptr::null_mut::<c_void>(),
        );
        if !p.is_null() {
            (wl.add_listener)(p, (&raw const PRESENTATION_LISTENER).cast(), std::ptr::null_mut());
            PRESENTATION.store(p as usize, Ordering::Release);
        }
    }
}

unsafe extern "C" fn global_remove(_: *mut c_void, _: *mut c_void, _: u32) {}

unsafe extern "C" fn clock_id(_: *mut c_void, _: *mut c_void, clk: u32) {
    CLOCK.store(clk, Ordering::Relaxed);
}

unsafe extern "C" fn sync_output(_: *mut c_void, _: *mut c_void, _: *mut c_void) {}

#[allow(clippy::too_many_arguments)]
unsafe extern "C" fn presented(
    _: *mut c_void,
    fb: *mut c_void,
    sec_hi: u32,
    sec_lo: u32,
    nsec: u32,
    refresh: u32,
    seq_hi: u32,
    seq_lo: u32,
    flags: u32,
) {
    let secs = ((sec_hi as u64) << 32) | sec_lo as u64;
    let mut p = Presented {
        seq: ((seq_hi as u64) << 32) | seq_lo as u64,
        ns: secs * 1_000_000_000 + nsec as u64,
        refresh,
        flags,
        committed: 0,
    };
    if CLOCK.load(Ordering::Relaxed) == libc::CLOCK_MONOTONIC as u32 {
        super::vblank::note_vblank(p.ns, refresh);
    }
    trace(b'P', p.ns);
    {
        let mut s = STATS.lock().unwrap_or_else(|e| e.into_inner());
        p.committed = s.commits.pop_front().unwrap_or(0);
        if s.presented.len() >= 1 << 14 {
            s.presented.pop_front();
        }
        s.presented.push_back(p);
    }
    destroy(fb);
}

unsafe extern "C" fn discarded(_: *mut c_void, fb: *mut c_void) {
    {
        let mut s = STATS.lock().unwrap_or_else(|e| e.into_inner());
        s.discarded += 1;
        s.commits.pop_front();
    }
    destroy(fb);
}

fn destroy(proxy: *mut c_void) {
    if let Some(wl) = Wl::load() {
        // SAFETY: a feedback proxy after its final event.
        unsafe { (wl.destroy)(proxy) };
    }
}

/// Listen for the compositor's `wp_presentation` on GTK's connection.
pub fn bind(wl: &Wl, gdk_display: &gdk::Display) {
    use glib::translate::ToGlibPtr;
    type DisplayFn = unsafe extern "C" fn(*mut gdk::ffi::GdkDisplay) -> *mut c_void;
    let Some(get) = wl.sym(c"gdk_wayland_display_get_wl_display") else { return };
    let Some(registry_iface) = wl.sym(c"wl_registry_interface") else { return };
    // SAFETY: GDK's getter on its Wayland display; then wl_display.get_registry
    // (libwayland's inline wl_display_get_registry), with our listener.
    unsafe {
        let display = std::mem::transmute::<*mut c_void, DisplayFn>(get)(gdk_display.to_glib_none().0);
        if display.is_null() {
            return;
        }
        let version = (wl.get_version)(display);
        let registry = (wl.marshal_flags)(display, 1, registry_iface, version, 0, std::ptr::null_mut::<c_void>());
        if !registry.is_null() {
            (wl.add_listener)(registry, (&raw const REGISTRY_LISTENER).cast(), std::ptr::null_mut());
        }
    }
}

/// Ask for feedback on the next commit of `surface` (once bound).
pub fn request(wl: &Wl, surface: *mut c_void) {
    let p = PRESENTATION.load(Ordering::Acquire) as *mut c_void;
    if p.is_null() {
        return;
    }
    let Some(ifaces) = interfaces(wl) else { return };
    // SAFETY: wp_presentation.feedback(surface, new_id) on our bound object
    // (what the generated inline wp_presentation_feedback does).
    unsafe {
        let fb = (wl.marshal_flags)(
            p,
            1,
            ifaces.feedback.cast(),
            (wl.get_version)(p),
            0,
            surface,
            std::ptr::null_mut::<c_void>(),
        );
        if !fb.is_null() {
            (wl.add_listener)(fb, (&raw const FEEDBACK_LISTENER).cast(), std::ptr::null_mut());
        }
    }
}

/// Pacing events for diagnosis (`LLAMA_CODE_PACE_TRACE=1`): (time ns, kind).
/// Kinds: R frame callback requested, C commit, D callback answered,
/// T hold timed out, K WebKit vblank tick, P frame presented (time = vblank).
static TRACE: Mutex<Vec<(u64, u8)>> = Mutex::new(Vec::new());

fn tracing() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("LLAMA_CODE_PACE_TRACE").is_some())
}

pub fn trace(kind: u8, ns: u64) {
    if tracing() {
        let mut t = TRACE.lock().unwrap_or_else(|e| e.into_inner());
        if t.len() < 1 << 20 {
            t.push((ns, kind));
        }
    }
}

/// The trace so far (and clear it).
pub fn take_trace() -> Vec<(u64, u8)> {
    std::mem::take(&mut *TRACE.lock().unwrap_or_else(|e| e.into_inner()))
}
