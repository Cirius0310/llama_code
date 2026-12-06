//! How the window is drawn, and pacing GTK 3's painting to the display.
//!
//! On a Wayland desktop the app draws natively on Wayland, with WebKit rendering
//! on the GPU and handing GTK finished frames as GPU buffers (`choose_backend`).
//! Dioxus's default instead runs it through XWayland with WebKit's GPU buffers
//! off, which paints every 4K frame on the CPU (about 30 fps while scrolling).
//!
//! With GPU buffers, GTK 3 paints the window with EGL, and on Wayland that path
//! has no pacing of its own: it never asks the compositor for frame callbacks,
//! so the frame clock falls back to its built-in 60 Hz grid. Two fixes:
//!
//! - After each paint the frame's `refresh_interval` (which GTK only fills in
//!   from frame callbacks) is set to 1 ms, so the clock adds no grid of its own.
//!   GTK has no setter for it, so the field is located once, checked against
//!   GTK's public getters, and left alone if the layout isn't what we expect.
//! - `Pacer` does what GTK does for windows it draws in shared memory: each
//!   commit carries a `wl_surface.frame` callback, and window updates are held
//!   until the compositor answers (once per refresh). That caps painting at the
//!   display's rate, which matters because WebKit renders CSS animations as fast
//!   as GTK takes its frames (400+ fps of 4K frames once nothing held it back).
//!
//! While a model on this computer answers a request, the window paints at most
//! `BUSY_FPS` times a second unless the user is using it (input in the last
//! second): the model shares the GPU, and each frame of a 4K window costs it
//! time, because WebKit marks the whole view as changed on every frame and GTK
//! and KWin then recomposite all of it. A reply streaming at 25 updates a second
//! with the spinners at 120 fps took Qwen4 from 33.7 to 29.6 tokens/s (measured
//! 2026-12-06 on a 4K desktop). `LLAMA_CODE_BUSY_FPS` sets the rate (0: no cap).
//!
//! WebKit's own frame timing (requestAnimationFrame) comes from `vblank.rs`,
//! which ticks just after each vblank. (Not after frame callbacks: KWin often
//! composites right after a commit, so a callback marks our own commit, not
//! the display's timing, and following it stretches the frame period.)

use std::ffi::{c_int, c_void};
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, Ordering};

use glib::translate::ToGlibPtr;
use gtk::prelude::*;

/// The shortest time GTK's frame clock leaves between paints. Paints are paced
/// by the compositor's frame callbacks (`Pacer`): when one arrives, the waiting
/// frame should be painted at once, not held for a grid of the clock's own.
const PAINT_INTERVAL_US: i64 = 1000;

/// Index of `refresh_interval` in `GdkFrameTimings` viewed as `i64`s (GTK 3.24.49:
/// ref_count, frame_counter, cookie, frame_time, smoothed_frame_time, drawn_time,
/// presentation_time, refresh_interval, …).
const REFRESH_INTERVAL_SLOT: usize = 7;

static NATIVE_WAYLAND: AtomicBool = AtomicBool::new(false);

/// Frames a second while a local model is busy and the user isn't using the
/// window (see the module docs).
const BUSY_FPS: u64 = 6;

/// The cap stays off this long after the user's last input.
const INPUT_GRACE_NS: u64 = 1_000_000_000;

/// When the user last used the window (`vblank::monotonic_ns`), 0 for never.
static LAST_INPUT_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// The shortest time between frames while a local model is busy, in ns (0: no cap).
fn busy_frame_ns() -> u64 {
    static NS: OnceLock<u64> = OnceLock::new();
    *NS.get_or_init(|| {
        let fps = std::env::var("LLAMA_CODE_BUSY_FPS")
            .ok()
            .and_then(|v| v.parse::<u64>().ok())
            .unwrap_or(BUSY_FPS);
        1_000_000_000u64.checked_div(fps).unwrap_or(0)
    })
}

/// How long to wait before the next paint, if painting is capped now: `last` is
/// when the window last committed a frame, `input` when the user last used it.
fn cap_wait_ns(now: u64, last: u64, input: u64, frame_ns: u64, busy: bool) -> Option<u64> {
    if frame_ns == 0 || !busy || (input != 0 && now.saturating_sub(input) < INPUT_GRACE_NS) {
        return None;
    }
    let next = last.saturating_add(frame_ns);
    // Not for the last couple of milliseconds: a timer that short isn't worth it.
    (next > now + 2_000_000).then(|| next - now)
}

/// Decide how the window is drawn and set up WebKit for it. Call before the
/// webview starts, while the program has a single thread (it sets environment
/// variables). Returns true for native Wayland with GPU buffers; false means the
/// old path (XWayland or X11, WebKit's GPU buffers off on Wayland desktops).
///
/// `compatible` (Settings → General → Compatible drawing, `--compatible-display`)
/// or `LLAMA_CODE_LEGACY_DISPLAY=1` forces the old path.
pub fn choose_backend(compatible: bool) -> bool {
    let env = |k: &str| std::env::var(k).ok().filter(|v| !v.is_empty());
    let native = wants_native_wayland(
        env("WAYLAND_DISPLAY").as_deref(),
        env("GDK_BACKEND").as_deref(),
        compatible || env("LLAMA_CODE_LEGACY_DISPLAY").is_some(),
    );
    if old_path_on_wayland(
        env("WAYLAND_DISPLAY").as_deref(),
        env("DISPLAY").as_deref(),
        env("GDK_BACKEND").as_deref(),
        native,
    ) {
        // Dioxus asks for XWayland too (`with_disable_dma_buf_on_wayland`), but only
        // after its event loop has started GTK, which has picked Wayland by then.
        // SAFETY: called before any other thread exists (see above).
        unsafe {
            std::env::set_var("GDK_BACKEND", "x11");
            std::env::set_var("WEBKIT_DISABLE_DMABUF_RENDERER", "1");
        }
    }
    if native && std::env::var_os("WEBKIT_FORCE_DMABUF_RENDERER").is_none() {
        // Debian's WebKitGTK turns GPU buffers off on NVIDIA's driver
        // (disable-nvidia-dmabuf.patch), leaving shared-memory frames that GTK
        // copies on the CPU (20 fps at 4K). They work with current drivers;
        // this is the patch's own switch to keep them on. Other drivers ignore it.
        // SAFETY: called before any other thread exists (see above).
        unsafe { std::env::set_var("WEBKIT_FORCE_DMABUF_RENDERER", "1") };
    }
    NATIVE_WAYLAND.store(native, Ordering::Relaxed);
    native
}

/// The old path asked for on a Wayland desktop: GTK must be sent to XWayland (when
/// there is one and GTK wasn't told otherwise) before it starts.
fn old_path_on_wayland(wayland_display: Option<&str>, display: Option<&str>, gdk_backend: Option<&str>, native: bool) -> bool {
    !native && wayland_display.is_some() && display.is_some() && gdk_backend.is_none()
}

/// Native Wayland when there is a Wayland display, GTK isn't told to use another
/// backend (as the X11 GUI tests do), and the old path wasn't asked for.
fn wants_native_wayland(wayland_display: Option<&str>, gdk_backend: Option<&str>, legacy: bool) -> bool {
    wayland_display.is_some() && gdk_backend.is_none_or(|b| b.starts_with("wayland")) && !legacy
}

/// Pace GTK's painting of `window` to the compositor (see the module docs). Only
/// on the native Wayland path; elsewhere GTK paces itself.
pub fn install(window: &gtk::ApplicationWindow) {
    if !NATIVE_WAYLAND.load(Ordering::Relaxed) || std::env::var_os("LLAMA_CODE_GTK_60HZ").is_some() {
        return;
    }
    let interval = std::env::var("LLAMA_CODE_GTK_PAINT_US")
        .ok()
        .and_then(|v| v.parse::<i64>().ok())
        .filter(|v| *v > 0)
        .unwrap_or(PAINT_INTERVAL_US);
    let hook = move |w: &gtk::ApplicationWindow| {
        let Some(gdk_window) = w.window() else {
            return;
        };
        let Some(clock) = gdk_window.frame_clock() else {
            return;
        };
        let pacer = Pacer::new(&gdk_window);
        if pacer.is_none() {
            eprintln!("frame clock: Wayland frame callbacks unavailable; painting unpaced");
        }
        PACER.with(|p| *p.borrow_mut() = pacer);
        watch_input();
        // The toplevel draws whenever the window paints (and, with GL, commits).
        w.connect_draw(|_, _| {
            PACER.with(|p| {
                if let Some(p) = p.borrow_mut().as_mut() {
                    p.painted = true;
                }
            });
            glib::Propagation::Proceed
        });
        clock.connect_before_paint(|_| {
            PACER.with(|p| {
                if let Some(p) = p.borrow_mut().as_mut() {
                    p.request_frame();
                }
            });
        });
        clock.connect_after_paint(move |clock| {
            if let Some(t) = clock.current_timings() {
                set_refresh_interval(&t, interval);
            }
            let hold = PACER.with(|p| p.borrow_mut().as_mut().and_then(Pacer::after_paint));
            if let Some(generation) = hold {
                // If the compositor never answers (e.g. the window is hidden), paint anyway.
                let wait = std::time::Duration::from_millis(250).max(std::time::Duration::from_nanos(busy_frame_ns() + 50_000_000));
                glib::timeout_add_local_once(wait, move || {
                    PACER.with(|p| {
                        if let Some(p) = p.borrow_mut().as_mut() {
                            p.release(Some(generation));
                        }
                    });
                });
            }
        });
    };
    if window.is_realized() {
        hook(window);
    } else {
        window.connect_realize(hook);
    }
}

thread_local! {
    static PACER: std::cell::RefCell<Option<Pacer>> = const { std::cell::RefCell::new(None) };
}

type MarshalFn = unsafe extern "C" fn(*mut c_void, u32, *const c_void, u32, u32, ...) -> *mut c_void;
type VersionFn = unsafe extern "C" fn(*mut c_void) -> u32;
type AddListenerFn = unsafe extern "C" fn(*mut c_void, *const c_void, *mut c_void) -> c_int;
type DestroyFn = unsafe extern "C" fn(*mut c_void);
type SurfaceFn = unsafe extern "C" fn(*mut gdk::ffi::GdkWindow) -> *mut c_void;

/// libwayland-client's functions (loaded by GTK; looked up at run time).
pub(super) struct Wl {
    pub marshal_flags: MarshalFn,
    pub get_version: VersionFn,
    pub add_listener: AddListenerFn,
    pub destroy: DestroyFn,
    callback_interface: usize,
}

impl Wl {
    pub fn load() -> Option<&'static Wl> {
        static WL: OnceLock<Option<Wl>> = OnceLock::new();
        WL.get_or_init(|| {
            let sym = |name: &std::ffi::CStr| Wl::lookup(name);
            // SAFETY: each symbol is libwayland-client's, with the type named here.
            unsafe {
                Some(Wl {
                    marshal_flags: std::mem::transmute::<*mut c_void, MarshalFn>(sym(c"wl_proxy_marshal_flags")?),
                    get_version: std::mem::transmute::<*mut c_void, VersionFn>(sym(c"wl_proxy_get_version")?),
                    add_listener: std::mem::transmute::<*mut c_void, AddListenerFn>(sym(c"wl_proxy_add_listener")?),
                    destroy: std::mem::transmute::<*mut c_void, DestroyFn>(sym(c"wl_proxy_destroy")?),
                    callback_interface: sym(c"wl_callback_interface")? as usize,
                })
            }
        })
        .as_ref()
    }

    fn lookup(name: &std::ffi::CStr) -> Option<*mut c_void> {
        // SAFETY: plain symbol lookup in the loaded libraries.
        let p = unsafe { libc::dlsym(libc::RTLD_DEFAULT, name.as_ptr()) };
        (!p.is_null()).then_some(p)
    }

    /// Any other symbol of the loaded libraries (GDK's or libwayland's).
    pub fn sym(&self, name: &std::ffi::CStr) -> Option<*mut c_void> {
        Wl::lookup(name)
    }
}

/// `wl_surface.frame`'s opcode.
const WL_SURFACE_FRAME: u32 = 3;

/// `struct wl_callback_listener`.
#[repr(C)]
struct CallbackListener {
    done: unsafe extern "C" fn(*mut c_void, *mut c_void, u32),
}

static LISTENER: CallbackListener = CallbackListener { done: frame_done };

unsafe extern "C" fn frame_done(_data: *mut c_void, callback: *mut c_void, _time: u32) {
    PACER.with(|p| {
        if let Some(p) = p.borrow_mut().as_mut()
            && p.pending == Some(callback)
        {
            p.pending = None;
            super::presentation::trace(b'D', super::vblank::monotonic_ns());
            // SAFETY: our callback, done firing; nothing else refers to it.
            unsafe { (p.wl.destroy)(callback) };
            p.frame_done();
        }
    });
}

/// Paces GTK's painting to the compositor, as GTK does itself for windows it
/// draws in shared memory: each commit carries a frame callback, and the window
/// doesn't paint again until the compositor answers it (once per refresh).
///
/// GTK commits GL frames from `eglSwapBuffers` at the end of a paint, so the
/// callback is requested before painting (`request_frame`), and window updates
/// are held after a paint (`after_paint`) until it fires (`release`).
struct Pacer {
    wl: &'static Wl,
    window: gdk::Window,
    surface: *mut c_void,
    /// The frame callback the next (or last) commit carries.
    pending: Option<*mut c_void>,
    /// The window painted since the last `after_paint`.
    painted: bool,
    /// Updates are held; the number tells holds apart (for the timeout).
    held: Option<u64>,
    generation: u64,
    /// When the window last committed a frame (`vblank::monotonic_ns`).
    last_commit: u64,
    /// The hold continues past its frame callback for the busy-model cap.
    capped: bool,
}

impl Pacer {
    fn new(window: &gdk::Window) -> Option<Pacer> {
        let wl = Wl::load()?;
        let get_surface = wl.sym(c"gdk_wayland_window_get_wl_surface")?;
        // SAFETY: as above; `window` is a realized Wayland toplevel.
        let surface = unsafe {
            let f = std::mem::transmute::<*mut c_void, SurfaceFn>(get_surface);
            f(window.to_glib_none().0)
        };
        if surface.is_null() {
            return None;
        }
        super::presentation::bind(wl, &window.display());
        Some(Pacer {
            wl,
            window: window.clone(),
            surface,
            pending: None,
            painted: false,
            held: None,
            generation: 0,
            last_commit: 0,
            capped: false,
        })
    }

    /// Ask for a frame callback with the next commit, if none is on its way.
    fn request_frame(&mut self) {
        if self.pending.is_some() {
            return;
        }
        // SAFETY: wl_surface.frame on GDK's live surface (what libwayland's
        // inline `wl_surface_frame` does); the new callback gets our listener.
        unsafe {
            let version = (self.wl.get_version)(self.surface);
            let cb = (self.wl.marshal_flags)(
                self.surface,
                WL_SURFACE_FRAME,
                self.wl.callback_interface as *const c_void,
                version,
                0,
                std::ptr::null_mut::<c_void>(),
            );
            if cb.is_null() {
                return;
            }
            (self.wl.add_listener)(cb, (&raw const LISTENER).cast(), std::ptr::null_mut());
            self.pending = Some(cb);
            super::presentation::trace(b'R', super::vblank::monotonic_ns());
        }
        // Report when the same commit reaches the screen.
        super::presentation::request(self.wl, self.surface);
    }

    /// After a frame-clock cycle: if the window painted (committed), hold further
    /// painting until its frame callback fires. Returns the hold's number.
    fn after_paint(&mut self) -> Option<u64> {
        if !std::mem::take(&mut self.painted) {
            return None;
        }
        let now = super::vblank::monotonic_ns();
        self.last_commit = now;
        super::presentation::note_commit(now);
        super::presentation::trace(b'C', now);
        if self.pending.is_none() || self.held.is_some() {
            return None;
        }
        self.generation += 1;
        self.held = Some(self.generation);
        self.window.freeze_updates();
        Some(self.generation)
    }

    /// The compositor answered the last commit: paint again, now or, while a
    /// local model is busy, once the frame interval since that commit is over.
    fn frame_done(&mut self) {
        let wait = cap_wait_ns(
            super::vblank::monotonic_ns(),
            self.last_commit,
            LAST_INPUT_NS.load(Ordering::Relaxed),
            busy_frame_ns(),
            crate::llama::client::local_model_busy(),
        );
        match (wait, self.held) {
            (Some(ns), Some(generation)) => {
                self.capped = true;
                glib::timeout_add_local_once(std::time::Duration::from_nanos(ns), move || {
                    PACER.with(|p| {
                        if let Some(p) = p.borrow_mut().as_mut()
                            && p.held == Some(generation)
                        {
                            p.release(None);
                        }
                    });
                });
            }
            _ => self.release(None),
        }
    }

    /// Let the window paint again (`only`: just if that hold is still on).
    fn release(&mut self, only: Option<u64>) {
        if only.is_some() && self.held != only {
            return;
        }
        self.capped = false;
        if self.held.take().is_some() {
            if only.is_some() {
                super::presentation::trace(b'T', super::vblank::monotonic_ns());
            }
            if only.is_some()
                && let Some(cb) = self.pending.take()
            {
                // Timed out: drop the callback (a late answer is discarded by
                // libwayland); the next paint asks anew.
                // SAFETY: our callback proxy; nothing else refers to it.
                unsafe { (self.wl.destroy)(cb) };
            }
            self.window.thaw_updates();
        }
    }
}

/// Note the user's input (pointer, keys, scrolling, touch) before GTK handles
/// it: the busy-model cap is off for a second after it, and a capped hold ends
/// at once so the window answers without delay.
fn watch_input() {
    unsafe extern "C" fn on_event(ev: *mut gdk::ffi::GdkEvent, _data: glib::ffi::gpointer) {
        use gdk::ffi::*;
        // SAFETY: GDK passes a valid event; `type_` is the union's common field.
        let kind = unsafe { (*ev).type_ };
        if matches!(
            kind,
            GDK_MOTION_NOTIFY
                | GDK_BUTTON_PRESS
                | GDK_BUTTON_RELEASE
                | GDK_SCROLL
                | GDK_KEY_PRESS
                | GDK_KEY_RELEASE
                | GDK_TOUCH_BEGIN
                | GDK_TOUCH_UPDATE
                | GDK_TOUCHPAD_SWIPE
                | GDK_TOUCHPAD_PINCH
        ) {
            LAST_INPUT_NS.store(super::vblank::monotonic_ns(), Ordering::Relaxed);
            PACER.with(|p| {
                if let Ok(mut p) = p.try_borrow_mut()
                    && let Some(p) = p.as_mut()
                    && p.capped
                {
                    p.release(None);
                }
            });
        }
        // SAFETY: what GTK's own handler does with every event.
        unsafe { gtk::ffi::gtk_main_do_event(ev) };
    }
    static ONCE: std::sync::Once = std::sync::Once::new();
    // SAFETY: replaces GTK's handler (gtk_main_do_event), which ours calls.
    ONCE.call_once(|| unsafe { gdk::ffi::gdk_event_handler_set(Some(on_event), std::ptr::null_mut(), None) });
}

/// Write `refresh_interval` into `timings`, if the field is where we expect it.
fn set_refresh_interval(timings: &gdk::FrameTimings, interval: i64) {
    static LAYOUT_OK: OnceLock<bool> = OnceLock::new();
    let ptr: *mut gdk::ffi::GdkFrameTimings = timings.to_glib_none().0;
    let fields = ptr.cast::<i64>();
    let ok = *LAYOUT_OK.get_or_init(|| {
        use gdk::ffi::*;
        // SAFETY: reads within the struct (it has more than nine 8-byte fields);
        // the write is undone unless GTK's own getter then reports the value.
        unsafe {
            let matches = *fields.add(1) == gdk_frame_timings_get_frame_counter(ptr)
                && *fields.add(3) == gdk_frame_timings_get_frame_time(ptr)
                && *fields.add(6) == gdk_frame_timings_get_presentation_time(ptr)
                && *fields.add(REFRESH_INTERVAL_SLOT) == gdk_frame_timings_get_refresh_interval(ptr)
                && *fields.add(8) == gdk_frame_timings_get_predicted_presentation_time(ptr);
            if !matches {
                eprintln!("frame clock: unexpected GdkFrameTimings layout; leaving GTK at 60 Hz");
                return false;
            }
            let old = *fields.add(REFRESH_INTERVAL_SLOT);
            *fields.add(REFRESH_INTERVAL_SLOT) = 4242;
            let seen = gdk_frame_timings_get_refresh_interval(ptr);
            *fields.add(REFRESH_INTERVAL_SLOT) = old;
            if seen != 4242 {
                eprintln!("frame clock: GdkFrameTimings check failed; leaving GTK at 60 Hz");
                return false;
            }
            true
        }
    });
    if ok {
        // SAFETY: the slot was verified above to be `refresh_interval`.
        unsafe { *fields.add(REFRESH_INTERVAL_SLOT) = interval };
    }
}

#[cfg(test)]
mod tests {
    use super::wants_native_wayland as native;

    #[test]
    fn backend_choice() {
        assert!(native(Some("wayland-0"), None, false));
        assert!(native(Some("wayland-0"), Some("wayland"), false));
        assert!(native(Some("wayland-0"), Some("wayland,x11"), false));
        // X11 sessions, the X11 GUI tests, and the opt-out keep the old path.
        assert!(!native(None, None, false));
        assert!(!native(Some("wayland-0"), Some("x11"), false));
        assert!(!native(Some("wayland-0"), None, true));
    }

    #[test]
    fn busy_model_caps_painting_unless_the_user_is_active() {
        use super::cap_wait_ns as wait;
        const MS: u64 = 1_000_000;
        let frame = 125 * MS;
        let now = 10_000 * MS;
        // Idle model, or no cap: paint at once.
        assert_eq!(wait(now, now - 10 * MS, 0, frame, false), None);
        assert_eq!(wait(now, now - 10 * MS, 0, 0, true), None);
        // Busy: wait out the frame interval since the last commit.
        assert_eq!(wait(now, now - 10 * MS, 0, frame, true), Some(115 * MS));
        // Interval over (or nearly): paint now.
        assert_eq!(wait(now, now - 124 * MS, 0, frame, true), None);
        assert_eq!(wait(now, now - 300 * MS, 0, frame, true), None);
        // Input in the last second lifts the cap; older input doesn't.
        assert_eq!(wait(now, now - 10 * MS, now - 500 * MS, frame, true), None);
        assert_eq!(wait(now, now - 10 * MS, now - 1500 * MS, frame, true), Some(115 * MS));
    }

    #[test]
    fn the_old_path_on_wayland_goes_to_xwayland() {
        use super::old_path_on_wayland as xwayland;
        // Compatible drawing on a Wayland desktop with XWayland.
        assert!(xwayland(Some("wayland-0"), Some(":1"), None, false));
        // Native drawing, no XWayland, an X11 session, or GTK told already: as is.
        assert!(!xwayland(Some("wayland-0"), Some(":1"), None, true));
        assert!(!xwayland(Some("wayland-0"), None, None, false));
        assert!(!xwayland(None, Some(":0"), None, false));
        assert!(!xwayland(Some("wayland-0"), Some(":1"), Some("x11"), false));
    }
}
