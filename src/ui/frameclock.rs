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
                glib::timeout_add_local_once(std::time::Duration::from_millis(250), move || {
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
            p.release(None);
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

    /// Let the window paint again (`only`: just if that hold is still on).
    fn release(&mut self, only: Option<u64>) {
        if only.is_some() && self.held != only {
            return;
        }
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
