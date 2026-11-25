//! Refresh-rate frame pacing for WebKit on drivers without DRM vblank waits.
//!
//! WebKitGTK paces requestAnimationFrame and compositing from a display link
//! that waits for each vblank with libdrm's `drmWaitVBlank`. NVIDIA's driver
//! answers that ioctl with EOPNOTSUPP, and WebKit then falls back to a timer
//! fixed at 60 Hz, so the app could never draw faster than 60 fps on a 120 Hz
//! screen.
//!
//! This executable exports its own `drmWaitVBlank` (see `build.rs`); the dynamic
//! linker resolves WebKit's calls to it before libdrm's. It forwards every call
//! to libdrm, and only when the driver can't wait for vblanks does it wait for
//! the next tick of a clock running at the CRTC's real refresh rate. Once the
//! compositor has reported when frames reached the screen (`presentation.rs`),
//! the clock ticks just after each vblank, as a driver's vblank wait would, so
//! WebKit starts each frame with a whole refresh ahead of it.

use std::collections::HashMap;
use std::ffi::{c_char, c_int, c_void};
use std::sync::{Mutex, OnceLock};
use std::time::Duration;

/// libdrm's `drmVBlank` union: the request and reply views share this layout.
#[repr(C)]
pub struct DrmVBlank {
    kind: u32,
    sequence: u32,
    /// `request.signal`, or `reply.tval_sec`.
    word1: i64,
    /// `reply.tval_usec`.
    word2: i64,
}

const DRM_VBLANK_RELATIVE: u32 = 0x1;
const DRM_VBLANK_EVENT: u32 = 0x400_0000;
const DRM_VBLANK_SECONDARY: u32 = 0x2000_0000;
const DRM_VBLANK_HIGH_CRTC_MASK: u32 = 0x3e;
const DRM_VBLANK_HIGH_CRTC_SHIFT: u32 = 1;

/// libdrm's `drmModeRes` (only the leading fields are read).
#[repr(C)]
struct ModeRes {
    count_fbs: c_int,
    fbs: *mut u32,
    count_crtcs: c_int,
    crtcs: *mut u32,
}

/// libdrm's `drmModeModeInfo`.
#[repr(C)]
struct ModeInfo {
    clock: u32,
    hdisplay: u16,
    hsync_start: u16,
    hsync_end: u16,
    htotal: u16,
    hskew: u16,
    vdisplay: u16,
    vsync_start: u16,
    vsync_end: u16,
    vtotal: u16,
    vscan: u16,
    vrefresh: u32,
    flags: u32,
    kind: u32,
    name: [c_char; 32],
}

/// libdrm's `drmModeCrtc` (fields up to the mode).
#[repr(C)]
struct ModeCrtc {
    crtc_id: u32,
    buffer_id: u32,
    x: u32,
    y: u32,
    width: u32,
    height: u32,
    mode_valid: c_int,
    mode: ModeInfo,
}

type WaitFn = unsafe extern "C" fn(c_int, *mut DrmVBlank) -> c_int;
type GetResFn = unsafe extern "C" fn(c_int) -> *mut ModeRes;
type FreeResFn = unsafe extern "C" fn(*mut ModeRes);
type GetCrtcFn = unsafe extern "C" fn(c_int, u32) -> *mut ModeCrtc;
type FreeCrtcFn = unsafe extern "C" fn(*mut ModeCrtc);

struct Drm {
    wait: Option<WaitFn>,
    get_res: Option<GetResFn>,
    free_res: Option<FreeResFn>,
    get_crtc: Option<GetCrtcFn>,
    free_crtc: Option<FreeCrtcFn>,
}

/// libdrm's own functions (the next definitions after this executable's).
fn drm() -> &'static Drm {
    static DRM: OnceLock<Drm> = OnceLock::new();
    DRM.get_or_init(|| {
        let mut lib: *mut c_void = std::ptr::null_mut();
        let mut sym = |name: &[u8]| -> *mut c_void {
            // SAFETY: `name` is NUL-terminated; RTLD_NEXT skips this executable.
            let p = unsafe { libc::dlsym(libc::RTLD_NEXT, name.as_ptr().cast()) };
            if !p.is_null() {
                return p;
            }
            // libdrm isn't loaded yet (only WebKit loads it): load it ourselves.
            if lib.is_null() {
                // SAFETY: plain dlopen of a system library by soname.
                lib = unsafe { libc::dlopen(c"libdrm.so.2".as_ptr(), libc::RTLD_NOW | libc::RTLD_LOCAL) };
            }
            if lib.is_null() {
                return std::ptr::null_mut();
            }
            // SAFETY: as above, on the handle we opened.
            unsafe { libc::dlsym(lib, name.as_ptr().cast()) }
        };
        // SAFETY: each symbol is libdrm's function with the signature named here.
        unsafe {
            let wait = sym(b"drmWaitVBlank\0");
            let get_res = sym(b"drmModeGetResources\0");
            let free_res = sym(b"drmModeFreeResources\0");
            let get_crtc = sym(b"drmModeGetCrtc\0");
            let free_crtc = sym(b"drmModeFreeCrtc\0");
            Drm {
                wait: (!wait.is_null()).then(|| std::mem::transmute::<*mut c_void, WaitFn>(wait)),
                get_res: (!get_res.is_null()).then(|| std::mem::transmute::<*mut c_void, GetResFn>(get_res)),
                free_res: (!free_res.is_null()).then(|| std::mem::transmute::<*mut c_void, FreeResFn>(free_res)),
                get_crtc: (!get_crtc.is_null()).then(|| std::mem::transmute::<*mut c_void, GetCrtcFn>(get_crtc)),
                free_crtc: (!free_crtc.is_null()).then(|| std::mem::transmute::<*mut c_void, FreeCrtcFn>(free_crtc)),
            }
        }
    })
}

/// Index of the CRTC a vblank request is for.
fn crtc_index(kind: u32) -> usize {
    if kind & DRM_VBLANK_SECONDARY != 0 {
        return 1;
    }
    ((kind & DRM_VBLANK_HIGH_CRTC_MASK) >> DRM_VBLANK_HIGH_CRTC_SHIFT) as usize
}

/// Refresh period of a mode, from its pixel clock (kHz) and totals.
fn mode_period(clock_khz: u32, htotal: u16, vtotal: u16, vscan: u16, flags: u32) -> Option<Duration> {
    const INTERLACE: u32 = 1 << 4;
    const DBLSCAN: u32 = 1 << 5;
    if clock_khz == 0 || htotal == 0 || vtotal == 0 {
        return None;
    }
    let mut frame_pixels = htotal as f64 * vtotal as f64;
    if flags & INTERLACE != 0 {
        frame_pixels /= 2.0;
    }
    if flags & DBLSCAN != 0 {
        frame_pixels *= 2.0;
    }
    if vscan > 1 {
        frame_pixels *= vscan as f64;
    }
    let hz = clock_khz as f64 * 1000.0 / frame_pixels;
    (20.0..=1000.0).contains(&hz).then(|| Duration::from_secs_f64(1.0 / hz))
}

/// Refresh period of the CRTC at `index` on the DRM node `fd`.
fn crtc_period(fd: c_int, index: usize) -> Option<Duration> {
    let d = drm();
    let (get_res, free_res, get_crtc, free_crtc) = (d.get_res?, d.free_res?, d.get_crtc?, d.free_crtc?);
    // SAFETY: libdrm calls on a DRM fd WebKit opened; results are freed with
    // their matching free functions and only read while alive.
    unsafe {
        let res = get_res(fd);
        if res.is_null() {
            return None;
        }
        let count = (*res).count_crtcs.max(0) as usize;
        let id = (index < count && !(*res).crtcs.is_null()).then(|| *(*res).crtcs.add(index));
        free_res(res);
        let crtc = get_crtc(fd, id?);
        if crtc.is_null() {
            return None;
        }
        let m = &(*crtc).mode;
        let period = ((*crtc).mode_valid != 0)
            .then(|| mode_period(m.clock, m.htotal, m.vtotal, m.vscan, m.flags))
            .flatten();
        free_crtc(crtc);
        period
    }
}

/// How long after a vblank a tick comes: WebKit then has nearly a whole refresh
/// to get its frame to the compositor in time for the next vblank.
const AFTER_VBLANK_NS: u64 = 500_000;

/// Presentation times of the window's recent frames (CLOCK_MONOTONIC, ns), from
/// the compositor's presentation feedback (`presentation.rs`), and the refresh
/// period it reported.
struct Vblanks {
    times: std::collections::VecDeque<u64>,
    period: u64,
    /// A presentation time on the display's vblank grid (see `vblank_anchor`).
    anchor: u64,
}

static VBLANKS: Mutex<Vblanks> = Mutex::new(Vblanks {
    times: std::collections::VecDeque::new(),
    period: 0,
    anchor: 0,
});

/// Note a presented frame (see `presentation.rs`).
pub fn note_vblank(ns: u64, refresh: u32) {
    let mut v = VBLANKS.lock().unwrap_or_else(|e| e.into_inner());
    if refresh != 0 {
        v.period = refresh as u64;
    }
    if v.times.len() >= 240 {
        v.times.pop_front();
    }
    v.times.push_back(ns);
    if v.times.len().is_multiple_of(16) || v.anchor == 0 {
        let times: Vec<u64> = v.times.iter().copied().collect();
        if let Some(a) = vblank_anchor(&times, v.period) {
            v.anchor = a;
        }
    }
}

/// A time on the display's vblank grid, from frames' presentation times: the
/// latest one at the most common phase. (Most frames are reported at their
/// vblank; some come with other times, which this ignores.)
fn vblank_anchor(times: &[u64], period: u64) -> Option<u64> {
    const BINS: usize = 32;
    if period == 0 || times.len() < 8 {
        return None;
    }
    let p = period as f64;
    let bin = |t: u64| ((t as f64 % p) / p * BINS as f64) as usize % BINS;
    let mut counts = [0usize; BINS];
    for &t in times {
        counts[bin(t)] += 1;
    }
    // The busiest bin together with its neighbours (a phase may sit on a border).
    let score = |b: usize| counts[(b + BINS - 1) % BINS] + counts[b] + counts[(b + 1) % BINS];
    let best = (0..BINS).max_by_key(|&b| score(b))?;
    if score(best) * 2 < times.len() {
        return None; // no clear phase
    }
    times.iter().rev().copied().find(|&t| {
        let d = (bin(t) + BINS - best) % BINS;
        d <= 1 || d == BINS - 1
    })
}

/// The current CLOCK_MONOTONIC time in ns.
pub fn monotonic_ns() -> u64 {
    let mut ts = libc::timespec { tv_sec: 0, tv_nsec: 0 };
    // SAFETY: writes into a local timespec.
    unsafe { libc::clock_gettime(libc::CLOCK_MONOTONIC, &mut ts) };
    ts.tv_sec as u64 * 1_000_000_000 + ts.tv_nsec as u64
}

/// A clock ticking at a display's refresh rate, in phase with the compositor's
/// frame callbacks while the window is drawing.
struct Ticker {
    period: u64,
    /// A tick time the grid runs through (ns).
    origin: u64,
    /// The last tick handed out, and its time.
    seq: u64,
    last: u64,
}

impl Ticker {
    fn new(period: Duration, now: u64) -> Self {
        Ticker { period: (period.as_nanos() as u64).max(1), origin: now, seq: 0, last: 0 }
    }

    /// The next tick after `now`, and when it is (ns). `vblank` is a time on the
    /// display's vblank grid, if known: ticks then come just after vblanks.
    fn next(&mut self, now: u64, vblank: u64) -> (u64, u64) {
        if vblank != 0 {
            self.origin = vblank + AFTER_VBLANK_NS;
        }
        let p = self.period;
        // The first grid point after `now`...
        let mut at = if now >= self.origin {
            self.origin + ((now - self.origin) / p + 1) * p
        } else {
            self.origin - ((self.origin - now) / p) * p
        };
        // ...but never two ticks within half a refresh (when the phase moves).
        if self.last != 0 && at < self.last + p / 2 {
            at += p;
        }
        self.seq += 1;
        self.last = at;
        (self.seq, at)
    }
}

/// A clock per (DRM fd, CRTC); `None` where the refresh rate is unknown.
type Tickers = HashMap<(c_int, usize), Option<Ticker>>;
static TICKERS: Mutex<Option<Tickers>> = Mutex::new(None);

/// Wait for the next refresh tick of the CRTC a request is for, filling the
/// reply like the driver would. Returns false if the rate is unknown.
fn emulate(fd: c_int, vbl: &mut DrmVBlank) -> bool {
    let index = crtc_index(vbl.kind);
    let relative = vbl.kind & DRM_VBLANK_RELATIVE != 0;
    let count = vbl.sequence;
    let (seq, when) = {
        let mut guard = TICKERS.lock().unwrap_or_else(|e| e.into_inner());
        let tickers = guard.get_or_insert_with(HashMap::new);
        let ticker = tickers.entry((fd, index)).or_insert_with(|| {
            let period = crtc_period(fd, index);
            match period {
                Some(p) => eprintln!(
                    "vblank: the driver can't wait for vblanks; pacing frames at {:.2} Hz",
                    1.0 / p.as_secs_f64()
                ),
                None => eprintln!("vblank: the driver can't wait for vblanks and the refresh rate is unknown"),
            }
            period.map(|p| Ticker::new(p, monotonic_ns()))
        });
        let Some(t) = ticker else {
            return false;
        };
        let now = monotonic_ns();
        if relative && count == 0 {
            // "Which vblank is this": answer without waiting.
            (t.seq, now)
        } else {
            let vblank = VBLANKS.lock().unwrap_or_else(|e| e.into_inner()).anchor;
            let mut next = t.next(now, vblank);
            // Waits for more than one vblank skip ahead.
            for _ in 1..count.max(1) {
                next = t.next(next.1, 0);
            }
            next
        }
    };
    let ts = libc::timespec {
        tv_sec: (when / 1_000_000_000) as libc::time_t,
        tv_nsec: (when % 1_000_000_000) as libc::c_long,
    };
    // SAFETY: sleeps until an absolute CLOCK_MONOTONIC time; retried if interrupted.
    while unsafe {
        libc::clock_nanosleep(libc::CLOCK_MONOTONIC, libc::TIMER_ABSTIME, &ts, std::ptr::null_mut())
    } == libc::EINTR
    {}
    let ts = monotonic_ns();
    super::presentation::trace(b'K', ts);
    vbl.sequence = seq as u32;
    vbl.word1 = (ts / 1_000_000_000) as i64;
    vbl.word2 = (ts % 1_000_000_000 / 1000) as i64;
    true
}

fn set_errno(e: c_int) {
    // SAFETY: errno is thread-local.
    unsafe { *libc::__errno_location() = e };
}

/// Exported in place of libdrm's `drmWaitVBlank` (see the module docs).
///
/// # Safety
/// Same contract as libdrm's: `vbl` points to a valid `drmVBlank`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn drmWaitVBlank(fd: c_int, vbl: *mut DrmVBlank) -> c_int {
    let Some(wait) = drm().wait else {
        set_errno(libc::ENOSYS);
        return -libc::ENOSYS;
    };
    if vbl.is_null() {
        // SAFETY: libdrm handles (rejects) a null request itself.
        return unsafe { wait(fd, vbl) };
    }
    // SAFETY: `vbl` is valid per the contract; the driver may rewrite it, so
    // keep the request to retry with.
    let request = unsafe { std::ptr::read(vbl) };
    let ret = unsafe { wait(fd, vbl) };
    let err = std::io::Error::last_os_error().raw_os_error().unwrap_or(0);
    // Emulate only what the driver can't do: plain (non-event) waits.
    if ret == 0 || err != libc::EOPNOTSUPP || request.kind & DRM_VBLANK_EVENT != 0 {
        return ret;
    }
    // SAFETY: as above.
    let vbl = unsafe { &mut *vbl };
    *vbl = request;
    if emulate(fd, vbl) {
        0
    } else {
        set_errno(err);
        ret
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn crtc_bits() {
        assert_eq!(crtc_index(DRM_VBLANK_RELATIVE), 0);
        assert_eq!(crtc_index(DRM_VBLANK_RELATIVE | DRM_VBLANK_SECONDARY), 1);
        // WebKit's encoding for CRTC index > 1: index << 1 in the high-CRTC bits.
        assert_eq!(crtc_index(DRM_VBLANK_RELATIVE | ((2 << 1) & DRM_VBLANK_HIGH_CRTC_MASK)), 2);
        assert_eq!(crtc_index((5 << 1) & DRM_VBLANK_HIGH_CRTC_MASK), 5);
    }

    #[test]
    fn periods_from_modes() {
        // CTA 3840x2160@120: 1188 MHz, 4400 x 2250 total.
        let p = mode_period(1_188_000, 4400, 2250, 0, 0).unwrap();
        assert!((1.0 / p.as_secs_f64() - 120.0).abs() < 0.001, "{p:?}");
        // The 1000/1001 variant runs at 119.88 Hz.
        let p = mode_period(1_186_813, 4400, 2250, 0, 0).unwrap();
        assert!((1.0 / p.as_secs_f64() - 119.88).abs() < 0.01, "{p:?}");
        // 1080p60.
        let p = mode_period(148_500, 2200, 1125, 0, 0).unwrap();
        assert!((1.0 / p.as_secs_f64() - 60.0).abs() < 0.001);
        assert!(mode_period(0, 4400, 2250, 0, 0).is_none());
        assert!(mode_period(148_500, 0, 1125, 0, 0).is_none());
    }

    #[test]
    fn ticks_advance_and_never_repeat() {
        const MS: u64 = 1_000_000;
        let mut t = Ticker::new(Duration::from_millis(8), 1000 * MS);
        assert_eq!(t.next(1001 * MS, 0), (1, 1008 * MS));
        // Asking again before that tick passed gives the following one.
        assert_eq!(t.next(1002 * MS, 0), (2, 1016 * MS));
        // After a long gap, the next tick after now (ticks in between are skipped).
        assert_eq!(t.next(1101 * MS, 0), (3, 1104 * MS));
    }

    #[test]
    fn ticks_follow_vblanks() {
        const MS: u64 = 1_000_000;
        let after = AFTER_VBLANK_NS;
        let mut t = Ticker::new(Duration::from_millis(8), 1000 * MS);
        assert_eq!(t.next(1001 * MS, 0).1, 1008 * MS);
        // Vblanks at 1011 + 8k ms: the next tick is just after the next one...
        assert_eq!(t.next(1012 * MS, 1011 * MS).1, 1019 * MS + after);
        // ...and stays on that grid, one per refresh.
        assert_eq!(t.next(1020 * MS, 1011 * MS).1, 1027 * MS + after);
        assert_eq!(t.next(1028 * MS, 1019 * MS).1, 1035 * MS + after);
        // A moved phase never yields two ticks within half a refresh.
        let last = t.last;
        let (_, at) = t.next(last + MS / 2, last - after - 3 * MS);
        assert!(at >= last + 4 * MS, "{at} vs {last}");
    }

    #[test]
    fn vblank_phase_from_presentation_times() {
        const P: u64 = 8_341_675;
        let base = 5_000_000_000_123u64;
        // Mostly on the grid, with some frames reported at other times.
        let mut times: Vec<u64> = (0..100).map(|k| base + k * P + (k % 3) * 20_000).collect();
        for k in [7u64, 21, 22, 50, 77, 78, 79] {
            times[k as usize] = base + k * P + 3_100_000;
        }
        let a = vblank_anchor(&times, P).unwrap();
        let off = (a - base) % P;
        assert!(off < 100_000, "anchor {a} is {off} ns off the grid");
        assert_eq!(a, *times.iter().rev().find(|&&t| (t - base) % P < 100_000).unwrap());
        // Too few frames, or no clear phase: no anchor.
        assert!(vblank_anchor(&times[..5], P).is_none());
        let scattered: Vec<u64> = (0..64).map(|k| base + k * P + (k * 523_456) % P).collect();
        assert!(vblank_anchor(&scattered, P).is_none());
        assert!(vblank_anchor(&times, 0).is_none());
    }

    #[test]
    fn layout_matches_libdrm() {
        assert_eq!(std::mem::size_of::<DrmVBlank>(), 24);
        assert_eq!(std::mem::size_of::<ModeInfo>(), 68);
        assert_eq!(std::mem::offset_of!(ModeCrtc, mode), 28);
    }

    /// Needs a real display; prints the rate of the active CRTCs.
    #[test]
    #[ignore = "uses the machine's display device"]
    fn paces_real_crtcs() {
        use std::time::Instant;
        use std::os::fd::AsRawFd;
        let f = std::fs::OpenOptions::new().read(true).write(true).open("/dev/dri/card0").unwrap();
        for i in 0..4 {
            let mut v = DrmVBlank { kind: DRM_VBLANK_RELATIVE | if i == 1 { DRM_VBLANK_SECONDARY } else { (i << 1) & DRM_VBLANK_HIGH_CRTC_MASK }, sequence: 1, word1: 0, word2: 0 };
            let t0 = Instant::now();
            let mut n = 0;
            while t0.elapsed() < Duration::from_millis(500) {
                // SAFETY: valid request on an open DRM node.
                if unsafe { drmWaitVBlank(f.as_raw_fd(), &mut v) } != 0 {
                    break;
                }
                v.kind = DRM_VBLANK_RELATIVE | if i == 1 { DRM_VBLANK_SECONDARY } else { (i << 1) & DRM_VBLANK_HIGH_CRTC_MASK };
                v.sequence = 1;
                n += 1;
            }
            println!("crtc {i}: {:.1} waits/s", n as f64 / t0.elapsed().as_secs_f64());
        }
    }
}
