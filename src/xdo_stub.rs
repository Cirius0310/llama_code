//! Stand-ins for the three libxdo functions muda (the webview's menu library)
//! refers to: it sends a key sequence with libxdo when a predefined menu item
//! (Copy, Paste, ...) is chosen, and this app's window has no menu. Linking
//! these instead of libxdo (`.cargo/config.toml` replaces libxdo-sys's link
//! step) keeps the binary off `libxdo.so.3`, which newer distributions don't
//! have. `xdo_new` fails, so muda never sends anything.

use std::ffi::{c_char, c_int, c_uint, c_ulong, c_void};

#[unsafe(no_mangle)]
pub extern "C" fn xdo_new(_display: *const c_char) -> *mut c_void {
    std::ptr::null_mut()
}

#[unsafe(no_mangle)]
pub extern "C" fn xdo_free(_xdo: *mut c_void) {}

#[unsafe(no_mangle)]
pub extern "C" fn xdo_send_keysequence_window(_xdo: *const c_void, _window: c_ulong, _keys: *const c_char, _delay: c_uint) -> c_int {
    1
}

#[cfg(test)]
mod tests {
    #[test]
    fn muda_gets_no_xdo() {
        assert!(super::xdo_new(std::ptr::null()).is_null());
    }
}
