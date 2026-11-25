fn main() {
    // Export `drmWaitVBlank` (src/ui/vblank.rs) from the executable so WebKitGTK's
    // calls to libdrm's function resolve to ours first.
    println!("cargo:rustc-link-arg-bins=-Wl,--export-dynamic-symbol=drmWaitVBlank");
    println!("cargo:rerun-if-changed=build.rs");
}
