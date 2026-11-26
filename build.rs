fn main() {
    // Export `drmWaitVBlank` (src/ui/vblank.rs) from the executable so WebKitGTK's
    // calls to libdrm's function resolve to ours first.
    println!("cargo:rustc-link-arg-bins=-Wl,--export-dynamic-symbol=drmWaitVBlank");
    // WebFetch links BoringSSL statically (wreq, symbols prefixed), and its build
    // folders hold a libssl.a and libcrypto.a that come first in the link search
    // path. Dioxus also links the system OpenSSL (`-lssl -lcrypto`), which would
    // find those archives instead; name the system libraries' files explicitly.
    if std::env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("linux") {
        for lib in ["ssl", "crypto"] {
            println!("cargo:rustc-link-arg=-l:lib{lib}.so");
        }
    }
    println!("cargo:rerun-if-changed=build.rs");
}
