# Packaging

The Linux packages come from `.github/workflows/release.yml`:

1. **build** (in an `ubuntu:22.04` container, so the binary needs glibc 2.35 or newer):
   `cargo build --release`, then `cargo deb` and `cargo generate-rpm` with the metadata in
   `Cargo.toml` (`[package.metadata.deb]`, `[package.metadata.generate-rpm]`), and a tarball
   with the binary. The `.deb`'s dependencies come from `dpkg-shlibdeps`, the `.rpm`'s from
   `rpm-requires.sh`: the binary's own libraries (`libwebkit2gtk-4.1.so.0()(64bit)` and so
   on) and its newest glibc symbol version. (cargo-generate-rpm's built-in way follows the
   whole library tree and named Ubuntu's ICU 70, which Fedora and openSUSE don't have.)
2. **smoke**: installs each package on Ubuntu 22.04 and 24.04, Debian 12 and 13, Fedora,
   openSUSE Tumbleweed and Arch (the tarball there) and runs `smoke.sh`: `llama-code
   --version`, `llama-code doctor`, and the app on Xvfb, checked through its automation
   bridge (the page offers llama.cpp) and on screen (the window gets painted). The
   screenshots are the run's artifacts.
3. **release**, for a `v*` tag only: a GitHub release with the packages.

A manual run (Actions → Linux packages → Run workflow) does the first two and keeps the
packages as the run's artifacts.

## Making a release

Set `version` in `Cargo.toml`, commit, then tag and push the tag:

```bash
git tag v0.2.0
git push origin v0.2.0
```

## Building the packages here

```bash
cargo install cargo-deb cargo-generate-rpm
cargo build --release
cargo deb --no-build --output dist/
cargo generate-rpm --auto-req packaging/rpm-requires.sh --output dist/
packaging/smoke.sh target/release/llama_code shot.png
```

A `.deb` built on a newer system needs that system's glibc (Debian 13: 2.39); the CI's is
the one to hand out.

## Files

- `llama-code.desktop`: the launcher the packages install (`Exec=llama-code`); a unit test
  keeps it equal to the one `llama-code install` writes.
- `smoke.sh`: the smoke test; everything it writes goes to a temporary folder.
- `rpm-requires.sh`: the `.rpm`'s requirements (see above).

The binary doesn't link libxdo (Arch and Fedora have moved past `libxdo.so.3`): the
webview's menu library would use it only for menu items the app never creates, so
`.cargo/config.toml` replaces libxdo-sys's link step and `src/xdo_stub.rs` stands in for
the three functions it names. It does link OpenSSL 3 (`libssl.so.3`): the webview
library's websocket crate (tungstenite, for Dioxus's dev tools) turns on its native TLS, and
an app can't turn that off. Arch has moved to OpenSSL 4 and keeps 3 as `openssl-3`.
