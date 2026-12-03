# Development

[CLAUDE.md](../CLAUDE.md) at the root is the map of the code: what each module does and
why, the testing rules, and notes on Dioxus, WebKitGTK and frame pacing. This page is the
short version.

## Layout

| Folder | What is in it |
|---|---|
| `src/agent/` | The agent loop, system prompt, permissions, compaction, the History tool |
| `src/tools/` | The model's tools; web access, the Chrome extension's host, KWin |
| `src/llama/` | Getting llama.cpp (official builds or from source), the graphics card, running llama-server, the chat client |
| `src/models/` | Hugging Face search and downloads, GGUF metadata |
| `src/strata/` | The app's Strata: install, catalog, downloads, serving, tuning |
| `src/comfy/` | The app's ComfyUI and the MOSS-Image workflow |
| `src/ui/` | The Dioxus app: state, actions, transcript, composer, panes, Settings, Models |
| `src/openrouter.rs` | OpenRouter's key and model list |
| `src/pty.rs` | Pseudo-terminals for the Terminal pane and interactive commands |
| `assets/` | Stylesheet, icons, the Chrome extension |
| `packaging/` | The packages' launcher, the smoke test; how releases are made |
| `tests/gui.rs` | End-to-end tests of the real app |

## Checks

```bash
cargo build
cargo clippy --all-targets    # keep at zero warnings
cargo test                    # unit tests
cargo test --test gui -- --ignored --test-threads=4 --skip update_llama_cpp   # GUI suite, ~3 min
cargo test --test gui -- --ignored <name>                                      # one GUI test
```

Before committing: clippy is clean, both test suites pass, and `pgrep -c llama-server`
prints 0 afterwards. Don't run `cargo fmt`: the code isn't in its style, and it would
reformat about 50 files.

## GUI tests

The GUI tests run the real app on a private Xvfb display with openbox, type and click with
`xdotool`, and read the app's state through an automation bridge on localhost
(`LLAMA_CODE_AUTOMATION_PORT`). Each test gets its own config, sessions, data and project
folders, and nothing touches your desktop, Chrome or installs. They need
`xvfb openbox xdotool imagemagick`.

- Screenshots go to `target/tmp/gui-shots/`, including one for every wait that failed.
- Tests that need a model use `LLAMA_CODE_TEST_MODEL=<file.gguf>`, else the smallest Qwen3.8
  27B download, and are skipped without one. They share one llama-server and take turns on
  the GPU; its log is `target/tmp/gui-shared-server/server.log`.
- Tests without a model script the chat API with a stand-in server, so they run in parallel.
- Some tests run real heavy parts only when asked: `LLAMA_CODE_TEST_COMFY=1` (images),
  `LLAMA_CODE_TEST_STRATA=1` and `LLAMA_CODE_TEST_STRATA_DIR` (Strata). `update_llama_cpp`
  builds llama.cpp for real.
- `--nocapture` prints each test's time; `LLAMA_CODE_GUI_TRACE=1` also prints every wait.

## Switches for trying things

| Variable | Effect |
|---|---|
| `LLAMA_CODE_CONFIG_DIR`, `LLAMA_CODE_DATA_DIR`, `LLAMA_CODE_SESSIONS_DIR` | Throwaway config, data and sessions |
| `LLAMA_CODE_SERVER_URL` | Use a running llama-server instead of starting one |
| `LLAMA_CODE_SERVER_BIN` | Use this llama-server binary |
| `LLAMA_CODE_AUTOPROMPT="…"` | Send a prompt at launch |
| `LLAMA_CODE_PANE=info\|diff\|terminal\|files\|none` | Pane open at launch |
| `LLAMA_CODE_EXPAND_TOOLS=1` | Open every tool group |
| `LLAMA_CODE_COMPACT_AT=0.5` | Compact at half the window instead of 80% |
| `LLAMA_CODE_WEB_TRACE=1` | How each browser page load went |
| `LLAMA_CODE_LEGACY_DISPLAY=1` | XWayland with CPU drawing instead of native Wayland |
| `LLAMA_CODE_GPU=none\|vulkan\|amd:<gfx>[:rocm]\|nvidia:<CUDA>:<compute>` | Stand-in for the graphics detection (e.g. `nvidia:13.0:8.9`, `amd:gfx1100:rocm`); with anything but `nvidia`, graphics memory comes from llama-server's `--list-devices` |
| `LLAMA_CODE_LLAMA_RELEASES_URL` | Another list of llama.cpp releases (GitHub's JSON) |
| `LLAMA_CODE_SEARCH_ENGINES_URL` | Where WebSearch's fallback engines are asked (`<base>/yahoo`, `/bing`, `/duckduckgo`) |
| `LLAMA_CODE_WINDOW_HIDING=yes\|no` | Stand-in for whether Chrome's page windows can be hidden (no: Wayland without KWin) |
| `LLAMA_CODE_SYSTEM_ROOT` | Stand-in for `/` when looking for Flatpak and Snap browsers |

## Packages

`.github/workflows/release.yml` builds the `.deb`, `.rpm` and tarball on Ubuntu 22.04,
installs each on other distributions and runs `packaging/smoke.sh` there; a `v*` tag makes
a GitHub release of them. See [packaging/README.md](../packaging/README.md).

To update the installed app after a change:

```bash
cargo build --release && ./target/release/llama_code install
```
