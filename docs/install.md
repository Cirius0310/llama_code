# Install

Linux only for now. It is developed on Debian 13 with KDE Plasma 6 (Wayland) and an
NVIDIA GPU, and also runs on X11.

## What to install first

- Rust (stable), `git`, `cmake`, a C/C++ compiler (`ninja` is used when found)
- libclang, for BoringSSL's bindings (Debian: `libclang-dev`)
- `libssl-dev` (the webview's WebSocket code links OpenSSL)
- The webview: `libwebkit2gtk-4.1-dev libgtk-3-dev libxdo-dev libayatana-appindicator3-dev
  librsvg2-dev`
- For the GPU: the CUDA toolkit (`nvcc` on the PATH or in `/usr/local/cuda/bin`), or for
  Vulkan `glslc` and the Vulkan headers. Without either, llama.cpp is built for the CPU.

Optional:

- `poppler-utils`, so WebFetch can read PDFs
- Google Chrome or Chromium, for pages that need a browser and for WebSearch (see
  [Web access](web.md))
- `python3` or `uv`, for [image generation](images.md)

On Debian or Ubuntu:

```bash
sudo apt install git cmake ninja-build build-essential libclang-dev libssl-dev poppler-utils libwebkit2gtk-4.1-dev libgtk-3-dev libxdo-dev libayatana-appindicator3-dev librsvg2-dev
```

## Build and install

```bash
cargo build --release
./target/release/llama_code install
```

`install` puts the binary in `~/.local/bin/llama-code`, adds the icon and a launcher under
Development in the application menu, and sets up the Chrome extension's files. Run both
commands again after pulling to update.

`llama-code uninstall` removes the binary, icon and launcher. Settings, sessions and models
stay.

## First launch

1. A banner offers to build llama.cpp. It clones the latest `master`, detects the GPU
   (CUDA architecture from `nvidia-smi`, else Vulkan, else CPU) and builds it. This takes a
   few minutes; the log is in Settings → llama.cpp.
2. Open **Models** (sidebar) and download a GGUF from Hugging Face, or pick one already in
   the Hugging Face or llama.cpp caches. See [Models](models.md).
3. Pick a folder under the message box and describe a task.

Later launches compare the installed llama.cpp with `master` and show a banner when there
is a newer commit (Settings → General turns the check off). The previous build is kept as a
fallback.

## Where files go

| What | Where | Moved by |
|---|---|---|
| Settings | `~/.config/llama_code/config.toml` | `LLAMA_CODE_CONFIG_DIR` |
| OpenRouter key | `~/.config/llama_code/openrouter-key` (or `OPENROUTER_API_KEY`) | `LLAMA_CODE_CONFIG_DIR` |
| llama.cpp checkout and builds | `~/.local/share/llama_code/llama.cpp`, `builds/<commit>/` | `LLAMA_CODE_DATA_DIR` |
| GGUF models | `~/.local/share/llama_code/models/` | `LLAMA_CODE_DATA_DIR` |
| Sessions, scratchpads, file history | `~/.local/share/llama_code/sessions/` | `LLAMA_CODE_SESSIONS_DIR` |
| Chrome extension and the separate Chrome | `~/.local/share/llama_code/browser/` | `LLAMA_CODE_BROWSER_DIR` |
| ComfyUI and MOSS-Image | `~/.local/share/llama_code/comfyui/` | `LLAMA_CODE_COMFY_DIR` |
| Strata's programs | `~/.local/share/llama_code/strata/` | `LLAMA_CODE_STRATA_DIR` |
| Strata models | Settings → Strata → Model folder (else `strata/data/`) | |

A `config.toml` that fails to parse is moved to `config.toml.bad` and reported, never
written over.
