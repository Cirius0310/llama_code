# Install

Linux only for now (x86-64). It is developed on Debian 13 with KDE Plasma 6 (Wayland) and an
NVIDIA GPU, and also runs on X11. The release packages are built on Ubuntu 22.04, so they
need glibc 2.35 or newer, and each release is checked on Ubuntu 22.04 and 24.04, Debian 12
and 13, Fedora, openSUSE Tumbleweed and Arch (the window opens and draws).

## From a package

Each release has a `.deb`, an `.rpm` and a tarball:

```bash
sudo apt install ./llama-code_0.1.0-1_amd64.deb      # Debian, Ubuntu, Mint, Pop!_OS
sudo dnf install ./llama-code-0.1.0-1.x86_64.rpm     # Fedora
sudo zypper install ./llama-code-0.1.0-1.x86_64.rpm  # openSUSE
```

The package installs `llama-code` in `/usr/bin` with its launcher (Development → Llama
Code) and pulls in the webview libraries.

On Arch, from the AUR: `llama-code-bin` (the release build) or `llama-code-git` (built from
the latest commit), e.g. `yay -S llama-code-bin`.

On other distributions, take the tarball: install WebKitGTK 4.1 and OpenSSL 3, then run
`./llama-code install` from the unpacked folder, which puts the binary in `~/.local/bin` and
adds the launcher.

## Check the system

```bash
llama-code doctor
```

lists what the app needs and what it found (graphics card, llama.cpp, Git, the tools for
building llama.cpp, Chrome, `pdftotext`, Python), and prints the command that installs what
is missing for your distribution. Settings → **System** shows the same.

## First launch

1. A banner offers llama.cpp. By default the app downloads llama.cpp's official build for
   your graphics card: CUDA for NVIDIA (the newest CUDA version the driver supports, with
   the CUDA runtime, about 700 MB), ROCm for AMD when ROCm 7 is installed, else Vulkan for
   AMD and Intel, or the CPU build. No compiler or CUDA toolkit is needed. Settings → llama.cpp → **Get llama.cpp** switches to building
   from source (see below).
2. Open **Models** (sidebar) and download a GGUF from Hugging Face, or pick one already in
   the Hugging Face or llama.cpp caches. See [Models](models.md).
3. Pick a folder under the message box and describe a task.

Later launches look for a newer llama.cpp (a new release, or a new commit on `master` when
building from source) and show a banner when there is one (Settings → General turns the
check off). The previous build is kept as a fallback.

## Optional extras

- Google Chrome or Chromium, for pages that need a browser and for WebSearch (see
  [Web access](web.md))
- `poppler-utils`, so WebFetch can read PDFs
- `python3` or `uv`, for [image generation](images.md)

## Building llama.cpp from source

Settings → llama.cpp → **Build from source** clones llama.cpp's `master` and builds it for
the GPU it finds (CUDA architecture from `nvidia-smi`; ROCm for the AMD card's gfx target
when ROCm's `hipconfig` is there; else Vulkan, else CPU). It needs Git, CMake and a C/C++
compiler (`ninja` is used when found), and for the GPU the CUDA toolkit (`nvcc` on the PATH
or in `/usr/local/cuda/bin`), ROCm's HIP SDK (AMD's instructions), or the Vulkan headers
and `glslc`:

| Distribution | Command |
|---|---|
| Debian, Ubuntu | `sudo apt install git cmake build-essential ninja-build` (+ `nvidia-cuda-toolkit`, or `libvulkan-dev glslc`) |
| Fedora | `sudo dnf install git cmake gcc gcc-c++ make ninja-build` (+ CUDA from NVIDIA's repository, or `vulkan-headers vulkan-loader-devel glslc`) |
| Arch | `sudo pacman -S --needed git cmake base-devel ninja` (+ `cuda`, or `vulkan-headers vulkan-icd-loader shaderc`) |
| openSUSE | `sudo zypper install git cmake gcc gcc-c++ make ninja` (+ CUDA from NVIDIA's repository, or `vulkan-devel shaderc`) |

The official build and one built here run at the same speed (Qwen3.8 27B with multi-token
prediction on an RTX 4080 SUPER: about 115 tokens/s either way); building takes a few
minutes and follows `master` within the hour.

## Building the app from source

You need Rust (stable), `git`, `cmake`, a C/C++ compiler, libclang (for BoringSSL's
bindings), OpenSSL's headers and the webview's development packages:

| Distribution | Command |
|---|---|
| Debian, Ubuntu | `sudo apt install git cmake ninja-build build-essential pkg-config libclang-dev libssl-dev libwebkit2gtk-4.1-dev libgtk-3-dev libayatana-appindicator3-dev librsvg2-dev` |
| Fedora | `sudo dnf install git cmake ninja-build gcc gcc-c++ clang-devel openssl-devel webkit2gtk4.1-devel gtk3-devel librsvg2-devel` |
| Arch | `sudo pacman -S --needed git cmake ninja base-devel clang openssl webkit2gtk-4.1 gtk3 librsvg` |
| openSUSE | `sudo zypper install git cmake ninja gcc gcc-c++ clang-devel libopenssl-devel 'pkgconfig(webkit2gtk-4.1)' gtk3-devel librsvg-devel` |

The release packages are built with the Debian/Ubuntu line (on Ubuntu 22.04); the others
are what those distributions call the same packages. Then:

```bash
cargo build --release
./target/release/llama_code install
```

`install` puts the binary in `~/.local/bin/llama-code`, adds the icon and a launcher under
Development in the application menu, and sets up the Chrome extension's files. Run both
commands again after pulling to update. (With the app installed from a package, `install`
does nothing: the package has the launcher.)

`llama-code uninstall` removes the binary, icon and launcher. Settings, sessions and models
stay. To make the packages yourself, see [packaging/README.md](../packaging/README.md).

## Where files go

| What | Where | Moved by |
|---|---|---|
| Settings | `~/.config/llama_code/config.toml` | `LLAMA_CODE_CONFIG_DIR` |
| OpenRouter key | `~/.config/llama_code/openrouter-key` (or `OPENROUTER_API_KEY`) | `LLAMA_CODE_CONFIG_DIR` |
| llama.cpp builds (official or built here) | `~/.local/share/llama_code/builds/<commit>/` | `LLAMA_CODE_DATA_DIR` |
| llama.cpp checkout (builds from source) | `~/.local/share/llama_code/llama.cpp`, `build/` | `LLAMA_CODE_DATA_DIR` |
| GGUF models | `~/.local/share/llama_code/models/` | `LLAMA_CODE_DATA_DIR` |
| Sessions, scratchpads, file history | `~/.local/share/llama_code/sessions/` | `LLAMA_CODE_SESSIONS_DIR` |
| Chrome extension and the separate Chrome | `~/.local/share/llama_code/browser/` | `LLAMA_CODE_BROWSER_DIR` |
| ComfyUI and MOSS-Image | `~/.local/share/llama_code/comfyui/` | `LLAMA_CODE_COMFY_DIR` |
| Strata's programs | `~/.local/share/llama_code/strata/` | `LLAMA_CODE_STRATA_DIR` |
| Strata models | Settings → Strata → Model folder (else `strata/data/`) | |

A `config.toml` that fails to parse is moved to `config.toml.bad` and reported, never
written over.
