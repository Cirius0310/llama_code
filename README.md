# Llama Code

A local coding agent for the desktop, written in Rust. It runs open models through
[llama.cpp](https://github.com/ggml-org/llama.cpp), keeps llama.cpp built from the
latest upstream commit, downloads GGUF models from Hugging Face, and gives the model a
set of coding tools to work on a project folder — all on your machine.

## Features (v1)

- **Desktop app** (Dioxus): sessions sidebar grouped by project, streaming transcript with
  markdown, collapsible "thinking", tool-call cards with inline diffs, permission prompts,
  a pinned task list, context-usage meter, dark/light theme.
- **llama.cpp auto-build**: on launch it compares the installed build with `master`
  (`git ls-remote`) and offers to build the update. Builds use CUDA (GPU arch detected via
  `nvidia-smi`), Vulkan or CPU, install to `builds/<commit>/`, and keep the previous build
  as a fallback. The server restarts with the new binary on the next message.
- **Model manager**: Hugging Face GGUF search, quantization list with sizes and a VRAM-fit
  hint, resumable downloads (split GGUFs supported), and discovery of GGUFs already in the
  Hugging Face / llama.cpp caches.
- **Agent harness**: OpenAI-style tool calling via `llama-server --jinja` with tools
  `Read`, `Write`, `Edit`, `Bash` (persistent cwd, timeouts), `Glob`, `Grep`, `LS`,
  `TodoWrite`. Project instructions are loaded from `AGENTS.md`, `CLAUDE.md` or `LLAMA.md`.
- **Permission modes**: Ask, Accept edits, Plan (read-only), Bypass; per-session
  "always allow" rules (per tool, or per program for Bash).
- **Sessions** persisted as JSON and reloadable.

## Requirements

- Rust (stable), `git`, `cmake`, a C/C++ compiler (`ninja` optional)
- Linux WebView deps: `libwebkit2gtk-4.1-dev libgtk-3-dev libxdo-dev libayatana-appindicator3-dev librsvg2-dev`
- For GPU: CUDA toolkit (`/usr/local/cuda/bin/nvcc` is found automatically) or Vulkan SDK

## Usage

```bash
cargo run --release            # desktop app
```

CLI helpers:

```bash
llama_code status                                   # installed vs latest llama.cpp commit
llama_code build                                    # fetch + build latest llama.cpp
llama_code search "qwen coder"                      # search Hugging Face GGUF repos
llama_code download unsloth/Qwen3-4B-Instruct-2507-GGUF                 # list quants
llama_code download unsloth/Qwen3-4B-Instruct-2507-GGUF --quant Q4_K_M --select
llama_code models                                   # local GGUF models
llama_code run "fix the failing test" --cwd ./proj --mode ask   # headless agent
```

## Files

- Data: `~/.local/share/llama_code/` — `llama.cpp/` checkout, `build/`, `builds/<sha>/`, `models/`, `sessions/`
- Config: `~/.config/llama_code/config.toml`
- Override with `LLAMA_CODE_DATA_DIR`, `LLAMA_CODE_CONFIG_DIR`, `LLAMA_CODE_SERVER_BIN`.

## Development

```bash
cargo test
```

`LLAMA_CODE_AUTOPROMPT="..."` sends a prompt on GUI startup (handy for smoke tests).
