# Llama Code

A local coding agent for the desktop, written in Rust. It runs open models through
[llama.cpp](https://github.com/ggml-org/llama.cpp), keeps llama.cpp built from the
latest upstream commit, downloads GGUF models from Hugging Face, and gives the model a
set of coding tools to work on a project folder — all on your machine.

## Features (v1)

- **Desktop app** (Dioxus), laid out like the Claude Code desktop app: frameless window with
  its own title bar, sessions sidebar grouped by project (search, rename, delete), streaming
  transcript where tool calls collapse into one summary line per run and expand into steps
  (highlighted `$ command` blocks, line-numbered diffs, copy buttons), permission prompts,
  message queue while the agent works, model / permission / context controls under the input,
  and right-hand panes for session details, changes (git diff), a terminal and a file browser.
  - Hovering a message shows when it was sent ("5 minutes ago", full date on hover) with
    **Copy**, **Edit** (saving resends it and restarts the conversation from there) and
    **Rewind to here** (takes it and everything after it out); replies show Copy and the time.
  - **Session details**: environment, context use, the files the agent changed, the working
    tree's `+added −removed`, and **background tasks**: running commands with their time and a
    ■ stop button, plus a count of finished and failed ones.
  - **Background tasks panel** (click a task, or ⋯ › Background tasks): every command the
    agent ran in the session, running ones first, each expandable to its command and live
    output; stop running ones, clear finished ones.
  - **Terminal**: tabs (＋ for another shell, each with its own directory), a shell-style
    `user@host:path$` prompt, live output, Up/Down history, Ctrl+C to stop, Ctrl+L to clear.
  - **Files**: open files in tabs next to the project tree; Markdown is rendered with an
    outline (toggle to source), other files are highlighted. The filter box narrows the tree
    by name, or searches file contents when it starts with `?`.
- **llama.cpp auto-build**: on launch it compares the installed build with `master`
  (`git ls-remote`) and offers to build the update. Builds use CUDA (GPU arch detected via
  `nvidia-smi`), Vulkan or CPU, install to `builds/<commit>/`, and keep the previous build
  as a fallback. The server restarts with the new binary on the next message.
- **Model manager**: Hugging Face GGUF search, quantization list with sizes and a VRAM-fit
  hint, resumable downloads (split GGUFs supported), and discovery of GGUFs already in the
  Hugging Face / llama.cpp caches.
- **Agent harness**: OpenAI-style tool calling via `llama-server --jinja` with tools
  `Read`, `Write`, `Edit`, `Bash` (persistent cwd, timeouts, `run_in_background` for servers
  and long jobs), `TaskOutput` / `TaskStop` (check on or stop a background command), `Glob`,
  `Grep`, `LS`, `TodoWrite`. Background commands are stopped when the app quits.
- **Background task notifications** (as in Claude Code): when a background command exits, the
  model gets a `<task-notification>` with its status, exit code and the end of its output, once
  per task. If the agent is still working, it arrives with the next request. If the agent is
  idle, it is woken up and carries on by itself (the transcript shows a notice you can click to
  see the output). So the model can start a build, keep writing code, or end its turn, without
  polling. Tasks you stop yourself are reported but don't wake it; `TaskOutput` with `wait_ms`
  still blocks when the result is needed right away. `llama_code run` (CLI) waits for running
  background commands and continues the same way before exiting. Project instructions are loaded from `AGENTS.md`, `CLAUDE.md` or `LLAMA.md`.
- **Context compaction**: above 60% of the context window old tool outputs are shortened;
  above 80% (or if the server reports the context is full) older turns are summarized by the
  model and replaced in the prompt, keeping the latest turns verbatim. The full history stays
  visible with a "Context compacted" divider. `/compact` (or the context ring menu) compacts
  on demand; `/clear` starts a new session.
- **Per-model settings**: sampling (temperature, top-p/k, min-p, penalties, max output tokens —
  no cap by default), reasoning effort for chat templates that support it (picked from the
  model menu, like Claude's), context size, GPU layers and llama-server arguments. Vendor
  presets for known families; empty fields fall back to the defaults stored in the GGUF.
- **Image input** for models with a vision projector (`mmproj`): attach with the `+` menu,
  paste, or drag and drop. "Add vision" on the Models page (or `download <repo> --mmproj`)
  fetches the projector. The agent's Read tool also opens image files (png, jpg, webp, gif,
  bmp) and hands them to the model. Images show as thumbnails with a hover preview; click one
  for a full-screen viewer that pages through every image in the conversation (arrow keys, Esc).
  The model can also show images in its replies with markdown (`![caption](shots/chart.png)`):
  local image files are displayed inline; remote images are never loaded.
- **Permission modes**: Ask, Accept edits, Plan (read-only), Bypass; per-session
  "always allow" rules (per tool, or per program for Bash).
- **Sessions** persisted as JSON and reloadable.

## Requirements

- Rust (stable), `git`, `cmake`, a C/C++ compiler (`ninja` optional)
- Linux WebView deps: `libwebkit2gtk-4.1-dev libgtk-3-dev libxdo-dev libayatana-appindicator3-dev librsvg2-dev`
- For GPU: CUDA toolkit (`/usr/local/cuda/bin/nvcc` is found automatically) or Vulkan SDK

## Install

```bash
cargo build --release
./target/release/llama_code install     # ~/.local/bin/llama-code, icon, menu launcher
```

Llama Code then shows up in the application menu (Development). Launching it again
while it is open brings the existing window to the front instead of starting a second
copy. It reopens the session you had open and its last window size.
`llama-code uninstall` removes the binary, icon and launcher (settings, sessions and
models stay). Re-run `install` after rebuilding to update.

## Usage

```bash
llama-code                     # desktop app (or from the menu)
cargo run --release            # desktop app from the source tree
```

CLI helpers:

```bash
llama_code status                                   # installed vs latest llama.cpp commit
llama_code build                                    # fetch + build latest llama.cpp
llama_code search "qwen coder"                      # search Hugging Face GGUF repos
llama_code download unsloth/Qwen3.5-9B-GGUF                 # list quants
llama_code download unsloth/Qwen3.5-9B-GGUF --quant Q8_0 --select
llama_code download unsloth/Qwen3.5-9B-GGUF --mmproj        # vision projector
llama_code models                                   # local GGUF models
llama_code info                                     # effort levels, sampling defaults, vision of a model
llama_code run "what's in this?" --image shot.png --effort low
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

GUI end-to-end tests run the real app in a private Xvfb display (openbox window manager)
and drive it with real X input via `xdotool`, reading state through an opt-in automation
bridge (`LLAMA_CODE_AUTOMATION_PORT`, localhost only). Config, sessions and the test
project live in a temp dir. Needs `xvfb openbox xdotool imagemagick`.

```bash
cargo test --test gui -- --ignored --test-threads=1 --skip update   # window, terminal, panes, permissions, queue
cargo test --test gui -- --ignored --test-threads=1 update           # builds the latest llama.cpp via the banner
```

Tests use a small fast model with thinking and vision: `LLAMA_CODE_TEST_MODEL=<path.gguf>`,
else a downloaded Qwen3.5 9B or 4B (`llama_code download unsloth/Qwen3.5-9B-GGUF --quant Q8_0`
plus `--mmproj`), else the model in your config. Tests needing a model are skipped without one. Failure
screenshots go to `target/tmp/gui-shots/`.

Dev aids for smoke tests: `LLAMA_CODE_AUTOPROMPT="..."` sends a prompt on startup,
`LLAMA_CODE_PANE=info|diff|terminal|files` opens a pane, `LLAMA_CODE_EXPAND_TOOLS=1` expands
tool groups.

Icons are adapted from [Lucide](https://lucide.dev) (ISC license).
