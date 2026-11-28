# Llama Code

A local coding agent for the desktop, written in Rust. It runs open models through
[llama.cpp](https://github.com/ggml-org/llama.cpp), keeps llama.cpp built from the
latest upstream commit, downloads GGUF models from Hugging Face, and gives the model a
set of coding tools to work on a project folder — all on your machine. The app is
laid out like the Claude Code desktop app.

![A finished task: the agent's steps collapsed into one line each, a failed test run it then fixed, and the session details pane with context use and speed](docs/screenshots/hero.png)

*Qwen3.8 27B (IQ3_S, multi-token prediction) on an RTX 4080 SUPER: about 100 tokens/s with
three quarters of the drafted tokens accepted.*

**Highlights**

- Reads, edits and runs code in your project: file tools, a shell with background tasks,
  web pages and Google search through your own Chrome, subagents for broad questions.
- Asks before it acts (Ask, Accept edits, Plan and Bypass modes), asks you questions when a
  choice is yours, and in Plan mode shows a plan to approve before changing anything.
- Long sessions keep going: context compaction with a record the app keeps itself, and
  llama-server's prompt cache kept warm between turns.
- Rewind or edit any message, and the files the agent changed since then are restored.
- Builds llama.cpp for your GPU (CUDA, Vulkan or CPU), downloads GGUF models, and picks
  per-model settings: context size, KV cache, multi-token prediction, vision, sampling.

Linux only for now (developed on Debian 13 with KDE Plasma 6, Wayland, and an NVIDIA GPU).

## Features

### Desktop app

A Dioxus app laid out like the Claude Code desktop app: frameless window with its own title
bar, a sessions sidebar grouped by project, a streaming transcript, permission prompts, a
message queue while the agent works, model / permission / context controls under the input,
and right-hand panes for session details, changes (git diff), a terminal and a file browser.

- **Transcript**: each run of tool calls collapses into one summary line in the order things
  happened ("Ran 2 commands, read notes.txt"), with thinking kept inside the group. Expanded,
  it lists the steps: commands (collapsed to their description until opened), highlighted
  `$ command` blocks, line-numbered diffs, copy buttons. While the model reasons, the
  collapsed "Thinking" row previews its latest line. The view follows new output until you
  scroll up; a button jumps back down.
- **Messages**: hovering one shows when it was sent ("5 minutes ago", full date on hover)
  with **Copy**, **Edit** (saving resends it and restarts the conversation from there) and
  **Rewind to here** (takes it and everything after it out); replies show Copy and the time.
  The app keeps a copy of each file before the agent's Write or Edit changes it, so a
  rewind or an edit can also put those files back (it asks when they differ; changes made
  by shell commands aren't covered). **Stop** keeps the text streamed so far, marked as
  interrupted.
- **Composer**: grows with the text; Enter sends, Shift+Enter adds a line. Typing `/` lists
  the commands: `/compact [focus]` and `/clear` (new session in the same folder).
- **Sessions**: saved as JSON and reopened on the next launch. The model names each session
  once there is a task (greetings alone don't count; Settings → General turns it off, and a
  title you renamed is never replaced). The "…" menu on a session: **Pin** (a Pinned group at
  the top), **Rename**, **Fork** (a copy to try something else) and **Delete** (asks first);
  each has a key (P, R, F, D). Sessions can be searched.
- **Session details pane**: environment, git branch, model and llama.cpp build, context use,
  generation speed (with multi-token prediction, the share of drafted tokens accepted), the
  files the agent changed, the working tree's `+added −removed`, and **background tasks**:
  running commands with their time and a ■ stop button, plus a count of finished and failed
  ones.
- **Changes pane**: the project's git diff against the branch, file by file, with syntax
  highlighting.

  ![The Changes pane next to the agent's summary of a finished task](docs/screenshots/changes.png)
- **Background tasks panel** (click a task, or ⋯ › Background tasks): every command the agent
  ran in the session, running ones first, each expandable to its command and live output;
  stop running ones, clear finished ones.
- **Terminal**: tabs (＋ for another shell, each with its own directory), a shell-style
  `user@host:path$` prompt, live output, Up/Down history, Ctrl+C to stop, Ctrl+L to clear.
  Commands keep running while another pane is shown; quitting the app stops them.
- **Files**: open files in tabs next to the project tree; Markdown is rendered with an
  outline (toggle to source), other files are highlighted. The filter box narrows the tree by
  name, or searches file contents when it starts with `?`.
- **Images**: for models with a vision projector (`mmproj`), attach images with the `+` menu,
  paste, or drag and drop. The agent's Read tool also opens image files (png, jpg, webp, gif,
  bmp) for the model. Images show as thumbnails with a hover preview; click one for a
  full-screen viewer that pages through every image in the conversation (arrow keys, Esc).
  The model can show images in its replies with markdown (`![caption](shots/chart.png)`):
  local files are displayed inline (and reloaded when the file changes); remote images are
  never loaded.
- **Smooth on high refresh rates**: on Wayland the app draws natively with WebKit's GPU
  buffers and paces frames to the display (steady 120 fps on a 4K 120 Hz screen with an NVIDIA
  GPU). `LLAMA_CODE_LEGACY_DISPLAY=1` goes back to XWayland with CPU painting.
- One window: launching the app again brings the open window to the front. It reopens the
  session you had open and its last window size.

### Agent

- OpenAI-style tool calling via `llama-server --jinja` with the tools `Read`, `Write`, `Edit`,
  `LS`, `Glob`, `Grep`, `Bash` (persistent working directory, timeouts, `run_in_background`
  for servers and long jobs), `TaskOutput` / `TaskStop` (check on or stop a background
  command), `WebFetch` and `WebSearch` (below), `TodoWrite`, `History` (search and read
  the full conversation, including what compaction took out of the prompt),
  `AskUserQuestion`, `ExitPlanMode` and `Agent` (below).
- **Subagents**: the model can hand a broad question ("where is X handled?") or a separate
  piece of work to a subagent with the `Agent` tool: `explore` (read-only) or `general`.
  It runs in the same llama-server slot with the same system prompt and tools, so the
  server reuses the cached start, and its own conversation stays out of the main context;
  only its report comes back. The transcript shows it on one line (task, tool uses,
  tokens) that opens to its steps. llama-server's RAM prompt cache (`--cache-ram`, a third
  of the RAM, 8–32 GiB) keeps the main conversation meanwhile, so it isn't reprocessed
  afterwards.
- **Questions**: when a choice is yours, the model asks 1–4 multiple-choice questions
  (`AskUserQuestion`) and waits; pick with the mouse or a number key, or type your own
  answer.

  ![Plan mode: the model looked around, then asks how the JSON output should look before planning](docs/screenshots/question.png)
- **Plan mode**: file edits are refused, and commands and web access ask first. The model
  explores, then presents a plan (`ExitPlanMode`); approve it to switch to Accept edits
  (or back to the mode you had, e.g. Bypass) and let it carry the plan out, or send
  feedback and it keeps planning.
- **Scratchpad**: each session has a folder for the model's temporary files (named in the
  system prompt); writing there never asks. It is deleted with the session.
- **WebFetch** reads web pages: requests carry Chrome's TLS and HTTP/2 fingerprint and headers
  ([wreq](https://github.com/0x676e67/wreq)), which gets past the passive checks that turn away
  ordinary HTTP clients. HTML is cut down to its main content (Mozilla Readability's method,
  via `dom_smoothie`) and returned as Markdown with shortened links; it also reads text, JSON,
  PDFs (with `pdftotext`) and images. Google results pages come back as a list of results
  (title, link, snippet) plus the AI Overview. Long pages come in parts (`offset`), with the
  full text saved for Read/Grep.
- Pages that turn plain requests away (Cloudflare's "Just a moment…", Reddit's JavaScript
  check, a 401/403) or only show content with JavaScript load in a **browser** instead
  (Google Search goes there directly, as do sites that already blocked a plain request).
  Settings → Web chooses which:
  - **Your Chrome** (the default): your own running Chrome, through the **Llama Code
    extension**, so sites see the browser they already trust, logged in as you. Each page
    opens in a minimized window of its own, is read by a script pages can't see (no DevTools
    protocol), and is closed (its visits stay in your history). If a bot check stays up, the
    window comes up so it can finish or you can solve it. The app talks to the extension
    through a native messaging host (`llama_code native-host`, started by Chrome) and a
    private socket. Set up: `llama_code install` (or Settings → Web → Set up) writes the
    extension and registers the host; then in Chrome open `chrome://extensions`, turn on
    Developer mode and **Load unpacked** `~/.local/share/llama_code/browser/extension`.
    `llama_code setup-chrome` says whether it is connected. When Chrome is closed, the app
    opens it as usual and minimizes it at once; the native host closes it again after 5 idle
    minutes, unless you used it meanwhile (opened or focused a window). Chrome can't minimize
    its own windows on Wayland, so on KDE Plasma the host has KWin do it (a small KWin script
    while the host runs: page windows open on a page titled "Llama Code: loading a page").
    If the extension doesn't connect, that Chrome is closed again, the separate Chrome stands
    in, and the app doesn't try again for 10 minutes.
  - **Separate**: a hidden headless Chrome of the app's own with a fresh profile (no logins),
    the normal browser's user agent and client hints, the GPU and a 1920×1080 screen.
  - **Off**: such pages are reported as blocked.

  The model can also ask for the browser directly (`browser: true`) for pages behind a
  login. What is still blocked (a CAPTCHA that wants a person) is reported, so the model
  looks elsewhere. `llama_code fetch [--browser] <url>` prints what the model would get
  (`--raw`: the plain response itself).
- **WebSearch** searches Google in your own Chrome, through the Llama Code extension (never
  the separate Chrome, whatever Settings → Web says: Google turns automated browsers away).
  The results page is loaded with `hl=en` and comes back as the list of results (title,
  link, snippet) plus the AI Overview; the model then reads the pages that matter with
  WebFetch. If Chrome is closed it is opened minimized, as for WebFetch; if the extension
  isn't connected, the search fails and says why. In Ask mode the first search asks, and
  "Always allow web searches" covers the session. `llama_code web-search [--page N] <query>`
  prints what the model would get.
- Project instructions are loaded from `AGENTS.md`, `CLAUDE.md` or `LLAMA.md`. The system
  prompt is built once per session, so editing them (or the date changing) doesn't make
  llama-server reprocess the conversation.
- Python packages go into a project virtual environment: the model is told to reuse or create
  one, and never to use `sudo pip`, `--user` or `--break-system-packages`.
- **Background task notifications** (as in Claude Code): when a background command exits, the
  model gets a `<task-notification>` with its status, exit code and the end of its output,
  once per task. If the agent is still working, it arrives with the next request. If the
  agent is idle, it is woken up and carries on by itself (the transcript shows a notice you
  can click to see the output). So the model can start a build, keep writing code, or end its
  turn, without polling. Tasks you stop yourself are reported but don't wake it. Background
  commands are stopped when the app quits; `llama_code run` (CLI) waits for them before
  exiting.
- **Context compaction**: at 80% of the context window (or when the server reports the
  context is full), the app first tries clearing all but the newest tool outputs (the newest
  three big ones, so short results like an edit confirmation don't push out a file just read);
  if that isn't enough, the model summarizes the older turns. Next to the summary the app
  keeps its own record: your messages word for word with the final reply to each, files
  changed, commands run, the task list and running background tasks. Recently edited files
  are re-read after compacting. Only if the context is still too full after that are old tool
  outputs shortened per tool (a command keeps its start, error lines and end; old or repeated
  reads are cleared), each pointing to `History`. There is no limit on agent steps per
  message; stop a run with the stop button. The full history stays visible with a "Context
  compacted" divider that shows what was kept.
  `/compact` (or the context ring menu) compacts on demand, optionally with a focus
  (`/compact the parser work`); the context menu also breaks down what the context is made of.
- **Permission modes**: Ask, Accept edits, Plan, Bypass. "Always allow" on a prompt is
  saved for the project folder (per program for Bash, per site for WebFetch, web searches);
  Settings → Permissions lists and removes them. "Allow all edits" lasts for the session.

### Models and llama.cpp

- **llama.cpp auto-build**: on launch the app compares the installed build with `master`
  (`git ls-remote`) and offers to build the update. Builds use CUDA (GPU arch detected via
  `nvidia-smi`), Vulkan or CPU, install to `builds/<commit>/`, and keep the previous build as
  a fallback. The server restarts with the new binary on the next message.
- **Model manager**: Hugging Face GGUF search, quantization list with sizes and a VRAM-fit
  hint, resumable downloads checked against the Hub's SHA-256 (split GGUFs supported),
  "Add vision" to fetch a model's projector, and discovery of GGUFs already in the Hugging
  Face / llama.cpp caches.

  ![The Models page: local GGUFs and Hugging Face search](docs/screenshots/models.png)
- A model used for the first time starts from the server settings of a model already set
  up with the same base model (same architecture and shape, size within 5%, e.g. another
  quant or a fine-tune), and Settings says which one.
- **Per-model settings** (Settings → Model and Sampling):
  - context size, or 0 for automatic: llama.cpp picks the largest context that keeps the
    model in VRAM (at least 16k). The default is 64k. With an automatic size, the context
    ring shows the size llama.cpp picked last time ("~52.7k") until the model loads.
  - KV cache type (f16 or q8_0), GPU layers, extra llama-server arguments.
  - **Multi-token prediction**: GGUFs with an MTP head (e.g. Qwen3.8) draft tokens with it
    (`--spec-type draft-mtp`), on by default.
  - vision projector on or off, on the GPU or kept on the CPU, and the image token budget
    (Qwen vision models get at least 1024 tokens per image automatically).
  - sampling (temperature, top-p/k, min-p, penalties, max output tokens, no cap by default),
    with vendor presets for known families; empty fields fall back to the GGUF's defaults.
  - reasoning effort for chat templates that support it, also in the model menu under the
    input (e.g. Off / Low / Medium / Extra high for Qwen3.8). Each reply may think for at
    most half of the free context, and at most 4k tokens at Low, 8k at Medium and 16k at
    higher levels; llama-server then ends the thinking so the model acts.
- llama-server runs with one slot, `--cache-reuse` and a RAM prompt cache, so the
  conversation stays cached between turns. Settings → llama.cpp shows its log, also while a model is loading, and
  **Stop** works during a load too.

## Requirements

- Rust (stable), `git`, `cmake`, a C/C++ compiler (`ninja` optional), libclang (BoringSSL's
  bindings for WebFetch; Debian: `libclang1-19 libclang-common-19-dev` or `libclang-dev`)
- `libssl-dev` (OpenSSL, which the webview's WebSocket code links); `poppler-utils` for PDFs;
  Google Chrome or Chromium for pages that need a browser (optional)
- Linux WebView deps: `libwebkit2gtk-4.1-dev libgtk-3-dev libxdo-dev libayatana-appindicator3-dev librsvg2-dev`
- For GPU: CUDA toolkit (`/usr/local/cuda/bin/nvcc` is found automatically) or Vulkan SDK

## Install

```bash
cargo build --release
./target/release/llama_code install     # ~/.local/bin/llama-code, icon, menu launcher
```

Llama Code then shows up in the application menu (Development). `llama-code uninstall`
removes the binary, icon and launcher (settings, sessions and models stay). Re-run `install`
after rebuilding to update.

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
llama_code info                                     # effort levels, sampling defaults, MTP head, vision of a model
llama_code run "what's in this?" --image shot.png --effort low
llama_code run "fix the failing test" --cwd ./proj --mode ask   # headless agent
llama_code serve --port 8080                        # llama-server for the configured model, with the app's arguments
```

`serve` runs llama-server in the foreground for other clients. The app itself can use a
server that is already running instead of starting its own: set
`LLAMA_CODE_SERVER_URL=http://127.0.0.1:8080` (its own server settings then don't apply).

## Files

- Data: `~/.local/share/llama_code/` — `llama.cpp/` checkout, `build/`, `builds/<sha>/`, `models/`, `sessions/`
- Config: `~/.config/llama_code/config.toml` (a file that fails to parse is moved to
  `config.toml.bad` and reported, not overwritten)
- Override with `LLAMA_CODE_DATA_DIR`, `LLAMA_CODE_CONFIG_DIR`, `LLAMA_CODE_SESSIONS_DIR`,
  `LLAMA_CODE_SERVER_BIN`, `LLAMA_CODE_SERVER_URL`.

## Development

```bash
cargo clippy --all-targets
cargo test
```

GUI end-to-end tests run the real app in a private Xvfb display (openbox window manager)
and drive it with real X input via `xdotool`, reading state through an opt-in automation
bridge (`LLAMA_CODE_AUTOMATION_PORT`, localhost only). Config, sessions and the test
project live in a temp dir. Needs `xvfb openbox xdotool imagemagick`.

```bash
cargo test --test gui -- --ignored --test-threads=4 --skip update_llama_cpp   # the suite, ~3 min
cargo test --test gui -- --ignored <name>                                      # one test
cargo test --test gui -- --ignored update_llama_cpp   # builds the latest llama.cpp via the banner (updates the real install)
```

Tests that need a model use `LLAMA_CODE_TEST_MODEL=<path.gguf>`, else the smallest
downloaded Qwen3.8 27B GGUF (thinking, vision and an MTP head; it fits a 16 GB GPU with the
tests' 16k context and q8_0 KV cache), and are skipped without one. They share one
llama-server (`llama_code serve`, started on first use) and take turns on the GPU, while the
tests that don't need a model run in parallel. Screenshots, including one for every failed
wait, go to `target/tmp/gui-shots/`; the shared server's log to
`target/tmp/gui-shared-server/server.log`. With `--nocapture` each test prints how long it
took; `LLAMA_CODE_GUI_TRACE=1` also prints every wait and any slow step.

Dev aids for smoke tests: `LLAMA_CODE_AUTOPROMPT="..."` sends a prompt on startup,
`LLAMA_CODE_PANE=info|diff|terminal|files` opens a pane, `LLAMA_CODE_EXPAND_TOOLS=1` expands
tool groups, `LLAMA_CODE_COMPACT_AT=0.5` compacts earlier.

## License

[MIT](LICENSE). Icons are adapted from [Lucide](https://lucide.dev) (ISC license).
