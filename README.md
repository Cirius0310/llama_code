# Llama Code

A coding agent for the Linux desktop, written in Rust, that runs open models on your own
machine. It gets [llama.cpp](https://github.com/ggml-org/llama.cpp) for your GPU,
downloads GGUF models from Hugging Face, and gives the model tools to work in a project
folder. The window is laid out like the Claude Code desktop app.

![A finished task: each stretch of the agent's work folded into one line, its summary, and the session details pane with context use and speed](docs/screenshots/hero.png)

*Qwen3.8 27B (IQ3_S with multi-token prediction) on an RTX 4080 SUPER: about 100 tokens/s,
with three quarters of the drafted tokens accepted.*

## What it does

- **Works in your project**: reads, edits and runs code, with a shell that keeps background
  tasks and answers interactive prompts, web pages and Google search through your own
  Chrome (Yahoo, Bing and DuckDuckGo without it), and subagents for broad questions.
- **Asks before it acts**: Ask, Accept edits, Plan and Bypass modes. It asks questions when
  a choice is yours, and in Plan mode shows a plan to approve before changing anything.
- **Keeps long sessions going**: compacts the context with a record the app keeps itself,
  and keeps llama-server's prompt cache warm between turns.
- **Lets you undo**: rewind or edit any message, and the files the agent changed since
  then are put back.
- **Runs models three ways**: GGUFs on llama.cpp, with per-model settings, multi-token
  prediction and vision; large mixture-of-experts models
  split across GPU, RAM and SSD with [Strata](https://github.com/niko1221/strata); or
  models on OpenRouter.
- **Makes images** (optional) with MOSS-Image through a ComfyUI of its own.

## Quick start

Install the `.deb` or `.rpm` from a release, `llama-code-bin` or `llama-code-git` from the
AUR on Arch (or the tarball on other distributions), or build it yourself; [docs/install.md](docs/install.md) has both, and the packages each
distribution needs. From source:

```bash
cargo build --release
./target/release/llama_code install
```

Open **Llama Code** from the application menu (Development). Download llama.cpp from the
banner (the official build for your graphics card; building it from source is a setting),
download a model on the **Models** page, pick a folder, and describe a task.
`llama-code doctor` checks what the app needs from your system.

## Docs

- [Install](docs/install.md): requirements, updating, where files go
- [Using the app](docs/app.md): sessions, the transcript, panes, keyboard shortcuts
- [The agent](docs/agent.md): tools, permission modes, plan mode, background tasks, compaction
- [Models](docs/models.md): llama.cpp, Strata, OpenRouter, per-model settings
- [Web access](docs/web.md): WebFetch, WebSearch and the Chrome extension
- [Making images](docs/images.md): image generation
- [Command line](docs/cli.md): `llama-code run`, `serve`, `download` and the rest
- [Development](docs/development.md): tests and the GUI test harness

## License

[MIT](LICENSE). Icons are adapted from [Lucide](https://lucide.dev) (ISC license). WebFetch's
and WebSearch's ways without a browser follow [sharp-search](https://github.com/Belluxx/sharp-search)
(MIT).
