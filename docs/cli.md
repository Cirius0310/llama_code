# Command line

Installed, the binary is `llama-code`; in the source tree it is `target/release/llama_code`.
Without a subcommand it opens the app (`--compatible-display`: XWayland and CPU drawing, for a
window that stays blank). `llama-code help <command>` lists every option.

## Run the agent without the window

```bash
llama-code run "fix the failing test" --cwd ./proj            # Bypass mode by default
llama-code run "add a --json flag" --mode ask                  # asks on the terminal
llama-code run "plan the refactor" --mode plan                 # shows the plan for approval
llama-code run "what's in this?" --image shot.png --effort low
llama-code run "review src/" --openrouter qwen/qwen3-coder     # an OpenRouter model
llama-code run "review src/" --strata inkling-2-mini-sq-15      # an installed Strata model
```

It prints the transcript, and waits for background tasks before it exits. The scratchpad
is a temporary folder.

## llama.cpp and local models

| Command | What it does |
|---|---|
| `status` | Installed and latest llama.cpp (release or commit) |
| `build [--official \| --source]` | Get the latest llama.cpp the way Settings → llama.cpp says, or download the official build / build from source |
| `models` | List local GGUF models |
| `search <query>` | Search Hugging Face for GGUF repositories |
| `download <repo>` | List a repository's quantizations |
| `download <repo> --quant Q4_K_M [--select]` | Download one (`--select` makes it the model in use) |
| `download <repo> --mmproj` | Download the vision projector |
| `info [model]` | What the app reads from a GGUF: effort levels, sampling defaults, MTP head, vision |
| `serve [--port 8080]` | llama-server for the configured model, with the app's arguments |

## Strata

| Command | What it does |
|---|---|
| `strata install` / `update` / `check` / `status` / `uninstall` | The app's Strata install |
| `strata folder [path]` | Show or set the model folder (with the app closed) |
| `strata models` | What Strata offers and what is installed |
| `strata download <family> <size> [--yes]` | e.g. `strata download inkling-2-mini SQ-15` |
| `strata setup <id> --context N --vision V --kv K --drafter D` | Set a model up again |
| `strata tune <id> [--thorough] [--plan]` | Strata's tuner |
| `strata remove <id> [--yes]` | Delete a model's files |

## OpenRouter

| Command | What it does |
|---|---|
| `openrouter key [--remove]` | Save the API key (typed, not shown) or forget it |
| `openrouter status` | Where the key comes from, and the configured model |
| `openrouter models [filter] [--refresh]` | Models that can use tools, with context and prices |

## Web and images

| Command | What it does |
|---|---|
| `fetch [--raw] [--browser] [--offset N] <url>…` | What WebFetch would give the model |
| `web-search [--page N] [--engines] <query>` | What WebSearch would give the model (`--engines`: Yahoo, Bing and DuckDuckGo, as without your Chrome) |
| `setup-chrome` | Set up the Chrome extension and say whether it is connected |
| `comfy install` / `update` / `status` | The app's ComfyUI and MOSS-Image |
| `image <prompt> [-o out.png] [--aspect 16:9] [--width W --height H] [--seed N] [--fast]` | Make an image (GPU must be free) |

## The app itself

| Command | What it does |
|---|---|
| `doctor` | What the app needs from this system, what it found, and the command that installs what is missing |
| `install` | Binary in `~/.local/bin`, icon, menu launcher, Chrome extension files (nothing when installed from a package) |
| `uninstall` | Remove them; settings, sessions and models stay |
| `native-host` | Chrome's helper for the extension; Chrome starts it |
