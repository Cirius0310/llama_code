# Llama Code

A local coding agent desktop app in Rust: a Dioxus 0.7 desktop UI (WebKitGTK webview) modeled on
the Claude Code desktop app, driving `llama-server` from a llama.cpp checkout it builds itself.
Public repo `Cirius0310/llama_code`, branch `main`. The user runs it on KDE Plasma 6 (Wayland)
with an NVIDIA GPU.

## Map

- `src/agent/`: agent loop (`run`), system prompt, permissions, context compaction
  (`compact.rs`: at 80% clear old tool outputs or write a model summary that keeps about an
  eighth of the window verbatim and aims to leave ~36%; thinking from before a clearing point
  or a compaction is not sent again, since Qwen3.8's and Qwen4's templates resend all of it
  (`preserve_thinking` on by default; about half of a long run), except the newest kept steps'
  after a compaction, within a sixteenth of the window (`compact::thinking_kept_from` →
  `Compaction::thinking_before`), and the task's plan: Qwen4 often starts implementing with one
  thought 30–100× its others (19 of 26 long tasks in the user's sessions), so the thoughts of the
  task in progress that stand out (≥ 4× its median, ≥ 4,000 characters; at most two, a tenth of
  the window, the largest cut to its end) are still sent (`compact::plan_thoughts`, decided by the
  messages before the point only, so the cache holds), and at a compaction ride along after the
  summary (`Compaction::plan`); what it worked out isn't lost: the summarizer's transcript
  carries the thinking (newest first, each thought's end, at most a quarter of the transcript,
  a thought at most a 20th: both grow with the window)
  and History shows it; tool-aware trimming only as a last resort; thresholds come from untrimmed estimates so the prompt prefix stays stable
  for llama-server's cache; no cap on agent steps). Every request sends a thinking budget
  (`reasoning_budget`: half the free window, at most 32k tokens, 16k at medium, 8k at low, 4k at
  none/minimal (doubled on the user's request, 2026-12-03) (the
  template's default level when none is chosen), or the number set per model in Settings →
  Sampling → Thinking budget, which can also switch it off (`Sampling::thinking_budget`:
  `None` automatic, `Some(0)` off; not for OpenRouter); llama-server then closes the
  thinking with `client::BUDGET_MESSAGE`), because Qwen3.8 at Extra high or Medium would
  otherwise draft whole programs in its head until the window is full. A reply cut off at the
  end of the window is kept for the transcript as kind `cut-off` (never sent again), and the
  step is retried once after a `note` to the model; two in a row end the run. Effort levels come
  from the chat template (`gguf::effort_levels`); a template whose allow-list has its own "off"
  (Qwen4: xhigh/high/low/off, default high) refuses `enable_thinking: false` beside another effort,
  and "off" beside the `enable_thinking: true` llama-server passes by default, so requests that
  should think least (titles) send that level like a chosen one (`off` = `enable_thinking: false`
  alone; `gguf::least_effort` → `Endpoint::least_effort`, set in `ServerInfo::target`). Also
  `ledger.rs` (state the app records itself at compaction: user messages + final replies,
  files changed, commands, todos), `history.rs` (History tool over the full conversation,
  run inside the agent loop). A tool result is cut to a sixth of the window in tokens
  (`agent::fit_output`: llama-server's `/tokenize` counts, `compact::rough_tokens` guesses without
  it), besides `tools::MAX_OUTPUT_CHARS`: 30k characters of a hex dump or Japanese were 27–37k tokens.
- `src/tools/`: tools the model gets (`definitions()` in `mod.rs`): `ask.rs` (AskUserQuestion:
  1–4 multiple-choice questions; reads the call and words the answers; the agent loop shows them
  through `AgentEvent::Question` and waits, the card is `ui/question.rs`, the transcript row
  `transcript::QuestionRow`, and answers go into the ledger), `plan.rs` (ExitPlanMode: in plan
  mode file edits are refused, commands and web access ask like ask mode (`permissions::decide`),
  and the model presents a plan; the loop waits through `AgentEvent::PlanApproval`, the card and
  the transcript's `PlanRow` are `ui/plan.rs`; approving switches the permission mode
  (`actions::set_mode`, which remembers the mode before plan mode to offer Bypass), "keep
  planning" sends feedback; the approved plan goes into the ledger. The loop tells the model
  when plan mode goes on or off with notes of kind `note:plan-on`/`note:plan-off`
  (`agent::plan_note`, again after a compaction hid the last one); the tool is always offered,
  so the tool list stays fixed for the cache), `fs.rs` (Read/Write/Edit/LS),
  `bash.rs` (Bash, TaskOutput, TaskStop; the script reaches bash in an environment variable, not
  its arguments, so `pkill -f`/`ps | grep` in a command can't find the shell running it; processes a
  command leaves in its process group are stopped when it ends, also `(server >/dev/null 2>&1 &)`, which
  doesn't hold the output (`group_still_running`), and the model is told; a background task's when it
  finishes. Claude Code leaves them running (checked 2026-12-04); the user chose the stricter way), `search.rs` (Glob/Grep), `tasks.rs` (registry of shell
  tasks with live output; background tasks are reported to the model once, as `<task-notification>`),
  `web.rs` (WebFetch: `wreq` with a Chrome profile, bot-check detection in `detect_block`,
  Readability → Markdown, link shortening, Google results pages as a list (`google_results`:
  each result's `h3` in its link, snippet from Google's `data-sncf` marker; the AI Overview
  (`ai_overview`) from its `main-col` column, the part behind "Show more" (`aria-hidden`, which
  Readability drops) included, images and "[Highlight start]" labels left out); per-site
  permission rules `WebFetch(host)`;
  blocked/refused/JavaScript-only pages go to `chrome.rs` (`settle` picks the answer); when no
  browser got the page (Off, none installed, still blocked), `fetch_without_browser` asks as Safari
  (`SAFARI`, wreq's Safari 26.4), then as Slack's and iMessage's link previews (`PREVIEW_AGENTS`):
  sharp-search's (github.com/Belluxx/sharp-search, MIT) ways, 35 → 42 of its 61 bot-protected pages
  without a browser on 2026-12-03 (its offline JS-challenge runner helped only Reddit, so not ported);
  `detect_block` knows Anubis (`id="anubis_version"`), Akamai's `sec-if-cpt-container` and DuckDuckGo's
  CAPTCHA, which answer 200;
  `needs_js` doesn't count link text (Flathub's app pages are menus until a script runs); GitHub's
  code search goes to the browser first (`needs_login`: the user's Chrome is logged in) and its sign-in
  page gets a note (`login_wall`); a 404 for a raw GitHub file asks GitHub's API (no login) where files
  of that name or one like it are (`github.rs`: the parent folder's tree `<ref>:<folder>` first, 140 KB
  in Linux against 21 MB whole; a branch or tag that isn't one gets the refs like it, `wine-10.0` for
  `10.0`; 5 of the 17 WebFetch errors in the user's sessions were guessed paths); a 404/410 Chrome got
  after a plain request was refused is the answer (`settle`, `gone`; no Safari or link-preview tries),
  and a missing Wikipedia article gets its search link (`wikipedia_search`): Wikimedia refuses wreq's
  Chrome fingerprint at times (403 "robot policy", seen 2026-12-08), so missing articles read as
  "refused"; a page cut at the budget ends with the headings further on and their offsets (`outline`,
  at most 30, deepest levels dropped first; 11 of 56 pages in the user's sessions were cut, none read
  further); MediaWiki's "[edit]" links are taken out before Readability (`parse_html`), which dropped
  every heading under 25 characters with them (9 of 12 on a Wikipedia article), and headings'
  permalink marks (Sphinx's "¶") go in `rewrite_links`;
  `llama_code fetch [--raw|--browser|--offset N] <url>` to try it), `web_search.rs` (WebSearch: Google
  with `hl=en` in the user's Chrome only, through `extension::load`, read by `web::read_rendered`
  and `google_results`; never the separate Chrome; when that Chrome isn't connected, fails or Google
  turns the search away (`NoGoogle`), `metasearch.rs` asks Yahoo, Bing and DuckDuckGo's HTML pages at
  once as Safari (Bing and DuckDuckGo refuse Chrome's fingerprint), unwraps their redirect links,
  merges by Σ1/rank × engines; the answer starts "Web search: … From: …" and names engines that failed;
  a search nothing matches (Google's "About 0 results", or the engines') is asked again without its
  quotes and says so (`unquoted`; `-"excluded phrases"` keep theirs): a third of the user's searches
  had found nothing, nearly all with quoted phrases;
  own parsers (SearXNG is AGPL; its "google cse" engine borrows another site's CX id, not used);
  `LLAMA_CODE_SEARCH_URL` points Google at a test page, `LLAMA_CODE_SEARCH_ENGINES_URL` the engines
  (`<base>/yahoo|bing|duckduckgo`; the GUI harness sets a closed port by default); `llama_code
  web-search [--engines] <query>` to try it), `mcp.rs` (`llama_code mcp`: WebFetch and WebSearch
  for other agents as an MCP server on stdin/stdout, through `tools::execute` with Settings → Web;
  fd 1 is pointed at stderr so only protocol lines reach stdout; cancelled calls get no answer;
  exits when stdin closes; GUI test `mcp_serves_web_fetch_and_search`. The user's Qwen Code
  (`~/.qwen/settings.json`, launched by `~/.local/bin/qwen`, which starts `llama-code serve` for
  Qwen4) uses it), `extension.rs` ("Your Chrome":
  the user's running Chrome through the extension in `assets/chrome-extension`, whose manifest
  key fixes its id; one minimized normal window per page (an active tab would un-minimize a
  shared one; no tab groups: Chrome saves them to the bookmarks bar; visits stay in the
  history, the user wants them); when Chrome is closed the app opens it normally and writes
  its pid to `started-chrome` next to the socket; the host in that Chrome (if it starts
  within a minute of that) has its windows minimized ("adopt") and closes it (SIGTERM) after
  `LLAMA_CODE_CHROME_IDLE_SECS` unless the extension reports the user used it ("used": a
  window of theirs created or focused; not window states, which lie on Wayland). Not
  `--no-startup-window`: started that way Chrome never loads the profile, so the extension
  never runs. Chrome can't minimize its windows on Wayland (`chrome.windows` minimized is a
  no-op on the user's KDE), so `kwin.rs` has KWin do it over D-Bus: the host loads a KWin
  script that minimizes that Chrome's windows titled `kwin::PAGE_TITLE` (each page window
  opens `page.html` first and waits for its title) and, when adopting, all its windows for
  6 s; bot checks raise their window through a one-off script (`LLAMA_CODE_NO_KWIN` turns
  this off; the GUI tests set it). Where nothing can hide them (`extension::page_windows_hidden`: X11, or
  Wayland with KWin; `LLAMA_CODE_WINDOW_HIDING=yes|no` stands in) the user's Chrome isn't used unless
  `Config::show_page_windows` (Settings → Web): pages go to the separate Chrome, WebSearch to the engines
  (`NoGoogle::WindowsWouldShow`). Flatpak/Snap browsers aren't used (`chrome::find` skips Snaps and
  Ubuntu's snap wrapper script; `chrome::sandboxed` names them for Settings → Web and doctor;
  `LLAMA_CODE_SYSTEM_ROOT` stands in for `/`). Chrome can keep running an extension's old code after its
  files change (it reads the new manifest at start but not the code), so the code carries
  its own version (`CODE` in background.js, checked against the manifest in a unit test)
  and the app reloads the extension when "ping" reports another (checked once per host, known
  by its socket's inode; whether it is connected is asked on every page, since Chrome may
  have closed meanwhile). Why the app did or didn't open Chrome goes to stderr as
  `your chrome: …` (the journal for the installed app: `journalctl --user | grep "your chrome"`);
  after a start that didn't connect it waits 10 minutes (`start-failed` next to the socket).
  `llama_code native-host` is Chrome's native messaging host, relaying
  between the extension (stdin/stdout frames) and app clients on a Unix socket; the app
  rewrites the extension's files at start and asks it to reload when its version differs;
  `setup-chrome`, Settings → Web and `install` write the files and the host manifest),
  `chrome.rs` (the separate headless Chrome, also the stand-in while the user's Chrome isn't
  connected: raw CDP, no `Runtime.enable` or injected scripts, normal user agent and client
  hints per tab (hints read on chrome://version), GPU and 1920x1080 screen, a fresh profile
  each start, idle stop after 5 min, PDEATHSIG). Whether a page still shows a bot check is
  judged in the page (the probe in both), since normal pages carry the checks' scripts too. `wreq` statically links BoringSSL with prefixed
  symbols, and `build.rs` names the system `libssl.so`/`libcrypto.so` so Dioxus's OpenSSL
  doesn't resolve to BoringSSL's archives; building needs libclang.
- `src/llama/`: `build.rs` (clone/build llama.cpp; `builds/<commit>/` with `BUILD_INFO`, `put_build`
  switches `current`; `method` picks how llama.cpp is got: `Config::llama_cpp_from`, else official builds
  unless the installed build was made here, so installs from before keep building; a source build first
  checks Git/CMake/compiler (`doctor::missing_for_source_build`) and the banner then offers "Use official
  build"; `detect_backend`: CUDA (nvcc), HIP for AMD gfx targets with `hipconfig` (`GGML_HIP`, `GPU_TARGETS`,
  HIPCXX/HIP_PATH from hipconfig), Vulkan (`vulkan_sdk`: headers or pkg-config, and glslc), CPU), `release.rs` (official builds from ggml-org's GitHub releases: `choose` picks CUDA (newest
  version ≤ the driver's, CUDA 13 only for compute ≥ 7.5) with its cudart archive, else Vulkan (AMD/Intel
  with a Vulkan loader), else CPU; `best` takes the newest release with the best build (releases appear
  while assets upload); SHA-256 from GitHub's `digest`, `--version` must run, cudart reused from the
  installed build (`CUDART_FILES`); `choices` orders CUDA → ROCm (an AMD gfx target and ROCm's runtime
  installed: the official ROCm build doesn't carry libamdhip64/rocblas/hipblas) → Vulkan → CPU, and a GPU
  build must list its device (`check_devices`, `--list-devices`) or the next one is installed;
  `LLAMA_CODE_LLAMA_RELEASES_URL` for a stand-in), `gpu.rs` (NVIDIA via `nvidia-smi`, AMD/Intel via sysfs
  vendor ids, AMD gfx targets from `/sys/class/kfd`, the ROCm runtime's folder (`rocm_library_path` puts it
  on `LD_LIBRARY_PATH` for ROCm builds, in `server::command`), Vulkan loader; `memory`: nvidia-smi, amdgpu's
  `mem_info_vram_*`, else `llama-server --list-devices`, for any backend; `known_total_mib` for the Models
  page, refreshed at launch and after an install; `LLAMA_CODE_GPU`
  stands in: `none`, `vulkan`, `amd:<gfx>[:rocm]`, `nvidia:<cuda>:<cc>`), `server.rs` (spawn llama-server; `tuning_args`:
  `-c` or automatic context via `--fit` (ctx 0), `-np 1` (one slot: hybrid models keep a recurrent
  state per slot), KV cache type, `--spec-type draft-mtp` plus `--spec-draft-n-ubatch 64` for GGUFs
  with an MTP head, detected in `models/gguf.rs`; `--slot-save-path <data>/slots`; leading
  `NAME=value` words of the extra arguments are llama-server's environment (`split_command`), e.g.
  `GGML_OP_OFFLOAD_MIN_BATCH` (no flag for it);
  `ServerHandle::suspend` saves slot 0 and stops the server to free the GPU, and the next
  `ensure`/`resume` for the same spec starts it on the same port (the run keeps its URL) and
  restores the slot), `client.rs`
  (OpenAI-style streaming; `ChatMessage`, whose app-only fields `time`/`kind` are stripped in `to_api`),
  no auto-tune: it was removed on the user's request (2026-12-02), with its `-ot`/`-fitt` flags; old
  settings files' `tuning` tables are ignored).
- Image generation (optional, Settings → Images, `Config::images`): the GenerateImage tool
  (`tools/image.rs`) is offered only while it is on (`definitions(images)`, `AgentRun::images`)
  and runs in the agent loop (`agent::execute`): it takes `comfy::LOCK`, pauses llama-server
  (`suspend`), has the app's own ComfyUI make the image, stops ComfyUI, resumes llama-server,
  then saves the PNG (`file_path`, else `<scratchpad>/images/<slug>.png`; a write for
  permissions, so the scratchpad never asks) and attaches it for a model with vision.
  Progress comes as `AgentEvent::ToolProgress` (`RunState::tool_progress`, shown on the
  running group line); the pause as `AgentEvent::Server(ServerChange)`, shown as
  `ServerStatus::Paused` in the sidebar, info pane and Settings. While it is on, the system
  prompt has a "# Making images" section (`agent::IMAGES_SECTION`: about 2 megapixels in a
  fitting aspect ratio unless the user gives a size; `Core::system_prompt` rebuilds when the
  setting changes), and a size not given defaults to ~2 MP (`image::fit_size`). `src/comfy/`: the ComfyUI under `<data>/comfyui` (`ComfyUI/` checkout
  of Comfy-Org/ComfyUI master, `venv/` made with uv when found, PyTorch from the wheel index
  for the driver's CUDA (`install::torch_index`), requirements reinstalled when their hash
  changes, a failed update goes back to the previous commit, `INSTALLED` written last;
  `base/` is ComfyUI's `--base-directory`), MOSS-Image SFT int8 convrot files from
  `Comfy-Org/MOSS-Image` (`models.rs`), the graph without the template's prompt rewriter
  (`workflow.rs`; Best, the default = OpenMOSS's pipeline defaults: euler/sgm_uniform, 50
  steps, CFG 3, shift 5 (`ModelSamplingAuraFlow`), block 22 skipped on the negative branch
  for all steps, empty negative prompt; Fast = ComfyUI's template: er_sde, 25 steps, CFG 2.5,
  the guide's negative tags), the HTTP and
  websocket client (`client.rs`), and `setup` (install/update + downloads). With
  "Update ComfyUI automatically" the app updates it at launch and daily (`actions::comfy_auto_update`).
  Never use the user's own ComfyUI. `llama_code comfy install|update|status` and
  `llama_code image <prompt>` (stop llama-server first) for trying it by hand.
- Strata (`src/strata/`, Settings → Strata, `llama_code strata install|update|check|status|uninstall|folder`):
  the app's own install of Strata (github.com/niko1221/strata), an engine for large MoE models
  split across GPU, RAM and SSD; never a Strata installed elsewhere. The app drives Strata's own
  Control bundle (private Python, `setup.py`, `strata` CLI, `tools/strata_mcp.py`) as Strata's
  desktop app does. `install.rs`: the release's `install-manifest.txt` names the Control archive
  (size, SHA-256, checked while downloading, not through `download_file`, which sends the HF
  token); unpacked under `components/control/<ver>`, then `strata update --check --no-engine`
  with the new bundle verifies Strata's signed feed before `components/control/active.json`
  (the pointer `strata update` writes for its own Control updates) names it; the engine for
  the card comes from `strata update --output jsonl` (signature, test start). `control.rs`
  runs the CLI (JSON / JSON lines, `control::Event`) in the app's folders under `<data>/strata`
  (`LLAMA_CODE_STRATA_DIR`): `STRATA_COMPONENTS_DIR`, `STRATA_INSTALL_DIR`,
  `STRATA_SETTINGS_FILE` and XDG homes under `xdg/`, so nothing lands in `~/.config`,
  `~/.local` or `~/Documents`; downloads only for install/update/check (`STRATA_NO_ACQUIRE`
  otherwise); its own process group, stopped on Cancel. Model files go to
  `StrataSettings::data_dir` (the user's: the 2 TB SSD), which `catalog::share_data_dir` also
  writes into Strata's settings file (`data_dir` in `app-settings.json`), where its tools read it.
  "Update Strata automatically" (`actions::strata_auto_update`) at launch and daily. Remove
  deletes the programs (`components/`), never models. Updates and Remove wait while a run, a
  model download/set-up or a tune uses Strata (`actions::strata_in_use`) and stop a loaded
  Strata model first (the next start uses the new engine); after Remove the model menu lists
  no Strata model. Strata's setup sizes a model by the graphics memory free when it starts
  (`effective_vram_gb` in its setup.py), so `actions::strata_run_setup` (downloads and set-ups
  again) waits for runs and stops llama-server and Strata first. Models (the Models page's Strata tab,
  `ui/models/strata.rs`; `llama_code strata models|download|remove`): `mcp.rs` asks Control's
  own tool server (`tools/strata_mcp.py`, MCP over stdio, started per question, as Strata's
  desktop app does) for the catalog (`strata_models`: every family and size with Strata's fit,
  "fits" or "may run slower"), install plans (`strata_install` without `confirm`: disk needed,
  license, setup's arguments in `setup_command`), the installed models (`strata_status`) and
  removals (`strata_remove`, plan first); `catalog::Catalog::groups` puts Qwen3.8-Flash-Next's
  families together (providers in Strata's order: ISTA-DASLab, Coder, Unsloth, Gyro, Swift,
  NVFP4). `download.rs` runs `setup.py` with the plan's arguments, `--data-dir` and
  `--output jsonl` (one download at a time, Cancel stops its process group, a new start
  resumes). Serving (`ModelSource::Strata`, `StrataSettings::model`/`models`: the chosen
  installed model by Strata's id, its sampling and effort): `server.rs`'s `StrataHandle` (in
  `Core::strata`, beside `Core::server`) runs `strata serve --config <run config> --port N
  --output jsonl` as the app's own child (PDEATHSIG; its engine runs in a process group of its
  own and ends by itself ~3 s after the server dies), waits for the `ready` event, reads
  `/props` (llama-server's shape) and stops it with SIGTERM (drains). Strata's API is
  llama-server's (streams `reasoning_content`, `timings`, usage), so `Api::Strata` differs from
  `Api::Llama` only in effort (top-level `reasoning_effort`, `none` for the least) and the budget
  (`reasoning_budget_tokens`, no message: Strata writes its own wrap-up); no `/tokenize`.
  Effort levels by the run config's `arch` (`strata::effort_levels`): Inkling none…max (default
  low), Hy4 none/high/max, the Qwen models none/low/medium/high (default high). Only one of
  llama-server and Strata holds the GPU: `actions::start_strata` stops llama-server first, the
  local path stops Strata first, `set_model_source` and "Unload model" stop both; GenerateImage
  pauses either through `llama::server::Pausable`. `llama_code run --strata <id>`.
  Model settings (Settings → Model with Strata, `StrataModelSettings`): how Strata sets the model
  up (context, pictures; for Qwen3.8-Flash-Next families (`catalog::is_flash_next`) KV format and
  drafter) changes by running its setup again with Strata's own plan for the choices
  (`catalog::plan_with` → `strata_install` arguments, `actions::strata_set_up_again`, progress as a
  `ModelDownload` with `again`; ~5–40 s, Strata recomputes the GPU/RAM split); what each start adds
  (`server::Serving`: "Leave RAM for my work" = `env.STRATA_RAM_KEEP_GIB` (a fifth of RAM, 5–8 GiB,
  as Strata's app), `idle_unload_s`, engine options appended to `user_args`) goes into a copy of the
  run config, `<data>/strata/serving/strata-<id>.json` (`write_serving_config`; Strata's own launches
  do the same), which `strata serve` gets, so Strata's file stays as setup wrote it; a changed copy or
  run config (`StrataSpec::written`) restarts the server at the next run. Tuning (`tune.rs`,
  `llama_code strata tune <id> [--plan|--thorough]`): `strata tune auto <serving copy> --mode
  quick|thorough --use coding --status-file` (status line from the file, Stop = SIGINT, which keeps
  the settings); it saves a preset Strata's server applies at every start of the same choices.
  `--plan` says when a model needs none (Inkling-2-Mini); its `budget_minutes` is shown (its own
  estimate said 2 minutes for a 15-minute Qwen3.6 tune). Runs are refused while a tune or set-up
  runs. `llama_code strata setup <id> --context N --vision V …` sets a model up again by hand.
- `src/models/`: Hugging Face search/downloads, GGUF metadata. A model used for the first time
  (`Config::set_up_selected_model`) copies the server settings of a model already set up with
  the same base model (`download::same_base_model`: same `gguf::ModelShape` and size within 5%,
  e.g. an abliterated copy); `ModelSettings::settings_from` names it in Settings. Without them
  a fixed context that doesn't fit makes `--fit` move layers to the CPU (Qwen3.8 27B: 9 tok/s
  instead of 100). `hf::search` asks the Hub for the GGUF summary too (parameters, context);
  `download::leftovers` (unfinished `.part` downloads, projectors with no model left),
  `delete_plan`/`delete_files` (a model's shards and its unused projector, then the empty
  folder; refused outside the app's models folder), `fit` (GPU / partly on CPU / too large).
  Qwen4 (unsloth/Qwen4-35B-A3B-GGUF, arch `qwen4exp`): each quant's second file holds only the
  20B-value n-gram table (`per_layer_token_embd`, "engram"), which llama.cpp reads from disk as
  tokens need it (`--lazy-mode auto`, tables over 4 GiB, needs mmap): `hf::repo_files` reads the
  last file's header of split variants (`gguf::holds_only_per_layer_table`, 64 KiB range) and
  counts it as `Variant::on_disk`, left out of the fit; `mtp-*.gguf` (an MTP head alone; the
  quants carry it) is no model; its projector is taken in BF16 (`download::prefers_bf16_projector`);
  shard numbers are dropped from displayed names (`composer::split_quant`).
  Qwen4 UD-Q8_K_XL speed on the user's PC (measured 2026-12-06; 16 GB card, PCIe 3.0 host, Ryzen
  5700X3D, DDR4): `--fit` keeps ~6 of 40 layers' experts on the GPU, generation is ~30 tok/s
  (14 ms CPU experts + 19 ms GPU and handoffs per token; threads, `--poll`, pinning and
  `--load-mode none` change nothing, Q8_0 has no x86 repack). Prompt chunks of ≥ 32 tokens
  (llama.cpp's default) copy the RAM experts to the GPU (~11 GB/s): a fixed ~1–2.5 s per chunk, so
  the CPU is faster below ~384 tokens (48 tokens: 47 → 111 tok/s), hence
  `GGML_OP_OFFLOAD_MIN_BATCH=384` in its extra arguments (86% of its agent steps read < 384 new
  tokens). f16 KV beats q8_0 past ~40k tokens (100k: 26.4 → 28.3 tok/s; −2.5% when short). MTP: 3
  drafts (llama.cpp's default) is slower than none, 2 is +10% on real agent runs (`llama_code run`,
  thinking included: 29.5 → 32.5 tok/s, 64% of drafts accepted); a step costs ~71 ms vs 33 ms a
  token, so it pays only above ~2.1 tokens a step. The MTP head's BF16 experts sit in RAM, so the
  app's `--spec-draft-n-ubatch 64` makes the head re-read prompts in 64-token chunks (8k prompt
  ~850 tok/s); 4096 slows generation. Its settings now: `GGML_OP_OFFLOAD_MIN_BATCH=384 -b 4096 -ub
  4096 --spec-draft-n-max 2 --spec-draft-n-ubatch 2048`, MTP on, f16 KV (long prompts ~1110 tok/s;
  `-ub 8192` costs −7% generation).
- `src/ui/`: `mod.rs` (launch, root `App`), `state.rs` (signals), `actions.rs` (sending, runs,
  wake-ups, rewind/edit; one run at a time in the whole app (`AppState::live`, the server has one
  slot), but any session can be opened meanwhile: the running session's state is parked
  (`AppState::parked`) and the run writes through `actions::Live` wherever it is; sessions shown
  meanwhile are read-only (`read_only`) and keep their own composer draft; `unload_model`, the
  titlebar ⋯ menu's "Unload model": stops llama-server when it is loaded and no run uses it;
  the error a run ends with is kept in `Session::error` (saved, shown again after switching
  sessions or restarting) and the error line's Retry (`actions::retry`) runs the agent again
  when `Session::can_retry`), `models/` (Models page: `local.rs` disk use, models (⋯ menu:
  delete), unused files; `huggingface.rs` trending/search with `hf::RepoSort`, a repo's
  quantizations with fit and download; `openrouter.rs` the key, the menu's models
  (`OpenRouterSettings::remember`/`forget`), the list in columns, 50 rows at a time), `blocks.rs` (messages → transcript blocks and tool-group summaries; pure,
  unit-tested), `transcript.rs`, `composer.rs`, `panes/` (info, diff, terminal, files, tasks),
  `automation.rs` (test bridge; `/renders` counts renders of views that call `count_render`).
  Folders like Claude's: each sidebar project header has a + (`.group-add`, shown while that
  header is hovered) for a new session there; a new session's folder under the composer is
  `composer::FolderMenu` (search over the recent folders or a typed path (`folder_choices`),
  "No folder", "Open folder…", and in a git repository the branch: `diff::git_branches`, picking
  one runs `git switch` (`diff::git_switch`; git's refusal goes to the error line), not while a
  run works in that folder). Submenus (`.menu-sub`: the model menu's Effort, the folder menu's
  Branch) open to the right, to the left when the window has no room
  (`widgets::SUBMENU_SIDE_JS`), and stay 0.35 s after the pointer leaves so a diagonal move
  across other rows reaches them (hidden by visibility, not display: tests wait for
  `visibility === 'visible'`). Narrow windows: when the sidebar, the 440px main column and the
  open panes' least widths don't fit (`state::sidebar_fits`, the window's width reported by the
  page in `AppState::width`), the sidebar steps aside and its button shows it over the content
  (`sidebar_overlay`, put away when a session or page is picked); a pane and the background
  tasks that don't fit even then shrink (`.body.tight`). Styles: `assets/style.css` (palette in CSS variables at the top).
  Icons: `ui/icons.rs` (Lucide paths; `Spinner` is the clay working indicator, a 3×3 dot grid
  whose `kind` picks its motion in `style.css`: work, think, build; `.shimmer` sweeps the status
  text beside it; keep the dots' sizes whole pixels, WebKit cuts off composited layers at
  fractional ones).
- `src/pty.rs`: the Terminal pane's commands (`ui/panes/terminal.rs`) run in a pseudo-terminal
  (a new session with the pty as controlling terminal, `TERM=xterm-256color`, pagers left as
  the user has them), so prompts, `sudo`, REPLs and full-screen programs work there. The model's
  Bash commands get no input unless it sets `interactive`: then `pty::spawn(.., model)` runs it
  (task keyed by its id, listed like a background task with an "interactive" tag, pagers off) and
  `bash::answer` returns when it ends or `Pty::settle` sees it wait: terminal out of line mode
  (reads keys), echo off (a password: in the app (`ToolContext::user_types_secrets`) the call
  holds and `ui/secret.rs` shows the password card, whose input goes straight to the command
  (`Pty::send_secret`), never to the model or the session; Skip tells the model), or a process of its
  session blocked in `read` on the pty (`/proc/<pid>/syscall`); else after 15 s quiet or the
  timeout. `Pty::report` gives the lines since the model's last look (the cursor's line again).
  TaskInput (`bash::task_input`, keys by name in `pty::named_key`) types and waits the same way;
  it asks like a command except in Bypass (the card shows the question and what is typed). A
  `vt100` parser keeps the screen (answers cursor-position and
  device-attribute queries itself); the pane draws `Pty::view` (rows keyed by line number,
  redrawn at most every 8 ms through `pty::subscribe`) and sends keys (`terminal::key_bytes`,
  xterm encoding; Ctrl+C is `^C` to the program, the Interrupt button kills). Pastes and
  composed characters reach the hidden `#term-keys` textarea and come back through `TERM_JS`,
  which also reports the pane's size in cells (`pty::set_size`, SIGWINCH). Each screen starts
  with a hidden row standing for the command line (dropped unless written to).
- `src/scratch.rs`: the scratchpad, a folder per session (`<sessions>/scratch/<id>`) for the
  model's temporary files. The system prompt names it; Write/Edit inside it run without asking
  in every mode (`permissions::decide_call`; `contains` refuses `..` and resolves symlinks);
  created at run start, deleted with the session (not on a rewind to empty), scratchpads of
  missing sessions pruned at launch; `llama_code run` uses a temp folder instead. A session with
  "No folder" works in its own scratchpad (`scratch::is_no_folder`, `actions::empty_session`,
  made at once): the sidebar groups them under "No folder", the system prompt says so, its files
  get file history, a fork copies it (`scratch::copy`), and it never enters the recent folders.
- Subagents: the Agent tool (`tools/subagent.rs`: kinds `explore` (read-only, 4k thinking budget per
  step) and `general`, refusals, brief, report) runs a child `AgentRun` (`agent/subagent.rs`, role
  `Role::Sub`) in the same server slot, with the main run's system prompt, tools and effort unchanged
  so llama-server reuses the cached start; tools it may not use are refused, not removed. Its events
  reach the UI as `AgentEvent::Subagent` (`RunState::subagents`, row in `ui/subagent.rs`); permission
  requests go up unchanged. The result's `Display::Subagent` keeps its conversation (rewind, ledger
  and the Diff pane look inside). llama-server's RAM prompt cache keeps the main conversation while a
  subagent runs: `server::cache_ram_mib` passes `--cache-ram` = a third of RAM (8–32 GiB), because
  on hybrid models a saved state is mostly context checkpoints (~155 MiB each, up to 32; ~7.5 GiB for
  a long conversation), more than llama.cpp's 8 GiB default holds next to a subagent's.
- `src/file_history.rs`: a copy of each file before a Write/Edit changes it (`ToolOutput::backup`,
  copies in `<sessions>/file-history/<id>`, scratchpad skipped), so "Rewind to here" and Edit can
  restore files (`actions::rewind(.., restore)`, asked in `transcript::UserBubble` only when files
  differ); deleted with the session, copied on fork, pruned at launch. Shell changes aren't covered.
- Always-allow rules for commands, sites and web searches are saved per project folder
  (`Config::allowed`, `permissions::kept_per_project`; Settings → Permissions removes them);
  "Allow all edits" stays in the session (`Session::always_allow`).
- Image generation needs NVIDIA (PyTorch's CUDA build): without an NVIDIA card Settings → Images says so
  and its switch is disabled.
- `src/doctor.rs`: requirements (`checks`: Needed / for source builds / Optional), distro from
  os-release and per-distro package names (`packages`, `install_command`); `llama_code doctor` and
  Settings → System (`settings::SystemSection`).
- Packaging: `[package.metadata.deb]`/`[package.metadata.generate-rpm]` in Cargo.toml,
  `packaging/` (the packages' `llama-code.desktop`, kept equal to `install::desktop_entry` by a test;
  `smoke.sh`: doctor + the window on Xvfb via the automation bridge), `.github/workflows/release.yml`
  (build on ubuntu:22.04 → glibc 2.35, smoke on Ubuntu/Debian/Fedora/openSUSE/Arch containers, GitHub
  release on `v*` tags; `.rpm` requirements from `packaging/rpm-requires.sh`, the binary's own NEEDED
  sonames; the tarball carries the launcher and icons). AUR: `packaging/aur/llama-code-bin` (release
  tarball, `openssl-3`) and `llama-code-git` (builds main with Arch's Rust and OpenSSL 4); the `aur` job
  builds both with makepkg on Arch, installs and smoke-tests them, and a release attaches the `-bin`
  PKGBUILD/.SRCINFO with its checksum. Pushing to the AUR needs the user's account (packaging/README.md). `install` does nothing for the packaged `/usr/bin/llama-code`. No libxdo: `.cargo/config.toml`
  overrides libxdo-sys's link step and `src/xdo_stub.rs` defines the three symbols muda names (menu items the
  app never has); `libxdo.so.3` is gone from Arch and Fedora. OpenSSL 3 stays (dioxus's tungstenite with
  native-tls; Arch: `openssl-3`).
- `src/install.rs` (install/uninstall launcher and icons), `src/single.rs` (single instance socket),
  `src/cli.rs` (`llama_code run|serve|build|download|install|doctor|...`; `serve` runs llama-server
  with the app's arguments, `server::command`).

## Commands

```bash
cargo build
cargo clippy --all-targets          # keep at zero warnings
cargo test                          # unit tests (fast)
cargo test --test gui -- --ignored --test-threads=4 --skip update_llama_cpp   # GUI suite, ~3 min
cargo test --test gui -- --ignored <name>                                      # one GUI test
cargo build --release && ./target/release/llama_code install                   # update the user's installed app
```

Before committing: clippy clean and unit tests pass. Run the full GUI suite only when necessary:
changes to the UI, the agent loop, servers or other behavior the GUI tests cover (wording-only
changes, e.g. prompt text, don't need it; run the affected GUI tests instead when there are any).
After any GUI tests, `pgrep -c llama-server` prints 0 (no stray servers). After a finished feature: commit and push to `main`, then
reinstall the release build so the KDE menu launcher runs the new version.

## Testing rules

- Verify UI work in the real app, not just unit tests. GUI tests (`tests/gui.rs`) run the app on a
  private Xvfb display with openbox, drive it with `xdotool`, and read state through the automation
  bridge (`LLAMA_CODE_AUTOMATION_PORT`). Each test gets temp config, sessions and project dirs.
- Testing on the user's real desktop is allowed (the user said so on 2026-12-03): opening the app's
  windows there and sending input, e.g. to check what only native Wayland, KWin or the real GPU shows.
  Use throwaway `LLAMA_CODE_CONFIG_DIR`/`DATA_DIR`/`SESSIONS_DIR` so the user's own settings and
  sessions stay as they are, and close what you opened. The GUI suite itself stays on Xvfb. Never run
  a nested compositor or desktop component (e.g. `kwin_wayland --virtual`) on the user's session
  D-Bus or `~/.config`: one did once and disabled all of the user's KWin shortcuts until they logged
  out. If one is really needed, use `dbus-run-session` and separate `XDG_CONFIG_HOME`/`XDG_RUNTIME_DIR`.
- The app is a webview inside the binary, so the global "test web UIs in a CDP Chrome" rule doesn't
  apply; use the Xvfb harness.
- Look at the screenshots: `h.screenshot("name")` writes `target/tmp/gui-shots/<test>-<name>.png`,
  and failing waits save `<test>-fail-*.png`. Read them to check the layout, not only the asserts.
- Tests that need a model use `LLAMA_CODE_TEST_MODEL`, else the smallest Qwen3.8 27B download
  (IQ3_S with an MTP head; thinking + vision). Its test settings (`model_section`): 16k context,
  q8_0 KV, the projector on the GPU (~15 of 16 GB), low effort (the
  template's default, xhigh, thinks at length; `Opts::effort` overrides per test).
- Model tests (`Opts::model()`) share one llama-server: `llama_code serve` started by the harness
  on first use, which the apps reach through `LLAMA_CODE_SERVER_URL`. A GPU lock serializes
  them; tests that don't run a model go in parallel. `Server::Own` makes the app start its own
  real server (stops the shared one: two copies don't fit in VRAM). Server flags are checked
  with the fake server (`fake_server_env`) and validated with the real binary's `--version`.
  `serve_chat` scripts the chat API without a model (`sse`, `sse_events`; `sse_pause` holds the
  rest of a reply back, to look at the app mid-stream).
  The shared server's log is `target/tmp/gui-shared-server/server.log`; each test prints
  `[name] took Ns` (its own time; the runner's includes waiting for the GPU) with `--nocapture`.
  `LLAMA_CODE_GUI_TRACE=1` also prints when each wait ended and any bridge or xdotool call over
  0.5 s. (`xdotool mousemove --sync` to where the pointer already is hangs for 15 s; `move_to`
  skips it.)
- Wait for state with `wait_js` rather than sleeping: it polls every 40 ms at first. Type only
  into inputs that have focus (e.g. `term_type` waits for the terminal prompt).
- Add or update a GUI test for every user-visible change; add unit tests for pure logic.
- WebFetch's browser things live under `<data>/browser`, Chrome's native host manifests in
  its `NativeMessagingHosts` folder, the host's socket in `$XDG_RUNTIME_DIR/llama_code`. GUI
  tests move all of them (`LLAMA_CODE_BROWSER_DIR`, `LLAMA_CODE_NATIVE_HOSTS_DIR`,
  `LLAMA_CODE_CHROME_SOCKET`, and `LLAMA_CODE_CHROME_USER_DATA` for a Chrome the app starts;
  see `Harness::web_env`, and run the CLI with `Harness::cli` for the test's display) and use `web_browser = "separate"`, so no
  test touches the user's Chrome. Branded Chrome ignores `--load-extension`, and an extension
  loaded with DevTools' `Extensions.loadUnpacked` is gone after `chrome.runtime.reload()` or a
  restart, unlike a real "Load unpacked" one. For a lasting install like the user's, write the
  extension's entry into a throwaway profile's `Default/Preferences` before Chrome first runs
  (`seed_extension` in the tests; Linux doesn't enforce the entry's MAC). Unix socket paths must stay under ~108 bytes. Bot checks on real sites also judge this IP: many test visits in a row get it
  flagged for a while (Zillow, Glassdoor, Google), so compare setups on the same run.
- Image generation tests: `fake_comfy` (HTTP + websocket stand-in, `LLAMA_CODE_COMFY_URL`)
  with `serve_chat_vision`; the install test uses a local git repo (`LLAMA_CODE_COMFY_REPO`),
  `LLAMA_CODE_COMFY_TORCH=skip`, a stand-in Hub (`LLAMA_CODE_HF_URL`) and its own
  `LLAMA_CODE_COMFY_DIR`. The `generate_image_real_*` tests run the real model and ComfyUI
  (size given, default 2 MP, two in a row, Stop then continue), only with
  `LLAMA_CODE_TEST_COMFY=1` (after `llama_code comfy install`); run them with
  `--test-threads=1 --nocapture` and look at the PNGs they print.
- Strata tests: every test's app and CLI get their own `LLAMA_CODE_STRATA_DIR`
  (`Harness::strata_dir`), never the user's install. `strata_install_update_and_remove` serves a
  stand-in release (`LLAMA_CODE_STRATA_RELEASE_URL`, `serve_files`) with a fake Control
  (`FAKE_STRATA`, a shell script that logs each call and its environment);
  `strata_models_tab` installs a fake bundle directly (`install_fake_strata`: the launcher, the
  system Python, `FAKE_STRATA_MCP`, `FAKE_STRATA_SETUP` and `FAKE_STRATA_SERVE`, which streams
  scripted replies and logs requests and what each start added) and `FAKE_STRATA_TUNE`;
  `strata_run`, `strata_pauses_for_images` and `strata_model_settings` use `strata_model_setup`
  (Inkling-2-Mini SQ-15 chosen, a Qwen3.8-Flash-Next Q2_0 beside it). `strata_install_real` installs the real release (about 700 MB) and reads
  its catalog only with `LLAMA_CODE_TEST_STRATA=1`; `strata_and_llama_take_turns_real` runs a
  real Strata model, the local test model, then Strata again, only with
  `LLAMA_CODE_TEST_STRATA_DIR` (an app Strata folder with the model installed;
  `LLAMA_CODE_TEST_STRATA_MODELS` its model folder). Make one apart from the user's install, e.g.
  `LLAMA_CODE_STRATA_DIR=$PWD/target/tmp/strata-dev/strata LLAMA_CODE_CONFIG_DIR=… LLAMA_CODE_DATA_DIR=…
  llama_code strata install`, then `strata folder …/models` and `strata download inkling-2-mini SQ-15`
  (15 GB; Qwen3.6-35B-A3B UD-Q4_K_XL, 23 GB, also exercises tuning and Strata's Qwen engine). The
  user's own Strata (in their app, models on the 2 TB SSD) has Inkling-2-Mini SQ-15.
- Other desktops and browsers: `settings_for_other_desktops_and_browsers` (`LLAMA_CODE_WINDOW_HIDING=no`,
  a stand-in root with a Flatpak Chrome and no Chrome on PATH, compatible drawing).
- Second tries: `web_tools_try_again_where_the_first_answer_misled` (a quoted search retried without
  quotes, a menus-only page sent to Chrome, a GitHub 404 answered by a stand-in API at
  `LLAMA_CODE_GITHUB_API_URL`/`LLAMA_CODE_GITHUB_RAW_URL`; `Harness::web_env` points the API at a closed
  port so no test asks GitHub); `web_search_in_your_chrome` checks Google's "About 0 results" page;
  `web_fetch_maps_long_pages_and_names_missing_ones` (a cut page's outline, then a read from a section's
  offset; a page that refuses the plain request and then answers Chrome 404).
- Web fallbacks: `web_search_without_chrome_asks_other_engines` (stand-in Yahoo/Bing/DuckDuckGo pages)
  and `web_fetch_without_a_browser_poses_as_a_link_preview` (a site that only serves Slackbot). Real
  engines and bot-protected sites judge this IP: DuckDuckGo answered every query with a CAPTCHA after
  a few dozen, and Google's widget rate-limited after ~150.
- llama.cpp downloads: `llama_cpp_official_build_from_banner` and `official_rocm_build_falls_back_to_vulkan`
  serve a stand-in release list and small archives with `fake_llama_server` (`--version`, `--list-devices`) (`serve_files`, `LLAMA_CODE_LLAMA_RELEASES_URL`) with `LLAMA_CODE_GPU` set; never the real
  GitHub list in tests (`source_build_names_missing_tools` points it at a closed port).
- Dev aids: `LLAMA_CODE_WEB_TRACE=1` (how each Chrome page load went), `LLAMA_CODE_AUTOPROMPT`, `LLAMA_CODE_PANE=info|diff|terminal|files|none` (the pane at launch; Session details when unset, `none` in the GUI tests),
  `LLAMA_CODE_EXPAND_TOOLS=1`, `LLAMA_CODE_COMPACT_AT=0.5` (compact earlier),
  `LLAMA_CODE_SERVER_URL` (use a running llama-server, e.g. from `llama_code serve --port N`,
  instead of starting one); data/config/sessions dirs can be overridden with
  `LLAMA_CODE_DATA_DIR`, `LLAMA_CODE_CONFIG_DIR`, `LLAMA_CODE_SESSIONS_DIR`.

## Dioxus / webview gotchas

- `spawn` belongs to the component whose handler called it and dies when that component
  unmounts (e.g. opening the Models page unmounts the chat). Long work started from UI
  actions (runs, downloads, builds, terminal commands) uses `spawn_forever`.
- Keep per-token updates out of broad signals: streamed text goes to `AppState::stream`
  (read only by `Streaming`); views that just need "is a run active" read the `running` memo.

- Text inputs are uncontrolled: update a signal in `oninput`, set the DOM value with
  `widgets::set_input_value`. Binding `value:` to a signal drops keystrokes when typing fast.
- `document::eval` that must return a value: send it over the channel and wait for an ack (see
  `automation::eval_value`); otherwise the evaluator can be dropped before the result arrives.
- After an action that re-renders, focus targets may not exist yet; focus with a short
  `setTimeout` in JS.
- `-apple-system` in the stylesheet matches `document.body.textContent` searches; scope text
  checks in tests to the element you mean (e.g. `.transcript`).

## Rendering and frame rate (Wayland, NVIDIA, 4K at 120 Hz)

- On a Wayland desktop the app draws natively on Wayland with WebKit's GPU buffers
  (`ui/frameclock.rs::choose_backend`; Dioxus's default of XWayland with GPU buffers off
  paints every 4K frame on the CPU, ~30 fps). Debian's WebKitGTK disables GPU buffers on
  NVIDIA (`disable-nvidia-dmabuf.patch`); `WEBKIT_FORCE_DMABUF_RENDERER=1` turns them back
  on. `LLAMA_CODE_LEGACY_DISPLAY=1`, Settings → General → Compatible drawing (`Config::compatible_display`)
  and `llama-code --compatible-display` (the launcher's "Llama Code (compatible drawing)" action, for a
  blank window) restore the old path. GUI tests run on X11 (old path).
- 120 Hz needs three pieces: `ui/vblank.rs` exports `drmWaitVBlank` (link flag in `build.rs`)
  because NVIDIA can't wait for vblanks and WebKit then falls back to a 60 Hz timer;
  `frameclock.rs` paces GTK's EGL painting with Wayland frame callbacks (GTK 3 does none
  for GL windows: 60 Hz grid, or 400+ fps of 4K frames during CSS animations without the
  hold); the vblank clock ticks just after each frame callback.
- Measure on screen, not in the page: `ui/presentation.rs` binds `wp_presentation`, and
  the automation bridge's `POST /present` returns when each frame reached the screen.
  A steady 120 fps is one new frame per vblank (8.34 ms apart). Don't measure with
  `WAYLAND_DEBUG` on: the logging itself makes frames miss vblanks.
- `webkit://gpu` (open it in a WebKitGTK window, e.g. via python3-gi) shows the buffer
  mode (`Supported buffers: Hardware`) and the vblank source.
- Every frame of the 4K window costs a local model GPU time: WebKit queues the whole view
  on each frame (`gtk_widget_queue_draw`, never a region), and GTK 3 swaps without damage
  on NVIDIA anyway (it looks only for `EGL_EXT_swap_buffers_with_damage`; NVIDIA lists the
  KHR name), so GTK and KWin recomposite the whole window. Before 2026-12-06 a streaming
  reply (25 text updates/s, spinners at 120 fps) took Qwen4 from 33.7 to 29.6 tok/s; nice 19
  changed nothing, a minimized or small window did. So while a local model answers
  (`client::local_model_busy`: llama-server or Strata requests in flight), `frameclock`
  paints at most 6 fps (`BUSY_FPS`, `LLAMA_CODE_BUSY_FPS`, 0 = off) unless the user gave
  input in the last second (`watch_input`, GDK's event handler), and streamed text is pushed
  every 160 ms (`actions::stream_flush`, `LLAMA_CODE_STREAM_FLUSH_MS`): 33.7 tok/s while
  streaming. Measure it by timing llama-server directly (fixed prompt, temperature 0) while
  the app, visible on the real desktop, streams from a stand-in server
  (`LLAMA_CODE_SERVER_URL`); a window behind another one draws nothing and proves nothing.

## Design

- Match the Claude Code desktop app (the user sends screenshots as the reference): dark palette,
  muted gray secondary text, clay accent, thin borders, hover-revealed actions with tooltips.
  Keep the app's own name and llama logo; no Claude branding.
- UI wording follows Claude Code too, e.g. tool-group lines like "Ran 2 commands, read notes.txt"
  and tooltips like "Rewind to here".
- Sizes and colors come from measuring Claude's desktop app on the user's desktop (4K at scale 2,
  so CSS px = screenshot px / 2), next to a dev build run there with throwaway
  `LLAMA_CODE_CONFIG_DIR`/`DATA_DIR`/`SESSIONS_DIR` and the automation bridge (POST the stylesheet
  to `/eval` to try CSS without rebuilding): `spectacle -b -n -f -o shot.png` takes a screenshot
  without asking, and `/dev/uinput` is writable by the user for clicks. The values: 45px title
  bar, 288px sidebar with 32px rows of 14px text, a 736px column (text 15px/1.4, replies wrap at
  672px), a 768x44 composer, 320px info pane, menus `#333333` with 28px rows; permission,
  question and plan cards 482px (plans 542px) at the column's left with the question in a
  `#2a2a2a` band and 28px buttons, gray then the main one white at the right; Settings
  1024x800 with 28px controls (the variables marked "measured on Claude's desktop app" in
  `style.css`). Reference screenshots the user took are in `~/Pictures/claude-ref/`.

## User preferences

- Use a `pkexec` popup when something needs root.
- Never put the user's personal data (name, email, paths with their name) into requests to
  external services.
- Explain results in plain language; say what was verified and what wasn't.
