# Models

Settings → Model → **Model source** picks where the model runs:

- **Local**: a GGUF model on this computer, run by llama.cpp's `llama-server`, which the app
  downloads or builds itself.
- **Strata**: a large mixture-of-experts model on this computer, shared between the
  graphics card, RAM and SSD.
- **OpenRouter**: models on OpenRouter's servers, paid per token (some are free).

The model menu under the message box lists the models of all three, so picking one there
also switches the source. Its **Effort** submenu sets how much the model thinks, for models
that support it.

Only one of llama-server and Strata holds the GPU at a time: starting one stops the other.
**Unload model** in the ⋯ menu stops both.

## Local models (llama.cpp)

### llama.cpp builds

Settings → llama.cpp → **Get llama.cpp** picks how the app gets `llama-server`:

- **Official build** (the default for new installs): llama.cpp's own release for the GPU it
  finds. NVIDIA cards get the CUDA build with the newest CUDA version the driver supports
  (from `nvidia-smi`; CUDA 13 builds need compute capability 7.5 or newer), with the CUDA
  runtime beside it (an update keeps the runtime when the CUDA version is the same). AMD
  cards get the ROCm build when ROCm 7's runtime is installed (the build doesn't include
  it; the app finds it in `/opt/rocm*/lib` or the system's library folders) and the card is
  one ROCm knows (its gfx target, from the kernel's KFD topology), else the Vulkan build;
  Intel cards get the Vulkan build; otherwise the CPU build. Each download is checked
  against GitHub's checksum, `llama-server --version` must run, and a GPU build must list
  its card in `llama-server --list-devices`; when it doesn't (a ROCm version that doesn't
  match, a card the build wasn't made for), the next build is tried: ROCm, then Vulkan,
  then the CPU.
- **Build from source**: a llama.cpp checkout, built from `master` for the GPU it finds:
  CUDA (the architecture comes from `nvidia-smi`), ROCm (HIP, for the AMD card's gfx
  targets, with ROCm's `hipconfig`), Vulkan (its headers and `glslc`), or the CPU. It needs
  Git, CMake and a compiler; when they are missing the banner says what to install and
  offers the official build instead.

How much graphics memory there is (for the Models page's "fits") comes
from `nvidia-smi`, from amdgpu's sysfs files, or else from the installed llama-server's
`--list-devices`, which answers for any backend (Intel cards through Vulkan). An official
Vulkan build on an NVIDIA card runs at about two thirds of the CUDA build's speed (Qwen3.8
27B on an RTX 4080 SUPER: 72–75 against 115 tokens/s), so NVIDIA cards get CUDA first.

An install that built llama.cpp before official builds existed keeps building it. At launch
the app compares the installed build with the latest (release, or commit on `master`) and
shows a banner when there is a newer one. Each build goes to its own folder and the previous
one stays as a fallback; the server restarts on the new build with the next message.
Settings → llama.cpp shows the installed and latest builds, the download or build log, and
llama-server's log (also while a model is loading).

### Getting models

**Models** (sidebar) → **On this computer**:

- your models, with a ⋯ menu: model settings, show in folder, open on Hugging Face, and
  delete (its files and a projector no other model uses). **Add vision** downloads the
  projector of a model that has one on the Hub;
- GGUFs already in the Hugging Face and llama.cpp caches;
- unfinished downloads and unused projectors, to clean up;
- Hugging Face: trending models and search. A repository lists its quantizations with
  their size and whether each fits the GPU, partly spills to the CPU, or is too large.

Downloads resume after a stop, are checked against the Hub's SHA-256, and handle split
GGUFs.

![The Models page](screenshots/models.png)

### Settings per model

Settings → **Model** (each model keeps its own):

- **Context size**: 64k by default. 0 lets llama.cpp pick the largest context that fits in
  VRAM next to the weights (at least 16k); the context ring then shows last time's size
  until the model loads.
- **KV cache type** (f16 or q8_0), **GPU layers**, **extra llama-server arguments**.
- **Multi-token prediction**: GGUFs with an MTP head (e.g. Qwen3.8) draft tokens with it,
  on by default. The session details pane shows how many drafted tokens were accepted.
- **Image input**: the vision projector on or off, on the GPU or the CPU, and the image
  token budget.

A model used for the first time starts from the settings of a model already set up with the
same base model (same shape, size within 5%: another quantization or a fine-tune); Settings
names which.

Settings → **Sampling**: temperature, top-p, top-k, min-p, penalties, the most tokens a
reply may have (no cap by default), reasoning effort, and presets from the model's vendor
for known families. Empty fields use the GGUF's defaults.

llama-server runs with one slot and a RAM prompt cache of a third of the RAM (8–32 GiB), so
the conversation stays cached between turns and while a subagent runs.

### Using a server that is already running

`llama-code serve --port 8080` runs llama-server for the configured model with the app's
arguments. Point the app (or several) at it with
`LLAMA_CODE_SERVER_URL=http://127.0.0.1:8080`; the app's own server settings then don't
apply.

## Strata

[Strata](https://github.com/niko1221/strata) runs mixture-of-experts models too large for
the GPU, keeping the experts in RAM and on the SSD. The app installs and runs its own copy;
it never uses a Strata installed elsewhere.

1. Settings → **Strata** → **Install** (about 95 MB, plus the engine for your GPU). Choose
   the **Model folder** there: models are large, so put it on a big disk. "Update Strata
   automatically" checks Strata's signed update feed at launch and once a day.
2. **Models** → **Strata** lists what Strata offers, each marked "Fits" or "May run
   slower" on this computer. **Download** shows the plan first (disk space, license).
3. Pick the model in the model menu, or in Settings → Model with Strata as the source.

Settings → Model for a Strata model:

- **Context**, **Pictures**, and for Qwen3.8-Flash-Next models **KV format** and
  **Drafting**: changing these runs Strata's setup again (seconds), which recomputes how
  the model is split between GPU, RAM and SSD.
- **Leave RAM for my work** (keeps a fifth of the RAM, 5–8 GB, free), **Unload when idle**
  and **Engine options**: applied at each start.
- **Tune for this computer**: Strata's own tuner. Quick takes about 20 minutes, thorough up
  to 2 hours; the result applies at every later start.

Updates and **Remove Strata** wait while a run, download or tune uses Strata. Remove deletes
Strata's programs, never the models.

## OpenRouter

1. Get an API key at openrouter.ai, then paste it in Settings → Model with OpenRouter as the
   source (or set `OPENROUTER_API_KEY`). The key is stored in its own file, readable only by
   you, not in `config.toml`.
2. **Models** → **OpenRouter** lists the models that can use tools, with their context and
   price per million tokens. **Use** runs one now; **Add to menu** keeps it in the model menu.
3. **Context limit** caps how much of a model's window is used. Every step sends the whole
   conversation and is paid per token, so a smaller window compacts sooner and costs less.
