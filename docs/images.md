# Making images

With Settings → **Images** → **Image generation** on, the model gets a `GenerateImage`
tool that makes images with MOSS-Image through a ComfyUI of the app's own. It never uses a
ComfyUI installed elsewhere.

It needs an NVIDIA graphics card: the ComfyUI runs PyTorch's CUDA build. Without one,
Settings → Images says so and the switch stays off.

Turning it on installs ComfyUI with PyTorch for your driver's CUDA version (about 8 GB, in
a virtual environment made with `uv` when found, else `python3 -m venv`) and downloads
MOSS-Image SFT int8 (about 15 GB). Settings → Images shows the progress and the setup log.

## How a picture is made

The GPU can't hold the language model and the image model at once, so:

1. llama-server (or Strata) is paused to free the GPU; llama-server saves its cached
   conversation to disk first. The sidebar shows it as paused.
2. ComfyUI starts, makes the image, and stops.
3. The server comes back, and llama-server restores the cached conversation.

The image is saved where the model asked, or in the session's scratchpad, and models that
read images get to see it. Without a size, the model is told to pick about 2 megapixels in
a shape that fits the picture.

**Quality**: **Best** uses OpenMOSS's own settings (Euler, 50 steps); **Fast** uses
ComfyUI's template (25 steps) in about half the time.

"Update ComfyUI automatically" updates it at launch and once a day, never while an image is
being made. An update that fails goes back to the previous version.

## By hand

```bash
llama-code comfy install    # or update, status
llama-code image "a red bicycle leaning on a stone wall, morning light" -o bike.png --aspect 16:9
```

`llama-code image` needs the GPU free: unload the model in the app first.
