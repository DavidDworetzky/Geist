# Local image and video generation

Open **Settings → Models and Providers**, expand **Files and sources**, and download the desired bundles. Each button requests an optional runtime, encoder and model components. Select the default for each type and save. **Off** is the initial setting. The separate online image tool requires an explicit selection and provider credentials.

**Image** and **Video** in chat run locally, even without a text model. You can opt into an installed model for one request. **Advanced → Reset preset** restores that model's settings while keeping your prompt. Describe both the subject and motion for Wan.

| Model | Starting settings | One-request controls |
| --- | --- | --- |
| FLUX.2 Klein 4B | 1024×1024, 4 steps, Euler | Size, steps, sampler, seed |
| Wan 2.1 T2V 1.3B | 832×480, 81 frames at 16 fps, 28 steps, DPM++ 2M, simple schedule, guidance 4, flow shift 5, negative prompt | Size, duration, steps, sampler, schedule, guidance, flow shift, negative prompt, seed |

Both chat tools use the same profiles as the composer. Ask for “a three-second video of waves breaking, seed 42” to change just the duration and seed. Omitted fields use the preset. A blank negative prompt clears Wan's default. An omitted seed produces a new random seed. The saved recipe includes the actual seed. The same seed can give different results on different hardware or runtime versions.

Local and online tool-capable text models can request a local render when the corresponding model is installed, selected and allowed. Review the resolved arguments when approval is requested. Online chat providers still receive the conversation and their tool calls. Direct creation stores a generic chat entry and keeps the recipe in the media database. Local failures never trigger online generation.

## Lifecycle and storage

- The turn ends with a live card when the job is accepted. One render runs at a time, with up to eight pending jobs including the active render. Cancel from chat or **Media**.
- The worker waits for active local turns. It preserves the resident text model on a single NVIDIA GPU with at least 16 GiB still free. Otherwise it releases the idle model and allows a reload on the next local turn after rendering. Online chat can continue.
- The device gallery keeps results, prompts and settings after chat deletion. Download a PNG, MP4 or WebM or regenerate into a new chat. Deleting a gallery entry removes the local recipe and files. Existing chat messages and exported copies remain.
- Model files, render outputs and temporary frames use the media folder under the Geist data directory. Treat it as private. Recipe columns use Geist's database encryption settings. Media files are ordinary files on disk.
- Removing weights leaves generated work and shared runtime archives in place. **Verify and repair** checks the pinned digests. Interrupted downloads can resume. Keep an extra 5 GiB free for processing.

## Native runtime

Geist verifies SHA-256 digests from `app/services/media_pins.py` before using the downloaded components and caches the verified file signatures and private stable-diffusion.cpp CLI / FFmpeg runtime under the media directory. Each render runs in a fresh temporary working directory using argument arrays, temporary prompt files and a restricted environment. It does not start a generation server.

The three targets are Windows x64 with NVIDIA CUDA 12, Linux x64 with NVIDIA Vulkan (Ubuntu 24.04 build), and Apple Silicon with Metal. The runtime checks for a matching device before downloading weights and again before rendering. A working CUDA installation alone is insufficient for the Linux build. A CPU-only WSL Vulkan environment cannot run the supported generation path.

The Windows default video workload approaches the capacity of a 16 GiB laptop GPU. Shorten the clip if memory is limited. Full Linux GPU, Apple Silicon and lower-memory hardware still need qualification.
