# openfal

[English](README.md) | [简体中文](README.zh-CN.md)

> **Independent project:** openfal is not affiliated with, endorsed by, or sponsored by fal.ai.

Local PyTorch inference for Qwen-Image-2.1, Wan 2.2 and MiniMax H3, with an HTTP API, a request queue, and a browser Studio. Model checkpoints stay on the Windows/Linux/macOS host running the server; clients can connect from another machine.

Qwen-Image-2.1-Turbo and MiniMax H3-Image can also use a local [NCNN Vulkan image backend](#ncnn-vulkan-image-backend).

The runtime loads supported single-file FP8/INT8 checkpoints and moves model blocks between host memory and the selected compute device. Hardware profiles guide offloading. They do not establish measured memory use, multi-GPU execution, or a performance advantage over other engines.

## Why openfal

- **fal-style local API and SDK:** Exposes fal-compatible route names, `/queue/*` submission, SSE status streaming, and a `fal_client`-style Python SDK (`openfal.subscribe`, `run`, `submit`, `upload_file`) for the supported local workflows, without claiming hosted-service catalog or feature parity.
- **Turnkey workflows without node-graph wiring:** Loads supported single-file FP8/INT8 checkpoints and installs/verifies supporting conditioning assets (encoders, VAEs, and Wan Animate's CLIP/pose/SAM2 files) behind fixed HTTP routes and Studio. You trade ComfyUI's custom node-graph composability for zero-graph setup.
- **Single CLI for detection, downloads, and serving:** Combines `openfal detect`, `autosetup`/`download`, `models`, `cleanup`, and `serve` in one tool so you do not have to assemble model weights and dependencies separately before starting the server. Unlike LLM serving engines such as vLLM (designed around continuous batching and multi-GPU tensor parallelism), openfal is a serialized local PyTorch block-offloading runner for image and video diffusion workloads.

## Implemented workflows and limits

| Workflow | Endpoint | Local model |
| --- | --- | --- |
| Text-to-image | `qwen/image-2.1/text-to-image` | Qwen-Image-2.1-Turbo |
| Reference-guided image editing | `qwen/image-2.1/edit` | Qwen-Image-2.1-Turbo |
| Text-to-video | `wan/v2.2/text-to-video` | Wan2.2-T2V-A14B |
| Image-to-video | `wan/v2.2/image-to-video` | Wan2.2-I2V-A14B |
| Text/image-to-video with audio | `minimax/h3/text-to-video`, `minimax/h3/image-to-video` | MiniMax FL2VA |
| Reference-conditioned video and editing | `minimax/h3/reference-to-video`, `minimax/h3-max/recast`, `minimax/h3-max/relight`, `minimax/h3-max/insert-video` | MiniMax Ref2VA |
| Text-to-image and image editing | `minimax/h3/text-to-image`, `minimax/h3/image-to-image` | MiniMax H3-Image |
| Character animation from a driving performance | `wan/v2.2/animate` | Wan2.2-Animate-14B |
| Character replacement in a driving scene | `wan/v2.2/recast` | Wan2.2-Animate-14B |
| Text-to-music (lyrics + music description) | `minimax/music3/text-to-music` | MiniMax Music 3 (standalone component) |

Wan Animate uses an identity image and a driving video, with local CLIP conditioning, whole-body pose detection and face-motion crops. Replacement additionally uses SAM2 video segmentation to condition the background. These are generative workflows; identity, motion and scene fidelity still require visual inspection.

The `minimax/h3-max/*` names route to the corresponding local H3 partitions. They do not download a separate H3 Max model or provide a separately implemented hosted-service feature set. Ref2VA editing is generative: it does not guarantee exact preservation of a driving video's motion, scene, identity or timing.

The API accepts common fal-style route names and request/queue conventions. Compatibility does not imply feature parity with the hosted service. Use `GET /v1/endpoints` and `/docs` for the local route inventory and schema. Some accepted compatibility fields, including safety-checker and prompt-expansion options, do not invoke equivalent hosted services. `has_nsfw_concepts` is not a moderation guarantee.

## Measured RTX 5090 Benchmarks (32 GiB)

Sequential VRAM-isolated runs on a single NVIDIA GeForce RTX 5090 (`--warmup 1 --repeats 2 --concurrency 1 --sequential-local`; `openfal` and `ComfyUI` native on Windows, `vLLM-Omni` on the same GPU under WSL2). Full methodology, cold-start/startup latencies, and raw JSON telemetry are in [docs/benchmark-rtx-5090-2026-11-18.md](docs/benchmark-rtx-5090-2026-11-18.md) and [benchmark/results/bench_NVIDIA_GeForce_RTX_5090_full_comparison.md](benchmark/results/bench_NVIDIA_GeForce_RTX_5090_full_comparison.md).

| Scenario | Workload | `openfal` Warm (Peak VRAM) | `ComfyUI` Warm (Peak VRAM) | `vLLM-Omni` Warm (Peak VRAM) |
| --- | --- | ---: | ---: | ---: |
| `qwen21_t2i` | Qwen-Image-2.1-Turbo (`1344×768`, 8 steps) | `3.98 s` (`24.7 GB`) | `5.32 s` (`16.6 GB`) | **`2.45 s`** (`24.7 GB`) |
| `minimax_h3_t2i` | MiniMax-H3-Image (`1344×768`, 6 PDD steps) | **`3.47 s`** (`26.1 GB`) | `3.83 s` (`30.8 GB`) | `65.00 s` (`16.3 GB`) |
| `wan22_i2v_14b` | Wan 2.2 A14B I2V (`848×480`, 33f @ 16 fps, 20 steps) | `109.14 s` (`19.3 GB`) | `85.87 s` (`31.3 GB`) | **`75.58 s`** (`21.2 GB`) |
| `minimax_h3_i2v` | MiniMax-H3 FL2VA I2V + 32 kHz stereo audio (`832×480`, 20 steps) | `52.78 s` (`26.4 GB`) | **`48.34 s`** (`30.9 GB`) | `116.41 s` (`14.2 GB`)\* |

\*`openfal` and `ComfyUI` generate `73` frames (`3.04 s` @ `24 fps`); `vLLM-Omni` enforces a `4 s` minimum duration and outputs `107` frames (`4.46 s`). Server startup time: `1.8 s` (`openfal`) vs `18.6 s` (`ComfyUI`) vs `53–129 s` (`vLLM-Omni`).

## Install and start on Windows

Python 3.10+ is required. On Windows and Linux NVIDIA GPUs, install a **CUDA-enabled PyTorch build first** (otherwise `pip install -e ".[inference]"` pulls CPU-only PyTorch from PyPI on Windows):

```powershell
git clone https://github.com/esokullu/openfal.git
cd openfal

# 1. Install CUDA PyTorch first (match your NVIDIA driver; cu128 supports RTX 40/50 series):
py -3.11 -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128

# 2. Install openfal and its inference dependencies:
py -3.11 -m pip install -e ".[inference]"

# 3. Check the devices PyTorch can use:
py -3.11 -c "import torch; print(torch.__version__); print(torch.cuda.is_available())"
openfal detect

# 4. Install the smallest supported image-generation setup (~16.1 GB):
openfal autosetup --tier minimal -y

# 5. Start the local API and Studio (binds 127.0.0.1 by default):
openfal serve --port 8008
```

To accept connections from another machine on your LAN, bind explicitly and protect the server with an API key (`Authorization: Key <key>`, `Authorization: Bearer <key>`, or `X-API-Key: <key>`):

```powershell
openfal serve --host 0.0.0.0 --port 8008 --api-key "your-local-secret"
```

If `openfal` is not on `PATH`, use `py -3.11 -m openfal.cli` in its place. Open `http://127.0.0.1:8008/` on the server machine for Studio, or `/docs` for the API explorer.

On Linux/macOS, use `python3 -m pip install -e ".[inference]"` and the same `openfal` commands. Device selection can fall back to MPS or CPU when CUDA is unavailable. MPS compute uses BF16 only after a capability probe succeeds, otherwise FP32. When Metal cannot store FP8 tensors, the packed weights remain on CPU and decoded compute tensors are transferred to MPS. Local Metal MPS inference has been validated on a 64 GB Apple M4 Max (`Mac16,6`, macOS 26.0.1, PyTorch 2.15.0 / Metal 4, `bfloat16` + native Metal FP8 storage) across 12 of 13 client-suite endpoints (images `66–298 s`, MiniMax FL2VA video+audio `45–53 min`, Wan 2.2 `58–105 min`, MiniMax Ref2VA `~4 h`) — see [docs/validation-macos-2026-11-19.md](docs/validation-macos-2026-11-19.md).

On Apple Silicon, CPU and MPS use the same physical memory pool: CPU offload does not provide additional RAM. On MPS, the Wan 2.2 and MiniMax-H3 runners release finished stages (text encoders, previous MoE experts, and inactive DiTs) between stages so large encoders and DiTs do not coexist in unified RAM, keeping swap flat (~4 GB) on 64 GB Macs during `FL2VA` and `Ref2VA` runs. Budget unified memory for the active stage's weights, VAEs, preprocessing models and working tensors; FP32 fallback increases that requirement, and 24/36/48 GB Macs remain untested. Wan preprocessing's ONNX Runtime 1.23.2 macOS arm64 wheel requires macOS 13 or newer. For long macOS video runs, keep the Mac on AC power with the lid open (or clamshell with an external display) and start the server with `caffeinate -dims openfal serve ...` so idle sleep does not pause Metal execution.

Follow the [Mac validation guide](docs/macos-validation.md) to capture hardware and package versions, run the automated Metal checks, and evaluate the full client suite on a local Mac server.

`autosetup` offers a preview and explicit tiers:

```powershell
openfal autosetup --dry-run
openfal autosetup --tier moderate -y
openfal autosetup --tier aggressive -y
```

Automatic setup chooses supported FP8/INT8 checkpoints and uses estimated bundle sizes to select a tier. Ensure sufficient disk space, host memory and device memory for your workload. A profile name alone does not establish that a model will fit.

## Complete setup before inference

Weights default to `./weights/MiniMax-H3`. Use the same `--weights-dir` when downloading, inspecting and serving:

```powershell
openfal download --component qwen_image_21 --quant fp8_e4m3 --weights-dir D:\openfal-weights
openfal models --weights-dir D:\openfal-weights
openfal serve --weights-dir D:\openfal-weights --port 8008
```

Setup installs checkpoints, configuration files, tokenizers and shared components. Metadata download failures fail setup. Generation requests read model assets locally and never download missing model checkpoints or metadata. Reference images, video and audio supplied as URLs still require access to those URLs.

Repair supporting assets in an older installation without downloading the DiT checkpoints again:

```powershell
openfal download --component all --runtime-assets-only
openfal models
```

The repair operation installs missing configs/tokenizers, shared Wan encoder/VAE dependencies, and Animate's CLIP/pose/SAM2 models. Missing main model weights still require a normal component download. Wan 2.2 14B needs the 16-channel `wan_2.1_vae.safetensors`; the 48-channel TI2V-5B VAE is a different architecture.

An existing Animate installation needs approximately **4.77 GB (4.44 GiB)** of additional supporting assets:

| Assets | Pinned source | Files | Size |
| --- | --- | ---: | ---: |
| CLIP vision model and processor | [Wan Animate Diffusers](https://huggingface.co/Wan-AI/Wan2.2-Animate-14B-Diffusers/tree/6f4df10861c758af86ac3c979aacc1bf5c03eff0) | 3 | 1.26 GB |
| YOLOv10m detector and ViTPose-H whole-body ONNX | [Wan Animate processing checkpoints](https://huggingface.co/Wan-AI/Wan2.2-Animate-14B/tree/cb93a225fbaf1ca100f54e79da8f994995b689b3/process_checkpoint) | 395 | 2.61 GB |
| SAM2.1 Hiera Large model and processors | [SAM2.1 Transformers checkpoint](https://huggingface.co/facebook/sam2.1-hiera-large/tree/665f8e2ad61cf5f53d65644ff27c8ee525124610) | 5 | 0.90 GB |

The packaged [asset manifest](openfal/assets/wan_animate_manifest.json) includes every pose external tensor and the expected byte size of all 403 files. Setup and runtime readiness check these files locally. Repair downloads only missing or truncated assets; it does not defer them until the first generation request. Run `openfal download --component wan22_animate --runtime-assets-only` to repair only this component.

`GET /v1/models/status` distinguishes these fields:

- `installed`: required local checkpoints and metadata are present; Animate's supporting files also match their expected sizes. This does not measure generation quality or hardware capacity.
- `missing_assets`: missing or unsupported files that prevent the asset set from being complete.
- `runtime_supported` and `runtime_unavailable_reason`: whether the component has an implemented generation path. Animate supports both animation and replacement modes.
- `weights_present`: some checkpoint files are present, including in an incomplete installation.

Structural demonstration shards do not establish inference readiness. Supported checkpoints may coexist with old unsupported files; the runtime ignores GGUF/NVFP4/W4A8 files when resolving model weights.

### Supported installer formats

Use `--quant fp8_e4m3`. Depending on the component, this selects FP8 or INT8 checkpoints from the configured Comfy-Org repositories. Recognized local single-file BF16 checkpoints remain usable where a runner supports their names and tensor layout.

INT4/NF4, GGUF, NVFP4 and W4A8 inference are not implemented. Explicit installs of these formats fail before downloads. `--source official-bf16` and `--quant bf16` also fail before downloading: the Python runners do not consume the official repository shard layouts or the experimental packer's representation of them.

`--pack-only` is an experimental local quantization tool. Its output is not a substitute for runtime checkpoints. A custom `--repo-id` must contain the supported filenames and tensor layout; it does not convert an arbitrary repository into a supported model.

### Components and bundles

Sizes below are approximate download sizes for the supported FP8/INT8 selection, not measured runtime memory requirements.

| Bundle | Contents | Approximate size |
| --- | --- | ---: |
| `qwen_image_21` | Qwen Turbo DiT, Qwen3-VL-8B encoder and image VAE | 16.1 GB |
| `wan22_animate` | Animate DiT and conditioning/preprocessing assets, with shared Wan dependencies | 21.7 GB |
| `alibaba-only` | Wan T2V, I2V, Animate assets and Qwen Image, with shared encoders/VAEs | 98.6 GB |
| `minimax-omni-compact` | Ref2VA and shared Qwen3-VL-32B/video/audio VAEs | 48.0 GB |
| `minimax-sulphur` | Sulphur-3 FL2VA fine-tune and shared Qwen3-VL-32B/video/audio VAEs | 49.4 GB |
| `minimax-only` | FL2VA, Ref2VA, H3-Image and shared components | 88.1 GB |
| `music-only` | MiniMax Music 3 text-to-music (flow transformer, language models, Flow-VAE decoder) | 11.9 GB |
| `all` | Both video/image model families; MiniMax Music 3 is opt-in and is never included | 186.7 GB |

The compact MiniMax bundle supplies Ref2VA; it does not contain the dedicated FL2VA or H3-Image checkpoints.
MiniMax Music 3 is a separate component: it shares no checkpoint, config folder or bundle with the MiniMax-H3
video/image pack, so `minimax-only`, `minimax-omni-compact` and `all` do not download it.

```powershell
openfal download --component alibaba-only --quant fp8_e4m3
openfal download --component minimax-only --quant fp8_e4m3
openfal download --component minimax-omni-compact --quant fp8_e4m3
openfal download --component minimax-sulphur --quant fp8_e4m3
openfal download --component music-only --quant fp8_e4m3
openfal download --component all --quant fp8_e4m3
```

Individual IDs are `wan22_t2v_moe`, `wan22_i2v_moe`, `wan22_animate`, `qwen_image_21`, `fl2va`, `ref2va`, `h3-image`, `qwen3_vl`, `vae`, `sulphur3`, and `minimax_music3`. Individual MiniMax DiT installs include their shared encoder/decoder dependencies. Wan components share their UMT5 encoder and compatible VAE.

Sulphur-3 (`SulphurAI/Sulphur-3`) is an uncensored MiniMax-H3 FL2VA fine-tune, so it reuses the MiniMax-H3 encoder, VAEs, scheduler and routes. Install it with `openfal download --component sulphur3 --quant fp8_e4m3` (or the `minimax-sulphur` bundle). Once `weights/MiniMax-H3/Sulphur-3/` holds a supported checkpoint, it takes the place of the stock FL2VA DiT for the `minimax/h3/text-to-video` and `minimax/h3/image-to-video` routes; with no Sulphur-3 files the original FL2VA checkpoint is used. Install the quantized `quantized/s3_raw_int8.safetensors` (INT8, ~21 GB). The repo's W4A8 file follows the project-wide rule that W4A8, GGUF and NVFP4 are not run, and its unquantized `s3.safetensors` is a single-file BF16 checkpoint you can place by hand rather than download.

Completed Hugging Face downloads are reused where their local metadata permits. Interrupted downloads can be resumed by rerunning the same command. Inspect before removing files:

```powershell
openfal cleanup --dry-run
openfal cleanup
```

## NCNN Vulkan image backend

Start the server with `--image-backend ncnn-vulkan` to run the existing Qwen and H3 text-to-image and edit routes through the upstream Vulkan executables. The default image backend is PyTorch. Video routes continue to use the video runners. Each Vulkan invocation loads the selected model for one output image.

Install the executable for each image family you want to use. The Windows CLI integrations target [h3image-ncnn-vulkan 20261118](https://github.com/nihui/h3image-ncnn-vulkan/releases/tag/20261118) and [qwenimage-ncnn-vulkan 20261010](https://github.com/nihui/qwenimage-ncnn-vulkan/releases/tag/20261010). Use each release's model layout and supplied binaries for your OS.

- **Qwen-Image-2.1-Turbo** needs the Turbo transformer and the base model's processor, text encoder and VAE. Install the vision encoder and its position embeddings for editing. Keep the sibling directories named `qwenimage21` and `qwenimage21-turbo`. The latter name selects the eight-step schedule. A download for text-to-image and editing, including both VAE halves, takes about 31.2 GB. [Qwen model files](https://huggingface.co/nihui-szyl/qwen-image-ncnn/tree/86b205ef3d6ecd7387b7796aeceefbffb6bf1883)
- **MiniMax H3-Image** uses the six-step PDD schedule with guidance 1. Follow the release's prepared-model instructions for the processor, text and vision encoders, VAE, split transformer core, checksum sidecar and fixed modulation bank. The upstream prepared bundle is about 93.5 GB. [H3-Image model setup](https://github.com/nihui/h3image-ncnn-vulkan/tree/20261118#prepare-model-files)

For example, install the OpenFAL server with `pip install -e .` and put the Qwen executable on `PATH`. The following PowerShell commands install the Qwen assets and serve the existing API. The `hf` command comes from `huggingface_hub`.

```powershell
hf download nihui-szyl/qwen-image-ncnn --revision 86b205ef3d6ecd7387b7796aeceefbffb6bf1883 --local-dir ./ncnn-models --include "qwenimage21-turbo/transformer/*" "qwenimage21/processor/*" "qwenimage21/text_encoder/*" "qwenimage21/vae/*" "qwenimage21/vision/*"
$env:OPENFAL_QWENIMAGE_NCNN_MODEL_DIR = (Resolve-Path ./ncnn-models/qwenimage21-turbo).Path
openfal serve --image-backend ncnn-vulkan
```

| Server environment variable | Purpose |
| --- | --- |
| `OPENFAL_IMAGE_BACKEND` | `pytorch` or `ncnn-vulkan`. The serve flag can override this value. |
| `OPENFAL_IMAGE_VULKAN_GPU` | Vulkan device index, default `0`. Use the id reported by NCNN on multi-GPU hosts. |
| `OPENFAL_H3IMAGE_NCNN_EXECUTABLE`, `OPENFAL_QWENIMAGE_NCNN_EXECUTABLE` | Absolute paths to the executables. By default OpenFAL searches `PATH` for `h3image-ncnn-vulkan` and `qwenimage-ncnn-vulkan`. |
| `OPENFAL_H3IMAGE_NCNN_MODEL_DIR`, `OPENFAL_QWENIMAGE_NCNN_MODEL_DIR` | Model directories. Defaults are `<weights-dir>/ncnn/h3image` and `<weights-dir>/ncnn/qwenimage21-turbo`. |

Use `GET /v1/models/status` to check `vulkan_image_routes` for the executable and assets required by each route. The separate `components` catalog describes the PyTorch installer. A successful Vulkan request returns `strata_engine.mode = "real_ncnn_vulkan"` and `strata_engine.vulkan_gpu`. Reference uploads, queue polling, PNG file URLs and inline responses use the usual HTTP API.

Both Vulkan engines accept up to ten ordered reference images. Qwen accepts transparent PNG references for editing and can produce RGBA images. Explicit seeds are unsigned, up to 32 bits for Qwen and 64 bits for H3. Each image in a batch advances the seed by one. With caching enabled, H3-Image can store up to 512 MiB of derived prompt and reference features under `<model-dir>/.cache/h3image-exact`.

**Windows hardware validation.** On an RTX 5090, Qwen Turbo generated a 512×512 image through the HTTP API in 83.5 s. A queued edit of the uploaded PNG completed in 82.1 s. With eight steps and seed 42 it changed a red teapot to blue and retained the handle, spout and framing. Both PNGs had an alpha channel, but the requested transparent background remained almost opaque. These single-request times include subprocess startup and model loading.

On a Radeon Pro WX 5100 with Windows driver `30.0.13018.2`, the same verified Qwen assets reached the transformer's low-VRAM loading path at 256×256, then Vulkan returned `VK_ERROR_DEVICE_LOST`. H3-Image validation covered the release executable, arguments and API integration. End-to-end generation on the local test host remains unverified because its prepared weights exceeded the space available on the workspace drive.

## Call the API

For a client on another machine, replace `127.0.0.1` with the server's LAN address and allow the selected port through the server firewall. `localhost` on a Mac refers to the Mac, not the Windows server.

### Generate an image

```powershell
Invoke-RestMethod -Method Post `
  -Uri "http://127.0.0.1:8008/qwen/image-2.1/text-to-image" `
  -ContentType "application/json" `
  -Body '{"prompt":"A golden poodle running on an Istanbul cobblestone street","resolution":"768P","aspect_ratio":"16:9","seed":20261117}' |
  ConvertTo-Json -Depth 8
```

The response contains `images`, `seed`, `timings` and `strata_engine` metadata. Fetch the returned image URL to inspect the result. The PyTorch backend reports `strata_engine.mode` as `real_pytorch`.

### Edit with a local reference

```python
import openfal

server = "http://127.0.0.1:8008"
reference = openfal.upload_file("portrait.png", base_url=server)
result = openfal.subscribe(
    "qwen/image-2.1/edit",
    arguments={
        "prompt": "Keep the person recognizable and change the lighting to warm evening light",
        "reference_image_urls": [reference],
        "resolution": "768P",
        "aspect_ratio": "1:1",
        "seed": 20261117,
    },
    base_url=server,
)
print(result["images"][0]["url"])
```

### Queue a video request

```bash
curl -X POST http://127.0.0.1:8008/queue/wan/v2.2/text-to-video \
  -H "Content-Type: application/json" \
  -d '{"prompt":"A dog walking down a quiet street","resolution":"480P","duration":2,"seed":20261117}'
```

Submission returns `request_id`, `status_url`, `response_url` and `cancel_url`. Poll `status_url` (optionally with `?logs=1`) until `COMPLETED` or `FAILED`, then fetch `response_url` only on success. `/requests/{id}/status/stream` provides SSE updates. Both direct requests and queued generation use the same serialized model execution path.

Wan image-to-video requires a starting image. MiniMax FL2VA accepts first and/or last frame anchors. MiniMax Ref2VA accepts reference images, videos and audio; it enforces at most nine images, three videos, three audio clips and twelve references total. Audio references require a visual reference. Reference decoding failures fail the request instead of being silently ignored.

### Generate a song (MiniMax Music 3)

MiniMax Music 3 is its own component and route: `prompt` carries the music description, `lyrics` the
section-tagged lyric sheet, and the result is a 44.1 kHz stereo WAV published under `/files/...`.

```bash
openfal download --component minimax_music3 --quant fp8_e4m3

curl -X POST http://127.0.0.1:8008/minimax/music3/text-to-music \
  -H "Content-Type: application/json" \
  -d '{
    "prompt": "Genre: acoustic pop. BPM: 96. Key: C major. Warm and intimate, building gently into the chorus. Vocals: soft female lead, close and breathy. Arrangement: fingerpicked guitar and soft piano; brushed drums and upright bass enter in the chorus.",
    "lyrics": "[Verse]\nMorning light filtering through the pine\nEvery quiet street is yours and mine\n[Chorus]\nSoftly the world begins to breathe",
    "duration": 30,
    "seed": 7
  }'
```

Requests fail when `lyrics` is missing, and section tags such as `[Verse]` or `[Chorus]` must each start their
own line. `duration` (or `audio_duration`) accepts up to 300 seconds. The INT8 checkpoint stack is streamed
through the Strata memory hierarchy, so a 16 GB card is enough; when free VRAM is smaller than a stage needs,
that stage runs on the CPU instead of failing.

### Animate or replace a character

Upload one identity image and one driving video. Studio provides separate upload buttons for each. For an API request:

```python
import openfal

server = "http://127.0.0.1:8008"
identity = openfal.upload_file("character.png", base_url=server)
driver = openfal.upload_file("performance.mp4", base_url=server)
result = openfal.subscribe(
    "wan/v2.2/animate",
    arguments={
        "prompt": "The reference character follows the driving performance naturally",
        "face_image_url": identity,
        "driving_video_url": driver,
        "resolution": "480P",
        "duration": 3,
        "fps": 16,
        "seed": 20261117,
    },
    base_url=server,
)
print(result["video"]["url"])
```

`wan/v2.2/animate` defaults to `animate_mode="animate"`; `wan/v2.2/recast` defaults to `animate_mode="replace"`. Either route accepts an explicit `animate_mode` override. The driving video field also accepts the aliases `target_video_url` and `video_url`. Use a clear, visible person in the driver so pose and face motion can be detected. Replacement uses a tracked foreground mask and background conditioning; it does not promise pixel-exact compositing.

### Defaults and output checks

Leave `num_inference_steps` and `guidance_scale` unset to use model-specific defaults. Studio does this by default. Qwen Turbo uses eight steps; Wan MoE T2V/I2V uses forty; Wan Animate/Replacement uses twenty steps with guidance 1; MiniMax video uses thirty, while MiniMax Image follows its six-step PDD schedule. These models do not share one universal "turbo" step count.

Accepted dimensions, frame counts and durations depend on the backend and checkpoint. Wan MoE T2V/I2V supports at most 81 frames. Wan Animate/Replacement uses native 77-frame internal windows and caps output to the real driving video's available duration. Short clips are padded internally and trimmed; longer clips use multiple windows. Custom window lengths are rejected because short-window quality checks failed. Increasing resolution, duration, references or steps increases resource use and may exceed the machine's capacity. Read the returned media dimensions/duration and inspect the media itself rather than assuming an HTTP success establishes correct output.

MiniMax FL2VA accepts `start_image_url` (or `image_url`) and `end_image_url`, including a last-frame-only request. Use Ref2VA for `reference_image_urls` or face/identity references; FL2VA rejects those fields instead of ignoring them.

On `minimax/h3/reference-to-video` and the other MiniMax Ref2VA routes, set `"reference_image_short_edge": 1024` to encode still references at a lower resolution. The default is `2048`. Output size and frame count follow the usual request fields. On an RTX 5090 with two reference images and a 73-frame clip, the 1024 setting lowered median generation time from 18 min 46 s to 2 min 15 s. Framing, motion and audio level can change at the same seed. [Benchmark and paired quality checks](benchmark/results/minimax_ref2va_reference_resolution.md)

MiniMax recast, relighting and insertion routes use reference-conditioned generation. They are not deterministic face replacement or motion-preserving compositing tools.

## Hardware, memory and telemetry

`openfal detect` inspects eligible GPUs, system memory and free disk space. It honors `CUDA_VISIBLE_DEVICES` and avoids selecting small display GPUs such as a T400 alongside a larger compute GPU. To select a particular CUDA device before launching in PowerShell:

```powershell
$env:CUDA_VISIBLE_DEVICES = "0"
openfal serve --profile single_5090_32gb --port 8008
```

The current real PyTorch runners select logical `cuda:0` (or MPS/CPU fallback). Profiles named `dual_*` describe memory planning configurations; they do not establish that these runners execute one expert per GPU, perform tensor parallelism, or eliminate PCIe transfers.

When several resident components must share one GPU (e.g. the Qwen-Image-2.1 text encoder and diffusion transformer), their block residency is planned against a single shared VRAM budget in priority order, not sized independently. Sizing them independently lets each assume the whole device is available and can reserve more VRAM than the card has; the shared budget keeps the combined working set inside the profile's headroom and streams lower-priority components from pinned host RAM.

On MiniMax H3 video routes (FL2VA and Ref2VA), the runner recalculates how many encoder and denoiser blocks can stay on the device for each request. It sizes the Qwen encoder from the processed prompt tokens and visual patch count. For the denoiser it counts the packed sequence for the requested resolution and frame count, including encoded text, keyframes, image/video references and audio. Each stage uses the loaded checkpoint's tensor sizes and reserves space for its working tensors and block transfers. A separate check estimates whether the transformer can stay on CUDA during tiled VAE decode. The output resolution, frame count and reference preprocessing follow the request.

The queue logs the encoder and denoiser estimates, available GiB and resident layer counts. The denoiser log also reports whether weights stay on the GPU for decode. CUDA uses the current device budget capped by the hardware profile. On MPS the profile and Metal's recommended working set bound residency, and the runner releases the transformer before decode. The workspace estimates use an RTX 5090 calibration. Model precision, allocator behavior and other workloads affect actual memory use.

Studio's memory/block map and `/v1/engine/status` are profile estimates. The response labels these as `telemetry_kind: "profile_estimate"`. RAM/VRAM totals, bandwidth and compute/DMA overlap are not live hardware measurements. The project does not publish validated comparative speedup or latency guarantees for every listed profile.

`POST /v1/engine/sleep` evicts loaded inference models; `POST /v1/engine/wake` permits subsequent execution. CUDA context overhead can remain, and model loading on the next request takes time. Use device monitoring to measure actual allocations. Profile changes wait for active inference and unload cached model instances before the new profile is used.

The optional `csrc/` extension can be built with `OPENFAL_BUILD_CUDA=1` and `pip install -e . --no-build-isolation` when a compatible CUDA toolkit and compiler are installed. Building it does not enable currently unsupported checkpoint formats or validate the modeled multi-GPU performance claims. It is not required for the Python inference paths.

## Development, validation and deployment scope

```powershell
py -3.11 -m pip install -e ".[inference,dev]"
py -3.11 -m pytest -q
node --test tests/client/studio_installer.test.mjs

$env:OPENFAL_URL = "http://127.0.0.1:8008"
node tests/client/api/run_all.mjs
```

The API suite runs model cases independently, retains request/response metadata and media in a fresh output directory, continues after failures, and exits nonzero if any case fails. Wan Animate and replacement tests require both identity and driving inputs plus the complete supporting asset set. See [the client test guide](tests/client/README.md) and [sample provenance](tests/client/samples/README.md) for options and evaluation criteria. Real GPU tests and visual/audio inspection are necessary in addition to unit tests; a passing installer or host test does not establish end-to-end generation quality.

The [2026-11-17 Windows validation record](docs/validation-2026-11-17.md) documents Windows RTX 5090 outputs and regression checks, and the [2026-11-19 macOS Apple Silicon validation record](docs/validation-macos-2026-11-19.md) documents local Metal MPS runs on a 64 GB M4 Max (`12/13` endpoints verified; `minimax/h3-max/recast`, multi-segment Animate, and 24–48 GB Macs remain unvalidated). The [RTX 5090 engine benchmark](docs/benchmark-rtx-5090-2026-11-18.md) (updated 2026-11-19) compares `openfal`, `ComfyUI`, and `vLLM-Omni` across text-to-image and image-to-video workloads for Qwen-Image-2.1, Wan 2.2, and MiniMax-H3.

`OPENFAL_SYNTHETIC_FALLBACK=1` explicitly enables development placeholder rendering. Leave it unset for real inference. Synthetic output is labeled in the API and Studio; missing model assets never silently enable it. `/health` reports API liveness and the synthetic-mode flag, not a complete readiness or output-quality guarantee.

The server is a local inference service, not a managed hosting platform. By default `openfal serve` binds `127.0.0.1`; pass `--api-key` (or set `OPENFAL_API_KEY`) whenever exposing `--host 0.0.0.0` on a LAN, and restrict network access to trusted clients. With auth enabled, paste the same key into the "API key (LAN)" field in the top-right of the Studio UI; it is stored in the browser and sent as the `Authorization` header on every request. Its queue state is held in memory and does not survive server restarts. Validate the endpoints, model assets, input types and hardware settings your application needs before shipping it. The unsupported capabilities listed above remain unavailable even when the rest of the suite succeeds.

The application source is MIT-licensed; see [LICENSE](LICENSE). Model weights retain their upstream license terms.
