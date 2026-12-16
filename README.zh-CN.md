# openfal

> **独立项目：** openfal 与 fal.ai 没有关联，也不受 fal.ai 认可或赞助。

中文 | [English](README.md)

为 Qwen-Image-2.1、Wan 2.2 和 MiniMax H3 提供本地 PyTorch 推理，包含 HTTP API、请求队列和浏览器 Studio。模型权重保存在运行服务的 Windows/Linux/macOS 主机上；客户端可以从另一台机器连接。

Qwen-Image-2.1-Turbo 和 MiniMax H3-Image 还可以使用本地 [NCNN Vulkan 图片后端](#ncnn-vulkan-图片后端)。

运行时加载受支持的单文件 FP8/INT8 权重，并在主机内存和所选计算设备之间移动模型块。硬件配置用于指导卸载（offload）。它们不代表已实测的内存占用、多 GPU 并行执行能力，也不代表比其他引擎更快。

## 为什么选择 openfal

- **类似 fal 的本地 API 和 SDK：** 为受支持的本地工作流提供兼容 fal 的路由名、`/queue/*` 提交、SSE 状态流，以及 `fal_client` 风格的 Python SDK（`openfal.subscribe`、`run`、`submit`、`upload_file`），但不声称与托管服务的目录或功能完全一致。
- **无需连线的开箱即用工作流：** 通过固定的 HTTP 路由和 Studio 加载受支持的单文件 FP8/INT8 权重，并安装/校验配套的条件输入素材（编码器、VAE 以及 Wan Animate 的 CLIP/姿态/SAM2 文件）。你不需要 ComfyUI 的自定义节点图，但也没有了这种连线组合能力。
- **一个 CLI 完成检测、下载和服务启动：** 把 `openfal detect`、`autosetup`/`download`、`models`、`cleanup` 和 `serve` 合在一个工具里，不必在启动服务前单独收集模型权重和依赖。与 vLLM 这类大语言模型服务引擎（围绕连续批处理和多 GPU 张量并行设计）不同，openfal 面向图像和视频扩散任务，是一个串行执行的本地 PyTorch 块卸载运行器。

## 已实现的工作流和限制

| 工作流 | 接口 | 本地模型 |
| --- | --- | --- |
| 文生图 | `qwen/image-2.1/text-to-image` | Qwen-Image-2.1-Turbo |
| 参考图引导的图像编辑 | `qwen/image-2.1/edit` | Qwen-Image-2.1-Turbo |
| 文生视频 | `wan/v2.2/text-to-video` | Wan2.2-T2V-A14B |
| 图生视频 | `wan/v2.2/image-to-video` | Wan2.2-I2V-A14B |
| 带音频的文/图生视频 | `minimax/h3/text-to-video`、`minimax/h3/image-to-video` | MiniMax FL2VA |
| 参考条件视频和编辑 | `minimax/h3/reference-to-video`、`minimax/h3-max/recast`、`minimax/h3-max/relight`、`minimax/h3-max/insert-video` | MiniMax Ref2VA |
| 文生图和图像编辑 | `minimax/h3/text-to-image`、`minimax/h3/image-to-image` | MiniMax H3-Image |
| 根据驱动表演驱动角色动画 | `wan/v2.2/animate` | Wan2.2-Animate-14B |
| 在驱动场景中替换角色 | `wan/v2.2/recast` | Wan2.2-Animate-14B |
| 文生音乐（歌词 + 音乐描述） | `minimax/music3/text-to-music` | MiniMax Music 3（独立组件） |

Wan Animate 使用一张角色图和一个驱动视频，配合本地 CLIP 条件输入、全身姿态检测和面部动作裁剪。替换模式还会用 SAM2 视频分割来生成背景条件。这些都是生成式工作流；身份、动作和场景的还原程度仍需要人工目视检查。

`minimax/h3-max/*` 这些名称会路由到对应的本地 H3 分区。它们不会下载单独的 H3 Max 模型，也不提供单独实现的托管服务功能。Ref2VA 编辑是生成式的：它不保证精确保留驱动视频的动作、场景、身份或时间节奏。

API 接受常见的 fal 风格路由名和请求/队列约定。兼容性不代表与托管服务功能一致。请使用 `GET /v1/endpoints` 和 `/docs` 查看本地路由清单和模式。一些兼容字段（包括安全检查器和提示词扩写选项）不会调用等价的托管服务。`has_nsfw_concepts` 不是内容审核保证。

## 实测 RTX 5090 基准测试（32 GiB）

在单张 NVIDIA GeForce RTX 5090 上进行串行的显存隔离运行（`--warmup 1 --repeats 2 --concurrency 1 --sequential-local`；`openfal` 和 `ComfyUI` 在 Windows 原生运行，`vLLM-Omni` 在同一 GPU 的 WSL2 下运行）。完整方法、冷启动/启动延迟和原始 JSON 遥测数据见 [docs/benchmark-rtx-5090-2026-11-18.md](docs/benchmark-rtx-5090-2026-11-18.md) 和 [benchmark/results/bench_NVIDIA_GeForce_RTX_5090_full_comparison.md](benchmark/results/bench_NVIDIA_GeForce_RTX_5090_full_comparison.md)。

| 场景 | 工作负载 | `openfal` 预热（峰值显存） | `ComfyUI` 预热（峰值显存） | `vLLM-Omni` 预热（峰值显存） |
| --- | --- | ---: | ---: | ---: |
| `qwen21_t2i` | Qwen-Image-2.1-Turbo（`1344×768`，8 步） | `3.98 s`（`24.7 GB`） | `5.32 s`（`16.6 GB`） | **`2.45 s`**（`24.7 GB`） |
| `minimax_h3_t2i` | MiniMax-H3-Image（`1344×768`，6 PDD 步） | **`3.47 s`**（`26.1 GB`） | `3.83 s`（`30.8 GB`） | `65.00 s`（`16.3 GB`） |
| `wan22_i2v_14b` | Wan 2.2 A14B I2V（`848×480`，33 帧 @ 16 fps，20 步） | `109.14 s`（`19.3 GB`） | `85.87 s`（`31.3 GB`） | **`75.58 s`**（`21.2 GB`） |
| `minimax_h3_i2v` | MiniMax-H3 FL2VA I2V + 32 kHz 立体声音频（`832×480`，20 步） | `52.78 s`（`26.4 GB`） | **`48.34 s`**（`30.9 GB`） | `116.41 s`（`14.2 GB`）\* |

\*`openfal` 和 `ComfyUI` 生成 `73` 帧（`3.04 s` @ `24 fps`）；`vLLM-Omni` 强制最短 `4 s` 时长，输出 `107` 帧（`4.46 s`）。服务启动时间：`1.8 s`（`openfal`）对比 `18.6 s`（`ComfyUI`）对比 `53–129 s`（`vLLM-Omni`）。

## 在 Windows 上安装并启动

需要 Python 3.10+。在 Windows 和 Linux 的 NVIDIA GPU 上，请**先安装支持 CUDA 的 PyTorch 版本**（否则在 Windows 上 `pip install -e ".[inference]"` 会从 PyPI 拉取仅 CPU 版本的 PyTorch）：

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

如果要接受局域网内另一台机器的连接，请显式绑定地址，并用 API key 保护服务（`Authorization: Key <key>`、`Authorization: Bearer <key>` 或 `X-API-Key: <key>`）：

```powershell
openfal serve --host 0.0.0.0 --port 8008 --api-key "your-local-secret"
```

如果 `openfal` 不在 `PATH` 中，请改用 `py -3.11 -m openfal.cli`。在服务器机器上打开 `http://127.0.0.1:8008/` 使用 Studio，或打开 `/docs` 查看 API 浏览器。

在 Linux/macOS 上，使用 `python3 -m pip install -e ".[inference]"` 和相同的 `openfal` 命令。CUDA 不可用时，设备选择可以回退到 MPS 或 CPU。MPS 计算只有在能力探测成功后才使用 BF16，否则使用 FP32。当 Metal 无法存储 FP8 张量时，打包后的权重留在 CPU 上，解码后的计算张量传送到 MPS。本地 Metal MPS 推理已在 64 GB Apple M4 Max（`Mac16,6`，macOS 26.0.1，PyTorch 2.15.0 / Metal 4，`bfloat16` + 原生 Metal FP8 存储）上验证了客户端测试套件 13 个接口中的 12 个（图像 `66–298 s`，MiniMax FL2VA 视频+音频 `45–53 min`，Wan 2.2 `58–105 min`，MiniMax Ref2VA `~4 h`）——见 [docs/validation-macos-2026-11-19.md](docs/validation-macos-2026-11-19.md)。

在 Apple Silicon 上，CPU 和 MPS 共用同一物理内存池：CPU 卸载不会增加可用内存。在 MPS 上，Wan 2.2 和 MiniMax-H3 运行器会在阶段之间释放已完成的阶段（文本编码器、之前的 MoE 专家和不再活跃的 DiT），避免大编码器和 DiT 在统一内存中共存，从而在 64 GB Mac 上运行 `FL2VA` 和 `Ref2VA` 时保持交换区平稳（~4 GB）。请为当前阶段的权重、VAE、预处理模型和工作张量预留统一内存；FP32 回退会增加需求，24/36/48 GB 的 Mac 尚未测试。Wan 预处理的 ONNX Runtime 1.23.2 macOS arm64 轮子需要 macOS 13 或更新版本。长时间运行 macOS 视频任务时，请让 Mac 接上电源并打开盖子（或合盖但连接外接显示器），并用 `caffeinate -dims openfal serve ...` 启动服务，避免空闲睡眠暂停 Metal 执行。

按 [Mac 验证指南](docs/macos-validation.md) 记录硬件和软件包版本、运行自动化 Metal 检查，并在本地 Mac 服务器上评估完整客户端套件。

`autosetup` 提供预览和明确的档位：

```powershell
openfal autosetup --dry-run
openfal autosetup --tier moderate -y
openfal autosetup --tier aggressive -y
```

自动安装会选择受支持的 FP8/INT8 权重，并根据估算的包大小选择档位。请确保有足够的磁盘空间、主机内存和设备内存来运行你的工作负载。仅凭配置名称并不能确定模型一定放得下。

## 推理前完成安装

权重默认位于 `./weights/MiniMax-H3`。下载、查看和启动服务时请使用相同的 `--weights-dir`：

```powershell
openfal download --component qwen_image_21 --quant fp8_e4m3 --weights-dir D:\openfal-weights
openfal models --weights-dir D:\openfal-weights
openfal serve --weights-dir D:\openfal-weights --port 8008
```

安装会下载权重、配置文件、分词器和共享组件。元数据下载失败会导致安装失败。生成请求会在本地读取模型文件，绝不会下载缺失的模型权重或元数据。以 URL 提供的参考图、视频和音频仍需要能访问这些 URL。

修复旧安装中的配套素材，无需重新下载 DiT 权重：

```powershell
openfal download --component all --runtime-assets-only
openfal models
```

修复操作会补齐缺失的配置/分词器、共享的 Wan 编码器/VAE 依赖，以及 Animate 的 CLIP/姿态/SAM2 模型。缺失的主模型权重仍需常规的组件下载。Wan 2.2 14B 需要 16 通道的 `wan_2.1_vae.safetensors`；48 通道的 TI2V-5B VAE 是另一种架构。

已有的 Animate 安装需要额外约 **4.77 GB（4.44 GiB）** 的配套素材：

| 素材 | 固定来源 | 文件数 | 大小 |
| --- | --- | ---: | ---: |
| CLIP 视觉模型和处理器 | [Wan Animate Diffusers](https://huggingface.co/Wan-AI/Wan2.2-Animate-14B-Diffusers/tree/6f4df10861c758af86ac3c979aacc1bf5c03eff0) | 3 | 1.26 GB |
| YOLOv10m 检测器和 ViTPose-H 全身 ONNX | [Wan Animate 处理检查点](https://huggingface.co/Wan-AI/Wan2.2-Animate-14B/tree/cb93a225fbaf1ca100f54e79da8f994995b689b3/process_checkpoint) | 395 | 2.61 GB |
| SAM2.1 Hiera Large 模型和处理器 | [SAM2.1 Transformers 检查点](https://huggingface.co/facebook/sam2.1-hiera-large/tree/665f8e2ad61cf5f53d65644ff27c8ee525124610) | 5 | 0.90 GB |

打包在仓库中的[素材清单](openfal/assets/wan_animate_manifest.json)包含每个姿态外部张量以及全部 403 个文件的预期字节大小。安装和运行时就绪检查会在本地核对这些文件。修复只下载缺失或截断的素材；不会推迟到第一次生成请求时再下载。只修复这个组件可运行 `openfal download --component wan22_animate --runtime-assets-only`。

`GET /v1/models/status` 区分以下字段：

- `installed`：所需的本地权重和元数据已存在；Animate 的配套文件大小也符合预期。这不能衡量生成质量或硬件容量。
- `missing_assets`：导致素材集不完整的缺失或不支持的文件。
- `runtime_supported` 和 `runtime_unavailable_reason`：该组件是否有已实现的生成路径。Animate 支持动画和替换两种模式。
- `weights_present`：已有部分权重文件，包括安装不完整的情况。

结构性演示分片不代表可以推理。受支持的权重可能与旧的、不支持的文件共存；运行时解析模型权重时会忽略 GGUF/NVFP4/W4A8 文件。

### 安装器支持的格式

使用 `--quant fp8_e4m3`。根据组件不同，这会从配置的 Comfy-Org 仓库选择 FP8 或 INT8 权重。已识别的本地单文件 BF16 权重在运行器支持其文件名和张量布局时仍可使用。

不支持 INT4/NF4、GGUF、NVFP4 和 W4A8 推理。显式安装这些格式会在下载前失败。`--source official-bf16` 和 `--quant bf16` 也会在下载前失败：Python 运行器不读取官方仓库的分片布局，也不读取实验性打包器生成的表示。

`--pack-only` 是实验性的本地量化工具。它的输出不能替代运行时权重。自定义 `--repo-id` 必须包含受支持的文件名和张量布局；它不会把任意仓库转换成受支持的模型。

### 组件和包

下表的体积是受支持 FP8/INT8 选择的近似下载大小，不是实测的运行时内存需求。

| 包 | 内容 | 近似大小 |
| --- | --- | ---: |
| `qwen_image_21` | Qwen Turbo DiT、Qwen3-VL-8B 编码器和图像 VAE | 16.1 GB |
| `wan22_animate` | Animate DiT 和条件/预处理素材，以及共享的 Wan 依赖 | 21.7 GB |
| `alibaba-only` | Wan T2V、I2V、Animate 素材和 Qwen Image，以及共享编码器/VAE | 98.6 GB |
| `minimax-omni-compact` | Ref2VA 和共享的 Qwen3-VL-32B/视频/音频 VAE | 48.0 GB |
| `minimax-sulphur` | Sulphur-3 FL2VA 微调和共享的 Qwen3-VL-32B/视频/音频 VAE | 49.4 GB |
| `minimax-only` | FL2VA、Ref2VA、H3-Image 和共享组件 | 88.1 GB |
| `music-only` | MiniMax Music 3 文生音乐（flow transformer、语言模型、Flow-VAE 解码器） | 11.9 GB |
| `all` | 两套视频/图像模型系列；MiniMax Music 3 需单独选择，绝不包含在内 | 186.7 GB |

精简 MiniMax 包提供 Ref2VA；它不包含专用的 FL2VA 或 H3-Image 权重。
MiniMax Music 3 是独立组件：它与 MiniMax-H3 视频/图像包不共享权重、配置目录或包，
因此 `minimax-only`、`minimax-omni-compact` 和 `all` 都不会下载它。

```powershell
openfal download --component alibaba-only --quant fp8_e4m3
openfal download --component minimax-only --quant fp8_e4m3
openfal download --component minimax-omni-compact --quant fp8_e4m3
openfal download --component minimax-sulphur --quant fp8_e4m3
openfal download --component music-only --quant fp8_e4m3
openfal download --component all --quant fp8_e4m3
```

单个组件 ID 为 `wan22_t2v_moe`、`wan22_i2v_moe`、`wan22_animate`、`qwen_image_21`、`fl2va`、`ref2va`、`h3-image`、`qwen3_vl`、`vae`、`sulphur3` 和 `minimax_music3`。单独安装 MiniMax DiT 时会包含共享的编码器/解码器依赖。Wan 组件共享 UMT5 编码器和兼容的 VAE。

Sulphur-3（`SulphurAI/Sulphur-3`）是 MiniMax-H3 FL2VA 的无审查微调版本，因此复用 MiniMax-H3 的编码器、VAE、调度器和路由。用 `openfal download --component sulphur3 --quant fp8_e4m3`（或 `minimax-sulphur` 包）安装。当 `weights/MiniMax-H3/Sulphur-3/` 中存在受支持的权重时，它会替代 `minimax/h3/text-to-video` 和 `minimax/h3/image-to-video` 路由原有的 FL2VA DiT；没有 Sulphur-3 文件时使用原来的 FL2VA 权重。请安装量化文件 `quantized/s3_raw_int8.safetensors`（INT8，约 21 GB）。仓库中的 W4A8 文件遵循项目统一规则：不运行 W4A8、GGUF 和 NVFP4；其未量化的 `s3.safetensors` 是单文件 BF16 权重，可以手动放置，而不是通过下载安装。

已完成的 Hugging Face 下载在本地元数据允许时会复用。中断的下载可以通过重新运行相同命令继续。删除文件前请先检查：

```powershell
openfal cleanup --dry-run
openfal cleanup
```

## NCNN Vulkan 图片后端

用 `--image-backend ncnn-vulkan` 启动服务，可以通过上游 Vulkan 可执行程序运行现有的 Qwen 和 H3 文生图及编辑路由。默认图片后端是 PyTorch。视频路由继续使用视频运行器。每次 Vulkan 调用都会为一张输出图片加载所选模型。

为你想使用的每个图片系列安装可执行程序。Windows CLI 集成针对 [h3image-ncnn-vulkan 20261118](https://github.com/nihui/h3image-ncnn-vulkan/releases/tag/20261118) 和 [qwenimage-ncnn-vulkan 20261010](https://github.com/nihui/qwenimage-ncnn-vulkan/releases/tag/20261010)。请使用各版本对应的模型目录结构和适合你操作系统的二进制文件。

- **Qwen-Image-2.1-Turbo** 需要 Turbo transformer，以及基础模型的处理器、文本编码器和 VAE。编辑功能还需要视觉编码器及其位置嵌入。同级目录名必须保持为 `qwenimage21` 和 `qwenimage21-turbo`。后者名称会选择八步调度。包含文生图和编辑（包括两半 VAE）的下载约 31.2 GB。[Qwen 模型文件](https://huggingface.co/nihui-szyl/qwen-image-ncnn/tree/86b205ef3d6ecd7387b7796aeceefbffb6bf1883)
- **MiniMax H3-Image** 使用六步 PDD 调度，引导系数为 1。请按该版本的准备好的模型说明配置处理器、文本和视觉编码器、VAE、拆分后的 transformer 核心、校验文件以及固定调制表。上游准备好的包约 93.5 GB。[H3-Image 模型设置](https://github.com/nihui/h3image-ncnn-vulkan/tree/20261118#prepare-model-files)

例如，用 `pip install -e .` 安装 OpenFAL 服务，并把 Qwen 可执行程序放到 `PATH` 中。以下 PowerShell 命令安装 Qwen 素材并启动现有 API。`hf` 命令来自 `huggingface_hub`。

```powershell
hf download nihui-szyl/qwen-image-ncnn --revision 86b205ef3d6ecd7387b7796aeceefbffb6bf1883 --local-dir ./ncnn-models --include "qwenimage21-turbo/transformer/*" "qwenimage21/processor/*" "qwenimage21/text_encoder/*" "qwenimage21/vae/*" "qwenimage21/vision/*"
$env:OPENFAL_QWENIMAGE_NCNN_MODEL_DIR = (Resolve-Path ./ncnn-models/qwenimage21-turbo).Path
openfal serve --image-backend ncnn-vulkan
```

| 服务环境变量 | 用途 |
| --- | --- |
| `OPENFAL_IMAGE_BACKEND` | `pytorch` 或 `ncnn-vulkan`。serve 参数可以覆盖此值。 |
| `OPENFAL_IMAGE_VULKAN_GPU` | Vulkan 设备索引，默认 `0`。在多 GPU 主机上使用 NCNN 报告的 ID。 |
| `OPENFAL_H3IMAGE_NCNN_EXECUTABLE`、`OPENFAL_QWENIMAGE_NCNN_EXECUTABLE` | 可执行程序的绝对路径。默认情况下 OpenFAL 在 `PATH` 中查找 `h3image-ncnn-vulkan` 和 `qwenimage-ncnn-vulkan`。 |
| `OPENFAL_H3IMAGE_NCNN_MODEL_DIR`、`OPENFAL_QWENIMAGE_NCNN_MODEL_DIR` | 模型目录。默认是 `<weights-dir>/ncnn/h3image` 和 `<weights-dir>/ncnn/qwenimage21-turbo`。 |

使用 `GET /v1/models/status` 查看 `vulkan_image_routes`，确认每条路由所需可执行程序和素材是否就绪。单独的 `components` 目录描述 PyTorch 安装器。成功的 Vulkan 请求会返回 `strata_engine.mode = "real_ncnn_vulkan"` 和 `strata_engine.vulkan_gpu`。参考图上传、队列轮询、PNG 文件 URL 和内联响应沿用常规 HTTP API。

两个 Vulkan 引擎都接受最多十张有序参考图。Qwen 支持透明 PNG 参考图用于编辑，也可以生成 RGBA 图像。显式种子为无符号整数，Qwen 最多 32 位，H3 最多 64 位。批处理中的每张图片会让种子加一。启用缓存后，H3-Image 最多可在 `<model-dir>/.cache/h3image-exact` 下存储 512 MiB 的派生提示词和参考图特征。

**Windows 硬件验证。** 在 RTX 5090 上，Qwen Turbo 通过 HTTP API 用 83.5 秒生成了一张 512×512 图片。对上传 PNG 的队列编辑在 82.1 秒内完成。使用八步和种子 42 时，它把红色茶壶变成了蓝色，并保留了壶柄、壶嘴和构图。两张 PNG 都有 alpha 通道，但请求的透明背景几乎仍然不透明。这些单请求耗时包含子进程启动和模型加载。

在 Windows 驱动 `30.0.13018.2` 的 Radeon Pro WX 5100 上，相同的已验证 Qwen 素材在 256×256 时进入 transformer 的低显存加载路径，随后 Vulkan 返回 `VK_ERROR_DEVICE_LOST`。H3-Image 验证覆盖了发布可执行程序、参数和 API 集成。由于准备好的权重超出了工作区驱动器可用空间，本地测试主机上的端到端生成仍未验证。

## 调用 API

从另一台机器上的客户端连接时，把 `127.0.0.1` 替换为服务器的局域网地址，并在服务器防火墙中允许所选端口。Mac 上的 `localhost` 指 Mac 本身，不是 Windows 服务器。

### 生成图片

```powershell
Invoke-RestMethod -Method Post `
  -Uri "http://127.0.0.1:8008/qwen/image-2.1/text-to-image" `
  -ContentType "application/json" `
  -Body '{"prompt":"A golden poodle running on an Istanbul cobblestone street","resolution":"768P","aspect_ratio":"16:9","seed":20261117}' |
  ConvertTo-Json -Depth 8
```

响应包含 `images`、`seed`、`timings` 和 `strata_engine` 元数据。获取返回的图片 URL 查看结果。PyTorch 后端的 `strata_engine.mode` 为 `real_pytorch`。

### 使用本地参考图编辑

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

### 提交视频任务到队列

```bash
curl -X POST http://127.0.0.1:8008/queue/wan/v2.2/text-to-video \
  -H "Content-Type: application/json" \
  -d '{"prompt":"A dog walking down a quiet street","resolution":"480P","duration":2,"seed":20261117}'
```

提交后返回 `request_id`、`status_url`、`response_url` 和 `cancel_url`。轮询 `status_url`（可选 `?logs=1`）直到状态为 `COMPLETED` 或 `FAILED`，仅在成功时获取 `response_url`。`/requests/{id}/status/stream` 提供 SSE 更新。直接请求和队列生成使用相同的串行模型执行路径。

Wan 图生视频需要一张起始图片。MiniMax FL2VA 接受首帧和/或尾帧锚点。MiniMax Ref2VA 接受参考图、视频和音频；它限制最多九张图片、三个视频、三个音频片段，总共最多十二个参考。音频参考需要同时提供视觉参考。参考素材解码失败会使请求失败，而不会被静默忽略。

### 生成歌曲（MiniMax Music 3）

MiniMax Music 3 是独立的组件和路由：`prompt` 描述音乐风格，`lyrics` 是带段落标签的歌词，
结果是发布在 `/files/...` 下的 44.1 kHz 立体声 WAV 文件。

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

缺少 `lyrics` 时请求会失败，`[Verse]` 或 `[Chorus]` 等段落标签必须各自从新行开始。
`duration`（或 `audio_duration`）最大支持 300 秒。INT8 权重栈通过 Strata 内存层级进行流式加载，
因此 16 GB 显卡即可运行；当可用显存小于某个阶段需要时，该阶段会在 CPU 上运行，而不是失败。

### 驱动角色动画或替换

上传一张角色图和一段驱动视频。Studio 为两者提供单独的上传按钮。API 请求示例：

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

`wan/v2.2/animate` 默认 `animate_mode="animate"`；`wan/v2.2/recast` 默认 `animate_mode="replace"`。两条路由都接受显式的 `animate_mode` 覆盖。驱动视频字段也接受别名 `target_video_url` 和 `video_url`。请在驱动视频中使用清晰可见的人物，以便检测姿态和面部动作。替换模式使用跟踪的前景遮罩和背景条件，不保证像素级精确合成。

### 默认值和输出检查

不设置 `num_inference_steps` 和 `guidance_scale` 时使用模型特定的默认值。Studio 默认如此。Qwen Turbo 使用八步；Wan MoE T2V/I2V 使用四十步；Wan Animate/Replacement 使用二十步、引导 1；MiniMax 视频使用三十步，MiniMax 图像遵循其六步 PDD 调度。这些模型没有统一的 \"turbo\" 步数。

可接受的尺寸、帧数和时长取决于后端和权重。Wan MoE T2V/I2V 最多支持 81 帧。Wan Animate/Replacement 使用原生的 77 帧内部窗口，并把输出限制在驱动视频实际可用的时长内。短片段会在内部填充后裁剪；长片段使用多个窗口。自定义窗口长度会被拒绝，因为短窗口质量检查未通过。增加分辨率、时长、参考素材或步数会增加资源占用，并可能超出机器容量。请读取返回的媒体尺寸/时长并检查媒体本身，不要仅凭 HTTP 成功就认定输出正确。

MiniMax FL2VA 接受 `start_image_url`（或 `image_url`）和 `end_image_url`，包括只提供尾帧的请求。使用 Ref2VA 处理 `reference_image_urls` 或面部/身份参考；FL2VA 会拒绝这些字段，而不是忽略它们。

在 `minimax/h3/reference-to-video` 和其他 MiniMax Ref2VA 路由上，设置 `"reference_image_short_edge": 1024` 以较低分辨率编码静态参考图。默认值是 `2048`。输出尺寸和帧数遵循常规请求字段。在 RTX 5090 上使用两张参考图和 73 帧片段时，1024 设置把中位生成时间从 18 分 46 秒降到 2 分 15 秒。相同种子下的构图、动作和音频电平可能不同。[基准测试和成对质量检查](benchmark/results/minimax_ref2va_reference_resolution.md)

MiniMax 的 recast、relight 和 insert 路由使用参考条件生成。它们不是确定性的换脸工具，也不是保持动作的合成工具。

## 硬件、内存和遥测

`openfal detect` 检查可用 GPU、系统内存和可用磁盘空间。它遵守 `CUDA_VISIBLE_DEVICES`，并会避免在较大的计算 GPU 旁边选中 T400 这类小型显示 GPU。在 PowerShell 中启动前选择特定 CUDA 设备：

```powershell
$env:CUDA_VISIBLE_DEVICES = "0"
openfal serve --profile single_5090_32gb --port 8008
```

当前的真实 PyTorch 运行器选择逻辑设备 `cuda:0`（或 MPS/CPU 回退）。名为 `dual_*` 的配置描述内存规划方式；它们不代表这些运行器会在每个 GPU 上执行一个专家、进行张量并行或消除 PCIe 传输。

当多个常驻组件需要共享一张 GPU（例如 Qwen-Image-2.1 文本编码器和扩散 transformer）时，它们的块常驻量会按优先级针对同一个共享显存预算进行规划，而不是各自独立计算。独立计算会让每个组件都假设整张设备可用，从而预留超出显卡容量的显存；共享预算把总工作集控制在配置预留空间内，并从锁页主机内存流式加载优先级较低的组件。

在 MiniMax H3 视频路由（FL2VA 和 Ref2VA）上，运行器会为每个请求重新计算编码器和去噪器有多少块可以留在设备上。它根据处理后的提示词 token 数和视觉 patch 数计算 Qwen 编码器大小。对去噪器，它会计算请求分辨率和帧数下的打包序列，包括编码文本、关键帧、图像/视频参考和音频。每个阶段使用已加载权重的张量大小，并为其工作张量和块传输预留空间。单独检查会估算在分块 VAE 解码期间 transformer 是否可以留在 CUDA 上。输出分辨率、帧数和参考预处理遵循请求本身。

队列日志记录编码器和去噪器的估算值、可用 GiB 以及常驻层数。去噪器日志还会报告解码时权重是否留在 GPU 上。CUDA 使用当前设备预算，并受硬件配置上限约束。在 MPS 上，配置和 Metal 的建议工作集限制常驻量，运行器在解码前释放 transformer。工作区估算基于 RTX 5090 校准。模型精度、分配器行为和其他工作负载会影响实际内存占用。

Studio 的内存/块分布图和 `/v1/engine/status` 都是配置估算。响应会用 `telemetry_kind: "profile_estimate"` 标注。RAM/VRAM 总量、带宽和计算/DMA 重叠都不是实时硬件测量值。项目不保证所有列出的配置都有经过验证的加速比或延迟表现。

`POST /v1/engine/sleep` 会卸载已加载的推理模型；`POST /v1/engine/wake` 允许后续执行。CUDA 上下文开销可能仍然存在，下一次请求加载模型需要时间。请使用设备监控工具测量实际分配。切换配置会等待当前推理完成，并卸载缓存的模型实例后再使用新配置。

安装兼容的 CUDA 工具链和编译器后，可以用 `OPENFAL_BUILD_CUDA=1` 和 `pip install -e . --no-build-isolation` 构建可选的 `csrc/` 扩展。构建它不会启用当前不支持的权重格式，也不会验证建模的多 GPU 性能声明。Python 推理路径不需要它。

## 开发、验证和部署范围

```powershell
py -3.11 -m pip install -e ".[inference,dev]"
py -3.11 -m pytest -q
node --test tests/client/studio_installer.test.mjs

$env:OPENFAL_URL = "http://127.0.0.1:8008"
node tests/client/api/run_all.mjs
```

API 套件独立运行各模型用例，把请求/响应元数据和媒体保存在新的输出目录中，在失败后继续运行，并在任何用例失败时返回非零退出码。Wan Animate 和替换测试需要同时提供角色和驱动输入，以及完整的配套素材集。选项和评估标准见[客户端测试指南](tests/client/README.md)和[样例来源](tests/client/samples/README.md)。除单元测试外，还需要真实 GPU 测试以及视觉/音频检查；安装器或主机测试通过不代表端到端生成质量合格。

[2026-11-17 Windows 验证记录](docs/validation-2026-11-17.md)记录了 Windows RTX 5090 输出和回归检查，[2026-11-19 macOS Apple Silicon 验证记录](docs/validation-macos-2026-11-19.md)记录了 64 GB M4 Max 上的本地 Metal MPS 运行（`12/13` 个接口已验证；`minimax/h3-max/recast`、多段 Animate 和 24–48 GB Mac 尚未验证）。[RTX 5090 引擎基准测试](docs/benchmark-rtx-5090-2026-11-18.md)（2026-11-19 更新）比较了 `openfal`、`ComfyUI` 和 `vLLM-Omni` 在 Qwen-Image-2.1、Wan 2.2 和 MiniMax-H3 的文生图和图生视频工作负载上的表现。

`OPENFAL_SYNTHETIC_FALLBACK=1` 会显式启用开发用占位渲染。真实推理时请不要设置它。合成输出会在 API 和 Studio 中标注；缺失模型素材绝不会静默启用该模式。`/health` 报告 API 存活状态和合成模式标志，不代表完整的就绪或输出质量保证。

服务是本地推理服务，不是托管平台。默认情况下 `openfal serve` 绑定 `127.0.0.1`；在局域网中暴露 `--host 0.0.0.0` 时，请传入 `--api-key`（或设置 `OPENFAL_API_KEY`），并只允许受信任的客户端访问。启用认证后，在 Studio UI 右上角的 \"API key (LAN)\" 输入框中粘贴同一个密钥；它保存在浏览器中，并作为 `Authorization` 请求头发送到每个请求。队列状态保存在内存中，服务重启后不会保留。发布前请验证你的应用需要的接口、模型素材、输入类型和硬件设置。即使其余套件通过，上述不支持的能力仍然不可用。

应用源码采用 MIT 许可证；见 [LICENSE](LICENSE)。模型权重保留其上游许可证条款。
