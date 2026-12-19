# QwenZImage.NET

[English](README.md) | 简体中文

.NET 10 库，封装 **Qwen-Image 2.1**（Turbo / Base / LoRA / 图像编辑 / 身份参考）与 **Z-Image**（bf16 / Nunchaku int4 / LoRA / ControlNet / 遮罩重绘）。托管代码通过源生成的 P/Invoke 直接调用进程内的 `QwenZImageNative`：生成路径里没有 Go、没有 sidecar 服务、没有 HTTP 或 JSON 跳转。

- NuGet：<https://www.nuget.org/packages/QwenZImage.NET>
- 仓库：<https://github.com/dongfangzhizhu/QwenZImage.NET>
- 当前版本：**0.4.2** · [版本更新记录](#版本更新记录)

## 目录

- [安装与前置条件](#安装与前置条件)
- [快速上手](#快速上手)
- [能力](#能力)
- [性能](#性能)
- [配置](#配置)
- [模型权重](#模型权重)
- [WebUI](#webui)
- [参数规则](#参数规则)
- [NuGet 包内容](#nuget-包内容)
- [从源码构建](#从源码构建)
- [版本更新记录](#版本更新记录)
- [文档索引](#文档索引)
- [许可与声明](#许可与声明)

## 安装与前置条件

```bash
dotnet add package QwenZImage.NET
```

- 要求 **.NET 10**。一个包同时提供 `win-x64` 与 `linux-x64` native 库；macOS 不在支持范围内。
- 包内 native 是**参考后端**（`qzi_stub.c`）：只输出由 prompt / seed / 尺寸哈希出的确定性**噪点图**，用于无 GPU 环境验证 ABI、进度、队列与内存契约，**不是图像模型**。
- 出真图需要自行编译 CUDA 版 native（见[从源码构建](#从源码构建)），再用 `QZI_NATIVE_LIBRARY` 指向它，或替换包内 `runtimes/<rid>/native/` 中的文件。
- 用 `client.GetHealth().IsReferenceBackend` 判断当前加载的是哪种后端；「参数都对却全是噪点」几乎都是这个原因。

## 快速上手

```csharp
using QwenZImage.NET;

using QziClient client = new();   // 自动读取 QwenZImage.config.json

IProgress<GenerationProgress> progress = new Progress<GenerationProgress>(
    p => Console.WriteLine($"{p.Phase} {p.Completed}/{p.Total}"));

using GenerationResult image = await client.GenerateZImageAsync(
    new ZImageOptions
    {
        Prompt = "A red fox walks through fresh snow, cinematic light",
        Width = 1024, Height = 1024, Seed = 42, Checkpoint = "bf16"
    }, progress);
await image.SaveAsync("zimage.png");

Console.WriteLine(client.GetHealth().IsReferenceBackend
    ? "reference backend (noise)" : "real C/CUDA backend");
```

客户端有三种构造方式：

| 方式 | 用途 |
| --- | --- |
| `new QziClient()` | 读取默认配置文件 |
| `new QziClient(QziClientOptions.FromConfig(path))` | 指定配置文件 |
| `new QziClient(new QziClientOptions { ... })` | 完全用代码指定，优先级最高 |

## 能力

| 能力 | 入口 |
| --- | --- |
| Qwen-Image 2.1 文生图（Turbo / Base / LoRA） | `GenerateQwen21(Async)` · `QwenImageOptions` |
| 图像编辑（参考图 / mask / strength） | `GenerateQwen21Edit(Async)` · `Qwen21EditOptions` |
| 高级编辑（外扩 / LanPaint / RGBA） | `GenerateQwen21EditEx(Async)` · `Qwen21EditExOptions` |
| 身份参考（Wan2GP `image_refs`） | `GenerateQwen21IdentityRef(Async)` · `Qwen21IdentityRefOptions` |
| Z-Image Turbo（bf16 / Nunchaku int4） | `GenerateZImage(Async)` · `ZImageOptions` |
| Z-Image ControlNet Union 2.1 | `GenerateZImageControl(Async)` · `ZImageControlOptions` |
| Z-Image 遮罩重绘 | `GenerateZImageInpaint(Async)` · `ZImageInpaintOptions` |
| Z-Image LoRA（文生图 / ControlNet / 遮罩重绘；bf16 / Nunchaku int4） | `GenerateZImage(Async)` / `GenerateZImageControl(Async)` / `GenerateZImageInpaint(Async)` · `.Lora` |
| 低显存 / 内存 profile | `SetMemoryProfile` / `GetMemoryPlan` · `QziMemoryProfile` |
| 串行队列 / 取消 / 重试 / 进度事件 | `QziGenerationQueue` |
| 零拷贝直写流 | `WriteTo(Async)` |

### 可选能力探测

上表前九项是 ABI v1 的可选导出，用下列属性探测后再调用；`SupportsInpaint` 依赖 `SupportsControlNet`，`SupportsZImageControlLora` 依赖 `SupportsControlNet` 与 `SupportsZImageLora`，`SupportsZImageInpaintLora` 依赖 `SupportsInpaint` 与 `SupportsZImageControlLora`。

```text
SupportsImageEditing   SupportsControlNet       SupportsAdvancedEditing
SupportsInpaint        SupportsIdentityReference SupportsLowVram
SupportsZImageLora     SupportsZImageControlLora SupportsZImageInpaintLora
```

### Z-Image LoRA 适配器

`ZImageOptions.Lora` / `LoraScale` 为 **Z-Image 文生图、ControlNet 与遮罩重绘**挂载 ComfyUI 风格的 `.safetensors` 适配器，文件从 `zimage_lora_dir`（或 `QZI_ZIMAGE_LORA_DIR`）解析：

```csharp
using GenerationResult lora = await client.GenerateZImageAsync(
    new ZImageOptions
    {
        Prompt = "一只红狐走过新雪，电影感光线",
        Width = 512, Height = 512, Seed = 42, Checkpoint = "bf16",
        Lora = "nf2-dedistill-lora.safetensors", LoraScale = 0.5f
    }, progress);
```

| 方面 | 行为 |
| --- | --- |
| 适用范围 | Z-Image 文生图（第七增量）以及 ControlNet / 遮罩重绘（第八增量）；三种请求都通过 `.Lora` 携带适配器，能力缺失时抛 `QziException(Unsupported)` |
| 校验 | 裸文件名（≤ 255 UTF-8 字节）在 `zimage_lora_dir` 内解析；`LoraScale ∈ [0.05, 4]`（默认 1.0）；非零 scale 必须带 `Lora` |
| 适配器键名 | ComfyUI 命名 `[transformer.\|diffusion_model.]{layers\|noise_refiner\|context_refiner}.N.<module>.{lora_A\|lora_B}.weight`（别名 `.lora.down.weight` / `.lora.up.weight` / `.lora_down.weight` / `.lora_up.weight`）；非 block 投影 `t_embedder.mlp.0\|2`、`x_embedder`（`all_x_embedder.2-1`）、`cap_embedder.1`、`final_layer.linear`、`final_layer.adaLN_modulation.1`（及 `all_final_layer.2-1.*` 别名） |
| 强度 | `LoraScale`；存在 `{module}.alpha` 时按 ComfyUI 语义乘以 `alpha / rank` |
| 权重格式 | BF16 / Quanto：就地合并为 BF16（`W + strength * up @ down`）；Nunchaku SVDQ int4：保留 4-bit pack，adapter 以可加 BF16 低秩分支参与计算 |
| 不支持 | DoRA（`{module}.dora_scale`）明确拒绝 |
| 代价 | 切换 adapter 或 scale 会重载 DiT 并上报 `ModelLoad` |
| 能力探测 | 首次 LoRA 请求前检查 `client.SupportsZImageLora`（第七增量，`QZI_FEATURE_ZIMAGE_LORA = 0x40`）或 `client.SupportsZImageControlLora` / `SupportsZImageInpaintLora`（第八增量，`QZI_FEATURE_ZIMAGE_LORA_CONTROL = 0x80`） |

### 关键语义

- **身份参考**：对齐 Wan2GP `image_refs`，支持 1–10 张带权重的参考图与编码上限。真实 CUDA 后端从纯噪声起步，用 VAE 参考 latent 与完整 Qwen3-VL 视觉塔（`<|image_pad|>` + deepstack + 图像 grid mRoPE）双条件化；DiT 采用 Wan2GP 的 4-slot joint 展开，可同时锁脸与大改服装。
- **低显存 profile**：`auto` 按设备总显存选择预算；`high` / `balanced` / `low` / `lowest` 调整 CUDA 分配器释放阈值（默认 24 GiB，`lowest` 为 256 MiB）与参考图编码上限（768 → 512 / 384 px）。`low` / `lowest` 还启用真正的 **DiT 逐块换入换出**（mmgp block swapping）：GPU 只保留 1 层 INT8 权重，其余 31 层每步从 checkpoint 换入，DiT 显存从 6.8 GiB 降到约 0.2 GiB；输出数值等价但非逐字节一致（512² 同种子实测与 `high` 平均像素差 1.28/255、PSNR 36.2 dB，进程 GPU 峰值由 9,958 MiB 降至 3,494 MiB）；带 LoRA 时自动回退常驻。WebUI 顶栏提供 `VRAM: ...` 下拉。
- **Z-Image LoRA**：ComfyUI 风格 `.safetensors` 适配器，适用于文生图（第七增量）与 ControlNet / 遮罩重绘（第八增量），详见 [Z-Image LoRA 适配器](#z-image-lora-适配器)。
- **控制图**：核心库按 **raw raster** 语义消费，不做姿态 / 边缘 / 深度估计；WebUI 负责把上传的普通照片预处理成 guide。
- **并发**：一个 engine 同时只服务一个请求，并发会返回 `QZI_ERR_BUSY`。多调用方请用 `QziGenerationQueue` 串行分发；它提供 `Queued / Running / Done / Error / Cancelled` 状态、`WatchAsync()` 事件流、取消与重试。

## 性能

以下数据在 **Release** 配置下、使用真实 CUDA 引擎（`artifacts/native/Windows-AMD64-cuda/QwenZImageNative.dll`，CUDA 13.3）与真实模型权重，在 **RTX 4090 24 GB / i9-13900K / 32 GB RAM / Windows 11** 机器上实测：**24/24 用例全部通过**，累计墙钟时间 1,189.4 s。完整测试方法、分阶段耗时、显存/功耗/CPU 拆解、生成质量指标与注意事项见 **[docs/PERFORMANCE.md](docs/PERFORMANCE.md)**。

- **热请求**：Qwen-Image 2.1 Turbo 512² 2.9–3.9 s、1024² 6.2 s；Z-Image Turbo 512² 5.2–5.5 s（bf16 与 int4 Nunchaku 相当）、1024² 8.9 s。
- **冷启动** 为一次性权重上传：Qwen 512² 234.5 s（`ModelLoad` 106.8 s + `Text` 阶段 124.7 s，采样本身仅 2.0 s）；Z-Image 512² 86.4 s。
- **图像编辑与身份参考** 受参考图编码支配：总计 25.0–35.3 s，其中 `ImageEncode` 8.7–32.2 s（2 张参考图 17.2 s），DiT 仅 1.1–5.8 s。
- **ControlNet / 遮罩重绘** 为最慢路径（186.3 s / 85.5 s），瓶颈在 CPU 侧控制 hint 投影：GPU 利用率均值仅 4–8%（峰值 99–100%）。
- **显存**：Qwen-Image 2.1 分组峰值 15,238 MiB（512² 常驻 9,958 MiB）；Z-Image 分组峰值 18,762 MiB（bf16 512² 13,034 MiB，ControlNet 额外约 3.1 GiB）。`low` profile 在 512² 峰值仅 3,494 MiB（降低 65%），代价是 DiT 逐块换入换出需 78.0 s。
- **生成质量**：24 个输出全部通过独立 PNG/噪点校验（无约束生成相邻像素差 1.84–5.32，噪点参考后端约 85；亮度熵 7.13–7.64 bit）。Z-Image 重复调用逐字节一致；Qwen Turbo 文生图数值等价（PSNR 29.2–34.5 dB）但哈希不保证一致；`low` 与 `high` 同种子对比 PSNR 36.2 dB。

全部 24 个用例（除标注外输出为 512×512×3）：

| 用例 | 输出 | 总耗时(s) | 最大阶段 | GPU 峰值(MiB) | 峰值功耗(W) | 相邻差 / 熵 | 可复现性 |
| --- | --- | ---: | --- | ---: | ---: | --- | --- |
| `qwen21-turbo-512-cold` | 512×512×3 | 234.5 | 文本 124.7 | 9958 | 227 | 3.28 / 7.29 | - |
| `qwen21-turbo-512-warm` | 512×512×3 | 3.9 | 文本 2.1 | 9958 | 258 | 3.29 / 7.27 | SHA 不同；Δavg 2.34（34.5 dB） |
| `qwen21-turbo-512-warm2` | 512×512×3 | 2.9 | 文本 1.3 | 9958 | 291 | 3.26 / 7.28 | SHA 不同；Δavg 2.64（29.2 dB） |
| `qwen21-turbo-1024` | 1024×1024×3 | 6.2 | DiT 3.3 | 15222 | 454 | 2.88 / 7.42 | - |
| `qwen21-turbo-seed43-512` | 512×512×3 | 3.0 | DiT 1.4 | 15222 | 250 | 2.82 / 7.43 | 换种子已变化 |
| `qwen21-edit-512` | 512×512×3 | 35.3 | 图像编码 32.2 | 15222 | 295 | 0.31 / 6.77 | - |
| `qwen21-edit-ex-outpaint-512` | 512×512×3 | 30.3 | 图像编码 25.3 | 15226 | 294 | 4.36 / 6.81 | - |
| `qwen21-edit-ex-lanpaint-512` | 512×512×3 | 31.8 | 图像编码 26.1 | 15226 | 272 | 0.31 / 6.77 | - |
| `qwen21-edit-ex-rgba-512` | 512×512×4 | 27.1 | 图像编码 24.2 | 15226 | 293 | 1.84 / 5.57 | - |
| `qwen21-identity-512` | 512×512×3 | 25.0 | 文本 12.1 | 15234 | 293 | 3.29 / 7.44 | - |
| `qwen21-identity-multi-512` | 512×512×3 | 30.3 | 图像编码 17.2 | 15238 | 270 | 3.76 / 7.44 | - |
| `qwen21-base-512` | 512×512×3 | 72.1 | 加载 65.8 | 15236 | 307 | 5.32 / 7.34 | - |
| `qwen21-turbo-lora-512` | 512×512×3 | 58.4 | 加载 54.8 | 15092 | 307 | 4.96 / 7.36 | - |
| `zimage-bf16-512-cold` | 512×512×3 | 86.4 | 加载 49.2 | 13034 | 338 | 3.28 / 7.48 | - |
| `zimage-bf16-512-warm` | 512×512×3 | 5.2 | 文本 4.3 | 13034 | 272 | 3.28 / 7.48 | 逐字节一致 |
| `zimage-bf16-1024` | 1024×1024×3 | 8.9 | 文本 4.7 | 15626 | 454 | 2.48 / 7.49 | - |
| `zimage-bf16-seed43-512` | 512×512×3 | 5.2 | 文本 4.3 | 15626 | 395 | 2.94 / 7.13 | 换种子已变化 |
| `zimage-nunchaku-r32-512` | 512×512×3 | 44.4 | 加载 38.1 | 15626 | 392 | 3.81 / 7.51 | - |
| `zimage-nunchaku-r32-512-warm` | 512×512×3 | 5.5 | 文本 4.4 | 15626 | 384 | 3.81 / 7.51 | 逐字节一致 |
| `zimage-nunchaku-r256-512` | 512×512×3 | 53.9 | 加载 47.9 | 15626 | 440 | 3.39 / 7.49 | - |
| `zimage-control-512` | 512×512×3 | 186.3 | DiT 62.0 | 18762 | 273 | 3.57 / 7.64 | - |
| `zimage-inpaint-512` | 512×512×3 | 85.5 | DiT 54.6 | 18762 | 165 | 0.78 / 6.66 | - |
| `queue-2x-zimage-bf16-512` | 512×512×3 | 7.4 | 串行 2 张 | 18762 | 387 | 3.14 / 7.37 | - |
| `qwen21-turbo-low-profile-512` | 512×512×3 | 139.9 | DiT 78.0 | 3494 | 83 | 3.29 / 7.28 | 对照 `qwen21-turbo-512-cold`：Δavg 1.28（36.2 dB） |

GPU 峰值为用例峰值时进程级设备占用（同组后续热用例继承前面用例常驻的模型）；`Δavg` 为与对照用例的平均绝对像素差（0–255）。分阶段明细、完整资源表与注意事项见 [docs/PERFORMANCE.md](docs/PERFORMANCE.md)。

复现命令：

```bash
dotnet run --project tools/PerformanceBenchmark -c Release -- \
  --native artifacts/native/Windows-AMD64-cuda/QwenZImageNative.dll \
  --out artifacts/performance-benchmark/run
```

Windows 下可直接运行 `scripts/run-performance-benchmark.ps1`（或双击 `scripts/run-performance-benchmark.bat`），一步完成构建与全量测试，并在报告旁写入 `run.log`。

## 配置

`QwenZImage.config.json` 指定模型权重目录：top-level 对所有平台生效，`windows` / `linux` / `osx` 按当前平台覆盖；`~` 开头会展开，`_` 开头的键视为注释。

```json
{
  "device_id": -1,
  "thread_count": 0,
  "memory_profile": "auto",
  "qwen21_dir": "/models/qwen21",
  "qwen21_lora_dir": "/models/qwen21/loras",
  "zimage_dir": "/models/zimage",
  "zimage_nunchaku_dir": "/models/zimage_nunchaku",
  "zimage_control_dir": "/models/zimage/control_union_2.1.safetensors",
  "zimage_lora_dir": "/models/zimage/loras",
  "zimage_dit_dir": "/models/zimage/dit_fp8.safetensors",
  "zimage_vae_dir": "/models/zimage/vae_gguf.gguf",
  "zimage_text_dir": "/models/zimage/text_int8",
  "zimage_tokenizer_path": "/models/zimage/tokenizer.json",
  "text_cache_dir": "/models/cache",
  "windows": { "qwen21_dir": "D:/models/qwen21" }
}
```

**查找顺序**：`QZI_CONFIG` / `--config` → 程序目录 → 工作目录 → 二者向上最多 8 级 → `~/.config/QwenZImage/config.json`。

**优先级**：代码里显式传入的 `QziClientOptions` > `QZI_*` 环境变量 > 配置文件。每个 engine 在创建时快照自己的配置，多实例互不串扰。

| 环境变量 | 作用 |
| --- | --- |
| `QZI_CONFIG` | 配置文件路径 |
| `QZI_NATIVE_LIBRARY` | 指定 native 库路径（切换到 CUDA 构建） |
| `QZI_REQUIRE_REAL_BACKEND` | 设为 `1` 时禁止加载参考后端 |
| `QZI_QWEN21_DIR` / `QZI_QWEN21_LORA_DIR` | Qwen-Image 2.1 权重 / LoRA 目录 |
| `QZI_ZIMAGE_DIR` / `QZI_ZIMAGE_NUNCHAKU_DIR` / `QZI_ZIMAGE_CONTROL_DIR` / `QZI_ZIMAGE_LORA_DIR` | Z-Image 默认 / Nunchaku / ControlNet / LoRA 权重路径 |
| `QZI_ZIMAGE_DIT_DIR` / `QZI_ZIMAGE_VAE_DIR` / `QZI_ZIMAGE_TEXT_DIR` / `QZI_ZIMAGE_TOKENIZER_PATH` | 逐组件覆盖 Z-Image DiT / VAE / text encoder / tokenizer，支持 BF16 / FP8 / GGUF / 现有 INT4、INT8 |
| `QZI_MODEL_CACHE` | 文本编码缓存目录 |
| `QZI_DEVICE_ID` | GPU 设备号 |
| `QZI_MEMORY_PROFILE` | `auto` / `high` / `balanced` / `low` / `lowest` |

## 模型权重

**仓库与 NuGet 包都不分发权重。** 仓库自带的 WebUI 提供 Models 面板，覆盖 WanGP 用到的全部权重（7 组 / 33 个文件，地址取自 WanGP 源码的 `https://huggingface.co/<repo>/resolve/main/<path>`）：

| 端点 | 作用 |
| --- | --- |
| `POST /api/models/download` | 下载；`.qzi-part` + `.qzi-etag` 配合 HTTP `Range` / `If-Range` 断点续传，校验长度后原子替换 |
| `POST /api/models/control` | pause / resume / reset |
| `GET /api/models/manual` | 返回每个文件的精确地址、`curl -L -C -` 命令与配置片段 |
| `GET` / `POST /api/models/config` | 只读预览 / 带 `{"apply":true}` 才备份并原子写回 7 个目录键，返回 `restart_required` |

`QZI_HF_MIRROR` 只重写固定的 Hugging Face 前缀。下载功能仅存在于 `QwenZImage.NET.WebUI`（不打包）；浏览器只能提交文件 id / variant，不能指定 URL 或目标路径。详见 [docs/WEBUI.md](docs/WEBUI.md)。

## WebUI

```bash
dotnet run --project src/QwenZImage.NET.WebUI -c Release   # http://127.0.0.1:7860/
```

ASP.NET Core Minimal API，Windows / Linux 同一套代码，提供 health、presets、串行队列、SSE 进度、画廊、取消重试、图像编辑 / ControlNet 上传、身份参考与模型下载。

出真图请用 `scripts/start-webui-cuda.ps1` / `.sh`：它会设置 `QZI_NATIVE_LIBRARY` 并开启 `QZI_REQUIRE_REAL_BACKEND=1`，加载到参考后端就直接返回 503，不会拿噪点图冒充结果。完整端点见 [docs/WEBUI.md](docs/WEBUI.md)。

## 参数规则

规则在 .NET 与 native 两层重复校验，避免把明显非法的请求送进分钟级模型加载。完整表格见 [docs/PARAMETERS.md](docs/PARAMETERS.md)。

| 范围 | 规则 |
| --- | --- |
| Qwen21 | 宽高为 32 的倍数、`32..2048`、面积 ≤ `2048×2048`；Turbo 固定 8 步 / guidance 1.0，Base 为 steps 1..50 / guidance 1..20 |
| Qwen21 LoRA | `lora` 必须是裸文件名（≤ 255 UTF-8 字节），`lora_scale ∈ [0.05, 4]` |
| ZImage | 宽高为 16 的倍数、`16..2048`、面积 ≤ `2048×2048`；`checkpoint` 支持 `bf16` / `nunchaku` / `nunchaku-<pack>`，不支持 fp4；Turbo 固定 8 步、无 CFG 分支 |
| ZImage LoRA | 文生图、ControlNet 与 inpaint 均可用；`lora` 为裸文件名（≤ 255 UTF-8 字节），在 `zimage_lora_dir` 下解析；`lora_scale ∈ [0.05, 4]`（0 = 默认 1.0），没有 `lora` 时禁止非零 scale；DoRA adapter 拒绝 |
| 编辑 / ControlNet | 参考图与控制图为平面 RGB8（每边 ≤ 4096、总像素 ≤ `2048²`），mask 为单通道；`ControlType` 是描述性元数据，核心库不跑预处理器；`ControlScale ∈ [0.05, 2.0]`（默认 0.65） |
| 通用 | prompt 非空且 ≤ 16384 UTF-8 字节，`flags` 必须为 0；`steps=0` / `guidance=0` / `lora_scale=0` 表示「用默认值 / 无 adapter」 |

## NuGet 包内容

以 `QwenZImage.NET.0.4.2.nupkg` 为例：

```text
├─ lib/net10.0/QwenZImage.NET.dll
├─ lib/net10.0/QwenZImage.NET.xml
├─ runtimes/win-x64/native/QwenZImageNative.dll
├─ runtimes/linux-x64/native/libQwenZImageNative.so
├─ README.md / README.zh-CN.md / LICENSE / THIRD_PARTY_NOTICES.md / engine/LICENSE
└─ docs/*.md
```

核心包**零运行期三方依赖**；WebUI、预处理 ONNX 资产与模型下载器都不在包内。

native 库解析顺序：`QziClientOptions.NativeLibraryPath` / `QZI_NATIVE_LIBRARY` → 运行时的 `NATIVE_DLL_SEARCH_DIRECTORIES`（即 NuGet 的 `runtimes/<rid>/native/`）→ 程序集同目录及其上级 `artifacts/` → 系统默认探测。

## 从源码构建

```bash
# 参考 native（无 GPU）
cmake -S native -B native/build -G Ninja -DCMAKE_BUILD_TYPE=Release && cmake --build native/build
ctest --test-dir native/build --output-on-failure

# 全量构建 + 测试
dotnet build QwenZImage.NET.sln -c Release
dotnet test  QwenZImage.NET.sln -c Release

# 真实 CUDA native（需 CUDA Toolkit 13+、MSVC 或 GCC/Clang + OpenMP）
scripts/build-native-cuda.bat    # Windows
scripts/build-native-cuda.sh     # Linux
```

CUDA 构建默认产出覆盖 Ampere → Blackwell 的 fat binary。通过 `QziClientOptions.NativeLibraryPath` 或 `QZI_NATIVE_LIBRARY` 即可指定本地构建的库，无需替换包内参考运行时。

## 版本更新记录

### 0.4.2

- **Z-Image LoRA 适配器** — 第七个 ABI v1 增量（`QZI_FEATURE_ZIMAGE_LORA = 0x40`、`qzi_zimage_lora_request`、`qzi_generate_zimage_lora()`、`qzi_zimage_lora_layout()`）：ComfyUI 兼容键名（block 与非 block 投影、可选 `transformer.` / `diffusion_model.` 前缀与 `.lora.down` / `.lora.up` 别名）、`alpha/rank` 缩放、BF16 就地合并与 Nunchaku SVDQ int4 低秩分支；DoRA 明确拒绝；切换 adapter / scale / checkpoint 会重载 DiT 并上报 `ModelLoad`。
- **真机验证** — RTX 4090 / CUDA 13.3 回归 6/6 通过：BF16 无 LoRA、BF16 LoRA scale 1.0 与 0.5、`alpha = 32, rank = 64` scale 1.0（与 scale 0.5 逐字节一致）、Nunchaku r32 有无 LoRA；托管测试 151 + 123 通过。
- **WebUI 与模型下载** — `/api/health` 暴露 `supports_zimage_lora`；仅纯 Z-Image 文生图且能力可用时显示 LoRA 字段；下载清单新增 `zimage-loras` 组（`ChenDY/NitroFusion2` 的 `nf2-dedistill-lora.safetensors`，共 7 组 33 个文件）。
- **性能报告** — Release 性能基准报告与中英双语 README（[docs/PERFORMANCE.md](docs/PERFORMANCE.md)）：24/24 用例、累计 1,189.4 s。

### 0.4.1

- WebUI 中英文 i18n，支持 `?lang` 切换。
- 修复 `QziGenerationQueue` 先发布 `Queued` 快照再入队，保证状态事件顺序。

### 0.4.0

0.4.0 围绕**与 Python（Wan2GP / Diffusers）的功能与数值一致性**、**CUDA 推理性能**及**托管层并发/安全性**进行全面升级，同时保持 **C ABI v1 100% 二进制兼容**（完整设计与对照清单见 [docs/UPGRADE_OPTIMIZATION_PLAN.md](docs/UPGRADE_OPTIMIZATION_PLAN.md)）：

- **CUDA Kernel 与显存池** — 修复 `qzen_prefix_limited_bf16_kernel` 在线 softmax NaN；`prefix_limited` / `prefix_causal` / `head_rms_norm` / `rope_text` / `gqa_causal` / `text_qk_rope` 升级为 warp/block 并行；开启 CUDA `-O3`；修复 `cublasLt` 32 MiB 泄漏；WDDM 自适应默认内存池释放阈值（`QZEN_GPU_POOL_RELEASE_MIB`）。
- **Qwen-Image 2.1 对齐与提速** — 文本编码默认前向后裁切（`drop_idx = 14`，`QZEN_Q21_POST_DROP`）与 36 层内存常驻缓存（`QZEN_TEXT_RAM_CACHE`）；修复多图身份参考 `visual_canvas` 覆盖、多图 `cu_seqlens` 分段注意力、GPU 3D→1D RoPE 残留、Base CFG + IdentityRef 崩溃、CFG 范数重缩放（`QZEN_Q21_CFG_NORM`）、Red Canvas 外扩步数/噪声对齐、LoRA 任意 rank 与 `img_mlp.*` 合并，以及 VAE 融合 `rms_norm_silu`。
- **Z-Image 与量化加载器** — 修复 `hidden_states[-2]` 文本层偏移（默认 35 层）、编码器下采样不对称填充 `(0,1,0,1)`、FP8 E4M3 完整范围与 128×128 块缩放、GGUF Q4_0/Q4_1/Q5_0/Q5_1 偏移覆盖并补齐 Q2_K/Q3_K；调制参数改为 stream-ordered 异步上传（消除 264 次/图同步阻塞）、缓存 VAE、切换 `bf16 ↔ nunchaku` 复用文本编码器、OpenMP 并行化 Nunchaku pack。
- **SDK / 队列** — 打通 Qwen-Image 2.1 与 Z-Image 中步协作取消；启动时按 live VRAM 解析默认 `memory_profile`；4 个 Z-Image 逐组件覆盖接入完整 `QziConfig` → `QziClientOptions` → `NativeConfigScope` 链路；`QziGenerationQueue` 改为加锁不可变快照 + 有界频道 + 事件驱动 `WaitForIdleAsync`；`QziRasterImage` 接入 `ArrayPool` 并支持调色板（`PLTE`/`tRNS`）与 16-bit PNG；`qzi_png` 改为零拷贝流式 CRC32 与线程安全静态表。
- **WebUI 安全与预处理对齐** — 修复 `identity_refs` 任意本地 PNG 路径读取漏洞（默认仅允许 base64/data URL，可通过 `QZI_WEBUI_ALLOW_LOCAL_PATHS=1` 显式开启）；移除状态修改型 `GET /api/unload`（仅保留 `POST /api/unload`）；脱敏 500 响应；`WebUiConfig` 保留 `memory_profile`；下载器支持 HTTP `416` 自动清空残片重下；DWPose 修复 RGB→BGR、无人返回黑图并补齐手部/面部关键点。

0.3.x 引入了完整 Qwen3-VL 视觉塔（身份参考）、真正的低显存逐块换入换出与 Z-Image 逐组件覆盖。

## 文档索引

| 文档 | 内容 |
| --- | --- |
| [docs/PERFORMANCE.md](docs/PERFORMANCE.md) | Release 性能基准测试报告：耗时、阶段拆解、资源占用、生成质量 |
| [docs/PARAMETERS.md](docs/PARAMETERS.md) | 参数、默认值与校验规则 |
| [docs/NATIVE_ABI.md](docs/NATIVE_ABI.md) | C ABI v1、结构体布局与能力位 |
| [docs/ENGINE_INTEGRATION.md](docs/ENGINE_INTEGRATION.md) | 真实引擎接入与自定义 backend |
| [docs/WEBUI.md](docs/WEBUI.md) | WebUI 端点、预处理与模型下载 |
| [docs/UPGRADE_OPTIMIZATION_PLAN.md](docs/UPGRADE_OPTIMIZATION_PLAN.md) | 0.4.0 全面审核、一致性修复与性能优化方案 |

## 许可与声明

MIT，见 [LICENSE](LICENSE)。`engine/` 下的真实推理引擎来自 MIT 许可的上游项目，许可与来源见 [engine/UPSTREAM.md](engine/UPSTREAM.md) 与 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。本项目**不包含任何模型权重、不包含 Go 代码、不包含上游 HTTP 服务/CLI**；模型名称与商标归各自权利人所有。
