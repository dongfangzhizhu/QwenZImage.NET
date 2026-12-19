# QwenZImage.NET

English | [简体中文](README.zh-CN.md)

.NET 10 library wrapping **Qwen-Image 2.1** (Turbo / Base / LoRA / image editing / identity reference) and **Z-Image** (bf16 / Nunchaku int4 / LoRA / ControlNet / mask inpainting). Managed code calls the in-process `QwenZImageNative` through source-generated P/Invoke — no Go, no sidecar service, and no HTTP or JSON hop on the generation path.

- NuGet: <https://www.nuget.org/packages/QwenZImage.NET>
- Repository: <https://github.com/dongfangzhizhu/QwenZImage.NET>
- Version: **0.4.2** · [Release notes](#release-notes)

## Contents

- [Install and prerequisites](#install-and-prerequisites)
- [Quick start](#quick-start)
- [Capabilities](#capabilities)
- [Performance](#performance)
- [Configuration](#configuration)
- [Model weights](#model-weights)
- [WebUI](#webui)
- [Parameter rules](#parameter-rules)
- [NuGet package contents](#nuget-package-contents)
- [Build from source](#build-from-source)
- [Release notes](#release-notes)
- [Documentation](#documentation)
- [License](#license)

## Install and prerequisites

```bash
dotnet add package QwenZImage.NET
```

- Requires **.NET 10**. One package ships both `win-x64` and `linux-x64` native libraries; macOS is not supported.
- The native library bundled in the package is the **reference backend** (`qzi_stub.c`): it emits a deterministic noise image hashed from prompt / seed / size. Use it to verify ABI, progress, queues and memory contracts without a GPU — it is **not an image model**.
- Real images require a CUDA build of the native library (see [Build from source](#build-from-source)). Point `QZI_NATIVE_LIBRARY` at it, or replace the file under `runtimes/<rid>/native/`.
- Check `client.GetHealth().IsReferenceBackend` to see which backend is loaded. Noise-only output with valid parameters almost always means the reference backend is active.

## Quick start

```csharp
using QwenZImage.NET;

using QziClient client = new();   // reads QwenZImage.config.json automatically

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

Three ways to construct the client:

| Constructor | Use |
| --- | --- |
| `new QziClient()` | Uses the default config lookup |
| `new QziClient(QziClientOptions.FromConfig(path))` | Explicit config file |
| `new QziClient(new QziClientOptions { ... })` | Fully code-defined options (highest priority) |

## Capabilities

| Capability | Entry point |
| --- | --- |
| Qwen-Image 2.1 text-to-image (Turbo / Base / LoRA) | `GenerateQwen21(Async)` · `QwenImageOptions` |
| Image editing (reference image / mask / strength) | `GenerateQwen21Edit(Async)` · `Qwen21EditOptions` |
| Advanced editing (Red Canvas outpainting / LanPaint / RGBA) | `GenerateQwen21EditEx(Async)` · `Qwen21EditExOptions` |
| Identity reference (Wan2GP `image_refs`) | `GenerateQwen21IdentityRef(Async)` · `Qwen21IdentityRefOptions` |
| Z-Image Turbo (bf16 / Nunchaku int4) | `GenerateZImage(Async)` · `ZImageOptions` |
| Z-Image ControlNet Union 2.1 | `GenerateZImageControl(Async)` · `ZImageControlOptions` |
| Z-Image mask inpainting | `GenerateZImageInpaint(Async)` · `ZImageInpaintOptions` |
| Z-Image LoRA (t2i / ControlNet / mask inpainting; bf16 / Nunchaku int4) | `GenerateZImage(Async)` / `GenerateZImageControl(Async)` / `GenerateZImageInpaint(Async)` · `.Lora` |
| Low-VRAM memory profiles | `SetMemoryProfile` / `GetMemoryPlan` · `QziMemoryProfile` |
| Serial queue / cancellation / retry / progress events | `QziGenerationQueue` |
| Zero-copy streaming output | `WriteTo(Async)` |

### Optional capability probing

The features above are additive ABI v1 exports. Probe before calling; `SupportsInpaint` requires `SupportsControlNet`, `SupportsZImageControlLora` requires `SupportsControlNet` and `SupportsZImageLora`, and `SupportsZImageInpaintLora` requires `SupportsInpaint` and `SupportsZImageControlLora`.

```text
SupportsImageEditing   SupportsControlNet       SupportsAdvancedEditing
SupportsInpaint        SupportsIdentityReference SupportsLowVram
SupportsZImageLora     SupportsZImageControlLora SupportsZImageInpaintLora
```

### Z-Image LoRA adapters

`ZImageOptions.Lora` / `LoraScale` attach a ComfyUI-style adapter loaded from `zimage_lora_dir` (or `QZI_ZIMAGE_LORA_DIR`) to **Z-Image text-to-image, ControlNet and mask inpainting**:

```csharp
using GenerationResult lora = await client.GenerateZImageAsync(
    new ZImageOptions
    {
        Prompt = "A red fox walks through fresh snow, cinematic light",
        Width = 512, Height = 512, Seed = 42, Checkpoint = "bf16",
        Lora = "nf2-dedistill-lora.safetensors", LoraScale = 0.5f
    }, progress);
```

| Aspect | Behavior |
| --- | --- |
| Scope | Z-Image text-to-image (seventh increment) and ControlNet / mask inpainting (eighth increment); all three carry the adapter through `.Lora`, throwing `QziException(Unsupported)` when the capability is missing |
| Validation | Bare file name (≤ 255 UTF-8 bytes) resolved in `zimage_lora_dir`; `LoraScale ∈ [0.05, 4]` (default 1.0); non-zero scale requires `Lora` |
| Adapter keys | ComfyUI naming `[transformer.\|diffusion_model.]{layers\|noise_refiner\|context_refiner}.N.<module>.{lora_A\|lora_B}.weight` (aliases `.lora.down.weight` / `.lora.up.weight` / `.lora_down.weight` / `.lora_up.weight`); non-block projections `t_embedder.mlp.0\|2`, `x_embedder` (`all_x_embedder.2-1`), `cap_embedder.1`, `final_layer.linear`, `final_layer.adaLN_modulation.1` (and `all_final_layer.2-1.*` aliases) |
| Strength | `LoraScale`, multiplied per module by `alpha / rank` when `{module}.alpha` is present (ComfyUI semantics) |
| Weight formats | BF16 / Quanto: merged in place as BF16 (`W + strength * up @ down`); Nunchaku SVDQ int4: 4-bit pack retained, adapter computed as an additive BF16 low-rank branch |
| Unsupported | DoRA (`{module}.dora_scale`) adapters are rejected explicitly |
| Cost | Changing the adapter or scale reloads the DiT and reports a `ModelLoad` phase |
| Probing | Check `client.SupportsZImageLora` (seventh increment, `QZI_FEATURE_ZIMAGE_LORA = 0x40`) or `client.SupportsZImageControlLora` / `SupportsZImageInpaintLora` (eighth increment, `QZI_FEATURE_ZIMAGE_LORA_CONTROL = 0x80`) before the first LoRA request |

### Key semantics

- **Identity reference**: follows Wan2GP `image_refs` with 1–10 weighted reference images. The real CUDA backend starts from pure noise and conditions on both VAE reference latents and the full Qwen3-VL vision tower (`<|image_pad|>` + deepstack + image-grid mRoPE); the DiT uses Wan2GP's 4-slot joint expansion.
- **Low-VRAM profiles**: `auto` resolves from device VRAM; `high` / `balanced` / `low` / `lowest` adjust the CUDA allocator release threshold (24 GiB default, 256 MiB for `lowest`) and the reference encode cap (768 → 512 / 384 px). `low` / `lowest` also enable per-block DiT swapping: only one layer stays on the GPU while the other 31 stream from the checkpoint per step, reducing DiT VRAM from about 6.8 GiB to about 0.2 GiB. Output is numerically equivalent rather than byte-identical: at 512×512 with the same seed the measured drift vs `high` is 1.28/255 mean absolute pixel difference (PSNR 36.2 dB), and the process GPU peak drops from 9,958 MiB to 3,494 MiB; requests with LoRA fall back to fully resident. The WebUI exposes a `VRAM: ...` selector in the header.
- **Z-Image LoRA**: ComfyUI-style `.safetensors` adapters for Z-Image text-to-image (seventh increment) as well as ControlNet / mask inpainting (eighth increment) — see [Z-Image LoRA adapters](#z-image-lora-adapters).
- **Control images**: the core library consumes raw rasters and performs no pose / edge / depth estimation; the WebUI turns ordinary photos into guides.
- **Concurrency**: one engine serves one request at a time; a concurrent call returns `QZI_ERR_BUSY`. Use `QziGenerationQueue` for multiple callers — it provides `Queued / Running / Done / Error / Cancelled` states, `WatchAsync()` events, cancellation and retry.

## Performance

Measured in **Release** mode with the real CUDA engine (`artifacts/native/Windows-AMD64-cuda/QwenZImageNative.dll`, CUDA 13.3) on an **RTX 4090 24 GB / i9-13900K / 32 GB RAM / Windows 11** machine, using real weights: **24/24 cases passed**, 1,189.4 s cumulative wall time. Full methodology, per-phase timings, VRAM/power/CPU breakdown, quality metrics and caveats: **[docs/PERFORMANCE.md](docs/PERFORMANCE.md)**.

- **Warm requests**: Qwen-Image 2.1 Turbo 512² 2.9–3.9 s, 1024² 6.2 s; Z-Image Turbo 512² 5.2–5.5 s (bf16 and int4 Nunchaku alike), 1024² 8.9 s.
- **Cold start** is one-time weight upload: Qwen 512² 234.5 s (`ModelLoad` 106.8 s + `Text` phase 124.7 s; sampling itself 2.0 s), Z-Image 512² 86.4 s.
- **Edits and identity references** are reference-encode bound: 25.0–35.3 s total, with `ImageEncode` taking 8.7–32.2 s (2 refs: 17.2 s) and DiT only 1.1–5.8 s.
- **ControlNet / mask inpainting** are the slowest paths (186.3 s / 85.5 s) and are CPU-bound on the control-hint projections: GPU utilisation averages 4–8% with peaks of 99–100%.
- **VRAM**: Qwen-Image 2.1 group peak 15,238 MiB (512² resident 9,958 MiB); Z-Image group peak 18,762 MiB (bf16 512² 13,034 MiB, ControlNet adds ~3.1 GiB). The `low` profile at 512² peaks at 3,494 MiB (−65%) due to per-block DiT swapping, costing 78.0 s DiT time.
- **Quality**: all 24 outputs pass the independent PNG/noise check (adjacent-pixel Δ 1.84–5.32 for unconstrained generations vs ~85 for the noise backend; entropy 7.13–7.64 bits). Z-Image is byte-identical on repeat; Qwen Turbo T2I is pixel-equivalent (PSNR 29.2–34.5 dB) though not byte-identical; `low` vs `high` profile measures PSNR 36.2 dB.

All 24 cases (output 512×512×3 unless noted):

| Case | Output | Wall (s) | Largest phase | GPU peak (MiB) | Peak power (W) | Adjacent Δ / entropy | Repeatability |
| --- | --- | ---: | --- | ---: | ---: | --- | --- |
| `qwen21-turbo-512-cold` | 512×512×3 | 234.5 | text 124.7 | 9958 | 227 | 3.28 / 7.29 | - |
| `qwen21-turbo-512-warm` | 512×512×3 | 3.9 | text 2.1 | 9958 | 258 | 3.29 / 7.27 | SHA differs; Δavg 2.34 (34.5 dB) |
| `qwen21-turbo-512-warm2` | 512×512×3 | 2.9 | text 1.3 | 9958 | 291 | 3.26 / 7.28 | SHA differs; Δavg 2.64 (29.2 dB) |
| `qwen21-turbo-1024` | 1024×1024×3 | 6.2 | DiT 3.3 | 15222 | 454 | 2.88 / 7.42 | - |
| `qwen21-turbo-seed43-512` | 512×512×3 | 3.0 | DiT 1.4 | 15222 | 250 | 2.82 / 7.43 | seed change verified |
| `qwen21-edit-512` | 512×512×3 | 35.3 | image encode 32.2 | 15222 | 295 | 0.31 / 6.77 | - |
| `qwen21-edit-ex-outpaint-512` | 512×512×3 | 30.3 | image encode 25.3 | 15226 | 294 | 4.36 / 6.81 | - |
| `qwen21-edit-ex-lanpaint-512` | 512×512×3 | 31.8 | image encode 26.1 | 15226 | 272 | 0.31 / 6.77 | - |
| `qwen21-edit-ex-rgba-512` | 512×512×4 | 27.1 | image encode 24.2 | 15226 | 293 | 1.84 / 5.57 | - |
| `qwen21-identity-512` | 512×512×3 | 25.0 | text 12.1 | 15234 | 293 | 3.29 / 7.44 | - |
| `qwen21-identity-multi-512` | 512×512×3 | 30.3 | image encode 17.2 | 15238 | 270 | 3.76 / 7.44 | - |
| `qwen21-base-512` | 512×512×3 | 72.1 | load 65.8 | 15236 | 307 | 5.32 / 7.34 | - |
| `qwen21-turbo-lora-512` | 512×512×3 | 58.4 | load 54.8 | 15092 | 307 | 4.96 / 7.36 | - |
| `zimage-bf16-512-cold` | 512×512×3 | 86.4 | load 49.2 | 13034 | 338 | 3.28 / 7.48 | - |
| `zimage-bf16-512-warm` | 512×512×3 | 5.2 | text 4.3 | 13034 | 272 | 3.28 / 7.48 | byte-identical |
| `zimage-bf16-1024` | 1024×1024×3 | 8.9 | text 4.7 | 15626 | 454 | 2.48 / 7.49 | - |
| `zimage-bf16-seed43-512` | 512×512×3 | 5.2 | text 4.3 | 15626 | 395 | 2.94 / 7.13 | seed change verified |
| `zimage-nunchaku-r32-512` | 512×512×3 | 44.4 | load 38.1 | 15626 | 392 | 3.81 / 7.51 | - |
| `zimage-nunchaku-r32-512-warm` | 512×512×3 | 5.5 | text 4.4 | 15626 | 384 | 3.81 / 7.51 | byte-identical |
| `zimage-nunchaku-r256-512` | 512×512×3 | 53.9 | load 47.9 | 15626 | 440 | 3.39 / 7.49 | - |
| `zimage-control-512` | 512×512×3 | 186.3 | DiT 62.0 | 18762 | 273 | 3.57 / 7.64 | - |
| `zimage-inpaint-512` | 512×512×3 | 85.5 | DiT 54.6 | 18762 | 165 | 0.78 / 6.66 | - |
| `queue-2x-zimage-bf16-512` | 512×512×3 | 7.4 | serial 2× | 18762 | 387 | 3.14 / 7.37 | - |
| `qwen21-turbo-low-profile-512` | 512×512×3 | 139.9 | DiT 78.0 | 3494 | 83 | 3.29 / 7.28 | vs `qwen21-turbo-512-cold`: Δavg 1.28 (36.2 dB) |

GPU peak is the process-level device usage at the case peak (warm cases inherit the resident model from earlier cases in the same engine group); `Δavg` is the mean absolute pixel difference (0–255) against the referenced case. Per-phase totals, the full resource table and caveats are in [docs/PERFORMANCE.md](docs/PERFORMANCE.md).

Reproduce with:

```bash
dotnet run --project tools/PerformanceBenchmark -c Release -- \
  --native artifacts/native/Windows-AMD64-cuda/QwenZImageNative.dll \
  --out artifacts/performance-benchmark/run
```

On Windows, `scripts/run-performance-benchmark.ps1` (or `scripts/run-performance-benchmark.bat`) builds and runs the whole suite in one step and writes `run.log` alongside the reports.

## Configuration

`QwenZImage.config.json` points at the model weight directories. Top-level keys apply to every platform; a `windows` / `linux` / `osx` object overrides them per platform. `~`-prefixed paths are expanded and keys starting with `_` are treated as comments.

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

**Lookup order**: `QZI_CONFIG` / `--config` → application directory → working directory → up to 8 parent levels of either → `~/.config/QwenZImage/config.json`.

**Priority**: explicit `QziClientOptions` > `QZI_*` environment variables > config file. Each engine snapshots its configuration at creation time, so multiple instances do not interfere.

| Environment variable | Purpose |
| --- | --- |
| `QZI_CONFIG` | Config file path |
| `QZI_NATIVE_LIBRARY` | Native library path (e.g. switch to a CUDA build) |
| `QZI_REQUIRE_REAL_BACKEND` | Set to `1` to reject the reference backend |
| `QZI_QWEN21_DIR` / `QZI_QWEN21_LORA_DIR` | Qwen-Image 2.1 weight / LoRA directories |
| `QZI_ZIMAGE_DIR` / `QZI_ZIMAGE_NUNCHAKU_DIR` / `QZI_ZIMAGE_CONTROL_DIR` / `QZI_ZIMAGE_LORA_DIR` | Z-Image default / Nunchaku / ControlNet / LoRA weight paths |
| `QZI_ZIMAGE_DIT_DIR` / `QZI_ZIMAGE_VAE_DIR` / `QZI_ZIMAGE_TEXT_DIR` / `QZI_ZIMAGE_TOKENIZER_PATH` | Per-component Z-Image overrides (BF16 / FP8 / GGUF / INT4 / INT8) |
| `QZI_MODEL_CACHE` | Text encoding cache directory |
| `QZI_DEVICE_ID` | GPU device index |
| `QZI_MEMORY_PROFILE` | `auto` / `high` / `balanced` / `low` / `lowest` |

## Model weights

**Neither the repository nor the NuGet package distributes model weights.** The bundled WebUI provides a Models panel covering the full set used by WanGP (7 groups / 33 files, URLs taken from WanGP's `https://huggingface.co/<repo>/resolve/main/<path>`):

| Endpoint | Purpose |
| --- | --- |
| `POST /api/models/download` | Download with HTTP `Range` / `If-Range` resume (`.qzi-part` + `.qzi-etag`), length validation and atomic replacement |
| `POST /api/models/control` | pause / resume / reset |
| `GET /api/models/manual` | Exact URL, `curl -L -C -` command and config snippet per file |
| `GET` / `POST /api/models/config` | Read-only preview / atomic rewrite of the 7 directory keys (only with `{"apply":true}`), returns `restart_required` |

`QZI_HF_MIRROR` rewrites only the fixed Hugging Face prefix. Downloads live only in `QwenZImage.NET.WebUI` (not packaged); the browser can submit file IDs / variants only, never URLs or target paths. See [docs/WEBUI.md](docs/WEBUI.md).

## WebUI

```bash
dotnet run --project src/QwenZImage.NET.WebUI -c Release   # http://127.0.0.1:7860/
```

ASP.NET Core Minimal API sharing the same code on Windows and Linux: health, presets, serial queue, SSE progress, gallery, cancel / retry, edit / ControlNet upload, identity references and model downloads.

For real images use `scripts/start-webui-cuda.ps1` / `.sh`: it sets `QZI_NATIVE_LIBRARY` and `QZI_REQUIRE_REAL_BACKEND=1`, so loading the reference backend returns HTTP 503 instead of serving noise. Full endpoint reference: [docs/WEBUI.md](docs/WEBUI.md).

## Parameter rules

Rules are validated in both .NET and native layers, so clearly invalid requests fail before a multi-minute model load. Full tables: [docs/PARAMETERS.md](docs/PARAMETERS.md).

| Scope | Rule |
| --- | --- |
| Qwen21 | Width / height multiples of 32, `32..2048`, area ≤ `2048×2048`; Turbo fixed at 8 steps / guidance 1.0; Base supports steps 1..50 / guidance 1..20 |
| Qwen21 LoRA | `lora` must be a bare file name (≤ 255 UTF-8 bytes); `lora_scale` in `[0.05, 4]` |
| ZImage | Width / height multiples of 16, `16..2048`, area ≤ `2048×2048`; `checkpoint` supports `bf16` / `nunchaku` / `nunchaku-<pack>`; fp4 is unsupported; Turbo fixed at 8 steps with no CFG branch |
| ZImage LoRA | Available on text-to-image, ControlNet and inpaint; `lora` is a bare file name (≤ 255 UTF-8 bytes) resolved in `zimage_lora_dir`; `lora_scale ∈ [0.05, 4]` (0 = default 1.0), non-zero scale requires `lora`; DoRA adapters are rejected |
| Edit / ControlNet | Reference and control images are planar RGB8 (≤ 4096 per side, ≤ `2048²` total pixels); masks are single-channel; `ControlType` is descriptive metadata; `ControlScale ∈ [0.05, 2.0]` (default 0.65) |
| Common | Prompt non-empty and ≤ 16384 UTF-8 bytes; `flags` must be 0; `steps=0` / `guidance=0` / `lora_scale=0` mean "use default / no adapter" |

## NuGet package contents

Using `QwenZImage.NET.0.4.2.nupkg` as an example:

```text
├─ lib/net10.0/QwenZImage.NET.dll
├─ lib/net10.0/QwenZImage.NET.xml
├─ runtimes/win-x64/native/QwenZImageNative.dll
├─ runtimes/linux-x64/native/libQwenZImageNative.so
├─ README.md / README.zh-CN.md / LICENSE / THIRD_PARTY_NOTICES.md / engine/LICENSE
└─ docs/*.md
```

The core package has **zero runtime third-party dependencies**; the WebUI, ONNX preprocessing assets and model downloader are not included.

Native library resolution order: `QziClientOptions.NativeLibraryPath` / `QZI_NATIVE_LIBRARY` → `NATIVE_DLL_SEARCH_DIRECTORIES` (the NuGet `runtimes/<rid>/native/` layout) → assembly directory and its parent `artifacts/` → system default probing.

## Build from source

```bash
# Reference native library (no GPU)
cmake -S native -B native/build -G Ninja -DCMAKE_BUILD_TYPE=Release && cmake --build native/build
ctest --test-dir native/build --output-on-failure

# Full build + tests
dotnet build QwenZImage.NET.sln -c Release
dotnet test  QwenZImage.NET.sln -c Release

# Real CUDA native library (needs CUDA Toolkit 13+, MSVC or GCC/Clang + OpenMP)
scripts/build-native-cuda.bat    # Windows
scripts/build-native-cuda.sh     # Linux
```

The CUDA build defaults to a fat binary covering Ampere through Blackwell. `QziClientOptions.NativeLibraryPath` or `QZI_NATIVE_LIBRARY` selects a locally built library without replacing the bundled reference runtime.

## Release notes

### 0.4.2

- **Z-Image LoRA adapters** — seventh additive ABI v1 increment (`QZI_FEATURE_ZIMAGE_LORA = 0x40`, `qzi_zimage_lora_request`, `qzi_generate_zimage_lora()`, `qzi_zimage_lora_layout()`): ComfyUI-compatible key names (block and non-block projections, optional `transformer.` / `diffusion_model.` prefixes and `.lora.down` / `.lora.up` aliases), `alpha/rank` scaling, BF16 in-place merge plus a Nunchaku SVDQ int4 low-rank branch; DoRA rejected explicitly; switching adapter / scale / checkpoint reloads the DiT and reports `ModelLoad`.
- **Verified on a real GPU** — RTX 4090 / CUDA 13.3 regression 6/6 passed: BF16 without LoRA, BF16 LoRA at scale 1.0 and 0.5, `alpha = 32, rank = 64` at scale 1.0 (byte-identical to scale 0.5), Nunchaku r32 with and without LoRA; managed tests 151 + 123 passed.
- **WebUI and model downloads** — `/api/health` exposes `supports_zimage_lora`; the LoRA field is shown only for plain Z-Image t2i when supported; download catalogue extended with the `zimage-loras` group (`ChenDY/NitroFusion2` `nf2-dedistill-lora.safetensors`, 7 groups / 33 files).
- **Performance report** — Release benchmark report and bilingual README ([docs/PERFORMANCE.md](docs/PERFORMANCE.md)): 24/24 cases, 1,189.4 s cumulative.

### 0.4.1

- WebUI English / Chinese i18n with a `?lang` override.
- Fixed `QziGenerationQueue` publishing the `Queued` snapshot before enqueueing so state events stay ordered.

### 0.4.0

0.4.0 focuses on Python (Wan2GP / Diffusers) parity, CUDA inference performance and managed concurrency/safety while keeping **C ABI v1 100% binary compatible**:

- **CUDA kernels and VRAM pool** — fixed the online-softmax NaN in `qzen_prefix_limited_bf16_kernel`; parallelised `prefix_limited` / `prefix_causal` / `head_rms_norm` / `rope_text` / `gqa_causal` / `text_qk_rope`; enabled CUDA `-O3`; fixed a 32 MiB `cublasLt` leak; adaptive WDDM pool release threshold (`QZEN_GPU_POOL_RELEASE_MIB`).
- **Qwen-Image 2.1 parity and speed** — default text-tower front/back truncation (`drop_idx = 14`, `QZEN_Q21_POST_DROP`), 36-layer RAM-resident text cache (`QZEN_TEXT_RAM_CACHE`), fixed multi-reference identity conditioning, multi-image `cu_seqlens` segmented attention, GPU 3D→1D RoPE residue, Base CFG + identity crashes, CFG norm rescaling (`QZEN_Q21_CFG_NORM`), Red Canvas margin/step alignment, arbitrary-rank LoRA, `img_mlp.*` merging and fused VAE `rms_norm_silu`.
- **Z-Image and quantized loaders** — fixed the `hidden_states[-2]` text-layer offset, asymmetric encoder downsampling padding `(0,1,0,1)`, full FP8 E4M3 range with 128×128 block scaling, GGUF Q4_0/Q4_1/Q5_0/Q5_1 offset overrides plus Q2_K/Q3_K; stream-ordered async modulation upload (264 sync stalls removed per image), cached VAE, text-encoder reuse across `bf16 ↔ nunchaku` switches, OpenMP Nunchaku packing.
- **SDK / queue** — mid-step cooperative cancellation for Qwen-Image 2.1 and Z-Image; startup resolves the default `memory_profile` from live VRAM; complete config chain for the four Z-Image per-component overrides; `QziGenerationQueue` uses an immutable snapshot under lock, bounded channel and event-driven `WaitForIdleAsync`; `QziRasterImage` uses `ArrayPool` and supports palette (`PLTE`/`tRNS`) and 16-bit PNG; `qzi_png` uses streaming CRC32 with a thread-safe table.
- **WebUI security and preprocessing** — local file paths for `identity_refs` are blocked by default (base64 / data URLs only; opt in with `QZI_WEBUI_ALLOW_LOCAL_PATHS=1`), state-changing `GET /api/unload` removed (POST only), sanitised 500 responses, `WebUiConfig` preserved `memory_profile`, downloader resets stale fragments on HTTP 416, DWPose RGB→BGR and empty-pose fixes plus hand/face keypoints.

0.3.x added the full Qwen3-VL vision tower for identity reference, true low-VRAM block swap and per-component Z-Image overrides.

## Documentation

| Document | Contents |
| --- | --- |
| [docs/PERFORMANCE.md](docs/PERFORMANCE.md) | Release performance benchmark report: latency, phases, resources, quality |
| [docs/PARAMETERS.md](docs/PARAMETERS.md) | Parameters, defaults and validation rules |
| [docs/NATIVE_ABI.md](docs/NATIVE_ABI.md) | C ABI v1, struct layouts and capability bits |
| [docs/ENGINE_INTEGRATION.md](docs/ENGINE_INTEGRATION.md) | Real engine integration and custom backends |
| [docs/WEBUI.md](docs/WEBUI.md) | WebUI endpoints, preprocessing and model downloads |
| [docs/UPGRADE_OPTIMIZATION_PLAN.md](docs/UPGRADE_OPTIMIZATION_PLAN.md) | Full 0.4.0 audit, parity fixes and performance optimisation plan |

## License

MIT, see [LICENSE](LICENSE). The real inference engine under `engine/` comes from MIT-licensed upstream projects; see [engine/UPSTREAM.md](engine/UPSTREAM.md) and [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). This project **does not include model weights, Go code, or the upstream HTTP service/CLI**; model names and trademarks belong to their respective owners.
