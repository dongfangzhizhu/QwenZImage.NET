# Release Performance Benchmark Report

> **中文摘要**：本报告记录 `QwenZImage.NET` 0.4.0 在 **Release** 配置、真实 CUDA 后端与真实模型权重下的全量性能测试（RTX 4090 24 GB，24 个用例）。**24/24 用例全部通过**，累计墙钟时间 **1189.4 s**；所有输出均为通过独立解码校验的真实模型图像（相邻像素平均差 0.31–5.32，参考后端噪点约 85）。Qwen-Image 2.1 Turbo 512² 热请求 2.9–3.9 s，1024² 6.2 s；Z-Image 512² 热请求 5.2–5.5 s，1024² 8.9 s；冷启动主要耗时在一次性权重加载（Qwen 512² 冷启动 234.5 s，其中模型加载 106.8 s、文本阶段 124.7 s）。图像编辑/身份参考的耗时主要来自参考图 VAE 编码（24.2–32.2 s）；ControlNet（186.3 s）与遮罩重绘（85.5 s）为 CPU 侧 hint 投影主导的最慢路径（GPU 利用率均值仅 4–8%）。低显存 profile 将 GPU 峰值从 9,958 MiB 降到 3,494 MiB（同请求同种子与 high 的 PSNR 36.2 dB、平均像素差 1.28/255）。Z-Image 输出逐字节可复现（重复调用 SHA-256 一致），Qwen-Image 2.1 Turbo 文本生图重复调用哈希不同但像素等价（PSNR 29.2–34.5 dB）。完整方法、数据表与结论见下文。

Generated: 2026-12-16T12:01:18.8742816Z (UTC) · Build: **Release** · Harness: `tools/PerformanceBenchmark` · Raw artifacts: `artifacts/performance-benchmark/20261216-release-final2/` (`report.json`, `report.md`, 24 PNGs).

## 1. Environment and test matrix

| Item | Value |
| --- | --- |
| OS | Microsoft Windows 10.0.26200 (Windows 11) |
| Runtime | .NET 10.0.16 (net10.0), X64 |
| CPU | Intel Core i9-13900K (Intel64 Family 6 Model 183 Stepping 1, GenuineIntel) |
| RAM | 31.8 GB |
| GPU | NVIDIA GeForce RTX 4090, 621.14, 24564 (24,564 MiB total, driver 621.14) |
| CUDA toolkit used for the native build | CUDA 13.3, `sm_89` |
| Native library | `artifacts/native/Windows-AMD64-cuda/QwenZImageNative.dll` (real CUDA engine, not the reference stub) |
| Config | `QwenZImage.config.json` (Qwen-Image 2.1 Turbo/Base/LoRA, Z-Image bf16, Z-Image Nunchaku int4, ControlNet Union 2.1) |
| Build | Release |
| Cases | 24 — passed 24, failed 0 |
| Cumulative wall time | 1189.4 s |

**Capability coverage (24 cases):**

| Capability | Cases |
| --- | --- |
| Qwen-Image 2.1 Turbo text-to-image | `qwen21-turbo-512-cold`, `-512-warm`, `-512-warm2`, `-1024`, `-seed43-512` |
| Qwen-Image 2.1 Base (8 steps, CFG 4, negative prompt) | `qwen21-base-512` |
| Qwen-Image 2.1 + LoRA (DMD2 2-step adapter) | `qwen21-turbo-lora-512` |
| Image edit (reference + mask, strength 0.75) | `qwen21-edit-512` |
| Red Canvas outpainting / LanPaint mode 2 / RGBA output | `qwen21-edit-ex-outpaint-512`, `qwen21-edit-ex-lanpaint-512`, `qwen21-edit-ex-rgba-512` |
| Identity reference (1 and 2 reference images) | `qwen21-identity-512`, `qwen21-identity-multi-512` |
| Z-Image Turbo bf16 | `zimage-bf16-512-cold`, `-512-warm`, `-1024`, `-seed43-512` |
| Z-Image Nunchaku int4 r32 / r256 | `zimage-nunchaku-r32-512`, `-r32-512-warm`, `zimage-nunchaku-r256-512` |
| Z-Image ControlNet Union 2.1 (pose guide, scale 0.65) | `zimage-control-512` |
| Z-Image mask inpainting | `zimage-inpaint-512` |
| Serial queue (`QziGenerationQueue`, 2 jobs) | `queue-2x-zimage-bf16-512` |
| Low-VRAM profile (block swap, fresh engine) | `qwen21-turbo-low-profile-512` |

## 2. Methodology

- **Harness**: `tools/PerformanceBenchmark`, a Release console app referencing the packaged library (`QwenZImage.NET`). Each case constructs a typed request (`QwenImageOptions`, `Qwen21EditExOptions`, `Qwen21IdentityRefOptions`, `ZImageOptions`, `ZImageControlOptions`, `ZImageInpaintOptions`, or the queue API), calls `QziClient.Generate*` with an `IProgress<GenerationProgress>` tracker, validates the output PNG, and writes it to disk.
- **Process isolation**: every engine group (`qwen-high`, `zimage-high`, `qwen-low`) runs in its own child process with a clean CUDA context and VRAM baseline; within a group the engine stays resident across cases so warm latencies are measured against a loaded model, exactly as an application would use it.
- **Latency**: wall time is the `Generate*` call duration. Phase durations come from progress reports: `ModelLoad` (DiT/weights load, including resident-model switches), `Text` (text encoder, including any text-model load on first use), `ImageEncode` (VAE-encoding reference / control / masked images), `DiT` (sampling loop), `VAE` (decode) and `Encode` (PNG encoding). Phase spans are computed from the timestamps of the first progress event of each phase.
- **Resources**: `nvidia-smi` is streamed every 200 ms (`memory.used`, `utilization.gpu`, `power.draw`, `temperature.gpu`); process working set, private bytes and CPU time are sampled in the same loop. GPU baseline is `memory.used` at case start; peak delta is peak minus baseline. Utilization average covers the entire case including CPU-bound/loading phases, so it is a whole-case average, not only the sampling loop. Under WDDM, CUDA device allocations are counted in process private bytes, so "private peak" is not host RAM usage.
- **Quality**: an independent dependency-free PNG decoder (`PngInspector`, supports all five row filters and colour types 2/6) checks PNG validity, dimensions and channels, then computes: mean absolute difference to the left neighbour (`Adjacent Δ`, RGB channels), luma standard deviation, luma Shannon entropy, mean luma gradient (`Sharpness`) and alpha range/values. A pass requires a valid PNG with the expected geometry/channels and `Adjacent Δ < 20` (a real model image measured 1.8–5.3; the deterministic noise reference backend measures about 85). Mask-based edits inherit the preserved source region, which lowers `Adjacent Δ` by construction.
- **Consistency**: repeated identical requests and different-seed controls are compared by SHA-256 and, for repeated requests, by pixel-level metrics on the decoded PNGs (`Δavg`, max difference, identical-pixel share, PSNR). This check is informational and does not affect PASS/FAIL.

## 3. Latency and phase breakdown

Units are seconds. `ImgEnc` = reference/control image VAE encode, `Encode` = PNG encode. `Phase order` is the observed progress-event order.

| Case | Group | Request | Status | Wall (s) | Load | Text | ImgEnc | DiT | VAE | Encode | Phase order | PNG |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| `qwen21-turbo-512-cold` | qwen-high | qwen21 512x512 tier=Turbo steps=8 | PASS | 234.5 | 106.8 | 124.7 | 0.0 | 2.0 | 0.9 | 0.0 | ModelLoad → Text → DiT → VAE → Encode | 787072 |
| `qwen21-turbo-512-warm` | qwen-high | qwen21 512x512 tier=Turbo steps=8 | PASS | 3.9 | 0.0 | 2.1 | 0.0 | 1.5 | 0.3 | 0.0 | Text → DiT → VAE → Encode | 787072 |
| `qwen21-turbo-512-warm2` | qwen-high | qwen21 512x512 tier=Turbo steps=8 | PASS | 2.9 | 0.0 | 1.3 | 0.0 | 1.3 | 0.3 | 0.0 | Text → DiT → VAE → Encode | 787072 |
| `qwen21-turbo-1024` | qwen-high | qwen21 1024x1024 tier=Turbo steps=8 | PASS | 6.2 | 0.0 | 1.3 | 0.0 | 3.3 | 1.5 | 0.0 | Text → DiT → VAE → Encode | 3147060 |
| `qwen21-turbo-seed43-512` | qwen-high | qwen21 512x512 tier=Turbo steps=8 | PASS | 3.0 | 0.0 | 1.3 | 0.0 | 1.4 | 0.3 | 0.0 | Text → DiT → VAE → Encode | 787072 |
| `qwen21-edit-512` | qwen-high | qwen21-edit 512x512 strength=0.75 mask=yes | PASS | 35.3 | 0.0 | 1.8 | 32.2 | 1.1 | 0.3 | 0.0 | Text → ImageEncode → DiT → VAE → Encode | 787072 |
| `qwen21-edit-ex-outpaint-512` | qwen-high | qwen21-edit-ex 512x512 mode=MaskedDenoising rgba=0 margins=64/64/64/64 | PASS | 30.3 | 0.0 | 3.0 | 25.3 | 1.7 | 0.3 | 0.0 | Text → ImageEncode → DiT → VAE → Encode | 787072 |
| `qwen21-edit-ex-lanpaint-512` | qwen-high | qwen21-edit-ex 512x512 mode=LanPaint2 rgba=0 margins=0/0/0/0 | PASS | 31.8 | 0.0 | 1.9 | 26.1 | 3.5 | 0.3 | 0.0 | Text → ImageEncode → DiT → VAE → Encode | 787072 |
| `qwen21-edit-ex-rgba-512` | qwen-high | qwen21-edit-ex 512x512 mode=MaskedDenoising rgba=1 margins=0/0/0/0 | PASS | 27.1 | 0.0 | 1.6 | 24.2 | 1.1 | 0.3 | 0.0 | Text → ImageEncode → DiT → VAE → Encode | 1049236 |
| `qwen21-identity-512` | qwen-high | qwen21-identity 512x512 refs=1 weight=70 | PASS | 25.0 | 0.0 | 12.1 | 8.7 | 3.9 | 0.3 | 0.0 | Text → ImageEncode → DiT → VAE → Encode | 787072 |
| `qwen21-identity-multi-512` | qwen-high | qwen21-identity 512x512 refs=2 weight=70 | PASS | 30.3 | 0.0 | 6.9 | 17.2 | 5.8 | 0.3 | 0.0 | Text → ImageEncode → DiT → VAE → Encode | 787072 |
| `qwen21-base-512` | qwen-high | qwen21 512x512 tier=Base steps=8 | PASS | 72.1 | 65.8 | 3.5 | 0.0 | 2.5 | 0.3 | 0.0 | ModelLoad → Text → DiT → VAE → Encode | 787072 |
| `qwen21-turbo-lora-512` | qwen-high | qwen21 512x512 tier=Turbo steps=8 lora=qwen_image_2.1_DMD2-2steps.safetensors@1 | PASS | 58.4 | 54.8 | 2.0 | 0.0 | 1.3 | 0.3 | 0.0 | ModelLoad → Text → DiT → VAE → Encode | 787072 |
| `zimage-bf16-512-cold` | zimage-high | zimage 512x512 checkpoint=bf16 | PASS | 86.4 | 49.2 | 35.4 | 0.0 | 0.7 | 1.1 | 0.0 | ModelLoad → Text → DiT → VAE → Encode | 787072 |
| `zimage-bf16-512-warm` | zimage-high | zimage 512x512 checkpoint=bf16 | PASS | 5.2 | 0.0 | 4.3 | 0.0 | 0.7 | 0.2 | 0.0 | Text → DiT → VAE → Encode | 787072 |
| `zimage-bf16-1024` | zimage-high | zimage 1024x1024 checkpoint=bf16 | PASS | 8.9 | 0.0 | 4.7 | 0.0 | 2.9 | 1.2 | 0.0 | Text → DiT → VAE → Encode | 3147060 |
| `zimage-bf16-seed43-512` | zimage-high | zimage 512x512 checkpoint=bf16 | PASS | 5.2 | 0.0 | 4.3 | 0.0 | 0.7 | 0.2 | 0.0 | Text → DiT → VAE → Encode | 787072 |
| `zimage-nunchaku-r32-512` | zimage-high | zimage 512x512 checkpoint=nunchaku-r32 | PASS | 44.4 | 38.1 | 4.5 | 0.0 | 0.9 | 0.3 | 0.0 | ModelLoad → Text → DiT → VAE → Encode | 787072 |
| `zimage-nunchaku-r32-512-warm` | zimage-high | zimage 512x512 checkpoint=nunchaku-r32 | PASS | 5.5 | 0.0 | 4.4 | 0.0 | 0.9 | 0.2 | 0.0 | Text → DiT → VAE → Encode | 787072 |
| `zimage-nunchaku-r256-512` | zimage-high | zimage 512x512 checkpoint=nunchaku-r256 | PASS | 53.9 | 47.9 | 4.5 | 0.0 | 0.9 | 0.4 | 0.0 | ModelLoad → Text → DiT → VAE → Encode | 787072 |
| `zimage-control-512` | zimage-high | zimage-control 512x512 checkpoint=bf16 type=pose scale=0.65 | PASS | 186.3 | 47.8 | 34.0 | 41.9 | 62.0 | 0.3 | 0.1 | ModelLoad → Text → ImageEncode → DiT → VAE → Encode | 787072 |
| `zimage-inpaint-512` | zimage-high | zimage-inpaint 512x512 checkpoint=bf16 mask=yes | PASS | 85.5 | 0.0 | 3.0 | 27.6 | 54.6 | 0.2 | 0.0 | Text → ImageEncode → DiT → VAE → Encode | 787072 |
| `queue-2x-zimage-bf16-512` | zimage-high | queue: zimage 512x512 checkpoint=bf16 + zimage 512x512 checkpoint=bf16 | PASS | 7.4 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | Queue (2 jobs, serial) | 1574144 |
| `qwen21-turbo-low-profile-512` | qwen-low | qwen21 512x512 tier=Turbo steps=8 | PASS | 139.9 | 9.6 | 51.6 | 0.0 | 78.0 | 0.6 | 0.0 | ModelLoad → Text → DiT → VAE → Encode | 787072 |

Top-level pass summary: **24/24 passed**, cumulative wall time **1189.4 s**.

## 4. Resource usage

GPU baseline/peak/delta in MiB from `nvidia-smi` (200 ms sampling); utilization in %, power in W, temperature in °C; process working set / private bytes in MiB; CPU as whole-machine percentage.

| Case | GPU baseline (MiB) | GPU peak (MiB) | Peak delta (MiB) | GPU util avg / max (%) | Power max (W) | Temp max (°C) | Working set peak (MiB) | Private peak (MiB) | CPU avg (%) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `qwen21-turbo-512-cold` | 0 | 9958 | 9958 | 2 / 77 | 227 | 48 | 8828 | 18895 | 0 |
| `qwen21-turbo-512-warm` | 9958 | 9958 | 0 | 33 / 100 | 258 | 54 | 8844 | 18902 | 8 |
| `qwen21-turbo-512-warm2` | 9958 | 9958 | 0 | 28 / 100 | 291 | 54 | 8850 | 18904 | 10 |
| `qwen21-turbo-1024` | 9958 | 15222 | 5264 | 67 / 100 | 454 | 60 | 8859 | 24192 | 6 |
| `qwen21-turbo-seed43-512` | 15222 | 15222 | 0 | 22 / 45 | 250 | 50 | 8869 | 24198 | 9 |
| `qwen21-edit-512` | 15222 | 15222 | 0 | 4 / 100 | 295 | 58 | 9604 | 27652 | 24 |
| `qwen21-edit-ex-outpaint-512` | 15222 | 15226 | 4 | 4 / 98 | 294 | 50 | 9611 | 27665 | 28 |
| `qwen21-edit-ex-lanpaint-512` | 15226 | 15226 | 0 | 8 / 100 | 272 | 54 | 9610 | 27671 | 28 |
| `qwen21-edit-ex-rgba-512` | 15226 | 15226 | 0 | 4 / 100 | 293 | 57 | 9622 | 27678 | 31 |
| `qwen21-identity-512` | 15226 | 15234 | 8 | 12 / 100 | 293 | 57 | 9414 | 26045 | 20 |
| `qwen21-identity-multi-512` | 15230 | 15238 | 8 | 10 / 100 | 270 | 59 | 9438 | 26072 | 30 |
| `qwen21-base-512` | 15236 | 15236 | 0 | 7 / 100 | 307 | 60 | 9272 | 24632 | 1 |
| `qwen21-turbo-lora-512` | 15092 | 15092 | 0 | 6 / 100 | 307 | 60 | 9282 | 24497 | 1 |
| `zimage-bf16-512-cold` | 0 | 13034 | 13034 | 3 / 99 | 338 | 56 | 18355 | 33995 | 5 |
| `zimage-bf16-512-warm` | 13034 | 13034 | 0 | 22 / 98 | 272 | 57 | 15139 | 34004 | 36 |
| `zimage-bf16-1024` | 13034 | 15626 | 2592 | 52 / 100 | 454 | 64 | 15154 | 36673 | 22 |
| `zimage-bf16-seed43-512` | 15626 | 15626 | 0 | 20 / 100 | 395 | 60 | 15169 | 36678 | 37 |
| `zimage-nunchaku-r32-512` | 15626 | 15626 | 0 | 5 / 100 | 392 | 57 | 15174 | 36651 | 5 |
| `zimage-nunchaku-r32-512-warm` | 15626 | 15626 | 0 | 22 / 100 | 384 | 57 | 12212 | 28355 | 35 |
| `zimage-nunchaku-r256-512` | 15626 | 15626 | 0 | 4 / 100 | 440 | 58 | 13285 | 29432 | 5 |
| `zimage-control-512` | 15626 | 18762 | 3136 | 4 / 100 | 273 | 46 | 22640 | 46610 | 32 |
| `zimage-inpaint-512` | 18762 | 18762 | 0 | 8 / 99 | 165 | 48 | 21811 | 47172 | 74 |
| `queue-2x-zimage-bf16-512` | 18762 | 18762 | 0 | 32 / 100 | 387 | 63 | 21294 | 46624 | 41 |
| `qwen21-turbo-low-profile-512` | 0 | 3494 | 3494 | 15 / 100 | 83 | 56 | 8873 | 12411 | 1 |

Group peaks: `qwen-high` **15,238 MiB** GPU / 454 W / 60 °C; `zimage-high` **18,762 MiB** GPU / 455 W / 64 °C; `qwen-low` **3,494 MiB** GPU / 83 W / 56 °C.

## 5. Output quality and consistency

| Case | Output | PNG bytes | Adjacent Δ | Luma std | Entropy | Sharpness | Alpha | SHA-256(12) | Determinism / pixel check |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- | --- | --- |
| `qwen21-turbo-512-cold` | 512x512x3 | 787072 | 3.28 | 49.13 | 7.29 | 5.68 | - | `bd190ed206da` | - |
| `qwen21-turbo-512-warm` | 512x512x3 | 787072 | 3.29 | 47.87 | 7.27 | 5.72 | - | `dffd9d808cab` | different; Δavg 2.34, PSNR 34.5 dB; vs qwen21-turbo-512-cold |
| `qwen21-turbo-512-warm2` | 512x512x3 | 787072 | 3.26 | 48.58 | 7.28 | 5.68 | - | `bb4165dfefe2` | different; Δavg 2.64, PSNR 29.2 dB; vs qwen21-turbo-512-warm |
| `qwen21-turbo-1024` | 1024x1024x3 | 3147060 | 2.88 | 63.26 | 7.42 | 4.96 | - | `c34c22fece0f` | - |
| `qwen21-turbo-seed43-512` | 512x512x3 | 787072 | 2.82 | 58.77 | 7.43 | 5.08 | - | `16e34cabe53b` | different(seed) |
| `qwen21-edit-512` | 512x512x3 | 787072 | 0.31 | 30.78 | 6.77 | 0.92 | - | `7278a49372d3` | - |
| `qwen21-edit-ex-outpaint-512` | 512x512x3 | 787072 | 4.36 | 55.22 | 6.81 | 7.39 | - | `c04447048165` | - |
| `qwen21-edit-ex-lanpaint-512` | 512x512x3 | 787072 | 0.31 | 30.82 | 6.77 | 0.94 | - | `ee91ca89adf8` | - |
| `qwen21-edit-ex-rgba-512` | 512x512x4 | 1049236 | 1.84 | 11.78 | 5.57 | 3.17 | 251–255 (5 values) | `4358f92df37d` | - |
| `qwen21-identity-512` | 512x512x3 | 787072 | 3.29 | 54.09 | 7.44 | 4.94 | - | `98ef7e633cde` | - |
| `qwen21-identity-multi-512` | 512x512x3 | 787072 | 3.76 | 66.07 | 7.44 | 5.07 | - | `a1bb080786b8` | - |
| `qwen21-base-512` | 512x512x3 | 787072 | 5.32 | 54.42 | 7.34 | 9.33 | - | `d87021a05838` | - |
| `qwen21-turbo-lora-512` | 512x512x3 | 787072 | 4.96 | 53.27 | 7.36 | 9.08 | - | `3f0c91933586` | - |
| `zimage-bf16-512-cold` | 512x512x3 | 787072 | 3.28 | 60.33 | 7.48 | 5.41 | - | `4ad85d0a1315` | - |
| `zimage-bf16-512-warm` | 512x512x3 | 787072 | 3.28 | 60.33 | 7.48 | 5.41 | - | `4ad85d0a1315` | identical; Δavg 0.00, PSNR 99.0 dB; vs zimage-bf16-512-cold |
| `zimage-bf16-1024` | 1024x1024x3 | 3147060 | 2.48 | 53.37 | 7.49 | 4.27 | - | `25de78bc5d5f` | - |
| `zimage-bf16-seed43-512` | 512x512x3 | 787072 | 2.94 | 58.82 | 7.13 | 4.91 | - | `447cbc2e2235` | different(seed) |
| `zimage-nunchaku-r32-512` | 512x512x3 | 787072 | 3.81 | 52.39 | 7.51 | 6.32 | - | `f4e0f759436c` | - |
| `zimage-nunchaku-r32-512-warm` | 512x512x3 | 787072 | 3.81 | 52.39 | 7.51 | 6.32 | - | `f4e0f759436c` | identical; Δavg 0.00, PSNR 99.0 dB; vs zimage-nunchaku-r32-512 |
| `zimage-nunchaku-r256-512` | 512x512x3 | 787072 | 3.39 | 57.02 | 7.49 | 5.51 | - | `9615c6d93fb7` | - |
| `zimage-control-512` | 512x512x3 | 787072 | 3.57 | 60.56 | 7.64 | 5.97 | - | `dcaaf711a2b2` | - |
| `zimage-inpaint-512` | 512x512x3 | 787072 | 0.78 | 28.92 | 6.66 | 1.49 | - | `79de6be991c7` | - |
| `queue-2x-zimage-bf16-512` | 512x512x3 | 1574144 | 3.14 | 54.27 | 7.37 | 5.21 | - | `34231d2fee5f` | - |
| `qwen21-turbo-low-profile-512` | 512x512x3 | 787072 | 3.29 | 48.70 | 7.28 | 5.72 | - | `2ecfada30de2` | Δavg 1.28, PSNR 36.2 dB; vs qwen21-turbo-512-cold |

Objective quality observations:

- **Real-image verification**: every one of the 24 outputs is a valid PNG with the expected dimensions and channel count; all RGB/RGBA outputs pass the noise check (`Adjacent Δ < 20`). Unconstrained generations show `Adjacent Δ` of 1.84–5.32 and entropy of 7.13–7.64 bits, i.e. rich photographic-style texture rather than the flat/uniform statistics of a noise back-end.
- **Mask-based edits** (`qwen21-edit-512`, LanPaint, `zimage-inpaint-512`) show low `Adjacent Δ` (0.31–0.78) and lower sharpness because most of the image is the preserved source content; this is expected, not a quality regression.
- **RGBA output** is 512×512×4 (colour type 6, 1,049,236 bytes) with alpha spanning 251–255 across 5 distinct values in this case.
- **Determinism**: Z-Image bf16 and Nunchaku repeats are **byte-identical** (`SHA-256` equal, PSNR 99 dB, 100% identical pixels); the Nunchaku r32/r256, ControlNet and inpaint runs also reproduced hashes observed in earlier, separate runs. Qwen-Image 2.1 Turbo text-to-image is **not byte-deterministic** across calls: warm repeats differ in SHA-256 but have `Δavg` 2.34–2.64/255 and PSNR 29.2–34.5 dB, i.e. the same image within CUDA reduction-order noise. Changing the seed changes the image in both families.
- **Low-VRAM equivalence**: `qwen21-turbo-low-profile-512` (block swap) vs the high-profile 512 run at the same seed gives `Δavg` 1.28/255, PSNR 36.2 dB, 32% identical pixels — numerically equivalent, not byte-identical.

## 6. Findings

1. **Warm request latency is interactive.** Qwen-Image 2.1 Turbo: 2.9–3.9 s (512², 8 steps), 6.2 s (1024²), dominated by DiT (1.3–3.3 s) and text encoding (1.3–2.1 s). Z-Image Turbo: 5.2–5.5 s at 512² and 8.9 s at 1024²; its `Text` phase (4.3–4.7 s) dominates at 512² because the text tower runs on every request, while DiT is only 0.7–0.9 s.
2. **Cold start is a one-time weight-upload cost.** Qwen 512² cold: 234.5 s total, of which `ModelLoad` 106.8 s and `Text` 124.7 s (weight upload; the actual 8-step generation is 2.0 s DiT + 0.9 s VAE). Base (8 steps, CFG): 72.1 s (load 65.8 s, generation 5.7 s). LoRA: 58.4 s (load 54.8 s including LoRA merge). Z-Image bf16 cold: 86.4 s (load 49.2 s, text model 35.4 s). Because the engine keeps weights resident, all subsequent requests in the same process complete in single-digit seconds; an earlier pass with a warmer OS page cache measured the Qwen 512² cold start at 111.9 s, so cold-load time varies roughly 1–2× with disk cache state and is not representative of steady-state serving.
3. **Edits and identity references are reference-encode-bound.** Qwen edit family: 27.1–35.3 s wall, of which `ImageEncode` is 24.2–32.2 s (74–91%); DiT is only 1.1–3.5 s. Identity: 25.0 s for 1 reference (`Text` 12.1 s includes vision tower, `ImageEncode` 8.7 s, DiT 3.9 s) and 30.3 s for 2 references (`ImageEncode` 17.2 s, DiT 5.8 s).
4. **ControlNet and mask inpainting are the slowest warm paths and are CPU-bound.** `zimage-control-512` = 186.3 s total (load 47.8 s, text 34.0 s, `ImageEncode` 41.9 s, DiT 62.0 s); `zimage-inpaint-512` = 85.5 s on an already-resident engine (`ImageEncode` 27.6 s, DiT 54.6 s). Measured GPU utilization averages only 4–8% (peak 99–100%), GPU power peaks at 165–273 W (vs 454 W for 1024² sampling) and CPU averages 32–74%. Per the engine source, the Union 2.1 embedder and `before_proj`/`after_proj` projections intentionally stay on the host to save ~560 MiB of VRAM; the 33-channel control context and per-step control hint projections therefore dominate. This is the primary optimisation target if ControlNet/inpainting throughput matters; it is not a GPU-saturation problem.
5. **Low-VRAM profile trades time for VRAM.** At 512² with the same seed, the `low` profile peaks at **3,494 MiB** GPU (vs **9,958 MiB** for `high`, a 65% reduction) and keeps total process working set at 8,873 MiB, at the cost of DiT time 78.0 s (per-block streaming of 31 of 32 layers) versus 1.4–2.0 s when fully resident; the fresh-engine total is 139.9 s (load 9.6 s, text 51.6 s including the text upload, DiT 78.0 s, VAE 0.6 s). Output remains numerically equivalent to `high` (PSNR 36.2 dB).
6. **VRAM envelope on 24 GB.** `qwen-high` needs at most 15.2 GiB (512² resident ~9.7 GiB, 1024² ~14.9 GiB); `zimage-high` needs at most 18.3 GiB (bf16 512² ~12.7 GiB, 1024² ~15.3 GiB, ControlNet adds ~3.1 GiB for the 3.7 GiB Union checkpoint). Every tested path fits an RTX 4090 with at least ~5.7 GiB headroom; the low profile brings Qwen 512² under 3.5 GiB, fitting 8 GB cards.
7. **Power and thermals.** Peak board power across all cases is 454 W (1024² sampling) at 64 °C maximum; 512² warm requests draw 250–395 W. ControlNet/inpaint cases stay at 165–273 W, consistent with their CPU-bound profile.
8. **PNG size is uncompressed.** RGB 512² outputs are exactly 787,072 bytes (raw 512·512·3 + filter bytes + headers), 1024² RGB is 3,147,060 bytes, RGBA 512² is 1,049,236 bytes, and the 2-image queue case is 1,574,144 bytes — i.e. stored (uncompressed) deflate blocks. PNG encoding takes ≤0.1 s; file size is roughly 1.5× a compressed PNG, trading disk/bandwidth for encode speed.
9. **Queue semantics verified.** The 2-job queue case passes with `done=2`, `max_concurrent=1`, 7.35 s summed job time and 7.4 s wall time for two distinct 512² images, confirming serial execution and correct per-job output files.

## 7. Defect found and fixed during benchmarking

The first ControlNet run exposed a native teardown crash: disposing an engine after a ControlNet request terminated the process with `0xC0000005` in `EngineDestroy`. Root cause: `release_zimage()` in `native/src/qzi_engine_backend.c` freed the DiT pipeline (and its GPU context) before the ControlNet weights, whose blocks hold GPU tensors owned by that context, so freeing them dereferenced freed memory. The control blocks are now released before the pipeline, and the engine shuts down cleanly (`EXIT=0`, no crash across the full 24-case run and the repeated smoke runs). This is why the benchmark run uses the rebuilt native library (`artifacts/native/Windows-AMD64-cuda/QwenZImageNative.dll`, `sm_89`, CUDA 13.3).

## 8. Limitations and caveats

- **Single run.** Each case was measured once in this run (with repeated warm cases for determinism). GPU/CPU clock state, background load and OS page cache caused noticeable run-to-run variation, especially for cold loads (e.g. Qwen 512² cold 112–235 s across runs) and CPU-bound ControlNet (DiT 62–113 s). Treat numbers as representative of a fast workstation, not as a benchmark with confidence intervals.
- **Reporting basis.** Objective image metrics (adjacent delta, entropy, sharpness, PSNR) verify that real images are produced and quantify similarity; they do not judge aesthetic quality. Prompt adherence and visual quality are outside this report.
- **Resource accounting.** GPU values are 200 ms samples; utilization averages include non-sampling phases. Private bytes include WDDM-accounted device allocations. Group isolation means each group's first case pays model loads; within-group baselines carry the resident models.
- **Native build toolchain.** The CUDA DLL was rebuilt with CUDA 13.3 + MSVC 14.44. On this machine MSVC 14.52 triggers a `cudafe++` access violation with CUDA 13.3, so `scripts/build-native-cuda.bat` was run with the 14.44 toolset (`set QZI_VCVARS_VER=14.44`, which forwards `-vcvars_ver` to `vcvars64.bat`).

## 9. Reproduce

```bash
dotnet build tools/PerformanceBenchmark -c Release
dotnet tools/PerformanceBenchmark/bin/Release/net10.0/QwenZImage.PerformanceBenchmark.dll \
  --native artifacts/native/Windows-AMD64-cuda/QwenZImageNative.dll \
  --config QwenZImage.config.json \
  --timeout-minutes 25 \
  --out artifacts/performance-benchmark/run
```

The harness writes `report.md`, `report.json` (all metrics, phases, resources, pixel comparisons) and one PNG per case. `--list` prints all case IDs; `--only <id>` runs a subset. On Windows, `scripts/run-performance-benchmark.ps1` (or the double-clickable `scripts/run-performance-benchmark.bat`) wraps build + run into `artifacts/performance-benchmark/latest` with a `run.log`, and temporarily hides `global.json` when the pinned SDK is not installed.
