# QwenZImage.NET 全面审核与升级优化开发文档

> **基线版本**：`QwenZImage.NET v0.3.1` → **已落地发布**：`v0.4.0`（2026-12-03）  
> **实施状态**：P0/P1 核心功能一致性修复、CUDA Kernel/显存池/缓存优化、Native ABI/SDK/WebUI 安全与并发加固已在 `v0.4.0` 落地并通过验证（Windows 参考 `qzi_abi_smoke` 1/1、Windows CUDA `sm_89` `qzi_abi_smoke` 1/1、Linux GCC `ctest` 3/3、.NET 托管测试 255/255）。  
> **对标基线**：Python / Wan2GP / HuggingFace Diffusers（Qwen-Image 2.1 + Z-Image Turbo/Base + ControlNet Union 2.1 + Qwen3-VL）  
> **审核范围**：`engine/`（C/CUDA 推理引擎与量化加载器）、`native/`（C ABI v1 适配层与参考后端）、`src/QwenZImage.NET/`（.NET 10 SDK）、`src/QwenZImage.NET.WebUI/`（ASP.NET Core WebUI / 预处理 / 模型下载）、`tests/` 与 `.github/workflows/`（测试与 CI/CD）。  
> **核心目标**：以 **Python 功能与数值一致性** 为第一优先级，以 **端到端延迟、显存安全（避开 WDDM 换页悬崖）与吞吐优化** 为第二优先级，给出可直接排期落地、逐文件到行号的升级改造设计方案与四级验收门禁。

---

## 目录

1. [执行摘要与核心结论](#1-执行摘要与核心结论)
2. [工程治理原则与回退机制](#2-工程治理原则与回退机制)
3. [功能一致性深度审核与修复方案（P0 阻断级 + P1 对齐级）](#3-功能一致性深度审核与修复方案p0-阻断级--p1-对齐级)
   - [3.1 Qwen-Image 2.1 阻断级缺陷（FUNC-01 ~ FUNC-05, FUNC-10）](#31-qwen-image-21-阻断级缺陷)
   - [3.2 Z-Image 与量化加载器阻断级缺陷（FUNC-06 ~ FUNC-09, FUNC-11）](#32-z-image-与量化加载器阻断级缺陷)
   - [3.3 Qwen-Image 2.1 与 Wan2GP 语义对齐升级（PARITY-01 ~ PARITY-02）](#33-qwen-image-21-与-wan2gp-语义对齐升级)
   - [3.4 Z-Image 功能完整性对齐升级（PARITY-03）](#34-z-image-功能完整性对齐升级)
   - [3.5 低显存 Profile、配置链与校验一致性修复（PARITY-04）](#35-低显存-profile配置链与校验一致性修复)
   - [3.6 预处理、图像解码与 Tokenizer 鲁棒性升级（PARITY-05 ~ PARITY-06）](#36-预处理图像解码与-tokenizer-鲁棒性升级)
4. [全链路性能深度审核与 7 层 ROI 优化方案](#4-全链路性能深度审核与-7-层-roi-优化方案)
   - [4.1 现状性能与内存解剖（RTX 4090 24GB 实测根因）](#41-现状性能与内存解剖rtx-4090-24gb-实测根因)
   - [4.2 L0：消除死算、隐式流同步、显存泄漏与 PNG 拷贝风暴](#42-l0消除死算隐式流同步显存泄漏与-png-拷贝风暴)
   - [4.3 L1：消除磁盘 I/O 与 PCIe 瓶颈（最大单点收益）](#43-l1消除磁盘-io-与-pcie-瓶颈最大单点收益)
   - [4.4 L2：尊重 WDDM / WSL2 显存换页悬崖与显存池治理](#44-l2尊重-wddm--wsl2-显存换页悬崖与显存池治理)
   - [4.5 L3：全链路 BF16/FP16 与原生低比特权重量化常驻](#45-l3全链路-bf16fp16-与原生低比特权重量化常驻)
   - [4.6 L4 / L5 / L6：病理性核函数修复、算子融合与 Tensor Core 升级](#46-l4--l5--l6病理性核函数修复算子融合与-tensor-core-升级)
   - [4.7 编译器、构建选项与 Host 预处理加速](#47-编译器构建选项与-host-预处理加速)
5. [C ABI、.NET 10 SDK、WebUI 架构与安全升级](#5-c-abi-net-10-sdkwebui-架构与安全升级)
   - [5.1 全链路细粒度取消机制](#51-全链路细粒度取消机制)
   - [5.2 C ABI 演进与消除进程级环境变量竞争](#52-c-abi-演进与消除进程级环境变量竞争)
   - [5.3 .NET 10 SDK 并发竞态根治与零拷贝内存治理](#53-net-10-sdk-并发竞态根治与零拷贝内存治理)
   - [5.4 WebUI 安全漏洞修复与功能体验补齐](#54-webui-安全漏洞修复与功能体验补齐)
6. [四级数值对齐门禁、性能回归体系与 CI/CD 改造](#6-四级数值对齐门禁性能回归体系与-cicd-改造)
7. [分阶段实施路线图（M1 ~ M4）与验收清单](#7-分阶段实施路线图m1--m4与验收清单)

---

## 1. 执行摘要与核心结论

本次对 `QwenZImage.NET` 进行了跨 **C/CUDA 推理引擎、量化加载器、C ABI 控制层、.NET 10 SDK、WebUI 预处理/下载器、测试与 CI/CD** 六大层的代码级逐行审计。

### 1.1 审核总体评价

- **架构基础扎实**：进程内源生成 P/Invoke（`LibraryImport`）、无 Go/HTTP/JSON 跳转、双平台 NuGet RID 打包、C ABI v1 增量能力位（`0x3F`）、反向回调令牌封边（`CallbackScope`）以及无三方依赖核心包的分层设计清晰且可维护。
- **但存在大量隐藏的“静默功能/数值失真”与“数量级性能悬崖”**：
  1. **功能一致性层面**：定位到 **11 个 P0 阻断级正确性/数值缺陷** 与 **6 大类 P1 与 Python/Wan2GP 语义缺口**。其中多项缺陷直接导致数学错误或静默数据损坏（如 Qwen21 前缀注意力在线 Softmax 产生 `NaN`、Qwen21 文本塔前向之前错切 `drop_idx=14`、多图身份参考视觉输入全部覆盖为最后一张、Base CFG + IdentityRef 100% 崩溃、Z-Image 文本塔 `hidden_states[-2]` 错层、Z-Image VAE 编码累计 7 像素偏移、FP8 E4M3FN 把 `256..448` 映射成 `INF/NaN`、GGUF `Q4_0/Q4_1/Q5_0/Q5_1` 反量化覆写前半块、`Q2_K/Q3_K` 输出未初始化垃圾）。
  2. **性能层面**：完整定位了 RTX 4090 上 **Qwen21 单图 122–193 s**、**Z-Image 冷启动 118 s / 切换 62–86 s / 热运行 10.2 s**、**主机虚拟内存提交飙至 45 GiB** 以及 **1024² 触发 WDDM 换页悬崖** 的根因。仅修复 L0–L1 级工程问题（不含高难度手写 SASS），即可实现 **热推理 5×–10× 提速、冷启动与切换 3×–10× 提速、内存占用下降 60%–75%**。
  3. **工程与安全层面**：定位到 1 处高危本地 PNG 文件任意读取漏洞（`identity_refs` 路径穿透）、1 处 CSRF 状态修改 GET 端点（`GET /api/unload`）、全链路取消失效、队列 `WatchAsync` 竞态根因、以及全仓库缺失 Python 冻结张量数值对齐门禁与 CUDA CI 编译验证。

### 1.2 核心收益预估总览（RTX 4090 24GB + 32GB RAM，目标值）

| 场景 | 当前基线（实测/推算） | M1–M2 完成后（L0+L1+L2） | M3–M4 完成后（L3–L6 全优化） | 核心驱动项 |
|---|---:|---:|---:|---|
| **Qwen21 Turbo 512²（热）** | ~126.9 s（含每次读盘 6.9 GB 文本塔） | **~4.5–7.0 s** | **~2.0–3.5 s** | 文本塔常驻 VRAM/Pinned + 修复单线程核 + KV Cache + 算子融合 |
| **Qwen21 Turbo 1024²（热）** | ~122.8 s | **~10–14 s** | **~4.5–7.0 s** | 文本塔常驻 + VAE BF16/Tensor Core + QKV/MLP 量化共享 |
| **Qwen21 Base + Neg（热）** | ~192.5 s（读盘 2×6.9 GB） | **~16–24 s** | **~7.5–12 s** | 文本塔常驻 + 前缀 KV Cache 复用 + 算子融合 |
| **Qwen21 IdentityRef（多图）** | 数值损坏 + 108 次 PCIe 往返 | **数值对齐 + ~12–18 s** | **~6–9 s** | 修复 NaN/覆盖/掩码 + Vision 全 GPU 化 + VAE GPU 编码 |
| **Qwen21 `LOW` 低显存（8–12 GB 卡）** | 同步读盘 58 GB/图（turbo）~580 GB（base） | **提速 5×–15×** | **接近常驻 85% 速度** | 双流异步 Pinned RAM 块预取 + Tiled VAE |
| **Z-Image BF16 1024²（冷 / 切换）** | 118.2 s / 62–86 s | **~18–28 s / ~4–8 s** | **~10–15 s / ~3–5 s** | 复用 `detach_text`/`adopt_text` + Pinned 异步加载 + mmap |
| **Z-Image BF16 1024²（热）** | ~10.2 s | **~3.0–4.5 s** | **~1.5–2.5 s** | Z-Text 上 GPU + 消除 264 次流同步 + Z-VAE 常驻/BF16 + 修复 1-thread 核 |
| **Z-Image ControlNet / Inpaint** | 392 次 H2D/D2H + 45 GiB 内存提交 | **内存 ≤ 14 GiB，提速 3×–5×** | **提速 5×–8×** | 释放主机重复权重 + Hints 全 GPU 化 + GPU VAE 编码 |
| **输出 PNG 大小（1024² RGB）** | 3.15 MB（无压缩） | **0.6–1.2 MB** | **0.6–1.2 MB** | 零拷贝 CRC + 可选 DEFLATE 压缩 |

---

## 2. 工程治理原则与回退机制

参照原生 CUDA 迁移最佳实践，本次升级全程强制执行以下四条纪律：

1. **正确性优先于速度**：在合并任何性能优化 PR 之前，必须先建立 Python（Wan2GP / Diffusers）冻结参考 `.bin` 张量库与 L1–L4 自动化对齐测试；P0 数值缺陷必须在 M1 全部清零。
2. **每个激进优化必须配环境变量开关**：所有核函数替换、精度切换、缓存复用、异步预取均通过 `QZEN_*_ENABLE=0`（默认 `1`）受控，确保线上出现偏差时可一键 A/B 二分回退（详见第 6.2 节开关总表）。
3. **生产尺寸 + 冷热双轮（`rep 1` / `rep 2`）验证**：禁止以 256×256 小图结果外推 1024×1024 / 2048×2048 性能；每次性能验收必须同时记录冷启动（`rep 1`）与热运行（`rep 2`）延迟、峰值 VRAM（`cudaMemGetInfo` + NVML）与主机私有提交量，以暴露显存碎片、内存泄漏与 WDDM 换页。
4. **共享 GPU 解耦验证**：若研发机 GPU 存在其他负载，先隔离验证单算子（L1）、单模块（Text/Vision/VAE/2–4 层 DiT，L2），待 GPU 空闲再跑全模型 E2E 记分卡（L4）。

---

## 3. 功能一致性深度审核与修复方案（P0 阻断级 + P1 对齐级）

### 3.1 Qwen-Image 2.1 阻断级缺陷

#### `[FUNC-01]` Qwen21 文本塔 `drop_idx = 14` 在 Transformer 前向**之前**错误截断
- **位置**：`engine/src/qzen_qwen21_text.c:208-219, 276-326`、`engine/src/qzen_qwen21_text.h:26`、`native/src/qzi_engine_backend.c:781-810, 831-857`
- **根因**：`qzen_qwen21_text_encode()` 与 `qzen_qwen21_text_encode_vision()` 在调用 `qzen_qwen21_text_forward*()` **之前**就把前 `QZEN_QWEN21_TEXT_DROP`（14 个系统提示 token：`<|im_start|>system\nComprehend and analyze the provided prompt.<|im_end|>\n`）直接 `memcpy` 裁掉。在 Wan2GP（`models/qwen21/prompt.py`）与 Diffusers（`pipeline_qwenimage.py`）中，**完整序列（含系统提示）**必须先经过全部 36 层 Qwen3-VL，再对输出 `hidden_states[drop_idx:]` 切片。当前做法导致：
  1. 全部用户/视觉 token 丢失前 14 个系统上下文 KV（包括关键的 attention sink token 0）；
  2. 所有 token 的 1D/3D mRoPE 位置整体偏移 `-14`；
  3. 影响**每一次** Qwen21 生成（文生图、编辑、身份参考）。
- **额外对齐核查点**：`qzen_qwen21_text.c:629-649` 与 `1345-1388` 跑完 36 层且跳过 `model.norm`。必须在 M1 冻结 Wan2GP Qwen3-VL 文本塔输出，确认其抽取点是 `hidden_states[-2]`（L34 后）、L35 pre-norm 还是 `hidden_states[-1]`（post-`model.norm`），并在代码中与 Python 逐张量对齐（`cos >= 0.9995`）。
- **修复方案**：
  1. `qzen_qwen21_text_encode()` / `encode_vision()` 输出完整 token 序列以及动态计算的 `drop_idx`（定位 `<|im_start|>user\n` 后的首个 token，不再硬编码 `14`）；
  2. `qzen_qwen21_text_forward()` / `forward_vision_ex()` 对完整序列计算 1D/3D mRoPE 与全部 Transformer 层；
  3. 前向结束后仅拷贝 `hidden[drop_idx .. total-1]` 作为 `text_embed` 输出，同时将 `pad_pos[i]` 减去 `drop_idx` 再交给 DiT 的 4-slot 布局器；
  4. 提供开关 `QZEN_Q21_POST_DROP=1`（设 `0` 可复现旧行为用于回归对照）。

#### `[FUNC-02]` Qwen21 GPU 前缀注意力 `qzen_prefix_limited_bf16_kernel` 在线 Softmax 数学错误（必现 NaN）
- **位置**：`engine/src/qzen_gpu.cu:12897-12908`
- **现状代码**：
  ```cuda
  if (score > maximum) {
      factor = __expf(maximum - score);
      maximum = score;
      total *= factor;
      for (uint32_t d = 0; d < head_dim; d++) accumulator[d] *= factor;
  } else {
      factor = __expf(score - maximum);
  }
  total += factor; // BUG: score > maximum 分支应加 1.0f，而非 factor！
  for (uint32_t d = 0; d < head_dim; d++)
      accumulator[d] += factor * qzen_bf16_bits_to_f32(value[kbase + d]); // BUG: 应加 1.0f * V！
  ```
- **影响**：当 `j == 0` 时 `maximum = -INFINITY`，`factor = __expf(-INFINITY) = 0.0f`；对于行 0（`keys == 1`），`total = 0.0f`，最终 `1.0f / total` 在**每一层 DiT** 产生 `NaN`；对于任意行 `r > 0`，每逢出现新的最大注意力分数时，该最大键值本应权重为 `1.0`，实际被乘以 `exp(old_max - new_max) ≈ 0` 几乎抹零，严重破坏 `IdentityRef` 注意力。
- **修复方案**：
  - 将 `score > maximum` 分支的当前项权重改为 `float w = 1.0f;`（`else` 分支 `float w = __expf(score - maximum);`），随后 `total += w; accumulator[d] += w * v;`。
  - 同时按第 4.6 节将该 1-thread-per-block 核函数重构为 warp/block 并行 FlashAttention 核（支持 per-row `key_limit`），彻底消除寄存器溢出与 3.1% warp 利用率。

#### `[FUNC-03]` Qwen21 多图身份参考（`reference_count > 1`）视觉缓冲覆写 Bug
- **位置**：`native/src/qzi_engine_backend.c:1238-1262`
- **根因**：循环外只分配了一块 `visual_canvas`（第 1238 行），循环内 `index = 0..reference_count-1` 每次都重采样写入同一块 `visual_canvas` 并把 `visual_rgb[index] = visual_canvas`（第 1256 行）。结果 `qzen_qwen21_vision_forward()` 收到的 `N` 张图指针全部指向**最后一张参考图**，而下方 VAE 循环（第 1380–1424 行）编码的是各自不同的参考图，造成多图身份参考的视觉语义与 VAE latent 彻底错位。
- **修复方案**：为每张参考图分配独立缓冲（或按 `reference_count * per_image_bytes` 一次性分配连续 slab 并按 `visual_canvas + index * stride` 切片），在 `done:` 统一释放；并在单元测试/回归矩阵中增加 2–3 张不同特征参考图的数值与视觉断言。

#### `[FUNC-04]` Qwen3-VL 视觉塔缺少每图 `cu_seqlens` 分块对角注意力掩码
- **位置**：`engine/src/qzen_qwen21_vision.c:292-323`（CPU）、`792-797`（GPU）
- **根因**：当 `count > 1` 时，多张参考图的 patch 拼接成一个连续 `seq` 输入 27 层视觉 Transformer，每张图各自使用从 `(0,0)` 开始的 2D 轴向 RoPE，但自注意力未按每图区间 `[cu_seqlens[i], cu_seqlens[i+1])` 隔离，导致图 1 与图 2 的 patch 跨图互相注意且位置编码重叠。
- **修复方案**：在视觉塔 CPU/GPU 自注意力中传入 `cu_seqlens[0..count]`，按每张图的 patch 区间独立执行 SDPA（GPU 侧按图循环调度 FlashAttention 或在核内按 `image_id` 边界截断），保证每张参考图只与自身 patch 交互，与 HuggingFace `Qwen3VLVisionAttention` 完全一致。

#### `[FUNC-05]` Qwen21 Base CFG + IdentityRef 100% 崩溃
- **位置**：`native/src/qzi_engine_backend.c:1313-1337`、`engine/src/qzen_qwen21_pipeline.c:485-490`、`engine/src/qzen_qwen21_dit.c:250-307`
- **根因**：Base 模式下负向分支使用纯文本编码（`image_pad_mask = NULL`），但 `qzen_qwen21_pipeline.c:485-490` 仍把正样本的 `ref_count > 0` 传给负向 DiT；`qzen_qwen21_dit.c:250-307` 走到 `legacy = 1` 分支却未在 `prefix_rows`/`tokens` 中预留 `ref_tokens`，导致第 303 行 `image_cursor != ref_tokens + target_tokens` 必然报 `"joint layout bookkeeping mismatch"`。
- **修复方案**：
  - 按 Wan2GP Base CFG 语义确认无条件分支是否携带参考图（通常无条件分支同样编码空提示词+参考图以保留身份锁，或明确不传 `ref_latents` 即 `ref_count = 0`）；
  - 同时修复 `qzen_qwen21_dit.c:250-307` 的 `legacy` 布局计数，使其在 `image_pad_mask == NULL && ref_count > 0` 时正确预留 `ref_tokens`（或禁止矛盾参数组合并给出清晰断言），确保 Base CFG + IdentityRef 稳定运行。

#### `[FUNC-10]` Qwen3-VL 视觉塔 CPU 路径不可用且与 GPU 不一致
- **位置**：`engine/src/qzen_qwen21_vision.c:467-544`
- **根因**：(1) 第 `481, 510, 539, 544` 行权重名遗漏 `.weight` 后缀，加载第 0 层即 100% 失败；(2) Deepstack 特征在注意力后、`norm2` + MLP **之前**提取（第 516–525 行），与 GPU 路径（第 1098–1109 行，全 block 后）及 Qwen3-VL 官方定义不一致；(3) `norm1`/`norm2` 在 token 循环内逐 token 读盘（第 467–480, 526–538 行）。
- **修复方案**：补齐 `.weight` 后缀、将 Deepstack 提取移至完整 block 之后、将 norm 加载提到 layer 级循环之外，并补充 CPU vs GPU 单图/多图对齐测试（`cos >= 0.9995`）。

---

### 3.2 Z-Image 与量化加载器阻断级缺陷

#### `[FUNC-06]` Z-Image 文本塔 Qwen3-4B `hidden_states[-2]` 错层（Off-by-One）
- **位置**：`engine/src/qzen_zimage_text.c:83, 368-369, 409, 500-501`、`engine/src/qzen_zimage_text.h:22-23`、`engine/src/qzen_zimage_pipeline.c:375`
- **根因**：HuggingFace `Qwen3Model.forward(output_hidden_states=True)` 返回长度为 `37` 的元组：`[0]=embed`，`[1..35]=第 0..34 层输出`，`[36]=model.norm(第 35 层输出)`。因此 Diffusers / Wan2GP `pipeline_z_image.py` 取用的 `hidden_states[-2]` 实际为 `all_hidden_states[35]`（**执行前 35 层即 `layer 0..34`，跳过第 35 层与 `model.norm`**）。当前代码误解为“全部 36 层执行完后跳过 `model.norm`”，多跑了第 35 层！
- **修复方案**：将默认执行层数由 `config->layers`（36）修正为 `config->layers - 1`（35，可通过 `QZEN_ZTEXT_LAYERS=36` 回退对比），并用 L2 Python 参考张量验证 `cos >= 0.9998`（不仅对齐画质，还直接节省 1/36 文本编码计算量）。

#### `[FUNC-07]` Z-Image VAE 编码器下采样填充偏差（累计 7 像素位移）
- **位置**：`engine/src/qzen_zimage_vae.c:536-577`（`L562, L567`）
- **根因**：`zvae_conv3x3_stride2_forward` 采用对称 `padding=1`（`iy = 2*y + ky - 1`, `ix = 2*x + kx - 1`），而 Diffusers / Flux / Z-Image `AutoencoderKL` 的 `Downsample2D` 采用**非对称填充 `(left=0, right=1, top=0, bottom=1)`** + `Conv2d(stride=2, padding=0)`，即 `iy = 2*y + ky`, `ix = 2*x + kx`。经过 3 次下采样后，编码出的 ControlNet/Inpaint latent 相对原图与 mask 向右下方系统性偏移 `1 + 2 + 4 = 7` 像素！
- **修复方案**：将 `iy` / `ix` 改为 `2*y + ky` 与 `2*x + kx`（保留 `QZEN_ZVAE_ENC_SYMM_PAD=1` 回退开关），并在后续 GPU VAE 编码器实现中严格使用相同的非对称填充。

#### `[FUNC-08]` FP8 `E4M3FN` 解码错误与缩放因子缺失
- **位置**：`engine/src/qzen_weights.c:48-104`
- **根因**：
  1. 第 53 行：`if (exp == 15) return mant == 6 ? sign * NAN : sign * INFINITY;` —— OCP/PyTorch `float8_e4m3fn` **没有无穷大**，仅 `exp == 15 && mant == 7`（`0x7F`/`0xFF`）为 `NaN`，而 `exp == 15, mant == 0..6` 是合法有限值 `±256, ±288, ±320, ±352, ±384, ±416, ±448`！当前代码把绝大多数缩放后大权重静默毁为 `±INF/NaN`；
  2. `fp8_scale_for()`（第 68–104 行）未探测 `weight_scale_inv`（128×128 分块缩放）和 ComfyUI `scale_weight`，且无论缩放张量维度如何只读 `values[0]`，静默丢弃逐行/逐块缩放因子。
- **修复方案**：
  1. 修正 `fp8_e4m3_to_f32`：`if (exp == 15 && mant == 7) return sign * NAN;`，其余 `exp == 15, mant < 7` 统一走正常公式 `sign * ldexpf(1.0f + (float)mant / 8.0f, exp - 7)`；
  2. 扩展 `fp8_scale_for` 支持 `weight_scale`、`scale_weight`、`weight_scale_inv`（区分 `scale` 乘与 `scale_inv` 乘/除语义），并按缩放张量形状支持 per-tensor `[1]`、per-row `[out, 1]` 与 blockwise `[ceil(out/128), ceil(in/128)]` 反量化与原生 FP8 推理。

#### `[FUNC-09]` GGUF 反量化数据损坏与偏移错误
- **位置**：`engine/src/qzi_gguf.c:88-89, 766-874`、`engine/src/qzen_weights.c:328-346, 438-442`
- **根因**：
  1. `dequant_q4_0` / `dequant_q4_1` / `dequant_q5_0` / `dequant_q5_1`（`qzi_gguf.c:766-826`）：第二个 `for (int index = 0; index < 16; index++)` 循环仍使用宏 `DEQUANT_EMIT(...)` 写入 `destination[index]`，导致高 4 位覆写了 `[0..15]` 而 `[16..31]` 全是未初始化垃圾内存！
  2. `Q2_K` / `Q3_K`（`qzi_gguf.c:88-89, 858-874`）：`layout_of()` 允许打开，但 `dequant_block()` 的 `switch` 漏掉这两种类型直接 `default: break;`，静默产出全垃圾权重；
  3. `qzen_weights.c:438-442`：`load_tensor()` 对 GGUF 张量把 `tensor->file_offset`（GGUF 中存的是**张量下标**而非文件字节偏移）传给 `qzen_gpu_tensor_load_bf16()`；
  4. `qzen_weights.c:328-346`：4 槽 `gguf_slots` 环形缓冲非线程安全，且 GGUF 中 F32/F16 norm 张量被 Z-Image 仅接受 BF16 的读取器拒绝。
- **修复方案**：
  1. 修复四个 `dequant_q{4,5}_{0,1}` 函数的写索引（改为 `destination[16 + index]` / `bf16_destination[16 + index]`）；
  2. 补齐标准 GGML `dequant_q2_k()` 与 `dequant_q3_k()` 实现，并在 `default:` 返回明确错误码而非静默继续；
  3. 对 GGUF 来源禁止走 raw safetensors `file_offset` 直读路径；为 Z-Image 读取器统一支持 F32/F16/BF16 自动转换（`qzen_weight_read_bf16`），并消除 4 槽共享环形缓冲；
  4. 增加覆盖全部 13 种 GGUF 量化类型的单元测试，与 `llama.cpp`/`ggml` 参考反量化结果逐元素比对（`max_abs_diff <= 1e-6`）。

#### `[FUNC-11]` 内存安全缺陷：空指针解引用、双重释放与缓存 ABA
- **位置与根因**：
  1. `engine/src/qzen_zimage_pipeline.c:217-238`：`qzen_zpipe_load()` 在检查 `if (!ok)`（第 235 行）之前就调用 `zpipe_upload_gpu(pipe)` 且 `ZPIPE_TRACE` 解引用 `pipe->x_embedder.weight[0]`，任一权重加载失败即崩溃；
  2. `engine/src/qzen_nunchaku.c:185-200, 400-410, 651-692`：全局 `cache`/`pack_cache` 永不释放（泄漏 45–157 MB），且按 `store` 指针地址判等存在 **malloc 指针复用 ABA 问题**（切换 checkpoint 可能返回上一个模型的旧权重）；
  3. `engine/src/qzen_qwen21_dit.c:948, 974`：块加载失败时 `free(key_limits)` 未置 `NULL`，随后 `goto done;` 双重释放；
  4. `engine/src/qzen_qwen21_vae.c:596-603, 859-860, 1490-1492`：`realloc` 失败路径双重释放/内存泄漏、`ftell() == -1` 强转 `size_t` 堆损坏、GPU 解码中途失败未关闭 `qzen_gpu_begin()`、Windows 混合路径分隔符 `D:/a\b` 导致 `vae_config.json` 查找失败；
  5. `engine/src/qzen_zimage_pipeline.c:268-287`：文本加载失败重试时泄漏上次 `pipe->tokenizer`；
  6. `engine/src/qzen_zimage_vae.c:518`：`width == 1` 时 `zvae_conv3x3_forward` 越界读取；`qzen_zimage_vae.c:474` 与 `qzen_gpu.cu:8512` 的 GroupNorm 单遍方差未做 `fmaxf(variance, 0.0f)` 保护。
- **修复方案**：逐项修复上述空指针/双释放/泄漏，将 Nunchaku 缓存绑定到 `qzen_weight_store` 实例生命周期内（附带单调 `store_id` 销毁即释放），并启用 ASan/UBSan 在 Linux CI 跑通所有边界失败用例。

---

### 3.3 Qwen-Image 2.1 与 Wan2GP 语义对齐升级

#### `[PARITY-01]` Qwen21 `Edit` / `EditEx` 升级为 Wan2GP Condition-Prefix + Qwen3-VL 视觉塔架构
- **现状问题**：`GenerateQwen21Edit` 与 `GenerateQwen21EditEx`（`native/src/qzi_engine_backend.c:1128-1626`）目前仍走纯 **img2img**（参考图直接编码为 `init_latent` 加噪，完全不经由 Qwen3-VL 视觉塔与 DiT 4-slot 条件前缀），与 Wan2GP 的 Qwen-Image 2.1 编辑管线存在本质语义差距。直接后果：
  1. 指令式编辑（换装、去物体、风格迁移）与初始 latent 强冲突；
  2. **Red Canvas 外扩缺陷**（`engine/src/qzen_qwen21_pipeline.c:411-454, 510-520`）：(a) 红色 `#FF0000` 边距在 `sigma[0] = 1.0` 时被 `(1 - 1.0)*init + 1.0*noise` 完全抹成纯噪声，模型根本看不到红边却被提示“移除红边”；(b) `first_step > 0` 时保留区从 `sigma[first_step]` 起步，但步 0 按 `sigma[0] = 1.0` 送入 DiT，随后第 516 行又把保留区钉到 `sigma[1] = 0.978`（噪声不降反升）；(c) `masked_steps` 计数多加了 `first_step`；
  3. **LanPaint**（`qzen_qwen21_pipeline.c:190-226`）：`q21_lp_target` 调用 `q21_velocity()` 而非 `q21_velocity_refs()`，无法与条件前缀协同，且在 `sigma=1.0` 步 0 白跑完整内循环；
  4. **高清参考模糊**：`encode_reference_capped()`（`qzi_engine_backend.c:346-426`）把 `> 768 px` 参考图先缩小再编码后双线性放大 64 通道 latent，导致 1024² 以上非重绘区域发糊。
- **升级设计**：
  1. **统一条件前缀编辑管线（默认模式）**：在 `Edit` / `EditEx` 中复用已实现的 Qwen3-VL 视觉塔 + 4-slot Joint DiT（`image_refs` 条件前缀），将参考图（或 Red Canvas 合成图）编码为条件前缀 token，生成画布从纯噪声起步；有 mask 时在去噪过程中结合 mask 轨迹锁定保留区或接入 `q21_velocity_refs` 驱动 LanPaint；
  2. **兼容回退**：新增编辑策略标志（如 `EditStrategy = ConditionPrefix | Img2Img`，默认 `ConditionPrefix`；同时保留环境变量 `QZEN_Q21_EDIT_LEGACY_IMG2IMG=1`），同步修正 legacy img2img 路径的步 0 噪声倒挂与 `masked_steps` 偏移；
  3. **取消模糊放大**：随第 4.4 节完成 GPU + Tiled VAE 编码后，编辑参考图按目标原生分辨率精确编码，不再缩小再双线性放大 latent；
  4. **扩展 RGBA**：允许 T2I、IdentityRef 与 Edit 均可选启用 RGBA 4 通道解码，并支持将带透明通道的 RGBA 参考图直接送入 VAE 编码器第 4 通道（当前 `qzen_qwen21_vae.c:784` 硬编码 `1.0f`）。

#### `[PARITY-02]` 文本 mRoPE 缓存、LoRA 完整兼容、`cfg_norm` 与参考图 `smart_resize`
1. **修复 GPU 文本塔 3D mRoPE 缓存污染**（`engine/src/qzen_qwen21_text.c:1278-1304`）：在 `q21_text_gpu` 上下文记录 `int rope_is_3d;` 标记，当视觉提示（3D mRoPE）后紧跟同长度纯文本提示时强制重写 1D RoPE 表。
2. **LoRA 全能力升级**（`engine/src/qzen_qwen21_dit.c:1690-1969`）：
   - **解除 rank=32 硬编码**（`L1798`），动态支持任意 rank（4 / 8 / 16 / 32 / 64 / 128 / 256）；
   - **解除 BF16-only 限制**（`L1778`），支持 `BF16`、`F16`、`F32` 权重；
   - **扩展目标模块与命名解析**（`L1902-1959`）：支持 `attn.{to_q,to_k,to_v,to_out.0}` + `img_mlp.*` / `txt_mlp.*`、同时识别 `lora.down`/`lora.up`、`lora_A`/`lora_B`、Kohya 前缀及逐层 `*.alpha` 张量；放宽“必须恰好 128/128 全部命中”的僵化拒绝，改为统计命中数并仅在 0 命中时报错；
   - **支持多 LoRA 叠加**：允许传入最多 4–8 个 `(name, scale)` 顺序融合；
   - **兼容 `LOW`/`LOWEST` 逐块换入换出**：在 `stream_blocks=1` 模式下，将小体积 LoRA 权重（~100–300 MB）常驻在 Pinned Host RAM 或 VRAM，在每层换入后即时叠加（或采用融合低秩支路 `y += (x @ A) @ B`，无需改写 INT8 基座权重！），彻底解除 `qzi_engine_backend.c:730-731`“带 LoRA 强制回退常驻导致小卡 OOM”的限制。
3. **补齐 `cfg_norm`（CFG 范数重缩放）与 `guidance == 1.0` 短路**：
   - Base 模式下 `guidance == 1.0f` 时跳过负向文本编码与第二遍 DiT（节省 50% 算力）；
   - 在 `qzen_qwen21_pipeline.c:493-496` 增加可配 `cfg_norm`：`v_cfg = v_neg + g*(v_pos - v_neg); v_out = v_cfg * (norm(v_pos) / max(norm(v_cfg), 1e-8))`（按 Wan2GP/Diffusers 默认开启，配 `QZEN_Q21_CFG_NORM=0` 回退）。
4. **身份参考 `smart_resize` 与逐图权重**：
   - 在 `qzi_engine_backend.c:432-453` 支持保持每张参考图自身宽高比的 Qwen3-VL `smart_resize`（对齐 32 像素倍数且满足总 patch 预算，如 10 张图自动分配预算避免超 4096 token 上限直接报错），替代当前“全部按输出画布比例中心裁剪”（9:16 人像配 16:9 画布时裁掉 68% 画面）；
   - 预留逐参考图 `ref_weights[]`（相对尺寸/token 预算配比）。

---

### 3.4 Z-Image 功能完整性对齐升级

#### `[PARITY-03]` Z-Image 全套能力补齐
1. **修复 Z-Image Inpaint 未遮罩像素泄露 & 分离控制图/底图**（`native/src/qzi_engine_backend.c:1866-1986`）：
   - 现状：`qzi_zimage_inpaint_request` 只有单张 `control_rgb`，却同时把**未遮罩的原图**编码进 `control_latent`（通道 0..15）并把 `rgb*(1-mask)` 编码进 `inpaint_latent`（通道 17..32），导致重绘区原像素直接从通道 0..15 泄露。
   - 修复：支持可选独立 `inpaint_source_rgb`（或当未提供结构控制图时将通道 0..15 清零进入纯重绘模式，对齐 Wan2GP `pipeline_z_image.py`），并核对 mask 下采样策略（提供 `nearest` 与 `area` 两种模式，默认对齐 Wan2GP `nearest` 避免硬边界不一致）。
2. **核查并消除 ControlNet Union 2.1 疑似双遍计算**（`engine/src/qzen_zimage_pipeline.c:743-832`）：
   - 现状：`zpipe_control_hints_compute` 先跑一遍 `context_refiner` + `noise_refiner`（随后主 DiT 又重跑一遍！），且把 15 层 `control_layers` 在 `seq_x` 上跑一遍、再在 `[c | cap_buf]` 上**重跑第二遍**。
   - 升级：逐行对照 Wan2GP `ZImageControlTransformer2DModel`（`use_separate_control_refiner=True`），复用主 DiT 的 `context_refiner`/`noise_refiner` 输出，消除重复计算并用 L2 冻结张量验证 hints 误差 `cos >= 0.9995`。
3. **修复 Z-Image 逐组件替换（BF16 / FP8 / GGUF）硬编码陷阱**：
   - `engine/src/qzen_zimage_text.c:41, 156` 与 `engine/src/qzen_zimage_control.c:164, 171` 不再硬编码 `qzen_zimage_linear_load_quanto()`，统一改走 `qzen_zimage_linear_load_auto()`（自动识别 Quanto INT8 / Plain BF16 / F16 / F32 / FP8 / GGUF）；
   - `qzen_zimage_dit.c:44` 与 `qzen_zimage_pipeline.c:54` 允许读取 F32/F16/FP8/GGUF 的 norm、bias 与 `x_pad_token`/`cap_pad_token` 并自动转为 BF16；
   - 在加载 Nunchaku 路径接入已存在但未调用的 `qzen_weight_svdq_identify()`（`qzen_weights.c:553`），明确提示 FP4 不受支持（或规划 M4 支持 NVFP4 E2M1 + E4M3 micro-scales）。
4. **补齐 Z-Image Base / CFG / 自定义步数与 Shift / Z-Image LoRA**：
   - 放开 `ZImageOptions` 支持 `Tier`（`turbo` / `base`）、`Steps`、`Guidance`、`Shift`、`NegativePrompt`、`Lora`、`LoraScale`；
   - 在 `qzen_zimage_pipeline.c` 增加 CFG 批/双遍评估与动态 shift 支持；
   - 实现 Z-Image DiT LoRA 加载（兼容 BF16/Quanto/Nunchaku 线性层）。
5. **可选 PyTorch 兼容 RNG**：增加 `RngMode`（默认保持现有确定性以兼容已有测试，新增 `PyTorchPhilox` 选项使同 seed 初噪声与 PyTorch CUDA 逐元素一致，便于 L4 端到端图像对比）。

---

### 3.5 低显存 Profile、配置链与校验一致性修复

#### `[PARITY-04]` 打通配置、显存 Profile 与跨层校验的 5 处断裂
| # | 断裂位置 | 现状问题 | 修复方案 |
|---|---|---|---|
| 1 | `qzi.c:961-988, 1086-1088` vs `qzi_engine_backend.c:1073-1075` | 未设 `QZI_MEMORY_PROFILE` 时，`qzi.c` 记为 `AUTO`（8 GB 卡计划返回 `LOW`），但 `qzi_engine_backend.c` 仍默认 `HIGH`（不开启块换入换出），造成计划与执行分裂并引发小卡 OOM。 | `qzi_engine_create()` 完成后端初始化后**始终**显式调用 `backend.set_memory_profile(engine->memory_profile)`，由引擎按真实设备 VRAM 统一解析 `AUTO`。 |
| 2 | `qzi_engine_backend.c:163-172, 2186` & `qzen_gpu.cu:471` | `enable_env()` 见变量已存在直接 `return`，导致运行期第二次切换 `memory_profile` 失效；且 `qzen_gpu.cu` 调 CRT `getenv()` 在 Windows 上看不到 .NET 设置值，已建 CUDA 上下文不更新阈值。 | 新增显式 C API `qzen_gpu_set_pool_release_threshold(qzen_gpu*, uint64_t bytes)` 直接调用 `cudaMemPoolSetAttribute`，不再通过环境变量间接传参；所有引擎环境读取统一改为 `qzi_getenv()`。 |
| 3 | `qzi.c:626-627` & `QziClient.cs:757` & `app.js:751` | 三处均把未指定的 `reference_encode_max_side = 0` 提前改写为 `768`，导致后端 `LOW`(512 px) / `LOWEST`(384 px) 的 `reference_encode_cap` 成为死代码。 | 保留 `0` 作为“遵循当前 MemoryProfile 预算”的哨兵直达引擎；WebUI 下拉框默认 `"auto"` 提交 `null`/`0`；修正 `EffectiveIdentityRefWeight` / `EffectiveReferenceEncodeMaxSide` 的 `0` 哨兵语义。 |
| 4 | `QziConfig.cs` / `QziClientOptions.cs` / `NativeConfigScope.cs` / `WebUiRuntime.cs` / `ModelConfigWriter.cs` | 0.3.0 新增的 4 个 Z-Image 逐组件键（`zimage_dit_dir` / `vae` / `text` / `tokenizer`）在 `QziConfig` 加载后静默丢弃且未进 `QziClientOptions`/`NativeConfigScope`/`ModelConfigWriter`；`WebUiConfig.FromEnvironment()` 漏拷贝 `MemoryProfile`，导致配置文件里的 `memory_profile` 在 WebUI 失效。 | 补全 4 个 Z-Image 组件属性与 `MemoryProfile` 在上述 5 个类中的完整透传，同步更新 `qzi_stub.c:config_fingerprint()` 与单元测试。 |
| 5 | `qzi.c:441-532` vs `RequestValidator.cs:197-205, 292-300` | LanPaint 下非 `1.0` strength 在 .NET 被拒而在 C 层被静默覆盖；未知 Z-Image checkpoint 在 .NET 抛 `ArgumentException` 而 C 层返 `QZI_ERR_UNSUPPORTED`；`QziPresets.cs` 引用了清单中不存在的 `dmd2.safetensors`。 | 统一 C 层与 .NET 层拒绝策略（LanPaint 显式非 0 且非 1.0 两侧均拒绝）、对齐错误码与预设文件名。 |

---

### 3.6 预处理、图像解码与 Tokenizer 鲁棒性升级

#### `[PARITY-05]` WebUI 预处理精度与图像格式对齐
1. **DWPose 全身骨架修复**（`src/QwenZImage.NET.WebUI/Preprocessing/PoseEstimator.cs`）：
   - **修复 RGB → BGR 通道序**（`L23-24, 187-192, 239-240`），对齐 Wan2GP OpenCV 预处理；
   - **补齐手部（42 点）与面部（68 点）渲染**（`L119` 当前丢弃了 133 点中的 115 点），完整渲染全身骨架以匹配 Z-Image ControlNet Union 2.1 训练分布；
   - **修复无人场景幻觉骨架**（`L76`）：YOLOX 检出 0 人时返回纯黑图 + warning，不再强行注入全图框送入 RTMPose。
2. **DepthAnythingV2 比例保持**（`DenseMapEstimator.cs:42`）：由强制拉伸 `518×518` 改为等比缩放至 14 倍数后推理再裁回原比例；同步修复 `PreprocessAssets.cs:121` 支持带注释/尾逗号的 `QwenZImage.config.json`。
3. **补齐常用 ControlNet 算子**：增加 **HED / SoftEdge、Lineart / AnimeLineart、MLSD、NormalMap**（仍保持核心 NuGet 零依赖，仅置于 WebUI host 层）。
4. **`QziRasterImage` 格式与性能升级**（`src/QwenZImage.NET/Models/QziRasterImage.cs`）：
   - 补齐调色板 PNG（color type `3` + `PLTE`/`tRNS`）、16-bit PNG、Adam7 隔行 PNG、`tRNS` 透明块、CRC 校验；
   - WebUI 端支持直接上传 JPEG/WebP/BMP（服务侧或统一转换）不强依赖前端 canvas；
   - `DecodePng()` 内部改用 `ArrayPool<byte>.Shared` 替代 4 次未池化 LOH `new byte[]` 分配（2048² RGBA 可减少 ~64 MB LOH 垃圾）。

#### `[PARITY-06]` Tokenizer 线程安全、性能与防注入修复（`engine/src/qzen_tokenizer.c`）
1. **修复 `bpe_cache` 数据竞争**（`L727-728`）：去除强转去掉 `const` 的无锁写缓存，改为读写锁或线程局部/调用局部缓存；
2. **修复 `O(N²·M)` 扫描退化**（`L776-800`）：预计算总长度、构建首字符跳转表或 Trie/Aho-Corasick 自动机，且匹配超过当前最早位置立即 `break`（10 图 ~10k `<|image_pad|>` 场景耗时从百毫秒降至亚毫秒）；
3. **防止用户提示词特殊标记注入**（`L1094, 1186`）：增加 `parse_special_tokens` 参数，编码系统模板时允许匹配 `<|im_start|>`/`<|image_pad|>`，编码用户输入 `prompt` 时禁用特殊标记匹配（将其作为普通文本切分），彻底杜绝用户输入 `<|image_pad|>` 触发 pad 计数异常或 `<|im_end|>` 破坏对话模板；
4. **修复 UTF-8 代理对漏洞与 OOM 空指针**（`L276-280, 680, 690`）：拒绝 `U+D800..U+DFFF` 非法代理码点，检查 `qzen_strdup` 返回值。

---

## 4. 全链路性能深度审核与 7 层 ROI 优化方案

### 4.1 现状性能与内存解剖（RTX 4090 24GB 实测根因）

结合 `PLAN.md` 实测记录与源码级剖析，当前两套管线的性能损耗结构如下：

#### A. Qwen-Image 2.1 耗时拆解（Turbo 512² `126.9 s` / Base+Neg `192.5 s`）
1. **文本塔每 prompt 串行读盘 6.9 GB（占热运行 65%–85% 耗时！）**：`qzen_qwen21_text.c:802-826, 1345-1350` 即使在 `HIGH` 档位也只分配 **1 层** GPU 权重缓冲（193 MB），每次生成都串行循环 36 层 × 7 矩阵 = 252 次 `open() → pread() → close() → malloc() → memcpy(pinned) → cudaMemcpyAsync → cudaStreamSynchronize() → 同步 scale cudaMemcpy → free()`。在机械盘/慢速盘（~85–100 MB/s）上单次文本编码 **70–81 s**；`base + negative_prompt` 读两遍直接 **140–160 s**！
2. **DiT 冷加载串行无流水线（~78.2 s / 7.26 GB）**：`qzen_qwen21_dit.c:1198-1247` 同样 224 次同步 `open/pread/close` + `cudaStreamSynchronize`，完全未使用 `qzen_gpu.cu:681-1019` 中**已写好的 4-slot 异步 Pinned 磁盘到显存流水线**。
3. **DiT 计算期冗余开销**：每层对同一输入重复量化 INT8 **3 次（Q/K/V）+ 2 次（MLP Gate/Proj）**；`qzen_gpu_convrot_rotate_bf16` 未启用已实现的融合版 `qzen_gpu_convrot_rotate_int8`；每步在 CPU 执行 `q21_text_prefix`（2× `4096×4096` GEMM）与 `q21_condition`（4× 大矩阵）；每步做无用 CPU 转置 `tokens_major`；每层调用 10 次 `getenv("Q21_DUMP_DIR")`（320 次/步）；64×/步的 `qzen_head_rms_norm_bf16` 与 `qzen_prefix_limited_bf16` 均以 **1-thread-per-block（3.1% warp 效率）** 启动。
4. **Vision Tower & VAE 瓶颈**：Vision 27 层每层做 4 次 D2H/H2D 往返在 CPU 跑 LayerNorm/RoPE/GELU（总计 108 次 PCIe 同步往返），且每次调完直接销毁 CUDA 上下文；VAE 编码器 100% CPU-only（1024² 需 12.9 GB 内存）；VAE 解码采用全 FP32 + 标量 `qzen_conv2d_f32_kernel`（单块多达 2,304 次 `__syncthreads()`）+ `O(N²)` 朴素全局内存 SDPA。

#### B. Z-Image 耗时与内存拆解（冷 `118.2 s` / 切换 `62–86 s` / 热 `10.2 s` / 内存提交 `45 GiB`）
1. **切换 checkpoint 白白销毁文本塔（浪费 60–79 s）**：`qzi_engine_backend.c:1810-1822` 在切换 `bf16 ↔ nunchaku-r32 ↔ nunchaku-r256` 时直接 `release_zimage(s)` 销毁 `text_model`，**完全未调用 `qzen_zimage_pipeline.c:309-329` 已写好的 `qzen_zpipe_detach_text()` / `adopt_text()`**！
2. **Z-Image 文本塔 100% CPU-only**：`qzen_zimage_text.c:279-506` 在 CPU 上做标量 BF16→F32 三重循环，仅按 `rows`（短 prompt 仅 13–30 token，大多数 CPU 核空转）并行，短 prompt ~1.5–2 s、长 prompt 高达 46 s，并永久占用 8 GB 主机内存。
3. **DiT 每步 33 次（8 步 264 次）全 GPU 流水线停顿**：`qzen_zimage_dit.c:1405-1462` 每层在 CPU 算 `adaLN` 并通过流 0 同步 `cudaMemcpy`（`qzen_gpu.cu:1206`）写回单一共享缓冲 `zgu->modulation`，因 `gpu->stream` 非 `cudaStreamNonBlocking`（`qzen_gpu.cu:419`），每层强行排空整个 GPU；同时每步启动 102 次 `blockDim=1` 单线程核函数（`qzen_head_rms_norm_bf16` 68× + `qzen_rope_text_bf16` 34×）。
4. **Z-VAE 每次请求重载销毁 + 32 MiB/次显存泄漏 + WDDM 换页**：`qzi_engine_backend.c:2042-2065` 每次都读盘 330 MB → Pageable 上传（1.8 GB/s）→ 申请 **11 GB FP32 解码暂存**（叠加上 12 GB DiT = **23 GB VRAM**，在 24 GB 卡上直接冲破 Windows WDDM **~16.8 GB 换页悬崖**！）→ 销毁时 `qzen_gpu_free()`（`qzen_gpu.cu:531-572`）漏释放 `gpu->lt` 与 **32 MiB `lt_workspace`**。
5. **双份主机+显存权重导致 45 GiB 提交**：DiT（12 GB 主机 + 12 GB 显存）+ 文本塔（8 GB 主机）+ ControlNet（6.5 GB 主机 + 6.5 GB 显存）全部常驻，32 GiB 物理内存机器严重触发页面文件抖动；ControlNet 另每步做 49 次（8 步 392 次）`block_forward_gpu_host` 同步 H2D/D2H 往返。

---

### 4.2 L0：消除死算、隐式流同步、显存泄漏与 PNG 拷贝风暴

> **预计工作量**：2–3 人日 | **风险**：极低 | **收益**：Z-Image 切换省 **60–79 s**、Z-Image DiT 提速 **25%–40%**、根除显存泄漏与 PNG 体积缩减 **3×–5×**

1. **复用 Z-Image 文本塔跨 checkpoint 切换**（`native/src/qzi_engine_backend.c:1810-1822`）：
   - 切换 `bf16` / `nunchaku-r32` / `nunchaku-r256` 前，若 `s->zimage_text_path` 未变，调用 `qzen_zpipe_detach_text(s->zimage)` 暂存 `text_model` 与 `tokenizer`，重建 DiT 后调用 `qzen_zpipe_adopt_text()`，单次切换立省 60–79 s。
2. **修复 `qzen_gpu_free()` 32 MiB VRAM 永久泄漏与 ControlNet OOM 泄漏**：
   - `engine/src/qzen_gpu.cu:531-572`：`if (gpu->lt_workspace) cudaFree(gpu->lt_workspace); if (gpu->lt) cublasLtDestroy(gpu->lt);`；
   - `engine/src/qzen_zimage_control.c:321-325`：部分上传失败时立即调用 `qzen_zimage_control_release_gpu(control)` 释放已分配显存。
3. **消除 Z-Image DiT 每步 33 次隐式流同步**：
   - 将 `qzen_gpu.cu:419` 改为 `cudaStreamCreateWithFlags(&gpu->stream, cudaStreamNonBlocking)`；
   - 将 `adaLN_modulation`（`Linear(256→4*3840) + bias + scale+1 + tanh(gate)`）直接移至 GPU（权重每层仅 3.9 MB，32 层总计 125 MB），或步初一次性在 CPU 算完 32 层调制向量（总计 1.2 MB）后用 **单次 Pinned `cudaMemcpyAsync`** 上传至连续显存块按层偏移索引；`FinalLayer` 同理。
4. **清除 Qwen21 热循环死算与锁竞争**：
   - 删除 `engine/src/qzen_qwen21_pipeline.c:470-476` 未使用的 `tokens_major` CPU 转置；
   - 删除 `engine/src/qzen_qwen21_dit.c:39-92, 953-957, 2150-2154` 临时调试代码与每层 10 次 `getenv("Q21_DUMP_DIR")`；
   - `q21_text_prefix()` 与 `q21_condition()` 移至 GPU，且 `q21_text_prefix()` 输出跨 8–50 步缓存复用（仅算 1 次而非 50 次）；
   - 将 `qzen_qwen21_dit.c:2032-2190` 逐步骤分配/释放的 `latent_tokens`/`projected_f32`/`prefix_f32` 以及 `qzen_gpu_group_norm_chw_f32`（`qzen_gpu.cu:8552-8588`）的 `partials`/`stats` 改为上下文内 grow-only 复用缓冲。
5. **优化 `native/src/qzi_png.c`**：
   - 移除 `emit_chunk()` 中为算 CRC 而多做的整图 `malloc(len+4)+memcpy`（改为增量流式 `crc32_update(crc, type, 4)` + `crc32_update(crc, data, len)`，峰值内存降 4×）；
   - `adler32_calc` 改为每 5552 字节取模一次（消除 630 万次整数除法）；CRC32 改为 slice-by-8；
   - 集成单文件零依赖 MIT 许可 `miniz`（deflate level 1–3 + Paeth/Sub 过滤）作为默认编码（配 `QZEN_PNG_STORE_ONLY=1` 回退兼容需要固定字节数的老测试），1024² RGB PNG 从 3.15 MB 降至 ~0.7–1.2 MB 且编码速度更快。

---

### 4.3 L1：消除磁盘 I/O 与 PCIe 瓶颈（最大单点收益）

> **预计工作量**：5–8 人日 | **收益**：Qwen21 热运行立省 **70–160 s**、冷加载提速 **2×–4×**、内存峰值从 **45 GiB 降至 ~12 GiB**、低显存提速 **5×–15×**

1. **Qwen21 文本塔权重常驻分级策略（解决 70–81 s/prompt 头号瓶颈）**：
   - 修改 `engine/src/qzen_qwen21_text.c:802-826, 1345-1350` 与 `qzi_engine_backend.c`：
     - **`HIGH` 档位（≥20 GB VRAM 且 DiT 占用后仍有余量，或采用“编码时驻留、DiT 前按需释放”）**：若总剩余显存允许（例如 Qwen21 DiT 7.3 GB + Text 6.9 GB = 14.2 GB，24 GB RTX 4090 上留足 WDDM 安全余量或采用 24 层 VRAM + 12 层 Pinned 异步预取），**常驻全部或大部分层于 VRAM**；
     - **`BALANCED` / `LOW` 档位（主机 RAM ≥ 16 GB）**：将 6.9 GB INT8 权重一次性读入 **Pinned Host RAM（或 mmap 页缓存 + 2-slot 双缓冲异步 copy stream 预取）**，层 `L` 在 `compute_stream` 计算的同时，层 `L+1` 在 `copy_stream` 以 12–24 GB/s PCIe 带宽异步 H2D 传输，**实现 0 ms 磁盘读 + 近 0 ms PCIe 等待**！
     - 同步激活 `text_cache_dir`（或内存 LRU 缓存，key = `(model_hash, prompt_hash, vision_hash)`）缓存近期正/负提示词嵌入，且 DiT 重载时不清空 `s->uncond`（`qzi_engine_backend.c:739-741`）。
2. **Z-Image 文本塔（Qwen3-4B）迁移到 GPU**：
   - 将 `engine/src/qzen_zimage_text.c` 改为复用 `qzen_gpu` INT8/BF16 推理原语（与 Qwen21 文本塔同源架构，Qwen3-4B 仅 36 层 × dim 2560，INT8 权重仅 ~3.6 GB，比 Qwen21-8B 小一半！）；
   - 保持 Quanto INT8 原生格式上传（或 Pinned 异步双缓冲流式执行），彻底消除 8 GB 主机 BF16 反量化与 CPU 标量循环，热文本编码从 1.5–46 s 降至 **< 0.15 s**。
3. **Z-Image VAE 跨请求常驻**：
   - 在 `qzi_engine_backend.c` 中像 `s->vae`（Qwen21）一样缓存 `s->zimage_vae`（BF16 仅 ~165 MB），仅在路径变更、`unload()` 或切换至 Qwen21 模型时释放；立省每次请求 330 MB 读盘与上传。
4. **重构 `safetensors` I/O 与释放主机重复权重**：
   - `engine/src/qzen_safetensors.c`：
     - 头部解析 `qzen_json_string`（`L54-119`）按真实字符串长度分配（或一次性解析后 `realloc` 收缩），消除 `O(T × H)` 数百 MB 堆浪费；
     - 增加哈希表索引替代 `qzen_st_find` 的 `O(N)` 线性扫描；
     - 使用只读 `mmap`（Windows `CreateFileMappingA` + `MapViewOfFile` / Linux `mmap(MAP_PRIVATE)`）或持久打开的 FD，消除 1,650 次 `open/close` 系统调用；
     - 全部冷加载路径（Qwen21 DiT/Text、Z-Image DiT/Text/VAE/ControlNet）统一接入 **4-slot Pinned Async H2D 流水线**（12–24 GB/s，对比当前 Pageable 1.8 GB/s 提速 6×+），并支持按层打包为连续 GPU Slab（每层 1 次上传替代 14 次散传）；
   - **上传即释放主机重复权重**：`zpipe_upload_gpu()`（`qzen_zimage_pipeline.c:117`）、`qzen_zimage_control_upload()`（`qzen_zimage_control.c:322`）及 VAE GPU 上传成功后立即释放主机 BF16/F32 副本（仅在非 CPU 回退模式下，可配 `QZEN_KEEP_HOST_WEIGHTS=1` 回退），主机提交量从 **45 GiB 骤降至 ~10–14 GiB**！
5. **低显存模式升级：Step 0 延迟异步填充 + 双流 Pinned 预取（覆盖 Qwen21 & Z-Image DiT）**：
   - 现状 `qzen_qwen21_dit.c:2130-2143` 的 `LOW`/`LOWEST` 是在计算流内每层每步**同步读盘**（8 步读 58 GB、40 步读 580 GB）。
   - 新架构（参考 `python-to-native-cuda` L1 最佳实践）：
     - 冷启动时依据显存预算（见 L2 公式）分配 `K` 个常驻层槽位（如 8 GB 卡常驻 12–16 层，6 GB 卡常驻 4–8 层，`LOWEST` 常驻 2 层）+ 2 个双缓冲流式槽位 `stream_slot[0..1]`；
     - 剩余溢出层常驻于 **Pinned Host RAM**（主机内存不足时退化为后台线程池异步 `mmap`/预读到 Pinned 环）；
     - 设立独立非阻塞 `copy_stream` + `cudaEvent_t` 同步栅栏：执行层 `L` 时，`copy_stream` 并行把层 `L+1` 上传到 `stream_slot[(L+1)&1]`，层 `L+1` 启动前仅 `cudaStreamWaitEvent(compute_stream, ready_ev[(L+1)&1])`，消除 `cudaStreamSynchronize` 主机阻塞；
     - 将同一机制推广到 **Z-Image DiT**，使 8–12 GB 显卡也可流畅运行 Z-Image BF16/Quanto + ControlNet，且 `L3 缓存/预取不变性门禁` 要求与全常驻输出 `max_abs_diff == 0.0`（SHA-256 逐字节一致）。

---

### 4.4 L2：尊重 WDDM / WSL2 显存换页悬崖与显存池治理

> **WDDM 换页悬崖诊断指纹**：Windows WDDM 下当 VRAM 占用超过物理显存约 70%–75% 时，驱动将活跃显存静默换页至主机系统内存，表现为 **`GPU SM 利用率 100%` 但 `功耗骤降至 ~100 W`**，单步延迟暴涨 5×–20×。

1. **采用 WDDM/WSL2 安全预算公式替换 24 GiB 硬编码阈值**：
   - 废弃 `qzen_gpu.cu:470` / `qzi.c:180` 的 `24576 MiB` 阈值；
   - 动态计算常驻预算：
     $$\text{resident\_budget} = \min\big(\text{total} \times 0.70 - \text{margin},\ \text{free} - \text{margin} - 3\ \text{GiB}\big)$$
     （Linux 原生驱动下系数可放宽至 `0.82`；WSL2 下 `cudaMemGetInfo` 不扣除 Windows 宿主机进程占用，须允许通过 `QZEN_VRAM_BUDGET_MIB` / `QZEN_RESIDENT_LAYERS` 显式钉住常驻层数）；
   - **85% 常驻 + 15% 零等待双流异步流式换入**在 24 GB 卡跑 1024²/2048² 或叠加 ControlNet 时显著快于“100% 强塞显存踩到 WDDM 悬崖”。
2. **进程内共享单一 `qzen_gpu` 显存池上下文**：
   - 现状 Qwen21 DiT / Text / Vision / VAE 与 Z-Image DiT / VAE 各自 `qzen_gpu_create()`，重复持有多个 `cublasHandle_t` / `cublasLtHandle_t` / 32 MiB workspace / 64 MiB Pinned Stage 并争夺默认池。
   - 改为 `qzen_state` 持有一个共享 `qzen_gpu` 实例，阶段切换时调用 `cudaMemPoolTrimTo(pool, min_bytes)` 立即归还瞬时大激活池（如 VAE 解码 scratch），并动态应用 `SetMemoryProfile` 的新阈值。
3. **VAE 空间分块（Tiled Decode / Tiled Encode）**：
   - 为 Qwen21 VAE 与 Z-Image VAE 实现带羽化重叠（如 `tile = 512px` / `overlap = 64px` 线性混合权重）的分块编解码，在分辨率 `> 1024` 或 `LOW`/`LOWEST` 档位自动启用（`QZEN_VAE_TILE_SIZE` 可控）；
   - 彻底消除 2048² 下 Qwen21 VAE 12.1 GB / Z-Image VAE 16 GB 注意力矩阵导致的必现 OOM，并使 `encode_reference_capped()` 不再需要缩小参考图导致模糊。

---

### 4.5 L3：全链路 BF16/FP16 与原生低比特权重量化常驻

1. **双 VAE（Qwen21 & Z-Image）升级为全链路 BF16/FP16 激活与权重（敏感归约保留 FP32 累加）**：
   - 现状两套 VAE 权重与激活 100% 为 FP32（Z-VAE 1024² 峰值激活 **11 GB**、Q21-VAE **3 GB**）；
   - 升级为 BF16 激活（GroupNorm/RMSNorm 方差与 Softmax 内部保留 FP32 累加，可选 `QZEN_VAE_FP32=1` 回退），显存直接减半（Z-VAE 11 GB → **~5.5 GB**，彻底消除 1024² 叠加 12 GB DiT 触发 WDDM 悬崖！），同时解锁 Tensor Core 卷积吞吐。
2. **Z-Image Quanto INT8 保持原生 INT8 上 GPU**：
   - 现状 `qzen_quanto.c:118-179` 在 CPU 把 Quanto INT8 反量化成 12.3 GB BF16，既浪费 2× VRAM 又失去 INT8 Tensor Core 吞吐；
   - 直接将 `._data`（`int8`）与 `._scale`（`bf16/f32`）上传 GPU，复用 `qzen_gpu_linear_int8_bf16` 原生 INT8 Tensor Core 路径：Z-Image DiT VRAM 从 **12.3 GB 降至 ~6.2 GB**，加载速度快 2×。
3. **启用已有 SM89/SM90 原生 cuBLASLt FP8 GEMM 路径**：
   - `qzen_gpu.cu:9829-10267` 已实现 `qzen_gpu_linear_fp8_bf16` / `qzen_gpu_mlp_fp8_bf16`（实测注释 ~192 vs ~145 TFLOP/s 且无需 204 MB int32 累加暂存），当前 0 处调用。在修复 `[FUNC-08]` FP8 缩放后，将 FP8 checkpoint 在 SM89+ 上直接接入原生 FP8 Tensor Core（SM80/86 自动回退 BF16）。
4. **Nunchaku INT4 加载与反量化微优化**：
   - `qzen_nunchaku.c:504-638` 的 `pack_full()` 加 `#pragma omp parallel for` 并行化；
   - `qzen_gpu.cu:1345` 的 `qzen_nunchaku_dequant_kernel` 预计算 `inv_smooth = 1.0f / smooth` 替换逐元素 IEEE `__fdiv_rn`，并评估 W4A16 融合反量化-GEMM（消除 157 MB BF16 DRAM 中间写回）。

---

### 4.6 L4 / L5 / L6：病理性核函数修复、算子融合与 Tensor Core 升级

#### A. 立即重构 6 个病理性 CUDA 核函数（最高 ROI 核函数改造）
| 核函数与位置 | 现状缺陷 | 改造目标 | 预期核函数加速 |
|---|---|---|---|
| `qzen_head_rms_norm_bf16_kernel` (`qzen_gpu.cu:5051`) | `<<<dim3(seq, heads), 1>>>`，**1 线程/块**（3.1% warp 效率），每步调 64–68 次 | 改为 1 warp（32 线程）处理 1 个 head（每线程 4 元素 `float4`/向量化 + `__shfl_xor_sync` 归约），**并直接与 RoPE 融合** | **15×–30×** |
| `qzen_rope_text_bf16_kernel` (`qzen_gpu.cu:5093`) | `<<<dim3(seq, heads), 1>>>`，**1 线程/块**，Z-Image 每步调 34 次 | 每 warp 处理 1 个 head 的 64 旋转对，并与上方 QK RMSNorm 融合为单核 `qzen_qk_norm_rope_bf16` | **15×–30×** |
| `qzen_prefix_causal_bf16_kernel` (`qzen_gpu.cu:12808`) & `qzen_prefix_limited_bf16_kernel` (`:12873`) | **1 线程/块** + 256 float 本地寄存器溢出 + 在线 Softmax NaN 缺陷 + smem 长度上限 | 重构为支持 per-row `key_limit` 的 Tiled FlashAttention MMA 核（直接并入 `qzen_sdpa_flash_d128_kernel`，避免全序列跑完再做二次修复） | **30×–100×** + 修复 NaN |
| `qzen_text_qk_rope_bf16_kernel` (`qzen_gpu.cu:5162`) | 128 线程/块，但**每个线程都循环累加全部 128 元素**（128× 冗余读与 FMA！） | 1 线程负责 1 维 + warp/block 归约求 RMS，消除 128× 冗余 | **10×–20×** |
| `qzen_gqa_causal_bf16_kernel` (`qzen_gpu.cu:5268`) | `if (dim == 0)` 线程 0 串行计算整个 `Q·K^T` 与 Softmax，127 线程空等 | 改为 warp 级并行分块在线 Softmax FlashDecoding / FlashAttention 核 | **10×–30×** |
| `qzen_convrot_rotate_group` (`qzen_gpu.cu:9264`) & `qzen_group_norm_stats_f32` (`:8466`) | ConvRot 256 线程中 75% 空转；GroupNorm 用 **FP64 `atomicAdd(double*)`**（Ada 1/64 速率）且 3 核+2 分配 | ConvRot 改为 warp shuffle（无 `__syncthreads()`）；GroupNorm 改为单核/双核 FP32 Welford（零 `double` 原子加、零临时分配）并融合 SiLU | **4×–10×** |

#### B. 全序列访存受限算子融合（L4）
1. **消除 Qwen21 INT8 重复量化 & 启用已有融合核**（`qzen_qwen21_dit.c:1498-1591`, `qzen_gpu.cu:9329, 9750-9827`）：
   - 启用已存在但未调用的 **`qzen_gpu_convrot_rotate_int8`**（一步完成 ConvRot + 逐行量化，省掉整张 BF16 中间张量写回再读取）；
   - 将量化后的 `int8` 输入 + 逐行 scale 共享给 `to_q`/`to_k`/`to_v`（**3× → 1× 量化**）以及 `mlp_gate`/`mlp_proj`（**2× → 1× 量化**），并可将 `QKV` 与 `GateUp` 权重在加载期拼成单一打包矩阵，以单次大 GEMM 替代 3 次 / 2 次小 GEMM；
   - 启用 `defer_scales=1` 或 cuBLASLt / 自定义 INT8 MMA 融合反量化+残差加 epilogue，消除 204 MB `int32` 中间张量写回 DRAM。
2. **消除 Vision Tower 108 次 PCIe 往返**（`engine/src/qzen_qwen21_vision.c:663-997`）：
   - 直接调用 `qzen_gpu.cu` 中**已存在的** `qzen_gpu_layer_norm_bf16`、`qzen_gpu_vision_qkv_rope_bf16`、`qzen_gpu_gelu_bf16` 及 INT8 ConvRot GPU 线性层，27 层视觉前向全程驻留 GPU，且复用持久视觉上下文（不再每次 `qzen_qwen21_vision_close()`）。
3. **消除 Z-Image ControlNet 392 次 `block_forward_gpu_host` 往返**（`engine/src/qzen_zimage_pipeline.c:651-850`）：
   - 将 `embedder`、`before_proj`、`after_proj`（这 560 MiB 权重其实已经上传到了 GPU 却从未在 GPU 执行！）以及 hints 累加全程留在 GPU 执行，消除每步 49 次 `qzen_gpu_submit()` 同步 + 17 次同步 H2D hint 上传。
4. **融合 VAE `RMSNorm + SiLU`**（`qzen_qwen21_vae.c:1103-1116`）：直接接入 `qzen_gpu.cu:11591` 已实现的 `qzen_gpu_rms_norm_silu_f32`（并升级 BF16 版本），每 pass 省去 600–1200 MB 显存读写。
5. **实现 Qwen21 条件前缀 `qwen21_kv_cache`**：
   - 在 Qwen21 DiT 的 32 层中，文本 + 参考图条件前缀在 `t = 0.0` 且满足块因果掩码，其所有层的 `K_prefix / V_prefix` 在整个去噪过程（8–50 步 + LanPaint 内循环）完全不变！
   - 第 0 步计算并缓存各层前缀 `K/V`（支持 BF16 或 INT8 压缩，可存于 VRAM 或 Pinned RAM），第 `1..N-1` 步仅对目标图像 token 跑投影与注意力（`Q_target` 与 `[K_prefix, K_target]` 交互），**长文本 + 多图身份参考场景 DiT 算力直降 30%–60%**！通过 `QZEN_Q21_KV_CACHE=0` 可一键回退并由 L3 门禁验证精度。

#### C. Tensor Core 卷积、VAE 注意力与高阶 SM80/SM89 核函数（L5 / L6）
1. **消灭 VAE `O(N²)` 朴素 SDPA**（`qzen_gpu.cu:8803-8910`）：
   - 现状 `qzen_vae_sdpa_scores_f32_kernel` 1024² 读取 **1.1 TB** 显存，2048² 分配 **16 GiB** 矩阵必崩；
   - 替换为在线 Softmax Tiled FlashAttention 核（`d=512`），`O(N)` 显存占用（< 16 MB），速度提升 **20×–50×**。
2. **VAE 2D/3D 卷积接入 cuDNN 9（动态加载）或 Implicit-GEMM / im2col + cuBLAS BF16**：
   - 优先方案（L6）：按 `python-to-native-cuda` 规范，通过运行时 `LoadLibraryA`（Windows）/ `dlopen`（Linux）动态加载 `cudnn64_9.dll` / `libcudnn.so.9` + `libcudnn_cnn.so.9` 执行 NHWC FP16/BF16 Tensor Core 卷积（无硬链接依赖，缺失时自动回退）；
   - 保底方案：回退路径用分块 `im2col + cublasGemmEx(BF16)` 替换标量 FP32 `qzen_conv2d_f32_kernel`（单块 2,304 次 `__syncthreads()`），即便无 cuDNN 也可提速 **4×–8×**。
3. **可选高阶 SM89 核函数（M4 进阶，严格遵守反模式守卫）**：
   - **SageAttention2**（Smooth-K per-64 INT8 QK + 两级 FP16/FP32 PV，配 `QZEN_SAGE_ATTN=0` 开关）：在 1024²/2048² 长序列与多图参考下较 BF16 FA2 再提速 1.7×–2.1×；
   - **自定义 INT8 Tensor Core MMA**（XOR swizzle + `ldmatrix.x4` + 3-stage `cp.async` + L2 CTA swizzle + 融合反量化/LoRA-Up epilogue，配 `QZEN_CUSTOM_I8MM=0` 开关）：可超越 cuBLAS INT8 2×–3×；
   - **负向结果熔断守卫**：任何 tile 合并若导致 occupancy 下降（如 `3 → 2 CTAs/SM`）或引入 warp 分化，立即回退。

---

### 4.7 编译器、构建选项与 Host 预处理加速

1. **CUDA 编译选项升级**（`engine/cmake/QzenPlatform.cmake:30, 36-59`）：
   - Windows 与 Linux 统一启用 `-O3`（现状 Windows 为 `-O2`、Linux 未显式配置）；
   - 对非 IEEE 敏感算子评估启用 `-ftz=true -prec-div=false -prec-sqrt=false`（或仅在近似路径启用 `--use_fast_math`），并通过 L1/L2 对齐门禁校验；
   - 对寄存器密集核（`qzen_sdpa_flash_d128_kernel`）使用 `__launch_bounds__` 精准控制 occupancy。
2. **Host C/C++ 开启 SIMD 向量化**（`engine/cmake/QzenPlatform.cmake:28-29, 44-52`）：
   - x86_64 目标启用 `/arch:AVX2`（MSVC）与 `-O3 -mavx2 -mfma`（GCC/Clang，可保留构建选项 `-DQZEN_PORTABLE_X64=ON` 兼容极老 CPU），显著加速 GGUF 反量化、Nunchaku 解包、cover-fit 缩放、mask 下采样与 CPU 回退路径。
3. **WebUI 预处理加速**（`src/QwenZImage.NET.WebUI/`）：
   - 为 WebUI 提供可选 CUDA Execution Provider（检测本机 CUDA 12/13 与 `OnnxRuntime.Gpu` 时优先走 GPU，缺失优雅回退 CPU），将 DWPose 从 ~8 s 降至 **< 0.2 s**；
   - 修复 `RasterOps.Thin()`（`RasterOps.cs:204`）每前景像素 `new int[9]` 堆分配（改为 `stackalloc`），修复 `PngWriter.WriteChunk()`（`PngWriter.cs:73`）整图拷贝算 CRC；
   - 为 ONNX Session 增加空闲超时卸载（如 5 分钟无预处理请求自动释放 RAM）。

---

## 5. C ABI、.NET 10 SDK、WebUI 架构与安全升级

### 5.1 全链路细粒度取消机制

- **现状问题**：`qzi_engine_backend.c:520-545` 虽然在 `bridge_emit()` 中轮询 `qzi_cancelled()`，但引擎层所有核心循环的回调均返回 `void` 且无取消检测，导致**模型加载、文本编码、视觉塔、全部 8–50 步 DiT、LanPaint 15 次内循环、VAE 解码均不可中断**——用户点取消后仍要苦等数十秒跑完并丢弃成品！
- **改造方案**：
  1. 在 `engine/src/qzen.h` 定义统一进度与取消回调契约：
     ```c
     typedef int (*qzen_cancel_fn)(void *user); // 返回非 0 表示立即中止
     typedef struct qzen_exec_hooks {
         void (*on_progress)(const char *phase, uint32_t completed, uint32_t total, void *user);
         qzen_cancel_fn should_cancel;
         void *user;
     } qzen_exec_hooks;
     ```
  2. 彻底移除 `native/src/qzi_engine_backend.c:538` 的进程全局 `static progress_bridge *g_zimage_bridge;`（消除多实例竞争 UB），将 `qzen_exec_hooks` 作为参数透传至：
     - 权重加载逐层循环（每层检查 `should_cancel`，安全清理并返 `QZI_ERR_CANCELLED`）；
     - 文本塔与视觉塔逐层循环（每层检查）；
     - Qwen21 & Z-Image DiT 逐去噪步（以及 LanPaint 每步内循环）；
     - VAE Tiled 编解码逐分块循环；
  3. 同步修正 `qzi.c:1012-1025` 对 `engine->health` 统计字段（`resident/busy/served/rejected`）加锁读取，修复 `rejected++` 无锁写与 `qzi_png.c` `crc_table_ready` 初始化竞态。

### 5.2 C ABI 演进与消除进程级环境变量竞争

- **现状债务**：ABI v1 已累计 **7 个 `qzi_generate_*` 入口、7 个请求结构体、6 个扩展 `*_layout()` 函数、13 槽 vtable**，同时靠 `NativeConfigScope` 临时修改进程级环境变量（`Environment.SetEnvironmentVariable` + POSIX `setenv`）向 native 传参——尽管有 `ScopeGate` 串行化 `QziClient` 构造，但在宿主进程内若其他线程（OpenSSL、CUDA、ASP.NET、ONNX）并发调用 `getenv()`，POSIX `setenv()` 仍属于未定义行为（UB）且存在短暂环境污染。
- **双轨演进方案**：
  1. **ABI v1 兼容期（0.4.x，不破坏现有二进制兼容）**：
     - 增补第 7 个增量能力位 `QZI_FEATURE_EXTENDED_CONFIG = 0x40` 与导出函数 `qzi_engine_create_with_json(const char *config_json_utf8, ...)`（或 `qzi_engine_config_ex` 结构体），允许 .NET 直接把全部 12+ 配置路径与 `memory_profile` 以 UTF-8 结构传入 `qzi_engine_create`，**在支持新能力位的 native 库上彻底绕开 `NativeConfigScope` 进程级环境变量修改**（旧库自动降级保留 `NativeConfigScope`）。
  2. **ABI v2 远期规划（1.0.0）**：
     - 收敛为薄 C11 JSON/TLV 调度入口（`qzi_engine_create / destroy / health / generate_ex(json_spec, binary_buffers[]) / cancel / free_string`），使未来新增参数（多 LoRA、Z-Image Base/CFG、per-ref weights、RNG mode、PNG 压缩级、KV cache 开关）不再触发 ABI 结构体爆炸与 layout 校验膨胀。

### 5.3 .NET 10 SDK 并发竞态根治与零拷贝内存治理

1. **彻底根治 `QziGenerationQueue` / `WatchAsync` 竞态与内存泄漏**（`src/QwenZImage.NET/QziGenerationQueue.cs`, `QziJob.cs`）：
   - **不可变事件快照**：新增 `public sealed record QziJobSnapshot(string Id, QziJobState State, GenerationProgress? LastProgress, ...)`，`Publish()` 在 `lock (job.SyncRoot)` 内读取一致状态并构造不可变快照推送至订阅 Channel，彻底消除 `QueueTests.WatchAsync_Streams_State_Transitions` 的 TOCTOU 竞态与 WebUI SSE 读到半更新字段（`State=Error` 但 `Error=null`）的撕裂问题；
   - **原子状态迁移**：`Cancel()` 与 `RunDispatcherAsync()` 通过 `lock (job.SyncRoot)` 互斥，杜绝 `Cancelled` 被异步覆写为 `Running`；
   - **有界内存与资源回收**：
     - 为 `_jobs` 历史增加可配置保留上限（默认如最近 200 条已完成任务），且已完成任务自动释放 `Request` 中持有的数 MB `QziRasterImage` 字节数组（或改为仅保留元信息）；
     - `job.Cancellation`（`CancellationTokenSource`）在 `finally` 中严格 `Dispose()`；
     - 订阅通道改用有界通道（`BoundedChannelOptions(256) { FullMode = DropOldest }`）防止慢 SSE 客户端撑爆内存；
     - `WaitForIdleAsync()` 改用 `TaskCompletionSource` / 信号量替换 `Task.Delay(5)` 忙等轮询；
     - `Dispose()` / `DisposeAsync()` 正确取消进行中与排队中任务并等待 `_dispatcher` 退出。
2. **清理过时文档/代码注释**：更新 `qzi.h:69-70`、`QziClient.cs:310-313`、`GenerationOptions.cs:228-231` 中关于 CUDA IdentityRef 未实现的过时注释；修复 `NativeMethods.cs` 中 6 个 `*_layout()` 绑定风格不统一。

### 5.4 WebUI 安全漏洞修复与功能体验补齐

1. **P0 安全修复**：
   - **修复任意本地 PNG 文件读取漏洞**（`src/QwenZImage.NET.WebUI/RequestMapper.cs:186-200`）：`POST /api/jobs` 的 `identity_refs` **严格禁止**解析本地文件路径（仅接受 `data:image/...;base64,...` 或经服务端白名单签发的输出库 ID），并在全局异常处理中禁止向客户端返回含真实磁盘路径的 `FileNotFoundException` 详情（`Program.cs:70`）；
   - **修复 CSRF 状态变更 GET 端点**（`Program.cs:480`）：将 `GET /api/unload` 改为 `POST /api/unload`（并在 `app.js` 同步修改）；
   - **非 loopback 监听安全防护**：当 `QZI_WEBUI_URLS` 绑定非 `127.0.0.1`/`localhost` 时，要求配置 `QZI_WEBUI_API_KEY`（Bearer/Header 校验，或显式设 `QZI_WEBUI_ALLOW_ANONYMOUS=1` 并打印显著安全警告），保护 `POST /api/models/config` 与 `DELETE /api/outputs`；
   - **动态调整请求体上限**：针对 10 张高分辨率 base64 `identity_refs`，支持 multipart/form-data 上传或前后端统一上限（如 128 MiB），避免 60/64 MiB 静默截断。
2. **模型下载器与配置写回补齐**（`src/QwenZImage.NET.WebUI/ModelDownloads/`）：
   - `ModelManifest.cs`：补齐 **Z-Image FP8 / GGUF** 变体、**`dmd2.safetensors`**（或对齐 `QziPresets.cs` 到清单内真实文件名），并将 `preprocess.depth` / `preprocess.scribble` 的 `.pth` 替换为 `DenseMapEstimator` 真正可运行的 `.onnx` 资产；
   - `ModelDownloadService.cs`：支持可选 SHA-256 完整性校验；处理服务器返回 `416 Range Not Satisfiable` 时自动清零 `.qzi-part` 并从 0 重下而非直接报错；
   - `ModelConfigWriter.cs`：扩展支持读写与覆盖检测全部 11 个键（原 6 键 + `zimage_dit_dir` / `zimage_vae_dir` / `zimage_text_dir` / `zimage_tokenizer_path` / `memory_profile`）。
3. **WebUI 关键体验补全**：
   - **PNG 元数据持久化**：在 PNG 中写入 `iTXt`/`tEXt` 块记录 `prompt`、`negative_prompt`、`model`、`seed`、`steps`、`guidance`、`lora`、`version`，刷新/重启后画廊可一键回填参数；
   - **批量生成与 64-bit 种子**：支持 `batch_count`（自动递增或随机 64-bit `BigInt` 种子，修复 `app.js:1405` 仅生成 32-bit 种子）；
   - **画廊运维**：新增清空 `.trash` 端点、分页与关键词搜索；
   - **修复前端强覆盖 `reference_encode_max_side`**（`app.js:751`）：默认 `"Auto (by VRAM profile)"` 发送 `null` 而非硬编码 `768`。

---

## 6. 四级数值对齐门禁、性能回归体系与 CI/CD 改造

### 6.1 四级自动化数值对齐门禁（L1–L4）

新增独立工具目录 `tools/ParityVerification/`（含 Python 冻结脚本 `export_reference.py` 与 .NET/C 对比执行器），将 Python（Wan2GP / Diffusers）输出冻结为小体积 `.bin` + `manifest.json` 供离线复现校验：

| 门禁级别 | 验证对象 | 对齐指标与硬性通过标准 | 覆盖用例 |
|---|---|---|---|
| **L1 算子级** | GEMM（BF16/INT8/FP8/INT4）、RMSNorm、GroupNorm、RoPE/3D mRoPE、FlashAttn（含 `key_limit`）、Conv2d、GGUF 13 种反量化、FP8 E4M3FN/E5M2 | FP32/BF16：`cos >= 0.999999`，`max_abs_diff <= 1e-4`（FP32）/ `1e-2`（BF16）；INT8 整数累加逐位一致 | 含 `qzen_prefix_limited_bf16` 行 0 无 NaN、GGUF Q4_0~Q6_K、FP8 边界值 `±448` |
| **L2 模块级** | Qwen3-VL 文本塔（含后置 `drop_idx`）、Qwen3-VL 视觉塔（单图 & 2 图 `cu_seqlens`）、Qwen3-4B 文本塔（`hidden_states[-2]` = 35 层）、Z-VAE 编码器（非对称下采样）、Q21/Z-Image 2–4 层 DiT、ControlNet Hints | 相对 Python 冻结 `.bin`：`cos >= 0.9995`；CPU 路径 vs GPU 路径：`cos >= 0.9995` | 覆盖多图视觉塔、Base CFG、Edit 条件前缀、ControlNet Union 2.1 |
| **L3 缓存与流式不变性** | `HIGH` vs `LOW`/`LOWEST` 异步双流换入换出；文本塔常驻 vs Pinned 流式；KV Cache 开/关；算子融合开/关 | 同构不变优化（换入换出、Pinned 预取、算子重排）：`max_abs_diff == 0.0`（输出 PNG 像素 SHA-256 一致）；近似优化（KV Cache/FP8/BF16 VAE）：`PSNR >= 40 dB` | Qwen21 Turbo/Base/LoRA/IdentityRef + Z-Image BF16/Nunchaku/ControlNet |
| **L4 端到端画质与性能记分卡** | 全管线生成图（输入同初噪声 `.bin` 以排除 RNG 差异） | 相对 Python Wan2GP：`PSNR >= 35 dB`、`SSIM >= 0.95`；**生产尺寸（512² / 1024²）冷+热双轮（`rep 1` + `rep 2`）** 记录延迟、峰值 VRAM、主机提交量 | 扩展 `tools/RealImageRegression/cases.json` 至 20+ 用例覆盖全部模式（T2I/Edit/Outpaint/LanPaint/RGBA/IdentityRef 多图/ControlNet/Inpaint/GGUF/FP8/LowVRAM） |

### 6.2 环境变量回退开关总表（支持一键 A/B 二分）

所有新增优化必须通过 `qzi_getenv()` 读取以下开关，默认全开（`1`），设 `0` 即可无损退回基线路径：

| 环境变量 | 默认值 | 控制范围 |
|---|---:|---|
| `QZEN_Q21_POST_DROP` | `1` | Qwen21 文本塔 `drop_idx` 改为前向后切片（`0` 回退旧前向切片） |
| `QZEN_ZTEXT_LAYERS` | `35` | Z-Image Qwen3-4B 执行层数（`36` 回退旧错层行为） |
| `QZEN_ZVAE_ENC_ASYM_PAD` | `1` | Z-Image VAE 编码器非对称 `(0,1,0,1)` 下采样（`0` 回退旧对称 pad） |
| `QZEN_Q21_EDIT_COND_PREFIX` | `1` | Qwen21 Edit/EditEx 使用条件前缀+视觉塔（`0` 回退旧 img2img） |
| `QZEN_Q21_CFG_NORM` | `1` | Qwen21 Base CFG 范数重缩放 |
| `QZEN_Q21_KV_CACHE` | `1` | Qwen21 DiT 条件前缀 KV Cache 跨步复用 |
| `QZEN_TEXT_GPU_CACHE` | `1` | Qwen21/Z-Image 文本塔 GPU/Pinned 常驻（`0` 回退逐层读盘） |
| `QZEN_ASYNC_SWAP` | `1` | 低显存双流异步 Pinned 块预取（`0` 回退同步换入） |
| `QZEN_FREE_HOST_AFTER_UPLOAD` | `1` | GPU 上传后释放主机重复权重（`0` 保留双份） |
| `QZEN_VAE_BF16` | `1` | 双 VAE 全链路 BF16 激活与卷积（`0` 回退 FP32） |
| `QZEN_VAE_CUDNN` | `1` | 动态加载 cuDNN 9 执行 VAE 卷积（`0` 走 im2col+cuBLAS） |
| `QZEN_VAE_TILE_SIZE` | `0`（自动） | VAE 空间分块尺寸（`0` 按分辨率与显存自动，`>0` 强制像素块大小） |
| `QZEN_VRAM_BUDGET_MIB` | `0`（自动） | 显式覆盖 WDDM/WSL2 常驻显存上限（MiB） |
| `QZEN_FUSED_INT8_QKV` | `1` | Qwen21 ConvRot+Quant 融合与 QKV/MLP 量化输入共享 |
| `QZEN_FP8_NATIVE` | `1` | SM89+ 启用 cuBLASLt 原生 FP8 GEMM（`0` 回退 BF16 反量化） |
| `QZEN_SAGE_ATTN` | `0`（M4 灰度） | SM89 SageAttention2 加速（验证达标后默认开启） |
| `QZEN_PNG_COMPRESSION` | `1` | `miniz` 快速 DEFLATE 压缩（`0` 回退无压缩存储块） |

### 6.3 CI/CD、构建脚本与文档同步改造

1. **CI 增加 CUDA 无卡编译检查**：在 `.github/workflows/ci.yml` 增加 `cuda-compile-check` job（Ubuntu 安装轻量 `cuda-nvcc`/`cublas-dev` 元包，无需 GPU），每次 PR 强制编译 `engine/` 与 `qzi_engine_backend.c`（含 `-Werror` 关键告警检查与跨平台 `goto` 作用域检查），杜绝真实后端长期脱离 CI 导致编译断裂。
2. **Linux CI 增加 ASan + UBSan 跑 C ABI Smoke & GGUF/FP8/Tokenizer 单元测试**：自动捕获双释放、越界与数据竞争。
3. **修复 `build-native-cuda` 污染 `artifacts/runtimes` 问题**：`scripts/build-native-cuda.bat` / `.sh` 默认输出到 `artifacts/native/<os>-cuda/`，**不再**自动覆盖 NuGet 打包所用的 `artifacts/runtimes/<rid>/native/`（仅显式传 `--stage-runtimes` 时覆盖），彻底消除本地 `dotnet test` 加载错后端的顽疾。
4. **消除版本与文档漂移**：
   - 将 `native/CMakeLists.txt:3` 版本号与 `QwenZImage.NET.csproj` 统一自动同步（由单一 `version.props` 或发布脚本驱动）；
   - 更新 `PLAN.md`、`docs/PARAMETERS.md`、`docs/ENGINE_INTEGRATION.md`、`docs/NATIVE_ABI.md`、`QwenZImage.NET.csproj` `<Description>` 与代码注释，修正 `NotSupportedException` vs `QziException`、环境变量数量、vtable 槽数与过时的 IdentityRef 注释。

---

## 7. 分阶段实施路线图（M1 ~ M4）与验收清单

| 里程碑 | 周期估算 | 核心交付内容 | 硬性验收门禁 |
|---|---:|---|---|
| **M1：正确性止血与安全清零**（建议发布 `v0.4.0`） | 1.5–2 周 | • 全部 P0 缺陷修复（`FUNC-01` ~ `FUNC-11`）：`qzen_prefix_limited` NaN、`drop_idx` 后置、多图 `visual_canvas` 覆写、视觉塔 `cu_seqlens`、Base CFG + IdentityRef 崩溃、Z-Text 35 层、Z-VAE 非对称下采样、FP8 E4M3FN、GGUF Q4/Q5/Q2_K/Q3_K、CPU 视觉塔、内存双释放与 ABA<br>• 配置链与低显存分裂修复（`PARITY-04`）<br>• 安全漏洞修复（`identity_refs` 路径穿透、`POST /api/unload`）<br>• `QziGenerationQueue` 不可变快照与竞态根治<br>• 建立 L1/L2 Python 冻结张量对齐工具集 | • L1 全部算子与 13 种 GGUF / FP8 单测 100% PASS<br>• L2 Qwen21/Z-Image 文本塔、多图视觉塔、Z-VAE 编码器相对 Python `cos >= 0.9995`<br>• Base CFG + 2 图 IdentityRef 真机 PASS<br>• `QueueTests` 连续 100 轮无抖动<br>• ASan/UBSan 全绿 |
| **M2：L0 + L1 + L2 性能跃升与全链路取消**（建议发布 `v0.5.0`） | 2–3 周 | • L0 全部落地（Z-Text 跨切换复用、`lt_workspace` 32 MiB 泄漏修复、消除 Z-Image DiT 264 次流同步、`qzi_png.c` 压缩与零拷贝 CRC）<br>• L1 全部落地（Qwen21 文本塔 VRAM/Pinned 常驻、Z-Image 文本塔迁 GPU、Z-VAE 常驻、`safetensors` mmap + Pinned 异步加载、释放主机重复权重、双流异步 Pinned 低显存换入换出覆盖双 DiT）<br>• L2 落地（WDDM 安全显存预算、共享单一 `qzen_gpu` 显存池、双 VAE Tiled 编解码）<br>• 全链路细粒度取消（加载/文本/步间/VAE 秒级响应）<br>• ABI v1 增量 `qzi_engine_create_with_json` 消除进程级环境变量竞争 | • **RTX 4090 生产尺寸 rep1+rep2**：<br>  - Qwen21 512² 热运行 `≤ 7 s`（较 126.9 s 提速 >18×）<br>  - Z-Image 切换 `≤ 8 s`（较 85.7 s 提速 >10×），1024² 热运行 `≤ 4.5 s`<br>  - ControlNet 进程提交内存 `≤ 15 GiB`（较 45 GiB 降 67%）<br>• L3：`HIGH` vs `LOW` 异步换入换出输出 SHA-256 逐字节一致<br>• 取消响应延迟 `< 1.0 s` |
| **M3：Wan2GP 深度功能对齐 + L3/L4 融合加速**（建议发布 `v0.6.0`） | 2–3 周 | • Qwen21 `Edit`/`EditEx` 升级为条件前缀 + 视觉塔架构（修复 Red Canvas 与 LanPaint 协同）<br>• Qwen21 LoRA 全面升级（任意 rank/dtype/`img_mlp`/多 LoRA/兼容低显存）+ `cfg_norm` + `smart_resize`<br>• Z-Image Inpaint 控制/底图分离、ControlNet 双遍核查与全 GPU 化、Z-Image Base/CFG/LoRA、组件自动加载器<br>• L3/L4：双 VAE 全链路 BF16 + cuDNN 9 动态卷积 + Flash VAE SDPA、修复 6 个病理性 CUDA 核、Vision 全 GPU 化、Qwen21 INT8 量化共享 + `qwen21_kv_cache`、Z-Image Quanto 原生 INT8 & FP8 cuBLASLt<br>• WebUI：DWPose 133 点全身+BGR 修复、ONNX CUDA EP、下载清单与配置写回补齐、PNG 元数据 | • L4 端到端全矩阵（20+ 用例）相对 Python Wan2GP `PSNR >= 35 dB, SSIM >= 0.95`<br>• Qwen21 1024² 热运行 `≤ 7 s`，Z-Image 1024² 热运行 `≤ 2.5 s`，VAE 解码提速 `≥ 4×`<br>• 8 GB 显卡可稳定运行 Qwen21 + LoRA 与 Z-Image + ControlNet 不 OOM<br>• CUDA 无卡编译进 GitHub Actions CI |
| **M4：SM89 极限优化与 ABI v2 演进**（建议发布 `v1.0.0`） | 2 周+ | • 可选 SM89 SageAttention2 & 自定义 INT8 Tensor Core MMA（含负向结果 occupancy 熔断验证）<br>• 可选 Nunchaku NVFP4 支持与 PyTorch Philox RNG 对齐模式<br>• ABI v2 统一请求通道与 WebUI 批量生成/画廊运维补全<br>• Windows + Linux（含原生与 WSL2）双平台发布门禁与公开性能记分卡 | • 双平台 Windows vs Linux 输出 `PSNR >= 40 dB`<br>• 全套 NuGet 包 + 独立 `PublishedPackageSmokeTest` + 真机矩阵 100% PASS |

---

*本文档所有缺陷编号与代码坐标均基于 `QwenZImage.NET` 当前工作区源码逐行审计验证生成。后续每个里程碑的 PR 须引用对应编号（`FUNC-*` / `PARITY-*` / `L0–L6`）并附带相应级别的 L1–L4 数值对齐与 rep1/rep2 性能测试报告。*
