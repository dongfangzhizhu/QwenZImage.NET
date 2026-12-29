/*
 * qzi.h -- QwenZImage.NET stable C ABI (version 1).
 *
 * This header is the contract between a native image engine (C/CUDA) and the
 * QwenZImage.NET managed wrapper. It deliberately contains NO engine-specific
 * types: any implementation that exports these functions can be loaded by the
 * NuGet package. QwenZImage.NET ships a complete reference implementation of
 * this ABI in native/src/qzi.c with a pluggable backend (see qzi_backend.h).
 *
 * Design rules, all of them load-bearing for P/Invoke:
 *   1. Plain C linkage, no C++ exceptions crossing the boundary, no STL.
 *   2. Every struct is a POD with a fixed layout; qzi_abi_layout() reports the
 *      sizeof() of each struct so the managed side can assert its own layout.
 *   3. Caller owns all input memory. Strings are NUL-terminated UTF-8 and are
 *      only read during the call.
 *   4. The engine owns the output image buffer. qzi_image_release() must be
 *      called exactly once for every successful qzi_image.
 *   5. Every fallible call returns qzi_status and, on failure, writes a
 *      NUL-terminated human-readable message into the caller's error buffer.
 *   6. /generate is synchronous and single-flight: a second concurrent call
 *      returns QZI_ERR_BUSY. It may block for minutes.
 *   7. Phase strings passed to the progress callback are static, NUL-terminated
 *      literals owned by the engine. They must not be freed.
 */

#ifndef QZI_H
#define QZI_H

#include <stddef.h>
#include <stdint.h>

#if defined(_WIN32)
#  if defined(QZI_BUILDING_DLL)
#    define QZI_API __declspec(dllexport)
#  else
#    define QZI_API __declspec(dllimport)
#  endif
#elif defined(__GNUC__)
#  define QZI_API __attribute__((visibility("default")))
#else
#  define QZI_API
#endif

#ifdef __cplusplus
extern "C" {
#endif

#define QZI_ABI_VERSION 1u
#define QZI_ERROR_CAPACITY 512u
#define QZI_LAYOUT_SLOTS 6u

/* Capability bits reported by qzi_abi_features(). A v1 library built before
 * image editing / ControlNet does not export that symbol at all; callers should
 * probe for the export first (NativeLibrary.TryGetExport on .NET) and treat its
 * absence as "no optional features". Both bits are additive: QZI_ABI_VERSION
 * stays 1 and every pre-existing struct and export keeps its exact layout. */
#define QZI_FEATURE_QWEN21_EDIT    0x1u
#define QZI_FEATURE_ZIMAGE_CONTROL 0x2u
/* Advanced WanGP editing: outpainting, LanPaint and RGBA output. All three are
 * pure orchestration / sampling on the SAME 7B weights; no new checkpoint. */
#define QZI_FEATURE_QWEN21_EDIT_ADV 0x4u
/* Z-Image Turbo Fun ControlNet Union 2.x mask inpainting. WanGP builds the
 * 33-channel context as [control_latent | keep_mask | inpaint_latent]; this
 * bit means the last 17 planes can actually be populated from a mask. */
#define QZI_FEATURE_ZIMAGE_INPAINT  0x8u
/* Qwen-Image 2.1 identity reference: one or more reference images are supplied
 * as IDENTITY CONDITION (WanGP video_prompt_type="I" / image_refs), not as an
 * img2img denoising origin. Output is a fresh generation that keeps the face.
 * Both the deterministic reference backend and the CUDA condition-prefix DiT
 * backend implement this path. */
#define QZI_FEATURE_QWEN21_IDENTITY_REF 0x10u
/* Low-VRAM / memory profile. The engine can observe device VRAM and select a
 * budget preset that keeps the 7B DiT, VAEs and text tower runnable on small
 * cards (WanGP's mmgp profileHigh/profileLow behaviour). Additive like every
 * other bit: QZI_ABI_VERSION stays 1 and no existing struct or export moves. */
#define QZI_FEATURE_LOW_VRAM 0x20u
/* Z-Image LoRA adapters (seventh additive increment). A bare adapter file name
 * resolved inside zimage_lora_dir is merged into the resident DiT before
 * denoising; works for BF16 / Quanto / Nunchaku packed checkpoints. */
#define QZI_FEATURE_ZIMAGE_LORA 0x40u
/* Z-Image LoRA combined with ControlNet / inpaint (eighth additive increment).
 * The same zimage_lora_dir adapter is merged into the resident DiT and the
 * ControlNet Union hint is injected in the same generation; works for BF16 /
 * Quanto and Nunchaku packed checkpoints. Both new entry points
 * (qzi_generate_zimage_control_lora / qzi_generate_zimage_inpaint_lora) are
 * covered by this single bit. */
#define QZI_FEATURE_ZIMAGE_LORA_CONTROL 0x80u
/* Qwen-Image 2.1 Fun ControlNet-Union (ninth additive increment). A parallel
 * chain of 16 BF16 control blocks emits per-layer skip hints that are added to
 * the base DiT hidden state; the 129-channel control context is built from a
 * control image (64), a keep mask (1) and an inpaint source (64). Works on
 * both tiers and combines with the base.lora adapter fields. */
#define QZI_FEATURE_QWEN21_CONTROL 0x100u

/* WanGP accepts at most 10 ordered reference images. */
#define QZI_MAX_IDENTITY_REFS 10u
/* Default WanGP image_refs_relative_size used by this project's casting recipe
 * (tools/wgp_qwen_characters.py); the slider range is 20..100. */
#define QZI_IDENTITY_REF_DEFAULT_WEIGHT 70.0f
/* Default cap on the LONGEST side used for VAE-encoding a reference image.
 * A 1024x1024 reference otherwise allocates ~13 GiB in qzen_qwen21_vae_encode
 * and OOMs; references are downscaled to this grid before encoding and the
 * latent is upsampled back to the output grid. Must be a multiple of 16. */
#define QZI_REFERENCE_ENCODE_DEFAULT_MAX_SIDE 768u

/* Outpainting margins and source offsets are aligned to 32 pixels, matching
 * models/qwen21/pipeline.py OUTPAINTING_ALIGNMENT. */
#define QZI_OUTPAINT_ALIGNMENT 32u

/* WanGP qwen21_handler model_modes: 0 = "Masked Denoising", the four nonzero
 * modes select LanPaint with NSteps = 2 / 5 / 10 / 15 inner Langevin iterations
 * before each sampler step. LanPaint needs no extra weights. */
#define QZI_EDIT_MODE_MASKED       0u
#define QZI_EDIT_MODE_LANPAINT_2   2u
#define QZI_EDIT_MODE_LANPAINT_5   3u
#define QZI_EDIT_MODE_LANPAINT_10  4u
#define QZI_EDIT_MODE_LANPAINT_15  5u

/* Maximum byte length of a LoRA adapter file name (excluding the NUL).
 * Both sides of the ABI reject longer names instead of truncating them. */
#define QZI_LORA_NAME_MAX 255u

/* Layout slot indices reported by qzi_abi_layout(). */
#define QZI_LAYOUT_ENGINE_CONFIG  0u
#define QZI_LAYOUT_QWEN21_REQUEST 1u
#define QZI_LAYOUT_ZIMAGE_REQUEST 2u
#define QZI_LAYOUT_CALLBACKS      3u
#define QZI_LAYOUT_IMAGE          4u
#define QZI_LAYOUT_HEALTH         5u

typedef enum qzi_status {
    QZI_OK                   = 0,
    QZI_ERR_INVALID_ARGUMENT = 1,  /* malformed request / failed validation   */
    QZI_ERR_NOT_CONFIGURED   = 2,  /* model pack missing / engine not created */
    QZI_ERR_UNSUPPORTED      = 3,  /* tier, checkpoint or feature unavailable */
    QZI_ERR_BUSY             = 4,  /* another generation owns the device     */
    QZI_ERR_CANCELLED        = 5,  /* cancellation callback asked to stop    */
    QZI_ERR_OUT_OF_MEMORY    = 6,
    QZI_ERR_ENGINE           = 7,  /* model load, denoise, VAE, device error */
    QZI_ERR_INTERNAL         = 8
} qzi_status;

typedef enum qzi_model_kind {
    QZI_MODEL_NONE    = 0,
    QZI_MODEL_QWEN21  = 1,
    QZI_MODEL_ZIMAGE  = 2
} qzi_model_kind;

/* Opaque engine instance. Created by qzi_engine_create, freed by
 * qzi_engine_destroy. Not thread-safe for concurrent generation; the ABI
 * serialises generation with QZI_ERR_BUSY by design (one GPU, one resident
 * model). */
typedef struct qzi_engine qzi_engine;

typedef struct qzi_engine_config {
    uint32_t     abi_version;   /* must be QZI_ABI_VERSION */
    const char  *qwen21_dir;    /* NUL UTF-8, may be NULL */
    const char  *zimage_dir;    /* NUL UTF-8, may be NULL */
    const char  *cache_dir;     /* NUL UTF-8, may be NULL */
    int32_t      device_id;     /* -1 = auto */
    int32_t      thread_count;  /*  0 = auto */
    uint32_t     flags;         /* reserved, must be 0 */
} qzi_engine_config;

/* Qwen-Image 2.1 text-to-image request. Rules mirror the vendored engine:
 * width/height are multiples of 32 in [32, 2048], w*h <= 2048*2048;
 * tier "turbo" forces steps == 8 and guidance == 1.0 and rejects
 * negative_prompt; "base" allows steps 1..50, guidance 1..20.
 * A zero steps / guidance means "use the tier default" (8/1.0 or 40/4.0);
 * qzi_generate_qwen21() resolves those defaults before the backend sees the
 * request, so both backends observe the same effective values.
 *
 * lora is a bare adapter file name resolved inside qwen21_lora_dir: at most
 * QZI_LORA_NAME_MAX bytes, containing no '/', '\\', ':', '..' or control
 * characters. LoRA works on both tiers. lora_scale == 0.0f means "engine
 * default" (1.0) and is the only value allowed without lora; any other value
 * requires lora, must be finite and must lie in [0.05, 4]. Invalid values are
 * rejected, never silently coerced. */
typedef struct qzi_qwen21_request {
    const char  *prompt;           /* required, non-empty, <= 16384 UTF-8 bytes */
    const char  *negative_prompt;  /* NULL or UTF-8; base tier only */
    const char  *tier;             /* NULL = "turbo", or "turbo" / "base" */
    const char  *lora;             /* NULL or a bare adapter file name */
    int32_t      width;
    int32_t      height;
    int32_t      steps;
    float        guidance;
    float        lora_scale;
    uint64_t     seed;
    uint32_t     flags;            /* reserved, must be 0 */
} qzi_qwen21_request;

/* Qwen-Image 2.1 image editing (img2img) request. Added in ABI v1 as a
 * purely additive extension: qzi_qwen21_request and every existing export keep
 * their exact layout, so a v1 library that predates editing still serves t2i
 * callers. Use qzi_abi_features() to test for QZI_FEATURE_QWEN21_EDIT before
 * calling qzi_generate_qwen21_edit().
 *
 * The reference image is planar RGB8: channel 0 occupies ref_w*ref_h bytes,
 * then channel 1, then channel 2. It is resampled to the output canvas with a
 * centre-cropped cover fit before VAE encoding. `mask` is optional, one byte
 * per reference pixel (255 = regenerate this pixel, 0 = keep the reference);
 * it is downsampled to the 1/16 latent grid and thresholded at 64, exactly like
 * WanGP's input_masks. Editable area is the WHITE part of the mask.
 *
 * `strength` is WanGP's denoising_strength: 1.0 starts from pure noise (a
 * text-to-image result), smaller values start closer to the reference. 0.0 is
 * the "use the engine default" sentinel (0.75). `masking_strength` is WanGP's
 * fraction of the remaining schedule during which unmasked latent cells are
 * restored to the reference trajectory; it requires `mask` and defaults to 1.0.
 * Both are validated, never silently coerced. */
typedef struct qzi_qwen21_edit_request {
    qzi_qwen21_request base;             /* the ordinary t2i request */
    const uint8_t     *reference_rgb;    /* required: [3][ref_w*ref_h] planar */
    uint32_t           reference_width;
    uint32_t           reference_height;
    const uint8_t     *mask;             /* NULL or [ref_w*ref_h] 8-bit */
    float              strength;         /* 0 sentinel, else 0.05..1.0 */
    float              masking_strength; /* 0 sentinel, else 0.05..1.0 */
    uint32_t           flags;            /* reserved, must be 0 */
} qzi_qwen21_edit_request;

/* Qwen-Image 2.1 ADVANCED image editing, additive in ABI v1 exactly like
 * qzi_qwen21_edit_request: no pre-existing struct or export changes. The old
 * edit request is the first member, so a caller can keep using
 * qzi_generate_qwen21_edit() unchanged; probe QZI_FEATURE_QWEN21_EDIT_ADV and
 * qzi_qwen21_edit_ex_layout() before calling qzi_generate_qwen21_edit_ex().
 *
 * Three WanGP capabilities that need NO new weights are exposed here:
 *
 * 1. Outpainting (Red Canvas). margin_* are output-canvas pixels on each side;
 *    all four must be multiples of QZI_OUTPAINT_ALIGNMENT (32) and leave at
 *    least a 32x32 source rectangle. The reference is centre-crop cover-fitted
 *    into that inner rectangle and composited on an opaque red (FF0000) canvas,
 *    the fixed WanGP suffix
 *      "Remove the red paddings on the sides and show what's behind them."
 *    is appended to the prompt, and the red margins always run the full
 *    denoise schedule while `strength` only applies to the painted interior.
 *    All zero margins mean "no outpainting".
 *
 * 2. LanPaint (model_mode 2/3/4/5). A training-free BiG-score Langevin
 *    refinement inserted before each sampler step. Requires `base.mask`;
 *    incompatible with outpainting (WanGP disables it for instruction
 *    outpainting) and forces denoising_strength = masking_strength = 1.0.
 *
 * 3. RGBA output (rgba != 0). The Qwen-Image 2.1 VAE decoder's conv_out has
 *    four channels; WanGP keeps the 4th as model-generated alpha when
 *    custom_settings.rgba == "Enabled" and writes an RGBA PNG. With rgba == 0
 *    the alpha channel is discarded and a normal RGB PNG is returned.
 *
 * NOTE on fidelity: this engine is an img2img sampler (the reference enters
 * through its VAE latent), not WanGP's Qwen3-VL vision-tower + DiT image
 * prefix. Outpainting therefore preserves the source through latent masking,
 * which is approximate; see docs/ENGINE_INTEGRATION.md. Multi-reference
 * editing, 20B edit/edit_plus/layered, Viggle / Pruna and accelerator profiles
 * need separate weights or a vision tower and are intentionally NOT exposed.
 */
typedef struct qzi_qwen21_edit_ex_request {
    qzi_qwen21_edit_request base;  /* the ordinary one-reference edit request */
    uint32_t margin_top;
    uint32_t margin_bottom;
    uint32_t margin_left;
    uint32_t margin_right;
    uint32_t model_mode;           /* 0 or QZI_EDIT_MODE_LANPAINT_* */
    uint32_t rgba;                 /* 0 = RGB PNG, nonzero = RGBA PNG */
    uint32_t flags;                /* reserved, must be 0 */
} qzi_qwen21_edit_ex_request;

/* Z-Image (Turbo / Nunchaku) text-to-image request. Rules mirror the engine:
 * width/height are multiples of 16 in [16, 2048], w*h <= 2048*2048;
 * checkpoint is NULL/"bf16" (default), "nunchaku", or a pack id such as
 * "nunchaku-r256". Turbo uses a fixed 8-step schedule; there is no CFG
 * branch, so no negative prompt and no steps/guidance fields. */
typedef struct qzi_zimage_request {
    const char  *prompt;       /* required, non-empty, <= 16384 UTF-8 bytes */
    const char  *checkpoint;   /* NULL/"bf16"/"nunchaku"/<pack id> */
    int32_t      width;
    int32_t      height;
    uint64_t     seed;
    uint32_t     flags;        /* reserved, must be 0 */
} qzi_zimage_request;

/* Z-Image LoRA adapter request, additive in ABI v1 exactly like the earlier
 * extensions: qzi_zimage_request and every existing export keep their exact
 * layout, and the new request embeds the ordinary t2i request as its first
 * member. Probe QZI_FEATURE_ZIMAGE_LORA and qzi_zimage_lora_layout() before
 * calling qzi_generate_zimage_lora().
 *
 * `lora` is a bare adapter file name resolved inside `zimage_lora_dir` (same
 * rules as the Qwen-Image 2.1 LoRA field): at most QZI_LORA_NAME_MAX bytes,
 * no '/', '\\', ':' or '..'. `lora_scale` is the adapter
 * strength; 0.0f is the "engine default 1.0" sentinel, any other value must
 * be finite and lie in [0.05, 4]. A nonzero scale without `lora` is rejected.
 * The adapter keys follow the WanGP / ComfyUI Z-Image naming:
 *   transformer.{layers|noise_refiner|context_refiner}.N.
 *     {attention.to_q|to_k|to_v|to_out.0, feed_forward.w1|w2|w3,
 *      adaLN_modulation.0}.{lora_A|lora_B}.weight
 * plus the non-block `t_embedder.mlp.0|2`, `x_embedder` (`all_x_embedder.2-1`),
 * `cap_embedder.1`, `final_layer.linear` and `final_layer.adaLN_modulation.1`
 * projections, an optional `transformer.` / `diffusion_model.` prefix, and the
 * `.lora.down/up.weight` / `.lora_down/up.weight` aliases. A `{module}.alpha`
 * scalar scales that module by alpha / rank (ComfyUI semantics); DoRA
 * `dora_scale` adapters are rejected. */
typedef struct qzi_zimage_lora_request {
    qzi_zimage_request base;    /* the ordinary t2i request */
    const char        *lora;    /* NULL or a bare adapter file name */
    float              lora_scale; /* 0 sentinel, else 0.05..4 */
    uint32_t           flags;   /* reserved, must be 0 */
} qzi_zimage_lora_request;

/* Z-Image Turbo Fun ControlNet Union (WanGP z_image_control2_1). Additive in
 * ABI v1, exactly like qzi_qwen21_edit_request: no existing struct or export
 * changes. Use qzi_abi_features() to test QZI_FEATURE_ZIMAGE_CONTROL before
 * calling qzi_generate_zimage_control().
 *
 * The control image is planar RGB8 (channel 0 occupies cw*ch bytes, then 1
 * and 2). It is resampled to the output canvas with a centre-cropped cover
 * fit, VAE-encoded to a 16-channel 1/8 latent, padded to the 33-channel
 * control context (control latent | zero keep-mask | zero inpaint latent) and
 * patchified with the DiT's 2x2 patch embedder. WanGP's "Union" weights are
 * trained on preprocessed control images (pose / canny / depth / scribble);
 * `control_type` is descriptive metadata only, "raw" means the caller already
 * supplies a Z-Image-format control image. This library does NOT run an edge /
 * pose / depth estimator -- doing that upstream keeps the C ABI dependency
 * free and matches WanGP's guide_preprocessing "V" path.
 *
 * `control_scale` is WanGP's control_context_scale (v2.1 default 0.65, v1/v2
 * 0.75). 0.0f is the "use engine default" sentinel; any other value must be
 * finite and lie in [0.05, 2.0]. Invalid values are rejected, never coerced. */
typedef struct qzi_zimage_control_request {
    qzi_zimage_request base;              /* the ordinary t2i request */
    const uint8_t     *control_rgb;       /* required: [3][cw*ch] planar */
    uint32_t           control_width;
    uint32_t           control_height;
    const char        *control_type;      /* NULL/"auto"/"pose"/"canny"/"depth"/"scribble"/"raw" */
    float              control_scale;     /* 0 sentinel, else 0.05..2.0 */
    uint32_t           flags;             /* reserved, must be 0 */
} qzi_zimage_control_request;

/* Z-Image Turbo Fun ControlNet Union 2.x INPAINTING, additive in ABI v1 in
 * exactly the same way as the three increments above: the ordinary ControlNet
 * request is the first member, no pre-existing struct or export changes.
 * Probe QZI_FEATURE_ZIMAGE_INPAINT and qzi_zimage_inpaint_layout() before
 * calling qzi_generate_zimage_inpaint().
 *
 * The mask is a one-channel 8-bit plane [mw*mh]. WHITE (255) means "repaint
 * this area from the prompt", BLACK (0) means "keep the source image". Both
 * the control image and the mask are centre-crop cover-fitted to the output
 * canvas independently, so they need not share the same dimensions.
 *
 * This mirrors WanGP models/z_image/pipeline_z_image.py (Union 2.x branch):
 *   inpaint_image  = control_image * (1 - mask)
 *   inpaint_latent = vae.encode(inpaint_image)
 *   keep_mask      = 1 - mask, contracted to the 1/8 latent grid
 *   context        = [control_latent(16) | keep_mask(1) | inpaint_latent(16)]
 * A plain ControlNet call leaves the last 17 planes at zero, which is the
 * WanGP no-mask path. Only the 33-channel Union v2 / v2.1 weights support
 * inpainting; 16-channel v1 weights are rejected by the real backend.
 *
 * This library does NOT run an edge / pose / depth estimator on the control
 * image, and does not implement WanGP's optional input_ref_images replacement
 * of control_latent (its UI option is disabled upstream). */
typedef struct qzi_zimage_inpaint_request {
    qzi_zimage_control_request base;      /* the ordinary ControlNet request */
    const uint8_t     *mask;              /* required: [mw*mh] 8-bit, white = repaint */
    uint32_t           mask_width;
    uint32_t           mask_height;
    uint32_t           flags;             /* reserved, must be 0 */
} qzi_zimage_inpaint_request;

/* Z-Image ControlNet + LoRA, the EIGHTH additive ABI v1 increment. The
 * ordinary ControlNet request is the first member, followed by the same LoRA
 * fields as qzi_zimage_lora_request (`lora`, `lora_scale`, `flags`). Probe
 * QZI_FEATURE_ZIMAGE_LORA_CONTROL, qzi_zimage_control_lora_layout() and
 * qzi_generate_zimage_control_lora() before calling.
 *
 * The adapter is resolved inside `zimage_lora_dir` and merged into the
 * resident DiT exactly like the plain t2i LoRA path; the ControlNet Union hint
 * is injected in the same generation. `lora_scale` follows the same rules:
 * 0.0f is the "engine default 1.0" sentinel, any other value must be finite
 * and lie in [0.05, 4]; a nonzero scale without `lora` is rejected. An empty
 * (NULL or "") `lora` keeps the historical ControlNet bytes unchanged. */
typedef struct qzi_zimage_control_lora_request {
    qzi_zimage_control_request base;    /* the ordinary ControlNet request */
    const char                *lora;    /* NULL or a bare adapter file name */
    float                      lora_scale; /* 0 sentinel, else 0.05..4 */
    uint32_t                   flags;   /* reserved, must be 0 */
} qzi_zimage_control_lora_request;

/* Z-Image Union 2.x inpaint + LoRA, additive in ABI v1 in exactly the same
 * way as the increments above: the ordinary inpaint request is the first
 * member, followed by the LoRA fields. Probe
 * QZI_FEATURE_ZIMAGE_LORA_CONTROL, qzi_zimage_inpaint_lora_layout() and
 * qzi_generate_zimage_inpaint_lora() before calling. All adapter rules match
 * qzi_zimage_control_lora_request. */
typedef struct qzi_zimage_inpaint_lora_request {
    qzi_zimage_inpaint_request base;    /* the ordinary inpaint request */
    const char                *lora;    /* NULL or a bare adapter file name */
    float                      lora_scale; /* 0 sentinel, else 0.05..4 */
    uint32_t                   flags;   /* reserved, must be 0 */
} qzi_zimage_inpaint_lora_request;

/* Qwen-Image 2.1 IDENTITY REFERENCE, additive in ABI v1 exactly like the four
 * increments above: qzi_qwen21_request and every existing export keep their
 * layout, and the new request embeds the ordinary t2i request as its first
 * member. Probe QZI_FEATURE_QWEN21_IDENTITY_REF and
 * qzi_qwen21_identity_ref_layout() before calling
 * qzi_generate_qwen21_identity_ref().
 *
 * This is the WanGP "video_prompt_type='I'" (Reference Images Are People or
 * Objects) semantic, NOT image editing: every reference image is VAE-encoded
 * and injected as an identity CONDITION, and denoising starts from PURE NOISE.
 * The output is a brand-new image of the same person in a different outfit /
 * pose / angle, so identity locking and large wardrobe changes do not fight
 * each other the way they do in the img2img edit path.
 *
 * `reference_rgb` is an ARRAY of `reference_count` planar RGB8 buffers. Buffer
 * i holds 3 * reference_width[i] * reference_height[i] bytes (R plane, then G,
 * then B). All buffers, the width/height arrays, and the pixel data are owned
 * by the caller and only read during the synchronous call.
 *
 * `identity_ref_weight` mirrors WanGP's image_refs_relative_size (slider 20..100).
 * 0.0f is the "use the engine default" sentinel (70). Finite values must lie in
 * 20..100. Invalid values are rejected, never silently coerced.
 *
 * `reference_encode_max_side` decouples the reference VAE-encode resolution
 * from the OUTPUT canvas: each reference is cover-fitted and downscaled so its
 * longest side is at most this value before encoding (a 1024x1024 reference
 * otherwise allocates ~13 GiB and OOMs). It must be a multiple of 16; 0 means
 * "use the engine default" (768). The result latent is upsampled back to the
 * output grid. This knob does not change the output canvas dimensions. */
typedef struct qzi_qwen21_identity_ref_request {
    qzi_qwen21_request   base;                   /* the ordinary t2i request */
    const uint8_t *const *reference_rgb;          /* [count] planar RGB8 buffers */
    const uint32_t       *reference_widths;       /* [count] widths (1..4096) */
    const uint32_t       *reference_heights;      /* [count] heights (1..4096) */
    uint32_t              reference_count;        /* 1..QZI_MAX_IDENTITY_REFS */
    float                 identity_ref_weight;    /* 0 sentinel, else 20..100 */
    uint32_t              reference_encode_max_side; /* 0 sentinel, else multiple of 16 */
    uint32_t              flags;                  /* reserved, must be 0 */
} qzi_qwen21_identity_ref_request;

/* Qwen-Image 2.1 Fun ControlNet-Union (VACE-style), the NINTH additive ABI v1
 * increment: qzi_qwen21_request and every existing export keep their exact
 * layout, and the ordinary t2i request is embedded as the first member (so
 * the existing lora / lora_scale fields apply unchanged: ControlNet + LoRA
 * needs no separate entry point). Probe QZI_FEATURE_QWEN21_CONTROL,
 * qzi_qwen21_control_layout() and qzi_generate_qwen21_control() before calling.
 *
 * The checkpoint is PAI/Qwen-Image-2.1-Fun-Controlnet-Union (7.03 GiB BF16,
 * 16 control blocks on base layers 0,2,...,30, control_in_dim 129). All three
 * image inputs are planar RGB8 (channel 0 occupies w*h bytes, then 1 and 2),
 * cover-fitted to the output canvas independently, and folded into one
 * 129-channel control context per target token:
 *   control_latents (64)  = VAE encode of control_rgb, normalised (or zeros)
 *   mask_latent    (1)    = 1 - mask, contracted to the 1/16 latent grid
 *                           (1 = keep the source, 0 = regenerate; zeros when
 *                           no mask is given)
 *   inpaint_latent (64)   = VAE encode of inpaint_rgb * (mask < 0.5), i.e. the
 *                           region to regenerate is zeroed (or zeros when no
 *                           inpaint_rgb is given)
 * control_rgb carries the structure condition (Canny / Depth / HED / Lineart /
 * MLSD / Pose / Scribble / Grayscale, or any RGB guide); inpaint_rgb + mask
 * carry the inpaint source. At least one of control_rgb / inpaint_rgb is
 * required; mask requires inpaint_rgb. control_type is descriptive metadata
 * only (this library runs NO edge / pose / depth estimator).
 *
 * control_scale is the hint weight: 1.0 is the published full strength, 0.0f
 * is the "engine default" sentinel (1.0); any other value must be finite and
 * lie in [0.05, 2.0]. The same conditioning is fed to both CFG passes. */
typedef struct qzi_qwen21_control_request {
    qzi_qwen21_request base;            /* the ordinary t2i request (incl. lora) */
    const uint8_t     *control_rgb;     /* NULL or [3][cw*ch] planar RGB8 */
    uint32_t           control_width;   /* 0 iff control_rgb is NULL */
    uint32_t           control_height;  /* 0 iff control_rgb is NULL */
    const char        *control_type;    /* NULL/"auto"/"pose"/"canny"/"depth"/"hed"/"lineart"/"mlsd"/"scribble"/"grayscale"/"raw" */
    float              control_scale;   /* 0 sentinel (= 1.0), else 0.05..2.0 */
    const uint8_t     *inpaint_rgb;     /* NULL or [3][iw*ih] planar RGB8 */
    uint32_t           inpaint_width;   /* 0 iff inpaint_rgb is NULL */
    uint32_t           inpaint_height;  /* 0 iff inpaint_rgb is NULL */
    const uint8_t     *mask;            /* NULL or [mw*mh] 8-bit, white = repaint */
    uint32_t           mask_width;      /* 0 iff mask is NULL */
    uint32_t           mask_height;     /* 0 iff mask is NULL */
    uint32_t           flags;           /* reserved, must be 0 */
} qzi_qwen21_control_request;

/* LOW-VRAM / MEMORY PROFILE, the SIXTH additive ABI v1 increment. Just like the
 * five before it, this is probed through qzi_abi_features() + export discovery;
 * no pre-existing struct, export or vtable slot changes size or position.
 *
 * WanGP runs the same 7B model on 8 GiB cards by keeping weights in RAM and
 * streaming blocks to the GPU (mmgp profileHigh/profileLow). This engine keeps
 * the INT8 DiT resident, so its equivalent levers are: how much VRAM the async
 * allocator is allowed to hold before returning blocks to the driver, the
 * longest side used to VAE-encode a reference, and whether the denoiser stays
 * mapped between requests. A profile is a named bundle of those levers so an
 * application does not have to know the individual knobs.
 *
 * AUTO (0) resolves once at engine create from the device's total VRAM:
 *   >= 20 GiB  -> high      (fastest; pool keeps blocks resident)
 *   >= 12 GiB  -> balanced
 *   >=  8 GiB  -> low       (smaller encode cap, tighter pool)
 *    <  8 GiB  -> lowest    (smallest encode cap, tightest pool)
 * An unknown VRAM total (reference backend) resolves to "balanced". */
typedef enum qzi_memory_profile {
    QZI_MEMORY_AUTO     = 0,
    QZI_MEMORY_HIGH     = 1,
    QZI_MEMORY_BALANCED = 2,
    QZI_MEMORY_LOW      = 3,
    QZI_MEMORY_LOWEST   = 4
} qzi_memory_profile;

/* Resolved, read-only description of a profile. `qzi_engine_memory_plan()`
 * fills it from the engine's active profile and the live device VRAM; nothing
 * in it is writable. All sizes are in MiB unless noted.
 *   pool_release_mib     - async allocator release threshold (blocks above it
 *                          go back to the driver instead of staying pooled).
 *                          The current engine default is 24576 (24 GiB), which
 *                          never releases on a small card; LOW / LOWEST lower
 *                          it so freed blocks return to the driver.
 *   reference_encode_cap - longest side for VAE-encoding a reference image;
 *                          this is the DEFAULT applied when a request passes 0
 *                          for reference_encode_max_side. An explicit request
 *                          value still wins.
 *   total_vram_mib / free_vram_mib - -1 when the device cannot be queried. */
typedef struct qzi_memory_plan {
    int32_t  profile;               /* one of qzi_memory_profile, never AUTO */
    int64_t  total_vram_mib;
    int64_t  free_vram_mib;
    int32_t  pool_release_mib;
    int32_t  reference_encode_cap;  /* longest side, px */
    uint32_t flags;                 /* reserved, 0 */
} qzi_memory_plan;

/* Progress callback. `phase` is a static literal: "model load", "text",
 * "image encode" (image edits / ControlNet: VAE-encoding the reference or
 * control image), "dit"
 * (completed/total = denoise steps actually re-run), "vae", "encode".
 * The callback runs on the generation thread; it must be fast and must not
 * call back into the engine. */
typedef void (*qzi_progress_fn)(const char *phase, int32_t completed,
                                int32_t total, double elapsed_seconds,
                                void *user);

/* Cancellation callback. The engine polls it between phases/steps; a non-zero
 * return aborts the generation with QZI_ERR_CANCELLED. May be NULL. Runs on
 * the generation thread. */
typedef int (*qzi_cancel_fn)(void *user);

typedef struct qzi_callbacks {
    qzi_progress_fn  progress;
    qzi_cancel_fn    should_cancel;
    void            *user;       /* passed verbatim to both callbacks */
} qzi_callbacks;

/* Output image. `data` points to a complete PNG file (image/png) owned by the
 * engine until qzi_image_release() is called with the same `token`. */
typedef struct qzi_image {
    const uint8_t *data;
    size_t         size;
    uint32_t       width;
    uint32_t       height;
    uint64_t       token;
} qzi_image;

typedef struct qzi_health {
    qzi_model_kind  resident_model;
    int32_t         busy;
    int32_t         queue_depth;
    int32_t         device_id;
    int64_t         free_vram_mib;
    int64_t         total_vram_mib;
    uint64_t        served;
    uint64_t        rejected;
    double          uptime_seconds;
    int32_t         reference_backend; /* 1 = deterministic reference backend */
} qzi_health;

/* ---- ABI surface ------------------------------------------------------- */

QZI_API uint32_t    qzi_abi_version(void);
QZI_API const char *qzi_status_text(qzi_status status);

/* Additive capability query. QZI_ABI_VERSION stays 1: no existing struct or
 * export changed, so this is the only way to distinguish an editing-capable
 * v1 library from an older one. The bit describes what this LIBRARY implements,
 * not the registered backend: a custom backend with a NULL edit slot still
 * answers QZI_ERR_UNSUPPORTED from qzi_generate_qwen21_edit(). */
QZI_API uint32_t    qzi_abi_features(void);

/* sizeof(qzi_qwen21_edit_request) / sizeof(qzi_zimage_control_request), so a
 * managed wrapper can reject a struct-packing mismatch before passing a
 * pointer across the ABI. Additive in v1: qzi_abi_layout() keeps its original
 * six slots and old libraries do not export these symbols at all. */
QZI_API size_t      qzi_qwen21_edit_layout(void);
QZI_API size_t      qzi_zimage_control_layout(void);
/* sizeof(qzi_qwen21_edit_ex_request); additive in v1, old libraries do not
 * export it at all. */
QZI_API size_t      qzi_qwen21_edit_ex_layout(void);
/* sizeof(qzi_zimage_inpaint_request); additive in v1, old libraries do not
 * export it at all. */
QZI_API size_t      qzi_zimage_inpaint_layout(void);
/* sizeof(qzi_qwen21_identity_ref_request); fifth additive increment, old
 * libraries do not export it at all. */
QZI_API size_t      qzi_qwen21_identity_ref_layout(void);
/* sizeof(qzi_memory_plan); sixth additive increment (low-VRAM). */
QZI_API size_t      qzi_memory_plan_layout(void);
/* sizeof(qzi_zimage_lora_request); seventh additive increment (Z-Image LoRA). */
QZI_API size_t      qzi_zimage_lora_layout(void);
/* sizeof(qzi_zimage_control_lora_request) / sizeof(qzi_zimage_inpaint_lora_request);
 * eighth additive increment (Z-Image ControlNet / inpaint + LoRA). */
QZI_API size_t      qzi_zimage_control_lora_layout(void);
QZI_API size_t      qzi_zimage_inpaint_lora_layout(void);
/* sizeof(qzi_qwen21_control_request); ninth additive increment (Qwen-Image 2.1
 * Fun ControlNet-Union). */
QZI_API size_t      qzi_qwen21_control_layout(void);

/* Reports sizeof() for the six POD structs above. Used by the managed wrapper
 * to fail fast on a struct-packing mismatch instead of corrupting memory. */
QZI_API qzi_status  qzi_abi_layout(size_t *sizes, size_t count);

/* Registers (or replaces) the generation backend. Must be called before
 * qzi_engine_create. NULL restores the built-in reference backend. The
 * pointed-to vtable is copied. See qzi_backend.h. */
struct qzi_backend;
QZI_API qzi_status  qzi_register_backend(const struct qzi_backend *backend);

QZI_API qzi_status  qzi_engine_create(const qzi_engine_config *config,
                                      qzi_engine **out_engine,
                                      char *error, size_t error_cap);
QZI_API void        qzi_engine_destroy(qzi_engine *engine);

QZI_API qzi_status  qzi_engine_health(qzi_engine *engine, qzi_health *out,
                                      char *error, size_t error_cap);
QZI_API qzi_status  qzi_engine_unload(qzi_engine *engine,
                                      char *error, size_t error_cap);

QZI_API qzi_status  qzi_generate_qwen21(qzi_engine *engine,
                                         const qzi_qwen21_request *request,
                                         const qzi_callbacks *callbacks,
                                         qzi_image *out_image,
                                         char *error, size_t error_cap);
QZI_API qzi_status  qzi_generate_zimage(qzi_engine *engine,
                                        const qzi_zimage_request *request,
                                        const qzi_callbacks *callbacks,
                                        qzi_image *out_image,
                                        char *error, size_t error_cap);
/* Z-Image Turbo LoRA adapter generation. Same single-flight, progress,
 * cancellation and buffer-ownership rules as qzi_generate_zimage(). Returns
 * QZI_ERR_UNSUPPORTED when the registered backend has no Z-Image LoRA slot.
 * The adapter keeps the checkpoint selection in `request->base.checkpoint`. */
QZI_API qzi_status  qzi_generate_zimage_lora(qzi_engine *engine,
                                             const qzi_zimage_lora_request *request,
                                             const qzi_callbacks *callbacks,
                                             qzi_image *out_image,
                                             char *error, size_t error_cap);

/* Qwen-Image 2.1 image editing. Same single-flight, progress, cancellation
 * and buffer-ownership rules as qzi_generate_qwen21(). Returns
 * QZI_ERR_UNSUPPORTED when the registered backend has no editing slot.
 * The reference/mask buffers are only read during the call and remain owned
 * by the caller. */
QZI_API qzi_status  qzi_generate_qwen21_edit(qzi_engine *engine,
                                             const qzi_qwen21_edit_request *request,
                                             const qzi_callbacks *callbacks,
                                             qzi_image *out_image,
                                             char *error, size_t error_cap);

/* Z-Image Turbo ControlNet Union generation. Same single-flight, progress,
 * cancellation and buffer-ownership rules as qzi_generate_zimage(). Returns
 * QZI_ERR_UNSUPPORTED when the registered backend has no control slot, and
 * QZI_ERR_NOT_CONFIGURED when the real backend has no ControlNet weights.
 * The control_rgb buffer is only read during the call and remains owned by
 * the caller. */
QZI_API qzi_status  qzi_generate_zimage_control(qzi_engine *engine,
                                                const qzi_zimage_control_request *request,
                                                const qzi_callbacks *callbacks,
                                                qzi_image *out_image,
                                                char *error, size_t error_cap);

/* Advanced Qwen-Image 2.1 image editing (outpainting / LanPaint / RGBA).
 * Same single-flight, progress, cancellation and buffer-ownership rules as
 * qzi_generate_qwen21_edit(). Returns QZI_ERR_UNSUPPORTED when the registered
 * backend has no advanced-edit slot. All caller-owned buffers (reference,
 * mask) are only read during the call. The returned PNG is RGB (color type 2)
 * or RGBA (color type 6) according to request->rgba. */
QZI_API qzi_status  qzi_generate_qwen21_edit_ex(qzi_engine *engine,
                                                const qzi_qwen21_edit_ex_request *request,
                                                const qzi_callbacks *callbacks,
                                                qzi_image *out_image,
                                                char *error, size_t error_cap);

/* Z-Image Turbo Fun ControlNet Union 2.x mask inpainting. Same single-flight,
 * progress, cancellation and buffer-ownership rules as
 * qzi_generate_zimage_control(). Returns QZI_ERR_UNSUPPORTED when the
 * registered backend has no inpaint slot or its Union weights are v1, and
 * QZI_ERR_NOT_CONFIGURED when the real backend has no ControlNet weights.
 * The control_rgb and mask buffers are only read during the call and remain
 * owned by the caller. */
QZI_API qzi_status  qzi_generate_zimage_inpaint(qzi_engine *engine,
                                                const qzi_zimage_inpaint_request *request,
                                                const qzi_callbacks *callbacks,
                                                qzi_image *out_image,
                                                char *error, size_t error_cap);

/* Z-Image ControlNet / inpaint combined with a LoRA adapter (eighth additive
 * ABI v1 increment). Same single-flight, progress, cancellation and
 * buffer-ownership rules as qzi_generate_zimage_control() /
 * qzi_generate_zimage_inpaint(). Returns QZI_ERR_UNSUPPORTED when the
 * registered backend lacks the matching combined slot. The adapter is resolved
 * inside `zimage_lora_dir`; a bad name / missing directory / missing file
 * fails before any multi-GB weight load. */
QZI_API qzi_status  qzi_generate_zimage_control_lora(
                                    qzi_engine *engine,
                                    const qzi_zimage_control_lora_request *request,
                                    const qzi_callbacks *callbacks,
                                    qzi_image *out_image,
                                    char *error, size_t error_cap);
QZI_API qzi_status  qzi_generate_zimage_inpaint_lora(
                                    qzi_engine *engine,
                                    const qzi_zimage_inpaint_lora_request *request,
                                    const qzi_callbacks *callbacks,
                                    qzi_image *out_image,
                                    char *error, size_t error_cap);

/* Qwen-Image 2.1 identity-reference generation (WanGP image_refs / "I" mode).
 * Same single-flight, progress, cancellation and buffer-ownership rules as
 * qzi_generate_qwen21(). Returns QZI_ERR_UNSUPPORTED when the registered
 * backend has no identity-ref slot. All reference buffers, width/height arrays
 * and their pixels are only read during the call and remain owned by the
 * caller. Requires the fifth additive capability bit and layout export. */
QZI_API qzi_status  qzi_generate_qwen21_identity_ref(
                                    qzi_engine *engine,
                                    const qzi_qwen21_identity_ref_request *request,
                                    const qzi_callbacks *callbacks,
                                    qzi_image *out_image,
                                    char *error, size_t error_cap);

/* Qwen-Image 2.1 Fun ControlNet-Union generation (ninth additive ABI v1
 * increment). Same single-flight, progress, cancellation and buffer-ownership
 * rules as qzi_generate_qwen21(). Returns QZI_ERR_UNSUPPORTED when the
 * registered backend has no control slot, and QZI_ERR_NOT_CONFIGURED when the
 * real backend has no qwen21_control_dir configured. The control_rgb /
 * inpaint_rgb / mask buffers are only read during the call and remain owned
 * by the caller. */
QZI_API qzi_status  qzi_generate_qwen21_control(
                                    qzi_engine *engine,
                                    const qzi_qwen21_control_request *request,
                                    const qzi_callbacks *callbacks,
                                    qzi_image *out_image,
                                    char *error, size_t error_cap);

/* LOW-VRAM / MEMORY PROFILE (sixth additive increment). Probe
 * QZI_FEATURE_LOW_VRAM and qzi_memory_plan_layout() first. Setting a profile
 * is a cheap, synchronous control-plane call (no model load); it changes how
 * subsequent generations budget VRAM. AUTO resolves from the live device VRAM
 * at engine create. Both calls return QZI_ERR_UNSUPPORTED when the loaded
 * library predates this increment. */
QZI_API qzi_status  qzi_engine_set_memory_profile(qzi_engine *engine,
                                                  qzi_memory_profile profile,
                                                  char *error, size_t error_cap);
QZI_API qzi_status  qzi_engine_memory_plan(qzi_engine *engine,
                                           qzi_memory_plan *out,
                                           char *error, size_t error_cap);

/* Releases the buffer behind out_image and zeroes the struct. Idempotent for
 * a zeroed image; calling twice with the same token is undefined. */
QZI_API void        qzi_image_release(qzi_engine *engine, qzi_image *image);

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif /* QZI_H */
