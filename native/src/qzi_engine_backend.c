/*
 * qzi_engine_backend.c -- real Qwen-Image 2.1 / Z-Image backend.
 *
 * Compiled into QwenZImageNative.dll / libQwenZImageNative.so only when
 * -DQZI_WITH_CUDA_ENGINE=ON. It implements the qzi_backend vtable by calling
 * the vendored C/CUDA engine in engine/ directly -- in-process, no HTTP, no
 * Go, no JSON hop. qzi.c still owns validation, single-flight serialisation,
 * progress plumbing and buffer ownership.
 *
 * Orchestration is a direct port of the upstream resident service's
 * serve_execute_qwen21() / serve_execute_zimage() paths, minus the HTTP
 * server state: the DiT stays resident across calls, the text tower is
 * attached lazily, and PNG bytes are produced in memory rather than written
 * to a temp file and read back.
 */

#include "qzi.h"
#include "qzi_backend.h"
#include "qzi_env.h"
#include "qzi_internal.h"
#include "qzi_png.h"

#include "qzen_config.h"
#include "qzen_gpu.h"
#include "qzen_tokenizer.h"
#include "qzen_qwen21_dit.h"
#include "qzen_qwen21_text.h"
#include "qzen_qwen21_vision.h"
#include "qzen_qwen21_vae.h"
#include "qzen_qwen21_pipeline.h"
#include "qzen_zimage_pipeline.h"
#include "qzen_zimage_vae.h"
#include "qzen_zimage_control.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#if defined(_WIN32)
#include <windows.h>
#endif
/* On Windows the vendored engine's win32 shim supplies <dirent.h> (it is
 * force-included via /FI by qzen_apply_platform_flags and lives in the shim's
 * include directory). Keep the include unconditional: resolve_zimage_pack()
 * enumerates SVDQ packs on every platform. */
#include <dirent.h>

#define QZEN_PATH_CAP 1024
#define QZEN_ERR_CAP  512

/* ------------------------------------------------------------------ state */

typedef struct qzen_state {
    /* Paths resolved from QwenZImage.config.json / the qzi_engine_config. */
    char qwen21_dir[QZEN_PATH_CAP];
    char qwen21_lora_dir[QZEN_PATH_CAP];
    char qwen21_control_dir[QZEN_PATH_CAP]; /* Fun ControlNet-Union weights */
    char zimage_dir[QZEN_PATH_CAP];
    char zimage_nunchaku_dir[QZEN_PATH_CAP];
    char zimage_control_dir[QZEN_PATH_CAP];  /* ControlNet Union 2.1 weights */
    char zimage_lora_dir[QZEN_PATH_CAP];     /* Z-Image LoRA adapters */
    /* Optional per-component Z-Image paths (empty = derive from zimage_dir). */
    char zimage_dit_dir[QZEN_PATH_CAP];
    char zimage_vae_dir[QZEN_PATH_CAP];
    char zimage_text_dir[QZEN_PATH_CAP];
    char zimage_tokenizer_path[QZEN_PATH_CAP];
    char z_tokenizer_path[QZEN_PATH_CAP];  /* resolved tokenizer.json for the text component */
    char text_cache_dir[QZEN_PATH_CAP];
    int  device_id;
    /* Low-VRAM budget. Resolved concrete profile plus the two active levers;
     * set at create from QZI_MEMORY_PROFILE, or later via the setter. The pool
     * threshold is applied to NEW contexts (set before the first generation);
     * the encode cap is applied to every subsequent request. */
    qzi_memory_profile memory_profile;
    int32_t  pool_release_mib;
    uint32_t reference_encode_cap;

    /* Qwen-Image 2.1 pack. */
    char q_turbo[QZEN_PATH_CAP];
    char q_base[QZEN_PATH_CAP];
    char q_vae[QZEN_PATH_CAP];
    char q_text[QZEN_PATH_CAP];
    char q_tokenizer[QZEN_PATH_CAP];
    int  q_paths_resolved;
    qzen_tokenizer     *tokenizer;
    qzen_qwen21_text   *text;
    qzen_qwen21_vision *vision;   /* borrowed text checkpoint, identity path only */
    qzen_qwen21_model  *dit;
    qzen_qwen21_vae    *vae;
    int   tier_resident;        /* -1 none, 0 base, 1 turbo */
    /* QZI_LORA_NAME_MAX + 1: never truncate an adapter name, otherwise two
     * different adapters sharing a prefix would look "resident" and the
     * wrong weights would stay merged. */
    char  lora_resident[QZI_LORA_NAME_MAX + 1];
    float lora_scale_resident;
    float *uncond;
    int    uncond_tokens;

    /* Z-Image pack. */
    char z_dit[QZEN_PATH_CAP];
    char z_vae[QZEN_PATH_CAP];
    char z_text[QZEN_PATH_CAP];
    char z_pack_file[QZEN_PATH_CAP];
    char z_pack_id[64];
    int  z_pack;                /* 0 none, -1 bf16, 1 nunchaku resident */
    /* Z-Image LoRA adapter merged into the resident DiT ("" = none). */
    char  z_lora_resident[QZI_LORA_NAME_MAX + 1];
    float z_lora_scale_resident;
    qzen_zimage_pipeline *zpipe;
    int  z_text_resident;
    /* ControlNet Union weights and the DiT they were uploaded to. Releasing
     * the DiT invalidates the device copies, so both are dropped together. */
    qzen_zimage_control *z_control;
    qzen_zimage_pipeline *z_control_pipe;
    /* Cached Z-Image VAE so warm generations do not reload ~330 MB from disk
     * and tear down the CUDA context on every call. */
    qzen_zvae *z_vae_model;
    char z_vae_loaded[QZEN_PATH_CAP];

    qzi_model_kind resident;
    uint64_t served;
    double   started;
} qzen_state;

/* --------------------------------------------------------------- utilities */

static void copy_path(char *out, size_t cap, const char *value)
{
    if (!value || !*value) { out[0] = '\0'; return; }
    snprintf(out, cap, "%s", value);
}

static int join_path(char *out, size_t cap, const char *dir, const char *name)
{
    int n = snprintf(out, cap, "%s/%s", dir, name);
    return n > 0 && (size_t)n < cap;
}

static int is_regular(const char *path)
{
    struct stat info;
    return stat(path, &info) == 0 && S_ISREG(info.st_mode);
}

static int is_directory(const char *path)
{
    struct stat info;
    return stat(path, &info) == 0 && S_ISDIR(info.st_mode);
}

/* A pack may be laid out as <pack>/<component>/ or as flat files directly in
 * <pack>. Prefer the subdirectory, fall back to the pack itself -- the same
 * rule the upstream service uses. */
static int component_dir(const char *pack, const char *name,
                         char *out, size_t cap)
{
    char sub[QZEN_PATH_CAP];
    if (!join_path(sub, sizeof(sub), pack, name)) return 0;
    if (is_directory(sub)) return join_path(out, cap, pack, name);
    return copy_path(out, cap, pack), 1;
}

static int first_file(const char *dir, const char *const *names, size_t count,
                      char *out, size_t cap)
{
    for (size_t i = 0; i < count; i++) {
        char path[QZEN_PATH_CAP];
        if (!join_path(path, sizeof(path), dir, names[i])) continue;
        if (is_regular(path)) return copy_path(out, cap, path), 1;
    }
    return 0;
}

/* The engine's GPU paths are opt-in through environment switches. An explicit
 * 0 in the environment is respected so small cards can stay on the CPU. Uses
 * qzi_getenv() so live Win32 env vars set by .NET are respected on Windows. */
static void enable_env(const char *name, const char *value)
{
    char current[64];
    if (qzi_getenv(name, current, sizeof(current)) != 0) return;
#ifdef _WIN32
    _putenv_s(name, value);
    SetEnvironmentVariableA(name, value);
#else
    setenv(name, value, 1);
#endif
}

static void set_env_force(const char *name, const char *value)
{
#ifdef _WIN32
    _putenv_s(name, value);
    SetEnvironmentVariableA(name, value);
#else
    setenv(name, value, 1);
#endif
}

static void enable_gpu_switches(void)
{
    static const char *const names[] = {
        "QWEN21_GPU", "QWEN21_VAE_GPU", "QWEN21_TEXT_GPU",
        "ZIMAGE_GPU", "ZIMAGE_VAE_GPU"
    };
    for (size_t i = 0; i < sizeof(names) / sizeof(names[0]); i++)
        enable_env(names[i], "1");
}

/* splitmix64 + Box-Muller, byte-for-byte the upstream sampler's noise so a
 * given seed reproduces the service's image. */
static void fill_noise(uint64_t seed, float *out, size_t count)
{
    uint64_t state = seed * 6364136223846793005ULL + 1442695040888963407ULL;
    for (size_t i = 0; i < count; i++) {
        state = state * 6364136223846793005ULL + 1442695040888963407ULL;
        double u1 = (double)((state >> 11) + 1) / 9007199254740993.0;
        state = state * 6364136223846793005ULL + 1442695040888963407ULL;
        double u2 = (double)(state >> 11) / 9007199254740992.0;
        double radius = sqrt(-2.0 * log(u1));
        out[i] = (float)(radius * cos(6.283185307179586 * u2));
    }
}

/* Planar RGB8 [3][H][W] -> interleaved [H][W][3] for the PNG encoder. */
static void pack_planar_rgb8(const uint8_t *planar, uint32_t width,
                             uint32_t height, uint8_t *packed)
{
    size_t pixels = (size_t)width * height;
    for (size_t i = 0; i < pixels; i++) {
        packed[i * 3 + 0] = planar[i];
        packed[i * 3 + 1] = planar[pixels + i];
        packed[i * 3 + 2] = planar[2 * pixels + i];
    }
}

/* ------------------------------------------------------------ image edits */

/* WanGP's cover fit: scale the reference to FILL the output canvas, then crop
 * the overflow equally from both sides (shared/utils/utils.py:693-749 and the
 * upstream service's H3_IMAGE_FIT_COVER). Stretching a 4:3 photo onto a square
 * canvas would change the composition before the model ever sees it.
 * `src` is planar [channels][sw*sh] uint8; `dst` is [channels][dw*dh].
 * Bilinear sampling keeps this dependency-free (no libpng / ffmpeg here). */
static int resample_planar_into(const uint8_t *src, uint32_t sw, uint32_t sh,
                                uint8_t *dst, uint32_t canvas_w, uint32_t canvas_h,
                                uint32_t dst_x, uint32_t dst_y,
                                uint32_t dw, uint32_t dh, uint32_t channels)
{
    if (!src || !dst || !sw || !sh || !dw || !dh || !channels ||
        dst_x + dw > canvas_w || dst_y + dh > canvas_h) return 0;
    const double scale = fmax((double)dw / (double)sw,
                              (double)dh / (double)sh);
    const double crop_x = ((double)sw * scale - (double)dw) * 0.5;
    const double crop_y = ((double)sh * scale - (double)dh) * 0.5;
    const size_t src_plane = (size_t)sw * sh;
    const size_t dst_plane = (size_t)canvas_w * canvas_h;

    for (uint32_t y = 0; y < dh; y++) {
        double sy = ((double)y + crop_y + 0.5) / scale - 0.5;
        if (sy < 0.0) sy = 0.0;
        if (sy > (double)sh - 1.0) sy = (double)sh - 1.0;
        const uint32_t y0 = (uint32_t)sy;
        const uint32_t y1 = y0 + 1 < sh ? y0 + 1 : y0;
        const double fy = sy - (double)y0;
        for (uint32_t x = 0; x < dw; x++) {
            double sx = ((double)x + crop_x + 0.5) / scale - 0.5;
            if (sx < 0.0) sx = 0.0;
            if (sx > (double)sw - 1.0) sx = (double)sw - 1.0;
            const uint32_t x0 = (uint32_t)sx;
            const uint32_t x1 = x0 + 1 < sw ? x0 + 1 : x0;
            const double fx = sx - (double)x0;
            const double w00 = (1.0 - fx) * (1.0 - fy);
            const double w10 = fx * (1.0 - fy);
            const double w01 = (1.0 - fx) * fy;
            const double w11 = fx * fy;
            const size_t dst_index =
                (size_t)(dst_y + y) * canvas_w + dst_x + x;
            for (uint32_t c = 0; c < channels; c++) {
                const uint8_t *plane = src + (size_t)c * src_plane;
                const double value =
                    (double)plane[(size_t)y0 * sw + x0] * w00 +
                    (double)plane[(size_t)y0 * sw + x1] * w10 +
                    (double)plane[(size_t)y1 * sw + x0] * w01 +
                    (double)plane[(size_t)y1 * sw + x1] * w11;
                dst[(size_t)c * dst_plane + dst_index] =
                    (uint8_t)(value < 0.0 ? 0.0 : value > 255.0 ? 255.0 : value + 0.5);
            }
        }
    }
    return 1;
}

/* Cover-fit into a canvas-filling buffer (the original edit path). */
static int resample_planar_cover(const uint8_t *src, uint32_t sw, uint32_t sh,
                                 uint32_t dw, uint32_t dh, uint32_t channels,
                                 uint8_t *dst)
{
    return resample_planar_into(src, sw, sh, dst, dw, dh, 0, 0, dw, dh, channels);
}

/* WanGP downsamples the painted mask to (width/16, height/16) with LANCZOS
 * and thresholds at >64 (`latent_mask = ... .gt(64)`). A 16x16 area mean is
 * the equivalent contraction for a hard brush mask, with no resampling
 * library required. WHITE (255) means "regenerate", BLACK means "keep". */
static int downsample_mask(const uint8_t *canvas_mask, uint32_t w, uint32_t h,
                           int latent_w, int latent_h, uint8_t *out)
{
    if (!canvas_mask || !out || latent_w <= 0 || latent_h <= 0 ||
        w != (uint32_t)latent_w * 16u || h != (uint32_t)latent_h * 16u)
        return 0;
    for (int ly = 0; ly < latent_h; ly++) {
        for (int lx = 0; lx < latent_w; lx++) {
            uint64_t sum = 0;
            for (uint32_t dy = 0; dy < 16; dy++) {
                const uint8_t *row = canvas_mask +
                    (size_t)(ly * 16 + (int)dy) * w + (size_t)lx * 16;
                for (uint32_t dx = 0; dx < 16; dx++) sum += row[dx];
            }
            out[(size_t)ly * latent_w + lx] =
                (uint8_t)((sum / 256) > 64 ? 1 : 0);
        }
    }
    return 1;
}

/* Z-Image Union 2.x inpainting: contract a canvas-sized 8-bit mask to the
 * VAE's 1/8 latent grid as a SOFT keep plane in [0,1].
 *   mask=255 (white, repaint)   -> keep 0.0
 *   mask=0   (black, keep)      -> keep 1.0
 * WanGP uses nearest-neighbour interpolation to the latent size, which for a
 * hard brush mask is the same as this 8x8 area mean; averaging also keeps
 * anti-aliased mask edges from turning into blocky staircases. The two other
 * mask consumers (the masked source image and this plane) therefore agree. */
static int downsample_mask_keep(const uint8_t *canvas_mask, uint32_t w,
                                uint32_t h, uint32_t latent_w,
                                uint32_t latent_h, float *out)
{
    if (!canvas_mask || !out || !latent_w || !latent_h ||
        w != latent_w * 8u || h != latent_h * 8u) return 0;
    for (uint32_t ly = 0; ly < latent_h; ly++) {
        for (uint32_t lx = 0; lx < latent_w; lx++) {
            uint64_t sum = 0;
            for (uint32_t dy = 0; dy < 8u; dy++) {
                const uint8_t *row = canvas_mask +
                    (size_t)(ly * 8u + dy) * w + (size_t)lx * 8u;
                for (uint32_t dx = 0; dx < 8u; dx++) sum += row[dx];
            }
            double painted = (double)sum / (64.0 * 255.0);
            if (painted < 0.0) painted = 0.0;
            if (painted > 1.0) painted = 1.0;
            out[(size_t)ly * latent_w + lx] = (float)(1.0 - painted);
        }
    }
    return 1;
}

/* Fix for the 1024x1024 reference-encode OOM (gap analysis P1): the Qwen-Image
 * VAE encoder allocates four 768-channel F32 planes at the INPUT resolution,
 * so a 1024x1024 reference needs ~13 GiB and dies at "encode stages". The real
 * engine has no tiled encode yet, so decouple reference-encode resolution from
 * the output canvas: cover-fit the reference down to at most `cap` pixels on
 * its longest side (rounded to the 16-pixel VAE grid), encode there, then
 * bilinearly upsample the 64-channel latent back to the output grid. When the
 * reference is already <= cap this is a byte-identical passthrough to the
 * original qzen_qwen21_vae_encode(), so every existing edit / outpaint path
 * keeps its exact behaviour below the threshold.
 *
 * `rgb_canvas` / `cw` / `ch` are the already cover-fitted planar RGB8 image at
 * the OUTPUT canvas. `out_latent` is [64][latent_h][latent_w]. Returns 1 on
 * success. Callers own all buffers. */
static int encode_reference_capped(qzen_qwen21_vae *vae,
                                   const uint8_t *rgb_canvas, uint32_t cw, uint32_t ch,
                                   uint32_t cap, int latent_w, int latent_h,
                                   float *out_latent, char *error, size_t error_cap)
{
    if (!vae || !rgb_canvas || !out_latent || !cw || !ch || !cap ||
        latent_w <= 0 || latent_h <= 0) {
        qzi_set_error(error, error_cap, "capped encode: invalid arguments");
        return 0;
    }
    cap = cap < 16u ? 16u : cap;
    /* Largest canvas dimension that fits `cap`, rounded DOWN to a multiple of
     * 16 (the VAE encode grid). The encoder also needs >= 16 per side. */
    uint32_t max_side = cw > ch ? cw : ch;
    uint32_t ew = cw, eh = ch;
    if (max_side > cap) {
        double scale = (double)cap / (double)max_side;
        ew = (uint32_t)((double)cw * scale);
        eh = (uint32_t)((double)ch * scale);
        ew = ew < 16u ? 16u : (ew / 16u) * 16u;
        eh = eh < 16u ? 16u : (eh / 16u) * 16u;
    }
    if (ew == cw && eh == ch) {
        return qzen_qwen21_vae_encode(vae, rgb_canvas, (int)ch, (int)cw,
                                      out_latent, error, error_cap);
    }

    const size_t enc_pixels = (size_t)ew * eh;
    const int enc_lw = (int)(ew / 16u), enc_lh = (int)(eh / 16u);
    const size_t enc_plane = (size_t)enc_lw * enc_lh;
    uint8_t *small = (uint8_t *)malloc(3u * enc_pixels);
    float *small_latent = (float *)malloc((size_t)QZEN_QWEN21_VAE_CHANNELS *
                                          enc_plane * sizeof(float));
    int ok = 0;
    if (!small || !small_latent) {
        qzi_set_error(error, error_cap,
                      "capped encode: out of memory for the downscaled reference");
        goto done;
    }
    if (!resample_planar_cover(rgb_canvas, cw, ch, ew, eh, 3u, small)) {
        qzi_set_error(error, error_cap, "capped encode: cannot downscale the reference");
        goto done;
    }
    {
        char enc_err[QZEN_ERR_CAP];
        enc_err[0] = '\0';
        if (!qzen_qwen21_vae_encode(vae, small, (int)eh, (int)ew,
                                    small_latent, enc_err, sizeof(enc_err))) {
            qzi_set_error_fmt(error, error_cap, "reference VAE encode: %s", enc_err);
            goto done;
        }
    }
    /* Bilinear upsample each of the 64 channel planes from the reduced grid
     * to the output latent grid. */
    for (int c = 0; c < QZEN_QWEN21_VAE_CHANNELS; c++) {
        const float *src = small_latent + (size_t)c * enc_plane;
        float *dst = out_latent + (size_t)c * (size_t)latent_w * latent_h;
        for (int y = 0; y < latent_h; y++) {
            double sy = enc_lh > 1 ? (double)y * (enc_lh - 1) / (latent_h - 1) : 0.0;
            int y0 = (int)sy;
            int y1 = y0 + 1 < enc_lh ? y0 + 1 : y0;
            double fy = sy - y0;
            for (int x = 0; x < latent_w; x++) {
                double sx = enc_lw > 1 ? (double)x * (enc_lw - 1) / (latent_w - 1) : 0.0;
                int x0 = (int)sx;
                int x1 = x0 + 1 < enc_lw ? x0 + 1 : x0;
                double fx = sx - x0;
                double v = src[(size_t)y0 * enc_lw + x0] * (1 - fx) * (1 - fy) +
                           src[(size_t)y0 * enc_lw + x1] * fx * (1 - fy) +
                           src[(size_t)y1 * enc_lw + x0] * (1 - fx) * fy +
                           src[(size_t)y1 * enc_lw + x1] * fx * fy;
                dst[(size_t)y * latent_w + x] = (float)v;
            }
        }
    }
    ok = 1;
done:
    free(small);
    free(small_latent);
    return ok;
}

/* Wan2GP's 4-slot DiT expansion requires one VAE latent cell for every four
 * Qwen3-VL merged image pads. Both towers therefore have to consume the SAME
 * reference canvas. Preserve each reference image's own aspect ratio (rather
 * than center-cropping a portrait face into a landscape box), scale its area
 * by (weight / 100)^2 relative to the target canvas, clamp to `cap`, and round
 * to even latent cells (>= 2) so 32-pixel alignment and 2x2 visual merge are
 * exact. */
static void identity_reference_grid_for(const qzi_qwen21_identity_ref_request *identity,
                                        uint32_t src_w, uint32_t src_h,
                                        int latent_w, int latent_h, uint32_t cap,
                                        int *out_w, int *out_h)
{
    const float weight = identity && identity->identity_ref_weight > 0.0f
                       ? identity->identity_ref_weight : QZI_IDENTITY_REF_DEFAULT_WEIGHT;
    const double ratio = (double)weight / 100.0;
    const double target_area = (double)latent_w * (double)latent_h * ratio * ratio;
    const double aspect = (src_w > 0 && src_h > 0)
                        ? (double)src_w / (double)src_h
                        : (double)latent_w / (double)latent_h;
    int lw = (int)(sqrt(target_area * aspect) + 0.5);
    int lh = (int)(sqrt(target_area / aspect) + 0.5);
    if (lw < 2) lw = 2;
    if (lh < 2) lh = 2;
    if (lw & 1) lw++;
    if (lh & 1) lh++;
    int cap_latent = (int)(cap / 16u);
    if (cap_latent > 0 && (cap_latent & 1)) cap_latent--;
    if (cap_latent >= 2) {
        int max_side = lw > lh ? lw : lh;
        if (max_side > cap_latent) {
            double down = (double)cap_latent / (double)max_side;
            lw = (int)((double)lw * down);
            lh = (int)((double)lh * down);
            lw &= ~1;
            lh &= ~1;
            if (lw < 2) lw = 2;
            if (lh < 2) lh = 2;
        }
    }
    *out_w = lw;
    *out_h = lh;
}

/* Even latent grid <= cap for a single canvas (edit / outpaint vision + VAE ref). */
static void edit_reference_grid(int latent_w, int latent_h, uint32_t cap,
                                int *out_w, int *out_h)
{
    int lw = latent_w, lh = latent_h;
    int cap_latent = (int)(cap / 16u);
    if (cap_latent > 0 && (cap_latent & 1)) cap_latent--;
    if (cap_latent >= 2) {
        int max_side = lw > lh ? lw : lh;
        if (max_side > cap_latent) {
            double down = (double)cap_latent / (double)max_side;
            lw = (int)((double)lw * down);
            lh = (int)((double)lh * down);
        }
    }
    lw &= ~1;
    lh &= ~1;
    if (lw < 2) lw = 2;
    if (lh < 2) lh = 2;
    *out_w = lw;
    *out_h = lh;
}

/* WanGP restore_outpainting_source(): smoothstep-blend the original unmasked
 * interior pixels back into the outpainted canvas so the source stays crisp
 * while edges transition seamlessly. */
static void restore_outpainting_source(uint8_t *rgb_planar, uint8_t *alpha,
                                       const uint8_t *source_planar,
                                       const uint8_t *edit_mask,
                                       uint32_t canvas_w, uint32_t canvas_h,
                                       uint32_t margin_left, uint32_t margin_top,
                                       uint32_t inner_w, uint32_t inner_h)
{
    const int has_top = margin_top > 0u;
    const int has_bottom = margin_top + inner_h < canvas_h;
    const int has_left = margin_left > 0u;
    const int has_right = margin_left + inner_w < canvas_w;
    uint32_t upper = 0u, lower = 0u, leading = 0u, trailing = 0u;
    {
        uint32_t count = (uint32_t)(has_top + has_bottom);
        if (count > 0u && inner_h > 32u) {
            uint32_t desired = (inner_h / 4u / 32u) * 32u;
            if (desired < 128u) desired = 128u;
            if (desired > 256u) desired = 256u;
            uint32_t avail = ((inner_h - 32u) / count / 32u) * 32u;
            uint32_t band = desired < avail ? desired : avail;
            if (has_top) upper = band;
            if (has_bottom) lower = band;
        }
    }
    {
        uint32_t count = (uint32_t)(has_left + has_right);
        if (count > 0u && inner_w > 32u) {
            uint32_t desired = (inner_w / 4u / 32u) * 32u;
            if (desired < 128u) desired = 128u;
            if (desired > 256u) desired = 256u;
            uint32_t avail = ((inner_w - 32u) / count / 32u) * 32u;
            uint32_t band = desired < avail ? desired : avail;
            if (has_left) leading = band;
            if (has_right) trailing = band;
        }
    }
    float *vert = (float *)malloc(inner_h * sizeof(float));
    float *horiz = (float *)malloc(inner_w * sizeof(float));
    if (!vert || !horiz) { free(vert); free(horiz); return; }
    for (uint32_t y = 0; y < inner_h; y++) {
        float w = 1.0f;
        if (upper > 1u && y < upper) {
            float t = (float)y / (float)(upper - 1u);
            w *= t * t * (3.0f - 2.0f * t);
        }
        if (lower > 1u && y >= inner_h - lower) {
            float t = (float)(inner_h - 1u - y) / (float)(lower - 1u);
            w *= t * t * (3.0f - 2.0f * t);
        }
        vert[y] = w;
    }
    for (uint32_t x = 0; x < inner_w; x++) {
        float w = 1.0f;
        if (leading > 1u && x < leading) {
            float t = (float)x / (float)(leading - 1u);
            w *= t * t * (3.0f - 2.0f * t);
        }
        if (trailing > 1u && x >= inner_w - trailing) {
            float t = (float)(inner_w - 1u - x) / (float)(trailing - 1u);
            w *= t * t * (3.0f - 2.0f * t);
        }
        horiz[x] = w;
    }
    const size_t plane = (size_t)canvas_w * canvas_h;
    for (uint32_t y = 0; y < inner_h; y++) {
        const size_t row = (size_t)(margin_top + y) * canvas_w + margin_left;
        for (uint32_t x = 0; x < inner_w; x++) {
            float w = vert[y] * horiz[x];
            if (edit_mask) w *= 1.0f - (float)edit_mask[row + x] / 255.0f;
            if (w <= 0.0f) continue;
            const size_t p = row + x;
            if (w >= 1.0f) {
                for (uint32_t c = 0; c < 3u; c++)
                    rgb_planar[c * plane + p] = source_planar[c * plane + p];
                if (alpha) alpha[p] = 255u;
            } else {
                for (uint32_t c = 0; c < 3u; c++) {
                    float orig = (float)source_planar[c * plane + p];
                    float gen = (float)rgb_planar[c * plane + p];
                    float mix = orig * w + gen * (1.0f - w);
                    rgb_planar[c * plane + p] =
                        (uint8_t)(mix < 0.0f ? 0.0f : mix > 255.0f ? 255.0f : mix + 0.5f);
                }
                if (alpha) {
                    float mix_a = 255.0f * w + (float)alpha[p] * (1.0f - w);
                    alpha[p] = (uint8_t)(mix_a < 0.0f ? 0.0f : mix_a > 255.0f ? 255.0f : mix_a + 0.5f);
                }
            }
        }
    }
    free(vert);
    free(horiz);
}

/* Planar RGB8 [3][H][W] + alpha plane [H][W] -> interleaved RGBA8. */
static void pack_planar_rgba8(const uint8_t *planar, const uint8_t *alpha,
                              uint32_t width, uint32_t height, uint8_t *packed)
{
    const size_t pixels = (size_t)width * height;
    for (size_t i = 0; i < pixels; i++) {
        packed[i * 4 + 0] = planar[i];
        packed[i * 4 + 1] = planar[pixels + i];
        packed[i * 4 + 2] = planar[2 * pixels + i];
        packed[i * 4 + 3] = alpha[i];
    }
}

/* Planar F32 [-1,1] [3][H][W] -> interleaved RGB8, matching
 * qzen_png_write_pixels_f32's clamp/round exactly. */
static void pack_pixels_f32(const float *pixels, uint32_t width,
                            uint32_t height, uint8_t *rgb)
{
    size_t plane = (size_t)width * height;
    const size_t offset[3] = {0, plane, 2 * plane};
    for (uint32_t y = 0; y < height; y++) {
        for (uint32_t x = 0; x < width; x++) {
            uint8_t *out = rgb + ((size_t)y * width + x) * 3;
            for (uint32_t c = 0; c < 3; c++) {
                float value = pixels[offset[c] + (size_t)y * width + x];
                value = value * 0.5f + 0.5f;
                if (value < 0.0f) value = 0.0f;
                if (value > 1.0f) value = 1.0f;
                out[c] = (uint8_t)(value * 255.0f + 0.5f);
            }
        }
    }
}

static qzi_status emit_png_ex(const uint8_t *pixels, uint32_t width,
                              uint32_t height, uint32_t channels,
                              qzi_image *out, char *error, size_t error_cap)
{
    size_t size = 0;
    uint8_t *png = channels == 4u
        ? qzi_png_encode_rgba8(pixels, width, height, &size, error, error_cap)
        : qzi_png_encode_rgb8(pixels, width, height, &size, error, error_cap);
    if (!png) return QZI_ERR_ENGINE;
    out->data = png;
    out->size = size;
    out->width = width;
    out->height = height;
    out->token = (uint64_t)(uintptr_t)png;
    return QZI_OK;
}

static qzi_status emit_png(const uint8_t *rgb, uint32_t width, uint32_t height,
                           qzi_image *out, char *error, size_t error_cap)
{
    return emit_png_ex(rgb, width, height, 3u, out, error, error_cap);
}

/* --------------------------------------------------------------- progress */

typedef struct progress_bridge {
    const qzi_callbacks *callbacks;
    double start;
    int cancelled;
} progress_bridge;

static void bridge_emit(progress_bridge *bridge, const char *phase,
                        int32_t completed, int32_t total)
{
    qzi_emit_progress(bridge->callbacks, phase, completed, total, bridge->start);
    if (qzi_cancelled(bridge->callbacks)) bridge->cancelled = 1;
}

static void qwen21_progress(const char *phase, int completed, int total,
                            void *opaque)
{
    progress_bridge *bridge = (progress_bridge *)opaque;
    if (!bridge) return;
    bridge_emit(bridge, phase, (int32_t)completed, (int32_t)total);
}

static int qwen21_should_cancel(void *opaque)
{
    progress_bridge *bridge = (progress_bridge *)opaque;
    if (!bridge) return 0;
    if (!bridge->cancelled && qzi_cancelled(bridge->callbacks))
        bridge->cancelled = 1;
    return bridge->cancelled;
}

static int zimage_progress_ex(uint32_t step, uint32_t steps, void *opaque)
{
    progress_bridge *bridge = (progress_bridge *)opaque;
    if (!bridge) return 0;
    bridge_emit(bridge, "dit", (int32_t)step, (int32_t)steps);
    return bridge->cancelled;
}

/* ------------------------------------------------------- model residency */

static void release_zimage(qzen_state *s)
{
    /* The Union 2.1 control blocks hold GPU tensors that belong to the DiT
     * pipeline's GPU context (uploaded by qzen_zpipe_control_prepare). They
     * must be released while that context is still alive: freeing the
     * pipeline first leaves the control tensors pointing at a destroyed
     * qzen_gpu, and freeing them afterwards dereferences freed memory. */
    if (s->z_control) {
        qzen_zimage_control_free(s->z_control);
        s->z_control = NULL;
    }
    s->z_control_pipe = NULL;
    if (s->zpipe) {
        if (s->z_text_resident) qzen_zpipe_release_text(s->zpipe);
        qzen_zpipe_free(s->zpipe);
        s->zpipe = NULL;
    }
    s->z_text_resident = 0;
    s->z_pack = 0;
    s->z_pack_id[0] = '\0';
    s->z_lora_resident[0] = '\0';
    s->z_lora_scale_resident = 0.0f;
    if (s->z_vae_model) {
        qzen_zvae_free(s->z_vae_model);
        s->z_vae_model = NULL;
        s->z_vae_loaded[0] = '\0';
    }
}

static void release_qwen21(qzen_state *s)
{
    if (s->vision) { qzen_qwen21_vision_close(s->vision); s->vision = NULL; }
    if (s->text) { qzen_qwen21_text_close(s->text); s->text = NULL; }
    if (s->tokenizer) { qzen_tokenizer_free(s->tokenizer); s->tokenizer = NULL; }
    if (s->dit) { qzen_qwen21_close(s->dit); s->dit = NULL; }
    if (s->vae) { qzen_qwen21_vae_close(s->vae); s->vae = NULL; }
    free(s->uncond);
    s->uncond = NULL;
    s->uncond_tokens = 0;
    s->tier_resident = -1;
    s->lora_resident[0] = '\0';
    s->lora_scale_resident = 0.0f;
}

static qzi_status resolve_qwen21_pack(qzen_state *s, char *error, size_t cap)
{
    if (s->q_paths_resolved) return QZI_OK;
    if (!*s->qwen21_dir) {
        qzi_set_error(error, cap,
            "qwen21_dir is not configured (see QwenZImage.config.json)");
        return QZI_ERR_NOT_CONFIGURED;
    }
    char dit_dir[QZEN_PATH_CAP], vae_dir[QZEN_PATH_CAP], text_dir[QZEN_PATH_CAP];
    if (!component_dir(s->qwen21_dir, "dit", dit_dir, sizeof(dit_dir)) ||
        !component_dir(s->qwen21_dir, "vae", vae_dir, sizeof(vae_dir)) ||
        !component_dir(s->qwen21_dir, "text_encoder", text_dir,
                       sizeof(text_dir))) {
        qzi_set_error(error, cap, "the qwen21 pack path is too long");
        return QZI_ERR_ENGINE;
    }
    static const char *const turbo_names[] = {
        "qwen_image_21_turbo_7B_int8_convrot.safetensors",
        "dit_turbo.safetensors", "turbo.safetensors",
        "dit_turbo_int8.safetensors"};
    static const char *const base_names[] = {
        "qwen_image_21_7B_int8_convrot.safetensors", "dit_base.safetensors",
        "base.safetensors", "dit_base_int8.safetensors"};
    static const char *const vae_names[] = {"qwen_image_21_vae.safetensors",
                                            "vae.safetensors"};
    static const char *const text_names[] = {
        "Qwen3-VL-8B-Instruct_int8_convrot.safetensors",
        "text_encoder.safetensors", "text_encoder_int8.safetensors"};
    static const char *const tokenizer_names[] = {"tokenizer.json",
                                                  "tokenizer_legacy.json"};

    first_file(dit_dir, turbo_names, 4, s->q_turbo, sizeof(s->q_turbo));
    first_file(dit_dir, base_names, 4, s->q_base, sizeof(s->q_base));
    if (!*s->q_turbo && !*s->q_base) {
        qzi_set_error_fmt(error, cap,
            "qwen21 pack has no DiT checkpoint in %s", dit_dir);
        return QZI_ERR_NOT_CONFIGURED;
    }
    if (!first_file(vae_dir, vae_names, 2, s->q_vae, sizeof(s->q_vae))) {
        qzi_set_error_fmt(error, cap, "qwen21 pack is missing %s/%s",
                          vae_dir, vae_names[0]);
        return QZI_ERR_NOT_CONFIGURED;
    }
    if (!first_file(text_dir, text_names, 3, s->q_text, sizeof(s->q_text))) {
        qzi_set_error_fmt(error, cap, "qwen21 pack is missing %s/%s",
                          text_dir, text_names[0]);
        return QZI_ERR_NOT_CONFIGURED;
    }
    if (!first_file(text_dir, tokenizer_names, 2, s->q_tokenizer,
                    sizeof(s->q_tokenizer))) {
        qzi_set_error_fmt(error, cap, "qwen21 pack is missing %s/%s",
                          text_dir, tokenizer_names[0]);
        return QZI_ERR_NOT_CONFIGURED;
    }
    s->q_paths_resolved = 1;
    return QZI_OK;
}

/* The ABI already guarantees `lora` is a bare file name. Keep the check here
 * too: the backend is the last line of defence before joining a user-supplied
 * name onto a directory. Mirrors qzi.c's no_path_separators() exactly. */
static int adapter_name_is_bare(const char *name)
{
    const unsigned char *p;
    if (!name || !*name) return 0;
    if (strlen(name) > QZI_LORA_NAME_MAX) return 0;
    if (strchr(name, '/') || strchr(name, '\\') || strchr(name, ':')) return 0;
    if (strstr(name, "..")) return 0;
    for (p = (const unsigned char *)name; *p; p++)
        if (*p < 0x20u || *p == 0x7fu) return 0;
    return 1;
}

/* Drops every trace of a resident DiT. `qzen_qwen21_apply_lora()` merges
 * adapters into the INT8 weights *in place*, so a failed merge can leave a
 * half-applied model behind. Keeping such a DiT would make the next request
 * (especially one with no LoRA) silently render with corrupted weights. */
static void forget_qwen21_dit(qzen_state *s)
{
    if (s->dit) { qzen_qwen21_close(s->dit); s->dit = NULL; }
    s->tier_resident = -1;
    s->lora_resident[0] = '\0';
    s->lora_scale_resident = 0.0f;
    /* Deliberately keep s->resident: the text tower / VAE may still be
     * resident, and qzen_generate_zimage() uses this flag to release them on
     * a model switch. s->dit == NULL is what forces the next reload. */
}

static qzi_status ensure_qwen21_dit(qzen_state *s, int turbo,
                                    const char *lora, float lora_scale,
                                    progress_bridge *bridge,
                                    char *error, size_t cap)
{
    const char *tier_path = turbo ? s->q_turbo : s->q_base;
    const char *wanted = lora && *lora ? lora : "";
    /* qzi_generate_qwen21() already normalises the 0 sentinel to 1.0, but
     * keep the backend correct on its own: 0 and 1.0 must not look like two
     * different adapters and trigger a multi-GB reload. */
    const float scale = lora_scale > 0.0f ? lora_scale : 1.0f;
    char lora_path[QZEN_PATH_CAP] = "";
    int resident, same_adapter, need_reload;

    if (!*tier_path) {
        qzi_set_error_fmt(error, cap,
            "the qwen21 pack has no %s checkpoint", turbo ? "turbo" : "base");
        return QZI_ERR_UNSUPPORTED;
    }

    /* Validate and resolve the adapter *before* loading multi-GB weights, so
     * a bad name or a missing directory fails immediately. */
    if (*wanted) {
        if (!adapter_name_is_bare(wanted)) {
            qzi_set_error_fmt(error, cap, "invalid adapter name \"%s\"",
                              wanted);
            return QZI_ERR_INVALID_ARGUMENT;
        }
        if (!*s->qwen21_lora_dir) {
            qzi_set_error(error, cap,
                "qwen21_lora_dir is not configured (see QwenZImage.config.json)");
            return QZI_ERR_NOT_CONFIGURED;
        }
        if (!join_path(lora_path, sizeof(lora_path), s->qwen21_lora_dir,
                       wanted)) {
            qzi_set_error(error, cap, "the LoRA path is too long");
            return QZI_ERR_ENGINE;
        }
    }

    resident = s->lora_resident[0] != '\0';
    same_adapter = (*wanted == '\0' && !resident) ||
                   (*wanted && resident &&
                    !strcmp(wanted, s->lora_resident) &&
                    scale == s->lora_scale_resident);
    need_reload = !s->dit || s->tier_resident != turbo ||
                  (resident && !same_adapter) ||
                  (!resident && *wanted);

    if (need_reload) {
        /* Clear the cache first: if qzen_qwen21_open() fails, no stale
         * "adapter is resident" state may survive. */
        forget_qwen21_dit(s);
        bridge_emit(bridge, "model load", 0, 1);
        char load_error[QZEN_ERR_CAP] = "";
        /* Low-VRAM block swapping: LOW/LOWEST keep only one DiT layer on the
         * GPU and stream the rest from the checkpoint, cutting the resident
         * DiT footprint from ~6.8 GiB to ~0.2 GiB. LoRA is mutually exclusive:
         * its delta is merged into the resident per-layer device tensors and a
         * per-step reload would discard it. HIGH/BALANCED stay fully resident
         * and keep the historical byte-for-byte behaviour. */
        int stream_blocks = (s->memory_profile == QZI_MEMORY_LOW ||
                             s->memory_profile == QZI_MEMORY_LOWEST) && !*wanted;
        s->dit = qzen_qwen21_open(tier_path, 0, stream_blocks, load_error,
                                  sizeof(load_error));
        if (!s->dit) {
            qzi_set_error_fmt(error, cap, "qwen21 DiT: %s", load_error);
            return QZI_ERR_ENGINE;
        }
        s->tier_resident = turbo;
        free(s->uncond);
        s->uncond = NULL;
        s->uncond_tokens = 0;
    }
    if (*wanted && (need_reload || !same_adapter)) {
        char load_error[QZEN_ERR_CAP] = "";
        if (!qzen_qwen21_apply_lora(s->dit, lora_path, scale,
                                    load_error, sizeof(load_error))) {
            forget_qwen21_dit(s);
            qzi_set_error_fmt(error, cap, "qwen21 LoRA: %s", load_error);
            return QZI_ERR_ENGINE;
        }
        snprintf(s->lora_resident, sizeof(s->lora_resident), "%s", wanted);
        s->lora_scale_resident = scale;
    }
    if (!s->vae) {
        char load_error[QZEN_ERR_CAP] = "";
        s->vae = qzen_qwen21_vae_open(s->q_vae, 0, load_error,
                                      sizeof(load_error));
        if (!s->vae) {
            qzi_set_error_fmt(error, cap, "qwen21 VAE: %s", load_error);
            return QZI_ERR_ENGINE;
        }
    }
    if (!s->tokenizer) {
        char load_error[QZEN_ERR_CAP] = "";
        s->tokenizer = qzen_tokenizer_load(s->q_tokenizer, load_error,
                                           sizeof(load_error));
        if (!s->tokenizer) {
            qzi_set_error_fmt(error, cap, "qwen21 tokenizer: %s", load_error);
            return QZI_ERR_ENGINE;
        }
    }
    s->resident = QZI_MODEL_QWEN21;
    return QZI_OK;
}

/* Resolve qwen21_control_dir: either the safetensors file itself or a
 * directory holding it (prefer the published file name, else the
 * lexicographically first *.safetensors). */
static int resolve_qwen21_control_path(const char *configured, char *out,
                                       size_t cap)
{
    if (!configured || !*configured) return 0;
    if (is_regular(configured)) {
        copy_path(out, cap, configured);
        return 1;
    }
    if (!is_directory(configured)) return 0;
    char candidate[QZEN_PATH_CAP];
    if (join_path(candidate, sizeof(candidate), configured,
                  "Qwen-Image-2.1-Fun-Controlnet-Union.safetensors") &&
        is_regular(candidate)) {
        copy_path(out, cap, candidate);
        return 1;
    }
    DIR *stream = opendir(configured);
    if (!stream) return 0;
    char best[256] = "";
    struct dirent *entry;
    while ((entry = readdir(stream)) != NULL) {
        const char *name = entry->d_name;
        size_t length = strlen(name);
        if (length <= 12 || strcmp(name + length - 12, ".safetensors") != 0)
            continue;
        if (!*best || strcmp(name, best) < 0)
            snprintf(best, sizeof(best), "%s", name);
    }
    closedir(stream);
    if (!*best) return 0;
    return join_path(out, cap, configured, best);
}

/* The Qwen-Image 2.1 Fun ControlNet-Union checkpoint is a separate ~7.0 GiB
 * BF16 safetensors file, uploaded lazily into the resident DiT's GPU context
 * on the first ControlNet request. A missing path is a configuration error
 * (not an engine failure) so callers get an actionable message. The control
 * tensors live and die with the DiT: forgetting the DiT drops them too. */
static qzi_status ensure_qwen21_control(qzen_state *s,
                                        progress_bridge *bridge,
                                        char *error, size_t error_cap)
{
    if (s->dit && qzen_qwen21_control_ready(s->dit)) return QZI_OK;
    if (!*s->qwen21_control_dir) {
        qzi_set_error(error, error_cap,
            "qwen21_control_dir is not configured: set it in "
            "QwenZImage.config.json (or QZI_QWEN21_CONTROL_DIR) to the "
            "Qwen-Image-2.1-Fun-Controlnet-Union.safetensors file");
        return QZI_ERR_NOT_CONFIGURED;
    }
    char path[QZEN_PATH_CAP] = "";
    if (!resolve_qwen21_control_path(s->qwen21_control_dir, path,
                                     sizeof(path)) ||
        !is_regular(path)) {
        qzi_set_error_fmt(error, error_cap,
            "qwen21 ControlNet weights not found under %s",
            s->qwen21_control_dir);
        return QZI_ERR_NOT_CONFIGURED;
    }
    bridge_emit(bridge, "model load", 0, 1);
    char local[QZEN_ERR_CAP] = "";
    if (!qzen_qwen21_control_attach(s->dit, path, local, sizeof(local))) {
        qzi_set_error_fmt(error, error_cap, "qwen21 ControlNet weights: %s",
                          local);
        return QZI_ERR_ENGINE;
    }
    return QZI_OK;
}

static int q21_post_drop_enabled(void)
{
    char v[16];
    if (qzi_getenv("QZEN_Q21_POST_DROP", v, sizeof(v)) == 1 &&
        (!strcmp(v, "0") || !strcmp(v, "false") || !strcmp(v, "no")))
        return 0;
    return 1;
}

static int encode_text(qzen_state *s, const char *prompt,
                       float **rows, int *count, char *error, size_t cap)
{
    uint32_t *ids = NULL;
    size_t tokens = 0, drop = 0;
    const int post_drop = q21_post_drop_enabled();
    int encoded_ok = post_drop
        ? qzen_qwen21_text_encode_full(s->tokenizer, prompt, &ids, &tokens,
                                       &drop, error, cap)
        : qzen_qwen21_text_encode(s->tokenizer, prompt, &ids, &tokens,
                                  error, cap);
    if (!encoded_ok) return 0;
    size_t kept = tokens - drop;
    if (!kept || kept > 4096) {
        qzen_tokenizer_ids_free(ids);
        qzi_set_error_fmt(error, cap,
            "the prompt tokenises to %zu rows; qwen21 accepts 1..4096", kept);
        return 0;
    }
    float *hidden = (float *)malloc(tokens * QZEN_QWEN21_TEXT_DIM *
                                    sizeof(float));
    if (!hidden) {
        qzen_tokenizer_ids_free(ids);
        qzi_set_error(error, cap, "out of memory for text rows");
        return 0;
    }
    if (!s->text) {
        s->text = qzen_qwen21_text_open(s->q_text, 0, error, cap);
        if (!s->text) {
            qzen_tokenizer_ids_free(ids);
            free(hidden);
            return 0;
        }
    }
    if (!qzen_qwen21_text_forward(s->text, ids, tokens, hidden, NULL,
                                  error, cap)) {
        qzen_tokenizer_ids_free(ids);
        free(hidden);
        return 0;
    }
    qzen_tokenizer_ids_free(ids);
    if (drop > 0) {
        memmove(hidden, hidden + drop * QZEN_QWEN21_TEXT_DIM,
                kept * QZEN_QWEN21_TEXT_DIM * sizeof(float));
    }
    *rows = hidden;
    *count = (int)kept;
    return 1;
}

static int encode_text_vision(qzen_state *s, const char *prompt,
                              const int *pad_counts, const int *grid_h,
                              const int *grid_w, int image_count,
                              const float *visual, int32_t **pad_pos_out,
                              int *pad_n_out, const float *const deep[3],
                              float **rows, int *count, char *error, size_t cap)
{
    if (!s->text) {
        s->text = qzen_qwen21_text_open(s->q_text, 0, error, cap);
        if (!s->text) return 0;
    }
    uint32_t *ids = NULL;
    int32_t *marks = NULL;
    size_t tokens = 0, drop = 0;
    const int post_drop = q21_post_drop_enabled();
    int encoded_ok = post_drop
        ? qzen_qwen21_text_encode_vision_full(s->tokenizer, prompt, pad_counts,
                                              image_count, &ids, &tokens,
                                              &marks, &drop, error, cap)
        : qzen_qwen21_text_encode_vision(s->tokenizer, prompt, pad_counts,
                                         image_count, &ids, &tokens, &marks,
                                         error, cap);
    if (!encoded_ok) return 0;
    size_t kept = tokens - drop;
    if (!kept || kept > 4096) {
        qzen_tokenizer_ids_free(ids); free(marks);
        qzi_set_error_fmt(error, cap,
            "the visual prompt tokenises to %zu rows; qwen21 accepts 1..4096",
            kept);
        return 0;
    }
    int pad_n = 0;
    for (int i = 0; i < image_count; i++) pad_n += pad_counts[i];
    float *hidden = (float *)malloc(tokens * QZEN_QWEN21_TEXT_DIM * sizeof(float));
    if (!hidden) {
        qzen_tokenizer_ids_free(ids); free(marks);
        qzi_set_error(error, cap, "out of memory for visual text rows");
        return 0;
    }
    int ok = qzen_qwen21_text_forward_vision_ex(s->text, ids, tokens, visual,
                                                marks, pad_n, deep,
                                                pad_counts, grid_h, grid_w,
                                                image_count, hidden, error, cap);
    qzen_tokenizer_ids_free(ids);
    if (!ok) { free(marks); free(hidden); return 0; }
    if (drop > 0) {
        memmove(hidden, hidden + drop * QZEN_QWEN21_TEXT_DIM,
                kept * QZEN_QWEN21_TEXT_DIM * sizeof(float));
        for (int i = 0; i < pad_n; i++) marks[i] -= (int32_t)drop;
    }
    *rows = hidden;
    *count = (int)kept;
    if (pad_pos_out) *pad_pos_out = marks;
    else free(marks);
    if (pad_n_out) *pad_n_out = pad_n;
    return 1;
}

/* ------------------------------------------------- zimage pack resolution */

static qzi_status resolve_zimage_pack(qzen_state *s, const char *checkpoint,
                                      char *error, size_t cap)
{
    if (!*s->zimage_dir && (!*s->zimage_dit_dir || !*s->zimage_vae_dir ||
                            !*s->zimage_text_dir)) {
        qzi_set_error(error, cap,
            "zimage_dir is not configured (see QwenZImage.config.json)");
        return QZI_ERR_NOT_CONFIGURED;
    }
    /* Per-component overrides let each of DiT / VAE / text come from its own
     * file or directory (bf16 / FP8 / GGUF / nunchaku variants). An empty
     * override keeps the historical <zimage_dir>/<component> derivation, so a
     * single-pack setup is unchanged. A missing component still falls back to
     * the pack so a partial override (e.g. only the VAE) keeps working. */
#define RESOLVE_COMPONENT(override, pack, name, dest)                          \
    do {                                                                       \
        if (*(override)) {                                                     \
            if (strlen(override) >= sizeof(dest)) {                            \
                qzi_set_error(error, cap, "the zimage component path is too long"); \
                return QZI_ERR_ENGINE;                                         \
            }                                                                  \
            copy_path((dest), sizeof((dest)), (override));                     \
        } else if (*(pack) && !component_dir((pack), (name), (dest),           \
                                             sizeof((dest)))) {                \
            qzi_set_error(error, cap, "the zimage pack path is too long");      \
            return QZI_ERR_ENGINE;                                             \
        }                                                                      \
    } while (0)
    RESOLVE_COMPONENT(s->zimage_dit_dir, s->zimage_dir, "dit", s->z_dit);
    RESOLVE_COMPONENT(s->zimage_vae_dir, s->zimage_dir, "vae", s->z_vae);
    RESOLVE_COMPONENT(s->zimage_text_dir, s->zimage_dir, "text_encoder",
                      s->z_text);
#undef RESOLVE_COMPONENT

    char tokenizer_path[QZEN_PATH_CAP];
    if (*s->zimage_tokenizer_path) {
        if (strlen(s->zimage_tokenizer_path) >= sizeof(tokenizer_path)) {
            qzi_set_error(error, cap, "the zimage tokenizer path is too long");
            return QZI_ERR_ENGINE;
        }
        copy_path(tokenizer_path, sizeof(tokenizer_path),
                  s->zimage_tokenizer_path);
    } else if (!join_path(tokenizer_path, sizeof(tokenizer_path), s->z_text,
                          "tokenizer.json")) {
        qzi_set_error(error, cap, "the zimage tokenizer path is too long");
        return QZI_ERR_ENGINE;
    }
    /* A GGUF/FP8 text component may be a single file with no sidecar tokenizer
     * in its own directory: in that case fall back to the pack's tokenizer. */
    if (!is_regular(tokenizer_path)) {
        char fallback[QZEN_PATH_CAP];
        if (*s->zimage_dir &&
            join_path(fallback, sizeof(fallback), s->zimage_dir,
                      "tokenizer.json") &&
            is_regular(fallback)) {
            copy_path(tokenizer_path, sizeof(tokenizer_path), fallback);
        } else if (*s->zimage_text_dir &&
                   strstr(s->zimage_text_dir, "tokenizer.json") &&
                   is_regular(s->zimage_text_dir)) {
            copy_path(tokenizer_path, sizeof(tokenizer_path),
                      s->zimage_text_dir);
        } else {
            qzi_set_error_fmt(error, cap,
                              "zimage pack is missing tokenizer.json (looked in %s)",
                              tokenizer_path);
            return QZI_ERR_NOT_CONFIGURED;
        }
    }
    /* Store the resolved tokenizer path for the pipeline, which currently
     * derives it from z_text. Reuse a new state field to carry the override. */
    copy_path(s->z_tokenizer_path, sizeof(s->z_tokenizer_path), tokenizer_path);

    int bf16 = !checkpoint || !*checkpoint || !strcmp(checkpoint, "bf16");
    s->z_pack_file[0] = '\0';
    snprintf(s->z_pack_id, sizeof(s->z_pack_id), "%s",
             bf16 ? "bf16" : "nunchaku");

    if (bf16) return QZI_OK;

    if (!*s->zimage_nunchaku_dir) {
        qzi_set_error(error, cap, "zimage_nunchaku_dir is not configured "
                                  "(see QwenZImage.config.json)");
        return QZI_ERR_UNSUPPORTED;
    }

    /* Enumerate svdq-*.safetensors under zimage_nunchaku_dir. qzi.c rejects
     * every checkpoint containing "fp4" (int4 packs only), so this resolver
     * handles just "nunchaku" (first int4 pack) and "nunchaku-r<rank>";
     * a single .safetensors path is also accepted. */
    char found[QZEN_PATH_CAP] = "";
    char best_name[256] = "";
    char rank[32] = "";
    if (strncmp(checkpoint, "nunchaku-r", 10) == 0) {
        snprintf(rank, sizeof(rank), "%s", checkpoint + 10);
    }
    char pattern[64];
    if (*rank)
        snprintf(pattern, sizeof(pattern), "_r%s-", rank);
    else
        snprintf(pattern, sizeof(pattern), "%s", "svdq-int4");

    if (is_regular(s->zimage_nunchaku_dir) &&
        strstr(s->zimage_nunchaku_dir, ".safetensors")) {
        snprintf(found, sizeof(found), "%s", s->zimage_nunchaku_dir);
    } else if (is_directory(s->zimage_nunchaku_dir)) {
        DIR *stream = opendir(s->zimage_nunchaku_dir);
        if (!stream) {
            qzi_set_error_fmt(error, cap, "cannot list %s",
                              s->zimage_nunchaku_dir);
            return QZI_ERR_ENGINE;
        }
        struct dirent *entry;
        while ((entry = readdir(stream)) != NULL) {
            const char *name = entry->d_name;
            size_t length = strlen(name);
            if (strncmp(name, "svdq-", 5) != 0) continue;
            if (length < 14 || strcmp(name + length - 12, ".safetensors") != 0)
                continue;
            if (*rank && !strstr(name, pattern)) continue;
            if (!*rank && strncmp(name, "svdq-int4", 9) != 0) continue;
            /* Deterministic choice: lexicographically first matching pack. */
            if (!*best_name || strcmp(name, best_name) < 0)
                snprintf(best_name, sizeof(best_name), "%s", name);
        }
        closedir(stream);
        if (*best_name)
            snprintf(found, sizeof(found), "%s/%s",
                     s->zimage_nunchaku_dir, best_name);
    }
    if (!*found) {
        qzi_set_error_fmt(error, cap,
            "checkpoint \"%s\" is not available under %s",
            checkpoint, s->zimage_nunchaku_dir);
        return QZI_ERR_UNSUPPORTED;
    }
    copy_path(s->z_pack_file, sizeof(s->z_pack_file), found);
    snprintf(s->z_pack_id, sizeof(s->z_pack_id), "%s", checkpoint);
    return QZI_OK;
}

/* ------------------------------------------------------------ vtable: init */

static qzi_status qzen_init(void **out_context,
                            const qzi_engine_config *config,
                            char *error, size_t error_cap)
{
    if (!out_context || !config) return QZI_ERR_INVALID_ARGUMENT;
    *out_context = NULL;

    qzen_config file;
    char config_error[QZEN_ERR_CAP] = "";
    int rc = qzen_config_load(NULL, &file, config_error, sizeof(config_error));
    if (rc < 0) {
        qzi_set_error_fmt(error, error_cap, "config: %s", config_error);
        return QZI_ERR_NOT_CONFIGURED;
    }
    /* Environment overrides have the same precedence as on the managed side,
     * and are the only channel for qwen21_lora_dir / zimage_nunchaku_dir set
     * in code (the C ABI has no fields for them). */
    if (qzen_config_apply_environment(&file, config_error,
                                      sizeof(config_error)) < 0) {
        qzi_set_error_fmt(error, error_cap, "config: %s", config_error);
        return QZI_ERR_NOT_CONFIGURED;
    }

    qzen_state *s = (qzen_state *)calloc(1, sizeof(*s));
    if (!s) {
        qzi_set_error(error, error_cap, "out of memory creating backend state");
        return QZI_ERR_OUT_OF_MEMORY;
    }
    const char *qwen = config->qwen21_dir && *config->qwen21_dir
                           ? config->qwen21_dir
                           : qzen_config_field(&file, "qwen21_dir");
    const char *zimg = config->zimage_dir && *config->zimage_dir
                           ? config->zimage_dir
                           : qzen_config_field(&file, "zimage_dir");
    const char *cache = config->cache_dir && *config->cache_dir
                            ? config->cache_dir
                            : qzen_config_field(&file, "text_cache_dir");
    copy_path(s->qwen21_dir, sizeof(s->qwen21_dir), qwen);
    copy_path(s->zimage_dir, sizeof(s->zimage_dir), zimg);
    copy_path(s->text_cache_dir, sizeof(s->text_cache_dir), cache);
    copy_path(s->qwen21_lora_dir, sizeof(s->qwen21_lora_dir),
              qzen_config_field(&file, "qwen21_lora_dir"));
    /* The C ABI v1 has no Qwen21 ControlNet path field either: it arrives
     * through the config file or QZI_QWEN21_CONTROL_DIR. */
    copy_path(s->qwen21_control_dir, sizeof(s->qwen21_control_dir),
              qzen_config_field(&file, "qwen21_control_dir"));
    copy_path(s->zimage_nunchaku_dir, sizeof(s->zimage_nunchaku_dir),
              qzen_config_field(&file, "zimage_nunchaku_dir"));
    copy_path(s->zimage_dit_dir, sizeof(s->zimage_dit_dir),
              qzen_config_field(&file, "zimage_dit_dir"));
    copy_path(s->zimage_vae_dir, sizeof(s->zimage_vae_dir),
              qzen_config_field(&file, "zimage_vae_dir"));
    copy_path(s->zimage_text_dir, sizeof(s->zimage_text_dir),
              qzen_config_field(&file, "zimage_text_dir"));
    copy_path(s->zimage_tokenizer_path, sizeof(s->zimage_tokenizer_path),
              qzen_config_field(&file, "zimage_tokenizer_path"));
    /* The C ABI v1 has no ControlNet path field: it arrives through the
     * config file or QZI_ZIMAGE_CONTROL_DIR, both of which the managed side
     * publishes in a create-scoped environment block. */
    copy_path(s->zimage_control_dir, sizeof(s->zimage_control_dir),
              qzen_config_field(&file, "zimage_control_dir"));
    copy_path(s->zimage_lora_dir, sizeof(s->zimage_lora_dir),
              qzen_config_field(&file, "zimage_lora_dir"));
    s->device_id = config->device_id;
    /* Default to the historical budget so existing behaviour is byte-identical
     * when QZI_MEMORY_PROFILE is unset: 24 GiB pool threshold, 768 encode cap,
     * no automatic VRAM query needed. */
    s->memory_profile = QZI_MEMORY_HIGH;
    s->pool_release_mib = 24576;
    s->reference_encode_cap = QZI_REFERENCE_ENCODE_DEFAULT_MAX_SIDE;
    s->tier_resident = -1;
    s->started = qzi_now_seconds();

    /* Respect an explicit device choice through the CUDA runtime's own
     * visibility variable, and enable the GPU kernels before any load. */
    if (s->device_id >= 0) {
        char device[32];
        snprintf(device, sizeof(device), "%d", s->device_id);
        if (!getenv("CUDA_VISIBLE_DEVICES")) enable_env("CUDA_VISIBLE_DEVICES",
                                                        device);
    }
    enable_gpu_switches();

    *out_context = s;
    return QZI_OK;
}

static void qzen_shutdown(void *context)
{
    qzen_state *s = (qzen_state *)context;
    if (!s) return;
    release_zimage(s);
    release_qwen21(s);
    free(s);
}

/* ---------------------------------------------------------- vtable: qwen21 */

/* Shared Qwen-Image 2.1 path. `edit` is NULL for plain text-to-image. With an
 * edit request the reference (and its optional mask) is centre-crop cover-fitted
 * to the output canvas, the reference is VAE-encoded into the normalised latent
 * that starts the sampler, and the mask is contracted onto the 1/16 latent grid
 * for WanGP's masked-denoising loop. One implementation keeps text encoding,
 * model residency, the sigma schedule, progress phases and PNG emission
 * identical between t2i and img2img. */
/* WanGP models/qwen21/pipeline.py: RED_OUTPAINTING_PROMPT, appended to the
 * user prompt whenever the Red Canvas border method is active. */
#define QZEN_RED_OUTPAINTING_PROMPT \
    "Remove the red paddings on the sides and show what's behind them."

/* Qwen-Image 2.1 Fun ControlNet-Union context width: 64 control latent
 * channels | 1 keep mask (1 = keep, 0 = regenerate) | 64 inpaint latent
 * channels, matching qwenimage21_control.yaml's control_in_dim. */
#define QZEN_QWEN21_CONTROL_DIM 129

/* WanGP model_modes -> LanPaint NSteps ({2:2, 3:5, 4:10, 5:15}). */
static int qzen_lanpaint_iterations(uint32_t model_mode)
{
    switch (model_mode) {
    case QZI_EDIT_MODE_LANPAINT_2:  return 2;
    case QZI_EDIT_MODE_LANPAINT_5:  return 5;
    case QZI_EDIT_MODE_LANPAINT_10: return 10;
    case QZI_EDIT_MODE_LANPAINT_15: return 15;
    default:                        return 0;
    }
}

static qzi_status qzen_generate_qwen21_impl(void *context,
                                            const qzi_qwen21_request *base,
                                            const qzi_qwen21_edit_request *edit,
                                            const qzi_qwen21_edit_ex_request *adv,
                                            const qzi_qwen21_identity_ref_request *identity,
                                            const qzi_qwen21_control_request *control,
                                            const qzi_callbacks *callbacks,
                                            qzi_image *out_image,
                                            char *error, size_t error_cap)
{
    qzen_state *s = (qzen_state *)context;
    progress_bridge bridge = {callbacks, qzi_now_seconds(), 0};
    char local[QZEN_ERR_CAP] = "";
    const qzi_qwen21_edit_request *edit_ref = adv ? &adv->base : edit;
    const qzi_qwen21_request *request = identity ? &identity->base
                                        : control ? &control->base
                                        : (edit_ref ? &edit_ref->base : base);
    const int turbo = !(request->tier && *request->tier &&
                        strcmp(request->tier, "base") == 0);
    /* qzi.c resolves the zero sentinels before calling a backend; repeat it
     * here so an integrator calling the vtable directly observes the same
     * effective values (and so does the reference backend). */
    const int steps = request->steps > 0 ? request->steps : (turbo ? 8 : 40);
    const float guidance = request->guidance > 0.0f
                               ? request->guidance : (turbo ? 1.0f : 4.0f);
    const int outpainting = adv && (adv->margin_top || adv->margin_bottom ||
                                    adv->margin_left || adv->margin_right);
    const int lanpaint_steps = adv ? qzen_lanpaint_iterations(adv->model_mode) : 0;
    /* WanGP forces denoising_strength = masking_strength = 1.0 for LanPaint. */
    const float strength = !edit_ref ? 1.0f
                         : lanpaint_steps ? 1.0f
                         : (edit_ref->strength > 0.0f ? edit_ref->strength : 0.75f);
    const float masking_strength = (!edit_ref || !edit_ref->mask) ? 0.0f
        : lanpaint_steps ? 1.0f
        : (edit_ref->masking_strength > 0.0f ? edit_ref->masking_strength : 1.0f);
    float *text = NULL, *negative = NULL;
    int text_tokens = 0, negative_tokens = 0, negative_owned = 0;
    float *latent = NULL, *init_latent = NULL;
    float *control_context = NULL, *control_latent = NULL, *inpaint_latent = NULL;
    float *mask_keep = NULL;
    uint8_t *rgb = NULL, *packed = NULL, *alpha = NULL;
    uint8_t *reference = NULL, *canvas_mask = NULL, *latent_mask = NULL;
    uint8_t *red_canvas = NULL;
    uint8_t *control_canvas = NULL, *inpaint_canvas = NULL, *control_mask_canvas = NULL;
    uint8_t *image_pad_mask = NULL;
    uint8_t *neg_image_pad_mask = NULL;
    int32_t *neg_visual_pad_pos = NULL;
    int neg_visual_pad_count = 0;
    float *identity_latents[QZI_MAX_IDENTITY_REFS] = {NULL};
    const float *identity_ptrs[QZI_MAX_IDENTITY_REFS] = {NULL};
    int identity_heights[QZI_MAX_IDENTITY_REFS] = {0};
    int identity_widths[QZI_MAX_IDENTITY_REFS] = {0};
    int visual_ref_count = 0;
    uint8_t *identity_canvas = NULL;
    uint8_t *visual_canvas = NULL;
    uint8_t *visual_slots[QZI_MAX_IDENTITY_REFS] = {NULL};
    const uint8_t *visual_rgb[QZI_MAX_IDENTITY_REFS] = {NULL};
    uint32_t visual_w[QZI_MAX_IDENTITY_REFS] = {0};
    uint32_t visual_h[QZI_MAX_IDENTITY_REFS] = {0};
    int visual_pad_counts[QZI_MAX_IDENTITY_REFS] = {0};
    int visual_grid_h[QZI_MAX_IDENTITY_REFS] = {0};
    int visual_grid_w[QZI_MAX_IDENTITY_REFS] = {0};
    float *visual_merged = NULL;
    float *visual_deep[3] = {NULL, NULL, NULL};
    int32_t *visual_pad_pos = NULL;
    int visual_pad_count = 0;
    int visual_pad_n = 0;
    const uint8_t *edit_ref_planar = NULL;
    const uint8_t *edit_mask_canvas = NULL;
    char *prompt_owned = NULL;
    qzi_status status = QZI_ERR_ENGINE;

    /* qzi.c validates on the way in, but the backend is also a public
     * native/native contract: never read caller-owned pixels before checking
     * the dimensions that describe them. */
    status = identity ? qzi_validate_qwen21_identity_ref(identity, error, error_cap)
            : control ? qzi_validate_qwen21_control(control, error, error_cap)
            : adv ? qzi_validate_qwen21_edit_ex(adv, error, error_cap)
            : edit_ref ? qzi_validate_qwen21_edit(edit_ref, error, error_cap)
                       : qzi_validate_qwen21(request, error, error_cap);
    if (status != QZI_OK) return status;

    status = resolve_qwen21_pack(s, error, error_cap);
    if (status != QZI_OK) return status;
    if (s->resident == QZI_MODEL_ZIMAGE) release_zimage(s);
    status = ensure_qwen21_dit(s, turbo, request->lora,
                               request->lora_scale, &bridge,
                               error, error_cap);
    if (status != QZI_OK) return status;
    /* The control blocks live in the DiT's device context, so the 7 GiB pack
     * is uploaded lazily right after the DiT is resident and before the text
     * tower starts. */
    if (control) {
        status = ensure_qwen21_control(s, &bridge, error, error_cap);
        if (status != QZI_OK) return status;
    }

    bridge_emit(&bridge, "text", 0, 1);
    /* WanGP: input_prompt.rstrip().rstrip(".") + ". " +
     * RED_OUTPAINTING_PROMPT, only when the instruction is not already there. */
    const char *prompt = request->prompt;
    if (outpainting && !strstr(prompt, QZEN_RED_OUTPAINTING_PROMPT)) {
        size_t length = strlen(prompt);
        while (length > 0 && (unsigned char)prompt[length - 1] <= ' ') length--;
        while (length > 0 && prompt[length - 1] == '.') length--;
        const char *suffix = ". " QZEN_RED_OUTPAINTING_PROMPT;
        const size_t suffix_len = strlen(suffix);
        prompt_owned = (char *)malloc(length + suffix_len + 1u);
        if (!prompt_owned) {
            qzi_set_error(error, error_cap,
                          "out of memory for the outpainting prompt");
            status = QZI_ERR_OUT_OF_MEMORY;
            goto done;
        }
        memcpy(prompt_owned, prompt, length);
        memcpy(prompt_owned + length, suffix, suffix_len + 1u);
        prompt = prompt_owned;
    }
    const uint32_t canvas_w = (uint32_t)request->width;
    const uint32_t canvas_h = (uint32_t)request->height;
    const int latent_w = request->width / 16;
    const int latent_h = request->height / 16;
    const size_t plane = (size_t)latent_h * latent_w;
    const size_t canvas_pixels = (size_t)canvas_w * canvas_h;

    /* Prepare edit / outpainting canvas BEFORE vision & text encoding so
     * Qwen-Image 2.1 sees <image1> through both the Qwen3-VL vision tower and
     * the DiT condition-latent stream (matching Wan2GP models/qwen21/pipeline.py). */
    if (edit_ref) {
        const uint32_t margin_left = outpainting ? adv->margin_left : 0u;
        const uint32_t margin_top = outpainting ? adv->margin_top : 0u;
        const uint32_t inner_w = outpainting
            ? canvas_w - adv->margin_left - adv->margin_right : canvas_w;
        const uint32_t inner_h = outpainting
            ? canvas_h - adv->margin_top - adv->margin_bottom : canvas_h;
        edit_ref_planar = edit_ref->reference_rgb;
        edit_mask_canvas = edit_ref->mask;
        const int needs_fit = outpainting ||
                              edit_ref->reference_width != canvas_w ||
                              edit_ref->reference_height != canvas_h;
        if (outpainting) {
            /* Red Canvas outpainting (Wan2GP): paste the source into the inner
             * rectangle surrounded by opaque red (FF0000). Interior edit mask
             * keeps only painted interior strokes (margins are 0, not 255). */
            red_canvas = (uint8_t *)malloc(canvas_pixels * 3u);
            if (!red_canvas) {
                qzi_set_error(error, error_cap,
                              "out of memory for the red outpainting canvas");
                status = QZI_ERR_OUT_OF_MEMORY;
                goto done;
            }
            memset(red_canvas, 0, canvas_pixels * 3u);
            memset(red_canvas, 255, canvas_pixels); /* planar R channel */
            if (!resample_planar_into(edit_ref->reference_rgb,
                                      edit_ref->reference_width,
                                      edit_ref->reference_height,
                                      red_canvas, canvas_w, canvas_h,
                                      margin_left, margin_top,
                                      inner_w, inner_h, 3u)) {
                qzi_set_error(error, error_cap,
                    "cannot cover-fit the reference into the outpainting source rectangle");
                status = QZI_ERR_ENGINE;
                goto done;
            }
            edit_ref_planar = red_canvas;
            if (edit_ref->mask) {
                canvas_mask = (uint8_t *)calloc(canvas_pixels, 1u);
                if (!canvas_mask) {
                    qzi_set_error(error, error_cap,
                                  "out of memory for the interior outpainting mask");
                    status = QZI_ERR_OUT_OF_MEMORY;
                    goto done;
                }
                if (!resample_planar_into(edit_ref->mask,
                                          edit_ref->reference_width,
                                          edit_ref->reference_height,
                                          canvas_mask, canvas_w, canvas_h,
                                          margin_left, margin_top,
                                          inner_w, inner_h, 1u)) {
                    qzi_set_error(error, error_cap,
                        "cannot cover-fit the edit mask into the outpainting source rectangle");
                    status = QZI_ERR_ENGINE;
                    goto done;
                }
                edit_mask_canvas = canvas_mask;
            } else {
                edit_mask_canvas = NULL;
            }
        } else if (needs_fit) {
            reference = (uint8_t *)malloc(canvas_pixels * 3u);
            if (!reference) {
                qzi_set_error(error, error_cap,
                              "out of memory for the resampled reference");
                status = QZI_ERR_OUT_OF_MEMORY;
                goto done;
            }
            if (!resample_planar_cover(edit_ref->reference_rgb,
                                       edit_ref->reference_width,
                                       edit_ref->reference_height,
                                       canvas_w, canvas_h, 3u, reference)) {
                qzi_set_error(error, error_cap,
                              "cannot cover-fit the reference image");
                status = QZI_ERR_ENGINE;
                goto done;
            }
            edit_ref_planar = reference;
            if (edit_ref->mask) {
                canvas_mask = (uint8_t *)malloc(canvas_pixels);
                if (!canvas_mask) {
                    qzi_set_error(error, error_cap,
                                  "out of memory for the resampled mask");
                    status = QZI_ERR_OUT_OF_MEMORY;
                    goto done;
                }
                if (!resample_planar_cover(edit_ref->mask,
                                           edit_ref->reference_width,
                                           edit_ref->reference_height,
                                           canvas_w, canvas_h, 1u,
                                           canvas_mask)) {
                    qzi_set_error(error, error_cap,
                                  "cannot cover-fit the edit mask");
                    status = QZI_ERR_ENGINE;
                    goto done;
                }
                edit_mask_canvas = canvas_mask;
            }
        }
    }

    if (identity || edit_ref) {
        /* The visual tower and the VAE reference MUST see the same canvas:
         * four merged Qwen3-VL image pads carry exactly one VAE latent cell
         * in Wan2GP's 4-slot joint DiT. */
        if (identity) {
            const uint32_t cap = identity->reference_encode_max_side
                               ? identity->reference_encode_max_side
                               : s->reference_encode_cap;
            visual_ref_count = (int)identity->reference_count;
            for (uint32_t index = 0; index < identity->reference_count; index++) {
                int ref_lw = 0, ref_lh = 0;
                identity_reference_grid_for(identity,
                                            identity->reference_widths[index],
                                            identity->reference_heights[index],
                                            latent_w, latent_h, cap,
                                            &ref_lw, &ref_lh);
                const uint32_t vw = (uint32_t)ref_lw * 16u;
                const uint32_t vh = (uint32_t)ref_lh * 16u;
                visual_slots[index] = (uint8_t *)malloc((size_t)vw * vh * 3u);
                if (!visual_slots[index]) {
                    qzi_set_error(error, error_cap, "out of memory for the visual canvas");
                    status = QZI_ERR_OUT_OF_MEMORY;
                    goto done;
                }
                if (!resample_planar_cover(identity->reference_rgb[index],
                                           identity->reference_widths[index],
                                           identity->reference_heights[index],
                                           vw, vh, 3u,
                                           visual_slots[index])) {
                    qzi_set_error_fmt(error, error_cap,
                                      "cannot fit visual reference %u",
                                      (unsigned)index);
                    status = QZI_ERR_ENGINE;
                    goto done;
                }
                visual_rgb[index] = visual_slots[index];
                visual_w[index] = vw;
                visual_h[index] = vh;
                identity_widths[index] = ref_lw;
                identity_heights[index] = ref_lh;
                visual_pad_counts[index] = (ref_lw / 2) * (ref_lh / 2);
                visual_grid_w[index] = ref_lw / 2;
                visual_grid_h[index] = ref_lh / 2;
            }
        } else {
            int edit_lw = 0, edit_lh = 0;
            edit_reference_grid(latent_w, latent_h, s->reference_encode_cap,
                                &edit_lw, &edit_lh);
            const uint32_t vw = (uint32_t)edit_lw * 16u;
            const uint32_t vh = (uint32_t)edit_lh * 16u;
            visual_ref_count = 1;
            if (vw == canvas_w && vh == canvas_h) {
                visual_rgb[0] = edit_ref_planar;
            } else {
                visual_slots[0] = (uint8_t *)malloc((size_t)vw * vh * 3u);
                if (!visual_slots[0]) {
                    qzi_set_error(error, error_cap, "out of memory for the visual edit canvas");
                    status = QZI_ERR_OUT_OF_MEMORY;
                    goto done;
                }
                if (!resample_planar_cover(edit_ref_planar, canvas_w, canvas_h,
                                           vw, vh, 3u, visual_slots[0])) {
                    qzi_set_error(error, error_cap, "cannot fit visual edit reference");
                    status = QZI_ERR_ENGINE;
                    goto done;
                }
                visual_rgb[0] = visual_slots[0];
            }
            visual_w[0] = vw;
            visual_h[0] = vh;
            identity_widths[0] = edit_lw;
            identity_heights[0] = edit_lh;
            visual_pad_counts[0] = (edit_lw / 2) * (edit_lh / 2);
            visual_grid_w[0] = edit_lw / 2;
            visual_grid_h[0] = edit_lh / 2;
        }
        if (!s->text) {
            s->text = qzen_qwen21_text_open(s->q_text, 0, error, error_cap);
            if (!s->text) { status = QZI_ERR_ENGINE; goto done; }
        }
        if (!s->vision) {
            s->vision = qzen_qwen21_vision_open(qzen_qwen21_text_header(s->text),
                                                0, error, error_cap);
            if (!s->vision) { status = QZI_ERR_ENGINE; goto done; }
        }
        local[0] = '\0';
        if (!qzen_qwen21_vision_forward(s->vision, visual_rgb, visual_w, visual_h,
                                        visual_ref_count,
                                        &visual_merged, visual_deep,
                                        &visual_pad_n, local, sizeof(local))) {
            qzi_set_error_fmt(error, error_cap, "visual tower: %s", local);
            status = QZI_ERR_ENGINE;
            goto done;
        }
        /* The tower only needs its device scratch during this forward; free
         * it before the text / DiT / VAE contexts grow. */
        qzen_qwen21_vision_close(s->vision);
        s->vision = NULL;
    }

    int text_ok = (visual_ref_count > 0)
        ? encode_text_vision(s, prompt, visual_pad_counts,
                             visual_grid_h, visual_grid_w,
                             visual_ref_count, visual_merged,
                             &visual_pad_pos, &visual_pad_count,
                             (const float *const *)visual_deep,
                             &text, &text_tokens, local, sizeof(local))
        : encode_text(s, prompt, &text, &text_tokens, local, sizeof(local));
    if (!text_ok) {
        qzi_set_error_fmt(error, error_cap, "text encode: %s", local);
        status = QZI_ERR_ENGINE;
        goto done;
    }
    if (visual_ref_count > 0 && visual_pad_count > 0) {
        image_pad_mask = (uint8_t *)calloc((size_t)text_tokens, 1u);
        if (!image_pad_mask) {
            qzi_set_error(error, error_cap,
                          "out of memory for the DiT image pad mask");
            status = QZI_ERR_OUT_OF_MEMORY;
            goto done;
        }
        for (int i = 0; i < visual_pad_count; i++) {
            int token = visual_pad_pos[i];
            if (token >= 0 && token < text_tokens) image_pad_mask[token] = 1u;
        }
    }
    if (!turbo) {
        const char *neg_text = (request->negative_prompt && *request->negative_prompt)
                             ? request->negative_prompt : " ";
        if (visual_ref_count > 0) {
            /* Wan2GP encodes both positive and negative branches with the same
             * reference images so CFG guides the prompt without amplifying
             * reference conditioning. Reuses visual_merged/visual_deep. */
            if (!encode_text_vision(s, neg_text, visual_pad_counts,
                                    visual_grid_h, visual_grid_w,
                                    visual_ref_count, visual_merged,
                                    &neg_visual_pad_pos, &neg_visual_pad_count,
                                    (const float *const *)visual_deep,
                                    &negative, &negative_tokens,
                                    local, sizeof(local))) {
                qzi_set_error_fmt(error, error_cap,
                                  "negative prompt: %s", local);
                status = QZI_ERR_ENGINE;
                goto done;
            }
            negative_owned = 1;
            if (neg_visual_pad_count > 0) {
                neg_image_pad_mask = (uint8_t *)calloc((size_t)negative_tokens, 1u);
                if (!neg_image_pad_mask) {
                    qzi_set_error(error, error_cap,
                                  "out of memory for the negative DiT image pad mask");
                    status = QZI_ERR_OUT_OF_MEMORY;
                    goto done;
                }
                for (int i = 0; i < neg_visual_pad_count; i++) {
                    int token = neg_visual_pad_pos[i];
                    if (token >= 0 && token < negative_tokens)
                        neg_image_pad_mask[token] = 1u;
                }
            }
        } else if (request->negative_prompt && *request->negative_prompt) {
            if (!encode_text(s, request->negative_prompt, &negative,
                             &negative_tokens, local, sizeof(local))) {
                qzi_set_error_fmt(error, error_cap,
                                  "negative prompt: %s", local);
                status = QZI_ERR_ENGINE;
                goto done;
            }
            negative_owned = 1;
        } else if (s->uncond && s->uncond_tokens > 0) {
            negative = s->uncond;
            negative_tokens = s->uncond_tokens;
        } else {
            if (!encode_text(s, " ", &negative, &negative_tokens,
                             local, sizeof(local))) {
                qzi_set_error_fmt(error, error_cap,
                                  "negative prompt: %s", local);
                status = QZI_ERR_ENGINE;
                goto done;
            }
            s->uncond = negative;
            s->uncond_tokens = negative_tokens;
            negative_owned = 0;
        }
    }
    if (bridge.cancelled || qzi_cancelled(callbacks)) {
        qzi_set_error(error, error_cap, "cancelled during text encoding");
        status = QZI_ERR_CANCELLED;
        goto done;
    }

    latent = (float *)malloc(QZEN_QWEN21_VAE_CHANNELS * plane *
                             sizeof(float));
    rgb = (uint8_t *)malloc(canvas_pixels * 3u);
    if (adv && adv->rgba) alpha = (uint8_t *)malloc(canvas_pixels);
    if (!latent || !rgb || (adv && adv->rgba && !alpha)) {
        qzi_set_error(error, error_cap, "out of memory for the latent/RGB buffers");
        status = QZI_ERR_OUT_OF_MEMORY;
        goto done;
    }

    if (identity) {
        for (uint32_t index = 0; index < identity->reference_count; index++) {
            bridge_emit(&bridge, "image encode", (int32_t)index,
                        (int32_t)identity->reference_count);
            if (bridge.cancelled || qzi_cancelled(callbacks)) {
                qzi_set_error(error, error_cap,
                              "cancelled during reference encoding");
                status = QZI_ERR_CANCELLED;
                goto done;
            }
            const int ref_lw = identity_widths[index];
            const int ref_lh = identity_heights[index];
            const uint32_t ref_pixels = (uint32_t)ref_lw * (uint32_t)ref_lh;
            identity_latents[index] = (float *)malloc(
                (size_t)QZEN_QWEN21_VAE_CHANNELS * ref_pixels * sizeof(float));
            if (!identity_latents[index]) {
                qzi_set_error(error, error_cap,
                              "out of memory for the identity reference latent");
                status = QZI_ERR_OUT_OF_MEMORY;
                goto done;
            }
            local[0] = '\0';
            if (!qzen_qwen21_vae_encode(
                    s->vae, visual_rgb[index], (int)visual_h[index],
                    (int)visual_w[index], identity_latents[index],
                    local, sizeof(local))) {
                qzi_set_error_fmt(error, error_cap,
                                  "identity reference VAE encode: %s", local);
                status = QZI_ERR_ENGINE;
                goto done;
            }
            identity_ptrs[index] = identity_latents[index];
            bridge_emit(&bridge, "image encode", (int32_t)(index + 1),
                        (int32_t)identity->reference_count);
        }
    }

    if (edit_ref) {
        bridge_emit(&bridge, "image encode", 0, 1);
        if (bridge.cancelled || qzi_cancelled(callbacks)) {
            qzi_set_error(error, error_cap,
                          "cancelled during reference encoding");
            status = QZI_ERR_CANCELLED;
            goto done;
        }
        const int edit_lw = identity_widths[0];
        const int edit_lh = identity_heights[0];
        const size_t edit_plane = (size_t)edit_lw * edit_lh;
        identity_latents[0] = (float *)malloc(
            (size_t)QZEN_QWEN21_VAE_CHANNELS * edit_plane * sizeof(float));
        init_latent = (float *)malloc(QZEN_QWEN21_VAE_CHANNELS * plane *
                                      sizeof(float));
        if (!identity_latents[0] || !init_latent) {
            qzi_set_error(error, error_cap,
                          "out of memory for the encoded reference latent");
            status = QZI_ERR_OUT_OF_MEMORY;
            goto done;
        }
        local[0] = '\0';
        if (!qzen_qwen21_vae_encode(s->vae, visual_rgb[0], (int)visual_h[0],
                                    (int)visual_w[0], identity_latents[0],
                                    local, sizeof(local))) {
            qzi_set_error_fmt(error, error_cap,
                              "reference VAE encode: %s", local);
            status = QZI_ERR_ENGINE;
            goto done;
        }
        identity_ptrs[0] = identity_latents[0];
        if (edit_lw == latent_w && edit_lh == latent_h) {
            memcpy(init_latent, identity_latents[0],
                   (size_t)QZEN_QWEN21_VAE_CHANNELS * plane * sizeof(float));
        } else {
            /* Bilinear upsample the capped condition latent to target grid. */
            for (int c = 0; c < QZEN_QWEN21_VAE_CHANNELS; c++) {
                const float *src = identity_latents[0] + (size_t)c * edit_plane;
                float *dst = init_latent + (size_t)c * plane;
                for (int y = 0; y < latent_h; y++) {
                    double sy = edit_lh > 1 ? (double)y * (edit_lh - 1) / (latent_h - 1) : 0.0;
                    int y0 = (int)sy;
                    int y1 = y0 + 1 < edit_lh ? y0 + 1 : y0;
                    double fy = sy - y0;
                    for (int x = 0; x < latent_w; x++) {
                        double sx = edit_lw > 1 ? (double)x * (edit_lw - 1) / (latent_w - 1) : 0.0;
                        int x0 = (int)sx;
                        int x1 = x0 + 1 < edit_lw ? x0 + 1 : x0;
                        double fx = sx - x0;
                        double v = src[(size_t)y0 * edit_lw + x0] * (1 - fx) * (1 - fy) +
                                   src[(size_t)y0 * edit_lw + x1] * fx * (1 - fy) +
                                   src[(size_t)y1 * edit_lw + x0] * (1 - fx) * fy +
                                   src[(size_t)y1 * edit_lw + x1] * fx * fy;
                        dst[(size_t)y * latent_w + x] = (float)v;
                    }
                }
            }
        }
        if (edit_mask_canvas) {
            latent_mask = (uint8_t *)malloc(plane);
            if (!latent_mask) {
                qzi_set_error(error, error_cap,
                              "out of memory for the latent mask");
                status = QZI_ERR_OUT_OF_MEMORY;
                goto done;
            }
            if (!downsample_mask(edit_mask_canvas, canvas_w, canvas_h,
                                 latent_w, latent_h, latent_mask)) {
                qzi_set_error(error, error_cap,
                              "cannot downsample the edit mask to the latent grid");
                status = QZI_ERR_ENGINE;
                goto done;
            }
        }
        bridge_emit(&bridge, "image encode", 1, 1);
        if (bridge.cancelled || qzi_cancelled(callbacks)) {
            qzi_set_error(error, error_cap,
                          "cancelled during reference encoding");
            status = QZI_ERR_CANCELLED;
            goto done;
        }
    }

    if (control) {
        /* Qwen-Image 2.1 Fun ControlNet-Union (VACE-style 129-channel
         * conditioning), following VideoX-Fun pipeline_qwenimage21_control.py:
         *   mask_condition  = mask >= 0.5                (all ones without one)
         *   keep (latent)   = nearest(1 - mask_condition) (1 = keep, 0 = regenerate)
         *   inpaint_image   = inpaint_rgb * (mask_condition < 0.5)
         *   control_latents = vae.encode(control_rgb)    (zeros without one)
         *   inpaint_latents = vae.encode(inpaint_image)  (zeros without one)
         *   context[t]      = [control_latents(64) | keep(1) | inpaint_latents(64)]
         * Tokens are the plain spatial flatten of the 1/16 latent grid, and the
         * SAME context is handed to both CFG passes. Mask, control image and
         * inpaint source are cover-fitted independently to the output canvas. */
        const int encodes = (control->control_rgb ? 1 : 0) +
                            (control->inpaint_rgb ? 1 : 0);
        int encoded = 0;
        const uint8_t *mask_condition = NULL;
        if (control->mask) {
            if (control->mask_width != canvas_w ||
                control->mask_height != canvas_h) {
                control_mask_canvas = (uint8_t *)malloc(canvas_pixels);
                if (!control_mask_canvas) {
                    qzi_set_error(error, error_cap,
                                  "out of memory for the cover-fit ControlNet mask");
                    status = QZI_ERR_OUT_OF_MEMORY;
                    goto done;
                }
                if (!resample_planar_cover(control->mask,
                                           control->mask_width,
                                           control->mask_height,
                                           canvas_w, canvas_h, 1u,
                                           control_mask_canvas)) {
                    qzi_set_error(error, error_cap,
                                  "cannot cover-fit the ControlNet mask");
                    status = QZI_ERR_ENGINE;
                    goto done;
                }
                mask_condition = control_mask_canvas;
            } else {
                mask_condition = control->mask;
            }
        }

        control_latent = (float *)calloc(
            (size_t)QZEN_QWEN21_VAE_CHANNELS * plane, sizeof(float));
        inpaint_latent = (float *)calloc(
            (size_t)QZEN_QWEN21_VAE_CHANNELS * plane, sizeof(float));
        mask_keep = (float *)calloc(plane, sizeof(float));
        control_context = (float *)malloc(plane * QZEN_QWEN21_CONTROL_DIM *
                                          sizeof(float));
        if (!control_latent || !inpaint_latent || !mask_keep || !control_context) {
            qzi_set_error(error, error_cap,
                          "out of memory for the ControlNet conditioning buffers");
            status = QZI_ERR_OUT_OF_MEMORY;
            goto done;
        }

        /* Keep mask on the latent grid: 1 where the user's mask is black
         * (< 0.5), 0 where it is white (regenerate). PyTorch's nearest
         * resize by an exact 16x factor samples the top-left pixel of each
         * 16x16 cell, so that is the pixel read here. Without a mask the
         * upstream condition is all ones, i.e. keep = 0 everywhere. */
        if (mask_condition) {
            for (int ly = 0; ly < latent_h; ly++) {
                const uint8_t *row =
                    mask_condition + (size_t)(ly * 16) * canvas_w;
                for (int lx = 0; lx < latent_w; lx++)
                    mask_keep[(size_t)ly * latent_w + lx] =
                        row[lx * 16] >= 128u ? 0.0f : 1.0f;
            }
        }

        if (control->control_rgb) {
            const uint8_t *control_rgb = control->control_rgb;
            if (bridge.cancelled || qzi_cancelled(callbacks)) {
                qzi_set_error(error, error_cap,
                              "cancelled during control encoding");
                status = QZI_ERR_CANCELLED;
                goto done;
            }
            if (control->control_width != canvas_w ||
                control->control_height != canvas_h) {
                control_canvas = (uint8_t *)malloc(canvas_pixels * 3u);
                if (!control_canvas) {
                    qzi_set_error(error, error_cap,
                                  "out of memory for the cover-fit control image");
                    status = QZI_ERR_OUT_OF_MEMORY;
                    goto done;
                }
                if (!resample_planar_cover(control->control_rgb,
                                           control->control_width,
                                           control->control_height,
                                           canvas_w, canvas_h, 3u,
                                           control_canvas)) {
                    qzi_set_error(error, error_cap,
                                  "cannot cover-fit the ControlNet control image");
                    status = QZI_ERR_ENGINE;
                    goto done;
                }
                control_rgb = control_canvas;
            }
            bridge_emit(&bridge, "image encode", encoded, encodes);
            local[0] = '\0';
            if (!encode_reference_capped(s->vae, control_rgb, canvas_w,
                                         canvas_h, s->reference_encode_cap,
                                         latent_w, latent_h, control_latent,
                                         local, sizeof(local))) {
                qzi_set_error_fmt(error, error_cap,
                                  "control image VAE encode: %s", local);
                status = QZI_ERR_ENGINE;
                goto done;
            }
            encoded++;
        }

        if (control->inpaint_rgb) {
            /* Always copy into a private canvas: the regenerate region is
             * zeroed in place and the caller's pixels must stay untouched. */
            inpaint_canvas = (uint8_t *)malloc(canvas_pixels * 3u);
            if (!inpaint_canvas) {
                qzi_set_error(error, error_cap,
                              "out of memory for the ControlNet inpaint image");
                status = QZI_ERR_OUT_OF_MEMORY;
                goto done;
            }
            if (control->inpaint_width != canvas_w ||
                control->inpaint_height != canvas_h) {
                if (!resample_planar_cover(control->inpaint_rgb,
                                           control->inpaint_width,
                                           control->inpaint_height,
                                           canvas_w, canvas_h, 3u,
                                           inpaint_canvas)) {
                    qzi_set_error(error, error_cap,
                                  "cannot cover-fit the ControlNet inpaint image");
                    status = QZI_ERR_ENGINE;
                    goto done;
                }
            } else {
                memcpy(inpaint_canvas, control->inpaint_rgb,
                       canvas_pixels * 3u);
            }
            if (mask_condition) {
                /* VideoX-Fun masks init_image in [-1, 1] VAE input space:
                 * init_image * (mask < 0.5) -> 0.0 in [-1, 1], which is
                 * mid-gray (128) in uint8, NOT 0 (-1.0 black). */
                for (size_t p = 0; p < canvas_pixels; p++) {
                    if (mask_condition[p] < 128u) continue;
                    inpaint_canvas[p] = 128u;
                    inpaint_canvas[canvas_pixels + p] = 128u;
                    inpaint_canvas[2u * canvas_pixels + p] = 128u;
                }
            }
            if (bridge.cancelled || qzi_cancelled(callbacks)) {
                qzi_set_error(error, error_cap,
                              "cancelled during inpaint encoding");
                status = QZI_ERR_CANCELLED;
                goto done;
            }
            bridge_emit(&bridge, "image encode", encoded, encodes);
            local[0] = '\0';
            if (!encode_reference_capped(s->vae, inpaint_canvas, canvas_w,
                                         canvas_h, s->reference_encode_cap,
                                         latent_w, latent_h, inpaint_latent,
                                         local, sizeof(local))) {
                qzi_set_error_fmt(error, error_cap,
                                  "ControlNet inpaint VAE encode: %s", local);
                status = QZI_ERR_ENGINE;
                goto done;
            }
            encoded++;
        }
        if (bridge.cancelled || qzi_cancelled(callbacks)) {
            qzi_set_error(error, error_cap,
                          "cancelled during control encoding");
            status = QZI_ERR_CANCELLED;
            goto done;
        }

        /* Interleave the channel-major latents into the token-major context
         * rows the DiT's control_img_in projection expects. */
        for (size_t t = 0; t < plane; t++) {
            float *row = control_context + t * QZEN_QWEN21_CONTROL_DIM;
            for (int c = 0; c < QZEN_QWEN21_VAE_CHANNELS; c++) {
                row[c] = control_latent[(size_t)c * plane + t];
                row[65 + c] = inpaint_latent[(size_t)c * plane + t];
            }
            row[64] = mask_keep[t];
        }
    }

    fill_noise(request->seed, latent, QZEN_QWEN21_VAE_CHANNELS * plane);

    float sigmas[80];
    int sigma_count = turbo
        ? qzen_qwen21_sigmas_turbo(sigmas)
        : qzen_qwen21_sigmas_base(steps, (int)plane, sigmas);
    if (!sigma_count || sigma_count != steps + 1) {
        qzi_set_error_fmt(error, error_cap,
            "the qwen21 sigma schedule has %d entries for %d steps",
            sigma_count, steps);
        status = QZI_ERR_ENGINE;
        goto done;
    }

    /* LanPaint's Langevin noise must be reproducible for a given seed and must
     * not disturb fill_noise()'s stream, so it gets its own mixed seed. The
     * four trailing fields are additive: a zeroed tail is exactly the old t2i
     * / edit / ControlNet behaviour. */
    const uint64_t lanpaint_seed =
        ((uint64_t)request->seed * 0x9E3779B97F4A7C15ULL) ^
        0x243F6A8885A308D3ULL;
    qzen_qwen21_sample sample = {
        text, text_tokens, negative, negative_tokens, latent,
        latent_h, latent_w, sigmas, steps, guidance,
        init_latent, strength, latent_mask, masking_strength,
        outpainting, lanpaint_steps, lanpaint_seed, alpha,
        visual_ref_count > 0 ? identity_ptrs : NULL,
        visual_ref_count > 0 ? identity_heights : NULL,
        visual_ref_count > 0 ? identity_widths : NULL,
        visual_ref_count,
        image_pad_mask,
        qwen21_should_cancel, &bridge,
        control ? control_context : NULL,
        control ? control->control_scale : 0.0f,
        neg_image_pad_mask
    };
    local[0] = '\0';
    if (!qzen_qwen21_pipeline_run_ex(s->dit, s->vae, &sample, rgb,
                                     qwen21_progress, &bridge,
                                     local, sizeof(local))) {
        if (bridge.cancelled || qzi_cancelled(callbacks)) {
            qzi_set_error(error, error_cap, "cancelled during denoising");
            status = QZI_ERR_CANCELLED;
        } else {
            qzi_set_error_fmt(error, error_cap, "sample: %s", local);
            status = QZI_ERR_ENGINE;
        }
        goto done;
    }
    if (bridge.cancelled || qzi_cancelled(callbacks)) {
        qzi_set_error(error, error_cap, "cancelled during denoising");
        status = QZI_ERR_CANCELLED;
        goto done;
    }
    if (outpainting && red_canvas) {
        const uint32_t inner_w = canvas_w - adv->margin_left - adv->margin_right;
        const uint32_t inner_h = canvas_h - adv->margin_top - adv->margin_bottom;
        restore_outpainting_source(rgb, alpha, red_canvas, edit_mask_canvas,
                                   canvas_w, canvas_h, adv->margin_left,
                                   adv->margin_top, inner_w, inner_h);
    }

    bridge_emit(&bridge, "encode", 0, 1);
    /* WanGP's rgba = Enabled keeps conv_out's 4th channel as model-generated
     * alpha and writes PNG colour type 6; everything else stays RGB / type 2. */
    const uint32_t channels = (adv && adv->rgba) ? 4u : 3u;
    packed = (uint8_t *)malloc(canvas_pixels * channels);
    if (!packed) {
        qzi_set_error(error, error_cap, "out of memory for the PNG");
        status = QZI_ERR_OUT_OF_MEMORY;
        goto done;
    }
    if (channels == 4u)
        pack_planar_rgba8(rgb, alpha, canvas_w, canvas_h, packed);
    else
        pack_planar_rgb8(rgb, canvas_w, canvas_h, packed);
    status = emit_png_ex(packed, canvas_w, canvas_h, channels,
                         out_image, error, error_cap);
    if (status == QZI_OK) s->served++;

done:
    free(control_context);
    free(control_latent);
    free(inpaint_latent);
    free(mask_keep);
    free(control_canvas);
    free(inpaint_canvas);
    free(control_mask_canvas);
    for (uint32_t index = 0; index < QZI_MAX_IDENTITY_REFS; index++) {
        free(identity_latents[index]);
        free(visual_slots[index]);
    }
    free(identity_canvas);
    if (s->vision) { qzen_qwen21_vision_close(s->vision); s->vision = NULL; }
    free(visual_canvas);
    free(visual_merged);
    free(visual_pad_pos);
    free(neg_visual_pad_pos);
    free(image_pad_mask);
    free(neg_image_pad_mask);
    for (int i = 0; i < 3; i++) free(visual_deep[i]);
    free(latent_mask);
    free(canvas_mask);
    free(reference);
    free(red_canvas);
    free(alpha);
    free(prompt_owned);
    free(init_latent);
    free(packed);
    free(rgb);
    free(latent);
    if (negative_owned) free(negative);
    free(text);
    return status;
}

static qzi_status qzen_generate_qwen21(void *context,
                                       const qzi_qwen21_request *request,
                                       const qzi_callbacks *callbacks,
                                       qzi_image *out_image,
                                       char *error, size_t error_cap)
{
    return qzen_generate_qwen21_impl(context, request, NULL, NULL, NULL, NULL,
                                     callbacks, out_image, error, error_cap);
}

static qzi_status qzen_generate_qwen21_edit(void *context,
                                            const qzi_qwen21_edit_request *request,
                                            const qzi_callbacks *callbacks,
                                            qzi_image *out_image,
                                            char *error, size_t error_cap)
{
    return qzen_generate_qwen21_impl(context, NULL, request, NULL, NULL, NULL,
                                     callbacks, out_image, error, error_cap);
}

/* Third additive ABI v1 slot: advanced editing still goes through the very
 * same qzen_generate_qwen21_impl orchestration -- no second pipeline, no
 * second copy of the 7B weights. Only the request envelope differs. */
static qzi_status qzen_generate_qwen21_edit_ex(void *context,
                                               const qzi_qwen21_edit_ex_request *request,
                                               const qzi_callbacks *callbacks,
                                               qzi_image *out_image,
                                               char *error, size_t error_cap)
{
    return qzen_generate_qwen21_impl(context, NULL, NULL, request, NULL, NULL,
                                     callbacks, out_image, error, error_cap);
}

/* Fifth additive ABI v1 slot: Qwen-Image 2.1 identity reference (WanGP
 * image_refs / video_prompt_type "I"). The references are encoded at a
 * weight-controlled resolution and injected as a condition prefix in front of
 * the noisy target; the sampler still starts from pure noise. All existing
 * t2i / edit / ControlNet paths go through the same orchestration with a NULL
 * identity request, so their behavior is unchanged. */
static qzi_status qzen_generate_qwen21_identity_ref(
                        void *context,
                        const qzi_qwen21_identity_ref_request *request,
                        const qzi_callbacks *callbacks,
                        qzi_image *out_image,
                        char *error, size_t error_cap)
{
    return qzen_generate_qwen21_impl(context, &request->base, NULL, NULL,
                                     request, NULL, callbacks, out_image,
                                     error, error_cap);
}

/* Ninth additive ABI v1 slot: Qwen-Image 2.1 Fun ControlNet-Union. The
 * conditioning is VACE-style (control latent + keep mask + inpaint latent)
 * and composes with the DiT's LoRA merge because the control blocks live
 * beside, not inside, the 32 base blocks. `control->base.lora` therefore
 * applies to the base DiT exactly as for t2i. */
static qzi_status qzen_generate_qwen21_control(
                        void *context,
                        const qzi_qwen21_control_request *request,
                        const qzi_callbacks *callbacks,
                        qzi_image *out_image,
                        char *error, size_t error_cap)
{
    return qzen_generate_qwen21_impl(context, &request->base, NULL, NULL,
                                     NULL, request, callbacks, out_image,
                                     error, error_cap);
}

/* ---------------------------------------------------------- vtable: zimage */

/* The Union 2.1 checkpoint is a separate ~3.7 GiB safetensors file, loaded
 * lazily on the first ControlNet request. A missing path is a configuration
 * error (not an engine failure) so callers get an actionable message. */
static qzi_status ensure_zimage_control(qzen_state *s,
                                        progress_bridge *bridge,
                                        char *error, size_t error_cap)
{
    if (s->z_control) return QZI_OK;
    if (!*s->zimage_control_dir) {
        qzi_set_error(error, error_cap,
            "zimage_control_dir is not configured: set it in "
            "QwenZImage.config.json (or QZI_ZIMAGE_CONTROL_DIR) to the "
            "Z-Image-Turbo-Fun-Controlnet-Union2.1 safetensors file");
        return QZI_ERR_NOT_CONFIGURED;
    }
    bridge_emit(bridge, "model load", 0, 1);
    char local[QZEN_ERR_CAP] = "";
    qzen_zimage_config dit = qzen_zimage_default_config();
    s->z_control = qzen_zimage_control_load(s->zimage_control_dir, &dit,
                                            local, sizeof(local));
    if (!s->z_control) {
        qzi_set_error_fmt(error, error_cap, "ControlNet weights: %s", local);
        return QZI_ERR_ENGINE;
    }
    s->z_control_pipe = NULL;
    return QZI_OK;
}

/* Shared Z-Image path. `control` is NULL for plain text-to-image; with it we
 * cover-fit + VAE-encode the guide image into a 33-channel control context,
 * lazily load the Union 2.1 weights, and run the hint-conditioned denoise
 * loop. Text encoding, model residency, VAE decode and PNG emission are
 * identical, so t2i keeps its exact behaviour and byte-level determinism. */
static qzi_status qzen_generate_zimage_impl(void *context,
                                       const qzi_zimage_request *base,
                                       const qzi_zimage_control_request *control,
                                       const qzi_zimage_inpaint_request *inpaint,
                                       const qzi_zimage_lora_request *lora_req,
                                       const qzi_callbacks *callbacks,
                                       qzi_image *out_image,
                                       char *error, size_t error_cap)
{
    /* An inpaint request embeds the ordinary ControlNet request. Keeping one
     * effective pointer means t2i / control / inpaint share exactly the same
     * orchestration below, and the plain ControlNet path stays byte-identical. */
    const qzi_zimage_control_request *control_eff =
        control ? control : (inpaint ? &inpaint->base : NULL);
    const qzi_zimage_request *request =
        control_eff ? &control_eff->base : lora_req ? &lora_req->base : base;
    qzen_state *s = (qzen_state *)context;
    progress_bridge bridge = {callbacks, qzi_now_seconds(), 0};
    char local[QZEN_ERR_CAP] = "";
    float *cap = NULL, *latents = NULL, *pixels = NULL;
    float *control_latent = NULL, *control_context = NULL;
    float *inpaint_latent = NULL, *keep_mask = NULL;
    uint8_t *rgb = NULL, *guide = NULL;
    uint8_t *mask_canvas = NULL, *inpaint_rgb = NULL;
    qzen_zvae *vae = NULL;
    uint32_t cap_len = 0;
    qzi_status status = QZI_ERR_ENGINE;

    /* Defensive: the ABI layer already validates and normalises, but a custom
     * backend registration can call this function directly. A combined
     * ControlNet / inpaint + LoRA call validates BOTH parts. */
    if (inpaint) {
        status = qzi_validate_zimage_inpaint(inpaint, error, error_cap);
        if (status != QZI_OK) return status;
    } else if (control_eff) {
        status = qzi_validate_zimage_control(control_eff, error, error_cap);
        if (status != QZI_OK) return status;
    }
    if (lora_req) {
        status = qzi_validate_zimage_lora(lora_req, error, error_cap);
        if (status != QZI_OK) return status;
    }

    /* Resolve the Z-Image LoRA adapter before loading multi-GB weights: a bad
     * name, an unconfigured directory or a missing file fails immediately. */
    const char *lora = lora_req && lora_req->lora && *lora_req->lora
                           ? lora_req->lora : "";
    const float lora_scale = *lora
        ? (lora_req->lora_scale > 0.0f ? lora_req->lora_scale : 1.0f) : 0.0f;
    char lora_path[QZEN_PATH_CAP] = "";
    if (*lora) {
        if (!adapter_name_is_bare(lora)) {
            qzi_set_error_fmt(error, error_cap, "invalid Z-Image adapter name \"%s\"",
                              lora);
            return QZI_ERR_INVALID_ARGUMENT;
        }
        if (!*s->zimage_lora_dir) {
            qzi_set_error(error, error_cap,
                "zimage_lora_dir is not configured (see QwenZImage.config.json)");
            return QZI_ERR_NOT_CONFIGURED;
        }
        if (!join_path(lora_path, sizeof(lora_path), s->zimage_lora_dir, lora)) {
            qzi_set_error(error, error_cap, "the Z-Image LoRA path is too long");
            return QZI_ERR_ENGINE;
        }
        if (!is_regular(lora_path)) {
            qzi_set_error_fmt(error, error_cap,
                              "Z-Image LoRA adapter not found: %s", lora_path);
            return QZI_ERR_NOT_CONFIGURED;
        }
    }

    char previous_id[64];
    snprintf(previous_id, sizeof(previous_id), "%s", s->z_pack_id);
    status = resolve_zimage_pack(s, request->checkpoint, error, error_cap);
    if (status != QZI_OK) return status;
    if (s->resident == QZI_MODEL_QWEN21) release_qwen21(s);

    char dit_path[QZEN_PATH_CAP];
    char pack_id[64];
    snprintf(dit_path, sizeof(dit_path), "%s",
             *s->z_pack_file ? s->z_pack_file : s->z_dit);
    snprintf(pack_id, sizeof(pack_id), "%s", s->z_pack_id);
    const int want_pack = *s->z_pack_file ? 1 : -1;
    /* Adapters are merged into the resident weights in place (and Nunchaku
     * layers keep extra device tensors), so a changed adapter name or scale
     * forces a fresh DiT load, exactly like a pack switch. */
    const int lora_changed = strcmp(s->z_lora_resident, lora) != 0 ||
                             s->z_lora_scale_resident != lora_scale;
    if (!s->zpipe || s->z_pack != want_pack ||
        strcmp(previous_id, pack_id) != 0 || lora_changed) {
        /* Preserve the 7.8 GiB Z-Image text encoder across bf16 <-> nunchaku
         * DiT switches instead of reloading it from disk (~60-79 s saved). */
        qzen_ztext_model *saved_text = NULL;
        qzen_tokenizer *saved_tok = NULL;
        qzen_ztext_config saved_text_cfg;
        int detached_text = 0;
        if (s->zpipe && s->z_text_resident) {
            detached_text = qzen_zpipe_detach_text(
                s->zpipe, &saved_text, &saved_tok, &saved_text_cfg);
            if (detached_text) s->z_text_resident = 0;
        }
        release_zimage(s);
        bridge_emit(&bridge, "model load", 0, 1);
        local[0] = '\0';
        s->zpipe = qzen_zpipe_load(dit_path, NULL, local, sizeof(local));
        if (!s->zpipe) {
            if (detached_text)
                qzen_zpipe_release_detached_text(saved_text, saved_tok);
            qzi_set_error_fmt(error, error_cap, "zimage DiT: %s", local);
            return QZI_ERR_ENGINE;
        }
        if (detached_text) {
            qzen_zpipe_adopt_text(s->zpipe, saved_text, saved_tok,
                                  &saved_text_cfg);
            s->z_text_resident = 1;
        }
        s->z_pack = want_pack;
        snprintf(s->z_pack_id, sizeof(s->z_pack_id), "%s", pack_id);
        if (*lora) {
            local[0] = '\0';
            if (!qzen_zpipe_apply_lora(s->zpipe, lora_path, lora_scale,
                                       local, sizeof(local))) {
                qzi_set_error_fmt(error, error_cap, "zimage LoRA: %s", local);
                /* Merging mutates resident weights: never keep a half-applied
                 * DiT around for the next request. */
                release_zimage(s);
                return QZI_ERR_ENGINE;
            }
        }
        snprintf(s->z_lora_resident, sizeof(s->z_lora_resident), "%s", lora);
        s->z_lora_scale_resident = lora_scale;
    }
    s->resident = QZI_MODEL_ZIMAGE;

    bridge_emit(&bridge, "text", 0, 1);
    if (!s->z_text_resident) {
        local[0] = '\0';
        if (!qzen_zpipe_attach_text_ex(s->zpipe, s->z_text,
                                       s->z_tokenizer_path, local,
                                       sizeof(local))) {
            qzi_set_error_fmt(error, error_cap, "text encoder: %s", local);
            status = QZI_ERR_ENGINE;
            goto done;
        }
        s->z_text_resident = 1;
    }
    local[0] = '\0';
    if (!qzen_zpipe_encode_text(s->zpipe, request->prompt, &cap, &cap_len,
                                local, sizeof(local))) {
        qzi_set_error_fmt(error, error_cap, "text encode: %s", local);
        status = QZI_ERR_ENGINE;
        goto done;
    }
    if (bridge.cancelled || qzi_cancelled(callbacks)) {
        qzi_set_error(error, error_cap, "cancelled during text encoding");
        status = QZI_ERR_CANCELLED;
        goto done;
    }

    const uint32_t width = (uint32_t)request->width;
    const uint32_t height = (uint32_t)request->height;
    const uint32_t lh = height / 8, lw = width / 8;
    latents = (float *)malloc((size_t)16 * lh * lw * sizeof(float));
    if (!latents) {
        qzi_set_error(error, error_cap, "out of memory for latents");
        status = QZI_ERR_OUT_OF_MEMORY;
        goto done;
    }
    qzen_zpipe_init_latents(request->seed, 16, lh, lw, latents);

    if (control_eff) {
        status = ensure_zimage_control(s, &bridge, error, error_cap);
        if (status != QZI_OK) goto done;

        bridge_emit(&bridge, "image encode", 0, 1);
        const uint8_t *guide_rgb = control_eff->control_rgb;
        if (control_eff->control_width != width ||
            control_eff->control_height != height) {
            guide = (uint8_t *)malloc((size_t)3 * width * height);
            if (!guide) {
                qzi_set_error(error, error_cap,
                              "out of memory for the cover-fit control image");
                status = QZI_ERR_OUT_OF_MEMORY;
                goto done;
            }
            if (!resample_planar_cover(control_eff->control_rgb,
                                       control_eff->control_width,
                                       control_eff->control_height,
                                       width, height, 3, guide)) {
                qzi_set_error(error, error_cap,
                              "cannot cover-fit the control image");
                status = QZI_ERR_ENGINE;
                goto done;
            }
            guide_rgb = guide;
        }

        local[0] = '\0';
        if (!s->z_vae_model || strcmp(s->z_vae_loaded, s->z_vae) != 0) {
            if (s->z_vae_model) { qzen_zvae_free(s->z_vae_model); s->z_vae_model = NULL; }
            s->z_vae_model = qzen_zvae_load(s->z_vae, NULL, local, sizeof(local));
            if (!s->z_vae_model) {
                qzi_set_error_fmt(error, error_cap, "vae: %s", local);
                status = QZI_ERR_ENGINE;
                goto done;
            }
            snprintf(s->z_vae_loaded, sizeof(s->z_vae_loaded), "%s", s->z_vae);
        }
        vae = s->z_vae_model;
        control_latent = (float *)malloc((size_t)16 * lh * lw * sizeof(float));
        if (!control_latent) {
            qzi_set_error(error, error_cap,
                          "out of memory for the control latent");
            status = QZI_ERR_OUT_OF_MEMORY;
            goto done;
        }
        local[0] = '\0';
        if (!qzen_zvae_encode(vae, guide_rgb, width, height, control_latent,
                              local, sizeof(local))) {
            qzi_set_error_fmt(error, error_cap,
                              "control image VAE encode: %s", local);
            status = QZI_ERR_ENGINE;
            goto done;
        }

        if (inpaint) {
            /* ComfyUI ZImageControlPatch (nodes_model_patch.py):
             *   inpaint_image  = (source - 0.5) * (1 - mask) + 0.5 (mid-gray 128 in masked area)
             *   inpaint_latent = vae.encode(inpaint_image)
             *   keep_mask      = 1 - mask, on the 1/8 latent grid
             *   control_latent = vae.encode(mid-gray 128) for pure inpainting so
             *                    the control branch does not lock the masked area
             *                    to the old pixels. */
            const uint8_t *mask_pixels = inpaint->mask;
            if (inpaint->mask_width != width ||
                inpaint->mask_height != height) {
                mask_canvas = (uint8_t *)malloc((size_t)width * height);
                if (!mask_canvas) {
                    qzi_set_error(error, error_cap,
                                  "out of memory for the cover-fit inpaint mask");
                    status = QZI_ERR_OUT_OF_MEMORY;
                    goto done;
                }
                if (!resample_planar_cover(inpaint->mask,
                                           inpaint->mask_width,
                                           inpaint->mask_height,
                                           width, height, 1, mask_canvas)) {
                    qzi_set_error(error, error_cap,
                                  "cannot cover-fit the inpaint mask");
                    status = QZI_ERR_ENGINE;
                    goto done;
                }
                mask_pixels = mask_canvas;
            }

            const size_t plane = (size_t)width * height;
            inpaint_rgb = (uint8_t *)malloc(3u * plane);
            if (!inpaint_rgb) {
                qzi_set_error(error, error_cap,
                              "out of memory for the masked source image");
                status = QZI_ERR_OUT_OF_MEMORY;
                goto done;
            }
            /* Encode neutral mid-gray (128 = ~0.0 in [-1, 1]) for control_latent
             * so pure inpainting does not fight the prompt inside the mask. */
            memset(inpaint_rgb, 128, 3u * plane);
            local[0] = '\0';
            if (!qzen_zvae_encode(vae, inpaint_rgb, width, height,
                                  control_latent, local, sizeof(local))) {
                qzi_set_error_fmt(error, error_cap,
                                  "neutral control VAE encode: %s", local);
                status = QZI_ERR_ENGINE;
                goto done;
            }

            /* WanGP / ComfyUI mask in [-1, 1] VAE input space:
             * (src - 127.5) * keep + 127.5 so masked pixels become mid-gray 128. */
            for (uint32_t c = 0; c < 3u; c++) {
                const uint8_t *src = guide_rgb + (size_t)c * plane;
                uint8_t *dst = inpaint_rgb + (size_t)c * plane;
                for (size_t p = 0; p < plane; p++) {
                    const double keep =
                        (255.0 - (double)mask_pixels[p]) / 255.0;
                    const double v =
                        ((double)src[p] - 127.5) * keep + 127.5;
                    dst[p] = (uint8_t)(v < 0.0 ? 0.0 : v > 255.0 ? 255.0 : v + 0.5);
                }
            }

            inpaint_latent =
                (float *)malloc((size_t)16 * lh * lw * sizeof(float));
            keep_mask = (float *)malloc((size_t)lh * lw * sizeof(float));
            if (!inpaint_latent || !keep_mask) {
                qzi_set_error(error, error_cap,
                              "out of memory for the inpaint latent / keep mask");
                status = QZI_ERR_OUT_OF_MEMORY;
                goto done;
            }
            local[0] = '\0';
            if (!qzen_zvae_encode(vae, inpaint_rgb, width, height,
                                  inpaint_latent, local, sizeof(local))) {
                qzi_set_error_fmt(error, error_cap,
                                  "masked image VAE encode: %s", local);
                status = QZI_ERR_ENGINE;
                goto done;
            }
            if (!downsample_mask_keep(mask_pixels, width, height, lw, lh,
                                      keep_mask)) {
                qzi_set_error(error, error_cap,
                    "cannot contract the inpaint mask to the latent grid");
                status = QZI_ERR_ENGINE;
                goto done;
            }
            local[0] = '\0';
            control_context = qzen_zpipe_control_context_ex(
                s->z_control, control_latent, keep_mask, inpaint_latent,
                lh, lw, local, sizeof(local));
        } else {
            /* ComfyUI ZImageControlPatch: for ControlNet-only (no inpaint),
             * the inpaint latent branch is VAE-encoded mid-gray (128 = 0.0 in
             * [-1, 1]) and keep_mask is all zeros. */
            const size_t plane = (size_t)width * height;
            inpaint_rgb = (uint8_t *)malloc(3u * plane);
            inpaint_latent =
                (float *)malloc((size_t)16 * lh * lw * sizeof(float));
            keep_mask = (float *)calloc((size_t)lh * lw, sizeof(float));
            if (!inpaint_rgb || !inpaint_latent || !keep_mask) {
                qzi_set_error(error, error_cap,
                              "out of memory for the neutral inpaint latent");
                status = QZI_ERR_OUT_OF_MEMORY;
                goto done;
            }
            memset(inpaint_rgb, 128, 3u * plane);
            local[0] = '\0';
            if (!qzen_zvae_encode(vae, inpaint_rgb, width, height,
                                  inpaint_latent, local, sizeof(local))) {
                qzi_set_error_fmt(error, error_cap,
                                  "neutral inpaint VAE encode: %s", local);
                status = QZI_ERR_ENGINE;
                goto done;
            }
            local[0] = '\0';
            control_context = qzen_zpipe_control_context_ex(
                s->z_control, control_latent, keep_mask, inpaint_latent,
                lh, lw, local, sizeof(local));
        }
        if (!control_context) {
            qzi_set_error_fmt(error, error_cap, "control context: %s", local);
            status = QZI_ERR_ENGINE;
            goto done;
        }
        /* The Union weights are uploaded into the DiT's GPU context. A
         * checkpoint switch frees that DiT, so re-upload for the new one. */
        if (s->z_control_pipe != s->zpipe) {
            local[0] = '\0';
            if (!qzen_zpipe_control_prepare(s->zpipe, s->z_control,
                                            local, sizeof(local))) {
                qzi_set_error_fmt(error, error_cap,
                                  "ControlNet prepare: %s", local);
                status = QZI_ERR_ENGINE;
                goto done;
            }
            s->z_control_pipe = s->zpipe;
        }
        bridge_emit(&bridge, "image encode", 1, 1);
    }

    local[0] = '\0';
    /* ABI normalises the 0 sentinel to 0.65; keep the backend correct when a
     * custom caller hands us an unnormalised request. */
    const float context_scale = control_eff && control_eff->control_scale > 0.0f
                                    ? control_eff->control_scale : 0.65f;
    int denoised = control_eff
        ? qzen_zpipe_denoise_control_ex(s->zpipe, s->z_control, control_context,
                                        context_scale, cap, cap_len, latents,
                                        lh, lw, zimage_progress_ex, &bridge,
                                        local, sizeof(local))
        : qzen_zpipe_denoise_ex(s->zpipe, cap, cap_len, latents,
                                lh, lw, zimage_progress_ex, &bridge,
                                local, sizeof(local));
    if (!denoised) {
        if (bridge.cancelled || qzi_cancelled(callbacks)) {
            qzi_set_error(error, error_cap, "cancelled during denoising");
            status = QZI_ERR_CANCELLED;
        } else {
            qzi_set_error_fmt(error, error_cap, "denoise: %s", local);
            status = QZI_ERR_ENGINE;
        }
        goto done;
    }
    if (bridge.cancelled || qzi_cancelled(callbacks)) {
        qzi_set_error(error, error_cap, "cancelled during denoising");
        status = QZI_ERR_CANCELLED;
        goto done;
    }

    bridge_emit(&bridge, "vae", 0, 1);
    /* Reuse the resident Z-Image VAE instead of re-reading ~330 MB from disk
     * and rebuilding its CUDA context on every generation. */
    if (!s->z_vae_model || strcmp(s->z_vae_loaded, s->z_vae) != 0) {
        if (s->z_vae_model) { qzen_zvae_free(s->z_vae_model); s->z_vae_model = NULL; }
        local[0] = '\0';
        s->z_vae_model = qzen_zvae_load(s->z_vae, NULL, local, sizeof(local));
        if (!s->z_vae_model) {
            qzi_set_error_fmt(error, error_cap, "vae: %s", local);
            status = QZI_ERR_ENGINE;
            goto done;
        }
        snprintf(s->z_vae_loaded, sizeof(s->z_vae_loaded), "%s", s->z_vae);
    }
    vae = s->z_vae_model;
    pixels = (float *)malloc((size_t)3 * width * height * sizeof(float));
    if (!pixels) {
        qzi_set_error(error, error_cap, "out of memory for decoded pixels");
        status = QZI_ERR_OUT_OF_MEMORY;
        goto done;
    }
    local[0] = '\0';
    if (!qzen_zvae_decode(vae, latents, lh, lw, pixels, local,
                          sizeof(local))) {
        qzi_set_error_fmt(error, error_cap, "decode: %s", local);
        status = QZI_ERR_ENGINE;
        goto done;
    }
    vae = NULL; /* owned by s->z_vae_model */

    bridge_emit(&bridge, "encode", 0, 1);
    rgb = (uint8_t *)malloc((size_t)3 * width * height);
    if (!rgb) {
        qzi_set_error(error, error_cap, "out of memory for the PNG");
        status = QZI_ERR_OUT_OF_MEMORY;
        goto done;
    }
    pack_pixels_f32(pixels, width, height, rgb);
    status = emit_png(rgb, width, height, out_image, error, error_cap);
    if (status == QZI_OK) { s->served++; s->resident = QZI_MODEL_ZIMAGE; }

done:
    (void)vae; /* resident in s->z_vae_model; released in release_zimage/unload */
    free(rgb);
    free(guide);
    free(mask_canvas);
    free(inpaint_rgb);
    free(pixels);
    free(latents);
    free(control_latent);
    free(control_context);
    free(inpaint_latent);
    free(keep_mask);
    free(cap);
    return status;
}

static qzi_status qzen_generate_zimage(void *context,
                                       const qzi_zimage_request *request,
                                       const qzi_callbacks *callbacks,
                                       qzi_image *out_image,
                                       char *error, size_t error_cap)
{
    return qzen_generate_zimage_impl(context, request, NULL, NULL, NULL,
                                     callbacks, out_image, error, error_cap);
}

static qzi_status qzen_generate_zimage_control(
                                       void *context,
                                       const qzi_zimage_control_request *request,
                                       const qzi_callbacks *callbacks,
                                       qzi_image *out_image,
                                       char *error, size_t error_cap)
{
    return qzen_generate_zimage_impl(context, NULL, request, NULL, NULL,
                                     callbacks, out_image, error, error_cap);
}

static qzi_status qzen_generate_zimage_inpaint(
                                       void *context,
                                       const qzi_zimage_inpaint_request *request,
                                       const qzi_callbacks *callbacks,
                                       qzi_image *out_image,
                                       char *error, size_t error_cap)
{
    return qzen_generate_zimage_impl(context, NULL, NULL, request, NULL,
                                     callbacks, out_image, error, error_cap);
}

static qzi_status qzen_generate_zimage_lora(
                                       void *context,
                                       const qzi_zimage_lora_request *request,
                                       const qzi_callbacks *callbacks,
                                       qzi_image *out_image,
                                       char *error, size_t error_cap)
{
    return qzen_generate_zimage_impl(context, NULL, NULL, NULL, request,
                                     callbacks, out_image, error, error_cap);
}

/* Eighth additive ABI v1 increment: ControlNet / inpaint combined with a LoRA
 * adapter. qzen_generate_zimage_impl already accepts the control / inpaint
 * request AND a LoRA request in the same call, so these wrappers only build
 * the embedded t2i LoRA view (adapter fields + the embedded t2i base). */
static qzi_status qzen_generate_zimage_control_lora(
                                       void *context,
                                       const qzi_zimage_control_lora_request *request,
                                       const qzi_callbacks *callbacks,
                                       qzi_image *out_image,
                                       char *error, size_t error_cap)
{
    qzi_zimage_lora_request lora;
    memset(&lora, 0, sizeof(lora));
    lora.base = request->base.base;
    lora.lora = request->lora;
    lora.lora_scale = request->lora_scale;
    return qzen_generate_zimage_impl(context, NULL, &request->base, NULL,
                                     &lora, callbacks, out_image, error,
                                     error_cap);
}

static qzi_status qzen_generate_zimage_inpaint_lora(
                                       void *context,
                                       const qzi_zimage_inpaint_lora_request *request,
                                       const qzi_callbacks *callbacks,
                                       qzi_image *out_image,
                                       char *error, size_t error_cap)
{
    qzi_zimage_lora_request lora;
    memset(&lora, 0, sizeof(lora));
    lora.base = request->base.base.base;
    lora.lora = request->lora;
    lora.lora_scale = request->lora_scale;
    return qzen_generate_zimage_impl(context, NULL, NULL, &request->base,
                                     &lora, callbacks, out_image, error,
                                     error_cap);
}

/* ------------------------------------------------- vtable: health / unload */

static qzi_status qzen_health(void *context, qzi_health *out,
                              char *error, size_t error_cap)
{
    (void)error; (void)error_cap;
    qzen_state *s = (qzen_state *)context;
    if (!s || !out) return QZI_ERR_INVALID_ARGUMENT;
    out->device_id = s->device_id;
    out->reference_backend = 0;
    /* Device-wide VRAM, the same numbers nvidia-smi reports. The engine keeps
     * a pool whose release threshold may be well below the GPU total, so this
     * is what an application needs to size its canvas / pick a profile. A
     * failed query leaves the ABI layer's -1 ("unknown") in place. */
    {
        uint64_t free_bytes = 0, total_bytes = 0;
        if (qzen_gpu_device_memory(&free_bytes, &total_bytes) && total_bytes) {
            if (free_bytes > (uint64_t)INT64_MAX) free_bytes = (uint64_t)INT64_MAX;
            if (total_bytes > (uint64_t)INT64_MAX) total_bytes = (uint64_t)INT64_MAX;
            out->free_vram_mib = (int64_t)(free_bytes >> 20);
            out->total_vram_mib = (int64_t)(total_bytes >> 20);
        }
    }
    /* The ABI layer fills resident_model, served, busy and uptime. The
     * backend only needs to declare that this is NOT the noise reference. */
    return QZI_OK;
}

/* Sixth additive ABI v1 slot: apply a resolved (non-AUTO) low-VRAM profile.
 * The control layer resolves AUTO and validates the range before this call.
 * The encode cap is stored for the next request; the pool threshold is pushed
 * into an env switch that qzen_gpu_create() reads when the NEXT device context
 * is built. Contexts already live keep their threshold (the caller should set
 * the profile before the first generation, which is what config/env does). */
static qzi_status qzen_set_memory_profile(void *context,
                                          qzi_memory_profile profile,
                                          char *error, size_t error_cap)
{
    (void)error; (void)error_cap;
    qzen_state *s = (qzen_state *)context;
    if (!s || profile < QZI_MEMORY_HIGH || profile > QZI_MEMORY_LOWEST)
        return QZI_ERR_INVALID_ARGUMENT;

    int64_t total = -1, free = -1;
    uint64_t free_bytes = 0, total_bytes = 0;
    if (qzen_gpu_device_memory(&free_bytes, &total_bytes) && total_bytes) {
        total = (int64_t)(total_bytes >> 20);
        free = (int64_t)(free_bytes >> 20);
    }
    qzi_memory_plan plan;
    qzi_fill_memory_plan(profile, total, free, &plan);
    s->memory_profile = profile;
    s->pool_release_mib = plan.pool_release_mib;
    s->reference_encode_cap = (uint32_t)plan.reference_encode_cap;

    /* Update the pool release threshold immediately on the active CUDA default
     * mempool AND force-update the env switch for future contexts so runtime
     * profile switches take effect immediately rather than being ignored. */
    char value[32];
    snprintf(value, sizeof(value), "%d", s->pool_release_mib);
    set_env_force("QZEN_GPU_POOL_RELEASE_MIB", value);
    if (s->pool_release_mib > 0) {
        qzen_gpu_set_pool_release_threshold(
            NULL, (uint64_t)s->pool_release_mib << 20);
    }
    return QZI_OK;
}

static qzi_status qzen_unload(void *context, char *error, size_t error_cap)
{
    (void)error; (void)error_cap;
    qzen_state *s = (qzen_state *)context;
    if (!s) return QZI_ERR_INVALID_ARGUMENT;
    /* Release re-creatable state; never the DiT, which costs minutes. */
    if (s->vision) { qzen_qwen21_vision_close(s->vision); s->vision = NULL; }
    if (s->text) { qzen_qwen21_text_close(s->text); s->text = NULL; }
    free(s->uncond);
    s->uncond = NULL;
    s->uncond_tokens = 0;
    if (s->zpipe && s->z_text_resident) {
        qzen_zpipe_release_text(s->zpipe);
        s->z_text_resident = 0;
    }
    if (s->z_vae_model) {
        qzen_zvae_free(s->z_vae_model);
        s->z_vae_model = NULL;
        s->z_vae_loaded[0] = '\0';
    }
    return QZI_OK;
}

static void qzen_release_image(void *context, qzi_image *image)
{
    (void)context;
    if (!image || !image->data) return;
    free((void *)image->data);
    image->data = NULL;
    image->size = 0;
    image->token = 0;
}

static const qzi_backend qzen_vtable = {
    QZI_ABI_VERSION,
    "QwenZImageNative",
    qzen_init,
    qzen_shutdown,
    qzen_generate_qwen21,
    qzen_generate_zimage,
    qzen_health,
    qzen_unload,
    qzen_release_image,
    /* Additive ABI v1 slots: MUST stay last and in this order so older vtable
     * initialisers keep every existing offset. */
    qzen_generate_qwen21_edit,
    qzen_generate_zimage_control,
    qzen_generate_qwen21_edit_ex,
    qzen_generate_zimage_inpaint,
    qzen_generate_qwen21_identity_ref,
    qzen_set_memory_profile,
    qzen_generate_zimage_lora,
    qzen_generate_zimage_control_lora,
    qzen_generate_zimage_inpaint_lora,
    qzen_generate_qwen21_control
};

const qzi_backend *qzi_real_backend(void)
{
    return &qzen_vtable;
}
