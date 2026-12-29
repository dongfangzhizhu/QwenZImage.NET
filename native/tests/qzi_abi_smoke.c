/* Native ABI smoke test: no GPU, no weights, no external dependencies.
 * Run by ctest (see native/CMakeLists.txt) and by the CI workflow.
 *
 * With the deterministic reference backend it exercises the whole contract,
 * including byte-identical generation and buffer ownership. With the real
 * C/CUDA backend (QZI_WITH_CUDA_ENGINE=ON) there are no model weights in CI,
 * so it only checks the parts that never touch the device: ABI layout, engine
 * creation, argument validation and the backend flag. Generation with real
 * weights is exercised by the WebUI / Sample instead.
 */

/* setenv/unsetenv need the POSIX feature macro before any system header. */
#if !defined(_WIN32) && !defined(_POSIX_C_SOURCE)
#define _POSIX_C_SOURCE 200809L
#endif

#include "qzi.h"
#include "qzi_backend.h"
#include "qzi_env.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#endif

static int failures = 0;

#define CHECK(cond, label) do {                                        \
    if (!(cond)) {                                                     \
        fprintf(stderr, "FAIL: %s (line %d)\n", label, __LINE__);     \
        failures++;                                                    \
    }                                                                  \
} while (0)

static int is_png(const qzi_image *image)
{
    static const unsigned char sig[8] = {137, 80, 78, 71, 13, 10, 26, 10};
    return image->size > 33 && memcmp(image->data, sig, 8) == 0;
}

static int model_load_seen = 0;
static int image_encode_seen = 0;

static void on_progress(const char *phase, int32_t completed, int32_t total,
                        double elapsed, void *user)
{
    (void)completed; (void)total; (void)elapsed; (void)user;
    if (phase && strcmp(phase, "model load") == 0) model_load_seen++;
    if (phase && strcmp(phase, "image encode") == 0) image_encode_seen++;
}

/* LoRA validation is duplicated in qzi.c, the managed RequestValidator and
 * the real backend. These cases run before the vtable is called, so they are
 * valid on both backends (no model weights needed). Returns the number of
 * rejected requests issued, so main() can assert the health counters. */
static int check_lora_validation(qzi_engine *engine,
                                 const qzi_qwen21_request *base,
                                 char *error, size_t error_cap)
{
    char long_name[QZI_LORA_NAME_MAX + 2];
    qzi_image image;
    int index, rejected = 0;
    struct {
        const char *lora;
        float scale;
    } cases[] = {
        {"../escape.safetensors", 1.0f},
        {"C:escape.safetensors", 1.0f},
        {"a\\b.safetensors", 1.0f},
        {NULL, 1.0f},                 /* filled with long_name below */
        {NULL, 2.0f},                 /* scale without an adapter */
        {"a.safetensors", 5.0f},
        {"a.safetensors", -1.0f},
        {"a.safetensors", 0.01f},
        {"a.safetensors", 4.01f},
    };
    memset(&image, 0, sizeof(image));
    memset(long_name, 'a', sizeof(long_name) - 1);
    long_name[sizeof(long_name) - 1] = '\0';
    cases[3].lora = long_name;       /* QZI_LORA_NAME_MAX + 1 bytes */

    for (index = 0; index < (int)(sizeof(cases) / sizeof(cases[0])); index++) {
        qzi_qwen21_request r = *base;
        r.lora = cases[index].lora;
        r.lora_scale = cases[index].scale;
        if (qzi_generate_qwen21(engine, &r, NULL, &image, error,
                                error_cap) != QZI_ERR_INVALID_ARGUMENT) {
            fprintf(stderr, "FAIL: lora validation case %d (%s)\n",
                    index, error[0] ? error : "no error");
            failures++;
        }
        rejected++;
    }
    return rejected;
}

/* Image editing is an additive ABI v1 extension. These requests are rejected
 * in qzi.c before the vtable is called, so they run on both backends and on
 * CI without model weights. Returns the number of rejected requests. */
#define EXPECT_EDIT_INVALID(call, label) do {                          \
    if ((call) != QZI_ERR_INVALID_ARGUMENT) {                          \
        fprintf(stderr, "FAIL: edit validation %s (%s)\n", label,     \
                error[0] ? error : "no error");                        \
        failures++;                                                    \
    }                                                                  \
    rejected++;                                                        \
} while (0)

static int check_edit_validation(qzi_engine *engine,
                                 const qzi_qwen21_request *base,
                                 char *error, size_t error_cap)
{
    static uint8_t rgb[3 * 64 * 64];
    static uint8_t mask[64 * 64];
    qzi_qwen21_edit_request e;
    qzi_image image;
    int rejected = 0;

    memset(&image, 0, sizeof(image));
    memset(&e, 0, sizeof(e));
    e.base = *base;
    e.reference_rgb = rgb;
    e.reference_width = 64;
    e.reference_height = 64;
    e.strength = 0.5f;

    e.reference_rgb = NULL;
    EXPECT_EDIT_INVALID(qzi_generate_qwen21_edit(engine, &e, NULL, &image,
                                                 error, error_cap),
                        "reference_rgb required");
    e.reference_rgb = rgb;
    e.reference_width = 0;
    EXPECT_EDIT_INVALID(qzi_generate_qwen21_edit(engine, &e, NULL, &image,
                                                 error, error_cap),
                        "reference dimensions");
    e.reference_width = 64;
    e.strength = 2.0f;
    EXPECT_EDIT_INVALID(qzi_generate_qwen21_edit(engine, &e, NULL, &image,
                                                 error, error_cap),
                        "strength upper bound");
    e.strength = 0.01f;
    EXPECT_EDIT_INVALID(qzi_generate_qwen21_edit(engine, &e, NULL, &image,
                                                 error, error_cap),
                        "strength lower bound");
    e.strength = 0.5f;
    e.masking_strength = 0.5f;
    EXPECT_EDIT_INVALID(qzi_generate_qwen21_edit(engine, &e, NULL, &image,
                                                 error, error_cap),
                        "masking_strength requires mask");
    e.mask = mask;
    e.masking_strength = 2.0f;
    EXPECT_EDIT_INVALID(qzi_generate_qwen21_edit(engine, &e, NULL, &image,
                                                 error, error_cap),
                        "masking_strength bound");
    e.mask = NULL;
    e.masking_strength = 0.0f;
    e.flags = 1;
    EXPECT_EDIT_INVALID(qzi_generate_qwen21_edit(engine, &e, NULL, &image,
                                                 error, error_cap),
                        "reserved flags");
    e.flags = 0;
    e.base.width = 100;
    EXPECT_EDIT_INVALID(qzi_generate_qwen21_edit(engine, &e, NULL, &image,
                                                 error, error_cap),
                        "base canvas validation");
    e.base.width = 64;
    return rejected;
}

#undef EXPECT_EDIT_INVALID

/* With the deterministic backend the edit request must be observable in the
 * bytes: a different reference, a mask, or a different strength each change
 * the result. Three successful generations, called only for `reference`. */
static void check_edit_generation(qzi_engine *engine,
                                  const qzi_qwen21_request *base,
                                  char *error, size_t error_cap)
{
    static uint8_t rgb[3 * 64 * 64];
    static uint8_t mask[64 * 64];
    qzi_qwen21_edit_request e;
    qzi_image x, y, z;
    qzi_status status;

    memset(&x, 0, sizeof(x));
    memset(&y, 0, sizeof(y));
    memset(&z, 0, sizeof(z));
    memset(rgb, 0x11, sizeof(rgb));
    memset(mask, 0, sizeof(mask));
    memset(&e, 0, sizeof(e));
    e.base = *base;
    e.reference_rgb = rgb;
    e.reference_width = 64;
    e.reference_height = 64;
    e.strength = 0.5f;

    status = qzi_generate_qwen21_edit(engine, &e, NULL, &x, error, error_cap);
    CHECK(status == QZI_OK, "qwen21 edit generate");
    if (status != QZI_OK) fprintf(stderr, "  edit error: %s\n", error);
    CHECK(is_png(&x), "edit png signature");

    memset(rgb, 0xEE, sizeof(rgb));
    status = qzi_generate_qwen21_edit(engine, &e, NULL, &y, error, error_cap);
    CHECK(status == QZI_OK, "qwen21 edit different reference");
    CHECK(status != QZI_OK ||
          (x.size == y.size && memcmp(x.data, y.data, x.size) != 0),
          "reference image changes output bytes");

    memset(mask, 255, sizeof(mask) / 2);
    e.mask = mask;
    e.masking_strength = 0.5f;
    status = qzi_generate_qwen21_edit(engine, &e, NULL, &z, error, error_cap);
    CHECK(status == QZI_OK, "qwen21 edit with mask");
    CHECK(status != QZI_OK ||
          (y.size == z.size && memcmp(y.data, z.data, y.size) != 0),
          "mask changes output bytes");

    qzi_image_release(engine, &x);
    qzi_image_release(engine, &y);
    qzi_image_release(engine, &z);
}

/* Advanced Qwen-Image 2.1 editing is the THIRD additive ABI v1 extension:
 * Red Canvas outpainting, LanPaint model modes and RGBA output. Validation
 * happens in qzi.c before the vtable is called, so these cases also run on
 * the real CUDA build without weights. Returns the number of rejected calls. */
#define EXPECT_ADV_INVALID(call, label) do {                           \
    if ((call) != QZI_ERR_INVALID_ARGUMENT) {                          \
        fprintf(stderr, "FAIL: advanced edit validation %s (%s)\n",   \
                label, error[0] ? error : "no error");                 \
        failures++;                                                    \
    }                                                                  \
    rejected++;                                                        \
} while (0)

static int check_edit_ex_validation(qzi_engine *engine,
                                    const qzi_qwen21_request *base,
                                    char *error, size_t error_cap)
{
    static uint8_t rgb[3 * 64 * 64];
    static uint8_t mask[64 * 64];
    qzi_qwen21_edit_ex_request e;
    qzi_image image;
    int rejected = 0;

    memset(&image, 0, sizeof(image));
    memset(&e, 0, sizeof(e));
    memset(rgb, 0x22, sizeof(rgb));
    memset(mask, 255, sizeof(mask));
    e.base.base = *base;
    e.base.reference_rgb = rgb;
    e.base.reference_width = 64;
    e.base.reference_height = 64;
    e.base.strength = 0.5f;

    e.flags = 1;
    EXPECT_ADV_INVALID(qzi_generate_qwen21_edit_ex(engine, &e, NULL, &image,
                                                   error, error_cap),
                       "reserved flags");
    e.flags = 0;
    e.margin_top = 16;
    EXPECT_ADV_INVALID(qzi_generate_qwen21_edit_ex(engine, &e, NULL, &image,
                                                   error, error_cap),
                       "margin alignment");
    e.margin_top = 64;
    EXPECT_ADV_INVALID(qzi_generate_qwen21_edit_ex(engine, &e, NULL, &image,
                                                   error, error_cap),
                       "source rectangle too small");
    e.margin_top = 0;
    e.model_mode = 7;
    EXPECT_ADV_INVALID(qzi_generate_qwen21_edit_ex(engine, &e, NULL, &image,
                                                   error, error_cap),
                       "unknown model mode");
    e.model_mode = QZI_EDIT_MODE_LANPAINT_5;
    EXPECT_ADV_INVALID(qzi_generate_qwen21_edit_ex(engine, &e, NULL, &image,
                                                   error, error_cap),
                       "LanPaint requires mask");
    e.base.mask = mask;
    e.base.masking_strength = 1.0f;
    e.margin_left = 32;
    EXPECT_ADV_INVALID(qzi_generate_qwen21_edit_ex(engine, &e, NULL, &image,
                                                   error, error_cap),
                       "LanPaint and outpainting are exclusive");
    e.margin_left = 0;
    e.rgba = 2;
    EXPECT_ADV_INVALID(qzi_generate_qwen21_edit_ex(engine, &e, NULL, &image,
                                                   error, error_cap),
                       "rgba must be 0 or 1");
    return rejected;
}

#undef EXPECT_ADV_INVALID

/* The deterministic backend mixes every advanced knob into its PNG tag and
 * can emit colour type 6, so the whole path is observable without a GPU. */
static void check_edit_ex_generation(qzi_engine *engine,
                                     const qzi_qwen21_request *base,
                                     char *error, size_t error_cap)
{
    static uint8_t rgb[3 * 64 * 64];
    static uint8_t mask[64 * 64];
    qzi_qwen21_edit_ex_request e;
    qzi_image a, b, c, d;
    qzi_status status;

    memset(&a, 0, sizeof(a));
    memset(&b, 0, sizeof(b));
    memset(&c, 0, sizeof(c));
    memset(&d, 0, sizeof(d));
    memset(rgb, 0x44, sizeof(rgb));
    memset(mask, 255, sizeof(mask));
    memset(&e, 0, sizeof(e));
    e.base.base = *base;
    e.base.reference_rgb = rgb;
    e.base.reference_width = 64;
    e.base.reference_height = 64;
    e.base.strength = 0.5f;

    status = qzi_generate_qwen21_edit_ex(engine, &e, NULL, &a, error, error_cap);
    CHECK(status == QZI_OK, "advanced edit generate");
    if (status != QZI_OK) fprintf(stderr, "  adv edit error: %s\n", error);
    CHECK(is_png(&a), "advanced edit png signature");
    CHECK(a.data && a.size > 26 && a.data[25] == 2, "advanced edit RGB colour type");

    e.margin_top = 32;
    status = qzi_generate_qwen21_edit_ex(engine, &e, NULL, &b, error, error_cap);
    CHECK(status == QZI_OK, "outpainting generate");
    CHECK(status != QZI_OK ||
          (a.size == b.size && memcmp(a.data, b.data, a.size) != 0),
          "outpainting margins change output bytes");

    e.margin_top = 0;
    e.rgba = 1;
    status = qzi_generate_qwen21_edit_ex(engine, &e, NULL, &c, error, error_cap);
    CHECK(status == QZI_OK, "RGBA advanced edit generate");
    CHECK(is_png(&c), "RGBA png signature");
    CHECK(status == QZI_OK && c.data && c.size > 26 && c.data[25] == 6,
          "RGBA output uses PNG colour type 6");
    CHECK(status == QZI_OK && c.size > a.size, "RGBA output is larger than RGB");

    e.rgba = 0;
    e.model_mode = QZI_EDIT_MODE_LANPAINT_5;
    e.base.mask = mask;
    e.base.masking_strength = 1.0f;
    status = qzi_generate_qwen21_edit_ex(engine, &e, NULL, &d, error, error_cap);
    CHECK(status == QZI_OK, "LanPaint generate");
    CHECK(status != QZI_OK ||
          (a.size == d.size && memcmp(a.data, d.data, a.size) != 0),
          "LanPaint mode changes output bytes");

    qzi_image_release(engine, &a);
    qzi_image_release(engine, &b);
    qzi_image_release(engine, &c);
    qzi_image_release(engine, &d);
}

/* Z-Image ControlNet is the second additive ABI v1 extension. These requests
 * are rejected in qzi.c before the vtable is called, so they run on both
 * backends without model weights. Returns the number of rejected requests. */
#define EXPECT_CONTROL_INVALID(call, label) do {                       \
    if ((call) != QZI_ERR_INVALID_ARGUMENT) {                          \
        fprintf(stderr, "FAIL: control validation %s (%s)\n", label,  \
                error[0] ? error : "no error");                        \
        failures++;                                                    \
    }                                                                  \
    rejected++;                                                        \
} while (0)

static int check_control_validation(qzi_engine *engine,
                                    const qzi_zimage_request *base,
                                    char *error, size_t error_cap)
{
    static uint8_t rgb[3 * 64 * 64];
    static char long_type[64];
    qzi_zimage_control_request c;
    qzi_image image;
    int rejected = 0;

    memset(&image, 0, sizeof(image));
    memset(&c, 0, sizeof(c));
    memset(rgb, 0x22, sizeof(rgb));
    memset(long_type, 'x', sizeof(long_type) - 1);
    long_type[sizeof(long_type) - 1] = '\0';
    c.base = *base;
    c.control_rgb = rgb;
    c.control_width = 64;
    c.control_height = 64;
    c.control_type = "pose";
    c.control_scale = 0.0f;

    c.control_rgb = NULL;
    EXPECT_CONTROL_INVALID(qzi_generate_zimage_control(engine, &c, NULL, &image,
                                                       error, error_cap),
                           "control_rgb required");
    c.control_rgb = rgb;
    c.control_width = 0;
    EXPECT_CONTROL_INVALID(qzi_generate_zimage_control(engine, &c, NULL, &image,
                                                       error, error_cap),
                           "control dimensions");
    c.control_width = 4097;
    EXPECT_CONTROL_INVALID(qzi_generate_zimage_control(engine, &c, NULL, &image,
                                                       error, error_cap),
                           "control side bound");
    c.control_height = 4096;
    EXPECT_CONTROL_INVALID(qzi_generate_zimage_control(engine, &c, NULL, &image,
                                                       error, error_cap),
                           "control pixel budget");
    c.control_width = 64;
    c.control_height = 64;
    c.control_type = "hog";
    EXPECT_CONTROL_INVALID(qzi_generate_zimage_control(engine, &c, NULL, &image,
                                                       error, error_cap),
                           "unknown control type");
    c.control_type = long_type;
    EXPECT_CONTROL_INVALID(qzi_generate_zimage_control(engine, &c, NULL, &image,
                                                       error, error_cap),
                           "overlong control type");
    c.control_type = "pose";
    c.control_scale = 0.01f;
    EXPECT_CONTROL_INVALID(qzi_generate_zimage_control(engine, &c, NULL, &image,
                                                       error, error_cap),
                           "scale lower bound");
    c.control_scale = 2.1f;
    EXPECT_CONTROL_INVALID(qzi_generate_zimage_control(engine, &c, NULL, &image,
                                                       error, error_cap),
                           "scale upper bound");
    {
        /* NaN must be rejected, not coerced; build the bit pattern without a
         * compile-time division by zero (MSVC warns on 0.0f / 0.0f). */
        uint32_t nan_bits = 0x7fc00000u;
        float nan_value = 0.0f;
        memcpy(&nan_value, &nan_bits, sizeof(nan_value));
        c.control_scale = nan_value;
    }
    EXPECT_CONTROL_INVALID(qzi_generate_zimage_control(engine, &c, NULL, &image,
                                                       error, error_cap),
                           "non-finite scale");
    c.control_scale = 0.65f;
    c.flags = 1;
    EXPECT_CONTROL_INVALID(qzi_generate_zimage_control(engine, &c, NULL, &image,
                                                       error, error_cap),
                           "reserved flags");
    c.flags = 0;
    c.base.checkpoint = "svdq-fp4-r256";
    if (qzi_generate_zimage_control(engine, &c, NULL, &image, error,
                                    error_cap) != QZI_ERR_UNSUPPORTED) {
        fprintf(stderr, "FAIL: control base checkpoint validation (%s)\n",
                error[0] ? error : "no error");
        failures++;
    }
    rejected++;
    c.base.checkpoint = "bf16";
    return rejected;
}

#undef EXPECT_CONTROL_INVALID

/* With the deterministic backend a ControlNet request must be observable in
 * the bytes: it differs from plain t2i, and the control image / scale / type
 * each change the result. Case-insensitive types ("PoSe" vs "pose") must be
 * byte-identical because qzi.c canonicalises them. Six successful generations
 * (one plain + five control), called only for `reference`. */
static void check_control_generation(qzi_engine *engine,
                                     const qzi_zimage_request *base,
                                     char *error, size_t error_cap)
{
    static uint8_t rgb[3 * 64 * 64];
    qzi_zimage_control_request c;
    qzi_callbacks callbacks;
    qzi_image p, x, y, z, w, v;
    qzi_status status;

    memset(&p, 0, sizeof(p)); memset(&x, 0, sizeof(x));
    memset(&y, 0, sizeof(y)); memset(&z, 0, sizeof(z));
    memset(&w, 0, sizeof(w)); memset(&v, 0, sizeof(v));
    memset(&callbacks, 0, sizeof(callbacks));
    memset(rgb, 0x22, sizeof(rgb));
    memset(&c, 0, sizeof(c));
    c.base = *base;
    c.control_rgb = rgb;
    c.control_width = 64;
    c.control_height = 64;
    c.control_type = "pose";
    c.control_scale = 0.0f;   /* ABI default -> effective 0.65 */
    callbacks.progress = on_progress;

    status = qzi_generate_zimage(engine, base, NULL, &p, error, error_cap);
    CHECK(status == QZI_OK, "control baseline t2i generate");

    image_encode_seen = 0;
    model_load_seen = 0;
    status = qzi_generate_zimage_control(engine, &c, &callbacks, &x, error,
                                         error_cap);
    CHECK(status == QZI_OK, "zimage control generate");
    if (status != QZI_OK) fprintf(stderr, "  control error: %s\n", error);
    CHECK(is_png(&x), "control png signature");
    CHECK(status != QZI_OK ||
          (p.size == x.size && memcmp(p.data, x.data, p.size) != 0),
          "control differs from plain t2i");
    CHECK(image_encode_seen == 2, "control reports image encode phase");
    CHECK(model_load_seen == 1, "control pack switch emits model load phase");

    c.control_type = "PoSe";
    status = qzi_generate_zimage_control(engine, &c, NULL, &y, error, error_cap);
    CHECK(status == QZI_OK, "zimage control uppercase type");
    CHECK(status != QZI_OK ||
          (x.size == y.size && memcmp(x.data, y.data, x.size) == 0),
          "control type is case-insensitive");

    memset(rgb, 0x99, sizeof(rgb));
    c.control_type = "pose";
    status = qzi_generate_zimage_control(engine, &c, NULL, &z, error, error_cap);
    CHECK(status == QZI_OK, "zimage control different image");
    CHECK(status != QZI_OK ||
          (x.size == z.size && memcmp(x.data, z.data, x.size) != 0),
          "control image changes output bytes");

    c.control_scale = 1.25f;
    status = qzi_generate_zimage_control(engine, &c, NULL, &w, error, error_cap);
    CHECK(status == QZI_OK, "zimage control scale");
    CHECK(status != QZI_OK ||
          (z.size == w.size && memcmp(z.data, w.data, z.size) != 0),
          "control scale changes output bytes");

    c.control_type = "canny";
    status = qzi_generate_zimage_control(engine, &c, NULL, &v, error, error_cap);
    CHECK(status == QZI_OK, "zimage control type");
    CHECK(status != QZI_OK ||
          (w.size == v.size && memcmp(w.data, v.data, w.size) != 0),
          "control type changes output bytes");

    qzi_image_release(engine, &p);
    qzi_image_release(engine, &x);
    qzi_image_release(engine, &y);
    qzi_image_release(engine, &z);
    qzi_image_release(engine, &w);
    qzi_image_release(engine, &v);
}

/* Z-Image Union 2.x mask inpainting is the FOURTH additive ABI v1 extension.
 * The embedded ControlNet request is validated by the ordinary control rules,
 * then the mask plane is checked. All of this happens in qzi.c before the
 * vtable is called, so these cases run on both backends without weights.
 * Returns the number of rejected requests so main() can assert health. */
#define EXPECT_INPAINT_INVALID(call, label) do {                       \
    if ((call) != QZI_ERR_INVALID_ARGUMENT) {                          \
        fprintf(stderr, "FAIL: inpaint validation %s (%s)\n", label,  \
                error[0] ? error : "no error");                        \
        failures++;                                                    \
    }                                                                  \
    rejected++;                                                        \
} while (0)

static int check_inpaint_validation(qzi_engine *engine,
                                    const qzi_zimage_request *base,
                                    char *error, size_t error_cap)
{
    static uint8_t rgb[3 * 64 * 64];
    static uint8_t mask[64 * 64];
    qzi_zimage_inpaint_request p;
    qzi_image image;
    int rejected = 0;

    memset(&image, 0, sizeof(image));
    memset(&p, 0, sizeof(p));
    memset(rgb, 0x22, sizeof(rgb));
    memset(mask, 255, sizeof(mask));
    p.base.base = *base;
    p.base.control_rgb = rgb;
    p.base.control_width = 64;
    p.base.control_height = 64;
    p.base.control_type = "pose";
    p.base.control_scale = 0.65f;
    p.mask = mask;
    p.mask_width = 64;
    p.mask_height = 64;

    p.mask = NULL;
    EXPECT_INPAINT_INVALID(qzi_generate_zimage_inpaint(engine, &p, NULL, &image,
                                                       error, error_cap),
                           "mask is required");
    p.mask = mask;
    p.mask_width = 0;
    EXPECT_INPAINT_INVALID(qzi_generate_zimage_inpaint(engine, &p, NULL, &image,
                                                       error, error_cap),
                           "mask width");
    p.mask_width = 4097;
    EXPECT_INPAINT_INVALID(qzi_generate_zimage_inpaint(engine, &p, NULL, &image,
                                                       error, error_cap),
                           "mask side bound");
    p.mask_width = 4096;
    p.mask_height = 4096;
    EXPECT_INPAINT_INVALID(qzi_generate_zimage_inpaint(engine, &p, NULL, &image,
                                                       error, error_cap),
                           "mask pixel budget");
    p.mask_width = 64;
    p.mask_height = 64;
    p.flags = 1;
    EXPECT_INPAINT_INVALID(qzi_generate_zimage_inpaint(engine, &p, NULL, &image,
                                                       error, error_cap),
                           "reserved inpaint flags");
    p.flags = 0;
    p.base.flags = 1;
    EXPECT_INPAINT_INVALID(qzi_generate_zimage_inpaint(engine, &p, NULL, &image,
                                                       error, error_cap),
                           "reserved control flags");
    p.base.flags = 0;
    p.base.control_rgb = NULL;
    EXPECT_INPAINT_INVALID(qzi_generate_zimage_inpaint(engine, &p, NULL, &image,
                                                       error, error_cap),
                           "inherited control image validation");
    p.base.control_rgb = rgb;
    p.base.control_scale = 0.01f;
    EXPECT_INPAINT_INVALID(qzi_generate_zimage_inpaint(engine, &p, NULL, &image,
                                                       error, error_cap),
                           "inherited control scale validation");
    return rejected;
}

#undef EXPECT_INPAINT_INVALID

/* With the deterministic backend an inpaint request must be observable in the
 * bytes: it differs from its ControlNet twin, and the mask content / geometry
 * change the result while an identical request stays byte-identical. Five
 * successful generations (one plain control + four inpaint), reference only. */
static void check_inpaint_generation(qzi_engine *engine,
                                     const qzi_zimage_request *base,
                                     char *error, size_t error_cap)
{
    static uint8_t rgb[3 * 64 * 64];
    static uint8_t mask[64 * 64];
    qzi_zimage_control_request c;
    qzi_zimage_inpaint_request p;
    qzi_callbacks callbacks;
    qzi_image a, b, x, y, z;
    qzi_status status;

    memset(&a, 0, sizeof(a)); memset(&b, 0, sizeof(b));
    memset(&x, 0, sizeof(x)); memset(&y, 0, sizeof(y));
    memset(&z, 0, sizeof(z));
    memset(&callbacks, 0, sizeof(callbacks));
    memset(rgb, 0x22, sizeof(rgb));
    memset(mask, 255, sizeof(mask));
    memset(&c, 0, sizeof(c));
    memset(&p, 0, sizeof(p));
    c.base = *base;
    c.control_rgb = rgb;
    c.control_width = 64;
    c.control_height = 64;
    c.control_type = "pose";
    c.control_scale = 0.65f;
    p.base = c;
    p.mask = mask;
    p.mask_width = 64;
    p.mask_height = 64;
    callbacks.progress = on_progress;

    status = qzi_generate_zimage_control(engine, &c, NULL, &a, error, error_cap);
    CHECK(status == QZI_OK, "inpaint control baseline generate");

    image_encode_seen = 0;
    model_load_seen = 0;
    status = qzi_generate_zimage_inpaint(engine, &p, &callbacks, &b, error,
                                         error_cap);
    CHECK(status == QZI_OK, "zimage inpaint generate");
    if (status != QZI_OK) fprintf(stderr, "  inpaint error: %s\n", error);
    CHECK(is_png(&b), "inpaint png signature");
    CHECK(status != QZI_OK ||
          (a.size == b.size && memcmp(a.data, b.data, a.size) != 0),
          "inpaint differs from plain ControlNet");
    CHECK(image_encode_seen == 4,
          "inpaint reports two VAE encode stages");
    CHECK(model_load_seen == 0,
          "inpaint reuses the resident Union weights");

    memset(mask, 0, sizeof(mask));
    status = qzi_generate_zimage_inpaint(engine, &p, NULL, &x, error, error_cap);
    CHECK(status == QZI_OK, "inpaint keep-all mask generate");
    CHECK(status != QZI_OK ||
          (b.size == x.size && memcmp(b.data, x.data, b.size) != 0),
          "mask content changes output bytes");

    memset(mask, 255, sizeof(mask));
    p.mask_width = 32;
    p.mask_height = 32;
    status = qzi_generate_zimage_inpaint(engine, &p, NULL, &y, error, error_cap);
    CHECK(status == QZI_OK, "inpaint different mask geometry generate");
    CHECK(status != QZI_OK ||
          (b.size == y.size && memcmp(b.data, y.data, b.size) != 0),
          "mask geometry changes output bytes");

    p.mask_width = 64;
    p.mask_height = 64;
    status = qzi_generate_zimage_inpaint(engine, &p, NULL, &z, error, error_cap);
    CHECK(status == QZI_OK, "identical inpaint generate");
    CHECK(status != QZI_OK ||
          (b.size == z.size && memcmp(b.data, z.data, b.size) == 0),
          "identical inpaint request is byte-identical");

    qzi_image_release(engine, &a);
    qzi_image_release(engine, &b);
    qzi_image_release(engine, &x);
    qzi_image_release(engine, &y);
    qzi_image_release(engine, &z);
}

/* Qwen-Image identity references are the FIFTH additive ABI v1 extension
 * (Wan2GP image_refs). Validation runs in qzi.c before any backend call, so
 * all cases work on the real CUDA build without weights. */
#define EXPECT_IDREF_INVALID(call, label) do {                         \
    if ((call) != QZI_ERR_INVALID_ARGUMENT) {                          \
        fprintf(stderr, "FAIL: identity-ref validation %s (%s)\n",    \
                label, error[0] ? error : "no error");                 \
        failures++;                                                    \
    }                                                                  \
    rejected++;                                                        \
} while (0)

static int check_identity_ref_validation(qzi_engine *engine,
                                         const qzi_qwen21_request *base,
                                         char *error, size_t error_cap)
{
    static uint8_t rgb[3 * 64 * 64];
    static uint32_t widths[QZI_MAX_IDENTITY_REFS + 1];
    static uint32_t heights[QZI_MAX_IDENTITY_REFS + 1];
    static const uint8_t *pointers[QZI_MAX_IDENTITY_REFS + 1];
    qzi_qwen21_identity_ref_request r;
    qzi_image image;
    int i, rejected = 0;

    memset(&image, 0, sizeof(image));
    memset(rgb, 0x55, sizeof(rgb));
    for (i = 0; i <= (int)QZI_MAX_IDENTITY_REFS; i++) {
        pointers[i] = rgb;
        widths[i] = 64;
        heights[i] = 64;
    }
    memset(&r, 0, sizeof(r));
    r.base = *base;
    r.reference_rgb = pointers;
    r.reference_widths = widths;
    r.reference_heights = heights;
    r.reference_count = 1;
    r.identity_ref_weight = 70.0f;
    r.reference_encode_max_side = 768u;

    r.reference_count = 0;
    EXPECT_IDREF_INVALID(qzi_generate_qwen21_identity_ref(engine, &r, NULL,
                             &image, error, error_cap), "zero references");
    r.reference_count = QZI_MAX_IDENTITY_REFS + 1;
    EXPECT_IDREF_INVALID(qzi_generate_qwen21_identity_ref(engine, &r, NULL,
                             &image, error, error_cap), "too many references");
    r.reference_count = 1;

    r.reference_rgb = NULL;
    EXPECT_IDREF_INVALID(qzi_generate_qwen21_identity_ref(engine, &r, NULL,
                             &image, error, error_cap), "rgb array required");
    r.reference_rgb = pointers;
    r.reference_widths = NULL;
    EXPECT_IDREF_INVALID(qzi_generate_qwen21_identity_ref(engine, &r, NULL,
                             &image, error, error_cap), "width array required");
    r.reference_widths = widths;
    r.reference_heights = NULL;
    EXPECT_IDREF_INVALID(qzi_generate_qwen21_identity_ref(engine, &r, NULL,
                             &image, error, error_cap), "height array required");
    r.reference_heights = heights;

    pointers[0] = NULL;
    EXPECT_IDREF_INVALID(qzi_generate_qwen21_identity_ref(engine, &r, NULL,
                             &image, error, error_cap), "null reference buffer");
    pointers[0] = rgb;
    widths[0] = 0;
    EXPECT_IDREF_INVALID(qzi_generate_qwen21_identity_ref(engine, &r, NULL,
                             &image, error, error_cap), "zero reference width");
    widths[0] = 64;
    widths[0] = 4097;
    EXPECT_IDREF_INVALID(qzi_generate_qwen21_identity_ref(engine, &r, NULL,
                             &image, error, error_cap), "reference side bound");
    widths[0] = 4096;
    heights[0] = 4096;
    EXPECT_IDREF_INVALID(qzi_generate_qwen21_identity_ref(engine, &r, NULL,
                             &image, error, error_cap), "reference pixel budget");
    widths[0] = 64;
    heights[0] = 64;

    r.identity_ref_weight = 19.0f;
    EXPECT_IDREF_INVALID(qzi_generate_qwen21_identity_ref(engine, &r, NULL,
                             &image, error, error_cap), "weight lower bound");
    r.identity_ref_weight = 101.0f;
    EXPECT_IDREF_INVALID(qzi_generate_qwen21_identity_ref(engine, &r, NULL,
                             &image, error, error_cap), "weight upper bound");
    {
        uint32_t nan_bits = 0x7fc00000u;
        memcpy(&r.identity_ref_weight, &nan_bits, sizeof(nan_bits));
    }
    EXPECT_IDREF_INVALID(qzi_generate_qwen21_identity_ref(engine, &r, NULL,
                             &image, error, error_cap), "non-finite weight");
    r.identity_ref_weight = 70.0f;

    r.reference_encode_max_side = 15u;
    EXPECT_IDREF_INVALID(qzi_generate_qwen21_identity_ref(engine, &r, NULL,
                             &image, error, error_cap), "encode cap lower bound");
    r.reference_encode_max_side = 17u;
    EXPECT_IDREF_INVALID(qzi_generate_qwen21_identity_ref(engine, &r, NULL,
                             &image, error, error_cap), "encode cap alignment");
    r.reference_encode_max_side = 2064u;
    EXPECT_IDREF_INVALID(qzi_generate_qwen21_identity_ref(engine, &r, NULL,
                             &image, error, error_cap), "encode cap upper bound");
    r.reference_encode_max_side = 768u;

    r.flags = 1;
    EXPECT_IDREF_INVALID(qzi_generate_qwen21_identity_ref(engine, &r, NULL,
                             &image, error, error_cap), "reserved flags");
    r.flags = 0;
    r.base.width = 100;
    EXPECT_IDREF_INVALID(qzi_generate_qwen21_identity_ref(engine, &r, NULL,
                             &image, error, error_cap), "embedded base validation");
    r.base.width = 64;
    return rejected;
}

#undef EXPECT_IDREF_INVALID

/* The deterministic backend hashes every reference buffer, the count, weight
 * and encode cap into its PNG tag and reports one VAE encode phase per image.
 * Five successful generations, reference backend only. */
static void check_identity_ref_generation(qzi_engine *engine,
                                          const qzi_qwen21_request *base,
                                          char *error, size_t error_cap)
{
    static uint8_t first[3 * 64 * 64];
    static uint8_t second[3 * 64 * 64];
    static const uint8_t *references[2];
    static uint32_t widths[2] = {64, 64};
    static uint32_t heights[2] = {64, 64};
    qzi_qwen21_identity_ref_request r;
    qzi_callbacks callbacks;
    qzi_image a, b, c, d, e, f;
    qzi_status status;

    memset(&a, 0, sizeof(a)); memset(&b, 0, sizeof(b));
    memset(&c, 0, sizeof(c)); memset(&d, 0, sizeof(d));
    memset(&e, 0, sizeof(e)); memset(&f, 0, sizeof(f));
    memset(&callbacks, 0, sizeof(callbacks));
    memset(&r, 0, sizeof(r));
    memset(first, 0x31, sizeof(first));
    memset(second, 0x82, sizeof(second));
    references[0] = first;
    references[1] = second;
    r.base = *base;
    r.reference_rgb = references;
    r.reference_widths = widths;
    r.reference_heights = heights;
    r.reference_count = 2;
    r.identity_ref_weight = 70.0f;
    r.reference_encode_max_side = 768u;
    callbacks.progress = on_progress;

    image_encode_seen = 0;
    status = qzi_generate_qwen21_identity_ref(engine, &r, &callbacks, &a,
                                              error, error_cap);
    CHECK(status == QZI_OK, "identity-ref generate");
    if (status != QZI_OK) fprintf(stderr, "  identity-ref error: %s\n", error);
    CHECK(is_png(&a), "identity-ref png signature");
    /* Each VAE-encode stage emits a start and an end progress event. */
    CHECK(image_encode_seen == 4, "one encode stage per reference");

    memset(second, 0xE4, sizeof(second));
    status = qzi_generate_qwen21_identity_ref(engine, &r, NULL, &b, error,
                                              error_cap);
    CHECK(status == QZI_OK, "identity-ref different reference");
    CHECK(status != QZI_OK ||
          (a.size == b.size && memcmp(a.data, b.data, a.size) != 0),
          "reference content changes output bytes");

    memset(second, 0x82, sizeof(second));
    r.identity_ref_weight = 90.0f;
    status = qzi_generate_qwen21_identity_ref(engine, &r, NULL, &c, error,
                                              error_cap);
    CHECK(status == QZI_OK, "identity-ref weight generate");
    CHECK(status != QZI_OK ||
          (a.size == c.size && memcmp(a.data, c.data, a.size) != 0),
          "identity weight changes output bytes");

    r.identity_ref_weight = 70.0f;
    r.reference_encode_max_side = 512u;
    status = qzi_generate_qwen21_identity_ref(engine, &r, NULL, &d, error,
                                              error_cap);
    CHECK(status == QZI_OK, "identity-ref encode cap generate");
    CHECK(status != QZI_OK ||
          (a.size == d.size && memcmp(a.data, d.data, a.size) != 0),
          "encode cap changes output bytes");

    r.reference_encode_max_side = 768u;
    status = qzi_generate_qwen21_identity_ref(engine, &r, NULL, &e, error,
                                              error_cap);
    CHECK(status == QZI_OK, "identity-ref repeat generate");
    CHECK(status != QZI_OK ||
          (a.size == e.size && memcmp(a.data, e.data, a.size) == 0),
          "identical identity-ref request is byte-identical");

    r.reference_count = 1;
    status = qzi_generate_qwen21_identity_ref(engine, &r, NULL, &f, error,
                                              error_cap);
    CHECK(status == QZI_OK, "identity-ref single reference generate");
    CHECK(status != QZI_OK ||
          (a.size == f.size && memcmp(a.data, f.data, a.size) != 0),
          "reference count changes output bytes");

    qzi_image_release(engine, &a);
    qzi_image_release(engine, &b);
    qzi_image_release(engine, &c);
    qzi_image_release(engine, &d);
    qzi_image_release(engine, &e);
    qzi_image_release(engine, &f);
}

/* SIXTH additive ABI v1 increment: low-VRAM memory profile. Validation of the
 * public enum, deterministic plan resolution, VRAM health plumbing, and a
 * legacy backend (no slot) answering UNSUPPORTED are all checked here. This is
 * control-plane only: it must NOT consume a served slot or change image bytes. */
static int check_memory_profile(qzi_engine *engine, int is_reference,
                                char *error, size_t error_cap)
{
    qzi_memory_plan plan;

    /* Out-of-range profiles are rejected with INVALID_ARGUMENT. */
    CHECK(qzi_engine_set_memory_profile(engine, (qzi_memory_profile)5,
                                        error, error_cap) == QZI_ERR_INVALID_ARGUMENT,
          "profile 5 rejected");
    CHECK(qzi_engine_set_memory_profile(engine, (qzi_memory_profile)-1,
                                        error, error_cap) == QZI_ERR_INVALID_ARGUMENT,
          "profile -1 rejected");

    /* Initial plan: AUTO resolves from the device's reported total VRAM using
     * the documented cut points (20480/12288/8192 MiB). The reference backend
     * reports a fixed 16 GiB; the real backend reports the live GPU, so compute
     * the expected profile from whatever total it gave us. Concrete profiles
     * then pass through and tighten the two budgets in a fixed order. */
    CHECK(qzi_engine_memory_plan(engine, &plan, error, error_cap) == QZI_OK,
          "memory plan query");
    CHECK(plan.flags == 0, "memory plan flags zero");
    if (is_reference) {
        CHECK(plan.total_vram_mib == 16384, "reference backend synthetic VRAM");
    } else {
        CHECK(plan.total_vram_mib > 0, "real backend reports total VRAM");
        CHECK(plan.free_vram_mib >= 0, "real backend reports free VRAM");
    }
    {
        int64_t total = plan.total_vram_mib;
        int expected = total >= 20480 ? QZI_MEMORY_HIGH
                     : total >= 12288 ? QZI_MEMORY_BALANCED
                     : total >= 8192  ? QZI_MEMORY_LOW
                                      : QZI_MEMORY_LOWEST;
        CHECK(plan.profile == expected, "AUTO resolves from reported VRAM");
        /* Concrete budgets must agree with the resolved profile. */
        int exp_pool = expected == QZI_MEMORY_HIGH ? 24576
                     : expected == QZI_MEMORY_LOW ? 1024
                     : expected == QZI_MEMORY_LOWEST ? 256 : 4096;
        int exp_cap = (expected == QZI_MEMORY_LOW || expected == QZI_MEMORY_LOWEST)
                    ? (expected == QZI_MEMORY_LOW ? 512 : 384) : 768;
        CHECK(plan.pool_release_mib == exp_pool, "AUTO pool threshold matches profile");
        CHECK(plan.reference_encode_cap == exp_cap, "AUTO encode cap matches profile");
    }

    CHECK(qzi_engine_set_memory_profile(engine, QZI_MEMORY_HIGH,
                                        error, error_cap) == QZI_OK,
          "set high profile");
    CHECK(qzi_engine_memory_plan(engine, &plan, error, error_cap) == QZI_OK,
          "high plan query");
    CHECK(plan.profile == QZI_MEMORY_HIGH, "high profile passes through");
    CHECK(plan.pool_release_mib == 24576, "high pool threshold 24 GiB");
    CHECK(plan.reference_encode_cap == 768, "high encode cap");

    CHECK(qzi_engine_set_memory_profile(engine, QZI_MEMORY_LOWEST,
                                        error, error_cap) == QZI_OK,
          "set lowest profile");
    CHECK(qzi_engine_memory_plan(engine, &plan, error, error_cap) == QZI_OK,
          "lowest plan query");
    CHECK(plan.profile == QZI_MEMORY_LOWEST, "lowest profile passes through");
    CHECK(plan.pool_release_mib == 256, "lowest pool threshold");
    CHECK(plan.reference_encode_cap == 384, "lowest encode cap");

    /* AUTO after a concrete set re-resolves from live VRAM, not from the last
     * concrete value. */
    CHECK(qzi_engine_set_memory_profile(engine, QZI_MEMORY_AUTO,
                                        error, error_cap) == QZI_OK,
          "set auto profile");
    CHECK(qzi_engine_memory_plan(engine, &plan, error, error_cap) == QZI_OK,
          "auto plan query");
    {
        int64_t total = plan.total_vram_mib;
        int expected = total >= 20480 ? QZI_MEMORY_HIGH
                     : total >= 12288 ? QZI_MEMORY_BALANCED
                     : total >= 8192  ? QZI_MEMORY_LOW
                                      : QZI_MEMORY_LOWEST;
        CHECK(plan.profile == expected, "auto re-resolves from VRAM, not last concrete");
    }

    return 0;
}

/* Z-Image LoRA is the SEVENTH additive ABI v1 increment. All of these are
 * rejected in qzi.c before the vtable is called, so they run on both backends
 * without model weights. Returns the number of rejected requests. */
static int check_zimage_lora_validation(qzi_engine *engine,
                                        const qzi_zimage_request *base,
                                        char *error, size_t error_cap)
{
    char long_name[QZI_LORA_NAME_MAX + 2];
    qzi_zimage_lora_request r;
    qzi_image image;
    int index, rejected = 0;
    struct {
        const char *lora;
        float scale;
    } cases[] = {
        {"../escape.safetensors", 1.0f},
        {"C:escape.safetensors", 1.0f},
        {"a\\b.safetensors", 1.0f},
        {NULL, 1.0f},                 /* filled with long_name below */
        {NULL, 2.0f},                 /* scale without an adapter */
        {"a.safetensors", 5.0f},
        {"a.safetensors", -1.0f},
        {"a.safetensors", 0.01f},
        {"a.safetensors", 4.01f},
    };

    memset(&image, 0, sizeof(image));
    memset(long_name, 'a', sizeof(long_name) - 1);
    long_name[sizeof(long_name) - 1] = '\0';
    cases[3].lora = long_name;       /* QZI_LORA_NAME_MAX + 1 bytes */

    for (index = 0; index < (int)(sizeof(cases) / sizeof(cases[0])); index++) {
        memset(&r, 0, sizeof(r));
        r.base = *base;
        r.lora = cases[index].lora;
        r.lora_scale = cases[index].scale;
        if (qzi_generate_zimage_lora(engine, &r, NULL, &image, error,
                                     error_cap) != QZI_ERR_INVALID_ARGUMENT) {
            fprintf(stderr, "FAIL: zimage lora validation case %d (%s)\n",
                    index, error[0] ? error : "no error");
            failures++;
        }
        rejected++;
    }

    /* Reserved flags and a NULL request are rejected before the adapter name
     * is even looked at. */
    memset(&r, 0, sizeof(r));
    r.base = *base;
    r.lora = "nf2-dedistill-lora.safetensors";
    r.lora_scale = 1.0f;
    r.flags = 1;
    if (qzi_generate_zimage_lora(engine, &r, NULL, &image, error,
                                 error_cap) != QZI_ERR_INVALID_ARGUMENT) {
        fprintf(stderr, "FAIL: zimage lora reserved flags (%s)\n",
                error[0] ? error : "no error");
        failures++;
    }
    rejected++;
    if (qzi_generate_zimage_lora(engine, NULL, NULL, &image, error,
                                 error_cap) != QZI_ERR_INVALID_ARGUMENT) {
        fprintf(stderr, "FAIL: zimage lora NULL request (%s)\n",
                error[0] ? error : "no error");
        failures++;
    }
    rejected++;
    return rejected;
}

/* With the deterministic backend a Z-Image LoRA request must be observable in
 * the bytes: the adapter name and its strength each change the output, while
 * dropping the adapter restores the byte-identical plain t2i baseline. Five
 * successful generations, called only for `reference`. */
static void check_zimage_lora_generation(qzi_engine *engine,
                                         const qzi_zimage_request *base,
                                         char *error, size_t error_cap)
{
    qzi_zimage_lora_request r;
    qzi_callbacks callbacks;
    qzi_image p, x, y, z, w;
    qzi_status status;

    memset(&p, 0, sizeof(p)); memset(&x, 0, sizeof(x));
    memset(&y, 0, sizeof(y)); memset(&z, 0, sizeof(z));
    memset(&w, 0, sizeof(w));
    memset(&callbacks, 0, sizeof(callbacks));
    memset(&r, 0, sizeof(r));
    r.base = *base;
    callbacks.progress = on_progress;

    status = qzi_generate_zimage(engine, base, NULL, &p, error, error_cap);
    CHECK(status == QZI_OK, "zimage lora baseline t2i generate");

    r.lora = "nf2-dedistill-lora.safetensors";
    r.lora_scale = 0.0f;   /* ABI default -> effective 1.0 */
    model_load_seen = 0;
    status = qzi_generate_zimage_lora(engine, &r, &callbacks, &x, error,
                                      error_cap);
    CHECK(status == QZI_OK, "zimage lora generate");
    if (status != QZI_OK) fprintf(stderr, "  zimage lora error: %s\n", error);
    CHECK(is_png(&x), "zimage lora png signature");
    CHECK(x.width == 64 && x.height == 64, "zimage lora dimensions");
    CHECK(status != QZI_OK ||
          (p.size == x.size && memcmp(p.data, x.data, p.size) != 0),
          "zimage lora changes output bytes");
    CHECK(model_load_seen == 1, "zimage adapter switch emits model load phase");

    r.lora_scale = 2.0f;
    model_load_seen = 0;
    status = qzi_generate_zimage_lora(engine, &r, &callbacks, &y, error,
                                      error_cap);
    CHECK(status == QZI_OK, "zimage lora scale generate");
    CHECK(status != QZI_OK ||
          (x.size == y.size && memcmp(x.data, y.data, x.size) != 0),
          "zimage lora_scale changes output bytes");
    CHECK(model_load_seen == 1, "zimage scale change emits model load phase");

    r.lora = "other-adapter.safetensors";
    r.lora_scale = 1.0f;
    status = qzi_generate_zimage_lora(engine, &r, &callbacks, &z, error,
                                      error_cap);
    CHECK(status == QZI_OK, "zimage lora name generate");
    CHECK(status != QZI_OK ||
          (x.size == z.size && memcmp(x.data, z.data, x.size) != 0),
          "zimage adapter name changes output bytes");

    /* Dropping the adapter returns the historical plain t2i bytes. */
    r.lora = NULL;
    r.lora_scale = 0.0f;
    model_load_seen = 0;
    status = qzi_generate_zimage_lora(engine, &r, NULL, &w, error, error_cap);
    CHECK(status == QZI_OK, "zimage lora cleared generate");
    CHECK(status != QZI_OK ||
          (p.size == w.size && memcmp(p.data, w.data, p.size) == 0),
          "clearing the adapter restores plain t2i bytes");

    qzi_image_release(engine, &p);
    qzi_image_release(engine, &x);
    qzi_image_release(engine, &y);
    qzi_image_release(engine, &z);
    qzi_image_release(engine, &w);
}

/* Z-Image ControlNet / inpaint + LoRA is the EIGHTH additive ABI v1 increment.
 * The embedded ControlNet / inpaint request is validated first, then the same
 * adapter rules as the seventh increment apply. All of these are rejected in
 * qzi.c before the vtable is called, so they run on both backends without
 * model weights. Returns the number of rejected requests. */
static int check_zimage_lora_control_validation(qzi_engine *engine,
                                                const qzi_zimage_request *base,
                                                char *error, size_t error_cap)
{
    static uint8_t rgb[3 * 64 * 64];
    static uint8_t mask[64 * 64];
    static char long_name[QZI_LORA_NAME_MAX + 2];
    qzi_zimage_control_request c;
    qzi_zimage_inpaint_request p;
    qzi_zimage_control_lora_request cl;
    qzi_zimage_inpaint_lora_request pl;
    qzi_image image;
    int rejected = 0;

    memset(&image, 0, sizeof(image));
    memset(rgb, 0x22, sizeof(rgb));
    memset(mask, 255, sizeof(mask));
    memset(long_name, 'a', sizeof(long_name) - 1);
    long_name[sizeof(long_name) - 1] = '\0';
    memset(&c, 0, sizeof(c));
    c.base = *base;
    c.control_rgb = rgb;
    c.control_width = 64;
    c.control_height = 64;
    c.control_type = "pose";
    c.control_scale = 0.65f;
    memset(&p, 0, sizeof(p));
    p.base = c;
    p.mask = mask;
    p.mask_width = 64;
    p.mask_height = 64;

#define EXPECT_LORA_CONTROL_INVALID(call, label) do {                  \
    if ((call) != QZI_ERR_INVALID_ARGUMENT) {                          \
        fprintf(stderr, "FAIL: control-lora validation %s (%s)\n",     \
                label, error[0] ? error : "no error");                 \
        failures++;                                                    \
    }                                                                  \
    rejected++;                                                        \
} while (0)

    /* ---- control + LoRA ---- */
    memset(&cl, 0, sizeof(cl));
    cl.base = c;
    cl.lora = "nf2-dedistill-lora.safetensors";
    cl.lora_scale = 1.0f;

    cl.lora = "../escape.safetensors";
    EXPECT_LORA_CONTROL_INVALID(
        qzi_generate_zimage_control_lora(engine, &cl, NULL, &image, error, error_cap),
        "control lora path escape");
    cl.lora = "a\\b.safetensors";
    EXPECT_LORA_CONTROL_INVALID(
        qzi_generate_zimage_control_lora(engine, &cl, NULL, &image, error, error_cap),
        "control lora backslash");
    cl.lora = long_name;
    EXPECT_LORA_CONTROL_INVALID(
        qzi_generate_zimage_control_lora(engine, &cl, NULL, &image, error, error_cap),
        "control lora overlong name");
    cl.lora = NULL;
    cl.lora_scale = 2.0f;
    EXPECT_LORA_CONTROL_INVALID(
        qzi_generate_zimage_control_lora(engine, &cl, NULL, &image, error, error_cap),
        "control lora scale without adapter");
    cl.lora = "a.safetensors";
    cl.lora_scale = 5.0f;
    EXPECT_LORA_CONTROL_INVALID(
        qzi_generate_zimage_control_lora(engine, &cl, NULL, &image, error, error_cap),
        "control lora scale upper bound");
    cl.lora_scale = 1.0f;
    cl.flags = 1;
    EXPECT_LORA_CONTROL_INVALID(
        qzi_generate_zimage_control_lora(engine, &cl, NULL, &image, error, error_cap),
        "control lora reserved flags");
    cl.flags = 0;
    cl.base.control_rgb = NULL;
    EXPECT_LORA_CONTROL_INVALID(
        qzi_generate_zimage_control_lora(engine, &cl, NULL, &image, error, error_cap),
        "control lora inherited control image");
    cl.base.control_rgb = rgb;
    cl.base.control_scale = 0.01f;
    EXPECT_LORA_CONTROL_INVALID(
        qzi_generate_zimage_control_lora(engine, &cl, NULL, &image, error, error_cap),
        "control lora inherited control scale");
    if (qzi_generate_zimage_control_lora(engine, NULL, NULL, &image, error,
                                         error_cap) != QZI_ERR_INVALID_ARGUMENT) {
        fprintf(stderr, "FAIL: control-lora validation NULL request (%s)\n",
                error[0] ? error : "no error");
        failures++;
    }
    rejected++;

    /* ---- inpaint + LoRA ---- */
    memset(&pl, 0, sizeof(pl));
    pl.base = p;
    pl.lora = "nf2-dedistill-lora.safetensors";
    pl.lora_scale = 1.0f;

    pl.lora = "../escape.safetensors";
    EXPECT_LORA_CONTROL_INVALID(
        qzi_generate_zimage_inpaint_lora(engine, &pl, NULL, &image, error, error_cap),
        "inpaint lora path escape");
    pl.lora = NULL;
    pl.lora_scale = 1.0f;
    EXPECT_LORA_CONTROL_INVALID(
        qzi_generate_zimage_inpaint_lora(engine, &pl, NULL, &image, error, error_cap),
        "inpaint lora scale without adapter");
    pl.lora = "a.safetensors";
    pl.lora_scale = 4.01f;
    EXPECT_LORA_CONTROL_INVALID(
        qzi_generate_zimage_inpaint_lora(engine, &pl, NULL, &image, error, error_cap),
        "inpaint lora scale upper bound");
    pl.lora_scale = 1.0f;
    pl.flags = 1;
    EXPECT_LORA_CONTROL_INVALID(
        qzi_generate_zimage_inpaint_lora(engine, &pl, NULL, &image, error, error_cap),
        "inpaint lora reserved flags");
    pl.flags = 0;
    pl.base.mask = NULL;
    EXPECT_LORA_CONTROL_INVALID(
        qzi_generate_zimage_inpaint_lora(engine, &pl, NULL, &image, error, error_cap),
        "inpaint lora inherited mask");
    pl.base.mask = mask;
    if (qzi_generate_zimage_inpaint_lora(engine, NULL, NULL, &image, error,
                                         error_cap) != QZI_ERR_INVALID_ARGUMENT) {
        fprintf(stderr, "FAIL: inpaint-lora validation NULL request (%s)\n",
                error[0] ? error : "no error");
        failures++;
    }
    rejected++;

#undef EXPECT_LORA_CONTROL_INVALID
    return rejected;
}

/* With the deterministic backend a combined ControlNet / inpaint + LoRA
 * request must be observable in the bytes: it differs from its no-adapter
 * twin, the adapter strength changes the result, repeating the same request is
 * byte-identical, and clearing the adapter restores the historical bytes. */
static void check_control_lora_generation(qzi_engine *engine,
                                          const qzi_zimage_request *base,
                                          char *error, size_t error_cap)
{
    static uint8_t rgb[3 * 64 * 64];
    qzi_zimage_control_request c;
    qzi_zimage_control_lora_request cl;
    qzi_callbacks callbacks;
    qzi_image p, x, y, z, w;
    qzi_status status;

    memset(&p, 0, sizeof(p)); memset(&x, 0, sizeof(x));
    memset(&y, 0, sizeof(y)); memset(&z, 0, sizeof(z));
    memset(&w, 0, sizeof(w));
    memset(&callbacks, 0, sizeof(callbacks));
    memset(rgb, 0x22, sizeof(rgb));
    memset(&c, 0, sizeof(c));
    c.base = *base;
    c.control_rgb = rgb;
    c.control_width = 64;
    c.control_height = 64;
    c.control_type = "pose";
    c.control_scale = 0.65f;
    memset(&cl, 0, sizeof(cl));
    cl.base = c;
    cl.lora = "nf2-dedistill-lora.safetensors";
    cl.lora_scale = 0.0f;   /* ABI default -> effective 1.0 */
    callbacks.progress = on_progress;

    status = qzi_generate_zimage_control(engine, &c, NULL, &p, error, error_cap);
    CHECK(status == QZI_OK, "control-lora baseline control generate");

    image_encode_seen = 0;
    model_load_seen = 0;
    status = qzi_generate_zimage_control_lora(engine, &cl, &callbacks, &x, error,
                                              error_cap);
    CHECK(status == QZI_OK, "control+lora generate");
    if (status != QZI_OK) fprintf(stderr, "  control+lora error: %s\n", error);
    CHECK(is_png(&x), "control+lora png signature");
    CHECK(x.width == 64 && x.height == 64, "control+lora dimensions");
    CHECK(status != QZI_OK ||
          (p.size == x.size && memcmp(p.data, x.data, p.size) != 0),
          "control+lora differs from plain ControlNet");
    CHECK(image_encode_seen == 2, "control+lora reports image encode phase");
    CHECK(model_load_seen == 1, "control+lora adapter switch emits model load phase");

    status = qzi_generate_zimage_control_lora(engine, &cl, NULL, &y, error, error_cap);
    CHECK(status == QZI_OK, "control+lora repeat generate");
    CHECK(status != QZI_OK ||
          (x.size == y.size && memcmp(x.data, y.data, x.size) == 0),
          "identical control+lora request is byte-identical");

    cl.lora_scale = 2.0f;
    model_load_seen = 0;
    status = qzi_generate_zimage_control_lora(engine, &cl, &callbacks, &z, error,
                                              error_cap);
    CHECK(status == QZI_OK, "control+lora scale generate");
    CHECK(status != QZI_OK ||
          (x.size == z.size && memcmp(x.data, z.data, x.size) != 0),
          "control+lora scale changes output bytes");
    CHECK(model_load_seen == 1, "control+lora scale change emits model load phase");

    cl.lora = NULL;
    cl.lora_scale = 0.0f;
    status = qzi_generate_zimage_control_lora(engine, &cl, NULL, &w, error, error_cap);
    CHECK(status == QZI_OK, "control+lora cleared generate");
    CHECK(status != QZI_OK ||
          (p.size == w.size && memcmp(p.data, w.data, p.size) == 0),
          "clearing the adapter restores plain ControlNet bytes");

    qzi_image_release(engine, &p);
    qzi_image_release(engine, &x);
    qzi_image_release(engine, &y);
    qzi_image_release(engine, &z);
    qzi_image_release(engine, &w);
}

static void check_inpaint_lora_generation(qzi_engine *engine,
                                          const qzi_zimage_request *base,
                                          char *error, size_t error_cap)
{
    static uint8_t rgb[3 * 64 * 64];
    static uint8_t mask[64 * 64];
    qzi_zimage_inpaint_request p;
    qzi_zimage_inpaint_lora_request pl;
    qzi_callbacks callbacks;
    qzi_image a, x, y, z, w;
    qzi_status status;

    memset(&a, 0, sizeof(a)); memset(&x, 0, sizeof(x));
    memset(&y, 0, sizeof(y)); memset(&z, 0, sizeof(z));
    memset(&w, 0, sizeof(w));
    memset(&callbacks, 0, sizeof(callbacks));
    memset(rgb, 0x22, sizeof(rgb));
    memset(mask, 255, sizeof(mask));
    memset(&p, 0, sizeof(p));
    p.base.base = *base;
    p.base.control_rgb = rgb;
    p.base.control_width = 64;
    p.base.control_height = 64;
    p.base.control_type = "pose";
    p.base.control_scale = 0.65f;
    p.mask = mask;
    p.mask_width = 64;
    p.mask_height = 64;
    memset(&pl, 0, sizeof(pl));
    pl.base = p;
    pl.lora = "nf2-dedistill-lora.safetensors";
    pl.lora_scale = 1.0f;
    callbacks.progress = on_progress;

    status = qzi_generate_zimage_inpaint(engine, &p, NULL, &a, error, error_cap);
    CHECK(status == QZI_OK, "inpaint-lora baseline inpaint generate");

    image_encode_seen = 0;
    model_load_seen = 0;
    status = qzi_generate_zimage_inpaint_lora(engine, &pl, &callbacks, &x, error,
                                              error_cap);
    CHECK(status == QZI_OK, "inpaint+lora generate");
    if (status != QZI_OK) fprintf(stderr, "  inpaint+lora error: %s\n", error);
    CHECK(is_png(&x), "inpaint+lora png signature");
    CHECK(status != QZI_OK ||
          (a.size == x.size && memcmp(a.data, x.data, a.size) != 0),
          "inpaint+lora differs from plain inpaint");
    CHECK(image_encode_seen == 4,
          "inpaint+lora reports two VAE encode stages");
    CHECK(model_load_seen == 1, "inpaint+lora adapter switch emits model load phase");

    status = qzi_generate_zimage_inpaint_lora(engine, &pl, NULL, &y, error, error_cap);
    CHECK(status == QZI_OK, "inpaint+lora repeat generate");
    CHECK(status != QZI_OK ||
          (x.size == y.size && memcmp(x.data, y.data, x.size) == 0),
          "identical inpaint+lora request is byte-identical");

    memset(mask, 0, sizeof(mask));
    status = qzi_generate_zimage_inpaint_lora(engine, &pl, NULL, &z, error, error_cap);
    CHECK(status == QZI_OK, "inpaint+lora different mask generate");
    CHECK(status != QZI_OK ||
          (x.size == z.size && memcmp(x.data, z.data, x.size) != 0),
          "mask content still changes inpaint+lora output bytes");

    memset(mask, 255, sizeof(mask));
    pl.lora = NULL;
    pl.lora_scale = 0.0f;
    status = qzi_generate_zimage_inpaint_lora(engine, &pl, NULL, &w, error, error_cap);
    CHECK(status == QZI_OK, "inpaint+lora cleared generate");
    CHECK(status != QZI_OK ||
          (a.size == w.size && memcmp(a.data, w.data, a.size) == 0),
          "clearing the adapter restores plain inpaint bytes");

    qzi_image_release(engine, &a);
    qzi_image_release(engine, &x);
    qzi_image_release(engine, &y);
    qzi_image_release(engine, &z);
    qzi_image_release(engine, &w);
}

/* Qwen-Image 2.1 ControlNet-Union is the NINTH additive ABI v1 increment.
 * Validation runs in qzi.c before any backend call, so all cases work on the
 * real CUDA build without weights. Returns the number of rejected requests. */
#define EXPECT_Q21_CONTROL_INVALID(call, label) do {                   \
    if ((call) != QZI_ERR_INVALID_ARGUMENT) {                          \
        fprintf(stderr, "FAIL: qwen21 control validation %s (%s)\n",   \
                label, error[0] ? error : "no error");                 \
        failures++;                                                    \
    }                                                                  \
    rejected++;                                                        \
} while (0)

static int check_qwen21_control_validation(qzi_engine *engine,
                                           const qzi_qwen21_request *base,
                                           char *error, size_t error_cap)
{
    static uint8_t rgb[3 * 64 * 64];
    static uint8_t inpaint[3 * 64 * 64];
    static uint8_t mask[64 * 64];
    static char long_type[64];
    qzi_qwen21_control_request c;
    qzi_image image;
    int rejected = 0;

    memset(&image, 0, sizeof(image));
    memset(rgb, 0x22, sizeof(rgb));
    memset(inpaint, 0x44, sizeof(inpaint));
    memset(mask, 255, sizeof(mask));
    memset(long_type, 'x', sizeof(long_type) - 1);
    long_type[sizeof(long_type) - 1] = '\0';
    memset(&c, 0, sizeof(c));
    c.base = *base;
    c.control_rgb = rgb;
    c.control_width = 64;
    c.control_height = 64;
    c.control_type = "pose";
    c.control_scale = 0.0f;

    /* Neither image: the request has nothing to condition on. */
    c.control_rgb = NULL;
    c.control_width = 0;
    c.control_height = 0;
    EXPECT_Q21_CONTROL_INVALID(
        qzi_generate_qwen21_control(engine, &c, NULL, &image, error, error_cap),
        "control or inpaint image required");

    /* NULL image with non-zero dimensions is a caller bug, not "absent". */
    c.control_width = 64;
    c.control_height = 64;
    EXPECT_Q21_CONTROL_INVALID(
        qzi_generate_qwen21_control(engine, &c, NULL, &image, error, error_cap),
        "control dimensions without image");
    c.control_rgb = rgb;
    c.control_width = 0;
    EXPECT_Q21_CONTROL_INVALID(
        qzi_generate_qwen21_control(engine, &c, NULL, &image, error, error_cap),
        "control width zero");
    c.control_width = 4097;
    EXPECT_Q21_CONTROL_INVALID(
        qzi_generate_qwen21_control(engine, &c, NULL, &image, error, error_cap),
        "control side bound");
    c.control_width = 4096;
    c.control_height = 4096;
    EXPECT_Q21_CONTROL_INVALID(
        qzi_generate_qwen21_control(engine, &c, NULL, &image, error, error_cap),
        "control pixel budget");
    c.control_width = 64;
    c.control_height = 64;

    /* Mask geometry and the mask -> inpaint dependency. */
    c.mask = mask;
    c.mask_width = 0;
    c.mask_height = 0;
    EXPECT_Q21_CONTROL_INVALID(
        qzi_generate_qwen21_control(engine, &c, NULL, &image, error, error_cap),
        "mask width zero");
    c.mask_width = 64;
    c.mask_height = 64;
    EXPECT_Q21_CONTROL_INVALID(
        qzi_generate_qwen21_control(engine, &c, NULL, &image, error, error_cap),
        "mask requires inpaint image");
    c.inpaint_rgb = inpaint;
    c.inpaint_width = 0;
    c.inpaint_height = 64;
    EXPECT_Q21_CONTROL_INVALID(
        qzi_generate_qwen21_control(engine, &c, NULL, &image, error, error_cap),
        "inpaint width zero");
    c.inpaint_width = 64;
    c.mask_width = 4097;
    EXPECT_Q21_CONTROL_INVALID(
        qzi_generate_qwen21_control(engine, &c, NULL, &image, error, error_cap),
        "mask side bound");
    c.mask_width = 4096;
    c.mask_height = 4096;
    EXPECT_Q21_CONTROL_INVALID(
        qzi_generate_qwen21_control(engine, &c, NULL, &image, error, error_cap),
        "mask pixel budget");
    c.mask_width = 64;
    c.mask_height = 64;

    /* Control type vocabulary. */
    c.control_type = "hog";
    EXPECT_Q21_CONTROL_INVALID(
        qzi_generate_qwen21_control(engine, &c, NULL, &image, error, error_cap),
        "unknown control type");
    c.control_type = long_type;
    EXPECT_Q21_CONTROL_INVALID(
        qzi_generate_qwen21_control(engine, &c, NULL, &image, error, error_cap),
        "overlong control type");
    c.control_type = "pose";

    /* Scale bounds and NaN. */
    c.control_scale = 0.01f;
    EXPECT_Q21_CONTROL_INVALID(
        qzi_generate_qwen21_control(engine, &c, NULL, &image, error, error_cap),
        "scale lower bound");
    c.control_scale = 2.1f;
    EXPECT_Q21_CONTROL_INVALID(
        qzi_generate_qwen21_control(engine, &c, NULL, &image, error, error_cap),
        "scale upper bound");
    {
        uint32_t nan_bits = 0x7fc00000u;
        memcpy(&c.control_scale, &nan_bits, sizeof(nan_bits));
    }
    EXPECT_Q21_CONTROL_INVALID(
        qzi_generate_qwen21_control(engine, &c, NULL, &image, error, error_cap),
        "non-finite scale");
    c.control_scale = 0.0f;

    c.flags = 1;
    EXPECT_Q21_CONTROL_INVALID(
        qzi_generate_qwen21_control(engine, &c, NULL, &image, error, error_cap),
        "reserved flags");
    c.flags = 0;
    c.base.width = 100;
    EXPECT_Q21_CONTROL_INVALID(
        qzi_generate_qwen21_control(engine, &c, NULL, &image, error, error_cap),
        "embedded base validation");
    c.base.width = 64;
    EXPECT_Q21_CONTROL_INVALID(
        qzi_generate_qwen21_control(engine, NULL, NULL, &image, error, error_cap),
        "NULL request");
    return rejected;
}

#undef EXPECT_Q21_CONTROL_INVALID

/* The deterministic backend hashes every control input into its PNG tag and
 * reports one VAE-encode stage per supplied image. Ten successful generations
 * (one plain t2i baseline + nine control), called only for `reference`. */
static void check_qwen21_control_generation(qzi_engine *engine,
                                            const qzi_qwen21_request *base,
                                            char *error, size_t error_cap)
{
    static uint8_t rgb[3 * 64 * 64];
    static uint8_t inpaint[3 * 64 * 64];
    static uint8_t mask[64 * 64];
    qzi_qwen21_control_request c;
    qzi_callbacks callbacks;
    qzi_image p, x, y, z, w, v, u, t, s, r;
    qzi_status status;

    memset(&p, 0, sizeof(p)); memset(&x, 0, sizeof(x));
    memset(&y, 0, sizeof(y)); memset(&z, 0, sizeof(z));
    memset(&w, 0, sizeof(w)); memset(&v, 0, sizeof(v));
    memset(&u, 0, sizeof(u)); memset(&t, 0, sizeof(t));
    memset(&s, 0, sizeof(s)); memset(&r, 0, sizeof(r));
    memset(&callbacks, 0, sizeof(callbacks));
    memset(rgb, 0x22, sizeof(rgb));
    memset(inpaint, 0x44, sizeof(inpaint));
    memset(mask, 255, sizeof(mask));
    memset(&c, 0, sizeof(c));
    c.base = *base;
    c.control_rgb = rgb;
    c.control_width = 64;
    c.control_height = 64;
    c.control_type = "pose";
    c.control_scale = 0.0f;   /* ABI default -> effective 1.0 */
    callbacks.progress = on_progress;

    status = qzi_generate_qwen21(engine, base, NULL, &p, error, error_cap);
    CHECK(status == QZI_OK, "qwen21 control baseline t2i generate");

    image_encode_seen = 0;
    model_load_seen = 0;
    status = qzi_generate_qwen21_control(engine, &c, &callbacks, &x, error,
                                         error_cap);
    CHECK(status == QZI_OK, "qwen21 control generate");
    if (status != QZI_OK) fprintf(stderr, "  qwen21 control error: %s\n", error);
    CHECK(is_png(&x), "qwen21 control png signature");
    CHECK(x.width == 64 && x.height == 64, "qwen21 control dimensions");
    CHECK(status != QZI_OK ||
          (p.size == x.size && memcmp(p.data, x.data, p.size) != 0),
          "qwen21 control differs from plain t2i");
    CHECK(image_encode_seen == 2, "qwen21 control reports image encode phase");
    CHECK(model_load_seen == 1, "qwen21 control pack switch emits model load phase");

    c.control_type = "PoSe";
    status = qzi_generate_qwen21_control(engine, &c, NULL, &y, error, error_cap);
    CHECK(status == QZI_OK, "qwen21 control uppercase type");
    CHECK(status != QZI_OK ||
          (x.size == y.size && memcmp(x.data, y.data, x.size) == 0),
          "qwen21 control type is case-insensitive");

    memset(rgb, 0x99, sizeof(rgb));
    c.control_type = "pose";
    status = qzi_generate_qwen21_control(engine, &c, NULL, &z, error, error_cap);
    CHECK(status == QZI_OK, "qwen21 control different image");
    CHECK(status != QZI_OK ||
          (x.size == z.size && memcmp(x.data, z.data, x.size) != 0),
          "qwen21 control image changes output bytes");

    c.control_scale = 1.25f;
    status = qzi_generate_qwen21_control(engine, &c, NULL, &w, error, error_cap);
    CHECK(status == QZI_OK, "qwen21 control scale");
    CHECK(status != QZI_OK ||
          (z.size == w.size && memcmp(z.data, w.data, z.size) != 0),
          "qwen21 control scale changes output bytes");

    c.control_type = "canny";
    status = qzi_generate_qwen21_control(engine, &c, NULL, &v, error, error_cap);
    CHECK(status == QZI_OK, "qwen21 control type");
    CHECK(status != QZI_OK ||
          (w.size == v.size && memcmp(w.data, v.data, w.size) != 0),
          "qwen21 control type changes output bytes");

    /* Control + inpaint source + mask: two VAE encodes, no second pack load. */
    c.control_type = "pose";
    c.control_scale = 1.0f;
    c.inpaint_rgb = inpaint;
    c.inpaint_width = 64;
    c.inpaint_height = 64;
    c.mask = mask;
    c.mask_width = 64;
    c.mask_height = 64;
    image_encode_seen = 0;
    model_load_seen = 0;
    status = qzi_generate_qwen21_control(engine, &c, &callbacks, &u, error,
                                         error_cap);
    CHECK(status == QZI_OK, "qwen21 control inpaint generate");
    if (status != QZI_OK) fprintf(stderr, "  qwen21 inpaint error: %s\n", error);
    CHECK(status != QZI_OK ||
          (v.size == u.size && memcmp(v.data, u.data, v.size) != 0),
          "qwen21 inpaint source changes output bytes");
    CHECK(image_encode_seen == 4,
          "qwen21 control inpaint reports two VAE encode stages");
    CHECK(model_load_seen == 0,
          "qwen21 control inpaint reuses the resident control pack");

    memset(mask, 0, sizeof(mask));
    status = qzi_generate_qwen21_control(engine, &c, NULL, &t, error, error_cap);
    CHECK(status == QZI_OK, "qwen21 control mask content generate");
    CHECK(status != QZI_OK ||
          (u.size == t.size && memcmp(u.data, t.data, u.size) != 0),
          "qwen21 control mask content changes output bytes");

    memset(mask, 255, sizeof(mask));
    status = qzi_generate_qwen21_control(engine, &c, NULL, &s, error, error_cap);
    CHECK(status == QZI_OK, "qwen21 control repeat generate");
    CHECK(status != QZI_OK ||
          (u.size == s.size && memcmp(u.data, s.data, u.size) == 0),
          "identical qwen21 control request is byte-identical");

    /* The base DiT LoRA field applies to control requests too. */
    memset(&c, 0, sizeof(c));
    c.base = *base;
    c.base.lora = "dmd2.safetensors";
    c.base.lora_scale = 1.0f;
    c.control_rgb = rgb;
    c.control_width = 64;
    c.control_height = 64;
    c.control_type = "pose";
    c.control_scale = 1.0f;
    memset(rgb, 0x22, sizeof(rgb));
    model_load_seen = 0;
    status = qzi_generate_qwen21_control(engine, &c, &callbacks, &r, error,
                                         error_cap);
    CHECK(status == QZI_OK, "qwen21 control + lora generate");
    CHECK(status != QZI_OK ||
          (x.size == r.size && memcmp(x.data, r.data, x.size) != 0),
          "qwen21 control + lora differs from plain control");
    CHECK(model_load_seen == 1,
          "qwen21 control adapter switch emits model load phase");

    qzi_image_release(engine, &p);
    qzi_image_release(engine, &x);
    qzi_image_release(engine, &y);
    qzi_image_release(engine, &z);
    qzi_image_release(engine, &w);
    qzi_image_release(engine, &v);
    qzi_image_release(engine, &u);
    qzi_image_release(engine, &t);
    qzi_image_release(engine, &s);
    qzi_image_release(engine, &r);
}

/* A backend built against the pre-edit qzi_backend.h has no edit slot.
 * Registering one must keep text-to-image intact, and the additive edit entry
 * point must answer QZI_ERR_UNSUPPORTED instead of calling a NULL pointer.
 * This is what keeps an old v1 plugin loadable by the new library. */
static qzi_status legacy_init(void **context, const qzi_engine_config *config,
                              char *error, size_t cap)
{
    (void)config; (void)error; (void)cap;
    *context = NULL;
    return QZI_OK;
}

static void legacy_shutdown(void *context) { (void)context; }

static qzi_status legacy_generate_qwen21(void *context,
                                          const qzi_qwen21_request *request,
                                          const qzi_callbacks *callbacks,
                                          qzi_image *image, char *error, size_t cap)
{
    (void)context; (void)request; (void)callbacks; (void)image;
    snprintf(error, cap, "legacy backend: generation not exercised here");
    return QZI_ERR_ENGINE;
}

static qzi_status legacy_generate_zimage(void *context,
                                         const qzi_zimage_request *request,
                                         const qzi_callbacks *callbacks,
                                         qzi_image *image, char *error, size_t cap)
{
    (void)context; (void)request; (void)callbacks; (void)image;
    snprintf(error, cap, "legacy backend: generation not exercised here");
    return QZI_ERR_ENGINE;
}

static qzi_status legacy_health(void *context, qzi_health *out,
                                char *error, size_t cap)
{
    (void)context; (void)out; (void)error; (void)cap;
    return QZI_OK;
}

static qzi_status legacy_unload(void *context, char *error, size_t cap)
{
    (void)context; (void)error; (void)cap;
    return QZI_OK;
}

static void legacy_release(void *context, qzi_image *image)
{
    (void)context; (void)image;
}

static void check_legacy_backend(const qzi_engine_config *config,
                                 const qzi_qwen21_request *base,
                                 char *error, size_t cap)
{
    static uint8_t rgb[3 * 64 * 64];
    static uint8_t mask[64 * 64];
    static const uint8_t *identity_rgb[1];
    qzi_backend legacy;
    qzi_qwen21_edit_request e;
    qzi_qwen21_edit_ex_request x;
    qzi_qwen21_control_request qc;
    qzi_zimage_control_request c;
    qzi_zimage_inpaint_request p;
    qzi_qwen21_identity_ref_request id;
    qzi_zimage_request z;
    qzi_zimage_lora_request lr;
    qzi_zimage_control_lora_request cl;
    qzi_zimage_inpaint_lora_request pl;
    qzi_image image;
    qzi_engine *engine = NULL;
    qzi_status status;
    uint32_t widths = 64, heights = 64;

    memset(&legacy, 0, sizeof(legacy));
    memset(&e, 0, sizeof(e));
    memset(&x, 0, sizeof(x));
    memset(&qc, 0, sizeof(qc));
    memset(&c, 0, sizeof(c));
    memset(&p, 0, sizeof(p));
    memset(&id, 0, sizeof(id));
    memset(&z, 0, sizeof(z));
    memset(&lr, 0, sizeof(lr));
    memset(&cl, 0, sizeof(cl));
    memset(&pl, 0, sizeof(pl));
    memset(&image, 0, sizeof(image));
    memset(rgb, 0x33, sizeof(rgb));
    memset(mask, 255, sizeof(mask));
    z.prompt = "a red fox in snow";
    z.width = 64;
    z.height = 64;
    z.seed = 42;
    lr.base = z;
    lr.lora = "nf2-dedistill-lora.safetensors";
    lr.lora_scale = 1.0f;
    c.base = z;
    c.control_rgb = rgb;
    c.control_width = 64;
    c.control_height = 64;
    c.control_type = "pose";
    c.control_scale = 0.65f;
    p.base = c;
    p.mask = mask;
    p.mask_width = 64;
    p.mask_height = 64;
    cl.base = c;
    cl.lora = "nf2-dedistill-lora.safetensors";
    cl.lora_scale = 1.0f;
    pl.base = p;
    pl.lora = "nf2-dedistill-lora.safetensors";
    pl.lora_scale = 1.0f;
    id.base = *base;
    identity_rgb[0] = rgb;
    id.reference_rgb = identity_rgb;
    id.reference_widths = &widths;
    id.reference_heights = &heights;
    widths = 64;
    heights = 64;
    id.reference_count = 1;
    id.identity_ref_weight = 70.0f;
    id.reference_encode_max_side = 768u;
    qc.base = *base;
    qc.control_rgb = rgb;
    qc.control_width = 64;
    qc.control_height = 64;
    qc.control_type = "pose";
    qc.control_scale = 1.0f;
    legacy.abi_version = QZI_ABI_VERSION;
    legacy.name = "legacy-v1";
    legacy.init = legacy_init;
    legacy.shutdown = legacy_shutdown;
    legacy.generate_qwen21 = legacy_generate_qwen21;
    legacy.generate_zimage = legacy_generate_zimage;
    legacy.health = legacy_health;
    legacy.unload = legacy_unload;
    legacy.release_image = legacy_release;
    /* All ten additive slots stay NULL: a backend compiled before the
     * low-VRAM / Z-Image LoRA / ControlNet+LoRA / Qwen-Image 2.1 ControlNet
     * increments must still load and answer UNSUPPORTED. */
    legacy.generate_qwen21_edit = NULL;
    legacy.generate_zimage_control = NULL;
    legacy.generate_qwen21_edit_ex = NULL;
    legacy.generate_zimage_inpaint = NULL;
    legacy.generate_qwen21_identity_ref = NULL;
    legacy.set_memory_profile = NULL;
    legacy.generate_zimage_lora = NULL;
    legacy.generate_zimage_control_lora = NULL;
    legacy.generate_zimage_inpaint_lora = NULL;
    legacy.generate_qwen21_control = NULL;

    CHECK(qzi_register_backend(&legacy) == QZI_OK, "register legacy backend");
    status = qzi_engine_create(config, &engine, error, cap);
    CHECK(status == QZI_OK && engine != NULL, "legacy backend engine create");
    if (status == QZI_OK && engine) {
        e.base = *base;
        e.reference_rgb = rgb;
        e.reference_width = 64;
        e.reference_height = 64;
        e.strength = 0.5f;
        x.base = e;
        CHECK(qzi_generate_qwen21_edit(engine, &e, NULL, &image, error, cap) ==
                  QZI_ERR_UNSUPPORTED,
              "legacy backend rejects image editing");
        CHECK(qzi_generate_zimage_control(engine, &c, NULL, &image, error, cap) ==
                  QZI_ERR_UNSUPPORTED,
              "legacy backend rejects Z-Image ControlNet");
        CHECK(qzi_generate_qwen21_edit_ex(engine, &x, NULL, &image, error, cap) ==
                  QZI_ERR_UNSUPPORTED,
              "legacy backend rejects advanced image editing");
        CHECK(qzi_generate_zimage_inpaint(engine, &p, NULL, &image, error, cap) ==
                  QZI_ERR_UNSUPPORTED,
              "legacy backend rejects Z-Image inpainting");
        CHECK(qzi_generate_qwen21_identity_ref(engine, &id, NULL, &image,
                                               error, cap) == QZI_ERR_UNSUPPORTED,
              "legacy backend rejects identity references");
        CHECK(qzi_engine_set_memory_profile(engine, QZI_MEMORY_LOW,
                                            error, cap) == QZI_ERR_UNSUPPORTED,
              "legacy backend rejects memory profile");
        CHECK(qzi_engine_memory_plan(engine, NULL, error, cap) == QZI_ERR_INVALID_ARGUMENT,
              "legacy backend memory plan NULL out validated");
        CHECK(qzi_generate_zimage_lora(engine, &lr, NULL, &image, error, cap) ==
                  QZI_ERR_UNSUPPORTED,
              "legacy backend rejects Z-Image LoRA");
        CHECK(qzi_generate_zimage_control_lora(engine, &cl, NULL, &image,
                                               error, cap) == QZI_ERR_UNSUPPORTED,
              "legacy backend rejects Z-Image ControlNet + LoRA");
        CHECK(qzi_generate_zimage_inpaint_lora(engine, &pl, NULL, &image,
                                               error, cap) == QZI_ERR_UNSUPPORTED,
              "legacy backend rejects Z-Image inpaint + LoRA");
        CHECK(qzi_generate_qwen21_control(engine, &qc, NULL, &image,
                                          error, cap) == QZI_ERR_UNSUPPORTED,
              "legacy backend rejects Qwen-Image 2.1 ControlNet");
        qzi_engine_destroy(engine);
    }
    CHECK(qzi_register_backend(NULL) == QZI_OK, "restore default backend");
}

/* QziClient scopes QZI_* variables around qzi_engine_create(). On Windows the
 * host changes the Win32 environment, which the native DLL's CRT getenv()
 * cannot see (it holds a startup snapshot). Pin down that qzi_getenv() does. */
static void check_scoped_environment(void)
{
    const char *name = "QZI_SMOKE_SCOPED";
    char buffer[64];
    char tiny[4];

#ifdef _WIN32
#define SET_ENV(v) SetEnvironmentVariableA(name, v)
#define CLEAR_ENV() SetEnvironmentVariableA(name, NULL)
#else
#define SET_ENV(v) setenv(name, v, 1)
#define CLEAR_ENV() unsetenv(name)
#endif

    CLEAR_ENV();
    CHECK(qzi_getenv(name, buffer, sizeof(buffer)) == 0,
          "unset scoped env reads as unset");

    SET_ENV("live");
    CHECK(qzi_getenv(name, buffer, sizeof(buffer)) == 1 &&
          strcmp(buffer, "live") == 0,
          "scoped env value visible to native config reader");
    SET_ENV("much-longer-than-a-four-byte-buffer");
    CHECK(qzi_getenv(name, tiny, sizeof(tiny)) == -1 && tiny[0] == '\0',
          "oversized env value is reported, not truncated");
    CLEAR_ENV();
    CHECK(qzi_getenv(name, buffer, sizeof(buffer)) == 0,
          "env removal visible to native config reader");

#undef SET_ENV
#undef CLEAR_ENV
}

int main(void)
{
    qzi_engine_config config;
    qzi_qwen21_request qwen;
    qzi_zimage_request zimage;
    qzi_image a, b, c;
    qzi_callbacks callbacks;
    qzi_health health;
    qzi_engine *engine = NULL;
    char error[QZI_ERROR_CAPACITY];
    size_t sizes[QZI_LAYOUT_SLOTS];
    qzi_status status;
    int equal = 0;
    int reference = 0;
    int extra_rejected = 0;

    memset(&config, 0, sizeof(config));
    memset(&qwen, 0, sizeof(qwen));
    memset(&zimage, 0, sizeof(zimage));
    memset(&a, 0, sizeof(a));
    memset(&b, 0, sizeof(b));
    memset(&c, 0, sizeof(c));
    memset(&callbacks, 0, sizeof(callbacks));
    memset(&health, 0, sizeof(health));

    check_scoped_environment();

    CHECK(qzi_abi_version() == QZI_ABI_VERSION, "abi version");
    CHECK((qzi_abi_features() & QZI_FEATURE_QWEN21_EDIT) != 0,
          "image editing feature advertised");
    CHECK((qzi_abi_features() & QZI_FEATURE_ZIMAGE_CONTROL) != 0,
          "Z-Image ControlNet feature advertised");
    CHECK((qzi_abi_features() & QZI_FEATURE_QWEN21_EDIT_ADV) != 0,
          "advanced image editing feature advertised");
    CHECK((qzi_abi_features() & QZI_FEATURE_ZIMAGE_INPAINT) != 0,
          "Z-Image inpainting feature advertised");
    CHECK((qzi_abi_features() & QZI_FEATURE_QWEN21_IDENTITY_REF) != 0,
          "identity-reference feature advertised");
    CHECK((qzi_abi_features() & QZI_FEATURE_LOW_VRAM) != 0,
          "low-VRAM feature advertised");
    CHECK((qzi_abi_features() & QZI_FEATURE_ZIMAGE_LORA) != 0,
          "Z-Image LoRA feature advertised");
    CHECK((qzi_abi_features() & QZI_FEATURE_ZIMAGE_LORA_CONTROL) != 0,
          "Z-Image ControlNet/inpaint + LoRA feature advertised");
    CHECK((qzi_abi_features() & QZI_FEATURE_QWEN21_CONTROL) != 0,
          "Qwen-Image 2.1 ControlNet feature advertised");
    CHECK(qzi_abi_features() == 0x1FFu, "feature mask is 0x1FF");
    CHECK(qzi_qwen21_edit_layout() == sizeof(qzi_qwen21_edit_request),
          "edit request layout size");
    CHECK(qzi_zimage_control_layout() == sizeof(qzi_zimage_control_request),
          "control request layout size");
    CHECK(qzi_qwen21_edit_ex_layout() == sizeof(qzi_qwen21_edit_ex_request),
          "advanced edit request layout size");
    CHECK(qzi_zimage_inpaint_layout() == sizeof(qzi_zimage_inpaint_request),
          "inpaint request layout size");
    CHECK(qzi_qwen21_identity_ref_layout() == sizeof(qzi_qwen21_identity_ref_request),
          "identity-ref request layout size");
    CHECK(qzi_memory_plan_layout() == sizeof(qzi_memory_plan),
          "memory plan layout size");
    CHECK(qzi_zimage_lora_layout() == sizeof(qzi_zimage_lora_request),
          "Z-Image LoRA request layout size");
    CHECK(qzi_zimage_control_lora_layout() == sizeof(qzi_zimage_control_lora_request),
          "Z-Image ControlNet + LoRA request layout size");
    CHECK(qzi_zimage_inpaint_lora_layout() == sizeof(qzi_zimage_inpaint_lora_request),
          "Z-Image inpaint + LoRA request layout size");
    CHECK(qzi_qwen21_control_layout() == sizeof(qzi_qwen21_control_request),
          "Qwen-Image 2.1 ControlNet request layout size");
    CHECK(strcmp(qzi_status_text(QZI_ERR_BUSY),
                 "a generation owns the device") == 0, "status text");
    CHECK(qzi_abi_layout(sizes, QZI_LAYOUT_SLOTS) == QZI_OK, "abi layout");
    CHECK(sizes[QZI_LAYOUT_ENGINE_CONFIG] == sizeof(qzi_engine_config),
          "engine config size");
    CHECK(sizes[QZI_LAYOUT_QWEN21_REQUEST] == sizeof(qzi_qwen21_request),
          "qwen21 request size");
    CHECK(sizes[QZI_LAYOUT_IMAGE] == sizeof(qzi_image), "image size");

    config.abi_version = QZI_ABI_VERSION;
    config.qwen21_dir = ".";
    config.zimage_dir = ".";
    config.cache_dir = ".";
    config.device_id = -1;
    config.thread_count = 0;
    status = qzi_engine_create(&config, &engine, error, sizeof(error));
    CHECK(status == QZI_OK && engine != NULL, "engine create");
    if (status != QZI_OK) {
        fprintf(stderr, "  create error: %s\n", error);
        return 1;
    }

    CHECK(qzi_engine_health(engine, &health, error, sizeof(error)) == QZI_OK,
          "initial health");
    reference = health.reference_backend == 1;
    printf("qzi_abi_smoke: backend = %s\n",
           reference ? "deterministic reference" : "real C/CUDA engine");

    /* Control-plane checks run first: no served/rejected counters are touched.
     * Leave the engine on AUTO (balanced) for the generation checks below. */
    check_memory_profile(engine, reference, error, sizeof(error));

    qwen.prompt = "a red fox in snow";
    qwen.width = 64;
    qwen.height = 64;
    qwen.steps = 8;
    qwen.guidance = 1.0f;
    qwen.lora_scale = 0.0f;   /* 0 = ABI default (1.0); non-zero requires lora */
    qwen.seed = 42;

    zimage.prompt = "a red fox in snow";
    zimage.width = 64;
    zimage.height = 64;
    zimage.seed = 42;
    zimage.checkpoint = "bf16";

    if (reference) {
        status = qzi_generate_qwen21(engine, &qwen, NULL, &a, error,
                                     sizeof(error));
        CHECK(status == QZI_OK, "qwen21 generate");
        if (status != QZI_OK) fprintf(stderr, "  qwen21 error: %s\n", error);
        CHECK(is_png(&a), "qwen21 png signature");
        CHECK(a.width == 64 && a.height == 64, "qwen21 dimensions");
        CHECK(a.token != 0, "qwen21 release token");

        status = qzi_generate_qwen21(engine, &qwen, NULL, &b, error,
                                     sizeof(error));
        CHECK(status == QZI_OK, "qwen21 second generate");
        if (status == QZI_OK && a.size == b.size)
            equal = memcmp(a.data, b.data, a.size) == 0;
        CHECK(equal, "identical request is byte-identical");

        /* LoRA and its strength are part of the request identity. Without a
         * GPU these bytes are the only way to prove the parameter is plumbed
         * all the way through the ABI instead of being silently dropped. */
        callbacks.progress = on_progress;
        qwen.lora = "dmd2.safetensors";
        qwen.lora_scale = 0.0f;        /* ABI default -> effective 1.0 */
        model_load_seen = 0;
        status = qzi_generate_qwen21(engine, &qwen, &callbacks, &c, error,
                                     sizeof(error));
        CHECK(status == QZI_OK, "qwen21 lora generate");
        if (status != QZI_OK) fprintf(stderr, "  lora error: %s\n", error);
        CHECK(status != QZI_OK ||
              (a.size == c.size && memcmp(a.data, c.data, a.size) != 0),
              "lora changes output bytes");
        CHECK(model_load_seen == 1, "adapter switch emits model load phase");

        qzi_image_release(engine, &b);   /* free the byte-identical baseline */
        qwen.lora_scale = 2.0f;
        model_load_seen = 0;
        status = qzi_generate_qwen21(engine, &qwen, &callbacks, &b, error,
                                     sizeof(error));
        CHECK(status == QZI_OK, "qwen21 lora scale generate");
        CHECK(status != QZI_OK ||
              (b.size == c.size && memcmp(b.data, c.data, b.size) != 0),
              "lora_scale changes output bytes");
        CHECK(model_load_seen == 1, "scale change emits model load phase");

        qwen.lora = NULL;
        qwen.lora_scale = 0.0f;
        callbacks.progress = NULL;
        qzi_image_release(engine, &c);
        qzi_image_release(engine, &b);
        CHECK(b.data == NULL && b.token == 0, "image release zeroes struct");
        qzi_image_release(engine, &a);

        status = qzi_generate_zimage(engine, &zimage, NULL, &a, error,
                                     sizeof(error));
        CHECK(status == QZI_OK, "zimage generate");
        if (status != QZI_OK) fprintf(stderr, "  zimage error: %s\n", error);
        CHECK(is_png(&a), "zimage png signature");
        qzi_image_release(engine, &a);

        check_zimage_lora_generation(engine, &zimage, error, sizeof(error));
        check_control_generation(engine, &zimage, error, sizeof(error));
        check_inpaint_generation(engine, &zimage, error, sizeof(error));
        check_control_lora_generation(engine, &zimage, error, sizeof(error));
        check_inpaint_lora_generation(engine, &zimage, error, sizeof(error));
        check_edit_generation(engine, &qwen, error, sizeof(error));
        check_edit_ex_generation(engine, &qwen, error, sizeof(error));
        check_identity_ref_generation(engine, &qwen, error, sizeof(error));
        check_qwen21_control_generation(engine, &qwen, error, sizeof(error));
    } else {
        printf("qzi_abi_smoke: generation skipped (real backend needs model "
               "weights configured in QwenZImage.config.json)\n");
    }

    /* Validation is enforced on the native side too, not just in .NET. These
     * two requests are rejected by qzi.c before the vtable is called, so they
     * work on a real backend built without weights installed. */
    qwen.width = 100; /* not a multiple of 32 */
    status = qzi_generate_qwen21(engine, &qwen, NULL, &a, error,
                                 sizeof(error));
    CHECK(status == QZI_ERR_INVALID_ARGUMENT, "qwen21 alignment validation");
    CHECK(strlen(error) > 0, "native error message populated");
    qwen.width = 64;

    zimage.checkpoint = "svdq-fp4-r256";
    status = qzi_generate_zimage(engine, &zimage, NULL, &a, error,
                                 sizeof(error));
    CHECK(status == QZI_ERR_UNSUPPORTED, "fp4 checkpoint rejected");
    extra_rejected = 0;
    zimage.checkpoint = "SVDQ-FP4-r256";   /* managed side is case-insensitive */
    status = qzi_generate_zimage(engine, &zimage, NULL, &a, error,
                                 sizeof(error));
    CHECK(status == QZI_ERR_UNSUPPORTED, "uppercase fp4 checkpoint rejected");
    extra_rejected++;
    zimage.checkpoint = "bf16";

    /* Every LoRA validation case is rejected in qzi.c, before any backend
     * call, so these run on the real CUDA build too. */
    extra_rejected += check_lora_validation(engine, &qwen, error,
                                            sizeof(error));
    extra_rejected += check_zimage_lora_validation(engine, &zimage, error,
                                                   sizeof(error));
    extra_rejected += check_zimage_lora_control_validation(engine, &zimage, error,
                                                           sizeof(error));
    extra_rejected += check_edit_validation(engine, &qwen, error,
                                            sizeof(error));
    extra_rejected += check_control_validation(engine, &zimage, error,
                                               sizeof(error));
    extra_rejected += check_edit_ex_validation(engine, &qwen, error,
                                               sizeof(error));
    extra_rejected += check_inpaint_validation(engine, &zimage, error,
                                               sizeof(error));
    extra_rejected += check_identity_ref_validation(engine, &qwen, error,
                                                    sizeof(error));
    extra_rejected += check_qwen21_control_validation(engine, &qwen, error,
                                                      sizeof(error));

    CHECK(qzi_engine_health(engine, &health, error, sizeof(error)) == QZI_OK,
          "health");
    if (reference) {
        /* 2 baseline + 2 LoRA + 1 zimage + 5 Z-Image LoRA + 6 control
         * (1 plain t2i + 5 control) + 5 inpaint (1 plain control + 4 inpaint)
         * + 5 control+LoRA + 5 inpaint+LoRA
         * + 3 image-edit + 4 advanced-edit + 6 identity-ref
         * + 10 qwen21 control (1 plain t2i + 9 control) generations. */
        CHECK(health.served == 54, "served counter");
        CHECK(health.rejected == 2 + extra_rejected, "rejected counter");
        CHECK(health.reference_backend == 1, "reference backend flag");
        /* The last generations are Qwen-Image 2.1 (edit / identity /
         * ControlNet), so the resident model is QWEN21, not ZIMAGE. */
        CHECK(health.resident_model == QZI_MODEL_QWEN21, "resident model");
    } else {
        CHECK(health.served == 0, "served counter");
        CHECK(health.rejected == 2 + extra_rejected, "rejected counter");
        CHECK(health.reference_backend == 0, "real backend flag");
    }
    CHECK(qzi_engine_unload(engine, error, sizeof(error)) == QZI_OK, "unload");

    qzi_engine_destroy(engine);

    /* Additive-ABI compatibility: a backend without the new edit slot must
     * stay loadable and report UNSUPPORTED rather than crashing. */
    check_legacy_backend(&config, &qwen, error, sizeof(error));

    if (failures) {
        fprintf(stderr, "qzi_abi_smoke: %d failure(s)\n", failures);
        return 1;
    }
    printf("qzi_abi_smoke: OK (%s)\n",
           reference ? "full generation contract"
                     : "ABI + validation only, real backend");
    return 0;
}
