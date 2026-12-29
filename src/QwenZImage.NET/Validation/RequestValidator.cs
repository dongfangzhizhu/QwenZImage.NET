using System.Text;

namespace QwenZImage.NET.Validation;

/// <summary>
/// Managed mirror of the engine's per-model validation rules (see
/// docs/PARAMETERS.md). Failing fast here avoids a multi-minute model load for
/// a request the engine would reject anyway. The native layer repeats the same
/// checks for callers that bypass this wrapper.
/// </summary>
public static class RequestValidator
{
    /// <summary>Maximum prompt length, in UTF-8 bytes.</summary>
    public const int MaxPromptBytes = 16384;

    /// <summary>Maximum output side length, in pixels.</summary>
    public const int MaxCanvasSide = 2048;

    /// <summary>Maximum output area, in pixels.</summary>
    public const long MaxCanvasPixels = 2048L * 2048L;

    /// <summary>Maximum LoRA adapter file name length, in UTF-8 bytes.</summary>
    public const int MaxLoraNameBytes = 255;

    /// <summary>
    /// WanGP <c>OUTPAINTING_ALIGNMENT</c>: outpainting margins and the residual
    /// source rectangle must be multiples of 32 output-canvas pixels.
    /// </summary>
    public const uint OutpaintAlignment = 32;

    /// <summary>Validates any request kind.</summary>
    /// <exception cref="ArgumentException">A rule was violated.</exception>
    public static void Validate(GenerationOptions options)
    {
        ArgumentNullException.ThrowIfNull(options);
        switch (options)
        {
            // Derived options must be matched before their base record or their
            // extra rules would be skipped. Advanced editing derives from the
            // ordinary edit options, so it must come first.
            case Qwen21EditExOptions advanced: Validate(advanced); break;
            case Qwen21EditOptions edit: Validate(edit); break;
            // Identity reference derives from the ordinary qwen21 options, so
            // it must be matched before the base record or its rules are skipped.
            case Qwen21IdentityRefOptions identity: Validate(identity); break;
            // Qwen-Image 2.1 ControlNet also derives from the ordinary qwen21
            // options, so it must be matched before the base record as well.
            case Qwen21ControlOptions qwenControl: Validate(qwenControl); break;
            case QwenImageOptions qwen: Validate(qwen); break;
            // Inpaint derives from the ControlNet options, so it must be
            // matched first or its mask rules would be skipped.
            case ZImageInpaintOptions inpaint: Validate(inpaint); break;
            case ZImageControlOptions control: Validate(control); break;
            case ZImageOptions zimage: Validate(zimage); break;
            default: throw new ArgumentException(
                $"Unsupported request type {options.GetType().FullName}.", nameof(options));
        }
    }

    /// <summary>Validates a Qwen-Image 2.1 request.</summary>
    public static void Validate(QwenImageOptions options)
    {
        ArgumentNullException.ThrowIfNull(options);
        ValidatePrompt(options.Prompt);
        ValidateCanvas(options.Width, options.Height, 32);

        bool turbo = options.Tier == QwenImageTier.Turbo;
        if (!Enum.IsDefined(options.Tier))
            throw new ArgumentException("Tier must be Turbo or Base.", nameof(options));

        if (turbo)
        {
            if (!string.IsNullOrEmpty(options.NegativePrompt))
                throw new ArgumentException(
                    "NegativePrompt is not supported on the turbo tier (no CFG branch).",
                    nameof(options));
            if (options.Steps is not null && options.Steps != 8)
                throw new ArgumentException(
                    "Turbo tier requires Steps == 8; other values are rejected, not ignored.",
                    nameof(options));
            if (options.Guidance is not null && options.Guidance != 1.0f)
                throw new ArgumentException(
                    "Turbo tier requires Guidance == 1.0.", nameof(options));
        }
        else
        {
            if (options.Steps is < 1 or > 50)
                throw new ArgumentException("Base tier Steps must be 1..50.", nameof(options));
            if (options.Guidance is not null &&
                (!float.IsFinite(options.Guidance.Value) ||
                 options.Guidance < 1.0f || options.Guidance > 20.0f))
                throw new ArgumentException(
                    "Base tier Guidance must be finite and in 1..20.", nameof(options));
        }

        ValidateLoraFields(options.Lora, options.LoraScale,
                           options.EffectiveLoraScale, nameof(options));
    }

    /// <summary>Shared LoRA adapter name / strength rules for both models.</summary>
    private static void ValidateLoraFields(string? lora, float? loraScale,
                                           float effectiveScale, string paramName)
    {
        if (loraScale is not null && string.IsNullOrEmpty(lora))
            throw new ArgumentException(
                "LoraScale requires Lora; otherwise the engine would silently drop it.",
                paramName);
        if (string.IsNullOrEmpty(lora)) return;
        if (!IsBareLoraName(lora!))
            throw new ArgumentException(
                $"Lora must be a bare file name of at most {MaxLoraNameBytes} UTF-8 bytes " +
                "(no path separators, ':', '..' or control characters).", paramName);
        if (!float.IsFinite(effectiveScale) || effectiveScale < 0.05f || effectiveScale > 4.0f)
            throw new ArgumentException(
                "LoraScale must be finite and in 0.05..4.", paramName);
    }

    /// <summary>Validates a Qwen-Image 2.1 image-edit request.</summary>
    public static void Validate(Qwen21EditOptions options)
    {
        ArgumentNullException.ThrowIfNull(options);
        Validate((QwenImageOptions)options);

        QziRasterImage? reference = options.Reference;
        if (reference is null)
            throw new ArgumentException("Reference is required for image editing.",
                                        nameof(options));
        if (reference.Channels != 3)
            throw new ArgumentException(
                "Reference must be a 3-channel planar RGB image.", nameof(options));

        if (options.Mask is { } mask)
        {
            if (mask.Channels != 1)
                throw new ArgumentException(
                    "Mask must be a single-channel 8-bit raster.", nameof(options));
            if (mask.Width != reference.Width || mask.Height != reference.Height)
                throw new ArgumentException(
                    "Mask dimensions must match the reference image, otherwise the " +
                    "painted region would be offset.", nameof(options));
        }

        if (options.Strength is { } strength &&
            (!float.IsFinite(strength) || strength < 0.05f || strength > 1.0f))
            throw new ArgumentException(
                "Strength must be finite and in 0.05..1.0 (or null for 0.75).",
                nameof(options));

        if (options.MaskingStrength is { } masking)
        {
            if (!float.IsFinite(masking) || masking < 0.05f || masking > 1.0f)
                throw new ArgumentException(
                    "MaskingStrength must be finite and in 0.05..1.0.",
                    nameof(options));
            if (options.Mask is null)
                throw new ArgumentException(
                    "MaskingStrength requires Mask; otherwise it would be silently dropped.",
                    nameof(options));
        }
    }

    /// <summary>
    /// Validates the third additive editing request. Mirrors
    /// <c>qzi_validate_qwen21_edit_ex()</c>: the ordinary edit rules apply to
    /// the embedded base request, then the Red Canvas margins, the LanPaint
    /// mode and the reserved flags are checked. Rejecting an explicit strength
    /// under LanPaint avoids silently overriding a caller's choice: WanGP (and
    /// the native layer) force both strengths to 1.0 in that mode.
    /// </summary>
    public static void Validate(Qwen21EditExOptions options)
    {
        ArgumentNullException.ThrowIfNull(options);
        Validate((Qwen21EditOptions)options);

        uint[] margins = [options.MarginTop, options.MarginBottom,
                          options.MarginLeft, options.MarginRight];
        foreach (uint margin in margins)
            if (margin % OutpaintAlignment != 0)
                throw new ArgumentException(
                    $"Outpainting margins must be multiples of {OutpaintAlignment} pixels.",
                    nameof(options));

        long sourceWidth = (long)options.Width - options.MarginLeft - options.MarginRight;
        long sourceHeight = (long)options.Height - options.MarginTop - options.MarginBottom;
        if (sourceWidth < OutpaintAlignment || sourceHeight < OutpaintAlignment)
            throw new ArgumentException(
                $"Outpainting must leave at least a {OutpaintAlignment}x{OutpaintAlignment} " +
                "source rectangle inside the output canvas.", nameof(options));

        if (!Enum.IsDefined(options.ModelMode))
            throw new ArgumentException(
                "ModelMode must be MaskedDenoising (0) or LanPaint2/5/10/15 (2/3/4/5).",
                nameof(options));

        if (options.IsLanPaint)
        {
            if (options.Mask is null)
                throw new ArgumentException(
                    "LanPaint requires Mask; it refines a masked edit region.",
                    nameof(options));
            if (options.HasOutpainting)
                throw new ArgumentException(
                    "LanPaint and outpainting are mutually exclusive (WanGP disables " +
                    "LanPaint for Red Canvas outpainting).", nameof(options));
            if (options.Strength is { } strength && strength != 1.0f)
                throw new ArgumentException(
                    "LanPaint forces denoising strength to 1.0; leave Strength unset.",
                    nameof(options));
            if (options.MaskingStrength is { } masking && masking != 1.0f)
                throw new ArgumentException(
                    "LanPaint forces masking strength to 1.0; leave MaskingStrength unset.",
                    nameof(options));
        }

        if (options.Flags != 0)
            throw new ArgumentException("Flags is reserved and must be 0.", nameof(options));
    }

    /// <summary>
    /// Validates a Qwen-Image 2.1 identity-reference request. Mirrors
    /// <c>qzi_validate_qwen21_identity_ref()</c>: the ordinary qwen21 rules
    /// apply to the embedded base request, then the reference array, the
    /// relative-size weight and the encode cap are checked. This is a
    /// generation (not an edit), so there is no mask / strength coupling.
    /// </summary>
    public static void Validate(Qwen21IdentityRefOptions options)
    {
        ArgumentNullException.ThrowIfNull(options);
        Validate((QwenImageOptions)options);

        IReadOnlyList<QziRasterImage> references = options.References;
        if (references is null || references.Count == 0 ||
            references.Count > Qwen21IdentityRef.MaxReferences)
            throw new ArgumentException(
                $"References must contain 1..{Qwen21IdentityRef.MaxReferences} images.",
                nameof(options));

        foreach (QziRasterImage reference in references)
        {
            if (reference is null)
                throw new ArgumentException("A reference image is null.", nameof(options));
            if (reference.Channels != 3)
                throw new ArgumentException(
                    "Every reference must be a 3-channel planar RGB image.", nameof(options));
            if (reference.Width <= 0 || reference.Height <= 0 ||
                reference.Width > QziRasterImage.MaxSide ||
                reference.Height > QziRasterImage.MaxSide ||
                (long)reference.Width * reference.Height > QziRasterImage.MaxPixels)
                throw new ArgumentException(
                    $"Reference dimensions must be 1..{QziRasterImage.MaxSide} per side and " +
                    "at most 2048*2048 total pixels.", nameof(options));
        }

        // 0 is the C ABI sentinel for "engine default", just like a null
        // nullable property; qzi.c normalises both to the same effective value.
        if (options.IdentityRefWeight is { } weight &&
            weight != 0.0f &&
            (!float.IsFinite(weight) || weight < 20.0f || weight > 100.0f))
            throw new ArgumentException(
                "IdentityRefWeight must be finite and in 20..100 " +
                "(or null / 0 for 70).",
                nameof(options));

        if (options.ReferenceEncodeMaxSide is { } cap && cap != 0u &&
            (cap < 16u || cap > 2048u || cap % 16u != 0u))
            throw new ArgumentException(
                "ReferenceEncodeMaxSide must be a multiple of 16 in 16..2048 " +
                "(or null / 0 for 768).", nameof(options));

        if (options.Flags != 0)
            throw new ArgumentException("Flags is reserved and must be 0.", nameof(options));
    }

    /// <summary>
    /// Mirrors <c>qzi.c</c>'s <c>no_path_separators()</c>: the name is joined
    /// onto <c>qwen21_lora_dir</c> by the engine, so it must never be able to
    /// escape that directory or be truncated by a fixed-size buffer.
    /// </summary>
    private static bool IsBareLoraName(string name)
    {
        if (string.IsNullOrEmpty(name) ||
            Encoding.UTF8.GetByteCount(name) > MaxLoraNameBytes ||
            name.Contains('/') || name.Contains('\\') || name.Contains(':') ||
            name.Contains("..", StringComparison.Ordinal))
            return false;
        foreach (char ch in name)
            if (ch < ' ' || ch == '\u007f') return false;
        return true;
    }

    /// <summary>Validates a Z-Image request.</summary>
    public static void Validate(ZImageOptions options)
    {
        ArgumentNullException.ThrowIfNull(options);
        ValidatePrompt(options.Prompt);
        ValidateCanvas(options.Width, options.Height, 16);

        string? checkpoint = options.Checkpoint;
        if (!string.IsNullOrEmpty(checkpoint))
        {
            if (checkpoint.Contains("fp4", StringComparison.OrdinalIgnoreCase))
                throw new ArgumentException(
                    "svdq-fp4 packs are not supported (the engine only decodes int4).",
                    nameof(options));
            if (checkpoint != "bf16" && checkpoint != "nunchaku" &&
                !checkpoint.StartsWith("nunchaku-", StringComparison.Ordinal))
                throw new ArgumentException(
                    $"Unknown Z-Image checkpoint '{checkpoint}'. Use bf16, nunchaku, " +
                    "or an id listed by the engine's pack scan.", nameof(options));
        }

        // LoRA applies to plain t2i as well as ControlNet / inpaint (eighth
        // additive ABI v1 increment); the same bare-name and scale rules hold
        // on every Z-Image entry point.
        ValidateLoraFields(options.Lora, options.LoraScale,
                           options.EffectiveLoraScale, nameof(options));
    }

    /// <summary>
    /// Validates a Z-Image Turbo Fun ControlNet Union request. Mirrors
    /// <c>qzi_validate_zimage_control()</c>: the ordinary Z-Image rules apply to
    /// the base request, plus the control image, type, scale and reserved flags.
    /// </summary>
    public static void Validate(ZImageControlOptions options)
    {
        ArgumentNullException.ThrowIfNull(options);
        Validate((ZImageOptions)options);

        QziRasterImage? control = options.ControlImage;
        if (control is null)
            throw new ArgumentException(
                "ControlImage is required for ControlNet generation.", nameof(options));
        if (control.Channels != 3)
            throw new ArgumentException(
                "ControlImage must be a 3-channel planar RGB image.", nameof(options));
        if (control.Width <= 0 || control.Height <= 0 ||
            control.Width > QziRasterImage.MaxSide ||
            control.Height > QziRasterImage.MaxSide ||
            (long)control.Width * control.Height > QziRasterImage.MaxPixels)
            throw new ArgumentException(
                $"ControlImage dimensions must be 1..{QziRasterImage.MaxSide} per side and " +
                "at most 2048*2048 total pixels.", nameof(options));

        string? type = options.EffectiveControlType;
        if (!ZImageControlOptions.IsValidControlType(type))
            throw new ArgumentException(
                "ControlType must be null/auto/pose/canny/depth/scribble/raw " +
                "(case-insensitive).", nameof(options));

        float scale = options.ControlScale;
        if (!float.IsFinite(scale) || (scale != 0.0f && (scale < 0.05f || scale > 2.0f)))
            throw new ArgumentException(
                "ControlScale must be 0 (engine default 0.65) or finite and in 0.05..2.0.",
                nameof(options));

        if (options.Flags != 0)
            throw new ArgumentException("Flags is reserved and must be 0.", nameof(options));
    }

    /// <summary>
    /// Validates a Z-Image Union 2.x inpaint request. Mirrors
    /// <c>qzi_validate_zimage_inpaint()</c>: the embedded ControlNet request
    /// runs through the ordinary control rules (including the reserved
    /// <c>Flags</c>), then the single-channel mask and its dimensions are
    /// checked. The mask is cover-fitted independently of the control image,
    /// so NO dimension equality between the two is required here (unlike
    /// <see cref="Validate(Qwen21EditOptions)"/>).
    /// </summary>
    public static void Validate(ZImageInpaintOptions options)
    {
        ArgumentNullException.ThrowIfNull(options);
        Validate((ZImageControlOptions)options);

        QziRasterImage? mask = options.Mask;
        if (mask is null)
            throw new ArgumentException(
                "Mask is required for Z-Image inpainting.", nameof(options));
        if (mask.Channels != 1)
            throw new ArgumentException(
                "Mask must be a single-channel 8-bit raster.", nameof(options));
        if (mask.Width <= 0 || mask.Height <= 0 ||
            mask.Width > QziRasterImage.MaxSide ||
            mask.Height > QziRasterImage.MaxSide ||
            (long)mask.Width * mask.Height > QziRasterImage.MaxPixels)
            throw new ArgumentException(
                $"Mask dimensions must be 1..{QziRasterImage.MaxSide} per side and " +
                "at most 2048*2048 total pixels.", nameof(options));
    }

    /// <summary>
    /// Validates a Qwen-Image 2.1 Fun ControlNet-Union request. Mirrors
    /// <c>qzi_validate_qwen21_control()</c>: the ordinary qwen21 rules apply
    /// to the embedded base request (including the LoRA fields), then the
    /// optional control image, control type / scale, optional inpaint source,
    /// mask and reserved flags are checked. At least one of
    /// <see cref="Qwen21ControlOptions.ControlImage"/> /
    /// <see cref="Qwen21ControlOptions.InpaintImage"/> is required, and a mask
    /// requires an inpaint source.
    /// </summary>
    public static void Validate(Qwen21ControlOptions options)
    {
        ArgumentNullException.ThrowIfNull(options);
        Validate((QwenImageOptions)options);

        if (options.ControlImage is null && options.InpaintImage is null)
            throw new ArgumentException(
                "At least one of ControlImage / InpaintImage is required for " +
                "Qwen-Image 2.1 ControlNet generation.", nameof(options));

        if (options.ControlImage is { } control)
            ValidateControlRaster(control, "ControlImage", nameof(options));
        if (options.InpaintImage is { } inpaint)
            ValidateControlRaster(inpaint, "InpaintImage", nameof(options));

        if (options.Mask is { } mask)
        {
            if (mask.Channels != 1)
                throw new ArgumentException(
                    "Mask must be a single-channel 8-bit raster.", nameof(options));
            ValidateControlDimensions(mask, "Mask", nameof(options));
            if (options.InpaintImage is null)
                throw new ArgumentException(
                    "Mask requires InpaintImage (the source image to preserve).",
                    nameof(options));
        }

        string? type = options.EffectiveControlType;
        if (!Qwen21ControlOptions.IsValidControlType(type))
            throw new ArgumentException(
                "ControlType must be null/auto/pose/canny/depth/hed/lineart/mlsd/" +
                "scribble/grayscale/raw (case-insensitive).", nameof(options));

        float scale = options.ControlScale;
        if (!float.IsFinite(scale) || (scale != 0.0f && (scale < 0.05f || scale > 2.0f)))
            throw new ArgumentException(
                "ControlScale must be 0 (engine default 1.0) or finite and in 0.05..2.0.",
                nameof(options));

        if (options.Flags != 0)
            throw new ArgumentException("Flags is reserved and must be 0.", nameof(options));
    }

    private static void ValidateControlRaster(QziRasterImage image, string label,
                                              string paramName)
    {
        if (image.Channels != 3)
            throw new ArgumentException(
                $"{label} must be a 3-channel planar RGB image.", paramName);
        ValidateControlDimensions(image, label, paramName);
    }

    private static void ValidateControlDimensions(QziRasterImage image, string label,
                                                  string paramName)
    {
        if (image.Width <= 0 || image.Height <= 0 ||
            image.Width > QziRasterImage.MaxSide ||
            image.Height > QziRasterImage.MaxSide ||
            (long)image.Width * image.Height > QziRasterImage.MaxPixels)
            throw new ArgumentException(
                $"{label} dimensions must be 1..{QziRasterImage.MaxSide} per side and " +
                "at most 2048*2048 total pixels.", paramName);
    }

    private static void ValidatePrompt(string? prompt)
    {
        if (string.IsNullOrEmpty(prompt))
            throw new ArgumentException("Prompt is required.", nameof(prompt));
        int bytes = Encoding.UTF8.GetByteCount(prompt);
        if (bytes > MaxPromptBytes)
            throw new ArgumentException(
                $"Prompt is {bytes} UTF-8 bytes; the limit is {MaxPromptBytes}.", nameof(prompt));
    }

    private static void ValidateCanvas(int width, int height, int multiple)
    {
        if (width <= 0 || height <= 0 || width % multiple != 0 || height % multiple != 0 ||
            width > MaxCanvasSide || height > MaxCanvasSide)
            throw new ArgumentException(
                $"Width and height must be multiples of {multiple} in 1..{MaxCanvasSide}.");
        if ((long)width * height > MaxCanvasPixels)
            throw new ArgumentException(
                $"Canvas {width}x{height} exceeds the 2048*2048 pixel limit.");
    }
}
