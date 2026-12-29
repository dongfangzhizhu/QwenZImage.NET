using QwenZImage.NET;
using QwenZImage.NET.Validation;

namespace QwenZImage.NET.WebUI;

/// <summary>
/// Converts the browser's flat JSON envelope into the library's strongly typed
/// request and applies the same managed validation as <see cref="QziClient"/>.
/// Invalid envelopes fail with <see cref="ArgumentException"/> so the HTTP layer
/// can answer 400 before any minute-scale model loading happens.
/// </summary>
public static class RequestMapper
{
    // Mirrors ZImageControlOptions' canonical control types. WebUI keeps its
    // own copy so an unknown control_type fails with the same clear "unknown
    // value" style as an unknown qwen21 tier, before the library validator runs.
    private static readonly HashSet<string> CanonicalControlTypes = new(StringComparer.Ordinal)
    {
        "auto", "pose", "canny", "depth", "scribble", "raw"
    };

    // Mirrors Qwen21ControlOptions' canonical control types (the Qwen-Image
    // 2.1 Fun ControlNet-Union vocabulary, a superset of the Z-Image one).
    private static readonly HashSet<string> CanonicalQwenControlTypes = new(StringComparer.Ordinal)
    {
        "auto", "pose", "canny", "depth", "hed", "lineart", "mlsd", "scribble",
        "grayscale", "raw"
    };

    public static GenerationOptions ToOptions(GenerateRequest request)
    {
        ArgumentNullException.ThrowIfNull(request);

        string model = string.IsNullOrWhiteSpace(request.Model)
            ? "qwen21"
            : request.Model.Trim().ToLowerInvariant();

        // Both spellings are accepted: an explicit edit model, or a plain
        // qwen21 request that simply carries a reference image. Scripts that
        // already post "qwen21" can opt into editing by adding one field.
        bool editAlias = model is "qwen21-edit" or "qwen21_edit" or "qwen-image-edit";
        if (editAlias) model = "qwen21";
        bool wantsEdit = editAlias || !string.IsNullOrWhiteSpace(request.ReferenceImage);

        // The fifth additive ABI v1 increment: identity references are
        // CONDITIONS, not an img2img start point. An explicit model alias or a
        // non-empty identity_refs array selects the dedicated entry point.
        bool identityAlias = model is "qwen21-identity" or "qwen21-identity-ref" or
            "qwen21-identity-refs" or "identity-ref" or "qwen-image-identity";
        if (identityAlias) model = "qwen21";
        bool hasIdentityRefs = request.IdentityRefs is { Count: > 0 };
        bool wantsIdentity = identityAlias || hasIdentityRefs;

        // The ninth additive ABI v1 increment: Qwen-Image 2.1 Fun ControlNet-
        // Union. Selected by an explicit "qwen21-control" model alias, or by a
        // plain qwen21 request that carries a control_image.
        bool qwenControlAlias = model is "qwen21-control" or "qwen21_control" or
            "qwen-image-control" or "qwen21-controlnet" or "qwen-image-controlnet";
        if (qwenControlAlias) model = "qwen21";

        // Z-Image Turbo Fun ControlNet Union is the Z-Image counterpart of the
        // edit mode: an explicit "zimage-control" model, or a plain zimage
        // request that simply carries a control_image. Z-Image Union 2.x inpaint
        // is a strict superset: an explicit "zimage-inpaint" model, or a
        // ControlNet request that also carries a mask_image.
        bool controlAlias = model is "zimage-control" or "zimage_control" or "z-image-control";
        bool inpaintAlias = model is "zimage-inpaint" or "zimage_inpaint" or "z-image-inpaint";
        if (controlAlias || inpaintAlias) model = "zimage";

        bool isQwenModel = model is "qwen21" or "qwen" or "qwen-image";
        bool isZImageModel = model is "zimage" or "z-image" or "z_image";

        bool hasControlImage = !string.IsNullOrWhiteSpace(request.ControlImage);
        bool hasMaskImage = !string.IsNullOrWhiteSpace(request.MaskImage);
        bool hasInpaintImage = !string.IsNullOrWhiteSpace(request.InpaintImage);
        // Z-Image ControlNet flags only apply to the Z-Image model; a qwen21
        // request with a control_image is Qwen-Image 2.1 ControlNet instead.
        bool wantsControl = isZImageModel && (controlAlias || hasControlImage);
        // control_image + mask_image together upgrade a Z-Image ControlNet job
        // to inpaint.
        bool wantsInpaint = isZImageModel && (inpaintAlias || (wantsControl && hasMaskImage));
        // Inpaint always carries a control image, so keep the ControlNet model /
        // edit-exclusion / capability gates applying to inpaint jobs as well.
        if (wantsInpaint) wantsControl = true;
        bool wantsQwenControl = qwenControlAlias || (isQwenModel && hasControlImage);
        if (!wantsQwenControl && hasInpaintImage)
            throw new ArgumentException(
                "inpaint_image requires control_image or model 'qwen21-control'.");

        if (wantsEdit && (wantsControl || wantsInpaint))
            throw new ArgumentException(
                "Image editing and Z-Image ControlNet are mutually exclusive features.");
        if (wantsEdit && wantsQwenControl)
            throw new ArgumentException(
                "Image editing and Qwen-Image 2.1 ControlNet are mutually exclusive features.");
        if (wantsIdentity && wantsEdit)
            throw new ArgumentException(
                "identity_refs and reference_image are mutually exclusive: identity_refs " +
                "injects identity conditions from noise, while reference_image is an " +
                "img2img starting point. Use one mode, not both.");
        if (wantsIdentity && (wantsControl || wantsInpaint))
            throw new ArgumentException(
                "Identity references and Z-Image ControlNet / inpaint are mutually " +
                "exclusive features.");
        if (wantsIdentity && wantsQwenControl)
            throw new ArgumentException(
                "Identity references and Qwen-Image 2.1 ControlNet are mutually " +
                "exclusive features.");
        if (wantsIdentity && !isQwenModel)
            throw new ArgumentException(
                "Identity references are a Qwen-Image 2.1 feature; use model " +
                "'qwen21-identity'.");
        if (identityAlias && !hasIdentityRefs)
            throw new ArgumentException(
                "identity_refs (1..10 PNG images) is required for model 'qwen21-identity'.");
        if (!wantsIdentity && (request.IdentityRefWeight is not null ||
                               request.ReferenceEncodeMaxSide is not null))
            throw new ArgumentException(
                "identity_ref_weight / reference_encode_max_side require identity_refs.");
        if (wantsEdit && !isQwenModel)
            throw new ArgumentException(
                "Image editing is a Qwen-Image 2.1 feature; use model 'qwen21-edit'.");
        if (wantsControl && !isZImageModel)
            throw new ArgumentException(
                "Z-Image ControlNet is a Z-Image feature; use model 'zimage-control'.");
        if (!wantsEdit && HasEditParameters(request, wantsControl || wantsQwenControl))
            throw new ArgumentException(
                "mask_image / strength / masking_strength and the advanced edit fields " +
                "(margin_*, model_mode, rgba) require reference_image.");
        if (!wantsControl && !wantsQwenControl && HasControlParameters(request))
            throw new ArgumentException(
                "control_type / control_scale require control_image.");

        GenerationOptions options = model switch
        {
            "qwen21" or "qwen" or "qwen-image" =>
                wantsIdentity ? MapQwen21IdentityRef(request)
                : wantsEdit ? MapQwen21Edit(request)
                : wantsQwenControl ? MapQwen21Control(request)
                : MapQwen21(request),
            "zimage" or "z-image" or "z_image" =>
                wantsInpaint ? MapZImageInpaint(request)
                : wantsControl ? MapZImageControl(request)
                : MapZImage(request),
            _ => throw new ArgumentException(
                $"Unknown model '{request.Model}'. Use 'qwen21', 'qwen21-edit', " +
                "'qwen21-control', 'zimage' or 'zimage-control'.")
        };

        RequestValidator.Validate(options);
        return options;
    }

    private static QwenImageOptions MapQwen21(GenerateRequest request)
    {
        QwenImageTier tier = request.Tier?.Trim().ToLowerInvariant() switch
        {
            null or "" or "turbo" => QwenImageTier.Turbo,
            "base" => QwenImageTier.Base,
            var other => throw new ArgumentException(
                $"Unknown qwen21 tier '{other}'. Use 'turbo' or 'base'.")
        };

        return new QwenImageOptions
        {
            Prompt = request.Prompt ?? string.Empty,
            Width = request.Width,
            Height = request.Height,
            Seed = request.Seed,
            Tier = tier,
            Steps = request.Steps,
            Guidance = request.Guidance,
            NegativePrompt = NullIfBlank(request.NegativePrompt),
            Lora = NullIfBlank(request.Lora),
            LoraScale = request.LoraScale
        };
    }

    /// <summary>
    /// Decodes identity_refs into planar RGB rasters. Each entry may be a PNG
    /// data URL, plain base64, or a local PNG path (Wan2GP-style absolute
    /// paths); the local-path form keeps scripted callers from having to
    /// base64-encode every reference by hand.
    /// </summary>
    private static Qwen21IdentityRefOptions MapQwen21IdentityRef(GenerateRequest request)
    {
        List<string> sources = request.IdentityRefs!;
        if (sources.Count is < 1 or > Qwen21IdentityRef.MaxReferences)
            throw new ArgumentException(
                $"identity_refs must contain 1..{Qwen21IdentityRef.MaxReferences} images; " +
                $"got {sources.Count}.");

        List<QziRasterImage> references = new(sources.Count);
        foreach (string source in sources)
        {
            if (string.IsNullOrWhiteSpace(source))
                throw new ArgumentException("identity_refs contains an empty entry.");
            references.Add(DecodeReference(source.Trim()));
        }

        QwenImageOptions common = MapQwen21(request);
        return new Qwen21IdentityRefOptions
        {
            Prompt = common.Prompt,
            Width = common.Width,
            Height = common.Height,
            Seed = common.Seed,
            Tier = common.Tier,
            Steps = common.Steps,
            Guidance = common.Guidance,
            NegativePrompt = common.NegativePrompt,
            Lora = common.Lora,
            LoraScale = common.LoraScale,
            References = references,
            IdentityRefWeight = request.IdentityRefWeight,
            ReferenceEncodeMaxSide = request.ReferenceEncodeMaxSide,
            Flags = 0
        };
    }

    /// <summary>
    /// Opt-in environment variable allowing <c>identity_refs</c> entries over the
    /// HTTP API to reference local PNG filesystem paths. Disabled by default so
    /// an exposed WebUI cannot be used to read arbitrary files from disk.
    /// </summary>
    public const string AllowLocalPathsVariable = "QZI_WEBUI_ALLOW_LOCAL_PATHS";

    private static QziRasterImage DecodeReference(string source)
    {
        // Data URLs and standard PNG base64 both start with the same PNG
        // signature bytes ("iVBORw0KGgo").
        if (source.StartsWith("data:", StringComparison.OrdinalIgnoreCase) ||
            source.StartsWith("iVBORw0KGgo", StringComparison.Ordinal))
            return QziRasterImage.FromPngBase64(source);

        bool looksLikePath = Path.IsPathRooted(source) ||
            source.Contains(Path.DirectorySeparatorChar) ||
            source.Contains(Path.AltDirectorySeparatorChar) ||
            source.Contains('\\') ||
            File.Exists(source);
        if (looksLikePath)
        {
            string? allow = Environment.GetEnvironmentVariable(AllowLocalPathsVariable);
            if (string.Equals(allow?.Trim(), "1", StringComparison.Ordinal))
                return QziRasterImage.FromPngFile(source);
            throw new ArgumentException(
                "Local filesystem paths in identity_refs are disabled over the HTTP API " +
                "for security. Send base64 PNG data URLs, or set " +
                $"{AllowLocalPathsVariable}=1 for trusted local-only scripted callers.");
        }
        return QziRasterImage.FromPngBase64(source);
    }

    /// <summary>
    /// Qwen-Image 2.1 Fun ControlNet-Union: copies the common t2i fields from
    /// <see cref="MapQwen21"/> (including LoRA, which composes with ControlNet
    /// through the embedded base request) and decodes the optional control
    /// guide, inpaint source and mask. At least one of control_image /
    /// inpaint_image is required; the library validator enforces that plus the
    /// mask -> inpaint_image dependency and the control type / scale bounds.
    /// </summary>
    private static Qwen21ControlOptions MapQwen21Control(GenerateRequest request)
    {
        string? controlData = NullIfBlank(request.ControlImage);
        string? inpaintData = NullIfBlank(request.InpaintImage);
        if (controlData is null && inpaintData is null)
            throw new ArgumentException(
                "control_image and/or inpaint_image (a base64 PNG) is required for " +
                "Qwen-Image 2.1 ControlNet.");

        string? type = NormalizeControlType(request.ControlType);
        if (type is not null && !CanonicalQwenControlTypes.Contains(type))
            throw new ArgumentException(
                $"Unknown control_type '{request.ControlType}'. Use auto, pose, " +
                "canny, depth, hed, lineart, mlsd, scribble, grayscale or raw.");

        string? maskData = NullIfBlank(request.MaskImage);
        QwenImageOptions common = MapQwen21(request);
        return new Qwen21ControlOptions
        {
            Prompt = common.Prompt,
            Width = common.Width,
            Height = common.Height,
            Seed = common.Seed,
            Tier = common.Tier,
            Steps = common.Steps,
            Guidance = common.Guidance,
            NegativePrompt = common.NegativePrompt,
            Lora = common.Lora,
            LoraScale = common.LoraScale,
            ControlImage = controlData is null
                ? null
                : QziRasterImage.FromPngBase64(controlData),
            ControlType = type,
            // null (or an explicit 0) is the ABI sentinel for the engine
            // default 1.0; other values are validated in 0.05..2.0.
            ControlScale = request.ControlScale ?? 0.0f,
            InpaintImage = inpaintData is null
                ? null
                : QziRasterImage.FromPngBase64(inpaintData),
            Mask = maskData is null
                ? null
                : QziRasterImage.FromPngBase64(maskData, mask: true),
            Flags = 0
        };
    }

    /// <summary>
    /// Decodes the browser's PNG data URLs into planar rasters. Copying the
    /// common fields from <see cref="MapQwen21"/> keeps t2i and edit validation
    /// from drifting apart.
    /// </summary>
    private static GenerationOptions MapQwen21Edit(GenerateRequest request)
    {
        string reference = NullIfBlank(request.ReferenceImage)
            ?? throw new ArgumentException(
                "reference_image (a base64 PNG) is required for image editing.");
        if (!string.IsNullOrWhiteSpace(request.MaskImage) &&
            string.IsNullOrWhiteSpace(request.ReferenceImage))
            throw new ArgumentException("mask_image requires reference_image.");

        QwenImageOptions common = MapQwen21(request);
        QziRasterImage raster = QziRasterImage.FromPngBase64(reference);
        string? maskData = NullIfBlank(request.MaskImage);
        QziRasterImage? mask = maskData is null
            ? null
            : QziRasterImage.FromPngBase64(maskData, mask: true);

        // With no painted mask the whole image follows the denoising strength;
        // sending masking_strength in that case would be silently dropped.
        if (mask is null && request.MaskingStrength is not null)
            throw new ArgumentException(
                "masking_strength requires mask_image; without a mask there is no " +
                "region to restore from the reference.");
        float? masking = mask is null ? null : request.MaskingStrength;

        // No advanced field: keep the ordinary edit request on the second ABI
        // increment so older native libraries can still serve the job.
        if (!HasAdvancedParameters(request))
            return new Qwen21EditOptions
            {
                Prompt = common.Prompt,
                Width = common.Width,
                Height = common.Height,
                Seed = common.Seed,
                Tier = common.Tier,
                Steps = common.Steps,
                Guidance = common.Guidance,
                NegativePrompt = common.NegativePrompt,
                Lora = common.Lora,
                LoraScale = common.LoraScale,
                Reference = raster,
                Mask = mask,
                Strength = request.Strength,
                MaskingStrength = masking
            };

        Qwen21EditMode modelMode = request.ModelMode switch
        {
            null or 0 => Qwen21EditMode.MaskedDenoising,
            2 => Qwen21EditMode.LanPaint2,
            3 => Qwen21EditMode.LanPaint5,
            4 => Qwen21EditMode.LanPaint10,
            5 => Qwen21EditMode.LanPaint15,
            var other => throw new ArgumentException(
                $"Unknown model_mode '{other}'. Use 0 (masked denoising) or " +
                "2/3/4/5 (LanPaint 2/5/10/15).")
        };
        if (request.Rgba is not (null or 0 or 1))
            throw new ArgumentException("rgba must be 0 or 1.", nameof(request));

        // The library validator re-checks 32-pixel alignment, the residual
        // source rectangle, LanPaint's mask requirement and the mutual
        // exclusion with outpainting; the mapper only converts the JSON types.
        return new Qwen21EditExOptions
        {
            Prompt = common.Prompt,
            Width = common.Width,
            Height = common.Height,
            Seed = common.Seed,
            Tier = common.Tier,
            Steps = common.Steps,
            Guidance = common.Guidance,
            NegativePrompt = common.NegativePrompt,
            Lora = common.Lora,
            LoraScale = common.LoraScale,
            Reference = raster,
            Mask = mask,
            Strength = request.Strength,
            MaskingStrength = masking,
            MarginTop = Margin(request.MarginTop, "margin_top"),
            MarginBottom = Margin(request.MarginBottom, "margin_bottom"),
            MarginLeft = Margin(request.MarginLeft, "margin_left"),
            MarginRight = Margin(request.MarginRight, "margin_right"),
            ModelMode = modelMode,
            Rgba = request.Rgba == 1,
            Flags = 0
        };
    }

    private static uint Margin(int? value, string name)
    {
        if (value is null) return 0u;
        if (value < 0) throw new ArgumentException($"{name} must be non-negative.");
        return (uint)value.Value;
    }

    private static bool HasAdvancedParameters(GenerateRequest request)
        => request.MarginTop is not null || request.MarginBottom is not null ||
           request.MarginLeft is not null || request.MarginRight is not null ||
           request.ModelMode is not null || request.Rgba is not null;

    private static bool HasEditParameters(GenerateRequest request, bool wantsControl)
        // mask_image is a Z-Image inpaint field when a control request is
        // present, so it must not be mistaken for a Qwen edit parameter there.
        => (!wantsControl && !string.IsNullOrWhiteSpace(request.MaskImage)) ||
           request.Strength is not null || request.MaskingStrength is not null ||
           HasAdvancedParameters(request);

    private static ZImageOptions MapZImage(GenerateRequest request)
        => new()
        {
            Prompt = request.Prompt ?? string.Empty,
            Width = request.Width,
            Height = request.Height,
            Seed = request.Seed,
            Checkpoint = NullIfBlank(request.Checkpoint) ?? "bf16",
            Lora = NullIfBlank(request.Lora),
            LoraScale = request.LoraScale
        };

    /// <summary>
    /// Decodes the browser's control-image PNG data URL into a planar RGB
    /// raster. Copying the common fields from <see cref="MapZImage"/> keeps t2i
    /// and ControlNet validation from drifting apart. By the time a job reaches
    /// this mapper the guide has already been built by
    /// <c>POST /api/preprocess</c> (canny / scribble / depth / pose / gray), or
    /// the caller deliberately supplied a ready-made guide with
    /// <c>control_type=raw</c>. The core NuGet library keeps the C ABI's raw
    /// raster contract and never estimates edges, poses or depth itself. The
    /// library validator still checks the type whitelist, scale bounds, flags
    /// and raster dimensions.
    /// </summary>
    private static ZImageControlOptions MapZImageControl(GenerateRequest request)
    {
        string controlData = NullIfBlank(request.ControlImage)
            ?? throw new ArgumentException(
                "control_image (a base64 PNG) is required for Z-Image ControlNet.");

        ZImageOptions common = MapZImage(request);
        QziRasterImage raster = QziRasterImage.FromPngBase64(controlData);

        string? type = NormalizeControlType(request.ControlType);
        if (type is not null && !CanonicalControlTypes.Contains(type))
            throw new ArgumentException(
                $"Unknown control_type '{request.ControlType}'. Use auto, pose, " +
                "canny, depth, scribble or raw.");

        return new ZImageControlOptions
        {
            Prompt = common.Prompt,
            Width = common.Width,
            Height = common.Height,
            Seed = common.Seed,
            Checkpoint = common.Checkpoint,
            // LoRA on ControlNet requires the eighth additive ABI v1
            // increment; the capability gate in /api/jobs rejects it with a
            // 400 when the loaded library lacks the combined export.
            Lora = common.Lora,
            LoraScale = common.LoraScale,
            ControlImage = raster,
            ControlType = type,
            // null (or an explicit 0) is the ABI sentinel for the engine
            // default 0.65; other values are validated in 0.05..2.0.
            ControlScale = request.ControlScale ?? 0.0f,
            Flags = 0
        };
    }

    /// <summary>
    /// Z-Image Union 2.x inpaint: copies every ControlNet field from
    /// <see cref="MapZImageControl"/> (prompt, checkpoint, seed, control image,
    /// type, scale and flags) and additionally decodes the brush mask
    /// (white = repaint, black = keep) into a single-channel raster. Both the
    /// control image and the mask are required; the library validator checks
    /// the raster dimensions and control metadata.
    /// </summary>
    private static ZImageInpaintOptions MapZImageInpaint(GenerateRequest request)
    {
        string controlData = NullIfBlank(request.ControlImage)
            ?? throw new ArgumentException(
                "control_image (a base64 PNG) is required for Z-Image inpaint.");
        string maskData = NullIfBlank(request.MaskImage)
            ?? throw new ArgumentException(
                "mask_image (a base64 PNG) is required for Z-Image inpaint.");

        ZImageOptions common = MapZImage(request);
        QziRasterImage control = QziRasterImage.FromPngBase64(controlData);
        QziRasterImage mask = QziRasterImage.FromPngBase64(maskData, mask: true);

        string? type = NormalizeControlType(request.ControlType);
        if (type is not null && !CanonicalControlTypes.Contains(type))
            throw new ArgumentException(
                $"Unknown control_type '{request.ControlType}'. Use auto, pose, " +
                "canny, depth, scribble or raw.");

        return new ZImageInpaintOptions
        {
            Prompt = common.Prompt,
            Width = common.Width,
            Height = common.Height,
            Seed = common.Seed,
            Checkpoint = common.Checkpoint,
            // Same as MapZImageControl: forwarded to the combined
            // inpaint + LoRA entry point, gated by the capability check.
            Lora = common.Lora,
            LoraScale = common.LoraScale,
            ControlImage = control,
            ControlType = type,
            ControlScale = request.ControlScale ?? 0.0f,
            Flags = 0,
            Mask = mask
        };
    }

    private static bool HasControlParameters(GenerateRequest request)
        => !string.IsNullOrWhiteSpace(request.ControlType) ||
           request.ControlScale is not null;

    private static string? NormalizeControlType(string? value)
        => string.IsNullOrWhiteSpace(value) ? null : value.Trim().ToLowerInvariant();

    private static string? NullIfBlank(string? value)
        => string.IsNullOrWhiteSpace(value) ? null : value.Trim();
}
