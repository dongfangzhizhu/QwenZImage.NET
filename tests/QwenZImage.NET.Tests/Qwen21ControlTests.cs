using System.Runtime.InteropServices;
using QwenZImage.NET.Native;
using QwenZImage.NET.Validation;
using Xunit;

namespace QwenZImage.NET.Tests;

/// <summary>
/// Ninth additive ABI v1 increment: Qwen-Image 2.1 Fun ControlNet-Union
/// (VACE-style 129-channel conditioning). Layout / validation / capability
/// tests always run; generation tests require the matching reference DLL and
/// FAIL when a stale native library is staged instead of silently skipping.
/// </summary>
public class Qwen21ControlTests
{
    private static readonly byte[] PngSignature = [137, 80, 78, 71, 13, 10, 26, 10];
    private const string Adapter = "qwen_image_2.1_DMD2-2steps.safetensors";

    private static QziRasterImage SolidRgb(int size = 32, byte value = 0x33)
        => QziRasterImage.FromPlanar(
            Enumerable.Repeat(value, size * size * 3).ToArray(), size, size, 3);

    private static QziRasterImage SolidMask(int size = 32, byte value = 0xFF)
        => QziRasterImage.SolidMask(size, size, value);

    private static Qwen21ControlOptions Control(int size = 32, string? lora = null,
                                                float? scale = null)
        => new()
        {
            Prompt = "a pose-controlled red fox",
            Width = size,
            Height = size,
            Seed = 42,
            ControlImage = SolidRgb(size),
            Lora = lora,
            LoraScale = scale
        };

    private static Qwen21ControlOptions Inpaint(int size = 32, string? lora = null)
        => new()
        {
            Prompt = "repaint the masked region with a red fox",
            Width = size,
            Height = size,
            Seed = 42,
            InpaintImage = SolidRgb(size),
            Mask = SolidMask(size),
            Lora = lora
        };

    private static QziClientOptions ClientOptions()
    {
        QziClientOptions baseline = NativeTestLibrary.Options();
        return new QziClientOptions
        {
            NativeLibraryPath = baseline.NativeLibraryPath,
            Qwen21Directory = baseline.Qwen21Directory,
            ZImageDirectory = baseline.ZImageDirectory,
            CacheDirectory = baseline.CacheDirectory,
            Qwen21ControlDirectory = ".",
            Qwen21LoraDirectory = "."
        };
    }

    private static QziClient RequireClient()
    {
        Assert.True(NativeTestLibrary.IsAvailable,
            "reference native library not found; build with scripts/build-native.ps1 " +
            "and stage it with scripts/stage-native.ps1");
        QziClient client = new(ClientOptions());
        if (client.SupportsQwen21Control) return client;
        client.Dispose();
        throw new InvalidOperationException(
            "the staged QwenZImageNative.dll is stale: it does not advertise " +
            "QZI_FEATURE_QWEN21_CONTROL. Rebuild the reference backend with " +
            "scripts/build-native.ps1 and restage it with scripts/stage-native.ps1. " +
            "Generation tests must never silently turn into no-ops.");
    }

    // ------------------------------------------------------------- layout

    [Fact]
    public unsafe void Control_Request_Layout_Matches_The_C_Struct()
    {
        // qwen21 base request = 72 bytes; control request = 72 + control ptr /
        // dims / type / scale (28, padded to 32) + inpaint ptr / dims (16) +
        // mask ptr / dims (16) + flags (4, padded) = 144 bytes.
        Assert.Equal(72, sizeof(QziQwen21Request));
        Assert.Equal(144, sizeof(QziQwen21ControlRequest));
        Assert.Equal(144, Marshal.SizeOf<QziQwen21ControlRequest>());
        Assert.Equal(0, (int)Marshal.OffsetOf<QziQwen21ControlRequest>("Base"));
        Assert.Equal(72, (int)Marshal.OffsetOf<QziQwen21ControlRequest>("ControlRgb"));
        Assert.Equal(80, (int)Marshal.OffsetOf<QziQwen21ControlRequest>("ControlWidth"));
        Assert.Equal(84, (int)Marshal.OffsetOf<QziQwen21ControlRequest>("ControlHeight"));
        Assert.Equal(88, (int)Marshal.OffsetOf<QziQwen21ControlRequest>("ControlType"));
        Assert.Equal(96, (int)Marshal.OffsetOf<QziQwen21ControlRequest>("ControlScale"));
        Assert.Equal(104, (int)Marshal.OffsetOf<QziQwen21ControlRequest>("InpaintRgb"));
        Assert.Equal(112, (int)Marshal.OffsetOf<QziQwen21ControlRequest>("InpaintWidth"));
        Assert.Equal(116, (int)Marshal.OffsetOf<QziQwen21ControlRequest>("InpaintHeight"));
        Assert.Equal(120, (int)Marshal.OffsetOf<QziQwen21ControlRequest>("Mask"));
        Assert.Equal(128, (int)Marshal.OffsetOf<QziQwen21ControlRequest>("MaskWidth"));
        Assert.Equal(132, (int)Marshal.OffsetOf<QziQwen21ControlRequest>("MaskHeight"));
        Assert.Equal(136, (int)Marshal.OffsetOf<QziQwen21ControlRequest>("Flags"));
    }

    [Fact]
    public unsafe void Control_Layout_Matches_The_Native_Export()
    {
        using QziClient client = RequireClient();

        IntPtr handle = NativeLibraryLoader.Handle;
        Assert.NotEqual(IntPtr.Zero, handle);
        Assert.True(NativeLibrary.TryGetExport(handle, "qzi_qwen21_control_layout",
                                               out IntPtr layout));
        Assert.Equal((nuint)sizeof(QziQwen21ControlRequest),
                     ((delegate* unmanaged<nuint>)layout)());
        Assert.Equal((nuint)sizeof(QziQwen21ControlRequest),
                     NativeMethods.Qwen21ControlLayout());
        Assert.True(NativeLibrary.TryGetExport(handle,
                                               "qzi_generate_qwen21_control", out _));
    }

    // --------------------------------------------------------- capability

    [Fact]
    public void Control_Feature_Bit_Is_Additive_0x100()
    {
        Assert.Equal(0x100u, NativeMethods.FeatureQwen21Control);
        Assert.Equal(0u, NativeMethods.FeatureQwen21Control &
                         (NativeMethods.FeatureQwen21Edit |
                          NativeMethods.FeatureQwen21EditAdv |
                          NativeMethods.FeatureZImageControl |
                          NativeMethods.FeatureZImageInpaint |
                          NativeMethods.FeatureQwen21IdentityRef |
                          NativeMethods.FeatureLowVram |
                          NativeMethods.FeatureZImageLora |
                          NativeMethods.FeatureZImageLoraControl));
    }

    [Fact]
    public void Control_Capability_Matches_The_Abi_Guard()
    {
        if (!NativeTestLibrary.IsAvailable) return;
        using QziClient client = new(ClientOptions());
        Assert.Equal(client.SupportsQwen21Control, AbiGuard.Qwen21ControlSupported);
    }

    // --------------------------------------------------------- validation

    [Fact]
    public void Control_Validator_Accepts_Valid_Combinations()
    {
        RequestValidator.Validate(Control());
        RequestValidator.Validate(Control(lora: Adapter, scale: 1.0f));
        RequestValidator.Validate(Inpaint());
        RequestValidator.Validate(new Qwen21ControlOptions
        {
            Prompt = "control and inpaint together",
            Width = 32,
            Height = 32,
            ControlImage = SolidRgb(32),
            ControlType = "PoSe",
            ControlScale = 1.25f,
            InpaintImage = SolidRgb(32, 0x44),
            Mask = SolidMask(32)
        });
    }

    [Fact]
    public void Control_Validator_Rejects_Invalid_Requests()
    {
        // At least one of ControlImage / InpaintImage is required.
        Assert.Throws<ArgumentException>(() => RequestValidator.Validate(
            new Qwen21ControlOptions { Prompt = "a", Width = 32, Height = 32 }));

        // Mask requires the inpaint source.
        Assert.Throws<ArgumentException>(() => RequestValidator.Validate(
            Control() with { Mask = SolidMask() }));

        // Control image must be 3-channel RGB.
        Assert.Throws<ArgumentException>(() => RequestValidator.Validate(
            Control() with { ControlImage = SolidMask() }));
        Assert.Throws<ArgumentException>(() => RequestValidator.Validate(
            Inpaint() with { InpaintImage = SolidMask() }));

        // Control type vocabulary is the Qwen-Image 2.1 Union list.
        Assert.Throws<ArgumentException>(() => RequestValidator.Validate(
            Control() with { ControlType = "hog" }));
        Assert.Throws<ArgumentException>(() => RequestValidator.Validate(
            Control() with { ControlType = "hog" }));

        // Scale: 0 is the engine-default sentinel; else finite in 0.05..2.0.
        Assert.Throws<ArgumentException>(() => RequestValidator.Validate(
            Control() with { ControlScale = 0.01f }));
        Assert.Throws<ArgumentException>(() => RequestValidator.Validate(
            Control() with { ControlScale = 2.1f }));
        Assert.Throws<ArgumentException>(() => RequestValidator.Validate(
            Control() with { ControlScale = float.NaN }));

        // Reserved flags must be zero.
        Assert.Throws<ArgumentException>(() => RequestValidator.Validate(
            Control() with { Flags = 1 }));

        // LoRA rules are inherited from QwenImageOptions.
        Assert.Throws<ArgumentException>(() => RequestValidator.Validate(
            Control(lora: "../escape.safetensors")));
        Assert.Throws<ArgumentException>(() => RequestValidator.Validate(
            Control(lora: Adapter, scale: 5.0f)));
        Assert.Throws<ArgumentException>(() => RequestValidator.Validate(
            Control(lora: null, scale: 1.0f)));
    }

    [Fact]
    public void Control_Defaults_Expose_Effective_Values()
    {
        Qwen21ControlOptions defaults = Control();
        Assert.Equal(GenerationModel.Qwen21, defaults.Model);
        Assert.Null(defaults.ControlType);
        Assert.Null(defaults.EffectiveControlType);
        Assert.Equal(0f, defaults.ControlScale);
        Assert.Equal(1.0f, defaults.EffectiveControlScale);

        Qwen21ControlOptions typed = Control() with { ControlType = " LineArt ", ControlScale = 0.75f };
        Assert.Equal("lineart", typed.EffectiveControlType);
        Assert.Equal(0.75f, typed.EffectiveControlScale);
    }

    // --------------------------------------------------------- generation

    [Fact]
    public void Control_Generation_Is_Deterministic_And_Input_Sensitive()
    {
        using QziClient client = RequireClient();

        List<GenerationProgress> progress = [];
        var collector = new CollectingProgress<GenerationProgress>(progress);
        using GenerationResult plain = client.GenerateQwen21Control(Control(), collector);

        Assert.Equal(PngSignature, plain.PngSpan[..8].ToArray());
        Assert.Equal(32, plain.Width);
        Assert.Equal(32, plain.Height);
        Assert.Equal(42ul, plain.Seed);
        Assert.Equal(GenerationModel.Qwen21, plain.Model);
        Assert.Contains(progress, p => p.Phase == GenerationPhase.ImageEncode);
        Assert.Contains(progress, p => p.Phase == GenerationPhase.Dit);

        using GenerationResult again = client.GenerateQwen21Control(Control());
        Assert.Equal(plain.PngSpan.ToArray(), again.PngSpan.ToArray());

        // A different control image changes the result.
        using GenerationResult otherImage = client.GenerateQwen21Control(
            Control() with { ControlImage = SolidRgb(32, 0x99) });
        Assert.NotEqual(plain.PngSpan.ToArray(), otherImage.PngSpan.ToArray());

        // Control type and scale both fold into the reference backend output.
        using GenerationResult otherType = client.GenerateQwen21Control(
            Control() with { ControlType = "canny" });
        Assert.NotEqual(plain.PngSpan.ToArray(), otherType.PngSpan.ToArray());
        using GenerationResult otherScale = client.GenerateQwen21Control(
            Control() with { ControlScale = 1.25f });
        Assert.NotEqual(plain.PngSpan.ToArray(), otherScale.PngSpan.ToArray());
    }

    [Fact]
    public void Control_Generation_Combines_Inpaint_Mask_And_Lora()
    {
        using QziClient client = RequireClient();

        using GenerationResult control = client.GenerateQwen21Control(Control());
        using GenerationResult inpaint = client.GenerateQwen21Control(Inpaint());
        Assert.Equal(PngSignature, inpaint.PngSpan[..8].ToArray());
        Assert.NotEqual(control.PngSpan.ToArray(), inpaint.PngSpan.ToArray());

        using GenerationResult otherMask = client.GenerateQwen21Control(
            Inpaint() with { Mask = SolidMask(32, 0x00) });
        Assert.NotEqual(inpaint.PngSpan.ToArray(), otherMask.PngSpan.ToArray());

        using GenerationResult withLora = client.GenerateQwen21Control(Control(lora: Adapter));
        Assert.NotEqual(control.PngSpan.ToArray(), withLora.PngSpan.ToArray());
        using GenerationResult loraAgain = client.GenerateQwen21Control(Control(lora: Adapter));
        Assert.Equal(withLora.PngSpan.ToArray(), loraAgain.PngSpan.ToArray());
        using GenerationResult loraScale = client.GenerateQwen21Control(
            Control(lora: Adapter, scale: 0.5f));
        Assert.NotEqual(withLora.PngSpan.ToArray(), loraScale.PngSpan.ToArray());

        // Clearing the adapter restores the plain ControlNet bytes.
        using GenerationResult cleared = client.GenerateQwen21Control(Control());
        Assert.Equal(control.PngSpan.ToArray(), cleared.PngSpan.ToArray());
    }

    [Fact]
    public async Task Control_Async_WriteTo_And_Dispatch_Map_To_The_Control_Entry()
    {
        using QziClient client = RequireClient();

        Qwen21ControlOptions control = Control(lora: Adapter);
        using GenerationResult direct = client.Generate(control); // dispatch switch
        using GenerationResult typed = client.GenerateQwen21Control(control);
        Assert.Equal(direct.PngSpan.ToArray(), typed.PngSpan.ToArray());

        using MemoryStream stream = new();
        client.WriteTo(stream, control); // zero-copy path
        Assert.Equal(direct.PngSpan.ToArray(), stream.ToArray());

        using GenerationResult asyncResult =
            await client.GenerateQwen21ControlAsync(control);
        Assert.Equal(direct.PngSpan.ToArray(), asyncResult.PngSpan.ToArray());
    }

    private sealed class CollectingProgress<T>(List<T> items) : IProgress<T>
    {
        public void Report(T value) => items.Add(value);
    }
}
