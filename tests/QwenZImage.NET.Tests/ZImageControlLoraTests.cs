using System.Runtime.InteropServices;
using QwenZImage.NET.Native;
using QwenZImage.NET.Validation;
using Xunit;

namespace QwenZImage.NET.Tests;

/// <summary>
/// Eighth additive ABI v1 increment: Z-Image ControlNet / inpaint combined
/// with a LoRA adapter, against the deterministic reference backend. Layout /
/// validation / capability tests always run; generation tests require the
/// matching reference DLL and FAIL when a stale native library is staged
/// instead of silently skipping.
/// </summary>
public class ZImageControlLoraTests
{
    private static readonly byte[] PngSignature = [137, 80, 78, 71, 13, 10, 26, 10];
    private const string Adapter = "nf2-dedistill-lora.safetensors";

    private static QziRasterImage SolidRgb(int size = 32, byte value = 0x33)
        => QziRasterImage.FromPlanar(
            Enumerable.Repeat(value, size * size * 3).ToArray(), size, size, 3);

    private static QziRasterImage SolidMask(int size = 32, byte value = 0xFF)
        => QziRasterImage.SolidMask(size, size, value);

    private static ZImageControlOptions Control(int size = 32, string? lora = null,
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

    private static ZImageInpaintOptions Inpaint(int size = 32, string? lora = null,
                                                float? scale = null)
        => new()
        {
            Prompt = "repaint the masked region with a red fox",
            Width = size,
            Height = size,
            Seed = 42,
            ControlImage = SolidRgb(size),
            Mask = SolidMask(size),
            Lora = lora,
            LoraScale = scale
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
            ZImageControlDirectory = ".",
            ZImageLoraDirectory = "."
        };
    }

    private static QziClient RequireClient()
    {
        Assert.True(NativeTestLibrary.IsAvailable,
            "reference native library not found; build with scripts/build-native.ps1 " +
            "and stage it with scripts/stage-native.ps1");
        QziClient client = new(ClientOptions());
        if (client.SupportsZImageControlLora) return client;
        client.Dispose();
        throw new InvalidOperationException(
            "the staged QwenZImageNative.dll is stale: it does not advertise " +
            "QZI_FEATURE_ZIMAGE_LORA_CONTROL. Rebuild the reference backend with " +
            "scripts/build-native.ps1 and restage it with scripts/stage-native.ps1. " +
            "Generation tests must never silently turn into no-ops.");
    }

    // ------------------------------------------------------------- layout

    [Fact]
    public unsafe void ControlLora_Request_Layout_Matches_The_C_Struct()
    {
        // ControlNet request = 72 bytes, LoRA request = 72 + ptr(8) + scale(4)
        // + flags(4) = 88. Inpaint request = 96, inpaint + LoRA = 96 + 16 = 112.
        Assert.Equal(72, sizeof(QziZImageControlRequest));
        Assert.Equal(88, sizeof(QziZImageControlLoraRequest));
        Assert.Equal(sizeof(QziZImageControlRequest) + 16,
                     sizeof(QziZImageControlLoraRequest));
        Assert.Equal(88, Marshal.SizeOf<QziZImageControlLoraRequest>());
        Assert.Equal(0, (int)Marshal.OffsetOf<QziZImageControlLoraRequest>("Base"));
        Assert.Equal(72, (int)Marshal.OffsetOf<QziZImageControlLoraRequest>("Lora"));
        Assert.Equal(80, (int)Marshal.OffsetOf<QziZImageControlLoraRequest>("LoraScale"));
        Assert.Equal(84, (int)Marshal.OffsetOf<QziZImageControlLoraRequest>("Flags"));

        Assert.Equal(96, sizeof(QziZImageInpaintRequest));
        Assert.Equal(112, sizeof(QziZImageInpaintLoraRequest));
        Assert.Equal(sizeof(QziZImageInpaintRequest) + 16,
                     sizeof(QziZImageInpaintLoraRequest));
        Assert.Equal(112, Marshal.SizeOf<QziZImageInpaintLoraRequest>());
        Assert.Equal(0, (int)Marshal.OffsetOf<QziZImageInpaintLoraRequest>("Base"));
        Assert.Equal(96, (int)Marshal.OffsetOf<QziZImageInpaintLoraRequest>("Lora"));
        Assert.Equal(104, (int)Marshal.OffsetOf<QziZImageInpaintLoraRequest>("LoraScale"));
        Assert.Equal(108, (int)Marshal.OffsetOf<QziZImageInpaintLoraRequest>("Flags"));
    }

    [Fact]
    public unsafe void ControlLora_Layout_Matches_The_Native_Export()
    {
        using QziClient client = RequireClient();

        IntPtr handle = NativeLibraryLoader.Handle;
        Assert.NotEqual(IntPtr.Zero, handle);
        Assert.True(NativeLibrary.TryGetExport(handle, "qzi_zimage_control_lora_layout",
                                               out IntPtr controlLayout));
        Assert.True(NativeLibrary.TryGetExport(handle, "qzi_zimage_inpaint_lora_layout",
                                               out IntPtr inpaintLayout));
        Assert.Equal((nuint)sizeof(QziZImageControlLoraRequest),
                     ((delegate* unmanaged<nuint>)controlLayout)());
        Assert.Equal((nuint)sizeof(QziZImageInpaintLoraRequest),
                     ((delegate* unmanaged<nuint>)inpaintLayout)());
        Assert.Equal((nuint)sizeof(QziZImageControlLoraRequest),
                     NativeMethods.ZImageControlLoraLayout());
        Assert.Equal((nuint)sizeof(QziZImageInpaintLoraRequest),
                     NativeMethods.ZImageInpaintLoraLayout());
        Assert.True(NativeLibrary.TryGetExport(handle,
                                               "qzi_generate_zimage_control_lora", out _));
        Assert.True(NativeLibrary.TryGetExport(handle,
                                               "qzi_generate_zimage_inpaint_lora", out _));
    }

    // --------------------------------------------------------- capability

    [Fact]
    public void ControlLora_Feature_Bit_Is_Additive_0x80()
    {
        Assert.Equal(0x80u, NativeMethods.FeatureZImageLoraControl);
        Assert.Equal(0u, NativeMethods.FeatureZImageLoraControl &
                         (NativeMethods.FeatureQwen21Edit |
                          NativeMethods.FeatureZImageControl |
                          NativeMethods.FeatureQwen21EditAdv |
                          NativeMethods.FeatureZImageInpaint |
                          NativeMethods.FeatureQwen21IdentityRef |
                          NativeMethods.FeatureLowVram |
                          NativeMethods.FeatureZImageLora));
    }

    [Fact]
    public void ControlLora_Capability_And_Unsupported_Semantics()
    {
        if (!NativeTestLibrary.IsAvailable) return;
        using QziClient client = new(ClientOptions());

        Assert.Equal(client.SupportsZImageControlLora, AbiGuard.ZImageLoraControlSupported);
        Assert.Equal(client.SupportsZImageInpaintLora, AbiGuard.ZImageInpaintLoraSupported);
        if (client.SupportsZImageControlLora)
        {
            // The combined capability implies both prerequisites.
            Assert.True(client.SupportsControlNet);
            Assert.True(client.SupportsZImageLora);
            // Plain ControlNet without a LoRA still works on the same client.
            using GenerationResult plain = client.GenerateZImageControl(Control(32));
            Assert.Equal(PngSignature, plain.PngSpan[..8].ToArray());
            return;
        }

        // A v1 library without the combined exports must fail with an explicit,
        // actionable "unsupported" error, never EntryPointNotFoundException.
        QziException error = Assert.Throws<QziException>(() =>
            client.GenerateZImageControl(Control(32, Adapter)));
        Assert.Equal(QziStatus.Unsupported, error.Status);
        Assert.Contains("qzi_generate_zimage_control_lora", error.Message);

        if (client.SupportsInpaint)
        {
            QziException inpaintError = Assert.Throws<QziException>(() =>
                client.GenerateZImageInpaint(Inpaint(32, Adapter)));
            Assert.Equal(QziStatus.Unsupported, inpaintError.Status);
            Assert.Contains("qzi_generate_zimage_inpaint_lora", inpaintError.Message);
        }

        // Requests without a LoRA keep the old entry point and still work.
        using GenerationResult fallback = client.GenerateZImageControl(Control(32));
        Assert.Equal(PngSignature, fallback.PngSpan[..8].ToArray());
    }

    // --------------------------------------------------------- validation

    [Fact]
    public void ControlLora_Validator_Applies_Bare_Name_And_Scale_Rules()
    {
        RequestValidator.Validate(Control(32, Adapter));
        RequestValidator.Validate(Control(32, Adapter, 0.05f));
        RequestValidator.Validate(Control(32, Adapter, 4.0f));
        RequestValidator.Validate(Inpaint(32, Adapter));

        foreach (string bad in new[]
                 { "../escape.safetensors", "a/b.safetensors", "a\\b.safetensors",
                   "C:escape.safetensors", "bad\u0001name.safetensors" })
        {
            Assert.Throws<ArgumentException>(() =>
                RequestValidator.Validate(Control(32, bad)));
            Assert.Throws<ArgumentException>(() =>
                RequestValidator.Validate(Inpaint(32, bad)));
        }
        Assert.Throws<ArgumentException>(() =>
            RequestValidator.Validate(Control(32, Adapter, 5.0f)));
        Assert.Throws<ArgumentException>(() =>
            RequestValidator.Validate(Inpaint(32, Adapter, -1.0f)));
        Assert.Throws<ArgumentException>(() =>
            RequestValidator.Validate(Control(32, lora: null, scale: 1.0f)));
        Assert.Throws<ArgumentException>(() =>
            RequestValidator.Validate(Inpaint(32, lora: null, scale: 1.0f)));
    }

    // --------------------------------------------------------- generation

    [Fact]
    public void ControlLora_Generation_Combines_Control_And_Adapter()
    {
        using QziClient client = RequireClient();

        List<GenerationProgress> progress = [];
        var collector = new CollectingProgress<GenerationProgress>(progress);
        using GenerationResult plain = client.GenerateZImageControl(Control());
        using GenerationResult combined = client.GenerateZImageControl(
            Control(lora: Adapter), collector);

        Assert.Equal(PngSignature, combined.PngSpan[..8].ToArray());
        Assert.Equal(32, combined.Width);
        Assert.Equal(32, combined.Height);
        Assert.Equal(42ul, combined.Seed);
        Assert.Equal(GenerationModel.ZImage, combined.Model);
        Assert.NotEqual(plain.PngSpan.ToArray(), combined.PngSpan.ToArray());
        Assert.Contains(progress, p => p.Phase == GenerationPhase.ModelLoad);
        Assert.Contains(progress, p => p.Phase == GenerationPhase.ImageEncode);
        Assert.Contains(progress, p => p.Phase == GenerationPhase.Dit);

        // Deterministic, scale-sensitive and adapter-name-sensitive.
        using GenerationResult again = client.GenerateZImageControl(Control(lora: Adapter));
        Assert.Equal(combined.PngSpan.ToArray(), again.PngSpan.ToArray());
        using GenerationResult otherScale =
            client.GenerateZImageControl(Control(lora: Adapter, scale: 2.0f));
        Assert.NotEqual(combined.PngSpan.ToArray(), otherScale.PngSpan.ToArray());
        using GenerationResult otherAdapter =
            client.GenerateZImageControl(Control(lora: "other-adapter.safetensors"));
        Assert.NotEqual(combined.PngSpan.ToArray(), otherAdapter.PngSpan.ToArray());

        // Clearing the adapter restores the plain ControlNet bytes.
        using GenerationResult cleared = client.GenerateZImageControl(Control());
        Assert.Equal(plain.PngSpan.ToArray(), cleared.PngSpan.ToArray());
    }

    [Fact]
    public void InpaintLora_Generation_Combines_Mask_Control_And_Adapter()
    {
        using QziClient client = RequireClient();

        using GenerationResult plain = client.GenerateZImageInpaint(Inpaint());
        using GenerationResult combined = client.GenerateZImageInpaint(Inpaint(lora: Adapter));
        Assert.Equal(PngSignature, combined.PngSpan[..8].ToArray());
        Assert.NotEqual(plain.PngSpan.ToArray(), combined.PngSpan.ToArray());

        using GenerationResult again = client.GenerateZImageInpaint(Inpaint(lora: Adapter));
        Assert.Equal(combined.PngSpan.ToArray(), again.PngSpan.ToArray());
        using GenerationResult otherScale =
            client.GenerateZImageInpaint(Inpaint(lora: Adapter, scale: 0.5f));
        Assert.NotEqual(combined.PngSpan.ToArray(), otherScale.PngSpan.ToArray());

        // Mask content still folds into the output on the combined path.
        using GenerationResult otherMask = client.GenerateZImageInpaint(
            Inpaint(lora: Adapter) with { Mask = SolidMask(32, 0x00) });
        Assert.NotEqual(combined.PngSpan.ToArray(), otherMask.PngSpan.ToArray());

        // ControlNet + LoRA without a mask must differ from inpaint + LoRA.
        using GenerationResult controlLora =
            client.GenerateZImageControl(Control(lora: Adapter));
        Assert.NotEqual(combined.PngSpan.ToArray(), controlLora.PngSpan.ToArray());

        using GenerationResult cleared = client.GenerateZImageInpaint(Inpaint());
        Assert.Equal(plain.PngSpan.ToArray(), cleared.PngSpan.ToArray());
    }

    [Fact]
    public async Task ControlLora_Async_WriteTo_And_Dispatch_Map_To_The_Combined_Entry()
    {
        using QziClient client = RequireClient();

        ZImageControlOptions control = Control(lora: Adapter);
        using GenerationResult direct = client.Generate(control); // dispatch switch
        using GenerationResult typed = client.GenerateZImageControl(control);
        Assert.Equal(direct.PngSpan.ToArray(), typed.PngSpan.ToArray());

        using MemoryStream stream = new();
        client.WriteTo(stream, control); // zero-copy path
        Assert.Equal(direct.PngSpan.ToArray(), stream.ToArray());

        using GenerationResult asyncResult =
            await client.GenerateZImageControlAsync(control);
        Assert.Equal(direct.PngSpan.ToArray(), asyncResult.PngSpan.ToArray());

        ZImageInpaintOptions inpaint = Inpaint(lora: Adapter);
        using GenerationResult inpaintDirect = client.Generate(inpaint);
        using GenerationResult inpaintTyped = client.GenerateZImageInpaint(inpaint);
        Assert.Equal(inpaintDirect.PngSpan.ToArray(), inpaintTyped.PngSpan.ToArray());
        using MemoryStream inpaintStream = new();
        client.WriteTo(inpaintStream, inpaint);
        Assert.Equal(inpaintDirect.PngSpan.ToArray(), inpaintStream.ToArray());
    }

    private sealed class CollectingProgress<T>(List<T> items) : IProgress<T>
    {
        public void Report(T value) => items.Add(value);
    }
}
