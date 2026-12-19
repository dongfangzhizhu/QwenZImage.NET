using System.Runtime.InteropServices;
using QwenZImage.NET.Native;
using QwenZImage.NET.Validation;
using Xunit;

namespace QwenZImage.NET.Tests;

/// <summary>
/// Z-Image LoRA adapters (the seventh additive ABI v1 increment) against the
/// deterministic reference backend. Layout / validation / configuration tests
/// always run; generation tests require the matching reference DLL and FAIL
/// when a stale native library is staged instead of silently skipping.
/// </summary>
public class ZImageLoraTests
{
    private static readonly byte[] PngSignature = [137, 80, 78, 71, 13, 10, 26, 10];
    private const string Adapter = "nf2-dedistill-lora.safetensors";

    private static ZImageOptions Plain(int size = 64) => new()
    {
        Prompt = "a red fox in snow", Width = size, Height = size, Seed = 42
    };

    private static ZImageOptions WithLora(string name = Adapter, float? scale = null,
                                          int size = 64)
        => Plain(size) with { Lora = name, LoraScale = scale };

    // Publish the LoRA directory so the reference backend's deterministic
    // config fingerprint observes QZI_ZIMAGE_LORA_DIR like a real engine.
    private static QziClientOptions LoraClientOptions()
    {
        QziClientOptions baseline = NativeTestLibrary.Options();
        return new QziClientOptions
        {
            NativeLibraryPath = baseline.NativeLibraryPath,
            Qwen21Directory = baseline.Qwen21Directory,
            ZImageDirectory = baseline.ZImageDirectory,
            CacheDirectory = baseline.CacheDirectory,
            ZImageLoraDirectory = "."
        };
    }

    private static QziClient RequireLoraClient()
    {
        Assert.True(NativeTestLibrary.IsAvailable,
            "reference native library not found; build with scripts/build-native.ps1 " +
            "and stage it with scripts/stage-native.ps1");
        QziClient client = new(LoraClientOptions());
        if (client.SupportsZImageLora) return client;
        client.Dispose();
        throw new InvalidOperationException(
            "the staged QwenZImageNative.dll is stale: it does not advertise " +
            "QZI_FEATURE_ZIMAGE_LORA. Rebuild the reference backend with " +
            "scripts/build-native.ps1 and restage it with scripts/stage-native.ps1. " +
            "Generation tests must never silently turn into no-ops.");
    }

    // ------------------------------------------------------------- layout

    [Fact]
    public unsafe void Lora_Request_Layout_Matches_The_C_Struct()
    {
        // qzi_zimage_request = 40 bytes (see ZImageControlTests); the LoRA
        // request = base (40) + lora pointer (8) + scale (4) + flags (4) = 56.
        Assert.Equal(40, sizeof(QziZImageRequest));
        Assert.Equal(56, sizeof(QziZImageLoraRequest));
        Assert.Equal(sizeof(QziZImageRequest) + 16, sizeof(QziZImageLoraRequest));
        Assert.Equal(56, Marshal.SizeOf<QziZImageLoraRequest>());

        // Field ORDER must match native/include/qzi.h exactly.
        Assert.Equal(0, (int)Marshal.OffsetOf<QziZImageLoraRequest>("Base"));
        Assert.Equal(40, (int)Marshal.OffsetOf<QziZImageLoraRequest>("Lora"));
        Assert.Equal(48, (int)Marshal.OffsetOf<QziZImageLoraRequest>("LoraScale"));
        Assert.Equal(52, (int)Marshal.OffsetOf<QziZImageLoraRequest>("Flags"));
    }

    [Fact]
    public unsafe void Lora_Layout_Matches_The_Native_Export()
    {
        using QziClient client = RequireLoraClient();

        IntPtr handle = NativeLibraryLoader.Handle;
        Assert.NotEqual(IntPtr.Zero, handle);
        Assert.True(NativeLibrary.TryGetExport(handle, "qzi_zimage_lora_layout",
                                               out IntPtr layout));
        nuint nativeSize = ((delegate* unmanaged<nuint>)layout)();
        Assert.Equal((nuint)sizeof(QziZImageLoraRequest), nativeSize);
        Assert.True(NativeLibrary.TryGetExport(handle, "qzi_generate_zimage_lora", out _));
    }

    // --------------------------------------------------------- capability

    [Fact]
    public void Lora_Feature_Bit_Is_Additive_0x40()
    {
        Assert.Equal(0x40u, NativeMethods.FeatureZImageLora);
        Assert.Equal(0u, NativeMethods.FeatureZImageLora &
                         (NativeMethods.FeatureQwen21Edit |
                          NativeMethods.FeatureZImageControl |
                          NativeMethods.FeatureQwen21EditAdv |
                          NativeMethods.FeatureZImageInpaint |
                          NativeMethods.FeatureQwen21IdentityRef |
                          NativeMethods.FeatureLowVram));
    }

    [Fact]
    public void Lora_Capability_And_Unsupported_Semantics()
    {
        if (!NativeTestLibrary.IsAvailable) return;
        using QziClient client = new(LoraClientOptions());

        Assert.Equal(client.SupportsZImageLora, AbiGuard.ZImageLoraSupported);

        if (client.SupportsZImageLora)
        {
            // Plain generation without a LoRA still works on the same client.
            using GenerationResult plain = client.GenerateZImage(Plain(32));
            Assert.Equal(PngSignature, plain.PngSpan[..8].ToArray());
            return;
        }

        // A v1 library without the LoRA exports must fail with an explicit,
        // actionable "unsupported" error, never EntryPointNotFoundException.
        QziException error = Assert.Throws<QziException>(() =>
            client.GenerateZImage(WithLora(size: 32)));
        Assert.Equal(QziStatus.Unsupported, error.Status);
        Assert.Contains("qzi_generate_zimage_lora", error.Message);

        // Requests without a LoRA keep the old entry point and still work.
        using GenerationResult fallback = client.GenerateZImage(Plain(32));
        Assert.Equal(PngSignature, fallback.PngSpan[..8].ToArray());
    }

    // ------------------------------------------------------ configuration

    [Fact]
    public void Config_Key_And_Environment_Override_For_Lora_Dir()
    {
        string path = Path.Combine(Path.GetTempPath(),
            $"qzi-zimage-lora-{Guid.NewGuid():N}.json");
        string name = QziConfig.ZImageLoraDirectoryVariable;
        string? ambient = Environment.GetEnvironmentVariable(name);
        try
        {
            Environment.SetEnvironmentVariable(name, null);
            File.WriteAllText(path, """
                { "zimage_lora_dir": "/from-file/zimage-loras",
                  "windows": { "zimage_lora_dir": "/from-windows/zimage-loras" },
                  "linux":   { "zimage_lora_dir": "/from-linux/zimage-loras" },
                  "osx":     { "zimage_lora_dir": "/from-osx/zimage-loras" } }
                """);

            QziConfig config = QziConfig.Load(path);
            Assert.NotNull(config.ZImageLoraDirectory);
            // A platform block overrides the top-level key.
            Assert.NotEqual("/from-file/zimage-loras", config.ZImageLoraDirectory);
            Assert.Equal(config.ZImageLoraDirectory,
                         config.ToClientOptions().ZImageLoraDirectory);

            QziConfig overridden = config.With("zimage_lora_dir",
                                               "/overridden/zimage-loras");
            Assert.Equal("/overridden/zimage-loras", overridden.ZImageLoraDirectory);

            // The QZI_* environment override has the highest precedence.
            Environment.SetEnvironmentVariable(name, "/from-env/zimage-loras");
            Assert.Equal("/from-env/zimage-loras",
                         QziClientOptions.FromConfig(path).ZImageLoraDirectory);

            // Unknown keys must still be rejected (typo guard preserved).
            Environment.SetEnvironmentVariable(name, null);
            File.WriteAllText(path, """{ "zimage_lora_di": "/typo" }""");
            Assert.Throws<InvalidDataException>(() => QziConfig.Load(path));
        }
        finally
        {
            Environment.SetEnvironmentVariable(name, ambient);
            File.Delete(path);
        }
    }

    [Fact]
    public void NativeConfigScope_Publishes_And_Restores_Lora_Dir()
    {
        string name = QziConfig.ZImageLoraDirectoryVariable;
        string? original = Environment.GetEnvironmentVariable(name);
        try
        {
            Environment.SetEnvironmentVariable(name, "/ambient/zimage-loras");
            var scoped = new QziClientOptions
            {
                ZImageLoraDirectory = "/scoped/zimage-loras"
            };
            using (new NativeConfigScope(scoped))
                Assert.Equal("/scoped/zimage-loras", Environment.GetEnvironmentVariable(name));
            Assert.Equal("/ambient/zimage-loras", Environment.GetEnvironmentVariable(name));

            // An unset option must leave the ambient value exactly as it was.
            using (new NativeConfigScope(new QziClientOptions()))
                Assert.Equal("/ambient/zimage-loras", Environment.GetEnvironmentVariable(name));
            Assert.Equal("/ambient/zimage-loras", Environment.GetEnvironmentVariable(name));

            // The variable is part of the published/restored set.
            Assert.Contains(name, NativeConfigScope.VariableNames);
        }
        finally
        {
            Environment.SetEnvironmentVariable(name, original);
        }
    }

    // --------------------------------------------------------- validation

    [Fact]
    public void Lora_Scale_Is_Validated()
    {
        Assert.Equal(1.0f, Plain().EffectiveLoraScale);
        Assert.Equal(1.5f, WithLora(scale: 1.5f).EffectiveLoraScale);
        Assert.Throws<ArgumentException>(() => RequestValidator.Validate(
            Plain() with { LoraScale = 2.0f }));
        foreach (float bad in new[] { 0.049f, 4.01f, -1.0f, float.NaN,
                                      float.PositiveInfinity, float.NegativeInfinity })
            Assert.Throws<ArgumentException>(() => RequestValidator.Validate(
                WithLora(scale: bad)));
        foreach (float good in new[] { 0.05f, 1.0f, 4.0f })
            RequestValidator.Validate(WithLora(scale: good));
    }

    [Fact]
    public void Lora_Name_Is_A_Bare_FileName()
    {
        foreach (string bad in new[]
                 { "../escape.safetensors", "a/b.safetensors", "a\\b.safetensors",
                   "C:escape.safetensors", "bad\u0001name.safetensors" })
            Assert.Throws<ArgumentException>(() => RequestValidator.Validate(
                Plain() with { Lora = bad }));
        Assert.Throws<ArgumentException>(() => RequestValidator.Validate(
            Plain() with { Lora = new string('a', RequestValidator.MaxLoraNameBytes + 1) }));
        string atLimit = new string('a', RequestValidator.MaxLoraNameBytes - 12) + ".safetensors";
        RequestValidator.Validate(Plain() with { Lora = atLimit });
    }

    [Fact]
    public void ControlNet_And_Inpaint_Accept_Lora_And_Validate_It()
    {
        QziRasterImage rgb = QziRasterImage.FromPlanar(new byte[3 * 32 * 32], 32, 32, 3);
        ZImageControlOptions control = new()
        {
            Prompt = "a fox", Width = 32, Height = 32, ControlImage = rgb,
            Lora = Adapter
        };
        // Eighth additive ABI v1 increment: ControlNet / inpaint accept LoRA
        // and apply the same bare-name / scale rules as plain t2i.
        RequestValidator.Validate(control);
        RequestValidator.Validate((GenerationOptions)control);
        RequestValidator.Validate(control with { LoraScale = 2.0f });
        Assert.Throws<ArgumentException>(() => RequestValidator.Validate(
            control with { Lora = "../escape.safetensors" }));
        Assert.Throws<ArgumentException>(() => RequestValidator.Validate(
            control with { LoraScale = 5.0f }));
        Assert.Throws<ArgumentException>(() => RequestValidator.Validate(
            control with { Lora = null, LoraScale = 1.0f }));

        ZImageInpaintOptions inpaint = new()
        {
            Prompt = "a fox", Width = 32, Height = 32, ControlImage = rgb,
            Mask = QziRasterImage.SolidMask(32, 32, 255), Lora = Adapter
        };
        RequestValidator.Validate(inpaint);
        RequestValidator.Validate(inpaint with { LoraScale = 0.5f });
        Assert.Throws<ArgumentException>(() => RequestValidator.Validate(
            inpaint with { Lora = "C:escape.safetensors" }));
    }

    // --------------------------------------------------------- generation

    [Fact]
    public void Lora_Generation_Produces_A_Png_And_ModelLoad_Phase()
    {
        using QziClient client = RequireLoraClient();

        List<GenerationProgress> progress = [];
        var collector = new CollectingProgress<GenerationProgress>(progress);
        // Prime the plain Z-Image state so the adapter switch is observable.
        using (client.GenerateZImage(Plain(64))) { }
        using GenerationResult result = client.GenerateZImage(WithLora(), collector);

        Assert.Equal(PngSignature, result.PngSpan[..8].ToArray());
        Assert.Equal(64, result.Width);
        Assert.Equal(64, result.Height);
        Assert.Equal(42ul, result.Seed);
        Assert.Equal(GenerationModel.ZImage, result.Model);
        Assert.Contains(progress, p => p.Phase == GenerationPhase.ModelLoad);
        Assert.Contains(progress, p => p.Phase == GenerationPhase.Text);
        Assert.Contains(progress, p => p.Phase == GenerationPhase.Dit);
        Assert.Contains(progress, p => p.Phase == GenerationPhase.Vae);
        Assert.Equal(GenerationModel.ZImage, client.GetHealth().ResidentModel);
    }

    [Fact]
    public void Lora_Output_Depends_On_Adapter_And_Scale()
    {
        using QziClient client = RequireLoraClient();

        ZImageOptions plain = Plain();
        ZImageOptions lora = WithLora();
        using GenerationResult baseline = client.GenerateZImage(plain);
        using GenerationResult a = client.GenerateZImage(lora);
        using GenerationResult b = client.GenerateZImage(lora);
        Assert.Equal(a.PngSpan.ToArray(), b.PngSpan.ToArray()); // deterministic
        Assert.NotEqual(baseline.PngSpan.ToArray(), a.PngSpan.ToArray());

        using GenerationResult otherScale = client.GenerateZImage(WithLora(scale: 2.0f));
        Assert.NotEqual(a.PngSpan.ToArray(), otherScale.PngSpan.ToArray());

        using GenerationResult otherAdapter = client.GenerateZImage(
            WithLora("other-adapter.safetensors"));
        Assert.NotEqual(a.PngSpan.ToArray(), otherAdapter.PngSpan.ToArray());

        // Dropping the adapter returns the historical plain t2i bytes.
        using GenerationResult cleared = client.GenerateZImage(plain);
        Assert.Equal(baseline.PngSpan.ToArray(), cleared.PngSpan.ToArray());
    }

    [Fact]
    public async Task Lora_Async_WriteTo_And_Dispatch_Map_To_The_Lora_Entry()
    {
        using QziClient client = RequireLoraClient();

        ZImageOptions options = WithLora();
        using GenerationResult direct = client.Generate(options); // dispatch switch
        using GenerationResult typed = client.GenerateZImage(options);
        Assert.Equal(direct.PngSpan.ToArray(), typed.PngSpan.ToArray());

        using MemoryStream stream = new();
        client.WriteTo(stream, options); // zero-copy path
        Assert.Equal(direct.PngSpan.ToArray(), stream.ToArray());

        using GenerationResult asyncResult = await client.GenerateZImageAsync(options);
        Assert.Equal(direct.PngSpan.ToArray(), asyncResult.PngSpan.ToArray());

        using GenerationResult plain = client.GenerateZImage(Plain());
        Assert.NotEqual(direct.PngSpan.ToArray(), plain.PngSpan.ToArray());
    }

    private sealed class CollectingProgress<T>(List<T> items) : IProgress<T>
    {
        public void Report(T value) => items.Add(value);
    }
}
