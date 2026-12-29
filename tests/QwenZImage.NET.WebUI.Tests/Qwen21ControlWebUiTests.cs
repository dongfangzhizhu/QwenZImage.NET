using System.Buffers.Binary;
using System.IO.Compression;
using System.Text.Json;
using QwenZImage.NET;
using QwenZImage.NET.WebUI;
using Xunit;

namespace QwenZImage.NET.WebUI.Tests;

/// <summary>
/// Ninth additive ABI v1 increment: the WebUI wire contract for Qwen-Image 2.1
/// Fun ControlNet-Union (VACE-style 129-channel conditioning). Pins the model
/// aliases, the snake_case fields, the mapping into
/// <see cref="Qwen21ControlOptions"/>, the capability gate and the job status
/// flags. No GPU, native library or real weights are needed.
/// </summary>
public class Qwen21ControlWebUiTests
{
    private static readonly byte[] PngSignature = [137, 80, 78, 71, 13, 10, 26, 10];

    private static string Png(int width = 2, int height = 2, byte fill = 0)
    {
        byte[] pixels = Enumerable.Repeat(fill, width * height * 3).ToArray();
        return "data:image/png;base64," + Convert.ToBase64String(MakePng(width, height, pixels));
    }

    private static string MaskPng(int width = 2, int height = 2, byte value = 0xFF)
        => "data:image/png;base64," + Convert.ToBase64String(
            MakePng(width, height, Enumerable.Repeat(value, width * height).ToArray(), colorType: 0));

    private static GenerateRequest ControlRequest(string model = "qwen21-control",
                                                   Action<GenerateRequest>? tweak = null)
    {
        GenerateRequest request = new()
        {
            Model = model,
            Prompt = "a neon city street at night",
            Width = 64,
            Height = 64,
            Seed = 7,
            ControlImage = Png(),
            ControlType = "pose",
            ControlScale = 1.0f,
            Client = "webui"
        };
        tweak?.Invoke(request);
        return request;
    }

    // ------------------------------------------------------------- wire DTO

    [Fact]
    public void Snake_Case_Qwen21_Control_Fields_Bind_To_The_Dto()
    {
        string json = """
            {
              "model": "qwen21-control",
              "prompt": "a city",
              "control_image": "data:image/png;base64,AAAA",
              "control_type": "LineArt",
              "control_scale": 1.25,
              "inpaint_image": "data:image/png;base64,BBBB",
              "mask_image": "data:image/png;base64,CCCC",
              "lora": "qwen_image_2.1_DMD2-2steps.safetensors",
              "lora_scale": 0.8
            }
            """;
        GenerateRequest? dto = JsonSerializer.Deserialize<GenerateRequest>(json, WebUiJson.Options);
        Assert.NotNull(dto);
        Assert.Equal("qwen21-control", dto.Model);
        Assert.StartsWith("data:image/png;base64,", dto.ControlImage);
        Assert.Equal("LineArt", dto.ControlType);
        Assert.Equal(1.25f, dto.ControlScale);
        Assert.StartsWith("data:image/png;base64,", dto.InpaintImage);
        Assert.StartsWith("data:image/png;base64,", dto.MaskImage);
        Assert.Equal("qwen_image_2.1_DMD2-2steps.safetensors", dto.Lora);
        Assert.Equal(0.8f, dto.LoraScale);
    }

    // -------------------------------------------------------------- mapping

    [Fact]
    public void Qwen21_Control_Model_Maps_To_Qwen21ControlOptions()
    {
        Qwen21ControlOptions options = Assert.IsType<Qwen21ControlOptions>(
            RequestMapper.ToOptions(ControlRequest()));

        Assert.Equal(GenerationModel.Qwen21, options.Model);
        Assert.Equal("a neon city street at night", options.Prompt);
        Assert.Equal(64, options.Width);
        Assert.Equal(64, options.Height);
        Assert.Equal(7ul, options.Seed);
        Assert.Equal(QwenImageTier.Turbo, options.Tier);
        Assert.NotNull(options.ControlImage);
        Assert.Equal(2, options.ControlImage!.Width);
        Assert.Equal(2, options.ControlImage.Height);
        Assert.Equal(3, options.ControlImage.Channels);
        Assert.Equal("pose", options.ControlType);
        Assert.Equal("pose", options.EffectiveControlType);
        Assert.Equal(1.0f, options.ControlScale);
        Assert.Null(options.InpaintImage);
        Assert.Null(options.Mask);
        Assert.Equal(0u, options.Flags);
    }

    [Fact]
    public void Qwen21_Control_Aliases_And_Plain_Qwen21_With_A_Control_Image_Opt_In()
    {
        foreach (string alias in new[]
                 {
                     "qwen21-control", "qwen21_control", "qwen-image-control",
                     "qwen21-controlnet", "qwen-image-controlnet"
                 })
        {
            Assert.IsType<Qwen21ControlOptions>(
                RequestMapper.ToOptions(ControlRequest(alias)));
        }

        // Scripts that already post "qwen21" opt in by adding one field.
        Assert.IsType<Qwen21ControlOptions>(
            RequestMapper.ToOptions(ControlRequest("qwen21")));
        Assert.IsType<Qwen21ControlOptions>(
            RequestMapper.ToOptions(ControlRequest("qwen-image")));

        // A plain qwen21 request stays ordinary text-to-image.
        QwenImageOptions plain = Assert.IsType<QwenImageOptions>(RequestMapper.ToOptions(
            new GenerateRequest { Model = "qwen21", Prompt = "a fox", Width = 64, Height = 64 }));
        Assert.Equal(GenerationModel.Qwen21, plain.Model);
    }

    [Fact]
    public void Qwen21_Control_Image_Or_Alias_Is_Required()
    {
        ArgumentException ex = Assert.Throws<ArgumentException>(() => RequestMapper.ToOptions(
            new GenerateRequest { Model = "qwen21-control", Prompt = "a fox" }));
        Assert.Contains("control_image", ex.Message);

        // inpaint_image alone is not enough: the alias must be explicit.
        Assert.Throws<ArgumentException>(() => RequestMapper.ToOptions(
            new GenerateRequest
            {
                Model = "qwen21", Prompt = "a fox", InpaintImage = Png()
            }));

        // control_type / control_scale alone are not silently dropped.
        Assert.Throws<ArgumentException>(() => RequestMapper.ToOptions(
            new GenerateRequest { Model = "qwen21", Prompt = "a fox", ControlType = "canny" }));
        Assert.Throws<ArgumentException>(() => RequestMapper.ToOptions(
            new GenerateRequest { Model = "qwen21", Prompt = "a fox", ControlScale = 1.0f }));
    }

    [Fact]
    public void Qwen21_Control_Inpaint_And_Mask_Are_Mapped()
    {
        // Explicit alias + inpaint_image only.
        Qwen21ControlOptions inpaintOnly = Assert.IsType<Qwen21ControlOptions>(
            RequestMapper.ToOptions(ControlRequest(tweak: r =>
            {
                r.ControlImage = null;
                r.InpaintImage = Png(fill: 0x44);
            })));
        Assert.Null(inpaintOnly.ControlImage);
        Assert.NotNull(inpaintOnly.InpaintImage);
        Assert.Null(inpaintOnly.Mask);

        // control + inpaint + mask.
        Qwen21ControlOptions all = Assert.IsType<Qwen21ControlOptions>(
            RequestMapper.ToOptions(ControlRequest(tweak: r =>
            {
                r.InpaintImage = Png(fill: 0x44);
                r.MaskImage = MaskPng();
            })));
        Assert.NotNull(all.ControlImage);
        Assert.NotNull(all.InpaintImage);
        Assert.NotNull(all.Mask);
        Assert.Equal(1, all.Mask!.Channels);

        // mask_image requires inpaint_image.
        Assert.Throws<ArgumentException>(() => RequestMapper.ToOptions(
            ControlRequest(tweak: r => r.MaskImage = MaskPng())));
    }

    [Fact]
    public void Qwen21_Control_Type_Is_Normalised_And_Whitelisted()
    {
        (string Input, string Expected)[] cases =
        [
            ("auto", "auto"), ("PoSe", "pose"), ("CANNY", "canny"),
            (" Depth ", "depth"), ("HED", "hed"), ("lineart", "lineart"),
            ("mlsd", "mlsd"), ("scribble", "scribble"), ("grayscale", "grayscale"),
            ("RAW", "raw")
        ];
        foreach ((string input, string expected) in cases)
        {
            Qwen21ControlOptions options = Assert.IsType<Qwen21ControlOptions>(
                RequestMapper.ToOptions(ControlRequest(tweak: r => r.ControlType = input)));
            Assert.Equal(expected, options.ControlType);
            Assert.Equal(expected, options.EffectiveControlType);
        }

        Qwen21ControlOptions none = Assert.IsType<Qwen21ControlOptions>(
            RequestMapper.ToOptions(ControlRequest(tweak: r => r.ControlType = "  ")));
        Assert.Null(none.ControlType);
        Assert.Null(none.EffectiveControlType);

        ArgumentException ex = Assert.Throws<ArgumentException>(() => RequestMapper.ToOptions(
            ControlRequest(tweak: r => r.ControlType = "hedge")));
        Assert.Contains("control_type", ex.Message);
    }

    [Fact]
    public void Qwen21_Control_Scale_Boundaries()
    {
        // null and 0 are the ABI sentinel for the engine default 1.0; the rest
        // must be finite and lie in 0.05..2.0.
        foreach (float? scale in new float?[] { null, 0f, 0.05f, 1.0f, 2.0f })
        {
            Qwen21ControlOptions options = Assert.IsType<Qwen21ControlOptions>(
                RequestMapper.ToOptions(ControlRequest(tweak: r => r.ControlScale = scale)));
            Assert.Equal(scale ?? 0f, options.ControlScale);
            Assert.Equal(scale is null or 0f ? 1.0f : scale.Value,
                         options.EffectiveControlScale);
        }

        foreach (float scale in new[] { -0.1f, 0.03f, 2.1f, float.NaN })
        {
            Assert.Throws<ArgumentException>(() => RequestMapper.ToOptions(
                ControlRequest(tweak: r => r.ControlScale = scale)));
        }
    }

    [Fact]
    public void Qwen21_Control_Forwards_Lora_On_Both_Tiers()
    {
        Qwen21ControlOptions turbo = Assert.IsType<Qwen21ControlOptions>(
            RequestMapper.ToOptions(ControlRequest(tweak: r =>
            {
                r.Lora = "qwen_image_2.1_DMD2-2steps.safetensors";
                r.LoraScale = 1.5f;
            })));
        Assert.Equal("qwen_image_2.1_DMD2-2steps.safetensors", turbo.Lora);
        Assert.Equal(1.5f, turbo.LoraScale);

        Qwen21ControlOptions baseTier = Assert.IsType<Qwen21ControlOptions>(
            RequestMapper.ToOptions(ControlRequest(tweak: r =>
            {
                r.Tier = "base";
                r.Steps = 20;
                r.Guidance = 4.0f;
                r.Lora = "qwen_image_2.1_DMD2-2steps.safetensors";
            })));
        Assert.Equal(QwenImageTier.Base, baseTier.Tier);
        Assert.Equal(20, baseTier.Steps);
        Assert.Equal(4.0f, baseTier.Guidance);
    }

    [Fact]
    public void Qwen21_Control_Is_Mutually_Exclusive_With_Editing_And_Identity()
    {
        Assert.Throws<ArgumentException>(() => RequestMapper.ToOptions(
            ControlRequest(tweak: r => r.ReferenceImage = Png())));
        Assert.Throws<ArgumentException>(() => RequestMapper.ToOptions(
            ControlRequest(tweak: r => r.IdentityRefs = [Png()])));

        // The aliases conflict the same way.
        Assert.Throws<ArgumentException>(() => RequestMapper.ToOptions(
            ControlRequest("qwen21-edit", r => r.ControlImage = Png())));
        Assert.Throws<ArgumentException>(() => RequestMapper.ToOptions(
            ControlRequest("qwen21-identity", r => r.ControlImage = Png())));
    }

    // ---------------------------------------------------------- capability

    [Fact]
    public void Qwen21_Control_Capability_Gate_Returns_A_Clear_Error()
    {
        Qwen21ControlOptions control = Assert.IsType<Qwen21ControlOptions>(
            RequestMapper.ToOptions(ControlRequest()));

        string? error = WebUiCapabilities.ErrorFor(control,
            true, true, true, true, supportsIdentityReference: true,
            supportsZImageLora: true, supportsZImageLoraControl: true,
            supportsQwen21Control: false);
        Assert.Equal(WebUiCapabilities.Qwen21ControlUnavailable, error);
        Assert.Contains("qwen21_control", error);

        Assert.Null(WebUiCapabilities.ErrorFor(control,
            true, true, true, true, supportsIdentityReference: true,
            supportsZImageLora: true, supportsZImageLoraControl: true,
            supportsQwen21Control: true));

        // The legacy eight-argument overload assumes the capability exists.
        Assert.Null(WebUiCapabilities.ErrorFor(control, true, true, true, true, true, true, true));
    }

    [Fact]
    public void Qwen21_Control_Health_And_Job_Flags_Serialize_As_Snake_Case()
    {
        Assert.False(new WebUiEngineHealth().SupportsQwen21Control);
        string healthJson = JsonSerializer.Serialize(
            new WebUiEngineHealth { SupportsQwen21Control = true }, WebUiJson.Options);
        using (JsonDocument doc = JsonDocument.Parse(healthJson))
            Assert.True(doc.RootElement.GetProperty("supports_qwen21_control").GetBoolean());

        Qwen21ControlOptions control = Assert.IsType<Qwen21ControlOptions>(
            RequestMapper.ToOptions(ControlRequest()));
        QwenImageOptions plain = new() { Prompt = "a", Width = 32, Height = 32 };

        Assert.Equal((true, true), JobDto.ControlState(control));
        Assert.Equal((false, false), JobDto.ControlState(plain));

        // A Qwen21ControlOptions carrying only an inpaint source is still a
        // control job for the UI status flags.
        Qwen21ControlOptions inpaintOnly = Assert.IsType<Qwen21ControlOptions>(
            RequestMapper.ToOptions(ControlRequest(tweak: r =>
            {
                r.ControlImage = null;
                r.InpaintImage = Png();
            })));
        Assert.Equal((true, true), JobDto.ControlState(inpaintOnly));

        JobDto dto = new() { Control = true, HasControl = true };
        using JsonDocument jobDoc = JsonDocument.Parse(
            JsonSerializer.Serialize(dto, WebUiJson.Options));
        Assert.True(jobDoc.RootElement.GetProperty("control").GetBoolean());
        Assert.True(jobDoc.RootElement.GetProperty("has_control").GetBoolean());
    }

    // --------------------------------------------------------------- helpers

    private static byte[] MakePng(int width, int height, byte[] pixels, byte colorType = 2)
    {
        int samples = colorType == 0 ? 1 : 3;
        int stride = width * samples;
        using MemoryStream raw = new();
        for (int y = 0; y < height; y++)
        {
            raw.WriteByte(0);
            raw.Write(pixels, y * stride, stride);
        }
        byte[] rawBytes = raw.ToArray();
        using MemoryStream zlib = new();
        using (ZLibStream compressor = new(zlib, CompressionLevel.Optimal, leaveOpen: true))
            compressor.Write(rawBytes);

        using MemoryStream png = new();
        png.Write(PngSignature);
        byte[] ihdr = new byte[13];
        BinaryPrimitives.WriteInt32BigEndian(ihdr.AsSpan(0, 4), width);
        BinaryPrimitives.WriteInt32BigEndian(ihdr.AsSpan(4, 4), height);
        ihdr[8] = 8;
        ihdr[9] = colorType;
        WriteChunk(png, "IHDR"u8, ihdr);
        WriteChunk(png, "IDAT"u8, zlib.ToArray());
        WriteChunk(png, "IEND"u8, []);
        return png.ToArray();
    }

    private static void WriteChunk(Stream target, ReadOnlySpan<byte> type,
                                   ReadOnlySpan<byte> data)
    {
        Span<byte> length = stackalloc byte[4];
        BinaryPrimitives.WriteInt32BigEndian(length, data.Length);
        target.Write(length);
        target.Write(type);
        target.Write(data);
        byte[] crcInput = new byte[4 + data.Length];
        type.CopyTo(crcInput);
        data.CopyTo(crcInput.AsSpan(4));
        Span<byte> crc = stackalloc byte[4];
        BinaryPrimitives.WriteUInt32BigEndian(crc, Crc32(crcInput));
        target.Write(crc);
    }

    private static uint Crc32(ReadOnlySpan<byte> data)
    {
        uint crc = 0xFFFFFFFFu;
        foreach (byte value in data)
        {
            crc ^= value;
            for (int bit = 0; bit < 8; bit++)
                crc = (crc & 1) != 0 ? (crc >> 1) ^ 0xEDB88320u : crc >> 1;
        }
        return crc ^ 0xFFFFFFFFu;
    }
}
