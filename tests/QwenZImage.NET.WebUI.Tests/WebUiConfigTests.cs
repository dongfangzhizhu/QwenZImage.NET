using System.Text.Json;
using QwenZImage.NET;
using QwenZImage.NET.WebUI;
using Xunit;

namespace QwenZImage.NET.WebUI.Tests;

/// <summary>
/// The WebUI is now a thin host over the in-process native client: its only
/// job is to resolve QwenZImage.config.json and apply explicit overrides.
/// </summary>
public class WebUiConfigTests : IDisposable
{
    private readonly string _dir = Path.Combine(Path.GetTempPath(),
        $"qzi-webui-{Guid.NewGuid():N}");
    private readonly string _configPath;

    public WebUiConfigTests()
    {
        Directory.CreateDirectory(_dir);
        _configPath = Path.Combine(_dir, QziConfig.FileName);
        File.WriteAllText(_configPath, """
            {
              "qwen21_dir": "/from-config/qwen21",
              "zimage_dir": "/from-config/zimage",
              "text_cache_dir": "/from-config/cache",
              "device_id": 3
            }
            """);
    }

    public void Dispose() => Directory.Delete(_dir, recursive: true);

    [Fact]
    public void Config_File_Is_The_Source_Of_Model_Paths()
    {
        WebUiConfig config = WebUiConfig.FromEnvironment(_dir, ["--config", _configPath]);

        Assert.Equal("/from-config/qwen21", config.ClientOptions.Qwen21Directory);
        Assert.Equal("/from-config/zimage", config.ClientOptions.ZImageDirectory);
        Assert.Equal("/from-config/cache", config.ClientOptions.CacheDirectory);
        Assert.Equal(3, config.ClientOptions.DeviceId);
        Assert.Equal(_configPath, config.ConfigPath);
        Assert.Equal("/from-config/qwen21", config.ModelDirectory);
    }

    [Fact]
    public void Explicit_Models_Switch_Overrides_Both_Packs()
    {
        WebUiConfig config = WebUiConfig.FromEnvironment(
            _dir, ["--config", _configPath, "--models", "/overridden"]);

        Assert.Equal("/overridden", config.ClientOptions.Qwen21Directory);
        Assert.Equal("/overridden", config.ClientOptions.ZImageDirectory);
        Assert.Equal(Path.Combine(_dir, "outputs"), config.OutputDirectory);
    }

    [Theory]
    [InlineData("turbo")]
    [InlineData("base")]
    public void Lora_Is_Mapped_On_Both_Tiers(string tier)
    {
        GenerateRequest request = new()
        {
            Model = "qwen21", Prompt = "a red fox", Tier = tier,
            Lora = "dmd2.safetensors", LoraScale = 1.5f,
            Steps = tier == "base" ? 20 : null,
            Guidance = tier == "base" ? 4.0f : null
        };

        QwenImageOptions options = Assert.IsType<QwenImageOptions>(RequestMapper.ToOptions(request));
        Assert.Equal("dmd2.safetensors", options.Lora);
        Assert.Equal(1.5f, options.LoraScale);
    }

    [Fact]
    public void Config_Propagates_Lora_And_Nunchaku_Directories()
    {
        string path = Path.Combine(_dir, "with-loras.json");
        File.WriteAllText(path, """
            { "qwen21_lora_dir": "/webui/loras",
              "qwen21_control_dir": "/webui/qwen21-control",
              "zimage_lora_dir": "/webui/zimage-loras",
              "zimage_nunchaku_dir": "/webui/svdq" }
            """);

        WebUiConfig config = WebUiConfig.FromEnvironment(_dir, ["--config", path]);
        Assert.Equal("/webui/loras", config.ClientOptions.Qwen21LoraDirectory);
        Assert.Equal("/webui/qwen21-control", config.ClientOptions.Qwen21ControlDirectory);
        Assert.Equal("/webui/zimage-loras", config.ClientOptions.ZImageLoraDirectory);
        Assert.Equal("/webui/svdq", config.ClientOptions.ZImageNunchakuDirectory);
        Assert.Equal(path, config.ConfigPath);
    }

    [Fact]
    public void WebUI_Maps_ZImage_Lora_On_Plain_Requests()
    {
        GenerateRequest request = new()
        {
            Model = "zimage", Prompt = "a red fox", Width = 64, Height = 64,
            Checkpoint = "nunchaku", Lora = "nf2-dedistill-lora.safetensors",
            LoraScale = 1.5f
        };
        ZImageOptions options = Assert.IsType<ZImageOptions>(RequestMapper.ToOptions(request));
        Assert.Equal("nf2-dedistill-lora.safetensors", options.Lora);
        Assert.Equal(1.5f, options.LoraScale);
        Assert.Equal("nunchaku", options.Checkpoint);
    }

    [Fact]
    public void WebUI_Rejects_ZImage_Lora_When_Capability_Missing()
    {
        ZImageOptions lora = new()
        {
            Prompt = "a red fox", Width = 64, Height = 64,
            Lora = "nf2-dedistill-lora.safetensors"
        };
        string? error = WebUiCapabilities.ErrorFor(lora, true, true, true, true,
            supportsIdentityReference: true, supportsZImageLora: false);
        Assert.Equal(WebUiCapabilities.ZImageLoraUnavailable, error);
        Assert.Contains("Z-Image LoRA", error);
        Assert.Null(WebUiCapabilities.ErrorFor(lora, true, true, true, true, true,
            supportsZImageLora: true));
        // Plain Z-Image without an adapter never needs the capability.
        Assert.Null(WebUiCapabilities.ErrorFor(lora with { Lora = null },
            true, true, true, true, true, supportsZImageLora: false));

        // /api/health exposes the literal flags built in Program.cs.
        string json = JsonSerializer.Serialize(
            new { supports_zimage_lora = true, supports_zimage_lora_control = true },
            WebUiJson.Options);
        using JsonDocument doc = JsonDocument.Parse(json);
        Assert.True(doc.RootElement.GetProperty("supports_zimage_lora").GetBoolean());
        Assert.True(doc.RootElement.GetProperty("supports_zimage_lora_control").GetBoolean());
        Assert.False(new WebUiEngineHealth().SupportsZImageLora);
        Assert.False(new WebUiEngineHealth().SupportsZImageLoraControl);

        // Eighth increment: ControlNet + LoRA needs the combined capability.
        ZImageControlOptions controlLora = new()
        {
            Prompt = "a red fox", Width = 64, Height = 64,
            ControlImage = QziRasterImage.FromPlanar(new byte[3 * 32 * 32], 32, 32, 3),
            Lora = "nf2-dedistill-lora.safetensors"
        };
        string? combinedError = WebUiCapabilities.ErrorFor(controlLora,
            true, true, true, true, supportsIdentityReference: true,
            supportsZImageLora: true, supportsZImageLoraControl: false);
        Assert.Equal(WebUiCapabilities.ZImageLoraControlUnavailable, combinedError);
        Assert.Null(WebUiCapabilities.ErrorFor(controlLora,
            true, true, true, true, supportsIdentityReference: true,
            supportsZImageLora: true, supportsZImageLoraControl: true));
    }

    [Fact]
    public void Output_File_Names_Are_Validated()
    {
        Assert.True(OutputStore.IsSafeName("job-42.png"));
        Assert.False(OutputStore.IsSafeName("../secret.png"));
        Assert.False(OutputStore.IsSafeName("sub/file.png"));
        Assert.False(OutputStore.IsSafeName(".."));
        Assert.False(OutputStore.IsSafeName(".hidden"));
    }

    [Fact]
    public void Health_Record_Defaults_Are_Sane()
    {
        WebUiEngineHealth health = new();
        Assert.Equal("none", health.ResidentModel);
        Assert.Equal("unknown", health.Backend);
        Assert.False(health.IsReferenceBackend);
    }

    // ------------------------------------------------ native backend selection

    [Fact]
    public void Auto_Detects_A_Local_Cuda_Build()
    {
        string expected = MakeFakeCudaBuild();
        using EnvSnapshot env = new("QZI_NATIVE_LIBRARY", "QZI_WEBUI_NATIVE",
                                    "QZI_REQUIRE_REAL_BACKEND");
        env.Clear();

        WebUiConfig config = WebUiConfig.FromEnvironment(_dir, ["--config", _configPath]);

        Assert.Equal(Path.GetFullPath(expected), config.ClientOptions.NativeLibraryPath);
        Assert.Contains("CUDA", config.NativeLibrarySource);
        Assert.False(config.RequireRealBackend);
    }

    [Fact]
    public void Explicit_Native_Library_Wins_Over_Auto_Detection()
    {
        MakeFakeCudaBuild();
        using EnvSnapshot env = new("QZI_NATIVE_LIBRARY", "QZI_WEBUI_NATIVE",
                                    "QZI_REQUIRE_REAL_BACKEND");
        env.Clear();
        Environment.SetEnvironmentVariable("QZI_NATIVE_LIBRARY", "/explicit/QwenZImageNative.dll");

        WebUiConfig config = WebUiConfig.FromEnvironment(_dir, ["--config", _configPath]);

        Assert.Equal("/explicit/QwenZImageNative.dll", config.ClientOptions.NativeLibraryPath);
        Assert.Equal("QZI_NATIVE_LIBRARY", config.NativeLibrarySource);
    }

    [Fact]
    public void Reference_Preference_Forces_The_Bundled_Stub()
    {
        MakeFakeCudaBuild();
        using EnvSnapshot env = new("QZI_NATIVE_LIBRARY", "QZI_WEBUI_NATIVE",
                                    "QZI_REQUIRE_REAL_BACKEND");
        env.Clear();
        Environment.SetEnvironmentVariable("QZI_WEBUI_NATIVE", "reference");

        WebUiConfig config = WebUiConfig.FromEnvironment(_dir, ["--config", _configPath]);

        Assert.Null(config.ClientOptions.NativeLibraryPath);
        Assert.Contains("reference", config.NativeLibrarySource);
    }

    [Fact]
    public void Require_Real_Backend_Is_Read_From_The_Environment()
    {
        using EnvSnapshot env = new("QZI_NATIVE_LIBRARY", "QZI_WEBUI_NATIVE",
                                    "QZI_REQUIRE_REAL_BACKEND");
        env.Clear();
        Environment.SetEnvironmentVariable("QZI_REQUIRE_REAL_BACKEND", "1");

        WebUiConfig config = WebUiConfig.FromEnvironment(_dir, ["--config", _configPath]);

        Assert.True(config.RequireRealBackend);
    }

    private string MakeFakeCudaBuild()
    {
        string name = OperatingSystem.IsWindows() ? "QwenZImageNative.dll"
                    : OperatingSystem.IsMacOS() ? "libQwenZImageNative.dylib"
                    : "libQwenZImageNative.so";
        string directory = Path.Combine(_dir, "artifacts", "native", "Test-AMD64-cuda");
        Directory.CreateDirectory(directory);
        string path = Path.Combine(directory, name);
        File.WriteAllText(path, "");
        return path;
    }

    /// <summary>Restores process-level variables the config resolver reads.</summary>
    private sealed class EnvSnapshot : IDisposable
    {
        private readonly Dictionary<string, string?> _saved = [];

        public EnvSnapshot(params string[] names)
        {
            foreach (string name in names) _saved[name] = Environment.GetEnvironmentVariable(name);
        }

        public void Clear()
        {
            foreach (string name in _saved.Keys) Environment.SetEnvironmentVariable(name, null);
        }

        public void Dispose()
        {
            foreach ((string name, string? value) in _saved)
                Environment.SetEnvironmentVariable(name, value);
        }
    }
}
