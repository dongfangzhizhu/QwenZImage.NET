using System.Collections.Concurrent;
using System.Diagnostics;
using System.Globalization;
using System.Runtime.InteropServices;
using System.Security.Cryptography;
using System.Text;
using System.Text.Json;
using System.Text.Json.Serialization;
using QwenZImage.NET;

namespace QwenZImage.PerformanceBenchmark;

/// <summary>
/// Release-mode performance benchmark for QwenZImage.NET against the real CUDA
/// native engine and real model weights. It covers every generation capability
/// (Qwen-Image 2.1 Turbo/Base/LoRA/edit/advanced edit/identity reference,
/// Z-Image bf16/Nunchaku int4/ControlNet/inpaint, low-VRAM profile and the
/// serial generation queue) and records wall time, phase breakdown, GPU /
/// process resource usage and objective image-quality metrics per case.
/// </summary>
internal static partial class Program
{
    private const string Prompt =
        "A red fox walks through fresh snow at dawn, cinematic light, sharp detail";

    private const double RealImageMaxPixelDelta = 20.0;

    private static int Main(string[] args)
    {
        Cli cli = Cli.Parse(args);
        if (cli.ShowHelp)
        {
            Console.WriteLine(Cli.HelpText);
            return 0;
        }

        if (cli.NativeLibrary is not null)
        {
            if (!File.Exists(cli.NativeLibrary))
            {
                Console.Error.WriteLine($"native library not found: {cli.NativeLibrary}");
                return 2;
            }
            Environment.SetEnvironmentVariable("QZI_NATIVE_LIBRARY", Path.GetFullPath(cli.NativeLibrary));
        }
        if (cli.ConfigPath is not null)
        {
            if (!File.Exists(cli.ConfigPath))
            {
                Console.Error.WriteLine($"config file not found: {cli.ConfigPath}");
                return 2;
            }
            Environment.SetEnvironmentVariable("QZI_CONFIG", Path.GetFullPath(cli.ConfigPath));
        }

        List<BenchCase> cases = BuildCases();
        if (cli.Only.Count > 0)
        {
            HashSet<string> wanted = new(cli.Only, StringComparer.Ordinal);
            cases = cases.Where(c => wanted.Contains(c.Id)).ToList();
            string[] unknown = cli.Only.Where(id => !cases.Any(c => c.Id == id)).ToArray();
            if (unknown.Length > 0)
            {
                Console.Error.WriteLine($"unknown case id(s): {string.Join(", ", unknown)}");
                return 2;
            }
        }
        if (cli.List)
        {
            foreach (BenchCase c in cases)
                Console.WriteLine($"{c.Id,-36} {c.Group,-12} {c.Description}");
            return 0;
        }
        if (cases.Count == 0)
        {
            Console.Error.WriteLine("no cases selected");
            return 2;
        }

        // Each engine group runs in its own child process so VRAM is fully
        // released between groups (one process can keep a residual CUDA
        // context after the native engine is disposed).
        if (Environment.GetEnvironmentVariable("QZI_BENCH_WORKER") != "1")
            return RunOrchestrated(cli, cases);

        Directory.CreateDirectory(cli.OutDirectory);
        Console.WriteLine("QwenZImage.NET performance benchmark");
        Console.WriteLine($"build      : {BuildConfiguration()}");
        Console.WriteLine($"output     : {Path.GetFullPath(cli.OutDirectory)}");
        Console.WriteLine($"cases      : {cases.Count}");
        Console.WriteLine($"native     : {cli.NativeLibrary ?? "runtime default"}");
        Console.WriteLine($"config     : {cli.ConfigPath ?? "auto-discovered"}");
        Console.WriteLine();

        Dictionary<string, string> environment = CollectEnvironment(cli.NativeLibrary, cli.ConfigPath);

        List<CaseResult> results = new();
        string? currentGroup = null;
        QziClient? client = null;
        bool aborted = false;
        using ResourceSampler sampler = new();

        try
        {
            foreach (BenchCase c in cases)
            {
                if (c.QueueOptions is not null && currentGroup == c.Group && client is not null)
                {
                    CaseResult queueResult = RunQueueCaseAsync(c, client, sampler, cli.OutDirectory,
                                                               cli.TimeoutMinutes).GetAwaiter().GetResult();
                    results.Add(queueResult);
                    PrintResult(queueResult);
                    WriteReports(cli, environment, results);
                    continue;
                }

                if (currentGroup != c.Group || client is null)
                {
                    client?.Dispose();
                    client = null;
                    currentGroup = c.Group;
                    QziClientOptions options = QziClientOptions.FromConfig(cli.ConfigPath);
                    client = new QziClient(options);
                    if (c.Profile is { } profile && profile != QziMemoryProfile.Auto)
                        client.SetMemoryProfile(profile);
                    EngineHealth h = client.GetHealth();
                    if (h.IsReferenceBackend)
                    {
                        Console.Error.WriteLine(
                            "REFUSING TO RUN: the deterministic reference backend (noise) is loaded. " +
                            "Point --native / QZI_NATIVE_LIBRARY at a CUDA build.");
                        aborted = true;
                        break;
                    }
                    Console.WriteLine($"--- engine group '{c.Group}' (real CUDA backend, " +
                                      $"VRAM {h.FreeVramMib}/{h.TotalVramMib} MiB, resident={h.ResidentModel}) ---");
                }

                CaseResult result = RunSingleCaseAsync(c, client, sampler, cli.OutDirectory,
                                                        cli.TimeoutMinutes).GetAwaiter().GetResult();
                results.Add(result);
                PrintResult(result);
                WriteReports(cli, environment, results);
            }
        }
        finally
        {
            client?.Dispose();
        }

        if (aborted) return 2;

        // Cross-case determinism and pixel-level comparisons are informational:
        // image validity/quality is the pass criterion, because byte-level
        // reproducibility depends on whether the native kernels use a
        // deterministic reduction order.
        ApplyCrossCaseChecks(cases, results, cli.OutDirectory);

        WriteReports(cli, environment, results);
        int failures = results.Count(r => !r.Passed);
        Console.WriteLine();
        Console.WriteLine($"=== {results.Count - failures}/{results.Count} cases passed");
        Console.WriteLine($"report: {Path.GetFullPath(Path.Combine(cli.OutDirectory, "report.md"))}");
        Console.WriteLine($"json  : {Path.GetFullPath(Path.Combine(cli.OutDirectory, "report.json"))}");
        return failures == 0 ? 0 : 1;
    }

    // ------------------------------------------------------------ orchestration

    private static readonly JsonSerializerOptions ResultJsonOptions = new()
    {
        PropertyNameCaseInsensitive = true
    };

    private sealed class ReportEnvelope
    {
        public List<CaseResult>? Cases { get; set; }
    }

    private static int RunOrchestrated(Cli cli, List<BenchCase> cases)
    {
        string outDir = Path.GetFullPath(cli.OutDirectory);
        string groupsDir = Path.Combine(outDir, ".groups");
        Directory.CreateDirectory(groupsDir);

        Console.WriteLine("QwenZImage.NET performance benchmark");
        Console.WriteLine($"build      : {BuildConfiguration()}");
        Console.WriteLine($"output     : {outDir}");
        Console.WriteLine($"cases      : {cases.Count}");
        Console.WriteLine($"native     : {cli.NativeLibrary ?? "runtime default"}");
        Console.WriteLine($"config     : {cli.ConfigPath ?? "auto-discovered"}");
        Console.WriteLine("isolation  : one child process per engine group (clean VRAM baseline)");
        Console.WriteLine();

        string assembly = typeof(Program).Assembly.Location;
        Dictionary<string, CaseResult> byId = new(StringComparer.Ordinal);

        foreach (string group in cases.Select(c => c.Group).Distinct())
        {
            List<BenchCase> groupCases = cases.Where(c => c.Group == group).ToList();
            string groupDir = Path.Combine(groupsDir, group);
            Directory.CreateDirectory(groupDir);

            ProcessStartInfo psi = new("dotnet")
            {
                UseShellExecute = false,
                WorkingDirectory = Environment.CurrentDirectory
            };
            psi.ArgumentList.Add(assembly);
            psi.ArgumentList.Add("--out");
            psi.ArgumentList.Add(groupDir);
            psi.ArgumentList.Add("--timeout-minutes");
            psi.ArgumentList.Add(cli.TimeoutMinutes.ToString(CultureInfo.InvariantCulture));
            if (cli.NativeLibrary is not null)
            {
                psi.ArgumentList.Add("--native");
                psi.ArgumentList.Add(cli.NativeLibrary);
            }
            if (cli.ConfigPath is not null)
            {
                psi.ArgumentList.Add("--config");
                psi.ArgumentList.Add(cli.ConfigPath);
            }
            foreach (BenchCase c in groupCases)
            {
                psi.ArgumentList.Add("--only");
                psi.ArgumentList.Add(c.Id);
            }
            psi.Environment["QZI_BENCH_WORKER"] = "1";

            Console.WriteLine($"--- engine group '{group}': {groupCases.Count} case(s), isolated process ---");
            using Process? p = Process.Start(psi);
            if (p is null)
            {
                Console.Error.WriteLine($"cannot start worker for group {group}");
                return 2;
            }
            p.WaitForExit();

            string groupReport = Path.Combine(groupDir, "report.json");
            if (!File.Exists(groupReport))
            {
                Console.Error.WriteLine($"worker for group {group} produced no report (exit {p.ExitCode})");
                return 2;
            }
            ReportEnvelope? parsed;
            try
            {
                parsed = JsonSerializer.Deserialize<ReportEnvelope>(File.ReadAllText(groupReport), ResultJsonOptions);
            }
            catch (Exception ex)
            {
                Console.Error.WriteLine($"cannot read group report {groupReport}: {ex.Message}");
                return 2;
            }
            if (parsed?.Cases is null)
            {
                Console.Error.WriteLine($"group report {groupReport} contains no cases");
                return 2;
            }
            foreach (CaseResult r in parsed.Cases) byId[r.Id] = r;
            foreach (string png in Directory.EnumerateFiles(groupDir, "*.png"))
                File.Copy(png, Path.Combine(outDir, Path.GetFileName(png)), overwrite: true);
        }

        List<CaseResult> results = cases.Select(c => byId.TryGetValue(c.Id, out CaseResult? r)
            ? r
            : new CaseResult { Id = c.Id, Group = c.Group, Passed = false, Error = "case produced no result" }
        ).ToList();

        // Cross-case determinism and pixel comparisons are informational: image
        // validity is the pass criterion, because byte-level reproducibility
        // depends on whether the native kernels use deterministic reductions.
        ApplyCrossCaseChecks(cases, results, outDir);

        Dictionary<string, string> environment = CollectEnvironment(cli.NativeLibrary, cli.ConfigPath);
        WriteReports(cli, environment, results);
        int failures = results.Count(r => !r.Passed);
        Console.WriteLine();
        Console.WriteLine($"=== {results.Count - failures}/{results.Count} cases passed");
        Console.WriteLine($"determinism: identical={results.Count(r => r.Determinism == "identical")}, " +
                          $"different={results.Count(r => r.Determinism == "different")}, " +
                          $"seed-distinct={results.Count(r => r.Determinism == "different(seed)")}");
        Console.WriteLine($"report: {Path.Combine(outDir, "report.md")}");
        Console.WriteLine($"json  : {Path.Combine(outDir, "report.json")}");
        return failures == 0 ? 0 : 1;
    }

    private static void ApplyCrossCaseChecks(List<BenchCase> cases, List<CaseResult> results,
                                             string outDir)
    {
        foreach ((BenchCase c, CaseResult r) in cases.Zip(results))
        {
            if (c.CompareWith is { } baselineId)
            {
                CaseResult? baseline = results.FirstOrDefault(x => x.Id == baselineId);
                bool same = baseline is { Sha256: not null } && baseline.Sha256 == r.Sha256;
                r.Determinism = same ? "identical" : "different";
                r.PixelCompare = ComparePngs(outDir, r, baseline, baselineId);
            }
            if (c.DifferentFrom is { } otherId)
            {
                CaseResult? other = results.FirstOrDefault(x => x.Id == otherId);
                bool different = other is { Sha256: not null } && other.Sha256 != r.Sha256;
                r.Determinism = different ? "different(seed)" : "unexpectedly-identical";
            }
            if (c.PixelCompareWith is { } pixelId)
            {
                CaseResult? other = results.FirstOrDefault(x => x.Id == pixelId);
                r.PixelCompare = ComparePngs(outDir, r, other, pixelId);
            }
        }
    }

    private static PixelComparison? ComparePngs(string outDir, CaseResult a, CaseResult? b,
                                                string baselineId)
    {
        if (b is null || a.PngFile is null || b.PngFile is null) return null;
        string pa = Path.Combine(outDir, a.PngFile);
        string pb = Path.Combine(outDir, b.PngFile);
        if (!File.Exists(pa) || !File.Exists(pb)) return null;
        return PngInspector.Compare(File.ReadAllBytes(pa), File.ReadAllBytes(pb))
            with { BaselineId = baselineId };
    }

    // ------------------------------------------------------------ case runner

    private static async Task<CaseResult> RunSingleCaseAsync(BenchCase c, QziClient client,
        ResourceSampler sampler, string outDir, int timeoutMinutes)
    {
        GenerationOptions options = c.Create();
        CaseResult result = NewResult(c, options);
        Console.WriteLine();
        Console.WriteLine($"[{c.Id}] {c.Description}");

        using CancellationTokenSource cts = new(TimeSpan.FromMinutes(timeoutMinutes));
        Process self = Process.GetCurrentProcess();
        self.Refresh();
        TimeSpan cpuStart = self.TotalProcessorTime;
        EngineHealth healthBefore = client.GetHealth();

        Stopwatch sw = new();
        ProgressTracker tracker = new(sw);
        sampler.BeginCase();
        sw.Restart();

        GenerationResult? image = null;
        try
        {
            image = client.Generate(options, tracker, cts.Token);
            sw.Stop();
            CaseResources resources = sampler.EndCase();
            self.Refresh();
            double cpuSeconds = (self.TotalProcessorTime - cpuStart).TotalSeconds;
            double wall = sw.Elapsed.TotalSeconds;

            byte[] png = image.PngSpan.ToArray();
            string file = Path.Combine(outDir, c.Id + ".png");
            image.SaveAsync(file).GetAwaiter().GetResult();
            PngAnalysis quality = PngInspector.Analyse(png);

            result.Passed = true;
            result.WallSeconds = Round(wall);
            result.ElapsedSeconds = Round(image.Elapsed.TotalSeconds);
            result.Phases = tracker.Build(wall);
            ApplyPhaseDurations(result);
            result.PngBytes = png.Length;
            result.PngFile = Path.GetFileName(file);
            result.Sha256 = Convert.ToHexStringLower(SHA256.HashData(png));
            result.Quality = quality;
            result.Resources = resources;
            result.CpuPercent = Round(wall > 0 ? cpuSeconds / wall / Environment.ProcessorCount * 100.0 : 0);

            result.Width = quality.Width;
            result.Height = quality.Height;
            result.Channels = quality.Channels;
            result.ColourType = quality.ColourType;
            result.RealImage = quality.Valid && quality.MeanAdjacentDelta < RealImageMaxPixelDelta &&
                               quality.LumaStd >= 4.0 && quality.LumaEntropy >= 4.0;
            result.WorkingSetPeakMiB = Round(self.PeakWorkingSet64 / 1048576.0);
            result.ServedBefore = healthBefore.Served;
            result.ServedAfter = client.GetHealth().Served;

            if (!quality.Valid)
            {
                result.Passed = false;
                result.Error = $"invalid PNG: {quality.Error}";
            }
            else if (quality.Width != options.Width || quality.Height != options.Height)
            {
                result.Passed = false;
                result.Error = $"PNG is {quality.Width}x{quality.Height}, expected {options.Width}x{options.Height}";
            }
            else if (quality.Channels != c.ExpectedChannels)
            {
                result.Passed = false;
                result.Error = $"PNG has {quality.Channels} channels, expected {c.ExpectedChannels}";
            }
            else if (!result.RealImage)
            {
                result.Passed = false;
                result.Error = "quality gate failed (looks like noise or a flat image)";
            }
            else if (c.ExpectedChannels == 4 && quality.AlphaDistinct <= 4)
            {
                result.Passed = false;
                result.Error = $"RGBA alpha plane has only {quality.AlphaDistinct} distinct values";
            }
        }
        catch (Exception ex)
        {
            sw.Stop();
            result.Resources = sampler.EndCase();
            result.WallSeconds = Round(sw.Elapsed.TotalSeconds);
            result.Passed = false;
            result.Error = $"{ex.GetType().Name}: {ex.Message}";
            result.Phases = tracker.Build(sw.Elapsed.TotalSeconds);
            ApplyPhaseDurations(result);
        }
        finally
        {
            image?.Dispose();
        }
        return result;
    }

    private static async Task<CaseResult> RunQueueCaseAsync(BenchCase c, QziClient client,
        ResourceSampler sampler, string outDir, int timeoutMinutes)
    {
        GenerationOptions[] requests = c.QueueOptions!;
        CaseResult result = NewResult(c, requests[0]);
        result.Request = $"queue: {string.Join(" + ", requests.Select(Describe))}";
        Console.WriteLine();
        Console.WriteLine($"[{c.Id}] {c.Description}");

        ConcurrentQueue<(long JobId, byte[] Png)> outputs = new();
        HashSet<long> running = new();
        object gate = new();
        int maxConcurrent = 0;
        int transitions = 0;

        using QziGenerationQueue queue = new(client, (job, image, _) =>
        {
            outputs.Enqueue((job.Id, image.PngSpan.ToArray()));
            return Task.CompletedTask;
        });
        queue.JobChanged += (_, job) =>
        {
            lock (gate)
            {
                if (job.State == QziJobState.Running)
                {
                    if (running.Add(job.Id)) transitions++;
                    if (running.Count > maxConcurrent) maxConcurrent = running.Count;
                }
                else if (job.IsTerminal && running.Remove(job.Id))
                {
                    transitions++;
                }
            }
        };

        using CancellationTokenSource cts = new(TimeSpan.FromMinutes(timeoutMinutes));
        Process self = Process.GetCurrentProcess();
        self.Refresh();
        TimeSpan cpuStart = self.TotalProcessorTime;
        sampler.BeginCase();
        Stopwatch sw = Stopwatch.StartNew();
        try
        {
            foreach (GenerationOptions request in requests) queue.Submit(request);
            await queue.WaitForIdleAsync(cts.Token);
            sw.Stop();
            result.Resources = sampler.EndCase();
            self.Refresh();
            double wall = sw.Elapsed.TotalSeconds;
            List<QziJob> jobs = queue.ListJobs().OrderBy(j => j.Id).ToList();
            List<(long JobId, byte[] Png)> captured = outputs.OrderBy(o => o.JobId).ToList();
            string[] files = new string[captured.Count];
            for (int i = 0; i < captured.Count; i++)
            {
                files[i] = Path.Combine(outDir, $"{c.Id}-{i + 1}.png");
                File.WriteAllBytes(files[i], captured[i].Png);
            }

            result.Passed = true;
            result.WallSeconds = Round(wall);
            result.ElapsedSeconds = Round(jobs.Sum(j => j.Elapsed.TotalSeconds));
            result.PngBytes = captured.Sum(o => o.Png.Length);
            result.PngFile = files.Length == 0 ? null : Path.GetFileName(files[0]);
            result.Sha256 = captured.Count == 0
                ? null : Convert.ToHexStringLower(SHA256.HashData(captured[0].Png));
            result.CpuPercent = Round(wall > 0 ? (self.TotalProcessorTime - cpuStart).TotalSeconds / wall /
                                                   Environment.ProcessorCount * 100.0 : 0);
            result.WorkingSetPeakMiB = Round(self.PeakWorkingSet64 / 1048576.0);
            result.QueueJobs = jobs.Count;
            result.QueueSuccessCount = jobs.Count(j => j.State == QziJobState.Done);
            result.QueueMaxConcurrent = maxConcurrent;
            result.QueueSumJobSeconds = Round(jobs.Sum(j => j.Elapsed.TotalSeconds));

            if (captured.Count > 0)
            {
                PngAnalysis first = PngInspector.Analyse(captured[0].Png);
                result.Quality = first;
                result.Width = first.Width;
                result.Height = first.Height;
                result.Channels = first.Channels;
                result.ColourType = first.ColourType;
                result.RealImage = captured.All(o =>
                {
                    PngAnalysis q = PngInspector.Analyse(o.Png);
                    return q.Valid && q.MeanAdjacentDelta < RealImageMaxPixelDelta;
                });
            }

            if (jobs.Count != requests.Length || result.QueueSuccessCount != requests.Length ||
                captured.Count != requests.Length)
            {
                result.Passed = false;
                result.Error = $"expected {requests.Length} completed jobs, got " +
                               $"jobs={jobs.Count}, done={result.QueueSuccessCount}, outputs={captured.Count}";
            }
            else if (maxConcurrent > 1)
            {
                result.Passed = false;
                result.Error = $"queue ran {maxConcurrent} jobs concurrently";
            }
            else if (!result.RealImage)
            {
                result.Passed = false;
                result.Error = "one or more queued outputs failed the real-image quality gate";
            }
            else if (jobs.Select(j => j.Id).Distinct().Count() != requests.Length)
            {
                result.Passed = false;
                result.Error = "job ids are not unique";
            }
        }
        catch (Exception ex)
        {
            sw.Stop();
            result.Resources = sampler.EndCase();
            result.WallSeconds = Round(sw.Elapsed.TotalSeconds);
            result.Passed = false;
            result.Error = $"{ex.GetType().Name}: {ex.Message}";
            result.QueueMaxConcurrent = maxConcurrent;
        }
        return result;
    }

    private static void ApplyPhaseDurations(CaseResult result)
    {
        foreach (PhaseSpan span in result.Phases)
        {
            switch (span.Phase)
            {
                case GenerationPhase.ModelLoad: result.ModelLoadSeconds = Round(span.DurationSeconds); break;
                case GenerationPhase.Text: result.TextSeconds = Round(span.DurationSeconds); break;
                case GenerationPhase.ImageEncode: result.ImageEncodeSeconds = Round(span.DurationSeconds); break;
                case GenerationPhase.Dit: result.DitSeconds = Round(span.DurationSeconds); break;
                case GenerationPhase.Vae: result.VaeSeconds = Round(span.DurationSeconds); break;
                case GenerationPhase.Encode: result.EncodeSeconds = Round(span.DurationSeconds); break;
            }
        }
        result.ComputeSeconds = Round(Math.Max(0, result.WallSeconds - result.ModelLoadSeconds));
    }

    private static CaseResult NewResult(BenchCase c, GenerationOptions options) => new()
    {
        Id = c.Id,
        Group = c.Group,
        Category = c.Category,
        Description = c.Description,
        Request = Describe(options),
        ExpectedChannels = c.ExpectedChannels,
        Profile = c.Profile?.ToString() ?? "config/auto",
        MemoryProfileGroup = c.Group,
    };

    private static void PrintResult(CaseResult r)
    {
        if (r.Passed)
        {
            Console.WriteLine($"  PASS  wall={r.WallSeconds:F1}s (load {r.ModelLoadSeconds:F1}s, " +
                              $"text {r.TextSeconds:F1}s, dit {r.DitSeconds:F1}s, vae {r.VaeSeconds:F1}s)  " +
                              $"{r.Width}x{r.Height}x{r.Channels}  {r.PngBytes} bytes  " +
                              $"delta={r.Quality.MeanAdjacentDelta:F2}  sha={r.Sha256?[..12]}");
            Console.WriteLine($"        GPU peak={r.Resources.GpuMemoryPeakMiB:F0} MiB " +
                              $"(+{r.Resources.GpuMemoryPeakDeltaMiB:F0}), util avg={r.Resources.GpuUtilizationAvgPercent:F0}% max={r.Resources.GpuUtilizationMaxPercent:F0}%, " +
                              $"WS peak={r.Resources.WorkingSetPeakMiB:F0} MiB, CPU={r.CpuPercent:F0}%");
        }
        else
        {
            Console.WriteLine($"  FAIL  wall={r.WallSeconds:F1}s  {r.Error}");
        }
    }

    // ------------------------------------------------------------- definitions

    private static List<BenchCase> BuildCases() =>
    [
        // ---- Qwen-Image 2.1 (high profile, one resident engine) ----
        new("qwen21-turbo-512-cold", "qwen-high", "Qwen21-T2I",
            "Qwen-Image 2.1 Turbo 512x512 cold load (8 steps)",
            () => Qwen(512, 512)),
        new("qwen21-turbo-512-warm", "qwen-high", "Qwen21-T2I",
            "Qwen-Image 2.1 Turbo 512x512 warm repeat (determinism check vs cold)",
            () => Qwen(512, 512), CompareWith: "qwen21-turbo-512-cold"),
        new("qwen21-turbo-512-warm2", "qwen-high", "Qwen21-T2I",
            "Qwen-Image 2.1 Turbo 512x512 second warm repeat (determinism check vs warm)",
            () => Qwen(512, 512), CompareWith: "qwen21-turbo-512-warm"),
        new("qwen21-turbo-1024", "qwen-high", "Qwen21-T2I",
            "Qwen-Image 2.1 Turbo 1024x1024 warm",
            () => Qwen(1024, 1024)),
        new("qwen21-turbo-seed43-512", "qwen-high", "Qwen21-T2I",
            "Qwen-Image 2.1 Turbo 512x512 different seed (must differ)",
            () => Qwen(512, 512, seed: 43), DifferentFrom: "qwen21-turbo-512-cold"),
        new("qwen21-edit-512", "qwen-high", "Qwen21-Edit",
            "Qwen-Image 2.1 edit 512x512 reference + mask (strength 0.75)",
            () => new Qwen21EditOptions
            {
                Prompt = "a quiet mountain lake at dawn, cinematic light",
                Width = 512, Height = 512, Seed = 42, Tier = QwenImageTier.Turbo,
                Reference = MakeScene(512),
                Mask = MakeMask(512),
                Strength = 0.75f,
                MaskingStrength = 1.0f
            }),
        new("qwen21-edit-ex-outpaint-512", "qwen-high", "Qwen21-EditEx",
            "Qwen-Image 2.1 Red Canvas outpainting 384 -> 512 (64 px margins)",
            () => new Qwen21EditExOptions
            {
                Prompt = "extend the snowy forest beyond the frame, cinematic light",
                Width = 512, Height = 512, Seed = 42, Tier = QwenImageTier.Turbo,
                Reference = MakeScene(384, 1),
                MarginTop = 64, MarginBottom = 64, MarginLeft = 64, MarginRight = 64
            }),
        new("qwen21-edit-ex-lanpaint-512", "qwen-high", "Qwen21-EditEx",
            "Qwen-Image 2.1 LanPaint mode 2 (2 inner iterations) 512x512",
            () => new Qwen21EditExOptions
            {
                Prompt = "repaint the masked region with a red fox, cinematic light",
                Width = 512, Height = 512, Seed = 42, Tier = QwenImageTier.Turbo,
                Reference = MakeScene(512),
                Mask = MakeMask(512),
                ModelMode = Qwen21EditMode.LanPaint2
            }),
        new("qwen21-edit-ex-rgba-512", "qwen-high", "Qwen21-EditEx",
            "Qwen-Image 2.1 advanced edit with RGBA PNG output (colour type 6)",
            () => new Qwen21EditExOptions
            {
                Prompt = "turn the scene into a watercolour painting, soft light",
                Width = 512, Height = 512, Seed = 42, Tier = QwenImageTier.Turbo,
                Reference = MakeScene(512, 2),
                Rgba = true
            }, ExpectedChannels: 4),
        new("qwen21-identity-512", "qwen-high", "Qwen21-Identity",
            "Qwen-Image 2.1 identity reference 512x512 (1 reference image)",
            () => new Qwen21IdentityRefOptions
            {
                Prompt = "the same person, wearing a modern short jacket and round sunglasses, " +
                         "street fashion, front view, cinematic light",
                Width = 512, Height = 512, Seed = 42, Tier = QwenImageTier.Turbo,
                References = [MakePortrait(512, 0)],
                IdentityRefWeight = 70,
                ReferenceEncodeMaxSide = 512
            }),
        new("qwen21-identity-multi-512", "qwen-high", "Qwen21-Identity",
            "Qwen-Image 2.1 identity reference 512x512 (2 reference images)",
            () => new Qwen21IdentityRefOptions
            {
                Prompt = "the same person in a bright red jacket, city street, three-quarter view",
                Width = 512, Height = 512, Seed = 42, Tier = QwenImageTier.Turbo,
                References = [MakePortrait(512, 0), MakePortrait(512, 1)],
                IdentityRefWeight = 70,
                ReferenceEncodeMaxSide = 512
            }),
        new("qwen21-base-512", "qwen-high", "Qwen21-T2I",
            "Qwen-Image 2.1 Base 512x512 (8 steps, guidance 4, negative prompt)",
            () => new QwenImageOptions
            {
                Prompt = Prompt, Width = 512, Height = 512, Seed = 42,
                Tier = QwenImageTier.Base, Steps = 8, Guidance = 4.0f,
                NegativePrompt = "blurry, low quality, distorted"
            }),
        new("qwen21-turbo-lora-512", "qwen-high", "Qwen21-LoRA",
            "Qwen-Image 2.1 Turbo + LoRA (DMD2 2 steps adapter, scale 1.0) 512x512",
            () => new QwenImageOptions
            {
                Prompt = Prompt, Width = 512, Height = 512, Seed = 42,
                Tier = QwenImageTier.Turbo,
                Lora = "qwen_image_2.1_DMD2-2steps.safetensors",
                LoraScale = 1.0f
            }),

        // ---- Z-Image (high profile, one resident engine) ----
        new("zimage-bf16-512-cold", "zimage-high", "ZImage-T2I",
            "Z-Image Turbo bf16 512x512 cold load",
            () => ZImage(512, 512, "bf16")),
        new("zimage-bf16-512-warm", "zimage-high", "ZImage-T2I",
            "Z-Image Turbo bf16 512x512 warm repeat (determinism check)",
            () => ZImage(512, 512, "bf16"), CompareWith: "zimage-bf16-512-cold"),
        new("zimage-bf16-1024", "zimage-high", "ZImage-T2I",
            "Z-Image Turbo bf16 1024x1024 warm",
            () => ZImage(1024, 1024, "bf16")),
        new("zimage-bf16-seed43-512", "zimage-high", "ZImage-T2I",
            "Z-Image Turbo bf16 512x512 different seed (must differ)",
            () => ZImage(512, 512, "bf16", seed: 43), DifferentFrom: "zimage-bf16-512-cold"),
        new("zimage-nunchaku-r32-512", "zimage-high", "ZImage-Nunchaku",
            "Z-Image Turbo Nunchaku int4 r32 512x512 (checkpoint switch)",
            () => ZImage(512, 512, "nunchaku-r32")),
        new("zimage-nunchaku-r32-512-warm", "zimage-high", "ZImage-Nunchaku",
            "Z-Image Turbo Nunchaku int4 r32 512x512 warm repeat (determinism check)",
            () => ZImage(512, 512, "nunchaku-r32"), CompareWith: "zimage-nunchaku-r32-512"),
        new("zimage-nunchaku-r256-512", "zimage-high", "ZImage-Nunchaku",
            "Z-Image Turbo Nunchaku int4 r256 512x512 (checkpoint switch)",
            () => ZImage(512, 512, "nunchaku-r256")),
        new("zimage-control-512", "zimage-high", "ZImage-ControlNet",
            "Z-Image ControlNet Union 2.1 512x512 (pose control, scale 0.65)",
            () => new ZImageControlOptions
            {
                Prompt = Prompt, Width = 512, Height = 512, Seed = 42,
                Checkpoint = "bf16",
                ControlImage = MakeStickControl(512),
                ControlType = "pose",
                ControlScale = 0.65f
            }),
        new("zimage-inpaint-512", "zimage-high", "ZImage-Inpaint",
            "Z-Image Union 2.1 mask inpainting 512x512 (checkpoint bf16)",
            () => new ZImageInpaintOptions
            {
                Prompt = "repaint the masked region with a red fox in snow, cinematic light",
                Width = 512, Height = 512, Seed = 42,
                Checkpoint = "bf16",
                ControlImage = MakeScene(512, 3),
                Mask = MakeMask(512),
                ControlType = "raw",
                ControlScale = 0.65f
            }),
        new("queue-2x-zimage-bf16-512", "zimage-high", "Queue",
            "QziGenerationQueue: two serial Z-Image bf16 512x512 jobs (warm)",
            () => ZImage(512, 512, "bf16"),
            QueueOptions:
            [
                ZImage(512, 512, "bf16", seed: 100),
                ZImage(512, 512, "bf16", seed: 101)
            ]),

        // ---- low-VRAM profile on a fresh engine (DiT block swapping) ----
        new("qwen21-turbo-low-profile-512", "qwen-low", "MemoryProfile",
            "Qwen-Image 2.1 Turbo 512x512 with low-VRAM profile (fresh engine, block swap)",
            () => Qwen(512, 512),
            Profile: QziMemoryProfile.Low,
            PixelCompareWith: "qwen21-turbo-512-cold"),
    ];

    private static QwenImageOptions Qwen(int width, int height, ulong seed = 42) => new()
    {
        Prompt = Prompt, Width = width, Height = height, Seed = seed,
        Tier = QwenImageTier.Turbo
    };

    private static ZImageOptions ZImage(int width, int height, string checkpoint, ulong seed = 42) => new()
    {
        Prompt = Prompt, Width = width, Height = height, Seed = seed,
        Checkpoint = checkpoint
    };

    private static string Describe(GenerationOptions options) => options switch
    {
        Qwen21EditExOptions ex => $"qwen21-edit-ex {ex.Width}x{ex.Height} mode={ex.ModelMode} " +
                                  $"rgba={(ex.Rgba ? 1 : 0)} margins={ex.MarginTop}/{ex.MarginBottom}/{ex.MarginLeft}/{ex.MarginRight}",
        Qwen21EditOptions edit => $"qwen21-edit {edit.Width}x{edit.Height} strength={edit.EffectiveStrength} " +
                                  $"mask={(edit.Mask is null ? "no" : "yes")}",
        Qwen21IdentityRefOptions id => $"qwen21-identity {id.Width}x{id.Height} refs={id.References.Count} " +
                                       $"weight={id.EffectiveIdentityRefWeight}",
        QwenImageOptions q => $"qwen21 {q.Width}x{q.Height} tier={q.Tier} steps={q.EffectiveSteps}" +
                              (q.Lora is null ? "" : $" lora={q.Lora}@{q.EffectiveLoraScale}"),
        ZImageInpaintOptions inp => $"zimage-inpaint {inp.Width}x{inp.Height} checkpoint={inp.Checkpoint} mask=yes",
        ZImageControlOptions ctl => $"zimage-control {ctl.Width}x{ctl.Height} checkpoint={ctl.Checkpoint} " +
                                    $"type={ctl.ControlType} scale={ctl.ControlScale}",
        ZImageOptions z => $"zimage {z.Width}x{z.Height} checkpoint={z.Checkpoint}",
        _ => options.GetType().Name
    };

    // ------------------------------------------------- procedural test images

    private static QziRasterImage MakeScene(int size, int variant = 0)
    {
        int n = size * size;
        byte[] planar = new byte[n * 3];
        double sunX = size * (0.62 + 0.05 * variant), sunY = size * 0.28, sunR = size * 0.09;
        for (int y = 0; y < size; y++)
        {
            double v = (double)y / Math.Max(1, size - 1);
            for (int x = 0; x < size; x++)
            {
                double u = (double)x / Math.Max(1, size - 1);
                double r, g, b;
                if (v < 0.52)
                {
                    // sky: blue at top to warm horizon
                    double t = v / 0.52;
                    r = 70 + 150 * t;
                    g = 110 + 110 * t;
                    b = 190 - 30 * t;
                }
                else
                {
                    // lake / snow ground with gentle waves
                    double t = (v - 0.52) / 0.48;
                    double wave = 12 * Math.Sin((u * 9 + variant) * Math.PI) * Math.Sin(t * 6);
                    r = 150 - 70 * t + wave;
                    g = 165 - 60 * t + wave;
                    b = 185 - 40 * t + wave;
                    // dark hill silhouette near the horizon
                    double hill = 0.52 + 0.045 * Math.Sin(u * 7 + variant) + 0.02 * Math.Sin(u * 19);
                    if (v < hill) { r = 55 + 20 * u; g = 70 + 20 * u; b = 80; }
                }
                double dx = x - sunX, dy = y - sunY;
                double d = Math.Sqrt(dx * dx + dy * dy);
                if (d < sunR)
                {
                    double k = 1 - d / sunR * 0.25;
                    r = 240 * k; g = 215 * k; b = 150 * k;
                }
                if (variant == 2 && ((x / 24 + y / 24) & 1) == 0)
                {
                    r *= 0.92; g *= 0.92; b *= 0.92;
                }
                int i = y * size + x;
                planar[i] = ClampByte(r);
                planar[n + i] = ClampByte(g);
                planar[2 * n + i] = ClampByte(b);
            }
        }
        return QziRasterImage.FromPlanar(planar, size, size, 3);
    }

    private static QziRasterImage MakePortrait(int size, int variant)
    {
        // A simple synthetic portrait-like scene (skin-tone oval on a soft backdrop).
        int n = size * size;
        byte[] planar = new byte[n * 3];
        double cx = size * 0.5, cy = size * 0.44, rx = size * 0.20, ry = size * 0.26;
        double hx = size * 0.5, hy = size * 0.46, hrx = size * 0.11, hry = size * 0.13;
        for (int y = 0; y < size; y++)
        {
            for (int x = 0; x < size; x++)
            {
                double bgr = 45 + 55 * (double)x / size + 25 * variant;
                double r = bgr + 20, g = bgr + 30, b = bgr + 45;
                // shoulders / jacket
                double body = Math.Pow((x - cx) / (size * 0.36), 2) + Math.Pow((y - size * 0.95) / (size * 0.42), 2);
                if (body < 1.0)
                {
                    if (variant == 0) { r = 55; g = 95; b = 160; }
                    else { r = 170; g = 55; b = 55; }
                }
                double head = Math.Pow((x - cx) / rx, 2) + Math.Pow((y - cy) / ry, 2);
                if (head < 1.0) { r = 205; g = 155; b = 125; }
                double face = Math.Pow((x - hx) / hrx, 2) + Math.Pow((y - hy) / hry, 2);
                if (face < 1.0) { r = 232; g = 186; b = 155; }
                if (face < 0.72 && y < hy + hry * 0.2) { r = 55; g = 42; b = 38; } // hair
                int i = y * size + x;
                planar[i] = ClampByte(r);
                planar[n + i] = ClampByte(g);
                planar[2 * n + i] = ClampByte(b);
            }
        }
        return QziRasterImage.FromPlanar(planar, size, size, 3);
    }

    private static QziRasterImage MakeStickControl(int size)
    {
        int n = size * size;
        byte[] planar = new byte[n * 3];
        double cx = size * 0.5;
        for (int y = 0; y < size; y++)
        {
            for (int x = 0; x < size; x++)
            {
                bool white = false;
                double dx = x - cx, dy = y - size * 0.20;
                double head = Math.Sqrt(dx * dx + dy * dy);
                if (head >= size * 0.055 && head <= size * 0.070) white = true;
                if (Math.Abs(x - cx) <= size * 0.012 && y >= size * 0.27 && y <= size * 0.58) white = true;
                if (y >= size * 0.34 && y <= size * 0.365 && Math.Abs(x - cx) <= size * 0.16) white = true;
                int legY = (int)(size * 0.42);
                if (y >= legY && y <= (int)(size * 0.82) &&
                    (Math.Abs(x - (cx - (y - legY) * 0.28)) <= size * 0.012 ||
                     Math.Abs(x - (cx + (y - legY) * 0.28)) <= size * 0.012)) white = true;
                if (white)
                {
                    int i = y * size + x;
                    planar[i] = planar[n + i] = planar[2 * n + i] = 255;
                }
            }
        }
        return QziRasterImage.FromPlanar(planar, size, size, 3);
    }

    private static QziRasterImage MakeMask(int size)
    {
        int n = size * size;
        byte[] mask = new byte[n];
        int x0 = size * 3 / 8, x1 = size * 5 / 8, y0 = size * 3 / 8, y1 = size * 5 / 8;
        for (int y = y0; y < y1; y++)
            for (int x = x0; x < x1; x++)
                mask[y * size + x] = 255;
        return QziRasterImage.FromPlanar(mask, size, size, 1);
    }

    private static byte ClampByte(double v) => (byte)Math.Clamp((int)Math.Round(v), 0, 255);

    // --------------------------------------------------------------- reports

    private static void WriteReports(Cli cli, Dictionary<string, string> environment,
                                     List<CaseResult> results)
    {
        string outDir = cli.OutDirectory;
        Directory.CreateDirectory(outDir);

        var envelope = new
        {
            generated_utc = DateTime.UtcNow.ToString("O", CultureInfo.InvariantCulture),
            tool = "tools/PerformanceBenchmark",
            build = BuildConfiguration(),
            environment,
            summary = new
            {
                cases = results.Count,
                passed = results.Count(r => r.Passed),
                failed = results.Count(r => !r.Passed),
                total_wall_seconds = Math.Round(results.Sum(r => r.WallSeconds), 1),
                png_total_bytes = results.Sum(r => r.PngBytes),
                all_outputs_real_images = results.All(r => r.RealImage)
            },
            cases = results
        };
        JsonSerializerOptions json = new()
        {
            WriteIndented = true,
            DefaultIgnoreCondition = JsonIgnoreCondition.WhenWritingNull,
            Encoder = System.Text.Encodings.Web.JavaScriptEncoder.UnsafeRelaxedJsonEscaping
        };
        File.WriteAllText(Path.Combine(outDir, "report.json"), JsonSerializer.Serialize(envelope, json));

        StringBuilder md = new();
        md.AppendLine("# QwenZImage.NET 性能测试报告（Release + 真实 CUDA 后端）");
        md.AppendLine();
        md.AppendLine($"生成时间（UTC）：{DateTime.UtcNow:yyyy-MM-dd HH:mm:ss}  ");
        md.AppendLine($"构建配置：`{BuildConfiguration()}`  ");
        md.AppendLine($"Native：`{cli.NativeLibrary ?? "runtime default"}`  ");
        md.AppendLine($"配置：`{cli.ConfigPath ?? "auto-discovered"}`  ");
        foreach ((string k, string v) in environment)
            md.AppendLine($"{k}：{v}  ");
        md.AppendLine();
        md.AppendLine($"用例：{results.Count} | 通过：{results.Count(r => r.Passed)} | 失败：{results.Count(r => !r.Passed)} | " +
                      $"累计墙钟时间：{results.Sum(r => r.WallSeconds):F1}s");
        md.AppendLine();
        md.AppendLine("## 耗时与质量总览");
        md.AppendLine();
        md.AppendLine("| 用例 | 分组 | 请求 | 状态 | 总耗时(s) | 模型加载(s) | 文本(s) | 图像编码(s) | DiT(s) | VAE(s) | PNG编码(s) | 输出 | PNG 字节 | 像素相邻差 | 亮度熵 | 梯度均值 | SHA-256(12) |");
        md.AppendLine("| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: | --- |");
        foreach (CaseResult r in results)
        {
            string output = r.Width > 0 ? $"{r.Width}x{r.Height}x{r.Channels}" : "-";
            md.AppendLine($"| `{r.Id}` | {r.Group} | {Escape(r.Request)} | {(r.Passed ? "PASS" : "FAIL")} | " +
                          $"{r.WallSeconds:F1} | {r.ModelLoadSeconds:F1} | {r.TextSeconds:F1} | " +
                          $"{r.ImageEncodeSeconds:F1} | {r.DitSeconds:F1} | {r.VaeSeconds:F1} | " +
                          $"{r.EncodeSeconds:F1} | " +
                          $"{output} | {r.PngBytes} | " +
                          $"{r.Quality.MeanAdjacentDelta:F2} | {r.Quality.LumaEntropy:F2} | " +
                          $"{r.Quality.Sharpness:F2} | `{r.Sha256?[..Math.Min(12, r.Sha256.Length)]}` |");
            if (!r.Passed && r.Error is not null)
                md.AppendLine($"|  |  | ↳ {Escape(r.Error)} |  |  |  |  |  |  |  |  |  |  |  |  |  |  |");
        }
        md.AppendLine();
        md.AppendLine("## 资源占用");
        md.AppendLine();
        md.AppendLine("| 用例 | GPU 峰值(MiB) | GPU 基线(MiB) | GPU 峰值增量(MiB) | GPU 利用率均值/峰值(%) | 峰值功耗(W) | 最高温度(°C) | 进程峰值工作集(MiB) | 进程峰值私有内存(MiB) | 进程 CPU 均值(%) |");
        md.AppendLine("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |");
        foreach (CaseResult r in results)
        {
            md.AppendLine($"| `{r.Id}` | {r.Resources.GpuMemoryPeakMiB:F0} | {r.Resources.GpuMemoryBaselineMiB:F0} | " +
                          $"{r.Resources.GpuMemoryPeakDeltaMiB:F0} | " +
                          $"{r.Resources.GpuUtilizationAvgPercent:F0}/{r.Resources.GpuUtilizationMaxPercent:F0} | " +
                          $"{r.Resources.PowerMaxW:F0} | {r.Resources.TemperatureMaxC:F0} | " +
                          $"{r.Resources.WorkingSetPeakMiB:F0} | {r.Resources.PrivateBytesPeakMiB:F0} | {r.CpuPercent:F0} |");
        }
        md.AppendLine();
        md.AppendLine("## 阶段轨迹");
        md.AppendLine();
        md.AppendLine("| 用例 | 阶段顺序 | 备注 |");
        md.AppendLine("| --- | --- | --- |");
        foreach (CaseResult r in results)
        {
            string phases = r.Phases.Count == 0
                ? (r.QueueJobs is not null ? "Queue -> (Dit -> Vae -> Encode) x N" : "-")
                : string.Join(" → ", r.Phases.Select(p => $"{p.Phase} {p.DurationSeconds:F1}s"));
            string note = r.QueueJobs is not null
                ? $"jobs={r.QueueJobs}, done={r.QueueSuccessCount}, max_concurrent={r.QueueMaxConcurrent}, " +
                  $"sum_job_seconds={r.QueueSumJobSeconds:F1}"
                : "";
            md.AppendLine($"| `{r.Id}` | {phases} | {note} |");
        }
        md.AppendLine();
        md.AppendLine("## 确定性与一致性");
        md.AppendLine();
        md.AppendLine("| 用例 | 对照用例 | 输出哈希关系 | 像素平均绝对差 | 最大像素差 | 完全相同像素占比 | PSNR(dB) |");
        md.AppendLine("| --- | --- | --- | ---: | ---: | ---: | ---: |");
        foreach (CaseResult r in results)
        {
            if (r.Determinism is null && r.PixelCompare is null) continue;
            string relation = r.Determinism ?? "-";
            string baseline = r.PixelCompare?.BaselineId ?? "-";
            string mean = "-", max = "-", identical = "-", psnr = "-";
            if (r.PixelCompare is { Available: true } pc)
            {
                mean = $"{pc.MeanAbsDiff:F3}";
                max = $"{pc.MaxAbsDiff}";
                identical = $"{pc.IdenticalFraction * 100:F2}%";
                psnr = $"{pc.PsnrDb:F2}";
            }
            md.AppendLine($"| `{r.Id}` | `{baseline}` | {relation} | {mean} | {max} | {identical} | {psnr} |");
        }
        md.AppendLine();
        md.AppendLine("## 指标说明");
        md.AppendLine();
        md.AppendLine("- **总耗时**：`QziClient.Generate*` 墙钟时间；**模型加载**为 `ModelLoad` 阶段，**文本/DiT/VAE** 分别对应 `Text`/`Dit`/`Vae` 阶段。");
        md.AppendLine($"- **像素相邻差**：解码 PNG 后同通道水平相邻像素绝对差均值；真实照片约 2–4，参考后端噪点约 85，阈值 < {RealImageMaxPixelDelta:0} 判定为真实模型图。");
        md.AppendLine("- **亮度熵**：8-bit 亮度直方图的 Shannon 熵（0–8）；**梯度均值**：亮度平均梯度幅值，衡量边缘清晰度。");
        md.AppendLine("- **GPU 峰值/增量**：`nvidia-smi` 每 200 ms 采样；增量为相对用例开始时的设备已用显存差值。每个引擎分组在独立子进程中运行，分组之间显存基线干净。");
        md.AppendLine("- **进程 CPU/内存**：整组工作进程（含 CUDA 线程），CPU 为单核归一化到整机的百分比；私有内存包含 CUDA 设备分配（WDDM 将其计入进程提交内存），不等同于主机内存占用。");
        md.AppendLine("- **确定性与一致性**：对相同请求的重复调用，比较 PNG 的 SHA-256（identical / different）以及解码后逐像素差异（平均绝对差、最大差、完全相同像素占比、PSNR）。该检查仅作信息记录，不参与 PASS/FAIL；哈希不同不代表图像不同，PSNR 高说明数值上等价。");
        File.WriteAllText(Path.Combine(outDir, "report.md"), md.ToString());
    }

    private static string Escape(string value) => value.Replace("|", "\\|", StringComparison.Ordinal);

    private static Dictionary<string, string> CollectEnvironment(string? native, string? config)
    {
        Dictionary<string, string> env = new()
        {
            ["操作系统"] = RuntimeInformation.OSDescription,
            ["运行时"] = RuntimeInformation.FrameworkDescription,
            ["进程架构"] = RuntimeInformation.ProcessArchitecture.ToString(),
            ["CPU"] = Environment.GetEnvironmentVariable("PROCESSOR_IDENTIFIER") ?? "unknown",
            ["物理内存(GB)"] = TotalPhysicalMemoryGiB().ToString("F1", CultureInfo.InvariantCulture)
        };
        try
        {
            ProcessStartInfo psi = new("nvidia-smi")
            {
                UseShellExecute = false, RedirectStandardOutput = true, CreateNoWindow = true
            };
            psi.ArgumentList.Add("--query-gpu=name,driver_version,memory.total");
            psi.ArgumentList.Add("--format=csv,noheader");
            using Process? p = Process.Start(psi);
            string? line = p?.StandardOutput.ReadLine();
            if (!string.IsNullOrWhiteSpace(line))
            {
                // Drop the unit suffix so the value is a plain number.
                env["GPU"] = line.Trim().Replace(" MiB", "", StringComparison.OrdinalIgnoreCase);
            }
        }
        catch { }
        env["Native 库"] = native ?? "(runtime probing)";
        env["配置文件"] = config ?? "(auto-discovered)";
        return env;
    }

    private static double TotalPhysicalMemoryGiB()
    {
        try
        {
            MEMORYSTATUSEX status = new() { dwLength = (uint)Marshal.SizeOf<MEMORYSTATUSEX>() };
            if (GlobalMemoryStatusEx(ref status)) return status.ullTotalPhys / 1073741824.0;
        }
        catch { }
        return 0;
    }

    [StructLayout(LayoutKind.Sequential)]
    private struct MEMORYSTATUSEX
    {
        public uint dwLength;
        public uint dwMemoryLoad;
        public ulong ullTotalPhys;
        public ulong ullAvailPhys;
        public ulong ullTotalPageFile;
        public ulong ullAvailPageFile;
        public ulong ullTotalVirtual;
        public ulong ullAvailVirtual;
        public ulong ullAvailExtendedVirtual;
    }

    [DllImport("kernel32.dll", SetLastError = true)]
    private static extern bool GlobalMemoryStatusEx(ref MEMORYSTATUSEX lpBuffer);

    private static string BuildConfiguration()
    {
#if DEBUG
        string configuration = "Debug";
#else
        string configuration = "Release";
#endif
        return configuration;
    }

    private static double Round(double value) => Math.Round(value, 2);
}

// ------------------------------------------------------------- data types

internal sealed class BenchCase(
    string Id, string Group, string Category, string Description,
    Func<GenerationOptions> Create, QziMemoryProfile? Profile = null,
    string? CompareWith = null, string? DifferentFrom = null,
    string? PixelCompareWith = null,
    int ExpectedChannels = 3, GenerationOptions[]? QueueOptions = null)
{
    public string Id { get; } = Id;
    public string Group { get; } = Group;
    public string Category { get; } = Category;
    public string Description { get; } = Description;
    public Func<GenerationOptions> Create { get; } = Create;
    public QziMemoryProfile? Profile { get; } = Profile;
    public string? CompareWith { get; } = CompareWith;
    public string? DifferentFrom { get; } = DifferentFrom;
    public string? PixelCompareWith { get; } = PixelCompareWith;
    public int ExpectedChannels { get; } = ExpectedChannels;
    public GenerationOptions[]? QueueOptions { get; } = QueueOptions;
}

internal sealed class PhaseSpan
{
    public GenerationPhase Phase { get; set; }
    public double StartSeconds { get; set; }
    public double EndSeconds { get; set; }
    public double DurationSeconds { get; set; }
    public int Completed { get; set; }
    public int Total { get; set; }
}

internal sealed class ProgressTracker(Stopwatch stopwatch) : IProgress<GenerationProgress>
{
    private readonly object _gate = new();
    private readonly List<PhaseSpan> _spans = new();

    public void Report(GenerationProgress value)
    {
        double now = stopwatch.Elapsed.TotalSeconds;
        lock (_gate)
        {
            PhaseSpan? existing = _spans.FirstOrDefault(s => s.Phase == value.Phase);
            if (existing is null)
            {
                _spans.Add(new PhaseSpan
                {
                    Phase = value.Phase,
                    StartSeconds = now,
                    EndSeconds = now,
                    Completed = value.Completed,
                    Total = value.Total
                });
            }
            else
            {
                existing.EndSeconds = now;
                existing.Completed = value.Completed;
                existing.Total = value.Total;
            }
        }
    }

    public List<PhaseSpan> Build(double totalSeconds)
    {
        lock (_gate)
        {
            List<PhaseSpan> ordered = _spans.OrderBy(s => s.StartSeconds).ToList();
            for (int i = 0; i < ordered.Count; i++)
            {
                double end = i + 1 < ordered.Count ? ordered[i + 1].StartSeconds : totalSeconds;
                ordered[i].StartSeconds = Math.Round(ordered[i].StartSeconds, 2);
                ordered[i].EndSeconds = Math.Round(Math.Max(ordered[i].StartSeconds, end), 2);
                ordered[i].DurationSeconds = Math.Round(Math.Max(0, end - ordered[i].StartSeconds), 2);
            }
            return ordered;
        }
    }
}

internal sealed class CaseResult
{
    public string Id { get; set; } = "";
    public string Group { get; set; } = "";
    public string Category { get; set; } = "";
    public string Description { get; set; } = "";
    public string Request { get; set; } = "";
    public string Profile { get; set; } = "";
    public string MemoryProfileGroup { get; set; } = "";
    public bool Passed { get; set; }
    public string? Error { get; set; }
    public double ElapsedSeconds { get; set; }
    public double WallSeconds { get; set; }
    public double ModelLoadSeconds { get; set; }
    public double ComputeSeconds { get; set; }
    public double TextSeconds { get; set; }
    public double ImageEncodeSeconds { get; set; }
    public double DitSeconds { get; set; }
    public double VaeSeconds { get; set; }
    public double EncodeSeconds { get; set; }
    public int ExpectedChannels { get; set; }
    public int PngBytes { get; set; }
    public int Width { get; set; }
    public int Height { get; set; }
    public int Channels { get; set; }
    public int ColourType { get; set; }
    public string? Sha256 { get; set; }
    public string? PngFile { get; set; }
    public bool RealImage { get; set; }
    public string? Determinism { get; set; }
    public PixelComparison? PixelCompare { get; set; }
    public PngAnalysis Quality { get; set; }
    public CaseResources? Resources { get; set; }
    public double CpuPercent { get; set; }
    public double WorkingSetPeakMiB { get; set; }
    public ulong ServedBefore { get; set; }
    public ulong ServedAfter { get; set; }
    public List<PhaseSpan> Phases { get; set; } = new();
    public int? QueueJobs { get; set; }
    public int? QueueSuccessCount { get; set; }
    public int? QueueMaxConcurrent { get; set; }
    public double? QueueSumJobSeconds { get; set; }
}

internal sealed class Cli
{
    public string? CasesPath { get; private set; }
    public string? NativeLibrary { get; private set; }
    public string? ConfigPath { get; private set; }
    public string OutDirectory { get; private set; } =
        Path.Combine("artifacts", "performance-benchmark",
                     DateTime.Now.ToString("yyyyMMdd-HHmmss", CultureInfo.InvariantCulture));
    public List<string> Only { get; } = new();
    public int TimeoutMinutes { get; private set; } = 20;
    public bool List { get; private set; }
    public bool ShowHelp { get; private set; }

    public const string HelpText = """
        QwenZImage.NET Release performance benchmark (real CUDA engine + model weights)

        Usage:
          --native <path>        CUDA QwenZImageNative.dll / .so (sets QZI_NATIVE_LIBRARY)
          --config <path>        QwenZImage.config.json path
          --out <dir>            output directory (PNG + report.md + report.json)
          --only <id>            run one case (repeatable); use --list to see ids
          --timeout-minutes <n>  per-case timeout, default 20
          --list                 list all benchmark cases and exit
          --help                 show this help

        Build and run in Release:
          dotnet run --project tools/PerformanceBenchmark -c Release -- \
              --native artifacts/native/Windows-AMD64-cuda/QwenZImageNative.dll \
              --out artifacts/performance-benchmark/run
        """;

    public static Cli Parse(string[] args)
    {
        Cli cli = new();
        for (int i = 0; i < args.Length; i++)
        {
            string a = args[i];
            string? Value() => i + 1 < args.Length ? args[++i] : null;
            switch (a)
            {
                case "--native": cli.NativeLibrary = Value(); break;
                case "--config": cli.ConfigPath = Value(); break;
                case "--out": cli.OutDirectory = Value() ?? cli.OutDirectory; break;
                case "--only": if (Value() is { } id) cli.Only.Add(id); break;
                case "--timeout-minutes":
                    if (int.TryParse(Value(), out int minutes) && minutes > 0) cli.TimeoutMinutes = minutes;
                    break;
                case "--list": cli.List = true; break;
                case "--help" or "-h": cli.ShowHelp = true; break;
                default:
                    Console.Error.WriteLine($"unknown option: {a}");
                    cli.ShowHelp = true;
                    break;
            }
        }
        return cli;
    }
}
