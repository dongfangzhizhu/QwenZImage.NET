using System.Diagnostics;
using System.Globalization;

namespace QwenZImage.PerformanceBenchmark;

internal sealed record CaseResources(
    double GpuMemoryBaselineMiB,
    double GpuMemoryPeakMiB,
    double GpuMemoryPeakDeltaMiB,
    double GpuUtilizationAvgPercent,
    double GpuUtilizationMaxPercent,
    double PowerMaxW,
    double TemperatureMaxC,
    double WorkingSetPeakMiB,
    double PrivateBytesPeakMiB,
    double GpuSamples,
    bool GpuAvailable);

/// <summary>
/// Samples GPU counters (nvidia-smi streaming once every 200 ms) and process
/// memory (working set / private bytes) while a case runs. One persistent
/// nvidia-smi process avoids per-sample process creation noise.
/// </summary>
internal sealed class ResourceSampler : IDisposable
{
    private readonly Process? _smi;
    private readonly Process _self = Process.GetCurrentProcess();
    private readonly Thread _thread;
    private readonly object _gate = new();
    private volatile bool _running = true;

    private bool _hasGpu;
    private double _latestGpuMem = -1, _latestGpuUtil = -1, _latestPower = -1, _latestTemp = -1;

    private bool _active;
    private double _gpuMemStart = -1, _gpuMemPeak = -1, _gpuUtilSum, _gpuUtilMax = -1, _powerMax, _tempMax;
    private int _gpuSamples;
    private double _wsPeak, _privPeak;

    public ResourceSampler()
    {
        // Prime the latest GPU snapshot synchronously so the very first case
        // has a valid VRAM baseline even before the streaming sampler ticks.
        try
        {
            ProcessStartInfo probe = new("nvidia-smi")
            {
                UseShellExecute = false,
                RedirectStandardOutput = true,
                CreateNoWindow = true
            };
            foreach (string a in new[]
                     {
                         "--query-gpu=memory.used,utilization.gpu,power.draw,temperature.gpu",
                         "--format=csv,noheader,nounits"
                     })
                probe.ArgumentList.Add(a);
            using Process? p = Process.Start(probe);
            string? first = p?.StandardOutput.ReadLine();
            if (first is not null) ParseGpu(first);
        }
        catch { }
        try
        {
            ProcessStartInfo psi = new("nvidia-smi")
            {
                UseShellExecute = false,
                RedirectStandardOutput = true,
                RedirectStandardError = true,
                CreateNoWindow = true
            };
            foreach (string a in new[]
                     {
                         "--query-gpu=memory.used,utilization.gpu,power.draw,temperature.gpu",
                         "--format=csv,noheader,nounits", "-lms", "200"
                     })
                psi.ArgumentList.Add(a);
            _smi = Process.Start(psi);
        }
        catch
        {
            _smi = null;
        }
        _thread = new Thread(SampleLoop) { IsBackground = true, Name = "resource-sampler" };
        _thread.Start();
        // Wait for the first GPU sample so the first case has a valid baseline.
        for (int i = 0; i < 30 && _smi is not null; i++)
        {
            lock (_gate) { if (_hasGpu) break; }
            Thread.Sleep(100);
        }
    }

    private void SampleLoop()
    {
        while (_running)
        {
            bool gotGpuSample = false;
            if (_smi is not null)
            {
                try
                {
                    string? line = _smi.StandardOutput.ReadLine();
                    if (line is not null && ParseGpu(line)) gotGpuSample = true;
                    if (_smi.HasExited && line is null)
                    {
                        Thread.Sleep(250);
                    }
                }
                catch
                {
                    Thread.Sleep(250);
                }
            }
            else
            {
                Thread.Sleep(250);
            }

            SampleProcess();
            if (!gotGpuSample && _smi is null) Thread.Sleep(200);
        }
    }

    private bool ParseGpu(string line)
    {
        string[] parts = line.Split(',');
        if (parts.Length < 4) return false;
        if (!TryNumber(parts[0], out double mem) || !TryNumber(parts[1], out double util) ||
            !TryNumber(parts[2], out double power) || !TryNumber(parts[3], out double temp))
            return false;

        lock (_gate)
        {
            _hasGpu = true;
            _latestGpuMem = mem;
            _latestGpuUtil = util;
            _latestPower = power;
            _latestTemp = temp;
            if (_active)
            {
                if (_gpuMemStart < 0)
                {
                    _gpuMemStart = mem;
                    _gpuMemPeak = mem;
                }
                if (mem > _gpuMemPeak) _gpuMemPeak = mem;
                _gpuUtilSum += util;
                if (util > _gpuUtilMax) _gpuUtilMax = util;
                if (power > _powerMax) _powerMax = power;
                if (temp > _tempMax) _tempMax = temp;
                _gpuSamples++;
            }
        }
        return true;
    }

    private static bool TryNumber(string s, out double value)
        => double.TryParse(s.Trim(), NumberStyles.Float, CultureInfo.InvariantCulture, out value);

    private void SampleProcess()
    {
        double ws, priv;
        try
        {
            _self.Refresh();
            ws = _self.WorkingSet64 / 1048576.0;
            priv = _self.PrivateMemorySize64 / 1048576.0;
        }
        catch
        {
            return;
        }
        lock (_gate)
        {
            if (!_active) return;
            if (ws > _wsPeak) _wsPeak = ws;
            if (priv > _privPeak) _privPeak = priv;
        }
    }

    public void BeginCase()
    {
        double ws = 0, priv = 0;
        try
        {
            _self.Refresh();
            ws = _self.WorkingSet64 / 1048576.0;
            priv = _self.PrivateMemorySize64 / 1048576.0;
        }
        catch { }
        lock (_gate)
        {
            _active = true;
            _gpuMemStart = _latestGpuMem;
            _gpuMemPeak = _latestGpuMem;
            _gpuUtilSum = 0;
            _gpuUtilMax = -1;
            _powerMax = 0;
            _tempMax = 0;
            _gpuSamples = 0;
            _wsPeak = ws;
            _privPeak = priv;
        }
    }

    public CaseResources EndCase()
    {
        double ws = 0, priv = 0;
        try
        {
            _self.Refresh();
            ws = _self.WorkingSet64 / 1048576.0;
            priv = _self.PrivateMemorySize64 / 1048576.0;
        }
        catch { }
        lock (_gate)
        {
            _active = false;
            if (ws > _wsPeak) _wsPeak = ws;
            if (priv > _privPeak) _privPeak = priv;
            bool gpu = _hasGpu && _gpuSamples > 0 && _gpuMemPeak > 0;
            return new CaseResources(
                Math.Round(_gpuMemStart, 1),
                gpu ? Math.Round(_gpuMemPeak, 1) : -1,
                gpu && _gpuMemStart >= 0 ? Math.Round(_gpuMemPeak - _gpuMemStart, 1) : -1,
                gpu ? Math.Round(_gpuUtilSum / _gpuSamples, 1) : -1,
                gpu ? Math.Round(_gpuUtilMax, 1) : -1,
                gpu ? Math.Round(_powerMax, 1) : -1,
                gpu ? Math.Round(_tempMax, 1) : -1,
                Math.Round(_wsPeak, 1),
                Math.Round(_privPeak, 1),
                _gpuSamples,
                gpu);
        }
    }

    public void Dispose()
    {
        _running = false;
        try
        {
            if (_smi is { HasExited: false }) _smi.Kill(entireProcessTree: true);
            _smi?.Dispose();
        }
        catch { }
        try { _thread.Join(600); } catch { }
    }
}
