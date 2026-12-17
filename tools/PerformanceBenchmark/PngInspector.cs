using System.Buffers.Binary;
using System.IO.Compression;
using System.Text;

namespace QwenZImage.PerformanceBenchmark;

internal readonly record struct PngAnalysis(
    bool Valid,
    string? Error,
    int Width,
    int Height,
    int Channels,
    int ColourType,
    double MeanAdjacentDelta,
    double LumaStd,
    double LumaEntropy,
    double Sharpness,
    int AlphaMin,
    int AlphaMax,
    int AlphaDistinct);

/// <summary>Pixel-level comparison of two PNG images with the same geometry.</summary>
internal readonly record struct PixelComparison(
    bool Available,
    string? Error,
    double MeanAbsDiff,
    int MaxAbsDiff,
    double IdenticalFraction,
    double PsnrDb,
    string? BaselineId = null);

/// <summary>
/// Dependency-free 8-bit RGB/RGBA PNG decoder + objective quality metrics.
/// Mean adjacent-pixel delta separates real model output (about 2-4) from the
/// deterministic noise reference backend (about 85); entropy, luma standard
/// deviation and mean gradient describe how rich / sharp the generated image is.
/// </summary>
internal static class PngInspector
{
    private static readonly byte[] Signature = [0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A];

    public static PngAnalysis Invalid(string error) => new(false, error, 0, 0, 0, 0, 999, 0, 0, 0, 0, 0, 0);

    public static PngAnalysis Analyse(ReadOnlySpan<byte> png)
    {
        try
        {
            if (!TryDecode(png, out int width, out int height, out int channels,
                           out int colour, out byte[]? image, out string? error))
                return Invalid(error ?? "decode failed");

            byte[] img = image!;
            int stride = width * channels;

            // Mean absolute difference to the left neighbour on RGB channels.
            long deltaSum = 0, deltaCount = 0;
            for (int y = 0; y < height; y++)
            {
                int row = y * stride;
                for (int x = 1; x < width; x++)
                {
                    int i = row + x * channels;
                    int j = i - channels;
                    for (int ch = 0; ch < 3; ch++)
                    {
                        deltaSum += Math.Abs(img[i + ch] - img[j + ch]);
                        deltaCount++;
                    }
                }
            }

            // Luma histogram, standard deviation, entropy and mean gradient.
            int pixels = checked(width * height);
            int[] hist = new int[256];
            byte[] luma = new byte[pixels];
            long lumaSum = 0, lumaSqSum = 0;
            for (int i = 0; i < pixels; i++)
            {
                int b = i * channels;
                int yv = (77 * img[b] + 150 * img[b + 1] + 29 * img[b + 2]) >> 8;
                luma[i] = (byte)yv;
                hist[yv]++;
                lumaSum += yv;
                lumaSqSum += (long)yv * yv;
            }
            double meanLuma = (double)lumaSum / pixels;
            double variance = Math.Max(0, (double)lumaSqSum / pixels - meanLuma * meanLuma);
            double entropy = 0;
            for (int i = 0; i < 256; i++)
            {
                if (hist[i] == 0) continue;
                double pr = (double)hist[i] / pixels;
                entropy -= pr * Math.Log2(pr);
            }

            double gradSum = 0;
            long gradCount = 0;
            for (int y = 1; y < height; y++)
            {
                int row = y * width;
                for (int x = 1; x < width; x++)
                {
                    int v = luma[row + x];
                    int gx = v - luma[row + x - 1];
                    int gy = v - luma[row - width + x];
                    gradSum += Math.Sqrt(gx * gx + gy * gy);
                    gradCount++;
                }
            }

            int alphaMin = 255, alphaMax = 0, alphaDistinct = 1;
            if (channels == 4)
            {
                bool[] seen = new bool[256];
                alphaDistinct = 0;
                for (int i = 0; i < pixels; i++)
                {
                    int a = img[i * 4 + 3];
                    if (!seen[a]) { seen[a] = true; alphaDistinct++; }
                    if (a < alphaMin) alphaMin = a;
                    if (a > alphaMax) alphaMax = a;
                }
            }

            return new PngAnalysis(
                true, null, width, height, channels, colour,
                deltaCount == 0 ? 999 : (double)deltaSum / deltaCount,
                Math.Sqrt(variance),
                entropy,
                gradCount == 0 ? 0 : gradSum / gradCount,
                alphaMin, alphaMax, alphaDistinct);
        }
        catch (Exception ex)
        {
            return Invalid($"{ex.GetType().Name}: {ex.Message}");
        }
    }

    public static PixelComparison Compare(ReadOnlySpan<byte> a, ReadOnlySpan<byte> b)
    {
        try
        {
            if (!TryDecode(a, out int wa, out int ha, out int ca, out _, out byte[]? ia, out string? ea))
                return new PixelComparison(false, $"image A: {ea}", 0, 0, 0, 0);
            if (!TryDecode(b, out int wb, out int hb, out int cb, out _, out byte[]? ib, out string? eb))
                return new PixelComparison(false, $"image B: {eb}", 0, 0, 0, 0);
            if (wa != wb || ha != hb)
                return new PixelComparison(false, $"size mismatch {wa}x{ha} vs {wb}x{hb}", 0, 0, 0, 0);
            if (ca != cb)
                return new PixelComparison(false, $"channel mismatch {ca} vs {cb}", 0, 0, 0, 0);

            long sum = 0, identical = 0, count = 0;
            int max = 0;
            double sq = 0;
            byte[] aPixels = ia!, bPixels = ib!;
            for (int i = 0; i < aPixels.Length; i++)
            {
                int d = Math.Abs(aPixels[i] - bPixels[i]);
                sum += d;
                sq += (double)d * d;
                if (d > max) max = d;
                if (d == 0) identical++;
                count++;
            }
            double mse = sq / Math.Max(1, count);
            double psnr = mse <= 0 ? 99.0 : 10.0 * Math.Log10(255.0 * 255.0 / mse);
            return new PixelComparison(true, null, (double)sum / Math.Max(1, count), max,
                                       (double)identical / Math.Max(1, count), psnr);
        }
        catch (Exception ex)
        {
            return new PixelComparison(false, $"{ex.GetType().Name}: {ex.Message}", 0, 0, 0, 0);
        }
    }

    private static bool TryDecode(ReadOnlySpan<byte> png, out int width, out int height,
                                  out int channels, out int colour, out byte[]? image,
                                  out string? error)
    {
        width = 0; height = 0; channels = 0; colour = 0; image = null; error = null;
        if (png.Length < 33 || !png[..8].SequenceEqual(Signature))
        {
            error = "missing PNG signature";
            return false;
        }

        int pos = 8, depth = 8, interlace = 0;
        using MemoryStream idat = new();
        while (pos + 8 <= png.Length)
        {
            int length = BinaryPrimitives.ReadInt32BigEndian(png.Slice(pos, 4));
            if (length < 0 || pos + 12 + length > png.Length)
            {
                error = "truncated chunk";
                return false;
            }
            string type = Encoding.ASCII.GetString(png.Slice(pos + 4, 4));
            if (type == "IHDR" && length >= 13)
            {
                width = BinaryPrimitives.ReadInt32BigEndian(png.Slice(pos + 8, 4));
                height = BinaryPrimitives.ReadInt32BigEndian(png.Slice(pos + 12, 4));
                depth = png[pos + 16];
                colour = png[pos + 17];
                interlace = png[pos + 20];
            }
            else if (type == "IDAT")
            {
                idat.Write(png.Slice(pos + 8, length));
            }
            else if (type == "IEND")
            {
                break;
            }
            pos += 12 + length;
        }

        if (width <= 0 || height <= 0 || (colour != 2 && colour != 6) || depth != 8 || interlace != 0)
        {
            error = $"unsupported PNG format (w={width}, h={height}, depth={depth}, colour={colour}, interlace={interlace})";
            return false;
        }

        channels = colour == 6 ? 4 : 3;
        int stride = checked(width * channels);
        byte[] raw;
        using (ZLibStream zlib = new(new MemoryStream(idat.ToArray()), CompressionMode.Decompress))
        using (MemoryStream decoded = new())
        {
            zlib.CopyTo(decoded);
            raw = decoded.ToArray();
        }
        if (raw.Length < height * (stride + 1))
        {
            error = "decompressed image data is too short";
            return false;
        }

        image = new byte[height * stride];
        byte[] prev = new byte[stride];
        byte[] cur = new byte[stride];
        int p = 0;
        for (int y = 0; y < height; y++)
        {
            int filter = raw[p++];
            Buffer.BlockCopy(raw, p, cur, 0, stride);
            p += stride;
            if (filter == 1)
            {
                for (int i = channels; i < stride; i++) cur[i] = (byte)(cur[i] + cur[i - channels]);
            }
            else if (filter == 2)
            {
                for (int i = 0; i < stride; i++) cur[i] = (byte)(cur[i] + prev[i]);
            }
            else if (filter == 3)
            {
                for (int i = 0; i < stride; i++)
                {
                    int a = i >= channels ? cur[i - channels] : 0;
                    cur[i] = (byte)(cur[i] + ((a + prev[i]) >> 1));
                }
            }
            else if (filter == 4)
            {
                for (int i = 0; i < stride; i++)
                {
                    int a = i >= channels ? cur[i - channels] : 0;
                    int b = prev[i];
                    int c = i >= channels ? prev[i - channels] : 0;
                    int pa = Math.Abs(b - c), pb = Math.Abs(a - c), pc = Math.Abs(a + b - 2 * c);
                    int pr = pa <= pb && pa <= pc ? a : (pb <= pc ? b : c);
                    cur[i] = (byte)(cur[i] + pr);
                }
            }
            else if (filter != 0)
            {
                error = $"unsupported PNG row filter {filter}";
                return false;
            }
            Buffer.BlockCopy(cur, 0, image, y * stride, stride);
            (prev, cur) = (cur, prev);
        }
        return true;
    }
}
