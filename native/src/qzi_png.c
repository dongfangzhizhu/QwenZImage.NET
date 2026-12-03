/* Minimal PNG encoder for the deterministic reference backend.
 *
 * A PNG is: signature, IHDR, IDAT(zlib: stored deflate blocks of filtered
 * scanlines), IEND. Stored blocks are ~5 bytes larger per 64 KiB than a real
 * compressor and the file is roughly width*height*3 bytes, but the point of
 * this backend is deterministic, dependency-free interop testing -- not
 * compression. No zlib, no stdio, no platform APIs.
 */

#include "qzi_png.h"

#include <stdlib.h>
#include <string.h>

/* Precomputed IEEE CRC-32 table (no lazy init race across threads). */
static const uint32_t crc_table[256] = {
    0x00000000u, 0x77073096u, 0xEE0E612Cu, 0x990951BAu, 0x076DC419u, 0x706AF48Fu, 0xE963A535u, 0x9E6495A3u,
    0x0EDB8832u, 0x79DCB8A4u, 0xE0D5E91Eu, 0x97D2D988u, 0x09B64C2Bu, 0x7EB17CBDu, 0xE7B82D07u, 0x90BF1D91u,
    0x1DB71064u, 0x6AB020F2u, 0xF3B97148u, 0x84BE41DEu, 0x1ADAD47Du, 0x6DDDE4EBu, 0xF4D4B551u, 0x83D385C7u,
    0x136C9856u, 0x646BA8C0u, 0xFD62F97Au, 0x8A65C9ECu, 0x14015C4Fu, 0x63066CD9u, 0xFA0F3D63u, 0x8D080DF5u,
    0x3B6E20C8u, 0x4C69105Eu, 0xD56041E4u, 0xA2677172u, 0x3C03E4D1u, 0x4B04D447u, 0xD20D85FDu, 0xA50AB56Bu,
    0x35B5A8FAu, 0x42B2986Cu, 0xDBBBC9D6u, 0xACBCF940u, 0x32D86CE3u, 0x45DF5C75u, 0xDCD60DCFu, 0xABD13D59u,
    0x26D930ACu, 0x51DE003Au, 0xC8D75180u, 0xBFD06116u, 0x21B4F4B5u, 0x56B3C423u, 0xCFBA9599u, 0xB8BDA50Fu,
    0x2802B89Eu, 0x5F058808u, 0xC60CD9B2u, 0xB10BE924u, 0x2F6F7C87u, 0x58684C11u, 0xC1611DABu, 0xB6662D3Du,
    0x76DC4190u, 0x01DB7106u, 0x98D220BCu, 0xEFD5102Au, 0x71B18589u, 0x06B6B51Fu, 0x9FBFE4A5u, 0xE8B8D433u,
    0x7807C9A2u, 0x0F00F934u, 0x9609A88Eu, 0xE10E9818u, 0x7F6A0DBBu, 0x086D3D2Du, 0x91646C97u, 0xE6635C01u,
    0x6B6B51F4u, 0x1C6C6162u, 0x856530D8u, 0xF262004Eu, 0x6C0695EDu, 0x1B01A57Bu, 0x8208F4C1u, 0xF50FC457u,
    0x65B0D9C6u, 0x12B7E950u, 0x8BBEB8EAu, 0xFCB9887Cu, 0x62DD1DDFu, 0x15DA2D49u, 0x8CD37CF3u, 0xFBD44C65u,
    0x4DB26158u, 0x3AB551CEu, 0xA3BC0074u, 0xD4BB30E2u, 0x4ADFA541u, 0x3DD895D7u, 0xA4D1C46Du, 0xD3D6F4FBu,
    0x4369E96Au, 0x346ED9FCu, 0xAD678846u, 0xDA60B8D0u, 0x44042D73u, 0x33031DE5u, 0xAA0A4C5Fu, 0xDD0D7CC9u,
    0x5005713Cu, 0x270241AAu, 0xBE0B1010u, 0xC90C2086u, 0x5768B525u, 0x206F85B3u, 0xB966D409u, 0xCE61E49Fu,
    0x5EDEF90Eu, 0x29D9C998u, 0xB0D09822u, 0xC7D7A8B4u, 0x59B33D17u, 0x2EB40D81u, 0xB7BD5C3Bu, 0xC0BA6CADu,
    0xEDB88320u, 0x9ABFB3B6u, 0x03B6E20Cu, 0x74B1D29Au, 0xEAD54739u, 0x9DD277AFu, 0x04DB2615u, 0x73DC1683u,
    0xE3630B12u, 0x94643B84u, 0x0D6D6A3Eu, 0x7A6A5AA8u, 0xE40ECF0Bu, 0x9309FF9Du, 0x0A00AE27u, 0x7D079EB1u,
    0xF00F9344u, 0x8708A3D2u, 0x1E01F268u, 0x6906C2FEu, 0xF762575Du, 0x806567CBu, 0x196C3671u, 0x6E6B06E7u,
    0xFED41B76u, 0x89D32BE0u, 0x10DA7A5Au, 0x67DD4ACCu, 0xF9B9DF6Fu, 0x8EBEEFF9u, 0x17B7BE43u, 0x60B08ED5u,
    0xD6D6A3E8u, 0xA1D1937Eu, 0x38D8C2C4u, 0x4FDFF252u, 0xD1BB67F1u, 0xA6BC5767u, 0x3FB506DDu, 0x48B2364Bu,
    0xD80D2BDAu, 0xAF0A1B4Cu, 0x36034AF6u, 0x41047A60u, 0xDF60EFC3u, 0xA867DF55u, 0x316E8EEFu, 0x4669BE79u,
    0xCB61B38Cu, 0xBC66831Au, 0x256FD2A0u, 0x5268E236u, 0xCC0C7795u, 0xBB0B4703u, 0x220216B9u, 0x5505262Fu,
    0xC5BA3BBEu, 0xB2BD0B28u, 0x2BB45A92u, 0x5CB36A04u, 0xC2D7FFA7u, 0xB5D0CF31u, 0x2CD99E8Bu, 0x5BDEAE1Du,
    0x9B64C2B0u, 0xEC63F226u, 0x756AA39Cu, 0x026D930Au, 0x9C0906A9u, 0xEB0E363Fu, 0x72076785u, 0x05005713u,
    0x95BF4A82u, 0xE2B87A14u, 0x7BB12BAEu, 0x0CB61B38u, 0x92D28E9Bu, 0xE5D5BE0Du, 0x7CDCEFB7u, 0x0BDBDF21u,
    0x86D3D2D4u, 0xF1D4E242u, 0x68DDB3F8u, 0x1FDA836Eu, 0x81BE16CDu, 0xF6B9265Bu, 0x6FB077E1u, 0x18B74777u,
    0x88085AE6u, 0xFF0F6A70u, 0x66063BCAu, 0x11010B5Cu, 0x8F659EFFu, 0xF862AE69u, 0x616BFFD3u, 0x166CCF45u,
    0xA00AE278u, 0xD70DD2EEu, 0x4E048354u, 0x3903B3C2u, 0xA7672661u, 0xD06016F7u, 0x4969474Du, 0x3E6E77DBu,
    0xAED16A4Au, 0xD9D65ADCu, 0x40DF0B66u, 0x37D83BF0u, 0xA9BCAE53u, 0xDEBB9EC5u, 0x47B2CF7Fu, 0x30B5FFE9u,
    0xBDBDF21Cu, 0xCABAC28Au, 0x53B39330u, 0x24B4A3A6u, 0xBAD03605u, 0xCDD70693u, 0x54DE5729u, 0x23D967BFu,
    0xB3667A2Eu, 0xC4614AB8u, 0x5D681B02u, 0x2A6F2B94u, 0xB40BBE37u, 0xC30C8EA1u, 0x5A05DF1Bu, 0x2D02EF8Du
};

static uint32_t crc32_update(uint32_t crc, const uint8_t *data, size_t len)
{
    size_t i;
    for (i = 0; i < len; i++)
        crc = crc_table[(crc ^ data[i]) & 0xFFu] ^ (crc >> 8);
    return crc;
}

/* Fast Adler-32: defers modulo reduction every 5552 bytes (largest count before
 * uint32_t overflow), eliminating 2 integer divisions per byte. */
static uint32_t adler32_calc(const uint8_t *data, size_t len)
{
    uint32_t a = 1, b = 0;
    while (len > 0) {
        size_t chunk = len > 5552u ? 5552u : len;
        size_t i;
        for (i = 0; i < chunk; i++) {
            a += data[i];
            b += a;
        }
        a %= 65521u;
        b %= 65521u;
        data += chunk;
        len -= chunk;
    }
    return (b << 16) | a;
}

static void put_be32(uint8_t *p, uint32_t v)
{
    p[0] = (uint8_t)(v >> 24);
    p[1] = (uint8_t)(v >> 16);
    p[2] = (uint8_t)(v >> 8);
    p[3] = (uint8_t)v;
}

/* Writes one PNG chunk at p with zero extra allocation (streaming CRC-32 over
 * type + data directly). */
static uint8_t *emit_chunk(uint8_t *p, const char type[4],
                           const uint8_t *data, uint32_t len)
{
    uint32_t crc = crc32_update(0xFFFFFFFFu, (const uint8_t *)type, 4u);
    if (len) crc = crc32_update(crc, data, (size_t)len);
    crc ^= 0xFFFFFFFFu;

    put_be32(p, len); p += 4;
    memcpy(p, type, 4); p += 4;
    if (len) { memcpy(p, data, len); p += len; }
    put_be32(p, crc); p += 4;
    return p;
}

static void set_error(char *error, size_t error_cap, const char *message)
{
    size_t n;
    if (!error || error_cap == 0) return;
    n = strlen(message);
    if (n >= error_cap) n = error_cap - 1;
    memcpy(error, message, n);
    error[n] = '\0';
}

static uint8_t *png_encode(const uint8_t *rgb, uint32_t width, uint32_t height,
                           uint32_t channels, size_t *out_size,
                           char *error, size_t error_cap)
{
    static const uint8_t signature[8] = {137, 80, 78, 71, 13, 10, 26, 10};
    size_t row_bytes, raw_size, blocks, idat_size, total, off, remaining;
    uint8_t *out = NULL, *raw = NULL, *idat = NULL, *p, *q;
    uint8_t ihdr[13];
    uint32_t y;

    if (out_size) *out_size = 0;
    if (!rgb || width == 0 || height == 0 || !out_size ||
        (channels != 3u && channels != 4u)) {
        set_error(error, error_cap, "png: invalid input");
        return NULL;
    }
    if ((size_t)width > SIZE_MAX / channels / (size_t)height ||
        (size_t)height > SIZE_MAX / ((size_t)width * channels + 1u)) {
        set_error(error, error_cap, "png: dimensions overflow");
        return NULL;
    }
    row_bytes = (size_t)width * channels;
    raw_size = (row_bytes + 1u) * (size_t)height;
    blocks = (raw_size + 65534u) / 65535u;
    if (blocks == 0) blocks = 1;
    if (raw_size > SIZE_MAX - (2u + 5u * blocks + 4u) - 4096u) {
        set_error(error, error_cap, "png: raw buffer overflow");
        return NULL;
    }
    idat_size = 2u + 5u * blocks + raw_size + 4u;
    total = 8u + 25u + (12u + idat_size) + 12u;
    if (idat_size > 0xFFFFFFFFu) {
        set_error(error, error_cap, "png: IDAT too large");
        return NULL;
    }

    raw = (uint8_t *)malloc(raw_size);
    out = (uint8_t *)malloc(total);
    idat = (uint8_t *)malloc(idat_size);
    if (!raw || !out || !idat) {
        free(raw); free(out); free(idat);
        set_error(error, error_cap, "png: allocation failed");
        return NULL;
    }

    for (y = 0; y < height; y++) {
        uint8_t *dst = raw + (size_t)y * (row_bytes + 1u);
        dst[0] = 0; /* filter: none */
        memcpy(dst + 1, rgb + (size_t)y * row_bytes, row_bytes);
    }

    q = idat;
    q[0] = 0x78; q[1] = 0x01; /* zlib: deflate, 32 KiB window, no preset dict */
    q += 2;
    off = 0;
    remaining = raw_size;
    while (remaining > 0) {
        size_t chunk = remaining < 65535u ? remaining : 65535u;
        size_t complement = ~chunk;
        int final = (chunk == remaining);
        *q++ = (uint8_t)(final ? 0x01 : 0x00); /* BFINAL + BTYPE=00 (stored) */
        *q++ = (uint8_t)(chunk & 0xFFu);
        *q++ = (uint8_t)((chunk >> 8) & 0xFFu);
        *q++ = (uint8_t)(complement & 0xFFu);
        *q++ = (uint8_t)((complement >> 8) & 0xFFu);
        memcpy(q, raw + off, chunk);
        q += chunk;
        off += chunk;
        remaining -= chunk;
    }
    put_be32(q, adler32_calc(raw, raw_size));

    p = out;
    memcpy(p, signature, 8); p += 8;
    memset(ihdr, 0, sizeof(ihdr));
    put_be32(ihdr, width);
    put_be32(ihdr + 4, height);
    ihdr[8] = 8; /* 8-bit */
    ihdr[9] = channels == 4u ? 6 : 2; /* 6 = truecolor+alpha, 2 = truecolor */
    p = emit_chunk(p, "IHDR", ihdr, 13);
    if (p) p = emit_chunk(p, "IDAT", idat, (uint32_t)idat_size);
    if (p) p = emit_chunk(p, "IEND", NULL, 0);

    free(idat);
    free(raw);
    if (!p) {
        free(out);
        set_error(error, error_cap, "png: chunk allocation failed");
        return NULL;
    }
    *out_size = (size_t)(p - out);
    return out;
}

uint8_t *qzi_png_encode_rgb8(const uint8_t *rgb, uint32_t width, uint32_t height,
                             size_t *out_size, char *error, size_t error_cap)
{
    return png_encode(rgb, width, height, 3u, out_size, error, error_cap);
}

uint8_t *qzi_png_encode_rgba8(const uint8_t *rgba, uint32_t width, uint32_t height,
                              size_t *out_size, char *error, size_t error_cap)
{
    return png_encode(rgba, width, height, 4u, out_size, error, error_cap);
}
