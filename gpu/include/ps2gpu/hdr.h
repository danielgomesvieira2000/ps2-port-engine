/*
 * HDR color science and pixel packing helpers shared by the display backends
 * (VulkanDisplay, D3D11Display) and unit tests.
 *
 * Matches shaders/hdr.comp and D3D11's HDR blit shader:
 *   - Exact sRGB EOTF (Rec.709 / sRGB -> linear Rec.709)
 *   - Smooth, monotonic, hue-preserving inverse tone mapping from SDR [0, 1]
 *     to [0, peak_nits] around a configurable paper_white reference
 *   - ITU-R BT.2087 linear Rec.709 -> Rec.2020 color gamut matrix
 *   - SMPTE ST.2084 (PQ) OETF for HDR10, and scRGB linear (1.0 = 80 nits)
 *   - Overlay/reticle BGRA8 -> A2B10G10R10 (PQ) and RGBA16F (PQ / scRGB) packing
 */

#ifndef PS2GPU_HDR_H
#define PS2GPU_HDR_H

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>

namespace ps2gpu {
namespace hdr {

inline float ClampPeakNits(float nits) {
    if (!std::isfinite(nits)) return 1000.0f;
    return std::clamp(nits, 200.0f, 10000.0f);
}

inline float ClampPaperWhite(float nits) {
    if (!std::isfinite(nits)) return 200.0f;
    return std::clamp(nits, 80.0f, 1000.0f);
}

inline float SrgbToLinear(float c) {
    c = std::clamp(c, 0.0f, 1.0f);
    if (c <= 0.04045f) return c / 12.92f;
    return std::pow((c + 0.055f) / 1.055f, 2.4f);
}

/* SMPTE ST.2084 (PQ) OETF: linear luminance in [0, 1] (where 1.0 = 10,000 nits) -> PQ [0, 1]. */
inline float LinearToPq(float l) {
    l = std::clamp(l, 0.0f, 1.0f);
    if (l <= 0.0f) return 0.0f;
    constexpr float kM1 = 0.1593017578125f;      // 2610 / 16384
    constexpr float kM2 = 78.84375f;             // 2523 / 32 * 128
    constexpr float kC1 = 0.8359375f;            // 3424 / 4096
    constexpr float kC2 = 18.8515625f;           // 2413 / 128
    constexpr float kC3 = 18.6875f;              // 2392 / 128
    const float ym1 = std::pow(l, kM1);
    return std::clamp(std::pow((kC1 + kC2 * ym1) / (1.0f + kC3 * ym1), kM2), 0.0f, 1.0f);
}

/* ITU-R BT.2087 linear Rec.709 -> linear Rec.2020. */
inline void Rec709ToRec2020(float r, float g, float b, float* out_r, float* out_g, float* out_b) {
    *out_r = std::max(0.0f, 0.6274040f * r + 0.3292820f * g + 0.0433136f * b);
    *out_g = std::max(0.0f, 0.0690970f * r + 0.9195400f * g + 0.0113612f * b);
    *out_b = std::max(0.0f, 0.0163916f * r + 0.0880132f * g + 0.8955950f * b);
}

/* Smooth inverse tone mapping from linear Rec.709 [0, 1] to linear Rec.709 nits [0, peak_nits]. */
inline void InverseToneMap(float r, float g, float b, float peak_nits, float paper_white,
                           float* out_r, float* out_g, float* out_b) {
    r = std::clamp(r, 0.0f, 1.0f);
    g = std::clamp(g, 0.0f, 1.0f);
    b = std::clamp(b, 0.0f, 1.0f);
    const float peak = ClampPeakNits(peak_nits);
    const float white = std::min(ClampPaperWhite(paper_white), peak);
    const float headroom = std::max(peak / std::max(white, 1.0f), 1.0f);

    const float y = 0.2126f * r + 0.7152f * g + 0.0722f * b;
    const float m = std::max(r, std::max(g, b));
    const float energy = std::clamp(0.45f * y + 0.55f * m, 0.0f, 1.0f);
    const float t = energy > 0.0f ? std::pow(energy, 2.6f) : 0.0f;
    const float gain = 1.0f + (headroom - 1.0f) * t;

    // Gentle highlight-only chroma preservation (Hunt effect compensation); neutrals unchanged.
    const float sat = 1.0f + (headroom > 1.0f ? 0.08f * t : 0.0f);
    const float cr = std::max(y + (r - y) * sat, 0.0f);
    const float cg = std::max(y + (g - y) * sat, 0.0f);
    const float cb = std::max(y + (b - y) * sat, 0.0f);

    const float scale = gain * white;
    *out_r = std::clamp(cr * scale, 0.0f, peak);
    *out_g = std::clamp(cg * scale, 0.0f, peak);
    *out_b = std::clamp(cb * scale, 0.0f, peak);
}

/* IEEE 754 binary32 -> binary16 (round-to-nearest-even). */
inline std::uint16_t FloatToHalf(float value) {
    std::uint32_t bits = 0;
    std::memcpy(&bits, &value, sizeof bits);
    const std::uint32_t sign = (bits >> 16) & 0x8000u;
    const std::uint32_t exp = (bits >> 23) & 0xFFu;
    const std::uint32_t mant = bits & 0x7FFFFFu;

    if (exp == 0xFFu) {
        if (mant == 0) return std::uint16_t(sign | 0x7C00u);  // Inf
        return std::uint16_t(sign | 0x7E00u | (mant >> 13));  // NaN
    }
    const int unbiased = int(exp) - 127;
    if (unbiased > 15) return std::uint16_t(sign | 0x7BFFu);  // clamp finite overflow to max half (65504)
    if (unbiased >= -14) {
        const std::uint32_t h_exp = std::uint32_t(unbiased + 15) << 10;
        const std::uint32_t h_mant = mant >> 13;
        const std::uint32_t rem = mant & 0x1FFFu;
        std::uint32_t out = sign | h_exp | h_mant;
        if (rem > 0x1000u || (rem == 0x1000u && (out & 1u))) ++out;
        return std::uint16_t(out);
    }
    if (unbiased >= -24) {
        const std::uint32_t full = 0x800000u | mant;
        const std::uint32_t shift = std::uint32_t(-14 - unbiased + 13);
        const std::uint32_t h_mant = full >> shift;
        const std::uint32_t half_bit = 1u << (shift - 1);
        const std::uint32_t rem = full & ((1u << shift) - 1u);
        std::uint32_t out = sign | h_mant;
        if (rem > half_bit || (rem == half_bit && (out & 1u))) ++out;
        return std::uint16_t(out);
    }
    return std::uint16_t(sign);
}

/* Pack [0, 1] floats into VK_FORMAT_A2B10G10R10_UNORM_PACK32 (R bits 0..9, G 10..19, B 20..29, A 30..31). */
inline std::uint32_t PackA2B10G10R10(float r, float g, float b, float a) {
    const auto q10 = [](float v) -> std::uint32_t {
        return std::uint32_t(std::lround(std::clamp(v, 0.0f, 1.0f) * 1023.0f));
    };
    const std::uint32_t q2 = std::uint32_t(std::lround(std::clamp(a, 0.0f, 1.0f) * 3.0f));
    return q10(r) | (q10(g) << 10) | (q10(b) << 20) | (q2 << 30);
}

/* Convert an SDR BGRA8 UI pixel (0xAARRGGBB) to HDR10 PQ Rec.2020 (A2B10G10R10) at paper_white nits. */
inline std::uint32_t Bgra8ToHdrPq10(std::uint32_t bgra, float paper_white) {
    const float b = SrgbToLinear(float(bgra & 0xFFu) / 255.0f);
    const float g = SrgbToLinear(float((bgra >> 8) & 0xFFu) / 255.0f);
    const float r = SrgbToLinear(float((bgra >> 16) & 0xFFu) / 255.0f);
    const float a = float((bgra >> 24) & 0xFFu) / 255.0f;
    const float white = ClampPaperWhite(paper_white);
    float r2020 = 0.0f, g2020 = 0.0f, b2020 = 0.0f;
    Rec709ToRec2020(r * white, g * white, b * white, &r2020, &g2020, &b2020);
    return PackA2B10G10R10(LinearToPq(r2020 / 10000.0f), LinearToPq(g2020 / 10000.0f),
                           LinearToPq(b2020 / 10000.0f), a);
}

/* Convert an SDR BGRA8 UI pixel (0xAARRGGBB) to RGBA16F (scRGB linear or PQ Rec.2020) at paper_white nits. */
inline void Bgra8ToHdr16f(std::uint32_t bgra, float paper_white, bool scrgb, std::uint16_t out[4]) {
    const float b = SrgbToLinear(float(bgra & 0xFFu) / 255.0f);
    const float g = SrgbToLinear(float((bgra >> 8) & 0xFFu) / 255.0f);
    const float r = SrgbToLinear(float((bgra >> 16) & 0xFFu) / 255.0f);
    const float a = float((bgra >> 24) & 0xFFu) / 255.0f;
    const float white = ClampPaperWhite(paper_white);
    if (scrgb) {
        const float scale = white / 80.0f;
        out[0] = FloatToHalf(r * scale);
        out[1] = FloatToHalf(g * scale);
        out[2] = FloatToHalf(b * scale);
        out[3] = FloatToHalf(a);
    } else {
        float r2020 = 0.0f, g2020 = 0.0f, b2020 = 0.0f;
        Rec709ToRec2020(r * white, g * white, b * white, &r2020, &g2020, &b2020);
        out[0] = FloatToHalf(LinearToPq(r2020 / 10000.0f));
        out[1] = FloatToHalf(LinearToPq(g2020 / 10000.0f));
        out[2] = FloatToHalf(LinearToPq(b2020 / 10000.0f));
        out[3] = FloatToHalf(a);
    }
}

}  // namespace hdr
}  // namespace ps2gpu

#endif  /* PS2GPU_HDR_H */
