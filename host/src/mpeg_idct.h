/*
 * The MPEG IDCT both the IPU (ipu.cpp) and the native video decoder
 * (mpeg_video.cpp) use: one definition, so a movie decoded natively has the
 * very pixels the emulated IPU gave it.
 */
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>

#if defined(__AVX2__)
#include <immintrin.h>
#endif

namespace ps2host::mpeg_dsp {

using s32 = std::int32_t;

// The IDCT, separable, in double precision and rounded once (IEEE 1180's
// reference): out[y][x] = sum C(u) C(v) / 4 F[v][u] cos((2x+1)u pi/16) cos((2y+1)v pi/16).
inline void Idct(const s32 in[64], s32 out[64]) {
    // basis[x][u], and its transpose (column u's eight terms, by x, together).
    struct Basis {
        alignas(32) double c[8][8], t[8][8];
    };
    static const Basis basis = [] {
        Basis b{};
        const double pi = 3.14159265358979323846;
        for (int x = 0; x < 8; ++x)
            for (int u = 0; u < 8; ++u) {
                b.c[x][u] = 0.5 * (u == 0 ? 1.0 / std::sqrt(2.0) : 1.0) * std::cos((2 * x + 1) * u * pi / 16.0);
                b.t[u][x] = b.c[x][u];
            }
        return b;
    }();
    // Most coefficients are zero, and a zero term adds nothing to a sum (a
    // signed zero at most, which no later sum or the rounding sees): only the
    // others are summed, in the same order - the same result, bit for bit.
    alignas(32) double rows[64];
    int terms[8], live[8], live_rows = 0;
#if defined(__AVX2__)
    // Four of a row's outputs at a time: each lane's products and sums are the
    // scalar ones, in the same order (a multiply, then an add - never fused),
    // so the pictures are the same; a movie's macroblocks took 6% of the EE.
    for (int v = 0; v < 8; ++v) {
        int n = 0;
        for (int u = 0; u < 8; ++u)
            if (in[v * 8 + u]) terms[n++] = u;
        if (n) live[live_rows++] = v;
        __m256d low = _mm256_setzero_pd(), high = _mm256_setzero_pd();
        for (int k = 0; k < n; ++k) {
            const __m256d f = _mm256_set1_pd(double(in[v * 8 + terms[k]]));
            low = _mm256_add_pd(low, _mm256_mul_pd(_mm256_load_pd(&basis.t[terms[k]][0]), f));
            high = _mm256_add_pd(high, _mm256_mul_pd(_mm256_load_pd(&basis.t[terms[k]][4]), f));
        }
        _mm256_store_pd(&rows[v * 8], low);
        _mm256_store_pd(&rows[v * 8 + 4], high);
    }
    const __m256d half = _mm256_set1_pd(0.5);
    const __m128i lowest = _mm_set1_epi32(-256), highest = _mm_set1_epi32(255);
    for (int y = 0; y < 8; ++y) {
        __m256d low = _mm256_setzero_pd(), high = _mm256_setzero_pd();
        for (int k = 0; k < live_rows; ++k) {
            const __m256d b = _mm256_set1_pd(basis.c[y][live[k]]);
            low = _mm256_add_pd(low, _mm256_mul_pd(b, _mm256_load_pd(&rows[live[k] * 8])));
            high = _mm256_add_pd(high, _mm256_mul_pd(b, _mm256_load_pd(&rows[live[k] * 8 + 4])));
        }
        // floor(sum + 0.5), then to an integer (exact: it is whole) and clamped.
        const auto round = [&](__m256d sum) {
            const __m128i whole = _mm256_cvttpd_epi32(_mm256_floor_pd(_mm256_add_pd(sum, half)));
            return _mm_min_epi32(_mm_max_epi32(whole, lowest), highest);
        };
        _mm_storeu_si128(reinterpret_cast<__m128i*>(&out[y * 8]), round(low));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(&out[y * 8 + 4]), round(high));
    }
#else
    for (int v = 0; v < 8; ++v) {
        int n = 0;
        for (int u = 0; u < 8; ++u)
            if (in[v * 8 + u]) terms[n++] = u;
        if (n) live[live_rows++] = v;
        for (int x = 0; x < 8; ++x) {
            double sum = 0;
            for (int k = 0; k < n; ++k) sum += basis.c[x][terms[k]] * in[v * 8 + terms[k]];
            rows[v * 8 + x] = sum;
        }
    }
    for (int y = 0; y < 8; ++y)
        for (int x = 0; x < 8; ++x) {
            double sum = 0;
            for (int k = 0; k < live_rows; ++k) sum += basis.c[y][live[k]] * rows[live[k] * 8 + x];
            out[y * 8 + x] = std::clamp(s32(std::floor(sum + 0.5)), -256, 255);
        }
#endif
}

}  // namespace ps2host::mpeg_dsp
