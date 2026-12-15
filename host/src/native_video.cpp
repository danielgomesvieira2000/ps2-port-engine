/*
 * Native MPEG-2 video presenter, YCbCr 4:2:0 color conversion, Core 0 audio
 * sync, and A/B toggle (ps2host/native_video.h).
 */

#include "ps2host/native_video.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <mutex>

#if defined(__AVX2__)
#include <immintrin.h>
#endif

#include "ps2host/settings.h"

#ifdef PS2HOST_VULKAN
#include "ps2gpu/display.h"
#endif

namespace ps2host {

namespace {

// Exact PS2 IPU studio-swing ITU-R BT.601 luma table (ipu.cpp:812-816).
const std::array<int, 256>& LumaTable() {
    static const std::array<int, 256> t = [] {
        std::array<int, 256> a{};
        for (int y = 0; y < 256; ++y) a[y] = (0x95 * std::max(0, y - 16)) >> 6;
        return a;
    }();
    return t;
}

inline u32 PackPixel(int r, int g, int b, bool bgra, u8 alpha) {
    const u32 ur = u32(std::clamp(r, 0, 255));
    const u32 ug = u32(std::clamp(g, 0, 255));
    const u32 ub = u32(std::clamp(b, 0, 255));
    if (bgra) return ub | (ug << 8) | (ur << 16) | (u32(alpha) << 24);
    return ur | (ug << 8) | (ub << 16) | (u32(alpha) << 24);
}

void ConvertYuv420(const Yuv420Frame& frame, std::vector<u32>* out, bool bgra, u8 alpha, bool nearest_chroma) {
    if (!out) return;
    const u32 w = frame.width;
    const u32 h = frame.height;
    if (w == 0 || h == 0 || frame.y.empty() || frame.cb.empty() || frame.cr.empty()) {
        out->clear();
        return;
    }
    const u32 cw = (w + 1u) / 2u;
    const u32 ch = (h + 1u) / 2u;
    out->resize(std::size_t(w) * h);
    const auto& luma_lut = LumaTable();

    if (nearest_chroma) {
#if defined(__AVX2__)
        // AVX2 fast path for nearest chroma (8 pixels per iteration), exact PS2 IPU arithmetic.
        const __m256i zero = _mm256_setzero_si256(), top = _mm256_set1_epi32(255);
        const __m256i sixteen = _mm256_set1_epi32(16), c128 = _mm256_set1_epi32(128);
        const __m256i k95 = _mm256_set1_epi32(0x95), kcc = _mm256_set1_epi32(0xCC);
        const __m256i k68 = _mm256_set1_epi32(-0x68), k32 = _mm256_set1_epi32(-0x32);
        const __m256i k102 = _mm256_set1_epi32(0x102), one = _mm256_set1_epi32(1);
        const __m256i a_shifted = _mm256_set1_epi32(int(u32(alpha) << 24));
        const __m256i dup = _mm256_setr_epi32(0, 0, 1, 1, 2, 2, 3, 3);
        for (u32 y = 0; y < h; ++y) {
            const u8* yrow = frame.y.data() + std::size_t(y) * frame.y_stride;
            const u8* cbrow = frame.cb.data() + std::size_t(y >> 1) * frame.c_stride;
            const u8* crrow = frame.cr.data() + std::size_t(y >> 1) * frame.c_stride;
            u32* dst = out->data() + std::size_t(y) * w;
            u32 x = 0;
            for (; x + 8 <= w; x += 8) {
                const __m256i yv = _mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(yrow + x)));
                const __m256i luma = _mm256_srai_epi32(
                    _mm256_mullo_epi32(_mm256_max_epi32(_mm256_sub_epi32(yv, sixteen), zero), k95), 6);
                u32 cb4 = 0, cr4 = 0;
                std::memcpy(&cb4, cbrow + (x >> 1), 4);
                std::memcpy(&cr4, crrow + (x >> 1), 4);
                const __m256i cb = _mm256_sub_epi32(
                    _mm256_permutevar8x32_epi32(_mm256_castsi128_si256(_mm_cvtepu8_epi32(_mm_cvtsi32_si128(int(cb4)))), dup),
                    c128);
                const __m256i cr = _mm256_sub_epi32(
                    _mm256_permutevar8x32_epi32(_mm256_castsi128_si256(_mm_cvtepu8_epi32(_mm_cvtsi32_si128(int(cr4)))), dup),
                    c128);
                const __m256i r_off = _mm256_add_epi32(_mm256_srai_epi32(_mm256_mullo_epi32(cr, kcc), 6), one);
                const __m256i g_off = _mm256_add_epi32(
                    _mm256_add_epi32(_mm256_srai_epi32(_mm256_mullo_epi32(cr, k68), 6),
                                     _mm256_srai_epi32(_mm256_mullo_epi32(cb, k32), 6)),
                    one);
                const __m256i b_off = _mm256_add_epi32(_mm256_srai_epi32(_mm256_mullo_epi32(cb, k102), 6), one);
                const __m256i r = _mm256_min_epi32(_mm256_max_epi32(_mm256_srai_epi32(_mm256_add_epi32(luma, r_off), 1), zero), top);
                const __m256i g = _mm256_min_epi32(_mm256_max_epi32(_mm256_srai_epi32(_mm256_add_epi32(luma, g_off), 1), zero), top);
                const __m256i b = _mm256_min_epi32(_mm256_max_epi32(_mm256_srai_epi32(_mm256_add_epi32(luma, b_off), 1), zero), top);
                const __m256i px = bgra
                    ? _mm256_or_si256(_mm256_or_si256(b, _mm256_slli_epi32(g, 8)),
                                      _mm256_or_si256(_mm256_slli_epi32(r, 16), a_shifted))
                    : _mm256_or_si256(_mm256_or_si256(r, _mm256_slli_epi32(g, 8)),
                                      _mm256_or_si256(_mm256_slli_epi32(b, 16), a_shifted));
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + x), px);
            }
            for (; x < w; ++x) {
                const int luma = luma_lut[yrow[x]];
                const int cb = int(cbrow[x >> 1]) - 128;
                const int cr = int(crrow[x >> 1]) - 128;
                const int r = (luma + ((0xCC * cr) >> 6) + 1) >> 1;
                const int g = (luma + ((-0x68 * cr) >> 6) + ((-0x32 * cb) >> 6) + 1) >> 1;
                const int b = (luma + ((0x102 * cb) >> 6) + 1) >> 1;
                dst[x] = PackPixel(r, g, b, bgra, alpha);
            }
        }
        return;
#endif
        for (u32 y = 0; y < h; ++y) {
            const u8* yrow = frame.y.data() + std::size_t(y) * frame.y_stride;
            const u8* cbrow = frame.cb.data() + std::size_t(y >> 1) * frame.c_stride;
            const u8* crrow = frame.cr.data() + std::size_t(y >> 1) * frame.c_stride;
            u32* dst = out->data() + std::size_t(y) * w;
            for (u32 x = 0; x < w; ++x) {
                const int luma = luma_lut[yrow[x]];
                const int cb = int(cbrow[x >> 1]) - 128;
                const int cr = int(crrow[x >> 1]) - 128;
                const int r = (luma + ((0xCC * cr) >> 6) + 1) >> 1;
                const int g = (luma + ((-0x68 * cr) >> 6) + ((-0x32 * cb) >> 6) + 1) >> 1;
                const int b = (luma + ((0x102 * cb) >> 6) + 1) >> 1;
                dst[x] = PackPixel(r, g, b, bgra, alpha);
            }
        }
        return;
    }

    // Smooth bilinear chroma upsampling (matches video_yuv.comp's linear sampler).
    for (u32 y = 0; y < h; ++y) {
        const u8* yrow = frame.y.data() + std::size_t(y) * frame.y_stride;
        // Chroma sample centers sit at (2*cx + 1, 2*cy + 1) in 2x coordinates -> weights 3/4 & 1/4.
        const int cy0 = std::max(0, int((int(y) - 1) >> 1));
        const int cy1 = std::min(int(ch) - 1, cy0 + 1);
        const int wy = (y == 0 || y == h - 1) ? 0 : ((y & 1) ? 1 : 3);
        const int wy0 = 4 - wy;
        const u8* cb0 = frame.cb.data() + std::size_t(cy0) * frame.c_stride;
        const u8* cb1 = frame.cb.data() + std::size_t(cy1) * frame.c_stride;
        const u8* cr0 = frame.cr.data() + std::size_t(cy0) * frame.c_stride;
        const u8* cr1 = frame.cr.data() + std::size_t(cy1) * frame.c_stride;
        u32* dst = out->data() + std::size_t(y) * w;
        for (u32 x = 0; x < w; ++x) {
            const int cx0 = std::max(0, int((int(x) - 1) >> 1));
            const int cx1 = std::min(int(cw) - 1, cx0 + 1);
            const int wx = (x == 0 || x == w - 1) ? 0 : ((x & 1) ? 1 : 3);
            const int wx0 = 4 - wx;
            const int cb_val = (wy0 * (wx0 * cb0[cx0] + wx * cb0[cx1]) + wy * (wx0 * cb1[cx0] + wx * cb1[cx1]) + 8) >> 4;
            const int cr_val = (wy0 * (wx0 * cr0[cx0] + wx * cr0[cx1]) + wy * (wx0 * cr1[cx0] + wx * cr1[cx1]) + 8) >> 4;
            const int luma = luma_lut[yrow[x]];
            const int cb = cb_val - 128;
            const int cr = cr_val - 128;
            const int r = (luma + ((0xCC * cr) >> 6) + 1) >> 1;
            const int g = (luma + ((-0x68 * cr) >> 6) + ((-0x32 * cb) >> 6) + 1) >> 1;
            const int b = (luma + ((0x102 * cb) >> 6) + 1) >> 1;
            dst[x] = PackPixel(r, g, b, bgra, alpha);
        }
    }
}

// Active native video frame slot (written on EE thread, read on GS/window thread).
std::mutex g_video_mutex;
Yuv420Frame g_video_frame;
std::atomic<bool> g_video_active{false};
std::atomic<u64> g_video_generation{0};

}  // namespace

void Yuv420ToBgra(const Yuv420Frame& frame, std::vector<u32>* bgra, bool nearest_chroma) {
    ConvertYuv420(frame, bgra, true, 0xFF, nearest_chroma);
}

void Yuv420ToRgba(const Yuv420Frame& frame, std::vector<u32>* rgba, bool nearest_chroma) {
    ConvertYuv420(frame, rgba, false, 0x80, nearest_chroma);
}

void Yuv420ToIpuMacroblocks(const Yuv420Frame& frame, u32* out_rgba_mbs, u32 mb_count, bool nearest_chroma) {
    if (!out_rgba_mbs || mb_count == 0 || frame.width == 0 || frame.height == 0) return;
    std::vector<u32> rgba;
    Yuv420ToRgba(frame, &rgba, nearest_chroma);
    const u32 mb_w = (frame.width + 15u) / 16u;
    const u32 mb_h = (frame.height + 15u) / 16u;
    const u32 total = std::min(mb_count, mb_w * mb_h);
    // Sony PS2 sceMpegGetPicture outputs 16x16 RGBA32 macroblocks in column-major
    // or row-major order depending on consumer; standard sceIpuRGB32 layout is
    // 256 u32 pixels per macroblock, row-major within each 16x16 block, macroblocks
    // laid out left-to-right, top-to-bottom.
    for (u32 mb = 0; mb < total; ++mb) {
        const u32 mx = (mb % mb_w) * 16u;
        const u32 my = (mb / mb_w) * 16u;
        u32* dst = out_rgba_mbs + std::size_t(mb) * 256u;
        for (u32 r = 0; r < 16u; ++r) {
            const u32 py = std::min(my + r, frame.height - 1u);
            for (u32 c = 0; c < 16u; ++c) {
                const u32 px = std::min(mx + c, frame.width - 1u);
                dst[r * 16u + c] = rgba[std::size_t(py) * frame.width + px];
            }
        }
    }
}

// ---------------------------------------------------------------- NativeVideoSync

void NativeVideoSync::Reset(double fps) {
    fps_ = (fps > 1.0 && fps <= 120.0) ? fps : (30000.0 / 1001.0);
    has_base_pts_ = false;
    base_pts_90khz_ = 0;
    base_audio_samples_ = 0;
    has_base_audio_ = false;
    last_drift_ms_ = 0.0;
}

NativeVideoSync::Action NativeVideoSync::Evaluate(u32 frame_index, u64 pts_90khz, bool has_pts,
                                                  u64 audio_samples, u32 sample_rate) {
    if (sample_rate == 0) sample_rate = 48000;
    if (!has_base_audio_) {
        base_audio_samples_ = audio_samples;
        has_base_audio_ = true;
    }
    const double audio_sec = double(audio_samples >= base_audio_samples_ ? (audio_samples - base_audio_samples_) : 0) /
                             double(sample_rate);
    double video_sec = 0.0;
    if (has_pts) {
        if (!has_base_pts_) {
            base_pts_90khz_ = pts_90khz;
            has_base_pts_ = true;
        }
        const s64 delta_pts = s64(pts_90khz - base_pts_90khz_);
        video_sec = double(delta_pts) / 90000.0;
    } else {
        video_sec = double(frame_index) / fps_;
    }

    // Drift = video_time - audio_time (positive: video ahead of audio; negative: video behind).
    const double frame_ms = 1000.0 / fps_;
    last_drift_ms_ = (video_sec - audio_sec) * 1000.0;

    if (last_drift_ms_ > 0.5 * frame_ms) return Action::kHold;
    if (last_drift_ms_ < -1.5 * frame_ms) return Action::kDrop;
    return Action::kPresent;
}

// ---------------------------------------------------------------- A/B Toggle & Presenter

bool NativeVideoEnabled() {
    if (const char* env = std::getenv("PS2HOST_NATIVE_VIDEO")) {
        return std::strcmp(env, "0") != 0 && std::strcmp(env, "off") != 0 && std::strcmp(env, "false") != 0;
    }
    return SettingOn("native_video", true);
}

void SetNativeVideoEnabled(bool on) {
    SetSettingOn("native_video", on);
    if (!on) ClearNativeVideoFrame();
}

bool NativeVideoNearestChroma() {
    if (const char* env = std::getenv("PS2HOST_NATIVE_VIDEO_NEAREST")) {
        return std::strcmp(env, "1") == 0 || std::strcmp(env, "on") == 0;
    }
    return false;
}

void PublishNativeVideoFrame(const Yuv420Frame& frame) {
    if (frame.width < 2 || frame.height < 2 || frame.y.empty() || frame.cb.empty() || frame.cr.empty()) return;
    {
        std::lock_guard<std::mutex> lock(g_video_mutex);
        g_video_frame = frame;
    }
    g_video_generation.fetch_add(1, std::memory_order_release);
    g_video_active.store(true, std::memory_order_release);
}

void ClearNativeVideoFrame() {
    g_video_active.store(false, std::memory_order_release);
    std::lock_guard<std::mutex> lock(g_video_mutex);
    g_video_frame = Yuv420Frame{};
}

bool HasNativeVideoFrame() { return g_video_active.load(std::memory_order_acquire); }

u64 NativeVideoGeneration() { return g_video_generation.load(std::memory_order_acquire); }

bool PresentNativeVideoFrame(ps2gpu::Display& display, u64 due_ns) {
    (void)due_ns;
    if (!g_video_active.load(std::memory_order_acquire)) return false;
#ifdef PS2HOST_VULKAN
    Yuv420Frame snapshot;
    {
        std::lock_guard<std::mutex> lock(g_video_mutex);
        if (!g_video_active.load(std::memory_order_relaxed) || g_video_frame.width < 2 || g_video_frame.height < 2)
            return false;
        snapshot = g_video_frame;
    }
    const bool nearest = NativeVideoNearestChroma();
    if (display.PresentYuv420(snapshot.y.data(), snapshot.y_stride, snapshot.cb.data(), snapshot.cr.data(),
                              snapshot.c_stride, snapshot.width, snapshot.height, nearest)) {
        return true;
    }
    // Fallback for displays without PresentYuv420: convert to BGRA and call Present().
    std::vector<u32> bgra;
    Yuv420ToBgra(snapshot, &bgra, nearest);
    if (!bgra.empty()) return display.Present(bgra.data(), snapshot.width, snapshot.height);
    return false;
#else
    (void)display;
    return false;
#endif
}

bool NativeVideoBgra(std::vector<u32>* pixels, u32* width, u32* height) {
    if (!pixels || !width || !height) return false;
    if (!g_video_active.load(std::memory_order_acquire)) return false;
    Yuv420Frame snapshot;
    {
        std::lock_guard<std::mutex> lock(g_video_mutex);
        if (!g_video_active.load(std::memory_order_relaxed) || g_video_frame.width < 2 || g_video_frame.height < 2)
            return false;
        snapshot = g_video_frame;
    }
    Yuv420ToBgra(snapshot, pixels, NativeVideoNearestChroma());
    *width = snapshot.width;
    *height = snapshot.height;
    return !pixels->empty();
}

}  // namespace ps2host
