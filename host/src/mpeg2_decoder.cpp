/*
 * Clean-room ISO/IEC 13818-2 (MPEG-2 MP@ML 4:2:0) and ISO/IEC 11172-2 (MPEG-1)
 * video elementary-stream decoder (ps2host/native_video.h).
 *
 * Replaces per-macroblock PS2 IPU hardware emulation (BDEC/VDEC/FDEC/CSC) and
 * EE software motion compensation with a single native planar YCbCr 4:2:0
 * decoder feeding progressive frames directly to the GPU texture pipeline.
 */

#include "ps2host/native_video.h"

#include <algorithm>
#include <array>
#include <cstring>
#include <deque>
#include <vector>

#include "mpeg2_tables.h"

namespace ps2host {

namespace {

using mpeg2::AddressIncrement;
using mpeg2::BlockPattern;
using mpeg2::CoefficientsB14;
using mpeg2::CoefficientsB15;
using mpeg2::DcChrominance;
using mpeg2::DcLuminance;
using mpeg2::kAlternate;
using mpeg2::kDefaultIntraQuantNatural;
using mpeg2::kEndOfBlock;
using mpeg2::kEscape;
using mpeg2::kFrameRates;
using mpeg2::kNonLinearScale;
using mpeg2::kZigZag;
using mpeg2::Lookup;
using mpeg2::MacroblockType;
using mpeg2::MotionCode;

constexpr u8 ClampU8(s32 v) { return u8(v < 0 ? 0 : v > 255 ? 255 : v); }

// Fast bit reader over a contiguous byte slice (one complete header or picture).
struct BitReader {
    const u8* data = nullptr;
    std::size_t bytes = 0;
    std::size_t bit = 0;
    bool eof = false;

    BitReader() = default;
    BitReader(const u8* d, std::size_t n, std::size_t start_byte = 0)
        : data(d), bytes(n), bit(start_byte * 8) {}

    std::size_t TotalBits() const { return bytes * 8; }
    std::size_t BitsLeft() const { return bit < TotalBits() ? TotalBits() - bit : 0; }

    u32 Peek(u32 n) const {
        if (n == 0) return 0;
        const std::size_t total = TotalBits();
        if (bit >= total) return 0;
        const std::size_t byte_pos = bit >> 3;
        const u32 skew = u32(bit & 7);
        u64 window = 0;
        const std::size_t avail = bytes - byte_pos;
        const std::size_t copy = avail < 8 ? avail : 8;
        for (std::size_t i = 0; i < copy; ++i) {
            window |= u64(data[byte_pos + i]) << (56 - 8 * i);
        }
        return u32((window << skew) >> (64 - n));
    }

    void Skip(u32 n) {
        if (bit + n > TotalBits()) {
            bit = TotalBits();
            eof = true;
        } else {
            bit += n;
        }
    }

    u32 Get(u32 n) {
        if (n == 0) return 0;
        if (bit + n > TotalBits()) {
            const u32 v = Peek(n);
            bit = TotalBits();
            eof = true;
            return v;
        }
        const u32 v = Peek(n);
        bit += n;
        return v;
    }

    s32 Signed(u32 n) { return s32(Get(n) << (32 - n)) >> (32 - n); }

    s32 Vlc(const Lookup& t, u32* length) {
        const u32 code = Peek(16);
        const u32 len = t.length[code];
        *length = len;
        if (len) {
            if (bit + len > TotalBits()) {
                *length = 0;
                bit = TotalBits();
                eof = true;
                return 0;
            }
            bit += len;
        }
        return t.value[code];
    }

    void AlignByte() {
        const std::size_t rem = bit & 7;
        if (rem) Skip(u32(8 - rem));
    }

    // Advances to the next 0x000001xx start code (returns code byte, or -1 at EOF).
    int NextStartCode() {
        AlignByte();
        std::size_t p = bit >> 3;
        while (p + 4 <= bytes) {
            if (data[p] == 0 && data[p + 1] == 0 && data[p + 2] == 1) {
                const int code = data[p + 3];
                bit = (p + 4) * 8;
                return code;
            }
            ++p;
        }
        bit = TotalBits();
        eof = true;
        return -1;
    }
};

// Finds the next 0x000001 start code at or after `from`; returns bytes if none.
std::size_t FindStartCode(const u8* data, std::size_t bytes, std::size_t from) {
    if (from + 4 > bytes) return bytes;
    for (std::size_t i = from; i + 3 < bytes; ++i) {
        if (data[i] == 0 && data[i + 1] == 0 && data[i + 2] == 1) return i;
    }
    return bytes;
}

bool IsPictureBoundaryCode(u8 code) {
    return code == 0x00 || code == 0xB3 || code == 0xB7 || code == 0xB8;
}

// Planar YCbCr 4:2:0 reference/output frame buffer.
struct PlanarFrame {
    u32 width = 0, height = 0;
    u32 coded_w = 0, coded_h = 0;
    u32 y_stride = 0, c_stride = 0;
    std::vector<u8> y, cb, cr;
    u64 pts_90khz = 0;
    bool has_pts = false;
    bool valid = false;
    bool progressive = true;
    bool top_field_first = true;

    void Allocate(u32 w, u32 h) {
        const u32 cw = (w + 15u) & ~15u;
        const u32 ch = (h + 15u) & ~15u;
        width = w;
        height = h;
        if (coded_w == cw && coded_h == ch && y.size() == std::size_t(cw) * ch) return;
        coded_w = cw;
        coded_h = ch;
        y_stride = cw;
        c_stride = cw / 2;
        y.assign(std::size_t(y_stride) * coded_h, 16);
        cb.assign(std::size_t(c_stride) * (coded_h / 2), 128);
        cr.assign(std::size_t(c_stride) * (coded_h / 2), 128);
    }

    void ExportTo(Yuv420Frame* out, u32 frame_index, double fps) const {
        out->width = width;
        out->height = height;
        out->y_stride = y_stride;
        out->c_stride = c_stride;
        out->y = y;
        out->cb = cb;
        out->cr = cr;
        out->pts_90khz = pts_90khz;
        out->has_pts = has_pts;
        out->frame_index = frame_index;
        out->fps = fps;
        out->progressive = progressive;
        out->top_field_first = top_field_first;
    }
};

// Planar half-pel motion-compensated prediction for a single plane block.
// `src` is the full plane (stride `src_stride`, height `src_h`), `row_step` is 1
// for frame access or 2 for field access, `field_off` is 0 (top/frame) or 1 (bottom).
void PredictPlane(const u8* src, s32 src_w, s32 src_h, s32 src_stride,
                  s32 dst_x, s32 dst_y, s32 bw, s32 bh,
                  s32 mv_x_half, s32 mv_y_half,
                  s32 src_field_step, s32 src_field_off,
                  u8* dst, s32 dst_stride, s32 dst_field_step, s32 dst_field_off,
                  bool average) {
    const s32 dx = mv_x_half >> 1;
    const s32 dy = mv_y_half >> 1;
    const bool hx = (mv_x_half & 1) != 0;
    const bool hy = (mv_y_half & 1) != 0;

    const s32 max_x = src_w - 1;
    const s32 max_field_y = (src_h - 1 - src_field_off) / src_field_step;

    auto sample = [&](s32 fx, s32 fy) -> s32 {
        const s32 cx = fx < 0 ? 0 : fx > max_x ? max_x : fx;
        const s32 cy = fy < 0 ? 0 : fy > max_field_y ? max_field_y : fy;
        return src[std::size_t(cy * src_field_step + src_field_off) * std::size_t(src_stride) + std::size_t(cx)];
    };

    const s32 base_x = dst_x + dx;
    const s32 base_y = dst_y + dy;

    // Fast path when the entire block is strictly in bounds.
    const bool in_bounds = (base_x >= 0 && base_x + bw + (hx ? 1 : 0) <= src_w &&
                            base_y >= 0 && base_y + bh + (hy ? 1 : 0) <= max_field_y + 1);

    for (s32 r = 0; r < bh; ++r) {
        u8* drow = dst + std::size_t((dst_y + r) * dst_field_step + dst_field_off) * std::size_t(dst_stride) +
                   std::size_t(dst_x);
        if (in_bounds) {
            const u8* s0 = src + std::size_t((base_y + r) * src_field_step + src_field_off) * std::size_t(src_stride) +
                           std::size_t(base_x);
            const u8* s1 = hy ? (s0 + std::size_t(src_field_step) * std::size_t(src_stride)) : s0;
            if (!hx && !hy) {
                if (!average) {
                    std::memcpy(drow, s0, std::size_t(bw));
                } else {
                    for (s32 c = 0; c < bw; ++c) drow[c] = u8((s32(drow[c]) + s32(s0[c]) + 1) >> 1);
                }
            } else if (hx && !hy) {
                if (!average) {
                    for (s32 c = 0; c < bw; ++c) drow[c] = u8((s32(s0[c]) + s32(s0[c + 1]) + 1) >> 1);
                } else {
                    for (s32 c = 0; c < bw; ++c) {
                        const s32 p = (s32(s0[c]) + s32(s0[c + 1]) + 1) >> 1;
                        drow[c] = u8((s32(drow[c]) + p + 1) >> 1);
                    }
                }
            } else if (!hx && hy) {
                if (!average) {
                    for (s32 c = 0; c < bw; ++c) drow[c] = u8((s32(s0[c]) + s32(s1[c]) + 1) >> 1);
                } else {
                    for (s32 c = 0; c < bw; ++c) {
                        const s32 p = (s32(s0[c]) + s32(s1[c]) + 1) >> 1;
                        drow[c] = u8((s32(drow[c]) + p + 1) >> 1);
                    }
                }
            } else {
                if (!average) {
                    for (s32 c = 0; c < bw; ++c)
                        drow[c] = u8((s32(s0[c]) + s32(s0[c + 1]) + s32(s1[c]) + s32(s1[c + 1]) + 2) >> 2);
                } else {
                    for (s32 c = 0; c < bw; ++c) {
                        const s32 p = (s32(s0[c]) + s32(s0[c + 1]) + s32(s1[c]) + s32(s1[c + 1]) + 2) >> 2;
                        drow[c] = u8((s32(drow[c]) + p + 1) >> 1);
                    }
                }
            }
        } else {
            for (s32 c = 0; c < bw; ++c) {
                const s32 sx = base_x + c;
                const s32 sy = base_y + r;
                s32 p = 0;
                if (!hx && !hy) p = sample(sx, sy);
                else if (hx && !hy) p = (sample(sx, sy) + sample(sx + 1, sy) + 1) >> 1;
                else if (!hx && hy) p = (sample(sx, sy) + sample(sx, sy + 1) + 1) >> 1;
                else p = (sample(sx, sy) + sample(sx + 1, sy) + sample(sx, sy + 1) + sample(sx + 1, sy + 1) + 2) >> 2;
                drow[c] = average ? u8((s32(drow[c]) + p + 1) >> 1) : u8(p);
            }
        }
    }
}

void PredictMacroblock(const PlanarFrame& ref, PlanarFrame& dst,
                       s32 mb_x, s32 mb_y, s32 y_off_in_mb, s32 luma_h,
                       s32 mv_x, s32 mv_y,
                       s32 src_field_step, s32 src_field_off,
                       s32 dst_field_step, s32 dst_field_off,
                       bool average) {
    // Luma: 16 x luma_h
    PredictPlane(ref.y.data(), s32(ref.coded_w), s32(ref.coded_h), s32(ref.y_stride),
                 mb_x * 16, mb_y * (dst_field_step == 2 ? 8 : 16) + y_off_in_mb, 16, luma_h,
                 mv_x, mv_y, src_field_step, src_field_off,
                 dst.y.data(), s32(dst.y_stride), dst_field_step, dst_field_off, average);
    // Chroma 4:2:0: MV components divided by 2 (truncated toward zero per ISO 13818-2 §7.6.3.7).
    const s32 cmv_x = mv_x / 2;
    const s32 cmv_y = mv_y / 2;
    const s32 chroma_h = luma_h / 2;
    const s32 cy_off = y_off_in_mb / 2;
    const s32 cy_base = mb_y * (dst_field_step == 2 ? 4 : 8) + cy_off;
    PredictPlane(ref.cb.data(), s32(ref.coded_w / 2), s32(ref.coded_h / 2), s32(ref.c_stride),
                 mb_x * 8, cy_base, 8, chroma_h,
                 cmv_x, cmv_y, src_field_step, src_field_off,
                 dst.cb.data(), s32(dst.c_stride), dst_field_step, dst_field_off, average);
    PredictPlane(ref.cr.data(), s32(ref.coded_w / 2), s32(ref.coded_h / 2), s32(ref.c_stride),
                 mb_x * 8, cy_base, 8, chroma_h,
                 cmv_x, cmv_y, src_field_step, src_field_off,
                 dst.cr.data(), s32(dst.c_stride), dst_field_step, dst_field_off, average);
}

}  // namespace

// ---------------------------------------------------------------- Fast 8x8 integer IDCT
// Classic Chen-Wang 11-bit scaled butterfly 2D IDCT (IEEE 1180 compliant):
// pure 32-bit integer arithmetic with DC-only and sparse-row shortcuts.
void Mpeg2Decoder::FastIdct8x8(const s32 in[64], s32 out[64]) {
    constexpr s32 W1 = 2841;  // 2048 * sqrt(2) * cos(1*pi/16)
    constexpr s32 W2 = 2676;  // 2048 * sqrt(2) * cos(2*pi/16)
    constexpr s32 W3 = 2408;  // 2048 * sqrt(2) * cos(3*pi/16)
    constexpr s32 W5 = 1609;  // 2048 * sqrt(2) * cos(5*pi/16)
    constexpr s32 W6 = 1108;  // 2048 * sqrt(2) * cos(6*pi/16)
    constexpr s32 W7 = 565;   // 2048 * sqrt(2) * cos(7*pi/16)

    // Fast path: DC-only block (very common in MPEG-2).
    s32 ac_or = 0;
    for (int i = 1; i < 64; ++i) ac_or |= in[i];
    if (ac_or == 0) {
        const s32 dc = std::clamp((in[0] + 4) >> 3, -256, 255);
        for (int i = 0; i < 64; ++i) out[i] = dc;
        return;
    }

    s32 tmp[64];
    // Row pass.
    for (int r = 0; r < 8; ++r) {
        const s32* row = in + r * 8;
        s32* dst = tmp + r * 8;
        const s32 r1 = row[1], r2 = row[2], r3 = row[3];
        const s32 r4 = row[4], r5 = row[5], r6 = row[6], r7 = row[7];
        if ((r1 | r2 | r3 | r4 | r5 | r6 | r7) == 0) {
            const s32 v = row[0] << 3;
            for (int c = 0; c < 8; ++c) dst[c] = v;
            continue;
        }
        s32 x0 = (row[0] << 11) + 128;
        s32 x1 = r4 << 11;
        s32 x2 = r6;
        s32 x3 = r2;
        s32 x4 = r1;
        s32 x5 = r7;
        s32 x6 = r5;
        s32 x7 = r3;

        // First stage.
        s32 x8 = W7 * (x4 + x5);
        x4 = x8 + (W1 - W7) * x4;
        x5 = x8 - (W1 + W7) * x5;
        x8 = W3 * (x6 + x7);
        x6 = x8 - (W3 - W5) * x6;
        x7 = x8 - (W3 + W5) * x7;

        // Second stage.
        x8 = x0 + x1;
        x0 -= x1;
        x1 = W6 * (x3 + x2);
        x2 = x1 - (W2 + W6) * x2;
        x3 = x1 + (W2 - W6) * x3;
        x1 = x4 + x6;
        x4 -= x6;
        x6 = x5 + x7;
        x5 -= x7;

        // Third stage.
        x7 = x8 + x3;
        x8 -= x3;
        x3 = x0 + x2;
        x0 -= x2;
        x2 = (181 * (x4 + x5) + 128) >> 8;
        x4 = (181 * (x4 - x5) + 128) >> 8;

        // Fourth stage.
        dst[0] = (x7 + x1) >> 8;
        dst[1] = (x3 + x2) >> 8;
        dst[2] = (x0 + x4) >> 8;
        dst[3] = (x8 + x6) >> 8;
        dst[4] = (x8 - x6) >> 8;
        dst[5] = (x0 - x4) >> 8;
        dst[6] = (x3 - x2) >> 8;
        dst[7] = (x7 - x1) >> 8;
    }

    // Column pass.
    for (int c = 0; c < 8; ++c) {
        const s32 c0 = tmp[c], c1 = tmp[c + 8], c2 = tmp[c + 16], c3 = tmp[c + 24];
        const s32 c4 = tmp[c + 32], c5 = tmp[c + 40], c6 = tmp[c + 48], c7 = tmp[c + 56];
        if ((c1 | c2 | c3 | c4 | c5 | c6 | c7) == 0) {
            const s32 v = std::clamp((c0 + 32) >> 6, -256, 255);
            for (int r = 0; r < 8; ++r) out[r * 8 + c] = v;
            continue;
        }
        s32 x0 = (c0 << 8) + 8192;
        s32 x1 = c4 << 8;
        s32 x2 = c6;
        s32 x3 = c2;
        s32 x4 = c1;
        s32 x5 = c7;
        s32 x6 = c5;
        s32 x7 = c3;

        // First stage.
        s32 x8 = W7 * (x4 + x5) + 4;
        x4 = (x8 + (W1 - W7) * x4) >> 3;
        x5 = (x8 - (W1 + W7) * x5) >> 3;
        x8 = W3 * (x6 + x7) + 4;
        x6 = (x8 - (W3 - W5) * x6) >> 3;
        x7 = (x8 - (W3 + W5) * x7) >> 3;

        // Second stage.
        x8 = x0 + x1;
        x0 -= x1;
        x1 = W6 * (x3 + x2) + 4;
        x2 = (x1 - (W2 + W6) * x2) >> 3;
        x3 = (x1 + (W2 - W6) * x3) >> 3;
        x1 = x4 + x6;
        x4 -= x6;
        x6 = x5 + x7;
        x5 -= x7;

        // Third stage.
        x7 = x8 + x3;
        x8 -= x3;
        x3 = x0 + x2;
        x0 -= x2;
        x2 = (181 * (x4 + x5) + 128) >> 8;
        x4 = (181 * (x4 - x5) + 128) >> 8;

        // Fourth stage.
        out[0 * 8 + c] = std::clamp((x7 + x1) >> 14, -256, 255);
        out[1 * 8 + c] = std::clamp((x3 + x2) >> 14, -256, 255);
        out[2 * 8 + c] = std::clamp((x0 + x4) >> 14, -256, 255);
        out[3 * 8 + c] = std::clamp((x8 + x6) >> 14, -256, 255);
        out[4 * 8 + c] = std::clamp((x8 - x6) >> 14, -256, 255);
        out[5 * 8 + c] = std::clamp((x0 - x4) >> 14, -256, 255);
        out[6 * 8 + c] = std::clamp((x3 - x2) >> 14, -256, 255);
        out[7 * 8 + c] = std::clamp((x7 - x1) >> 14, -256, 255);
    }
}

// ---------------------------------------------------------------- Mpeg2Decoder::Impl

struct Mpeg2Decoder::Impl {
    // Input bitstream ring (compacted periodically) + PTS markers by stream offset.
    std::vector<u8> buf;
    std::size_t read_pos = 0;
    u64 stream_base_offset = 0;
    struct PtsTag {
        u64 offset;
        u64 pts;
    };
    std::deque<PtsTag> pts_queue;

    // Sequence state.
    bool has_seq = false;
    bool seq_ended = false;
    bool mpeg2 = false;
    u32 width = 0, height = 0;
    u32 mb_width = 0, mb_height = 0;
    double fps = 30000.0 / 1001.0;
    bool progressive_sequence = false;
    u8 quant_intra[64] = {};      // natural raster order
    u8 quant_non_intra[64] = {};  // natural raster order

    // Picture header & picture coding extension state.
    u32 temporal_ref = 0;
    u32 picture_type = 1;  // 1 I, 2 P, 3 B, 4 D
    bool full_pel_fwd = false, full_pel_bwd = false;
    u32 f_code[2][2] = {{1, 1}, {1, 1}};
    u32 intra_dc_precision = 0;
    u32 picture_structure = 3;  // 1 top, 2 bottom, 3 frame
    bool top_field_first = true;
    bool frame_pred_frame_dct = true;
    bool concealment_mvs = false;
    bool q_scale_type = false;
    bool intra_vlc_format = false;
    bool alternate_scan = false;
    bool progressive_frame = true;
    bool second_field = false;

    // Reference frames and display reordering.
    PlanarFrame ref_fwd;  // older I/P reference
    PlanarFrame ref_bwd;  // newer I/P reference (held until next I/P or flush)
    PlanarFrame cur_b;    // B-frame target
    bool has_fwd = false;
    bool has_bwd = false;
    u32 decoded_pictures = 0;
    u32 emitted_frames = 0;

    // Macroblock decoder state (per-slice).
    s32 dc_pred[3] = {128, 128, 128};
    s32 pmv[2][2][2] = {};  // [r][s (0=fwd,1=bwd)][t (0=x,1=y)]
    u32 quant_scale = 2;

    Impl() { Reset(); }

    void Reset() {
        buf.clear();
        read_pos = 0;
        stream_base_offset = 0;
        pts_queue.clear();
        has_seq = false;
        seq_ended = false;
        mpeg2 = false;
        width = height = mb_width = mb_height = 0;
        fps = 30000.0 / 1001.0;
        progressive_sequence = false;
        std::memcpy(quant_intra, kDefaultIntraQuantNatural, 64);
        std::memset(quant_non_intra, 16, 64);
        ResetPictureCodingExt();
        ref_fwd.valid = false;
        ref_bwd.valid = false;
        cur_b.valid = false;
        has_fwd = false;
        has_bwd = false;
        decoded_pictures = 0;
        emitted_frames = 0;
        second_field = false;
    }

    void ResetPictureCodingExt() {
        f_code[0][0] = f_code[0][1] = f_code[1][0] = f_code[1][1] = 1;
        intra_dc_precision = 0;
        picture_structure = 3;
        top_field_first = true;
        frame_pred_frame_dct = true;
        concealment_mvs = false;
        q_scale_type = false;
        intra_vlc_format = false;
        alternate_scan = false;
        progressive_frame = true;
    }

    void Compact() {
        if (read_pos == 0) return;
        if (read_pos >= buf.size()) {
            stream_base_offset += buf.size();
            buf.clear();
            read_pos = 0;
            return;
        }
        if (read_pos >= 65536) {
            const std::size_t rem = buf.size() - read_pos;
            std::memmove(buf.data(), buf.data() + read_pos, rem);
            buf.resize(rem);
            stream_base_offset += read_pos;
            read_pos = 0;
        }
    }

    bool TakePtsFor(u64 abs_offset, u64* out_pts) {
        bool found = false;
        while (!pts_queue.empty() && pts_queue.front().offset <= abs_offset) {
            *out_pts = pts_queue.front().pts;
            pts_queue.pop_front();
            found = true;
        }
        return found;
    }

    void ParseSequenceHeader(BitReader& r) {
        if (r.BitsLeft() < 64) return;
        const u32 w = r.Get(12);
        const u32 h = r.Get(12);
        (void)r.Get(4);  // aspect_ratio_information
        const u32 fr_code = r.Get(4);
        (void)r.Get(18);  // bit_rate_value
        (void)r.Get(1);   // marker_bit
        (void)r.Get(10);  // vbv_buffer_size_value
        (void)r.Get(1);   // constrained_parameters_flag
        if (r.Get(1)) {   // load_intra_quantiser_matrix (transmitted in zig-zag order)
            for (int i = 0; i < 64; ++i) quant_intra[kZigZag[i]] = u8(r.Get(8));
        } else {
            std::memcpy(quant_intra, kDefaultIntraQuantNatural, 64);
        }
        if (r.Get(1)) {   // load_non_intra_quantiser_matrix
            for (int i = 0; i < 64; ++i) quant_non_intra[kZigZag[i]] = u8(r.Get(8));
        } else {
            std::memset(quant_non_intra, 16, 64);
        }
        if (w > 0 && h > 0) {
            width = w;
            height = h;
            mb_width = (width + 15u) / 16u;
            mb_height = (height + 15u) / 16u;
            has_seq = true;
            seq_ended = false;
        }
        if (fr_code < 16 && kFrameRates[fr_code] > 0.0) fps = kFrameRates[fr_code];
        // MPEG-1 defaults unless a sequence_extension (0xB5 ext 1) follows.
        mpeg2 = false;
        progressive_sequence = true;
        ResetPictureCodingExt();
    }

    void ParseExtension(BitReader& r) {
        if (r.BitsLeft() < 4) return;
        const u32 ext_id = r.Get(4);
        if (ext_id == 1) {  // Sequence Extension (ISO 13818-2 §6.2.2.3)
            if (r.BitsLeft() < 44) return;
            mpeg2 = true;
            (void)r.Get(8);  // profile_and_level_indication
            progressive_sequence = r.Get(1) != 0;
            (void)r.Get(2);  // chroma_format (1 = 4:2:0)
            const u32 w_ext = r.Get(2);
            const u32 h_ext = r.Get(2);
            (void)r.Get(12);  // bit_rate_extension
            (void)r.Get(1);   // marker_bit
            (void)r.Get(8);   // vbv_buffer_size_extension
            (void)r.Get(1);   // low_delay
            const u32 fr_n = r.Get(2);
            const u32 fr_d = r.Get(5);
            width = (width & 0xFFFu) | (w_ext << 12);
            height = (height & 0xFFFu) | (h_ext << 12);
            mb_width = (width + 15u) / 16u;
            mb_height = (height + 15u) / 16u;
            if (fr_n || fr_d) fps = fps * double(fr_n + 1) / double(fr_d + 1);
        } else if (ext_id == 3) {  // Quant Matrix Extension (§6.2.3.2)
            if (r.Get(1)) {
                for (int i = 0; i < 64; ++i) quant_intra[kZigZag[i]] = u8(r.Get(8));
            }
            if (r.Get(1)) {
                for (int i = 0; i < 64; ++i) quant_non_intra[kZigZag[i]] = u8(r.Get(8));
            }
        } else if (ext_id == 8) {  // Picture Coding Extension (§6.2.3.1)
            if (r.BitsLeft() < 30) return;
            f_code[0][0] = r.Get(4);
            f_code[0][1] = r.Get(4);
            f_code[1][0] = r.Get(4);
            f_code[1][1] = r.Get(4);
            intra_dc_precision = r.Get(2);
            picture_structure = r.Get(2);
            if (picture_structure == 0) picture_structure = 3;
            top_field_first = r.Get(1) != 0;
            frame_pred_frame_dct = r.Get(1) != 0;
            concealment_mvs = r.Get(1) != 0;
            q_scale_type = r.Get(1) != 0;
            intra_vlc_format = r.Get(1) != 0;
            alternate_scan = r.Get(1) != 0;
            (void)r.Get(1);  // repeat_first_field
            (void)r.Get(1);  // chroma_420_type
            progressive_frame = r.Get(1) != 0;
        }
    }

    void ParsePictureHeader(BitReader& r) {
        if (r.BitsLeft() < 29) return;
        temporal_ref = r.Get(10);
        picture_type = r.Get(3);
        (void)r.Get(16);  // vbv_delay
        full_pel_fwd = false;
        full_pel_bwd = false;
        if (picture_type == 2 || picture_type == 3) {
            full_pel_fwd = r.Get(1) != 0;
            const u32 fc = r.Get(3);
            if (!mpeg2) f_code[0][0] = f_code[0][1] = fc;
        }
        if (picture_type == 3) {
            full_pel_bwd = r.Get(1) != 0;
            const u32 fc = r.Get(3);
            if (!mpeg2) f_code[1][0] = f_code[1][1] = fc;
        }
        while (!r.eof && r.Get(1)) (void)r.Get(8);  // extra_information_picture
        if (!mpeg2) {
            picture_structure = 3;
            frame_pred_frame_dct = true;
            q_scale_type = false;
            intra_vlc_format = false;
            alternate_scan = false;
            intra_dc_precision = 0;
            progressive_frame = true;
        }
    }

    // Decodes one motion vector component and updates predictor pmv (ISO 13818-2 §7.6.3.1).
    s32 DecodeMvComponent(BitReader& r, s32* pmv_comp, u32 f_code_val, bool full_pel, bool scale_half) {
        const u32 r_size = f_code_val > 0 ? f_code_val - 1 : 0;
        const s32 f = 1 << r_size;
        const s32 high = (16 * f) - 1;
        const s32 low = -(16 * f);
        const s32 range = 32 * f;

        u32 len = 0;
        s32 code = r.Vlc(MotionCode(), &len);
        if (!len) return *pmv_comp;
        if (code != 0) {
            if (r.Get(1)) code = -code;
        }

        s32 delta = 0;
        if (f == 1 || code == 0) {
            delta = code;
        } else {
            const s32 residual = s32(r.Get(r_size));
            delta = ((std::abs(code) - 1) * f) + residual + 1;
            if (code < 0) delta = -delta;
        }

        s32 pred = scale_half ? (*pmv_comp >> 1) : *pmv_comp;
        s32 vec = pred + delta;
        if (vec < low) vec += range;
        if (vec > high) vec -= range;

        *pmv_comp = scale_half ? (vec << 1) : vec;
        return full_pel ? (vec << 1) : vec;
    }

    void DecodeMotionVector(BitReader& r, int r_idx, int s_idx, bool field_in_frame, s32 out_mv[2], s32 dmvector[2],
                            bool has_dmv) {
        const bool full_pel = !mpeg2 && (s_idx == 0 ? full_pel_fwd : full_pel_bwd);
        out_mv[0] = DecodeMvComponent(r, &pmv[r_idx][s_idx][0], f_code[s_idx][0], full_pel, false);
        if (has_dmv) {
            const u32 two = r.Peek(2);
            if (two < 2) { dmvector[0] = 0; r.Skip(1); }
            else { dmvector[0] = (two == 2) ? 1 : -1; r.Skip(2); }
        }
        out_mv[1] = DecodeMvComponent(r, &pmv[r_idx][s_idx][1], f_code[s_idx][1], full_pel, field_in_frame);
        if (has_dmv) {
            const u32 two = r.Peek(2);
            if (two < 2) { dmvector[1] = 0; r.Skip(1); }
            else { dmvector[1] = (two == 2) ? 1 : -1; r.Skip(2); }
        }
    }

    // Decodes one 8x8 DCT block into `pixels[64]` (in [-256, 255]).
    void DecodeBlock(BitReader& r, bool intra, int component, s32 pixels[64]) {
        s32 coeff[64] = {};
        const u8* scan = (mpeg2 && alternate_scan) ? kAlternate : kZigZag;
        const u8* matrix = intra ? quant_intra : quant_non_intra;
        int index = 0;

        if (intra) {
            u32 len = 0;
            const s32 size = r.Vlc(component == 0 ? DcLuminance() : DcChrominance(), &len);
            if (!len) {
                std::memset(pixels, 0, 64 * sizeof(s32));
                return;
            }
            s32 diff = 0;
            if (size) {
                const u32 bits = r.Get(u32(size));
                diff = (bits >> (size - 1)) ? s32(bits) : s32(bits) - (1 << size) + 1;
            }
            dc_pred[component] += diff;
            coeff[0] = dc_pred[component] << (3 - intra_dc_precision);
            index = 1;
        }

        const Lookup& table = (intra && mpeg2 && intra_vlc_format) ? CoefficientsB15() : CoefficientsB14();
        bool first = !intra;

        for (;;) {
            if (r.eof) break;
            s32 run = 0, level = 0;
            if (first && r.Peek(1)) {
                r.Skip(1);
                run = 0;
                level = r.Get(1) ? -1 : 1;
            } else {
                u32 len = 0;
                const s32 val = r.Vlc(table, &len);
                if (!len || val == kEndOfBlock) break;
                if (val == kEscape) {
                    run = s32(r.Get(6));
                    if (!mpeg2) {
                        level = r.Signed(8);
                        if (level == -128) level = s32(r.Get(8)) - 256;
                        else if (level == 0) level = s32(r.Get(8));
                    } else {
                        level = r.Signed(12);
                    }
                } else {
                    run = val >> 8;
                    level = val & 0xFF;
                    if (r.Get(1)) level = -level;
                }
            }
            first = false;
            index += run;
            if (index > 63) break;
            const int pos = scan[index];
            const s32 mag = level < 0 ? -level : level;
            s32 qval = intra ? (mag * s32(quant_scale) * s32(matrix[pos])) >> 4
                             : ((2 * mag + 1) * s32(quant_scale) * s32(matrix[pos])) >> 5;
            if (!mpeg2 && qval) qval = (qval - 1) | 1;  // MPEG-1 oddification
            if (level < 0) qval = -qval;
            coeff[pos] = std::clamp(qval, -2048, 2047);
            ++index;
        }

        if (mpeg2) {
            // ISO/IEC 13818-2 §7.4.4 mismatch control.
            s32 sum = 0;
            for (int i = 0; i < 64; ++i) sum += coeff[i];
            if ((sum & 1) == 0) coeff[63] ^= 1;
        }
        FastIdct8x8(coeff, pixels);
    }

    void WriteIntraBlock(PlanarFrame& dst, int mb_x, int mb_y, int b, bool field_dct, const s32 pixels[64],
                         s32 dst_field_step, s32 dst_field_off) {
        if (b < 4) {
            const int x0 = mb_x * 16 + (b & 1) * 8;
            const int y_mb = mb_y * (dst_field_step == 2 ? 8 : 16);
            for (int row = 0; row < 8; ++row) {
                const int local_y = field_dct ? (row * 2 + (b >> 1)) : (row + (b >> 1) * 8);
                const int py = (y_mb + local_y) * dst_field_step + dst_field_off;
                if (py < 0 || py >= s32(dst.coded_h)) continue;
                u8* line = dst.y.data() + std::size_t(py) * dst.y_stride + std::size_t(x0);
                for (int col = 0; col < 8; ++col) line[col] = ClampU8(pixels[row * 8 + col]);
            }
        } else {
            u8* plane = (b == 4) ? dst.cb.data() : dst.cr.data();
            const int x0 = mb_x * 8;
            const int y_mb = mb_y * (dst_field_step == 2 ? 4 : 8);
            for (int row = 0; row < 8; ++row) {
                const int py = (y_mb + row) * dst_field_step + dst_field_off;
                if (py < 0 || py >= s32(dst.coded_h / 2)) continue;
                u8* line = plane + std::size_t(py) * dst.c_stride + std::size_t(x0);
                for (int col = 0; col < 8; ++col) line[col] = ClampU8(pixels[row * 8 + col]);
            }
        }
    }

    void AddInterBlock(PlanarFrame& dst, int mb_x, int mb_y, int b, bool field_dct, const s32 pixels[64],
                       s32 dst_field_step, s32 dst_field_off) {
        if (b < 4) {
            const int x0 = mb_x * 16 + (b & 1) * 8;
            const int y_mb = mb_y * (dst_field_step == 2 ? 8 : 16);
            for (int row = 0; row < 8; ++row) {
                const int local_y = field_dct ? (row * 2 + (b >> 1)) : (row + (b >> 1) * 8);
                const int py = (y_mb + local_y) * dst_field_step + dst_field_off;
                if (py < 0 || py >= s32(dst.coded_h)) continue;
                u8* line = dst.y.data() + std::size_t(py) * dst.y_stride + std::size_t(x0);
                for (int col = 0; col < 8; ++col) line[col] = ClampU8(s32(line[col]) + pixels[row * 8 + col]);
            }
        } else {
            u8* plane = (b == 4) ? dst.cb.data() : dst.cr.data();
            const int x0 = mb_x * 8;
            const int y_mb = mb_y * (dst_field_step == 2 ? 4 : 8);
            for (int row = 0; row < 8; ++row) {
                const int py = (y_mb + row) * dst_field_step + dst_field_off;
                if (py < 0 || py >= s32(dst.coded_h / 2)) continue;
                u8* line = plane + std::size_t(py) * dst.c_stride + std::size_t(x0);
                for (int col = 0; col < 8; ++col) line[col] = ClampU8(s32(line[col]) + pixels[row * 8 + col]);
            }
        }
    }

    void ResetDcPred() {
        const s32 mid = 128 << intra_dc_precision;
        dc_pred[0] = dc_pred[1] = dc_pred[2] = mid;
    }

    void ResetPmv() { std::memset(pmv, 0, sizeof pmv); }

    void DecodeSlice(BitReader& r, u32 slice_code, PlanarFrame& dst) {
        const bool is_field_pic = picture_structure != 3;
        const s32 dst_step = is_field_pic ? 2 : 1;
        const s32 dst_off = (picture_structure == 2) ? 1 : 0;
        const u32 slice_mb_rows = is_field_pic ? (mb_height + 1u) / 2u : mb_height;

        u32 slice_row = slice_code - 1u;
        if (mpeg2 && height > 2800) slice_row += r.Get(3) << 7;
        const u32 qsc = r.Get(5);
        quant_scale = (mpeg2 && q_scale_type) ? kNonLinearScale[qsc] : (qsc << 1);
        if (quant_scale == 0) quant_scale = 2;
        if (r.Get(1)) {  // intra_slice_flag (MPEG-2) / extra_bit_slice
            (void)r.Get(8);
            while (!r.eof && r.Get(1)) (void)r.Get(8);
        }

        ResetDcPred();
        ResetPmv();

        s32 mb_addr = s32(slice_row * mb_width) - 1;
        const s32 max_mb = s32(mb_width * slice_mb_rows);
        u32 prev_b_dir = 0;  // remembered forward/backward flags for skipped B-MBs

        const PlanarFrame& fwd_ref = (picture_type == 3) ? (has_fwd ? ref_fwd : dst)
                                                         : (has_fwd ? ref_fwd : dst);
        const PlanarFrame& bwd_ref = has_bwd ? ref_bwd : fwd_ref;

        auto has_more_mbs = [&]() -> bool {
            const std::size_t left = r.BitsLeft();
            if (left == 0) return false;
            const u32 check = left < 23 ? u32(left) : 23u;
            return r.Peek(check) != 0;
        };

        while (!r.eof && has_more_mbs()) {
            // Macroblock address increment (may have stuffing/escape prefixes).
            s32 inc = 0;
            for (;;) {
                u32 len = 0;
                const s32 v = r.Vlc(AddressIncrement(), &len);
                if (!len) return;
                if (v == 0x22) continue;        // stuffing
                if (v == 0x23) { inc += 33; continue; }  // escape
                inc += v;
                break;
            }
            if (inc <= 0) return;

            // Handle skipped macroblocks (inc > 1 after the first MB of the slice).
            if (mb_addr >= s32(slice_row * mb_width) && inc > 1) {
                ResetDcPred();
                if (picture_type == 2) ResetPmv();  // P-picture skipped MB resets PMV to 0
                for (s32 s = 1; s < inc; ++s) {
                    const s32 skip_addr = mb_addr + s;
                    if (skip_addr >= max_mb) break;
                    const s32 sx = skip_addr % s32(mb_width);
                    const s32 sy = skip_addr / s32(mb_width);
                    if (picture_type == 2) {
                        PredictMacroblock(fwd_ref, dst, sx, sy, 0, 16, 0, 0, dst_step, dst_off, dst_step, dst_off,
                                          false);
                    } else if (picture_type == 3) {
                        bool avg = false;
                        if (prev_b_dir & 8u) {
                            PredictMacroblock(fwd_ref, dst, sx, sy, 0, 16, pmv[0][0][0], pmv[0][0][1], dst_step,
                                              dst_off, dst_step, dst_off, false);
                            avg = true;
                        }
                        if (prev_b_dir & 4u) {
                            PredictMacroblock(bwd_ref, dst, sx, sy, 0, 16, pmv[0][1][0], pmv[0][1][1], dst_step,
                                              dst_off, dst_step, dst_off, avg);
                        }
                    }
                }
            }

            mb_addr += inc;
            if (mb_addr < 0 || mb_addr >= max_mb) break;
            const s32 mb_x = mb_addr % s32(mb_width);
            const s32 mb_y = mb_addr / s32(mb_width);

            u32 type_len = 0;
            const u32 mb_type = u32(r.Vlc(MacroblockType(picture_type), &type_len));
            if (!type_len) return;

            const bool mb_intra = (mb_type & 1u) != 0;
            const bool mb_pattern = (mb_type & 2u) != 0;
            const bool mb_bwd = (mb_type & 4u) != 0;
            const bool mb_fwd = (mb_type & 8u) != 0;
            const bool mb_quant = (mb_type & 16u) != 0;

            u32 motion_type = 2;  // frame-based (2) / field-based (1) / 16x8 (2) / dual-prime (3)
            if (mb_fwd || mb_bwd) {
                if (picture_structure == 3) {
                    motion_type = frame_pred_frame_dct ? 2u : r.Get(2);
                } else {
                    motion_type = r.Get(2);
                }
            }

            bool field_dct = false;
            if (mpeg2 && picture_structure == 3 && !frame_pred_frame_dct && (mb_intra || mb_pattern)) {
                field_dct = r.Get(1) != 0;
            }

            if (mb_quant) {
                const u32 code = r.Get(5);
                quant_scale = (mpeg2 && q_scale_type) ? kNonLinearScale[code] : (code << 1);
                if (quant_scale == 0) quant_scale = 2;
            }

            // Motion vectors & prediction.
            if (mb_intra) {
                if (mpeg2 && concealment_mvs) {
                    if (picture_structure != 3) (void)r.Get(1);
                    s32 dummy[2], dmv[2];
                    DecodeMotionVector(r, 0, 0, false, dummy, dmv, false);
                    pmv[1][0][0] = pmv[0][0][0];
                    pmv[1][0][1] = pmv[0][0][1];
                    (void)r.Get(1);  // marker_bit
                } else {
                    ResetPmv();
                }
            } else {
                ResetDcPred();
                if (picture_type == 3) prev_b_dir = mb_type & 12u;

                if (!mb_fwd && !mb_bwd) {
                    // P-picture No-MC coded macroblock: zero MV from forward ref, reset PMV.
                    ResetPmv();
                    PredictMacroblock(fwd_ref, dst, mb_x, mb_y, 0, 16, 0, 0, dst_step, dst_off, dst_step, dst_off,
                                      false);
                } else if (picture_structure == 3) {
                    // Frame picture prediction.
                    if (motion_type == 2) {  // Frame-based MC (16x16)
                        bool avg = false;
                        for (int s = 0; s < 2; ++s) {
                            if ((s == 0 && !mb_fwd) || (s == 1 && !mb_bwd)) continue;
                            s32 mv[2] = {}, dmv[2] = {};
                            DecodeMotionVector(r, 0, s, false, mv, dmv, false);
                            pmv[1][s][0] = pmv[0][s][0];
                            pmv[1][s][1] = pmv[0][s][1];
                            PredictMacroblock(s == 0 ? fwd_ref : bwd_ref, dst, mb_x, mb_y, 0, 16, mv[0], mv[1],
                                              1, 0, 1, 0, avg);
                            avg = true;
                        }
                    } else if (motion_type == 1) {  // Field-based MC in frame picture (top + bottom fields)
                        u32 field_sel[2][2] = {};
                        s32 mv[2][2][2] = {};
                        s32 dmv[2] = {};
                        for (int r_idx = 0; r_idx < 2; ++r_idx) {
                            for (int s = 0; s < 2; ++s) {
                                if ((s == 0 && !mb_fwd) || (s == 1 && !mb_bwd)) continue;
                                field_sel[r_idx][s] = r.Get(1);
                                DecodeMotionVector(r, r_idx, s, true, mv[r_idx][s], dmv, false);
                            }
                        }
                        for (int r_idx = 0; r_idx < 2; ++r_idx) {
                            bool avg = false;
                            for (int s = 0; s < 2; ++s) {
                                if ((s == 0 && !mb_fwd) || (s == 1 && !mb_bwd)) continue;
                                PredictMacroblock(s == 0 ? fwd_ref : bwd_ref, dst, mb_x, mb_y, 0, 8,
                                                  mv[r_idx][s][0], mv[r_idx][s][1],
                                                  2, s32(field_sel[r_idx][s]), 2, r_idx, avg);
                                avg = true;
                            }
                        }
                    } else {  // Dual-prime MC in frame picture (motion_type == 3)
                        s32 mv[2] = {}, dmv[2] = {};
                        DecodeMotionVector(r, 0, 0, true, mv, dmv, true);
                        pmv[1][0][0] = pmv[0][0][0];
                        pmv[1][0][1] = pmv[0][0][1];
                        // Same-parity field prediction + opposite-parity scaled prediction averaged.
                        for (int parity = 0; parity < 2; ++parity) {
                            const s32 opp = parity ^ 1;
                            const s32 m_x = ((mv[0] + (mv[0] > 0 ? 1 : 0)) >> 1) + dmv[0];
                            const s32 e = (parity == 0) ? (top_field_first ? 1 : -1) : (top_field_first ? -1 : 1);
                            const s32 m_y = ((mv[1] + (mv[1] > 0 ? 1 : 0)) >> 1) + dmv[1] + e;
                            PredictMacroblock(fwd_ref, dst, mb_x, mb_y, 0, 8, mv[0], mv[1], 2, parity, 2, parity,
                                              false);
                            PredictMacroblock(fwd_ref, dst, mb_x, mb_y, 0, 8, m_x, m_y, 2, opp, 2, parity, true);
                        }
                    }
                } else {
                    // Field picture prediction (top or bottom field).
                    if (motion_type == 1) {  // Field-based MC (16x16 field)
                        bool avg = false;
                        for (int s = 0; s < 2; ++s) {
                            if ((s == 0 && !mb_fwd) || (s == 1 && !mb_bwd)) continue;
                            const u32 fsel = r.Get(1);
                            s32 mv[2] = {}, dmv[2] = {};
                            DecodeMotionVector(r, 0, s, false, mv, dmv, false);
                            pmv[1][s][0] = pmv[0][s][0];
                            pmv[1][s][1] = pmv[0][s][1];
                            PredictMacroblock(s == 0 ? fwd_ref : bwd_ref, dst, mb_x, mb_y, 0, 16, mv[0], mv[1],
                                              2, s32(fsel), 2, dst_off, avg);
                            avg = true;
                        }
                    } else if (motion_type == 2) {  // 16x8 MC in field picture
                        u32 field_sel[2][2] = {};
                        s32 mv[2][2][2] = {};
                        s32 dmv[2] = {};
                        for (int r_idx = 0; r_idx < 2; ++r_idx) {
                            for (int s = 0; s < 2; ++s) {
                                if ((s == 0 && !mb_fwd) || (s == 1 && !mb_bwd)) continue;
                                field_sel[r_idx][s] = r.Get(1);
                                DecodeMotionVector(r, r_idx, s, false, mv[r_idx][s], dmv, false);
                            }
                        }
                        for (int r_idx = 0; r_idx < 2; ++r_idx) {
                            bool avg = false;
                            for (int s = 0; s < 2; ++s) {
                                if ((s == 0 && !mb_fwd) || (s == 1 && !mb_bwd)) continue;
                                PredictMacroblock(s == 0 ? fwd_ref : bwd_ref, dst, mb_x, mb_y, r_idx * 8, 8,
                                                  mv[r_idx][s][0], mv[r_idx][s][1],
                                                  2, s32(field_sel[r_idx][s]), 2, dst_off, avg);
                                avg = true;
                            }
                        }
                    } else {  // Dual-prime in field picture
                        s32 mv[2] = {}, dmv[2] = {};
                        DecodeMotionVector(r, 0, 0, false, mv, dmv, true);
                        pmv[1][0][0] = pmv[0][0][0];
                        pmv[1][0][1] = pmv[0][0][1];
                        const s32 opp = dst_off ^ 1;
                        const s32 m_x = ((mv[0] + (mv[0] > 0 ? 1 : 0)) >> 1) + dmv[0];
                        const s32 m_y = ((mv[1] + (mv[1] > 0 ? 1 : 0)) >> 1) + dmv[1];
                        PredictMacroblock(fwd_ref, dst, mb_x, mb_y, 0, 16, mv[0], mv[1], 2, dst_off, 2, dst_off, false);
                        PredictMacroblock(fwd_ref, dst, mb_x, mb_y, 0, 16, m_x, m_y, 2, opp, 2, dst_off, true);
                    }
                }
            }

            // Coded block pattern + 6 blocks (4 Y, 1 Cb, 1 Cr).
            u32 cbp = mb_intra ? 63u : 0u;
            if (!mb_intra && mb_pattern) {
                u32 len = 0;
                cbp = u32(r.Vlc(BlockPattern(), &len));
                if (!len) return;
            }

            for (int b = 0; b < 6; ++b) {
                if (!(cbp & (32u >> b))) continue;
                s32 pixels[64];
                DecodeBlock(r, mb_intra, b < 4 ? 0 : b - 3, pixels);
                if (mb_intra) WriteIntraBlock(dst, mb_x, mb_y, b, field_dct, pixels, dst_step, dst_off);
                else AddInterBlock(dst, mb_x, mb_y, b, field_dct, pixels, dst_step, dst_off);
            }
        }
    }

    // Decodes one complete picture slice range [pic_start, pic_end) and returns
    // true if a display-order frame was written into `out`.
    bool DecodePictureBytes(const u8* data, std::size_t pic_end, std::size_t pic_start, u64 pic_abs_offset,
                            Yuv420Frame* out) {
        BitReader r(data, pic_end, pic_start + 4);
        ParsePictureHeader(r);

        // Scan extensions / user data before the first slice.
        int code = r.NextStartCode();
        while (code == 0xB5 || code == 0xB2) {
            if (code == 0xB5) ParseExtension(r);
            code = r.NextStartCode();
        }
        if (!has_seq || width == 0 || height == 0) return false;

        u64 pic_pts = 0;
        const bool has_pic_pts = TakePtsFor(pic_abs_offset, &pic_pts);

        const bool is_ref = (picture_type == 1 || picture_type == 2);
        const bool is_field_pic = (picture_structure != 3);
        bool emitted = false;

        PlanarFrame* target = nullptr;
        if (is_ref) {
            if (!second_field) {
                // Rotate reference frames: previous future ref becomes forward ref
                // and is emitted now in display order.
                if (has_bwd && ref_bwd.valid) {
                    ref_bwd.ExportTo(out, emitted_frames++, fps);
                    emitted = true;
                    std::swap(ref_fwd, ref_bwd);
                    has_fwd = true;
                }
                ref_bwd.Allocate(width, height);
                ref_bwd.pts_90khz = pic_pts;
                ref_bwd.has_pts = has_pic_pts;
                ref_bwd.progressive = progressive_sequence || progressive_frame;
                ref_bwd.top_field_first = top_field_first;
                ref_bwd.valid = true;
                has_bwd = true;
            }
            target = &ref_bwd;
        } else {
            cur_b.Allocate(width, height);
            cur_b.pts_90khz = pic_pts;
            cur_b.has_pts = has_pic_pts;
            cur_b.progressive = progressive_sequence || progressive_frame;
            cur_b.top_field_first = top_field_first;
            cur_b.valid = true;
            target = &cur_b;
        }

        // Decode all slices (0x01..0xAF) in this picture.
        while (code >= 0x01 && code <= 0xAF) {
            DecodeSlice(r, u32(code), *target);
            code = r.NextStartCode();
        }

        ++decoded_pictures;

        if (is_field_pic) {
            second_field = !second_field;
            if (!is_ref && !second_field && target->valid) {
                target->ExportTo(out, emitted_frames++, fps);
                emitted = true;
            }
        } else {
            second_field = false;
            if (!is_ref && target->valid) {
                target->ExportTo(out, emitted_frames++, fps);
                emitted = true;
            }
        }
        return emitted;
    }

    bool Step(Yuv420Frame* out, bool flushing) {
        for (;;) {
            const std::size_t sc = FindStartCode(buf.data(), buf.size(), read_pos);
            if (sc >= buf.size()) {
                // Keep up to 3 trailing bytes in case a start code splits across feeds.
                if (!flushing && buf.size() > 3) {
                    read_pos = buf.size() - 3;
                    Compact();
                } else if (flushing) {
                    read_pos = buf.size();
                    Compact();
                    if (has_bwd && ref_bwd.valid) {
                        ref_bwd.ExportTo(out, emitted_frames++, fps);
                        ref_bwd.valid = false;
                        has_bwd = false;
                        return true;
                    }
                }
                return false;
            }

            const u8 code = buf[sc + 3];
            if (code == 0xB7) {  // sequence_end_code
                read_pos = sc + 4;
                seq_ended = true;
                Compact();
                if (has_bwd && ref_bwd.valid) {
                    ref_bwd.ExportTo(out, emitted_frames++, fps);
                    ref_bwd.valid = false;
                    has_bwd = false;
                    return true;
                }
                continue;
            }

            if (code == 0xB3 || code == 0xB5 || code == 0xB8 || code == 0xB2) {
                // Header/extension: wait until the next start code (or flush) so it's complete.
                const std::size_t next = FindStartCode(buf.data(), buf.size(), sc + 4);
                if (next >= buf.size() && !flushing) {
                    read_pos = sc;
                    Compact();
                    return false;
                }
                const std::size_t end = (next < buf.size()) ? next : buf.size();
                BitReader r(buf.data(), end, sc + 4);
                if (code == 0xB3) ParseSequenceHeader(r);
                else if (code == 0xB5) ParseExtension(r);
                read_pos = end;
                Compact();
                continue;
            }

            if (code == 0x00) {
                // Picture start code: scan ahead for the next picture/GOP/seq/end boundary.
                std::size_t scan = sc + 4;
                std::size_t pic_end = buf.size();
                bool found_end = false;
                while (scan + 4 <= buf.size()) {
                    const std::size_t next = FindStartCode(buf.data(), buf.size(), scan);
                    if (next >= buf.size()) break;
                    const u8 ncode = buf[next + 3];
                    if (IsPictureBoundaryCode(ncode)) {
                        pic_end = next;
                        found_end = true;
                        break;
                    }
                    scan = next + 4;
                }
                if (!found_end && !flushing) {
                    read_pos = sc;
                    Compact();
                    return false;
                }
                const u64 abs_off = stream_base_offset + sc;
                const bool produced = DecodePictureBytes(buf.data(), pic_end, sc, abs_off, out);
                read_pos = pic_end;
                Compact();
                if (produced) return true;
                continue;
            }

            // Any stray start code (e.g., orphan slice before first picture): skip.
            read_pos = sc + 4;
            Compact();
        }
    }
};

Mpeg2Decoder::Mpeg2Decoder() : impl_(std::make_unique<Impl>()) {}
Mpeg2Decoder::~Mpeg2Decoder() = default;

void Mpeg2Decoder::Reset() { impl_->Reset(); }

void Mpeg2Decoder::Feed(const u8* data, std::size_t size, u64 pts_90khz, bool has_pts) {
    if (!data || size == 0) return;
    if (has_pts) {
        const u64 abs_pos = impl_->stream_base_offset + impl_->buf.size();
        impl_->pts_queue.push_back({abs_pos, pts_90khz});
    }
    const std::size_t old = impl_->buf.size();
    impl_->buf.resize(old + size);
    std::memcpy(impl_->buf.data() + old, data, size);
}

bool Mpeg2Decoder::DecodeNextFrame(Yuv420Frame* out) {
    if (!out) return false;
    return impl_->Step(out, false);
}

bool Mpeg2Decoder::Flush(Yuv420Frame* out) {
    if (!out) return false;
    return impl_->Step(out, true);
}

bool Mpeg2Decoder::HasSequenceHeader() const { return impl_->has_seq; }
bool Mpeg2Decoder::SequenceEnded() const { return impl_->seq_ended; }
u32 Mpeg2Decoder::Width() const { return impl_->width; }
u32 Mpeg2Decoder::Height() const { return impl_->height; }
double Mpeg2Decoder::Fps() const { return impl_->fps; }
u32 Mpeg2Decoder::DecodedPictures() const { return impl_->decoded_pictures; }

}  // namespace ps2host
