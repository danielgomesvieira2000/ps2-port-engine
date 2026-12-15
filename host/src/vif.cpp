/*
 * VIFcode decoding (EE User's Manual, chapter 6). A VIFcode is
 *   bits  0-15 IMMEDIATE, 16-23 NUM, 24-30 CMD, 31 interrupt.
 * Data lengths, in 32-bit words:
 *   STMASK 1; STROW, STCOL 4; MPG NUM*2 (NUM 0 = 256);
 *   DIRECT, DIRECTHL IMMEDIATE*4 (0 = 65536 quadwords);
 *   UNPACK (0x60-0x7F) by its element format, NUM and STCYCL's CL and WL;
 *   every other command none.
 *
 * UNPACK's CMD is 0x60 | m << 4 | vn << 2 | vl: m masks, vn + 1 components of
 * 32 >> vl bits (vn 3, vl 3 is V4-5, 16 bits of RGBA 5-5-5-1). IMMEDIATE holds
 * the address in quadwords (bits 0-9), USN (14: zero-extend, not sign-extend)
 * and FLG (15: relative to TOPS). With CL >= WL each CL quadwords take WL
 * elements and skip the rest; with WL > CL each WL take CL elements and the
 * rest are filled from the row and column registers by the mask.
 */

#include "ps2host/vif.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#if defined(__SSE4_1__) || defined(__AVX2__) || defined(_MSC_VER) || defined(__aarch64__) || defined(_M_ARM64)
#define PS2HOST_VIF_SIMD 1
#include <smmintrin.h>
#else
#define PS2HOST_VIF_SIMD 0
#endif

#include "ps2host/dma.h"
#include "ps2host/vif_native.h"
#include "ps2host/vu.h"

namespace ps2host {

namespace vif_native_detail {
std::uint64_t RegistryGeneration();
int MatchProgram(const Vu& vu);
bool ShouldDefer(int handle, const VifUnpackInfo& info);
void RecordUnpackProfile(std::uint32_t format, std::uint32_t elements, std::uint32_t words);
void RecordSegmentProfile(const Vu& vu, std::uint32_t pc, std::uint32_t unpacks, std::uint32_t words);
bool DispatchSegment(int handle, const VifSegment& seg, VifStream& vif, Vu& vu, std::uint32_t pc,
                     const std::function<void()>& replay_deferred);
}  // namespace vif_native_detail

struct VifSegmenterState {
    int cached_handle = -1;
    std::uint64_t cached_vu_gen = 0;
    std::uint64_t cached_reg_gen = 0;
    struct PendingUnpack {
        VifUnpackInfo info;
        const std::uint32_t* direct_ptr = nullptr;
        std::size_t staging_offset = 0;
        std::uint32_t collected = 0;
    };
    std::vector<PendingUnpack> pending;
    std::vector<std::uint32_t> staging;
    VifSegment segment;
    std::uint32_t profile_unpacks = 0;
    std::uint32_t profile_words = 0;
};

VifStream::VifStream() = default;
VifStream::~VifStream() = default;

VifSegmenterState& VifStream::Segmenter() {
    if (!segmenter_) segmenter_ = std::make_unique<VifSegmenterState>();
    return *segmenter_;
}

int VifStream::ResolveNativeHandle() {
    if (!allow_native_bypass || !vu || !VifNativeEnabled()) return -1;
    VifSegmenterState& seg = Segmenter();
    const std::uint64_t vu_gen = vu->micro_generation();
    const std::uint64_t reg_gen = vif_native_detail::RegistryGeneration();
    if (seg.cached_vu_gen != vu_gen || seg.cached_reg_gen != reg_gen) {
        seg.cached_vu_gen = vu_gen;
        seg.cached_reg_gen = reg_gen;
        seg.cached_handle = vif_native_detail::MatchProgram(*vu);
    }
    return seg.cached_handle;
}

void VifStream::MaterializeDeferred() {
    if (!has_deferred_ || !segmenter_) return;
    VifSegmenterState& seg = *segmenter_;
    for (VifSegmenterState::PendingUnpack& p : seg.pending) {
        if (p.direct_ptr) {
            p.staging_offset = seg.staging.size();
            seg.staging.insert(seg.staging.end(), p.direct_ptr, p.direct_ptr + p.collected);
            p.direct_ptr = nullptr;
        }
    }
}

void VifStream::FlushDeferred() {
    if (!has_deferred_ || !segmenter_) return;
    VifSegmenterState& seg = *segmenter_;
    has_deferred_ = false;
    collecting_deferred_ = false;
    for (const VifSegmenterState::PendingUnpack& p : seg.pending) {
        if (!p.collected) continue;
        const std::uint32_t* words = p.direct_ptr ? p.direct_ptr : (seg.staging.data() + p.staging_offset);
        ExecuteUnpack(p.info.command_word, words, p.collected, p.info.cl, p.info.wl, p.info.mode, p.info.mask,
                      p.info.row, p.info.col, p.info.tops);
    }
    seg.pending.clear();
    seg.staging.clear();
}

namespace {

bool VifScalarForced() {
    static const bool scalar = [] {
        const char* e = std::getenv("PS2HOST_VIF_SCALAR");
        return e && (std::strcmp(e, "1") == 0 || std::strcmp(e, "on") == 0);
    }();
    return scalar;
}

#if PS2HOST_VIF_SIMD
inline void Store12(std::uint32_t* dst, __m128i v) {
    _mm_storel_epi64(reinterpret_cast<__m128i*>(dst), v);
    dst[2] = std::uint32_t(_mm_extract_epi32(v, 2));
}
#endif

inline std::uint32_t LoadU32(const std::uint8_t* p) {
    std::uint32_t w;
    std::memcpy(&w, p, 4);
    return w;
}

inline std::uint16_t LoadU16(const std::uint8_t* p) {
    std::uint16_t h;
    std::memcpy(&h, p, 2);
    return h;
}

inline std::uint32_t Extend16(const std::uint8_t* p, bool zero_extend) {
    const std::uint16_t h = LoadU16(p);
    return zero_extend ? std::uint32_t(h) : std::uint32_t(std::int32_t(std::int16_t(h)));
}

inline std::uint32_t Extend8(std::uint8_t b, bool zero_extend) {
    return zero_extend ? std::uint32_t(b) : std::uint32_t(std::int32_t(std::int8_t(b)));
}

inline void DecodeV45(const std::uint8_t* b, std::uint32_t q[4]) {
    const std::uint32_t v = LoadU16(b);
    q[0] = (v & 0x1Fu) << 3;
    q[1] = ((v >> 5) & 0x1Fu) << 3;
    q[2] = ((v >> 10) & 0x1Fu) << 3;
    q[3] = ((v >> 15) & 1u) << 7;
}

}  // namespace

std::uint32_t VifStream::UnpackWords(std::uint32_t format, std::uint32_t num) const {
    const std::uint32_t vl = format & 3, vn = (format >> 2) & 3;
    // Bits per element: components (vn + 1) of 32 >> vl bits; V4-5 packs 16.
    const std::uint32_t bits = (vn == 3 && vl == 3) ? 16 : (vn + 1) * (32u >> vl);
    // With WL > CL (filling writes) only CL of every WL elements come from data.
    std::uint32_t elements = num;
    if (write_length_ > cycle_length_ && write_length_ != 0) {
        const std::uint32_t partial = num % write_length_;
        elements = cycle_length_ * (num / write_length_) +
                   (partial < cycle_length_ ? partial : cycle_length_);
    }
    return (elements * bits + 31) / 32;
}

void VifStream::WriteElement(const std::uint32_t value[4], bool from_data) {
    Unpack& u = unpack_;
    if (u.written >= u.num) return;
    std::uint32_t cl = cycle_length_, wl = write_length_;
    if (wl == 0) { wl = 1; cl = std::max(cl, 1u); }
    const std::uint32_t k = u.written++;
    const std::uint32_t address = wl <= cl ? u.address + (k / wl) * cl + (k % wl) : u.address + k;
    if (!vu) return;
    std::uint32_t* q = vu->Quad(address);
    const bool three = ((u.format >> 2) & 3) == 2;
    if (from_data && !u.masked && mode == 0) {      // the usual case: the element as it is
        std::memcpy(q, value, three ? 12 : 16);
        return;
    }
    const std::uint32_t position = std::min(k % wl, 3u);
    for (std::uint32_t f = 0; f < 4; ++f) {
        std::uint32_t m = u.masked ? (mask >> (position * 8 + f * 2)) & 3 : 0;
        if (!from_data && m == 0) m = 1;            // a filling write: the row
        switch (m) {
            case 0: {
                if (three && f == 3) break;         // V3 leaves w as it was
                std::uint32_t v = value[f];
                if (mode == 1) v += row[f];
                else if (mode == 2) row[f] = v = v + row[f];
                q[f] = v;
                break;
            }
            case 1: q[f] = row[f]; break;
            case 2: q[f] = col[position]; break;
            default: break;                         // write-protected
        }
    }
}

void VifStream::UnpackFill() {
    Unpack& u = unpack_;
    if (write_length_ <= cycle_length_) return;
    const std::uint32_t zero[4] = {};
    while (u.written < u.num && (u.written % write_length_) >= cycle_length_) WriteElement(zero, false);
}

void VifStream::Element(const std::uint8_t* b, std::uint32_t c[4]) const {
    const Unpack& u = unpack_;
    const std::uint32_t vl = u.format & 3, vn = (u.format >> 2) & 3;
    c[0] = c[1] = c[2] = c[3] = 0;
    if (vn == 3 && vl == 3) {                       // V4-5
        DecodeV45(b, c);
        return;
    }
    const std::uint32_t width = 4u >> vl;           // bytes per component
    for (std::uint32_t i = 0; i <= vn; ++i) {
        const std::uint8_t* e = b + i * width;
        if (width == 4) std::memcpy(&c[i], e, 4);
        else if (width == 2) c[i] = Extend16(e, u.unsigned_);
        else c[i] = Extend8(e[0], u.unsigned_);
    }
    if (vn == 0) c[1] = c[2] = c[3] = c[0];             // S: every field
    else if (vn == 1) { c[2] = c[0]; c[3] = c[1]; }     // V2: x y x y
}

void VifStream::UnpackData(std::uint32_t word) {
    Unpack& u = unpack_;
    if (u.written >= u.num) return;
    std::memcpy(u.bytes + u.byte_count, &word, 4);
    u.byte_count += 4;
    const std::uint32_t vl = u.format & 3, vn = (u.format >> 2) & 3;
    const bool v45 = vn == 3 && vl == 3;
    const std::uint32_t size = v45 ? 2 : (vn + 1) * (4u >> vl);
    std::uint32_t at = 0;
    while (u.byte_count - at >= size && u.written < u.num) {
        std::uint32_t c[4];
        Element(u.bytes + at, c);
        at += size;
        WriteElement(c, true);
        UnpackFill();
    }
    if (at) {
        const std::uint8_t rem = std::uint8_t(u.byte_count - at);
        if (rem && u.written < u.num) std::memmove(u.bytes, u.bytes + at, rem);
        u.byte_count = u.written < u.num ? rem : 0;
    }
}

void VifStream::UnpackRunFast(const std::uint8_t* bytes, std::size_t total, std::size_t& used) {
    Unpack& u = unpack_;
    const std::uint32_t wl = write_length_, cl = cycle_length_;
    const std::uint32_t data_mask = vu->data_mask();
    std::uint32_t* const vu_base = reinterpret_cast<std::uint32_t*>(vu->data.data());
    std::uint32_t k = u.written;
    const std::uint32_t num = u.num;
    const bool zero_extend = u.unsigned_;
    const std::uint32_t fmt = u.format;
    const std::uint32_t vl = fmt & 3, vn = (fmt >> 2) & 3;
    const std::uint32_t size = (vn == 3 && vl == 3) ? 2 : (vn + 1) * (4u >> vl);

    // Dense V4-32 unmasked STMOD 0 (WL == CL): bulk memcpy up to VU wrap.
    if (!u.masked && mode == 0 && fmt == 0xC && wl == cl) {
        while (total - used >= 16 && k < num) {
            const std::uint32_t at = u.address + k;
            const std::uint32_t n =
                std::min({std::uint32_t((total - used) / 16), num - k, vu->QuadsToEnd(at)});
            std::memcpy(vu->Quad(at), bytes + used, std::size_t(n) * 16);
            used += std::size_t(n) * 16;
            k += n;
        }
        u.written = k;
        return;
    }

    // Fast path for unmasked STMOD 0 (plain), unmasked STMOD 1 (offset += row),
    // and the common "w = row[3]" mask (0x40 on every active cycle position) in STMOD 0/1:
    // format switch is hoisted OUTSIDE the element loop and uses SSE4.1/NEON SIMD.
    const bool mask_w_row = u.masked && (mode == 0 || mode == 1) &&
                            ((wl == 1 && (mask & 0xFFu) == 0x40u) || mask == 0x40404040u);
    const bool fast_store = (!u.masked && (mode == 0 || mode == 1)) || mask_w_row;

    if (fast_store) {
        const bool const_stride = (wl == cl || wl == 1);
        const std::uint32_t stride = (wl == cl) ? 1u : cl;
        std::uint32_t addr = u.address + (const_stride ? k * stride : (k / wl) * cl);
        std::uint32_t in_cycle = const_stride ? 0u : (k % wl);
        const bool add_row = (mode == 1);

        auto next_dst = [&]() -> std::uint32_t* {
            if (const_stride) {
                std::uint32_t* d = vu_base + ((addr & data_mask) << 2);
                addr += stride;
                return d;
            }
            std::uint32_t* d = vu_base + (((addr + in_cycle) & data_mask) << 2);
            if (++in_cycle == wl) {
                in_cycle = 0;
                addr += cl;
            }
            return d;
        };

#if PS2HOST_VIF_SIMD
        const __m128i row_v = _mm_loadu_si128(reinterpret_cast<const __m128i*>(row));
        const std::uint32_t row_w = row[3];
        auto emit4 = [&](std::uint32_t* dst, __m128i v) {
            if (add_row) v = _mm_add_epi32(v, row_v);
            if (mask_w_row) v = _mm_insert_epi32(v, int(row_w), 3);
            _mm_storeu_si128(reinterpret_cast<__m128i*>(dst), v);
        };
        auto emit3 = [&](std::uint32_t* dst, __m128i v) {
            if (add_row) v = _mm_add_epi32(v, row_v);
            if (mask_w_row) {
                v = _mm_insert_epi32(v, int(row_w), 3);
                _mm_storeu_si128(reinterpret_cast<__m128i*>(dst), v);
            } else {
                Store12(dst, v);
            }
        };

        switch (fmt) {
            case 0xC:                                       // V4-32
                while (total - used >= 16 && k < num) {
                    emit4(next_dst(), _mm_loadu_si128(reinterpret_cast<const __m128i*>(bytes + used)));
                    used += 16; ++k;
                }
                break;
            case 0x8:                                       // V3-32
                while (total - used >= 16 && k < num) {
                    emit3(next_dst(), _mm_loadu_si128(reinterpret_cast<const __m128i*>(bytes + used)));
                    used += 12; ++k;
                }
                while (total - used >= 12 && k < num) {
                    std::uint32_t tmp[4] = {};
                    std::memcpy(tmp, bytes + used, 12);
                    emit3(next_dst(), _mm_loadu_si128(reinterpret_cast<const __m128i*>(tmp)));
                    used += 12; ++k;
                }
                break;
            case 0x4:                                       // V2-32
                while (total - used >= 8 && k < num) {
                    const __m128i lo = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(bytes + used));
                    emit4(next_dst(), _mm_unpacklo_epi64(lo, lo));
                    used += 8; ++k;
                }
                break;
            case 0x0:                                       // S-32
                while (total - used >= 4 && k < num) {
                    emit4(next_dst(), _mm_set1_epi32(int(LoadU32(bytes + used))));
                    used += 4; ++k;
                }
                break;
            case 0xD:                                       // V4-16
                if (zero_extend) {
                    while (total - used >= 8 && k < num) {
                        const __m128i raw = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(bytes + used));
                        emit4(next_dst(), _mm_cvtepu16_epi32(raw));
                        used += 8; ++k;
                    }
                } else {
                    while (total - used >= 8 && k < num) {
                        const __m128i raw = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(bytes + used));
                        emit4(next_dst(), _mm_cvtepi16_epi32(raw));
                        used += 8; ++k;
                    }
                }
                break;
            case 0x9:                                       // V3-16 (6 bytes)
                if (zero_extend) {
                    while (total - used >= 8 && k < num) {
                        const __m128i raw = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(bytes + used));
                        emit3(next_dst(), _mm_cvtepu16_epi32(raw));
                        used += 6; ++k;
                    }
                    if (total - used >= 6 && k < num) {
                        std::uint16_t tmp[4] = {};
                        std::memcpy(tmp, bytes + used, 6);
                        emit3(next_dst(), _mm_cvtepu16_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(tmp))));
                        used += 6; ++k;
                    }
                } else {
                    while (total - used >= 8 && k < num) {
                        const __m128i raw = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(bytes + used));
                        emit3(next_dst(), _mm_cvtepi16_epi32(raw));
                        used += 6; ++k;
                    }
                    if (total - used >= 6 && k < num) {
                        std::uint16_t tmp[4] = {};
                        std::memcpy(tmp, bytes + used, 6);
                        emit3(next_dst(), _mm_cvtepi16_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(tmp))));
                        used += 6; ++k;
                    }
                }
                break;
            case 0x5:                                       // V2-16 (4 bytes)
                if (zero_extend) {
                    while (total - used >= 4 && k < num) {
                        const __m128i raw = _mm_cvtsi32_si128(int(LoadU32(bytes + used)));
                        emit4(next_dst(), _mm_shuffle_epi32(_mm_cvtepu16_epi32(raw), 0x44));
                        used += 4; ++k;
                    }
                } else {
                    while (total - used >= 4 && k < num) {
                        const __m128i raw = _mm_cvtsi32_si128(int(LoadU32(bytes + used)));
                        emit4(next_dst(), _mm_shuffle_epi32(_mm_cvtepi16_epi32(raw), 0x44));
                        used += 4; ++k;
                    }
                }
                break;
            case 0x1:                                       // S-16 (2 bytes)
                while (total - used >= 2 && k < num) {
                    emit4(next_dst(), _mm_set1_epi32(int(Extend16(bytes + used, zero_extend))));
                    used += 2; ++k;
                }
                break;
            case 0xE:                                       // V4-8 (4 bytes)
                if (zero_extend) {
                    while (total - used >= 4 && k < num) {
                        const __m128i raw = _mm_cvtsi32_si128(int(LoadU32(bytes + used)));
                        emit4(next_dst(), _mm_cvtepu8_epi32(raw));
                        used += 4; ++k;
                    }
                } else {
                    while (total - used >= 4 && k < num) {
                        const __m128i raw = _mm_cvtsi32_si128(int(LoadU32(bytes + used)));
                        emit4(next_dst(), _mm_cvtepi8_epi32(raw));
                        used += 4; ++k;
                    }
                }
                break;
            case 0xA:                                       // V3-8 (3 bytes)
                if (zero_extend) {
                    while (total - used >= 4 && k < num) {
                        const __m128i raw = _mm_cvtsi32_si128(int(LoadU32(bytes + used)));
                        emit3(next_dst(), _mm_cvtepu8_epi32(raw));
                        used += 3; ++k;
                    }
                    if (total - used >= 3 && k < num) {
                        std::uint8_t tmp[4] = {bytes[used], bytes[used + 1], bytes[used + 2], 0};
                        emit3(next_dst(), _mm_cvtepu8_epi32(_mm_cvtsi32_si128(int(LoadU32(tmp)))));
                        used += 3; ++k;
                    }
                } else {
                    while (total - used >= 4 && k < num) {
                        const __m128i raw = _mm_cvtsi32_si128(int(LoadU32(bytes + used)));
                        emit3(next_dst(), _mm_cvtepi8_epi32(raw));
                        used += 3; ++k;
                    }
                    if (total - used >= 3 && k < num) {
                        std::uint8_t tmp[4] = {bytes[used], bytes[used + 1], bytes[used + 2], 0};
                        emit3(next_dst(), _mm_cvtepi8_epi32(_mm_cvtsi32_si128(int(LoadU32(tmp)))));
                        used += 3; ++k;
                    }
                }
                break;
            case 0x6:                                       // V2-8 (2 bytes)
                if (zero_extend) {
                    while (total - used >= 2 && k < num) {
                        const __m128i raw = _mm_cvtsi32_si128(int(LoadU16(bytes + used)));
                        emit4(next_dst(), _mm_shuffle_epi32(_mm_cvtepu8_epi32(raw), 0x44));
                        used += 2; ++k;
                    }
                } else {
                    while (total - used >= 2 && k < num) {
                        const __m128i raw = _mm_cvtsi32_si128(int(LoadU16(bytes + used)));
                        emit4(next_dst(), _mm_shuffle_epi32(_mm_cvtepi8_epi32(raw), 0x44));
                        used += 2; ++k;
                    }
                }
                break;
            case 0x2:                                       // S-8 (1 byte)
                while (total - used >= 1 && k < num) {
                    emit4(next_dst(), _mm_set1_epi32(int(Extend8(bytes[used], zero_extend))));
                    used += 1; ++k;
                }
                break;
            default:                                        // V4-5 (2 bytes)
                while (total - used >= 2 && k < num) {
                    std::uint32_t q[4];
                    DecodeV45(bytes + used, q);
                    emit4(next_dst(), _mm_loadu_si128(reinterpret_cast<const __m128i*>(q)));
                    used += 2; ++k;
                }
                break;
        }
#else
        auto emit_scalar = [&](std::uint32_t* dst, const std::uint32_t q[4], bool three) {
            if (add_row) {
                dst[0] = q[0] + row[0];
                dst[1] = q[1] + row[1];
                dst[2] = q[2] + row[2];
                if (mask_w_row) dst[3] = row[3];
                else if (!three) dst[3] = q[3] + row[3];
            } else {
                dst[0] = q[0];
                dst[1] = q[1];
                dst[2] = q[2];
                if (mask_w_row) dst[3] = row[3];
                else if (!three) dst[3] = q[3];
            }
        };
        while (total - used >= size && k < num) {
            std::uint32_t q[4] = {};
            Element(bytes + used, q);
            emit_scalar(next_dst(), q, vn == 2);
            used += size;
            ++k;
        }
#endif
        u.written = k;
        return;
    }

    // General masked or STMOD 2 (difference mode) with pre-decoded mask table
    // and no division/modulo per element.
    std::uint8_t mtab[4][4];
    for (std::uint32_t p = 0; p < 4; ++p)
        for (std::uint32_t f = 0; f < 4; ++f)
            mtab[p][f] = u.masked ? std::uint8_t((mask >> (p * 8 + f * 2)) & 3u) : 0u;

    std::uint32_t in_cycle = k % wl, base = u.address + (k / wl) * cl;
    const bool three = vn == 2;
    auto store = [&](std::uint32_t* q, const std::uint32_t c[4], std::uint32_t pos) {
        const std::uint8_t* mp = mtab[pos];
        for (std::uint32_t f = 0; f < 4; ++f) {
            switch (mp[f]) {
                case 0: {
                    if (three && f == 3) break;
                    std::uint32_t v = c[f];
                    if (mode == 1) v += row[f];
                    else if (mode == 2) row[f] = v = v + row[f];
                    q[f] = v;
                    break;
                }
                case 1: q[f] = row[f]; break;
                case 2: q[f] = col[pos]; break;
                default: break;
            }
        }
    };

    while (total - used >= size && k < num) {
        std::uint32_t* const target = vu_base + (((base + in_cycle) & data_mask) << 2);
        std::uint32_t element[4] = {};
        const std::uint8_t* b = bytes + used;
        switch (fmt) {
            case 0xC: std::memcpy(element, b, 16); break;
            case 0x8: std::memcpy(element, b, 12); break;
            case 0x4: {
                const std::uint32_t x = LoadU32(b), y = LoadU32(b + 4);
                element[0] = x; element[1] = y; element[2] = x; element[3] = y;
                break;
            }
            case 0x0: element[0] = element[1] = element[2] = element[3] = LoadU32(b); break;
            case 0xD:
                element[0] = Extend16(b, zero_extend); element[1] = Extend16(b + 2, zero_extend);
                element[2] = Extend16(b + 4, zero_extend); element[3] = Extend16(b + 6, zero_extend);
                break;
            case 0x9:
                element[0] = Extend16(b, zero_extend); element[1] = Extend16(b + 2, zero_extend);
                element[2] = Extend16(b + 4, zero_extend);
                break;
            case 0x5: {
                const std::uint32_t x = Extend16(b, zero_extend), y = Extend16(b + 2, zero_extend);
                element[0] = x; element[1] = y; element[2] = x; element[3] = y;
                break;
            }
            case 0x1: element[0] = element[1] = element[2] = element[3] = Extend16(b, zero_extend); break;
            case 0xE:
                element[0] = Extend8(b[0], zero_extend); element[1] = Extend8(b[1], zero_extend);
                element[2] = Extend8(b[2], zero_extend); element[3] = Extend8(b[3], zero_extend);
                break;
            case 0xA:
                element[0] = Extend8(b[0], zero_extend); element[1] = Extend8(b[1], zero_extend);
                element[2] = Extend8(b[2], zero_extend);
                break;
            case 0x6: {
                const std::uint32_t x = Extend8(b[0], zero_extend), y = Extend8(b[1], zero_extend);
                element[0] = x; element[1] = y; element[2] = x; element[3] = y;
                break;
            }
            case 0x2: element[0] = element[1] = element[2] = element[3] = Extend8(b[0], zero_extend); break;
            default: DecodeV45(b, element); break;
        }
        store(target, element, std::min(in_cycle, 3u));
        used += size;
        ++k;
        if (++in_cycle == wl) {
            in_cycle = 0;
            base += cl;
        }
    }
    u.written = k;
}

void VifStream::UnpackRun(const std::uint32_t* words, std::uint32_t count) {
    Unpack& u = unpack_;
    if (u.written >= u.num) return;
    if (VifScalarForced()) {
        for (std::uint32_t i = 0; i < count; ++i) UnpackData(words[i]);
        return;
    }
    const std::uint32_t vl = u.format & 3, vn = (u.format >> 2) & 3;
    const std::uint32_t size = (vn == 3 && vl == 3) ? 2 : (vn + 1) * (4u >> vl);
    // An element part-read before this run: a word at a time until the byte
    // buffer is empty again (a word's end is an element's every few words -
    // V3-16's 6 bytes every 3).
    while (u.byte_count && count > 0 && u.written < u.num) {
        UnpackData(*words++);
        --count;
    }
    if (u.written >= u.num) return;
    if (u.byte_count) {
        for (std::uint32_t i = 0; i < count; ++i) UnpackData(words[i]);
        return;
    }
    const std::uint8_t* const bytes = reinterpret_cast<const std::uint8_t*>(words);
    const std::size_t total = std::size_t(count) * 4;
    std::size_t used = 0;
    if (vu && write_length_ != 0 && write_length_ <= cycle_length_ && (vl != 3 || vn == 3)) {
        UnpackRunFast(bytes, total, used);
    }
    while (total - used >= size && u.written < u.num) {
        std::uint32_t c[4];
        Element(bytes + used, c);
        used += size;
        WriteElement(c, true);
        UnpackFill();
    }
    if (u.written < u.num && used < total) {
        const std::size_t rem = total - used;
        std::memcpy(u.bytes, bytes + used, rem);
        u.byte_count = std::uint8_t(rem);
    }
}

void VifStream::AdvanceBuffers() {
    if (double_buffered) {
        top = tops;
        dbf ^= 1;
        tops = base + (dbf ? offset : 0);
    }
    itop = itops;
    if (vu) {
        vu->top = top;
        vu->itop = itop;
    }
}

void VifStream::ExecuteUnpack(std::uint32_t command_word, const std::uint32_t* data, std::uint32_t word_count,
                              std::uint32_t cl, std::uint32_t wl, std::uint32_t stmod, std::uint32_t stmask,
                              const std::uint32_t strow[4], const std::uint32_t stcol[4], std::uint32_t tops_at) {
    const std::uint32_t saved_cl = cycle_length_, saved_wl = write_length_;
    const std::uint32_t saved_mod = mode, saved_mask = mask, saved_tops = tops;
    std::uint32_t saved_row[4], saved_col[4];
    std::memcpy(saved_row, row, sizeof row);
    std::memcpy(saved_col, col, sizeof col);

    cycle_length_ = cl;
    write_length_ = wl;
    mode = stmod;
    mask = stmask;
    tops = tops_at;
    std::memcpy(row, strow, sizeof row);
    std::memcpy(col, stcol, sizeof col);

    const std::uint32_t command = (command_word >> 24) & 0x7Fu;
    const std::uint32_t num = (command_word >> 16) & 0xFFu;
    const std::uint32_t immediate = command_word & 0xFFFFu;
    Unpack& u = unpack_;
    u.format = command & 0xFu;
    u.masked = (command & 0x10u) != 0;
    u.unsigned_ = (immediate & 0x4000u) != 0;
    u.address = immediate & 0x3FFu;
    if (double_buffered && (immediate & 0x8000u)) u.address += tops;
    u.num = num ? num : 256u;
    u.written = 0;
    u.byte_count = 0;
    UnpackFill();
    if (word_count) UnpackRun(data, word_count);

    // Preserve STMOD 2 (difference mode) row accumulation if this replay was in STMOD 2;
    // otherwise restore the live stream state.
    const bool keep_row = (stmod == 2);
    cycle_length_ = saved_cl;
    write_length_ = saved_wl;
    mode = saved_mod;
    mask = saved_mask;
    tops = saved_tops;
    if (!keep_row) std::memcpy(row, saved_row, sizeof row);
    std::memcpy(col, saved_col, sizeof col);
}

void VifStream::Start(std::uint32_t pc) {
    if (VifProfileEnabled() && vu) {
        VifSegmenterState& seg = Segmenter();
        vif_native_detail::RecordSegmentProfile(*vu, pc & std::uint32_t(vu->micro.size() - 1) & ~7u,
                                                seg.profile_unpacks, seg.profile_words);
        seg.profile_unpacks = 0;
        seg.profile_words = 0;
    }
    if (allow_native_bypass && vu && VifNativeEnabled()) {
        const int handle = ResolveNativeHandle();
        if (handle >= 0) {
            VifSegmenterState& seg = Segmenter();
            VifSegment& out = seg.segment;
            out.pc = pc & std::uint32_t(vu->micro.size() - 1) & ~7u;
            out.top = double_buffered ? tops : top;
            out.itop = itops;
            out.unpacks.clear();
            out.unpacks.reserve(seg.pending.size());
            for (const VifSegmenterState::PendingUnpack& p : seg.pending) {
                const std::uint32_t* data =
                    p.direct_ptr ? p.direct_ptr : (p.collected ? seg.staging.data() + p.staging_offset : nullptr);
                out.unpacks.push_back(VifUnpackSpan{p.info, data});
            }
            auto replay = [&] { FlushDeferred(); };
            if (vif_native_detail::DispatchSegment(handle, out, *this, *vu, pc, replay)) {
                seg.pending.clear();
                seg.staging.clear();
                has_deferred_ = false;
                collecting_deferred_ = false;
                return;
            }
            // Declined: replay any deferred UNPACKs into VU data memory and fall through.
            FlushDeferred();
        } else if (has_deferred_) {
            FlushDeferred();
        }
    } else if (has_deferred_) {
        FlushDeferred();
    }
    AdvanceBuffers();
    if (!vu) return;
    vu->Run(pc);
    end_pc_ = vu->resume;
}

bool VifStream::BeginUnpackCommand(std::uint32_t word) {
    const std::uint32_t command = (word >> 24) & 0x7Fu;
    const std::uint32_t num = (word >> 16) & 0xFFu;
    const std::uint32_t immediate = word & 0xFFFFu;
    const std::uint32_t format = command & 0xFu;
    const std::uint32_t count_elems = num ? num : 256u;
    const std::uint32_t words_needed = UnpackWords(format, count_elems);
    if (!(immediate & 0x8000u) && (immediate & 0x3FFu) == 0) g_vu_thing_kind = words_needed;

    if (VifProfileEnabled()) {
        vif_native_detail::RecordUnpackProfile(format, count_elems, words_needed);
        VifSegmenterState& seg = Segmenter();
        ++seg.profile_unpacks;
        seg.profile_words += words_needed;
    }

    if (allow_native_bypass && vu && VifNativeEnabled() && mode != 2 && words_needed > 0) {
        const int handle = ResolveNativeHandle();
        if (handle >= 0) {
            VifUnpackInfo info;
            info.command_word = word;
            info.format = format;
            info.num = count_elems;
            info.word_count = words_needed;
            info.masked = (command & 0x10u) != 0;
            info.unsigned_ = (immediate & 0x4000u) != 0;
            info.flg = (immediate & 0x8000u) != 0;
            info.address = (immediate & 0x3FFu) + ((double_buffered && info.flg) ? tops : 0u);
            info.cl = cycle_length_;
            info.wl = write_length_;
            info.mode = mode;
            info.mask = mask;
            std::memcpy(info.row, row, sizeof row);
            std::memcpy(info.col, col, sizeof col);
            info.tops = tops;
            if (vif_native_detail::ShouldDefer(handle, info)) {
                VifSegmenterState& seg = Segmenter();
                seg.pending.push_back(VifSegmenterState::PendingUnpack{info, nullptr, 0, 0});
                pending_ = words_needed;
                data_ = Data::Unpack;
                collecting_deferred_ = true;
                has_deferred_ = true;
                return true;
            }
        }
    }

    Unpack& u = unpack_;
    u.format = format;
    u.masked = (command & 0x10u) != 0;
    u.unsigned_ = (immediate & 0x4000u) != 0;
    u.address = immediate & 0x3FFu;
    if (double_buffered && (immediate & 0x8000u)) u.address += tops;
    u.num = count_elems;
    u.written = 0;
    u.byte_count = 0;
    pending_ = words_needed;
    data_ = Data::Unpack;
    collecting_deferred_ = false;
    UnpackFill();
    return true;
}

void VifStream::Words(const std::uint32_t* words, std::uint32_t count, std::uint32_t from) {
    for (std::uint32_t i = 0; i < count;) {
        if (pending_) {
            if (data_ == Data::Unpack) {
                const std::uint32_t run = std::min(pending_, count - i);
                pending_ -= run;
                data_words_ += run;
                data_index_ += run;
                if (collecting_deferred_) {
                    VifSegmenterState& seg = *segmenter_;
                    VifSegmenterState::PendingUnpack& cur = seg.pending.back();
                    if (cur.collected == 0 && run == cur.info.word_count) {
                        // Zero-copy intra-run span: points directly into DMA buffer.
                        cur.direct_ptr = words + i;
                        cur.collected = run;
                    } else {
                        if (cur.collected == 0) cur.staging_offset = seg.staging.size();
                        seg.staging.insert(seg.staging.end(), words + i, words + i + run);
                        cur.collected += run;
                    }
                    if (pending_ == 0) collecting_deferred_ = false;
                } else {
                    g_dma_source = from + 4 * i;
                    UnpackRun(words + i, run);
                }
                i += run;
                continue;
            }
            // Microcode a run at a time: Burnout 3 sends its programs again every
            // frame (a word at a time through Word, each compared alone, was a
            // sixth of the VIF1 worker's own time at 144 pictures a second).
            if (data_ == Data::Mpg && vu) {
                const std::uint32_t run = std::min(pending_, count - i);
                const std::size_t size = vu->micro.size();
                const std::size_t at = (mpg_address_ + 4 * std::size_t(data_index_)) & (size - 1);
                const std::size_t first = std::min<std::size_t>(std::size_t(run) * 4, size - at);
                bool changed = std::memcmp(vu->micro.data() + at, words + i, first) != 0;
                if (changed) {
                    if (has_deferred_) FlushDeferred();
                    std::memcpy(vu->micro.data() + at, words + i, first);
                }
                if (first < std::size_t(run) * 4) {        // wrapped past the end of micro memory
                    const std::uint8_t* rest = reinterpret_cast<const std::uint8_t*>(words + i) + first;
                    if (std::memcmp(vu->micro.data(), rest, std::size_t(run) * 4 - first) != 0) {
                        if (has_deferred_) FlushDeferred();
                        std::memcpy(vu->micro.data(), rest, std::size_t(run) * 4 - first);
                        changed = true;
                    }
                }
                if (changed) vu->MicroWritten();
                pending_ -= run;
                data_words_ += run;
                data_index_ += run;
                i += run;
                continue;
            }
            if (data_ == Data::Direct && on_direct_block) {
                const std::uint32_t run = std::min(pending_, count - i);
                pending_ -= run;
                data_words_ += run;
                data_index_ += run;
                on_direct_block(words + i, run, from + 4 * i);
                i += run;
                continue;
            }
            g_dma_source = from + 4 * i;
            Word(words[i++]);
            continue;
        }
        // Fast inline NOP run skipping: PS2 DMA chains pad heavily with NOPs to
        // 128-bit boundaries (often 1-3 NOPs per tag/command).
        if ((words[i] & 0x7F000000u) == 0u) {
            std::uint32_t n = 1;
            while (i + n < count && (words[i + n] & 0x7F000000u) == 0u) ++n;
            commands_ += n;
            by_command_[0] += n;
            i += n;
            continue;
        }
        // Fast inline STMASK/STROW/STCOL when their data lies in this run.
        const std::uint32_t w = words[i];
        const std::uint32_t cmd = (w >> 24) & 0x7Fu;
        if (cmd == 0x20u && i + 2 <= count) {
            ++commands_;
            ++by_command_[0x20u];
            mask = words[i + 1];
            data_words_ += 1;
            i += 2;
            continue;
        }
        if ((cmd == 0x30u || cmd == 0x31u) && i + 5 <= count) {
            ++commands_;
            ++by_command_[cmd];
            std::memcpy(cmd == 0x30u ? row : col, words + i + 1, 16);
            data_words_ += 4;
            i += 5;
            continue;
        }
        g_dma_source = from + 4 * i;
        Word(words[i++]);
    }
    if (has_deferred_) MaterializeDeferred();
}

void VifStream::Word(std::uint32_t word) {
    if (pending_) {
        --pending_;
        ++data_words_;
        const std::uint32_t index = data_index_++;
        switch (data_) {
            case Data::Direct: if (on_direct) on_direct(word); break;
            case Data::Mpg:
                if (vu) {
                    const std::size_t at = (mpg_address_ + 4 * index) & (vu->micro.size() - 1);
                    // Games upload the same microcode again and again (Burnout 3
                    // every frame): only a word that changes makes the compiled
                    // programs be compared again.
                    if (std::memcmp(vu->micro.data() + at, &word, 4) != 0) {
                        if (has_deferred_) FlushDeferred();
                        std::memcpy(vu->micro.data() + at, &word, 4);
                        vu->MicroWritten();
                    }
                }
                break;
            case Data::Unpack:
                if (collecting_deferred_) {
                    VifSegmenterState& seg = *segmenter_;
                    VifSegmenterState::PendingUnpack& cur = seg.pending.back();
                    if (cur.collected == 0) cur.staging_offset = seg.staging.size();
                    seg.staging.push_back(word);
                    ++cur.collected;
                    if (pending_ == 0) collecting_deferred_ = false;
                } else {
                    UnpackData(word);
                }
                break;
            case Data::Mask: mask = word; break;
            case Data::Row: row[index & 3] = word; break;
            case Data::Col: col[index & 3] = word; break;
            default: break;
        }
        return;
    }
    data_ = Data::None;
    data_index_ = 0;
    ++commands_;
    const std::uint32_t command = (word >> 24) & 0x7F;
    ++by_command_[command];
    const std::uint32_t num = (word >> 16) & 0xFF;
    const std::uint32_t immediate = word & 0xFFFF;
    if (command >= 0x60) {
        BeginUnpackCommand(word);
        return;
    }
    switch (command) {
        case 0x01:                                          // STCYCL
            cycle_length_ = immediate & 0xFF;
            write_length_ = immediate >> 8;
            break;
        case 0x02:                                          // OFFSET
            offset = immediate & 0x3FF;
            dbf = 0;
            tops = base;
            break;
        case 0x03: base = immediate & 0x3FF; break;         // BASE
        case 0x04: itops = immediate & 0x3FF; break;        // ITOP
        case 0x05: mode = immediate & 3; break;             // STMOD
        case 0x06:                                          // MSKPATH3
            if (on_mask_path3) on_mask_path3((immediate & 0x8000) != 0);
            break;
        case 0x14: case 0x15: Start(immediate * 8); break;  // MSCAL, MSCALF
        case 0x17: Start(end_pc_); break;                   // MSCNT
        case 0x20: pending_ = 1; data_ = Data::Mask; break; // STMASK
        case 0x30: pending_ = 4; data_ = Data::Row; break;  // STROW
        case 0x31: pending_ = 4; data_ = Data::Col; break;  // STCOL
        case 0x4A:                                          // MPG
            pending_ = (num ? num : 256) * 2;
            mpg_address_ = immediate * 8;
            data_ = Data::Mpg;
            break;
        case 0x50: case 0x51:                               // DIRECT, DIRECTHL
            pending_ = (immediate ? immediate : 0x10000) * 4;
            data_ = Data::Direct;
            break;
        case 0x13:                                          // FLUSHA: nothing waits here either
            if (on_trace) on_trace("FLUSHA");
            break;
        default: break;                                     // NOP, MARK, FLUSH*: nothing waits
    }
}

std::string VifStream::Summary() const {
    static const std::pair<std::uint32_t, const char*> kNames[] = {
        {0x00, "NOP"}, {0x01, "STCYCL"}, {0x02, "OFFSET"}, {0x03, "BASE"}, {0x04, "ITOP"},
        {0x05, "STMOD"}, {0x06, "MSKPATH3"}, {0x07, "MARK"}, {0x10, "FLUSHE"}, {0x11, "FLUSH"},
        {0x13, "FLUSHA"}, {0x14, "MSCAL"}, {0x15, "MSCALF"}, {0x17, "MSCNT"}, {0x20, "STMASK"},
        {0x30, "STROW"}, {0x31, "STCOL"}, {0x4A, "MPG"}, {0x50, "DIRECT"}, {0x51, "DIRECTHL"}};
    std::string out;
    std::uint64_t unpacks = 0;
    for (std::uint32_t c = 0x60; c < 0x80; ++c) unpacks += by_command_[c];
    for (const auto& [code, name] : kNames)
        if (by_command_[code]) out += std::string(" ") + name + " " + std::to_string(by_command_[code]);
    if (unpacks) out += " UNPACK " + std::to_string(unpacks);
    if (vu) out += "; VU: " + std::to_string(vu->pairs()) + " instruction pairs (" +
                   std::to_string(vu->compiled_pairs()) + " AOT, " + std::to_string(vu->jit_pairs()) +
                   " JIT: " + std::to_string(vu->compiled_entries()) + " entered, " +
                   std::to_string(vu->compiled_stale()) + " stale, " +
                   std::to_string(vu->compiled_checked() >> 20) + " MB checked), " + std::to_string(vu->kicks()) +
                   " XGKICKs";
    if (vu) {
        out += "; started at";
        for (const auto& [pc, n] : vu->starts()) {
            char text[32];
            std::snprintf(text, sizeof text, " 0x%X x%llu", unsigned(pc), static_cast<unsigned long long>(n));
            out += text;
        }
    }
    return out;
}

VifStream& Vif1() {
    static VifStream stream;
    stream.allow_native_bypass = true;
    return stream;
}

VifStream& Vif0() {
    static VifStream stream;
    return stream;
}

}  // namespace ps2host
