/*
 * Shared ISO/IEC 13818-2 (MPEG-2) / ISO/IEC 11172-2 (MPEG-1) VLC lookup tables,
 * scan orders, quantizer scale tables, and default quantizer matrices.
 *
 * Used by both the emulated PS2 IPU (ipu.cpp) and the native MPEG-2 video
 * decoder (mpeg2_decoder.cpp) so both share a single clean-room source of truth.
 */

#ifndef PS2HOST_MPEG2_TABLES_H
#define PS2HOST_MPEG2_TABLES_H

#include <cstddef>
#include <vector>

#include "ps2rt/types.h"

namespace ps2host {
namespace mpeg2 {

struct Vlc {
    u16 code;
    u8 length;
    s32 value;
};
constexpr s32 kEscape = -1, kEndOfBlock = -2;

#include "ipu_tables.inc"

// A VLC table as a lookup on the next 16 bits: the length (0: no such
// code) and the value.
struct Lookup {
    std::vector<u8> length;
    std::vector<s32> value;
};

template <std::size_t N>
inline Lookup Build(const Vlc (&codes)[N]) {
    Lookup t{std::vector<u8>(65536, 0), std::vector<s32>(65536, 0)};
    for (const Vlc& v : codes) {
        const u32 first = u32(v.code) << (16 - v.length), count = 1u << (16 - v.length);
        for (u32 i = 0; i < count; ++i) {
            t.length[first + i] = v.length;
            t.value[first + i] = v.value;
        }
    }
    return t;
}

inline const Lookup& DcLuminance() { static const Lookup t = Build(kDcLuminance); return t; }
inline const Lookup& DcChrominance() { static const Lookup t = Build(kDcChrominance); return t; }
inline const Lookup& AddressIncrement() { static const Lookup t = Build(kAddressIncrement); return t; }
inline const Lookup& BlockPattern() { static const Lookup t = Build(kBlockPattern); return t; }
inline const Lookup& MotionCode() { static const Lookup t = Build(kMotionCode); return t; }
inline const Lookup& CoefficientsB14() { static const Lookup t = Build(kCoefficientsB14); return t; }
inline const Lookup& CoefficientsB15() { static const Lookup t = Build(kCoefficientsB15); return t; }

// B.2-B.4 macroblock_type, by picture type (1 I, 2 P, 3 B, 4 D): value =
// quant 0x10 | motion_forward 8 | motion_backward 4 | pattern 2 | intra 1.
constexpr Vlc kTypeI[] = {{0x1, 1, 0x01}, {0x1, 2, 0x11}};
constexpr Vlc kTypeP[] = {{0x1, 1, 0x0A}, {0x1, 2, 0x02}, {0x1, 3, 0x08}, {0x3, 5, 0x01},
                          {0x2, 5, 0x1A}, {0x1, 5, 0x12}, {0x1, 6, 0x11}};
constexpr Vlc kTypeB[] = {{0x2, 2, 0x0C}, {0x3, 2, 0x0E}, {0x2, 3, 0x04}, {0x3, 3, 0x06},
                          {0x2, 4, 0x08}, {0x3, 4, 0x0A}, {0x3, 5, 0x01}, {0x2, 5, 0x1E},
                          {0x3, 6, 0x1A}, {0x2, 6, 0x16}, {0x1, 6, 0x11}};
constexpr Vlc kTypeD[] = {{0x1, 1, 0x01}};

inline const Lookup& MacroblockType(u32 picture) {
    static const Lookup i = Build(kTypeI), p = Build(kTypeP), b = Build(kTypeB), d = Build(kTypeD);
    return picture == 2 ? p : picture == 3 ? b : picture == 4 ? d : i;
}

// Coefficient order: the zig-zag scan and MPEG-2's alternate scan, as the
// position in the block (row * 8 + column) of each coefficient in turn.
constexpr u8 kZigZag[64] = {0,  1,  8,  16, 9,  2,  3,  10, 17, 24, 32, 25, 18, 11, 4,  5,
                            12, 19, 26, 33, 40, 48, 41, 34, 27, 20, 13, 6,  7,  14, 21, 28,
                            35, 42, 49, 56, 57, 50, 43, 36, 29, 22, 15, 23, 30, 37, 44, 51,
                            58, 59, 52, 45, 38, 31, 39, 46, 53, 60, 61, 54, 47, 55, 62, 63};
constexpr u8 kAlternate[64] = {0,  8,  16, 24, 1,  9,  2,  10, 17, 25, 32, 40, 48, 56, 57, 49,
                               41, 33, 26, 18, 3,  11, 4,  12, 19, 27, 34, 42, 50, 58, 35, 43,
                               51, 59, 20, 28, 5,  13, 6,  14, 21, 29, 36, 44, 52, 60, 37, 45,
                               53, 61, 22, 30, 7,  15, 23, 31, 38, 46, 54, 62, 39, 47, 55, 63};

// quantiser_scale_code to quantiser_scale, q_scale_type 1 (table 7-6).
constexpr u8 kNonLinearScale[32] = {0,  1,  2,  3,  4,  5,  6,  7,  8,  10, 12, 14, 16, 18,  20,  22,
                                    24, 28, 32, 36, 40, 44, 48, 52, 56, 64, 72, 80, 88, 96, 104, 112};

// Default ISO/IEC 13818-2 intra quantiser matrix in zig-zag scan order
// (matching transmitted order; index i corresponds to kZigZag[i]).
constexpr u8 kDefaultIntraQuantZigZag[64] = {
    8,  16, 16, 19, 16, 19, 22, 22, 22, 22, 22, 22, 26, 24, 26, 27,
    27, 27, 26, 26, 26, 26, 27, 27, 27, 29, 29, 29, 34, 34, 34, 29,
    29, 29, 27, 27, 29, 29, 32, 32, 34, 34, 37, 38, 37, 35, 35, 34,
    35, 38, 38, 40, 40, 40, 48, 48, 46, 46, 56, 56, 58, 69, 69, 83,
};

// Default ISO/IEC 13818-2 intra quantiser matrix in natural raster order (row * 8 + col).
constexpr u8 kDefaultIntraQuantNatural[64] = {
    8,  16, 19, 22, 26, 27, 29, 34,
    16, 16, 22, 24, 27, 29, 34, 37,
    19, 22, 26, 27, 29, 34, 34, 38,
    22, 22, 26, 27, 29, 34, 37, 40,
    22, 26, 27, 29, 32, 35, 40, 48,
    26, 27, 29, 32, 35, 40, 48, 58,
    26, 27, 29, 34, 38, 46, 56, 69,
    27, 29, 35, 38, 46, 56, 69, 83,
};

// ISO/IEC 13818-2 table 6-4 frame_rate_code -> frame rate in Hz.
constexpr double kFrameRates[16] = {
    0.0,
    24000.0 / 1001.0,  // 1: 23.976
    24.0,              // 2: 24
    25.0,              // 3: 25
    30000.0 / 1001.0,  // 4: 29.97 (NTSC PS2 FMVs)
    30.0,              // 5: 30
    50.0,              // 6: 50
    60000.0 / 1001.0,  // 7: 59.94
    60.0,              // 8: 60
    0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
};

}  // namespace mpeg2
}  // namespace ps2host

#endif  /* PS2HOST_MPEG2_TABLES_H */
