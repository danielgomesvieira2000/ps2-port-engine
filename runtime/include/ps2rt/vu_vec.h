/*
 * VU0's arithmetic as vectors, for decompiled source: what a game's matrix
 * library did in macro mode (COP2), written as the maths it is and compiled to
 * the host's SIMD - with the same bits. SSE on x86-64, NEON through sse2neon
 * on arm64, and plain C++ (vu_math.h's model, a lane at a time) where there is
 * neither; engine/ps2decomp/vu0.py documents the arithmetic.
 *
 *     vu::Mode vu0;                                 // VU rounding, for this block
 *     const vu::Vec v = vu::LoadVec(a);
 *     vu::StoreVec(out, m0 * v.x() + m1 * v.y() + m2 * v.z());
 *
 * What is VU0's and not the host's:
 *  - no infinities or NaNs: an exponent of 255 is taken as the largest finite
 *    number, denormals as zero, and results saturate the same way;
 *  - results are rounded toward zero (Mode sets it, and puts the EE's back);
 *  - a product is rounded before it is added (MADD is not a fused one);
 *  - a zero divisor or root gives the largest number, signed.
 *
 * Two types keep that cheap. `Bits` is four words as memory or a register has
 * them, moved without change. `Vec` is four numbers the arithmetic can take:
 * made of Bits by cleaning them, or by arithmetic, which leaves them clean.
 * MULA.x / MADDA.y / MADD.z chains are written m0 * x + m1 * y + m2 * z: C++
 * groups them as the accumulator did, left to right.
 */

#ifndef PS2RT_VU_VEC_H
#define PS2RT_VU_VEC_H

#include <cmath>

#include "ps2rt/decomp.h"
#include "ps2rt/vu_math.h"

/* PS2RT_VU_VEC_PLAIN: the plain C++ on any processor, to check it. */
#if PS2RT_VU_SSE && !defined(PS2RT_VU_VEC_PLAIN)
#define PS2RT_VU_VEC_SSE 1
#else
#define PS2RT_VU_VEC_SSE 0
#endif

namespace vu {

using lifted::kMax;
using lifted::kOne;
using lifted::kSign;

/* VU0's rounding (toward zero, denormals flushed) while it lives. Every use of
   Vec, Div, Sqrt and Rsqrt is inside one. */
using Mode = lifted::MacroRun;

/* In the port, Mode has the processor flush denormals and round toward zero,
   so a sum or a product needs no cleaning (LanesSse's `Daz`). The check
   against the interpreter runs with the host's rounding (kMacroNearest), where
   it does. */
#ifdef PS2RT_DECOMP_VERIFY
inline constexpr bool kFlushed = false;
#else
inline constexpr bool kFlushed = true;
#endif

#if PS2RT_VU_VEC_SSE

using Lanes = __m128i;

PS2RT_VU_INLINE Lanes LoadLanes(const void* p) { return _mm_loadu_si128(static_cast<const __m128i*>(p)); }
PS2RT_VU_INLINE void StoreLanes(void* p, Lanes v) { _mm_storeu_si128(static_cast<__m128i*>(p), v); }
PS2RT_VU_INLINE Lanes SetLanes(u32 x, u32 y, u32 z, u32 w) { return _mm_set_epi32(int(w), int(z), int(y), int(x)); }
PS2RT_VU_INLINE Lanes CleanedLanes(Lanes v) { return kFlushed ? lifted::ClampLanes(v) : lifted::CleanLanes(v); }
template <int Op>
PS2RT_VU_INLINE Lanes Arithmetic(Lanes a, Lanes b) { return lifted::LanesSse<Op, 7, kFlushed>(a, b, a); }
template <int X, int Y, int Z, int W>
PS2RT_VU_INLINE Lanes Shuffle(Lanes v) { return _mm_shuffle_epi32(v, _MM_SHUFFLE(W, Z, Y, X)); }
/* `Fields`: 8 x, 4 y, 2 z, 1 w, as an instruction's dest has them. */
template <int Fields>
PS2RT_VU_INLINE Lanes Merge(Lanes base, Lanes over) {
    const __m128i mask = _mm_set_epi32(-(Fields & 1), -((Fields >> 1) & 1), -((Fields >> 2) & 1), -((Fields >> 3) & 1));
    return _mm_or_si128(_mm_andnot_si128(mask, base), _mm_and_si128(mask, over));
}

#else

struct Lanes { u32 lane[4]; };

inline Lanes LoadLanes(const void* p) { Lanes v; std::memcpy(v.lane, p, 16); return v; }
inline void StoreLanes(void* p, const Lanes& v) { std::memcpy(p, v.lane, 16); }
inline Lanes SetLanes(u32 x, u32 y, u32 z, u32 w) { return {{x, y, z, w}}; }
inline Lanes CleanedLanes(const Lanes& v) {
    return {{lifted::Clean(v.lane[0]), lifted::Clean(v.lane[1]), lifted::Clean(v.lane[2]), lifted::Clean(v.lane[3])}};
}
template <int Op>
inline Lanes Arithmetic(const Lanes& a, const Lanes& b) {
    Lanes out;
    for (int i = 0; i < 4; ++i) out.lane[i] = lifted::BinaryOf<Op>(a.lane[i], b.lane[i], 0);
    return out;
}
template <int X, int Y, int Z, int W>
inline Lanes Shuffle(const Lanes& v) { return {{v.lane[X], v.lane[Y], v.lane[Z], v.lane[W]}}; }
template <int Fields>
inline Lanes Merge(const Lanes& base, const Lanes& over) {
    Lanes out;
    for (int i = 0; i < 4; ++i) out.lane[i] = (Fields & (8 >> i)) ? over.lane[i] : base.lane[i];
    return out;
}

#endif

inline constexpr int kX = 8, kY = 4, kZ = 2, kW = 1, kXYZ = 14;

/* A value from outside a Mode's block, held back until the block's rounding is
   set: a compiler sees no tie between the arithmetic and the control register,
   and may do the one before the other when the operand is already in a
   register. (clang did: a denormal kept its bits, seen 2026-12-22. Operands
   loaded in the block, and results stored in it, it leaves in order.) */
PS2RT_VU_INLINE Lanes Ordered(Lanes v) {
#if PS2RT_VU_VEC_SSE && (defined(__clang__) || defined(__GNUC__))
#if defined(__aarch64__)
    __asm__ volatile("" : "+w"(v));
#else
    __asm__ volatile("" : "+x"(v));
#endif
#endif
    return v;
}

/* Four words as they are. */
struct Bits {
    Lanes v;
    Bits() = default;
    PS2RT_VU_INLINE explicit Bits(Lanes lanes) : v(lanes) {}
    PS2RT_VU_INLINE Bits(u32 x, u32 y, u32 z, u32 w) : v(SetLanes(x, y, z, w)) {}
};

/* Four numbers, clean. */
struct Vec {
    Lanes v;
    Vec() = default;
    PS2RT_VU_INLINE Vec(const Bits& raw) : v(CleanedLanes(Ordered(raw.v))) {}
    /* All four one number (a lane of a register, broadcast). */
    PS2RT_VU_INLINE static Vec All(u32 bits) { return Vec(Bits(bits, bits, bits, bits)); }
    PS2RT_VU_INLINE static Vec Known(Lanes clean) { Vec out; out.v = clean; return out; }
    PS2RT_VU_INLINE static Vec Zero() { return Known(SetLanes(0, 0, 0, 0)); }
    PS2RT_VU_INLINE static Vec One() { return Known(SetLanes(kOne, kOne, kOne, kOne)); }

    PS2RT_VU_INLINE Bits raw() const { return Bits(v); }

    PS2RT_VU_INLINE Vec x() const { return Known(Shuffle<0, 0, 0, 0>(v)); }
    PS2RT_VU_INLINE Vec y() const { return Known(Shuffle<1, 1, 1, 1>(v)); }
    PS2RT_VU_INLINE Vec z() const { return Known(Shuffle<2, 2, 2, 2>(v)); }
    PS2RT_VU_INLINE Vec w() const { return Known(Shuffle<3, 3, 3, 3>(v)); }

    /* The x lane as a register or a word of memory has it. Through memory on
       purpose: a value that leaves a Mode's block is computed inside it. */
    PS2RT_VU_INLINE u32 bits() const {
        volatile u32 held;
#if PS2RT_VU_VEC_SSE
        held = u32(_mm_cvtsi128_si32(v));
#else
        held = v.lane[0];
#endif
        return held;
    }
    PS2RT_VU_INLINE decomp::Float number() const { return decomp::Float::Bits(bits()); }

    friend PS2RT_VU_INLINE Vec operator+(Vec a, Vec b) { return Known(Arithmetic<lifted::kAdd>(a.v, b.v)); }
    friend PS2RT_VU_INLINE Vec operator-(Vec a, Vec b) { return Known(Arithmetic<lifted::kSub>(a.v, b.v)); }
    friend PS2RT_VU_INLINE Vec operator*(Vec a, Vec b) { return Known(Arithmetic<lifted::kMul>(a.v, b.v)); }
};

/* `over` in the named fields, `base` in the others: an instruction's dest. */
template <int Fields>
PS2RT_VU_INLINE Bits With(const Bits& base, const Vec& over) { return Bits(Merge<Fields>(base.v, over.v)); }
template <int Fields>
PS2RT_VU_INLINE Vec With(const Vec& base, const Vec& over) { return Vec::Known(Merge<Fields>(base.v, over.v)); }

/* The smaller, lane by lane. MINI orders bit patterns and returns one of the
   two as it is, uncleaned. */
PS2RT_VU_INLINE Bits Min(const Bits& a, const Bits& b) { return Bits(Arithmetic<lifted::kMini>(a.v, b.v)); }

/* 0 + v, what a register-to-register move through VADD is: a zero of either
   sign (or a denormal) becomes +0. And 0 - v. Not written as sums: MSVC folds
   an _mm_add_ps with a zero away, and -0 stays (seen 2026-12-22). */
#if PS2RT_VU_VEC_SSE
PS2RT_VU_INLINE Vec Copied(Vec v) {
    return Vec::Known(_mm_and_si128(v.v, _mm_castps_si128(_mm_cmpneq_ps(_mm_castsi128_ps(v.v), _mm_setzero_ps()))));
}
PS2RT_VU_INLINE Vec Negated(Vec v) { return Copied(Vec::Known(_mm_xor_si128(v.v, _mm_set1_epi32(int(kSign))))); }
#else
inline Vec Copied(const Vec& v) {
    Vec out;
    for (int i = 0; i < 4; ++i) out.v.lane[i] = (v.v.lane[i] & 0x7F800000u) ? v.v.lane[i] : 0;
    return out;
}
inline Vec Negated(const Vec& v) {
    Vec out = Copied(v);
    for (int i = 0; i < 4; ++i) if (out.v.lane[i]) out.v.lane[i] ^= kSign;
    return out;
}
#endif

/* ---- the divider: one number, a double's steps as the model has them ------- */

PS2RT_VU_INLINE Vec Reciprocal(Vec x) {
    const u32 d = x.bits();
    return Vec::All(lifted::Value(d) == 0.0 ? (d & kSign) | kMax : lifted::Result(1.0 / lifted::Value(d)));
}
PS2RT_VU_INLINE Vec Sqrt(Vec x) {
    return Vec::All(lifted::Result(std::sqrt(std::fabs(lifted::Value(x.bits())))));
}
/* 1 / sqrt(|x|). */
PS2RT_VU_INLINE Vec ReciprocalSqrt(Vec x) {
    const double root = std::sqrt(std::fabs(lifted::Value(x.bits())));
    return Vec::All(root == 0.0 ? kMax : lifted::Result(1.0 / root));
}

/* ---- the usual ------------------------------------------------------------- */

/* x + y + z of a vector, in each lane. */
PS2RT_VU_INLINE Vec SumXYZ(Vec v) { return v.x() + v.y() + v.z(); }
PS2RT_VU_INLINE Vec Dot(Vec a, Vec b) { return SumXYZ(a * b); }
PS2RT_VU_INLINE Vec Normalized(Vec v) { return v * ReciprocalSqrt(Dot(v, v)); }
/* OPMULA and OPMSUB: x, y and z; w is 0. */
PS2RT_VU_INLINE Vec Cross(Vec a, Vec b) {
    const Vec left = Vec::Known(Shuffle<1, 2, 0, 3>(a.v)) * Vec::Known(Shuffle<2, 0, 1, 3>(b.v));
    const Vec right = Vec::Known(Shuffle<1, 2, 0, 3>(b.v)) * Vec::Known(Shuffle<2, 0, 1, 3>(a.v));
    return left - right;
}

/* ---- guest memory: LQC2 and SQC2, which drop an address's low four bits ---- */

PS2RT_VU_INLINE Bits LoadBits(u32 address) {
    const u32 at = address & ~0xFu;
    if (const u8* p = generated::RamPointer(at, 16)) return Bits(LoadLanes(p));
    return Bits(decomp::Load<u32>(at), decomp::Load<u32>(at + 4), decomp::Load<u32>(at + 8), decomp::Load<u32>(at + 12));
}
PS2RT_VU_INLINE Vec LoadVec(u32 address) { return LoadBits(address); }
PS2RT_VU_INLINE void StoreLanesAt(u32 address, const Lanes& v) {
    const u32 at = address & ~0xFu;
    if (!generated::ram_watched)
        if (u8* p = generated::RamPointer(at, 16)) { StoreLanes(p, v); return; }
    u32 words[4];
    StoreLanes(words, v);
    for (u32 i = 0; i < 4; ++i) decomp::Store(at + 4 * i, words[i]);
}
PS2RT_VU_INLINE void StoreVec(u32 address, const Bits& v) { StoreLanesAt(address, v.v); }
PS2RT_VU_INLINE void StoreVec(u32 address, const Vec& v) { StoreLanesAt(address, v.v); }

/* Three floats anywhere (a game's vector of 12 bytes); `w` is the fourth lane. */
PS2RT_VU_INLINE Bits LoadThree(u32 address, u32 w = 0) {
    return Bits(decomp::Load<u32>(address), decomp::Load<u32>(address + 4), decomp::Load<u32>(address + 8), w);
}
PS2RT_VU_INLINE void StoreThree(u32 address, const Vec& v) {
    u32 words[4];
    StoreLanes(words, v.v);
    for (u32 i = 0; i < 3; ++i) decomp::Store(address + 4 * i, words[i]);
}

/* A register's w as the original left it, for the few functions that store one
   they did not set (`c` holds VU0's registers between lifted functions). */
PS2RT_VU_INLINE void LeaveW(lifted::Context& c, int reg, const Bits& v) {
#if PS2RT_VU_VEC_SSE
    c.vf[reg][3] = u32(_mm_cvtsi128_si32(Shuffle<3, 3, 3, 3>(v.v)));
#else
    c.vf[reg][3] = v.v.lane[3];
#endif
}

/* A matrix: four rows of four, a vector a row (a transform's three axes and
   its place). */
struct Matrix {
    Vec row[4];
    /* v * M: v.x of the first row, v.y of the second ... */
    PS2RT_VU_INLINE Vec Rotate(Vec v) const { return row[0] * v.x() + row[1] * v.y() + row[2] * v.z(); }
    PS2RT_VU_INLINE Vec Transform(Vec v) const { return Rotate(v) + row[3] * v.w(); }
};
PS2RT_VU_INLINE Matrix LoadMatrix(u32 address) {
    return {{LoadVec(address), LoadVec(address + 0x10), LoadVec(address + 0x20), LoadVec(address + 0x30)}};
}
PS2RT_VU_INLINE void StoreMatrix(u32 address, const Matrix& m) {
    for (u32 i = 0; i < 4; ++i) StoreVec(address + 0x10 * i, m.row[i]);
}

}  // namespace vu

#endif /* PS2RT_VU_VEC_H */
