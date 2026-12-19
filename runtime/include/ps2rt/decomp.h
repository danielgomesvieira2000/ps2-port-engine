/*
 * Decompiled functions: the game's code as readable C++, over guest memory.
 *
 * A lifted function (lifted.h) is a statement per instruction over the register
 * context: complete, and verified, but not source. A decompiled function is
 * written by a person from the same machine code - named, typed, with the
 * control flow a programmer wrote - and replaces the lifted one at its address
 * once engine/tools/decomp.py has checked it against the original (in the
 * interpreter) and against the lifted form (natively, on thousands of random
 * inputs), at the calling convention: its result, the registers a caller keeps,
 * the memory it writes and the calls it makes with their arguments.
 *
 * Game data stays in guest memory at its PS2 addresses, as the rest of the game
 * expects it. A struct is a view: an address with one accessor per field,
 *
 *     struct SoundBank : View {
 *         using View::View;
 *         Field<u8>  state()     const { return at<u8>(0x00); }
 *         Field<s32> current()   const { return at<s32>(0x04); }
 *     };
 *     bank.state() = 2;  if (bank.current() < 0) ...
 *
 * and a call to anything else in the game goes through the dispatch table by
 * its guest address, so an override, another decompiled function or the lifted
 * code all answer it alike:
 *
 *     s32 id = Invoke(c, 0x00136AA0, path);         // its result in $v0
 *
 * (Invoke, not Call: lifted::Call, the dispatch itself, is found first for a
 * Context by argument-dependent lookup.)
 *
 * A file of decompiled functions ends each one with its entry, the shape the
 * port's dispatch calls and decomp.py verifies:
 *
 *     void D_00138F50(lifted::Context& c) {          // SoundBankStep
 *         Entry e(c);  SoundBankStep(c);
 *     }
 *     DECOMP(0x00138F50, D_00138F50, "SoundBankStep", void)
 *
 * The last argument of DECOMP is what the function returns - void, int (a
 * 32-bit value in $v0), int64 ($v0 whole), float ($f0) or pair ($v0 and $v1) -
 * which is what the verification compares.
 */

#ifndef PS2RT_DECOMP_H
#define PS2RT_DECOMP_H

#include <type_traits>

#include "ps2rt/lifted.h"

namespace decomp {

using lifted::Context;

/* ---- guest memory ------------------------------------------------------- */

template <class T> inline T Load(u32 a);
template <> inline s8  Load<s8>(u32 a)  { return s8(generated::ReadS8(a)); }
template <> inline u8  Load<u8>(u32 a)  { return u8(generated::ReadU8(a)); }
template <> inline s16 Load<s16>(u32 a) { return s16(generated::ReadS16(a)); }
template <> inline u16 Load<u16>(u32 a) { return u16(generated::ReadU16(a)); }
template <> inline s32 Load<s32>(u32 a) { return s32(generated::ReadS32(a)); }
template <> inline u32 Load<u32>(u32 a) { return u32(generated::ReadU32(a)); }
template <> inline s64 Load<s64>(u32 a) { return s64(generated::ReadU64(a)); }
template <> inline u64 Load<u64>(u32 a) { return generated::ReadU64(a); }

inline void Store(u32 a, s8 v)  { generated::Write8(a, u8(v)); }
inline void Store(u32 a, u8 v)  { generated::Write8(a, v); }
inline void Store(u32 a, s16 v) { generated::Write16(a, u16(v)); }
inline void Store(u32 a, u16 v) { generated::Write16(a, v); }
inline void Store(u32 a, s32 v) { generated::Write32(a, u32(v)); }
inline void Store(u32 a, u32 v) { generated::Write32(a, v); }
inline void Store(u32 a, s64 v) { generated::Write64(a, u64(v)); }
inline void Store(u32 a, u64 v) { generated::Write64(a, v); }
/* A 64-bit value of the other 64-bit type: (unsigned) long long where u64 is
   unsigned long (Linux, macOS) - `u64(x) | 0x...ull` is one - stored whole. */
template <class T, std::enable_if_t<sizeof(T) == 8 && std::is_integral_v<T> && !std::is_same_v<T, u64> &&
                                        !std::is_same_v<T, s64>, int> = 0>
inline void Store(u32 a, T v) { generated::Write64(a, u64(v)); }

/* An lvalue in guest memory: reads and writes go to the address. */
template <class T>
struct Field {
    u32 address;
    operator T() const { return Load<T>(address); }
    T get() const { return Load<T>(address); }
    const Field& operator=(T v) const { Store(address, v); return *this; }
    const Field& operator=(const Field& other) const { Store(address, other.get()); return *this; }
    const Field& operator+=(T v) const { Store(address, T(get() + v)); return *this; }
    const Field& operator-=(T v) const { Store(address, T(get() - v)); return *this; }
    const Field& operator|=(T v) const { Store(address, T(get() | v)); return *this; }
    const Field& operator&=(T v) const { Store(address, T(get() & v)); return *this; }
    const Field& operator^=(T v) const { Store(address, T(get() ^ v)); return *this; }
    const Field& operator++() const { Store(address, T(get() + 1)); return *this; }
    const Field& operator--() const { Store(address, T(get() - 1)); return *this; }
};

/* A struct in guest memory: an address, and accessors its subclasses name. */
struct View {
    u32 address = 0;
    View() = default;
    View(u32 a) : address(a) {}
    template <class T> Field<T> at(u32 offset) const { return {address + offset}; }
    template <class T> Field<T> at(u32 offset, s32 index) const {
        return {address + offset + u32(index) * u32(sizeof(T))};
    }
    explicit operator bool() const { return address != 0; }
    bool operator==(const View& o) const { return address == o.address; }
    bool operator!=(const View& o) const { return address != o.address; }
};

/* A global at a fixed address. */
template <class T> inline Field<T> Global(u32 address) { return {address}; }

/* ---- floats, as the Emotion Engine computes them ------------------------ */

/* A single-precision value with the EE FPU's arithmetic (no infinities or
   NaNs, rounding toward zero): held as its bit pattern, like $f registers. */
struct Float {
    u32 bits = 0;
    Float() = default;
    static Float Bits(u32 b) { Float f; f.bits = b; return f; }
    Float(float value) : bits(generated::FloatBits(value)) {}
    friend Float operator+(Float a, Float b) { return Bits(generated::FloatAdd(a.bits, b.bits)); }
    friend Float operator-(Float a, Float b) { return Bits(generated::FloatSub(a.bits, b.bits)); }
    friend Float operator*(Float a, Float b) { return Bits(generated::FloatMul(a.bits, b.bits)); }
    friend Float operator/(Float a, Float b) { return Bits(generated::FloatDiv(a.bits, b.bits)); }
    Float operator-() const { return Bits(generated::FloatNeg(bits)); }
    friend bool operator<(Float a, Float b) { return generated::FloatValue(a.bits) < generated::FloatValue(b.bits); }
    friend bool operator<=(Float a, Float b) { return generated::FloatValue(a.bits) <= generated::FloatValue(b.bits); }
    friend bool operator>(Float a, Float b) { return b < a; }
    friend bool operator>=(Float a, Float b) { return b <= a; }
    friend bool operator==(Float a, Float b) { return generated::FloatValue(a.bits) == generated::FloatValue(b.bits); }
    friend bool operator!=(Float a, Float b) { return !(a == b); }
};
/* Conversions as cvt.s.w and cvt.w.s do them (toward zero, saturating). */
inline Float ToFloat(s32 value) { return Float::Bits(generated::FloatFromInt(u32(value))); }
inline s32 ToInt(Float value) { return s32(generated::IntFromFloat(value.bits)); }

template <> inline Float Load<Float>(u32 a) { return Float::Bits(u32(generated::ReadU32(a))); }
inline void Store(u32 a, Float v) { generated::Write32(a, v.bits); }

/* ---- calls --------------------------------------------------------------- */

namespace detail {
inline u64 Register(s8 v)  { return u64(s64(v)); }
inline u64 Register(u8 v)  { return u64(v); }
inline u64 Register(s16 v) { return u64(s64(v)); }
inline u64 Register(u16 v) { return u64(v); }
inline u64 Register(s32 v) { return u64(s64(v)); }
inline u64 Register(u32 v) { return lifted::Sx32(v); }
inline u64 Register(s64 v) { return u64(v); }
inline u64 Register(u64 v) { return v; }
inline u64 Register(const View& v) { return lifted::Sx32(v.address); }
template <class T> inline u64 Register(const Field<T>& f) { return Register(f.get()); }

/* Integer arguments in $a0-$a3, $t0-$t3; floats in $f12-$f19 (EABI). */
struct Placer {
    Context& c;
    int gpr = 0, fpr = 0;
    void put(Float f) { c.f[12 + fpr++] = f.bits; }
    template <class T> void put(const T& v) { c.r[4 + gpr++] = Register(v); }
    /* The argument-vector indices passed: bits 0-7 $a0-$t3, 8-15 $f12-$f19. */
    u32 passed() const { return ((1u << gpr) - 1) | (((1u << fpr) - 1) << 8); }
};

/* What a call passes, for decomp.py's native check (which defines it): there,
   a callee's stub reads exactly the arguments passed - and a call that passes
   fewer than its callee reads, not being variadic, is a difference. In the
   port, nothing. */
#ifdef PS2RT_DECOMP_NOTE
void NoteCall(u32 passed, bool variadic);
#else
inline void NoteCall(u32, bool) {}
#endif

template <class... A>
inline void Place(Context& c, bool variadic, const A&... args) {
    Placer p{c};
    (p.put(args), ...);
    NoteCall(p.passed(), variadic);
}
}  // namespace detail

/* Calls the guest function at `target` with these arguments; returns $v0's low
   32 bits. The context's other registers are as the callee leaves them. */
template <class... A>
inline s32 Invoke(Context& c, u32 target, const A&... args) {
    detail::Place(c, false, args...);
    lifted::Call(c, target);
    return s32(u32(c.r[2]));
}
template <class... A>
inline s64 Invoke64(Context& c, u32 target, const A&... args) {
    detail::Place(c, false, args...);
    lifted::Call(c, target);
    return s64(c.r[2]);
}
template <class... A>
inline Float InvokeFloat(Context& c, u32 target, const A&... args) {
    detail::Place(c, false, args...);
    lifted::Call(c, target);
    return Float::Bits(c.f[0]);
}
/* A variadic callee (printf's family): it reads every argument register,
   whatever its format uses, so only those passed here are compared. */
template <class... A>
inline s32 InvokeVariadic(Context& c, u32 target, const A&... args) {
    detail::Place(c, true, args...);
    lifted::Call(c, target);
    return s32(u32(c.r[2]));
}

/* A loop that may wait on something another thread or an interrupt changes
   (a flag, a counter): where the lifted form's loop head ticked, so the host
   can deliver its blank timer and a loop that never ends cannot hang it. */
inline void LoopTick(Context& c, u32 loop_head) { lifted::Tick(c, loop_head); }

/* The function's own stack frame, as the original allocated it: for locals
   whose address is passed on (an out-parameter, a buffer). Callees then run
   on the stack pointer they had under the original. */
struct Frame {
    Context& c;
    u32 size;
    Frame(Context& context, u32 bytes) : c(context), size(bytes) { c.r[29] -= size; }
    ~Frame() { c.r[29] += size; }
    Frame(const Frame&) = delete;
    Frame& operator=(const Frame&) = delete;
    u32 at(u32 offset) const { return u32(c.r[29]) + offset; }
};

/* ---- entries --------------------------------------------------------------- */

/* A decompiled function's entry: arguments as the calling convention passes
   them, and $ra kept as the caller set it (calls made through Invoke leave it as
   they found it, so this is for the reader: the function returns where it was
   called from). */
struct Entry {
    Context& c;
    u64 ra;
    explicit Entry(Context& context) : c(context), ra(context.r[31]) {}
    ~Entry() { c.r[31] = ra; }
    s32 arg(int i) const { return s32(u32(c.r[4 + i])); }
    u32 uarg(int i) const { return u32(c.r[4 + i]); }
    s64 arg64(int i) const { return s64(c.r[4 + i]); }
    Float farg(int i) const { return Float::Bits(c.f[12 + i]); }
    void ret(s32 v) const { c.r[2] = u64(s64(v)); }
    void ret(u32 v) const { c.r[2] = lifted::Sx32(v); }
    void ret64(s64 v) const { c.r[2] = u64(v); }
    void ret(Float v) const { c.f[0] = v.bits; }
};

/* ---- registration ------------------------------------------------------------ */

enum class Returns { Void, Int, Int64, Float, Pair };

struct Registration {
    u32 address;
    void (*function)(Context&);
    const char* name;
    Returns returns;
    const Registration* next;
};

/* Every DECOMP in the program, most recently registered first. */
inline const Registration*& Registered() {
    static const Registration* head = nullptr;
    return head;
}

struct Registrar {
    Registration entry;
    Registrar(u32 address, void (*function)(Context&), const char* name, Returns returns)
        : entry{address, function, name, returns, Registered()} {
        Registered() = &entry;
    }
};

}  // namespace decomp

#define PS2RT_DECOMP_RETURNS_void decomp::Returns::Void
#define PS2RT_DECOMP_RETURNS_int decomp::Returns::Int
#define PS2RT_DECOMP_RETURNS_int64 decomp::Returns::Int64
#define PS2RT_DECOMP_RETURNS_float decomp::Returns::Float
#define PS2RT_DECOMP_RETURNS_pair decomp::Returns::Pair
#define PS2RT_DECOMP_CAT(a, b) a##b

/* decomp.py reads these lines: the address, the entry, the name, the result. */
#ifdef PS2RT_DECOMP_VERIFY
#define DECOMP(address, entry, name, returns)
#else
#define DECOMP(address, entry, name, returns)                                    \
    static const decomp::Registrar PS2RT_DECOMP_CAT(decomp_registrar_, entry){   \
        address, entry, name, PS2RT_DECOMP_RETURNS_##returns};
#endif

#endif /* PS2RT_DECOMP_H */
