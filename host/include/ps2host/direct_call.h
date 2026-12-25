/*
 * Calls by name: a decompiled call whose address is known when compiling -
 * Invoke(c, kName, ...) - goes to the C++ function by a pointer of its own,
 * not through the dispatch's table.
 *
 * Opt-in: a port has this header included ahead of its decompiled files (a
 * forced include in its CMakeLists.txt, or an #include). Without it nothing
 * changes. ps2rt/decomp.h is not touched, so no verdict of decomp.py's is
 * lost, and its checks, which stub the callees, never see this.
 *
 * Each address called so has a cell (CallCell<0x00138F50>): a pointer to the
 * function that runs there - the port's override, the decompiled form or the
 * translation, whichever the dispatch finds. It starts as FirstCall, which
 * asks the dispatch and fills the cell; Override and OverrideInOverlay empty
 * every cell, and code loaded anew (CodeChanged) those in the overlays, whose
 * addresses are shared: so a cell never holds what the table would not say.
 *
 * What stays with the table: a call by a pointer (the address is no constant),
 * translated code's calls (lifted::Call), and every call while calls are
 * traced, watched or counted (--trace, --watch, PS2HOST_CALL_COUNTS=1): no
 * cell is filled then.
 *
 * The guest call stack (crash reports, the sampler, hooks that ask who called)
 * is kept as the dispatch keeps it. An exception on its way out leaves it
 * alone: the first Dispatch it reaches notes it whole, as it was at the throw.
 */
#ifndef PS2HOST_DIRECT_CALL_H
#define PS2HOST_DIRECT_CALL_H

#include "ps2rt/decomp.h"

namespace ps2host {

using CellFunction = void (*)(lifted::Context&);

/* The innermost end of the running guest thread's call stack: where the next
   call's address is written (threads.cpp keeps an array for each stack). */
extern u32* g_call_top;

/* A cell's first call: `address` looked up, the cell filled where it may be. */
void FirstCall(lifted::Context& c, u32 address, CellFunction* cell);

template <u32 kAddress> void EmptyCell(lifted::Context& c);
template <u32 kAddress> inline CellFunction CallCell = &EmptyCell<kAddress>;
template <u32 kAddress> void EmptyCell(lifted::Context& c) { FirstCall(c, kAddress, &CallCell<kAddress>); }

template <u32 kAddress>
inline void CallByName(lifted::Context& c) {
    u32* const top = g_call_top;
    *top = kAddress;
    g_call_top = top + 1;
    CallCell<kAddress>(c);
    g_call_top = top;
}

}  // namespace ps2host

namespace decomp {

/* decomp.h's calls, with the address as a constant too: 0 where it is none. */
template <u32 kAddress>
inline void CallNamed(Context& c, u32 target) {
    if constexpr (kAddress != 0) ps2host::CallByName<kAddress>(c);
    else lifted::Call(c, target);
}
template <u32 kAddress, class... A>
inline s32 InvokeNamed(Context& c, u32 target, const A&... args) {
    detail::Place(c, false, args...);
    CallNamed<kAddress>(c, target);
    return s32(u32(c.r[2]));
}
template <u32 kAddress, class... A>
inline s64 InvokeNamed64(Context& c, u32 target, const A&... args) {
    detail::Place(c, false, args...);
    CallNamed<kAddress>(c, target);
    return s64(c.r[2]);
}
template <u32 kAddress, class... A>
inline Float InvokeNamedFloat(Context& c, u32 target, const A&... args) {
    detail::Place(c, false, args...);
    CallNamed<kAddress>(c, target);
    return Float::Bits(c.f[0]);
}
template <u32 kAddress, class... A>
inline s32 InvokeNamedVariadic(Context& c, u32 target, const A&... args) {
    detail::Place(c, true, args...);
    CallNamed<kAddress>(c, target);
    return s32(u32(c.r[2]));
}

}  // namespace decomp

/* The four calls by these names from here on. (MSVC's own compiler cannot ask
   whether an expression is a constant: there they all keep the table.) */
#if defined(__clang__) || defined(__GNUC__)
#define PS2HOST_CONSTANT(target) (__builtin_constant_p(target) ? u32(target) : 0u)
#define Invoke(c, target, ...) InvokeNamed<PS2HOST_CONSTANT(target)>(c, target, ##__VA_ARGS__)
#define Invoke64(c, target, ...) InvokeNamed64<PS2HOST_CONSTANT(target)>(c, target, ##__VA_ARGS__)
#define InvokeFloat(c, target, ...) InvokeNamedFloat<PS2HOST_CONSTANT(target)>(c, target, ##__VA_ARGS__)
#define InvokeVariadic(c, target, ...) InvokeNamedVariadic<PS2HOST_CONSTANT(target)>(c, target, ##__VA_ARGS__)
#endif

#endif /* PS2HOST_DIRECT_CALL_H */
