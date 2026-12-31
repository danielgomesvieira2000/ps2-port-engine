// A game's 2D drawn natively (scene_2d.h): the materials' numbers, and the
// numbered packets of a DIRECT turned into native draws on VIF1's worker.

#include "ps2host/scene_2d.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <map>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

#include "ps2host/run.h"

namespace ps2host::scene {
namespace {

using u32 = std::uint32_t;
using u64 = std::uint64_t;

struct Numbered {
    Material material;
    bool late = false;
};
// Written once each, before the number is given out; read with no lock.
std::array<std::atomic<const Numbered*>, 65536> g_numbered{};
std::atomic<u32> g_count{0};

u64 Low(const u32* q) { return u64(q[0]) | u64(q[1]) << 32; }

/* The packet's vertices, whole primitives only, into `out` (count vertices);
   false: something in it this does not draw - another register, a primitive
   of another kind, fog, vertices left over. PRIM is given back. */
bool Vertices(const u32* packet, u64 low, u64 regs, u32 nloop, u32 nreg, u32 flg, u64* prim, u32* out, u32 most, u32* made) {
    u32 rgba = 0, s = 0, t = 0, uv = 0, n = 0;
    float one = 1.0f;
    u32 q;
    std::memcpy(&q, &one, 4);
    bool has_prim = false;
    if (flg == 0 && ((low >> 46) & 1)) *prim = (low >> 47) & 0x7FF, has_prim = true;
    auto vertex = [&](u32 xy, u32 z) {
        if (n == most || !has_prim) return false;
        const u32 v[kVertexWords] = {xy, z, rgba, s, t, q, uv};
        std::memcpy(out + n++ * kVertexWords, v, sizeof v);
        return true;
    };
    const u32* at = packet + 4;
    u32 st_q = q;
    for (u32 i = 0; i < nloop * nreg; ++i) {
        const u32 reg = u32(regs >> (4 * (i % nreg))) & 15;
        if (flg == 1) {                                         // REGLIST: a register's 64 bits each
            const u32 a = at[2 * i], b = at[2 * i + 1];
            switch (reg) {
                case 0x0:
                    if (n) return false;                        // (one PRIM, before its vertices)
                    *prim = a & 0x7FF, has_prim = true;
                    break;
                case 0x1: rgba = a, q = b; break;
                case 0x2: s = a, t = b; break;
                case 0x3: uv = a; break;
                case 0x5: if (!vertex(a, b)) return false; break;
                case 0xE: case 0xF: break;                      // (nothing, in a REGLIST)
                default: return false;
            }
        } else {                                                // PACKED
            const u32* p = at + 4 * i;
            switch (reg) {
                case 0x0:
                    if (n) return false;
                    *prim = p[0] & 0x7FF, has_prim = true;
                    break;
                case 0x1:
                    rgba = (p[0] & 0xFF) | (p[1] & 0xFF) << 8 | (p[2] & 0xFF) << 16 | (p[3] & 0xFF) << 24;
                    q = st_q;
                    break;
                case 0x2: s = p[0], t = p[1], st_q = p[2]; break;
                case 0x3: uv = (p[0] & 0x3FFF) | (p[1] & 0x3FFF) << 16; break;
                case 0x5:
                    if ((p[3] >> 15) & 1) return false;         // (ADC: not drawn)
                    if (!vertex((p[0] & 0xFFFF) | (p[1] & 0xFFFF) << 16, p[2])) return false;
                    break;
                case 0xF: break;
                default: return false;
            }
        }
    }
    const u32 type = u32(*prim & 7);
    const bool whole = type == 6 || type == 1 ? n % 2 == 0 : type == 3 ? n % 3 == 0 : (type == 4 || type == 5) && n >= 3;
    if (!has_prim || !n || !whole || ((*prim >> 5) & 1)) return false;
    *made = n;
    return true;
}

/* A pass's packet (PACKED A+D, `count` writes at `at`) as draws, into `out`
   after its head; false: something in it this does not draw. `last`: every
   register it writes and the value it leaves there, as A+D quadwords. */
bool Pass(const u32* at, u32 count, std::vector<u32>* out, std::vector<u32>* last) {
    PassDraw state;
    std::array<int, 128> place;                             // where in `last` a register's write is
    place.fill(-1);
    std::vector<u32>& o = *out;
    o.assign(kPassHead, 0);
    last->assign(4, 0);
    std::size_t draw = 0;                                   // the draw being added to, in `o`; 0: none
    u32 strip[2][kVertexWords];
    u32 prim = 0, rgba = 0, q = 0, s = 0, t = 0, uv = 0, queued = 0, draws = 0;
    bool has_prim = false, has_colour = false, other = false;
    for (u32 i = 0; i < count; ++i) {
        const u32* p = at + 4 * i;
        const u32 to = p[2] & 0xFF;
        const u64 value = Low(p);
        if (to >= 0x50) return false;                       // (a transfer, or no register of a pass's)
        int is = -1;
        switch (to) {
            case 0x00:
                prim = p[0] & 0x7FF;
                // (sprites, lines, triangles and strips; no fog, no antialiasing, the first context)
                if (((prim & 7) != 6 && (prim & 7) != 1 && (prim & 7) != 3 && (prim & 7) != 4) || (prim & 0x2A0)) return false;
                has_prim = true, queued = 0;
                break;
            case 0x01: rgba = p[0], q = p[1], has_colour = true; break;
            case 0x02: s = p[0], t = p[1]; break;
            case 0x03: uv = p[0]; break;
            case 0x04: case 0x05: {                         // (XYZF2: its Z 24 bits, its fog of no use without FGE)
                if (!has_prim || !has_colour || other) return false;
                const u32 type = prim & 7, each = type == 6 || type == 1 ? 2 : 3;
                const u32 v[kVertexWords] = {p[0], to == 0x04 ? p[1] & 0xFFFFFF : p[1], rgba, s, t, q, uv};
                if (queued + 1 < each) {
                    std::memcpy(strip[queued++], v, sizeof v);
                    break;
                }
                state.prim = type == 4 ? (prim & ~7u) | 3 : prim;
                PassDraw* d = draw ? reinterpret_cast<PassDraw*>(&o[draw]) : nullptr;
                if (!d || d->prim != state.prim || d->set != state.set || std::memcmp(d->value, state.value, sizeof state.value)) {
                    draw = o.size();
                    o.resize(draw + kPassDrawWords);
                    std::memcpy(&o[draw], &state, sizeof state);
                    ++draws;
                    d = reinterpret_cast<PassDraw*>(&o[draw]);
                }
                d->vertices += each;
                for (u32 k = 0; k + 1 < each; ++k) o.insert(o.end(), strip[k], strip[k] + kVertexWords);
                o.insert(o.end(), v, v + kVertexWords);
                if (type == 4) {
                    std::memcpy(strip[0], strip[1], sizeof strip[0]);
                    std::memcpy(strip[1], v, sizeof v);
                } else {
                    queued = 0;
                }
                continue;                                   // (not a register left)
            }
            case 0x0C: case 0x0D: case 0x16: return false;
            case 0x06: is = kPassTex0; break;
            case 0x08: is = kPassClamp; break;
            case 0x14: is = kPassTex1; break;
            case 0x34: is = kPassMip1; break;
            case 0x36: is = kPassMip2; break;
            case 0x40: is = kPassScissor; break;
            case 0x42: is = kPassAlpha; break;
            case 0x47: is = kPassTest; break;
            case 0x4A: is = kPassFba; break;
            case 0x4C: is = kPassFrame; break;
            case 0x4E: is = kPassZbuf; break;
            case 0x18: case 0x1A: case 0x1B: case 0x3B: case 0x3D: case 0x49:
                other = true;                               // (the picture's of a vertex after it: none such known)
                break;
            default: break;
        }
        if (is >= 0) state.value[is] = value, state.set |= 1u << is;
        if (place[to] < 0) {
            place[to] = int(last->size());
            last->resize(last->size() + 4, 0);
            (*last)[place[to] + 2] = to;
        }
        (*last)[place[to]] = p[0], (*last)[place[to] + 1] = p[1];
    }
    if (!draws || queued == 1 || (queued == 2 && (prim & 7) == 3)) return false;
    // (a tag: PACKED, one register, A+D)
    (*last)[0] = 0x8000 | u32(last->size() / 4 - 1), (*last)[1] = 0x10000000, (*last)[2] = 0xE, (*last)[3] = 0;
    o[0] = kPayloadPass | kPayloadMaterial | 4;
    o[3] = 6, o[5] = draws;
    return true;
}

/* How many of an A+D packet's writes come before its first PRIM, where one of
   them is a register a pass does not take: the drawing environment, sent with
   its clear. 0: none is. */
u32 SetUp(const u32* at, u32 count) {
    bool other = false;
    for (u32 i = 0; i < count; ++i) {
        const u32 to = at[4 * i + 2] & 0xFF;
        if (to == 0x00) return other ? i : 0;
        other |= to == 0x18 || to == 0x1A || to == 0x1B || to == 0x3B || to == 0x3D || to == 0x49;
    }
    return 0;
}

// -------------------------------------------------- a picture's set-up from the game's state

FrameSetUp g_setups[1024];
std::atomic<bool> g_frame_native{false}, g_frame_check{false};

void Write(std::vector<u32>& o, u32 to, u64 value) { o.insert(o.end(), {to, u32(value), u32(value >> 32)}); }

/* The state it says, a kPayloadRegisters' writes in the order of the packet's; the start's clear: a pass. */
void StateOf(const FrameSetUp& s, std::vector<u32>* state, std::vector<u32>* clear) {
    state->assign(1, kPayloadRegisters | kPayloadOwnState);
    clear->clear();
    const u32 x = u32(s.x * 16), y = u32(s.y * 16) + (s.half_line ? 8 : 0);
    if (!s.start) {
        const u64 frame = u64(s.mask) << 32 | u64(s.target_format) << 24 | u64(s.width / 64) << 16 | s.target;
        const u64 depth = u64(s.depth_format) << 24 | s.depth;
        Write(*state, 0x4C, frame), Write(*state, 0x4D, frame);
        Write(*state, 0x4E, depth), Write(*state, 0x4F, depth);
        Write(*state, 0x18, u64(y) << 32 | x), Write(*state, 0x19, u64(y) << 32 | x);
        Write(*state, 0x45, s.dither ? 1 : 0), Write(*state, 0x46, 1);
        return;
    }
    PassDraw d;
    d.prim = 6, d.vertices = 2;
    d.value[kPassFba] = 0;
    d.value[kPassScissor] = u64(s.width - 1) << 16 | u64(s.height - 1) << 48;
    d.value[kPassTest] = 0x30003;                           // (every pixel, whatever its depth)
    d.set = 1u << kPassFba | 1u << kPassScissor | 1u << kPassTest;
    clear->assign(kPassHead, 0);
    (*clear)[0] = kPayloadPass | kPayloadMaterial | 4, (*clear)[3] = 6, (*clear)[5] = 1;
    clear->resize(kPassHead + kPassDrawWords);
    std::memcpy(&(*clear)[kPassHead], &d, sizeof d);
    const u32 one = 1;                                      // (its Q as the game has it; no texture: of no use)
    for (int k = 0; k < 2; ++k) {
        const u32 at_x = x + (k ? s.width * 16 : 0), at_y = y + (k ? s.height * 16 : 0);
        clear->insert(clear->end(), {(at_x & 0xFFFF) | at_y << 16, 0, s.clear, 0, 0, one, 0});
    }
    Write(*state, 0x4A, s.fba), Write(*state, 0x4B, s.fba);
    for (u32 i = 0; i < 2; ++i) Write(*state, 0x40 + i, s.scissor[i]), Write(*state, 0x47 + i, s.test[i]), Write(*state, 0x4E + i, s.zbuf[i]);
    Write(*state, 0x00, 6), Write(*state, 0x49, 0), Write(*state, 0x1A, 1);
}

/* PS2HOST_FRAME_CHECK=1: the set-up against the packet the game made of the same. */
void CheckSetUp(const FrameSetUp& s, const u32* packet, u32 nloop) {
    static u64 same = 0, wrong = 0;
    static thread_local std::vector<u32> state, clear, pass, last;
    StateOf(s, &state, &clear);
    std::map<u32, u64> ours, theirs;
    for (std::size_t i = 1; i + 3 <= state.size(); i += 3) ours[state[i]] = u64(state[i + 1]) | u64(state[i + 2]) << 32;
    const bool is_pass = Pass(packet + 4, nloop, &pass, &last);
    if (is_pass) {
        for (std::size_t i = 4; i + 4 <= last.size(); i += 4) theirs[last[i + 2]] = Low(&last[i]);
        // (the clear's colour and corner, no vertex's after it; the dither matrix, no one's)
        theirs.erase(0x01), theirs.erase(0x05), theirs.erase(0x44);
    } else {
        for (u32 i = 0; i < nloop; ++i) theirs[packet[4 + 4 * i + 2] & 0xFF] = Low(packet + 4 + 4 * i);
    }
    const bool alike = is_pass == s.start && ours == theirs && (!is_pass || pass == clear);
    if (!alike && ++wrong <= 10) {
        std::fprintf(stderr, "[frame] DIFFERENT: a %s; ours and the packet's:", s.start ? "start" : "target");
        for (const auto& [to, value] : theirs)
            if (!ours.count(to) || ours[to] != value) std::fprintf(stderr, " %02X %llX/%llX", to, (unsigned long long)(ours.count(to) ? ours[to] : ~0ull), (unsigned long long)value);
        for (const auto& [to, value] : ours)
            if (!theirs.count(to)) std::fprintf(stderr, " %02X %llX/none", to, (unsigned long long)value);
        for (std::size_t i = 0; is_pass && i < std::max(pass.size(), clear.size()); ++i)
            if (i >= pass.size() || i >= clear.size() || pass[i] != clear[i])
                std::fprintf(stderr, " clear[%zu] %X/%X", i, i < clear.size() ? clear[i] : 0, i < pass.size() ? pass[i] : 0);
        std::fprintf(stderr, "\n");
    }
    same += alike;
    if ((same + wrong) % 1000 == 0)
        std::fprintf(stderr, "[frame] set-ups: %llu as their packets, %llu DIFFERENT\n", (unsigned long long)same, (unsigned long long)wrong);
}

enum Kind { kNative, kLate, kLeft, kPlain };

/* PS2HOST_2D_LOG=1: the packets of path 2 that draw, every 20,000 - native
   with a material all the game's, native with the registers' state (late),
   left to the GS though numbered, and never numbered, those by their shape. */
bool Logged() {
    static const bool on = std::getenv("PS2HOST_2D_LOG") != nullptr;
    return on;
}

/* Whether a packet has vertices: an XYZ among its descriptors, or by A+D. */
bool Draws(const u32* packet, u64 regs, u32 nloop, u32 nreg, u32 flg) {
    if (flg > 1) return false;
    for (u32 i = 0; i < nloop * nreg; ++i) {
        const u32 reg = u32(regs >> (4 * (i % nreg))) & 15;
        const u32 r = flg == 0 && reg == 0xE ? packet[4 + 4 * i + 2] & 0xFF : reg;
        if (r == 4 || r == 5) return true;
    }
    return false;
}

void Count(Kind kind, const u32* packet = nullptr, u32 size = 0) {
    static u64 counts[4] = {}, said = 0;
    static std::unordered_map<u64, u64> shapes;                 // (the registers' list, NLOOP and the first word's PRIM or register)
    ++counts[kind];
    if (kind == kPlain && packet && shapes.size() < 256) {
        const u64 shape = (u64(packet[2]) | u64(packet[0] & 0x7FFF) << 32) * 31 + (packet[2] == 0xE ? packet[6] : packet[4]);
        if (++shapes[shape] == 1) {
            std::fprintf(stderr, "[2d] shape %llX, a packet with no material:", (unsigned long long)shape);
            for (u32 i = 0; i < size && i < 32; ++i) std::fprintf(stderr, i % 4 ? " %08X" : " | %08X", unsigned(packet[i]));
            std::fprintf(stderr, "\n");
        }
    }
    if (++said % 20000) return;
    std::fprintf(stderr, "[2d] path 2's drawing packets: %llu native, %llu native but late, %llu numbered but left, %llu with no material:",
                 (unsigned long long)counts[kNative], (unsigned long long)counts[kLate], (unsigned long long)counts[kLeft],
                 (unsigned long long)counts[kPlain]);
    for (const auto& [shape, n] : shapes)
        if (n * 50 > counts[kPlain]) std::fprintf(stderr, " %llX x%llu", (unsigned long long)shape, (unsigned long long)n);
    std::fprintf(stderr, "\n");
}

}  // namespace

u32 MaterialNumber(const Material& material, bool late) {
    static std::mutex lock;
    static std::unordered_map<std::string, u32> known;
    static std::string key;                     // (kept: no room of its own for each question)
    std::lock_guard<std::mutex> hold(lock);
    key.assign(reinterpret_cast<const char*>(&material), sizeof material);
    key += late ? '1' : '0';
    auto [it, fresh] = known.try_emplace(key, 0);
    if (!fresh) return it->second;
    if (g_count.load(std::memory_order_relaxed) >= 65535) return 0;
    const u32 number = g_count.fetch_add(1, std::memory_order_acq_rel) + 1;
    auto made = std::make_unique<Numbered>();
    made->material = material;
    made->late = late;
    g_numbered[number].store(made.release(), std::memory_order_release);
    return it->second = number;
}

bool MaterialOf(u32 number, Material* material) {
    const Numbered* numbered = g_numbered[number & 0xFFFF].load(std::memory_order_acquire);
    if (numbered) *material = numbered->material;
    return numbered != nullptr;
}

u32 MovingNumber(const Material& material, bool late) {
    static std::array<u32, kMoving> numbers{};
    static std::array<std::unique_ptr<const Numbered>, 2 * kMoving> kept;    // (a reader may still be at the one replaced)
    static u32 turn = 0;
    const u32 n = turn++ % (2 * kMoving);
    u32& number = numbers[n % kMoving];
    if (!number) {
        const u32 next = g_count.fetch_add(1, std::memory_order_acq_rel) + 1;
        if (next > 65535) return 0;
        number = next;
    }
    auto made = std::make_unique<Numbered>();
    made->material = material;
    made->late = late;
    g_numbered[number].store(made.get(), std::memory_order_release);
    kept[n] = std::move(made);
    return number;
}

namespace {

/* Packets of register writes alone (A+D, whole) as those writes. */
void Registers(const u32* words, u32 count) {
    static thread_local std::vector<u32> out;
    out.assign(1, kPayloadRegisters);
    for (u32 at = 0; at + 4 <= count;) {
        const u32 nloop = words[at] & 0x7FFF, flg = (words[at + 1] >> 26) & 3;
#if PS2HOST_NATIVE_ONLY
        // (a packet of vertices or pixels with no number: nothing here draws it)
        const u32 nreg = words[at + 1] >> 28 ? words[at + 1] >> 28 : 16;
        if (flg >= 2 || nreg != 1 || (words[at + 2] & 15) != 0xE) {
            if (nloop) Note("packet left", "a packet of the game's that no native draw stands for: not drawn");
            at += 4 * (1 + (flg == 0 ? nloop * nreg : flg == 1 ? (nloop * nreg + 1) / 2 : nloop));
            continue;
        }
#endif
        at += 4;
        if (flg < 2)
            for (u32 i = 0; i < nloop && at + 4 * i + 4 <= count; ++i) {
                const u32* p = words + at + 4 * i;
                const u32 to = p[2] & 0xFF;
                if (to < 0x50 || to > 0x53) out.insert(out.end(), {to, p[0], p[1]});
            }
        at += 4 * nloop;
    }
    if (out.size() > 1) GsNative(out.data(), u32(out.size()));
}

bool IsPassTag(u64 low) {
    const u64 magic = (low >> 32) & 0x3FFF;
    return magic == kPassMagic || magic == kFrameMagic;
}

/* A packet with a material, as its native draw: into `payload`, of k2DHead + `most` * kVertexWords; how many words, 0: not one. */
u32 PayloadOf(const u32* packet, u64 low, u64 regs, u32 nloop, u32 nreg, u32 flg, const Numbered& numbered, u32* payload, u32 most) {
    u64 prim = 0;
    u32 n = 0;
    if (!Vertices(packet, low, regs, nloop, nreg, flg, &prim, payload + k2DHead, most, &n)) return 0;
    payload[0] = kPayload2D | kPayloadMaterial | 4 | (numbered.late ? kPayloadLate : 0);
    payload[1] = payload[2] = 0;
    payload[3] = u32(prim), payload[4] = 0;
    std::memcpy(payload + 5, &numbered.material, sizeof(Material));
    payload[5 + kMaterialWords] = n;
    return k2DHead + n * kVertexWords;
}

void Direct(const u32* words, u32 count, u32 from, int path, bool own) {
#if PS2HOST_NATIVE_ONLY
    const auto rest = [](const u32* w, u32 n, u32) { Registers(w, n); };
    constexpr bool on = true;
#else
    const auto rest = [own, path](const u32* w, u32 n, u32 at) { own ? Registers(w, n) : GsWords(path, w, n, at); };
    static const bool native = std::getenv("PS2HOST_EFFECTS_NATIVE") != nullptr;
    const bool on = (g_count.load(std::memory_order_acquire) != 0 || native) && GsNativeDraws();
#endif
    // (a packet going on from the DIRECT before - an upload's pixels: words, not tags)
    static thread_local u32 opens[4] = {};
    u32& open = opens[path & 3];
#if !PS2HOST_NATIVE_ONLY
    if (!on && !Logged()) {
        open = 0;
        return GsWords(path, words, count, from);
    }
#endif
    if (own && FrameChecked())
        for (u32 at = std::min(open, count); at + 4 <= count;) {
            const u64 low = Low(words + at);
            const u32 nloop = u32(low & 0x7FFF), flg = u32(low >> 58) & 3, nreg = u32(low >> 60) ? u32(low >> 60) : 16;
            if (((low >> 32) & 0x3FFF) == kFrameMagic && flg == 0 && nreg == 1 && at + 4 * (1 + nloop) <= count)
                CheckSetUp(g_setups[(low >> 16) & 1023], words + at, nloop);
            at += 4 * (1 + (flg == 0 ? nloop * nreg : flg == 1 ? (nloop * nreg + 1) / 2 : nloop));
        }
    constexpr u32 kMost = 512;
    static thread_local u32 payload[k2DHead + kMost * kVertexWords];
    u32 sent = 0, at = std::min(open, count);
    open -= at;
    while (at + 4 <= count) {
        const u32* packet = words + at;
        const u64 low = Low(packet), regs = Low(packet + 2);
        const u32 nloop = u32(low & 0x7FFF), flg = u32(low >> 58) & 3;
        u32 nreg = u32(low >> 60);
        if (!nreg) nreg = 16;
        const u32 quads = flg == 0 ? nloop * nreg : flg == 1 ? (nloop * nreg + 1) / 2 : nloop;
        const u32 size = 4 * (1 + quads);
        if (size > count - at) {                                // (goes on in the next DMA tag's words: as it is)
            open = size - (count - at);
            break;
        }
        const u32 number = u32(low >> 16) & 0xFFFF;
        u32 before = 0;
        const Numbered* numbered = on && number && ((low >> 32) & 0x3FFF) == kTagMagic
                                       ? g_numbered[number].load(std::memory_order_acquire) : nullptr;
        if (numbered && flg <= 1) {
            if (const u32 made = PayloadOf(packet, low, regs, nloop, nreg, flg, *numbered, payload, kMost)) {
                if (at > sent) rest(words + sent, at - sent, from == ~0u ? from : from + 4 * sent);
                GsNative(payload, made);
                sent = at + size;
                if (Logged()) Count(numbered->late ? kLate : kNative);
            } else if (Logged()) {
                Count(kLeft);
            }
        } else if (on && own && ((low >> 32) & 0x3FFF) == kFrameMagic && FrameNative() && !FrameChecked()) {
            // (the picture's set-up: what it says, not its packet)
            static thread_local std::vector<u32> state, clear;
            if (at > sent) rest(words + sent, at - sent, from == ~0u ? from : from + 4 * sent);
            StateOf(g_setups[number & 1023], &state, &clear);
            if (!clear.empty()) GsNative(clear.data(), u32(clear.size()));
            GsNative(state.data(), u32(state.size()));
            sent = at + size;
            if (Logged()) Count(kNative);
        } else if (static thread_local std::vector<u32> pass, last;
                   on && IsPassTag(low) && flg == 0 && !((low >> 46) & 1) && nreg == 1 && (regs & 15) == 0xE &&
                   (before = SetUp(packet + 4, nloop)) < nloop &&
                   Pass(packet + 4 + 4 * before, nloop - before, &pass, &last)) {
            pass[1] = ((low >> 32) & 0x3FFF) == kPassMagic ? number : 0;
            if (at > sent) rest(words + sent, at - sent, from == ~0u ? from : from + 4 * sent);
            if (before) {                                       // (the offset and the like, set ahead of its draws)
                const u32 tag[4] = {0x8000 | before, 0x10000000, 0xE, 0};
                static thread_local std::vector<u32> ahead;
                ahead.assign(tag, tag + 4);
                ahead.insert(ahead.end(), packet + 4, packet + 4 + 4 * before);
                rest(ahead.data(), u32(ahead.size()), ~0u);
            }
            GsNative(pass.data(), u32(pass.size()));
            rest(last.data(), u32(last.size()), ~0u);
            sent = at + size;
            if (Logged()) Count(kNative);
        } else if (Logged() && Draws(packet, regs, nloop, nreg, flg)) {
            Count(kPlain, packet, size);
        }
        at += size;
    }
    if (sent < count) rest(words + sent, count - sent, from == ~0u ? from : from + 4 * sent);
}

}  // namespace

std::function<void(std::uint32_t, std::uint32_t)>& OnMark() {
    static std::function<void(std::uint32_t, std::uint32_t)> mark;
    return mark;
}

void DirectWords(const u32* words, u32 count, u32 from, int path) { Direct(words, count, from, path, false); }
void OwnWords(const u32* words, u32 count, u32 from, int path) { Direct(words, count, from, path, true); }

std::uint32_t FrameSetUpNumber(const FrameSetUp& s) {
    static u32 next = 0;
    g_setups[++next & 1023] = s;
    return next & 1023;
}
void SetUpPayloads(const FrameSetUp& s, std::vector<u32>* state, std::vector<u32>* clear) { StateOf(s, state, clear); }
bool FrameNative() { return g_frame_native.load(std::memory_order_relaxed); }
bool FrameChecked() { return g_frame_check.load(std::memory_order_relaxed); }
void SetFrameNative(bool native, bool check) { g_frame_native = native, g_frame_check = check; }

bool PartsOf(const u32* words, u32 count, bool leave_images, std::vector<Part>* parts, std::vector<u32>* flats) {
    constexpr u32 kMost = 512;
    static thread_local u32 payload[k2DHead + kMost * kVertexWords];
    const std::size_t parts_before = parts->size(), flats_before = flats->size();
    u32 at = 0;
    bool open = false;                                          // (the last part is words, what comes next goes on with it)
    while (at + 4 <= count) {
        const u32* packet = words + at;
        const u64 low = Low(packet), regs = Low(packet + 2);
        const u32 nloop = u32(low & 0x7FFF), flg = u32(low >> 58) & 3, nreg = u32(low >> 60) ? u32(low >> 60) : 16;
        const u32 size = 4 * (1 + (flg == 0 ? nloop * nreg : flg == 1 ? (nloop * nreg + 1) / 2 : nloop));
        if (size > count - at) break;
        const u32 number = u32(low >> 16) & 0xFFFF;
        const Numbered* numbered = number && flg <= 1 && ((low >> 32) & 0x3FFF) == kTagMagic ? g_numbered[number].load(std::memory_order_acquire) : nullptr;
        const u32 made = numbered ? PayloadOf(packet, low, regs, nloop, nreg, flg, *numbered, payload, kMost) : 0;
        bool image = flg >= 2;                                  // (or the registers that say where one goes, those alone)
        if (leave_images && flg == 0 && nreg == 1 && regs == 0xE && nloop) {
            image = true;
            for (u32 i = 0; i < nloop && image; ++i) {
                const u32 to = packet[4 + 4 * i + 2] & 0xFF;
                image = (to >= 0x50 && to <= 0x53) || to == 0x3F;
            }
        }
        if (((low >> 32) & 0x3FFF) == kFrameMagic && flg == 0 && nreg == 1 && FrameNative() && !FrameChecked()) {
            // (a picture's set-up: what it says, as Direct has it)
            static thread_local std::vector<u32> state, clear;
            StateOf(g_setups[number & 1023], &state, &clear);
            if (!clear.empty()) {
                parts->push_back({Part::kClear, u32(flats->size()), u32(clear.size()), 0, at});
                flats->insert(flats->end(), clear.begin(), clear.end());
            }
            parts->push_back({Part::kState, u32(flats->size()), u32(state.size()), size, at});
            flats->insert(flats->end(), state.begin(), state.end());
            open = false;
            at += size;
            continue;
        }
        // (registers alone: no corner, no transfer, no pass's; TEXFLUSH says nothing here - by itself it is left, a place marked by it)
        bool state = !made && flg == 0 && nreg == 1 && regs == 0xE && nloop && !((low >> 46) & 1) && !IsPassTag(low);
        for (u32 i = 0; i < nloop && state; ++i) {
            const u32 to = packet[4 + 4 * i + 2] & 0xFF;
            state = to >= 0x06 && to != 0x0C && to != 0x0D && (to != 0x3F || nloop > 1) && to < 0x50;
        }
        if (state) {
            const u32 first = u32(flats->size());
            flats->push_back(kPayloadRegisters);
            for (u32 i = 0; i < nloop; ++i)
                if ((packet[4 + 4 * i + 2] & 0xFF) != 0x3F) flats->insert(flats->end(), {packet[4 + 4 * i + 2] & 0xFF, packet[4 + 4 * i], packet[4 + 4 * i + 1]});
            parts->push_back({Part::kState, first, u32(flats->size()) - first, size, at});
            open = false;
        } else if (made) {
            parts->push_back({Part::kFlat, u32(flats->size()), made, size, at});
            flats->insert(flats->end(), payload, payload + made);
            open = false;
        } else if (leave_images && image) {
            open = false;
        } else if (open) {
            parts->back().count += size, parts->back().size += size;
        } else {
            parts->push_back({Part::kWords, at, size, size, at});
            open = true;
        }
        at += size;
    }
    if (at == count) return true;
    parts->resize(parts_before), flats->resize(flats_before);
    return false;
}

bool Own(const u32* words, u32 count, bool images) {
    if (!GsNativeDraws()) return false;
    static thread_local std::vector<u32> pass, last;
    static thread_local u32 vertices[512 * kVertexWords];
    u32 at = 0;
    while (at + 4 <= count) {
        const u32* packet = words + at;
        const u64 low = Low(packet), regs = Low(packet + 2);
        const u32 nloop = u32(low & 0x7FFF), flg = u32(low >> 58) & 3, nreg = u32(low >> 60) ? u32(low >> 60) : 16;
        const u32 quads = flg == 0 ? nloop * nreg : flg == 1 ? (nloop * nreg + 1) / 2 : nloop, size = 4 * (1 + quads);
        if (size > count - at) return false;
        const u32 number = u32(low >> 16) & 0xFFFF, magic = u32(low >> 32) & 0x3FFF;
        if (flg >= 2) {
            if (!images) return false;
        } else if (magic == kTagMagic && number && g_numbered[number].load(std::memory_order_acquire)) {
            u64 prim = 0;
            u32 n = 0;
            if (!Vertices(packet, low, regs, nloop, nreg, flg, &prim, vertices, 512, &n)) return false;
        } else if (flg != 0 || nreg != 1 || (regs & 15) != 0xE || ((low >> 46) & 1)) {
            if (nloop) return false;
        } else {
            u32 before = 0;
            const bool is_pass = IsPassTag(low) && (before = SetUp(packet + 4, nloop)) < nloop &&
                                 Pass(packet + 4 + 4 * before, nloop - before, &pass, &last);
            for (u32 i = 0; i < nloop && !is_pass; ++i) {
                const u32 to = packet[4 + 4 * i + 2] & 0xFF;
                if (to == 0x04 || to == 0x05 || to == 0x0C || to == 0x0D || to >= 0x54) return false;
                if (to >= 0x50 && !images) return false;
            }
        }
        at += size;
    }
    return at == count;
}

}  // namespace ps2host::scene
