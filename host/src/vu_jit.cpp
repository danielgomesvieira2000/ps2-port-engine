/*
 * Native x86-64 (SSE4.1) runtime JIT compiler for VU0 and VU1 microprograms.
 *
 * Mirrors engine/host/src/vu.cpp and engine/tools/vurecomp.py pair by pair:
 *   - Discovers all statically reachable pairs from `state.pc` in `vu.micro`.
 *   - Splits into basic blocks (same leader rules as vurecomp.py) and links
 *     static control-flow edges directly via native x86-64 jumps.
 *   - Performs per-block stall elimination (needless_wait), untimed writes
 *     (untimed_writes), clean-operand tracking (known_clean), and VU1 --vu-fast
 *     dead MAC/STATUS flag elimination.
 *   - Emits W^X executable x86-64 + SSE4.1 machine code directly into 64 KiB
 *     executable pages (Linux mmap/mprotect, Windows VirtualAlloc/VirtualProtect),
 *     with SIMD constants at offset 0 of each page for 1-instruction RIP-relative
 *     addressing.
 *
 * Register allocation inside JITted code:
 *   rbx  = Vu* v
 *   rbp  = uint8_t* v->data.p
 *   r12  = VuRunState* s
 *   r13  = uint64_t limit
 *   r14  = uint64_t cyc
 *   r15  = uint64_t count
 *   rax, rcx, rdx, rsi, rdi, r8..r11 = scratch GPRs
 *   xmm0..xmm5 = scratch XMMs (never touches Win64 callee-saved xmm6..xmm15)
 */

#include "vu_jit.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "ps2host/vu_core.h"
#include "ps2rt/generated.h"
#include "ps2rt/vu_math.h"

#if defined(__x86_64__) || defined(_M_X64)
#define PS2HOST_VU_JIT_X64 1
#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <sys/mman.h>
#include <unistd.h>
#endif
#else
#define PS2HOST_VU_JIT_X64 0
#endif

namespace ps2host {

#if !PS2HOST_VU_JIT_X64

bool VuJitRun(Vu&, VuRunState&, Vu::u64) { return false; }
Vu::u64 VuJitCompiledCount() { return 0; }

#else

// ------------------------------------------------------------------ private Vu field access

struct VuJitAccess {
    template <typename T, typename M>
    static std::int32_t Off(const T* base, const M* member) {
        return static_cast<std::int32_t>(reinterpret_cast<const char*>(member) -
                                         reinterpret_cast<const char*>(base));
    }

    struct Layout {
        std::int32_t data_p;
        std::int32_t vf;
        std::int32_t vc;
        std::int32_t vacc;
        std::int32_t mac;
        std::int32_t status;
        std::int32_t clip;
        std::int32_t p;
        std::int32_t top;
        std::int32_t itop;
        std::int32_t discarded;
        std::int32_t cycle;
        std::int32_t vf_ready;
        std::int32_t q_next;
        std::int32_t p_next;
        std::int32_t q_ready;
        std::int32_t p_ready;
        std::int32_t q_busy;
        std::int32_t p_busy;
        std::int32_t qp_due;
        std::int32_t mac_latest;
        std::int32_t status_latest;
        std::int32_t clip_latest;
        std::int32_t flag_queue;
        std::int32_t flag_head;
        std::int32_t flag_count;
        std::int32_t fw_size;
        std::int32_t fw_ready;
        std::int32_t fw_mac;
        std::int32_t fw_status;
        std::int32_t fw_clip;
        std::int32_t fw_sets_mac;
        std::int32_t fw_sets_clip;
        std::int32_t s_pc;
        std::int32_t s_delayed;
        std::int32_t s_stopping;
        std::int32_t s_count;
        std::int32_t s_done;
    };

    static const Layout& Offsets() {
        static const Layout l = [] {
            Vu v(1);
            VuRunState s{};
            Vu::FlagWrite fw{};
            Layout o{};
            o.data_p = Off(&v, &v.data.p);
            o.vf = Off(&v, &v.regs.vf[0][0]);
            o.vc = Off(&v, &v.regs.vc[0]);
            o.vacc = Off(&v, &v.regs.vacc[0]);
            o.mac = Off(&v, &v.mac);
            o.status = Off(&v, &v.status);
            o.clip = Off(&v, &v.clip);
            o.p = Off(&v, &v.p);
            o.top = Off(&v, &v.top);
            o.itop = Off(&v, &v.itop);
            o.discarded = Off(&v, &v.discarded_[0]);
            o.cycle = Off(&v, &v.cycle_);
            o.vf_ready = Off(&v, &v.vf_ready_[0][0]);
            o.q_next = Off(&v, &v.q_next_);
            o.p_next = Off(&v, &v.p_next_);
            o.q_ready = Off(&v, &v.q_ready_);
            o.p_ready = Off(&v, &v.p_ready_);
            o.q_busy = Off(&v, &v.q_busy_);
            o.p_busy = Off(&v, &v.p_busy_);
            o.qp_due = Off(&v, &v.qp_due_);
            o.mac_latest = Off(&v, &v.mac_latest_);
            o.status_latest = Off(&v, &v.status_latest_);
            o.clip_latest = Off(&v, &v.clip_latest_);
            o.flag_queue = Off(&v, &v.flag_queue_[0]);
            o.flag_head = Off(&v, &v.flag_head_);
            o.flag_count = Off(&v, &v.flag_count_);
            o.fw_size = static_cast<std::int32_t>(sizeof(Vu::FlagWrite));
            o.fw_ready = Off(&fw, &fw.ready);
            o.fw_mac = Off(&fw, &fw.mac);
            o.fw_status = Off(&fw, &fw.status);
            o.fw_clip = Off(&fw, &fw.clip);
            o.fw_sets_mac = Off(&fw, &fw.sets_mac);
            o.fw_sets_clip = Off(&fw, &fw.sets_clip);
            o.s_pc = Off(&s, &s.pc);
            o.s_delayed = Off(&s, &s.delayed);
            o.s_stopping = Off(&s, &s.stopping);
            o.s_count = Off(&s, &s.count);
            o.s_done = Off(&s, &s.done);
            return o;
        }();
        return l;
    }

    static Vu::u32 DataMask(const Vu& v) { return v.data_mask_; }
    static Vu::u64 Generation(const Vu& v) { return v.micro_generation_; }
    static auto& JitCache(Vu& v) { return v.jit_entered_; }
    static void AddStats(Vu& v, Vu::u64 pairs) {
        ++v.jit_entries_;
        v.jit_pairs_ += pairs;
    }

    // Helper trampolines called from JITted code (only on slow/rare paths).
    static void LandNowHelper(Vu* v, Vu::u64 cyc) {
        v->cycle_ = cyc;
        v->LandNow();
    }
    static void LandFlagsHelper(Vu* v, Vu::u64 cyc) {
        VuCore::LandFlags(*v, cyc);
    }
    static void KickHelper(Vu* v, Vu::u32 addr) {
        v->Kick(addr);
    }
    static void DivHelper(Vu* v, Vu::u32 packed, Vu::u64 cyc) {
        const int fs = int(packed & 31u);
        const int fsf = int((packed >> 5) & 3u);
        const int ft = int((packed >> 7) & 31u);
        const int ftf = int((packed >> 12) & 3u);
        const int kind = int((packed >> 14) & 3u);
        Vu::u32 q = 0;
        int latency = 7;
        if (kind == 0) {
            q = VuCore::Div(*v, fs, fsf, ft, ftf);
        } else if (kind == 1) {
            q = VuCore::Sqrt(*v, ft, ftf);
        } else {
            q = VuCore::Rsqrt(*v, fs, fsf, ft, ftf);
            latency = 13;
        }
        v->q_next_ = q;
        v->q_ready_ = cyc + Vu::u64(latency);
        v->q_busy_ = true;
        v->qp_due_ = std::min(v->qp_due_, v->q_ready_);
    }
    static void EfuHelper(Vu* v, Vu::u32 word, Vu::u64 cyc) {
        const Vu::u32 index = (word & 3u) | ((word >> 4) & 0x7Cu);
        const Vu::u32 is = (word >> 11) & 31u;
        const Vu::u32 fsf = (word >> 21) & 3u;
        const Vu::u32* vf = v->regs.vf[is];
        double val = 0.0;
        switch (index) {
            case 0x70: case 0x71: case 0x72: case 0x73: {
                const double x = lifted::Value(vf[0]), y = lifted::Value(vf[1]), z = lifted::Value(vf[2]);
                const double sum = x * x + y * y + z * z;
                val = index == 0x70 ? sum : index == 0x71 ? 1.0 / sum
                    : index == 0x72 ? std::sqrt(sum) : 1.0 / std::sqrt(sum);
                break;
            }
            case 0x74: val = std::atan2(lifted::Value(vf[1]), lifted::Value(vf[0])); break;
            case 0x75: val = std::atan2(lifted::Value(vf[2]), lifted::Value(vf[0])); break;
            case 0x76: val = lifted::Value(vf[0]) + lifted::Value(vf[1]) + lifted::Value(vf[2]) + lifted::Value(vf[3]); break;
            case 0x78: val = std::sqrt(std::fabs(lifted::Value(vf[fsf]))); break;
            case 0x79: val = 1.0 / std::sqrt(std::fabs(lifted::Value(vf[fsf]))); break;
            case 0x7A: val = 1.0 / lifted::Value(vf[fsf]); break;
            case 0x7C: val = std::sin(lifted::Value(vf[fsf])); break;
            case 0x7D: val = std::atan(lifted::Value(vf[fsf])); break;
            case 0x7E: val = std::exp(-lifted::Value(vf[fsf])); break;
            default: break;
        }
        static constexpr int kLatency[16] = {11, 18, 18, 24, 54, 54, 12, 0, 12, 18, 12, 0, 29, 54, 44, 0};
        const int latency = kLatency[(index - 0x70) & 15];
        v->p_next_ = lifted::Result(val);
        v->p_ready_ = cyc + Vu::u64(latency ? latency : 1);
        v->p_busy_ = true;
        v->qp_due_ = std::min(v->qp_due_, v->p_ready_);
    }
    static void UpperCop2Helper(Vu* v, Vu::u32 word) {
        VuCore::Cop2(*v, word);
    }

    static thread_local Vu::Pending t_cop2_pending;

    static void LowerCop2Begin(Vu* v, Vu::u32 word, Vu::u32 it_dest) {
        t_cop2_pending = Vu::Pending{};
        const int it = int(it_dest & 31u);
        const Vu::u32 dest = (it_dest >> 5) & 15u;
        VuCore::ThroughCop2(*v, t_cop2_pending, word, it, dest);
    }
    static void LowerCop2End(Vu* v, Vu::u64 cyc, Vu::u32 packed) {
        const int written = int(packed & 63u) - 1;       // -1..31 encoded as 0..32
        const Vu::u32 upper_lanes = (packed >> 6) & 15u;
        const bool times_lower = ((packed >> 10) & 1u) != 0;
        const Vu::u64 ready = cyc + 4;
        if (t_cop2_pending.vf > 0) {
            const Vu::u32 landing = t_cop2_pending.lanes & ~(written == t_cop2_pending.vf ? upper_lanes : 0u);
            for (int lane = 0; lane < 4; ++lane) {
                if (landing & (8u >> lane)) {
                    v->regs.vf[t_cop2_pending.vf][lane] = t_cop2_pending.value[lane];
                    if (times_lower) v->vf_ready_[t_cop2_pending.vf][lane] = ready;
                }
            }
        }
        if (t_cop2_pending.vc) std::memcpy(v->regs.vc, t_cop2_pending.vc_after, sizeof t_cop2_pending.vc_after);
        v->regs.vc[0] = 0;
    }
};

thread_local Vu::Pending VuJitAccess::t_cop2_pending;

namespace {

using u8 = std::uint8_t;
using u32 = std::uint32_t;
using u64 = std::uint64_t;
using i32 = std::int32_t;

constexpr u32 kNone = ~0u;
constexpr int kRegI = 21, kRegQ = 22;

bool JitEnabled() {
    static const bool enabled = [] {
        const char* e = std::getenv("PS2HOST_VU_JIT");
        return !(e && (std::strcmp(e, "0") == 0 || std::strcmp(e, "off") == 0));
    }();
    return enabled;
}

std::atomic<u64> g_jit_compiled{0};

// ------------------------------------------------------------------ SIMD constant pool (at offset 0 of each exec page)

struct alignas(16) JitConsts {
    u32 abs_mask[4];        // 0x7FFFFFFF x4
    u32 max_finite[4];      // 0x7F7FFFFF x4
    u32 min_normal[4];      // 0x00800000 x4
    u32 exp_mask[4];        // 0x7F800000 x4
    u32 ftoi_max[4];        // 2147483648.0f (0x4F000000) x4
    u32 itof_inv[4][4];     // 1, 1/16, 1/4096, 1/32768
    u32 ftoi_scale[4][4];   // 1, 16, 4096, 32768
    u32 clip_pos[4];        // {1, 4, 16, 0}
    u32 clip_neg[4];        // {2, 8, 32, 0}
    u32 xyz_mask[4];        // {~0, ~0, ~0, 0}
    u32 lane_mask[16][4];   // dest 0..15 -> {x, y, z, w} 0 or ~0
};

JitConsts MakeConsts() {
    JitConsts c{};
    auto fbits = [](float f) { u32 u; std::memcpy(&u, &f, 4); return u; };
    for (int i = 0; i < 4; ++i) {
        c.abs_mask[i] = 0x7FFFFFFFu;
        c.max_finite[i] = 0x7F7FFFFFu;
        c.min_normal[i] = 0x00800000u;
        c.exp_mask[i] = 0x7F800000u;
        c.ftoi_max[i] = fbits(2147483648.0f);
    }
    const float inv[4] = {1.0f, 1.0f / 16.0f, 1.0f / 4096.0f, 1.0f / 32768.0f};
    const float scl[4] = {1.0f, 16.0f, 4096.0f, 32768.0f};
    for (int s = 0; s < 4; ++s)
        for (int i = 0; i < 4; ++i) {
            c.itof_inv[s][i] = fbits(inv[s]);
            c.ftoi_scale[s][i] = fbits(scl[s]);
        }
    c.clip_pos[0] = 1; c.clip_pos[1] = 4; c.clip_pos[2] = 16; c.clip_pos[3] = 0;
    c.clip_neg[0] = 2; c.clip_neg[1] = 8; c.clip_neg[2] = 32; c.clip_neg[3] = 0;
    c.xyz_mask[0] = ~0u; c.xyz_mask[1] = ~0u; c.xyz_mask[2] = ~0u; c.xyz_mask[3] = 0u;
    for (u32 d = 0; d < 16; ++d) {
        c.lane_mask[d][0] = (d & 8u) ? ~0u : 0u;
        c.lane_mask[d][1] = (d & 4u) ? ~0u : 0u;
        c.lane_mask[d][2] = (d & 2u) ? ~0u : 0u;
        c.lane_mask[d][3] = (d & 1u) ? ~0u : 0u;
    }
    return c;
}

constexpr i32 kConstAbsMask = offsetof(JitConsts, abs_mask);
constexpr i32 kConstMaxFinite = offsetof(JitConsts, max_finite);
constexpr i32 kConstMinNormal = offsetof(JitConsts, min_normal);
constexpr i32 kConstExpMask = offsetof(JitConsts, exp_mask);
constexpr i32 kConstFtoiMax = offsetof(JitConsts, ftoi_max);
constexpr i32 kConstItofInv = offsetof(JitConsts, itof_inv);
constexpr i32 kConstFtoiScale = offsetof(JitConsts, ftoi_scale);
constexpr i32 kConstClipPos = offsetof(JitConsts, clip_pos);
constexpr i32 kConstClipNeg = offsetof(JitConsts, clip_neg);
constexpr i32 kConstXyzMask = offsetof(JitConsts, xyz_mask);
constexpr i32 kConstLaneMask = offsetof(JitConsts, lane_mask);

// ------------------------------------------------------------------ W^X executable memory arena

class ExecArena {
public:
    static constexpr std::size_t kChunkSize = 256 * 1024;   // 256 KiB per W^X slab (all RIP-rel offsets fit easily)

    struct Fixup {
        std::size_t disp_pos;
        i32 const_off;
        std::size_t next_ip;
    };

    void* Commit(std::vector<u8>& code, const std::vector<Fixup>& fixups) {
        const std::size_t aligned_len = (code.size() + 15) & ~std::size_t(15);
        std::size_t slab_size = std::max(kChunkSize, sizeof(JitConsts) + aligned_len + 64);
        slab_size = (slab_size + 4095) & ~std::size_t(4095);

        if (!current_ || used_ + aligned_len > cap_) {
            AllocateSlab(slab_size);
        }
        if (!current_) return nullptr;

        const std::size_t offset = used_;
        for (const Fixup& f : fixups) {
            const i32 disp = i32(f.const_off) - i32(offset + f.next_ip);
            std::memcpy(&code[f.disp_pos], &disp, 4);
        }

        MakeWritable(current_, cap_);
        std::memcpy(current_ + offset, code.data(), code.size());
        MakeExecutable(current_, cap_);
        used_ += aligned_len;
        return current_ + offset;
    }

private:
    u8* current_ = nullptr;
    std::size_t used_ = 0;
    std::size_t cap_ = 0;
    std::vector<std::pair<u8*, std::size_t>> slabs_;

    void AllocateSlab(std::size_t bytes) {
        u8* mem = nullptr;
#if defined(_WIN32)
        mem = static_cast<u8*>(VirtualAlloc(nullptr, bytes, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE));
#else
        void* p = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (p != MAP_FAILED) mem = static_cast<u8*>(p);
#endif
        if (!mem) return;
        const JitConsts consts = MakeConsts();
        std::memcpy(mem, &consts, sizeof consts);
        MakeExecutable(mem, bytes);
        slabs_.push_back({mem, bytes});
        current_ = mem;
        cap_ = bytes;
        used_ = (sizeof(JitConsts) + 15) & ~std::size_t(15);
    }

    static void MakeWritable(u8* mem, std::size_t bytes) {
#if defined(_WIN32)
        DWORD old = 0;
        VirtualProtect(mem, bytes, PAGE_READWRITE, &old);
#else
        mprotect(mem, bytes, PROT_READ | PROT_WRITE);
#endif
    }

    static void MakeExecutable(u8* mem, std::size_t bytes) {
#if defined(_WIN32)
        DWORD old = 0;
        VirtualProtect(mem, bytes, PAGE_EXECUTE_READ, &old);
#else
        mprotect(mem, bytes, PROT_READ | PROT_EXEC);
#endif
    }
};

// ------------------------------------------------------------------ minimal x86-64 + SSE4.1 assembler

enum Reg : u8 {
    RAX = 0, RCX = 1, RDX = 2, RBX = 3, RSP = 4, RBP = 5, RSI = 6, RDI = 7,
    R8 = 8, R9 = 9, R10 = 10, R11 = 11, R12 = 12, R13 = 13, R14 = 14, R15 = 15
};

enum Xmm : u8 {
    XMM0 = 0, XMM1 = 1, XMM2 = 2, XMM3 = 3, XMM4 = 4, XMM5 = 5
};

// Stack frame offsets (RSP is 16-byte aligned inside JITted function; 0..31 = Win64 shadow space).
constexpr i32 kOffPendingVal = 32;      // 16 bytes (16-byte aligned!)
constexpr i32 kOffPendingVf = 48;       // i32 (-1 if none)
constexpr i32 kOffBranch = 52;          // u32 (kNone if none)
constexpr i32 kOffDelayed = 56;         // u32 (kNone if none)
constexpr i32 kOffStopping = 60;        // u32 (0 or 1)
#if defined(_WIN32)
constexpr i32 kFrameSize = 72;          // 8 pushes (64) + 72 + 8 ret = 144 (% 16 == 0)
#else
constexpr i32 kFrameSize = 88;          // 6 pushes (48) + 88 + 8 ret = 144 (% 16 == 0)
#endif

struct Asm {
    std::vector<u8> buf;
    std::vector<ExecArena::Fixup> const_fixups;

    struct JumpFixup {
        std::size_t pos;
        int label;
    };
    std::vector<i32> labels;
    std::vector<JumpFixup> jumps;

    int NewLabel() {
        const int id = int(labels.size());
        labels.push_back(-1);
        return id;
    }
    void Bind(int label) { labels[label] = i32(buf.size()); }

    void ResolveJumps() {
        for (const JumpFixup& j : jumps) {
            const i32 target = labels[j.label];
            const i32 rel = target - i32(j.pos + 4);
            std::memcpy(&buf[j.pos], &rel, 4);
        }
    }

    void E1(u8 a) { buf.push_back(a); }
    void E2(u8 a, u8 b) { buf.push_back(a); buf.push_back(b); }
    void E3(u8 a, u8 b, u8 c) { buf.push_back(a); buf.push_back(b); buf.push_back(c); }
    void E4(u8 a, u8 b, u8 c, u8 d) { buf.push_back(a); buf.push_back(b); buf.push_back(c); buf.push_back(d); }
    void I32(i32 v) {
        const std::size_t at = buf.size();
        buf.resize(at + 4);
        std::memcpy(&buf[at], &v, 4);
    }
    void U32(u32 v) {
        const std::size_t at = buf.size();
        buf.resize(at + 4);
        std::memcpy(&buf[at], &v, 4);
    }
    void U64(u64 v) {
        const std::size_t at = buf.size();
        buf.resize(at + 8);
        std::memcpy(&buf[at], &v, 8);
    }

    void Rex(bool w, u8 reg, u8 idx, u8 rm, bool force = false) {
        const u8 r = u8((w ? 8 : 0) | ((reg >> 3) << 2) | ((idx >> 3) << 1) | (rm >> 3));
        if (r || force) E1(u8(0x40 | r));
    }

    void ModRmReg(u8 reg, u8 rm) {
        E1(u8(0xC0 | ((reg & 7) << 3) | (rm & 7)));
    }

    // [base + disp]
    void ModRmMem(u8 reg, Reg base, i32 disp) {
        const u8 r = u8((reg & 7) << 3);
        const u8 b = u8(base & 7);
        if (disp == 0 && b != 5) {
            E1(u8(r | b));
            if (b == 4) E1(0x24);
        } else if (disp >= -128 && disp <= 127) {
            E1(u8(0x40 | r | b));
            if (b == 4) E1(0x24);
            E1(u8(disp & 0xFF));
        } else {
            E1(u8(0x80 | r | b));
            if (b == 4) E1(0x24);
            I32(disp);
        }
    }

    // [base + index*1 + disp] (index must not be RSP)
    void ModRmSib(u8 reg, Reg base, Reg index, i32 disp = 0) {
        const u8 r = u8((reg & 7) << 3);
        const u8 b = u8(base & 7);
        const u8 x = u8(index & 7);
        const u8 sib = u8((x << 3) | b);
        if (disp == 0 && b != 5) {
            E2(u8(r | 4), sib);
        } else if (disp >= -128 && disp <= 127) {
            E3(u8(0x40 | r | 4), sib, u8(disp & 0xFF));
        } else {
            E2(u8(0x80 | r | 4), sib);
            I32(disp);
        }
    }

    // [rip + disp32] targeting JitConsts field `const_off` (trailing_imm bytes follow disp32).
    void ModRmRipConst(u8 reg, i32 const_off, std::size_t trailing_imm = 0) {
        E1(u8(((reg & 7) << 3) | 5));
        const std::size_t pos = buf.size();
        I32(0);
        const_fixups.push_back({pos, const_off, pos + 4 + trailing_imm});
    }

    // -- GPR instructions
    void Push(Reg r) { if (r >= 8) E1(0x41); E1(u8(0x50 | (r & 7))); }
    void Pop(Reg r) { if (r >= 8) E1(0x41); E1(u8(0x58 | (r & 7))); }
    void Ret() { E1(0xC3); }

    void Mov64(Reg dst, Reg src) { Rex(true, src, 0, dst); E1(0x89); ModRmReg(src, dst); }
    void Mov32(Reg dst, Reg src) { Rex(false, src, 0, dst); E1(0x89); ModRmReg(src, dst); }
    void MovImm32(Reg dst, u32 imm) { Rex(false, 0, 0, dst); E1(u8(0xB8 | (dst & 7))); U32(imm); }
    void MovImm64(Reg dst, u64 imm) { Rex(true, 0, 0, dst); E1(u8(0xB8 | (dst & 7))); U64(imm); }

    void Load64(Reg dst, Reg base, i32 disp) { Rex(true, dst, 0, base); E1(0x8B); ModRmMem(dst, base, disp); }
    void Store64(Reg base, i32 disp, Reg src) { Rex(true, src, 0, base); E1(0x89); ModRmMem(src, base, disp); }
    void Load32(Reg dst, Reg base, i32 disp) { Rex(false, dst, 0, base); E1(0x8B); ModRmMem(dst, base, disp); }
    void Load32Sib(Reg dst, Reg base, Reg idx, i32 disp = 0) { Rex(false, dst, idx, base); E1(0x8B); ModRmSib(dst, base, idx, disp); }
    void Store32(Reg base, i32 disp, Reg src) { Rex(false, src, 0, base); E1(0x89); ModRmMem(src, base, disp); }
    void Store32Sib(Reg base, Reg idx, i32 disp, Reg src) { Rex(false, src, idx, base); E1(0x89); ModRmSib(src, base, idx, disp); }
    void StoreMemImm32(Reg base, i32 disp, u32 imm) { Rex(false, 0, 0, base); E1(0xC7); ModRmMem(0, base, disp); U32(imm); }
    void StoreMemImm8(Reg base, i32 disp, u8 imm) { Rex(false, 0, 0, base); E1(0xC6); ModRmMem(0, base, disp); E1(imm); }
    void Load8Z(Reg dst, Reg base, i32 disp) { Rex(false, dst, 0, base); E2(0x0F, 0xB6); ModRmMem(dst, base, disp); }
    void Movsx16(Reg dst, Reg src) { Rex(false, dst, 0, src); E2(0x0F, 0xBF); ModRmReg(dst, src); }

    void Lea64(Reg dst, Reg base, i32 disp) { Rex(true, dst, 0, base); E1(0x8D); ModRmMem(dst, base, disp); }
    void Add64Imm(Reg dst, i32 imm) {
        Rex(true, 0, 0, dst);
        if (imm >= -128 && imm <= 127) { E1(0x83); ModRmReg(0, dst); E1(u8(imm)); }
        else { E1(0x81); ModRmReg(0, dst); I32(imm); }
    }
    void Sub64Imm(Reg dst, i32 imm) {
        Rex(true, 0, 0, dst);
        if (imm >= -128 && imm <= 127) { E1(0x83); ModRmReg(5, dst); E1(u8(imm)); }
        else { E1(0x81); ModRmReg(5, dst); I32(imm); }
    }
    void Add32(Reg dst, Reg src) { Rex(false, src, 0, dst); E1(0x01); ModRmReg(src, dst); }
    void Sub32(Reg dst, Reg src) { Rex(false, src, 0, dst); E1(0x29); ModRmReg(src, dst); }
    void And32(Reg dst, Reg src) { Rex(false, src, 0, dst); E1(0x21); ModRmReg(src, dst); }
    void Or32(Reg dst, Reg src) { Rex(false, src, 0, dst); E1(0x09); ModRmReg(src, dst); }
    void Add32Imm(Reg dst, i32 imm) {
        Rex(false, 0, 0, dst);
        if (imm >= -128 && imm <= 127) { E1(0x83); ModRmReg(0, dst); E1(u8(imm)); }
        else { E1(0x81); ModRmReg(0, dst); I32(imm); }
    }
    void And32Imm(Reg dst, u32 imm) {
        Rex(false, 0, 0, dst);
        E1(0x81); ModRmReg(4, dst); U32(imm);
    }
    void Or32Imm(Reg dst, u32 imm) {
        Rex(false, 0, 0, dst);
        E1(0x81); ModRmReg(1, dst); U32(imm);
    }
    void Shl32Imm(Reg dst, u8 imm) { Rex(false, 0, 0, dst); E1(0xC1); ModRmReg(4, dst); E1(imm); }
    void Shr32Imm(Reg dst, u8 imm) { Rex(false, 0, 0, dst); E1(0xC1); ModRmReg(5, dst); E1(imm); }
    void Imul32Imm(Reg dst, Reg src, i32 imm) { Rex(false, dst, 0, src); E1(0x69); ModRmReg(dst, src); I32(imm); }

    void Cmp64(Reg a, Reg b) { Rex(true, b, 0, a); E1(0x39); ModRmReg(b, a); }
    void Cmp64Mem(Reg base, i32 disp, Reg b) { Rex(true, b, 0, base); E1(0x39); ModRmMem(b, base, disp); }
    void Cmovb64(Reg dst, Reg src) { Rex(true, dst, 0, src); E2(0x0F, 0x42); ModRmReg(dst, src); }
    void Cmp32(Reg a, Reg b) { Rex(false, b, 0, a); E1(0x39); ModRmReg(b, a); }
    void Cmp32Imm(Reg a, i32 imm) {
        Rex(false, 0, 0, a);
        if (imm >= -128 && imm <= 127) { E1(0x83); ModRmReg(7, a); E1(u8(imm)); }
        else { E1(0x81); ModRmReg(7, a); I32(imm); }
    }
    void CmpMemImm32(Reg base, i32 disp, i32 imm) {
        Rex(false, 0, 0, base);
        if (imm >= -128 && imm <= 127) { E1(0x83); ModRmMem(7, base, disp); E1(u8(imm)); }
        else { E1(0x81); ModRmMem(7, base, disp); I32(imm); }
    }
    void CmpMemImm8(Reg base, i32 disp, u8 imm) { Rex(false, 0, 0, base); E1(0x80); ModRmMem(7, base, disp); E1(imm); }
    void Test32(Reg a, Reg b) { Rex(false, b, 0, a); E1(0x85); ModRmReg(b, a); }
    void Setcc(u8 cc, Reg dst) {
        // cc: 0x94 = e, 0x95 = ne
        Rex(false, 0, 0, dst, dst >= 4);
        E2(0x0F, cc);
        ModRmReg(0, dst);
        And32Imm(dst, 1);
    }

    // Branches (always 32-bit rel for simplicity & arbitrary program sizes)
    void Jmp(int label) { E1(0xE9); jumps.push_back({buf.size(), label}); I32(0); }
    void Jcc(u8 cc, int label) { E2(0x0F, cc); jumps.push_back({buf.size(), label}); I32(0); }
    // cc values for Jcc: 0x82=b, 0x83=ae, 0x84=e, 0x85=ne, 0x86=be, 0x87=a, 0x8C=l, 0x8D=ge, 0x8E=le, 0x8F=g

    void CallReg(Reg r) { Rex(false, 0, 0, r); E1(0xFF); ModRmReg(2, r); }

    // Helper calls respecting System V AMD64 vs Microsoft x64 ABI (clobbers scratch regs).
    template <typename Fn>
    void EmitCallPtr(Fn fn) {
        u64 addr = 0;
        std::memcpy(&addr, &fn, sizeof addr);
        MovImm64(RAX, addr);
        CallReg(RAX);
    }

    // Arg1 is always `rbx` (Vu* v).
    template <typename Fn>
    void CallV(Fn fn) {
#if defined(_WIN32)
        Mov64(RCX, RBX);
#else
        Mov64(RDI, RBX);
#endif
        EmitCallPtr(fn);
    }
    template <typename Fn>
    void CallVU64(Fn fn, Reg arg2) {
#if defined(_WIN32)
        if (arg2 != RDX) Mov64(RDX, arg2);
        Mov64(RCX, RBX);
#else
        if (arg2 != RSI) Mov64(RSI, arg2);
        Mov64(RDI, RBX);
#endif
        EmitCallPtr(fn);
    }
    template <typename Fn>
    void CallVU32(Fn fn, Reg arg2) {
#if defined(_WIN32)
        if (arg2 != RDX) Mov32(RDX, arg2);
        Mov64(RCX, RBX);
#else
        if (arg2 != RSI) Mov32(RSI, arg2);
        Mov64(RDI, RBX);
#endif
        EmitCallPtr(fn);
    }
    template <typename Fn>
    void CallVU32Imm(Fn fn, u32 arg2) {
#if defined(_WIN32)
        Mov64(RCX, RBX);
        MovImm32(RDX, arg2);
#else
        Mov64(RDI, RBX);
        MovImm32(RSI, arg2);
#endif
        EmitCallPtr(fn);
    }
    template <typename Fn>
    void CallVU32U64(Fn fn, u32 arg2, Reg arg3) {
#if defined(_WIN32)
        if (arg3 != R8) Mov64(R8, arg3);
        Mov64(RCX, RBX);
        MovImm32(RDX, arg2);
#else
        if (arg3 != RDX) Mov64(RDX, arg3);
        Mov64(RDI, RBX);
        MovImm32(RSI, arg2);
#endif
        EmitCallPtr(fn);
    }
    template <typename Fn>
    void CallVU64U32(Fn fn, Reg arg2, u32 arg3) {
#if defined(_WIN32)
        if (arg2 != RDX) Mov64(RDX, arg2);
        Mov64(RCX, RBX);
        MovImm32(R8, arg3);
#else
        if (arg2 != RSI) Mov64(RSI, arg2);
        Mov64(RDI, RBX);
        MovImm32(RDX, arg3);
#endif
        EmitCallPtr(fn);
    }
    template <typename Fn>
    void CallVU32U32(Fn fn, u32 arg2, u32 arg3) {
#if defined(_WIN32)
        Mov64(RCX, RBX);
        MovImm32(RDX, arg2);
        MovImm32(R8, arg3);
#else
        Mov64(RDI, RBX);
        MovImm32(RSI, arg2);
        MovImm32(RDX, arg3);
#endif
        EmitCallPtr(fn);
    }

    // -- SSE2 / SSE4.1 instructions (XMM0..XMM5 only, so no REX.R/B needed for XMMs)
    void MovdquLoad(Xmm dst, Reg base, i32 disp) { E1(0xF3); Rex(false, 0, 0, base); E2(0x0F, 0x6F); ModRmMem(dst, base, disp); }
    void MovdquLoadSib(Xmm dst, Reg base, Reg idx) { E1(0xF3); Rex(false, 0, idx, base); E2(0x0F, 0x6F); ModRmSib(dst, base, idx); }
    void MovdquStore(Reg base, i32 disp, Xmm src) { E1(0xF3); Rex(false, 0, 0, base); E2(0x0F, 0x7F); ModRmMem(src, base, disp); }
    void MovdquStoreSib(Reg base, Reg idx, Xmm src) { E1(0xF3); Rex(false, 0, idx, base); E2(0x0F, 0x7F); ModRmSib(src, base, idx); }
    void Movdqa(Xmm dst, Xmm src) { E3(0x66, 0x0F, 0x6F); ModRmReg(dst, src); }
    void MovdqaConst(Xmm dst, i32 const_off) { E3(0x66, 0x0F, 0x6F); ModRmRipConst(dst, const_off); }
    void MovdFromMem(Xmm dst, Reg base, i32 disp) { E1(0x66); Rex(false, 0, 0, base); E2(0x0F, 0x6E); ModRmMem(dst, base, disp); }
    void MovdFromReg(Xmm dst, Reg src) { E1(0x66); Rex(false, 0, 0, src); E2(0x0F, 0x6E); ModRmReg(dst, src); }
    void MovdToReg(Reg dst, Xmm src) { E1(0x66); Rex(false, 0, 0, dst); E2(0x0F, 0x7E); ModRmReg(src, dst); }

    void Pshufd(Xmm dst, Xmm src, u8 imm) { E3(0x66, 0x0F, 0x70); ModRmReg(dst, src); E1(imm); }
    void Pand(Xmm dst, Xmm src) { E3(0x66, 0x0F, 0xDB); ModRmReg(dst, src); }
    void PandConst(Xmm dst, i32 const_off) { E3(0x66, 0x0F, 0xDB); ModRmRipConst(dst, const_off); }
    void Pandn(Xmm dst, Xmm src) { E3(0x66, 0x0F, 0xDF); ModRmReg(dst, src); }
    void PandnConst(Xmm dst, i32 const_off) { E3(0x66, 0x0F, 0xDF); ModRmRipConst(dst, const_off); }
    void Por(Xmm dst, Xmm src) { E3(0x66, 0x0F, 0xEB); ModRmReg(dst, src); }
    void Pxor(Xmm dst, Xmm src) { E3(0x66, 0x0F, 0xEF); ModRmReg(dst, src); }
    void PminudConst(Xmm dst, i32 const_off) { E4(0x66, 0x0F, 0x38, 0x3B); ModRmRipConst(dst, const_off); }
    void Pcmpeqd(Xmm dst, Xmm src) { E3(0x66, 0x0F, 0x76); ModRmReg(dst, src); }
    void PcmpeqdConst(Xmm dst, i32 const_off) { E3(0x66, 0x0F, 0x76); ModRmRipConst(dst, const_off); }
    void Pcmpgtd(Xmm dst, Xmm src) { E3(0x66, 0x0F, 0x66); ModRmReg(dst, src); }
    void PsradImm(Xmm dst, u8 imm) { E3(0x66, 0x0F, 0x72); ModRmReg(4, dst); E1(imm); }
    void Psubd(Xmm dst, Xmm src) { E3(0x66, 0x0F, 0xFA); ModRmReg(dst, src); }
    void Pmovmskb(Reg dst, Xmm src) { E1(0x66); Rex(false, dst, 0, 0); E2(0x0F, 0xD7); ModRmReg(dst, src); }
    void Movmskps(Reg dst, Xmm src) { Rex(false, dst, 0, 0); E2(0x0F, 0x50); ModRmReg(dst, src); }

    void Addps(Xmm dst, Xmm src) { E2(0x0F, 0x58); ModRmReg(dst, src); }
    void Subps(Xmm dst, Xmm src) { E2(0x0F, 0x5C); ModRmReg(dst, src); }
    void Mulps(Xmm dst, Xmm src) { E2(0x0F, 0x59); ModRmReg(dst, src); }
    void MulpsConst(Xmm dst, i32 const_off) { E2(0x0F, 0x59); ModRmRipConst(dst, const_off); }
    void Cvtdq2ps(Xmm dst, Xmm src) { E2(0x0F, 0x5B); ModRmReg(dst, src); }
    void Cvttps2dq(Xmm dst, Xmm src) { E3(0xF3, 0x0F, 0x5B); ModRmReg(dst, src); }
    void CmppsConst(Xmm dst, i32 const_off, u8 imm) { E2(0x0F, 0xC2); ModRmRipConst(dst, const_off, 1); E1(imm); }
};

// ------------------------------------------------------------------ VU instruction decoding & analysis (mirroring vurecomp.py)

inline u32 Field(u32 word, int low, int count) { return (word >> low) & ((1u << count) - 1u); }
inline i32 Imm11(u32 word) { return i32(word << 21) >> 21; }
inline u32 LaneBit(u32 lane) { return 8u >> lane; }
inline u32 SpecialIndex(u32 word) { return (word & 3u) | ((word >> 4) & 0x7Cu); }

struct BranchInfo {
    bool is_branch = false;
    bool is_static = false;
    bool conditional = false;
};

BranchInfo DecodeBranch(u32 lower, u32 upper) {
    if (upper & 0x80000000u) return {};
    const u32 op = lower >> 25;
    const bool cond = op == 0x28 || op == 0x29 || (op >= 0x2C && op <= 0x2F);
    if (op == 0x20 || op == 0x21 || cond) return {true, true, cond};
    if (op == 0x24 || op == 0x25) return {true, false, false};
    return {};
}

struct ReadList {
    int n = 0;
    u32 reg[6], lanes[6];
    void Add(u32 r, u32 l) { if (r && l) { reg[n] = r; lanes[n] = l; ++n; } }
};

void CollectUpperReads(u32 word, ReadList& r) {
    const u32 funct = word & 0x3F, dest = Field(word, 21, 4);
    const u32 fs = Field(word, 11, 5), ft = Field(word, 16, 5);
    if (funct < 0x1C) { r.Add(fs, dest); r.Add(ft, LaneBit(funct & 3)); return; }
    if (funct < 0x28) { r.Add(fs, dest); return; }
    if (funct < 0x30) {
        const u32 lanes = funct == 0x2E ? 0xEu : dest;
        r.Add(fs, lanes); r.Add(ft, lanes);
        return;
    }
    if (funct < 0x3C) return;
    const u32 index = SpecialIndex(word);
    if (index == 0x2F) return;
    if (index == 0x1F) { r.Add(fs, 0xE); r.Add(ft, 0x1); return; }
    if (index < 0x10 || (index >= 0x18 && index < 0x1C)) {
        r.Add(fs, dest); r.Add(ft, LaneBit(index & 3)); return;
    }
    if (index < 0x28) { r.Add(fs, dest); return; }
    const u32 lanes = index == 0x2E ? 0xEu : dest;
    r.Add(fs, lanes); r.Add(ft, lanes);
}

void CollectLowerReads(u32 word, ReadList& r) {
    const u32 op = word >> 25, dest = Field(word, 21, 4);
    const u32 is = Field(word, 11, 5), it = Field(word, 16, 5);
    const u32 fsf = LaneBit(Field(word, 21, 2)), ftf = LaneBit(Field(word, 23, 2));
    if (op == 0x01) { r.Add(is, dest); return; }
    if (op != 0x40 || (word & 0x3F) < 0x3C) return;
    const u32 index = SpecialIndex(word);
    switch (index) {
        case 0x30: r.Add(is, dest); return;
        case 0x31: r.Add(is, ((dest << 3) | (dest >> 1)) & 0xF); return;
        case 0x35: case 0x37: r.Add(is, dest); return;
        case 0x38: case 0x3A: r.Add(is, fsf); r.Add(it, ftf); return;
        case 0x39: r.Add(it, ftf); return;
        case 0x3C: case 0x42: case 0x43: r.Add(is, fsf); return;
        case 0x70: case 0x71: case 0x72: case 0x73: r.Add(is, 0xE); return;
        case 0x74: r.Add(is, 0xC); return;
        case 0x75: r.Add(is, 0xA); return;
        case 0x76: r.Add(is, 0xF); return;
        case 0x78: case 0x79: case 0x7A: case 0x7C: case 0x7D: case 0x7E:
            r.Add(is, fsf); return;
        default: return;
    }
}

bool IsSpecialLower(u32 word) { return (word >> 25) == 0x40 && (word & 0x3F) >= 0x3C; }
bool IsEfuLower(u32 word) {
    if (!IsSpecialLower(word)) return false;
    const u32 idx = SpecialIndex(word);
    return idx >= 0x70 && idx <= 0x7E && idx != 0x77 && idx != 0x7B;
}
bool IsDivideLower(u32 word) {
    if (!IsSpecialLower(word)) return false;
    const u32 idx = SpecialIndex(word);
    return idx >= 0x38 && idx <= 0x3A;
}
bool IsWaitLower(u32 word, u32 which) { return IsSpecialLower(word) && SpecialIndex(word) == which; }

struct UpperInfo {
    bool is_fmac = false;
    lifted::FmacOp fmac{};
    int target = -1;            // -1 none/ACC, 0 VF0 (discarded), 1..31 VF
    u32 written_lanes = 0;      // only when target > 0
    bool sets_flags = false;
    bool sets_clip = false;
    bool writes_acc = false;
    bool result_clean = false;  // FMAC (non-MAX/MINI), OPMULA, OPMSUB, ITOF, ABS
    bool is_opmsub = false;
    bool is_opmula = false;
    bool is_itof = false;
    bool is_ftoi = false;
    bool is_abs = false;
    bool is_nop = false;
    int shift = 0;
};

UpperInfo AnalyzeUpper(u32 word) {
    UpperInfo u{};
    const u32 funct = word & 0x3F, dest = Field(word, 21, 4);
    const u32 ft = Field(word, 16, 5), fd = Field(word, 6, 5);
    u.is_fmac = lifted::DecodeFmac(0x4A000000u | (word & 0x01FFFFFFu), &u.fmac);
    if (funct < 0x3C) {
        if (funct >= 0x30) { u.is_nop = true; return u; }
        u.target = int(fd);
        u.sets_flags = !(funct >= 0x10 && funct <= 0x17) && funct != 0x1D && funct != 0x1F &&
                       funct != 0x2B && funct != 0x2F;
        if (funct == 0x2E) { u.is_opmsub = true; u.result_clean = true; }
    } else {
        const u32 index = SpecialIndex(word);
        if (index == 0x1F) { u.sets_flags = true; u.sets_clip = true; return u; }
        if (index == 0x2F) { u.is_nop = true; return u; }
        if (index >= 0x10 && index <= 0x13) {
            u.target = int(ft); u.is_itof = true; u.shift = int(index & 3); u.result_clean = true;
        } else if (index >= 0x14 && index <= 0x17) {
            u.target = int(ft); u.is_ftoi = true; u.shift = int(index & 3); u.result_clean = false;
        } else if (index == 0x1D) {
            u.target = int(ft); u.is_abs = true; u.result_clean = true;
        } else {
            u.sets_flags = true;
            u.writes_acc = true;
            if (index == 0x2E) { u.is_opmula = true; u.result_clean = true; }
        }
    }
    if (u.is_fmac) {
        u.writes_acc = u.fmac.to_acc;
        u.result_clean = u.fmac.op != lifted::kMax_ && u.fmac.op != lifted::kMini;
    }
    if (u.target > 0) u.written_lanes = dest;
    return u;
}

struct LowerVfWrite {
    int reg = -1;           // 1..31 if writes a VF register (held to end of pair)
    u32 lanes = 0;
    bool sure = false;      // true for LQ/LQI/LQD/MFP (always writes); false for MOVE/MR32/MFIR/ThroughCop2
    bool uses_cop2 = false; // true if ThroughCop2 helper is used
};

LowerVfWrite AnalyzeLowerWrite(u32 lower, u32 upper) {
    LowerVfWrite w{};
    if (upper & 0x80000000u) return w;
    const u32 op = lower >> 25, dest = Field(lower, 21, 4), it = Field(lower, 16, 5);
    if (op == 0x00) { if (it > 0) { w.reg = int(it); w.lanes = dest; w.sure = true; } return w; }
    if (op != 0x40) return w;
    const u32 funct = lower & 0x3F;
    if (funct >= 0x30 && funct <= 0x35) return w;
    if (funct < 0x3C) { w.uses_cop2 = true; if (it > 0) { w.reg = int(it); w.lanes = dest; } return w; }
    const u32 idx = SpecialIndex(lower);
    if (idx == 0x34 || idx == 0x36 || idx == 0x64) {
        if (it > 0) { w.reg = int(it); w.lanes = dest; w.sure = true; }
        return w;
    }
    if (idx == 0x30 || idx == 0x31 || idx == 0x3D) {
        if (it > 0) { w.reg = int(it); w.lanes = dest; w.sure = false; }
        return w;
    }
    // Handled natively without ThroughCop2:
    if (idx == 0x35 || idx == 0x37 || idx == 0x3E || idx == 0x3F || idx == 0x3C ||
        idx == 0x68 || idx == 0x69 || idx == 0x6C || idx == 0x38 || idx == 0x39 ||
        idx == 0x3A || idx == 0x3B || idx == 0x7B || IsEfuLower(lower)) {
        return w;
    }
    // R* (0x40..0x43) or unknown special -> ThroughCop2
    w.uses_cop2 = true;
    if (it > 0) { w.reg = int(it); w.lanes = dest; }
    return w;
}

bool ReadsStatus(u32 lower, u32 upper) {
    if (upper & 0x80000000u) return false;
    const u32 op = lower >> 25;
    return op >= 0x14 && op <= 0x17;
}
bool ReadsMacOnly(u32 lower, u32 upper) {
    if (upper & 0x80000000u) return false;
    const u32 op = lower >> 25;
    return op == 0x18 || op == 0x1A || op == 0x1B;
}
bool ReadsMacOrStatus(u32 lower, u32 upper) { return ReadsStatus(lower, upper) || ReadsMacOnly(lower, upper); }

// ------------------------------------------------------------------ JIT program compiler

using VuJitFn = void (*)(Vu* v, VuRunState* s, u64 limit);

struct JitProgram {
    VuJitFn fn = nullptr;
    u64 hash = 0;
    std::vector<std::pair<u32, std::vector<u32>>> runs;     // exact words verified on lookup
};

// Emit ClampLanes(reg) using `tmp` (DAZ+FTZ active: clamp exponent 255 to +-kMax).
void EmitClampLanes(Asm& a, Xmm reg, Xmm tmp) {
    a.Movdqa(tmp, reg);
    a.PandConst(tmp, kConstAbsMask);
    a.Pxor(reg, tmp);                       // sign bits
    a.PminudConst(tmp, kConstMaxFinite);    // min(|v|, kMax)
    a.Por(reg, tmp);
}

// Emit CleanLanes(reg) using `tmp1`, `tmp2` (flushes denormals & clamps inf/NaN).
void EmitCleanLanes(Asm& a, Xmm reg, Xmm tmp1, Xmm tmp2) {
    a.Movdqa(tmp1, reg);
    a.PandConst(tmp1, kConstAbsMask);       // magnitude
    a.Pxor(reg, tmp1);                      // sign
    a.MovdqaConst(tmp2, kConstMinNormal);
    a.Pcmpgtd(tmp2, tmp1);                  // 0x00800000 > magnitude -> denormal mask
    a.PminudConst(tmp1, kConstMaxFinite);   // clamped magnitude
    a.Pandn(tmp2, tmp1);                    // (~denormal) & clamped
    a.Por(reg, tmp2);
}

// Emit OrderLanes(reg) in place using `tmp` (for MAX/MINI sign-magnitude ordering).
void EmitOrderLanes(Asm& a, Xmm reg, Xmm tmp) {
    a.Movdqa(tmp, reg);
    a.PsradImm(tmp, 31);                    // negative mask (-1 or 0)
    a.PandConst(reg, kConstAbsMask);        // magnitude
    a.Pxor(reg, tmp);
    a.Psubd(reg, tmp);
}

// Blend `val` into memory `[base + disp]` using `dest` lane mask (uses `tmp1`, `tmp2`).
void EmitBlendStore(Asm& a, Reg base, i32 disp, u32 dest, Xmm val, Xmm tmp1, Xmm tmp2) {
    if (dest == 0) return;
    if (dest == 15) {
        a.MovdquStore(base, disp, val);
        return;
    }
    a.MovdquLoad(tmp1, base, disp);
    a.MovdqaConst(tmp2, kConstLaneMask + i32(dest) * 16);
    a.Pand(val, tmp2);
    a.Pandn(tmp2, tmp1);
    a.Por(val, tmp2);
    a.MovdquStore(base, disp, val);
}

// Emit MAC/STATUS flag computation from `bits` (clobbers `bits`, `tmp`, `rax`, `rcx`, `rdx`).
// mode: 1 = FlagsOf (MAC + STATUS), 2 = StickyFlagsOf (STATUS sticky only), 3 = MacFlagsOf (MAC only).
void EmitFlagsFromXmm(Asm& a, const VuJitAccess::Layout& L, u32 dest, int mode, Xmm bits, Xmm tmp) {
    if (mode == 2) {
        // StickyFlagsOf: no shuffle needed, mask bits in order x=1, y=2, z=4, w=8.
        const u32 klanes = ((dest & 8u) ? 1u : 0u) | ((dest & 4u) ? 2u : 0u) |
                           ((dest & 2u) ? 4u : 0u) | ((dest & 1u) ? 8u : 0u);
        a.Movmskps(RDX, bits);              // sign bits
        a.PandConst(bits, kConstAbsMask);
        a.Pxor(tmp, tmp);
        a.Pcmpeqd(bits, tmp);
        a.Movmskps(RAX, bits);              // zero bits
        a.And32Imm(RAX, klanes);
        a.And32Imm(RDX, klanes);
        a.Test32(RAX, RAX);
        a.Setcc(0x95, RAX);                 // zero != 0 -> 1
        a.Test32(RDX, RDX);
        a.Setcc(0x95, RDX);                 // sign != 0 -> 1
        a.Shl32Imm(RDX, 1);
        a.Or32(RAX, RDX);
        a.Shl32Imm(RAX, 6);
        a.Load32(RCX, RBX, L.status_latest);
        a.Or32(RCX, RAX);
        a.Store32(RBX, L.status_latest, RCX);
        return;
    }
    // Reverse lanes (w,z,y,x -> x in bit 3, y in 2, z in 1, w in 0) so movmskps matches dest!
    a.Pshufd(bits, bits, 0x1B);             // _MM_SHUFFLE(0, 1, 2, 3) = 0x1B
    a.Movmskps(RDX, bits);                  // sign
    a.PandConst(bits, kConstAbsMask);
    a.Pxor(tmp, tmp);
    a.Pcmpeqd(bits, tmp);
    a.Movmskps(RAX, bits);                  // zero
    a.And32Imm(RAX, dest);
    a.And32Imm(RDX, dest);
    a.Shl32Imm(RDX, 4);
    a.Or32(RAX, RDX);                       // m = (zero & dest) | ((sign & dest) << 4)
    a.Store32(RBX, L.mac_latest, RAX);
    if (mode == 1) {
        a.Mov32(RCX, RAX);
        a.And32Imm(RCX, 0x0Fu);
        a.Test32(RCX, RCX);
        a.Setcc(0x95, RCX);                 // (m & 0xF) ? 1 : 0
        a.And32Imm(RAX, 0xF0u);
        a.Test32(RAX, RAX);
        a.Setcc(0x95, RAX);                 // (m & 0xF0) ? 1 : 0
        a.Shl32Imm(RAX, 1);
        a.Or32(RAX, RCX);                   // low
        a.Mov32(RDX, RAX);
        a.Shl32Imm(RDX, 6);
        a.Or32(RAX, RDX);                   // low | (low << 6)
        a.Load32(RCX, RBX, L.status_latest);
        a.And32Imm(RCX, ~3u);
        a.Or32(RCX, RAX);
        a.Store32(RBX, L.status_latest, RCX);
    }
}

void EmitLandFlagsIfAny(Asm& a, const VuJitAccess::Layout& L) {
    const int skip = a.NewLabel();
    a.CmpMemImm32(RBX, L.flag_count, 0);
    a.Jcc(0x84, skip);                      // je skip
    a.CallVU64(&VuJitAccess::LandFlagsHelper, R14);
    a.Bind(skip);
}

void EmitPushFlagQueue(Asm& a, const VuJitAccess::Layout& L, bool sets_mac, bool sets_clip) {
    const int room = a.NewLabel();
    a.CmpMemImm32(RBX, L.flag_count, 8);
    a.Jcc(0x82, room);                      // jb room
    a.CallVU64(&VuJitAccess::LandFlagsHelper, R14);
    a.Bind(room);

    const int full = a.NewLabel();
    a.Load32(RCX, RBX, L.flag_count);
    a.Cmp32Imm(RCX, 8);
    a.Jcc(0x83, full);                      // jae full

    // slot = (flag_head_ + flag_count_) & 7; ++flag_count_
    a.Load32(RAX, RBX, L.flag_head);
    a.Add32(RAX, RCX);
    a.And32Imm(RAX, 7u);
    a.Add32Imm(RCX, 1);
    a.Store32(RBX, L.flag_count, RCX);

    // rdx = &v->flag_queue_[slot]
    a.Imul32Imm(RAX, RAX, L.fw_size);
    a.Lea64(RDX, RBX, L.flag_queue);
    a.Rex(true, RAX, 0, RDX); a.E1(0x01); a.ModRmReg(RAX, RDX); // add rdx, rax

    // f.ready = cyc + 4
    a.Lea64(RCX, R14, 4);
    a.Store64(RDX, L.fw_ready, RCX);
    if (sets_mac) {
        a.Load32(RCX, RBX, L.mac_latest);
        a.Store32(RDX, L.fw_mac, RCX);
        a.Load32(RCX, RBX, L.status_latest);
        a.Store32(RDX, L.fw_status, RCX);
    } else {
        a.StoreMemImm32(RDX, L.fw_mac, 0);
        a.StoreMemImm32(RDX, L.fw_status, 0);
    }
    if (sets_clip) {
        a.Load32(RCX, RBX, L.clip_latest);
        a.Store32(RDX, L.fw_clip, RCX);
    } else {
        a.StoreMemImm32(RDX, L.fw_clip, 0);
    }
    a.StoreMemImm8(RDX, L.fw_sets_mac, sets_mac ? 1 : 0);
    a.StoreMemImm8(RDX, L.fw_sets_clip, sets_clip ? 1 : 0);
    a.Bind(full);
}

// Compute reachable pairs from `entry` in `micro` (mirrors vu.cpp's Reachable).
std::vector<u32> ReachableFrom(const Vu::Span& micro, u32 entry) {
    const u32 mask = u32(micro.size() - 1);
    std::vector<u8> seen(micro.size() / 8, 0);
    std::vector<std::pair<u32, bool>> work{{entry, true}};
    while (!work.empty()) {
        const auto [pc, follow] = work.back();
        work.pop_back();
        u8& mark = seen[pc / 8];
        if ((mark & 1) || (!follow && mark)) continue;
        mark |= follow ? 1 : 2;
        if (!follow) continue;
        u32 lower, upper;
        std::memcpy(&lower, micro.data() + pc, 4);
        std::memcpy(&upper, micro.data() + pc + 4, 4);
        const u32 nxt = (pc + 8) & mask;
        const BranchInfo br = DecodeBranch(lower, upper);
        if (upper & 0x40000000u) {
            work.push_back({nxt, false});
        } else if (br.is_branch) {
            work.push_back({nxt, false});
            if (br.is_static) work.push_back({(pc + 8 + u32(Imm11(lower) * 8)) & mask, true});
            if (br.conditional) work.push_back({(pc + 16) & mask, true});
        } else {
            work.push_back({nxt, true});
        }
    }
    std::vector<u32> pcs;
    for (u32 i = 0; i < seen.size(); ++i)
        if (seen[i]) pcs.push_back(i * 8);
    return pcs;
}

std::unique_ptr<JitProgram> CompileProgram(const Vu::Span& micro, int unit, u32 entry, bool fast, ExecArena& arena) {
    const u32 mask = u32(micro.size() - 1);
    const u32 data_mask = unit ? 0x3FFu : 0xFFu;
    const std::vector<u32> pcs = ReachableFrom(micro, entry);
    if (pcs.empty()) return nullptr;

    std::unordered_map<u32, std::pair<u32, u32>> pair_map;
    pair_map.reserve(pcs.size() * 2);
    for (u32 pc : pcs) {
        u32 lo, hi;
        std::memcpy(&lo, micro.data() + pc, 4);
        std::memcpy(&hi, micro.data() + pc + 4, 4);
        pair_map[pc] = {lo, hi};
    }

    // Build contiguous code runs & hash (for cache deduplication & verification).
    auto prog = std::make_unique<JitProgram>();
    u64 h = 1469598103934665603ull ^ (u64(unit) << 56) ^ (u64(fast ? 1 : 0) << 55) ^ entry;
    for (u32 pc : pcs) {
        const auto [lo, hi] = pair_map[pc];
        h = (h ^ pc) * 1099511628211ull;
        h = (h ^ lo) * 1099511628211ull;
        h = (h ^ hi) * 1099511628211ull;
        if (!prog->runs.empty() && prog->runs.back().first + 4 * prog->runs.back().second.size() == pc) {
            prog->runs.back().second.push_back(lo);
            prog->runs.back().second.push_back(hi);
        } else {
            prog->runs.push_back({pc, {lo, hi}});
        }
    }
    prog->hash = h;

    // Fast mode eligibility (VU1 only, never reads STATUS).
    // If the reachable code contains an indirect JR/JALR, conservatively keep
    // MAC flags because the jump target may read MAC (mirrors vurecomp's mac_live).
    bool fast_no_status = false;
    bool fast_no_mac = false;
    if (fast && unit == 1) {
        bool any_status = false, any_mac = false, any_dynamic_branch = false;
        for (u32 pc : pcs) {
            const auto [lo, hi] = pair_map[pc];
            if (ReadsStatus(lo, hi)) { any_status = true; break; }
            if (ReadsMacOnly(lo, hi)) any_mac = true;
            const BranchInfo br = DecodeBranch(lo, hi);
            if (br.is_branch && !br.is_static) any_dynamic_branch = true;
        }
        if (!any_status) {
            fast_no_status = true;
            fast_no_mac = !any_mac && !any_dynamic_branch;
        }
    }

    // Split into basic blocks (exact mirror of vurecomp.py's blocks_of).
    std::unordered_set<u32> leaders;
    leaders.insert(entry);
    for (u32 pc : pcs) {
        const auto [lo, hi] = pair_map[pc];
        const BranchInfo br = DecodeBranch(lo, hi);
        if (br.is_branch) {
            if (br.is_static) {
                const u32 tgt = (pc + 8 + u32(Imm11(lo) * 8)) & mask;
                if (pair_map.count(tgt)) leaders.insert(tgt);
            }
            if (!br.conditional) leaders.insert((pc + 16) & mask);
        }
        if (hi & 0x40000000u) leaders.insert((pc + 16) & mask);
    }

    std::vector<std::vector<u32>> blocks;
    u32 prev_pc = kNone;
    bool ends_block = false;
    for (u32 pc : pcs) {
        if (blocks.empty() || leaders.count(pc) || ends_block || prev_pc + 8 != pc) {
            blocks.emplace_back();
        }
        blocks.back().push_back(pc);
        const auto it_before = pair_map.find((pc - 8) & mask);
        ends_block = false;
        if (it_before != pair_map.end()) {
            const auto [blo, bhi] = it_before->second;
            const BranchInfo bbr = DecodeBranch(blo, bhi);
            if ((bbr.is_branch && !bbr.conditional) || (bhi & 0x40000000u)) ends_block = true;
        }
        prev_pc = pc;
    }

    const auto& L = VuJitAccess::Offsets();
    Asm a;

    // Prologue
    a.Push(RBX);
    a.Push(RBP);
    a.Push(R12);
    a.Push(R13);
    a.Push(R14);
    a.Push(R15);
#if defined(_WIN32)
    a.Push(RDI);
    a.Push(RSI);
#endif
    a.Sub64Imm(RSP, kFrameSize);

#if defined(_WIN32)
    a.Mov64(RBX, RCX);      // v
    a.Mov64(R12, RDX);      // s
    a.Mov64(R13, R8);       // limit
#else
    a.Mov64(RBX, RDI);      // v
    a.Mov64(R12, RSI);      // s
    a.Mov64(R13, RDX);      // limit
#endif

    a.Load64(RBP, RBX, L.data_p);
    a.Load64(R14, RBX, L.cycle);
    a.Load64(R15, R12, L.s_count);
    a.Load32(RAX, R12, L.s_delayed);
    a.Store32(RSP, kOffDelayed, RAX);
    a.Load8Z(RAX, R12, L.s_stopping);
    a.Store32(RSP, kOffStopping, RAX);

    // Assign labels to every block and the common exit epilogue.
    std::unordered_map<u32, int> block_labels;
    for (const auto& blk : blocks) block_labels[blk[0]] = a.NewLabel();
    const int exit_label = a.NewLabel();

    // Jump straight to `entry` block.
    a.Jmp(block_labels[entry]);

    // Helper: leave block with `s->pc = target_pc` (or dynamic reg) and exit to host.
    auto emit_leave_static = [&](u32 target_pc, bool done) {
        a.StoreMemImm32(R12, L.s_pc, target_pc);
        if (done) a.StoreMemImm8(R12, L.s_done, 1);
        a.Jmp(exit_label);
    };
    auto emit_goto_or_leave = [&](u32 target_pc) {
        const auto it = block_labels.find(target_pc);
        if (it != block_labels.end()) {
            a.Jmp(it->second);
        } else {
            emit_leave_static(target_pc, false);
        }
    };

    // Emit each basic block.
    for (const auto& blk : blocks) {
        const std::size_t n = blk.size();
        a.Bind(block_labels[blk[0]]);

        // Limit check: if (count + n > limit) { s->pc = blk[0]; return; }
        const int limit_ok = a.NewLabel();
        a.Lea64(RAX, R15, i32(n));
        a.Cmp64(RAX, R13);
        a.Jcc(0x86, limit_ok);              // jbe limit_ok
        emit_leave_static(blk[0], false);
        a.Bind(limit_ok);

        // Precompute per-pair metadata for needless_wait, dead_flags, and untimed_writes.
        std::vector<ReadList> reads_vec(n);
        std::vector<UpperInfo> upper_vec(n);
        std::vector<LowerVfWrite> lower_vec(n);
        std::vector<bool> is_exit(n, false);
        std::vector<bool> dead_flag(n, false);

        for (std::size_t i = 0; i < n; ++i) {
            const auto [lo, hi] = pair_map[blk[i]];
            CollectUpperReads(hi, reads_vec[i]);
            if (!(hi & 0x80000000u)) CollectLowerReads(lo, reads_vec[i]);
            upper_vec[i] = AnalyzeUpper(hi);
            lower_vec[i] = AnalyzeLowerWrite(lo, hi);
            const bool has_after = i > 0;
            const bool may_stop = !has_after || ((pair_map[blk[i - 1]].second & 0x40000000u) != 0);
            const bool may_branch = !has_after || DecodeBranch(pair_map[blk[i - 1]].first, pair_map[blk[i - 1]].second).is_branch;
            if (may_stop || may_branch || i + 1 == n) is_exit[i] = true;
        }

        // Exact dead_flags within block (matches vurecomp.py's dead_flags, skipping pair 0).
        if (!fast_no_mac) {
            std::vector<std::size_t> branch_exits;
            for (std::size_t k = 1; k < n; ++k) {
                const auto [blo, bhi] = pair_map[blk[k - 1]];
                if (DecodeBranch(blo, bhi).is_branch) branch_exits.push_back(k);
            }
            for (std::size_t i = 1; i < n; ++i) {
                if (!upper_vec[i].sets_flags || upper_vec[i].sets_clip) continue;
                std::size_t j = n;
                for (std::size_t k = i + 1; k < n; ++k) {
                    if (upper_vec[k].sets_flags && !upper_vec[k].sets_clip) { j = k; break; }
                }
                if (j >= n || j + 3 >= n) continue;
                bool has_side_exit = false;
                for (std::size_t k : branch_exits)
                    if (i <= k && k < j + 3) { has_side_exit = true; break; }
                if (has_side_exit) continue;
                bool read_between = false;
                for (std::size_t k = i + 1; k < j + 4; ++k) {
                    const auto [klo, khi] = pair_map[blk[k]];
                    if (ReadsMacOrStatus(klo, khi)) { read_between = true; break; }
                }
                if (!read_between) dead_flag[i] = true;
            }
        }

        // Compute waits per pair (needless_wait) so untimed_writes knows what is waited on.
        int written_at[32][4];
        std::memset(written_at, -1, sizeof written_at);
        std::vector<std::vector<std::pair<int, int>>> pair_waits(n);
        for (std::size_t i = 0; i < n; ++i) {
            bool seen_wait[32][4] = {};
            for (int ri = 0; ri < reads_vec[i].n; ++ri) {
                const int r = int(reads_vec[i].reg[ri]);
                const u32 lanes = reads_vec[i].lanes[ri];
                for (int lane = 0; lane < 4; ++lane) {
                    if (!(lanes & (8u >> lane)) || r == 0 || seen_wait[r][lane]) continue;
                    const int wj = written_at[r][lane];
                    const bool needless = (wj >= 0) ? (int(i) - wj >= 4) : (i >= 3);
                    if (!needless) {
                        seen_wait[r][lane] = true;
                        pair_waits[i].push_back({r, lane});
                    }
                }
            }
            if (lower_vec[i].reg > 0) {
                for (int lane = 0; lane < 4; ++lane)
                    if (lower_vec[i].lanes & (8u >> lane)) written_at[lower_vec[i].reg][lane] = int(i);
            }
            if (upper_vec[i].target > 0) {
                for (int lane = 0; lane < 4; ++lane)
                    if (upper_vec[i].written_lanes & (8u >> lane)) written_at[upper_vec[i].target][lane] = int(i);
            }
        }

        // untimed_writes: whether lower / upper vf_ready_ stores are needed at pair j.
        auto write_time_needed = [&](std::size_t j, int r, u32 lanes) -> bool {
            if (r <= 0 || lanes == 0) return false;
            for (std::size_t e = j; e <= std::min(n - 1, j + 2); ++e)
                if (is_exit[e]) return true;
            for (int lane = 0; lane < 4; ++lane) {
                if (!(lanes & (8u >> lane))) continue;
                for (std::size_t i = j + 1; i < std::min(n, j + 4); ++i) {
                    for (const auto& [wr, wl] : pair_waits[i])
                        if (wr == r && wl == lane) return true;
                    const bool sure_lower = lower_vec[i].sure && lower_vec[i].reg == r &&
                                            ((lower_vec[i].lanes & (8u >> lane)) != 0);
                    const bool sure_upper = upper_vec[i].target == r &&
                                            ((upper_vec[i].written_lanes & (8u >> lane)) != 0);
                    if (sure_lower || sure_upper) break;
                }
            }
            return false;
        };

        // Per-block clean-field tracking (vf[1..31] + acc at index 32).
        bool clean[33][4] = {};
        for (int lane = 0; lane < 4; ++lane) clean[0][lane] = true;

        // Emit each pair in the block.
        for (std::size_t i = 0; i < n; ++i) {
            const u32 pc = blk[i];
            const auto [lo, hi] = pair_map[pc];
            const bool immediate = (hi & 0x80000000u) != 0;
            const bool end_bit = (hi & 0x40000000u) != 0;
            const BranchInfo br = DecodeBranch(lo, hi);
            const UpperInfo& ui = upper_vec[i];
            const LowerVfWrite& lw = lower_vec[i];

            const bool q_waits = !immediate && (IsDivideLower(lo) || IsWaitLower(lo, 0x3B));
            const bool p_waits = !immediate && (IsEfuLower(lo) || IsWaitLower(lo, 0x7B));

            // 1. Stalls & Issue
            if (!pair_waits[i].empty() || q_waits || p_waits) {
                for (const auto& [r, lane] : pair_waits[i]) {
                    a.Load64(RAX, RBX, L.vf_ready + (r * 4 + lane) * 8);
                    a.Cmp64(R14, RAX);
                    a.Cmovb64(R14, RAX);
                }
                if (q_waits) {
                    const int skip_q = a.NewLabel();
                    a.CmpMemImm8(RBX, L.q_busy, 0);
                    a.Jcc(0x84, skip_q);
                    a.Load64(RAX, RBX, L.q_ready);
                    a.Cmp64(R14, RAX);
                    a.Cmovb64(R14, RAX);
                    a.Bind(skip_q);
                }
                if (p_waits) {
                    const int skip_p = a.NewLabel();
                    a.CmpMemImm8(RBX, L.p_busy, 0);
                    a.Jcc(0x84, skip_p);
                    a.Load64(RAX, RBX, L.p_ready);
                    a.Cmp64(R14, RAX);
                    a.Cmovb64(R14, RAX);
                    a.Bind(skip_p);
                }
            }

            // Land Q/P when pair can observe them (same condition as vurecomp.py).
            const bool is_mfp = !immediate && IsSpecialLower(lo) && SpecialIndex(lo) == 0x64;
            const bool is_mtir = !immediate && IsSpecialLower(lo) && SpecialIndex(lo) == 0x3C;
            const bool reads_q = ui.is_fmac && ui.fmac.operand == 4;
            const bool lands_qp = q_waits || p_waits || reads_q || is_mfp || is_mtir || lw.uses_cop2 ||
                                  (!ui.is_fmac && !ui.is_opmsub && !ui.is_opmula && !ui.is_itof &&
                                   !ui.is_ftoi && !ui.is_abs && !ui.is_nop && !ui.sets_clip);
            if (lands_qp) {
                const int no_land = a.NewLabel();
                a.Cmp64Mem(RBX, L.qp_due, R14);     // cmp [v.qp_due_], r14
                a.Jcc(0x87, no_land);               // ja no_land (qp_due_ > cyc)
                a.CallVU64(&VuJitAccess::LandNowHelper, R14);
                a.Bind(no_land);
            }

            // 2. Lower instruction
            if (br.is_branch) {
                a.StoreMemImm32(RSP, kOffBranch, kNone);
            }
            if (!immediate) {
                const u32 op = lo >> 25;
                const u32 dest = Field(lo, 21, 4);
                const u32 it = Field(lo, 16, 5), is = Field(lo, 11, 5);
                const u32 target = (pc + 8 + u32(Imm11(lo) * 8)) & mask;

                auto emit_setvi = [&](u32 r, Reg val) {
                    if (r > 0 && r < 16) {
                        a.And32Imm(val, 0xFFFFu);
                        a.Store32(RBX, L.vc + i32(r * 4), val);
                    }
                };
                auto emit_setvi_imm = [&](u32 r, u32 val) {
                    if (r > 0 && r < 16) {
                        a.StoreMemImm32(RBX, L.vc + i32(r * 4), val & 0xFFFFu);
                    }
                };
                auto emit_load_qaddr = [&](Reg dst, u32 base_vi, i32 imm_off) {
                    a.Load32(dst, RBX, L.vc + i32(base_vi * 4));
                    if (imm_off != 0) a.Add32Imm(dst, imm_off);
                    a.And32Imm(dst, data_mask);
                    a.Shl32Imm(dst, 4);
                };

                if (op == 0x40) {
                    const u32 funct = lo & 0x3F;
                    if (funct >= 0x30 && funct <= 0x35) {
                        const u32 id = Field(lo, 6, 5);
                        if (funct == 0x32) {        // IADDI
                            const i32 imm = (id & 0x10) ? i32(id) - 32 : i32(id);
                            if (it > 0 && it < 16) {
                                a.Load32(RAX, RBX, L.vc + i32(is * 4));
                                a.Add32Imm(RAX, imm);
                                emit_setvi(it, RAX);
                            }
                        } else if (id > 0 && id < 16) {
                            a.Load32(RAX, RBX, L.vc + i32(is * 4));
                            a.Load32(RCX, RBX, L.vc + i32(it * 4));
                            if (funct == 0x30) a.Add32(RAX, RCX);
                            else if (funct == 0x31) a.Sub32(RAX, RCX);
                            else if (funct == 0x34) a.And32(RAX, RCX);
                            else a.Or32(RAX, RCX);
                            emit_setvi(id, RAX);
                        }
                    } else if (funct < 0x3C) {
                        a.CallVU32U32(&VuJitAccess::LowerCop2Begin, lo, it | (dest << 5));
                    } else {
                        const u32 idx = SpecialIndex(lo);
                        const u32 fsf = Field(lo, 21, 2);
                        const u32 ftf = Field(lo, 23, 2);
                        if (idx == 0x34) {          // LQI
                            if (it > 0) {
                                emit_load_qaddr(RAX, is, 0);
                                a.MovdquLoadSib(XMM0, RBP, RAX);
                                a.MovdquStore(RSP, kOffPendingVal, XMM0);
                            }
                            if (is > 0 && is < 16) {
                                a.Load32(RAX, RBX, L.vc + i32(is * 4));
                                a.Add32Imm(RAX, 1);
                                emit_setvi(is, RAX);
                            }
                        } else if (idx == 0x35) {   // SQI
                            emit_load_qaddr(RAX, it, 0);
                            if (dest == 15) {
                                a.MovdquLoad(XMM0, RBX, L.vf + i32(is * 16));
                                a.MovdquStoreSib(RBP, RAX, XMM0);
                            } else if (dest != 0) {
                                a.MovdquLoad(XMM0, RBX, L.vf + i32(is * 16));
                                a.MovdquLoadSib(XMM1, RBP, RAX);
                                a.MovdqaConst(XMM2, kConstLaneMask + i32(dest) * 16);
                                a.Pand(XMM0, XMM2);
                                a.Pandn(XMM2, XMM1);
                                a.Por(XMM0, XMM2);
                                a.MovdquStoreSib(RBP, RAX, XMM0);
                            }
                            if (it > 0 && it < 16) {
                                a.Load32(RAX, RBX, L.vc + i32(it * 4));
                                a.Add32Imm(RAX, 1);
                                emit_setvi(it, RAX);
                            }
                        } else if (idx == 0x36) {   // LQD
                            if (is > 0 && is < 16) {
                                a.Load32(RAX, RBX, L.vc + i32(is * 4));
                                a.Add32Imm(RAX, -1);
                                emit_setvi(is, RAX);
                            }
                            if (it > 0) {
                                emit_load_qaddr(RAX, is, 0);
                                a.MovdquLoadSib(XMM0, RBP, RAX);
                                a.MovdquStore(RSP, kOffPendingVal, XMM0);
                            }
                        } else if (idx == 0x37) {   // SQD
                            if (it > 0 && it < 16) {
                                a.Load32(RAX, RBX, L.vc + i32(it * 4));
                                a.Add32Imm(RAX, -1);
                                emit_setvi(it, RAX);
                            }
                            emit_load_qaddr(RAX, it, 0);
                            if (dest == 15) {
                                a.MovdquLoad(XMM0, RBX, L.vf + i32(is * 16));
                                a.MovdquStoreSib(RBP, RAX, XMM0);
                            } else if (dest != 0) {
                                a.MovdquLoad(XMM0, RBX, L.vf + i32(is * 16));
                                a.MovdquLoadSib(XMM1, RBP, RAX);
                                a.MovdqaConst(XMM2, kConstLaneMask + i32(dest) * 16);
                                a.Pand(XMM0, XMM2);
                                a.Pandn(XMM2, XMM1);
                                a.Por(XMM0, XMM2);
                                a.MovdquStoreSib(RBP, RAX, XMM0);
                            }
                        } else if (idx == 0x3E) {   // ILWR
                            for (int lane = 0; lane < 4; ++lane) {
                                if (dest & (8u >> lane)) {
                                    if (it > 0 && it < 16) {
                                        emit_load_qaddr(RAX, is, 0);
                                        a.Load32Sib(RCX, RBP, RAX, lane * 4);
                                        emit_setvi(it, RCX);
                                    }
                                    break;
                                }
                            }
                        } else if (idx == 0x3F) {   // ISWR
                            if (dest != 0) {
                                emit_load_qaddr(RAX, is, 0);
                                a.Load32(RCX, RBX, L.vc + i32(it * 4));
                                a.And32Imm(RCX, 0xFFFFu);
                                for (int lane = 0; lane < 4; ++lane)
                                    if (dest & (8u >> lane)) a.Store32Sib(RBP, RAX, lane * 4, RCX);
                            }
                        } else if (idx == 0x64) {   // MFP
                            if (it > 0) {
                                a.MovdFromMem(XMM0, RBX, L.p);
                                a.Pshufd(XMM0, XMM0, 0x00);
                                a.MovdquStore(RSP, kOffPendingVal, XMM0);
                            }
                        } else if (idx == 0x68) {   // XTOP
                            if (it > 0 && it < 16) { a.Load32(RAX, RBX, L.top); emit_setvi(it, RAX); }
                        } else if (idx == 0x69) {   // XITOP
                            if (it > 0 && it < 16) { a.Load32(RAX, RBX, L.itop); emit_setvi(it, RAX); }
                        } else if (idx == 0x6C) {   // XGKICK
                            a.Load32(RCX, RBX, L.vc + i32(is * 4));
                            a.CallVU32(&VuJitAccess::KickHelper, RCX);
                        } else if (IsEfuLower(lo)) {
                            a.CallVU32U64(&VuJitAccess::EfuHelper, lo, R14);
                        } else if (idx == 0x38 || idx == 0x39 || idx == 0x3A) { // DIV, SQRT, RSQRT
                            const u32 kind = idx == 0x38 ? 0u : idx == 0x39 ? 1u : 2u;
                            const u32 packed = is | (fsf << 5) | (it << 7) | (ftf << 12) | (kind << 14);
                            a.CallVU32U64(&VuJitAccess::DivHelper, packed, R14);
                        } else if (idx == 0x30 || idx == 0x31 || idx == 0x3D) { // MOVE, MR32, MFIR
                            if (it > 0) {
                                if (idx == 0x30) {
                                    a.MovdquLoad(XMM0, RBX, L.vf + i32(is * 16));
                                } else if (idx == 0x31) {
                                    a.MovdquLoad(XMM0, RBX, L.vf + i32(is * 16));
                                    a.Pshufd(XMM0, XMM0, 0x39);     // _MM_SHUFFLE(0, 3, 2, 1)
                                } else {
                                    a.Load32(RAX, RBX, L.vc + i32(is * 4));
                                    a.Movsx16(RAX, RAX);
                                    a.MovdFromReg(XMM0, RAX);
                                    a.Pshufd(XMM0, XMM0, 0x00);
                                }
                                // HoldVf: blend with before; only mark pending if changed!
                                a.MovdquLoad(XMM1, RBX, L.vf + i32(it * 16));
                                a.MovdqaConst(XMM2, kConstLaneMask + i32(dest) * 16);
                                a.Pand(XMM0, XMM2);
                                a.Pandn(XMM2, XMM1);
                                a.Por(XMM0, XMM2);          // after
                                a.Movdqa(XMM2, XMM0);
                                a.Pcmpeqd(XMM2, XMM1);
                                a.Pmovmskb(RAX, XMM2);
                                a.StoreMemImm32(RSP, kOffPendingVf, kNone);
                                const int same = a.NewLabel();
                                a.Cmp32Imm(RAX, 0xFFFF);
                                a.Jcc(0x84, same);
                                a.StoreMemImm32(RSP, kOffPendingVf, it);
                                a.MovdquStore(RSP, kOffPendingVal, XMM0);
                                a.Bind(same);
                            }
                        } else if (idx == 0x3C) {   // MTIR
                            if (it > 0 && it < 16) {
                                a.Load32(RAX, RBX, L.vf + i32(is * 16 + fsf * 4));
                                emit_setvi(it, RAX);
                            }
                        } else if (idx == 0x3B || idx == 0x7B) {
                            // WAITQ / WAITP: handled by stall checks above.
                        } else {
                            a.CallVU32U32(&VuJitAccess::LowerCop2Begin, lo, it | (dest << 5));
                        }
                    }
                } else if (op == 0x00) {            // LQ
                    if (it > 0) {
                        emit_load_qaddr(RAX, is, Imm11(lo));
                        a.MovdquLoadSib(XMM0, RBP, RAX);
                        a.MovdquStore(RSP, kOffPendingVal, XMM0);
                    }
                } else if (op == 0x01) {            // SQ
                    emit_load_qaddr(RAX, it, Imm11(lo));
                    if (dest == 15) {
                        a.MovdquLoad(XMM0, RBX, L.vf + i32(is * 16));
                        a.MovdquStoreSib(RBP, RAX, XMM0);
                    } else if (dest != 0) {
                        a.MovdquLoad(XMM0, RBX, L.vf + i32(is * 16));
                        a.MovdquLoadSib(XMM1, RBP, RAX);
                        a.MovdqaConst(XMM2, kConstLaneMask + i32(dest) * 16);
                        a.Pand(XMM0, XMM2);
                        a.Pandn(XMM2, XMM1);
                        a.Por(XMM0, XMM2);
                        a.MovdquStoreSib(RBP, RAX, XMM0);
                    }
                } else if (op == 0x04) {            // ILW
                    for (int lane = 0; lane < 4; ++lane) {
                        if (dest & (8u >> lane)) {
                            if (it > 0 && it < 16) {
                                emit_load_qaddr(RAX, is, Imm11(lo));
                                a.Load32Sib(RCX, RBP, RAX, lane * 4);
                                emit_setvi(it, RCX);
                            }
                            break;
                        }
                    }
                } else if (op == 0x05) {            // ISW
                    if (dest != 0) {
                        emit_load_qaddr(RAX, is, Imm11(lo));
                        a.Load32(RCX, RBX, L.vc + i32(it * 4));
                        a.And32Imm(RCX, 0xFFFFu);
                        for (int lane = 0; lane < 4; ++lane)
                            if (dest & (8u >> lane)) a.Store32Sib(RBP, RAX, lane * 4, RCX);
                    }
                } else if (op == 0x08 || op == 0x09) {  // IADDIU / ISUBIU
                    if (it > 0 && it < 16) {
                        const u32 uimm = (Field(lo, 21, 4) << 11) | Field(lo, 0, 11);
                        a.Load32(RAX, RBX, L.vc + i32(is * 4));
                        a.Add32Imm(RAX, op == 0x08 ? i32(uimm) : -i32(uimm));
                        emit_setvi(it, RAX);
                    }
                } else if (op >= 0x10 && op <= 0x13) {  // FCEQ, FCSET, FCAND, FCOR
                    EmitLandFlagsIfAny(a, L);
                    const u32 low24 = lo & 0xFFFFFFu;
                    if (op == 0x11) {
                        a.StoreMemImm32(RBX, L.clip, low24);
                        a.StoreMemImm32(RBX, L.clip_latest, low24);
                    } else {
                        a.Load32(RAX, RBX, L.clip);
                        if (op == 0x10) {
                            a.And32Imm(RAX, 0xFFFFFFu);
                            a.Cmp32Imm(RAX, i32(low24));
                            a.Setcc(0x94, RAX);
                        } else if (op == 0x12) {
                            a.And32Imm(RAX, low24);
                            a.Test32(RAX, RAX);
                            a.Setcc(0x95, RAX);
                        } else {
                            a.Or32Imm(RAX, low24);
                            a.And32Imm(RAX, 0xFFFFFFu);
                            a.Cmp32Imm(RAX, 0xFFFFFF);
                            a.Setcc(0x94, RAX);
                        }
                        emit_setvi(1, RAX);
                    }
                } else if (op >= 0x14 && op <= 0x17) {  // FSEQ, FSSET, FSAND, FSOR
                    EmitLandFlagsIfAny(a, L);
                    const u32 imm = (Field(lo, 21, 1) << 11) | Field(lo, 0, 11);
                    if (op == 0x15) {
                        a.Load32(RAX, RBX, L.status);
                        a.And32Imm(RAX, 0x3Fu);
                        a.Or32Imm(RAX, imm & 0xFC0u);
                        a.Store32(RBX, L.status, RAX);
                        a.Load32(RAX, RBX, L.status_latest);
                        a.And32Imm(RAX, 0x3Fu);
                        a.Or32Imm(RAX, imm & 0xFC0u);
                        a.Store32(RBX, L.status_latest, RAX);
                    } else if (it > 0 && it < 16) {
                        a.Load32(RAX, RBX, L.status);
                        if (op == 0x14) {
                            a.And32Imm(RAX, 0xFFFu);
                            a.Cmp32Imm(RAX, i32(imm));
                            a.Setcc(0x94, RAX);
                        } else if (op == 0x16) {
                            a.And32Imm(RAX, imm);
                        } else {
                            a.Or32Imm(RAX, imm);
                            a.And32Imm(RAX, 0xFFFu);
                            a.Cmp32Imm(RAX, 0xFFF);
                            a.Setcc(0x94, RAX);
                        }
                        emit_setvi(it, RAX);
                    }
                } else if (op == 0x18 || op == 0x1A || op == 0x1B) {    // FMEQ, FMAND, FMOR
                    EmitLandFlagsIfAny(a, L);
                    if (it > 0 && it < 16) {
                        a.Load32(RAX, RBX, L.vc + i32(is * 4));
                        a.Load32(RCX, RBX, L.mac);
                        if (op == 0x18) {
                            a.And32Imm(RAX, 0xFFFFu);
                            a.And32Imm(RCX, 0xFFFFu);
                            a.Cmp32(RAX, RCX);
                            a.Setcc(0x94, RAX);
                        } else if (op == 0x1A) {
                            a.And32(RAX, RCX);
                        } else {
                            a.Or32(RAX, RCX);
                        }
                        emit_setvi(it, RAX);
                    }
                } else if (op == 0x1C) {            // FCGET
                    EmitLandFlagsIfAny(a, L);
                    if (it > 0 && it < 16) {
                        a.Load32(RAX, RBX, L.clip);
                        a.And32Imm(RAX, 0xFFFu);
                        emit_setvi(it, RAX);
                    }
                } else if (op == 0x20) {            // B
                    a.StoreMemImm32(RSP, kOffBranch, target);
                } else if (op == 0x21) {            // BAL
                    emit_setvi_imm(it, (pc + 16) / 8);
                    a.StoreMemImm32(RSP, kOffBranch, target);
                } else if (op == 0x24) {            // JR
                    a.Load32(RAX, RBX, L.vc + i32(is * 4));
                    a.Shl32Imm(RAX, 3);
                    a.And32Imm(RAX, mask);
                    a.Store32(RSP, kOffBranch, RAX);
                } else if (op == 0x25) {            // JALR
                    a.Load32(RAX, RBX, L.vc + i32(is * 4));
                    a.Shl32Imm(RAX, 3);
                    a.And32Imm(RAX, mask);
                    emit_setvi_imm(it, (pc + 16) / 8);
                    a.Store32(RSP, kOffBranch, RAX);
                } else if (op == 0x28 || op == 0x29 || (op >= 0x2C && op <= 0x2F)) {
                    a.Load32(RAX, RBX, L.vc + i32(is * 4));
                    a.Movsx16(RAX, RAX);
                    const int not_taken = a.NewLabel();
                    if (op == 0x28 || op == 0x29) {
                        a.Load32(RCX, RBX, L.vc + i32(it * 4));
                        a.Movsx16(RCX, RCX);
                        a.Cmp32(RAX, RCX);
                        a.Jcc(op == 0x28 ? 0x85 : 0x84, not_taken);     // jne / je
                    } else {
                        a.Cmp32Imm(RAX, 0);
                        // skip if condition FALSE: IBLTZ(0x2C)->jge(0x8D), IBGTZ(0x2D)->jle(0x8E),
                        // IBLEZ(0x2E)->jg(0x8F), IBGEZ(0x2F)->jl(0x8C)
                        const u8 skip_cc = op == 0x2C ? 0x8D : op == 0x2D ? 0x8E : op == 0x2E ? 0x8F : 0x8C;
                        a.Jcc(skip_cc, not_taken);
                    }
                    a.StoreMemImm32(RSP, kOffBranch, target);
                    a.Bind(not_taken);
                }
            }

            // 3. Upper instruction
            const u32 udest = Field(hi, 21, 4);
            const u32 uft = Field(hi, 16, 5), ufs = Field(hi, 11, 5), ufd = Field(hi, 6, 5);
            bool emit_push_flags = ui.sets_flags;
            int flag_mode = 1;  // 1 = FlagsOf, 2 = StickyFlagsOf, 3 = MacFlagsOf, 0 = none
            if (ui.sets_flags && !ui.sets_clip) {
                if (fast_no_mac) {
                    flag_mode = 0;
                    emit_push_flags = false;
                } else if (dead_flag[i]) {
                    flag_mode = fast_no_status ? 0 : 2;
                    emit_push_flags = false;
                } else if (fast_no_status) {
                    flag_mode = 3;
                }
            }

            if (ui.is_fmac) {
                const int op = ui.fmac.op;
                const int operand = ui.fmac.operand;
                const bool to_acc = ui.fmac.to_acc;
                const int to = to_acc ? -1 : int(ufd);

                // Determine known-clean operands in all lanes of udest.
                auto all_clean = [&](int r) {
                    for (int lane = 0; lane < 4; ++lane)
                        if ((udest & (8u >> lane)) && !clean[r][lane]) return false;
                    return true;
                };
                const bool a_clean = all_clean(int(ufs));
                const bool b_clean = operand < 4 ? clean[uft][operand]
                                   : operand == 6 ? all_clean(int(uft))
                                   : false;
                const bool acc_clean = all_clean(32);

                a.MovdquLoad(XMM0, RBX, L.vf + i32(ufs * 16));
                if (operand == 6) {
                    a.MovdquLoad(XMM1, RBX, L.vf + i32(uft * 16));
                } else if (operand == 4) {
                    a.MovdFromMem(XMM1, RBX, L.vc + kRegQ * 4);
                    a.Pshufd(XMM1, XMM1, 0x00);
                } else if (operand == 5) {
                    a.MovdFromMem(XMM1, RBX, L.vc + kRegI * 4);
                    a.Pshufd(XMM1, XMM1, 0x00);
                } else {
                    a.MovdFromMem(XMM1, RBX, L.vf + i32(uft * 16 + operand * 4));
                    a.Pshufd(XMM1, XMM1, 0x00);
                }

                if (op == lifted::kMax_ || op == lifted::kMini) {
                    a.Movdqa(XMM2, XMM0);
                    a.Movdqa(XMM3, XMM1);
                    EmitOrderLanes(a, XMM2, XMM4);
                    EmitOrderLanes(a, XMM3, XMM4);
                    if (op == lifted::kMax_) {
                        // take b where order(a) < order(b) i.e. order(b) > order(a)
                        a.Pcmpgtd(XMM3, XMM2);      // XMM3 = mask for taking b
                        a.Pand(XMM1, XMM3);
                        a.Pandn(XMM3, XMM0);
                        a.Por(XMM1, XMM3);
                        a.Movdqa(XMM0, XMM1);
                    } else {
                        // take b where order(b) < order(a) i.e. order(a) > order(b)
                        a.Pcmpgtd(XMM2, XMM3);      // XMM2 = mask for taking b
                        a.Pand(XMM1, XMM2);
                        a.Pandn(XMM2, XMM0);
                        a.Por(XMM1, XMM2);
                        a.Movdqa(XMM0, XMM1);
                    }
                } else {
                    if (!a_clean) EmitClampLanes(a, XMM0, XMM3);
                    if (!b_clean) EmitClampLanes(a, XMM1, XMM3);
                    if (op == lifted::kAdd) a.Addps(XMM0, XMM1);
                    else if (op == lifted::kSub) a.Subps(XMM0, XMM1);
                    else if (op == lifted::kMul) a.Mulps(XMM0, XMM1);
                    else {
                        a.Mulps(XMM0, XMM1);        // product in XMM0
                        a.MovdquLoad(XMM2, RBX, L.vacc);
                        if (!acc_clean) EmitClampLanes(a, XMM2, XMM3);
                        if (op == lifted::kMadd) a.Addps(XMM2, XMM0);
                        else a.Subps(XMM2, XMM0);
                        a.Movdqa(XMM0, XMM2);
                    }
                }

                if (ui.sets_flags && flag_mode != 0) {
                    a.Movdqa(XMM4, XMM0);
                    EmitFlagsFromXmm(a, L, udest, flag_mode, XMM4, XMM5);
                }

                if (to == 0) {
                    a.MovdquStore(RBX, L.discarded, XMM0);
                } else if (udest != 0) {
                    const i32 dst_off = to < 0 ? L.vacc : (L.vf + i32(to * 16));
                    EmitBlendStore(a, RBX, dst_off, udest, XMM0, XMM1, XMM2);
                }
            } else if (ui.is_opmula) {
                a.MovdquLoad(XMM0, RBX, L.vf + i32(ufs * 16));
                a.Pshufd(XMM0, XMM0, 0xC9);         // _MM_SHUFFLE(3, 0, 2, 1): y,z,x,w
                a.MovdquLoad(XMM1, RBX, L.vf + i32(uft * 16));
                a.Pshufd(XMM1, XMM1, 0xD2);         // _MM_SHUFFLE(3, 1, 0, 2): z,x,y,w
                EmitClampLanes(a, XMM0, XMM3);
                EmitClampLanes(a, XMM1, XMM3);
                a.Mulps(XMM0, XMM1);
                EmitBlendStore(a, RBX, L.vacc, udest & 0xEu, XMM0, XMM1, XMM2);
                if (flag_mode != 0) {
                    a.MovdquLoad(XMM4, RBX, L.vacc);
                    EmitFlagsFromXmm(a, L, udest, flag_mode, XMM4, XMM5);
                }
            } else if (ui.is_opmsub) {
                a.MovdquLoad(XMM0, RBX, L.vf + i32(ufs * 16));
                a.Pshufd(XMM0, XMM0, 0xC9);
                a.MovdquLoad(XMM1, RBX, L.vf + i32(uft * 16));
                a.Pshufd(XMM1, XMM1, 0xD2);
                EmitClampLanes(a, XMM0, XMM3);
                EmitClampLanes(a, XMM1, XMM3);
                a.Mulps(XMM0, XMM1);
                a.MovdquLoad(XMM2, RBX, L.vacc);
                EmitClampLanes(a, XMM2, XMM3);
                a.Subps(XMM2, XMM0);                // result in XMM2
                if (ufd == 0) {
                    a.PandConst(XMM2, kConstXyzMask);
                    a.MovdquStore(RBX, L.discarded, XMM2);
                    if (flag_mode != 0) {
                        EmitFlagsFromXmm(a, L, udest, flag_mode, XMM2, XMM5);
                    }
                } else {
                    EmitBlendStore(a, RBX, L.vf + i32(ufd * 16), udest & 0xEu, XMM2, XMM0, XMM1);
                    if (flag_mode != 0) {
                        a.MovdquLoad(XMM4, RBX, L.vf + i32(ufd * 16));
                        EmitFlagsFromXmm(a, L, udest, flag_mode, XMM4, XMM5);
                    }
                }
            } else if (ui.is_itof) {
                if (uft > 0 && udest != 0) {
                    a.MovdquLoad(XMM0, RBX, L.vf + i32(ufs * 16));
                    a.Cvtdq2ps(XMM0, XMM0);
                    if (ui.shift > 0) a.MulpsConst(XMM0, kConstItofInv + ui.shift * 16);
                    EmitBlendStore(a, RBX, L.vf + i32(uft * 16), udest, XMM0, XMM1, XMM2);
                }
            } else if (ui.is_ftoi) {
                if (uft > 0 && udest != 0) {
                    a.MovdquLoad(XMM0, RBX, L.vf + i32(ufs * 16));
                    EmitCleanLanes(a, XMM0, XMM1, XMM2);
                    if (ui.shift > 0) a.MulpsConst(XMM0, kConstFtoiScale + ui.shift * 16);
                    a.Movdqa(XMM1, XMM0);
                    a.CmppsConst(XMM1, kConstFtoiMax, 5);   // NLT: x >= 2147483648.0f
                    a.Cvttps2dq(XMM0, XMM0);
                    a.Pxor(XMM0, XMM1);
                    EmitBlendStore(a, RBX, L.vf + i32(uft * 16), udest, XMM0, XMM1, XMM2);
                }
            } else if (ui.is_abs) {
                if (uft > 0 && udest != 0) {
                    a.MovdquLoad(XMM0, RBX, L.vf + i32(ufs * 16));
                    EmitCleanLanes(a, XMM0, XMM1, XMM2);
                    a.PandConst(XMM0, kConstAbsMask);
                    EmitBlendStore(a, RBX, L.vf + i32(uft * 16), udest, XMM0, XMM1, XMM2);
                }
            } else if (ui.sets_clip) {
                // Branchless SSE4.1 ClipJudge (exact mirror of VuCore::ClipJudge).
                auto emit_mag = [&](Xmm reg, Xmm tmp1, Xmm tmp2) {
                    a.Movdqa(tmp1, reg);
                    a.PandConst(tmp1, kConstExpMask);       // exponent
                    a.Pxor(tmp2, tmp2);
                    a.Pcmpeqd(tmp2, tmp1);                  // denormal
                    a.PcmpeqdConst(tmp1, kConstExpMask);    // special (inf/NaN)
                    a.PandConst(reg, kConstAbsMask);
                    a.Pandn(tmp2, reg);                     // m = (~denormal) & |v|
                    a.MovdqaConst(reg, kConstMaxFinite);
                    a.Pand(reg, tmp1);                      // special & kMax
                    a.Pandn(tmp1, tmp2);                    // (~special) & m
                    a.Por(reg, tmp1);
                };
                a.MovdquLoad(XMM1, RBX, L.vf + i32(uft * 16));
                emit_mag(XMM1, XMM3, XMM4);
                a.Pshufd(XMM1, XMM1, 0xFF);                 // w = |ft.w| broadcast

                a.MovdquLoad(XMM0, RBX, L.vf + i32(ufs * 16));
                a.Movdqa(XMM2, XMM0);                       // save f for sign
                emit_mag(XMM0, XMM3, XMM4);
                a.Pcmpgtd(XMM0, XMM1);                      // over = mag(f) > w

                a.PsradImm(XMM2, 31);                       // negative (-1 or 0)
                a.Movdqa(XMM3, XMM2);
                a.Pandn(XMM3, XMM0);                        // (~negative) & over
                a.PandConst(XMM3, kConstClipPos);
                a.Pand(XMM2, XMM0);                         // negative & over
                a.PandConst(XMM2, kConstClipNeg);
                a.Por(XMM3, XMM2);
                a.Pshufd(XMM4, XMM3, 0x4E);                 // _MM_SHUFFLE(1, 0, 3, 2)
                a.Por(XMM3, XMM4);
                a.Pshufd(XMM4, XMM3, 0xB1);                 // _MM_SHUFFLE(2, 3, 0, 1)
                a.Por(XMM3, XMM4);
                a.MovdToReg(RAX, XMM3);                     // judgement
                a.Load32(RCX, RBX, L.clip_latest);
                a.Shl32Imm(RCX, 6);
                a.Or32(RCX, RAX);
                a.And32Imm(RCX, 0xFFFFFFu);
                a.Store32(RBX, L.clip_latest, RCX);
            } else if (!ui.is_nop) {
                a.CallVU32Imm(&VuJitAccess::UpperCop2Helper, hi);
                if (ui.sets_flags && flag_mode != 0) {
                    const i32 src_off = ui.target > 0 ? (L.vf + i32(ui.target * 16))
                                      : ui.target == 0 ? L.discarded : L.vacc;
                    a.MovdquLoad(XMM4, RBX, src_off);
                    EmitFlagsFromXmm(a, L, udest, flag_mode, XMM4, XMM5);
                }
            }

            // 4. LOI (immediate I bit)
            if (immediate) {
                a.StoreMemImm32(RBX, L.vc + kRegI * 4, lo);
            }

            // 5. Commit lower pending writes & vf_ready_ & flag queue
            const bool times_lower = write_time_needed(i, lw.reg, lw.lanes);
            const bool times_upper = write_time_needed(i, ui.target, ui.written_lanes);

            if (lw.uses_cop2) {
                const u32 enc_written = u32(ui.target > 0 ? ui.target : -1) + 1u;
                const u32 packed = enc_written | (ui.written_lanes << 6) | (times_lower ? (1u << 10) : 0u);
                a.CallVU64U32(&VuJitAccess::LowerCop2End, R14, packed);
            } else if (lw.reg > 0) {
                const u32 landing = lw.lanes & ~(ui.target == lw.reg ? ui.written_lanes : 0u);
                if (landing != 0) {
                    const int skip_commit = lw.sure ? -1 : a.NewLabel();
                    if (!lw.sure) {
                        a.CmpMemImm32(RSP, kOffPendingVf, 0);
                        a.Jcc(0x8E, skip_commit);           // jle skip_commit
                    }
                    a.MovdquLoad(XMM0, RSP, kOffPendingVal);
                    EmitBlendStore(a, RBX, L.vf + i32(lw.reg * 16), landing, XMM0, XMM1, XMM2);
                    if (times_lower) {
                        a.Lea64(RAX, R14, 4);
                        for (int lane = 0; lane < 4; ++lane)
                            if (landing & (8u >> lane))
                                a.Store64(RBX, L.vf_ready + (lw.reg * 4 + lane) * 8, RAX);
                    }
                    if (!lw.sure) a.Bind(skip_commit);
                }
            }

            if (times_upper && ui.target > 0 && ui.written_lanes != 0) {
                a.Lea64(RAX, R14, 4);
                for (int lane = 0; lane < 4; ++lane)
                    if (ui.written_lanes & (8u >> lane))
                        a.Store64(RBX, L.vf_ready + (ui.target * 4 + lane) * 8, RAX);
            }

            if (emit_push_flags) {
                EmitPushFlagQueue(a, L, !ui.sets_clip, ui.sets_clip);
            }

            // Ensure VI0 == 0 at first pair of block or after COP2.
            if (i == 0 || lw.uses_cop2) {
                a.StoreMemImm32(RBX, L.vc, 0);
            }

            // Update clean-operand tracking for subsequent pairs in this block.
            if (lw.reg > 0) {
                for (int lane = 0; lane < 4; ++lane)
                    if (lw.lanes & (8u >> lane)) clean[lw.reg][lane] = false;
            }
            if (ui.writes_acc) {
                const u32 acc_lanes = ui.is_opmula ? (udest & 0xEu) : udest;
                for (int lane = 0; lane < 4; ++lane)
                    if (acc_lanes & (8u >> lane)) clean[32][lane] = ui.result_clean;
            } else if (ui.target > 0) {
                const u32 tf_lanes = ui.is_opmsub ? (udest & 0xEu) : ui.written_lanes;
                for (int lane = 0; lane < 4; ++lane)
                    if (tf_lanes & (8u >> lane)) clean[ui.target][lane] = ui.result_clean;
            }

            // 6. ++cycle, ++count, E-bit & branch control flow
            a.Add64Imm(R14, 1);
            a.Add64Imm(R15, 1);

            const u32 next_pc = (pc + 8) & mask;
            const bool has_after = i > 0;
            const u32 prev_lo = has_after ? pair_map[blk[i - 1]].first : 0;
            const u32 prev_hi = has_after ? pair_map[blk[i - 1]].second : 0;
            const BranchInfo prev_br = has_after ? DecodeBranch(prev_lo, prev_hi) : BranchInfo{};
            const bool may_stop = !has_after || ((prev_hi & 0x40000000u) != 0);
            const bool may_branch = !has_after || prev_br.is_branch;

            if (may_stop) {
                const int no_stop = a.NewLabel();
                a.CmpMemImm32(RSP, kOffStopping, 0);
                a.Jcc(0x84, no_stop);
                emit_leave_static(next_pc, true);
                a.Bind(no_stop);
            }
            if (end_bit) {
                a.StoreMemImm32(RSP, kOffStopping, 1);
            }
            if (may_branch) {
                const int no_jmp = a.NewLabel();
                a.Load32(RAX, RSP, kOffDelayed);
                a.Cmp32Imm(RAX, -1);                // kNone
                a.Jcc(0x84, no_jmp);                // je no_jmp
                // Update delayed = new_delayed (branch or kNone)
                if (br.is_branch) {
                    a.Load32(RCX, RSP, kOffBranch);
                    a.Store32(RSP, kOffDelayed, RCX);
                } else {
                    a.StoreMemImm32(RSP, kOffDelayed, kNone);
                }
                if (has_after && prev_br.is_static) {
                    const u32 tgt = (pc - 8 + 8 + u32(Imm11(prev_lo) * 8)) & mask;
                    emit_goto_or_leave(tgt);
                } else {
                    // Dynamic jump (JR/JALR) or delayed branch carried into pair 0:
                    // return target PC in s->pc so RunJit's loop dispatches it.
                    a.Store32(R12, L.s_pc, RAX);
                    a.Jmp(exit_label);
                }
                a.Bind(no_jmp);
            }
            if (br.is_branch) {
                a.Load32(RCX, RSP, kOffBranch);
                a.Store32(RSP, kOffDelayed, RCX);
            }
            if (i + 1 == n) {
                emit_goto_or_leave(next_pc);
            }
        }
    }

    // Common epilogue
    a.Bind(exit_label);
    a.Store64(RBX, L.cycle, R14);
    a.Store64(R12, L.s_count, R15);
    a.Load32(RAX, RSP, kOffDelayed);
    a.Store32(R12, L.s_delayed, RAX);
    a.Load32(RAX, RSP, kOffStopping);
    a.Rex(false, RAX, 0, R12); a.E1(0x88); a.ModRmMem(RAX, R12, L.s_stopping);  // mov [r12+off], al

    a.Add64Imm(RSP, kFrameSize);
#if defined(_WIN32)
    a.Pop(RSI);
    a.Pop(RDI);
#endif
    a.Pop(R15);
    a.Pop(R14);
    a.Pop(R13);
    a.Pop(R12);
    a.Pop(RBP);
    a.Pop(RBX);
    a.Ret();

    a.ResolveJumps();

    void* entry_ptr = arena.Commit(a.buf, a.const_fixups);
    if (!entry_ptr) return nullptr;
    prog->fn = reinterpret_cast<VuJitFn>(entry_ptr);
    g_jit_compiled.fetch_add(1, std::memory_order_relaxed);
    return prog;
}

bool HoldsJit(const Vu::Span& micro, const JitProgram& p) {
    for (const auto& [base, words] : p.runs) {
        if (base + 4 * words.size() > micro.size() ||
            std::memcmp(micro.data() + base, words.data(), 4 * words.size()) != 0)
            return false;
    }
    return true;
}

u64 HashReachable(const Vu::Span& micro, int unit, u32 entry, bool fast) {
    const std::vector<u32> pcs = ReachableFrom(micro, entry);
    u64 h = 1469598103934665603ull ^ (u64(unit) << 56) ^ (u64(fast ? 1 : 0) << 55) ^ entry;
    for (u32 pc : pcs) {
        u32 lo, hi;
        std::memcpy(&lo, micro.data() + pc, 4);
        std::memcpy(&hi, micro.data() + pc + 4, 4);
        h = (h ^ pc) * 1099511628211ull;
        h = (h ^ lo) * 1099511628211ull;
        h = (h ^ hi) * 1099511628211ull;
    }
    return h;
}

struct SharedJitCache {
    std::mutex mutex;
    ExecArena arena;
    std::unordered_map<u64, std::vector<std::unique_ptr<JitProgram>>> by_hash;

    const JitProgram* GetOrCompile(const Vu::Span& micro, int unit, u32 pc, bool fast) {
        const u64 h = HashReachable(micro, unit, pc, fast);
        std::lock_guard<std::mutex> lock(mutex);
        auto& bucket = by_hash[h];
        for (const auto& existing : bucket) {
            if (HoldsJit(micro, *existing)) return existing.get();
        }
        auto compiled = CompileProgram(micro, unit, pc, fast, arena);
        if (!compiled) return nullptr;
        const JitProgram* ptr = compiled.get();
        bucket.push_back(std::move(compiled));
        return ptr;
    }
};

SharedJitCache& Cache() {
    static SharedJitCache cache;
    return cache;
}

}  // namespace

bool VuJitRun(Vu& vu, VuRunState& state, Vu::u64 limit) {
    if (!vu.use_compiled || !vu.use_jit || !JitEnabled()) return false;
    const int unit = VuJitAccess::DataMask(vu) == 0x3FFu ? 1 : 0;
    const u32 mask = u32(vu.micro.size() - 1);
    const u64 gen = VuJitAccess::Generation(vu);
    auto& cache_vec = VuJitAccess::JitCache(vu);
    bool ran = false;

    while (!state.done && state.count < limit) {
        const u32 pc = state.pc & mask & ~7u;
        auto& slot = cache_vec[pc / 8];
        const JitProgram* prog = nullptr;
        if (slot.generation == gen && slot.fast == vu.fast && slot.code != nullptr) {
            prog = static_cast<const JitProgram*>(slot.code);
        } else {
            prog = Cache().GetOrCompile(vu.micro, unit, pc, vu.fast);
            if (!prog) break;
            slot.code = prog;
            slot.generation = gen;
            slot.fast = vu.fast;
        }
        const u64 before = state.count;
        prog->fn(&vu, &state, limit);
        const u64 delta = state.count - before;
        if (delta == 0) break;      // hit limit mid-block: let Interpret run the remaining < block_len pairs
        VuJitAccess::AddStats(vu, delta);
        ran = true;
    }
    return ran;
}

Vu::u64 VuJitCompiledCount() { return g_jit_compiled.load(std::memory_order_relaxed); }

#endif  // PS2HOST_VU_JIT_X64

}  // namespace ps2host
