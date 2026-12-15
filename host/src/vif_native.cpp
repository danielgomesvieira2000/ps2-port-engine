/*
 * Native VIF1 segmenter and bypass registry (ps2host/vif_native.h).
 */

#include "ps2host/vif_native.h"

#include <array>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

#include "ps2host/settings.h"
#include "ps2host/vu_native.h"

namespace ps2host {

namespace {

struct Slot {
    bool active = false;
    VifNativeProgram program{};
    VifNativeStats stats{};
};

std::mutex g_registry_mutex;
std::vector<Slot> g_slots;
std::atomic<std::uint64_t> g_registry_gen{1};
std::atomic<std::uint32_t> g_active_count{0};

std::atomic<int> g_mode{-1};  // -1 = uninitialized

VifNativeMode InitMode() {
    const char* e = std::getenv("PS2HOST_VIF_NATIVE");
    const std::string v = e ? std::string(e) : Setting("vif_native", "on");
    if (v == "off" || v == "0") return VifNativeMode::kOff;
    if (v == "check") return VifNativeMode::kCheck;
    return VifNativeMode::kOn;
}

struct FormatCensus {
    std::uint64_t count = 0;
    std::uint64_t elements = 0;
    std::uint64_t words = 0;
};

struct SegmentCensus {
    std::uint64_t kicks = 0;
    std::uint64_t unpacks = 0;
    std::uint64_t words = 0;
    std::uint32_t pc = 0;
};

struct ProfileState {
    std::mutex mutex;
    std::array<FormatCensus, 16> by_format{};
    std::unordered_map<std::uint64_t, SegmentCensus> by_program;
};

ProfileState& TheProfile() {
    static ProfileState p;
    return p;
}

const char* FormatName(std::uint32_t fmt) {
    switch (fmt & 0xFu) {
        case 0x0: return "S-32";
        case 0x1: return "S-16";
        case 0x2: return "S-8";
        case 0x4: return "V2-32";
        case 0x5: return "V2-16";
        case 0x6: return "V2-8";
        case 0x8: return "V3-32";
        case 0x9: return "V3-16";
        case 0xA: return "V3-8";
        case 0xC: return "V4-32";
        case 0xD: return "V4-16";
        case 0xE: return "V4-8";
        case 0xF: return "V4-5";
        default: return "?";
    }
}

}  // namespace

VifNativeMode GetVifNativeMode() {
    int m = g_mode.load(std::memory_order_acquire);
    if (m < 0) {
        const VifNativeMode init = InitMode();
        g_mode.store(int(init), std::memory_order_release);
        return init;
    }
    return VifNativeMode(m);
}

void SetVifNativeMode(VifNativeMode mode) {
    g_mode.store(int(mode), std::memory_order_release);
    g_registry_gen.fetch_add(1, std::memory_order_acq_rel);
}

bool VifNativeEnabled() {
    return g_active_count.load(std::memory_order_acquire) != 0 &&
           GetVifNativeMode() != VifNativeMode::kOff;
}

int RegisterVifNative(const VifNativeProgram& program) {
    std::lock_guard<std::mutex> lock(g_registry_mutex);
    int handle = -1;
    for (std::size_t i = 0; i < g_slots.size(); ++i) {
        if (!g_slots[i].active) {
            g_slots[i] = Slot{true, program, {}};
            handle = int(i);
            break;
        }
    }
    if (handle < 0) {
        handle = int(g_slots.size());
        g_slots.push_back(Slot{true, program, {}});
    }
    g_active_count.fetch_add(1, std::memory_order_release);
    g_registry_gen.fetch_add(1, std::memory_order_acq_rel);
    return handle;
}

void UnregisterVifNative(int handle) {
    std::lock_guard<std::mutex> lock(g_registry_mutex);
    if (handle < 0 || std::size_t(handle) >= g_slots.size() || !g_slots[std::size_t(handle)].active) return;
    g_slots[std::size_t(handle)].active = false;
    g_slots[std::size_t(handle)].program = {};
    g_active_count.fetch_sub(1, std::memory_order_release);
    g_registry_gen.fetch_add(1, std::memory_order_acq_rel);
}

bool GetVifNativeStats(int handle, VifNativeStats* out) {
    if (!out) return false;
    std::lock_guard<std::mutex> lock(g_registry_mutex);
    if (handle < 0 || std::size_t(handle) >= g_slots.size() || !g_slots[std::size_t(handle)].active) return false;
    *out = g_slots[std::size_t(handle)].stats;
    return true;
}

bool VifProfileEnabled() {
    static const bool on = [] {
        const char* e = std::getenv("PS2HOST_VIF_PROFILE");
        return e && (std::strcmp(e, "1") == 0 || std::strcmp(e, "on") == 0);
    }();
    return on;
}

/* Internal hooks called by VifStream (vif.cpp). */
namespace vif_native_detail {

std::uint64_t RegistryGeneration() {
    return g_registry_gen.load(std::memory_order_acquire);
}

int MatchProgram(const Vu& vu) {
    std::lock_guard<std::mutex> lock(g_registry_mutex);
    for (std::size_t i = 0; i < g_slots.size(); ++i) {
        if (g_slots[i].active && g_slots[i].program.holds && g_slots[i].program.holds(vu)) {
            return int(i);
        }
    }
    return -1;
}

bool ShouldDefer(int handle, const VifUnpackInfo& info) {
    std::lock_guard<std::mutex> lock(g_registry_mutex);
    if (handle < 0 || std::size_t(handle) >= g_slots.size() || !g_slots[std::size_t(handle)].active) return false;
    const auto fn = g_slots[std::size_t(handle)].program.should_defer;
    return fn ? fn(info) : true;
}

void RecordUnpackProfile(std::uint32_t format, std::uint32_t elements, std::uint32_t words) {
    ProfileState& p = TheProfile();
    std::lock_guard<std::mutex> lock(p.mutex);
    FormatCensus& f = p.by_format[format & 0xFu];
    ++f.count;
    f.elements += elements;
    f.words += words;
}

void RecordSegmentProfile(const Vu& vu, std::uint32_t pc, std::uint32_t unpacks, std::uint32_t words) {
    const std::uint64_t hash = VuNativeHash(vu.micro.data(), vu.micro.size(), 0x56494631ull);
    const std::uint64_t key = hash ^ (std::uint64_t(pc) * 0x9E3779B97F4A7C15ull);
    ProfileState& p = TheProfile();
    std::lock_guard<std::mutex> lock(p.mutex);
    SegmentCensus& s = p.by_program[key];
    ++s.kicks;
    s.unpacks += unpacks;
    s.words += words;
    s.pc = pc;
}

bool DispatchSegment(int handle, const VifSegment& seg, VifStream& vif, Vu& vu, std::uint32_t pc,
                     const std::function<void()>& replay_deferred) {
    VifNativeProgram prog{};
    {
        std::lock_guard<std::mutex> lock(g_registry_mutex);
        if (handle < 0 || std::size_t(handle) >= g_slots.size() || !g_slots[std::size_t(handle)].active) return false;
        prog = g_slots[std::size_t(handle)].program;
    }
    if (!prog.run) return false;

    std::uint64_t seg_words = 0;
    for (const VifUnpackSpan& u : seg.unpacks) seg_words += u.info.word_count;

    const VifNativeMode mode = GetVifNativeMode();
    if (mode == VifNativeMode::kOff) return false;

    const std::uint32_t saved_top = vif.top, saved_tops = vif.tops, saved_dbf = vif.dbf, saved_itop = vif.itop;
    const std::uint32_t saved_vu_top = vu.top, saved_vu_itop = vu.itop;

    if (mode == VifNativeMode::kOn) {
        vif.AdvanceBuffers();
        if (prog.run(seg, vu, vif, seg.pc)) {
            vif.set_end_pc(vu.resume);
            std::lock_guard<std::mutex> lock(g_registry_mutex);
            if (std::size_t(handle) < g_slots.size() && g_slots[std::size_t(handle)].active) {
                VifNativeStats& st = g_slots[std::size_t(handle)].stats;
                ++st.taken;
                st.unpacks_bypassed += seg.unpacks.size();
                st.words_bypassed += seg_words;
            }
            return true;
        }
        // Declined: restore VIF/VU buffer state so emulated path replays identically.
        vif.top = saved_top;
        vif.tops = saved_tops;
        vif.dbf = saved_dbf;
        vif.itop = saved_itop;
        vu.top = saved_vu_top;
        vu.itop = saved_vu_itop;
        {
            std::lock_guard<std::mutex> lock(g_registry_mutex);
            if (std::size_t(handle) < g_slots.size() && g_slots[std::size_t(handle)].active) {
                ++g_slots[std::size_t(handle)].stats.declined;
            }
        }
        return false;
    }

    // kCheck: run native handler first into a capture sink, restore full VU + VIF
    // state, replay deferred UNPACKs and run emulated VU1 (whose results stand),
    // and compare kicked GIF words bit-for-bit.
    std::vector<std::uint8_t> saved_data(vu.data.data(), vu.data.data() + vu.data.size());
    const lifted::Context saved_regs = vu.regs;
    const Vu::u32 saved_mac = vu.mac, saved_status = vu.status, saved_clip = vu.clip,
                  saved_p = vu.p, saved_resume = vu.resume;
    auto saved_block = vu.on_kick_block;
    auto saved_quad = vu.on_kick;

    std::vector<std::uint32_t> native_kicked;
    vu.on_kick_block = [&native_kicked](const Vu::u32* w, Vu::u32 n) {
        native_kicked.insert(native_kicked.end(), w, w + n);
    };
    vu.on_kick = [&native_kicked](Vu::u64 lo, Vu::u64 hi) {
        native_kicked.push_back(std::uint32_t(lo));
        native_kicked.push_back(std::uint32_t(lo >> 32));
        native_kicked.push_back(std::uint32_t(hi));
        native_kicked.push_back(std::uint32_t(hi >> 32));
    };

    vif.AdvanceBuffers();
    const bool taken = prog.run(seg, vu, vif, seg.pc);

    // Restore pre-segment VU + VIF state before running emulated reference.
    std::memcpy(vu.data.data(), saved_data.data(), saved_data.size());
    vu.regs = saved_regs;
    vu.mac = saved_mac;
    vu.status = saved_status;
    VuNativeAccess::SetClip(vu, saved_clip);
    vu.p = saved_p;
    vu.resume = saved_resume;
    vif.top = saved_top;
    vif.tops = saved_tops;
    vif.dbf = saved_dbf;
    vif.itop = saved_itop;
    vu.top = saved_vu_top;
    vu.itop = saved_vu_itop;
    vu.on_kick_block = saved_block;
    vu.on_kick = saved_quad;

    if (!taken) {
        std::lock_guard<std::mutex> lock(g_registry_mutex);
        if (std::size_t(handle) < g_slots.size() && g_slots[std::size_t(handle)].active) {
            ++g_slots[std::size_t(handle)].stats.declined;
        }
        return false;
    }

    // Replay deferred UNPACKs and run emulated VU1, capturing kicked GIF words
    // while forwarding them to the live kick sink.
    std::vector<std::uint32_t> emulated_kicked;
    vu.on_kick_block = [&](const Vu::u32* w, Vu::u32 n) {
        emulated_kicked.insert(emulated_kicked.end(), w, w + n);
        if (saved_block) saved_block(w, n);
        else if (saved_quad) {
            for (Vu::u32 i = 0; i + 4 <= n; i += 4)
                saved_quad(Vu::u64(w[i]) | (Vu::u64(w[i + 1]) << 32),
                           Vu::u64(w[i + 2]) | (Vu::u64(w[i + 3]) << 32));
        }
    };
    vu.on_kick = nullptr;

    replay_deferred();
    vif.AdvanceBuffers();
    vu.Run(pc);
    vif.set_end_pc(vu.resume);

    vu.on_kick_block = saved_block;
    vu.on_kick = saved_quad;

    const bool same = (native_kicked == emulated_kicked);
    if (!same) {
        static int logged = 0;
        if (logged++ < 12) {
            std::size_t first = 0;
            while (first < native_kicked.size() && first < emulated_kicked.size() &&
                   native_kicked[first] == emulated_kicked[first])
                ++first;
            std::fprintf(stderr,
                         "[vif native] %s at pc 0x%X differs: native kicked %zu words vs emulated %zu (first diff word %zu)\n",
                         prog.name ? prog.name : "?", unsigned(seg.pc), native_kicked.size(),
                         emulated_kicked.size(), first);
        }
    }

    {
        std::lock_guard<std::mutex> lock(g_registry_mutex);
        if (std::size_t(handle) < g_slots.size() && g_slots[std::size_t(handle)].active) {
            VifNativeStats& st = g_slots[std::size_t(handle)].stats;
            ++st.taken;
            st.unpacks_bypassed += seg.unpacks.size();
            st.words_bypassed += seg_words;
            if (same) ++st.agreed;
            else ++st.differed;
        }
    }
    return true;  // Check mode already ran emulated and handled the kick.
}

}  // namespace vif_native_detail

void VifNativeReport() {
    {
        std::lock_guard<std::mutex> lock(g_registry_mutex);
        for (const Slot& s : g_slots) {
            if (!s.active || (!s.stats.taken && !s.stats.declined)) continue;
            std::fprintf(stderr,
                         "[vif native] %s: %llu segments taken (%llu unpacks, %.2f MB bypassed), %llu declined",
                         s.program.name ? s.program.name : "?",
                         static_cast<unsigned long long>(s.stats.taken),
                         static_cast<unsigned long long>(s.stats.unpacks_bypassed),
                         double(s.stats.words_bypassed) * 4.0 / (1024.0 * 1024.0),
                         static_cast<unsigned long long>(s.stats.declined));
            if (GetVifNativeMode() == VifNativeMode::kCheck) {
                std::fprintf(stderr, "; checked: %llu agreed, %llu differed",
                             static_cast<unsigned long long>(s.stats.agreed),
                             static_cast<unsigned long long>(s.stats.differed));
            }
            std::fprintf(stderr, "\n");
        }
    }
    if (!VifProfileEnabled()) return;
    ProfileState& p = TheProfile();
    std::lock_guard<std::mutex> lock(p.mutex);
    std::fprintf(stderr, "[vif profile] UNPACK census by format:\n");
    for (std::uint32_t fmt = 0; fmt < 16; ++fmt) {
        const FormatCensus& f = p.by_format[fmt];
        if (!f.count) continue;
        std::fprintf(stderr, "  %-5s (0x%X): %llu unpacks, %llu elems, %.2f MB\n",
                     FormatName(fmt), unsigned(fmt),
                     static_cast<unsigned long long>(f.count),
                     static_cast<unsigned long long>(f.elements),
                     double(f.words) * 4.0 / (1024.0 * 1024.0));
    }
    if (!p.by_program.empty()) {
        std::fprintf(stderr, "[vif profile] VIF1 segments by microcode hash:\n");
        for (const auto& [key, s] : p.by_program) {
            std::fprintf(stderr, "  key %016llX pc 0x%X: %llu kicks, %llu unpacks, %.2f MB\n",
                         static_cast<unsigned long long>(key), unsigned(s.pc),
                         static_cast<unsigned long long>(s.kicks),
                         static_cast<unsigned long long>(s.unpacks),
                         double(s.words) * 4.0 / (1024.0 * 1024.0));
        }
    }
}

}  // namespace ps2host
