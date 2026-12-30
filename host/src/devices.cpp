/*
 * Device registers with hardware meaning, stage one: just enough for code that
 * starts a transfer and waits for it, or waits for a vertical blank, to go on.
 *
 * DMA: setting a channel's STR bit starts a transfer; here it completes at once
 *      - the bit clears and the channel's interrupt status is raised. VIF0, VIF1
 *      and GIF transfers are walked (dma.cpp), chains included: VIF1's data
 *      goes to its VIFcode decoder, the rest is counted. Nothing reaches a GS
 *      yet.
 * GIF: while PATH3 is masked, a PATH3 transfer's data waits in the GIF FIFO
 *      (16 quadwords deep), and GIF_STAT's FQC counts it - code handing PATH3
 *      over to VIF1 waits for the GIF to have taken its data before letting VIF1
 *      go. Unmasking drains it.
 * GS:  CSR reports a vertical blank on every read, its field bit alternating, so
 *      a wait for the next frame ends.
 * Timers: in host time, with their interrupts (timers.cpp).
 * VIF1: quadwords stored to its FIFO are decoded as VIFcodes (vif.cpp);
 *      MSKPATH3 shows in GIF_STAT's M3P bit, which code that hands PATH3 over
 *      waits on.
 *
 * Every register the game touches is counted for the report, so the next device
 * to implement is the one the game leans on.
 */

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <filesystem>
#include <functional>
#include <cstring>
#include <deque>
#include <mutex>
#include <memory>
#include <string>
#include <vector>

#include "ps2host/scene_2d.h"
#include "ps2host/platform.h"
#include "ps2host/dma.h"
#include "ps2host/timeline.h"
#ifdef PS2HOST_VULKAN
#include "ps2gpu/display.h"
#endif
#include "ps2host/gs.h"
#include "ps2host/ipu.h"
#include "ps2host/memory.h"
#include "ps2host/path3.h"
#include "ps2host/music.h"
#include "ps2host/run.h"
#include "ps2host/settings.h"
#if !PS2HOST_NATIVE_ONLY
#include "ps2host/vif.h"
#include "ps2host/vu.h"
#endif
#include "ps2host/profile.h"

namespace ps2host {

namespace {

struct Channel {
    u32 base;
    const char* name;
    u32 status_bit;                 // its bit in D_STAT
    bool walked;                    // its transfers are followed (dma.cpp)
};

const Channel kChannels[] = {
    {0x10008000u, "VIF0", 0, true}, {0x10009000u, "VIF1", 1, true},
    {0x1000A000u, "GIF", 2, true}, {0x1000B000u, "IPU_FROM", 3, false},
    {0x1000B400u, "IPU_TO", 4, false}, {0x1000C000u, "SIF0", 5, false},
    {0x1000C400u, "SIF1", 6, false}, {0x1000C800u, "SIF2", 7, false},
    {0x1000D000u, "SPR_FROM", 8, true}, {0x1000D400u, "SPR_TO", 9, true},
};

// Register offsets within a channel.
constexpr u32 kMadr = 0x10, kQwc = 0x20, kTadr = 0x30, kAsr0 = 0x40, kAsr1 = 0x50;
#if !PS2HOST_NATIVE_ONLY
constexpr u32 kGifFifoDepth = 16;
#endif

constexpr u32 kDStat = 0x1000E010u;

// D_STAT: writing 1 clears a status bit (0-15) and flips a mask bit (16-31), so
// what a store leaves is computed from what was there, kept here.
u32 d_stat = 0;

void SetDStat(u32 value) {
    d_stat = value;
    *reinterpret_cast<u32*>(GuestMemory().Translate(kDStat, 4)) = value;
}
constexpr u32 kGsCsr = 0x12001000u;
#if !PS2HOST_NATIVE_ONLY
constexpr u32 kGifStat = 0x10003020u;
constexpr u32 kGifStatM3P = 1u << 1;
#endif
constexpr u32 kGifStatFqcShift = 24, kGifStatFqc = 0x1Fu << kGifStatFqcShift;

#if !PS2HOST_NATIVE_ONLY
// PATH3: GIF DMA data to the GS, held while VIF1 has PATH3 masked - it goes
// after the PATH2 data VIF1 sends meanwhile, as the GIF arbitrates.
//
// A mask takes effect only at the end of the GIF packet PATH3 is in - the one
// whose tag has EOP set - so unmasking and masking again at once lets exactly
// one EOP-ended group through. Burnout 3 queues a picture's texture uploads
// (161,280 words at the car select) on PATH3 while it is masked and opens a
// window like that before each group of draws: five groups, five windows,
// each texture slot refilled between the draws that use its contents.
// Releasing everything at the first window refilled every slot early, and the
// garage was drawn with whatever was uploaded last into its slots (the font).
Path3Queue g_path3_held;
bool g_path3_masked = false;

void Path3(const u32* words, u32 count, u32 from) {
    // Behind what is still held, even unmasked: the GIF keeps PATH3 in order.
    if (g_path3_masked || !g_path3_held.empty()) g_path3_held.Push(words, count);
    else scene::DirectWords(words, count, from, 3);
}

/* The same from words `owner` keeps (VIF1's worker's copy): held, not copied. */
void Path3Kept(const u32* words, u32 count, u32 from, std::shared_ptr<const void> owner) {
    if (g_path3_masked || !g_path3_held.empty()) g_path3_held.Push(words, count, std::move(owner));
    else scene::DirectWords(words, count, from, 3);
}

void ReleasePath3(bool all) {
    g_path3_held.ReleaseBlock(all, [](const u32* words, std::size_t count) {
        scene::DirectWords(words, u32(count), ~0u, 3);
    });
}
#endif

u32* Register(u32 address) { return reinterpret_cast<u32*>(GuestMemory().Translate(address, 4)); }

// The scratchpad channels: SADR (base + 0x80) is the scratchpad address.
// SPR_FROM copies QWC quadwords from it to MADR; SPR_TO copies from memory
// (normal or a source chain) into it.
constexpr u32 kSadr = 0x80;

// Main RAM or the scratchpad, with nothing watching stores: no hooks to run,
// so a copy may go through pointers.
bool Plain(const Memory& m, u32 address) {
    return !m.watching() && ((address & 0x1FFFFFFFu) < 0x10000000u || (address >> 28) == 0x7);
}

std::string Scratchpad(const Channel& ch, u32 chcr, bool describe) {
    Memory& m = GuestMemory();
    u32 sadr = u32(m.Read(ch.base + kSadr, 4)) & 0x3FF0u;
    const u32 madr = u32(m.Read(ch.base + kMadr, 4)), qwc = u32(m.Read(ch.base + kQwc, 4));
    char text[160];
    if (ch.base == 0x1000D000u) {                       // SPR_FROM
        if ((chcr >> 2) & 3) return "chain mode is not modelled (nothing copied)";
        // Up to the scratchpad's end at a time (where SADR wraps); a
        // quadword at a time where it is not plain memory.
        for (u32 i = 0; i < 16 * qwc;) {
            const u32 from = kScratchpadBase + ((sadr + i) & 0x3FF0u);
            const u32 run = std::min(16 * qwc - i, kScratchpadBase + 0x4000u - from);
            u8* to = Plain(m, madr + i) ? m.Translate(madr + i, run) : nullptr;
            if (const u8* source = to ? m.Translate(from, run) : nullptr) {
                std::memmove(to, source, run);
                i += run;
                continue;
            }
            for (u32 k = 0; k < 16; k += 4) m.Write(madr + i + k, m.Read(from + k, 4), 4);
            i += 16;
        }
        *Register(ch.base + kMadr) = madr + 16 * qwc;
        *Register(ch.base + kQwc) = 0;
        *Register(ch.base + kSadr) = (sadr + 16 * qwc) & 0x3FF0u;
        if (!describe) return {};
        std::snprintf(text, sizeof text, "%u quadwords from scratchpad 0x%04X", unsigned(qwc), unsigned(sadr));
        return text;
    }
    DmaChannelState state{chcr, madr, qwc, u32(m.Read(ch.base + kTadr, 4)),
                          u32(m.Read(ch.base + kAsr0, 4)), u32(m.Read(ch.base + kAsr1, 4))};
    u8* scratchpad = Plain(m, kScratchpadBase) ? m.Translate(kScratchpadBase, kScratchpadSize) : nullptr;
    const DmaOutcome outcome = SendDmaBlocks(state, [&sadr, scratchpad](const u32* words, u32 count, u32 from) {
        if (scratchpad) {
            // Up to the scratchpad's end at a time (where SADR wraps).
            for (u32 i = 0; i < count;) {
                const u32 at = sadr & 0x3FFCu;
                const u32 n = std::min(count - i, (0x4000u - at) / 4);
                std::memcpy(scratchpad + at, &words[i], 4 * std::size_t(n));
                i += n;
                sadr = (sadr + 4 * n) & 0x3FFFu;
            }
            if (count) g_dma_source = from + 4 * (count - 1);
            return;
        }
        for (u32 i = 0; i < count; ++i) {
            g_dma_source = from + 4 * i;
            GuestMemory().Write(kScratchpadBase + (sadr & 0x3FFCu), words[i], 4);
            sadr = (sadr + 4) & 0x3FFFu;
        }
    });
    *Register(ch.base + kMadr) = state.madr;
    *Register(ch.base + kQwc) = state.qwc;
    *Register(ch.base + kTadr) = state.tadr;
    *Register(ch.base + kSadr) = sadr & 0x3FF0u;
    *Register(ch.base) = state.chcr;
    if (!describe) return {};
    std::snprintf(text, sizeof text, "%llu quadwords to scratchpad", static_cast<unsigned long long>(outcome.quadwords));
    return text;
}

#if !PS2HOST_NATIVE_ONLY
// GIF_STAT as VIF1's worker will leave it, worked out on the EE's thread, so
// a read need not wait for the worker (Vif1Guess). Burnout 3 starts each
// display-list packet by waiting for VIF1, VU1 and the GIF to be idle; with
// its transfers ending as they start, every wait was the EE waiting for all
// the worker had - ~15% of the EE's time at a race's start, the pictures it
// missed. Only the worker changes GIF_STAT: VIF1's MSKPATH3 (from the FIFO or
// a transfer) and a GIF transfer held behind the mask filling the FIFO. The
// EE follows the FIFO's commands and the GIF transfers itself, and takes a
// VIF1 transfer to leave GIF_STAT as the one before it left it. Each guess
// is checked on the worker, in turn; a wrong one ends guessing.
struct GifShadow {
    bool known = false;
    u32 value = 0;
};
GifShadow g_gif_shadow;                         // the EE's
std::atomic<u32> g_gif_after_vif1{0};           // the worker's: GIF_STAT as the last VIF1 transfer left it
std::atomic<bool> g_gif_after_known{false};
// The EE's: the register last answered by a guess, nothing it follows
// queued since - read again, the game is waiting for it to change.
u32 g_guessed_last = 0;
std::atomic<u64> g_guesses{0}, g_wrong{0};
std::atomic<bool> g_guessing_off{false};
bool g_check_guesses = false;

bool Shadowing() { return g_check_guesses || Vif1Async(); }

// With nothing queued, GIF_STAT is what memory holds (a check takes the
// worker to be always behind: only its guesses count).
void GifShadowFromMemory() {
    if (!g_check_guesses && !Vif1Busy()) g_gif_shadow = {true, *Register(kGifStat)};
}

void ShadowMask(bool masked) {
    u32& v = g_gif_shadow.value;
    v = masked ? (v | kGifStatM3P) : (v & ~(kGifStatM3P | kGifStatFqc));
}

u32 HeldInFifo(u64 quadwords) { return quadwords < kGifFifoDepth ? u32(quadwords) : kGifFifoDepth; }

// A VIF1 or GIF chain's words as the EE walked it, for VIF1's worker (Walk).
// Kept in a pool: a race walks a hundred chains a frame, and a vector made
// for each grew by reallocating for each of its runs - a sixth of the EE's
// time went to copying them about.
struct ChainCopy {
    std::vector<u32> words;
    std::vector<std::pair<u32, u32>> runs;      // (count, from) each, in order
};
std::mutex g_chain_pool_lock;
std::vector<ChainCopy*> g_chain_pool;

std::shared_ptr<ChainCopy> NewChainCopy() {
    ChainCopy* copy = nullptr;
    {
        std::lock_guard<std::mutex> hold(g_chain_pool_lock);
        if (!g_chain_pool.empty()) {
            copy = g_chain_pool.back();
            g_chain_pool.pop_back();
        }
    }
    if (!copy) {
        copy = new ChainCopy;
        copy->words.reserve(1u << 16);
        copy->runs.reserve(1024);
    }
    copy->words.clear();            // (the capacity stays)
    copy->runs.clear();
    return std::shared_ptr<ChainCopy>(copy, [](ChainCopy* done) {
        std::lock_guard<std::mutex> hold(g_chain_pool_lock);
        if (g_chain_pool.size() < 16) g_chain_pool.push_back(done);
        else delete done;
    });
}

std::function<void(Vif1Chain&)> g_vif1_filter;     // SetVif1ChainFilter
std::function<void(u32, const u32*, u32, u32)> g_dma_watch;     // SetDmaWatch
#endif

// The words copied for VIF1's worker (Walk), for the frames line.
u64 g_chain_words = 0;
std::function<bool(u32, DmaRegisters&, std::function<void()>*)> g_dma_taker;     // SetDmaTaker

std::function<bool(u32, u64)> g_privileged_taker;   // SetPrivilegedTaker

// What a run used of the console's (SayNative): a channel's transfers by the game's function that started each.
struct Used { u64 times = 0; u64 frame = 0; };
std::map<std::pair<const char*, u32>, Used> g_used;
void CountUse(const char* what) {
    const std::vector<u32>& calls = CurrentCalls();
    Used& used = g_used[{what, calls.empty() ? 0 : calls.back()}];
    ++used.times, used.frame = FrameNumber();
}

#if !PS2HOST_NATIVE_ONLY
constexpr u32 kVif1Fifo = 0x10005000u;

// Walks a started transfer and leaves the registers as it would; returns a
// note (when `describe`: a transfer is noted only the first time).
std::string Walk(const Channel& ch, u32 chcr, bool describe) {
    Memory& m = GuestMemory();
    if (ch.base == 0x1000D000u || ch.base == 0x1000D400u) return Scratchpad(ch, chcr, describe);
    DmaChannelState state{chcr, u32(m.Read(ch.base + kMadr, 4)), u32(m.Read(ch.base + kQwc, 4)),
                          u32(m.Read(ch.base + kTadr, 4)), u32(m.Read(ch.base + kAsr0, 4)),
                          u32(m.Read(ch.base + kAsr1, 4))};
    // A run of words at a time, each handed on directly.
    auto to_vif = [](VifStream& vif) {
        return [&vif](const u32* words, u32 count, u32 from) { vif.Words(words, count, from); };
    };
    DmaBlockSink sink = [](const u32*, u32, u32) {};
    if (ch.base == 0x10008000u) sink = to_vif(Vif0());
    if (ch.base == 0x10009000u) sink = to_vif(Vif1());
    if (ch.base == 0x1000A000u) sink = Path3;
    // With VIF1's worker, VIF1's and the GIF's words are copied as the chain
    // is walked and handed to it in a command (the transfer ends here, as on
    // the console its data is taken).
    const bool graphics = ch.base == 0x10009000u || ch.base == 0x1000A000u;
    const bool queued = Vif1Async() && graphics;
    std::function<void()> own;
    bool taken = false;
    if (g_dma_taker && graphics) {
        DmaRegisters regs{state.chcr, state.madr, state.qwc, state.tadr};
        taken = g_dma_taker(ch.base, regs, &own);
        if (taken) state.chcr = regs.chcr, state.madr = regs.madr, state.qwc = regs.qwc, state.tadr = regs.tadr;
    }
    CountUse(taken ? "transfers a port took" : ch.name);
    auto copy = queued && !taken ? NewChainCopy() : nullptr;
    if (queued && !taken)
        sink = [copy](const u32* words, u32 count, u32 from) {
            copy->words.insert(copy->words.end(), words, words + count);
            copy->runs.emplace_back(count, from);
            g_chain_words += count;
        };
    // A VIF1 chain a filter takes (SetVif1ChainFilter): walked whole first,
    // filtered, then sent as the filter left it.
    const bool filtered = g_vif1_filter && ch.base == 0x10009000u && !taken;
    static thread_local Vif1Chain chain;        // (its room kept: a scene's list is megabytes)
    chain.words.clear();
    chain.runs.clear();
    DmaBlockSink send = sink;
    if (filtered)
        sink = [](const u32* words, u32 count, u32 from) {
            chain.words.insert(chain.words.end(), words, words + count);
            chain.runs.emplace_back(count, from);
        };
    if (g_dma_watch && graphics && !taken) {
        g_dma_watch(ch.base, nullptr, state.qwc, state.qwc ? state.madr : state.tadr);
        sink = [sink, base = ch.base](const u32* words, u32 count, u32 from) {
            g_dma_watch(base, words, count, from);
            sink(words, count, from);
        };
    }
    char text[160] = "";
    try {
        Timed timed(Section::Dma);      // (VU1 and the GS, which it drives, timed apart)
        // The GIF takes no chain tags (TTE): dma.h.
        const bool tags = ch.base != 0x1000A000u;
        DmaOutcome outcome;
        if (taken) outcome.ended = true;
        else outcome = SendDmaBlocks(state, sink, 1u << 16, tags);
        if (g_dma_watch && graphics && !taken) g_dma_watch(ch.base, nullptr, ~0u, state.madr);
        if (filtered) {
            g_vif1_filter(chain);
            if (queued && copy->words.empty()) {
                // The worker's copy is the chain as filtered: taken, not copied.
                g_chain_words += chain.words.size();
                copy->words.swap(chain.words);
                copy->runs.swap(chain.runs);
            } else {
                const u32* at = chain.words.data();
                for (const auto& [count, from] : chain.runs) {
                    send(at, count, from);
                    at += count;
                }
            }
        }
        if (describe)
            std::snprintf(text, sizeof text, "%llu quadwords, %u tags%s",
                      static_cast<unsigned long long>(outcome.quadwords), outcome.tags,
                      outcome.ended ? "" : ", stopped: the chain does not end");
        const bool gif = ch.base == 0x1000A000u, vif1 = ch.base == 0x10009000u;
        const u64 quadwords = outcome.quadwords;
        auto fifo = [gif, quadwords] {
            if (gif && (*Register(kGifStat) & kGifStatM3P))
                *Register(kGifStat) = (*Register(kGifStat) & ~kGifStatFqc) | (HeldInFifo(quadwords) << kGifStatFqcShift);
        };
        auto learn = [vif1] {
            if (!vif1) return;
            g_gif_after_vif1 = *Register(kGifStat);
            g_gif_after_known = true;
        };
        if (Shadowing() && (gif || vif1)) {
            GifShadowFromMemory();
            g_guessed_last = 0;             // a read from here on asks again
            if (vif1) {
                g_gif_shadow = {g_gif_after_known.load(), g_gif_after_vif1.load()};
            } else if (g_gif_shadow.known && (g_gif_shadow.value & kGifStatM3P)) {
                g_gif_shadow.value = (g_gif_shadow.value & ~kGifStatFqc) | (HeldInFifo(quadwords) << kGifStatFqcShift);
            }
        }
        if (taken) {
            auto draw = [own = std::move(own), fifo, learn] {
                if (own) own();
                fifo();
                learn();
            };
            if (queued) Vif1Run(std::move(draw));
            else draw();
        } else if (queued) {
            Vif1Run([copy, gif, fifo, learn] {
                const u32* at = copy->words.data();
                for (const auto& [count, from] : copy->runs) {
                    if (gif) Path3Kept(at, count, from, copy);
                    else Vif1().Words(at, count, from);
                    at += count;
                }
                fifo();
                learn();
            });
        } else {
            fifo();
            learn();
        }
    } catch (const MemoryFault& fault) {
        std::snprintf(text, sizeof text, "stopped: read outside memory at 0x%08X", unsigned(fault.address));
    }
    *Register(ch.base + kMadr) = state.madr;
    *Register(ch.base + kQwc) = state.qwc;
    *Register(ch.base + kTadr) = state.tadr;
    *Register(ch.base + kAsr0) = state.asr0;
    *Register(ch.base + kAsr1) = state.asr1;
    *Register(ch.base) = state.chcr;
    return text;
}
#else
/* A build whose port draws natively: a graphics channel's transfer is the port's (SetDmaTaker) or nobody's - there is no
   vector unit and no GS to send it to. */
std::string Walk(const Channel& ch, u32 chcr, bool describe) {
    Memory& m = GuestMemory();
    if (ch.base == 0x1000D000u || ch.base == 0x1000D400u) return Scratchpad(ch, chcr, describe);
    DmaRegisters regs{chcr, u32(m.Read(ch.base + kMadr, 4)), u32(m.Read(ch.base + kQwc, 4)), u32(m.Read(ch.base + kTadr, 4))};
    std::function<void()> own;
    const bool taken = g_dma_taker && (ch.base == 0x10009000u || ch.base == 0x1000A000u) && g_dma_taker(ch.base, regs, &own);
    CountUse(taken ? "transfers a port took" : ch.name);
    if (!taken)
        Note(std::string("none ") + ch.name, std::string(ch.name) + ": a transfer the port did not take, for hardware this build does not have (dropped)");
    else if (own)
        Vif1Run(std::move(own));
    DmaChannelState state{regs.chcr, regs.madr, taken ? 0 : regs.qwc, regs.tadr, u32(m.Read(ch.base + kAsr0, 4)), u32(m.Read(ch.base + kAsr1, 4))};
    if (!taken) {
        // Followed to its end all the same, its words nobody's: where it ended is what a program waits for.
        try {
            SendDmaBlocks(state, [](const u32*, u32, u32) {}, 1u << 16, ch.base != 0x1000A000u);
        } catch (const MemoryFault&) {
        }
        *Register(ch.base + kAsr0) = state.asr0;
        *Register(ch.base + kAsr1) = state.asr1;
    }
    *Register(ch.base + kMadr) = state.madr;
    *Register(ch.base + kTadr) = state.tadr;
    *Register(ch.base + kQwc) = 0;
    *Register(ch.base) = state.chcr;
    return taken ? "the port's" : "dropped";
}
#endif

}  // namespace

#if !PS2HOST_NATIVE_ONLY
void Path3Own(const u32* words, u32 count, u32 from, std::shared_ptr<const void> owner) {
    if (g_path3_masked || !g_path3_held.empty()) Path3Kept(words, count, from, std::move(owner));
    else scene::OwnWords(words, count, from, 3);
}

void SetVif1ChainFilter(std::function<void(Vif1Chain&)> filter) { g_vif1_filter = std::move(filter); }
void SetDmaWatch(std::function<void(u32, const u32*, u32, u32)> watch) { g_dma_watch = std::move(watch); }
#endif

void SetPrivilegedTaker(std::function<bool(u32, u64)> taker) { g_privileged_taker = std::move(taker); }

bool TakeTransfer(u32 channel, u32 tadr) {
    if (!g_dma_taker) return false;
    DmaRegisters regs{0x145, 0, 0, tadr};       // (a chain, its tags' upper halves too)
    std::function<void()> own;
    if (!g_dma_taker(channel, regs, &own)) return false;
    if (own) Vif1Run(std::move(own));
    return true;
}

void SendOwnWords(const u32* words, u32 count, u32 from) {
    auto kept = std::make_shared<std::vector<u32>>(words, words + count);
    Vif1Run([kept, from] { scene::OwnWords(kept->data(), u32(kept->size()), from, 3); });
}

#if !PS2HOST_NATIVE_ONLY
void SayNative() {
    const gs::UseCensus& gs = gs::TheGs().census;
    u64 registers = 0, dma = 0;
    for (int i = 0; i < 128; ++i) registers += gs.payload[i] + gs.packet[i];
    std::map<std::string, u64> channels;
    std::string who;
    for (const auto& [what, used] : g_used) {
        channels[what.first] += used.times;
        char one[96];
        std::snprintf(one, sizeof one, "; %s by %08X: %llu, last at %llu", what.first, unsigned(what.second),
                      (unsigned long long)used.times, (unsigned long long)used.frame);
        who += one;
    }
    for (const auto& [name, times] : channels) dma += times;
    const u64 vif = channels["VIF0"] + channels["VIF1"], gif = channels["GIF"] + gs.words;
    std::fprintf(stderr, "[native] %s: GS registers %llu, privileged %llu, GS memory read %llu, written %llu, palettes %llu; "
                 "VIF transfers %llu; GIF transfers %llu, words %llu; DMA transfers %llu%s\n",
                 registers + gs.privileged + gs.memory_read + gs.memory_written + gs.cluts + vif + gif + dma ? "the console's graphics used"
                                                                                                             : "nothing of the console's graphics used",
                 (unsigned long long)registers, (unsigned long long)gs.privileged, (unsigned long long)gs.memory_read,
                 (unsigned long long)gs.memory_written, (unsigned long long)gs.cluts, (unsigned long long)vif,
                 (unsigned long long)channels["GIF"], (unsigned long long)gs.words, (unsigned long long)dma, who.c_str());
}
#else
void SayNative() {
    std::string who;
    for (const auto& [what, used] : g_used)
        if (std::strcmp(what.first, "transfers a port took") != 0) who += std::string(" ") + what.first + " x" + std::to_string(used.times);
    std::fprintf(stderr, "[native] a build without the console's graphics; transfers dropped:%s\n", who.empty() ? " none" : who.c_str());
}
#endif

void SetDmaTaker(std::function<bool(u32, DmaRegisters&, std::function<void()>*)> taker) { g_dma_taker = std::move(taker); }

namespace {
std::string g_frames_dir;

int g_frames_every = 30, g_frames_limit = 100, g_frames_written = 0;
u64 g_frames_from = 0;
}  // namespace

void SetFrameDumps(const std::string& dir, int every, int limit, u64 from) {
    g_frames_dir = dir;
    g_frames_every = every > 0 ? every : 1;
    g_frames_limit = limit;
    g_frames_from = from;
}

#if !PS2HOST_NATIVE_ONLY
namespace {
long long g_trace_frame = -1;
std::function<void(u32*, u32, u32)> g_path2_filter;    // SetPath2Filter
}  // namespace

void SetPath2Filter(std::function<void(u32* words, u32 count, u32 from)> filter) { g_path2_filter = std::move(filter); }

void SetGsTraceFrame(long long frame) { g_trace_frame = frame; }
#endif

#if !PS2HOST_NATIVE_ONLY
namespace {
long long g_dump_frame = -1;
}  // namespace

void SetGsDumpFrame(long long frame) { g_dump_frame = frame; }
#endif

namespace {
u64 g_until_frame = 0;
bool g_until_reached = false;
}  // namespace

void SetUntilFrame(u64 frame) { g_until_frame = frame; }

namespace {
unsigned g_frame_times = 0;
u64 g_vif1_transfers = 0;       // DMA to VIF1 started: a game's frame of geometry, usually one each
}  // namespace

void SetFrameTimes(unsigned every) { g_frame_times = every; }

/* --frame-times: the frames since the last line, and how fast they went. */
void FrameTimes(u64 frame) {
    using Clock = std::chrono::steady_clock;
    static Clock::time_point last = Clock::now();
    static u64 last_frame = 0, last_transfers = 0, last_lost = 0, last_idle = 0, last_worker_us = 0, last_gs_us = 0;
    if (!g_frame_times || frame < last_frame + g_frame_times) return;
    const u64 lost = LostVblanks(), idle = IdleNanoseconds(), worker_us = Vif1BusyMicroseconds();
    const u64 gs_us = GsBusyMicroseconds();
    const Clock::time_point now = Clock::now();
    const double seconds = std::chrono::duration<double>(now - last).count();
    char job_text[1024] = "";
    if (seconds > 0)
        std::snprintf(job_text, sizeof job_text, "%s, GS thread busy %d%%",
                      worker_us != last_worker_us
                          ? (", VIF1's worker busy " +
                             std::to_string(int(100.0 * double(worker_us - last_worker_us) / 1e6 / seconds + 0.5)) + "%")
                                .c_str()
                          : "",
                      int(100.0 * double(gs_us - last_gs_us) / 1e6 / seconds + 0.5));
    last_worker_us = worker_us;
    last_gs_us = gs_us;
    // The EE's waits for the worker, when it waited at all.
    static u64 last_join = 0, last_behind = 0, last_full = 0;
    u64 join = 0, behind = 0, full = 0;
    Vif1WaitMicroseconds(&join, &behind, &full);
    if (seconds > 0 && (join != last_join || behind != last_behind || full != last_full)) {
        const auto share = [&](u64 us) { return int(100.0 * double(us) / 1e6 / seconds + 0.5); };
        const std::size_t used = std::strlen(job_text);
        std::snprintf(job_text + used, sizeof job_text - used, ", EE waiting: joins %d%%, frames %d%%, room %d%%",
                      share(join - last_join), share(behind - last_behind), share(full - last_full));
    }
    last_join = join;
    last_behind = behind;
    last_full = full;
    static u64 last_gpu_us = 0;
    const u64 gpu_us = GpuBusyMicroseconds();
    if (gpu_us != last_gpu_us && seconds > 0) {
        const std::size_t used = std::strlen(job_text);
        std::snprintf(job_text + used, sizeof job_text - used, ", GPU busy %d%%",
                      int(100.0 * double(gpu_us - last_gpu_us) / 1e6 / seconds + 0.5));
    }
    last_gpu_us = gpu_us;
#ifdef PS2HOST_VULKAN
    if (ps2gpu::Display* display = WindowDisplay()) {
        const ps2gpu::Display::Pacing p = display->TakePacing();
        if (p.presents && seconds > 0) {
            const std::size_t used = std::strlen(job_text);
            std::snprintf(job_text + used, sizeof job_text - used,
                          ", presents %.1f/s every %.2f ms (jitter %.2f, longest %.1f)", double(p.presents) / seconds,
                          p.mean_ms, p.jitter_ms, p.longest_ms);
        }
    }
#endif
#if !PS2HOST_NATIVE_ONLY
    static u64 last_guesses = 0;
    u64 guesses = 0, wrong = 0;
    Vif1Guesses(&guesses, &wrong);
    if (guesses != last_guesses) {
        const std::size_t used = std::strlen(job_text);
        std::snprintf(job_text + used, sizeof job_text - used, ", %llu status reads guessed (%llu wrong in all)",
                      (unsigned long long)(guesses - last_guesses), (unsigned long long)wrong);
    }
    last_guesses = guesses;
#endif
    static u64 last_chain_words = 0;
    if (g_chain_words != last_chain_words && seconds > 0) {
        const std::size_t used = std::strlen(job_text);
        std::snprintf(job_text + used, sizeof job_text - used, ", %.1f MB a second copied for VIF1's worker",
                      double(g_chain_words - last_chain_words) * 4 / 1e6 / seconds);
    }
    last_chain_words = g_chain_words;
    // Frames here are vertical blanks; a game that cannot keep up draws a
    // picture every other one (or less), which the VIF1 transfers show.
    {
        const std::string cpu = timeline::ThreadCpu();
        if (!cpu.empty()) {
            const std::size_t used = std::strlen(job_text);
            std::snprintf(job_text + used, sizeof job_text - used, "; CPU: %s", cpu.c_str());
        }
    }
    std::fprintf(stderr, "[frames] %llu-%llu: %.2f s, %.1f frames a second, %.1f VIF1 transfers a second%s\n",
                 static_cast<unsigned long long>(last_frame), static_cast<unsigned long long>(frame), seconds,
                 seconds > 0 ? double(frame - last_frame) / seconds : 0.0,
                 seconds > 0 ? double(g_vif1_transfers - last_transfers) / seconds : 0.0,
                 ((lost != last_lost ? ", " + std::to_string(lost - last_lost) + " vertical blanks lost (the EE busy through them)"
                                    : std::string()) +
                 (idle != last_idle && seconds > 0
                      ? ", EE idle " + std::to_string(int(100.0 * double(idle - last_idle) / 1e9 / seconds + 0.5)) + "%"
                      : std::string()) + job_text).c_str());
    last_lost = lost;
    last_idle = idle;
    last = now;
    last_frame = frame;
    last_transfers = g_vif1_transfers;
}
bool UntilFrameReached() { return g_until_reached; }

// F12 (or L3+R3): the next frame captured whole, for looking into what it
// drew - captures/<time>-frame<N>/ beside the PC settings: the picture at
// the internal resolution and at the PS2's, every drawing pass, GS local
// memory and the GS trace of the frame.
std::atomic<bool> g_capture_request{false};
long long g_capture_frame = -1;
std::string g_capture_dir;

void (*g_capture_hook)(const std::string&) = nullptr;

void StartCapture(u64 frame) {
    namespace fs = std::filesystem;
    fs::path base = SettingsPath().empty() ? fs::path("captures") : fs::path(SettingsPath()).parent_path() / "captures";
    char name[64];
    const std::time_t now = std::time(nullptr);
    std::tm tm{};
    localtime_s(&tm, &now);
    std::snprintf(name, sizeof name, "%04d%02d%02d-%02d%02d%02d-frame%llu", tm.tm_year + 1900, tm.tm_mon + 1,
                  tm.tm_mday, tm.tm_hour, tm.tm_min, tm.tm_sec, static_cast<unsigned long long>(frame + 1));
    const fs::path dir = base / name;
    std::error_code error;
    fs::create_directories(dir / "passes", error);
    if (error) {
        std::fprintf(stderr, "[capture] no directory %s: %s\n", dir.string().c_str(), error.message().c_str());
        return;
    }
    g_capture_dir = dir.string();
    // Two frames: a game drawing a picture every other blank (Burnout 3)
    // draws nothing in one of them. PS2HOST_CAPTURE_FRAMES=N: N of them in
    // replay.bin (pictures one after another, for engine/tools/gsmatch.py).
    static const long long frames = std::getenv("PS2HOST_CAPTURE_FRAMES")
                                        ? std::max(2LL, std::atoll(std::getenv("PS2HOST_CAPTURE_FRAMES")))
                                        : 2;
    g_capture_frame = (long long)frame + frames;
    GpuCaptureBegin(frame + 1, (dir / "passes").string());
#if !PS2HOST_NATIVE_ONLY
    gs::Gs& g = gs::TheGs();
    // The frames' GS stream (replay.bin), for --gs-replay: memory as it is
    // now, the GPU's drawing in it, the registers, then what comes.
    SyncGs();
    g.Finish();
    if (g.on_memory) g.on_memory(0, 16384, false);
    g.BeginRecord(std::fopen((dir / "replay.bin").string().c_str(), "wb"));
    if (std::FILE* f = std::fopen((dir / "trace.txt").string().c_str(), "w")) {
        g.trace_out = f;
        g.trace = true;
        std::fprintf(f, "[gs] ---- frame %llu (a capture)\n", static_cast<unsigned long long>(frame + 1));
    }
#endif
    std::fprintf(stderr, "[capture] frame %llu to %s\n", static_cast<unsigned long long>(frame + 1),
                 g_capture_dir.c_str());
    if (g_capture_hook) g_capture_hook(g_capture_dir);
}

void FinishCapture(u64 frame) {
    SyncGs();
#if !PS2HOST_NATIVE_ONLY
    gs::Gs& g = gs::TheGs();
    g.EndRecord();
    if (g.trace_out != stderr) {
        g.trace = false;
        std::fclose(g.trace_out);
        g.trace_out = stderr;
    }
#endif
    const std::string screen = GpuCaptureScreen(g_capture_dir);
    // What a port shows in the game's place or over it (its own page, a film,
    // a loading screen): not in the GS, so a picture of its own.
    std::vector<u32> shown;
    u32 shown_w = 640, shown_h = 448;
    if (LoadingScreen(&shown) || MoviePicture(&shown, &shown_w, &shown_h) || PagePicture(&shown, &shown_w, &shown_h))
        gs::WriteBmpFile(g_capture_dir + "/shown.bmp", shown, shown_w, shown_h);
#if !PS2HOST_NATIVE_ONLY
    g.Finish();
    if (g.on_memory) g.on_memory(0, 16384, false);      // the GPU's drawing, back in memory
    if (std::FILE* f = std::fopen((g_capture_dir + "/gsmem.bin").c_str(), "wb")) {
        std::fwrite(g.memory.data(), 1, 4u << 20, f);
        std::fclose(f);
    }
#endif
    if (std::FILE* f = std::fopen((g_capture_dir + "/info.txt").c_str(), "w")) {
        std::fprintf(f, "frame %llu\n%s\nresolution setting: %s\n", static_cast<unsigned long long>(frame),
                     screen.c_str(), Setting("resolution", "original").c_str());
#if !PS2HOST_NATIVE_ONLY
        std::fprintf(f, "files: shown.bmp (the port's own page, film or loading screen, if one was up), screen.bmp (as drawn, at the internal resolution), screen_1x.bmp (the PS2's "
                        "640x448), passes/ (each target as a pass left it, at 1x), gsmem.bin (GS local memory "
                        "after the frame: engine/tools/gsmem.py), trace.txt (the frame's GS packets and "
                        "primitives), replay.bin (the frames' GS stream: --gs-replay, PS2HOST_REPLAY_GPU, "
                        "PS2HOST_REPLAY_SCALE, PS2HOST_REPLAY_STOP_PRIM)\n");
#else
        std::fprintf(f, "files: shown.bmp (the port's own page, film or loading screen, if one was up), screen.bmp (as drawn, at the internal resolution), screen_1x.bmp, passes/ (each target as a pass left it, at 1x)\n");
#endif
        std::fclose(f);
    }
    std::fprintf(stderr, "[capture] saved %s\n", g_capture_dir.c_str());
    g_capture_frame = -1;
}

void RequestCapture() { g_capture_request = true; }

void SetCaptureHook(void (*hook)(const std::string& dir)) { g_capture_hook = hook; }

void FrameDone(u64 frame) {
    FrameTimes(frame);
    StepCost(frame);
    MusicBlank();
    timeline::Frame(frame);
    HeavyThreadsFrame();                // a phone's: the frame's work told to the system
    SampleFrame(frame);
#if !PS2HOST_NATIVE_ONLY
    Vu::SnapshotFrame(frame);
    // Time passes: unmasked, PATH3 sends what it still holds (in turn with
    // VIF1's, whose state PATH3's is).
    Vif1Run([] {
        if (!g_path3_masked && !g_path3_held.empty()) ReleasePath3(true);
    });
#endif
    if (g_until_frame && frame >= g_until_frame && !g_until_reached) {
        g_until_reached = true;
        StopRequested() = true;
        ForEachContext([](lifted::Context& each) { each.budget = -1; });
    }
    const bool dump = !g_frames_dir.empty() && g_frames_written < g_frames_limit && frame >= g_frames_from &&
                      frame % u64(g_frames_every) == 0;
    // Nothing here reads the GS this frame (no picture to the CPU, no dump,
    // no trace): the GS thread ends the frame itself where the frame's
    // packets end - the GPU's frame, the window's picture - and the EE goes
    // straight on (it waited for the GS and the GPU at every frame before).
    // PS2HOST_CAPTURE_FRAME=N: as F12 at frame N (a scripted run's).
    static const long long capture_at = std::getenv("PS2HOST_CAPTURE_FRAME") ? std::atoll(std::getenv("PS2HOST_CAPTURE_FRAME")) : -1;
    if ((long long)frame == capture_at) g_capture_request = true;
    if (g_capture_request.exchange(false) && g_capture_frame < 0 && GpuPrimary()) StartCapture(frame);
    const bool capturing = g_capture_frame >= 0 && (long long)frame == g_capture_frame;
#if PS2HOST_NATIVE_ONLY
    const bool cpu_reads_gs = dump || capturing;
#else
    const bool cpu_reads_gs = dump || (g_dump_frame >= 0 && (long long)frame == g_dump_frame) || g_trace_frame >= 0 ||
                              capturing;
#endif
    if (!cpu_reads_gs && GsFrame(frame)) {
        // The window's events first: the controllers' and the keyboard's
        // state as of now goes into the pad block the game reads this frame
        // (taken after it, every press reached the game a frame late).
        if (!PumpWindow()) throw GuestExit{0};          // the user closed the window
        DbcFrame();
        return;
    }
    // What reads the GS from here on - the picture, the GPU's frame, the
    // dumps - sees it with all of the frame's packets taken.
    JoinVif1();
    SyncGs();
#if !PS2HOST_NATIVE_ONLY
    gs::TheGs().SayCensus(frame);
#endif
    if (capturing) FinishCapture(frame);
#if !PS2HOST_NATIVE_ONLY
    if (g_dump_frame >= 0 && (long long)frame == g_dump_frame) {
        gs::Gs& g = gs::TheGs();
        g.Finish();
        if (g.on_memory) g.on_memory(0, 16384, false);      // the GPU's drawing, back in memory
        const std::string path = (g_frames_dir.empty() ? std::string(".") : g_frames_dir) + "/gsmem_" +
                                 std::to_string(frame) + ".bin";
        if (std::FILE* f = std::fopen(path.c_str(), "wb")) {
            std::fwrite(g.memory.data(), 1, 4u << 20, f);
            std::fclose(f);
            std::fprintf(stderr, "[gs] local memory after frame %llu written to %s\n",
                         static_cast<unsigned long long>(frame), path.c_str());
        }
    }
    if (g_trace_frame >= 0) {
        // From the end of the frame before to the end of six frames on: the
        // game draws a picture across several.
        if ((long long)frame + 1 == g_trace_frame) gs::TheGs().trace = true;
        else if ((long long)frame == g_trace_frame + 5) gs::TheGs().trace = false;
        if (gs::TheGs().trace) std::fprintf(gs::TheGs().trace_out, "[gs] ---- frame %llu\n", static_cast<unsigned long long>(frame + 1));
    }
#endif
    DbcFrame();
    PresentFrame();
    if (WindowClosed()) throw GuestExit{0};             // the user closed the window
    GpuShadowFrame(frame, dump ? g_frames_dir : std::string());
    if (!dump) return;
    char name[64];
    std::snprintf(name, sizeof name, "/frame_%06llu.bmp", static_cast<unsigned long long>(frame));
    std::vector<u32> cover;             // a port's loading screen, as shown in the game's place
    u32 movie_w = 0, movie_h = 0;
    bool covered = LoadingScreen(&cover);
    if (!covered && MoviePicture(&cover, &movie_w, &movie_h)) {     // a port's movie, at 640 x 448
        std::vector<u32> scaled(640 * 448);
        for (u32 y = 0; y < 448; ++y)
            for (u32 x = 0; x < 640; ++x) scaled[y * 640 + x] = cover[std::size_t(y * movie_h / 448) * movie_w + x * movie_w / 640];
        cover = std::move(scaled);
        covered = true;
    }
    std::vector<u32> page, small(640 * 448), game;
    if (!covered && PagePicture(&page, &movie_w, &movie_h)) {       // a port's page over the game's
        for (u32 y = 0; y < 448; ++y)
            for (u32 x = 0; x < 640; ++x) small[y * 640 + x] = page[std::size_t(y * movie_h / 448) * movie_w + x * movie_w / 640];
        u32 game_w = 0, game_h = 0;
        if (!gs::TheGs().Picture(&game, &game_w, &game_h)) game_w = game_h = 0;
        PageOverPicture(small, 640, 448, game, game_w, game_h, &cover);
        covered = true;
        static const char* const page_frames = std::getenv("PS2HOST_PAGE_FRAMES");
        std::snprintf(name, sizeof name, "/page_%06llu.bmp", static_cast<unsigned long long>(frame));
        if (page_frames) SavePageFrame(page_frames + std::string(name));
        std::snprintf(name, sizeof name, "/frame_%06llu.bmp", static_cast<unsigned long long>(frame));
    }
    static const bool full = std::getenv("PS2HOST_FULL_FRAMES") != nullptr;      // (every pixel as well, beside it)
    if (full && !covered) SaveFullFrame(g_frames_dir + "/full" + (name + 6));
    if (covered ? gs::WriteBmpFile(g_frames_dir + name, cover, 640, 448) : gs::TheGs().WriteBmp(g_frames_dir + name))
        ++g_frames_written;
#if !PS2HOST_NATIVE_ONLY
    // VU1's memories beside the picture, for engine/tools/vudis.py.
    for (const auto& [file, span] : {std::make_pair("/vu1_micro.bin", Vu1().micro), std::make_pair("/vu1_data.bin", Vu1().data)})
        if (FILE* out = std::fopen((g_frames_dir + file).c_str(), "wb")) {
            std::fwrite(span.data(), 1, span.size(), out);
            std::fclose(out);
        }
#endif
}

#if !PS2HOST_NATIVE_ONLY
bool Vif1Guessable(u32 address, u32 size) { return size == 4 && address == kGifStat; }

bool Vif1Guess(u32 address, u32* value) {
    if (!Vif1Async() || address != kGifStat || g_guessing_off || !g_gif_shadow.known) return false;
    // Read again straight away, the game waiting for it to change: it waits
    // for the worker.
    if (g_guessed_last == address) return false;
    g_guessed_last = address;
    const u32 guess = g_gif_shadow.value;
    ++g_guesses;
    Vif1Run([guess] {
        const u32 actual = *Register(kGifStat);
        if (actual == guess) return;
        g_guessing_off = true;
        if (g_wrong.fetch_add(1) < 8)
            std::fprintf(stderr, "[vif1] GIF_STAT guessed 0x%08X, held 0x%08X: no more guesses\n", unsigned(guess),
                         unsigned(actual));
    });
    *value = guess;
    return true;
}

void Vif1Settled(u32 address, u32 value) {
    if (address != kGifStat) return;
    if (g_check_guesses) {
        // What real time would have answered: a guess, or a wait for the worker.
        if (g_gif_shadow.known && g_guessed_last != address) {
            g_guessed_last = address;
            ++g_guesses;
            if (value != g_gif_shadow.value && g_wrong.fetch_add(1) < 32)
                std::fprintf(stderr, "[check] GIF_STAT would have been guessed 0x%08X, holds 0x%08X\n",
                             unsigned(g_gif_shadow.value), unsigned(value));
        } else {
            g_guessed_last = 0;
        }
        g_gif_shadow = {true, value};
        return;
    }
    if (g_guessed_last == address) g_guessed_last = 0;
    GifShadowFromMemory();
}

void Vif1Guesses(u64* guesses, u64* wrong) {
    *guesses = g_guesses.load();
    *wrong = g_wrong.load();
}

void SetCheckGuesses(bool on) { g_check_guesses = on; }
#endif

void DmaChannelEnded(u32 channel) {
    SetDStat(d_stat | (1u << channel));
    PostDmac(channel);
}

#if PS2HOST_NATIVE_ONLY
constexpr bool Traced() { return false; }
#else
bool Traced() { return gs::TheGs().trace; }
#endif

void InstallDevices() {
    Memory& m = GuestMemory();
    for (const Channel& ch : kChannels) {
        if (ch.base == 0x1000B000u || ch.base == 0x1000B400u) continue;     // the IPU's (ipu.cpp)
        const u32 chcr = ch.base, madr = ch.base + kMadr, qwc = ch.base + kQwc;
        // (its note once noted: the notes' set - a lock, a string made and compared - not asked again at every
        // start, thousands a second, unless every note is wanted)
        auto noted = std::make_shared<std::atomic<bool>>(false);
        m.OnWrite(chcr, [ch, madr, qwc, chcr, noted](u32, u64 value) {
            if (!(value & 0x100)) return;                       // STR not set
            Memory& memory = GuestMemory();
            // The text only when it is logged: a DMA start is thousands a second.
            const bool traced = Traced() && (ch.base == 0x10009000u || ch.base == 0x1000A000u);
            const bool asked = !noted->load(std::memory_order_relaxed) || NotingAll();
            const std::string key = asked ? std::string("dma ") + ch.name : std::string();
            const bool describe = traced || (asked && Noting(key));
            char text[256] = "";
            if (describe)
                std::snprintf(text, sizeof text,
                              "DMA %s started: CHCR=0x%08X MADR=0x%08X QWC=%u TADR=0x%08X (completed at once)",
                              ch.name, unsigned(value), unsigned(memory.Read(madr, 4)),
                              unsigned(memory.Read(qwc, 4)), unsigned(memory.Read(ch.base + kTadr, 4)));
#if !PS2HOST_NATIVE_ONLY
            if (traced) std::fprintf(gs::TheGs().trace_out, "[dma] %s\n", text);
#endif
            if (ch.base == 0x10009000u) ++g_vif1_transfers;
            // PS2HOST_TRACE_KICKS=<frame>: in that frame, each VIF1 or GIF
            // transfer started, with the guest's calls that started it - who
            // draws what (a high frame rate's search for a game's draw).
            static const long long kick_frame = [] {
                const char* e = std::getenv("PS2HOST_TRACE_KICKS");
                return e ? std::atoll(e) : -1ll;
            }();
            if (kick_frame >= 0 && (ch.base == 0x10009000u || ch.base == 0x1000A000u) &&
                (long long)FrameNumber() == kick_frame) {
                std::string calls;
                for (u32 a : CurrentCalls()) {
                    char one[16];
                    std::snprintf(one, sizeof one, " %08X", unsigned(a));
                    calls += one;
                }
                std::fprintf(stderr, "[kick] %s MADR=0x%08X QWC=%u CHCR=0x%08X <-%s\n", ch.name,
                             unsigned(memory.Read(madr, 4)), unsigned(memory.Read(qwc, 4)), unsigned(value),
                             calls.c_str());
            }
            const std::string walked = ch.walked ? Walk(ch, u32(value), describe) : std::string();
            if (describe && asked) {
                Note(key, ch.walked ? std::string(text) + ": " + walked : std::string(text));
                noted->store(true, std::memory_order_relaxed);
            }
            *Register(chcr) &= ~0x100u;                         // done
            SetDStat(d_stat | (1u << ch.status_bit));
            PostDmac(ch.status_bit);
        });
    }
    m.OnWrite(kDStat, [](u32, u64 value) {
        const u32 written = u32(value);
        SetDStat((d_stat & ~(written & 0xFFFFu)) ^ (written & 0xFFFF0000u));
    });
#if !PS2HOST_NATIVE_ONLY
    Vif1().on_mask_path3 = [](bool masked) {
        if (gs::TheGs().trace)
            std::fprintf(stderr, "[vif1] MSKPATH3 %d, %zu PATH3 words held\n", int(masked), g_path3_held.size());
        u32* stat = reinterpret_cast<u32*>(GuestMemory().Translate(kGifStat, 4));
        // Unmasking lets PATH3 take its turn: the packet group it is in goes
        // through before a mask can stop it again.
        *stat = masked ? (*stat | kGifStatM3P) : (*stat & ~(kGifStatM3P | kGifStatFqc));
        g_path3_masked = masked;
        if (!masked) ReleasePath3(false);
    };
    Vif1().on_direct = [](u32 word) { GsWord(2, word); };
    Vif1().on_direct_block = [](const u32* words, u32 count, u32 from) {
        if (!g_path2_filter || from == gs::Gs::kNoSource) return scene::DirectWords(words, count, from);
        static std::vector<u32> copy;
        copy.assign(words, words + count);
        g_path2_filter(copy.data(), count, from);
        scene::DirectWords(copy.data(), count, from);
    };
    Vif1().on_trace = [](const char* what) {
        if (gs::TheGs().trace) std::fprintf(gs::TheGs().trace_out, "[vif1] %s, %zu PATH3 words held\n", what, g_path3_held.size());
        // FLUSHA waits for PATH3 to finish: unmasked, all it holds goes.
        if (!g_path3_masked) ReleasePath3(true);
    };
    // VU1 behind VIF1; its XGKICKs are GIF PATH1.
    Vif1().vu = &Vu1();
    Vif1().double_buffered = true;
    Vif0().vu = &Vu0();
    Vu1().on_kick = [](u64 low, u64 high) { GsQword(1, low, high); };
    // (PS2HOST_GS_CENSUS: which microprogram's, by where its run began)
    static const bool census = std::getenv("PS2HOST_GS_CENSUS") != nullptr;
    Vu1().on_kick_block = [](const u32* words, u32 count) { GsWords(1, words, count, census ? 0xE0000000u | g_vu_thing_kind << 14 | Vu1().run_pc : ~0u); };
#endif
    // The GS's privileged registers: what is displayed. A 64-bit store reaches
    // both words; each passes the whole register on.
    for (u32 reg : {0x12000000u, 0x12000020u, 0x12000070u, 0x12000080u, 0x12000090u, 0x120000A0u, 0x120000E0u}) {
        for (u32 half : {0u, 4u}) {
            GuestMemory().OnWrite(reg + half, [reg](u32, u64) {
                const u64 whole = GuestMemory().Read(reg, 8);
#if PS2HOST_NATIVE_ONLY
                if (g_privileged_taker) g_privileged_taker(reg, whole);         // (no display registers but the port's)
#else
                if (!g_privileged_taker || !g_privileged_taker(reg, whole)) GsPrivileged(reg, whole);
#endif
            });
        }
    }
#if !PS2HOST_NATIVE_ONLY
    // The FIFO takes whole quadwords; the store's last word hands all four over.
    // With VIF1's worker, in turn after what it has (memory.cpp lets the
    // store through without waiting).
    m.OnWrite(kVif1Fifo + 12, [](u32, u64) {
        CountUse("VIF1");
        const u32* fifo = Register(kVif1Fifo);
        const std::array<u32, 4> words{fifo[0], fifo[1], fifo[2], fifo[3]};
        if (Shadowing()) {
            // Commands of a word, as the FIFO's quadwords are here: MSKPATH3's
            // effect followed, the others leaving GIF_STAT be; anything else,
            // and what it leaves is not known.
            GifShadowFromMemory();
            g_guessed_last = 0;
            for (u32 word : words) {
                const u32 cmd = (word >> 24) & 0x7F;
                if (cmd == 0x06) ShadowMask((word >> 15) & 1);
                else if (!(cmd <= 0x05 || cmd == 0x07 || cmd == 0x10 || cmd == 0x11 || cmd == 0x13))
                    g_gif_shadow.known = false;
            }
        }
        Vif1Run([words] {
            for (u32 word : words) Vif1().Word(word);
        });
    });
#endif
    m.OnRead(kGsCsr, [](u32, u64 stored) {
        static u64 field = 0;
        field ^= 1u << 13;                          // FIELD alternates each frame
        return (stored & ~u64(1u << 13)) | field | (1u << 3);   // VSINT pending
    });
    m.OnRead(0x1000F000u, [](u32, u64) { return u64(IntcStat()); });     // INTC_STAT
    m.OnWrite(0x1000F000u, [](u32, u64 value) { ClearIntcStat(u32(value) & 0x7FFFu); });
    InstallTimers();
#if !PS2HOST_NATIVE_ONLY
    InstallIpu();
#endif
}

}  // namespace ps2host
