/*
 * Source DMA transfers, walked at once (dma.h).
 */

#include "ps2host/dma.h"

#include <cstdint>
#include <cstdlib>
#include <cstring>

#include "ps2host/memory.h"

namespace ps2host {

std::uint32_t g_dma_source = 0;


namespace {

constexpr std::uint32_t kScratchpad = 0x70000000u;

inline std::uint32_t Address(std::uint64_t tag) {
    const std::uint32_t address = std::uint32_t(tag >> 32) & 0x7FFFFFF0u;
    return (tag >> 63) ? kScratchpad | (address & 0x3FF0u) : address;
}

// MADR's and TADR's bit 31 (SPR): the address is in the scratchpad.
inline std::uint32_t Dmac(std::uint32_t address) {
    return (address >> 31) ? kScratchpad | (address & 0x3FF0u) : address;
}

// Fast direct translation for plain RDRAM (all user/uncached mirrors) and
// scratchpad without calling Memory::Read/Translate/HookIndex per DMA tag.
inline const std::uint8_t* PlainPtr(std::uint32_t addr, std::uint32_t bytes,
                                    const std::uint8_t* rdram, const std::uint8_t* spr) {
    const std::uint32_t top = addr >> 28;
    if (top == 0x0u || top == 0x2u || top == 0x3u) {
        const std::uint32_t offset = addr & 0x0FFFFFFFu;
        if (offset <= kRdramSize && bytes <= kRdramSize - offset) return rdram + offset;
        return nullptr;
    }
    if (top == 0x7u) {
        const std::uint32_t offset = addr - kScratchpadBase;
        if (offset <= kScratchpadSize && bytes <= kScratchpadSize - offset) return spr + offset;
        return nullptr;
    }
    return nullptr;
}

bool DmaFastEnabled() {
    static const bool enabled = [] {
        const char* e = std::getenv("PS2HOST_DMA_FAST");
        return !(e && (std::strcmp(e, "0") == 0 || std::strcmp(e, "off") == 0));
    }();
    return enabled;
}

template <class Sink>
inline void SendFast(std::uint32_t from, std::uint32_t quadwords, DmaOutcome& outcome,
                     Memory& m, const std::uint8_t* rdram, const std::uint8_t* spr, Sink&& words) {
    if (!quadwords) return;
    from = Dmac(from);
    const std::uint32_t bytes = 16u * quadwords;
    const std::uint8_t* p = PlainPtr(from, bytes, rdram, spr);
    if (p && (reinterpret_cast<std::uintptr_t>(p) & 3u) == 0) {
        words(reinterpret_cast<const std::uint32_t*>(p), 4u * quadwords, from);
    } else {
        for (std::uint32_t i = 0; i < 4u * quadwords; ++i) {
            const std::uint32_t value = std::uint32_t(m.Read(from + 4u * i, 4));
            words(&value, 1, from + 4u * i);
        }
    }
    outcome.quadwords += quadwords;
}

template <class Sink>
DmaOutcome WalkDmaFast(DmaChannelState& ch, Sink&& word, std::uint32_t max_tags, bool tags) {
    DmaOutcome outcome;
    Memory& m = GuestMemory();
    const std::uint8_t* const rdram = m.rdram();
    const std::uint8_t* const spr = m.scratchpad();

    const std::uint32_t mode = (ch.chcr >> 2) & 3u;
    // Normal mode, or a chain resumed with QWC still owed: data from MADR first.
    const bool started_with_qwc = ch.qwc != 0;
    if (ch.qwc) {
        SendFast(ch.madr, ch.qwc, outcome, m, rdram, spr, word);
        ch.madr += 16u * ch.qwc;
        ch.qwc = 0;
    }
    // A chain's QWC sent after a refe or end tag (CHCR's TAG; 0 on a fresh start) ends it.
    const std::uint32_t last_id = (ch.chcr >> 28) & 7u;
    if (mode != 1 || (started_with_qwc && (last_id == 0 || last_id == 7))) {
        outcome.ended = true;
        return outcome;
    }
    // TTE: the VIFs take a tag's upper half as VIFcodes; the GIF does not.
    const bool transfer_tags = tags && ((ch.chcr >> 6) & 1u);
    const bool irq_ends = ((ch.chcr >> 7) & 1u) != 0;
    std::uint32_t depth = (ch.chcr >> 4) & 3u;       // ASP: call stack depth

    while (outcome.tags < max_tags) {
        const std::uint32_t raw_tadr = ch.tadr;
        const std::uint32_t tag_addr = Dmac(raw_tadr);
        const std::uint8_t* const tag_ptr = PlainPtr(tag_addr, 16u, rdram, spr);
        std::uint64_t tag = 0;
        if (tag_ptr) {
            std::memcpy(&tag, tag_ptr, 8);
        } else {
            tag = m.Read(tag_addr, 8);
        }
        ++outcome.tags;
        ch.chcr = (ch.chcr & 0xFFFFu) | (std::uint32_t(tag) & 0xFFFF0000u);     // TAG

        const std::uint32_t qwc = std::uint32_t(tag) & 0xFFFFu;
        const std::uint32_t id = std::uint32_t(tag >> 28) & 7u;
        const std::uint32_t after = raw_tadr + 16u;
        bool end = false;
        bool is_inline = true;
        std::uint32_t data = after;
        switch (id) {
            case 0: data = Address(tag); end = true; is_inline = false; break;          // refe
            case 1: ch.tadr = after + 16u * qwc; break;                                 // cnt
            case 2: ch.tadr = Address(tag); break;                                      // next
            case 3: case 4: data = Address(tag); ch.tadr = after; is_inline = false; break; // ref, refs
            case 5:                                                                     // call
                if (depth == 0) ch.asr0 = after + 16u * qwc;
                else ch.asr1 = after + 16u * qwc;
                if (depth < 2) ++depth;
                ch.tadr = Address(tag);
                break;
            case 6:                                                                     // ret
                if (depth == 0) end = true;
                else ch.tadr = (--depth == 0) ? ch.asr0 : ch.asr1;
                break;
            case 7: end = true; break;                                                  // end
        }

        // Fast path: when TTE is active on an inline tag (cnt/next/call/ret/end)
        // in RDRAM with non-zero QWC, the 2 TTE words at tadr+8 and the 4*qwc
        // payload words at tadr+16 are contiguous in memory. Emit them in one
        // coalesced span while preserving exact guest `from` addresses.
        bool coalesced = false;
        if (transfer_tags && is_inline && qwc && (raw_tadr >> 31) == 0 && tag_ptr &&
            (reinterpret_cast<std::uintptr_t>(tag_ptr) & 3u) == 0) {
            if (PlainPtr(tag_addr, 16u + 16u * qwc, rdram, spr)) {
                word(reinterpret_cast<const std::uint32_t*>(tag_ptr + 8), 2u + 4u * qwc, raw_tadr + 8u);
                outcome.quadwords += qwc;
                coalesced = true;
            }
        }
        if (!coalesced) {
            if (transfer_tags) {
                if (tag_ptr && (reinterpret_cast<std::uintptr_t>(tag_ptr) & 3u) == 0) {
                    word(reinterpret_cast<const std::uint32_t*>(tag_ptr + 8), 2u, raw_tadr + 8u);
                } else {
                    const std::uint32_t high[2] = {
                        std::uint32_t(m.Read(tag_addr + 8u, 4)),
                        std::uint32_t(m.Read(tag_addr + 12u, 4)),
                    };
                    word(high, 2u, raw_tadr + 8u);
                }
            }
            if (qwc) SendFast(data, qwc, outcome, m, rdram, spr, word);
        }

        ch.madr = data + 16u * qwc;
        if (end || (irq_ends && ((tag >> 31) & 1u))) {
            outcome.ended = true;
            break;
        }
    }
    ch.chcr = (ch.chcr & ~0x30u) | (depth << 4);
    return outcome;
}

void SendReference(std::uint32_t from, std::uint32_t quadwords, DmaOutcome& outcome, const DmaBlockSink& words) {
    Memory& m = GuestMemory();
    from = Dmac(from);
    const std::uint32_t physical = from & 0x1FFFFFFFu;
    const bool plain = physical < 0x10000000u || (from >> 28) == 0x7;
    const std::uint8_t* p = plain && quadwords ? m.Translate(from, 16 * quadwords) : nullptr;
    if (p && reinterpret_cast<std::uintptr_t>(p) % 4 == 0) {
        words(reinterpret_cast<const std::uint32_t*>(p), 4 * quadwords, from);
    } else {
        for (std::uint32_t i = 0; i < 4 * quadwords; ++i) {
            const std::uint32_t value = std::uint32_t(m.Read(from + 4 * i, 4));
            words(&value, 1, from + 4 * i);
        }
    }
    outcome.quadwords += quadwords;
}

}  // namespace

DmaOutcome SendDma(DmaChannelState& ch, const std::function<void(std::uint32_t)>& word,
                   std::uint32_t max_tags, bool tags) {
    return SendDmaBlocks(ch, [&word](const std::uint32_t* words, std::uint32_t count, std::uint32_t from) {
        for (std::uint32_t i = 0; i < count; ++i) {
            g_dma_source = from + 4 * i;
            word(words[i]);
        }
    }, max_tags, tags);
}

DmaOutcome SendDmaBlocksReference(DmaChannelState& ch, const DmaBlockSink& word, std::uint32_t max_tags,
                                  bool tags) {
    DmaOutcome outcome;
    const std::uint32_t mode = (ch.chcr >> 2) & 3;
    const bool started_with_qwc = ch.qwc != 0;
    if (ch.qwc) {
        SendReference(ch.madr, ch.qwc, outcome, word);
        ch.madr += 16 * ch.qwc;
        ch.qwc = 0;
    }
    const std::uint32_t last_id = (ch.chcr >> 28) & 7;
    if (mode != 1 || (started_with_qwc && (last_id == 0 || last_id == 7))) {
        outcome.ended = true;
        return outcome;
    }
    const bool transfer_tags = tags && ((ch.chcr >> 6) & 1), irq_ends = (ch.chcr >> 7) & 1;
    std::uint32_t depth = (ch.chcr >> 4) & 3;
    Memory& m = GuestMemory();
    while (outcome.tags < max_tags) {
        const std::uint64_t tag = m.Read(Dmac(ch.tadr), 8);
        ++outcome.tags;
        ch.chcr = (ch.chcr & 0xFFFFu) | (std::uint32_t(tag) & 0xFFFF0000u);
        if (transfer_tags) {
            const std::uint32_t high[2] = {std::uint32_t(m.Read(Dmac(ch.tadr) + 8, 4)), std::uint32_t(m.Read(Dmac(ch.tadr) + 12, 4))};
            word(high, 2, ch.tadr + 8);
        }
        const std::uint32_t qwc = std::uint32_t(tag) & 0xFFFFu;
        const std::uint32_t id = std::uint32_t(tag >> 28) & 7;
        const std::uint32_t after = ch.tadr + 16;
        bool end = false;
        std::uint32_t data = after;
        switch (id) {
            case 0: data = Address(tag); end = true; break;
            case 1: ch.tadr = after + 16 * qwc; break;
            case 2: ch.tadr = Address(tag); break;
            case 3: case 4: data = Address(tag); ch.tadr = after; break;
            case 5:
                if (depth == 0) ch.asr0 = after + 16 * qwc;
                else ch.asr1 = after + 16 * qwc;
                if (depth < 2) ++depth;
                ch.tadr = Address(tag);
                break;
            case 6:
                if (depth == 0) end = true;
                else ch.tadr = (--depth == 0) ? ch.asr0 : ch.asr1;
                break;
            case 7: end = true; break;
        }
        SendReference(data, qwc, outcome, word);
        ch.madr = data + 16 * qwc;
        if (end || (irq_ends && (tag >> 31) & 1)) {
            outcome.ended = true;
            break;
        }
    }
    ch.chcr = (ch.chcr & ~0x30u) | (depth << 4);
    return outcome;
}

DmaOutcome SendDmaBlocks(DmaChannelState& ch, const DmaBlockSink& word, std::uint32_t max_tags,
                         bool tags) {
    if (!DmaFastEnabled()) return SendDmaBlocksReference(ch, word, max_tags, tags);
    return WalkDmaFast(ch, word, max_tags, tags);
}

DmaOutcome CollectDmaChain(DmaChannelState& ch, std::vector<std::uint32_t>& out_words,
                           std::vector<std::pair<std::uint32_t, std::uint32_t>>& out_runs,
                           std::uint32_t max_tags, bool tags) {
    auto append = [&out_words, &out_runs](const std::uint32_t* words, std::uint32_t count, std::uint32_t from) {
        if (!count) return;
        const std::size_t old_size = out_words.size();
        out_words.resize(old_size + count);
        std::memcpy(out_words.data() + old_size, words, std::size_t(count) * 4u);
        if (!out_runs.empty() && out_runs.back().second + out_runs.back().first * 4u == from) {
            out_runs.back().first += count;
        } else {
            out_runs.emplace_back(count, from);
        }
    };
    if (!DmaFastEnabled()) return SendDmaBlocksReference(ch, append, max_tags, tags);
    return WalkDmaFast(ch, append, max_tags, tags);
}

}  // namespace ps2host
