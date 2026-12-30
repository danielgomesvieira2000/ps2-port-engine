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
#include <cstring>

#include "ps2host/dma.h"
#include "ps2host/scene_2d.h"
#include "ps2host/vu.h"

namespace ps2host {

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
        const std::uint32_t v = std::uint32_t(b[0]) | std::uint32_t(b[1]) << 8;
        c[0] = (v & 0x1F) << 3;
        c[1] = ((v >> 5) & 0x1F) << 3;
        c[2] = ((v >> 10) & 0x1F) << 3;
        c[3] = ((v >> 15) & 1) << 7;
        return;
    }
    const std::uint32_t width = 4u >> vl;           // bytes per component
    for (std::uint32_t i = 0; i <= vn; ++i) {
        const std::uint8_t* e = b + i * width;
        if (width == 4) std::memcpy(&c[i], e, 4);
        else if (width == 2) {
            const std::uint16_t h = std::uint16_t(e[0] | e[1] << 8);
            c[i] = u.unsigned_ ? h : std::uint32_t(std::int32_t(std::int16_t(h)));
        } else {
            c[i] = u.unsigned_ ? e[0] : std::uint32_t(std::int32_t(std::int8_t(e[0])));
        }
    }
    if (vn == 0) c[1] = c[2] = c[3] = c[0];             // S: every field
    else if (vn == 1) { c[2] = c[0]; c[3] = c[1]; }     // V2: x y x y
}

void VifStream::UnpackData(std::uint32_t word) {
    Unpack& u = unpack_;
    for (int i = 0; i < 4; ++i) u.bytes.push_back(std::uint8_t(word >> (8 * i)));
    const std::uint32_t vl = u.format & 3, vn = (u.format >> 2) & 3;
    const bool v45 = vn == 3 && vl == 3;
    const std::uint32_t size = v45 ? 2 : (vn + 1) * (4u >> vl);
    std::size_t at = 0;
    while (u.bytes.size() - at >= size && u.written < u.num) {
        std::uint32_t c[4];
        Element(u.bytes.data() + at, c);
        at += size;
        WriteElement(c, true);
        UnpackFill();
    }
    u.bytes.erase(u.bytes.begin(), u.bytes.begin() + std::ptrdiff_t(at));
}

void VifStream::UnpackRun(const std::uint32_t* words, std::uint32_t count) {
    Unpack& u = unpack_;
    const std::uint32_t vl = u.format & 3, vn = (u.format >> 2) & 3;
    const std::uint32_t size = (vn == 3 && vl == 3) ? 2 : (vn + 1) * (4u >> vl);
    // An element part-read before this run: a word at a time until the byte
    // buffer is empty again (a word's end is an element's every few words -
    // V3-16's 6 bytes every 3).
    while (!u.bytes.empty() && count > 0 && u.written < u.num) {
        UnpackData(*words++);
        --count;
    }
    if (!u.bytes.empty()) {
        for (std::uint32_t i = 0; i < count; ++i) UnpackData(words[i]);
        return;
    }
    // Then straight from the words' bytes (the bytes are the same; the byte
    // buffer would hold just these), elements of any size; what is left, part
    // of an element or past the last, kept as UnpackData keeps it.
    const std::uint8_t* const bytes = reinterpret_cast<const std::uint8_t*>(words);
    const std::size_t total = std::size_t(count) * 4;
    std::size_t used = 0;
    // The usual case, in one loop: CL >= WL (no filling writes) - each
    // element stored as WriteElement would, its address kept by counting
    // rather than dividing. Unmasked with no addition (STMOD 0) stored as it
    // is; masked or added (Burnout 3's STMOD 1 unpacks, half of them) through
    // Store.
    if (vu && write_length_ != 0 && write_length_ <= cycle_length_ && (vl != 3 || vn == 3)) {    // (vl 3 is V4-5 alone)
        const std::uint32_t wl = write_length_, cl = cycle_length_;
        std::uint32_t k = u.written, in_cycle = k % wl, base = u.address + (k / wl) * cl;
        const bool zero_extend = u.unsigned_;
        auto word = [](const std::uint8_t* p) {
            std::uint32_t w;
            std::memcpy(&w, p, 4);
            return w;
        };
        auto half = [zero_extend](const std::uint8_t* p) {
            const std::uint32_t h = std::uint32_t(p[0]) | std::uint32_t(p[1]) << 8;
            return zero_extend ? h : std::uint32_t(std::int32_t(std::int16_t(std::uint16_t(h))));
        };
        auto byte = [zero_extend](std::uint8_t b) {
            return zero_extend ? std::uint32_t(b) : std::uint32_t(std::int32_t(std::int8_t(b)));
        };
        const bool plain = !u.masked && mode == 0;
        const bool three = vn == 2;                         // V3 leaves w as it was
        // WriteElement's masked or added store of element `c` at `q`.
        auto store = [&](std::uint32_t* q, const std::uint32_t c[4], std::uint32_t position) {
            for (std::uint32_t f = 0; f < 4; ++f) {
                const std::uint32_t m = u.masked ? (mask >> (position * 8 + f * 2)) & 3 : 0;
                switch (m) {
                    case 0: {
                        if (three && f == 3) break;
                        std::uint32_t v = c[f];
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
        };
        // V4-32 writing every quadword it passes (WL = CL): the words as they
        // are into consecutive quadwords - a run at a time, up to the end of
        // data memory (the vertices the game sends, most of an UNPACK's data).
        if (plain && u.format == 0xC && wl == cl) {
            while (total - used >= 16 && k < u.num) {
                const std::uint32_t at = u.address + k;
                const std::uint32_t n =
                    std::min({std::uint32_t((total - used) / 16), u.num - k, vu->QuadsToEnd(at)});
                std::memcpy(vu->Quad(at), bytes + used, std::size_t(n) * 16);
                used += std::size_t(n) * 16;
                k += n;
            }
            in_cycle = k % wl;
            base = u.address + (k / wl) * cl;
        }
        while (total - used >= size && k < u.num) {
            std::uint32_t* const target = vu->Quad(base + in_cycle);
            std::uint32_t element[4];
            std::uint32_t* q = plain ? target : element;
            const std::uint8_t* b = bytes + used;
            switch (u.format) {
                case 0xC: std::memcpy(q, b, 16); break;                             // V4-32
                case 0x8: std::memcpy(q, b, 12); break;                             // V3-32: w stays
                case 0x4: {                                                         // V2-32: x y x y
                    const std::uint32_t x = word(b), y = word(b + 4);
                    q[0] = x; q[1] = y; q[2] = x; q[3] = y;
                    break;
                }
                case 0x0: q[0] = q[1] = q[2] = q[3] = word(b); break;              // S-32
                case 0xD: q[0] = half(b); q[1] = half(b + 2); q[2] = half(b + 4); q[3] = half(b + 6); break;  // V4-16
                case 0x9: q[0] = half(b); q[1] = half(b + 2); q[2] = half(b + 4); if (!plain) q[3] = 0; break; // V3-16
                case 0x5: {                                                         // V2-16
                    const std::uint32_t x = half(b), y = half(b + 2);
                    q[0] = x; q[1] = y; q[2] = x; q[3] = y;
                    break;
                }
                case 0x1: q[0] = q[1] = q[2] = q[3] = half(b); break;              // S-16
                case 0xE: q[0] = byte(b[0]); q[1] = byte(b[1]); q[2] = byte(b[2]); q[3] = byte(b[3]); break;  // V4-8
                case 0xA: q[0] = byte(b[0]); q[1] = byte(b[1]); q[2] = byte(b[2]); if (!plain) q[3] = 0; break; // V3-8
                case 0x6: {                                                         // V2-8
                    const std::uint32_t x = byte(b[0]), y = byte(b[1]);
                    q[0] = x; q[1] = y; q[2] = x; q[3] = y;
                    break;
                }
                case 0x2: q[0] = q[1] = q[2] = q[3] = byte(b[0]); break;           // S-8
                default: {                                                          // V4-5
                    const std::uint32_t v = std::uint32_t(b[0]) | std::uint32_t(b[1]) << 8;
                    q[0] = (v & 0x1F) << 3;
                    q[1] = ((v >> 5) & 0x1F) << 3;
                    q[2] = ((v >> 10) & 0x1F) << 3;
                    q[3] = ((v >> 15) & 1) << 7;
                    break;
                }
            }
            if (!plain) store(target, element, std::min(in_cycle, 3u));
            used += size;
            ++k;
            if (++in_cycle == wl) {
                in_cycle = 0;
                base += cl;
            }
        }
        u.written = k;
    }
    while (total - used >= size && u.written < u.num) {
        std::uint32_t c[4];
        Element(bytes + used, c);
        used += size;
        WriteElement(c, true);
        UnpackFill();
    }
    u.bytes.insert(u.bytes.end(), bytes + used, bytes + total);
}

void VifStream::Start(std::uint32_t pc) {
    if (double_buffered) {
        top = tops;
        dbf ^= 1;
        tops = base + (dbf ? offset : 0);
    }
    itop = itops;
    if (!vu) return;
    vu->top = top;
    vu->itop = itop;
    vu->Run(pc);
    end_pc_ = vu->resume;
}

void VifStream::Words(const std::uint32_t* words, std::uint32_t count, std::uint32_t from) {
    for (std::uint32_t i = 0; i < count;) {
        if (pending_ && data_ == Data::Unpack) {
            const std::uint32_t run = std::min(pending_, count - i);
            pending_ -= run;
            data_words_ += run;
            data_index_ += run;
            g_dma_source = from + 4 * i;
            UnpackRun(words + i, run);
            i += run;
            continue;
        }
        // Microcode a run at a time: Burnout 3 sends its programs again every
        // frame (a word at a time through Word, each compared alone, was a
        // sixth of the VIF1 worker's own time at 144 pictures a second).
        if (pending_ && data_ == Data::Mpg && vu) {
            const std::uint32_t run = std::min(pending_, count - i);
            const std::size_t size = vu->micro.size();
            const std::size_t at = (mpg_address_ + 4 * std::size_t(data_index_)) & (size - 1);
            const std::size_t first = std::min<std::size_t>(std::size_t(run) * 4, size - at);
            bool changed = std::memcmp(vu->micro.data() + at, words + i, first) != 0;
            if (changed) std::memcpy(vu->micro.data() + at, words + i, first);
            if (first < std::size_t(run) * 4) {        // wrapped past the end of micro memory
                const std::uint8_t* rest = reinterpret_cast<const std::uint8_t*>(words + i) + first;
                if (std::memcmp(vu->micro.data(), rest, std::size_t(run) * 4 - first) != 0) {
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
        if (pending_ && data_ == Data::Direct && on_direct_block) {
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
    }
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
                        std::memcpy(vu->micro.data() + at, &word, 4);
                        vu->MicroWritten();
                    }
                }
                break;
            case Data::Unpack: UnpackData(word); break;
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
    const std::uint32_t nop = nop_;
    nop_ = command == 0 ? word & 0xFFFFFF : 0;
    if (command >= 0x60) {
        Unpack& u = unpack_;
        u.format = command & 0xF;
        u.masked = (command & 0x10) != 0;
        u.unsigned_ = (immediate & 0x4000) != 0;
        u.address = immediate & 0x3FF;
        if (double_buffered && (immediate & 0x8000)) u.address += tops;
        u.num = num ? num : 256;
        u.written = 0;
        u.bytes.clear();
        pending_ = UnpackWords(command & 0xF, u.num);
        // (a thing's start: its header to VU address 0 - PS2HOST_VU_PROFILE's kind, its size)
        if (!(immediate & 0x8000) && (immediate & 0x3FF) == 0) g_vu_thing_kind = pending_;
        data_ = Data::Unpack;
        UnpackFill();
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
        case 0x07:                                          // MARK: a port's own work, here in the stream
            if (const auto& mark = scene::OnMark()) mark(word & 0xFFFFFF, nop);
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
        default: break;                                     // NOP, FLUSH*: nothing waits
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
                   std::to_string(vu->compiled_pairs()) + " compiled: " + std::to_string(vu->compiled_entries()) +
                   " entered, " + std::to_string(vu->compiled_stale()) + " stale, " +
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
    return stream;
}

VifStream& Vif0() {
    static VifStream stream;
    return stream;
}

}  // namespace ps2host
