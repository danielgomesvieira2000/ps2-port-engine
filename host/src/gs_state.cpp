/*
 * What the console's GS and a port's native draws share (gs.h): a draw's
 * state by its registers' addresses, a texture's mipmap levels and the choice
 * among them. And, in a build without the console's GS (PS2HOST_NATIVE_ONLY),
 * all there is in its place: the port's payloads handed to the renderer.
 */

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#include "ps2host/gs.h"
#include "ps2host/run.h"
#include "ps2host/scene_2d.h"

namespace ps2host {
namespace gs {

namespace {

u32 Bits(u64 value, int low, int count) { return u32((value >> low) & ((1ull << count) - 1)); }

u32 BitsPerPixel(u32 psm) {
    switch (psm) {
        case PSMCT16: case PSMCT16S: case PSMZ16: case PSMZ16S: return 16;
        case PSMT8: return 8;
        case PSMT4: return 4;
        default: return 32;
    }
}

}  // namespace

MipLevels LevelsOf(const Context& c) {
    MipLevels m;
    m.tbp[0] = Bits(c.tex0, 0, 14);
    m.tbw[0] = Bits(c.tex0, 14, 6);
    const u32 mxl = std::min(Bits(c.tex1, 2, 3), 6u), mmin = Bits(c.tex1, 6, 3);
    if (mxl == 0 || mmin < 2 || mmin > 5) return m;
    m.count = mxl + 1;
    const u32 tw = 1u << std::min(Bits(c.tex0, 26, 4), 10u), th = 1u << std::min(Bits(c.tex0, 30, 4), 10u);
    const u32 bits = BitsPerPixel(Bits(c.tex0, 20, 6));
    for (u32 n = 1; n <= mxl; ++n) {
        if (n <= 3 && Bits(c.tex1, 9, 1)) {
            const u32 w = std::max(1u, tw >> (n - 1)), h = std::max(1u, th >> (n - 1));
            m.tbp[n] = m.tbp[n - 1] + w * h * bits / 8 / 256;
            m.tbw[n] = std::max(1u, m.tbw[n - 1] / 2);
        } else {
            const u64 r = n <= 3 ? c.miptbp1 : c.miptbp2;
            const int shift = int((n - 1) % 3) * 20;
            m.tbp[n] = Bits(r, shift, 14);
            m.tbw[n] = Bits(r, shift + 14, 6);
        }
    }
    return m;
}

u32 MipMode(const Context& c) {
    static const bool off = std::getenv("PS2HOST_NO_MIPMAPS") != nullptr;     // to compare: level 0 alone, as before
    if (off) return 0;
    const int k = int(s32(Bits(c.tex1, 32, 12) << 20) >> 20);
    if (LevelsOf(c).count == 1 || (Bits(c.tex1, 0, 1) && k <= 0)) return 0;
    return 2u | std::min(Bits(c.tex1, 2, 3), 6u) << 2 | Bits(c.tex1, 6, 3) << 5 | Bits(c.tex1, 5, 1) << 8 |
           Bits(c.tex1, 0, 1) << 9 | Bits(c.tex1, 19, 2) << 10 | Bits(c.tex1, 32, 12) << 16;
}

MipChoice ChooseLevel(u32 m, float q) {
    MipChoice out;
    const int mxl = int((m >> 2) & 7), mmin = int((m >> 5) & 7);
    float lod = float(s32(m << 4) >> 20) / 16.0f;      // K, 4 fractional bits
    if (!((m >> 9) & 1)) lod += -std::log2(std::fabs(q)) * float(1u << ((m >> 10) & 3));
    if (!(lod > 0.0f)) {
        out.linear = (m >> 8) & 1;
        return out;
    }
    out.linear = mmin == 4 || mmin == 5;
    if (mmin == 2 || mmin == 4) {
        out.n0 = out.n1 = int(std::min(std::floor(lod + 0.5f), float(mxl)));
        return out;
    }
    lod = std::min(lod, float(mxl));
    out.n0 = int(std::floor(lod));
    out.f = lod - float(out.n0);
    out.n1 = out.n0 < mxl && out.f > 0.0f ? out.n0 + 1 : out.n0;
    return out;
}

bool SetState(GsTypes::DrawState& d, u32 address, u64 value) {
    Context& c = d.ctx[address & 1];            // (0x06/7, 0x08/9, 0x14/5, 0x16/7, 0x18/9, 0x34-7, 0x40-3, 0x4A-F)
    switch (address) {
        case 0x00: d.prim = value; break;
        case 0x01: case 0x02: case 0x03: case 0x44: break;          // (a vertex's own, and no native draw's)
        case 0x06: case 0x07: c.tex0 = value; d.has_palette |= address == 0x06; break;
        case 0x08: case 0x09: c.clamp = value; break;
        case 0x14: case 0x15: c.tex1 = value; break;
        case 0x18: case 0x19: c.xyoffset = value; break;
        case 0x1A: d.prmodecont = value; break;
        case 0x1B: d.prmode = value; break;
        case 0x34: case 0x35: c.miptbp1 = value; break;
        case 0x36: case 0x37: c.miptbp2 = value; break;
        case 0x3B: d.texa = value; break;
        case 0x3D: d.fogcol = value; break;
        case 0x40: case 0x41: c.scissor = value; break;
        case 0x42: case 0x43: c.alpha = value; break;
        case 0x45: d.dthe = value; break;
        case 0x46: d.colclamp = value; break;
        case 0x47: case 0x48: d.ctx[address - 0x47].test = value; break;
        case 0x49: d.pabe = value; break;
        case 0x4A: case 0x4B: c.fba = value; break;
        case 0x4C: case 0x4D: c.frame = value; break;
        case 0x4E: case 0x4F: c.zbuf = value; break;
        default: return false;
    }
    return true;
}

/* A picture (as Gs::Picture gives it) as a file. */
bool WriteBmpFile(const std::string& path, const std::vector<u32>& pixels, u32 w, u32 h) {
    std::FILE* f = std::fopen(path.c_str(), "wb");
    if (!f) return false;
    const u32 data = w * h * 4;
    u8 header[54] = {'B', 'M'};
    auto put32 = [&](int at, u32 v) { std::memcpy(header + at, &v, 4); };
    put32(2, 54 + data);
    put32(10, 54);
    put32(14, 40);
    put32(18, w);
    put32(22, u32(-s32(h)));                   // negative: top-down rows
    header[26] = 1;
    header[28] = 32;
    put32(34, data);
    std::fwrite(header, 1, 54, f);
    std::fwrite(pixels.data(), 4, std::min<std::size_t>(pixels.size(), std::size_t(w) * h), f);
    std::fclose(f);
    return true;
}

#if PS2HOST_NATIVE_ONLY

namespace detail {
Gs* g_the_gs = nullptr;
Gs& MakeGs() {
    static Gs gs;
    g_the_gs = &gs;
    return gs;
}
}  // namespace detail

void Gs::Native(const u32* words, u32 count) {
    if (!count) return;
    if (words[0] & scene::kPayloadShown) {
        const u32 end[2] = {scene::kPayloadTargets, 3};         // (a world no 2D came after: the picture is whole)
        if (on_targets) on_targets(end, 2);
        if (count >= 1 + sizeof shown_ / 4) std::memcpy(&shown_, words + 1, sizeof shown_);
        return;
    }
    if (words[0] & scene::kPayloadLabels) {
        if (count >= 3 && on_labels) on_labels(words[1], words[2]);
        return;
    }
    if (words[0] & scene::kPayloadTargets) {
        if (count >= 2 && on_targets) on_targets(words, count);
        return;
    }
    if (words[0] & scene::kPayloadRegisters) {
        for (u32 i = 1; i + 3 <= count; i += 3) {
            const u32 address = words[i];
            const u64 value = u64(words[i + 1]) | u64(words[i + 2]) << 32;
            if (SetState(state_, address, value)) continue;
            if (address >= 0x70 && address <= 0x7D) effect_params_[address - 0x70] = value;
            else if (address == 0x7E && on_effect) on_effect(value, effect_params_);
        }
        return;
    }
    if (!on_native || count < 5) return;
    const u64 tag_prim = u64(words[3]) | u64(words[4]) << 32;
    if ((words[0] & 4) && tag_prim != ~0ull) state_.prim = tag_prim;        // (flag 4: no packet follows)
    const DrawState& d = state_;
    u64 prim = tag_prim != ~0ull ? tag_prim : d.prim;
    if (!(d.prmodecont & 1)) prim = (prim & 7) | (d.prmode & ~7ull);
    const Context& c = d.ctx[(prim >> 9) & 1];
    const u32 y = Bits(c.xyoffset, 32, 16);
    on_native(NativeCall{prim, &c, d.texa, d.fogcol, (d.pabe & 1) != 0, words, count, Bits(c.xyoffset, 0, 16), FieldMode() ? y & ~15u : y});
}

bool Gs::Displayed(u32* fbp, u32* fbw, u32* psm) const {
    *fbp = shown_.fbp, *fbw = shown_.fbw, *psm = shown_.psm;
    return *fbw != 0;
}

bool Gs::Picture(std::vector<u32>* pixels, u32* width, u32* height) const {
    if (!shown_.fbw || !on_picture || !on_picture(shown_, pixels)) return false;
    *width = shown_.width;
    *height = shown_.height;
    return true;
}

bool Gs::WriteBmp(const std::string& path) const {
    std::vector<u32> pixels;
    u32 w = 0, h = 0;
    return Picture(&pixels, &w, &h) && WriteBmpFile(path, pixels, w, h);
}

#endif

}  // namespace gs
}  // namespace ps2host
