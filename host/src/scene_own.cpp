#include "scene_own.h"

#include "ps2host/native_chars.h"
#include "ps2host/scene_draw.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

namespace ps2host::scene_own {

using ps2gpu::BlendAlpha;
using ps2gpu::BlendColour;
using ps2gpu::GsDrawState;
using namespace ps2gpu::scene;
using scene::kInLightMap;

bool Asked(Part part) {
    static const std::uint32_t parts = [] {
        const char* e = std::getenv("PS2HOST_OWN_RENDERER");
        const std::string s = e ? e : "";
        if (s.empty() || s == "0") return 0u;
        if (s == "1") return ~0u;
        return (s.find("rooms") != std::string::npos ? std::uint32_t(kRooms) : 0u) |
               (s.find("figures") != std::string::npos ? std::uint32_t(kFigures) : 0u) |
               (s.find("flat") != std::string::npos ? std::uint32_t(kFlat) : 0u);
    }();
    return (parts & part) != 0;
}

bool MeshOf(const std::uint32_t* quads, std::size_t quad_count, const std::uint32_t* indices, std::size_t index_count,
            std::vector<Vertex>* vertices, MeshFacts* facts) {
    static const bool log = std::getenv("PS2HOST_OWN_RENDERER_LOG") != nullptr;
    const auto no = [&](const char* why, std::size_t at, float value) {
        static int told = 0;
        if (log && ++told <= 40) std::fprintf(stderr, "[own renderer] a mesh not taken: %s (vertex %zu: %g)\n", why, at, value);
        return false;
    };
    const std::size_t n = quad_count / 4;
    if (quad_count % 4 || n < 3) return false;
    vertices->assign(n, Vertex{});
    // Its colours are whole numbers, or all of them 255ths: bytes of the one or the other.
    const auto whole = [&](std::size_t first, std::size_t lanes, float unit, std::size_t* at, float* odd) {
        for (std::size_t i = 2; i < n; ++i)
            for (std::size_t l = first; l < first + lanes; ++l) {
                float c;
                std::memcpy(&c, quads + i * 16 + 8 + l, 4);
                const float k = std::round(c / unit);
                if (!(k >= 0.0f && k <= 255.0f) || std::fabs(c - k * unit) > 1e-5f * unit * 255.0f) return *at = i, *odd = c, false;
                (*vertices)[i].colour[l] = std::uint8_t(k);
            }
        return true;
    };
    constexpr float kPart = 1.0f / 255.0f;
    std::size_t odd_at = 0;
    float odd = 0.0f;
    facts->most_alpha = -1.0f;
    if (!whole(0, 3, facts->colour_unit = kPart, &odd_at, &odd) && !whole(0, 3, facts->colour_unit = 1.0f, &odd_at, &odd)) {
        // (neither: 255ths of the most there is of one, half a 255th off at the furthest)
        float most = 0.0f;
        for (std::size_t i = 2; i < n; ++i)
            for (std::size_t l = 0; l < 3; ++l) {
                float c;
                std::memcpy(&c, quads + i * 16 + 8 + l, 4);
                if (!(c >= 0.0f && c <= 65536.0f)) return no("a colour", i, c);
                most = std::max(most, c);
            }
        facts->colour_unit = std::max(most, kPart) * kPart;
        for (std::size_t i = 2; i < n; ++i)
            for (std::size_t l = 0; l < 3; ++l) {
                float c;
                std::memcpy(&c, quads + i * 16 + 8 + l, 4);
                (*vertices)[i].colour[l] = std::uint8_t(std::min(std::round(c / facts->colour_unit), 255.0f));
            }
    }
    if (!whole(3, 1, facts->alpha_unit = 1.0f, &odd_at, &odd) && !whole(3, 1, facts->alpha_unit = kPart, &odd_at, &odd))
        return no("an alpha", odd_at, odd);
    float most = 0.0f;
    for (std::size_t i = 2; i < n; ++i) {
        float q[16];
        std::memcpy(q, quads + i * 16, sizeof q);
        Vertex& v = (*vertices)[i];
        std::memcpy(v.place, q, 12), std::memcpy(v.normal, q + 4, 12), std::memcpy(v.uv, q + 12, 8);
        if (q[14] != 1.0f) return no("a coordinate's third", i, q[14]);
        most = std::max(most, q[11]);
    }
    for (std::size_t i = 0; i < index_count; ++i)
        if (indices[i] < 2 || indices[i] >= n) return no("a triangle", indices[i], float(n));
    if (!index_count) return false;
    if (quads[15] == kInLightMap)
        for (std::size_t i = 2; i < n; ++i)
            (*vertices)[i].light[0] = std::uint16_t(quads[i * 16 + 15]), (*vertices)[i].light[1] = std::uint16_t(quads[i * 16 + 15] >> 16);
    facts->most_alpha = most, facts->vertices = std::uint32_t(n);
    return true;
}

namespace {

/* The blends there are, from (A - B) * C + D. */
bool BlendOf(const GsDrawState& s, Material* m) {
    if (!s.blend) return m->blend = Blend::kNone, true;
    if (s.pabe) return false;
    const bool fixed = s.c == BlendAlpha::Fix, by_source = s.c == BlendAlpha::Source;
    const float amount = float(s.fix) / 128.0f;
    if (s.a == s.b && s.d == BlendColour::Source) return m->blend = Blend::kNone, true;
    if (s.a == BlendColour::Source && s.b == BlendColour::Zero && s.d == BlendColour::Zero && fixed && s.fix == 128)
        return m->blend = Blend::kNone, true;
    if (s.a == BlendColour::Source && s.b == BlendColour::Dest && s.d == BlendColour::Dest && by_source)
        return m->blend = Blend::kAlpha, true;
    // (all of the picture less the source; and by the alpha the picture has)
    if (s.a == BlendColour::Dest && s.b == BlendColour::Source && s.d == BlendColour::Zero && fixed && s.fix == 128)
        return m->blend = Blend::kSubtract, m->amount = 1.0f, true;
    if (s.c == BlendAlpha::Dest) {
        if (s.a == BlendColour::Dest && s.b == BlendColour::Source && s.d == BlendColour::Source)
            return m->blend = Blend::kUnderPictures, true;
        if (s.a != BlendColour::Source || s.d != BlendColour::Dest) return false;
        if (s.b == BlendColour::Dest) return m->blend = Blend::kPictures, true;
        if (s.b == BlendColour::Zero) return m->blend = Blend::kAddPictures, true;
        return false;
    }
    if (s.d != BlendColour::Dest || !(fixed || by_source)) return false;
    if (s.a == BlendColour::Source && s.b == BlendColour::Zero)
        return m->blend = fixed ? Blend::kAdd : Blend::kAddAlpha, m->amount = amount, true;
    if (s.a == BlendColour::Zero && s.b == BlendColour::Source)
        return m->blend = fixed ? Blend::kSubtract : Blend::kSubtractAlpha, m->amount = amount, true;
    return false;
}

bool TestOf(const GsDrawState& s, Material* m) {
    if (s.date) m->where = s.datm ? Where::kMarked : Where::kUnmarked;
    if (!s.alpha_test || s.atst == 1) return true;
    if (s.afail != 0) return false;
    const std::uint32_t ref = s.aref;
    std::uint32_t least = 0, most = 255;
    switch (s.atst) {
        case 2: if (!ref) return false; most = ref - 1; break;
        case 3: most = ref; break;
        case 4: least = most = ref; break;
        case 5: least = ref; break;
        case 6: if (ref == 255) return false; least = ref + 1; break;
        case 7:
            if (ref == 0) least = 1;
            else if (ref == 255) most = 254;
            else return false;
            break;
        default: return false;
    }
    m->alpha_least = std::uint8_t(least), m->alpha_most = std::uint8_t(most);
    return true;
}

/* A way the texture goes on past its edge; false: one the own renderer has not (a part of it repeated, or held to). */
bool WrapOf(std::uint32_t mode, std::uint32_t low, std::uint32_t high, std::uint32_t size, bool* clamp) {
    if (mode == 0) return *clamp = false, true;
    if (mode == 1 || (mode == 2 && low == 0 && high + 1 >= size)) return *clamp = true, true;
    return false;
}

/* A thing whose guard band is not its view's: said, the first few. */
Declined Away(const float* view, const float* guard) {
    static int told = 0;
    if (std::getenv("PS2HOST_OWN_RENDERER_LOG") && ++told <= 4)
        for (int r = 0; r < 4; ++r)
            std::fprintf(stderr, "[own renderer] view %g %g %g %g  guard %g %g %g %g\n", view[r * 4], view[r * 4 + 1], view[r * 4 + 2],
                         view[r * 4 + 3], guard[r * 4], guard[r * 4 + 1], guard[r * 4 + 2], guard[r * 4 + 3]);
    return Declined::kThing;
}

Declined MaterialOf(const GsDrawState& s, Material* material) {
    Material& m = *material;
    if (s.psm != 0 || s.sprite || (s.tag & (1u | 8u)) || ((s.tag & 4u) && !(s.tag >> 16))) return Declined::kTarget;
    if (s.tag & 4u) m.soft = float(s.tag >> 16) / 4.0f;
    m.near_fade = s.near_fade;
    // (a channel's lowest bit alone kept - a habit of the console's programs for a frame's red - is a 255th nobody sees)
    if (s.fbmsk & 0xFEFEFEFEu) return Declined::kChannels;
    if (!BlendOf(s, &m)) return Declined::kBlend;
    if (!TestOf(s, &m)) return Declined::kTest;
    m.textured = s.textured;
    if (s.textured) {
        if (s.texture_target || !s.texture) return Declined::kImage;
        if (int(s.tfx) != 0 || !s.tcc || !s.tw || !s.th) return Declined::kImage;
        if (!WrapOf(s.wms, s.minu, s.maxu, s.tw, &m.clamp_x) || !WrapOf(s.wmt, s.minv, s.maxv, s.th, &m.clamp_y)) return Declined::kImage;
        // (levels made for the player's filter, which the own renderer has as an image's own: UploadTextureLevels. Not a
        // game's own, chosen by the distance)
        if (s.mip && !((s.mip >> 9) & 1u && (s.tag & 2u))) return Declined::kFilter;
    }
    m.fogged = s.fog;
    for (int l = 0; l < 3; ++l) m.fog_colour[l] = float((s.fogcol >> (8 * l)) & 0xFF) / 255.0f;
    if (!s.depth) {
        m.depth = DepthTest::kAlways, m.depth_write = false;
    } else {
        if (s.ztst == 0) return Declined::kTest;
        m.depth = s.ztst == 1 ? DepthTest::kAlways : s.ztst == 3 ? DepthTest::kNearer : DepthTest::kNearerOrEqual;
        m.depth_write = s.depth_write;
    }
    return Declined::kNo;
}

/* The texels an image is held to along one way. */
bool HeldTo(std::uint32_t mode, std::uint32_t low, std::uint32_t high, std::uint32_t size, bool* clamp, std::uint16_t* from, std::uint16_t* to) {
    if (mode > 2 || (mode == 0 && (size & (size - 1)))) return false;
    *clamp = mode != 0;
    *from = std::uint16_t(mode == 2 ? low : 0), *to = std::uint16_t(mode == 2 ? high : size - 1);
    return *from <= *to;
}

bool ByAlpha(const Material& m) { return m.blend == Blend::kAlpha || m.blend == Blend::kAddAlpha || m.blend == Blend::kSubtractAlpha; }

/* Where the picture is and how a thing's light is worked out, for either kind. */
void PlaceOf(const float* view, const float* offset, std::uint32_t enhancements, Thing* t) {
    for (int c = 0; c < 4; ++c) {
        const float* from = view + c * 4;
        t->to_picture[c][0] = from[0];
        t->to_picture[c][1] = from[1];
        t->to_picture[c][2] = from[2] * float(1.0 / 8589934592.0);
        t->to_picture[c][3] = from[3];
    }
    t->corner[0] = offset[0] / 16.0f - 0.5f, t->corner[1] = offset[1] / 16.0f - 0.5f;
    t->lit = enhancements & 1u ? Thing::kPixels : enhancements ? Thing::kVertices : Thing::kVerticesFlat;
    t->whole_places = !(enhancements & 2u);
}

}  // namespace

Declined FlatOf(const GsDrawState& state, const ps2gpu::GsVertex* v, std::size_t count, Flat* flat, bool* by_them) {
    *flat = Flat();
    *by_them = false;
    GsDrawState s = state;
    s.sprite = false;                   // (how far it reads into its image is worked out where it is drawn: flat_edges.h)
    if (s.textured && s.tw && s.th) {
        bool x = false, y = false;
        if (!HeldTo(s.wms, s.minu, s.maxu, s.tw, &x, &flat->low[0], &flat->high[0]) ||
            !HeldTo(s.wmt, s.minv, s.maxv, s.th, &y, &flat->low[1], &flat->high[1]))
            return Declined::kImage;
        s.wms = x, s.wmt = y;
    }
    bool depth_alone = false;
    if (!s.textured && s.alpha_test && s.atst != 1) {
        // (one alpha all over: it is drawn or it is not - a clear asks for more than 0 and brings it)
        *by_them = true;
        for (std::size_t i = 1; i < count; ++i)
            if (v[i].a != v[0].a) return Declined::kTest;
        Material asked;
        GsDrawState test = s;
        test.afail = 0, test.date = false;
        if (!TestOf(test, &asked)) return Declined::kTest;
        if (v[0].a < asked.alpha_least || v[0].a > asked.alpha_most) {
            if (s.afail != 0 && s.afail != 2) return Declined::kTest;
            if (s.afail == 0 || !s.depth || !s.depth_write) return flat->nothing = true, Declined::kNo;
            depth_alone = true, s.blend = false;
        }
        s.alpha_test = false;
    }
    const bool sixteen = s.psm == 0x02 || s.psm == 0x0A;
    if (sixteen) {
        // (a picture of five bits a colour: whole colours put into it, added or taken away)
        *by_them = true;
        if (s.textured || (s.fbmsk & 0x80F8F8F8u)) return Declined::kTarget;
        for (std::size_t i = 1; i < count; ++i)
            if (v[i].r != v[0].r || v[i].g != v[0].g || v[i].b != v[0].b) return Declined::kTarget;
        s.psm = 0, s.fbmsk = 0;
    }
    if (s.textured && s.texture_target) {
        // (a picture drawn before)
        if ((s.tex_format != 0 && s.tex_format != 2) || s.mip || (s.tex_fbp == s.fbp && s.tex_fbw == s.fbw)) return Declined::kImage;
        if (s.tex_format == 2 && (s.ta0 != 0 || s.ta1 != 128)) return Declined::kImage;
        flat->fives = s.tex_format == 2;
        s.texture_target = false, s.texture = 1;
    }
    if (s.textured && int(s.tfx) == 1 && s.tcc) flat->plain = true, s.tfx = ps2gpu::TextureFunction::Modulate;
    if (const Declined why = MaterialOf(s, &flat->material); why != Declined::kNo) return why;
    if (depth_alone) flat->material.blend = Blend::kDepthAlone;
    if (sixteen && flat->material.blend != Blend::kNone &&
        !((flat->material.blend == Blend::kAdd || flat->material.blend == Blend::kSubtract) && flat->material.amount == 1.0f))
        return Declined::kBlend;
    return Declined::kNo;
}

bool Drawable(const MeshFacts& mesh, const std::uint32_t* indices, std::size_t count) {
    std::uint32_t least = ~0u, most = 0;
    for (std::size_t i = 0; i < count; ++i) least = std::min(least, indices[i]), most = std::max(most, indices[i]);
    return !count || (count % 3 == 0 && least >= 2 && most < mesh.vertices);
}

bool FigureMeshOf(const std::uint32_t* quads, std::size_t quad_count, const std::uint32_t* indices, std::size_t index_count,
                  std::vector<FigureVertex>* vertices, MeshFacts* facts) {
    facts->most_alpha = -1.0f;
    const std::size_t n = quad_count / 5;
    if (quad_count % 5 || n < 3 || !index_count) return false;
    vertices->assign(n, FigureVertex{});
    std::uint32_t low = 255, end = 0;
    for (std::size_t i = 2; i < n; ++i) {               // (the first two: empty)
        const std::uint32_t* q = quads + i * 20;
        FigureVertex& v = (*vertices)[i];
        std::memcpy(v.place, q, 12), std::memcpy(v.normal, q + 4, 12), std::memcpy(v.uv, q + 8, 8);
        float third;
        std::memcpy(&third, q + 10, 4);
        if (third != 1.0f) return false;
        const bool mixed = (q[12] & native_chars::kVertexBlended) != 0;
        if (mixed) std::memcpy(v.weights, q + 16, 16);
        if (mixed && v.weights[0] == 0.0f && v.weights[1] == 0.0f && v.weights[2] == 0.0f && v.weights[3] == 0.0f) return false;
        for (int k = 0; k < (mixed ? 4 : 2); ++k) {
            const std::uint32_t row = q[12 + k] & 0xFFFF;
            if (row > 251) return false;
            v.bones[k] = std::uint8_t(row);
            low = std::min(low, row), end = std::max(end, row + (mixed || !k ? 4 : 3));
        }
    }
    for (std::size_t i = 0; i < index_count; ++i)
        if (indices[i] < 2 || indices[i] >= n) return false;
    facts->most_alpha = 128.0f, facts->vertices = std::uint32_t(n), facts->first_bone = low, facts->bones_end = end;
    return true;
}

Declined FigureOf(const GsDrawState& s, const float* header, std::size_t quads, const MeshFacts& mesh, Draw* draw, FigureLight* light,
                  Extra* extra) {
    if (mesh.most_alpha < 0.0f) return Declined::kMesh;
    if (const Declined why = MaterialOf(s, &draw->material); why != Declined::kNo) return why;
    if (Reads(draw->material)) return Declined::kBlend;
    // The header: vf00-vf21, rows 11-13 (22-24), misc (25), the kept vertices, the enhanced draws' words (32), the bones' rows.
    const auto row = [&](int r) { return header + r * 4; };
    if (quads <= std::size_t(native_chars::kRows) || native_chars::Blended(header)) return Declined::kBones;
    const std::uint32_t first = native_chars::First(header), rows = std::uint32_t(quads) - native_chars::kRows;
    if (mesh.first_bone < first || mesh.bones_end > first + rows) return Declined::kBones;
    Thing& t = draw->thing;
    std::uint32_t enhancements = 0, alpha = 0;
    std::memcpy(&enhancements, row(32) + 1, 4), std::memcpy(&alpha, row(25) + 3, 4);
    PlaceOf(row(1), row(25), enhancements, &t);
    for (int l = 0; l < 2; ++l) t.uv[0][l] = row(22)[l], t.uv[1][l] = row(23)[l], t.uv[2][l] = row(24)[l];
    t.fog_far = row(10)[0], t.fog_scale = row(10)[1];
    std::memcpy(t.tint, row(9), 12);
    t.tint[3] = float(alpha & 0xFF);
    if (ByAlpha(draw->material) && t.tint[3] > 128.0f) return Declined::kBlend;
    for (int l = 0; l < 3; ++l) t.ambient[l] = row(18)[l] + row(21)[l];
    for (int k = 0; k < 3; ++k) {
        for (int l = 0; l < 3; ++l) light->from[k][l] = row(11 + l)[k];
        light->reach[k] = row(14)[k];
        std::memcpy(light->angle[k], row(15 + k), 12);
        if (k) std::memcpy(light->around[k], row(18 + k), 12);
    }
    std::uint32_t kept = 0;
    std::memcpy(&kept, row(32), 4);
    if (const float* own = row(native_chars::kOwnColour); !kept && own[3] == 1.0f)
        if (const float most = std::max({own[0], own[1], own[2]}); most > 0.01f)
            for (int l = 0; l < 3; ++l) light->own[l] = std::max(own[l], 0.0f) / most;
    draw->first_bone = first;
    extra->light = light, extra->bones = row(native_chars::kRows), extra->bone_rows = rows;
    return Declined::kNo;
}

Declined DrawOf(const GsDrawState& s, const float* header, const MeshFacts& mesh, Draw* draw, bool* nothing) {
    if (mesh.most_alpha < 0.0f) return Declined::kMesh;
    // (a thing with no width two ways - one shrunk away, its size 0 -: lines, which cover nothing)
    int flat_ways = 0;
    for (int r = 3; r <= 5; ++r) {
        const float* v = header + r * 4;
        flat_ways += v[0] == 0.0f && v[1] == 0.0f && v[2] == 0.0f && v[3] == 0.0f;
    }
    if (flat_ways >= 2) return *nothing = true, Declined::kNo;
    draw->colour_unit = mesh.colour_unit, draw->alpha_unit = mesh.alpha_unit;
    if (const Declined why = MaterialOf(s, &draw->material); why != Declined::kNo) return why;
    const Material& m = draw->material;
    Thing& t = draw->thing;
    // The thing: rows of four from the header (gs_mesh.vert's: VU1's 0-23, then the seven of the light and fog, the offset).
    const auto row = [&](int r) { return header + r * 4; };
    const float *k = row(24), *offset = row(31);
    std::uint32_t enhancements = 0;
    std::memcpy(&enhancements, header + ps2gpu::GsRenderer::kMeshRoomExt + 1, 4);
    PlaceOf(row(3), offset, enhancements, &t);
    // The distances it is seen between: where the guard band's z (row 7-10's) is its w, or less than nothing by as much -
    // both a line in the distance.
    const float *g0 = row(7), *g1 = row(8), *g2 = row(9), *g3 = row(10);
    const double wx = g0[3], wy = g1[3], wz = g2[3], ww = wx * wx + wy * wy + wz * wz;
    const double a = ww > 0 ? (g0[2] * wx + g1[2] * wy + g2[2] * wz) / ww : 0, b = g3[2] - a * g3[3];
    const double off = std::fabs(g0[2] - a * wx) + std::fabs(g1[2] - a * wy) + std::fabs(g2[2] - a * wz);
    const double apart = std::fabs(g0[3] - row(3)[3]) + std::fabs(g1[3] - row(4)[3]) + std::fabs(g2[3] - row(5)[3]);
    if (!(ww > 0) || off > 1e-3 * std::sqrt(ww) || apart > 1e-3 * std::sqrt(ww) ||
        std::fabs(g3[3] - row(6)[3]) > 1e-3 * (1.0 + std::fabs(g3[3])))
        return Away(row(3), row(7));
    double nearest = 0, farthest = 1e30;
    const auto over = [&](double by, double from) {     // by * w + from >= 0
        if (by > 1e-9) nearest = std::max(nearest, -from / by);
        else if (by < -1e-9) farthest = std::min(farthest, from / -by);
    };
    over(a + 1, b), over(1 - a, -b);
    t.nearest = float(nearest), t.farthest = float(farthest);
    // How far beyond the picture it is drawn: the guard band's x is so many of the picture's and so many w. (Seen in the
    // fog, which is mixed flat between the corners there are: where a triangle is cut counts.)
    for (int l = 0; l < 2; ++l) {
        double m = 0, n = 0;
        // (from the picture's edge; and where that says nothing - a thing shrunk nearly away, whose places differ in their
        // last digits only - from the thing's own middle)
        const auto edges = [&](double middle) {
            double xx = 0, xw = 0, vv = 0, gx = 0, gw = 0, gg = 0;
            for (int c = 0; c < 4; ++c) {
                const double w = t.to_picture[c][3], x = t.to_picture[c][l] - middle * w, g = row(7 + c)[l];
                xx += x * x, xw += x * w, vv += w * w, gx += g * x, gw += g * w, gg += g * g;
            }
            const double d = xx * vv - xw * xw;
            m = d != 0 ? (gx * vv - gw * xw) / d : 0, n = d != 0 ? (gw * xx - gx * xw) / d : 0;
            if (m == 0 || !(gg - m * gx - n * gw <= 1e-4 * gg)) return false;
            n -= m * middle;
            return true;
        };
        if (!edges(0) && !(t.to_picture[3][3] != 0 && edges(double(t.to_picture[3][l]) / t.to_picture[3][3]))) return Away(row(3), row(7));
        const double one = (-1 - n) / m, other = (1 - n) / m;
        t.bounds[l] = float(std::min(one, other)), t.bounds[2 + l] = float(std::max(one, other));
    }
    for (int l = 0; l < 2; ++l) t.bounds[l] -= t.corner[l], t.bounds[2 + l] -= t.corner[l];
    for (int l = 0; l < 2; ++l) t.uv[0][l] = row(15)[l], t.uv[1][l] = row(16)[l], t.uv[2][l] = row(17)[l];
    std::memcpy(t.ambient, row(0), 12);
    std::memcpy(t.tint, row(1), 16);
    t.fog_far = k[0], t.fog_scale = k[1];
    t.reach = k[4];
    std::memcpy(t.light, k + 8, 12), std::memcpy(t.colour, k + 12, 12);
    t.light_place[0] = k[16], t.light_place[1] = k[20], t.light_place[2] = k[24];
    const bool by_alpha = ByAlpha(m);
    if (std::min(mesh.most_alpha, 128.0f) * t.tint[3] >= 256.0f || (by_alpha && std::min(mesh.most_alpha, 128.0f) * t.tint[3] >= 129.0f))
        return Declined::kBlend;                        // (more than all of it: a blender takes 1 at most)
    return Declined::kNo;
}

bool Wanted(std::uint64_t mesh) {
    static unsigned from = 0, to = ~0u;
    static const bool some = [] {
        const char* e = std::getenv("PS2HOST_OWN_RENDERER_DRAWS");
        return e && std::sscanf(e, "%u-%u", &from, &to) == 2;
    }();
    if (!some) return true;
    const unsigned n = unsigned((mesh * 0x9E3779B97F4A7C15ull) >> 48);
    return n >= from && n <= to;
}

void Count(Declined why, const GsDrawState& s) {
    static std::uint64_t counts[std::size_t(Declined::kCount)] = {}, all = 0;
    static const bool log = std::getenv("PS2HOST_OWN_RENDERER_LOG") != nullptr;
    const std::uint64_t n = ++counts[std::size_t(why)];
    if (log && why != Declined::kNo && n <= 8)
        std::fprintf(stderr,
                     "[own renderer] left to the other: %s - target %X/%u psm %02X mask %08X, texture %d (target %d) wrap %u %u-%u %u %u-%u "
                     "size %ux%u mip %X, blend %d (%d %d %d %d fix %u), test %d (%u ref %u fail %u date %d), depth %d %u write %d\n",
                     WhyDeclined(why), unsigned(s.fbp), unsigned(s.fbw), unsigned(s.psm), unsigned(s.fbmsk), int(s.textured),
                     int(s.texture_target), unsigned(s.wms), unsigned(s.minu), unsigned(s.maxu), unsigned(s.wmt), unsigned(s.minv),
                     unsigned(s.maxv), unsigned(s.tw), unsigned(s.th), unsigned(s.mip), int(s.blend), int(s.a), int(s.b), int(s.c),
                     int(s.d), unsigned(s.fix), int(s.alpha_test), unsigned(s.atst), unsigned(s.aref), unsigned(s.afail), int(s.date),
                     int(s.depth), unsigned(s.ztst), int(s.depth_write));
    if (++all % (log ? 20000 : 1000000) == 0) {
        std::string line;
        for (std::size_t i = 0; i < std::size_t(Declined::kCount); ++i)
            if (counts[i]) line += (line.empty() ? "" : ", ") + std::to_string(counts[i]) + " " + WhyDeclined(Declined(i));
        std::fprintf(stderr, "[own renderer] %llu draws: %s\n", (unsigned long long)all, line.c_str());
    }
}

}  // namespace ps2host::scene_own
