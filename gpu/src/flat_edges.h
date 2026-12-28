#pragma once
/*
 * How far into its texture a flat piece reads - a sprite, or two triangles
 * that are one (text, a HUD) - on a picture drawn larger than the game made
 * it: no further than the game's own pixels did, so that a letter of a font's
 * page stays off its neighbour's texels; and up to the edge it shares with
 * another piece of the same picture, where the two meet as one.
 * For both renderers (gs_renderer.cpp, and what it hands scene_renderer.h).
 */

#include "ps2gpu/gs_renderer.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <vector>

namespace ps2gpu {

class FlatEdges {
public:
    /* What is drawn, and the picture it goes into. */
    struct Drawn {
        bool sprite = false;            // a sprite's two triangles, on a larger picture
        bool quads = false;             // single triangles that may be halves of a flat quad, likewise
        bool bilinear = false;
        float width = 1, height = 1;    // the texture's, in the game's texels
        bool own_size = false;          // the picture has a size of its own
        bool whole = false;             // all of a sprite narrowed across is wanted (SetGpuWholeSprites)
        float across = 1, down = 1;     // the picture's pixels to one of the game's
    };
    /* The next piece's, whose first vertex is number `first_vertex` of the batch: `range` its least and most S and T (left
       as it is: nothing kept). `range_of(vertex)`: where an earlier vertex has its own, or null - some are widened. */
    template <typename RangeOf>
    void Of(const Drawn& d, const GsVertex* v, std::size_t count, std::size_t first_vertex, float range[4], const RangeOf& range_of);
    /* A new batch: none of what came before is its neighbour. */
    void Clear() { sprites_.clear(), quads_.clear(), last_flat_valid_ = false; }
    /* The next triangle is not the last one's other half. */
    void Apart() { last_flat_valid_ = false; }

private:
    /* The batch's sprites (DrawTriangles: those meeting another edge to edge
       reach that edge): where on the screen and in the texture, and their
       first vertex. */
    struct SpriteSpan {
        float x0, x1, y0, y1, s0, s1, t0, t1;
        std::size_t vertex;
    };
    std::vector<SpriteSpan> sprites_;
    /* A flat triangle (one Z, one Q: text, a HUD) on a target drawn larger,
       the last one (a quad is two, sharing a diagonal), and the batch's
       quads: each kept half a texel inside its texels (a letter of a font
       page off its neighbour's: dark lines along italic letters' edges),
       but for an edge it shares with another (a mesh of one picture). */
    struct FlatTriangle {
        GsVertex v[3];
        std::size_t vertex;
    };
    FlatTriangle last_flat_{};
    bool last_flat_valid_ = false;
    struct FlatQuad {
        GsVertex v[4];
        std::size_t vertex[2];          // its triangles' first vertices
        float lo[2], hi[2];             // S, T: its texels' extent
        float range[4];                 // ...and what it keeps to
    };
    std::vector<FlatQuad> quads_;
    template <typename RangeOf>
    void QuadRange(FlatQuad& q, const Drawn& d, const RangeOf& range_of);
};

template <typename RangeOf>
void FlatEdges::Of(const Drawn& d, const GsVertex* v, std::size_t count, std::size_t first_vertex, float range[4], const RangeOf& range_of) {
    // A sprite's S and T at its first and last pixels (the GS samples a
    // pixel at its whole coordinates: x from ceil(x0) to ceil(x1) - 1): no
    // further than the GS reads - a glyph of a font's page stays off its
    // neighbour's texels (a dark line between letters). Where a sprite meets
    // another of the batch edge to edge, on the screen and in the texture
    // (strips of a movie, a picture), both reach the outer edge of their
    // pixels there, half a pixel on, and meet as one: no seam either.
    // (Not kept: a range no coordinate reaches.)
    if (d.sprite && count >= 3) {
        SpriteSpan sp{};
        sp.x0 = sp.x1 = v[0].x;
        sp.y0 = sp.y1 = v[0].y;
        for (std::size_t i = 0; i < count; ++i) {
            const float q = v[i].q != 0.0f ? v[i].q : 1.0f;
            if (v[i].x <= sp.x0) sp.x0 = v[i].x, sp.s0 = v[i].s / q;
            if (v[i].x >= sp.x1) sp.x1 = v[i].x, sp.s1 = v[i].s / q;
            if (v[i].y <= sp.y0) sp.y0 = v[i].y, sp.t0 = v[i].t / q;
            if (v[i].y >= sp.y1) sp.y1 = v[i].y, sp.t1 = v[i].t / q;
        }
        // The coordinate at a's position along an axis: its first or last
        // pixel's, `out` pixels further out.
        // On a target with a size of its own the picture is drawn for the pixels it is seen with, and a sprite may well be
        // smaller on it than its texture (letters a third as wide as the game made them, in a wide view): the pixels of
        // the GS are then several texels apart, and what lay before the first and behind the last - a letter's upright
        // strokes - was cut off. There: the whole of what the sprite names, but the texel its far edge begins.
        // (And across, on any larger target, for a port that narrows its 2D: SetGpuWholeSprites.)
        const bool own = d.own_size, narrowed = d.whole;
        const float texel_s = 1.0f / d.width, texel_t = 1.0f / d.height;
        auto at = [&](int axis, float a0, float a1, float c0, float c1, bool last_end, float out) {
            const bool across = axis == 0;
            const float reach = a1 > a0 ? std::fabs(c1 - c0) / (a1 - a0) : 0.0f;
            if (own || (narrowed && across && reach > 1.01f * texel_s)) {
                if (!last_end || out > 0.0f) return last_end ? c1 : c0;
                // (The last texel's middle before the far edge: half a texel in from an edge between two texels, a whole one
                // from an edge half a texel on, as games write them for bilinear.)
                const float texel = across ? texel_s : texel_t, u = c1 / texel;
                const float inside = c1 >= c0 ? u - (std::ceil(u - 0.5f - 1e-3f) - 0.5f) : std::floor(u + 0.5f + 1e-3f) + 0.5f - u;
                // ...and never less than the GS's own last pixel reads.
                const float last = (a1 - std::max(std::ceil(a0), std::ceil(a1) - 1.0f)) * reach;
                const float back = std::max(reach / (across ? d.across : d.down), std::min(last, std::clamp(inside, 0.0f, 1.0f) * texel));
                return c1 - std::copysign(std::min(back, std::fabs(c1 - c0)), c1 - c0);
            }
            const float first = std::ceil(a0), last = std::max(first, std::ceil(a1) - 1.0f);
            const float per = a1 > a0 ? (c1 - c0) / (a1 - a0) : 0.0f;
            return last_end ? c0 + (last + out - a0) * per : c0 + (first - out - a0) * per;
        };
        range[0] = at(0, sp.x0, sp.x1, sp.s0, sp.s1, false, 0.0f);
        range[2] = at(0, sp.x0, sp.x1, sp.s0, sp.s1, true, 0.0f);
        range[1] = at(1, sp.y0, sp.y1, sp.t0, sp.t1, false, 0.0f);
        range[3] = at(1, sp.y0, sp.y1, sp.t0, sp.t1, true, 0.0f);
        {
            // (A target's strips too: the frame's copy to the display buffer in
            // 32-pixel strips - a faint line through text at each. The race's
            // glow, over strips of a buffer cut up in memory, comes a strip a
            // batch: those keep to the GS's reach.)
            auto same = [](float a, float b) { return std::fabs(a - b) <= 1e-4f * std::max(1.0f, std::fabs(a)); };
            for (std::size_t n = sprites_.size(); n-- > 0 && sprites_.size() - n <= 256;) {
                SpriteSpan& o = sprites_[n];
                auto widen = [&](int mine, int theirs, float value_mine, float value_theirs) {
                    range[mine] = value_mine;
                    for (int k = 0; k < 6; ++k)
                        if (float* r = range_of(o.vertex + k)) r[theirs] = value_theirs;
                };
                if (same(o.y0, sp.y0) && same(o.y1, sp.y1) && same(o.t0, sp.t0) && same(o.t1, sp.t1)) {
                    if (same(o.x1, sp.x0) && same(o.s1, sp.s0))         // it, then this one to its right
                        widen(0, 2, at(0, sp.x0, sp.x1, sp.s0, sp.s1, false, 0.5f),
                              at(0, o.x0, o.x1, o.s0, o.s1, true, 0.5f));
                    else if (same(o.x0, sp.x1) && same(o.s0, sp.s1))    // this one to its left
                        widen(2, 0, at(0, sp.x0, sp.x1, sp.s0, sp.s1, true, 0.5f),
                              at(0, o.x0, o.x1, o.s0, o.s1, false, 0.5f));
                }
                if (same(o.x0, sp.x0) && same(o.x1, sp.x1) && same(o.s0, sp.s0) && same(o.s1, sp.s1)) {
                    if (same(o.y1, sp.y0) && same(o.t1, sp.t0))         // it, then this one below
                        widen(1, 3, at(1, sp.y0, sp.y1, sp.t0, sp.t1, false, 0.5f),
                              at(1, o.y0, o.y1, o.t0, o.t1, true, 0.5f));
                    else if (same(o.y0, sp.y1) && same(o.t0, sp.t1))    // this one above
                        widen(3, 1, at(1, sp.y0, sp.y1, sp.t0, sp.t1, true, 0.5f),
                              at(1, o.y0, o.y1, o.t0, o.t1, false, 0.5f));
                }
            }
            sp.vertex = first_vertex;
            sprites_.push_back(sp);
        }
    }
    const bool flat = d.quads && count == 3 &&
                      v[0].z == v[1].z && v[1].z == v[2].z && v[0].q == v[1].q && v[1].q == v[2].q;
    if (!flat) last_flat_valid_ = false;
    if (flat) {
        auto same = [](const GsVertex& a, const GsVertex& b) {
            return a.x == b.x && a.y == b.y && a.s == b.s && a.t == b.t;
        };
        int shared = 0, lone = -1;
        if (last_flat_valid_) {
            for (int i = 0; i < 3; ++i) {
                bool found = false;
                for (int j = 0; j < 3; ++j) found = found || same(v[i], last_flat_.v[j]);
                if (found) ++shared;
                else lone = i;
            }
        }
        if (shared == 2 && lone >= 0) {
            // The second of a quad: the two kept to the quad's texels.
            FlatQuad q{};
            q.v[0] = last_flat_.v[0];
            q.v[1] = last_flat_.v[1];
            q.v[2] = last_flat_.v[2];
            q.v[3] = v[lone];
            q.vertex[0] = last_flat_.vertex;
            q.vertex[1] = first_vertex;
            QuadRange(q, d, range_of);
            for (int n = 0; n < 4; ++n) range[n] = q.range[n];
            for (int k = 0; k < 3; ++k)
                if (float* r = range_of(q.vertex[0] + k)) std::copy(q.range, q.range + 4, r);
            quads_.push_back(q);
            last_flat_valid_ = false;
        } else {
            last_flat_.v[0] = v[0];
            last_flat_.v[1] = v[1];
            last_flat_.v[2] = v[2];
            last_flat_.vertex = first_vertex;
            last_flat_valid_ = true;
        }
    }
}

template <typename RangeOf>
void FlatEdges::QuadRange(FlatQuad& q, const Drawn& d, const RangeOf& range_of) {
    const float tw = d.width, th = d.height;
    for (int a = 0; a < 2; ++a) {
        q.lo[a] = 1e30f;
        q.hi[a] = -1e30f;
    }
    for (const GsVertex& p : q.v) {
        const float w = p.q != 0.0f ? p.q : 1.0f;
        q.lo[0] = std::min(q.lo[0], p.s / w);
        q.hi[0] = std::max(q.hi[0], p.s / w);
        q.lo[1] = std::min(q.lo[1], p.t / w);
        q.hi[1] = std::max(q.hi[1], p.t / w);
    }
    // Half a texel in (bilinear reads a texel either side of the coordinate).
    const float in[2] = {(d.bilinear ? 0.5f : 0.01f) / tw, (d.bilinear ? 0.5f : 0.01f) / th};
    bool open_lo[2] = {false, false}, open_hi[2] = {false, false};
    // An edge shared with another quad of the batch (both its corners, in
    // place and texture): that side not kept, on either.
    auto corner_on = [](const FlatQuad& f, const GsVertex& p, int axis, bool high) {
        const float w = p.q != 0.0f ? p.q : 1.0f;
        const float c = axis == 0 ? p.s / w : p.t / w;
        return std::fabs(c - (high ? f.hi[axis] : f.lo[axis])) <= 1e-6f;
    };
    for (std::size_t n = quads_.size(); n-- > 0 && quads_.size() - n <= 256;) {
        FlatQuad& o = quads_[n];
        int shared[2], found = 0;
        for (int i = 0; i < 4 && found < 2; ++i)
            for (int j = 0; j < 4; ++j)
                if (q.v[i].x == o.v[j].x && q.v[i].y == o.v[j].y && q.v[i].s == o.v[j].s && q.v[i].t == o.v[j].t) {
                    shared[found++] = i;
                    break;
                }
        if (found < 2) continue;
        bool changed = false;
        for (int axis = 0; axis < 2; ++axis)
            for (int high = 0; high < 2; ++high) {
                if (!corner_on(q, q.v[shared[0]], axis, high) || !corner_on(q, q.v[shared[1]], axis, high)) continue;
                (high ? open_hi : open_lo)[axis] = true;
                // ...and the other quad's side through the same corners.
                for (int other = 0; other < 2; ++other)
                    if (corner_on(o, q.v[shared[0]], axis, other) && corner_on(o, q.v[shared[1]], axis, other)) {
                        o.range[axis + (other ? 2 : 0)] = other ? o.hi[axis] : o.lo[axis];
                        changed = true;
                    }
            }
        if (changed)
            for (int t = 0; t < 2; ++t)
                for (int k = 0; k < 3; ++k)
                    if (float* r = range_of(o.vertex[t] + k)) std::copy(o.range, o.range + 4, r);
    }
    for (int axis = 0; axis < 2; ++axis) {
        q.range[axis] = open_lo[axis] ? q.lo[axis] : std::min(q.lo[axis] + in[axis], 0.5f * (q.lo[axis] + q.hi[axis]));
        q.range[axis + 2] = open_hi[axis] ? q.hi[axis] : std::max(q.hi[axis] - in[axis], 0.5f * (q.lo[axis] + q.hi[axis]));
    }
}

}  // namespace ps2gpu
