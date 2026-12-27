#version 450
#extension GL_GOOGLE_include_directive : require
// A native microprogram's vertices made on the GPU (docs/NATIVE_RENDERER.md,
// the GPU's way): a mesh of the game's own vertices kept in a buffer, and per
// draw the header the microprogram would have been given - the GS's values
// made here, as the microcode makes them, then on as gs.vert takes them from
// the bridge. The first such program, Outbreak's room (VU1 C43D662E; its
// reference on the CPU FloatOf in games/re_outbreak2/port/vu_native_room.cpp,
// the same arithmetic - float rounded toward zero, the emulated VU's, which
// matches the microcode word for word in every scripted run).
//
// A vertex, four quadwords: its place, normal, colour and texture coordinates.
// The header: rows 0-23 of VU1's data memory, and the program's constant
// registers vf11-vf17; the context's XYOFFSET (sixteenths) beside them.
// Which triangles: the strip's restarts (the vertices marked in their data)
// are the index buffer's; a triangle whose three vertices are all out past
// one plane of the guard band (rows 7-10: CLIP, |x| > |w| and so on - the
// microcode's ADC) is culled by the six cull distances, the same rule. The
// places stay the GS's (w 1, as gs.vert's): a triangle across a plane - the
// microcode's clipper - is not for this shader (its batch the microcode's,
// for now; later homogeneous places and the GPU's clipping).

layout(set = 3, binding = 0, std430) readonly buffer Mesh {
    vec4 quad[];
} mesh;

layout(set = 3, binding = 1, std430) readonly buffer Header {
    vec4 row[24];       // VU1 data memory 0-23
    vec4 k[7];          // vf11-vf17
    vec4 offset;        // XYOFFSET's OFX, OFY (sixteenths of a pixel); z not 0: the mesh's first two vertices the kept
    vec4 kept[6];       // the two vertices the strip goes on from, as the GS takes them (STQ, RGBAQ, XYZF2 each)
    vec4 ext[12];       // the enhanced draws' (gs_mesh_enhanced.glsl)
} header;

layout(push_constant) uniform Target {
    vec2 size;          // the target, in pixels
} target;

#include "gs_depth.glsl"

#if defined(ENHANCED) || defined(GUARD_CLIP)
// (the guard band's planes clip: a triangle across one drawn in part, by the GPU. GUARD_CLIP: a device without
// cull distances - MoltenVK's, Metal having none - the plain draws' cull by clipping instead: the same triangles,
// those of this shader never across a plane - the clipper's batches are drawn apart - so all in or all out.)
out gl_PerVertex {
    vec4 gl_Position;
    float gl_ClipDistance[6];
};
#define GUARD gl_ClipDistance
#elif defined(GUARD_NONE)
// (a device with neither - Arm's Mali: a vertex outside puts itself outside the picture, all of them at one point. The
// triangles all in or all out, as above: the same ones are not drawn.)
out gl_PerVertex {
    vec4 gl_Position;
};
float guard_of[6];
#define GUARD guard_of
#else
out gl_PerVertex {
    vec4 gl_Position;
    float gl_CullDistance[6];
};
#define GUARD gl_CullDistance
#endif

layout(location = 0) out vec4 shade;
layout(location = 1) noperspective out vec3 coordinate;
layout(location = 2) noperspective out float fog_out;
layout(location = 3) flat out vec4 range_out;

#include "gs_mesh_common.glsl"
#ifdef GENERATED
// The GS's values by the function engine/tools/vutrans derived from the microcode itself (PS2HOST_MESH_GENERATED=1:
// a test - the same values as the hand-written arithmetic below, word for word): the room's VU1 image's per-vertex
// function, its inputs this shader's mesh and header.
#ifdef ENHANCED
#error "GENERATED: the plain draws alone (the enhanced ones need the place before the divide)"
#endif
#include "generated/vu_room_990887E7.glsl"
#endif
#ifdef ENHANCED
#include "gs_mesh_enhanced.glsl"
uint Enhancements() { return floatBitsToUint(header.ext[0].y); }
#endif

// A row's dot with the place, as MULA, MADDA, MADDA, MADD (w: 1) make it.
float Dot(int r, vec4 p, int lane) {
    return Add(Add(Add(Mul(header.row[r][lane], p.x), Mul(header.row[r + 1][lane], p.y)),
                   Mul(header.row[r + 2][lane], p.z)), header.row[r + 3][lane]);
}

#ifndef ENHANCED
// A triangle across the guard band, clipped here as the microcode's clipper clips it (0x0538; games/re_outbreak2/port/
// vu_native_room.cpp's ClipTriangle, its CPU twin): the six planes in turn, then a fan. Its vertices are named by an index
// past the mesh's own: kClipped, and so many for each triangle - a strip's place, a vertex with the two before it - as the
// polygon can have (the port leaves out the fan's triangles there cannot be). The port finds the triangles; one draw has
// both, in the program's order.
#include "gs_mesh_judge.glsl"

const int kClipped = 1 << 22;           // (ps2host/scene_draw.h's kClippedIndex; an index may be 2^24 - 1 on every device)
const uint kClippedCorners = 21u;       // (seven triangles: nine corners at most, three and one more a plane)
const int kMostCorners = 9;
struct Corner {
    vec4 g, c;                          // its guard place, its colour (the RGBA's integers, as floats)
    vec3 t;                             // its texture coordinates before Q
};

ivec4 ColourOf(vec4 p, vec4 nrm, vec4 col);
void Show(vec4 cp, float q, vec3 stq, uvec4 rgba, float fog);

vec4 GuardPlace(vec4 p) { return vec4(Dot(7, p, 0), Dot(7, p, 1), Dot(7, p, 2), Dot(7, p, 3)); }

Corner CornerOf(uint at, vec4 g) {
    const vec4 p = mesh.quad[at], nrm = mesh.quad[at + 1u], col = mesh.quad[at + 2u], tx = mesh.quad[at + 3u];
    Corner v;
    v.g = g;
    v.t = vec3(Add(Add(Mul(header.row[15].x, tx.x), Mul(header.row[16].x, tx.y)), header.row[17].x),
               Add(Add(Mul(header.row[15].y, tx.x), Mul(header.row[16].y, tx.y)), header.row[17].y), tx.z);
    v.c = vec4(ColourOf(p, nrm, col));
    return v;
}

// `prev` and `cur` on two sides of a plane: where the edge cuts it (0x0E00).
Corner Cut(Corner prev, Corner cur, int lane, float s) {
    const float dp = Sub(prev.g[lane], prev.g.w * s), dc = Sub(cur.g[lane], cur.g.w * s);
    const float t = abs(Div(dp, Sub(dc, dp)));
    Corner r;
    for (int l = 0; l < 4; ++l) {
        r.g[l] = Add(Mul(Sub(cur.g[l], prev.g[l]), t), prev.g[l]);
        r.c[l] = Add(Mul(Sub(cur.c[l], prev.c[l]), t), prev.c[l]);
    }
    for (int l = 0; l < 3; ++l) r.t[l] = Add(Mul(Sub(cur.t[l], prev.t[l]), t), prev.t[l]);
    return r;
}

void Clipped(uint index) {
    const uint place = index / kClippedCorners, corner = index % kClippedCorners;
    Nowhere();
    const uint at = place * 4u;
    if (at + 12u > uint(mesh.quad.length())) return;
    Corner from[kMostCorners], to[kMostCorners];
    int count = 3;
    for (uint i = 0u; i < 3u; ++i) from[i] = CornerOf(at + 4u * i, GuardPlace(mesh.quad[at + 4u * i]));
    for (int plane = 0; plane < 6; ++plane) {
        // -z, +z, -x, +x, -y, +y
        const int lane = plane < 2 ? 2 : plane < 4 ? 0 : 1;
        const float s = (plane & 1) == 0 ? -1.0 : 1.0;
        const uint bit = ((plane & 1) == 0 ? 2u : 1u) << (2 * lane);
        int made = 0;
        for (int e = 0; e < count; ++e) {
            const Corner prev = from[e], cur = from[e + 1 == count ? 0 : e + 1];
            const bool prev_out = (ClipBits(prev.g) & bit) != 0u, cur_out = (ClipBits(cur.g) & bit) != 0u;
            if (!prev_out && made < kMostCorners) to[made++] = prev;
            if (prev_out != cur_out && made < kMostCorners) to[made++] = Cut(prev, cur, lane, s);
        }
        count = made;
        if (count == 0) return;
        for (int e = 0; e < count; ++e) from[e] = to[e];
    }
    const int fan = int(corner) / 3, of = int(corner) % 3;
    if (fan + 2 >= count) return;
    const Corner v = from[of == 0 ? 0 : fan + of];
    // through rows 11-14 to the GS's place
    vec4 sp;
    for (int l = 0; l < 4; ++l)
        sp[l] = Add(Add(Add(Mul(header.row[11][l], v.g.x), Mul(header.row[12][l], v.g.y)), Mul(header.row[13][l], v.g.z)),
                    Mul(header.row[14][l], v.g.w));
    const float q = Recip(sp.w);
    const uvec4 rgba = uvec4(ivec4(min(v.c.xyz, vec3(128.0)), v.c.w)) & 0xFFu;
    const float fog = max(min(Mul(Mul(Sub(header.row[2].x, sp.w), header.row[2].y), 255.0), 255.0), 0.0);
    Show(sp, q, vec3(Mul(v.t.x, q), Mul(v.t.y, q), Mul(v.t.z, q)), rgba, fog);
}
#endif

void main() {
#ifndef ENHANCED
    if (gl_VertexIndex >= kClipped) {
        Clipped(uint(gl_VertexIndex - kClipped));
        return;
    }
#endif
    if (header.offset.z != 0.0 && gl_VertexIndex < 2) {
        // A kept vertex: as its packet has it (the batch before's, under its own header); never culled by itself.
        const int i = gl_VertexIndex * 3;
        const uvec4 rgbaq = floatBitsToUint(header.kept[i + 1]);
        const uvec4 xyzf = floatBitsToUint(header.kept[i + 2]);
        const vec2 position = (vec2(float(xyzf.x & 0xFFFFu), float(xyzf.y & 0xFFFFu)) - header.offset.xy) / 16.0;
        const vec2 ndc = (position + 0.5) / target.size * 2.0 - 1.0;
        gl_Position = vec4(ndc, DepthOfZ((xyzf.z >> 4) & 0xFFFFFFu), 1.0);
        for (int d = 0; d < 6; ++d) GUARD[d] = 1.0;
        shade = vec4(Unorm8(rgbaq.x), Unorm8(rgbaq.y), Unorm8(rgbaq.z), Unorm8(rgbaq.w));
        coordinate = header.kept[i].xyz;
        fog_out = Unorm8((xyzf.w >> 4) & 0xFFu);
        range_out = vec4(-1e9, -1e9, 1e9, 1e9);
#ifdef ENHANCED
        // known (the batch before's, as the game kept it): placed, clipped and lit as the batch's own
        lit_on = 0.0;
        lit_program = 0u;
        lit_place = vec4(0.0);
        lit_normal = vec3(0.0);
        lit_colour = vec4(0.0);
        lit_eye = EyeOf(header.row[3], header.row[4], header.row[5], header.row[6]);
        if (((floatBitsToUint(header.ext[0].x) >> gl_VertexIndex) & 1u) != 0u) {
            const int e = 1 + 5 * gl_VertexIndex;
            const vec4 g = header.ext[e];
            gl_Position = ClipPlace(header.ext[e + 1], header.offset.xy, target.size, position,
                                    (xyzf.z >> 4) & 0xFFFFFFu, (Enhancements() & kPrecise) == 0u, InGuard(g));
            const float gw = abs(g.w);
            GUARD[0] = gw - g.x, GUARD[1] = gw + g.x, GUARD[2] = gw - g.y;
            GUARD[3] = gw + g.y, GUARD[4] = gw - g.z, GUARD[5] = gw + g.z;
            lit_place = vec4(header.ext[e + 2].xyz, length(header.ext[e + 3].xyz));
            lit_normal = header.ext[e + 3].xyz;
            lit_colour = header.ext[e + 4];
            lit_on = (Enhancements() & kLitPixels) != 0u ? 1.0 : 0.0;
        }
#endif
        return;
    }
    const uint at = min(uint(gl_VertexIndex) * 4u, uint(mesh.quad.length()) - 4u);     // (held in the mesh: no read past it)
    const vec4 p = mesh.quad[at];
    const vec4 nrm = mesh.quad[at + 1u];
    const vec4 col = mesh.quad[at + 2u];
    const vec4 tx = mesh.quad[at + 3u];
#ifdef GENERATED
    // the guard band (rows 7-10): the triangles' rule, not the GS's values
    vec4 g;
    for (int l = 0; l < 4; ++l) g[l] = Dot(7, p, l);
#else
    // the place through rows 3-6 (the view) and 7-10 (the guard band)
    vec4 cp, g;
    for (int l = 0; l < 4; ++l) {
        cp[l] = Dot(3, p, l);
        g[l] = Dot(7, p, l);
    }
#endif
    // the guard band's six planes, as CLIP judges (|x| > |w| out)
    const float gw = abs(g.w);
    GUARD[0] = gw - g.x;
    GUARD[1] = gw + g.x;
    GUARD[2] = gw - g.y;
    GUARD[3] = gw + g.y;
    GUARD[4] = gw - g.z;
    GUARD[5] = gw + g.z;
#ifdef GENERATED
    uint o[11];
    VuRoomGenerated(at, o);
    const vec3 stq = uintBitsToFloat(uvec3(o[kOut_ST_x], o[kOut_ST_y], o[kOut_ST_z]));
    const uvec4 rgba = uvec4(o[kOut_RGBAQ_x], o[kOut_RGBAQ_y], o[kOut_RGBAQ_z], o[kOut_RGBAQ_w]) & 0xFFu;
    const uint f = (o[kOut_XYZF2_w] >> 4) & 0xFFu;
    const uint x = o[kOut_XYZF2_x] & 0xFFFFu;
    const uint y = o[kOut_XYZF2_y] & 0xFFFFu;
    const uint z = (o[kOut_XYZF2_z] >> 4) & 0xFFFFFFu;
#else
    const float q = Recip(cp.w);
    // the texture coordinates through rows 15-17 (Q: the vertex's own z)
    const float s0 = Add(Add(Mul(header.row[15].x, tx.x), Mul(header.row[16].x, tx.y)), header.row[17].x);
    const float t0 = Add(Add(Mul(header.row[15].y, tx.x), Mul(header.row[16].y, tx.y)), header.row[17].y);
    const vec3 stq = vec3(Mul(s0, q), Mul(t0, q), Mul(tx.z, q));
    // a point light: vf15-vf17's x its place, vf12's x its strength over the distance
    const float lx = Sub(header.k[4].x, p.x), ly = Sub(header.k[5].x, p.y), lz = Sub(header.k[6].x, p.z);
    const float rs = Rsqrt(Add(Add(Mul(lx, lx), Mul(ly, ly)), Mul(lz, lz)));
    const float atten = min(Mul(header.k[1].x, rs), 1.0);
    const float nx = Mul(lx, rs), ny = Mul(ly, rs), nz = Mul(lz, rs);
    const float lambert = max(Add(Add(Mul(nx, nrm.x), Mul(ny, nrm.y)), Mul(nz, nrm.z)), 0.0);
    vec4 c;
    for (int l = 0; l < 3; ++l) {
        const float lit = Add(Mul(header.k[2][l], lambert), Mul(header.k[3][l], col[l]));
        c[l] = Add(Mul(lit, atten), Mul(header.row[0][l], col[l]));
    }
    c.w = col.w;
    for (int l = 0; l < 4; ++l) c[l] = Mul(min(c[l], 128.0), header.row[1][l]);
    const uvec4 rgba = uvec4(ivec4(c)) & 0xFFu;
    // the fog from w through vf11
    const float fog = max(min(Mul(Mul(Sub(header.k[0].x, cp.w), header.k[0].y), 255.0), 255.0), 0.0);
    const uint f = (uint(Ftoi(fog * 16.0)) >> 4) & 0xFFu;
    // X, Y, Z as XYZF2 takes them (12.4 fixed X and Y, 24-bit Z; FTOI4's 16 exact), X and Y less XYOFFSET
    const uint x = uint(Ftoi(Mul(cp.x, q) * 16.0)) & 0xFFFFu;
    const uint y = uint(Ftoi(Mul(cp.y, q) * 16.0)) & 0xFFFFu;
    const uint z = (uint(Ftoi(Mul(cp.z, q) * 16.0)) >> 4) & 0xFFFFFFu;
#endif
    const vec2 position = (vec2(float(x), float(y)) - header.offset.xy) / 16.0;
    // ...on as gs.vert
    const vec2 ndc = (position + 0.5) / target.size * 2.0 - 1.0;
    gl_Position = vec4(ndc, DepthOfZ(z), 1.0);
#ifdef GUARD_NONE
    for (int d = 0; d < 6; ++d)
        if (GUARD[d] < 0.0) gl_Position = vec4(-2.0, -2.0, 0.0, 1.0);
#endif
    shade = vec4(Unorm8(rgba.r), Unorm8(rgba.g), Unorm8(rgba.b), Unorm8(rgba.a));
    coordinate = stq;
    fog_out = Unorm8(f);
    range_out = vec4(-1e9, -1e9, 1e9, 1e9);
#ifdef ENHANCED
    gl_Position = ClipPlace(cp, header.offset.xy, target.size, position, z, (Enhancements() & kPrecise) == 0u,
                            InGuard(g));
    lit_place = vec4(p.xyz, length(nrm.xyz));
    lit_normal = nrm.xyz;
    lit_colour = col;
    lit_on = (Enhancements() & kLitPixels) != 0u ? 1.0 : 0.0;
    lit_program = 0u;
    lit_eye = EyeOf(header.row[3], header.row[4], header.row[5], header.row[6]);
#endif
}

#ifndef ENHANCED
// The clipped triangles' vertices, by main's arithmetic.
ivec4 ColourOf(vec4 p, vec4 nrm, vec4 col) {
    const float lx = Sub(header.k[4].x, p.x), ly = Sub(header.k[5].x, p.y), lz = Sub(header.k[6].x, p.z);
    const float rs = Rsqrt(Add(Add(Mul(lx, lx), Mul(ly, ly)), Mul(lz, lz)));
    const float atten = min(Mul(header.k[1].x, rs), 1.0);
    const float nx = Mul(lx, rs), ny = Mul(ly, rs), nz = Mul(lz, rs);
    const float lambert = max(Add(Add(Mul(nx, nrm.x), Mul(ny, nrm.y)), Mul(nz, nrm.z)), 0.0);
    vec4 c;
    for (int l = 0; l < 3; ++l) {
        const float lit = Add(Mul(header.k[2][l], lambert), Mul(header.k[3][l], col[l]));
        c[l] = Add(Mul(lit, atten), Mul(header.row[0][l], col[l]));
    }
    c.w = col.w;
    for (int l = 0; l < 4; ++l) c[l] = Mul(min(c[l], 128.0), header.row[1][l]);
    return ivec4(c);
}

// A vertex as XYZF2 and RGBAQ take it, from its place before the divide.
void Show(vec4 cp, float q, vec3 stq, uvec4 rgba, float fog) {
    const uint x = uint(Ftoi(Mul(cp.x, q) * 16.0)) & 0xFFFFu;
    const uint y = uint(Ftoi(Mul(cp.y, q) * 16.0)) & 0xFFFFu;
    const uint z = (uint(Ftoi(Mul(cp.z, q) * 16.0)) >> 4) & 0xFFFFFFu;
    const vec2 position = (vec2(float(x), float(y)) - header.offset.xy) / 16.0;
    gl_Position = vec4((position + 0.5) / target.size * 2.0 - 1.0, DepthOfZ(z), 1.0);
    shade = vec4(Unorm8(rgba.r), Unorm8(rgba.g), Unorm8(rgba.b), Unorm8(rgba.a));
    coordinate = stq;
    fog_out = Unorm8((uint(Ftoi(fog * 16.0)) >> 4) & 0xFFu);
}
#endif
