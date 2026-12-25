#version 450
#extension GL_GOOGLE_include_directive : require
// Outbreak's characters drawn on the GPU (docs/NATIVE_RENDERER.md, the GPU's
// way): the characters' microprogram's rigid batch (VU1 EDE38E48, its code at
// 0x0230) as a vertex shader, its arithmetic the emulated VU's (gs_mesh_common.glsl:
// rounded toward zero) in the microcode's order.
//
// A vertex, five quadwords: its place, normal, texture coordinates, the
// addresses of its two matrices (x: the place's, four rows; y: the normal's,
// three), and one unused. The header: the registers vf00-vf21 the batch reads
// (vf01-vf04 the view, vf05-vf08 the guard band, vf09 the colour's scale, vf10
// the fog, vf11-vf14 the lights, vf15-vf21 the thing's colours), rows 11-13
// of data memory (the texture coordinates' matrix), XYOFFSET, the alpha (vi15),
// the two vertices the strip goes on from as the GS takes them (their packet's
// STQ, RGBAQ and XYZF2: the batch before's, under its own matrices - the
// mesh's first two vertices are these) and the data memory rows the matrices
// are in, from `first`. Which triangles:
// the draw's index buffer (the microcode's ADC: any of a triangle's vertices
// out of the guard band, or marked).

layout(set = 3, binding = 0, std430) readonly buffer Mesh {
    vec4 quad[];
} mesh;

layout(set = 3, binding = 1, std430) readonly buffer Header {
    vec4 vf[22];        // vf00-vf21
    vec4 tex[3];        // data memory rows 11-13
    vec4 misc;          // x, y: XYOFFSET's OFX, OFY (sixteenths); z: the first row below's address (its low 16 bits;
                        // 16: a blended batch; 17: the triangles judged here, 18: those turned away dropped too); w: vi15 (bits)
    vec4 kept[6];       // the two kept vertices' STQ, RGBAQ, XYZF2, as the packet has them
    vec4 ext[12];       // the enhanced draws' (gs_mesh_enhanced.glsl)
    vec4 row[];         // data memory from misc.z: the matrices
} header;

layout(push_constant) uniform Target {
    vec2 size;          // the target, in pixels
} target;

#include "gs_depth.glsl"
#include "gs_mesh_common.glsl"
#ifdef ENHANCED
#include "gs_mesh_enhanced.glsl"
uint Enhancements() { return floatBitsToUint(header.ext[0].y); }
#endif

out gl_PerVertex {
    vec4 gl_Position;
};

layout(location = 0) out vec4 shade;
layout(location = 1) noperspective out vec3 coordinate;
layout(location = 2) noperspective out float fog_out;
layout(location = 3) flat out vec4 range_out;

// (misc.z: the first row's address in its low 16 bits; bit 16 a blended batch's - four matrices by weights)
// (Held inside the header's rows: an address outside them - below the first, wrapping round - read past the
// buffer, and the GPU's device was lost, the game frozen.)
vec4 Row(uint address) {
    return header.row[min(address - (floatBitsToUint(header.misc.z) & 0xFFFFu), uint(header.row.length()) - 1u)];
}

#ifndef ENHANCED
// The mesh's triangles judged here, not on the CPU (misc.z's bit 17; ps2host/scene_draw.h's kPayloadJudged): drawn without
// indices, three vertices for each place of the strips - a triangle with the two vertices before it, if its mark has one
// end there. One with a vertex out of the guard band is not drawn, nor - bit 18 - one turned away, as the microcode's
// OPMULA, OPMSUB and MULW say it (ps2host/native_chars.h's MakeView and FacesAway, the CPU twins).
#include "gs_mesh_judge.glsl"

// A vertex's place through its matrix, or its four by its weights, as main makes it.
vec4 PlaceOf(uint at) {
    const vec4 pos = mesh.quad[at];
    const uvec4 matrices = floatBitsToUint(mesh.quad[at + 3u]);
    vec4 m[4];
    if (((floatBitsToUint(header.misc.z) >> 16) & 1u) != 0u || (matrices.x >> 31) != 0u) {
        const vec4 w = mesh.quad[at + 4u];
        const uvec4 of = matrices & 0xFFFFu;
        for (uint i = 0u; i < 4u; ++i) {
            const vec4 a = Row(of.x + i), b = Row(of.y + i), c = Row(of.z + i), d = Row(of.w + i);
            for (int l = 0; l < 4; ++l)
                m[i][l] = Add(Add(Add(Mul(a[l], w.x), Mul(b[l], w.y)), Mul(c[l], w.z)), Mul(d[l], w.w));
        }
    } else {
        for (uint i = 0u; i < 4u; ++i) m[i] = Row((matrices.x & 0xFFFFu) + i);
    }
    vec4 p;
    for (int l = 0; l < 4; ++l) p[l] = Add(Add(Add(Mul(m[0][l], pos.x), Mul(m[1][l], pos.y)), Mul(m[2][l], pos.z)), m[3][l]);
    return p;
}

vec4 Through(int r, vec4 p) {
    vec4 to;
    for (int l = 0; l < 4; ++l)
        to[l] = Add(Add(Add(Mul(header.vf[r][l], p.x), Mul(header.vf[r + 1][l], p.y)), Mul(header.vf[r + 2][l], p.z)), header.vf[r + 3][l]);
    return to;
}

// False: nowhere. True: `vertex` of the mesh, as main draws any.
bool Judged(out uint vertex) {
    const uint place = uint(gl_VertexIndex) / 3u + 2u, at = place * 5u;
    vertex = place + uint(gl_VertexIndex) % 3u;
    Nowhere();
    if (at + 15u > uint(mesh.quad.length()) || (floatBitsToUint(mesh.quad[at + 10u].w) & 0xFFFFu) != 0u) return false;
    vec4 p[3];
    for (uint i = 0u; i < 3u; ++i) {
        p[i] = PlaceOf(at + 5u * i);
        if (ClipBits(Through(5, p[i])) != 0u) return false;
    }
    if (((floatBitsToUint(header.misc.z) >> 18) & 1u) == 0u) return true;
    vec2 seen[3];
    for (int i = 0; i < 3; ++i) {
        const vec4 cp = Through(1, p[i]);
        const float q = Recip(cp.w);
        seen[i] = vec2(Mul(cp.x, q), Mul(cp.y, q));
    }
    const float bx = Sub(seen[1].x, seen[0].x), by = Sub(seen[1].y, seen[0].y);
    const float cx = Sub(seen[2].x, seen[0].x), cy = Sub(seen[2].y, seen[0].y);
    const float turned = Sub(Mul(cx, by), Mul(bx, cy)), sign = mesh.quad[at + 11u].w;
    // (0 by a -1 is -0 to the VU: turned away)
    return turned == 0.0 ? sign >= 0.0 : (turned < 0.0) == (sign < 0.0);
}
#endif

#ifdef GENERATED
// The rigid batch's GS values by the function engine/tools/vutrans derived from the microcode itself
// (PS2HOST_MESH_GENERATED=1 or chars: a test - the same values as the hand-written arithmetic below, word for word),
// its inputs this shader's mesh, header and Row(). (The blended batch: the hand-written arithmetic, as ever.)
#ifdef ENHANCED
#error "GENERATED: the plain draws alone"
#endif
#include "generated/vu_chars_6BD7E3E9.glsl"
#endif

void main() {
    uint vertex = uint(gl_VertexIndex);
#ifndef ENHANCED
    const bool judged = ((floatBitsToUint(header.misc.z) >> 17) & 1u) != 0u;
    if (judged && !Judged(vertex)) return;
#else
    const bool judged = false;
#endif
    if (!judged && gl_VertexIndex < 2) {
        // A kept vertex: as its packet has it.
        const int i = gl_VertexIndex * 3;
        const uvec4 rgbaq = floatBitsToUint(header.kept[i + 1]);
        const uvec4 xyzf = floatBitsToUint(header.kept[i + 2]);
        const vec2 position = (vec2(float(xyzf.x & 0xFFFFu), float(xyzf.y & 0xFFFFu)) - header.misc.xy) / 16.0;
        const vec2 ndc = (position + 0.5) / target.size * 2.0 - 1.0;
        gl_Position = vec4(ndc, DepthOfZ((xyzf.z >> 4) & 0xFFFFFFu), 1.0);
        shade = vec4(Unorm8(rgbaq.x), Unorm8(rgbaq.y), Unorm8(rgbaq.z), Unorm8(rgbaq.w));
        coordinate = header.kept[i].xyz;
        fog_out = Unorm8((xyzf.w >> 4) & 0xFFu);
        range_out = vec4(-1e9, -1e9, 1e9, 1e9);
#ifdef ENHANCED
        lit_on = 0.0;
        lit_program = 1u;
        lit_place = vec4(0.0);
        lit_normal = vec3(0.0);
        lit_colour = vec4(0.0);
        lit_eye = EyeOf(header.vf[1], header.vf[2], header.vf[3], header.vf[4]);
        if (((floatBitsToUint(header.ext[0].x) >> gl_VertexIndex) & 1u) != 0u) {
            const int e = 1 + 5 * gl_VertexIndex;
            gl_Position = ClipPlace(header.ext[e + 1], header.misc.xy, target.size, position,
                                    (xyzf.z >> 4) & 0xFFFFFFu, (Enhancements() & kPrecise) == 0u, true);
            lit_place = vec4(header.ext[e + 2].xyz, length(header.ext[e + 3].xyz));
            lit_normal = header.ext[e + 3].xyz;
            lit_on = (Enhancements() & kLitPixels) != 0u ? 1.0 : 0.0;
        }
#endif
        return;
    }
    const uint at = min(vertex * 5u, uint(mesh.quad.length()) - 5u);     // (held in the mesh: Row's why)
    const vec4 pos = mesh.quad[at];
    const vec4 nrm = mesh.quad[at + 1u];
    const vec4 tx = mesh.quad[at + 2u];
    const uvec4 matrices = floatBitsToUint(mesh.quad[at + 3u]);
    // (the batch's, or - a whole mesh of both kinds - the vertex's own: native_chars.h's kVertexBlended)
    const bool blended = ((floatBitsToUint(header.misc.z) >> 16) & 1u) != 0u || (matrices.x >> 31) != 0u;
#ifdef GENERATED
    if (!blended) {
        uint o[11];
        VuCharsGenerated(at, o);
        const uint gx = o[kOut_XYZF2_x] & 0xFFFFu;
        const uint gy = o[kOut_XYZF2_y] & 0xFFFFu;
        const uint gz = (o[kOut_XYZF2_z] >> 4) & 0xFFFFFFu;
        const vec2 gposition = (vec2(float(gx), float(gy)) - header.misc.xy) / 16.0;
        gl_Position = vec4((gposition + 0.5) / target.size * 2.0 - 1.0, DepthOfZ(gz), 1.0);
        shade = vec4(Unorm8(o[kOut_RGBAQ_x]), Unorm8(o[kOut_RGBAQ_y]), Unorm8(o[kOut_RGBAQ_z]), Unorm8(o[kOut_RGBAQ_w]));
        coordinate = uintBitsToFloat(uvec3(o[kOut_ST_x], o[kOut_ST_y], o[kOut_ST_z]));
        fog_out = Unorm8((o[kOut_XYZF2_w] >> 4) & 0xFFu);
        range_out = vec4(-1e9, -1e9, 1e9, 1e9);
        return;
    }
#endif
    vec4 a0, a1, a2, a3, b0, b1, b2;
    if (blended) {
        // four matrices by the vertex's weights (MULAX, MADDAY, MADDAZ, MADDW), for the place and the normal
        const vec4 w = mesh.quad[at + 4u];
        const uvec4 m = matrices & 0xFFFFu;
        vec4 r[4];
        for (uint i = 0u; i < 4u; ++i)
            for (int l = 0; l < 4; ++l)
                r[i][l] = Add(Add(Add(Mul(Row(m.x + i)[l], w.x), Mul(Row(m.y + i)[l], w.y)), Mul(Row(m.z + i)[l], w.z)),
                              Mul(Row(m.w + i)[l], w.w));
        a0 = r[0], a1 = r[1], a2 = r[2], a3 = r[3];
        b0 = r[0], b1 = r[1], b2 = r[2];
    } else {
        const uint ma = matrices.x & 0xFFFFu, mb = matrices.y & 0xFFFFu;
        a0 = Row(ma), a1 = Row(ma + 1u), a2 = Row(ma + 2u), a3 = Row(ma + 3u);
        b0 = Row(mb), b1 = Row(mb + 1u), b2 = Row(mb + 2u);
    }
    // the place through its matrix (MULAX, MADDAY, MADDAZ, MADDW), the normal through its own (three rows)
    vec4 p;
    vec3 n;
    for (int l = 0; l < 4; ++l) p[l] = Add(Add(Add(Mul(a0[l], pos.x), Mul(a1[l], pos.y)), Mul(a2[l], pos.z)), a3[l]);
    for (int l = 0; l < 3; ++l) n[l] = Add(Add(Mul(b0[l], nrm.x), Mul(b1[l], nrm.y)), Mul(b2[l], nrm.z));
    if (blended) {
        // the normal made unit length (MUL.xyz, ADDY.x, ADDZ.x, RSQRT, MULQ.xyz)
        const float r = Rsqrt(Add(Add(Mul(n.x, n.x), Mul(n.y, n.y)), Mul(n.z, n.z)));
        n = vec3(Mul(n.x, r), Mul(n.y, r), Mul(n.z, r));
    }
    // the view (vf01-vf04)
    vec4 cp;
    for (int l = 0; l < 4; ++l)
        cp[l] = Add(Add(Add(Mul(header.vf[1][l], p.x), Mul(header.vf[2][l], p.y)), Mul(header.vf[3][l], p.z)),
                    header.vf[4][l]);
    const float q = Recip(cp.w);
    // the texture coordinates through rows 11-13 (Q: the vertex's own z)
    const float s0 = Add(Add(Mul(header.tex[0].x, tx.x), Mul(header.tex[1].x, tx.y)), header.tex[2].x);
    const float t0 = Add(Add(Mul(header.tex[0].y, tx.x), Mul(header.tex[1].y, tx.y)), header.tex[2].y);
    const vec3 stq = vec3(Mul(s0, q), Mul(t0, q), Mul(tx.z, q));
    // the fog from w through vf10
    const float fog = max(min(Mul(Mul(Sub(header.vf[10].x, cp.w), header.vf[10].y), 255.0), 255.0), 0.0);
    const uint f = (uint(Ftoi(fog * 16.0)) >> 4) & 0xFFu;
    // The lights: x a direction (vf11-vf13's x as they are), y and z points (vf11-vf13's y and z its place),
    // each point over its distance (y: ERSQRT, z: RSQRT), its strength vf14's, at most 1.
    vec3 lx, ly, lz;
    lx.x = header.vf[11].x, ly.x = header.vf[12].x, lz.x = header.vf[13].x;
    for (int k = 1; k <= 2; ++k) {
        lx[k] = Sub(header.vf[11][k], p.x);
        ly[k] = Sub(header.vf[12][k], p.y);
        lz[k] = Sub(header.vf[13][k], p.z);
    }
    vec3 atten = vec3(1.0);
    for (int k = 1; k <= 2; ++k) {
        const float r = Rsqrt(Add(Add(Mul(lx[k], lx[k]), Mul(ly[k], ly[k])), Mul(lz[k], lz[k])));
        lx[k] = Mul(lx[k], r), ly[k] = Mul(ly[k], r), lz[k] = Mul(lz[k], r);
        atten[k] = min(Mul(header.vf[14][k], r), 1.0);
    }
    vec3 dot3;
    for (int k = 0; k < 3; ++k) {
        dot3[k] = max(Add(Add(Mul(lx[k], n.x), Mul(ly[k], n.y)), Mul(lz[k], n.z)), 0.0);
        if (k > 0) dot3[k] = Mul(dot3[k], atten[k]);
    }
    // the colour: vf15-vf17 by the lights, vf18, vf19 and vf20 by the points' strengths, vf21; at most 128, by vf09
    vec4 c;
    for (int l = 0; l < 3; ++l) {
        float acc = Mul(header.vf[15][l], dot3.x);
        acc = Add(acc, Mul(header.vf[16][l], dot3.y));
        acc = Add(acc, Mul(header.vf[17][l], dot3.z));
        acc = Add(acc, header.vf[18][l]);
        acc = Add(acc, Mul(header.vf[19][l], atten.y));
        acc = Add(acc, Mul(header.vf[20][l], atten.z));
        acc = Add(acc, header.vf[21][l]);
        c[l] = Mul(min(acc, 128.0), header.vf[9][l]);
    }
    const uvec3 rgb = uvec3(ivec3(c.xyz)) & 0xFFu;
    const uint alpha = floatBitsToUint(header.misc.w) & 0xFFu;
    // X, Y, Z as XYZF2 takes them, X and Y less XYOFFSET
    const uint x = uint(Ftoi(Mul(cp.x, q) * 16.0)) & 0xFFFFu;
    const uint y = uint(Ftoi(Mul(cp.y, q) * 16.0)) & 0xFFFFu;
    const uint z = (uint(Ftoi(Mul(cp.z, q) * 16.0)) >> 4) & 0xFFFFFFu;
    const vec2 position = (vec2(float(x), float(y)) - header.misc.xy) / 16.0;
    const vec2 ndc = (position + 0.5) / target.size * 2.0 - 1.0;
    gl_Position = vec4(ndc, DepthOfZ(z), 1.0);
    shade = vec4(Unorm8(rgb.r), Unorm8(rgb.g), Unorm8(rgb.b), Unorm8(alpha));
    coordinate = stq;
    fog_out = Unorm8(f);
    range_out = vec4(-1e9, -1e9, 1e9, 1e9);
#ifdef ENHANCED
    gl_Position = ClipPlace(cp, header.misc.xy, target.size, position, z, (Enhancements() & kPrecise) == 0u, true);
    lit_place = vec4(p.xyz, length(n));
    lit_normal = n;
    lit_colour = vec4(0.0);
    lit_on = (Enhancements() & kLitPixels) != 0u ? 1.0 : 0.0;
    lit_program = 1u;
    lit_eye = EyeOf(header.vf[1], header.vf[2], header.vf[3], header.vf[4]);
#endif
}
