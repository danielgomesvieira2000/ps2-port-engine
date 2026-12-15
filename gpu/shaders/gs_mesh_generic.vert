#version 450
#extension GL_GOOGLE_include_directive : require
// Clean-room generic native mesh vertex shader (docs/NATIVE_RENDERER.md, Level B/C).
// Performs GPU-side MVP transform, 3-directional + ambient lighting, perspective
// texture projection, and fog, outputting directly to gs.frag so lifted game
// geometry can bypass CPU VU/GIF emulation while preserving exact GS pixel rules.
//
// Host twin & CPU fallback: engine/host/include/ps2host/generic_native.h.

layout(set = 3, binding = 0, std430) readonly buffer Mesh {
    vec4 quad[];        // 4 vec4s per vertex: pos, normal_fog, uv_extra, color (0..255)
} mesh;

layout(set = 3, binding = 1, std430) readonly buffer Header {
    vec4 q[];           // 16 vec4s (see generic_native.h)
} header;

layout(push_constant) uniform Target {
    vec2 size;          // target width, height in GS pixels
} target;

#include "gs_depth.glsl"

out gl_PerVertex {
    vec4 gl_Position;
};

layout(location = 0) out vec4 shade;
layout(location = 1) noperspective out vec3 coordinate;
layout(location = 2) noperspective out float fog_out;
layout(location = 3) flat out vec4 range_out;

// Header quadword indices (generic_native.h).
const int kMisc = 0;        // (ofx, ofy, uintBitsToFloat(flags), 0)
const int kMvp = 1;         // 4 columns/rows: clip = mvp[0]*x + mvp[1]*y + mvp[2]*z + mvp[3]
const int kViewport = 5;    // (scale_x, scale_y, offset_x, offset_y) in GS 1/16 px
const int kDepthFog = 6;    // (z_scale, z_offset, fog_scale, fog_offset)
const int kLightDir = 7;    // 3 directional light vectors (unit or pre-scaled)
const int kLightCol = 10;   // 3 RGB light colors (0..255 scale)
const int kAmbient = 13;    // (ar, ag, ab, alpha_scale)
const int kMaterial = 14;   // (mr, mg, mb, ma)
const int kUvParams = 15;   // (uv_scale_x, uv_scale_y, uv_bias_x, uv_bias_y)

const uint kGenericLit = 1u << 0;
const uint kGenericFog = 1u << 1;
const uint kGenericPerspectiveTex = 1u << 2;
const uint kGenericScreenSpace = 1u << 3;
const uint kGenericCullW = 1u << 4;

void main() {
    const uint idx = uint(gl_VertexIndex);
    const vec4 pos = mesh.quad[4u * idx + 0u];
    const vec4 nrm_fog = mesh.quad[4u * idx + 1u];
    const vec4 uv_in = mesh.quad[4u * idx + 2u];
    const vec4 col_in = mesh.quad[4u * idx + 3u];

    const vec4 misc = header.q[kMisc];
    const uint flags = floatBitsToUint(misc.z);
    const vec4 uv_p = header.q[kUvParams];

    vec2 gs_pos;
    uint z_int;
    float q;

    if ((flags & kGenericScreenSpace) != 0u) {
        gs_pos = pos.xy;
        z_int = uint(clamp(pos.z, 0.0, 16777215.0));
        q = pos.w;
    } else {
        const vec4 clip = header.q[kMvp + 0] * pos.x +
                          header.q[kMvp + 1] * pos.y +
                          header.q[kMvp + 2] * pos.z +
                          header.q[kMvp + 3];
        if ((flags & kGenericCullW) != 0u && clip.w <= 0.0) {
            gl_Position = vec4(-2.0, -2.0, 0.0, 1.0);
            shade = vec4(0.0);
            coordinate = vec3(0.0);
            fog_out = 0.0;
            range_out = vec4(-1e9, -1e9, 1e9, 1e9);
            return;
        }
        q = clip.w != 0.0 ? (1.0 / clip.w) : 0.0;
        const vec4 vp = header.q[kViewport];
        const vec4 df = header.q[kDepthFog];
        const vec2 xy16 = clip.xy * q * vp.xy + vp.zw;
        gs_pos = (xy16 - misc.xy) / 16.0;
        z_int = uint(clamp(clip.z * q * df.x + df.y, 0.0, 16777215.0));
    }

    const vec2 ndc = (gs_pos + 0.5) / target.size * 2.0 - 1.0;
    gl_Position = vec4(ndc, DepthOfZ(z_int), 1.0);

    // Colour / lighting (GS 0..255 range, where 128 is 1.0 modulate).
    const vec4 mat = header.q[kMaterial];
    vec4 rgba;
    if ((flags & kGenericLit) != 0u) {
        const vec3 n = nrm_fog.xyz;
        vec3 lit = header.q[kAmbient].rgb;
        lit += max(dot(n, header.q[kLightDir + 0].xyz), 0.0) * header.q[kLightCol + 0].rgb;
        lit += max(dot(n, header.q[kLightDir + 1].xyz), 0.0) * header.q[kLightCol + 1].rgb;
        lit += max(dot(n, header.q[kLightDir + 2].xyz), 0.0) * header.q[kLightCol + 2].rgb;
        rgba.rgb = lit * (col_in.rgb / 128.0) * mat.rgb;
        rgba.a = col_in.a * mat.a * header.q[kAmbient].a;
    } else {
        rgba = col_in * mat;
    }
    rgba = clamp(floor(rgba + 0.5), 0.0, 255.0);
    shade = rgba / 255.0;

    // Texture coordinates (S/Q, T/Q, Q as gs.frag expects).
    const vec2 uv = uv_in.xy * uv_p.xy + uv_p.zw;
    if ((flags & kGenericPerspectiveTex) != 0u) {
        coordinate = vec3(uv * q, q);
    } else {
        coordinate = vec3(uv, 1.0);
    }

    // Fog (0..255 mapped to 0..1; 255 = no fog, 0 = full FOGCOL).
    float f;
    if ((flags & kGenericFog) != 0u) {
        const vec4 df = header.q[kDepthFog];
        f = clamp(q * df.z + df.w, 0.0, 255.0);
    } else {
        f = clamp(nrm_fog.w, 0.0, 255.0);
    }
    fog_out = floor(f + 0.5) / 255.0;
    range_out = vec4(-1e9, -1e9, 1e9, 1e9);
}
