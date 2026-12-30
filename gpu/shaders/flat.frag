#version 450
#extension GL_GOOGLE_include_directive : require
#extension GL_EXT_control_flow_attributes : require
// The own renderer: a flat piece's pixel. Built with HOLES (some alphas are not drawn).
#include "world.glsl"

layout(set = 0, binding = 0) uniform sampler2D image;

layout(location = 0) in vec4 shade;
layout(location = 1) noperspective in vec3 coordinate;
layout(location = 2) flat in vec4 kept;
layout(location = 3) flat in uint draw;
layout(location = 4) noperspective in vec4 fog;

layout(location = 0) out vec4 result;

#include "filters.glsl"
#ifdef UNDER
#include "under.glsl"
#endif

// The texels an image may be held to, each way: its own, or a part's of it (Draw::light and bones, in 16 bits).
ivec4 Held(Draw d) { return ivec4(d.light & 0xFFFFu, d.light >> 16, d.bones & 0xFFFFu, d.bones >> 16); }

ivec2 Wrapped(Draw d, ivec2 at) {
    const ivec4 held = Held(d);
    const ivec2 size = ivec2(d.image.xy);
    at.x = (d.flags & 32u) != 0u ? clamp(at.x, held.x, held.y) : at.x & (size.x - 1);      // (sizes are powers of two)
    at.y = (d.flags & 64u) != 0u ? clamp(at.y, held.z, held.w) : at.y & (size.y - 1);
    return min(at, textureSize(image, 0) - 1);
}
vec4 Fetch(Draw d, ivec2 at) {
    const vec4 c = round(texelFetch(image, Wrapped(d, at), 0) * 255.0);
    return (d.flags & kFives) != 0u ? vec4(floor(c.rgb / 8.0) * 8.0, c.a >= 128.0 ? 128.0 : 0.0) : c;
}

// The four texels around `at`, in texels, mixed as the game does: in sixteenths, each step cut to a whole number. (By hand:
// a letter is on whole pixels, and what lies beside it on its page is another.)
vec4 Mixed(Draw d, vec2 at) {
    const ivec2 xy = ivec2(floor((at - 0.5) * 16.0 + 1.0 / 1024.0)), i = xy >> 4;
    const vec2 f = vec2(xy & 15);
    const vec4 a = Fetch(d, i), b = Fetch(d, i + ivec2(1, 0)), c = Fetch(d, i + ivec2(0, 1)), e = Fetch(d, i + ivec2(1, 1));
    const vec4 top = a + floor((b - a) * f.x / 16.0), bottom = c + floor((e - c) * f.x / 16.0);
    return top + floor((bottom - top) * f.y / 16.0);
}

vec4 Texel(Draw d) {
    const vec2 size = d.image.xy, uv = coordinate.xy / coordinate.z, dx = dFdx(uv), dy = dFdy(uv);
    const uint filtered = (d.flags >> kFilterShift) & 7u;
    vec2 at = uv * size;
    if ((d.flags & kKept) != 0u) {
        const vec2 low = min(kept.xy, kept.zw), high = max(kept.xy, kept.zw);
        at = clamp(at, low * size, high * size);
        // (one copy of a repeated image: not round to its far side)
        const float inside = filtered == kFilterNearest ? 0.001 : 0.5;
        if ((d.flags & 32u) == 0u && low.x >= 0.0 && high.x <= 1.0) at.x = clamp(at.x, inside, size.x - inside);
        if ((d.flags & 64u) == 0u && low.y >= 0.0 && high.y <= 1.0) at.y = clamp(at.y, inside, size.y - inside);
    }
    if ((d.flags & kFiner) == 0u) {
        if (filtered == kFilterGame) return Mixed(d, at);
        if (filtered == kFilterNearest) return Fetch(d, ivec2(floor(at + 1.0 / 16384.0)));
    } else {
        // (a finer image in place of the game's, held to a part: half a texel of its own inside it)
        const vec4 held = vec4(Held(d));
        const vec2 half_one = 0.5 * size / vec2(textureSize(image, 0));
        if ((d.flags & 32u) != 0u) at.x = clamp(at.x, held.x + half_one.x, held.y + 1.0 - half_one.x);
        if ((d.flags & 64u) != 0u) at.y = clamp(at.y, held.z + half_one.y, held.w + 1.0 - half_one.y);
    }
    return Filtered(d, filtered, at * d.image.zw, dx, dy);
}

void main() {
    const Draw d = draws[draw];
    vec4 c = round(shade * 255.0);
    if ((d.flags & kTextured) != 0u) {
        const vec4 texel = Texel(d);
        c.rgb = min(Whole(texel.rgb * c.rgb / 128.0), vec3(255.0));
        c.a = min(Whole(texel.a * c.a / round(255.0 * d.fog_colour.w)), 255.0);
    }
    if ((d.flags & kFogged) != 0u) {
        const float own = round(fog.a * 255.0);
        c.rgb = Whole((own * c.rgb + (255.0 - own) * round(fog.rgb * 255.0)) / 256.0);
    }
#ifdef HOLES
    if (c.a < float((d.flags >> 16) & 255u) || c.a > float(d.flags >> 24)) discard;
#endif
#ifdef UNDER
    result = Under(d, c);
#else
    result = vec4(c.rgb * d.amount / 255.0, c.a * d.alpha);
#endif
}
