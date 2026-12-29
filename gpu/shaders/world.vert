#version 450
#extension GL_GOOGLE_include_directive : require
// The own renderer: a room's or a prop's mesh; built with FIGURE, one that moves by its bones.
#include "world.glsl"
#include "sums.glsl"

layout(location = 0) in vec3 place_in;
layout(location = 1) in vec3 normal_in;
#ifdef FIGURE
layout(location = 2) in vec4 weights_in;
layout(location = 5) in uint bones_in;          // four bytes
#else
layout(location = 2) in vec4 colour_in;
layout(location = 5) in uint light_in;          // two halves: where in the light map, 64ths of a texel
#endif
layout(location = 3) in vec2 uv_in;
layout(location = 4) in uint draw_in;           // (an instance's: which of `draws`)

out gl_PerVertex {
    vec4 gl_Position;
#ifndef NO_CLIP
    float gl_ClipDistance[6];
#endif
};
layout(location = 0) out vec4 shade;            // the light at the vertex (0-255), alpha in 128ths
layout(location = 1) out vec2 uv;
layout(location = 2) noperspective out float fog;       // what is left of its own colour, 0-255
layout(location = 3) out vec3 place;
layout(location = 4) out vec4 normal;           // w: its length
layout(location = 5) out vec3 colour;
layout(location = 6) flat out uint draw;
#ifndef FIGURE
layout(location = 7) out vec2 light_at;
#endif

void main() {
    const Draw d = draws[draw_in];
    const Thing t = things[d.thing];
#ifdef FIGURE
    // its bones' columns, one bone's or four mixed; the normal by its own bone's, or by the mixture and made whole again
    vec4 column[4];
    vec3 turned;
    const uvec4 bone = uvec4(bones_in & 255u, (bones_in >> 8) & 255u, (bones_in >> 16) & 255u, bones_in >> 24) + d.bones;
    if (weights_in == vec4(0.0)) {
        for (uint i = 0u; i < 4u; ++i) column[i] = rows[bone.x + i];
        turned = rows[bone.y].xyz * normal_in.x + rows[bone.y + 1u].xyz * normal_in.y + rows[bone.y + 2u].xyz * normal_in.z;
    } else {
        for (uint i = 0u; i < 4u; ++i)
            column[i] = Plus(Plus(Plus(Times(rows[bone.x + i], weights_in.x), Times(rows[bone.y + i], weights_in.y)),
                                  Times(rows[bone.z + i], weights_in.z)), Times(rows[bone.w + i], weights_in.w));
        turned = column[0].xyz * normal_in.x + column[1].xyz * normal_in.y + column[2].xyz * normal_in.z;
        turned *= inversesqrt(max(dot(turned, turned), 1e-30));
    }
    const vec3 stands = Plus(Plus(Plus(Times(column[0], place_in.x), Times(column[1], place_in.y)), Times(column[2], place_in.z)), column[3]).xyz;
#else
    const vec3 stands = place_in, turned = normal_in;
#endif
    vec4 at = Plus(Plus(Plus(Times(t.to_space[0], stands.x), Times(t.to_space[1], stands.y)), Times(t.to_space[2], stands.z)),
                   t.to_space[3]);
    const float w = at.w;
    // (the picture's corner taken off here, not in the columns: a sum more for all of them alike)
    at.xy = (at.xy - t.picture.zw * w) / t.picture.xy * 2.0 - w;
#ifndef NO_CLIP
    gl_ClipDistance[0] = w - t.uv_x.w;
    gl_ClipDistance[1] = t.uv_y.w - w;
    gl_ClipDistance[2] = at.x - t.bounds.x * w;
    gl_ClipDistance[3] = at.y - t.bounds.y * w;
    gl_ClipDistance[4] = t.bounds.z * w - at.x;
    gl_ClipDistance[5] = t.bounds.w * w - at.y;
#endif
    if (t.eye.w != 0.0 && w > 0.0 && max(abs(at.x), abs(at.y)) < 4.0 * w) {
        const vec2 sixteenths = t.picture.xy * 8.0;
        at.xy = (floor((at.xy / w + 1.0) * sixteenths + 1.0 / 256.0) / sixteenths - 1.0) * w;
        at.z = floor(at.z / w * 8589934592.0 + 1.0 / 256.0) / 8589934592.0 * w;
    }
    gl_Position = at;
#ifdef FIGURE
    const vec4 c = vec4(0.0);
    shade = vec4(LightOnFigure(t, d.light, stands, turned), t.tint.a);
#else
    const vec4 c = colour_in * d.unit.xxxy;
    shade.rgb = LightOn(t, stands, turned, c.rgb);
    shade.a = clamp(Whole(min(round(c.a), 128.0) * t.tint.a), 0.0, 255.0);
#endif
    if (t.light_place.w < 0.0) shade *= w;      // (world.frag's 1/w takes it off again: mixed as on a flat picture)
    uv = vec2(dot(t.uv_x.xyz, vec3(uv_in, 1.0)), dot(t.uv_y.xyz, vec3(uv_in, 1.0)));
    fog = Whole(clamp((t.light.w - w) * t.colour.w * 255.0, 0.0, 255.0));
    place = stands;
    normal = vec4(turned, length(turned));
    colour = c.rgb;
    draw = draw_in;
#ifndef FIGURE
    light_at = vec2(light_in & 65535u, light_in >> 16) / 64.0;
#endif
}
