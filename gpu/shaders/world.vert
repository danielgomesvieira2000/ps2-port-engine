#version 450
#extension GL_GOOGLE_include_directive : require
// The own renderer: a room's or a prop's mesh.
#include "world.glsl"
#include "sums.glsl"

layout(location = 0) in vec3 place_in;
layout(location = 1) in vec3 normal_in;
layout(location = 2) in vec4 colour_in;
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

void main() {
    const Draw d = draws[draw_in];
    const Thing t = things[d.thing];
    vec4 at = Plus(Plus(Plus(Times(t.to_space[0], place_in.x), Times(t.to_space[1], place_in.y)), Times(t.to_space[2], place_in.z)),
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
    const vec4 c = colour_in * d.unit.xxxy;
    shade.rgb = LightOn(t, place_in, normal_in, c.rgb);
    shade.a = clamp(Whole(min(round(c.a), 128.0) * t.tint.a), 0.0, 255.0);
    if (t.light_place.w < 0.0) shade *= w;      // (world.frag's 1/w takes it off again: mixed as on a flat picture)
    uv = vec2(dot(t.uv_x.xyz, vec3(uv_in, 1.0)), dot(t.uv_y.xyz, vec3(uv_in, 1.0)));
    fog = Whole(clamp((t.light.w - w) * t.colour.w * 255.0, 0.0, 255.0));
    place = place_in;
    normal = vec4(normal_in, length(normal_in));
    colour = c.rgb;
    draw = draw_in;
}
