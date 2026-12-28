#version 450
// A figure as its light sees it (src/scene_shadows.cpp): place by its bones, then by three rows across, down and towards
// the light into its own square of the shadows' depth image.
layout(location = 0) in vec3 place_in;
#ifndef THING                                   // (THING: a crate, a door - four rows for all of it)
layout(location = 1) in vec4 weights_in;
layout(location = 2) in uint bones_in;          // four bytes
#endif
layout(set = 0, binding = 0, std430) readonly buffer Rows { vec4 rows[]; };
layout(push_constant) uniform Which {
    uint light;         // the first of its light's three rows
    uint bones;         // ...and of its bones'
} which;

vec3 By(uint bone) {
    const uint at = which.bones + bone;
    return rows[at].xyz * place_in.x + rows[at + 1u].xyz * place_in.y + rows[at + 2u].xyz * place_in.z + rows[at + 3u].xyz;
}

void main() {
#ifdef THING
    const vec3 p = By(0u);
#else
    const uvec4 bone = uvec4(bones_in & 255u, (bones_in >> 8) & 255u, (bones_in >> 16) & 255u, bones_in >> 24);
    vec3 p;
    if (weights_in == vec4(0.0)) p = By(bone.x);
    else p = By(bone.x) * weights_in.x + By(bone.y) * weights_in.y + By(bone.z) * weights_in.z + By(bone.w) * weights_in.w;
#endif
    const vec4 at = vec4(p, 1.0);
    gl_Position = vec4(dot(rows[which.light], at) * 2.0 - 1.0, dot(rows[which.light + 1u], at) * 2.0 - 1.0,
                       dot(rows[which.light + 2u], at), 1.0);
}
