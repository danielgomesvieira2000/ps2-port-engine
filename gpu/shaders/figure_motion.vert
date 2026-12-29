#version 450
// A figure where it is on the picture and where it was on the one before (src/scene_motion.cpp): its place by its bones, twice.
layout(location = 0) in vec3 place_in;
layout(location = 1) in vec4 weights_in;
layout(location = 2) in uint bones_in;          // four bytes
layout(set = 0, binding = 0, std430) readonly buffer Rows { vec4 rows[]; };
layout(push_constant) uniform Which {
    uint views;         // the first of six rows: x, y (-1 to 1 over the picture's part) and the distance ahead, now and before
    uint now, before;   // its bones' rows
} which;
layout(location = 0) out vec3 now_out;
layout(location = 1) out vec3 before_out;

vec3 By(uint first, uint bone) {
    const uint at = first + bone;
    return rows[at].xyz * place_in.x + rows[at + 1u].xyz * place_in.y + rows[at + 2u].xyz * place_in.z + rows[at + 3u].xyz;
}
vec3 Place(uint first, uvec4 bone) {
    if (weights_in == vec4(0.0)) return By(first, bone.x);
    return By(first, bone.x) * weights_in.x + By(first, bone.y) * weights_in.y + By(first, bone.z) * weights_in.z + By(first, bone.w) * weights_in.w;
}
vec3 Seen(uint row, vec3 p) {
    const vec4 at = vec4(p, 1.0);
    return vec3(dot(rows[row], at), dot(rows[row + 1u], at), dot(rows[row + 2u], at));
}

void main() {
    const uvec4 bone = uvec4(bones_in & 255u, (bones_in >> 8) & 255u, (bones_in >> 16) & 255u, bones_in >> 24);
    now_out = Seen(which.views, Place(which.now, bone));
    before_out = Seen(which.views + 3u, Place(which.before, bone));
    // (depth: one over the distance, larger is nearer)
    gl_Position = vec4(now_out.xy, 1.0, now_out.z);
}
