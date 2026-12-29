#version 450
// How far this place of a figure has moved on the picture since the last one, in four bytes (effects.comp's PASS_MOTION reads them):
// x and y in twelve bits each, eighths of a pixel from the middle, and how far away it is, by its logarithm (0: no figure).
layout(location = 0) in vec3 now_in;
layout(location = 1) in vec3 before_in;
layout(push_constant) uniform Size { layout(offset = 16) vec2 half_size; } pc;    // half of the picture's part, in pixels
layout(location = 0) out vec4 moved;

void main() {
    vec2 by = vec2(0.0);
    if (before_in.z > 1.0) by = (now_in.xy / now_in.z - before_in.xy / before_in.z) * pc.half_size;
    const uvec2 u = uvec2(clamp(floor(by * 8.0 + 0.5) + 2048.0, 0.0, 4095.0));
    const float far = clamp(floor((log2(max(now_in.z, 8.0)) - 3.0) * 25.0) + 1.0, 1.0, 255.0);
    moved = vec4(float(u.x & 255u), float((u.x >> 8) | ((u.y >> 8) << 4)), float(u.y & 255u), far) / 255.0;
}
