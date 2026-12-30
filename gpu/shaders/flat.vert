#version 450
#extension GL_GOOGLE_include_directive : require
// The own renderer: a piece of what lies flat on the picture - text, a menu, the HUD. Its places are the picture's pixels.
#include "world.glsl"

layout(location = 0) in vec3 place;         // z: the depth
layout(location = 1) in vec4 colour;
layout(location = 2) in vec3 uvq;           // (divided by its third at each pixel)
layout(location = 3) in vec4 kept_in;       // the least and most of them it reads
layout(location = 4) in uint draw_in;
layout(location = 5) in vec4 fog_in;        // the fog's colour, and how much of its own is left

layout(location = 0) out vec4 shade;
layout(location = 1) noperspective out vec3 coordinate;
layout(location = 2) flat out vec4 kept;
layout(location = 3) flat out uint draw;
layout(location = 4) noperspective out vec4 fog;

void main() {
    // (a pixel is the game's at its corner, the GPU's at its middle)
    gl_Position = vec4((place.xy + 0.5) / draws[draw_in].fog_colour.xy * 2.0 - 1.0, place.z, 1.0);
    shade = colour;
    coordinate = uvq;
    kept = kept_in;
    draw = draw_in;
    fog = fog_in;
}
