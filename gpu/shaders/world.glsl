// The own renderer's records of a picture (src/scene_renderer.cpp writes them):
// the things in it and its draws, each draw naming its thing.
struct Thing {
    mat4 to_space;      // x and y in the picture's pixels, from its space's corner; z the depth; w the distance - times w
    vec4 uv_x;          // u, v and 1 to the texture's x; w: the nearest distance seen
    vec4 uv_y;          // ...to its y; w: the farthest
    vec4 ambient;       // w: the light's reach
    vec4 light;         // w: where the fog is whole
    vec4 colour;        // w: the fog's scale
    vec4 tint;
    vec4 light_place;   // w: 1 lit at each pixel, 0 at the vertices, -1 mixed between them flat
    vec4 eye;           // the camera, in the mesh's space; w: 1 places on sixteenths of a pixel and whole depths
    vec4 picture;       // its size in the game's pixels; z, w: where in that space its corner is
    vec4 bounds;        // left, top, right, bottom of what is drawn, over it (in the clip space's units)
};
struct Draw {
    uint thing;
    uint flags;         // bits 0-15, below; 16-23 the least alpha drawn, 24-31 the most
    float amount;       // what its colour is multiplied by last
    float alpha;        // ...and its alpha
    vec4 fog_colour;    // (a flat piece's x, y: the picture's size) w: the texture's alpha that is 1.0 (0.50196: a console's texture, 1: any other)
    vec4 image;         // the texture's size in the game's texels, and one over it
    vec2 unit;          // x: what a vertex's colour of 255 is, y: its alpha of 255
    uint light;         // a figure's: the first of its light's rows
    uint bones;         // ...and of its bones'
};
const uint kTextured = 1u, kFogged = 2u, kFilterShift = 2u, kStepped = 128u;   // (the filter: 3 bits; 32, 64 held at the edge; 8-12 the looks at most)
const uint kKept = 1u << 13, kFiner = 1u << 14, kFives = 1u << 15;  // a flat piece's: it reads no further than it says; its image is a finer one
const uint kInLightMap = 1u << 13;                 // a room's: the lamps' light on it is in the map (Lamps, below)
const uint kSkin = 1u << 13, kHair = 1u << 14;     // DETAIL's, on a figure: what its surface is
const uint kFilterGame = 0u, kFilterNearest = 1u, kFilterBilinear = 2u, kFilterTaps = 4u;

// A colour as whole 255ths, cut: the console's arithmetic has whole numbers
// after each step, and its look is the sum of the halves it loses. (All of it
// is in this function: a picture in finer colours leaves it out.)
vec3 Whole(vec3 c) { return floor(c); }
float Whole(float c) { return floor(c); }

layout(set = 2, binding = 0, std430) readonly buffer Things { Thing things[]; };
layout(set = 2, binding = 1, std430) readonly buffer Draws { Draw draws[]; };
#ifdef FIGURE
// Three rows a light - where it is from and its reach, its colour by the angle, its colour whatever the angle - and the bones'.
// How many lights: the first one's second row's w. The first is from a direction, all others from places.
layout(set = 2, binding = 2, std430) readonly buffer Rows { vec4 rows[]; };

vec3 LightOnFigure(Thing t, uint first, vec3 place, vec3 normal) {
    vec3 c = t.ambient.rgb;
    const uint lights = uint(rows[first + 1u].w);
    for (uint i = 0u; i < lights; ++i) {
        const vec4 from = rows[first + i * 3u];
        vec3 l = from.xyz;
        float fall = 1.0;
        if (i > 0u) {
            l -= place;
            const float nearness = inversesqrt(max(dot(l, l), 1e-30));
            l *= nearness, fall = min(from.w * nearness, 1.0);
        }
        c += (rows[first + i * 3u + 1u].rgb * max(dot(l, normal), 0.0) + rows[first + i * 3u + 2u].rgb) * fall;
    }
    return clamp(Whole(min(c, vec3(128.0)) * t.tint.rgb), 0.0, 255.0);
}
#endif

#ifndef FIGURE
#ifdef LIGHT_MAP
// The rooms' light maps, a slot of 1024 x 1024 after the other (ps2gpu::scene::RoomLight).
layout(set = 2, binding = 3, std430) readonly buffer Lights { uint lights_of[]; };
vec4 LampTexel(uint base, ivec2 at, float painted) {
    const uint w = lights_of[base + uint(clamp(at.y, 0, 1023)) * 1024u + uint(clamp(at.x, 0, 1023))];
    const vec3 root = vec3(w & 1023u, (w >> 10) & 1023u, (w >> 20) & 1023u) / 1023.0;
    const uint glass = w >> 30;
    return vec4(root * root * 4.0, glass == 0u ? painted : glass == 1u ? 0.12 : glass == 2u ? 0.5 : 1.0);
}
// What the painted light `c` (0 to 255, 128 the texture's own colour) is with the lamps' on it.
// `dim`: what a corner painted 1 has: the game darkens a room by its own number, the lamps with it.
vec3 Lamps(Draw d, vec3 dim, vec2 at, vec3 c) {
    const vec2 p = at - 0.5, f = fract(p);
    const ivec2 i = ivec2(floor(p));
    const vec2 painted_come = unpackUnorm2x16(d.light);
    const float painted = painted_come.x;
    const vec4 there = mix(mix(LampTexel(d.bones, i, painted), LampTexel(d.bones, i + ivec2(1, 0), painted), f.x),
                           mix(LampTexel(d.bones, i + ivec2(0, 1), painted), LampTexel(d.bones, i + ivec2(1, 1), painted), f.x), f.y);
    vec3 lamps = there.rgb;
    // (what the place is painted in - a warm corner, a cold one - the lamps' light there has too, by more than half)
    const float grey = dot(c, vec3(0.3, 0.59, 0.11));
    lamps *= mix(vec3(1.0), min(c / max(grey, 1.0), vec3(2.0)), 0.7 * smoothstep(2.0, 16.0, grey));
    const vec3 before = c;
    // (a place painted dark is lit, but only so far: a dark corner is meant to be one)
    lamps *= dim;
    const float most = 26.0 + 1.8 * grey, much = max(max(lamps.r, lamps.g), max(lamps.b, 1e-3));
    lamps *= most * (1.0 - exp(-much / most)) / much;
    c = c * there.a + lamps;
    // (brighter than the texture is itself, by degrees: nothing is burnt out beside a lamp)
    const vec3 over = max(c - 100.0, vec3(0.0));
    c = min(c, vec3(100.0)) + 95.0 * (1.0 - exp(-over / 95.0));
    // (but a lamp's own glass is as bright as it was)
    c = max(c, before * smoothstep(painted, 1.0, there.a) * there.a);
    // (nor is what shines by itself, a small light on a cupboard, turned down with the walls)
    c = max(c, before * smoothstep(130.0, 200.0, max(max(before.r, before.g), before.b)) * step(painted - 0.004, there.a));
    return mix(before, c, painted_come.y);
}
#endif
#endif

// The light on a place: 0 to 255, 128 the texture's own colour.
vec3 LightOn(Thing t, vec3 place, vec3 normal, vec3 colour) {
    const vec3 l = t.light_place.xyz - place;
    const float nearness = inversesqrt(max(dot(l, l), 1e-30));
    const float fall = min(t.ambient.w * nearness, 1.0);
    const float angle = max(dot(l * nearness, normal), 0.0);
    const vec3 c = (t.light.rgb * angle + t.colour.rgb * colour) * fall + t.ambient.rgb * colour;
    return clamp(Whole(min(c, vec3(128.0)) * t.tint.rgb), 0.0, 255.0);
}
