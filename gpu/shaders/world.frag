#version 450
#extension GL_GOOGLE_include_directive : require
#extension GL_EXT_control_flow_attributes : require
// The own renderer: a room's or a prop's pixel. Built with HOLES (some alphas
// are not drawn), DETAIL (a texture pack's normals and shine) and NO_CLIP
// (a device without clip distances: cut at the near plane here).
#include "world.glsl"

layout(set = 0, binding = 0) uniform sampler2D image;
#ifdef DETAIL
layout(set = 1, binding = 0) uniform sampler2D detail_image;
#endif

layout(location = 0) in vec4 shade;
layout(location = 1) in vec2 uv;
layout(location = 2) noperspective in float fog;
layout(location = 3) in vec3 place;
layout(location = 4) in vec4 normal;
layout(location = 5) in vec3 colour;
layout(location = 6) flat in uint draw;

layout(location = 0) out vec4 result;

// Between the two levels that fit the footprint, up to so many looks along it (a level finer then: they keep it calm).
vec4 Taps(Draw d, vec2 dx, vec2 dy) {
    const float lx = length(dx * d.image.xy), ly = length(dy * d.image.xy);
    const float major = max(lx, ly), minor = max(min(lx, ly), 1e-4), most = float((d.flags >> 8) & 31u);
    const float taps = clamp(ceil(major / minor), 1.0, most);
    const float level = clamp(log2(max(major / taps, 1e-4)) - (most > 1.0 ? 1.0 : 0.0), 0.0, float(textureQueryLevels(image) - 1));
    const int n = int(floor(level)), levels = level > float(n) ? 2 : 1;
    const vec2 along = lx > ly ? dx : dy;
    vec4 sum = vec4(0.0);
    [[dont_unroll]] for (int i = 0; i < int(taps); ++i) {
        const vec2 from = uv + along * ((float(i) + 0.5) / taps - 0.5);
        vec4 c = vec4(0.0);
        [[dont_unroll]] for (int j = 0; j < levels; ++j) {
            const vec2 size = vec2(textureSize(image, n + j));
            const vec2 at = (floor((from * size - 0.5) * 16.0 + 1.0 / 1024.0) / 16.0 + 0.5 + 1.0 / 1024.0) / size;
            const vec4 b = floor(textureLod(image, at, float(n + j)) * 255.0 + 1.0 / 512.0);
            c = j == 0 ? b : mix(c, b, level - float(n));
        }
        sum += c;
    }
    return floor(sum / taps + 0.5);
}

// The four texels at `at` (which has a 1024th on it) mixed as the console does, each of the three steps cut to a whole number.
// What a sampler makes instead is up to two levels lighter: seen by nobody in a wall, but glows lie three and four deep.
vec4 Stepped(vec2 at, vec2 size) {
    const vec2 f = floor(fract(at * size - 0.5) * 16.0);
    vec4 c[4];
    c[0] = textureGather(image, at, 0), c[1] = textureGather(image, at, 1), c[2] = textureGather(image, at, 2), c[3] = textureGather(image, at, 3);
    const mat4 of = transpose(mat4(round(c[0] * 255.0), round(c[1] * 255.0), round(c[2] * 255.0), round(c[3] * 255.0)));
    const vec4 top = of[3] + floor((of[2] - of[3]) * f.x / 16.0), bottom = of[0] + floor((of[1] - of[0]) * f.x / 16.0);
    return top + floor((bottom - top) * f.y / 16.0);
}

// The texture's colour, 0 to 255.
vec4 Texel(Draw d) {
    const uint filtered = (d.flags >> kFilterShift) & 7u;
    if (filtered == kFilterGame) {
        // (its place held to sixteenths of a texel, and a 1024th on: the sampler's 8 bits of weight are then these)
        const vec2 at = (floor((uv * d.image.xy - 0.5) * 16.0 + 1.0 / 1024.0) / 16.0 + 0.5 + 1.0 / 1024.0) * d.image.zw;
        if ((d.flags & kStepped) != 0u) return Stepped(at, d.image.xy);
        return floor(textureLod(image, at, 0.0) * 255.0 + 1.0 / 512.0);
    }
    const vec2 size = vec2(textureSize(image, 0)), dx = dFdx(uv), dy = dFdy(uv);
    if (filtered == kFilterTaps) return Taps(d, dx, dy);
    if (filtered == kFilterNearest || filtered == kFilterBilinear) {
        const float level = max(floor(log2(max(max(length(dx * size), length(dy * size)), 1e-6)) + 0.5), 0.0);
        if (filtered == kFilterNearest) {
            const int n = int(min(level, float(textureQueryLevels(image) - 1)));
            const ivec2 of = textureSize(image, n);
            ivec2 texel = ivec2(floor(uv * vec2(of) + 1.0 / 16384.0));
            texel = ivec2((d.flags & 32u) != 0u ? clamp(texel.x, 0, of.x - 1) : ((texel.x % of.x) + of.x) % of.x,
                          (d.flags & 64u) != 0u ? clamp(texel.y, 0, of.y - 1) : ((texel.y % of.y) + of.y) % of.y);
            return floor(texelFetch(image, texel, n) * 255.0 + 0.5);
        }
        return floor(textureLod(image, uv, level) * 255.0 + 0.5);
    }
    return floor(textureGrad(image, uv, dx, dy) * 255.0 + 0.5);
}

vec3 Lit(Thing t, uint light, uint flags) {
    vec3 n = normal.xyz;
    const float size = length(n);
    if (size > 0.0) n *= normal.w / size;       // (as long as its vertices' are, between them too)
#ifdef DETAIL
    if (size > 0.0) {
        // (the texture's axes from the screen's change in the place and the coordinates: Schueler's cotangent frame)
        const vec3 dp1 = dFdx(place), dp2 = dFdy(place);
        const vec2 duv1 = dFdx(uv), duv2 = dFdy(uv);
        const vec4 detail = texture(detail_image, uv);
        const vec3 un = n / max(normal.w, 1e-6);
        const vec3 q1 = cross(dp2, un), q2 = cross(un, dp1);
        const vec3 tx = q1 * duv1.x + q2 * duv2.x, ty = q1 * duv1.y + q2 * duv2.y;
        const float k = inversesqrt(max(max(dot(tx, tx), dot(ty, ty)), 1e-30));
        const vec3 bent = normalize(mat3(tx * k, ty * k, un) * (detail.rgb * 2.0 - 1.0));
        n = bent * normal.w;
        const float shine = detail.a;
#ifdef FIGURE
        vec3 c = t.ambient.rgb;
        const vec3 view = normalize(t.eye.xyz - place);
        // Light goes into skin and out again beside it, red the farthest: past the edge of its shadow, and small relief is
        // softer in it. (Each colour is 1 straight under the light, as without.)
        const vec3 around = vec3(0.21, 0.10, 0.06), soft = mix(un, bent, 0.5) * normal.w;
        // Hair shines in bands across its strands (Kajiya, Kay), which run along the picture's v: a narrow one, and a
        // wide one nearer the tips.
        const vec3 strand = ty * inversesqrt(max(dot(ty, ty), 1e-30));
        const vec3 upper = normalize(strand + bent * 0.10), lower = normalize(strand - bent * 0.12);
        for (uint i = 0u; i < 3u; ++i) {
            const vec4 from = rows[light + i * 3u];
            vec3 l = from.xyz;
            float fall = 1.0;
            if (i > 0u) {
                l -= place;
                const float nearness = inversesqrt(max(dot(l, l), 1e-30));
                l *= nearness, fall = min(from.w * nearness, 1.0);
            }
            const vec3 by_angle = rows[light + i * 3u + 1u].rgb;
            if ((flags & kSkin) != 0u) {
                const float straight = dot(l, n);
                c += (by_angle * max((vec3(dot(l, soft), straight, straight) + around) / (1.0 + around), 0.0) + rows[light + i * 3u + 2u].rgb) * fall;
            } else {
                c += (by_angle * max(dot(l, n), 0.0) + rows[light + i * 3u + 2u].rgb) * fall;
            }
            if ((flags & kHair) != 0u) {
                const vec3 h = normalize(normalize(l) + view);
                const float a = dot(upper, h), b = dot(lower, h);
                const float band = 0.6 * pow(max(1.0 - a * a, 0.0), 40.0) + 0.4 * pow(max(1.0 - b * b, 0.0), 8.0);
                c += by_angle * (5.0 * shine * band * clamp(dot(l, un) + 0.25, 0.0, 1.0)) * fall;
            } else if (shine > 0.0)
                c += by_angle * (shine * pow(max(dot(bent, normalize(normalize(l) + view)), 0.0), 8.0 + 56.0 * shine)) * fall;
        }
#else
        const vec3 l = t.light_place.xyz - place;
        const float nearness = inversesqrt(max(dot(l, l), 1e-30)), fall = min(t.ambient.w * nearness, 1.0);
        vec3 c = (t.light.rgb * max(dot(l * nearness, n), 0.0) + t.colour.rgb * colour) * fall + t.ambient.rgb * colour;
        if (shine > 0.0) {
            const vec3 half_way = normalize(l * nearness + normalize(t.eye.xyz - place));
            c += t.light.rgb * (shine * pow(max(dot(bent, half_way), 0.0), 8.0 + 56.0 * shine)) * fall;
        }
#endif
        return clamp(Whole(min(c, vec3(128.0)) * t.tint.rgb), 0.0, 255.0);
    }
#endif
#ifdef FIGURE
    return LightOnFigure(t, light, place, n);
#else
    return LightOn(t, place, n, colour);
#endif
}

void main() {
    const Draw d = draws[draw];
    const Thing t = things[d.thing];
#ifdef NO_CLIP
    const float far_away = 1.0 / gl_FragCoord.w;
    if (far_away < t.uv_x.w || far_away > t.uv_y.w) discard;
#endif
    const vec4 at_vertices = round(t.light_place.w < 0.0 ? shade * gl_FragCoord.w : shade);
    vec4 c = vec4(t.light_place.w > 0.0 ? Lit(t, d.light, d.flags) : at_vertices.rgb, at_vertices.a);
    if ((d.flags & kTextured) != 0u) {
        const vec4 texel = Texel(d);
        c.rgb = min(Whole(texel.rgb * c.rgb / 128.0), vec3(255.0));
        c.a = min(Whole(texel.a * c.a / (255.0 * d.fog_colour.w)), 255.0);
    }
    if ((d.flags & kFogged) != 0u) {
        const float own = round(fog);
        c.rgb = Whole((own * c.rgb + (255.0 - own) * d.fog_colour.rgb) / 256.0);
    }
#ifdef HOLES
    if (c.a < float((d.flags >> 16) & 255u) || c.a > float(d.flags >> 24)) discard;
#endif
    result = vec4(c.rgb * d.amount / 255.0, c.a * d.alpha);
}
