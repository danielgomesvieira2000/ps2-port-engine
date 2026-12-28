// The own renderer's filters but the game's own: how an image is sampled as the player chose, at `uv` with its change a pixel.
// (`image` is the including shader's.)

// Between the two levels that fit the footprint, up to so many looks along it (a level finer then: they keep it calm).
vec4 Taps(Draw d, vec2 uv, vec2 dx, vec2 dy) {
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

// The texture's colour, 0 to 255, by `filtered` (kFilterNearest and on).
vec4 Filtered(Draw d, uint filtered, vec2 uv, vec2 dx, vec2 dy) {
    const vec2 size = vec2(textureSize(image, 0));
    if (filtered == kFilterTaps) return Taps(d, uv, dx, dy);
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
