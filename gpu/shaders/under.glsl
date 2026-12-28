// A pixel mixed with the picture's here, not by the blender: by the alpha the picture has, or only where it has some.
// (set 1: the picture as it was before the draw; Draw::alpha: the blend, scene.h's number, and 16 times where)
layout(set = 1, binding = 0) uniform sampler2D under;

vec4 Under(Draw d, vec4 c) {
    const uint asked = uint(d.alpha), blend = asked & 15u, where = asked >> 4;
    const vec4 p = round(texelFetch(under, ivec2(gl_FragCoord.xy), 0) * 255.0);
    if (where == 1u && p.a < 128.0 || where == 2u && p.a >= 128.0) discard;
    vec3 m = c.rgb;
    if (blend == 1u) m = floor((c.rgb - p.rgb) * c.a / 128.0) + p.rgb;
    else if (blend == 2u) m = floor(c.rgb * c.a / 128.0) + p.rgb;
    else if (blend == 3u) m = floor(c.rgb * d.amount) + p.rgb;
    else if (blend == 4u) m = floor(-c.rgb * c.a / 128.0) + p.rgb;
    else if (blend == 5u) m = floor(-c.rgb * d.amount) + p.rgb;
    else if (blend == 8u) m = floor((c.rgb - p.rgb) * p.a / 128.0) + p.rgb;
    else if (blend == 9u) m = floor(c.rgb * p.a / 128.0) + p.rgb;
    else if (blend == 10u) m = floor((p.rgb - c.rgb) * p.a / 128.0) + c.rgb;
    return vec4(clamp(m, 0.0, 255.0), c.a) / 255.0;
}
