// Products and sums rounded toward zero, four at a time: the place of a corner as the game's own machine made it. A game
// may lay one surface on another a float's last step apart (a decal, a fading edge), and which is seen is then decided by
// that step: rounded to the nearest, a layer goes missing. The nearest and what it is off by, exactly; past the true value
// - one step back. (Values a depth and a place take: no infinities, nothing next to nothing.)
vec4 StepBack(vec4 nearest, vec4 off) {
    const bvec4 past = bvec4(uvec4(notEqual(off, vec4(0.0))) & uvec4(notEqual(nearest, vec4(0.0))) &
                             (uvec4(lessThan(off, vec4(0.0))) ^ uvec4(lessThan(nearest, vec4(0.0)))));
    return uintBitsToFloat(floatBitsToUint(nearest) - uvec4(past));
}
#ifdef NO_FMA
// (a factor in two halves, whose products are exact)
vec4 High(vec4 a) {
    precise vec4 c = 4097.0 * a;
    precise vec4 h = c - (c - a);
    return h;
}
#endif
vec4 Times(vec4 a, float by) {
    const vec4 b = vec4(by);
    precise vec4 r = a * b;
#ifdef NO_FMA
    const vec4 ah = High(a), bh = High(b);
    precise vec4 al = a - ah, bl = b - bh;
    precise vec4 off = ((ah * bh - r) + ah * bl + al * bh) + al * bl;
#else
    precise vec4 off = fma(a, b, -r);
#endif
    return StepBack(r, off);
}
vec4 Plus(vec4 a, vec4 b) {
    precise vec4 r = a + b;
    precise vec4 bb = r - a;
    precise vec4 off = (a - (r - bb)) + (b - bb);
    return StepBack(r, off);
}
