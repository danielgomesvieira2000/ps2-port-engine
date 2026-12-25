// Which of a mesh's triangles are drawn, and what is left of one across the guard band, found on the GPU by the
// microprograms' rules (gs_mesh.vert's Clipped, gs_mesh_chars.vert's Judged). Every decision in the VU's arithmetic: what
// the CPU would have found.

// CLIP's six bits for a guard place: |x|, |y| or |z| past |w|, its sign choosing the plane.
uint ClipBits(vec4 g) {
    const float w = abs(g.w);
    uint j = 0u;
    for (int lane = 0; lane < 3; ++lane)
        if (abs(g[lane]) > w) j |= (g[lane] < 0.0 ? 2u : 1u) << (2 * lane);
    return j;
}

// a / b toward zero (the VU's DIV), b not 0 as a rule (0: the largest).
float Div(float a, float b) {
    if (b == 0.0) return (floatBitsToUint(a) ^ floatBitsToUint(b)) >> 31 != 0u ? -kMax : kMax;
    if (a == 0.0) return 0.0;
    precise float q = a / b;
    if (isinf(q) || q == 0.0) return q;
    // (the division's own rounding is not to be trusted: the largest magnitude whose product is not past a)
    const float m = abs(a), d = abs(b);
    float r = abs(q);
    for (int i = 0; i < 3; ++i)
        if (LessThanProduct(m, r, d)) r = TowardZero(r);
    for (int i = 0; i < 2; ++i) {
        const float up = AwayFromZero(r);
        if (!LessThanProduct(m, up, d)) r = up;
    }
    return q < 0.0 ? -r : r;
}

// A vertex of no triangle: all of a triangle's in one place outside the picture.
void Nowhere() {
    gl_Position = vec4(-2.0, -2.0, 0.0, 1.0);
#ifdef GUARD
    for (int d = 0; d < 6; ++d) GUARD[d] = 1.0;
#endif
    shade = vec4(0.0);
    coordinate = vec3(0.0);
    fog_out = 0.0;
    range_out = vec4(-1e9, -1e9, 1e9, 1e9);
}
