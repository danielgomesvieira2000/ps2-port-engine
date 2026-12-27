#pragma once
/*
 * A game's scene in its own terms: what the own renderer (src/scene_renderer.h)
 * draws. A mesh, the thing it belongs to (where it is, the light on it, the
 * fog) and its material (image, blend, tests, filter) - and nothing of the
 * console's graphics chip.
 *
 * Numbers: a vertex's colour and the light are in 128ths - 128 is the
 * texture's own colour - as the games' data has them; a depth is larger the
 * nearer it is.
 */

#include <cstdint>

namespace ps2gpu {
namespace scene {

/* A mesh's vertex, as the GPU reads it. */
struct Vertex {
    float place[3];
    float normal[3];
    std::uint8_t colour[4];         // (its light's input, times Draw::colour_unit and alpha_unit)
    float uv[2];
};
static_assert(sizeof(Vertex) == 36);

/* How a pixel meets the picture. */
enum class Blend : std::uint8_t {
    kNone,                          // in its place
    kAlpha,                         // over it, by its alpha
    kAddAlpha, kAdd,                // added, by its alpha or by `amount`
    kSubtractAlpha, kSubtract,      // taken away, likewise
    kCount
};
enum class DepthTest : std::uint8_t { kAlways, kNearerOrEqual, kNearer };
enum class Filter : std::uint8_t {
    kGame,                          // four texels in sixteenths of a texel, no smaller levels: as the console mixes them
    kNearest,                       // the nearest texel of the nearest level
    kBilinear,                      // four texels of the nearest level
    kTrilinear,                     // between two levels, with `anisotropy`
    kTaps                           // the same by the shader, in the game's whole numbers: `anisotropy` looks along the footprint
};

struct Material {
    bool textured = false, fogged = false;
    Blend blend = Blend::kNone;
    float amount = 1.0f;            // kAdd's, kSubtract's
    DepthTest depth = DepthTest::kNearerOrEqual;
    bool depth_write = true;
    /* Pixels whose alpha, in 128ths, is outside these are not drawn (0 to 255: all are). */
    std::uint8_t alpha_least = 0, alpha_most = 255;
    bool clamp_x = false, clamp_y = false;      // else repeated
    Filter filter = Filter::kGame;
    std::uint8_t anisotropy = 1;
    float fog_colour[3] = {};
};

/* Where a thing is and the light on it: the same for all its meshes. */
struct Thing {
    /* A place to the picture: x and y in its pixels times w, z the depth times w, w the distance in front of the
       camera - the columns multiplying x, y, z and 1. */
    float to_picture[4][4] = {};
    float corner[2] = {};       // where the picture's upper left corner is, in those pixels
    float nearest = 0.0f, farthest = 1e30f;     // the distances it is seen between
    float bounds[4] = {-1e6f, -1e6f, 1e6f, 1e6f};       // left, top, right, bottom of what is made of it, in the picture's pixels
    float uv[3][2] = {{1, 0}, {0, 1}, {0, 0}};  // the columns multiplying u, v and 1
    /* The light: `ambient` times the vertex's colour, and a point light - `light` by the angle, `colour` times the
       vertex's - falling off as `reach` over the distance. Then all times `tint`. */
    float ambient[3] = {}, light[3] = {}, colour[3] = {}, light_place[3] = {}, reach = 0.0f;
    float tint[4] = {1, 1, 1, 1};
    /* None at (and beyond) `fog_far` is left of a thing's own colour; `fog_scale`: how much a unit nearer. */
    float fog_far = 0.0f, fog_scale = 0.0f;
    enum Lit : std::uint8_t {
        kPixels,                    // the light worked out at each pixel
        kVertices,                  // ...at the vertices
        kVerticesFlat               // ...and mixed between them as on a flat picture, as the console does
    } lit = kPixels;
    bool whole_places = false;      // vertices on sixteenths of a pixel and whole depths, as the console puts them
};

struct Draw {
    std::uint64_t mesh = 0;
    float colour_unit = 1.0f, alpha_unit = 1.0f;        // what a 1 of its vertices' bytes is
    Thing thing;
    Material material;
};

/* Why a draw was not taken (the renderer beside it draws it): counted. */
enum class Declined : std::uint8_t { kNo, kMesh, kTarget, kBlend, kChannels, kImage, kFilter, kTest, kThing, kCount };
const char* WhyDeclined(Declined why);

}  // namespace scene
}  // namespace ps2gpu
