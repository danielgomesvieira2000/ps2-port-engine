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

/* A figure's: one that moves by its bones. */
struct FigureVertex {
    float place[3];
    float normal[3];
    float uv[2];
    float weights[4];               // all 0: one bone, its place by bones[0], its normal by bones[1]
    std::uint8_t bones[4];          // each the first of its rows among Extra::bones (four: the columns times x, y, z and 1)
};
static_assert(sizeof(FigureVertex) == 52);

/* How a pixel meets the picture. */
enum class Blend : std::uint8_t {
    kNone,                          // in its place
    kAlpha,                         // over it, by its alpha
    kAddAlpha, kAdd,                // added, by its alpha or by `amount`
    kSubtractAlpha, kSubtract,      // taken away, likewise
    kDepthAlone,                    // no colour of it, its depth alone
    kCount,
    /* By the alpha the picture has there, which a pixel of these reads (Reads). */
    kPictures = 8,                  // over it, by the picture's alpha
    kAddPictures,                   // added, by the picture's
    kUnderPictures                  // under it: as much of the picture is kept as its alpha says
};
/* Which of a piece's pixels are drawn: all, or those where the picture's alpha is half and more, or less. */
enum class Where : std::uint8_t { kAll, kMarked, kUnmarked };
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
    Where where = Where::kAll;
    float soft = 0.0f;              // it fades within this distance of what is behind it (smoke, by a wall); 0: it does not
};
/* Whether it is drawn by what the picture has already. */
inline bool Reads(const Material& m) { return m.blend >= Blend::kPictures || m.where != Where::kAll; }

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

/* The light on a figure, in place of its thing's (whose `ambient` it has, and `tint`: its alpha in tint[3], in 128ths):
   the first from a direction, two from places, falling off as a thing's does. */
struct FigureLight {
    float from[3][3] = {}, reach[3] = {};
    float angle[3][3] = {};         // each one's colour by the angle...
    float around[3][3] = {};        // ...and whatever the angle (the first's: none)
};

/* What lies flat on the picture - text, a menu, the HUD: triangles in its pixels. */
struct FlatVertex {
    float place[3];                 // x, y in the picture's pixels; the depth
    std::uint8_t colour[4];         // 128: the image's own
    float uv[3];                    // divided by the third at each pixel
    float kept[4];                  // the least u and v it reads, and the most
};
static_assert(sizeof(FlatVertex) == 44);
struct Flat {
    Material material;
    std::uint16_t low[2] = {}, high[2] = {};    // where clamp_x, clamp_y: the texels of the image it is held to
    bool plain = false;             // the image's own colour and alpha, its vertices' left out
    bool nothing = false;           // no pixel of it is drawn
    bool fives = false;             // of the image five bits a colour count, and one of its alpha
};

/* What a draw brings of its own, read while it is handed over. */
struct Extra {
    const FigureLight* light = nullptr;             // a figure's, with
    const float* bones = nullptr;                   // its rows, four numbers each
    std::uint32_t bone_rows = 0;
    const std::uint32_t* indices = nullptr;         // triangles in place of the mesh's; null: the mesh's
    std::uint32_t index_count = 0;
};

struct Draw {
    std::uint64_t mesh = 0;
    float colour_unit = 1.0f, alpha_unit = 1.0f;        // what a 1 of its vertices' bytes is
    std::uint32_t first_bone = 0;       // a figure's: what its vertices call the first of Extra::bones
    float casts = 0.0f;                 // a room's thing: how much of a shadow it throws (a figure always does)
    bool unseen = false;                // ...and that is all of it: it is out of the picture itself
    Thing thing;
    Material material;
};

/* Why a draw was not taken (the renderer beside it draws it): counted. */
enum class Declined : std::uint8_t { kNo, kMesh, kTarget, kBlend, kChannels, kImage, kFilter, kTest, kThing, kBones, kCount };
const char* WhyDeclined(Declined why);

}  // namespace scene

/* A pipeline of the own renderer's could not be made: its draws are not whole, the renderer beside it is to draw them all.
   From any thread. */
bool SceneBroken();

}  // namespace ps2gpu
