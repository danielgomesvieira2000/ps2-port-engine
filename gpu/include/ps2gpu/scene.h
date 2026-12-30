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

#include <cstddef>
#include <array>
#include <cstdint>
#include <memory>
#include <vector>

namespace ps2gpu {
namespace scene {

/* A mesh's vertex, as the GPU reads it. */
struct Vertex {
    float place[3];
    float normal[3];
    std::uint8_t colour[4];         // (its light's input, times Draw::colour_unit and alpha_unit)
    float uv[2];
    std::uint16_t light[2] = {};    // where in its room's light map (RoomLight) it is, in 64ths of a texel; both 0: it is not in it
};
static_assert(sizeof(Vertex) == 40);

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
    float near_fade = 0.0f;         // ...and within this distance of the eye (haze the camera goes through); 0: it does not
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
    float own[3] = {1, 1, 1};       // the thing's own colour, which is in all of them (its hue: 1 the most) - for the light of a room's lamps
};

/* What lies flat on the picture - text, a menu, the HUD: triangles in its pixels. */
struct FlatVertex {
    float place[3];                 // x, y in the picture's pixels; the depth
    std::uint8_t colour[4];         // 128: the image's own
    float uv[3];                    // divided by the third at each pixel
    float kept[4];                  // the least u and v it reads, and the most
    std::uint8_t fog[4] = {0, 0, 0, 255};       // the fog's colour, and how much of its own is left: 255 all
};
static_assert(sizeof(FlatVertex) == 48);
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

/* The light of a room's lamps, worked out by the game's side ahead of the drawing: on the room's own surfaces a map of it
   (Vertex::light), on figures the lamps that reach them. A new one for every change, named by its number. */
struct RoomLight {
    static constexpr std::uint32_t kWidth = 1024, kMostRows = 1024, kSlots = 4;
    std::uint32_t number = 0;               // not 0, below 2^24
    std::uint32_t slot = 0;                 // rooms seen in one picture (a split screen's) have one each
    /* The map: kWidth texels a row; red, green and blue in 10 bits each, the square root of a quarter of what it is (4 the
       most; 1 is the texture's own colour), then two of what is left of the painted light there: 0 `painted`, or a lamp's own glass, 1 out, 2 half, 3 on. The same `texels_number`, the same texels. */
    std::shared_ptr<const std::vector<std::uint32_t>> texels;
    std::uint64_t texels_number = 0;
    float painted = 1.0f;                   // how much of the light the room was painted with is left, on what is in the map
    float figures_painted = 1.0f;           // ...and of a figure's own three lights
    float come = 1.0f;                      // 0: all still as the game has it; 1: all of this
    struct Lamp {
        float place[3] = {}, colour[3] = {};        // in the world; 1: as bright as a texture is itself, `half` away
        float half = 100.0f, reach = 600.0f;        // it falls off from there; nothing is left at `reach`
        float facing[3] = {};                       // all 0: to all sides
        int column = -1;                            // of `seen`; -1: seen from everywhere
        float beam[3] = {}, wide = 0, sinks = 0;               // the air under it lit (GsEffectId::kBeams): how much, 0 not; and half the lamp's own width; how much the beam leans down from `facing`
        int cut = -1;                               // of `cuts`: what stops the beam; -1: nothing but what is seen behind it
        /* The way the beam goes, one long, and a way across it (its rays are counted from there). */
        void BeamWay(float way[3], float across[3]) const;
        float BeamLong() const { return reach * 0.55f < 520.0f ? reach * 0.55f : 520.0f; }
        float BeamWide() const { return wide > 6.0f ? wide : 6.0f; }       // half, at the lamp
        static constexpr float kBeamWider = 0.42f;                         // half, a unit farther
    };
    /* How far along the beam each of its rays gets, 0 to 255 for its length (255: all of it): kCutRound ways round it, and for each
       kCutRings from its middle out - the ray r of them is (r + 0.5) / kCutRings of the way to the beam's edge, all along. */
    static constexpr int kCutRound = 16, kCutRings = 4;
    using Cut = std::array<std::uint8_t, std::size_t(kCutRound * kCutRings)>;
    std::shared_ptr<const std::vector<Cut>> cuts;
    std::vector<Lamp> lamps;
    /* How much of each lamp is seen from places all over the room: a byte a lamp at each point of a grid. */
    struct Grid {
        float low[3] = {}, step = 1.0f;
        std::uint32_t count[3] = {}, columns = 0;
        std::vector<std::uint8_t> seen;
    };
    std::shared_ptr<const Grid> grid;
    float grid_from[3] = {};                // what is to be added to a place drawn for its place in the grid
    /* What is left of a lamp's light so far from it. */
    static float Falls(float away, float half, float reach) {
        if (away >= reach) return 0.0f;
        const float x = away / half, y = away / reach, z = 1.0f - y * y * y * y;
        return 2.0f / (1.0f + x * x) * z * z;
    }
    float Seen(const Lamp& lamp, const float place[3]) const;
};
/* Known from now on (GsEffectId::kLamps names it): each room's last one stays, and those
   before it that the drawing may not have come to yet. Any thread. */
void PutRoomLight(std::shared_ptr<const RoomLight> light);
std::shared_ptr<const RoomLight> FindRoomLight(std::uint32_t number);

/* Why a draw was not taken (the renderer beside it draws it): counted. */
enum class Declined : std::uint8_t { kNo, kMesh, kTarget, kBlend, kChannels, kImage, kFilter, kTest, kThing, kBones, kCount };
const char* WhyDeclined(Declined why);

}  // namespace scene

/* A pipeline of the own renderer's could not be made: its draws are not whole, the renderer beside it is to draw them all.
   From any thread. */
bool SceneBroken();

}  // namespace ps2gpu
