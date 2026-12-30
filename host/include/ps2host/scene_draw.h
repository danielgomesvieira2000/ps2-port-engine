#pragma once
/*
 * A game's own images and materials for its native draws (a port's native
 * renderer; Outbreak File #2's docs/design/RENDERER.md, section 14): a mesh
 * drawn natively (gs::Gs::Native, GsNative) can carry the material the game's
 * state means - the image from the game's memory, how it is sampled, blended,
 * tested - instead of taking the GS's registers at that point of the stream.
 * What stays the GS's while packets draw beside it: the target, the scissor,
 * the depth buffer's place.
 */

#include <functional>
#include <cstdint>
#include <cstdlib>
#include <memory>
#include <vector>

#include "ps2host/texture_pack.h"

namespace ps2host::scene {

/* An image as it is sampled: RGBA (alpha as the GS has it: 0x80 is 1.0), its
   levels one below another at the left edge (level n below level n-1: the
   renderer's layout, gs.frag's Texel). Named by its contents: the same key,
   the same pixels, for good. */
struct Image {
    std::uint64_t key = 0;          // not 0
    std::uint32_t width = 0, height = 0, levels = 1;
    std::vector<std::uint32_t> rgba;        // width x (the levels' heights in all)
    bool moving = false;            // a movie's: one of a row of pictures, each drawn for a moment and then the next (kMoving)
    bool own_size = false;          // laid over the material's 2^n x 2^m texels whatever its own size (finer than they)
    /* Its name in a texture pack (texture_pack.h: NameOf(GameImage)), if the port made one: drawn as the pack's
       replacement, where it has one. Images of the same pixels with two names need two keys. bits 0: none. */
    texture_pack::Name pack;
    /* The same picture with more texels (one level), drawn instead of it where a pack has none for it. */
    std::shared_ptr<const Image> finer;
    /* Drawn with smaller levels made from it whatever the player's filter is (one level given, a figure's or a room's):
       a picture finer than the game's glitters without. */
    bool levelled = false;
    /* The surface's normals and shine, as a pack's _n file has them (texture_pack.h), with the `levels` it brings. Used by
       the own renderer where the light is worked out at each pixel. An image with another one needs another key. */
    std::shared_ptr<const Image> surface;
    std::uint8_t kind = 0;          // ...a figure's: 1 skin, 2 hair, lit as such (world.frag)
    std::uint64_t pixels = 0;       // the same for images of one picture under several keys (kinds): it is on the GPU once. 0: `key`
};
/* Whether images should have their pack names: a pack is there, on or off, or something else to replace them. */
bool ImagesWantNames();
/* `image`'s name made from the game's own bytes, if ImagesWantNames - after its key, before PutImage: the key gets the
   bytes' too, as a pack names the bytes and not the pixels. (Its palette as the game stores it: `palette`, or null.)
   An image it cannot name keeps bits 0, and the game's own look. */
void NameImage(Image* image, const texture_pack::GameImage& game, const std::uint8_t* palette, std::size_t palette_bytes);
/* How many of a moving picture's last images are kept, here and by the
   renderer: a list drawn again between two steps names one of the last few.
   One the renderer has not come to yet is kept whatever its age (a first
   start's shaders hold the renderer up for longer than any count of them),
   up to kMovingMost: then the game waits for the renderer. */
constexpr std::uint32_t kMoving = 16, kMovingDrawn = 4, kMovingMost = 96;
/* The renderer has come to this moving image: those before it are done with. */
void MovingDrawn(std::uint64_t key);
/* The image known to the renderer from now on. Any thread. Kept while anything
   else holds it, and after that until images nothing else holds take more
   than 128 MB. */
void PutImage(std::shared_ptr<const Image> image);
std::shared_ptr<const Image> FindImage(std::uint64_t key);

/* A draw's material: the last words of a room's or a character's mesh's
   payload with flag kPayloadMaterial. The fields that select a fixed function of the GS's are
   in its registers' form, as the renderer's pipelines are made from them. */
struct Material {
    std::uint64_t image = 0;        // Image::key
    std::uint64_t sampler = 0;      // TEX1: the filters, the levels, L and K
    std::uint64_t wrap = 0;         // CLAMP: repeat, clamp or a region, each way
    std::uint64_t blend = 0;        // ALPHA: (A - B) * C + D, FIX
    std::uint64_t test = 0;         // TEST: the alpha test, the depth test
    std::uint32_t fog_colour = 0;   // R, G, B in bytes 0-2
    std::uint32_t depth_write = 0;  // bit 0; from bit 8 on (SoftMaterial): it fades over so much before the scene behind it; from bit 24 on (NearMaterial): and before the eye
    std::uint32_t log2_width = 0, log2_height = 0;
};
/* A picture standing in the scene (smoke, a flame): gone where it meets what stands behind it, all there `distance` before
   that, in the scene's own units (to a quarter, up to 16383) - if the scene's depth was saved for it in this picture
   (GsEffectId::kSceneDepth, before it), else drawn as it is. */
constexpr std::uint32_t kSoftShift = 8;
inline void SoftMaterial(Material* m, float distance) {
    const float quarters = distance * 4.0f;
    const std::uint32_t q = quarters >= 65535.0f ? 65535u : quarters >= 1.0f ? std::uint32_t(quarters) : 0u;
    m->depth_write = (m->depth_write & 0xFF0000FFu) | q << kSoftShift;
}
/* A sheet of haze or light the camera may go through: gone at the eye, all there from `distance` before it on (in the
   scene's units, to four of them, up to 1020). The scene renderer's draws only. */
constexpr std::uint32_t kNearShift = 24;
inline void NearMaterial(Material* m, float distance) {
    const float fours = distance / 4.0f;
    const std::uint32_t q = fours >= 255.0f ? 255u : fours >= 1.0f ? std::uint32_t(fours) : 0u;
    m->depth_write = (m->depth_write & 0x00FFFFFFu) | q << kNearShift;
}
/* Bits 24-31 of a payload's flags: a model's kind, for the renderer's census alone (render_census.h; 0 without it). */
inline std::uint32_t PayloadPart(std::uint32_t kind) {
    static const bool census = [] { const char* e = std::getenv("PS2HOST_RENDER_CENSUS"); return e && *e && *e != '0'; }();
    return census ? kind << 24 : 0;
}
constexpr std::uint32_t kPayloadMaterial = 0x400;
/* With the characters' flag (0x100): the mesh is uploaded with triangles of
   its own - the upload is {quadwords, indices, the quadwords, the indices} -
   and a draw with no indices draws those. */
constexpr std::uint32_t kPayloadMeshIndices = 0x2000;      // (0x800, 0x1000: the 2D packets')
/* Triangles made by the port itself (a clipper's), with a material, in their
   place among the meshes: [0] the flags, [3-4] PRIM, [5] the vertices' count
   (three a triangle), then each vertex as a packet has it, 12 words - STQ,
   RGBAQ, XYZF2 - and the material last. */
constexpr std::uint32_t kPayloadTriangles = 0x4000;
constexpr std::uint32_t kTrianglesHead = 6;
constexpr std::uint32_t kMaterialWords = sizeof(Material) / 4;
static_assert(sizeof(Material) == 56);

/* A character's mesh's triangles judged on the GPU by its program's rules (gs_mesh_judge.glsl), none chosen on the CPU:
   each place of its strips drawn that has no vertex out of the guard band and - kPayloadJudgedMore - is not turned away.
   No indices in the payload. */
constexpr std::uint32_t kPayloadJudged = 0x80000, kPayloadJudgedMore = 0x100000;
/* A room's draw with its own indices, some of them triangles across the guard band that the GPU clips (gs_mesh.vert's
   Clipped): kClippedIndex + kClippedCorners * the triangle's first vertex in the mesh + the corner, three a triangle of
   the fan left of it. */
constexpr std::uint32_t kPayloadClipped = 0x200000;
/* A room's draw that throws a shadow (ps2gpu::scene::Draw::casts), as a figure does: how much, a float in the first word after
   the header's 124; below 0: as much, but it is out of the picture itself, and no more of it is drawn. (The own renderer's
   alone.) */
constexpr std::uint32_t kPayloadCasts = 0x10;
constexpr std::uint32_t kPayloadCastsAt = 5 + 124;
constexpr std::uint32_t kClippedIndex = 1u << 22, kClippedCorners = 21;
/* A room's mesh with a place in its room's light map (ps2gpu::scene::RoomLight): this in the last word of its first (empty) vertex, and in
   every other vertex's last word where it is, scene::Vertex::light's two numbers. */
constexpr std::uint32_t kInLightMap = 0x4C495445u;
/* A draw of either the renderer cannot make so (gpu_bridge.cpp's declined): the payloads the port would have sent, their
   triangles chosen on the CPU - `quads` the mesh's vertices - each given to `send`. The GS's thread. */
using JudgedOnCpu = void (*)(const std::uint32_t* words, std::uint32_t count, const std::vector<std::uint32_t>& quads,
                             const std::function<void(const std::uint32_t*, std::uint32_t)>& send);
extern JudgedOnCpu g_judged_on_cpu;

/* Whether a texture pack (or a port's replacements) could replace an image:
   then the GS's textures, by their names, are the ones to draw. */
bool ImagesReplaced();

}  // namespace ps2host::scene
