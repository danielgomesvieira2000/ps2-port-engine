/*
 * The GS on the GPU (engine/docs/GPU.md, stage two): primitives the host's GS
 * model has assembled, drawn with Vulkan into render targets that stand for
 * regions of the GS's local memory.
 *
 * Drawn so far: triangles - flat or Gouraud, scissored - textured or not, with
 * the GS's four texture functions, its alpha test, its blending and its depth
 * test, into 32-bit targets at the native resolution, which read back for
 * testing against the software GS (engine/host/src/gs_draw.cpp). Textures arrive decoded: the host
 * reads them out of local memory (swizzle, CLUT, TEXA) into RGBA and names
 * them with a key of its choosing. Depth is a 32-bit float buffer holding
 * Z / 2^32. The destination alpha test, fog and FBMSK are next.
 *
 * Colours are in the GS's terms throughout: 0-255 per channel, with 0x80 as
 * 1.0 where the GS multiplies (vertex colour against texture, alpha as a blend
 * factor).
 *
 * Gpu is the device without a window (tests, off-screen work); a Display's
 * device can stand in for it later.
 */

#ifndef PS2GPU_GS_RENDERER_H
#define PS2GPU_GS_RENDERER_H

#include "ps2gpu/scene.h"

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace ps2gpu {

/* Told each time the CPU waited for the GPU (a command buffer's slot to come
   back): why, and from when to when (steady clock, nanoseconds) - for the
   host's profiler (PS2HOST_PROFILE). On the waiting thread. */
using GpuWaitObserver = void (*)(const char* why, std::uint64_t from_ns, std::uint64_t to_ns);
void SetGpuWaitObserver(GpuWaitObserver observer);
/* The native mesh draws' enhancements (PC SETTINGS' GRAPHICS; gs_mesh_enhanced.glsl), bits: kMeshLitPixels the
   microprograms' lights per pixel, kMeshPrecise their places not rounded to the GS's sixteenths. 0, the
   default: the GS's picture to the pixel. Any thread: what a game's native program reads as it makes a draw
   (ps2host::NativeEnhancements), and writes into its header for the renderer - the draw made and drawn alike. */
constexpr std::uint32_t kMeshLitPixels = 1, kMeshPrecise = 2;
/* ANTI-ALIASING's MSAA: the samples a pixel of a game's frame buffers is drawn with (1: none, the default; 2, 4,
   8 - at most the device's). Each large target drawn in 3D gets a multisampled copy its passes draw into and
   resolve from (gs_renderer.cpp's twins); draws reading their own target, DATE's, draw single-sampled. Any
   thread; the renderer takes it at its next frame. */
void SetGpuMsaa(std::uint32_t samples);
std::uint32_t GpuMsaa();
/* The port narrows the game's 2D on a wider picture: a sprite with more texels across than GS pixels keeps all of them
   where the target is drawn larger, not only those the GS's own pixels would read. Off, the default: as the GS. Any thread. */
void SetGpuWholeSprites(bool on);
bool GpuWholeSprites();
/* Drawn larger (an internal resolution): a vertex on the target's top or left edge reaches half a pixel out
   (gs.vert's edge), so the larger picture's first row and column are drawn by what starts at 0 - a whole-screen
   overlay (Outbreak's fades) - on by default. It stretches a primitive touching the edge by that half pixel,
   its texture with it: a game that draws its last picture back over itself each frame (Burnout 3's blur and
   glow) sees that grow; such a game turns it off (its pictures as at its own recordings). Any thread. */
void SetGpuEdgeReach(bool on);
bool GpuEdgeReach();
void SetMeshEnhancements(std::uint32_t bits);
std::uint32_t MeshEnhancements();
/* Called on the renderer's own thread (a threaded renderer's) as it starts:
   the host's profiler sampling it (--sample-renderer). */
void SetRendererThreadStart(void (*start)());

/* A GPU device the GS renderer draws with: a Vulkan instance and device with
   one graphics queue (Vulkan 1.3, or 1.2 with its extensions), or a Direct3D
   11 device (a D3D11 display's). Opaque; CreateGpu makes a Vulkan one,
   headless. */
class Gpu {
public:
    enum class Api { kVulkan, kD3D11 };
    virtual ~Gpu() = default;
    virtual std::string Describe() const = 0;
    virtual Api api() const { return Api::kVulkan; }
};
std::unique_ptr<Gpu> CreateGpu(std::string* error);
/* A Direct3D 11 device, headless (Windows; the renderer's tests): null, with
   `error`, where there is none. */
std::unique_ptr<Gpu> CreateD3D11Gpu(std::string* error);
/* From here on Direct3D 11's devices are Windows' own on the processor (its "Basic Render Driver"): slow, and there on every
   PC (d3d11_gpu.cpp). For one without a graphics card that will do. */
void SetD3D11OnProcessor(bool on);
bool D3D11OnProcessor();

/* A vertex as the GS has it after XYOFFSET: position in pixels (the GS samples
   at whole pixel coordinates), colour 0-255, and the texture coordinate as
   S/Q, T/Q over the texture's size (with UV, the host passes u / 16 / width,
   v / 16 / height and q = 1). */
struct GsVertex {
    float x, y;
    std::uint32_t z;
    std::uint8_t r, g, b, a;
    float s, t, q;
    std::uint8_t fog = 0xFF;            /* F: 255 keeps the colour, 0 is all FOGCOL */
};

/* TEX0.TFX: how the texel and the vertex colour combine. */
enum class TextureFunction : std::uint32_t { Modulate = 0, Decal = 1, Highlight = 2, Highlight2 = 3 };

/* ALPHA's operands: Cv = (A - B) * C / 128 + D. */
enum class BlendColour : std::uint32_t { Source = 0, Dest = 1, Zero = 2 };
enum class BlendAlpha : std::uint32_t { Source = 0, Dest = 1, Fix = 2 };

/* The state a batch of triangles is drawn with. */
struct GsDrawState {
    std::uint32_t fbp = 0, fbw = 1, psm = 0;            /* FRAME: the target */
    std::uint32_t fbmsk = 0;                             /* FRAME.FBMSK: bits not written */
    std::uint32_t width = 640, height = 448;            /* how much of it to make */
    std::int32_t scissor_x0 = 0, scissor_y0 = 0, scissor_x1 = 639, scissor_y1 = 447;   /* inclusive */
    bool gouraud = true;                                 /* else the last vertex's colour */
    /* A sprite (PRIM 6): on a target drawn larger, sampled where the GS
       samples - at its pixel's centre - not between (a 2D blit's strips met
       at seams of texels from beyond them). */
    bool sprite = false;
    /* A sprite (PRIM 6) at any internal resolution: what blends by the
       destination's alpha in the shader (ShaderBlend). */
    bool sprite_prim = false;

    /* Texturing (PRIM.TME): a texture uploaded under this key. */
    bool textured = false;
    std::uint64_t texture = 0;
    TextureFunction tfx = TextureFunction::Modulate;
    bool tcc = true;                                     /* TEX0.TCC: the texel's alpha counts */
    bool bilinear = false;                               /* TEX1: the four texels around */
    /* TEX1's mipmapping, per pixel (0: none - `bilinear` throughout): bit 1
       set, MXL in bits 2-4, MMIN 5-7, MMAG 8, LCM 9, L 10-11, K 16-27 (as
       TEX1 has them). A texture decoded with MXL + 1 levels holds levels 1
       and on below level 0 (GsTextureDecode). */
    std::uint32_t mip = 0;
    /* CLAMP: WMS/WMT 0 REPEAT, 1 CLAMP, 2 REGION_CLAMP (to MIN..MAX), 3
       REGION_REPEAT (MIN is a mask, MAX ORed in). */
    std::uint32_t wms = 0, wmt = 0, minu = 0, maxu = 0, minv = 0, maxv = 0;
    std::uint32_t tw = 0, th = 0;                        /* TEX0's size (0: the texture's own) */
    /* ...or a target sampled as the texture (render to texture): TEX0's TBP is
       the target's FBP * 32 and TBW its FBW. 24- and 16-bit texture formats
       read it as the GS would - TEXA's alpha, 16-bit colour to 5 bits. */
    bool texture_target = false;
    std::uint32_t tex_fbp = 0, tex_fbw = 0, tex_target_psm = 0;
    std::uint32_t tex_format = 0;                        /* 0 32-bit, 1 24-bit, 2 16-bit, 4 PSMT8H through the CLUT */
    std::uint32_t ta0 = 0, ta1 = 0x80;                   /* TEXA */
    bool aem = false;

    /* The alpha test (TEST.ATE, ATST, AREF, AFAIL). What a failing pixel
       writes: AFAIL 0 KEEP nothing, 1 FB_ONLY its colour (not depth), 2
       ZB_ONLY its depth (not colour), 3 RGB_ONLY its colour without alpha
       (not depth) - drawn as a second pass over the failing pixels. */
    bool alpha_test = false;
    std::uint32_t atst = 1, aref = 0, afail = 0;         /* ATST 1 is ALWAYS */

    /* The destination alpha test (TEST.DATE, DATM): a pixel is drawn only
       where the target's alpha bit (its alpha's top bit) equals DATM. */
    bool date = false;
    std::uint32_t datm = 0;

    /* Blending (PRIM.ABE) with ALPHA's operands and FIX. */
    bool blend = false;
    BlendColour a = BlendColour::Source, b = BlendColour::Dest, d = BlendColour::Dest;
    BlendAlpha c = BlendAlpha::Source;
    std::uint32_t fix = 0x80;
    bool pabe = false;                                   /* PABE: blend only where As >= 0x80 */

    /* Fog (PRIM.FGE): C = (F * C + (255 - F) * FOGCOL) / 256, colour only. */
    bool fog = false;
    std::uint32_t fogcol = 0;                            /* FOGCOL: R, G, B in bytes 0-2 */

    /* Depth (ZBUF, TEST.ZTE/ZTST): a depth buffer named by ZBP, as large as
       the target. ZTST 0 NEVER, 1 ALWAYS, 2 GEQUAL, 3 GREATER - the GS keeps
       the larger Z. Without `depth` nothing is tested or written. */
    bool depth = false;
    std::uint32_t zbp = 0, ztst = 1;
    bool depth_write = true;                             /* !ZBUF.ZMSK */

    /* A game's tag on the draw (the bridge's SetGpuDrawTag, by the texture
       it samples): bit 0 a car's paint sampling a sphere map, its colour
       scaled by a Fresnel term from the texel's place in the map (gs.frag);
       bit 1 mipmapped textures filtered as a modern GPU does (SampleModern,
       up to 1 << bits 8-10 taps along the footprint: 1 trilinear); bit 2 a
       soft particle, faded near the scene's depth (kSceneDepth) - over bits
       16-31 quarters of a unit of its distance, 0: over Burnout 3's metres;
       bits 11-12
       the player's filter forced (1 nearest, 2 bilinear, 3 trilinear or
       anisotropic), which a texture pack's replacement follows too. */
    std::uint32_t tag = 0;
    /* A scene's draw: it fades within this distance of the eye (scene.h, Material); 0: it does not. */
    float near_fade = 0.0f;
    /* Who draws it (render_census.h; 0 but for a census): nothing is drawn by it, no batch ended. */
    std::uint32_t part = 0;
};

/* A texture in GS local memory, and how its texels expand: TEX0's TBP0 (in
   blocks), TBW, PSM and size, CLAMP's modes and region, TEXA, CSA, and the
   CLUT as the GS model holds it (256 RGBA entries; palettized formats). */
struct GsTextureDecode {
    std::uint32_t tbp = 0, tbw = 1, psm = 0, tw = 1, th = 1;
    std::uint32_t wms = 0, wmt = 0, minu = 0, maxu = 0, minv = 0, maxv = 0;
    std::uint32_t texa_lo = 0;      // TA0, and AEM at bit 15
    std::uint32_t ta1 = 0, csa = 0;
    /* Mipmap levels (1-7): level n, TW-n by TH-n from level_tbp[n] and
       level_tbw[n] (MIPTBP1/2), goes below level n-1 in the same image, at
       its left edge - the image tw wide, as tall as all of them. */
    std::uint32_t levels = 1;
    std::uint32_t level_tbp[7] = {}, level_tbw[7] = {};
    /* A texture with no levels of its own (levels 1): this many made from
       level 0 (2-7; mipgen.comp - each the four texels above it averaged), in
       the same layout, where the renderer can (MakesTextureLevels). */
    std::uint32_t auto_levels = 1;
    /* The CLUT as the GS model holds it, or null: the CLUT the GPU holds
       (ClutFromMemory, ClutRows) at this point of what is recorded. */
    const std::uint32_t* clut = nullptr;
};

/* A CLUT load (TEX0's CLD) from GS local memory, as the host's GS model does
   one: CBP (blocks), CPSM, CSA, an 8-bit texture's 256 entries or a 4-bit
   one's 16, 16-bit entries expanded by TEXA (TA0 and AEM at bit 15, TA1). */
struct GsClutLoad {
    std::uint32_t cbp = 0, cpsm = 0, csa = 0;
    bool eight = true;
    std::uint32_t texa_lo = 0, ta1 = 0;
};

/* A channel shuffle: a sprite drawn into a 16-bit view (VIEW_PSM) of a
   32-bit colour target, its texels a 16-bit view (TEX_PSM, Z16 or Z16S) of a
   depth buffer, copied 1:1 (the texel the pixel plus (du, dv)) - each 16-bit
   pixel a half of a 32-bit word (Burnout 3's fog: the depth's bits 8-15 into
   the picture's alpha). ChannelShuffle does it on the 32-bit target itself,
   as the GS would through memory: the bits WRITE16 of each 16-bit pixel the
   sprite covers (FRAME's mask), from its texel as the GS expands it (TEXA,
   AEM; FBA sets the alpha bit). The target and the depth buffer are named as
   they were made (FBP, FBW, CT32; ZBP and the size it was made at); the view
   can start further into the target (VIEW_FBP: Burnout 3's player 2, 224
   rows down), the texture further into the depth buffer (TBP). */
struct GsShuffle {
    std::uint32_t fbp = 0, fbw = 1, view_fbp = 0, view_psm = 0;
    std::int32_t x0 = 0, y0 = 0, x1 = 0, y1 = 0;        /* the sprite in the view, ends exclusive */
    std::int32_t du = 0, dv = 0;
    std::uint32_t tbp = 0, tbw = 1, tex_psm = 0;        /* TEX0: TBP in blocks */
    std::uint32_t zbp = 0, zwidth = 0, zheight = 0;
    std::uint32_t write16 = 0;
    std::uint32_t ta0 = 0, ta1 = 0x80;
    bool aem = false, fba = false;
};

/* An effect of the PC's run on a target and its depth buffer at a point of
   the GS stream (gs.h's on_effect: a game's port writes it into its own
   packets): ambient occlusion, a speed blur, a glow, a grade - drawn at the
   internal resolution, before what the game draws after it (its HUD). */
enum class GsEffectId : std::uint32_t {
    kTint = 0xF0,       /* a test: the rectangle's colour times params[0..2] */
    kOcclusion = 1,     /* ambient occlusion and sun shadows, from the depth */
    kMotionBlur = 2,    /* a camera's motion blur, from the depth */
    kBloom = 3,         /* a glow of the bright parts */
    kGrade = 4,         /* tone and colour */
    kSceneDepth = 5,    /* the scene's depth saved, for soft particles drawn after (tag bit 2) */
    kDepthOfField = 6,  /* a camera's depth of field, focused on the view's middle */
    kReflections = 7,   /* screen-space reflections on what faces up, from the depth */
    kShadows = 8,       /* the shadows of the figures the own renderer drew (src/scene_shadows.h): params[0] their strength; params[2]
                           not 0: none yet, the scene whose figures they are begins; params[3] the
                           time, seconds going round at 4096 (0: the real one) */
    kLamps = 9,         /* what is drawn from here on stands in the light of scene::RoomLight number params[0] (0: no more);
                           params[4] to [12] the camera, as kShadows has it */
    kGroundFog = 10,    /* a layer of fog over a floor, from the depth: params[0..3] the depth's mapping and the window, as kOcclusion's;
                           [4..12] the camera in the world, as kShadows'; [13] how much 100 units of it hide at the floor, [14] the
                           floor's height, [15] the layer's; [16] the time, seconds; [17..19] its colour, [20] a light of its own;
                           [21] 1 fine, 0 at a quarter of the view's pixels each way, with fewer looks */
    kBeams = 11,        /* the air lit under the lamps of scene::RoomLight number params[0] that have a beam: [4..12] the camera, as kLamps';
                           [13..16] the depth's mapping and the window; [21] as kGroundFog's */
    kFlares = 12,       /* a lens's flares of lamps: one effect a lamp, params[21] its number from 0 (nothing is drawn yet), then one with -1.
                           [0..3] the depth's mapping and the window; [4], [5] where the lamp is (-1 to 1, down), [6] how far away, [7] how
                           large; [8..10] its light, [11] its glow's size, [12], [13] its streak's length and angle, [14] a star's rays,
                           [15] the rings, [16] half of a tube's length as it is seen; sizes in halves of the view's height */
    kSceneBlur = 13,    /* a camera's blur of what moves, the scene's figures by their bones (src/scene_motion.h). params[0] is 0: none yet,
                           the scene whose figures they are begins ([4..12] the camera, as kShadows'). Else [0..3] the depth's mapping and the
                           window; [4..15] a place the camera sees now, to where it was from it in the last picture; [16] how much of the
                           movement counts (0: this picture is only remembered), [17] the most of it, a share of the view's height; [19]
                           whose view (0 to 4), [20] not 0: figures go as one piece, [21] not 0: nothing of the last picture counts */
    kFogWake = 14,      /* who has walked through the next kGroundFog (nothing is drawn yet): up to five places, [4n..4n+3] each its x and z
                           on the floor, how much of the fog is gone there (0 to 1) and how far what is left is carried round it (its
                           sign the way); [20] how many; [21] not 0: the first of them, those before forgotten. None farther from the
                           camera than 1000 units along x or z */
};
struct GsEffect {
    GsEffectId id = GsEffectId::kTint;
    std::uint32_t flags = 0;                            /* the effect's own */
    std::uint32_t fbp = 0, fbw = 1, psm = 0;            /* the target as it was made */
    bool depth = false;                                 /* a depth buffer, as it was made: */
    std::uint32_t zbp = 0, zwidth = 0, zheight = 0;
    std::int32_t x0 = 0, y0 = 0, x1 = 0, y1 = 0;        /* the view in the target (GS pixels, ends exclusive) */
    float params[22] = {};                              /* the effect's own */
};

class GsRenderer {
public:
    virtual ~GsRenderer() = default;
    /* The internal resolution: targets and depth buffers drawn `scale` times
       as large each way (1-4); textures, memory and everything read back
       stay in GS pixels. Changing it drops every target and depth buffer:
       what the GPU drew must be in local memory first; they come back from
       it. */
    virtual std::uint32_t Scale() const { return 1; }
    virtual void SetScale(std::uint32_t scale) { (void)scale; }
    /* Targets and depth buffers at FBP (ZBP) [fbp_begin, fbp_end), at most
       max_fbw pages wide, drawn at the internal resolution too - small ones
       otherwise stay at the PS2's (a game's reflection maps, sharper). An
       empty range none. Changing it drops every image, as SetScale. */
    virtual void SetScaleRule(std::uint32_t fbp_begin, std::uint32_t fbp_end, std::uint32_t max_fbw) {
        (void)fbp_begin, (void)fbp_end, (void)max_fbw;
    }
    /* The target at FBP in a size of its own, not the internal resolution's: its first gs_width by gs_height GS pixels are
       width by height pixels (any ratio, a different one each way), and so is the depth buffer drawn with it. A part of
       the window drawn so is shown pixel for pixel. What it held is gone, and so with another size; width 0: as the others
       again. Its image is not brought from memory as the others are when it is new: it begins black. */
    virtual void SetTargetPixels(std::uint32_t fbp, std::uint32_t gs_width, std::uint32_t gs_height, std::uint32_t width,
                                 std::uint32_t height) {
        (void)fbp, (void)gs_width, (void)gs_height, (void)width, (void)height;
    }
    /* One target's pixels, width by height of them from its corner, put into another at (x, y), both in the images' own
       pixels: nothing scaled, nothing filtered. */
    struct TargetCopy {
        std::uint32_t from_fbp = 0, from_fbw = 0, from_psm = 0, to_fbp = 0, to_fbw = 0, to_psm = 0;
        std::uint32_t x = 0, y = 0, width = 0, height = 0;
    };
    virtual void CopyTarget(const TargetCopy& copy) { (void)copy; }
    /* A picture's world at fewer pixels than its 2D: from BeginWorld on what is drawn into the target at FBP - and the depth
       buffer with it - is in an image of its own, its first gs_width by gs_height GS pixels width by height of it; EndWorld
       puts that over the target, stretched to the target's own pixels (a cubic kept within its neighbours: no softer than it
       must be, no rings), and what follows is drawn there. Nothing happens where it would be no smaller. `sharpness`: the
       cubic's (0.5 Catmull and Rom's, more is sharper), 0 plain bilinear. */
    struct World {
        std::uint32_t fbp = 0, fbw = 0, psm = 0, target_width = 0, target_height = 0;      // (the target as it was made)
        std::uint32_t gs_width = 0, gs_height = 0, width = 0, height = 0;
        std::uint32_t zbp = 0;                  // (the depth buffer drawn with: the target's own is empty after EndWorld)
        float sharpness = 0.5f;
    };
    virtual void BeginWorld(const World& world) { (void)world; }
    virtual void EndWorld() {}
    /* How fast this GPU is: the nanoseconds it takes for a pixel of a fixed piece of work (EndWorld's stretching, 1920 by 1080
       pixels of it several times over). Waits for the GPU, some milliseconds on a weak one; 0 where it keeps no time. */
    virtual double MeasurePixel() { return 0; }
    /* A texture, RGBA in memory (alpha as the GS has it, 0x80 is 1.0), rows
       top-down. Replaces what the key named. */
    virtual void UploadTexture(std::uint64_t key, const std::uint32_t* pixels, std::uint32_t width,
                               std::uint32_t height) = 0;
    /* A texture's own levels, one after another in `data` (each half the one before): for the own renderer's
       scene::Filter::kTaps. Gone with the texture. */
    virtual void UploadTextureLevels(std::uint64_t key, std::uint32_t width, std::uint32_t height, std::uint32_t levels,
                                     const std::uint8_t* data, std::size_t bytes) {
        (void)key, (void)width, (void)height, (void)levels, (void)data, (void)bytes;
    }
    /* A texture pack's replacement: an image of its own under `id`, shared by
       every texture it replaces. `format` 0 RGBA8 (alpha as the GS's: 0x80
       is 1.0), 1-4 BC1, BC2, BC3, BC7 as a DDS stores them; `levels` (mipmap
       levels) largest first, one after another in `data`. False if the GPU
       cannot take it (block compression it lacks). Replacements the draws
       have not used for a while go when they take more than a budget of
       GPU memory: HasReplacement says whether one is still there. */
    virtual bool UploadReplacement(std::uint64_t id, std::uint32_t format, std::uint32_t width, std::uint32_t height,
                                   std::uint32_t levels, const std::uint8_t* data, std::size_t bytes) {
        (void)id, (void)format, (void)width, (void)height, (void)levels, (void)data, (void)bytes;
        return false;
    }
    virtual bool HasReplacement(std::uint64_t id) const { (void)id; return false; }
    /* The texture under `key` drawn as replacement `id`: finer than the GS's
       TW x TH (the draw's tw, th), sampled in its own texels at the same
       places. Until the key is uploaded or decoded again. */
    virtual void UseReplacement(std::uint64_t key, std::uint64_t id) { (void)key, (void)id; }
    /* Replacement `id`'s surface detail: replacement `material` (uploaded as any is - its RGB a normal in the
       texture's space, its alpha the shine: texture_pack.h), lighting a native mesh's pixels (gs.frag's
       LitShade) where the replacement is drawn. 0: none. */
    virtual void UseMaterial(std::uint64_t id, std::uint64_t material) { (void)id, (void)material; }
    /* The same for a texture that is no pack's: the one under `key` lit by replacement `id`'s normals and shine, by the
       own renderer (DrawScene) alone. `kind`: 1 a figure's skin, 2 its hair (world.frag), 0 neither.
       Until the key is released. */
    virtual void UseSurface(std::uint64_t key, std::uint64_t id, std::uint8_t kind) { (void)key, (void)id, (void)kind; }
    /* Whether block-compressed replacements can be uploaded as they are. */
    virtual bool BlockCompression() const { return false; }
#if !PS2HOST_NATIVE_ONLY
    /* A depth buffer's contents, one Z per pixel, rows top-down: what local
       memory holds there (the GS's Z, unsigned). */
    virtual void UploadDepth(std::uint32_t zbp, std::uint32_t width, std::uint32_t height,
                             const std::uint32_t* z) = 0;
    /* A target's contents from local memory, RGBA rows top-down (made, at
       this size, if there was none). */
    virtual void UploadTarget(std::uint32_t fbp, std::uint32_t fbw, std::uint32_t psm, const std::uint32_t* pixels,
                              std::uint32_t width, std::uint32_t height) = 0;
#endif
    /* Forgets a texture (after what is recorded has used it). */
    virtual void ReleaseTexture(std::uint64_t key) = 0;
    /* Whether a target exists for (FBP, FBW, PSM) - what a draw can sample. */
    virtual bool HasTarget(std::uint32_t fbp, std::uint32_t fbw, std::uint32_t psm) const = 0;
#if !PS2HOST_NATIVE_ONLY
    /* Triangles, three vertices each, in GS order. */
    virtual void DrawTriangles(const GsDrawState& state, const GsVertex* vertices, std::size_t count) = 0;
    /* The same, where the caller knows `state` is the last DrawTriangles'
       (or DrawTrianglesAgain's) but for `gouraud`: a renderer that compares
       each draw's state with the last may take less care. */
    virtual void DrawTrianglesAgain(const GsDrawState& state, const GsVertex* vertices, std::size_t count) {
        DrawTriangles(state, vertices, count);
    }
    /* `prims` primitives of `per` vertices each (3, or a sprite's 6), one
       after another in one state: as DrawTriangles for each, in order - a
       renderer may take them at once where nothing it does looks at them a
       primitive at a time. */
    virtual void DrawTriangleRun(const GsDrawState& state, const GsVertex* vertices, std::size_t per,
                                 std::size_t prims) {
        for (std::size_t i = 0; i < prims; ++i) DrawTriangles(state, vertices + i * per, per);
    }
    /* Native microprograms' meshes (docs/NATIVE_RENDERER.md, the GPU's way):
       the game's own vertices kept on the GPU and drawn through a vertex
       program (gs_mesh.vert: Outbreak's room) with, each draw, the header the
       microprogram would have been given. Whether this renderer draws them: */
    virtual bool DrawsMeshes() const { return false; }
    /* Whether a decode's auto_levels are made (GsTextureDecode). */
    virtual bool MakesTextureLevels() const { return false; }
#endif
    /* How many bytes of textures the bridge's cache may keep on the GPU (TextureFromMemory's images): a share
       of the device's own memory - past it, the least recently drawn go. */
    virtual std::uint64_t TextureBudget() const { return std::uint64_t(512) << 20; }
#if !PS2HOST_NATIVE_ONLY
    /* ...and their enhanced draws (gs_mesh_enhanced.glsl: the device's clip distances) - a header whose ext asks
       for them (its y, the enhancements the game made it for) drawn so. */
    virtual bool DrawsEnhancedMeshes() const { return false; }
    /* Whether a mesh in `state` draws as its triangles one by one would: not
       where each must see the one before it (a draw sampling its own target,
       blending in the shader, an alpha test's two passes) - a mesh is one batch. */
    virtual bool MeshDrawable(const GsDrawState& state) const { (void)state; return false; }
    /* A mesh under `key` (again: replaced): `quads` its vertices, 16 bytes a
       quadword, four a vertex (gs_mesh.vert's); `indices` its triangles,
       three each, into them. */
    virtual void UploadMesh(std::uint64_t key, const void* quads, std::size_t quad_count,
                            const std::uint32_t* indices, std::size_t index_count) {
        (void)key, (void)quads, (void)quad_count, (void)indices, (void)index_count;
    }
    virtual void ReleaseMesh(std::uint64_t key) { (void)key; }
#endif
    /* The own renderer beside this one (scene.h; src/scene_renderer.h), drawing into the same picture in turn with
       everything else: a draw in its terms, `state` saying only where this renderer keeps the picture, the depth and
       the image (its filter too: scene::Filter::kGame and the state's tag make the one drawn with). Its meshes are its
       own. StartScene: false where it cannot be; asked once, before the first. */
    virtual bool StartScene() { return false; }
    virtual void UploadSceneMesh(std::uint64_t key, const scene::Vertex* vertices, std::size_t count, const std::uint32_t* indices,
                                 std::size_t index_count) {
        (void)key, (void)vertices, (void)count, (void)indices, (void)index_count;
    }
    virtual void UploadSceneFigure(std::uint64_t key, const scene::FigureVertex* vertices, std::size_t count, const std::uint32_t* indices,
                                   std::size_t index_count) {
        (void)key, (void)vertices, (void)count, (void)indices, (void)index_count;
    }
    virtual void ReleaseSceneMesh(std::uint64_t key) { (void)key; }
    virtual void DrawScene(const GsDrawState& state, const scene::Draw& draw, const scene::Extra& extra) {
        (void)state, (void)draw, (void)extra;
    }
    /* A flat piece's triangles likewise (`vertices` as DrawTriangles takes them, `flat` how they are drawn). */
    virtual void DrawSceneFlat(const GsDrawState& state, const scene::Flat& flat, const GsVertex* vertices, std::size_t count) {
        (void)state, (void)flat, (void)vertices, (void)count;
    }
    /* The headers of a native mesh's draw (gs_mesh.vert's Header: VU1 data rows 0-23, vf11-vf17, XYOFFSET), in floats, and
       the draw as a renderer is given it. */
    static constexpr std::size_t kMeshHeaderFloats = 200;      // (rows 0-23, vf11-vf17, XYOFFSET, the kept vertices, ext)
    /* The headers' ext (gs_mesh_enhanced.glsl), twelve quadwords: the room's at kMeshHeaderFloats - 48, the
       characters' at kMeshCharactersExt (their matrices' rows after it). */
    static constexpr std::size_t kMeshRoomExt = 152, kMeshCharactersExt = 128;
    /* A mesh drawn by a program of its own - kMeshRoom gs_mesh.vert (a vertex
       four quadwords), kMeshCharacters gs_mesh_chars.vert (five) - its header
       `header_floats` floats (at most kMeshHeaderMost), its triangles this
       draw's `indices` (index_count; none: the mesh's own). */
    /* kMeshRenderWare gs_mesh_rw.vert: RenderWare's VU1 programs (Burnout 3's; gs_mesh_rw.glsl), its vertex
       a stride of the header's choosing. */
    enum MeshProgram : std::uint32_t { kMeshRoom = 0, kMeshCharacters = 1, kMeshRenderWare = 2 };
    static constexpr std::size_t kMeshHeaderMost = 4 * (44 + 1024);
    struct MeshCall {
        std::uint32_t program = kMeshRoom;
        const float* header = nullptr;
        std::size_t header_floats = 0;
        const std::uint32_t* indices = nullptr;
        std::size_t index_count = 0;
        /* The characters' alone: its triangles judged by the vertex shader (gs_mesh_judge.glsl; the header says by which
           rules): no indices, so many vertices for each place of the strips (3). 0: by the indices. */
        std::uint32_t judged = 0;
    };
#if !PS2HOST_NATIVE_ONLY
    /* The mesh's triangles drawn in `state`, in turn with DrawTriangles';
       `header` kMeshHeaderFloats floats (gs_mesh.vert's Header: VU1 data
       rows 0-23, vf11-vf17, XYOFFSET). */
    virtual void DrawMesh(const GsDrawState& state, std::uint64_t key, const float* header) {
        DrawMeshWith(state, key, MeshCall{kMeshRoom, header, kMeshHeaderFloats, nullptr, 0});
    }
    virtual void DrawMeshWith(const GsDrawState& state, std::uint64_t key, const MeshCall& call) {
        (void)state, (void)key, (void)call;
    }
#endif
    /* Runs what has been drawn. */
    virtual void Flush() = 0;
    /* Hands what has been recorded to the GPU without waiting for it (once a
       frame, say), so that the GPU draws while the CPU goes on rather than
       all at once when something next waits. */
    virtual void Kick() {}
#if !PS2HOST_NATIVE_ONLY
    /* GS local memory on the GPU: 4 MB, as the GS lays it out, which targets
       and depth buffers are swizzled into and out of without the CPU. Blocks
       are 256 bytes; [begin, end) in blocks. Nothing waits but MemoryRead. */
    /* The CPU's copy of blocks, into the GPU's. */
    virtual void MemoryWrite(std::uint32_t begin, std::uint32_t end, const std::uint8_t* bytes) = 0;
    /* The GPU's copy of blocks, into `bytes` (runs what is recorded, waits). */
    virtual void MemoryRead(std::uint32_t begin, std::uint32_t end, std::uint8_t* bytes) = 0;
    /* Words of the GPU's copy patched under masks - `count` of (word index,
       value, mask), the mask's bits set taken from the value - in turn with
       what is recorded, nothing waiting: part of a block written over what
       the GPU drew there, without bringing it back. */
    virtual void MemoryPatch(const std::uint32_t* words, std::size_t count) { (void)words, (void)count; }
    /* A target's rows [first_row, rows), columns [first_col, cols), into GPU
       memory at FBP as its PSM lays them out (CT32, CT24, CT16, CT16S); false
       if there is none. */
    virtual bool TargetToMemory(std::uint32_t fbp, std::uint32_t fbw, std::uint32_t psm, std::uint32_t cols,
                                std::uint32_t rows, std::uint32_t first_row = 0, std::uint32_t first_col = 0) = 0;
    /* A target, made at this size if there is none, loaded from GPU memory. */
    virtual void TargetFromMemory(std::uint32_t fbp, std::uint32_t fbw, std::uint32_t psm, std::uint32_t width,
                                  std::uint32_t height) = 0;
    /* The same for the depth buffer at ZBP of this size, laid out by ZPSM
       (Z32, Z24, Z16, Z16S) FBW pages wide. */
    virtual bool DepthToMemory(std::uint32_t zbp, std::uint32_t width, std::uint32_t height, std::uint32_t fbw,
                               std::uint32_t zpsm, std::uint32_t cols, std::uint32_t rows,
                               std::uint32_t first_row = 0, std::uint32_t first_col = 0) = 0;
    virtual void DepthFromMemory(std::uint32_t zbp, std::uint32_t width, std::uint32_t height, std::uint32_t fbw,
                                 std::uint32_t zpsm) = 0;
    /* A texture decoded from GPU memory, as the host's software GS decodes
       one (GsTextureDecode); replaces what the key named. */
    virtual void TextureFromMemory(std::uint64_t key, const GsTextureDecode& decode) = 0;
    /* The GPU's CLUT - the 256 RGBA entries textures decoded on the GPU with
       no CLUT of their own read - loaded from GPU memory, in order with what
       is recorded: a CLUT the GPU drew never waits to come back. */
    virtual void ClutFromMemory(const GsClutLoad& load) = 0;
    /* Rows of the GPU's CLUT (16 entries each; bit r of `rows` for row r)
       from the host's copy, `clut` being all 256 entries. */
    virtual void ClutRows(const std::uint32_t* clut, std::uint32_t rows) = 0;
    /* GsShuffle, on the target's image (and nothing in memory): false when
       this renderer cannot, the draw then made as it is. */
    virtual bool CanShuffle() const { return false; }
    virtual void ChannelShuffle(const GsShuffle& shuffle) { (void)shuffle; }
#endif
    /* GsEffect, in turn with what is recorded; false when this renderer
       has none (the picture is then as the game drew it). */
    virtual bool CanRunEffects() const { return false; }
    virtual void RunEffect(const GsEffect& effect) { (void)effect; }
    /* A depth buffer's Z (the GS's, unsigned), rows top-down; false if there
       is none of that size. */
    virtual bool ReadDepth(std::uint32_t zbp, std::uint32_t width, std::uint32_t height,
                           std::vector<std::uint32_t>* z) = 0;
    /* A texture's texels, RGBA, rows top-down; false if there is none. */
    virtual bool ReadTexture(std::uint64_t key, std::vector<std::uint32_t>* pixels, std::uint32_t* width,
                             std::uint32_t* height) = 0;
    /* A target to show as it is on the GPU (Display::PresentImage): what has
       been drawn is handed to the GPU first, and the target's image (its
       64-bit handle), its layout (a VkImageLayout) and size are given; false
       if there is none or it has not been drawn. */
#if !PS2HOST_NATIVE_ONLY
    /* For the TargetFromMemory / TargetRowsFromMemory calls that follow: an
       image drawn larger (the internal resolution) keeps its own colour
       where memory differs from it in alpha alone - another view's write
       into its alpha (Burnout 3's depth into the frame's alpha, through a
       16-bit view) leaves the picture as fine as it was drawn, rather than
       as memory holds it (a GS pixel a square). Where the colour differs,
       memory's, as ever. */
    virtual void ReloadKeepsColour(bool keep) { (void)keep; }
    /* TargetFromMemory / DepthFromMemory for rows [first_row, first_row +
       rows) alone (the rest of the image as it is) - of a target, columns
       [first_col, end_col) of them. */
    virtual void TargetRowsFromMemory(std::uint32_t fbp, std::uint32_t fbw, std::uint32_t psm, std::uint32_t width,
                                      std::uint32_t height, std::uint32_t first_row, std::uint32_t rows,
                                      std::uint32_t first_col = 0, std::uint32_t end_col = ~0u) {
        (void)first_row, (void)rows, (void)first_col, (void)end_col;
        TargetFromMemory(fbp, fbw, psm, width, height);
    }
    virtual void DepthRowsFromMemory(std::uint32_t zbp, std::uint32_t width, std::uint32_t height, std::uint32_t fbw,
                                     std::uint32_t zpsm, std::uint32_t first_row, std::uint32_t rows) {
        (void)first_row, (void)rows;
        DepthFromMemory(zbp, width, height, fbw, zpsm);
    }
#endif
    virtual bool DisplayTarget(std::uint32_t fbp, std::uint32_t fbw, std::uint32_t psm, std::uint64_t* image,
                               int* layout, std::uint32_t* width, std::uint32_t* height) {
        (void)fbp, (void)fbw, (void)psm, (void)image, (void)layout, (void)width, (void)height;
        return false;
    }
    /* A target's pixels, RGBA in memory, rows top-down; false if there is none. */
    virtual bool ReadTarget(std::uint32_t fbp, std::uint32_t fbw, std::uint32_t psm,
                            std::vector<std::uint32_t>* pixels, std::uint32_t* width,
                            std::uint32_t* height) = 0;
    /* The same at the internal resolution, every pixel (a capture). */
    virtual bool ReadTargetFull(std::uint32_t fbp, std::uint32_t fbw, std::uint32_t psm,
                                std::vector<std::uint32_t>* pixels, std::uint32_t* width, std::uint32_t* height) {
        return ReadTarget(fbp, fbw, psm, pixels, width, height);
    }
    /* How light a target is, by a few of its rows across its upper `gs_rows`: copied in the target's turn, and `seen` told once the
       GPU has done it - the most of any colour there, and the mean, 0 to 255 -, nothing waited for. On the renderer's own
       thread. False: no such target. */
    virtual bool LookAtTarget(std::uint32_t fbp, std::uint32_t fbw, std::uint32_t psm, std::uint32_t gs_rows,
                              std::function<void(std::uint32_t most, float mean)> seen) {
        (void)fbp, (void)fbw, (void)psm, (void)gs_rows, (void)seen;
        return false;
    }
};
std::unique_ptr<GsRenderer> CreateGsRenderer(Gpu& gpu, std::string* error);
/* Where the renderer keeps what it learns between runs: a folder (the PC
   settings'), for its pipeline cache (gpu_pipeline_cache.bin) and the
   pipelines the game has drawn with (gpu_pipelines.txt) - made again at the
   start, from the cache, so none is built in the middle of a race. Set
   before CreateGsRenderer; "" (a scripted run) keeps nothing. */
void SetPipelineCacheDir(const std::string& dir);
#if !PS2HOST_NATIVE_ONLY
/* Pipelines a game is known to draw with (keys as gpu_pipelines.txt has
   them), made by the renderer's worker from the start as the last runs'
   are - a player's first run then makes none in the middle of a race. Keys
   of an older engine are only made in vain. Set before CreateGsRenderer. */
void SetPipelineHints(const std::uint32_t* keys, std::size_t count);
/* What this start draws with: the internal scale, native meshes enhanced or not, a texture pack (the hints' textured
   draws then with its textures too). The hints for it are made first and
   counted by PipelineWarmProgress; the rest after them, unwaited for. Set before CreateGsRenderer. */
void SetPipelineHintsFor(std::uint32_t scale, bool enhanced, bool replaced);
#endif
/* The start's pipelines (the last runs', the hints) being made: true while
   some are still to come, with how many are made of how many. */
bool PipelineWarmProgress(std::size_t* made, std::size_t* total);
/* The GPU's device lost (a submission, present or wait said VK_ERROR_DEVICE_LOST): the renderer on it draws
   nothing more, and the display's ResetDevice makes it again. LoseDevice: as if (a test's). */
bool DeviceLost();
void LoseDevice();
void DeviceMadeAgain();          // (a device of the renderer's own, without a display: made again by its owner)
/* `inner` on a thread of its own (threaded_renderer.cpp): what only hands
   work over is queued and made there in order; what answers or reads waits
   for the queue to empty first. One caller thread. */
std::unique_ptr<GsRenderer> MakeThreadedGsRenderer(std::unique_ptr<GsRenderer> inner);

/* How often the CPU has waited for the GPU to finish what was submitted, and
   for how long in all: "N submissions, S s waiting". */
std::string SubmitStats();
/* What went into the command buffers since the last call: barriers, layout
   transitions, compute dispatches, draws, rendering passes, feedback copies. */
std::string RendererCounters();
/* The GPU's time on the frames' command buffers, in all (nanoseconds; 0
   where the GPU keeps no time). */
std::uint64_t GpuBusyNanoseconds();
/* PS2HOST_GPU_PROFILE: the GPU's time since the last call, by what it did. */
std::string GpuProfileReport();
/* PS2HOST_GPU_REPORT=<from>-<to>[/<blanks a picture, 2>] (the bridge's): the GPU's time for a picture over those frames, by part with
   PS2HOST_GPU_PROFILE and PS2HOST_RENDER_CENSUS=time, pixels with PS2HOST_GPU_PIXELS, the display's own work, the targets.
   `begin`: counted from here on. The parts are timed at each draw, which slows a GPU: the whole is right without PROFILE. */
std::string GpuReport(double pictures, bool begin);

}  // namespace ps2gpu

#endif  /* PS2GPU_GS_RENDERER_H */
