/*
 * The GPU GS renderer (engine/gpu, engine/docs/GPU.md) driven by the host's GS
 * model, in one of two modes.
 *
 * --gpu-shadow: beside the software GS, and checked against it. Every
 * primitive the software GS draws is also handed to ps2gpu with the state it was
 * drawn with. Textures are decoded from the software GS's local memory (with
 * --gpu-shadow-rtt, a texture that is a GPU target is sampled from the target
 * instead); depth buffers start each frame as local memory has them. At the end
 * of each frame every target drawn into is read back and compared with local
 * memory, and the agreement is reported.
 *
 * --gpu: instead of the software GS. The GS model still takes every GIF packet,
 * register and image transfer, but draws nothing (Gs::rasterize false); the GPU
 * draws, and its images stand for regions of local memory.
 *
 * Local memory is kept twice: the GS model's, which the CPU reads and writes,
 * and a copy on the GPU (GsRenderer::Memory*), which images are swizzled into
 * and out of by a compute shader; per 256-byte block the bridge knows which
 * copy is current. Each GPU image (a target or depth buffer, with the blocks
 * it covers) knows whether the GPU has drawn what memory lacks (gpu_newer) or
 * memory has changed under it (stale). Before the CPU reads or writes local
 * memory - a transfer, a local copy, a CLUT load, a texture decoded, the
 * picture shown - the GPU images over it are swizzled into the GPU's copy and
 * the blocks the CPU lacks come back to it; after it is written, the images
 * there are stale and reload, from the GPU's copy once the CPU's writes have
 * gone over. A target drawn under another width or format than one it
 * overlaps (Burnout 3's reflection buffers, the race's blur passes in its
 * depth buffer's memory), or a depth buffer drawn into as colour, is
 * reconciled the same way - all of it on the GPU, waiting for nothing. An image stands for the
 * rows drawn into so far, not all the scissor allows: Burnout 3's depth buffer
 * starts where its frame buffer's 448 rows end, and a 512-row reach would have
 * each depth write make the frame stale. A texture that is a target is sampled
 * from the target itself. Other textures are decoded into a cache keyed by
 * their registers, TEXA and their CLUT, dropped when memory under them is
 * written or the GPU draws over them.
 *
 * Known difference: the GPU's blender rounds where the GS truncates, so a
 * blended pixel can be 1 brighter (invisible; in shadow runs, Burnout 3's frame
 * copy doubles it into the 16-bit display buffer).
 *
 * Without PS2HOST_VULKAN the options report that they are unavailable.
 */

#include <algorithm>
#include <atomic>
#include <thread>
#include <bitset>
#include <chrono>
#include <deque>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <list>
#include <map>
#include <mutex>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <xmmintrin.h>
#include <vector>

#define XXH_INLINE_ALL
#include "scene_own.h"
#include "xxhash.h"

#include "ps2host/latency.h"
#include "ps2host/gs.h"
#include "ps2host/gs_blend.h"
#include "ps2host/profile.h"
#include "ps2host/native_chars.h"
#include "ps2host/rw_native.h"
#include "ps2host/run.h"
#include "ps2host/timeline.h"
#include "ps2host/settings.h"
#include "ps2host/texture_pack.h"
#include "ps2host/high_fps.h"
#include "ps2host/world_scale.h"
#include "ps2host/scene_2d.h"
#include "ps2host/scene_draw.h"

#if PS2HOST_VULKAN
#include "ps2gpu/display.h"
#include "ps2gpu/gs_renderer.h"
#include "ps2gpu/render_census.h"
#endif

namespace ps2host {

namespace {
std::vector<u32> g_pipeline_hints;      // SetGpuPipelineHints
}  // namespace

void SetGpuPipelineHints(const u32* keys, std::size_t count) { g_pipeline_hints.assign(keys, keys + count); }

namespace {
// SetGpuDrawTag's: the textures (TBP) whose draws a game tags, and the tags.
std::atomic<u32> g_tag_tbp{~0u}, g_tag_bits{0};
// SetGpuScaleRule's, as asked and as the renderer has it.
std::atomic<u32> g_rule_begin{0}, g_rule_end{0}, g_rule_fbw{0};
}  // namespace

// (PS2HOST_MODERN_TEXTURES=1: on from the start - a capture's replay)
std::atomic<bool> g_modern_textures{std::getenv("PS2HOST_MODERN_TEXTURES") != nullptr};
void SetGpuModernTextures(bool on) { g_modern_textures = on; }
void SetGpuEdgeReach(bool on) {
#if PS2HOST_VULKAN
    ps2gpu::SetGpuEdgeReach(on);
#else
    (void)on;
#endif
}
// SetGpuTextureFilter's: the filter (0 the game's) and the anisotropic taps'
// log2 (GsDrawState::tag bits 8-10).
std::atomic<int> g_texture_filter{0}, g_texture_taps{3};
// (PS2HOST_NO_AUTO_LEVELS=1: a game's textures without levels drawn from level 0 alone, as before - to compare)
const bool g_no_auto_levels = std::getenv("PS2HOST_NO_AUTO_LEVELS") != nullptr;
void SetGpuTextureFilter(int filter, int taps) {
    // (PS2HOST_TEXTURE_FILTER=<filter>: a test's, whatever the game sets - a scripted run's --setting comes after
    // the game's start applied its own)
    if (const char* test = std::getenv("PS2HOST_TEXTURE_FILTER")) filter = std::atoi(test), taps = 16;
    int log2 = 0;
    while (log2 < 4 && (2 << log2) <= taps) ++log2;
    g_texture_filter = filter;
    g_texture_taps = filter == 4 ? log2 : 0;
}

std::string g_gpu_name;         // GpuName
std::string GpuName() { return g_gpu_name; }

// SetGpuSoftParticles' textures (up to four TBPs; 0 none), and whether the
// frame's view has had its effects (the soft particles' depth saved).
std::atomic<u32> g_soft_tbp[4] = {};
bool g_after_effects = false;
bool g_scene_saved = false;     // this picture's (kSceneDepth): what a port's soft draws need
void SetGpuSoftParticles(const u32* tbps, std::size_t count) {
    for (std::size_t i = 0; i < 4; ++i) g_soft_tbp[i] = i < count ? tbps[i] : 0u;
}

void SetGpuDrawTag(u32 tbp, u32 tag) {
    g_tag_bits = tag;
    g_tag_tbp = tag ? tbp : ~0u;
}

void SetGpuScaleRule(u32 fbp_begin, u32 fbp_end, u32 max_fbw) {
    g_rule_begin = fbp_begin;
    g_rule_end = fbp_end;
    g_rule_fbw = max_fbw;
}

#if PS2HOST_VULKAN

ps2gpu::Gpu* WindowGpu();       // window.cpp: the window's device, when there is one
bool WindowPixelsOnly();        // window.cpp: a window without one (SDL's renderer)

namespace {

using gs::u32;
using gs::u64;

u32 Bits(u64 value, int low, int count) { return u32((value >> low) & ((1ull << count) - 1)); }

/* Bits a pixel of a format takes in local memory (the 8H/4HL/4HH formats live
   in 32-bit pixels). */
u32 PixelBits(u32 psm) {
    switch (psm) {
        case gs::PSMCT16: case gs::PSMCT16S: case gs::PSMZ16: case gs::PSMZ16S: return 16;
        case gs::PSMT8: return 8;
        case gs::PSMT4: return 4;
        default: return 32;
    }
}

bool Is16(u32 psm) { return psm == gs::PSMCT16 || psm == gs::PSMCT16S || psm == gs::PSMZ16 || psm == gs::PSMZ16S; }

/* The blocks a buffer's first `rows` rows take: whole rows of pages (32 blocks
   each), FBW pages wide. */
std::pair<u32, u32> Blocks(u32 fbp, u32 fbw, u32 psm, u32 rows) {
    const u32 page_rows = Is16(psm) ? 64 : 32;
    const u32 begin = fbp * 32;
    return {begin, begin + std::max(1u, (rows + page_rows - 1) / page_rows) * std::max(1u, fbw) * 32};
}

#if !PS2HOST_NATIVE_ONLY
u32 To16(u32 c) {
    return ((c >> 3) & 31) | (((c >> 11) & 31) << 5) | (((c >> 19) & 31) << 10) | ((c >> 31) << 15);
}

u32 From16(u32 c) {
    return ((c & 31) << 3) | (((c >> 5) & 31) << 11) | (((c >> 10) & 31) << 19) | ((c & 0x8000) ? 0x80000000u : 0);
}
#endif

struct Extent {
    u32 x1 = 0, y1 = 0;             // the furthest pixel drawn, exclusive
};

/* Local memory's 512 pages (8 KB, 32 blocks each), as a set. */
using Pages = std::bitset<512>;

/* A pass's own buffer (scene_2d.h): an image at a place past local memory's end, so that nothing of memory, and no
   other image, is ever over it: never loaded, never written back. */
constexpr u32 kOwnFbp = 512, kOwnBegin = kOwnFbp * 32;
u32 g_own_buffer = ~0u;             // the FBP that stands for it, in the pass being drawn

/* A GPU image standing for a region of local memory (--gpu). */
struct Owned {
    u32 fbp = 0, fbw = 1, psm = 0;  // FBP (ZBP) in 2048-word units, FBW, PSM
    bool depth = false;
    u32 width = 0, height = 0;      // the image
    // The blocks it stands for: the rows used so far (drawn into, or sampled),
    // of all it could hold; of those, the ones the GPU has drawn into.
    u32 begin = 0, end = 0, full_end = 0;
    u32 drawn_end = 0;
    // The blocks drawn into since it last went to GPU memory: what another
    // image over them must wait for (not all it was ever drawn over - the
    // race's depth buffer is cleared to 512 rows once a frame, over the glow
    // buffers after its 448, and drawn into below 448 ten thousand times).
    u32 dirty_begin = ~0u, dirty_end = 0;
    u32 x1 = 0, y1 = 0;             // how much of it the GPU has drawn
    bool gpu_newer = false;         // drawn on the GPU, not yet in local memory
    bool stale = true;              // local memory changed since the image was loaded
    bool stale_beyond = false;      // ...in rows past `end`: stale when it grows into them
    int why = 0;                    // what made it stale: 0 new, 1 memory written, 2 a draw over it, 3 another's write-back
    bool by16 = false;              // ...only ever a 16-bit view's drawing (Burnout 3's depth into the frame's alpha)
    // The rows a reload brings back (stale ones), [stale_row0, stale_row1):
    // a reload was the whole image, and the race's blur passes, drawn into
    // the first rows of its depth buffer's memory, had its 640x448 reloaded
    // a thousand times a second for a few rows each.
    u32 stale_row0 = 0, stale_row1 = ~0u;
    // The same by page, as finely as known: what changed under the image
    // since it was loaded, and what it drew since its last write-back. A
    // texture sampled from it needs neither unless the pages it reads are
    // in them (the race's road reads 16 texels of a 1024x256 view over its
    // depth buffer, while drawing Z into other pages of it - 200 reloads,
    // each with the depth buffer's write-back, a picture).
    Pages stale_pages, dirty_pages;
    // The page rectangle last drawn (x0, x1, y0, y1, inclusive), all of it
    // in dirty_pages while `rect_dirty`: most primitives land inside it.
    u32 rect[4] = {};
    bool rect_dirty = false;
    u64 reloads[4] = {};            // reloads, by why
    u64 drawn_serial = 0;           // when the GPU last drew into it (Bridge::serial)
    u64 checked = 0;                // Bridge::newer_epoch when Use last looked at the others
};

/* A texture decoded into the renderer (--gpu). */
struct Cached {
    u64 renderer_key = 0;
    // A texture pack's replacement (texture_pack.h): drawn instead, or its
    // file still being read (looked for again each time it is drawn); as of
    // the pack's generation (Tab turns it on and off).
    bool replaced = false, pack_pending = false;
    texture_pack::Name pack_name;
    u64 replacement = 0;            // the renderer's image for it (texture_pack::Image::id)
    u64 pack_generation = 0;
    u32 begin = 0, end = 0;
    bool valid = false;
    bool indexed = false;           // in its pages' lists (Bridge::IndexTexture)
    u64 decoded_serial = 0;         // Bridge::serial when decoded
    u64 content = 0;                // a hash of its blocks when decoded
    bool decoded = false;
    // The images whose blocks it can share (all they could ever cover), as of
    // `owned_seen` images: images are only ever added, and live as long as
    // the bridge.
    std::vector<const Owned*> over;
    std::size_t owned_seen = 0;
    std::list<u64>::iterator lru;
    u64 bytes = 0;                  // its image's on the GPU (every level), for the cache's budget
};

std::atomic<bool> g_own_rooms{false}, g_own_figures{false}, g_own_flat{false};     // the own renderer draws the rooms, the characters, what is flat (scene_own.h)

struct Bridge {
    std::unique_ptr<ps2gpu::Gpu> gpu;
    std::unique_ptr<ps2gpu::GsRenderer> renderer;
    bool primary = false;
    // --gpu-shadow-rtt: a texture that is a GPU target is sampled from it, as
    // the GPU will have to on its own.
    bool targets_as_textures = false;

    // Shadow: the texture last decoded, by what decides its contents, and the
    // memory drawn into since.
    std::tuple<u64, u64, u64, u64> texture_state{~0ull, 0, 0, 0};
    u64 texture_key = 0;
    std::map<u32, u32> since_decode;  // start -> blocks
    bool drawn_into(u32 bp, u32 blocks) const {
        for (const auto& [start, count] : since_decode)
            if (start < bp + blocks && bp < start + count) return true;
        return false;
    }
    std::map<std::tuple<u32, u32, u32>, Extent> drawn;  // this frame's targets
    u64 frames = 0;
    double agreement_sum = 0;
    std::string dump_dir;           // a dump asked for, made at the next frame with drawing
    std::set<u32> depth_seeded;     // depth buffers loaded from local memory this frame

    // Primary.
    std::map<std::tuple<u32, u32, u32, bool>, Owned> owned;
    std::unordered_map<u64, Cached> textures;
    std::list<u64> texture_lru;     // most recent first
    u64 texture_bytes = 0;          // the cached textures' images, in all (Cached::bytes)
    u64 texture_budget = 0;         // the renderer's TextureBudget, asked once
    // The textures over each page (32 blocks) of local memory, for what a
    // write there invalidates: scanning all 2,048 on every write was 3% of a
    // race. Elements of `textures` stay put until erased. Each with its
    // blocks (set before it is indexed, and never after): a write looks
    // through the list without going to each texture - a cache miss each,
    // 4% of the GS thread in splitscreen.
    struct PageTexture {
        u32 begin, end;
        Cached* t;
        bool operator==(const Cached* other) const { return t == other; }
    };
    std::vector<std::vector<PageTexture>> texture_pages = std::vector<std::vector<PageTexture>>(512);
    // Only textures that may be valid are listed (every valid one is): one a
    // write invalidates leaves its pages' lists, and comes back to them when
    // it is decoded again (Validated). Kept listed, the textures the game's
    // upload slots had ever held were each marked invalid again on every
    // write there - 245 of them a write in splitscreen, 0.2 still valid: 4%
    // of the GS thread.
    void InvalidateTextures(u32 begin, u32 end) {
        static std::vector<Cached*> going;
        going.clear();
        for (u32 page = begin >> 5; page <= ((end - 1) >> 5) && page < 512; ++page)
            for (const PageTexture& t : texture_pages[page])
                if (t.begin < end && begin < t.end) {
                    t.t->valid = false;
                    going.push_back(t.t);
                }
        for (Cached* t : going) IndexTexture(t, false);
    }
    void Validated(Cached* t) {
        t->valid = true;
        IndexTexture(t, true);
    }
    void IndexTexture(Cached* t, bool add) {
        if (t->indexed == add) return;
        t->indexed = add;
        for (u32 page = t->begin >> 5; page <= ((std::max(t->end, t->begin + 1) - 1) >> 5) && page < 512; ++page) {
            std::vector<PageTexture>& list = texture_pages[page];
            if (add) {
                list.push_back(PageTexture{t->begin, t->end, t});
            } else {
                auto found = std::find(list.begin(), list.end(), t);
                if (found != list.end()) {
                    *found = list.back();
                    list.pop_back();
                }
            }
        }
    }
    u64 next_texture = 1;
    // The images of the game's own that native draws name (scene_draw.h), as
    // the renderer has them: by the image's key and the levels made for it.
    struct SceneTexture {
        u64 renderer_key = 0, bytes = 0;
        std::list<u64>::iterator lru;
        // A texture pack's replacement for it, as Cached's.
        bool replaced = false, pack_pending = false, surfaced = false;
        texture_pack::Name pack_name;
        std::shared_ptr<const scene::Image> finer, surface;
        std::uint8_t kind = 0;
        u64 replacement = 0, pack_generation = 0;
    };
    std::unordered_map<u64, SceneTexture> scene_textures;
    std::list<u64> scene_lru;       // most recent first
    std::deque<std::pair<u64, u64>> scene_moving;   // a moving picture's last (its image's key, the renderer's): kMovingDrawn
    u64 scene_moving_uploads = 0;
    u64 scene_bytes = 0, scene_uploads = 0;
    u64 serial = 0;                 // counts GPU draws, so a texture knows if one went over it
    // Bumped when an image starts holding drawing memory lacks, or reaches
    // further: until then, an image Use has checked against the others needs
    // no second look (tens of thousands of draws a frame go to one target).
    u64 newer_epoch = 1;
    // Local memory is kept twice: the GS model's (the CPU's) and the
    // renderer's (the GPU's), which images are swizzled into and out of. Per
    // 256-byte block, which copy is current.
    enum : u8 { kSame = 0, kCpuNewer = 1, kGpuNewer = 2 };
    std::vector<u8> blocks = std::vector<u8>(16384, kSame);
    u64 downloads = 0, uploads = 0;  // blocks copied GPU -> CPU, CPU -> GPU
    // Why blocks came back to the CPU (PS2HOST_GPU_LOG): 0 a texture decoded,
    // 1 the GS model reading, 2 the GS model writing.
    int cause = 1;
    u64 downloads_by[3] = {};
#if !PS2HOST_NATIVE_ONLY
    // A transfer's blocks it writes in part where the GPU holds them newer:
    // its pixels there patched into the GPU's memory once it is done
    // (ApplyPatch), not the blocks brought back first (the CPU would wait for
    // every draw before them).
    struct Patch {
        gs::Gs::TouchSeen transfer{};
        std::vector<u32> blocks;            // sorted
    } patch;
#endif
    u64 patched_words = 0, patches = 0;
    std::map<u32, u64> texture_downloads;   // by the texture's TEX0 PSM << 16 | TBW
    u64 write_backs = 0, reloads = 0, decodes = 0;
    u64 unchanged = 0;              // textures invalidated whose texels proved the same
    u64 gpu_decodes = 0;            // textures decoded on the GPU from its copy of local memory
    u64 replacements = 0;           // a texture pack's in their place (texture_pack.h)
    // The CLUT, in rows of 16 entries (bit r for row r): which the GS model
    // holds as loaded (a load from blocks the CPU has), which the GPU's copy
    // holds (loaded from GPU memory, where the GPU drew them, or sent over).
    // Every row is at least one of the two. A GPU load bumps its rows'
    // generations, which key the textures read through them.
    u32 clut_cpu = 0xFFFF, clut_gpu = 0;
    u64 clut_generation[16] = {};
    u64 gpu_clut_loads = 0;
    // PS2HOST_GPU_DUMP_FRAME=N (and PS2HOST_GPU_DUMP_DIR): during frame N, each
    // target as it stood when drawing moved on to another, as a BMP, with a
    // line per pass on stderr - to see which pass of a frame goes wrong.
    u64 frame = 0;
    long long dump_frame = -1, dump_last = -1;    // the frames whose passes are dumped
    bool Dumping() const { return (long long)frame >= dump_frame && (long long)frame <= std::max(dump_frame, dump_last); }
    std::string dump_passes = ".";
    std::tuple<u32, u32, u32> last_target{~0u, 0, 0};
    u32 pass = 0;
};

Bridge* g_bridge = nullptr;

// Bumped by whatever could change what OnDraw works out for a primitive from
// its registers alone - an image's staleness, memory synced, a write-back, a
// CLUT load, a texture decoded or released, an image made or reloaded, a
// draw outside the blocks its target had dirty: while it stands still, a
// primitive with the registers of the one before draws as that one did
// (OnDraw's fast path).
u64 g_mutations = 0;

#if !PS2HOST_NATIVE_ONLY
/* Whether the CLUT has rows the GPU's copy lacks. */
bool b_clut_rows_cpu_only(const Bridge& b) { return (b.clut_cpu & ~b.clut_gpu) != 0; }
#endif
std::map<std::string, u64> g_decode_kinds;      // PS2HOST_GPU_COUNT

// ------------------------------------------------------------------ --gpu

}  // namespace

u64 GpuBusyMicroseconds() { return ps2gpu::GpuBusyNanoseconds() / 1000; }

/* SetPresentAtBlankEnd's (the GS thread's): a frame's picture waits, from
   its end in the stream, for the stream to move past the displayed buffer -
   the first draw elsewhere, or the next frame's end. */
bool g_present_at_blank_end = false;
bool g_present_waits = false;
u64 g_present_frame = 0;
void PresentWaiting();
std::map<u32, std::vector<PictureLabel>> g_picture_labels;     // each target's, by its FBP (the GS thread's)

/* The targets in a size of their own (SendTargetPixels), by FBP (the GS thread's). */
struct OwnPixels { u32 gs_width = 0, gs_height = 0, width = 0, height = 0; };
std::map<u32, OwnPixels> g_own_pixels;
/* The part of a target's image that is its picture, `lines` of its rows, in the image's pixels. */
void PicturePart(u32 fbp, u32 scale, u32 lines, u32* w, u32* h) {
    if (const auto own = g_own_pixels.find(fbp); own != g_own_pixels.end()) {
        *w = std::min(*w, own->second.width), *h = std::min(*h, own->second.height * lines / std::max(1u, own->second.gs_height));
        return;
    }
    *w = std::min(*w, 640u * scale), *h = std::min(*h, lines * scale);
}

/* PS2HOST_GS_BETWEEN=1: a picture between each two of the game's, made from
   their GS input (gs_blend.h) instead of drawn by the game again - a high
   frame rate for a weak machine (games/burnout3/docs/PERFORMANCE_PLAN.md,
   option 2), the game at its own rate. Each frame's input kept (Gs::
   KeepInput); at its end (MakeBetween) its copy to the shown buffer played
   now and that picture held (the next blank's present shows it: g_held),
   the picture between played and shown half a frame before it, the GS's
   registers put back. Paced (frame pacing on). */
bool g_between = false;
GsPicture g_between_input[2];
int g_between_now = 0;
int g_held = -1;                // the real picture's paced slot while one between goes first
u64 g_last_due = 0;             // the last real picture's time

namespace {

/* A step of the bridge's on the profiler's timeline (PS2HOST_PROFILE), by name. */
struct TimelineStep {
    const char* name;
    u64 from;
    explicit TimelineStep(const char* what) : name(what), from(timeline::On() ? timeline::Now() : 0) {}
    ~TimelineStep() {
        if (from) timeline::Span(name, from, timeline::Now());
    }
};

#if !PS2HOST_NATIVE_ONLY
/* Blocks [begin, end) whose copy on one side is behind the other's brought up
   to date, in runs: `to_gpu` the GPU's from the CPU's, else the CPU's from the
   GPU's (which waits for the GPU). */
void Coherent(Bridge& b, u32 begin, u32 end, bool to_gpu) {
    end = std::min(end, 16384u);
    const u8 behind = to_gpu ? Bridge::kCpuNewer : Bridge::kGpuNewer;
    u8* bytes = gs::TheGs().memory.data();
    const u8* blocks = b.blocks.data();
    for (u32 i = begin; i < end;) {
        // To the next block behind (memchr, sixteen at a time and more: a
        // reload looks over all of an image's blocks, ~300 times a picture,
        // and finds none behind, or few).
        const void* found = std::memchr(blocks + i, behind, end - i);
        if (!found) break;
        i = u32(static_cast<const u8*>(found) - blocks);
        u32 j = i;
        while (j < end && b.blocks[j] == behind) b.blocks[j++] = Bridge::kSame;
        if (to_gpu) {
            b.renderer->MemoryWrite(i, j, bytes + std::size_t(i) * 256);
            b.uploads += j - i;
        } else {
            // The CPU waits for the GPU here: on the profiler's timeline, by why.
            static const char* const kWhy[3] = {"GPU to CPU: a texture", "GPU to CPU: a read", "GPU to CPU: a write"};
            const u64 from = timeline::On() ? timeline::Now() : 0;
            b.renderer->MemoryRead(i, j, bytes + std::size_t(i) * 256);
            if (from) timeline::Span(kWhy[b.cause], from, timeline::Now());
            static const bool log_writes = std::getenv("PS2HOST_GPU_WRITE_LOG") != nullptr;
            if (log_writes && b.cause == 2) {
                const auto& t = gs::TheGs().last_transfer;
                std::fprintf(stderr, "[gpu] blocks %X-%X back to the CPU for a write: bp %X bw %u psm %02X at %u,%u %ux%u\n",
                             unsigned(i), unsigned(j), unsigned(t.bp), unsigned(t.bw), unsigned(t.psm), unsigned(t.x),
                             unsigned(t.y), unsigned(t.w), unsigned(t.h));
                for (const auto& [key, o] : b.owned)
                    if (o.begin <= i && i < o.full_end)
                        std::fprintf(stderr, "[gpu]   over image %s %X/%u/%02X %ux%u blocks %X-%X (to %X), dirty %X-%X\n",
                                     o.depth ? "Z" : "C", unsigned(o.fbp), unsigned(o.fbw), unsigned(o.psm),
                                     unsigned(o.width), unsigned(o.height), unsigned(o.begin), unsigned(o.end),
                                     unsigned(o.full_end), unsigned(o.dirty_begin), unsigned(o.dirty_end));
            }
            b.downloads += j - i;
            b.downloads_by[b.cause] += j - i;
        }
        i = j;
    }
}

/* `o` stale for `why`, in the rows over blocks [b0, b1) (all of it, past its
   blocks or by default). */
void MarkStale(Owned& o, int why, u32 b0 = 0, u32 b1 = ~0u, const Pages* pages = nullptr, bool by16 = false) {
    ++g_mutations;
    if (pages) {
        o.stale_pages |= *pages;
    } else if (b1 != ~0u && b0 < b1) {
        for (u32 p = b0 / 32; p <= (b1 - 1) / 32 && p < 512; ++p) o.stale_pages.set(p);
    } else {
        o.stale_pages.set();
    }
    u32 r0 = 0, r1 = ~0u;
    if (b1 != ~0u && b0 < b1 && b1 > o.begin) {
        const u32 page_rows = Is16(o.psm) ? 64 : 32, row_blocks = std::max(1u, o.fbw) * 32;
        r0 = (std::max(b0, o.begin) - o.begin) / row_blocks * page_rows;
        r1 = (b1 - o.begin + row_blocks - 1) / row_blocks * page_rows;
    }
    o.by16 = (o.stale ? o.by16 : true) && by16;
    if (!o.stale) {
        o.stale = true;
        o.why = why;
        o.stale_row0 = r0;
        o.stale_row1 = r1;
    } else {
        o.stale_row0 = std::min(o.stale_row0, r0);
        o.stale_row1 = std::max(o.stale_row1, r1);
    }
}


/* The columns [first, end) of image `o` that `pages` reach (a page is 64
   pixels wide in every format), within [0, limit), as PagesOf numbers
   them; all of them where not known (none; an image reaching past the end
   of local memory, whose pages there PagesOf leaves out; a page before it). */
void ColumnsOf(const Owned& o, const Pages& pages, u32 limit, u32* first, u32* end) {
    *first = 0;
    *end = limit;
    const u32 fbw = std::max(1u, o.fbw), base = o.begin / 32;
    u32 lo = ~0u, hi = 0;
    if (pages.none() || o.full_end > 16384) return;
    for (u32 p = 0; p < 512; ++p) {
        if (!pages.test(p)) continue;
        if (p < base) return;
        const u32 col = (p - base) % fbw;
        lo = std::min(lo, col);
        hi = std::max(hi, col);
    }
    *first = std::min(lo * 64, limit);
    *end = std::min((hi + 1) * 64, limit);
}

/* What the GPU drew into an image, swizzled into the GPU's local memory - on
   the GPU, nothing waiting. */
void WriteBack(Bridge& b, Owned& o) {
    ++g_mutations;
    Timed timed(Section::GpuSync);
    const TimelineStep step("sync: a write-back");
    o.gpu_newer = false;
    // Only the columns of the pages drawn since (a page is 64 pixels wide in
    // every format): the fog's triangles in splitscreen's lower view, a few
    // columns each, wrote back the depth buffer's whole width ~110 times a
    // frame.
    u32 first_col = 0, end_col = o.x1;
    ColumnsOf(o, o.dirty_pages, o.x1, &first_col, &end_col);
    o.dirty_pages.reset();
    o.rect_dirty = false;
    if (o.begin >= kOwnBegin) o.dirty_begin = ~0u, o.dirty_end = 0;
    if (o.dirty_end <= o.dirty_begin) return;
    // Only the rows drawn into since the last write-back: the image's other
    // rows may be stale - another image drew over them since, and memory has
    // that, not this.
    const u32 page_rows = Is16(o.psm) ? 64 : 32, row_blocks = std::max(1u, o.fbw) * 32;
    const u32 first = (o.dirty_begin - o.begin) / row_blocks * page_rows;
    const u32 last = std::min(o.y1, (o.dirty_end - o.begin) / row_blocks * page_rows);
    // Blocks the CPU wrote go over first: the image covers them only in part.
    Coherent(b, o.dirty_begin, o.dirty_end, true);
    if (gs::TheGs().trace)   // in a capture's trace: an image written back to memory, which rows
        std::fprintf(gs::TheGs().trace_out, "[gpu] write-back %s %X/%u/%02X rows %u-%u cols %u\n", o.depth ? "Z" : "C",
                     unsigned(o.fbp), unsigned(o.fbw), unsigned(o.psm), unsigned(first), unsigned(last),
                     unsigned(o.x1));
    const bool done = o.depth ? b.renderer->DepthToMemory(o.fbp, o.width, o.height, o.fbw, o.psm, end_col, last, first,
                                                          first_col)
                              : b.renderer->TargetToMemory(o.fbp, o.fbw, o.psm, end_col, last, first, first_col);
    if (!done && gs::TheGs().trace) std::fprintf(gs::TheGs().trace_out, "[gpu]   (nothing to write back)\n");
    if (done) {
        ++b.write_backs;
        std::fill(b.blocks.begin() + std::min(o.dirty_begin, 16384u),
                  b.blocks.begin() + std::min(o.dirty_end, 16384u), Bridge::kGpuNewer);
    }
    o.dirty_begin = ~0u;
    o.dirty_end = 0;
}

/* Before the CPU reads or writes local memory [begin, end): what the GPU drew
   there comes back to it; written, the GPU images there must reload. */
void ApplyPatch(Bridge& b);

void Sync(Bridge& b, u32 begin, u32 end, bool write, const Owned* except = nullptr) {
    ++g_mutations;
    ApplyPatch(b);
    for (auto& [key, o] : b.owned)
        if (&o != except && o.gpu_newer && o.dirty_begin < end && begin < o.dirty_end) WriteBack(b, o);
    {
        Timed timed(Section::GpuSync);
        const TimelineStep step("sync: memory for the CPU");
        Coherent(b, begin, end, false);
    }
    if (write) std::fill(b.blocks.begin() + begin, b.blocks.begin() + std::min(end, 16384u), Bridge::kCpuNewer);
    for (auto& [key, o] : b.owned) {
        if (&o == except) continue;
        if (!write || end <= o.begin || o.full_end <= begin) continue;
        if (begin < o.end) {
            MarkStale(o, 1, begin, end);
        } else {
            o.stale_beyond = true;
        }
    }
    if (write && begin < end) b.InvalidateTextures(begin, end);
}

/* An image transfer about to write blocks [begin, end) (Gs::on_write): the
   blocks it writes in part come back from the GPU first, those it writes
   whole need nothing of what was there - a read-back waits for all the GPU
   has queued, and a race's texture uploads into blocks the GPU drew over
   cost a wait each (1,400 of ~6 ms in a minute of racing, 4 KB each). */
void SyncWrite(Bridge& b, u32 begin, u32 end, const u8* cover) {
    ++g_mutations;
    ApplyPatch(b);                          // one before it, if it never finished
    u32 first = end, last = begin;          // the blocks written
    for (u32 i = begin; i < end; ++i)
        if (cover[i - begin]) {
            first = std::min(first, i);
            last = i + 1;
        }
    if (first >= last) return;
    // What the GPU images drew over them into the GPU's memory first (on the
    // GPU, nothing waiting): written back later, it would land over these.
    for (auto& [key, o] : b.owned)
        if (o.gpu_newer && o.dirty_begin < last && first < o.dirty_end) WriteBack(b, o);
    // Blocks written in part where the GPU's are newer: the transfer's pixels
    // patched into the GPU's when it is done, the blocks still the GPU's.
    b.patch.transfer = gs::TheGs().last_transfer;
    for (u32 i = first; i < last; ++i)
        if (cover[i - begin] == 1 && b.blocks[i] == Bridge::kGpuNewer) b.patch.blocks.push_back(i);
    for (u32 i = first; i < last; ++i)
        if (cover[i - begin] && !(cover[i - begin] == 1 && b.blocks[i] == Bridge::kGpuNewer)) b.blocks[i] = Bridge::kCpuNewer;
    for (auto& [key, o] : b.owned) {
        if (last <= o.begin || o.full_end <= first) continue;
        if (first < o.end) MarkStale(o, 1, first, last);
        else o.stale_beyond = true;
    }
    b.InvalidateTextures(first, last);
}

/* The pending patch (Bridge::Patch): each pixel of the transfer's rectangle
   that lies in a block it waits for, its bytes in its word (the CPU's copy
   has them, the transfer written) under the pixel's mask - 32, 24 or 16
   bits, a byte, a nibble - into the GPU's memory. */
void ApplyPatch(Bridge& b) {
    if (b.patch.blocks.empty()) return;
    const gs::Gs::TouchSeen t = b.patch.transfer;
    std::vector<u32> blocks;
    blocks.swap(b.patch.blocks);
    std::sort(blocks.begin(), blocks.end());
    blocks.erase(std::unique(blocks.begin(), blocks.end()), blocks.end());
    u32 bytes = 0, base_mask = 0;
    switch (t.psm) {
        case 0x00: case 0x30: bytes = 4; base_mask = 0xFFFFFFFFu; break;          // CT32, Z32
        case 0x01: case 0x31: bytes = 3; base_mask = 0x00FFFFFFu; break;          // CT24, Z24
        case 0x02: case 0x0A: case 0x32: case 0x3A: bytes = 2; base_mask = 0xFFFFu; break;
        case 0x13: bytes = 1; base_mask = 0xFFu; break;                           // T8
        case 0x14: bytes = 0; base_mask = 0xFu; break;                            // T4
        default: return;                    // (Touch sends no others here)
    }
    const u8* memory = gs::TheGs().memory.data();
    std::map<u32, u32> masks;               // word -> its mask
    for (u32 y = t.y; y < t.y + t.h; ++y)
        for (u32 x = t.x; x < t.x + t.w; ++x) {
            u32 nibble = 0;
            const u32 address = gs::Memory::Address(t.bp, t.bw, x % 2048, y % 2048, t.psm, &nibble);
            if (!std::binary_search(blocks.begin(), blocks.end(), address / 256)) continue;
            const u32 shift = bytes ? (address % 4) * 8 : (address % 4) * 8 + 4 * nibble;
            masks[address / 4] |= base_mask << shift;
        }
    std::vector<u32> words;
    words.reserve(masks.size() * 3);
    for (const auto& [word, mask] : masks) {
        u32 value;
        std::memcpy(&value, memory + std::size_t(word) * 4, 4);
        words.insert(words.end(), {word, value, mask});
    }
    b.renderer->MemoryPatch(words.data(), masks.size());
    b.patched_words += masks.size();
    ++b.patches;
}

/* A target or depth buffer about to be drawn into or sampled: up to date with
   memory and whatever else the GPU drew over its blocks. */
Owned& Use(Bridge& b, u32 fbp, u32 fbw, u32 psm, bool depth, u32 width, u32 height, u32 rows) {
    // Tens of thousands of draws a frame go to the same target as the one
    // before: that one, without the map (its elements stay put).
    static Owned* last = nullptr;
    static std::tuple<u32, u32, u32, bool> last_key;
    const auto key = std::make_tuple(fbp, fbw, psm, depth);
    if (!last || key != last_key) {
        last = &b.owned[key];
        last_key = key;
    }
    Owned& o = *last;
    if (!o.width) {
        o.fbp = fbp;
        o.fbw = fbw;
        o.psm = psm;
        o.depth = depth;
        o.width = width;
        o.height = height;
        std::tie(o.begin, o.end) = Blocks(fbp, fbw, psm, rows);
        o.full_end = Blocks(fbp, fbw, psm, height).second;
        o.drawn_end = o.begin;
        o.stale_pages.set();
    } else {
        const u32 end = Blocks(fbp, fbw, psm, rows).second;
        if (end > o.end) {
            o.end = end;
            o.checked = 0;
            if (o.stale_beyond) MarkStale(o, 1);     // rows drawn over before it reached them (stale or not)
        }
    }
    if (!o.stale && o.checked == b.newer_epoch) return o;
    ++g_mutations;
    if (o.begin >= kOwnBegin) {
        o.stale = o.stale_beyond = false;
        o.stale_pages.reset();
        o.checked = b.newer_epoch;
        return o;
    }
    // Another image's drawing over these blocks reaches this one through memory.
    for (auto& [key, other] : b.owned)
        if (&other != &o && other.gpu_newer && other.dirty_begin < o.end && o.begin < other.dirty_end) {
            const u32 b0 = other.dirty_begin, b1 = other.dirty_end;
            WriteBack(b, other);
            MarkStale(o, 3, b0, b1, nullptr, Is16(other.psm));
        }
    o.checked = b.newer_epoch;
    if (o.stale) {
        // Loaded from the GPU's local memory, the CPU's writes there first -
        // and its own drawing not yet there: an image goes stale for rows
        // another drew over while newer than memory in rows of its own.
        if (o.gpu_newer) WriteBack(b, o);
        Timed timed(Section::GpuSync);
        const TimelineStep step("sync: an image reloaded");
        ++b.reloads;
        Coherent(b, o.begin, o.full_end, true);
        const u32 r0 = std::min(o.stale_row0, o.height), r1 = std::min(o.stale_row1, o.height);
        if (gs::TheGs().trace)   // in a capture's trace: an image brought back from memory, and why (Owned::why)
            std::fprintf(gs::TheGs().trace_out, "[gpu] reload %s %X/%u/%02X why %d rows %u-%u\n", depth ? "Z" : "C",
                         unsigned(o.fbp), unsigned(o.fbw), unsigned(o.psm), o.why, unsigned(r0), unsigned(r1));
        // A 32-bit image stale only from a 16-bit view's drawing over it (the
        // race's depth into the frame's alpha): its own colour kept where only
        // alpha changed (ReloadKeepsColour) - not a picture as memory holds it.
        b.renderer->ReloadKeepsColour(o.by16 && !Is16(o.psm));
        // Depth buffers come back whole: the renderer keeps one a target
        // size over the same memory, and a part of one reloaded left the
        // race's garage a few pixels off the software GS.
        if ((r0 == 0 && r1 >= o.height) || depth) {
            if (depth) b.renderer->DepthFromMemory(o.fbp, o.width, o.height, o.fbw, o.psm);
            else b.renderer->TargetFromMemory(o.fbp, o.fbw, o.psm, o.width, o.height);
        } else if (r0 < r1) {
            if (depth) b.renderer->DepthRowsFromMemory(o.fbp, o.width, o.height, o.fbw, o.psm, r0, r1 - r0);
            else {
                // The stale pages' columns alone (the image is memory's
                // elsewhere: written back first, above): the fog's own
                // texture view, a 1024-wide one, came back whole for a few
                // columns of drawing ~110 times a splitscreen frame.
                u32 c0 = 0, c1 = o.width;
                ColumnsOf(o, o.stale_pages, o.width, &c0, &c1);
                b.renderer->TargetRowsFromMemory(o.fbp, o.fbw, o.psm, o.width, o.height, r0, r1 - r0, c0, c1);
            }
        }
        b.renderer->ReloadKeepsColour(false);
        o.stale_row0 = 0;
        o.stale_row1 = ~0u;
        o.stale_pages.reset();
        ++o.reloads[o.why];
        o.stale = o.stale_beyond = false;
    }
    return o;
}

/* The pages of `o` under its pixels [x0, x1) x [y0, y1) (64x32 a page, 64x64
   16-bit). */
Pages PagesOf(const Owned& o, u32 x0, u32 x1, u32 y0, u32 y1) {
    Pages pages;
    const u32 shift = Is16(o.psm) ? 6 : 5, fbw = std::max(1u, o.fbw);       // a page's rows: 64 or 32
    x1 = std::min(x1, fbw * 64);
    x0 = std::min(x0, x1 ? x1 - 1 : 0);
    x1 = std::max(x1, x0 + 1);
    y1 = std::max(y1, y0 + 1);
    for (u32 py = y0 >> shift; py <= (y1 - 1) >> shift; ++py)
        for (u32 px = x0 / 64; px <= (x1 - 1) / 64; ++px) {
            const u32 page = o.begin / 32 + py * fbw + px;
            if (page < 512) pages.set(page);
        }
    return pages;
}

/* After the GPU drew into `o`, pixels [x0, x1) x [y0, y1): memory and the
   other images over those blocks are behind. */
void Drew(Bridge& b, Owned& o, u32 x0, u32 x1, u32 y1, u32 y0) {
    const u32 shift = Is16(o.psm) ? 6 : 5, fbw = std::max(1u, o.fbw), row_blocks = fbw * 32;    // a page's rows: 64 or 32
    y1 = std::min(std::max(y1, y0 + 1), o.height);
    y0 = std::min(y0, y1 - 1);
    // Already newer than memory over these pages: the others over them were
    // made stale then (any reloaded since wrote this one back first).
    const u32 cx1 = std::min(x1, fbw * 64);
    const u32 cx0 = std::min(x0, cx1 ? cx1 - 1 : 0);
    const u32 r[4] = {cx0 / 64, (std::max(cx1, cx0 + 1) - 1) / 64, y0 >> shift, (y1 - 1) >> shift};
    const bool in_rect = o.rect_dirty && r[0] >= o.rect[0] && r[1] <= o.rect[1] && r[2] >= o.rect[2] && r[3] <= o.rect[3];
    // Inside the rectangle the last draw outside it marked (most primitives):
    // newer than memory there already, its blocks and pages dirty, the rows
    // it reaches drawn - only the pixels drawn so far and the serial move
    // (as below, the rest unchanged; a write-back clears the rectangle).
    if (in_rect) {
        o.x1 = std::max(o.x1, std::min(x1, o.width));
        o.y1 = std::max(o.y1, y1);
        o.drawn_serial = ++b.serial;
        return;
    }
    const u32 db = o.begin + r[2] * row_blocks;
    const u32 de = o.begin + (r[3] + 1) * row_blocks;
    const Pages pages = PagesOf(o, x0, x1, y0, y1);
    const bool inside = o.gpu_newer && db >= o.dirty_begin && de <= o.dirty_end && (pages & ~o.dirty_pages).none();
    o.gpu_newer = true;
    o.x1 = std::max(o.x1, std::min(x1, o.width));
    o.y1 = std::max(o.y1, y1);
    o.drawn_end = std::max(o.drawn_end, Blocks(o.fbp, o.fbw, o.psm, o.y1).second);
    o.end = std::max(o.end, o.drawn_end);
    o.dirty_begin = std::min(o.dirty_begin, db);
    o.dirty_end = std::max(o.dirty_end, de);
    o.dirty_pages |= pages;
    std::memcpy(o.rect, r, sizeof r);
    o.rect_dirty = true;
    o.drawn_serial = ++b.serial;    // textures over it decoded before this are out of date
    if (inside) return;
    ++g_mutations;
    ++b.newer_epoch;
    for (auto& [key, other] : b.owned) {
        if (&other == &o || de <= other.begin || other.full_end <= db) continue;
        if (db < other.end) {
            MarkStale(other, 2, db, de, &pages, Is16(o.psm));
        } else {
            other.stale_beyond = true;
        }
    }
}

/* The pages of target `o` a primitive sampling it as a TW x TH texture can
   read, by its texture coordinates (a texel more each side, for bilinear
   filtering); false where that is not known - the region modes, a texture
   wider than the buffer, a vertex with Q not above 0. Perspective-correct
   coordinates inside a triangle are weighted means of its vertices' S/Q and
   T/Q (weights the barycentrics times Q, all positive), so they lie between
   the vertices' least and greatest. */
bool SampledPages(const Owned& o, u64 clamp, u32 tw, u32 th, const ps2gpu::GsVertex* v, std::size_t n, Pages* out) {
    const u32 wms = u32(clamp & 3), wmt = u32(clamp >> 2 & 3);
    if (wms > 1 || wmt > 1 || tw > std::max(1u, o.fbw) * 64 || !n) return false;
    float s0 = 0, s1 = 0, t0 = 0, t1 = 0;
    for (std::size_t i = 0; i < n; ++i) {
        if (!(v[i].q > 0)) return false;
        const float s = v[i].s / v[i].q, t = v[i].t / v[i].q;
        if (!std::isfinite(s) || !std::isfinite(t)) return false;
        if (i == 0 || s < s0) s0 = s;
        if (i == 0 || s > s1) s1 = s;
        if (i == 0 || t < t0) t0 = t;
        if (i == 0 || t > t1) t1 = t;
    }
    // Texels [lo, hi) of `size`: the whole span where REPEAT would wrap.
    const auto span = [](float c0, float c1, u32 size, u32 mode, u32* lo, u32* hi) {
        const float a = std::floor(c0 * float(size)) - 1, b = std::ceil(c1 * float(size)) + 1;
        if (mode == 0 && (a < 0 || b > float(size))) {
            *lo = 0;
            *hi = size;
            return;
        }
        *lo = u32(std::clamp(a, 0.0f, float(size - 1)));
        *hi = u32(std::clamp(b, float(*lo + 1), float(size)));
    };
    u32 x0, x1, y0, y1;
    span(s0, s1, tw, wms, &x0, &x1);
    span(t0, t1, th, wmt, &y0, &y1);
    *out = PagesOf(o, x0, x1, y0, y1);
    return true;
}

/* Target `o` about to be sampled as a texture, over `pages`: brought up to
   date (Use) only if what it lacks lies there - changed under it since it
   was loaded, or drawn by another image the GPU has not written back. */
void Sample(Bridge& b, Owned& o, const Pages& pages) {
    bool needed = o.stale && (o.stale_pages & pages).any();
    for (auto it = b.owned.begin(); !needed && it != b.owned.end(); ++it)
        needed = &it->second != &o && it->second.gpu_newer && (it->second.dirty_pages & pages).any();
    if (needed) Use(b, o.fbp, o.fbw, o.psm, false, o.width, o.height, 1);   // sampling grows nothing
}

/* A 64-bit hash of `size` bytes (a multiple of 8). Four independent lanes,
   folded at the end: one chain of multiplies waits on each before it, and
   textures are hashed hundreds of thousands of times a run (only compared
   within a run, so the values themselves are free to change). */
u64 Hash(const unsigned char* data, std::size_t size) {
    // XXH3 (as texture_pack.cpp has it): a re-uploaded texture's blocks are
    // hashed each time it is used again (Burnout 3 sends its textures every
    // picture) - several times as fast as the four-lane hash it replaced.
    return XXH3_64bits(data, size);
}

bool GpuHolds(const Bridge& b, u32 begin, u32 end);

/* A texture of the top byte of each 32-bit word (PSMT8H) or a nibble of it
   (PSMT4HL, PSMT4HH) over a 24-bit image (PSMCT24, PSMZ24): the image's
   drawing writes the word's other 24 bits only (the GS's; and its
   write-backs keep the top byte, swizzle.comp) - nothing the texture reads.
   Burnout 3's explosions keep an 8-bit image in the depth buffer's top
   bytes and draw over the depth as they sample it: each primitive had the
   depth written back and the texture decoded again (at 3x, the GPU a third
   of a picture's time behind). */
bool HighBitsOf24(u32 texture_psm, u32 image_psm) {
    return (texture_psm == gs::PSMT8H || texture_psm == gs::PSMT4HL || texture_psm == gs::PSMT4HH) &&
           (image_psm == gs::PSMCT24 || image_psm == gs::PSMZ24);
}

bool Palettized(u32 psm) {
    return psm == gs::PSMT8 || psm == gs::PSMT4 || psm == gs::PSMT8H || psm == gs::PSMT4HL || psm == gs::PSMT4HH;
}

/* The CLUT rows a palettized texture reads: all 16 for 8-bit, CSA's for 4-bit. */
u32 ClutRowsOf(u32 psm, u32 csa) {
    if (!Palettized(psm)) return 0;
    return (psm == gs::PSMT8 || psm == gs::PSMT8H) ? 0xFFFFu : 1u << (csa % 16);
}

/* The CLUT rows a palettized texture reads, as a hash: their entries where
   the GS model holds them, their generation where only the GPU does. */
u64 ClutHash(const Bridge& b, u32 psm, u32 csa) {
    const u32 rows = ClutRowsOf(psm, csa);
    if (!rows) return 0;
    // Hashed once a load: hundreds of thousands of palettized draws a frame.
    static u64 loads = ~0ull, row_hash[16];
    if (gs::TheGs().clut_loads() != loads) {
        loads = gs::TheGs().clut_loads();
        const auto& clut = gs::TheGs().Clut();
        for (u32 r = 0; r < 16; ++r) {
            u64 hash = 1469598103934665603ull;
            for (u32 i = 0; i < 16; ++i) hash = (hash ^ clut[r * 16 + i]) * 1099511628211ull;
            row_hash[r] = hash;
        }
    }
    u64 hash = 0x9E3779B97F4A7C15ull;
    for (u32 r = 0; r < 16; ++r) {
        if (!(rows >> r & 1)) continue;
        const u64 row = (b.clut_cpu >> r & 1) ? row_hash[r] : ~(b.clut_generation[r] * 0xC2B2AE3D27D4EB4Full);
        hash = (hash ^ row ^ r) * 0xFF51AFD7ED558CCDull;
    }
    return hash;
}

/* A CLUT load (on_clut_load): from the GPU's copy of local memory when the
   GPU holds its blocks newer - the race's crash and glow scenes load CLUTs
   from images just drawn, and bringing those back waited ~8 ms each - else
   left to the GS model. */
bool LoadClut(Bridge& b, u64 tex0, u64 texa) {
    ++g_mutations;
    const u32 psm = Bits(tex0, 20, 6), cbp = Bits(tex0, 37, 14), cpsm = Bits(tex0, 51, 4);
    // CSM2 (bit 55) loads from TEXCLUT's row, at entry 0 whatever CSA: the GS
    // model's load does it (the GPU's knows CSM1 only).
    const bool csm2 = Bits(tex0, 55, 1);
    const u32 csa = csm2 ? 0 : Bits(tex0, 56, 5);
    const u32 rows = ClutRowsOf(psm, csa);
    if (csm2 || !GpuHolds(b, cbp, cbp + 8)) {
        b.clut_cpu |= rows;
        b.clut_gpu &= ~rows;
        return false;
    }
    Timed timed(Section::GpuSync);
    const TimelineStep step("sync: a CLUT load");
    for (auto& [key, o] : b.owned)
        if (o.gpu_newer && o.dirty_begin < cbp + 8 && cbp < o.dirty_end) WriteBack(b, o);
    Coherent(b, cbp, cbp + 8, true);
    ps2gpu::GsClutLoad load;
    load.cbp = cbp;
    load.cpsm = cpsm;
    load.csa = csa;
    load.eight = psm == gs::PSMT8 || psm == gs::PSMT8H;
    load.texa_lo = u32(texa & 0x80FF);
    load.ta1 = Bits(texa, 32, 8);
    b.renderer->ClutFromMemory(load);
    b.clut_gpu |= rows;
    b.clut_cpu &= ~rows;
    for (u32 r = 0; r < 16; ++r)
        if (rows >> r & 1) ++b.clut_generation[r];
    ++b.gpu_clut_loads;
    return true;
}
#else
/* A build without the console's GS: an image is where its draws go, and nothing else - no memory behind it, no other
   image over it. (The renderer makes it empty.) */
Owned& Use(Bridge& b, u32 fbp, u32 fbw, u32 psm, bool depth, u32 width, u32 height, u32 rows) {
    static Owned* last = nullptr;
    static std::tuple<u32, u32, u32, bool> last_key;
    const auto key = std::make_tuple(fbp, fbw, psm, depth);
    if (!last || key != last_key) last = &b.owned[key], last_key = key;
    Owned& o = *last;
    if (!o.width) {
        ++g_mutations;
        o.fbp = fbp, o.fbw = fbw, o.psm = psm, o.depth = depth, o.width = width, o.height = height;
        std::tie(o.begin, o.end) = Blocks(fbp, fbw, psm, rows);
        o.full_end = Blocks(fbp, fbw, psm, height).second;
        o.drawn_end = o.begin;
    } else {
        o.end = std::max(o.end, Blocks(fbp, fbw, psm, rows).second);
    }
    if (o.stale) ++g_mutations;
    o.stale = false;
    return o;
}

/* After the GPU drew into `o`, pixels [x0, x1) x [y0, y1). */
void Drew(Bridge& b, Owned& o, u32, u32 x1, u32 y1, u32 y0) {
    o.x1 = std::max(o.x1, std::min(x1, o.width));
    o.y1 = std::max(o.y1, std::min(std::max(y1, y0 + 1), o.height));
    o.drawn_end = std::max(o.drawn_end, Blocks(o.fbp, o.fbw, o.psm, o.y1).second);
    o.drawn_serial = ++b.serial;
}

#endif

#if !PS2HOST_NATIVE_ONLY
/* Whether the GPU holds blocks [begin, end) newer than the CPU: an image drawn
   over them and not yet swizzled into GPU memory, or GPU memory newer. */
bool GpuHolds(const Bridge& b, u32 begin, u32 end) {
    for (const auto& [key, o] : b.owned)
        if (o.gpu_newer && o.dirty_begin < end && begin < o.dirty_end) return true;
    end = std::min(end, 16384u);
    for (u32 i = begin; i < end; ++i)
        if (b.blocks[i] == Bridge::kGpuNewer) return true;
    return false;
}
#endif

/* The renderer's key for the texture the current primitive samples, decoded if
   need be: by the CPU from its copy of local memory, or - when the GPU holds
   the texture's blocks newer (the race reads its own targets' alpha as
   PSMT8H textures, its depth buffer as PSMZ16) - by the GPU from its own,
   rather than wait for them to come back. */
void WriteBmp(const std::string& path, const std::vector<u32>& rgba, u32 stride, u32 w, u32 h, bool alpha = false);

// A texture pack's replacement for the texture (Cached, or a scene image's:
// Bridge::SceneTexture), uploaded in its place if its file has been read
// (texture_pack::Find); false if not (yet).
template <typename T>
bool Replace(Bridge& b, T& t) {
    bool pending = false;
    const std::shared_ptr<const texture_pack::Image> image = texture_pack::Find(t.pack_name, &pending);
    t.pack_pending = pending;
    if (!image) return false;
    // One image on the GPU for every texture it replaces.
    if (!b.renderer->HasReplacement(image->id)) {
        const TimelineStep step("pack: a replacement uploaded");
        if (!b.renderer->UploadReplacement(image->id, image->format, image->width, image->height, image->levels,
                                           image->data.data(), image->data.size()))
            return false;
    }
    // ...and its surface detail (texture_pack.h's _n file), for the native renderer's lighting.
    if (const auto& detail = image->material) {
        if (!b.renderer->HasReplacement(detail->id) &&
            b.renderer->UploadReplacement(detail->id, detail->format, detail->width, detail->height, detail->levels,
                                          detail->data.data(), detail->data.size()))
            b.renderer->UseMaterial(image->id, detail->id);
        else if (b.renderer->HasReplacement(detail->id))
            b.renderer->UseMaterial(image->id, detail->id);
    }
    ++g_mutations;
    b.renderer->UseReplacement(t.renderer_key, image->id);
    t.replaced = true;
    t.replacement = image->id;
    ++b.replacements;
    return true;
}

#if !PS2HOST_NATIVE_ONLY
u64 CachedTexture(Bridge& b, const gs::Context& c, u64 texa, u32 tw, u32 th, u32 auto_levels = 1) {
    const u32 tbp = Bits(c.tex0, 0, 14), tbw = Bits(c.tex0, 14, 6), psm = Bits(c.tex0, 20, 6);
    // What decides the decoded texels: where and how it is stored (TBP0, TBW,
    // PSM, TW, TH), how a region mode wraps it (CLAMP), TEXA, the CLUT's
    // contents (wherever it was loaded from).
    u64 key = c.tex0 & 0x3FFFFFFFFull;
    if (Bits(c.clamp, 0, 2) >= 2 || Bits(c.clamp, 2, 2) >= 2) key ^= c.clamp * 0xC2B2AE3D27D4EB4Full;
    key ^= texa * 0x165667B19E3779F9ull;
    const u32 clut_rows = ClutRowsOf(psm, Bits(c.tex0, 56, 5));
    key ^= ClutHash(b, psm, Bits(c.tex0, 56, 5)) * 0x27D4EB2F165667C5ull;
    gs::MipLevels mips = gs::LevelsOf(c);
    if (!gs::MipMode(c)) mips.count = 1;        // levels never read: not decoded
    for (u32 n = 1; n < mips.count; ++n) key ^= (u64(mips.tbp[n]) << 6 | mips.tbw[n]) * (0x9E3779B97F4A7C15ull + n);
    if (auto_levels > 1) key ^= u64(auto_levels) * 0xD6E8FEB86659FD93ull;     // (its levels made: another decode)
    Cached& t = b.textures[key];
    if (!t.renderer_key) {
        t.renderer_key = b.next_texture++;
        // (its image as the renderer makes it: TW wide, its levels below one another)
        u64 rows = 0;
        for (u32 n = 0; n < std::max(mips.count, auto_levels); ++n) rows += std::max(1u, th >> n);
        t.bytes = u64(tw) * rows * 4;
        b.texture_bytes += t.bytes;
        b.texture_lru.push_front(key);
        t.lru = b.texture_lru.begin();
        ++g_mutations;
        // Every level's blocks (they follow level 0, as a rule).
        t.begin = 16384;
        t.end = 0;
        for (u32 n = 0; n < mips.count; ++n) {
            const u32 h = std::max(1u, th >> n);
            t.begin = std::min(t.begin, mips.tbp[n]);
            t.end = std::max(t.end, std::min(16384u, mips.tbp[n] + std::max(1u, std::max(1u, mips.tbw[n]) * 64 * h *
                                                                                    PixelBits(psm) / 8 / 256 + 32)));
        }
        b.IndexTexture(&t, true);
    } else {
        b.texture_lru.splice(b.texture_lru.begin(), b.texture_lru, t.lru);
    }
    // The GPU drawing over its blocks since it was decoded makes it out of date
    // as surely as memory written there.
    if (t.owned_seen != b.owned.size()) {
        t.over.clear();
        for (const auto& [okey, o] : b.owned)
            if (o.begin < t.end && t.begin < o.full_end) t.over.push_back(&o);
        t.owned_seen = b.owned.size();
    }
    for (const Owned* o : t.over)
        if (o->drawn_serial > t.decoded_serial && o->begin < t.end && t.begin < o->drawn_end &&
            !HighBitsOf24(psm, o->psm))
            t.valid = false;
    // A texture pack (texture_pack.h), for textures from memory - not ones the
    // GPU drew, as PCSX2 replaces none of those. Turned on or off (Tab):
    // every texture comes back once, replaced or as the game has it.
    const bool pack = texture_pack::Active() && texture_pack::Wanted(Bits(c.tex0, 20, 14));
    if (t.pack_generation != texture_pack::Generation()) {
        t.pack_generation = texture_pack::Generation();
        if (pack || t.replaced) t.valid = t.decoded = false;
    }
    if (t.valid && t.pack_pending && pack && Replace(b, t)) t.decoded_serial = b.serial;       // its file read since
    // Its replacement gone from the GPU (not drawn for a while): again.
    if (t.replaced && !b.renderer->HasReplacement(t.replacement)) t.valid = t.decoded = false;
    // Decoded on the GPU, from its copy of local memory and its CLUT, the
    // CPU's newer blocks and CLUT rows sent over first.
    bool gpu_holds_now = false;
    auto gpu_decode = [&] {
        for (auto& [okey, o] : b.owned)
            if (o.gpu_newer && o.dirty_begin < t.end && t.begin < o.dirty_end && !HighBitsOf24(psm, o.psm))
                WriteBack(b, o);
        Coherent(b, t.begin, t.end, true);
        ps2gpu::GsTextureDecode d;
        d.tbp = tbp;
        d.tbw = tbw;
        d.psm = psm;
        d.tw = tw;
        d.th = th;
        d.wms = Bits(c.clamp, 0, 2);
        d.wmt = Bits(c.clamp, 2, 2);
        d.minu = Bits(c.clamp, 4, 10);
        d.maxu = Bits(c.clamp, 14, 10);
        d.minv = Bits(c.clamp, 24, 10);
        d.maxv = Bits(c.clamp, 34, 10);
        d.texa_lo = u32(texa & 0x80FF);
        d.ta1 = Bits(texa, 32, 8);
        d.csa = Bits(c.tex0, 56, 5);
        d.levels = mips.count;
        d.auto_levels = auto_levels;
        for (u32 n = 0; n < mips.count; ++n) {
            d.level_tbp[n] = mips.tbp[n];
            d.level_tbw[n] = mips.tbw[n];
        }
        // Through the GPU's CLUT, its rows the GPU lacks sent over first.
        d.clut = nullptr;
        if (clut_rows) {
            b.renderer->ClutRows(gs::TheGs().Clut().data(), b.clut_cpu & ~b.clut_gpu);
            b.clut_gpu |= b.clut_cpu;
        }
        ++g_mutations;
        b.renderer->TextureFromMemory(t.renderer_key, d);
        // PS2HOST_GPU_TEXDUMP=TBP (hex): each decode of a texture there, as the
        // GPU has it, to gpu_tex_<n>_<primitive>.bmp (the CPU's beside it as
        // cpu_tex_<n>.bmp) - what a draw sampled, against the GS model.
        // (The switches read once: a decode is dozens of times a frame.)
        static const char* const texdump = std::getenv("PS2HOST_GPU_TEXDUMP");
        static const bool count_decodes = std::getenv("PS2HOST_GPU_COUNT") != nullptr;
        if (const char* want = texdump) {
            static int dumped = 0;
            if (tbp == u32(std::strtoul(want, nullptr, 16)) && dumped < 64) {
                std::vector<u32> pixels;
                u32 w = 0, h = 0;
                if (b.renderer->ReadTexture(t.renderer_key, &pixels, &w, &h)) {
                    const std::string n = std::to_string(dumped) + "_" + std::to_string(gs::TheGs().primitives());
                    if (std::FILE* raw = std::fopen(("gpu_tex_" + n + ".rgba").c_str(), "wb")) { std::fwrite(pixels.data(), 4, pixels.size(), raw); std::fclose(raw); }
                    std::fprintf(stderr, "[texdump] %s: %ux%u psm %02X, %s\n", n.c_str(), unsigned(w), unsigned(h),
                                 unsigned(psm), gpu_holds_now ? "from the GPU's memory" : "from the CPU's");
                }
                ++dumped;
            }
        }
        if (count_decodes) {
            char key[96];
            std::snprintf(key, sizeof key, "psm %02X tbp %04X tbw %u %ux%u clutrows %d", unsigned(psm), unsigned(tbp),
                          unsigned(tbw), unsigned(tw), unsigned(th), int((clut_rows & ~b.clut_cpu) != 0));
            ++g_decode_kinds[key];
        }
        t.decoded_serial = b.serial;
        ++b.gpu_decodes;
    };
    // The GPU has newer blocks, or the CLUT rows it reads are only there:
    // decoded there without a look at the CPU's copy.
    if (!t.valid && (GpuHolds(b, t.begin, t.end) || (clut_rows & ~b.clut_cpu))) {
        Timed timed(Section::GpuSync);
        const TimelineStep step("sync: a texture decoded on the GPU");
        gpu_holds_now = true;
        gpu_decode();
        t.replaced = t.pack_pending = false;
        b.Validated(&t);
        t.decoded = false;              // the CPU's copy was not read: no hash to compare
    }
    if (!t.valid) {
        Timed timed(Section::GpuSync);
        const TimelineStep step("sync: a texture from the CPU");
        b.cause = 0;
        const u64 before = b.downloads;
        Sync(b, t.begin, t.end, false);
        if (b.downloads != before) b.texture_downloads[psm << 16 | tbw] += b.downloads - before;
        // Games send the same texels again and again (Burnout 3 its textures
        // every frame, through PATH3): decoded again only if its blocks hold
        // something else than when it was last decoded.
        const u64 content = Hash(gs::TheGs().memory.data() + std::size_t(t.begin) * 256,
                                 std::size_t(t.end - t.begin) * 256);
        // Something else: decoded on the GPU all the same (texel by texel on
        // the CPU, the race's streamed textures were a twelfth of the GS
        // thread), the hash kept to compare the next time.
        if (!t.decoded || content != t.content) {
            t.replaced = t.pack_pending = false;
            // PS2HOST_TEXTURE_DUMP=<folder>: each texture the first time it
            // is decoded, named as a pack's replacement for it would be
            // (<name>.bmp; a pack wants it as .png or .dds) - to make one.
            static const char* dump_dir = std::getenv("PS2HOST_TEXTURE_DUMP");
            if (pack || dump_dir)
                t.pack_name = texture_pack::NameOf(gs::TheGs().memory, c.tex0, c.clamp, texa,
                                                   gs::TheGs().Clut().data());
            if (!pack || !Replace(b, t)) gpu_decode();
            else t.decoded_serial = b.serial;
            static std::set<std::string> dumped;
            std::vector<u32> pixels;
            u32 w = 0, h = 0;
            if (dump_dir && !t.replaced && dumped.insert(t.pack_name.Text()).second &&
                b.renderer->ReadTexture(t.renderer_key, &pixels, &w, &h))
                WriteBmp(std::string(dump_dir) + "/" + t.pack_name.Text() + ".bmp", pixels, w, w, h, true);
            t.content = content;
            ++b.decodes;
        } else {
            ++b.unchanged;
            t.decoded_serial = b.serial;
        }
        b.Validated(&t);
        t.decoded = true;
    }
    const u64 renderer_key = t.renderer_key;
    // Keep the cache bounded: the least recently used go - past 4,096 (a race
    // keeps over 2,048 about, and each one evicted came back decoded again) or
    // past the renderer's budget in bytes (a long game's 4,096 large textures,
    // each TEXTURE FILTER its own, took the GPU's whole memory: its next images
    // were not made, the game's surfaces white). Never this draw's own.
    if (!b.texture_budget) {
        b.texture_budget = std::max<u64>(b.renderer->TextureBudget(), u64(1) << 20);
        std::fprintf(stderr, "[gpu] textures kept on the GPU: up to %llu MB\n", (unsigned long long)(b.texture_budget >> 20));
    }
    while (b.textures.size() > 1 && (b.textures.size() > 4096 || b.texture_bytes > b.texture_budget)) {
        const u64 old = b.texture_lru.back();
        if (old == key) break;
        b.texture_lru.pop_back();
        auto found = b.textures.find(old);
        if (found != b.textures.end()) {
            ++g_mutations;
            b.renderer->ReleaseTexture(found->second.renderer_key);
            b.IndexTexture(&found->second, false);
            b.texture_bytes -= std::min(b.texture_bytes, found->second.bytes);
            b.textures.erase(found);
        }
    }
    (void)tw;
    return renderer_key;
}
#endif

/* A moving picture's next image (scene::Image::moving), in the oldest one's place: kMovingDrawn of them at any time.
   One of its own size goes as a replacement does - its texels its own, over the material's. */
u64 MovingTexture(Bridge& b, const scene::Image& image) {
    const u32 height = u32(image.rgba.size() / image.width);
    u64 key;
    if (b.scene_moving.size() < scene::kMovingDrawn) {
        key = b.next_texture++;
    } else {
        key = b.scene_moving.front().second;
        b.scene_moving.pop_front();
    }
    ++g_mutations;
    b.renderer->ReleaseTexture(key);
    // (a replacement's id: the packs' count from 1, a port's from its contents)
    const u64 own = 0x4D4F564945000000ull | (b.scene_moving_uploads++ % scene::kMovingDrawn);
    if (image.own_size) {
        const u32 none = 0x80000000u;
        b.renderer->UploadTexture(key, &none, 1, 1);
        if (b.renderer->UploadReplacement(own, 0, image.width, height, 1, reinterpret_cast<const std::uint8_t*>(image.rgba.data()),
                                          image.rgba.size() * 4))
            b.renderer->UseReplacement(key, own);
    } else {
        b.renderer->UploadTexture(key, image.rgba.data(), image.width, height);
    }
    b.scene_moving.emplace_back(image.key, key);
    scene::MovingDrawn(image.key);
    return key;
}

/* An image SceneTextureFor will find. */
bool SceneImageKnown(const Bridge& b, u64 image_key) {
    if (b.scene_textures.count(image_key)) return true;
    for (const auto& [moving, renderer_key] : b.scene_moving)
        if (moving == image_key) return true;
    return scene::FindImage(image_key) != nullptr;
}

/* `image` with levels made from it below it, up to `levels` (mipgen.comp's: the four texels above averaged, the colour
   weighted by alpha). */
std::vector<u32> WithLevels(const scene::Image& image, u32 levels) {
    std::vector<u32> made = image.rgba;
    u32 w = image.width, h = image.height;
    std::size_t from = 0;                   // (the level above's first row)
    for (u32 n = 1; n < levels; ++n) {
        const u32 lw = std::max(1u, w >> 1), lh = std::max(1u, h >> 1);
        const std::size_t to = made.size() / image.width;
        made.resize(made.size() + std::size_t(lh) * image.width, 0);
        for (u32 y = 0; y < lh; ++y)
            for (u32 x = 0; x < lw; ++x) {
                u32 weighted[3] = {}, plain[3] = {}, alpha = 0;
                for (u32 k = 0; k < 4; ++k) {
                    const u32 sx = std::min(x * 2 + (k & 1), w - 1), sy = std::min(y * 2 + (k >> 1), h - 1);
                    const u32 c = made[(from + sy) * image.width + sx], a = c >> 24;
                    for (int l = 0; l < 3; ++l) {
                        const u32 v = (c >> (8 * l)) & 0xFF;
                        weighted[l] += v * a, plain[l] += v;
                    }
                    alpha += a;
                }
                u32 out = ((alpha + 2) / 4) << 24;
                for (int l = 0; l < 3; ++l)
                    out |= (alpha ? (weighted[l] + alpha / 2) / alpha : (plain[l] + 2) / 4) << (8 * l);
                made[(to + y) * image.width + x] = out;
            }
        from = to;
        w = lw, h = lh;
    }
    return made;
}

/* Levels one below another in rows of the first one's width, as the renderer takes an image with levels: each by itself,
   from level `first` on. */
std::vector<u32> LevelsApart(const std::vector<u32>& rgba, u32 width, u32 height, u32 levels, u32 first = 0) {
    std::vector<u32> apart;
    std::size_t row = 0;
    for (u32 n = 0; n < levels; ++n) {
        const u32 w = std::max(1u, width >> n), h = std::max(1u, height >> n);
        for (u32 y = 0; y < h; ++y, ++row)
            if (n >= first && (row + 1) * width <= rgba.size())
                apart.insert(apart.end(), rgba.begin() + std::ptrdiff_t(row * width), rgba.begin() + std::ptrdiff_t(row * width + w));
    }
    return apart;
}

bool UploadLevels(Bridge& b, u64 id, const std::vector<u32>& rgba, u32 width, u32 height, u32 levels) {
    const std::vector<u32> apart = LevelsApart(rgba, width, height, levels);
    return b.renderer->UploadReplacement(id, 0, width, height, levels, reinterpret_cast<const std::uint8_t*>(apart.data()), apart.size() * 4);
}

/* How many levels a picture of this size is given (a replacement's most: 8). */
u32 LevelsFor(u32 width, u32 height) {
    u32 n = 0;
    while ((2u << n) <= std::min(width, height)) ++n;
    return std::min(8u, n + 1);
}

/* A scene image's own normals and shine, on the GPU while it is drawn. */
void KeepSurface(Bridge& b, Bridge::SceneTexture& t) {
    if (!t.surface || !t.surface->width) return;
    const u64 id = t.surface->key ^ 0x5355524641434500ull;      // (a replacement's id, apart from the others')
    const bool there = b.renderer->HasReplacement(id);
    if (there && t.surfaced) return;
    if (!there && !UploadLevels(b, id, t.surface->rgba, t.surface->width, t.surface->height, t.surface->levels)) return;
    ++g_mutations;
    b.renderer->UseSurface(t.renderer_key, id, t.kind);
    t.surfaced = true;
}

/* A scene image drawn from the finer one it came with, on the GPU while it is drawn. */
void DrawFiner(Bridge& b, Bridge::SceneTexture& t) {
    const u64 id = (t.finer->pixels ? t.finer->pixels : t.finer->key) ^ 0x46494E4552000000ull;        // (a replacement's id, apart from the packs' and the movies')
    if (t.replaced && t.replacement == id && b.renderer->HasReplacement(id)) return;
    const u32 levels = t.finer->levelled ? LevelsFor(t.finer->width, t.finer->height) : 1;
    if (!b.renderer->HasReplacement(id) &&
        !UploadLevels(b, id, levels > 1 ? WithLevels(*t.finer, levels) : t.finer->rgba, t.finer->width, t.finer->height, levels))
        return;
    ++g_mutations;
    b.renderer->UseReplacement(t.renderer_key, id);
    t.replaced = true, t.replacement = id;
}

/* A scene image drawn as the pack in use has it: its replacement, asked for until its file is read, or - turned off
   (Tab) - the game's own pixels again, which its texture still has. */
void ReplaceScene(Bridge& b, Bridge::SceneTexture& t) {
    const bool pack = t.pack_name.bits && texture_pack::Active() && texture_pack::Wanted(t.pack_name.bits);
    const u64 generation = texture_pack::Generation();
    if (t.pack_generation == generation && !(pack && t.pack_pending) &&
        !(t.replaced && !b.renderer->HasReplacement(t.replacement)))
        return;
    t.pack_generation = generation;
    const bool was = t.replaced;
    t.replaced = t.pack_pending = false;
    if (pack && Replace(b, t)) return;
    if (t.finer) return DrawFiner(b, t);
    if (!was) return;
    ++g_mutations;
    b.renderer->UseReplacement(t.renderer_key, 0);
}

/* The renderer's texture for an image of the game's own (a scene::Material's),
   uploaded the first time it is drawn - with `auto_levels` levels made from it
   where it has none. 0: the image not known. */
u64 SceneTextureFor(Bridge& b, u64 image_key, u32 auto_levels) {
    const u64 key = image_key ^ (auto_levels > 1 ? u64(auto_levels) * 0xD6E8FEB86659FD93ull : 0);
    auto found = b.scene_textures.find(key);
    if (found != b.scene_textures.end()) {
        b.scene_lru.splice(b.scene_lru.begin(), b.scene_lru, found->second.lru);
        ReplaceScene(b, found->second);
        KeepSurface(b, found->second);
        return found->second.renderer_key;
    }
    for (const auto& [moving, renderer_key] : b.scene_moving)
        if (moving == image_key) return renderer_key;
    const std::shared_ptr<const scene::Image> image = scene::FindImage(image_key);
    if (!image || !image->width || image->rgba.size() % image->width) return 0;
    if (image->moving) return MovingTexture(b, *image);
    std::vector<u32> made;
    const std::vector<u32>* pixels = &image->rgba;
    if (auto_levels > 1 && image->levels == 1) {
        made = WithLevels(*image, auto_levels);
        pixels = &made;
    }
    // One with levels of its own is drawn from them, as a finer image is: its texture is a small one of them, seen only
    // while the GPU has no room for those.
    std::vector<u32> small_one;
    u32 small_width = image->width;
    if (image->levelled && auto_levels <= 1 && image->levels == 1 && !image->finer) {
        const u32 levels = LevelsFor(image->width, image->height);
        u32 n = 0;
        while (n + 1 < levels && std::max(image->width, image->height) >> n > 256) ++n;
        small_width = std::max(1u, image->width >> n);
        small_one = LevelsApart(WithLevels(*image, n + 1), image->width, image->height, n + 1, n);
        pixels = &small_one;
    }
    // Past its share of the renderer's budget: the least recently drawn go.
    const u64 bytes = u64(pixels->size()) * 4;
    const u64 share = std::max<u64>(b.renderer->TextureBudget() / 4, u64(16) << 20);
    while (!b.scene_lru.empty() && b.scene_bytes + bytes > share) {
        auto old = b.scene_textures.find(b.scene_lru.back());
        b.renderer->ReleaseTexture(old->second.renderer_key);
        b.scene_bytes -= old->second.bytes;
        b.scene_textures.erase(old);
        b.scene_lru.pop_back();
        ++g_mutations;
    }
    Bridge::SceneTexture t;
    t.renderer_key = b.next_texture++;
    t.bytes = bytes;
    b.renderer->UploadTexture(t.renderer_key, pixels->data(), small_width, u32(pixels->size() / small_width));
    if ((g_own_rooms || g_own_figures || g_own_flat) && pixels == &made) {
        // (the own renderer's: each level by itself, not one under another in one image)
        const std::vector<u32> apart = LevelsApart(made, image->width, u32(image->rgba.size() / image->width), auto_levels);
        b.renderer->UploadTextureLevels(t.renderer_key, image->width, u32(image->rgba.size() / image->width), auto_levels,
                                        reinterpret_cast<const std::uint8_t*>(apart.data()), apart.size() * 4);
    }
    b.scene_bytes += bytes;
    ++b.scene_uploads;
    b.scene_lru.push_front(key);
    t.lru = b.scene_lru.begin();
    t.pack_name = image->pack;
    t.finer = pixels == &small_one ? image : image->finer;
    t.surface = image->surface, t.kind = image->kind;
    if (t.finer) t.pack_generation = ~u64(0);       // (looked at now, pack or none)
    ReplaceScene(b, t);
    KeepSurface(b, t);
    b.scene_textures[key] = t;
    return t.renderer_key;
}

// ------------------------------------------------------------------ both

ps2gpu::GsVertex Convert(const gs::Vertex& v, bool fst, u32 tw, u32 th) {
    ps2gpu::GsVertex out{};
    out.x = v.x;
    out.y = v.y;
    out.z = v.z;                    // clamped to the depth format by the caller
    out.r = v.r;
    out.g = v.g;
    out.b = v.b;
    out.a = v.a;
    out.fog = v.fog;
    if (fst) {
        // TW and TH are powers of two: dividing by 16 and by them is scaling
        // by a power of two, which the reciprocal does exactly.
        out.s = float(v.u) * (1.0f / float(16 * tw));
        out.t = float(v.v) * (1.0f / float(16 * th));
        out.q = 1.0f;
    } else {
        out.s = v.s;
        out.t = v.t;
        out.q = v.q;
    }
    return out;
}

/* A primitive as triangles: sprites as two (the second vertex's colour), lines
   and points as one pixel wide quads. */
std::size_t Triangles(const gs::Gs::DrawCall& call, bool fst, u32 tw, u32 th, ps2gpu::GsVertex* v, bool* gouraud) {
    const u32 type = u32(call.prim & 7);
    auto quad = [&](ps2gpu::GsVertex a, ps2gpu::GsVertex b) {
        ps2gpu::GsVertex ab = b, ba = b;
        ab.x = b.x; ab.y = a.y; ab.t = a.t;
        ba.x = a.x; ba.y = b.y; ba.s = a.s;
        a.r = b.r; a.g = b.g; a.b = b.b; a.a = b.a; a.fog = b.fog; a.z = b.z;   // flat: the second vertex's, Z too
        v[0] = a; v[1] = ab; v[2] = ba; v[3] = ab; v[4] = b; v[5] = ba;
        *gouraud = true;
        return std::size_t(6);
    };
    if (type == 6 && call.count >= 2)
        return quad(Convert(call.vertices[0], fst, tw, th), Convert(call.vertices[1], fst, tw, th));
    // Lines and points as the software GS draws them: a pixel per step along
    // the major axis, at the line's position rounded, both ends included. A
    // pixel n is sampled at n, so the band [p - 0.5, p + 0.5) across the line
    // holds exactly the rounded pixel, and the ends reach half a pixel past.
    if (type == 0 && call.count >= 1) {             // a point: its pixel
        ps2gpu::GsVertex a = Convert(call.vertices[call.count - 1], fst, tw, th), b = a;
        a.x -= 0.5f;
        a.y -= 0.5f;
        b.x += 0.5f;
        b.y += 0.5f;
        return quad(a, b);
    }
    if ((type == 1 || type == 2) && call.count >= 2) {   // a line: a band one pixel across
        ps2gpu::GsVertex a = Convert(call.vertices[0], fst, tw, th), b = Convert(call.vertices[1], fst, tw, th);
        const bool flat = std::fabs(b.x - a.x) >= std::fabs(b.y - a.y);
        float& a_major = flat ? a.x : a.y;
        float& b_major = flat ? b.x : b.y;
        const float reach = b_major >= a_major ? 0.5f : -0.5f;
        a_major -= reach;
        b_major += reach;
        ps2gpu::GsVertex a0 = a, a1 = a, b0 = b, b1 = b;
        if (flat) { a0.y -= 0.5f; b0.y -= 0.5f; a1.y += 0.5f; b1.y += 0.5f; }
        else { a0.x -= 0.5f; b0.x -= 0.5f; a1.x += 0.5f; b1.x += 0.5f; }
        v[0] = a0; v[1] = b0; v[2] = a1; v[3] = b0; v[4] = b1; v[5] = a1;
        return 6;
    }
    if (call.count >= 3) {
        for (int i = 0; i < 3; ++i) v[i] = Convert(call.vertices[i], fst, tw, th);
        return 3;
    }
    return 0;
}

void WriteBmp(const std::string& path, const std::vector<u32>& rgba, u32 stride, u32 w, u32 h, bool alpha);

/* PS2HOST_GPU_DUMP_FRAME: the target drawing just left, as it stands. */
void DumpPass(Bridge& s, const std::tuple<u32, u32, u32>& target) {
    const auto [fbp, fbw, psm] = target;
    std::vector<u32> pixels;
    u32 w = 0, h = 0;
    if (!s.renderer->ReadTarget(fbp, fbw, psm, &pixels, &w, &h)) return;
    char name[96];
    std::snprintf(name, sizeof name, "/pass_%03u_%X_%u_%02X.bmp", unsigned(s.pass), unsigned(fbp), unsigned(fbw),
                  unsigned(psm));
    WriteBmp(s.dump_passes + name, pixels, w, std::min(w, 640u), std::min(h, 512u));
}

/* A buffer starting inside another's drawing, at the same width and format
   and a whole row of pages down: that one's image, `offset` rows lower -
   drawn into and sampled at the internal resolution, not a second image
   reconciled with it through memory (at 1x). Burnout 3's splitscreen draws
   player 2's post effects into a frame based at the picture's row 224. */
/* `across`, when given: a target whole pages across into another too (its
   pixels that many to the right) - Burnout 3's glow draws into the second
   page column of its 128-wide strip buffer (D3 of D2). */
Owned* Containing(Bridge& b, u32 fbp, u32 fbw, u32 psm, u32* offset, u32* across = nullptr) {
    // PS2HOST_GPU_NO_CONTAINING=1: each buffer an image of its own (comparisons).
    static const bool off = std::getenv("PS2HOST_GPU_NO_CONTAINING") != nullptr;
    if (off) return nullptr;
    // Inside what a buffer of that width has drawn (in any format), not
    // only its memory: buffers laid end to end (Burnout 3's glow chain,
    // 128x128 each) stay apart.
    const u32 block = fbp * 32;
    bool inside = false;
    for (const auto& [key, o] : b.owned)
        if (!o.depth && o.fbw == fbw && o.begin <= block && block < o.drawn_end) {
            inside = true;
            break;
        }
    if (!inside) return nullptr;
    Owned* best = nullptr;
    for (auto& [key, o] : b.owned) {
        if (o.depth || o.fbw != fbw || o.psm != psm || o.fbp >= fbp) continue;
        const u32 pages_across = (fbp - o.fbp) % std::max(1u, fbw);
        if (pages_across && !across) continue;
        const u32 rows = (fbp - o.fbp) / std::max(1u, fbw) * (Is16(psm) ? 64 : 32);
        if (rows >= o.height || (best && o.fbp < best->fbp)) continue;
        best = &o;
        *offset = rows;
        if (across) *across = pages_across * 64;
    }
    static std::set<std::tuple<u32, u32, u32>> told;
    if (best && told.insert(std::make_tuple(fbp, fbw, psm)).second)
        std::fprintf(stderr, "[gpu] %X/%u/%02X drawn inside %X, %u rows down\n", unsigned(fbp), unsigned(fbw),
                     unsigned(psm), unsigned(best->fbp), unsigned(*offset));
    return best;
}

#if !PS2HOST_NATIVE_ONLY
/* The pixel of an image a word of local memory is ((x | y << 16) + 1; 0
   none): an image's layout inverted, made once a layout (Shuffle). */
struct WordPixels {
    std::tuple<u32, u32, u32, u32, u32> key{~0u, 0, 0, 0, 0};
    std::vector<u32> pixel;
    const std::vector<u32>& For(u32 bp, u32 bw, u32 psm, u32 width, u32 height) {
        const auto k = std::make_tuple(bp, bw, psm, width, height);
        if (k == key) return pixel;
        key = k;
        pixel.assign(1u << 20, 0);
        for (u32 y = 0; y < height; ++y)
            for (u32 x = 0; x < width; ++x) {
                u32 nibble = 0;
                pixel[(gs::Memory::Address(bp, bw, x, y, psm, &nibble) >> 2) & ((1u << 20) - 1)] = (x | y << 16) + 1;
            }
        return pixel;
    }
};
#endif

/* The renderer's DrawTriangles calls (DrawOn), for the fast path's
   DrawTrianglesAgain: its state the last one drawn only if nothing has
   drawn since. */
u64 g_draws = 0;

void DrawOn(Bridge& s, const ps2gpu::GsDrawState& state, const ps2gpu::GsVertex* v, std::size_t n) {
    ++g_draws;
#if PS2HOST_NATIVE_ONLY
    // (what the own renderer does not take: there is no other here)
    static u64 left = 0;
    if (++left <= 8 || left % 100000 == 0)
        std::fprintf(stderr, "[gpu] a draw the own renderer does not take, left out: number %llu, into %X (psm %02X), %s, blend %d (%d %d %d %d), test %d, fog %d, %zu vertices\n",
                     (unsigned long long)left, unsigned(state.fbp), unsigned(state.psm), state.texture_target ? "a picture" : state.textured ? "an image" : "plain",
                     int(state.blend), int(state.a), int(state.b), int(state.c), int(state.d), int(state.alpha_test), int(state.fog), n);
    (void)s, (void)v;
#else
    s.renderer->DrawTriangles(state, v, n);
#endif
}

/* A native draw going through OnDraw (OnNative's): OnDraw's state, target and
   bookkeeping for it, its renderer call the mesh's. */
struct NativeDraw {
    const u32* words;
    u32 count;
    u32 ofx, ofy;           // XYOFFSET as the GS's decoding takes it
    bool drawn;
    bool texture_moved = false;     // its texture a target found inside another (OnDraw's t_offset: the mesh's own
                                    // coordinates know nothing of it)
    const scene::Material* material = nullptr;      // the game's own (scene_draw.h), not the registers'
};
NativeDraw* g_native = nullptr;
u32 g_part = 0;                         // who draws (OnNative's), for the census alone (render_census.h)
const scene::Material* g_declined_material = nullptr;   // a native draw's, its triangles made on the CPU (OnNative)
const scene::Material* g_2d_material = nullptr;     // a 2D packet's own (Draw2D), its primitives through OnDraw as they are
bool g_flat_now = false;                 // a 2D packet's primitives are coming (Draw2D), the own renderer to draw them
bool g_meshes_drawn = false;            // the renderer draws meshes (the bridge's start)
bool g_enhanced_drawn = false;          // ...and their enhanced draws (DrawsEnhancedMeshes)
std::unordered_set<u64> g_meshes;       // the meshes the renderer holds (UploadMesh), by key
/* The own renderer's meshes (scene_own.h): those known to it, or known not to be its own. */
std::unordered_map<u64, scene_own::MeshFacts> g_own_meshes;
void OwnMesh(Bridge& s, u64 key, const u32* quads, u32 quad_count, const u32* indices, u32 index_count) {
    if (!g_own_rooms) return;
    static std::vector<ps2gpu::scene::Vertex> vertices;
    scene_own::MeshFacts& facts = g_own_meshes[key];
    if (scene_own::MeshOf(quads, quad_count, indices, index_count, &vertices, &facts))
        s.renderer->UploadSceneMesh(key, vertices.data(), vertices.size(), indices, index_count);
}
void OwnFigureMesh(Bridge& s, u64 key, const u32* quads, u32 quad_count, const u32* indices, u32 index_count) {
    if (!g_own_figures) return;
    static std::vector<ps2gpu::scene::FigureVertex> vertices;
    scene_own::MeshFacts& facts = g_own_meshes[key];
    if (scene_own::FigureMeshOf(quads, quad_count, indices, index_count, &vertices, &facts))
        s.renderer->UploadSceneFigure(key, vertices.data(), vertices.size(), indices, index_count);
}
void OwnMeshGone(Bridge& s, u64 key) {
    const auto found = g_own_meshes.find(key);
    if (found == g_own_meshes.end()) return;
    if (found->second.most_alpha >= 0.0f) s.renderer->ReleaseSceneMesh(key);
    g_own_meshes.erase(found);
}
#if !PS2HOST_NATIVE_ONLY
/* The rooms and characters drawn by the other renderer from here on: why. */
void NoOwnRenderer(const char* why) {
    if (g_own_rooms || g_own_figures || g_own_flat) std::fprintf(stderr, "[own renderer] off: %s - the other one draws\n", why);
    g_own_rooms = false, g_own_figures = false, g_own_flat = false;
}
#endif
/* A room's draw by the own renderer. False: it is not one of its own. `chosen`: its triangles are not the whole mesh's. */
bool OwnRoom(Bridge& s, const ps2gpu::GsDrawState& state, u64 key, const float* header, const u32* indices, u32 index_count, float casts = 0.0f, bool unseen = false) {
    ps2gpu::scene::Draw draw;
    bool nothing = false;
#if !PS2HOST_NATIVE_ONLY                   // (else: what that pipeline would draw is missing, the rest is there)
    if (ps2gpu::SceneBroken()) return NoOwnRenderer("a pipeline of its could not be made"), false;
#endif
    if (!scene_own::Wanted(key)) return false;
    const auto mesh = g_own_meshes.find(key);
    auto why = ps2gpu::scene::Declined::kMesh;
    if (mesh != g_own_meshes.end() && scene_own::Drawable(mesh->second, indices, index_count)) why = scene_own::DrawOf(state, header, mesh->second, &draw, &nothing);
    scene_own::Count(why, state);
    if (why != ps2gpu::scene::Declined::kNo) return false;
    if (nothing) return true;
    draw.mesh = key, draw.casts = casts, draw.unseen = unseen;
    ps2gpu::scene::Extra extra;
    extra.indices = indices, extra.index_count = index_count;
    s.renderer->DrawScene(state, draw, extra);
    return true;
}
/* A character's likewise; `indices`: the triangles chosen for this draw, or null - its mesh's. */
bool OwnFigure(Bridge& s, const ps2gpu::GsDrawState& state, u64 key, const float* header, u32 quads, const u32* indices, u32 index_count) {
    ps2gpu::scene::Draw draw;
    ps2gpu::scene::FigureLight light;
    ps2gpu::scene::Extra extra;
#if !PS2HOST_NATIVE_ONLY
    if (ps2gpu::SceneBroken()) return NoOwnRenderer("a pipeline of its could not be made"), false;
#endif
    if (!scene_own::Wanted(key)) return false;
    const auto mesh = g_own_meshes.find(key);
    auto why = ps2gpu::scene::Declined::kMesh;
    if (mesh != g_own_meshes.end() && scene_own::Drawable(mesh->second, indices, index_count))
        why = scene_own::FigureOf(state, header, quads, mesh->second, &draw, &light, &extra);
    scene_own::Count(why, state);
    if (why != ps2gpu::scene::Declined::kNo) return false;
    draw.mesh = key;
    extra.indices = indices, extra.index_count = index_count;
    s.renderer->DrawScene(state, draw, extra);
    return true;
}

/* Its payload: [0] flags (1 a mesh to upload, 2 every mesh released first), [1-2] the key, [3-4] the tag's
   PRIM, [5-128] the header (VU1 rows 0-23, vf11-vf17); with 1: [129] quadwords, [130] indices, the quadwords,
   the indices. */
// (the header: rows 0-23 and vf11-vf17, 124 words, then the two kept vertices' packet words, 24)
// (and the enhanced draws' ext, 48: gs_mesh_enhanced.glsl)
constexpr u32 kNativeHeaderWords = 196, kNativeHead = 5 + kNativeHeaderWords;

/* A room payload's own triangles for this draw (flag 8: last, after the upload's place - a count, then the
   indices), or none. */
const u32* RoomDrawIndices(const u32* words, u32 count, u32* n) {
    if (!(words[0] & 8) || (words[0] & 0x100)) return nullptr;
    u32 at = kNativeHead;
    if ((words[0] & 1) && count >= kNativeHead + 2) at += 2 + words[kNativeHead] * 4 + words[kNativeHead + 1];
    if (count < at + 1 || count < at + 1 + words[at]) return nullptr;
    *n = words[at];
    return words + at + 1;
}

/* The mesh drawn in `state` (OnDraw's), its places moved as OnDraw moves a
   primitive's (x_offset, y_offset: XYOFFSET less them). */
/* The characters' payload (flag 0x100): [0] flags, [1-2] the key, [3-4] the tag's PRIM, [5] the header's
   quadwords H (gs_mesh_chars.vert's: vf00-vf21, rows 11-13, misc - the bridge's XYOFFSET in its x and y -,
   the matrices' rows), [6] this draw's indices N, the header (4H words), the indices; with 1: the vertices'
   quadwords Q, the vertices (five quadwords each). With 0x200 too: RenderWare's (gs_mesh_rw.vert, ps2host/
   rw_native.h: the header's misc its first quadword, the vertices of the program's own size). */
bool NativeCharacters(Bridge& s, const ps2gpu::GsDrawState& state, u32 x_offset, u32 y_offset) {
    const NativeDraw& n = *g_native;
    if (n.count < 7) return false;
    const u64 key = u64(n.words[1]) | u64(n.words[2]) << 32;
    const u32 quads = n.words[5], indices = n.words[6];
    if (n.count < 7 + quads * 4 + indices || quads * 4 > ps2gpu::GsRenderer::kMeshHeaderMost) return false;
    if (!g_meshes.count(key)) return false;
#if !PS2HOST_NATIVE_ONLY
    if (!s.renderer->MeshDrawable(state)) return false;
#endif
    static std::vector<float> header;
    header.resize(std::size_t(quads) * 4);
    std::memcpy(header.data(), n.words + 7, header.size() * 4);
    const bool rw = (n.words[0] & 0x200) != 0;
    const u32 misc = rw ? ps2host::rw_native::kRwMisc : 25;
    header[misc * 4 + 0] = float(n.ofx) - 16.0f * float(x_offset);
    header[misc * 4 + 1] = float(n.ofy) - 16.0f * float(y_offset);
    // (the triangles chosen by the port, or the mesh's; those the GPU would judge are the other renderer's)
    const bool chosen = indices || !(n.words[0] & scene::kPayloadMeshIndices);
    if (g_own_figures && !rw && !(n.words[0] & scene::kPayloadJudged) && !(chosen && !indices) &&
        OwnFigure(s, state, key, header.data(), quads, chosen ? n.words + 7 + quads * 4 : nullptr, chosen ? indices : 0)) {
        ++g_draws;
        return true;
    }
#if PS2HOST_NATIVE_ONLY
    return false;
#else
    ps2gpu::GsRenderer::MeshCall mc;
    mc.program = rw ? ps2gpu::GsRenderer::kMeshRenderWare : ps2gpu::GsRenderer::kMeshCharacters;
    mc.header = header.data();
    mc.header_floats = header.size();
    if (n.words[0] & scene::kPayloadJudged) {
        // (gs_mesh_chars.vert's misc.z)
        u32 z;
        std::memcpy(&z, &header[misc * 4 + 2], 4);
        z |= 1u << 17 | (n.words[0] & scene::kPayloadJudgedMore ? 1u << 18 : 0);
        std::memcpy(&header[misc * 4 + 2], &z, 4);
        mc.judged = 3;
    } else if (indices || !(n.words[0] & scene::kPayloadMeshIndices)) {       // (else the mesh's own)
        mc.indices = n.words + 7 + quads * 4;
        mc.index_count = indices;
    }
    ++g_draws;
    s.renderer->DrawMeshWith(state, key, mc);
    return true;
#endif
}

/* A native draw declined (drawn some other way): why, and the state it had, for the first few - an item picked
   up froze the GPU twice right after one (2026-11-11), the item's picture drawn into an image of its own. */
void NoteDeclined(const char* why, const ps2gpu::GsDrawState& state, const NativeDraw& n) {
    static int told = 0;
    if (told++ >= 24) return;
    std::fprintf(stderr,
                 "[gpu] native draw declined (%s): %s, target %X/%u psm %02X %ux%u, texture %s%X, sprite %d, alpha test %d "
                 "(atst %u afail %u), %u words\n",
                 why, (n.words[0] & 0x100) ? "characters" : "room", unsigned(state.fbp), unsigned(state.fbw),
                 unsigned(state.psm), unsigned(state.width), unsigned(state.height),
                 state.texture_target ? "target " : "memory ", unsigned(state.texture_target ? state.tex_fbp : 0),
                 int(state.sprite), int(state.alpha_test), unsigned(state.atst), unsigned(state.afail), unsigned(n.count));
    std::fflush(stderr);
}

bool NativeMesh(Bridge& s, const ps2gpu::GsDrawState& state, u32 x_offset, u32 y_offset, const gs::Context& c) {
    const NativeDraw& n = *g_native;
    // (a target sampled as the texture: brought up to date over the whole texture (OnDraw) - but one found inside
    // another target, its rows lower, the mesh's coordinates would need moving too: the packet's way)
    if (state.texture_target && n.texture_moved) {
        NoteDeclined("its texture a target inside another", state, n);
        return false;
    }
    if (n.words[0] & 0x100) {
        const bool drawn = NativeCharacters(s, state, x_offset, y_offset);
        if (!drawn) NoteDeclined("the characters' declined", state, n);
        return drawn;
    }
    const u64 key = u64(n.words[1]) | u64(n.words[2]) << 32;
    if (!g_meshes.count(key)) {
        NoteDeclined("its mesh not held", state, n);
        return false;
    }
#if !PS2HOST_NATIVE_ONLY
    if (!s.renderer->MeshDrawable(state)) {
        NoteDeclined("not drawable so (feedback, the shader's blending, two passes or a sprite)", state, n);
        return false;
    }
#endif
    float header[ps2gpu::GsRenderer::kMeshHeaderFloats] = {};
    std::memcpy(header, n.words + 5, 124 * 4);
    (void)c;
    header[124] = float(n.ofx) - 16.0f * float(x_offset);
    header[125] = float(n.ofy) - 16.0f * float(y_offset);
    header[126] = 1.0f;                 // (the mesh's first two vertices the kept, below)
    std::memcpy(header + 128, n.words + 5 + 124, 24 * 4);
    std::memcpy(header + ps2gpu::GsRenderer::kMeshRoomExt, n.words + 5 + 148, 48 * 4);
    ++g_draws;
    // (triangles across the guard band among them: all of the mesh, which the own renderer has the GPU cut)
    const bool whole = !(n.words[0] & 8) || (n.words[0] & scene::kPayloadClipped);
    u32 draw_count = 0;
    const u32* const draw = RoomDrawIndices(n.words, n.count, &draw_count);
    float casts = 0.0f;
    if (n.words[0] & scene::kPayloadCasts) std::memcpy(&casts, n.words + scene::kPayloadCastsAt, 4), header[128] = 0.0f;
    const bool unseen = casts < 0.0f;
    if (g_own_rooms && (whole || (draw && draw_count)) &&
        OwnRoom(s, state, key, header, whole ? nullptr : draw, whole ? 0 : draw_count, std::fabs(casts), unseen))
        return true;
    if (unseen) return true;
#if PS2HOST_NATIVE_ONLY
    if (draw && !draw_count) return true;
    NoteDeclined("not the own renderer's", state, n);
    return false;
#else
    if (draw) {
        ps2gpu::GsRenderer::MeshCall mc;
        mc.program = ps2gpu::GsRenderer::kMeshRoom;
        mc.header = header;
        mc.header_floats = ps2gpu::GsRenderer::kMeshHeaderFloats;
        mc.indices = draw;
        mc.index_count = draw_count;
        if (draw_count) s.renderer->DrawMeshWith(state, key, mc);
        return true;
    }
    s.renderer->DrawMesh(state, key, header);
    return true;
#endif
}

#if !PS2HOST_NATIVE_ONLY
/* A sprite's Z into its own colour target's memory (OnDraw's z_as_colour),
   drawn into that target itself: a Z format's page is a 32-bit colour
   page with its 32x16 quarters swapped (the block index's bits 3 and 4), so
   each quarter of the sprite is drawn, as the Z's bytes, where its memory is
   in the target - not into an image of its own in the Z format, which the
   target and it then took turns to bring up to date through memory. The
   race's glow lays its threshold down so, 32 columns as colour and the 32
   next to them as Z: twenty such sprites a frame, each a write-back and a
   reload of both (~110 a frame). Only a sprite of one Z, the target's own
   32-bit image, the view and the target over the same pages - checked by
   each quarter's corners. False: drawn as before. */
bool ZIntoColour(Bridge& s, Owned& target, const ps2gpu::GsDrawState& state, u32 zpsm, const ps2gpu::GsVertex* v,
                 std::size_t n, int x_offset, int y_offset) {
    static const bool off = std::getenv("PS2HOST_GPU_Z_VIEWS") != nullptr;
    if (off || !state.sprite_prim || n != 6 || (zpsm != gs::PSMZ24 && zpsm != gs::PSMZ32)) return false;
    if (target.psm != gs::PSMCT32 || target.fbp != state.fbp || target.fbw != state.fbw) return false;
    for (std::size_t i = 1; i < n; ++i)
        if (v[i].z != v[0].z) return false;
    // In the Z's own view: the target's pixels moved back (Containing).
    float lx = v[0].x, hx = v[0].x, ly = v[0].y, hy = v[0].y;
    for (std::size_t i = 1; i < n; ++i) {
        lx = std::min(lx, v[i].x);
        hx = std::max(hx, v[i].x);
        ly = std::min(ly, v[i].y);
        hy = std::max(hy, v[i].y);
    }
    lx -= float(x_offset), hx -= float(x_offset), ly -= float(y_offset), hy -= float(y_offset);
    // The pixels it covers (their centres inside), inside the scissor.
    const int x0 = std::max(int(std::ceil(lx - 0.5f)), state.scissor_x0 - x_offset);
    const int x1 = std::min(int(std::ceil(hx - 0.5f)), state.scissor_x1 + 1 - x_offset);
    const int y0 = std::max(int(std::ceil(ly - 0.5f)), state.scissor_y0 - y_offset);
    const int y1 = std::min(int(std::ceil(hy - 0.5f)), state.scissor_y1 + 1 - y_offset);
    if (x0 < 0 || y0 < 0) return false;
    if (x1 <= x0 || y1 <= y0) return true;
    // Each quarter of a page it reaches: its corners where the target has
    // their memory, the same move for both - found once for each place (the
    // map of the target's words is remade for each target, and splitscreen's
    // two took turns: 15% of the GS thread).
    struct Piece { int x0, y0, x1, y1, dx, dy; };
    struct Found { bool ok; std::vector<Piece> pieces; };
    static std::map<std::tuple<u32, u32, u32, u32, u32, u32, int, int, int, int>, Found> found;
    const auto key = std::make_tuple(target.fbp, target.fbw, target.width | target.height << 16, state.zbp, state.fbw,
                                     zpsm, x0, y0, x1, y1);
    auto known = found.find(key);
    if (known == found.end()) {
        static WordPixels words;
        const std::vector<u32>& pixel =
            words.For(target.fbp * 32, target.fbw, gs::PSMCT32, target.width, target.height);
        auto where = [&](int x, int y, int* cx, int* cy) {
            u32 nibble = 0;
            const u32 p = pixel[(gs::Memory::Address(state.zbp * 32, state.fbw, u32(x), u32(y), zpsm, &nibble) >> 2) &
                                ((1u << 20) - 1)];
            if (!p) return false;
            *cx = int((p - 1) & 0xFFFF);
            *cy = int((p - 1) >> 16);
            return true;
        };
        Found f{true, {}};
        for (int ty = y0 / 16 * 16; ty < y1 && f.ok; ty += 16)
            for (int tx = x0 / 32 * 32; tx < x1 && f.ok; tx += 32) {
                Piece q{std::max(x0, tx), std::max(y0, ty), std::min(x1, tx + 32), std::min(y1, ty + 16), 0, 0};
                int ax, ay, bx, by;
                if (!where(q.x0, q.y0, &ax, &ay) || !where(q.x1 - 1, q.y1 - 1, &bx, &by)) {
                    f.ok = false;
                    break;
                }
                q.dx = ax - q.x0;
                q.dy = ay - q.y0;
                if (bx - (q.x1 - 1) != q.dx || by - (q.y1 - 1) != q.dy) f.ok = false;
                else f.pieces.push_back(q);
            }
        if (found.size() > 4096) found.clear();
        known = found.emplace(key, std::move(f)).first;
    }
    if (!known->second.ok) return false;
    const std::vector<Piece>& pieces = known->second.pieces;
    ps2gpu::GsDrawState zs;
    zs.fbp = target.fbp;
    zs.fbw = target.fbw;
    zs.psm = gs::PSMCT32;
    zs.width = target.width;
    zs.height = target.height;
    zs.scissor_x0 = 0;
    zs.scissor_y0 = 0;
    zs.scissor_x1 = int(target.width) - 1;
    zs.scissor_y1 = int(target.height) - 1;
    zs.gouraud = false;
    if (zpsm == gs::PSMZ24) zs.fbmsk = 0xFF000000u;
    const u32 z = v[0].z;
    for (const Piece& q : pieces) {
        ps2gpu::GsVertex corner{};
        corner.z = 0;
        corner.r = u8(z);
        corner.g = u8(z >> 8);
        corner.b = u8(z >> 16);
        corner.a = u8(z >> 24);
        corner.q = 1;
        const float ax = float(q.x0 + q.dx), ay = float(q.y0 + q.dy);
        const float bx = float(q.x1 + q.dx), by = float(q.y1 + q.dy);
        ps2gpu::GsVertex quad[6] = {corner, corner, corner, corner, corner, corner};
        quad[0].x = ax, quad[0].y = ay;
        quad[1].x = bx, quad[1].y = ay;
        quad[2].x = ax, quad[2].y = by;
        quad[3].x = bx, quad[3].y = ay;
        quad[4].x = bx, quad[4].y = by;
        quad[5].x = ax, quad[5].y = by;
        DrawOn(s, zs, quad, 6);
        Drew(s, target, u32(q.x0 + q.dx), u32(q.x1 + q.dx), u32(q.y1 + q.dy), u32(q.y0 + q.dy));
    }
    return true;
}

/* GsShuffle: a sprite into a 16-bit view of a 32-bit target, its texels a
   16-bit view of the depth buffer, copied 1:1, done on the target's image
   (ChannelShuffle) - not a 16-bit image of its own, its write-back and the
   target's reload. Burnout 3's fog puts its depth into the picture's alpha
   so, 40 sprites a frame: the 16-bit image, its write-back, the picture's,
   the depth buffer's and two reloads, all at the internal resolution, were
   most of the fog's cost. Only what it does exactly as the GS would: the
   texel unchanged (DECAL, TCC; no blend, or one that gives Cs; no fog), no
   test that could fail and no Z written, nearest texels at their centres,
   inside the texture; the view and the texture at the start of the target
   and the depth buffer or whole pages into them (Containing; Burnout 3's
   player 2); each pixel and texel inside their images, a Z24 texel's top
   byte (not in the image) never read - checked once for each sprite's place.
   False: drawn as it is. PS2HOST_GPU_NO_SHUFFLE: never. */
bool Shuffle(Bridge& s, const gs::Gs::DrawCall& call, const gs::Context& c, u32 frame_psm) {
    static const bool off = std::getenv("PS2HOST_GPU_NO_SHUFFLE") != nullptr;
    if (off || call.count < 2 || !s.renderer->CanShuffle()) return false;
    const u32 tex_psm = Bits(c.tex0, 20, 6);
    if (tex_psm != gs::PSMZ16 && tex_psm != gs::PSMZ16S) return false;
    if (!Bits(c.tex0, 34, 1) || Bits(c.tex0, 35, 2) != 1) return false;          // TCC, DECAL
    if ((call.prim >> 5) & 1 || !((call.prim >> 8) & 1)) return false;          // no fog; UV
    if (((call.prim >> 6) & 1) && !(Bits(c.alpha, 0, 2) == Bits(c.alpha, 2, 2) && Bits(c.alpha, 6, 2) == 0))
        return false;                                                           // blending to Cs alone
    const u64 test = c.test;
    if (Bits(test, 14, 1)) return false;                                        // DATE
    if (Bits(test, 0, 1) && !(Bits(test, 1, 3) == 1 || (Bits(test, 1, 3) == 0 && Bits(test, 12, 2) == 1)))
        return false;                                                           // ATST ALWAYS, or NEVER with FB_ONLY
    if (Bits(test, 16, 1) && Bits(test, 17, 2) != 1) return false;              // ZTST ALWAYS
    if (!Bits(c.zbuf, 32, 1)) return false;                                     // ZMSK
    if (Bits(c.tex1, 5, 4)) return false;                                       // MMAG, MMIN nearest
    const gs::Vertex& a = call.vertices[0];
    const gs::Vertex& b = call.vertices[1];
    const gs::Vertex& lo = a.x <= b.x ? a : b;
    const gs::Vertex& hi = a.x <= b.x ? b : a;
    const gs::Vertex& top = a.y <= b.y ? a : b;
    const gs::Vertex& bottom = a.y <= b.y ? b : a;
    if (lo.x != std::floor(lo.x) || hi.x != std::floor(hi.x) || top.y != std::floor(top.y) ||
        bottom.y != std::floor(bottom.y) || lo.x < 0 || top.y < 0)
        return false;
    const int x0 = int(lo.x), x1 = int(hi.x), y0 = int(top.y), y1 = int(bottom.y);
    if ((lo.u & 15) != 8 || (top.v & 15) != 8 || int(hi.u) - int(lo.u) != (x1 - x0) * 16 ||
        int(bottom.v) - int(top.v) != (y1 - y0) * 16)
        return false;
    const int du = int(lo.u >> 4) - x0, dv = int(top.v >> 4) - y0;
    // The pixels drawn: the sprite inside the scissor.
    const int qx0 = std::max(x0, int(Bits(c.scissor, 0, 11))), qx1 = std::min(x1, int(Bits(c.scissor, 16, 11)) + 1);
    const int qy0 = std::max(y0, int(Bits(c.scissor, 32, 11))), qy1 = std::min(y1, int(Bits(c.scissor, 48, 11)) + 1);
    if (qx1 <= qx0 || qy1 <= qy0) return true;                                  // nothing drawn
    const int tw = 1 << std::min(Bits(c.tex0, 26, 4), 10u), th = 1 << std::min(Bits(c.tex0, 30, 4), 10u);
    if (qx0 + du < 0 || qy0 + dv < 0 || qx1 + du > tw || qy1 + dv > th) return false;
    const u32 fbp = Bits(c.frame, 0, 9), fbw = std::max(1u, Bits(c.frame, 16, 6));
    const u32 tbp = Bits(c.tex0, 0, 14), tbw = std::max(1u, Bits(c.tex0, 14, 6));
    if (tbp % 32) return false;
    Owned* target = nullptr;
    if (auto at = s.owned.find(std::make_tuple(fbp, fbw, u32(gs::PSMCT32), false)); at != s.owned.end())
        target = &at->second;
    u32 down = 0;
    if (!target) target = Containing(s, fbp, fbw, gs::PSMCT32, &down);
    if (!target || !target->width) return false;
    // The depth buffer the texture starts in: at its ZBP, or whole pages in.
    Owned* depth = nullptr;
    for (auto& [k, o] : s.owned)
        if (o.depth && o.width && o.fbw == tbw && (o.psm == gs::PSMZ24 || o.psm == gs::PSMZ32) && o.fbp <= tbp / 32 &&
            (tbp / 32 - o.fbp) % tbw == 0 && (tbp / 32 - o.fbp) / tbw * 32 < o.height &&
            (!depth || o.fbp > depth->fbp))
            depth = &o;
    if (!depth) return false;
    Owned& t = *target;
    Owned& z = *depth;
    const u32 zpsm = z.psm;
    // Each pixel's word in the target's image, each texel's in the depth
    // buffer's, a Z24 texel's top half never read: once for each place.
    static std::map<std::tuple<u32, u32, u32, u32, u32, u32, int, int, int, int, int, int, u32, u32>, bool> verdicts;
    const auto key = std::make_tuple(fbp | t.fbp << 16, fbw, frame_psm, tbp | z.fbp << 16, tbw, tex_psm, qx0, qy0,
                                     qx1, qy1, du, dv, t.width | t.height << 16, z.width | z.height << 16 | zpsm << 28);
    auto known = verdicts.find(key);
    if (known == verdicts.end()) {
        static WordPixels target_words, depth_words;
        const std::vector<u32>& tw32 = target_words.For(t.fbp * 32, fbw, gs::PSMCT32, t.width, t.height);
        const std::vector<u32>& zw32 = depth_words.For(z.fbp * 32, tbw, zpsm, z.width, z.height);
        bool ok = true;
        for (int y = qy0; y < qy1 && ok; ++y)
            for (int x = qx0; x < qx1 && ok; ++x) {
                u32 nibble = 0;
                const u32 dst = gs::Memory::Address(fbp * 32, fbw, u32(x), u32(y), frame_psm, &nibble);
                const u32 src = gs::Memory::Address(tbp, tbw, u32(x + du), u32(y + dv), tex_psm, &nibble);
                ok = tw32[(dst >> 2) & ((1u << 20) - 1)] && zw32[(src >> 2) & ((1u << 20) - 1)] &&
                     !(zpsm == gs::PSMZ24 && (src & 2));
            }
        if (verdicts.size() > 4096) verdicts.clear();
        known = verdicts.emplace(key, ok).first;
    }
    if (!known->second) return false;
    const u32 fbmsk = u32(c.frame >> 32);
    u32 write16 = 0;
    for (u32 k = 0; k < 5; ++k) {
        if (!((fbmsk >> (3 + k)) & 1)) write16 |= 1u << k;
        if (!((fbmsk >> (11 + k)) & 1)) write16 |= 1u << (5 + k);
        if (!((fbmsk >> (19 + k)) & 1)) write16 |= 1u << (10 + k);
    }
    if (!(fbmsk >> 31)) write16 |= 0x8000;
    if (!write16) return true;
    Use(s, t.fbp, fbw, gs::PSMCT32, false, t.width, t.height, 1);       // (growing neither)
    Use(s, z.fbp, tbw, zpsm, true, z.width, z.height, 1);
    ps2gpu::GsShuffle sh;
    sh.fbp = t.fbp;
    sh.fbw = fbw;
    sh.view_fbp = fbp;
    sh.view_psm = frame_psm;
    sh.x0 = qx0;
    sh.y0 = qy0;
    sh.x1 = qx1;
    sh.y1 = qy1;
    sh.du = du;
    sh.dv = dv;
    sh.tbp = tbp;
    sh.tbw = tbw;
    sh.tex_psm = tex_psm;
    sh.zbp = z.fbp;
    sh.zwidth = z.width;
    sh.zheight = z.height;
    sh.write16 = write16;
    sh.ta0 = Bits(call.texa, 0, 8);
    sh.ta1 = Bits(call.texa, 32, 8);
    sh.aem = Bits(call.texa, 15, 1) != 0;
    sh.fba = Bits(c.fba, 0, 1) != 0;
    s.renderer->ChannelShuffle(sh);
    // The 32-bit pages the 16-bit ones are (a page each way: 64 by 64 16-bit
    // pixels, 64 by 32 32-bit ones).
    Drew(s, t, u32(qx0) / 64 * 64, (u32(qx1) + 63) / 64 * 64, down + (u32(qy1) + 63) / 64 * 32,
         down + u32(qy0) / 64 * 32);
    return true;
}
#endif

/* A PC effect (gs.h's on_effect): the run register's value - the effect in
   bits 0-7, its flags in 8-31 - and the 14 parameters: 0 FRAME, 1 ZBUF (the
   target and depth buffer it works on, as the game draws the view; a ZBUF
   of 0 none), 2 the view's rectangle (x0, y0, x1, y1: 16 bits each, ends
   exclusive), 3-13 the effect's own 22 floats (two a parameter, the low
   word first). Each image found as a draw finds its own - player 2's
   target rows into player 1's - brought up to date, the effect run on the
   GPU in turn with the draws, and the target then newer than memory. */
void OnEffect(u64 run, const u64* p) {
    Bridge& s = *g_bridge;
    static const bool log = std::getenv("PS2HOST_EFFECT_LOG") != nullptr;
    const u32 fbp = Bits(p[0], 0, 9), fbw = std::max(1u, Bits(p[0], 16, 6)), psm = Bits(p[0], 24, 6);
    auto skip = [&](const char* why) {
        if (log) std::fprintf(stderr, "[effect] %u on %X/%u/%02X skipped: %s\n", unsigned(run & 0xFF), unsigned(fbp),
                              unsigned(fbw), unsigned(psm), why);
    };
    if (!s.primary || !s.renderer->CanRunEffects()) return skip("no effects here");
    static const bool off = std::getenv("PS2HOST_GPU_NO_EFFECTS") != nullptr;
    if (off) return;
    // PS2HOST_EFFECT_SKIP=1,3: those effects not run (what each costs).
    static const std::string skips = std::getenv("PS2HOST_EFFECT_SKIP") ? std::getenv("PS2HOST_EFFECT_SKIP") : "";
    if (!skips.empty() && ("," + skips + ",").find("," + std::to_string(run & 0xFF) + ",") != std::string::npos)
        return;
    if (psm != gs::PSMCT32 && psm != gs::PSMCT24) return skip("its format");
    u32 down = 0;
    Owned* target = nullptr;
    if (auto at = s.owned.find(std::make_tuple(fbp, fbw, psm, false)); at != s.owned.end() && at->second.width)
        target = &at->second;
    if (!target) target = Containing(s, fbp, fbw, psm, &down);
    if (!target || !target->width) return skip("no target");
    Owned* depth = nullptr;
    if (p[1]) {
        const u32 zbp = Bits(p[1], 0, 9), zpsm = 0x30 | Bits(p[1], 24, 4);
        // Its depth buffer: at ZBP, or as many pages into one as the
        // target's rows are into its own (player 2's).
        const u32 pages = fbp - target->fbp;
        for (u32 shift : {0u, pages}) {
            if (shift > zbp) continue;
            auto at = s.owned.find(std::make_tuple(zbp - shift, fbw, zpsm, true));
            if (at != s.owned.end() && at->second.width) {
                depth = &at->second;
                break;
            }
        }
    }
    ps2gpu::GsEffect e;
    e.id = ps2gpu::GsEffectId(u32(run & 0xFF));
    e.flags = u32(run >> 8) & 0xFFFFFF;
    e.fbp = target->fbp;
    e.fbw = target->fbw;
    e.psm = target->psm;
    const u32 x0 = Bits(p[2], 0, 16), y0 = Bits(p[2], 16, 16), x1 = Bits(p[2], 32, 16), y1 = Bits(p[2], 48, 16);
    e.x0 = int(std::min(x0, target->width));
    e.x1 = int(std::min(x1, target->width));
    e.y0 = int(std::min(y0 + down, target->height));
    e.y1 = int(std::min(y1 + down, target->height));
    if (e.x1 <= e.x0 || e.y1 <= e.y0) {
        if (log) std::fprintf(stderr, "[effect] %u: an empty view (%u,%u)-(%u,%u) in %ux%u\n", unsigned(run & 0xFF),
                              unsigned(x0), unsigned(y0), unsigned(x1), unsigned(y1), unsigned(target->width),
                              unsigned(target->height));
        return;
    }
    for (int i = 0; i < 11; ++i) {
        const u32 lo = u32(p[3 + i]), hi = u32(p[3 + i] >> 32);
        std::memcpy(&e.params[2 * i], &lo, 4);
        std::memcpy(&e.params[2 * i + 1], &hi, 4);
    }
    // PS2HOST_EFFECT_SET=id.n=value,...: parameter n of effect id set (to
    // tune an effect on a capture's replay); PS2HOST_EFFECT_LOG=1 tells
    // each effect run.
    static const std::vector<std::tuple<u32, u32, float>> sets = [] {
        std::vector<std::tuple<u32, u32, float>> list;
        const char* env = std::getenv("PS2HOST_EFFECT_SET");
        for (const char* at = env; at && *at;) {
            unsigned id = 0, n = 0;
            float value = 0;
            if (std::sscanf(at, "%u.%u=%f", &id, &n, &value) == 3 && n < 22) list.emplace_back(id, n, value);
            at = std::strchr(at, ',');
            if (at) ++at;
        }
        return list;
    }();
    for (const auto& [id, n, value] : sets)
        if (id == u32(e.id)) e.params[n] = value;
    if (log) {
        std::fprintf(stderr, "[effect] %u on %X/%u/%02X rows %u down, (%d,%d)-(%d,%d), depth %s:", unsigned(e.id),
                     unsigned(fbp), unsigned(fbw), unsigned(psm), unsigned(down), int(x0), int(y0), int(x1), int(y1),
                     depth ? "yes" : "no");
        for (float v : e.params) std::fprintf(stderr, " %g", v);
        std::fprintf(stderr, "\n");
    }
    Use(s, target->fbp, target->fbw, target->psm, false, target->width, target->height, 1);   // (growing neither)
    if (depth) {
        Use(s, depth->fbp, depth->fbw, depth->psm, true, depth->width, depth->height, 1);
        e.depth = true;
        e.zbp = depth->fbp;
        e.zwidth = depth->width;
        e.zheight = depth->height;
    }
    ++g_draws;
    s.renderer->RunEffect(e);
    // The view's scene depth saved (and AO before the fog): what follows its
    // glow, grade or blur may be a soft particle.
    if (e.id == ps2gpu::GsEffectId::kSceneDepth || e.id == ps2gpu::GsEffectId::kOcclusion) g_after_effects = false;
    if (e.id == ps2gpu::GsEffectId::kSceneDepth) g_scene_saved = e.depth;
    if (e.id == ps2gpu::GsEffectId::kBloom || e.id == ps2gpu::GsEffectId::kGrade ||
        e.id == ps2gpu::GsEffectId::kMotionBlur)
        g_after_effects = true;
    Drew(s, *target, u32(e.x0), u32(e.x1), u32(e.y1), u32(e.y0));
}

void OnDraw(const gs::Gs::DrawCall& call) {
    // Timed only past the fast path below: two clock reads a primitive were
    // a twentieth of the GS thread.
    std::optional<Timed> timed;
    Bridge& s = *g_bridge;
    const u32 type = u32(call.prim & 7);
    if (type == 7) return;
    if (!s.primary && type < 3) return;                 // the shadow compares what it has always drawn
    const gs::Context& c = *call.context;
    if (g_present_waits) {
        u32 fbp = 0, fbw = 0, psm = 0;
        if (!gs::TheGs().Displayed(&fbp, &fbw, &psm) || Bits(c.frame, 0, 9) != fbp) PresentWaiting();
    }
    // The frame and scissor as the registers have them; the draw's whole
    // state (a large struct) is made past the fast path below, which reuses
    // the one before.
    const u32 frame_psm = Bits(c.frame, 24, 6), frame_width = std::min(2048u, std::max(1u, Bits(c.frame, 16, 6)) * 64);
    // A FRAME no GS draws into (a format of textures', or none): not a
    // game's but a broken packet's (File #2's lists with another list's
    // colours written over their tags, 2026-11-13: FRAME 165/58 psm 25 and a
    // hundred more) - each one an image made and kept, its pages over the
    // room's textures, written back and loaded again every picture after.
    // Nothing drawn, nothing made.
    if (s.primary) {
        switch (frame_psm) {
            case gs::PSMCT32: case gs::PSMCT24: case gs::PSMCT16: case gs::PSMCT16S:
            case gs::PSMZ32: case gs::PSMZ24: case gs::PSMZ16: case gs::PSMZ16S:
                break;
            default: {
                static int told = 0;
                if (told < 8) {
                    ++told;
                    std::fprintf(stderr, "[gpu] a draw into FRAME %X/%u psm %02X (no frame's format): not drawn\n",
                                 unsigned(Bits(c.frame, 0, 9)), unsigned(Bits(c.frame, 16, 6)), unsigned(frame_psm));
                    std::fflush(stderr);
                }
                return;
            }
        }
    }
    // The rows a page holds twice over in a 16-bit format: a 16-bit view of a
    // 448-row picture is 896 rows (Burnout 3 writes its depth into the
    // picture's alpha through one - at 512 rows, the lower half went unwritten,
    // its haze and the sun's halo with it).
    const u32 frame_height = Is16(frame_psm) ? 1024 : 512;
    const int scissor_x0 = int(Bits(c.scissor, 0, 11)), scissor_x1 = int(Bits(c.scissor, 16, 11));
    const int scissor_y0 = int(Bits(c.scissor, 32, 11)), scissor_y1 = int(Bits(c.scissor, 48, 11));
    const bool fst = (call.prim >> 8) & 1;
    const u32 tw = 1u << std::min(Bits(c.tex0, 26, 4), 10u), th = 1u << std::min(Bits(c.tex0, 30, 4), 10u);
    // The primitive as triangles, and the pixels it can reach.
    ps2gpu::GsVertex v[6];
    bool gouraud = (call.prim >> 3) & 1;
    const std::size_t n = Triangles(call, fst, tw, th, v, &gouraud);
    if (!n) return;
    // The vertices' extremes, then rounded once (floor, ceil and the clamp
    // keep order: the same bounds as rounding each vertex).
    float low_x = float(frame_width), high_x = 0, low_y = float(frame_height), high_y = 0;
    for (std::size_t i = 0; i < n; ++i) {
        low_x = std::min(low_x, v[i].x);
        high_x = std::max(high_x, v[i].x);
        low_y = std::min(low_y, v[i].y);
        high_y = std::max(high_y, v[i].y);
    }
    u32 x0 = u32(std::clamp(std::floor(low_x), 0.0f, float(frame_width)));
    // Exclusive: the GS draws the pixels whose centres lie before the far edge.
    u32 x1 = u32(std::clamp(std::ceil(high_x), 0.0f, float(frame_width)));
    u32 y0 = u32(std::clamp(std::floor(low_y), 0.0f, float(frame_height)));
    u32 y1 = u32(std::clamp(std::ceil(high_y), 0.0f, float(frame_height)));
    y0 = std::max(y0, u32(std::max(scissor_y0, 0)));
    x0 = std::max(x0, u32(std::max(scissor_x0, 0)));
    x1 = std::min(x1, u32(scissor_x1 + 1));
    y1 = std::min(y1, u32(scissor_y1 + 1));
    if (s.primary) {
        // Wholly outside the scissor (or the buffer): nothing to draw, and no
        // image to bring up to date for it. Burnout 3's garage sends thousands
        // a frame to FRAME 0, FBW 1, whose colour and Z alias the same page.
        float lo_x = v[0].x, lo_y = v[0].y, hi_x = v[0].x, hi_y = v[0].y;
        for (std::size_t i = 1; i < n; ++i) {
            lo_x = std::min(lo_x, v[i].x);
            lo_y = std::min(lo_y, v[i].y);
            hi_x = std::max(hi_x, v[i].x);
            hi_y = std::max(hi_y, v[i].y);
        }
        const float left = float(std::max(scissor_x0, 0)), top = float(std::max(scissor_y0, 0));
        const float right = float(std::min(scissor_x1, int(frame_width) - 1));
        const float bottom = float(std::min(scissor_y1, int(frame_height) - 1));
        if (std::floor(hi_x) < left || std::ceil(lo_x) > right || std::floor(hi_y) < top || std::ceil(lo_y) > bottom)
            return;
        if (Bits(c.test, 16, 1) && Bits(c.test, 17, 2) == 0) return;    // ZTST NEVER: every pixel fails
    }
#if !PS2HOST_NATIVE_ONLY
    if (s.primary && type == 6 && Is16(frame_psm) && ((call.prim >> 4) & 1) && g_own_buffer == ~0u && Shuffle(s, call, c, frame_psm))
        return;
#endif
    const u32 rows = std::max(1u, y1);
    // The registers of the primitive before, and nothing changed since: its
    // state, target and depth buffer again (most of a frame's tens of
    // thousands of primitives; the lookups and checks were half the GS
    // thread's time).
    struct Fast {
        bool valid = false;
        u64 mutations = 0;
        const gs::Context* context = nullptr;
        u64 regs[12] = {};
        u32 rows = 0, zmax = 0;
        ps2gpu::GsDrawState state;
        Owned* target = nullptr;
        Owned* depth = nullptr;
        Owned* source = nullptr;    // a target sampled as the texture: fast only while it is not stale
        bool draws_colour = false;
        u32 y_offset = 0, t_offset = 0, th = 1;     // Containing's: the target's rows, the texture's
        u64 last_draw = ~0ull;      // g_draws after the last draw of this state
        u64 generation = ~0ull;     // the GS's register writes then (DrawCall::generation)
        ps2gpu::scene::Flat flat;   // the own renderer's, if it draws them (flat_own)
        bool flat_own = false, flat_by_vertices = false;
    };
    static Fast fast;
    // No register written since the fast state's (a strip's primitives, most
    // of a frame's): its registers are these, without gathering and
    // comparing them each primitive.
    const bool same_registers = fast.valid && fast.generation == call.generation;
    u64 regs[12];
    auto gather = [&] {
        const u64 now[12] = {call.prim, c.frame, c.scissor, c.tex0, c.tex1, c.clamp, c.alpha, c.test, c.zbuf,
                             call.texa, call.fogcol | (u64(call.pabe) << 63), c.miptbp1 ^ (c.miptbp2 * 31)};
        std::memcpy(regs, now, sizeof regs);
    };
    if (!same_registers) gather();
    if (s.primary && fast.valid && fast.mutations == g_mutations && fast.context == call.context &&
        rows <= fast.rows && (same_registers || std::memcmp(regs, fast.regs, sizeof regs) == 0) && !s.Dumping() &&
        (!fast.source || !fast.source->stale)) {
        fast.generation = call.generation;
        ps2gpu::GsDrawState& st = fast.state;      // (the renderer copies what it keeps)
        st.gouraud = gouraud;
        st.part = g_part;
        for (std::size_t i = 0; i < n; ++i) v[i].z = std::min(v[i].z, fast.zmax);
        if (fast.y_offset) {
            for (std::size_t i = 0; i < n; ++i) v[i].y += float(fast.y_offset);
            y0 += fast.y_offset;
            y1 += fast.y_offset;
        }
        if (fast.t_offset)
            for (std::size_t i = 0; i < n; ++i) v[i].t += float(fast.t_offset) * v[i].q / float(fast.th);
        // The renderer's last draw this state's (but for gouraud) when
        // nothing has drawn since the one before this.
        if (g_native) {
            // (a texture moved within another target, a Z clamped below 24 bits: not the mesh's - the packet's)
            static const bool decline_all = std::getenv("PS2HOST_NATIVE_DECLINE") != nullptr;
            if (decline_all) return;
            if (fast.t_offset || fast.zmax < 0xFFFFFFu) {
                NoteDeclined(fast.t_offset ? "its texture moved within another target (fast)" : "its Z clamped below 24 bits (fast)",
                             st, *g_native);
                return;
            }
            if (!NativeMesh(s, st, 0, fast.y_offset, c)) return;
            g_native->drawn = true;
        } else if (g_flat_now && fast.flat_own &&
                   (!fast.flat_by_vertices || scene_own::FlatOf(st, v, n, &fast.flat, &fast.flat_by_vertices) == ps2gpu::scene::Declined::kNo)) {
            ++g_draws;
            if (!fast.flat.nothing) s.renderer->DrawSceneFlat(st, fast.flat, v, n);
#if !PS2HOST_NATIVE_ONLY
        } else if (fast.last_draw == g_draws) {
            ++g_draws;
            s.renderer->DrawTrianglesAgain(st, v, n);
#endif
        } else {
            DrawOn(s, st, v, n);
        }
        fast.last_draw = g_draws;
        if (fast.draws_colour) Drew(s, *fast.target, x0, x1, y1, y0);
        if (fast.depth) Drew(s, *fast.depth, x0, x1, y1, y0);
        return;
    }
    if (same_registers) gather();
    fast.valid = false;
    timed.emplace(Section::GpuBridge);
    ps2gpu::GsDrawState state;
    state.fbp = Bits(c.frame, 0, 9);
    if (state.fbp == g_own_buffer) state.fbp = kOwnFbp;
    state.fbw = std::max(1u, Bits(c.frame, 16, 6));
    state.psm = frame_psm;
    state.fbmsk = u32(c.frame >> 32);
    state.width = frame_width;
    state.height = frame_height;
    state.scissor_x0 = scissor_x0;
    state.scissor_x1 = scissor_x1;
    state.scissor_y0 = scissor_y0;
    state.scissor_y1 = scissor_y1;
    state.gouraud = gouraud;
    state.part = g_part;
    state.textured = (call.prim >> 4) & 1;
    if (state.textured && Bits(c.tex0, 0, 14) == g_tag_tbp.load(std::memory_order_relaxed)) state.tag = g_tag_bits;
    // (One tap: trilinear. Eight anisotropic taps cost the explosion at 3x
    // 30% of its picture's time - 9.3 ms against 7.2, 7.5 with one -
    // for a road a little crisper far ahead: ANISOTROPIC, the player's.)
    if (state.textured && g_modern_textures.load(std::memory_order_relaxed)) state.tag |= 2u;
    // A soft particle: a game's particle texture, blended and depth tested,
    // drawn after its view's effects (the scene's depth saved then).
    if (g_after_effects && state.textured && ((call.prim >> 6) & 1) && Bits(c.test, 16, 1)) {
        const u32 tbp = Bits(c.tex0, 0, 14);
        for (const auto& soft : g_soft_tbp)
            if (tbp && soft.load(std::memory_order_relaxed) == tbp) state.tag |= 4u;
    }
    // ...or a port's own (scene::SoftMaterial), its distance in the tag.
    if (const scene::Material* own = g_native ? g_native->material : g_declined_material;
        own && own->depth_write >> scene::kSoftShift) {
        if (const u32 soft = own->depth_write >> scene::kSoftShift & 0xFFFFu; soft && g_scene_saved) state.tag |= 4u | soft << 16;
        state.near_fade = float(own->depth_write >> scene::kNearShift) * 4.0f;
    }
    state.sprite = type == 6 && (s.renderer->Scale() > 1 || !g_own_pixels.empty());     // (at 1x it would only split batches)
    state.sprite_prim = type == 6;
    if (s.primary && s.Dumping()) {
        const auto key = std::make_tuple(state.fbp, state.fbw, state.psm);
        if (key != s.last_target) {
            if (std::get<0>(s.last_target) != ~0u) DumpPass(s, s.last_target);
            ++s.pass;
            std::fprintf(stderr, "[gpu-pass] %03u: frame %X/%u/%02X fbmsk %08X; prim %llX tex0 %llX clamp %llX; "
                                 "alpha %llX test %llX zbuf %llX\n",
                         unsigned(s.pass), unsigned(state.fbp), unsigned(state.fbw), unsigned(state.psm),
                         unsigned(state.fbmsk), static_cast<unsigned long long>(call.prim),
                         static_cast<unsigned long long>(c.tex0), static_cast<unsigned long long>(c.clamp),
                         static_cast<unsigned long long>(c.alpha), static_cast<unsigned long long>(c.test),
                         static_cast<unsigned long long>(c.zbuf));
            s.last_target = key;
        }
    }
    Owned* target = nullptr;
    Owned* tex_source = nullptr;
    u32 y_offset = 0, t_offset = 0, x_offset = 0;
    u32 draw_rows = rows;
    u32 z_shift = 0;                    // the depth buffer's pages, moved with the target
    if (s.primary && !s.owned.count(std::make_tuple(state.fbp, state.fbw, state.psm, false))) {
        Owned* base = Containing(s, state.fbp, state.fbw, state.psm, &y_offset, &x_offset);
        // Pages across: the draw inside the base's width.
        if (base && x_offset && x1 + x_offset > base->fbw * 64) base = nullptr;
        // Its depth buffer as far into the base's (Burnout 3's player 2 has
        // its Z 224 rows into the picture's depth buffer too): there, or the
        // buffer stays apart - or, pages across (no depth buffer moves so),
        // a Z that only goes into the target's own memory (ZTST ALWAYS:
        // ZIntoColour) or none.
        if (base && Bits(c.test, 16, 1)) {
            const u32 pages = state.fbp - base->fbp, zbp = Bits(c.zbuf, 0, 9);
            const u32 zpsm_early = 0x30 | Bits(c.zbuf, 24, 4);
            const auto colour = Blocks(state.fbp, state.fbw, state.psm, rows);
            const auto z = Blocks(zbp, state.fbw, zpsm_early, rows);
            const bool z_inside = Bits(c.test, 17, 2) == 1 &&
                                  (Bits(c.zbuf, 32, 1) || (colour.first < z.second && z.first < colour.second) ||
                                   (base->begin < z.second && z.first < base->full_end));
            if (!x_offset && zbp >= pages && s.owned.count(std::make_tuple(zbp - pages, state.fbw, zpsm_early, true)))
                z_shift = pages;
            else if (!(x_offset && z_inside)) base = nullptr, y_offset = 0, x_offset = 0;
        }
        if (base && x_offset) {
            state.scissor_x0 += int(x_offset);
            state.scissor_x1 += int(x_offset);
            for (std::size_t i = 0; i < n; ++i) v[i].x += float(x_offset);
            x0 += x_offset;
            x1 += x_offset;
        }
        if (base) {
            state.fbp = base->fbp;
            state.scissor_y0 += int(y_offset);
            state.scissor_y1 += int(y_offset);
            for (std::size_t i = 0; i < n; ++i) v[i].y += float(y_offset);
            y0 += y_offset;
            y1 += y_offset;
            draw_rows = std::max(1u, y1);
        }
    }
    if (s.primary) target = &Use(s, state.fbp, state.fbw, state.psm, false, state.width, state.height, draw_rows);
    if (state.textured) {
        const u32 tex_psm = Bits(c.tex0, 20, 6), tbp_blocks = Bits(c.tex0, 0, 14);
        // A target read as PSMT8H (Burnout 3's glow and blur passes, ~900 a
        // picture in a race) indexes the GPU's CLUT by its alpha byte in the
        // shader (4): it was swizzled into GPU memory and decoded again each
        // time.
        const u32 tex_format = tex_psm == gs::PSMCT32 ? 0 : tex_psm == gs::PSMCT24 ? 1
                             : (tex_psm == gs::PSMCT16 || tex_psm == gs::PSMCT16S) ? 2
                             : (tex_psm == gs::PSMT8H && s.primary) ? 4 : 3;
        state.tw = tw;
        state.th = th;
        // A texture that is a target the GPU has drawn is sampled from it
        // (render to texture).
        if ((s.primary || s.targets_as_textures) && tex_format != 3 && tbp_blocks % 32 == 0) {
            const u32 candidates[2] = {tex_format == 2 ? tex_psm : gs::PSMCT32,
                                       tex_format == 2 ? tex_psm : tex_format == 4 ? gs::PSMCT32 : gs::PSMCT24};
            const u32 tex_fbw = Bits(c.tex0, 14, 6);
            for (u32 psm : candidates) {
                u32 tex_fbp = tbp_blocks / 32;
                if (tex_fbp == g_own_buffer) tex_fbp = kOwnFbp;
                // Inside another target (Containing): that one, its rows lower.
                if (s.primary && !s.owned.count(std::make_tuple(tex_fbp, tex_fbw, psm, false))) {
                    u32 offset = 0;
                    if (Owned* base = Containing(s, tex_fbp, tex_fbw, psm, &offset)) {
                        tex_fbp = base->fbp;
                        t_offset = offset;
                        for (std::size_t i = 0; i < n; ++i) v[i].t += float(offset) * v[i].q / float(th);
                    }
                }
                const bool known = s.primary ? s.owned.count(std::make_tuple(tex_fbp, tex_fbw, psm, false)) != 0
                                             : s.renderer->HasTarget(tex_fbp, tex_fbw, psm);
                if (!known) {
                    if (t_offset)
                        for (std::size_t i = 0; i < n; ++i) v[i].t -= float(t_offset) * v[i].q / float(th);
                    t_offset = 0;
                    continue;
                }
                if (s.primary) {
                    Owned& source = s.owned[std::make_tuple(tex_fbp, tex_fbw, psm, false)];
#if !PS2HOST_NATIVE_ONLY
                    Pages sampled;
                    if (g_native) {
                        // (a native draw's coordinates are its mesh's, not the stand-in's: the whole texture, as
                        // far as the target reaches - brought up to date only where it lacks something)
                        g_native->texture_moved = t_offset != 0;
                        if (tw <= std::max(1u, source.fbw) * 64)
                            Sample(s, source, PagesOf(source, 0, tw, 0, std::max(1u, th)));
                        else
                            Use(s, tex_fbp, tex_fbw, psm, false, source.width, source.height, 1);
                    } else if (SampledPages(source, c.clamp, tw, th, v, n, &sampled)) {
                        Sample(s, source, sampled);
                    } else {
                        Use(s, tex_fbp, tex_fbw, psm, false, source.width, source.height, 1);   // sampling grows nothing
                    }
#else
                    if (g_native) g_native->texture_moved = t_offset != 0;
                    Use(s, tex_fbp, tex_fbw, psm, false, source.width, source.height, 1);
#endif
                    tex_source = &source;
                }
#if !PS2HOST_NATIVE_ONLY
                if (tex_format == 4 && b_clut_rows_cpu_only(s)) {
                    // The CLUT rows only the CPU has, over to the GPU's first.
                    s.renderer->ClutRows(gs::TheGs().Clut().data(), s.clut_cpu & ~s.clut_gpu);
                    s.clut_gpu |= s.clut_cpu;
                }
#endif
                state.texture_target = true;
                state.tex_fbp = tex_fbp;
                state.tex_fbw = tex_fbw;
                state.tex_target_psm = psm;
                break;
            }
            state.tex_format = tex_format;
            state.ta0 = Bits(call.texa, 0, 8);
            state.ta1 = Bits(call.texa, 32, 8);
            state.aem = Bits(call.texa, 15, 1) != 0;
        }
        // TEXTURE FILTER trilinear or anisotropic on a 3D draw whose texture has no levels of its own (Outbreak's
        // every one): levels made from it (GsTextureDecode::auto_levels) and filtered as a modern GPU would - not
        // for a region mode's (an atlas: its neighbours would bleed in) or a small texture.
        u32 auto_levels = 1;
#if PS2HOST_NATIVE_ONLY
        const bool makes_levels = true;             // (from the image's own pixels: SceneTextureFor)
#else
        const bool makes_levels = s.renderer->MakesTextureLevels();
#endif
        if (s.primary && !state.texture_target && type != 6 && g_texture_filter.load(std::memory_order_relaxed) >= 3 &&
            !gs::MipMode(c) && Bits(c.clamp, 0, 2) < 2 && Bits(c.clamp, 2, 2) < 2 && std::min(tw, th) >= 8 &&
            makes_levels && !g_no_auto_levels) {
            u32 n = 0;
            while ((2u << n) <= std::min(tw, th)) ++n;
            auto_levels = std::min(7u, n + 1);
        }
        if (!state.texture_target) {
            if (s.primary) {
                const scene::Material* own = g_native              ? g_native->material
                                             : g_declined_material ? g_declined_material
                                                                   : g_2d_material;
#if !PS2HOST_NATIVE_ONLY
                state.texture = own ? SceneTextureFor(s, own->image, auto_levels)
                                    : CachedTexture(s, c, call.texa, tw, th, auto_levels);
            } else {
                // Decoded again when the texture's registers change, local memory
                // is uploaded into, or a draw since went into the texture's blocks.
                const auto key = std::make_tuple(c.tex0, c.clamp, call.texa, gs::TheGs().uploads());
                const u32 tbp = Bits(c.tex0, 0, 14);
                const u32 tex_blocks = std::max(1u, Bits(c.tex0, 14, 6) * 64 * th * PixelBits(tex_psm) / 8 / 256);
                if (key != s.texture_state || s.drawn_into(tbp, tex_blocks)) {
                    std::vector<u32> pixels;
                    u32 w = 0, h = 0;
                    gs::TheGs().DecodeTexture(&pixels, &w, &h);
                    // Named by the registers that place it: decoding it again
                    // replaces it rather than adding another.
                    s.texture_key = c.tex0 & 0x1FFFFFFFFFFFFFFFull;
                    s.renderer->UploadTexture(s.texture_key, pixels.data(), w, h);
                    s.texture_state = key;
                    s.since_decode.clear();
                }
                state.texture = s.texture_key;
            }
#else
                if (!own) return Note("draw without an image", "a draw with a texture and no image of the game's: not drawn");
                state.texture = SceneTextureFor(s, own->image, auto_levels);
            }
#endif
        }
        state.tfx = ps2gpu::TextureFunction(Bits(c.tex0, 35, 2));
        state.tcc = Bits(c.tex0, 34, 1) != 0;
        const int k = int(std::int32_t(Bits(c.tex1, 32, 12) << 20) >> 20);
        const u32 mmin = Bits(c.tex1, 6, 3);
        state.bilinear = k <= 0 ? Bits(c.tex1, 5, 1) != 0 : (mmin == 1 || mmin == 4 || mmin == 5);
        // Mipmapped, per pixel (gs.frag's Sample): the levels decoded with it
        // (CachedTexture). A texture of K alone that never minifies, as before.
        state.mip = s.primary && !state.texture_target ? gs::MipMode(c) : 0;
        // The player's filtering (SetGpuTextureFilter), on the 3D draws.
        const int filter = g_texture_filter.load(std::memory_order_relaxed);
        if (filter && type != 6 && !state.texture_target) {
            u32 m = state.mip;
            constexpr u32 kMmin = 7u << 5, kMmag = 1u << 8;
            state.tag &= ~(2u | 7u << 8 | 3u << 11);
            // (bits 11-12 the filter, 1 nearest, 2 bilinear, 3 trilinear or
            // anisotropic - for a texture pack's replacement, which has
            // levels of its own whether or not the game's texture has)
            state.tag |= u32(std::min(filter, 3)) << 11;
            if (filter == 1) {                  // nearest: the nearest level's nearest texel
                state.bilinear = false;
                if (m) m = (m & ~(kMmin | kMmag)) | 2u << 5;
            } else {                            // bilinear in a level; trilinear and anisotropic as modern
                state.bilinear = true;
                if (m) m = (m & ~kMmin) | kMmag | (filter == 2 ? 4u : 5u) << 5;
                if (filter >= 3) state.tag |= u32(g_texture_taps.load(std::memory_order_relaxed)) << 8;
                if (m && filter >= 3) state.tag |= 2u;
            }
            state.mip = m;
            if (auto_levels > 1) {
                // (its made levels: trilinear between them, MODERN's footprint - LCM, K 0: never the GS's LOD)
                state.mip = 2u | (auto_levels - 1) << 2 | 5u << 5 | kMmag | 1u << 9;
                state.tag |= 2u;
            }
        }
        state.wms = Bits(c.clamp, 0, 2);
        state.wmt = Bits(c.clamp, 2, 2);
        state.minu = Bits(c.clamp, 4, 10);
        state.maxu = Bits(c.clamp, 14, 10);
        state.minv = Bits(c.clamp, 24, 10);
        state.maxv = Bits(c.clamp, 34, 10);
        if (t_offset && state.wmt == 2) {       // REGION_CLAMP's rows, as far down
            state.minv += t_offset;
            state.maxv += t_offset;
        }
    }
    state.alpha_test = Bits(c.test, 0, 1) != 0;
    state.atst = Bits(c.test, 1, 3);
    state.aref = Bits(c.test, 4, 8);
    state.afail = Bits(c.test, 12, 2);
    state.date = Bits(c.test, 14, 1) != 0 && state.psm != gs::PSMCT24;
    state.datm = Bits(c.test, 15, 1);
    state.blend = (call.prim >> 6) & 1;
    state.a = ps2gpu::BlendColour(std::min(2u, Bits(c.alpha, 0, 2)));
    state.b = ps2gpu::BlendColour(std::min(2u, Bits(c.alpha, 2, 2)));
    state.c = ps2gpu::BlendAlpha(std::min(2u, Bits(c.alpha, 4, 2)));
    state.d = ps2gpu::BlendColour(std::min(2u, Bits(c.alpha, 6, 2)));
    state.fix = Bits(c.alpha, 32, 8);
    state.pabe = call.pabe;
    state.fog = (call.prim >> 5) & 1;
    state.fogcol = u32(call.fogcol & 0xFFFFFF);
    // Depth: ZTE with ZBUF.
    const u32 zpsm = 0x30 | Bits(c.zbuf, 24, 4);
    const u32 zmax = zpsm == gs::PSMZ32 ? 0xFFFFFFFFu : zpsm == gs::PSMZ24 ? 0xFFFFFFu : 0xFFFFu;
    state.depth = Bits(c.test, 16, 1) != 0;
    state.ztst = Bits(c.test, 17, 2);
    state.zbp = Bits(c.zbuf, 0, 9) - z_shift;
    state.depth_write = Bits(c.zbuf, 32, 1) == 0;
    // An alpha test failing every pixel (ATST NEVER) writes Z only for AFAIL
    // ZB_ONLY: otherwise none, whatever ZMSK says. Burnout 3's glow passes
    // (ATST NEVER, FB_ONLY, ZTST ALWAYS, ZMSK 0) were taken as writing their
    // depth buffer - over the glow images' own memory: each pass made those
    // stale, and reloaded the depth buffer (at 4x, a third of the GPU's time
    // went to moving pictures to and from its memory).
    if (state.alpha_test && state.atst == 0 && state.afail != 2) state.depth_write = false;
    // ZTST ALWAYS with ZMSK: the depth buffer plays no part. Burnout 3's race
    // blurs into scratch targets at its depth buffer's address with ZBUF left
    // there; treating that as a depth buffer would bring it up to date - a
    // write-back and a reload - for every one of their draws.
    if (state.depth && state.ztst == 1 && !state.depth_write) state.depth = false;
    // ZTST ALWAYS into a depth buffer over the colour target's own memory:
    // the GS writes each pixel's colour and its Z into the same memory, the Z
    // in its own layout - other words of it. As a depth buffer that is no
    // use; as memory it is: the race's glow passes lay their threshold grey
    // down this way, as colour and again as Z (the Z = the grey). So the Z
    // is drawn as colour into a view of that memory in the Z format, which
    // GPU memory reconciles with the colour like any two views.
    bool z_as_colour = false;
    if (s.primary && state.depth && state.ztst == 1) {
        const auto colour = Blocks(state.fbp, state.fbw, state.psm, rows);
        const auto z = Blocks(state.zbp, state.fbw, zpsm, rows);
        if (colour.first < z.second && z.first < colour.second) {
            state.depth = false;
            // An alpha test that fails every pixel writes Z only for AFAIL
            // ZB_ONLY (the race's glow passes: ATST NEVER, FB_ONLY - no Z).
            const bool none_pass = state.alpha_test && state.atst == 0;
            z_as_colour = state.depth_write && (!none_pass || state.afail == 2);
        }
    }
    Owned* depth = nullptr;
    if (state.depth) {
        if (s.primary) {
            depth = &Use(s, state.zbp, state.fbw, zpsm, true, state.width, 512, rows);   // (the renderer's kDepthRows)
#if !PS2HOST_NATIVE_ONLY
        } else if (s.depth_seeded.insert(state.zbp).second) {
            // Each depth buffer starts the frame as local memory has it, so the
            // GPU tests against what the software GS drew.
            std::vector<u32> z(std::size_t(state.width) * state.height);
            const gs::Gs& g = gs::TheGs();
            for (u32 y = 0; y < state.height; ++y)
                for (u32 x = 0; x < state.width; ++x)
                    z[std::size_t(y) * state.width + x] = g.memory.Read(state.zbp * 32, state.fbw, x, y, zpsm);
            s.renderer->UploadDepth(state.zbp, state.width, state.height, z.data());
#endif
        }
    }

    if (g_native) {
        // PS2HOST_NATIVE_DECLINE=1 (a test): every native draw declined here - drawn from the CPU's copy, as one this
        // state turns away (a zombie's attack: thousands of them, 2026-11-11).
        static const bool decline_all = std::getenv("PS2HOST_NATIVE_DECLINE") != nullptr;
        // A target wider than a picture (File #2's 1344-wide view of an item
        // picked up, a hit taken: FBW 21, over most of local memory): a native
        // draw's pixels are its whole scissor's as far as memory knows (no
        // vertices here) - its pages all newer than memory, the textures over
        // them read from it and later written back with it: the room's
        // surfaces noise until it loaded again (2026-11-12). Drawn from the
        // CPU's copy, each triangle's own pixels.
        const bool wide = state.width > 1024;
        if (decline_all || t_offset || z_as_colour || zmax < 0xFFFFFFu || wide) {
            if (!decline_all)
                NoteDeclined(t_offset ? "its texture moved within another target" : z_as_colour ? "its Z drawn as colour"
                             : wide ? "its target wider than a picture" : "its Z clamped below 24 bits",
                             state, *g_native);
            return;
        }
        if (!s.primary || !NativeMesh(s, state, x_offset, y_offset, c)) return;
        g_native->drawn = true;
    } else {
        for (std::size_t i = 0; i < n; ++i) v[i].z = std::min(v[i].z, zmax);
        // Not timed apart: tens of millions of primitives a race, and a timer's
        // two clock reads each cost as much as recording one.
        fast.flat_own = false;
#if !PS2HOST_NATIVE_ONLY
        if (g_flat_now && !z_as_colour && ps2gpu::SceneBroken()) {
            NoOwnRenderer("a pipeline of its could not be made");
            g_flat_now = false;
        } else
#endif
        if (g_flat_now && !z_as_colour) {
            const auto why = scene_own::FlatOf(state, v, n, &fast.flat, &fast.flat_by_vertices);
            scene_own::Count(why, state);
            fast.flat_own = why == ps2gpu::scene::Declined::kNo;
        }
        if (fast.flat_own) {
            ++g_draws;
            if (!fast.flat.nothing) s.renderer->DrawSceneFlat(state, fast.flat, v, n);
        } else {
            DrawOn(s, state, v, n);
        }
    }
    if (s.primary) {
        // FBMSK over every bit the format stores: the colour is not written.
        const u32 stored = state.psm == gs::PSMCT24 ? 0xFFFFFFu : Is16(state.psm) ? 0x80F8F8F8u : 0xFFFFFFFFu;
        const bool draws_colour = (state.fbmsk & stored) != stored;
        if (draws_colour) Drew(s, *target, x0, x1, y1, y0);
        if (depth && state.depth_write) Drew(s, *depth, x0, x1, y1, y0);
        // The next primitive may take the fast path - unless this one's
        // texture is a target, lies over what it draws (each primitive
        // makes it stale), or its Z goes in as colour.
        bool may = !z_as_colour && !x_offset && !s.Dumping();
        // A target that samples itself (feedback) sees each primitive's
        // drawing in the next: those go the whole way.
        if (state.texture_target && tex_source == target) may = false;
        if (may && state.textured && !state.texture_target) {
            const u32 tbp = Bits(c.tex0, 0, 14), tbw = Bits(c.tex0, 14, 6), tpsm = Bits(c.tex0, 20, 6);
            const u32 tend = std::min(16384u, tbp + std::max(1u, tbw * 64 * th * PixelBits(tpsm) / 8 / 256 + 32));
            // Over the rows a fast primitive can draw (it reaches no further
            // than this one's rows), not all the target could hold: the
            // race keeps textures past its depth buffer's 448 rows.
            const u32 colour_end = Blocks(state.fbp, state.fbw, state.psm, draw_rows).second;
            if (target->begin < tend && tbp < colour_end) may = false;
            if (depth && depth->begin < tend && tbp < Blocks(depth->fbp, depth->fbw, depth->psm, rows).second)
                may = false;
        }
        if (may) {
            fast.valid = true;
            fast.generation = call.generation;
            fast.mutations = g_mutations;
            fast.context = call.context;
            std::memcpy(fast.regs, regs, sizeof regs);
            fast.rows = rows;
            fast.zmax = zmax;
            fast.state = state;
            fast.last_draw = g_draws;       // (the draw just made, above)
            fast.target = target;
            fast.depth = depth && state.depth_write ? depth : nullptr;
            fast.source = state.texture_target ? tex_source : nullptr;
            fast.draws_colour = draws_colour;
            fast.y_offset = y_offset;
            fast.t_offset = t_offset;
            fast.th = th;
        }
#if !PS2HOST_NATIVE_ONLY
        if (z_as_colour && z_shift == 0 &&
            ZIntoColour(s, *target, state, zpsm, v, n, int(x_offset), int(y_offset))) {
            // (drawn into the target where the Z's memory is)
        } else if (z_as_colour) {
            // The Z, as the bytes the Z format stores, into the Z-format view.
            ps2gpu::GsDrawState zs;
            zs.fbp = state.zbp;
            zs.fbw = state.fbw;
            zs.psm = zpsm;
            zs.width = state.width;
            zs.height = state.height;
            zs.scissor_x0 = state.scissor_x0 - int(x_offset);
            zs.scissor_y0 = state.scissor_y0;
            zs.scissor_x1 = state.scissor_x1 - int(x_offset);
            zs.scissor_y1 = state.scissor_y1;
            zs.gouraud = state.gouraud;
            if (zpsm == gs::PSMZ24) zs.fbmsk = 0xFF000000u;
            ps2gpu::GsVertex zv[6];
            for (std::size_t i = 0; i < n; ++i) {
                zv[i] = v[i];
                zv[i].x -= float(x_offset);         // (the Z's own view: not moved with the target)
                const u32 z = v[i].z;
                const u32 c = Is16(zpsm) ? From16(z & 0xFFFF) : z;
                zv[i].r = u8(c);
                zv[i].g = u8(c >> 8);
                zv[i].b = u8(c >> 16);
                zv[i].a = u8(c >> 24);
            }
            Owned& view = Use(s, zs.fbp, zs.fbw, zs.psm, false, zs.width, zs.height, rows);
            DrawOn(s, zs, zv, n);
            Drew(s, view, x0 - x_offset, x1 - x_offset, y1, y0);
        }
#endif
        return;
    }
    Extent& e = s.drawn[std::make_tuple(state.fbp, state.fbw, state.psm)];
    e.x1 = std::max(e.x1, x1);
    e.y1 = std::max(e.y1, y1);
    u32& blocks = s.since_decode[state.fbp * 32];
    blocks = std::max(blocks, std::max(1u, state.fbw * 64 * e.y1 * PixelBits(state.psm) / 8 / 256));
}

/* PS2HOST_NATIVE_VERIFY=1: each native draw's triangles made on the CPU as
   gs_mesh.vert makes them (culled as it culls), set against those its held
   packet would have drawn (the GS's vertices, in order). */
struct NativeVerify {
    std::vector<gs::Vertex> made, held;     // three a triangle
    std::unordered_map<u64, std::vector<u32>> meshes;   // the payloads' quadwords and indices, by key (kept always:
                                                        // a draw declined with no packet after it is drawn from them)
    std::unordered_map<u64, std::vector<u32>> indices;  // a character's mesh's own triangles (kPayloadMeshIndices)
    u64 batches = 0, differ = 0, triangles = 0;
    bool open = false;
};
NativeVerify& TheVerify() {
    static NativeVerify* v = new NativeVerify;
    return *v;
}
const bool g_native_verify = std::getenv("PS2HOST_NATIVE_VERIFY") != nullptr;

// (the VU's arithmetic: each product and sum rounded - nothing fused)
#pragma clang fp contract(off)
void MeshTriangles(const u32* words, u32 count, u32 ofx, u32 ofy, std::vector<gs::Vertex>* made, bool* open);
const u32* RoomDrawIndices(const u32* words, u32 count, u32* n);

void VerifyMake(const u32* words, u32 count, u32 ofx, u32 ofy) {
    NativeVerify& nv = TheVerify();
    nv.held.clear();
    MeshTriangles(words, count, ofx, ofy, &nv.made, &nv.open);
}

/* A payload's meshes kept (uploaded, released), and its mesh's triangles made as the microcode's packet has
   them - its vertices as gs::Vertex, three a triangle, culled as the shader culls (the caller under the VU's
   rounding: toward zero). *open false: the mesh not known. */
void MeshTriangles(const u32* words, u32 count, u32 ofx, u32 ofy, std::vector<gs::Vertex>* made_out, bool* open) {
    NativeVerify& nv = TheVerify();
    const u64 key = u64(words[1]) | u64(words[2]) << 32;
    if ((words[0] & 2)) nv.meshes.clear();
    if ((words[0] & 1) && count >= kNativeHead + 2) {
        const u32 quads = words[kNativeHead], indices = words[kNativeHead + 1];
        std::vector<u32> m(words + kNativeHead, words + kNativeHead + 2 + quads * 4 + indices);
        nv.meshes[key] = std::move(m);
    }
    std::vector<gs::Vertex>& made = *made_out;
    made.clear();
    *open = false;
    auto found = nv.meshes.find(key);
    if (found == nv.meshes.end()) return;
    *open = true;
    const std::vector<u32>& m = found->second;
    const u32 quads = m[0];
    u32 indices = m[1];
    const float* q4 = reinterpret_cast<const float*>(m.data() + 2);
    const u32* index = m.data() + 2 + quads * 4;
    float h[31][4];
    std::memcpy(h, words + 5, sizeof h);
    const float (*k)[4] = h + 24;
    auto ftoi = [](float y) -> u32 {
        if (y >= 2147483648.0f) return 0x7FFFFFFFu;
        if (y < -2147483648.0f) return 0x80000000u;
        return u32(int32_t(y));
    };
    // (each product and sum rounded on its own, as the VU's: through memory, nothing fused)
    auto M = [](float a, float b) { volatile float r = a * b; return float(r); };
    auto A = [](float a, float b) { volatile float r = a + b; return float(r); };
    auto D = [](float a, float b) { volatile float r = a / b; return float(r); };
    auto dot4 = [&](const float* r0, const float* r1, const float* r2, const float* r3, const float* p, int l) {
        return A(A(A(M(r0[l], p[0]), M(r1[l], p[1])), M(r2[l], p[2])), r3[l]);
    };
    struct Made { gs::Vertex v; float cull[6]; float place[4]; bool known = false; };
    std::vector<Made> vs(quads / 4);
    for (u32 i = 0; i < quads / 4; ++i) {
        const float* p = q4 + i * 16;
        const float *nrm = p + 4, *col = p + 8, *tx = p + 12;
        float cp[4], g[4];
        for (int l = 0; l < 4; ++l) {
            cp[l] = dot4(h[3], h[4], h[5], h[6], p, l);
            g[l] = dot4(h[7], h[8], h[9], h[10], p, l);
        }
        const float gw = std::fabs(g[3]);
        const float cull[6] = {gw - g[0], gw + g[0], gw - g[1], gw + g[1], gw - g[2], gw + g[2]};
        const float q = D(1.0f, cp[3]);
        const float s = M(A(A(M(h[15][0], tx[0]), M(h[16][0], tx[1])), h[17][0]), q);
        const float t = M(A(A(M(h[15][1], tx[0]), M(h[16][1], tx[1])), h[17][1]), q);
        const float lx = k[4][0] - p[0], ly = k[5][0] - p[1], lz = k[6][0] - p[2];
        const float d2 = A(A(M(lx, lx), M(ly, ly)), M(lz, lz));
        float rs = float(1.0 / std::sqrt(double(d2)));     // (as Batch::Rsqrt)
        // PS2HOST_NATIVE_VERIFY=shader: gs_mesh.vert's Rsqrt instead (nearest arithmetic, its exact errors)
        static const bool shader_way = [] {
            const char* e = std::getenv("PS2HOST_NATIVE_VERIFY");
            return e && std::string(e) == "shader";
        }();
        if (shader_way) {
            const unsigned mode = _MM_GET_ROUNDING_MODE();
            _MM_SET_ROUNDING_MODE(_MM_ROUND_NEAREST);
            auto bits = [](float f) { u32 b; std::memcpy(&b, &f, 4); return b; };
            auto of = [](u32 b) { float f; std::memcpy(&f, &b, 4); return f; };
            auto past = [](float y, float x) {
                volatile float p = y * y;
                const float pe = std::fma(y, y, -float(p));
                const float t = std::fma(float(p), x, -1.0f);
                return std::fma(pe, x, t) > 0.0f;
            };
            volatile float y = 1.0f / std::sqrt(d2);
            float yy = y;
            for (int i = 0; i < 2; ++i)
                if (past(yy, d2)) yy = of(bits(yy) - 1);
            if (!past(of(bits(yy) + 1), d2)) yy = of(bits(yy) + 1);
            _MM_SET_ROUNDING_MODE(mode);
            static u64 differ = 0, all = 0;
            ++all;
            if (yy != rs && ++differ <= 5)
                std::fprintf(stderr, "[gpu] native verify: Rsqrt(%08X) the VU's %08X, the shader's %08X (%llu of %llu)\n", bits(d2),
                             bits(rs), bits(yy), (unsigned long long)differ, (unsigned long long)all);
            rs = yy;
        }
        const float atten = std::min(k[1][0] * rs, 1.0f);
        const float lambert = std::max((lx * rs) * nrm[0] + (ly * rs) * nrm[1] + (lz * rs) * nrm[2], 0.0f);
        int c4[4];
        for (int l = 0; l < 4; ++l) {
            float c = col[l];
            if (l < 3) c = (k[2][l] * lambert + k[3][l] * col[l]) * atten + h[0][l] * col[l];
            c4[l] = int(std::min(c, 128.0f) * h[1][l]);
        }
        const float fog = std::max(std::min((k[0][0] - cp[3]) * k[0][1] * 255.0f, 255.0f), 0.0f);
        gs::Vertex v;
        v.x = (float(ftoi(cp[0] * q * 16.0f) & 0xFFFF) - float(ofx)) / 16.0f;
        v.y = (float(ftoi(cp[1] * q * 16.0f) & 0xFFFF) - float(ofy)) / 16.0f;
        v.z = (ftoi(cp[2] * q * 16.0f) >> 4) & 0xFFFFFF;
        v.r = u8(c4[0]), v.g = u8(c4[1]), v.b = u8(c4[2]), v.a = u8(c4[3]);
        v.s = s, v.t = t, v.q = M(tx[2], q);
        v.fog = u8((ftoi(fog * 16.0f) >> 4) & 0xFF);
        vs[i].v = v;
        std::memcpy(vs[i].place, cp, sizeof cp);
        vs[i].known = true;
        std::memcpy(vs[i].cull, cull, sizeof cull);
    }
    u32 draw_count = 0;
    if (const u32* draw = RoomDrawIndices(words, count, &draw_count)) index = draw, indices = draw_count;
    // the two kept vertices as their packet has them (never culled by themselves)
    for (u32 i = 0; i < 2 && i < vs.size(); ++i) {
        const u32* kq = words + 5 + 124 + 12 * i;
        gs::Vertex v;
        v.x = (float(kq[8] & 0xFFFF) - float(ofx)) / 16.0f;
        v.y = (float(kq[9] & 0xFFFF) - float(ofy)) / 16.0f;
        v.z = (kq[10] >> 4) & 0xFFFFFF;
        v.r = u8(kq[4]), v.g = u8(kq[5]), v.b = u8(kq[6]), v.a = u8(kq[7]);
        std::memcpy(&v.s, kq + 0, 4), std::memcpy(&v.t, kq + 1, 4), std::memcpy(&v.q, kq + 2, 4);
        v.fog = u8((kq[11] >> 4) & 0xFF);
        vs[i].v = v;
        for (float& d : vs[i].cull) d = 1.0f;
    }
    for (u32 i = 0; i + 2 < indices; i += 3) {
        bool culled = false;
        for (int d = 0; d < 6 && !culled; ++d)
            culled = vs[index[i]].cull[d] < 0 && vs[index[i + 1]].cull[d] < 0 && vs[index[i + 2]].cull[d] < 0;
        if (culled) continue;
        // Across the guard band: the enhanced draws' payload leaves such a triangle to the GPU's clipping, and past the
        // band a GS place wraps round its 16 bits - drawn from here (declined: Outbreak File #2's wet ground, blended in
        // the shader), it lay across the picture as streaks. Cut at the band, as the microcode's clipper does. (To the
        // GS's pixel no payload holds one.)
        const Made* const corner[3] = {&vs[index[i]], &vs[index[i + 1]], &vs[index[i + 2]]};
        bool across = false;
        for (const Made* c : corner)
            for (float d : c->cull) across |= d < 0;
        if (!across || !corner[0]->known || !corner[1]->known || !corner[2]->known) {
            for (const Made* c : corner) made.push_back(c->v);
            continue;
        }
        struct Point { float cull[6], place[4], stq[3], rgba[4], fog; };
        std::vector<Point> polygon, cut;
        for (const Made* c : corner) {
            Point p;
            std::memcpy(p.cull, c->cull, sizeof p.cull);
            std::memcpy(p.place, c->place, sizeof p.place);
            p.stq[0] = c->v.s * c->place[3], p.stq[1] = c->v.t * c->place[3], p.stq[2] = c->v.q * c->place[3];
            p.rgba[0] = c->v.r, p.rgba[1] = c->v.g, p.rgba[2] = c->v.b, p.rgba[3] = c->v.a, p.fog = c->v.fog;
            polygon.push_back(p);
        }
        for (int d = 0; d < 6 && polygon.size() >= 3; ++d) {
            cut.clear();
            for (std::size_t at = 0; at < polygon.size(); ++at) {
                const Point &a = polygon[at], &b = polygon[(at + 1) % polygon.size()];
                if (a.cull[d] >= 0) cut.push_back(a);
                if ((a.cull[d] >= 0) == (b.cull[d] >= 0)) continue;
                const float part = a.cull[d] / (a.cull[d] - b.cull[d]);
                Point p;
                constexpr std::size_t kFloats = sizeof(Point) / sizeof(float);
                float fa[kFloats], fb[kFloats], fp[kFloats];
                std::memcpy(fa, &a, sizeof a), std::memcpy(fb, &b, sizeof b);
                for (std::size_t n = 0; n < kFloats; ++n) fp[n] = fa[n] + (fb[n] - fa[n]) * part;
                std::memcpy(&p, fp, sizeof p);
                p.cull[d] = 0;
                cut.push_back(p);
            }
            polygon.swap(cut);
        }
        const auto of = [&](const Point& p) {
            const float over = 1.0f / p.place[3];
            gs::Vertex v = corner[0]->v;
            v.x = (std::clamp(p.place[0] * over * 16.0f, 0.0f, 65535.0f) - float(ofx)) / 16.0f;  // (on the band: 65536 would wrap)
            v.y = (std::clamp(p.place[1] * over * 16.0f, 0.0f, 65535.0f) - float(ofy)) / 16.0f;
            v.z = (ftoi(p.place[2] * over * 16.0f) >> 4) & 0xFFFFFF;
            v.s = p.stq[0] * over, v.t = p.stq[1] * over, v.q = p.stq[2] * over;
            v.r = u8(p.rgba[0]), v.g = u8(p.rgba[1]), v.b = u8(p.rgba[2]), v.a = u8(p.rgba[3]);
            v.fog = u8(p.fog);
            return v;
        };
        bool in_front = polygon.size() >= 3;
        for (const Point& p : polygon) in_front &= p.place[3] > 0;
        for (std::size_t n = 1; in_front && n + 1 < polygon.size(); ++n) {
            made.push_back(of(polygon[0]));
            made.push_back(of(polygon[n]));
            made.push_back(of(polygon[n + 1]));
        }
    }
}

#pragma clang fp contract(on)

#if !PS2HOST_NATIVE_ONLY
void VerifyHeld(const gs::Gs::DrawCall& call) {
    NativeVerify& nv = TheVerify();
    if (!nv.open) return;
    for (u32 i = 0; i < call.count && i < 3; ++i) nv.held.push_back(call.vertices[i]);
}

void VerifyEnd() {
    NativeVerify& nv = TheVerify();
    if (!nv.open) return;
    nv.open = false;
    ++nv.batches;
    nv.triangles += nv.held.size() / 3;
    auto same = [](const gs::Vertex& a, const gs::Vertex& b) {
        return a.x == b.x && a.y == b.y && a.z == b.z && a.r == b.r && a.g == b.g && a.b == b.b && a.a == b.a &&
               a.s == b.s && a.t == b.t && a.q == b.q && a.fog == b.fog;
    };
    bool ok = nv.made.size() == nv.held.size();
    size_t at = 0;
    // (a triangle's vertices in any order: the GS's queue holds a strip's turning round)
    for (; ok && at < nv.made.size(); ++at) {
        const size_t tri = at / 3 * 3;
        bool found = false;
        for (size_t j = tri; j < tri + 3 && !found; ++j) found = same(nv.made[at], nv.held[j]);
        if (!found) ok = false;
    }
    if (!ok && ++nv.differ <= 8) {
        std::fprintf(stderr, "[gpu] native verify: batch %llu differs - %zu vertices made, %zu held",
                     (unsigned long long)nv.batches, nv.made.size(), nv.held.size());
        if (at > 0 && at <= nv.made.size() && at + 1 <= nv.held.size() + 1) {
            auto bits = [](float f) { u32 b; std::memcpy(&b, &f, 4); return b; };
            auto show = [&](const char* what, const gs::Vertex& v) {
                std::fprintf(stderr, "; %s %08X %08X z %X rgba %02X%02X%02X%02X stq %08X %08X %08X f %u", what, bits(v.x),
                             bits(v.y), v.z, v.r, v.g, v.b, v.a, bits(v.s), bits(v.t), bits(v.q), v.fog);
            };
            show("made", nv.made[at - 1]);
            const size_t tri = (at - 1) / 3 * 3;
            for (size_t j = tri; j < tri + 3 && j < nv.held.size(); ++j) show("held", nv.held[j]);
        }
        std::fprintf(stderr, "\n");
    }
    if (nv.batches % 50000 == 0)
        std::fprintf(stderr, "[gpu] native verify: %llu batches, %llu triangles, %llu batches different\n",
                     (unsigned long long)nv.batches, (unsigned long long)nv.triangles, (unsigned long long)nv.differ);
}

/* PS2HOST_SCENE_CHECK=1 (or =names: no texels compared, a read-back each): a material of the game's own set against the GS's
   registers at its draw - what the packets beside it say - field by field,
   and its image's texels, first and now and then, against the texture decoded
   from local memory; counted, said every 20,000 draws and at the end. */
void CheckMaterial(Bridge& s, const gs::Gs::NativeCall& call, const scene::Material& m) {
    static const char* const kNames[] = {"image size", "sampler", "wrap", "blend", "test", "depth write", "fog colour",
                                         "texture function"};
    static u64 draws = 0, differ[8] = {}, images = 0, images_differ = 0, unread = 0;
    static u64 names = 0, names_differ = 0, unnamed = 0, renamed_alike = 0;
    static const bool names_only = std::strcmp(std::getenv("PS2HOST_SCENE_CHECK"), "names") == 0;
    static std::map<std::string, std::string> wrong;        // (the GS's name, the image's)
    static std::set<std::string> right;
    static std::set<std::pair<u64, u64>> seen;
    static auto say = [] {
        std::fprintf(stderr, "[scene check] %llu draws; differing:", (unsigned long long)draws);
        for (int i = 0; i < 8; ++i) std::fprintf(stderr, " %s %llu,", kNames[i], (unsigned long long)differ[i]);
        std::fprintf(stderr, " images %llu of %llu (%llu not read)\n", (unsigned long long)images_differ,
                     (unsigned long long)images, (unsigned long long)unread);
        std::fprintf(stderr, "[scene check] pack names: %llu compared (%zu textures the same), %llu differ (%zu textures; %llu of them with the same pixels), %llu with none\n",
                     (unsigned long long)names, right.size(), (unsigned long long)names_differ, wrong.size(), (unsigned long long)renamed_alike, (unsigned long long)unnamed);
    };
    static const int at_end = std::atexit([] { say(); });
    (void)at_end;
    const gs::Context& c = *call.context;
    const bool textured = (call.prim >> 4) & 1, blended = (call.prim >> 6) & 1, fogged = (call.prim >> 5) & 1;
    auto note = [&](int i, u64 mine, u64 theirs) {
        if (mine == theirs) return;
        if (++differ[i] <= 6)
            std::fprintf(stderr, "[scene check] %s: the game's %llX, the GS's %llX\n", kNames[i],
                         (unsigned long long)mine, (unsigned long long)theirs);
    };
    ++draws;
    if (textured) {
        note(0, m.log2_width | m.log2_height << 4, Bits(c.tex0, 26, 8));
        note(1, m.sampler, c.tex1);
        note(2, m.wrap, c.clamp);
        note(7, 4, Bits(c.tex0, 34, 3) << 2);                // (TCC 1, TFX 0: modulate)
    }
    if (blended) note(3, m.blend, c.alpha);
    note(4, m.test, c.test);
    note(5, m.depth_write & 1u, Bits(c.zbuf, 32, 1) ? 0 : 1);
    if (fogged) note(6, m.fog_colour, call.fogcol & 0xFFFFFF);
    // (and again every 61st draw: local memory changes under a texture - other images, the pictures themselves)
    // (PS2HOST_SCENE_CHECK_IMAGE=<its key>, or =all: at every draw, each time it is another in local memory, or itself again)
    static const char* const followed_key = std::getenv("PS2HOST_SCENE_CHECK_IMAGE");
    static const u64 followed = followed_key ? std::strtoull(followed_key, nullptr, 16) : 0;
    static const bool follow_all = followed_key && !std::strcmp(followed_key, "all");
    // (PS2HOST_SCENE_CHECK_FROM=<picture>: only from there on; a texture read back at every draw is slow)
    static const char* const from = std::getenv("PS2HOST_SCENE_CHECK_FROM");
    static const u64 first = from ? std::strtoull(from, nullptr, 10) : 0;
    const bool follow = (follow_all || (followed && m.image == followed)) && FrameNumber() >= first;
    if (textured && (follow || seen.insert({m.image, c.tex0}).second || draws % 61 == 0)) {
        const std::shared_ptr<const scene::Image> image = scene::FindImage(m.image);
        const u32 tw = 1u << std::min(Bits(c.tex0, 26, 4), 10u), th = 1u << std::min(Bits(c.tex0, 30, 4), 10u);
        bool renamed = false;                           // (its pixels looked at in any case)
        // The name a pack would have it by: from the image against from the GS's memory and registers, as they are now.
        if (!image || !image->pack.bits) {
            ++unnamed;
            static std::map<u64, std::set<std::string>> none;       // (by the image: the GS's names for it)
            if (none[m.image].insert(texture_pack::NameOf(gs::TheGs().memory, c.tex0, c.clamp, call.texa, gs::TheGs().Clut().data()).Text()).second)
                std::fprintf(stderr, "[scene check] no pack name: image %016llX, %ux%u, tex0 %llX; the GS's names for it: %zu\n",
                             (unsigned long long)m.image, 1u << m.log2_width, 1u << m.log2_height, (unsigned long long)c.tex0, none[m.image].size());
        } else {
            const std::string mine = image->pack.Text(),
                              theirs = texture_pack::NameOf(gs::TheGs().memory, c.tex0, c.clamp, call.texa, gs::TheGs().Clut().data()).Text();
            ++names;
            renamed = mine != theirs;
            if (!renamed) {
                right.insert(mine);
            } else {
                ++names_differ;
                if (wrong.emplace(theirs, mine).second && wrong.size() <= 40)
                    std::fprintf(stderr, "[scene check] pack name %s, the GS's %s (tex0 %llX clamp %llX texa %llX)\n", mine.c_str(), theirs.c_str(),
                                 (unsigned long long)c.tex0, (unsigned long long)c.clamp, (unsigned long long)call.texa);
            }
        }
        if (names_only && !renamed) {
            if (draws % 20000 == 0) say();
            return;
        }
        const u64 texture = CachedTexture(s, c, call.texa, tw, th, 1);
        std::vector<u32> pixels;
        u32 w = 0, h = 0;
        if (!image || !s.renderer->ReadTexture(texture, &pixels, &w, &h)) {
            ++unread;
        } else {
            ++images;
            std::size_t apart = 0, compared = std::min(pixels.size(), image->rgba.size());
            if (w == image->width)
                for (std::size_t i = 0; i < compared; ++i) apart += pixels[i] != image->rgba[i];
            if (follow) {
                static std::unordered_map<u64, bool> losses;
                bool& lost = losses[m.image];
                const bool now = w != image->width || apart || !compared;
                if (now != lost)
                    std::fprintf(stderr, "[scene check] image %016llX at picture %llu: %s\n", (unsigned long long)m.image,
                                 (unsigned long long)FrameNumber(), now ? "another in local memory" : "itself in local memory again");
                lost = now;
            }
            if (renamed && w == image->width && !apart && compared) ++renamed_alike;
            if (w != image->width || apart || !compared) {
                static std::unordered_map<u64, u32> told;
                ++images_differ;
                if (++told[m.image] <= 3)
                    std::fprintf(stderr, "[scene check] image %016llX (%ux%u, %u levels): %zu of %zu texels not local memory's "
                                 "(%ux%u, tex0 %llX)\n", (unsigned long long)m.image, image->width, image->height,
                                 image->levels, apart, compared, w, h, (unsigned long long)c.tex0);
            }
        }
    }
    if (draws % 20000 == 0) say();
}
#endif

/* The GS's registers with a material's in place of what it says. The frame, the
   scissor, the depth buffer's place stay. (TBP0 where no target is; the image's
   key where OnDraw's fast path looks for a change.) `late`: the wrap, the
   blend, the tests and the depth write the registers' too. */
void OwnContext(const gs::Context& registers, const scene::Material& material, bool late, gs::Context* own) {
    *own = registers;
    own->tex0 = 0x3FFFull | 1ull << 14 | u64(material.log2_width) << 26 | u64(material.log2_height) << 30 | 1ull << 34;
    own->tex1 = material.sampler;
    if (!late) {
        own->clamp = material.wrap;
        own->alpha = material.blend;
        own->test = material.test;
        own->zbuf = (own->zbuf & ~(1ull << 32)) | ((material.depth_write & 1u) ? 0 : 1ull << 32);
    }
    own->miptbp1 = material.image;
    own->miptbp2 = material.depth_write >> scene::kSoftShift;       // (OnDraw's soft draws: no register's meaning, a change seen)
}

/* A 2D packet's vertex, as GifDecode's Register makes one (gs_decode.h). */
gs::Vertex VertexOf(const gs::Gs::NativeCall& call, const u32* w) {
    gs::Vertex v;
    v.x = (float(w[0] & 0xFFFF) - float(call.ofx)) / 16.0f;
    v.y = (float(w[0] >> 16) - float(call.ofy)) / 16.0f;
    v.z = w[1];
    v.r = u8(w[2]), v.g = u8(w[2] >> 8), v.b = u8(w[2] >> 16), v.a = u8(w[2] >> 24);
    std::memcpy(&v.s, w + 3, 4), std::memcpy(&v.t, w + 4, 4), std::memcpy(&v.q, w + 5, 4);
    v.u = w[6] & 0x3FFF, v.v = (w[6] >> 16) & 0x3FFF;
    return v;
}

/* The world's scale (SendWorldBegin; the GS thread's but for g_world_now). */
WorldScaleRule g_world_rule;
std::atomic<int> g_world_now{100};
int g_world_drawn = 100, g_world_least = WorldScaleRule::kLeast;
Owned* g_world_target = nullptr;        // the one being drawn at it
bool WorldScaleAuto(int* fixed) {
    const std::string set = Setting("world_scale", "auto");
    *fixed = std::atoi(set.c_str());
    if (*fixed) *fixed = std::clamp(*fixed, WorldScaleRule::kLeast, 100);
    return !*fixed;
}
std::atomic<int> g_speed_rounds{0};
std::atomic<double> g_speed_found{0.0};
void MeasureSpeed() {
    static int frames = 0;
    static double best = 0;
    constexpr int kRounds = 8, kEvery = 8;
    const int rounds = g_speed_rounds.load(std::memory_order_relaxed);
    if (!rounds || ++frames % kEvery) return;
    if (rounds == kRounds) best = 0;
    const double ns = g_bridge->renderer->MeasurePixel();
    if (ns > 0 && (best <= 0 || ns < best)) best = ns;
    if (g_speed_rounds.fetch_sub(1) == 1) {
        g_speed_found.store(best > 0 ? best : -1.0);
        std::fprintf(stderr, "[gpu speed] %.3f ns a pixel\n", best);
    }
}
/* Once a frame: the GPU's time looked at. */
void LookAtWorldScale() {
    int fixed = 0;
    static bool automatic = false;
    const bool now = WorldScaleAuto(&fixed) && !VirtualClock();     // (a scripted run's pictures are always the same ones)
    if (now && !automatic) g_world_rule.Start(std::atoi(Setting("world_scale_start", "100").c_str()));
    automatic = now;
    if (!now) return;
    static const auto began = std::chrono::steady_clock::now();
    const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - began).count();
    const int before = g_world_rule.percent();
    const int percent = g_world_rule.Look(seconds, double(ps2gpu::GpuBusyNanoseconds()) / 1e6, SpeedPictures(), SpeedRate(), g_world_least);
    static const bool log = std::getenv("PS2HOST_WORLD_SCALE_LOG") != nullptr;
    if (log && percent != before)
        std::fprintf(stderr, "[world scale] %.1f s: %d%% to %d%%, a picture %.0f%% of its time at %.0f a second\n", seconds, before,
                     percent, 100 * g_world_rule.load(), SpeedRate());
}
/* Automatic in virtual time, where nothing is measured: 100, or as PS2HOST_TEST_WORLD_SCALE=FRAME:PERCENT,... has it from each
   frame on. */
int TestWorldScale() {
    static const std::vector<std::pair<u64, int>> steps = [] {
        std::vector<std::pair<u64, int>> all;
        const char* e = std::getenv("PS2HOST_TEST_WORLD_SCALE");
        for (unsigned long long frame = 0; e && *e;) {
            int percent = 0, read = 0;
            if (std::sscanf(e, "%llu:%d%n", &frame, &percent, &read) != 2) break;
            all.emplace_back(frame, std::clamp(percent, WorldScaleRule::kLeast, 100));
            e += read;
            if (*e == ',') ++e;
        }
        return all;
    }();
    int percent = 100;
    for (const auto& [frame, to] : steps)
        if (FrameNumber() >= frame) percent = to;
    return percent;
}
int WorldScaleFor(bool cut, bool film) {
    int fixed = 0;
    if (!WorldScaleAuto(&fixed)) return fixed;
    const int asked = VirtualClock() ? TestWorldScale() : g_world_rule.percent();
    // (in a film the picture stands still enough for a change to be seen: with the next cut, or where it comes late without)
    if (film && !cut && !(asked < g_world_drawn && g_world_rule.load() > 1.0)) return g_world_drawn;
    return asked;
}
void WorldEnds(Bridge& s);
void WorldBegins(Bridge& s, const u32* words) {
    const u32 fbp = words[2], fbw = words[3], psm = words[4], gs_width = words[5], gs_height = words[6];
    if (g_world_target) {                   // (the last one never ended: here, or this picture goes into it too)
        static int told = 0;
        if (told++ < 5) std::fprintf(stderr, "[gpu] frame %llu: a world not ended before the next: ended\n", (unsigned long long)FrameNumber());
        WorldEnds(s);
    }
    const auto found = s.owned.find(std::make_tuple(fbp, fbw, psm, false));
    if (found == s.owned.end() || !found->second.width || !gs_width || !gs_height) return;
    // The target's pixels, and the least: the game's own count of them - in a part of the window (split screen) 300 lines, where
    // there are as many.
    const auto own = g_own_pixels.find(fbp);
    const u32 scale = s.renderer->Scale();
    const double across = own != g_own_pixels.end() ? double(own->second.width) / own->second.gs_width : scale;
    const double down = own != g_own_pixels.end() ? double(own->second.height) / own->second.gs_height : scale;
    const int least = own != g_own_pixels.end() ? std::clamp(int(std::ceil(30000.0 / (down * gs_height))), WorldScaleRule::kLeast, 75)
                                                : std::clamp(int(std::ceil(100.0 / down)), WorldScaleRule::kLeast, 100);
    g_world_least = least;
    int percent = WorldScaleFor((words[7] & 1) != 0, (words[7] & 2) != 0);
    if (own == g_own_pixels.end()) percent = std::max(percent, least);
    g_world_drawn = percent;
    g_world_now.store(percent, std::memory_order_relaxed);
    if (percent >= 100) return;
    const u32 width = found->second.width, height = found->second.height;
    Owned& target = Use(s, fbp, fbw, psm, false, width, height, std::min(gs_height, height));
    ps2gpu::GsRenderer::World world;
    world.fbp = fbp, world.fbw = fbw, world.psm = psm;
    world.target_width = target.width, world.target_height = target.height;
    world.zbp = words[8];
    world.gs_width = gs_width, world.gs_height = gs_height;
    world.width = std::max(2u, u32(std::lround(across * gs_width * percent / 200.0)) * 2);
    world.height = std::max(2u, u32(std::lround(down * gs_height * percent / 200.0)) * 2);
    static const float sharpness = std::getenv("PS2HOST_WORLD_SHARPNESS") ? float(std::atof(std::getenv("PS2HOST_WORLD_SHARPNESS"))) : 0.6f;
    world.sharpness = sharpness;
    s.renderer->BeginWorld(world);
    g_world_target = &target;
}
void WorldEnds(Bridge& s) {
    if (!g_world_target) return;
    s.renderer->EndWorld();
    Owned& target = *std::exchange(g_world_target, nullptr);
    Drew(s, target, 0, target.width, std::min(448u, target.height), 0);
}

/* A target's own size, or a copy from one to another (kPayloadTargets). */
void OnTargets(const u32* words, u32 count) {
    Bridge& s = *g_bridge;
    if (!s.primary) return;
    if (words[1] == 2 && count >= 9) return WorldBegins(s, words);
    if (words[1] == 3) return WorldEnds(s);
    if (words[1] == 0 && count >= 7) {
        const u32 fbp = words[2];
        const OwnPixels own{words[3], words[4], words[5], words[6]};
        if (own.width) g_own_pixels[fbp] = own;
        else if (!g_own_pixels.erase(fbp)) return;
        s.renderer->SetTargetPixels(fbp, own.gs_width, own.gs_height, own.width, own.height);
        for (auto& [key, o] : s.owned)              // (what it held is gone: nothing to write back; memory is not asked for it)
            if (o.fbp == fbp && !o.depth) {
                o.gpu_newer = o.rect_dirty = false;
                o.dirty_begin = ~0u, o.dirty_end = 0;
                o.dirty_pages.reset();
                o.stale = own.width == 0, o.stale_beyond = false;
                if (o.stale) o.stale_pages.set();
                o.checked = 0;
            }
        ++s.newer_epoch;
        ++g_mutations;
        return;
    }
    if (words[1] != 1 || count < 12) return;
    ps2gpu::GsRenderer::TargetCopy copy;
    std::memcpy(&copy, words + 2, sizeof copy);
    const auto from = s.owned.find(std::make_tuple(copy.from_fbp, copy.from_fbw, copy.from_psm, false));
    if (from == s.owned.end() || !from->second.width) return;
    const u32 width = from->second.width, height = from->second.height, rows = std::min(448u, height);
    Use(s, copy.from_fbp, copy.from_fbw, copy.from_psm, false, width, height, rows);
    Owned& to = Use(s, copy.to_fbp, copy.to_fbw, copy.to_psm, false, width, height, rows);
    s.renderer->CopyTarget(copy);
    Drew(s, to, 0, width, rows, 0);
}

/* A 2D packet's native draw (scene_2d.h): its primitives through OnDraw as the
   GS's would be, in the context the material makes. Its image not known: in the
   registers' own, which the game still writes. */
bool Draw2D(Bridge& s, const gs::Gs::NativeCall& call) {
    if (call.count < scene::k2DHead) return false;
    const u32 n = call.words[5 + scene::kMaterialWords], type = u32(call.prim & 7), each = type == 6 || type == 1 ? 2 : 3;
    const u32 step = type == 4 || type == 5 ? 1 : each;     // (a strip, a fan: a triangle a vertex)
    if (call.count < scene::k2DHead + n * scene::kVertexWords) return false;
    static scene::Material material;
    std::memcpy(&material, call.words + 5, sizeof material);
    const bool textured = (call.prim >> 4) & 1, late = (call.words[0] & scene::kPayloadLate) != 0;
    static const bool check = std::getenv("PS2HOST_SCENE_CHECK") != nullptr;
    if (check) {
        scene::Material checked = material;
        if (late) {
            const gs::Context& c = *call.context;
            checked.wrap = c.clamp, checked.blend = c.alpha, checked.test = c.test;
            checked.depth_write = Bits(c.zbuf, 32, 1) ? 0 : 1;
        }
#if !PS2HOST_NATIVE_ONLY
        CheckMaterial(s, call, checked);
#endif
    }
    const bool own = !textured || SceneImageKnown(s, material.image);
    static u64 without = 0;
    if (!own && ++without % 1000 == 1)
        std::fprintf(stderr, "[gpu] %llu 2D draws whose image is not known: the GS's texture drawn\n", (unsigned long long)without);
    static gs::Context context;
    if (own) OwnContext(*call.context, material, late, &context);
    static u64 generation = 0;
    ++generation;
    g_2d_material = own && textured ? &material : nullptr;
    g_flat_now = g_own_flat && s.primary;
    for (u32 i = 0; i + each <= n; i += step) {
        gs::Vertex v[3];
        for (u32 k = 0; k < each; ++k)
            v[k] = VertexOf(call, call.words + scene::k2DHead + (type == 5 && k == 0 ? 0 : i + k) * scene::kVertexWords);
        OnDraw(gs::Gs::DrawCall{call.prim, own ? &context : call.context, call.texa, v, each, call.fogcol, call.pabe,
                                ~0ull - (u64(1) << 62) - generation});
    }
    g_2d_material = nullptr, g_flat_now = false;
    return true;
}

/* The part of a pass's own buffer its triangles reach, a pixel around it, as SCISSOR's fields (x0, x1, y0, y1), of the
   shadows' pass alone (0x00395240, 0x003954D0): its buffer cleared to grey, the volumes' faces added and taken, 0x40 added
   and 0xC0 taken over all of it, and what is left - nothing, where no face was - taken from the picture. Outside the reach
   that leaves the picture's colour as it is and its alpha 0, which is all that is then done there (DrawPass;
   docs/design/RENDERER.md 19). False: not that pass to the letter, or a payload not whole. */
bool PassReach(const gs::Gs::NativeCall& call, std::int32_t reach[4]) {
    static const bool on = [] {
        const char* e = std::getenv("PS2HOST_SHADOW_REACH");
        return e && *e && *e != '0';
    }();
    if (!on || !call.words[1] || (call.texa & 0xFF)) return false;
    static constexpr u32 kColours[3] = {0x808080, 0x404040, 0xC0C0C0};      // (the buffer's sprites, in turn)
    u32 sprites = 0;
    bool down = false;
    float low[2] = {1e30f, 1e30f}, high[2] = {-1e30f, -1e30f};
    u32 at = scene::kPassHead;
    for (u32 d = 0; d < call.words[5]; ++d) {
        scene::PassDraw draw;
        if (at + scene::kPassDrawWords > call.count) return false;
        std::memcpy(&draw, call.words + at, sizeof draw);
        at += scene::kPassDrawWords;
        if (at + draw.vertices * scene::kVertexWords > call.count) return false;
        // (nothing after it is put down; every draw blended as its place asks, by what the packet itself says)
        const u32 type = draw.prim & 7;
        const bool own = (draw.set >> scene::kPassFrame & 1) && Bits(draw.value[scene::kPassFrame], 0, 9) == call.words[1] - 1;
        const u32 blend = u32(draw.value[scene::kPassAlpha] & 0xFF);
        if (down || !(draw.set >> scene::kPassFrame & 1) || (type != 3 && (type != 6 || draw.vertices != 2))) return false;
        if (!own) {
            const u64 tex0 = draw.value[scene::kPassTex0];
            // (a decal with the texel's alpha, of 16 bits: 0 where the buffer is black)
            if (type != 6 || sprites != 3 || (draw.prim & 0x50) != 0x50 || blend != 0x62 || (Bits(tex0, 20, 6) != 0x0A) ||
                Bits(tex0, 34, 3) != 3)
                return false;
            down = true;
        } else if (draw.prim & 0x10) {
            return false;
        } else if (type == 6) {
            if (sprites == 3 || (call.words[at + 2] & 0xFFFFFF) != kColours[sprites] ||
                (sprites && (!(draw.prim & 0x40) || blend != (sprites == 1 ? 0x68u : 0xA1u))))
                return false;
            ++sprites;
        }
        if (type == 3)
            for (u32 v = 0; v < draw.vertices; ++v) {
                const u32 xy = call.words[at + v * scene::kVertexWords];
                const float p[2] = {(float(xy & 0xFFFF) - float(call.ofx)) / 16.0f, (float(xy >> 16) - float(call.ofy)) / 16.0f};
                for (int k = 0; k < 2; ++k) low[k] = std::min(low[k], p[k]), high[k] = std::max(high[k], p[k]);
            }
        at += draw.vertices * scene::kVertexWords;
    }
    if (!down) return false;
    if (low[0] > high[0]) {                 // (no volume: nothing of the buffer is of use)
        reach[0] = reach[2] = 1, reach[1] = reach[3] = 0;
        return true;
    }
    for (int k = 0; k < 2; ++k) {
        reach[k * 2] = std::max(0, std::int32_t(std::floor(std::clamp(low[k], -4096.0f, 4096.0f))) - 1);
        reach[k * 2 + 1] = std::min(2047, std::int32_t(std::ceil(std::clamp(high[k], -4096.0f, 4096.0f))) + 1);
    }
    return true;
}

/* A pass (scene_2d.h): its draws in turn, each in the registers' context with
   what the packet says in place. */
bool DrawPass(const gs::Gs::NativeCall& call) {
    std::int32_t reach[4];
    const bool within = PassReach(call, reach);
    u32 at = scene::kPassHead;
    struct Own {                        // (its registers name a place in memory: no draw before or after is this state's)
        explicit Own(u32 word) { if (word) g_own_buffer = word - 1, ++g_mutations; }
        ~Own() { if (g_own_buffer != ~0u) g_own_buffer = ~0u, ++g_mutations; }
    } own(call.words[1]);
    struct Flat {                       // (what it draws is flat; an image of its own of another kind is the other renderer's)
        Flat() { g_flat_now = g_own_flat; }
        ~Flat() { g_flat_now = false; }
    } flat;
    static u64 generation = 0;
    static gs::Context context;
    for (u32 d = 0; d < call.words[5]; ++d) {
        scene::PassDraw draw;
        if (at + scene::kPassDrawWords > call.count) return false;
        std::memcpy(&draw, call.words + at, sizeof draw);
        at += scene::kPassDrawWords;
        if (at + draw.vertices * scene::kVertexWords > call.count) return false;
        context = *call.context;
        u64* const fields[scene::kPassRegisters] = {&context.tex0, &context.clamp, &context.tex1, &context.miptbp1,
                                                    &context.miptbp2, &context.scissor, &context.alpha, &context.test,
                                                    &context.fba, &context.frame, &context.zbuf};
        for (u32 i = 0; i < scene::kPassRegisters; ++i)
            if (draw.set >> i & 1) *fields[i] = draw.value[i];
        const u32 type = draw.prim & 7, each = type == 6 || type == 1 ? 2 : 3;
        if (within) {
            // (the buffer put down: around the reach its alpha alone, 0, by the same sprite)
            if (Bits(context.frame, 0, 9) != call.words[1] - 1) {
                const u64 whole = context.scissor, frame = context.frame;
                const std::int32_t sx0 = std::int32_t(Bits(whole, 0, 11)), sx1 = std::int32_t(Bits(whole, 16, 11));
                const std::int32_t sy0 = std::int32_t(Bits(whole, 32, 11)), sy1 = std::int32_t(Bits(whole, 48, 11));
                const bool none = reach[0] > reach[1] || reach[2] > reach[3];
                const std::int32_t top = none ? sy1 + 1 : std::clamp(reach[2], sy0, sy1 + 1);
                const std::int32_t bottom = none ? sy1 : std::clamp(reach[3], sy0 - 1, sy1);
                const std::int32_t around[4][4] = {{sx0, sx1, sy0, top - 1}, {sx0, sx1, bottom + 1, sy1},
                                                   {sx0, reach[0] - 1, top, bottom}, {reach[1] + 1, sx1, top, bottom}};
                context.frame |= u64(0x00FFFFFF) << 32;
                for (const auto& r : around) {
                    const std::int32_t x0 = std::max(r[0], sx0), x1 = std::min(r[1], sx1);
                    if (x0 > x1 || r[2] > r[3]) continue;
                    context.scissor = u64(x0) | u64(x1) << 16 | u64(r[2]) << 32 | u64(r[3]) << 48;
                    gs::Vertex v[2];
                    for (u32 k = 0; k < 2; ++k) {
                        v[k] = VertexOf(call, call.words + at + k * scene::kVertexWords);
                        v[k].r = v[k].g = v[k].b = v[k].a = 0;
                    }
                    ++generation;
                    OnDraw(gs::Gs::DrawCall{draw.prim & ~0x50u, &context, call.texa, v, 2, call.fogcol, call.pabe,
                                            ~0ull - (u64(1) << 61) - generation});
                }
                context.scissor = whole, context.frame = frame;
            }
            // (the buffer made a pixel further out: drawn larger, the box's first pixels are read from between it and the next)
            const std::int32_t more = Bits(context.frame, 0, 9) == call.words[1] - 1 && reach[0] <= reach[1] ? 1 : 0;
            const std::int32_t x0 = std::max(reach[0] - more, std::int32_t(Bits(context.scissor, 0, 11)));
            const std::int32_t x1 = std::min(reach[1] + more, std::int32_t(Bits(context.scissor, 16, 11)));
            const std::int32_t y0 = std::max(reach[2] - more, std::int32_t(Bits(context.scissor, 32, 11)));
            const std::int32_t y1 = std::min(reach[3] + more, std::int32_t(Bits(context.scissor, 48, 11)));
            if (x0 > x1 || y0 > y1) {                   // (nothing of it in the picture)
                at += draw.vertices * scene::kVertexWords;
                continue;
            }
            context.scissor = u64(x0) | u64(x1) << 16 | u64(y0) << 32 | u64(y1) << 48;
        }
        ++generation;
        for (u32 i = 0; i + each <= draw.vertices; i += each) {
            gs::Vertex v[3];
            for (u32 k = 0; k < each; ++k) v[k] = VertexOf(call, call.words + at + (i + k) * scene::kVertexWords);
            OnDraw(gs::Gs::DrawCall{draw.prim, &context, call.texa, v, each, call.fogcol, call.pabe,
                                    ~0ull - (u64(1) << 61) - generation});
        }
        at += draw.vertices * scene::kVertexWords;
    }
    return true;
}

/* A native draw (gs::Gs::Native): its meshes uploaded or released, then drawn
   through OnDraw as a primitive covering the scissor would be - the state,
   target and depth buffer made, the pages it may reach brought up to date and
   marked drawn - its renderer call the mesh's. False: not drawn (the packet's). */
bool OnNative(const gs::Gs::NativeCall& given) {
    Bridge& s = *g_bridge;
    if (!s.primary || given.count < 7) return false;
    struct Part {
        ~Part() { g_part = 0; }
    } part;
    if (ps2gpu::render_census::Any())
        g_part = given.words[0] & scene::kPayload2D ? ps2gpu::render_census::k2D
               : given.words[0] & scene::kPayloadPass ? ps2gpu::render_census::kPass
               : given.words[0] >> 24 ? given.words[0] >> 24 : ps2gpu::render_census::kNative;
    const ps2gpu::render_census::Timed timed(ps2gpu::render_census::kBridge, g_part);
    if (given.words[0] & scene::kPayload2D) return Draw2D(s, given);
    if (given.words[0] & scene::kPayloadPass) return DrawPass(given);
    // The game's own material (scene_draw.h), its words the payload's last.
    gs::Gs::NativeCall call = given;
    scene::Material material;
    bool own_material = false;
    // (a figure of few bones is shorter than any room's mesh)
    const u32 head = (call.words[0] & scene::kPayloadTriangles) ? scene::kTrianglesHead : (call.words[0] & 0x100) ? 7 : kNativeHead;
    if ((call.words[0] & scene::kPayloadMaterial) && !(call.words[0] & 0x200) && call.count >= head + scene::kMaterialWords) {
        call.count -= scene::kMaterialWords;
        std::memcpy(&material, call.words + call.count, sizeof material);
#if !PS2HOST_NATIVE_ONLY
        static const bool check = std::getenv("PS2HOST_SCENE_CHECK") != nullptr;
#endif
#if !PS2HOST_NATIVE_ONLY
        if (check) CheckMaterial(s, call, material);
#endif
        // (an image not known: drawn with the registers, as any native draw)
        own_material = !((call.prim >> 4) & 1) || s.scene_textures.count(material.image) || scene::FindImage(material.image);
        static u64 without = 0;
        if (!own_material && ++without % 10000 == 1)
            std::fprintf(stderr, "[gpu] %llu native draws whose image is not known: the GS's texture drawn\n",
                         (unsigned long long)without);
    }
    const u32 flags = call.words[0];
    const u64 key = u64(call.words[1]) | u64(call.words[2]) << 32;
    const bool triangles_given = (flags & scene::kPayloadTriangles) != 0;
    if (triangles_given && (call.count < scene::kTrianglesHead || call.count < scene::kTrianglesHead + u64(call.words[5]) * 12)) return false;
    if (flags & 2) {
        // (every mesh of the payload's kind: the room's, or the characters')
        const bool chars = (flags & 0x100) != 0;
        for (auto it = g_meshes.begin(); it != g_meshes.end();) {
            if (((*it >> 63) != 0) == chars) {
#if !PS2HOST_NATIVE_ONLY
                s.renderer->ReleaseMesh(*it);
#endif
                OwnMeshGone(s, *it);
                it = g_meshes.erase(it);
            } else {
                ++it;
            }
        }
    }
    if (flags & 0x100) {
        // The characters': their vertices uploaded (no indices of their own: each draw's).
        const u32 quads = call.words[5], indices = call.words[6];
        const u32 at = 7 + quads * 4 + indices;
        if ((flags & 1) && (flags & scene::kPayloadMeshIndices)) {
            if (call.count >= at + 2 && !g_meshes.count(key)) {
                const u32 vertices = call.words[at], own = call.words[at + 1];
                if (call.count >= at + 2 + vertices * 4 + own) {
#if !PS2HOST_NATIVE_ONLY
                    s.renderer->UploadMesh(key, call.words + at + 2, vertices, call.words + at + 2 + vertices * 4, own);
#endif
                    if (!(flags & 0x200)) OwnFigureMesh(s, key, call.words + at + 2, vertices, call.words + at + 2 + vertices * 4, own);
                    g_meshes.insert(key);
                }
            }
        } else if ((flags & 1) && call.count >= at + 1 && !g_meshes.count(key)) {
            const u32 vertices = call.words[at];
            if (call.count >= at + 1 + vertices * 4) {
#if !PS2HOST_NATIVE_ONLY
                s.renderer->UploadMesh(key, call.words + at + 1, vertices, nullptr, 0);
#endif
                g_meshes.insert(key);
            }
        }
    } else if (call.count < kNativeHead && !triangles_given) {
        return false;
    }
    if ((flags & 1) && !(flags & 0x100) && call.count >= kNativeHead + 2) {
        const u32 quads = call.words[kNativeHead], indices = call.words[kNativeHead + 1];
        if (call.count >= kNativeHead + 2 + quads * 4 + indices && !g_meshes.count(key)) {
            const u32* at = call.words + kNativeHead + 2;
#if !PS2HOST_NATIVE_ONLY
            s.renderer->UploadMesh(key, at, quads, at + quads * 4, indices);
#endif
            OwnMesh(s, key, at, quads, at + quads * 4, indices);
            g_meshes.insert(key);
        }
    }
    const gs::Context& c = *call.context;
    // A triangle over the scissor (its bounds clamped to it and to the target).
    const float x0 = float(Bits(c.scissor, 0, 11)), y0 = float(Bits(c.scissor, 32, 11));
    const float w = float(Bits(c.scissor, 16, 11)) + 1.0f - x0, h = float(Bits(c.scissor, 48, 11)) + 1.0f - y0;
    gs::Vertex v[3];
    v[0].x = x0, v[0].y = y0;
    v[1].x = x0 + 2.0f * w, v[1].y = y0;
    v[2].x = x0, v[2].y = y0 + 2.0f * h;
    static u64 generation = 0;
    const bool no_packet = (flags & 4) != 0;
    {
        // (the CPU's copy of the mesh, for a draw declined with no packet after it, and the check)
        NativeVerify& nv = TheVerify();
        if (flags & 2) {
            const bool chars = (flags & 0x100) != 0;
            for (auto it = nv.meshes.begin(); it != nv.meshes.end();)
                it = (((it->first >> 63) != 0) == chars) ? nv.meshes.erase(it) : std::next(it);
            if (chars) nv.indices.clear();
        }
        if ((flags & 1) && (flags & 0x100)) {
            const u32 quads = call.words[5], indices = call.words[6], at = 7 + quads * 4 + indices;
            if (flags & scene::kPayloadMeshIndices) {
                if (call.count >= at + 2 && call.count >= at + 2 + call.words[at] * 4 + call.words[at + 1]) {
                    const u32* own = call.words + at + 2 + call.words[at] * 4;
                    nv.meshes[key].assign(call.words + at + 2, own);
                    nv.indices[key].assign(own, own + call.words[at + 1]);
                }
            } else if (call.count >= at + 1 && call.count >= at + 1 + call.words[at] * 4)
                nv.meshes[key].assign(call.words + at + 1, call.words + at + 1 + call.words[at] * 4);
        }
        if ((flags & 1) && !(flags & 0x100) && call.count >= kNativeHead + 2) {
            const u32 quads = call.words[kNativeHead], indices = call.words[kNativeHead + 1];
            if (call.count >= kNativeHead + 2 + quads * 4 + indices)
                nv.meshes[key].assign(call.words + kNativeHead, call.words + kNativeHead + 2 + quads * 4 + indices);
        }
    }
    const bool judged = (flags & (scene::kPayloadJudged | scene::kPayloadClipped)) != 0;
    if (g_native_verify && !(flags & 0x100) && !triangles_given && !judged) {
        // (the VU's rounding: toward zero)
        const unsigned mode = _MM_GET_ROUNDING_MODE();
        _MM_SET_ROUNDING_MODE(_MM_ROUND_TOWARD_ZERO);
        VerifyMake(call.words, call.count, call.ofx, call.ofy);
        _MM_SET_ROUNDING_MODE(mode);
    }
    NativeDraw draw{call.words, call.count, call.ofx, call.ofy, false};
    // The state its triangles are drawn in where the CPU makes them: the material's own, as the mesh's draw has it.
    const gs::Context* drawn_in = call.context;
    u64 drawn_fogcol = call.fogcol;
    struct Declined {
        ~Declined() { g_declined_material = nullptr; }
    } declined;
    // PS2HOST_NATIVE_FALLBACK=1 (a test): every native draw with no packet after it drawn from the CPU's copy alone.
    static const bool force_fallback = std::getenv("PS2HOST_NATIVE_FALLBACK") != nullptr;
    {
        if (own_material) {
            static gs::Context own;
            OwnContext(*call.context, material, false, &own);
            drawn_fogcol = material.fog_colour;
            drawn_in = &own;
            draw.material = &material;
        }
        if (!(force_fallback && no_packet) && !triangles_given) {
            g_native = &draw;
            OnDraw(gs::Gs::DrawCall{call.prim, drawn_in, call.texa, v, 3, drawn_fogcol, call.pabe, ~0ull - ++generation});
            g_native = nullptr;
        }
    }
    g_declined_material = draw.material;
    if (triangles_given) {
        g_flat_now = g_own_flat && s.primary;       // (triangles made by the port, placed already)
        struct Flat { ~Flat() { g_flat_now = false; } } flat;
        // (each vertex as GifDecode's Register makes a packet's: gs_decode.h)
        const u32* w = call.words + scene::kTrianglesHead;
        for (u32 i = 0; i + 2 < call.words[5]; i += 3) {
            gs::Vertex t[3];
            for (int j = 0; j < 3; ++j, w += 12) {
                t[j].x = (float(w[8] & 0xFFFF) - float(call.ofx)) / 16.0f;
                t[j].y = (float(w[9] & 0xFFFF) - float(call.ofy)) / 16.0f;
                t[j].z = (w[10] >> 4) & 0xFFFFFF;
                t[j].r = u8(w[4]), t[j].g = u8(w[5]), t[j].b = u8(w[6]), t[j].a = u8(w[7]);
                std::memcpy(&t[j].s, w, 4), std::memcpy(&t[j].t, w + 1, 4), std::memcpy(&t[j].q, w + 2, 4);
                t[j].fog = u8((w[11] >> 4) & 0xFF);
            }
            OnDraw(gs::Gs::DrawCall{call.prim, drawn_in, call.texa, t, 3, drawn_fogcol, call.pabe, ~0ull - ++generation});
        }
        return true;
    }
    if (judged && !draw.drawn) {
        // (its triangles chosen on the CPU after all: payloads as of a mesh cut there)
        auto found = TheVerify().meshes.find(key);
        if (found == TheVerify().meshes.end() || !scene::g_judged_on_cpu) return false;
        const std::vector<u32>& held = found->second;
        const bool chars = (flags & 0x100) != 0;
        static std::vector<u32> quads;          // (a room's copy has its upload's two counts before them, its indices after)
        if (chars) quads = held;
        else quads.assign(held.begin() + 2, held.begin() + 2 + std::size_t(held[0]) * 4);
        gs::Gs::NativeCall one = given;
        scene::g_judged_on_cpu(given.words, given.count, quads, [&](const u32* words, u32 count) {
            one.words = words, one.count = count, one.prim = u64(words[3]) | u64(words[4]) << 32;
            OnNative(one);
        });
        static u64 made = 0;
        if (++made % 10000 == 1)
            std::fprintf(stderr, "[gpu] judged draws: %llu declined, their triangles chosen on the CPU\n", (unsigned long long)made);
        return true;
    }
    if (no_packet && (flags & 0x200) && !draw.drawn) {
        // RenderWare's declined: its triangles made on the CPU (rw_native.h, the shader's twin).
        static std::vector<gs::Vertex> tris;
        tris.clear();
        auto found = TheVerify().meshes.find(key);
        const u32 quads = call.words[5], indices = call.words[6];
        if (found != TheVerify().meshes.end()) {
            const float* h = reinterpret_cast<const float*>(call.words + 7);
            const u32* index = call.words + 7 + quads * 4;
            const std::vector<u32>& m = found->second;
            const unsigned mode = _MM_GET_ROUNDING_MODE();
            _MM_SET_ROUNDING_MODE(_MM_ROUND_TOWARD_ZERO);
            for (u32 i = 0; i + 2 < indices; i += 3) {
                bool fits = true;
                for (int j = 0; j < 3; ++j)
                    if (std::size_t(ps2host::rw_native::RwVertexOf(h, index[i + j]) + 1) * 12 > m.size()) fits = false;
                if (!fits || !ps2host::rw_native::RwDrawn(h, m.data(), index[i])) continue;
                for (int j = 0; j < 3; ++j) {
                    ps2host::rw_native::GsVertex o;
                    ps2host::rw_native::RwVertex(h, m.data(), ps2host::rw_native::RwVertexOf(h, index[i + j]), &o);
                    gs::Vertex v;
                    v.x = (float(o.xyz[0] & 0xFFFF) - float(call.ofx)) / 16.0f;
                    v.y = (float(o.xyz[1] & 0xFFFF) - float(call.ofy)) / 16.0f;
                    v.z = (o.xyz[2] >> 4) & 0xFFFFFF;
                    v.r = u8(o.rgba[0]), v.g = u8(o.rgba[1]), v.b = u8(o.rgba[2]), v.a = u8(o.rgba[3]);
                    std::memcpy(&v.s, &o.stq[0], 4), std::memcpy(&v.t, &o.stq[1], 4), std::memcpy(&v.q, &o.stq[2], 4);
                    v.fog = u8(o.fog);
                    tris.push_back(v);
                }
            }
            _MM_SET_ROUNDING_MODE(mode);
        }
        for (size_t i = 0; i + 2 < tris.size(); i += 3)
            OnDraw(gs::Gs::DrawCall{call.prim, call.context, call.texa, &tris[i], 3, call.fogcol, call.pabe,
                                    ~0ull - ++generation});
        draw.drawn = true;
    } else if (no_packet && (flags & 0x100) && !draw.drawn) {
        // The characters' declined: their triangles made on the CPU, from the payload (the vertices' CPU copy).
        static std::vector<gs::Vertex> tris;
        tris.clear();
        auto found = TheVerify().meshes.find(key);
        const u32 quads = call.words[5], indices = call.words[6];
        if (found != TheVerify().meshes.end()) {
            const float* h = reinterpret_cast<const float*>(call.words + 7);
            const u32* index = call.words + 7 + quads * 4;
            u32 triangles = indices;
            if (!indices && (flags & scene::kPayloadMeshIndices)) {
                const std::vector<u32>& own = TheVerify().indices[key];
                index = own.data(), triangles = u32(own.size());
            }
            const std::vector<u32>& m = found->second;
            const unsigned mode = _MM_GET_ROUNDING_MODE();
            _MM_SET_ROUNDING_MODE(_MM_ROUND_TOWARD_ZERO);
            u32 alpha;
            std::memcpy(&alpha, h + 103, 4);
            auto vertex = [&](u32 i) {
                gs::Vertex v;
                u32 stq[3], rgba[4], xyzf[4];
                if (i < 2) {
                    const u32* kq = reinterpret_cast<const u32*>(h + 104 + 12 * i);
                    std::memcpy(stq, kq, 12), std::memcpy(rgba, kq + 4, 16), std::memcpy(xyzf, kq + 8, 16);
                } else {
                    const float* q = reinterpret_cast<const float*>(m.data() + std::size_t(i) * 20);
                    const u32* w = m.data() + std::size_t(i) * 20;
                    ps2host::native_chars::Vertex nv;
                    (void)w;
                    ps2host::native_chars::MakeVertex(h, q, true, &nv);
                    std::memcpy(stq, nv.stq, 12);
                    rgba[0] = nv.rgb[0], rgba[1] = nv.rgb[1], rgba[2] = nv.rgb[2], rgba[3] = alpha;
                    xyzf[0] = nv.xyz[0], xyzf[1] = nv.xyz[1], xyzf[2] = nv.xyz[2], xyzf[3] = nv.fog4;
                }
                v.x = (float(xyzf[0] & 0xFFFF) - float(call.ofx)) / 16.0f;
                v.y = (float(xyzf[1] & 0xFFFF) - float(call.ofy)) / 16.0f;
                v.z = (xyzf[2] >> 4) & 0xFFFFFF;
                v.r = u8(rgba[0]), v.g = u8(rgba[1]), v.b = u8(rgba[2]), v.a = u8(rgba[3]);
                std::memcpy(&v.s, &stq[0], 4), std::memcpy(&v.t, &stq[1], 4), std::memcpy(&v.q, &stq[2], 4);
                v.fog = u8((xyzf[3] >> 4) & 0xFF);
                return v;
            };
            for (u32 i = 0; i + 2 < triangles; i += 3)
                for (int j = 0; j < 3; ++j) tris.push_back(vertex(index[i + j]));
            _MM_SET_ROUNDING_MODE(mode);
        }
        for (size_t i = 0; i + 2 < tris.size(); i += 3)
            OnDraw(gs::Gs::DrawCall{call.prim, drawn_in, call.texa, &tris[i], 3, drawn_fogcol, call.pabe,
                                    ~0ull - ++generation});
        draw.drawn = true;
    } else if (!draw.drawn && no_packet) {
        // Declined, and no packet after it: its triangles from the CPU's copy, each as the packet's would be.
        static std::vector<gs::Vertex> tris;
        bool open = false;
        const unsigned mode = _MM_GET_ROUNDING_MODE();
        _MM_SET_ROUNDING_MODE(_MM_ROUND_TOWARD_ZERO);
        MeshTriangles(call.words, call.count, call.ofx, call.ofy, &tris, &open);
        _MM_SET_ROUNDING_MODE(mode);
        for (size_t i = 0; i + 2 < tris.size(); i += 3)
            OnDraw(gs::Gs::DrawCall{call.prim, drawn_in, call.texa, &tris[i], 3, drawn_fogcol, call.pabe,
                                    ~0ull - ++generation});
        draw.drawn = true;
        static u64 fallbacks = 0;
        if (++fallbacks % 10000 == 1)
            std::fprintf(stderr, "[gpu] native draws: %llu declined with no packet, drawn from the CPU's copy\n",
                         (unsigned long long)fallbacks);
    }
    {
        // PS2HOST_NATIVE_DRAW_LOG=1: how many were drawn so, every 50,000.
        static const bool log = std::getenv("PS2HOST_NATIVE_DRAW_LOG") != nullptr;
        static u64 drawn = 0, declined = 0;
        ++(draw.drawn ? drawn : declined);
        if (log && (drawn + declined) % 50000 == 0)
            std::fprintf(stderr, "[gpu] native draws: %llu drawn, %llu left to their packets; %zu meshes held\n",
                         (unsigned long long)drawn, (unsigned long long)declined, g_meshes.size());
    }
    return draw.drawn;
}

/* `alpha`: the pixels' own (else opaque). */
void WriteBmp(const std::string& path, const std::vector<u32>& rgba, u32 stride, u32 w, u32 h, bool alpha) {
    std::FILE* f = std::fopen(path.c_str(), "wb");
    if (!f) return;
    const u32 data = w * h * 4, file = 54 + data;
    unsigned char header[54] = {'B', 'M'};
    auto put32 = [&](int at, u32 v) { for (int i = 0; i < 4; ++i) header[at + i] = (v >> (8 * i)) & 0xFF; };
    put32(2, file);
    put32(10, 54);
    put32(14, 40);
    put32(18, w);
    put32(22, u32(-std::int32_t(h)));                   // top-down
    header[26] = 1;
    header[28] = 32;
    put32(34, data);
    std::fwrite(header, 1, 54, f);
    for (u32 y = 0; y < h; ++y)
        for (u32 x = 0; x < w; ++x) {
            const u32 c = rgba[std::size_t(y) * stride + x];
            const unsigned char px[4] = {(unsigned char)(c >> 16), (unsigned char)(c >> 8), (unsigned char)c,
                                         alpha ? (unsigned char)(c >> 24) : (unsigned char)0xFF};
            std::fwrite(px, 1, 4, f);
        }
    std::fclose(f);
}

}  // namespace

/* The displayed buffer to the window from the GPU's target (the software
   picture where the GPU has none), on the thread the GS runs on. */
/* The internal resolution the "resolution" setting asks for (PC SETTINGS):
   original 1, 2x 2, display as many times the PS2's 448 lines as the window
   has (at most 4) - times supersampling's factor (ANTI-ALIASING), at most 8
   in all. */
u32 ResolutionScale(const ps2gpu::Display* display) {
    const std::string wanted = Setting("resolution", "original");
    // "2x" (the menu's), or 3x and 4x written into the file by hand.
    if (wanted.size() == 2 && wanted[1] == 'x' && wanted[0] >= '2' && wanted[0] <= '4') return u32(wanted[0] - '0');
    if (wanted == "display") {
        const u32 lines = display ? display->PixelHeight() : 0;
        return std::min(4u, std::max(1u, lines / 448u));
    }
    return 1;
}
void AskGpuSpeed() {
    g_speed_found.store(0.0);
    g_speed_rounds.store(8);
}
double GpuSpeed() { return g_speed_found.load(); }
int WorldScaleNow() { return g_world_now.load(std::memory_order_relaxed); }
std::mutex g_light_lock;
ShownLight g_light;
ShownLight ShownLightNow() {
    std::lock_guard<std::mutex> hold(g_light_lock);
    return g_light;
}
std::atomic<u32> g_scale_now{1};
void SetGpuWholeSprites(bool on) { ps2gpu::SetGpuWholeSprites(on); }
u32 GpuScaleNow() { return g_scale_now.load(std::memory_order_relaxed); }
std::atomic<u32> g_least_scale{1};
void SetGpuLeastScale(u32 scale) { g_least_scale.store(std::max(1u, scale), std::memory_order_relaxed); }
u32 WantedScale(const ps2gpu::Display* display) {
    return std::min(8u, std::max(ResolutionScale(display), g_least_scale.load(std::memory_order_relaxed)) * SupersamplingFactor());
}

/* The device of a run without a window: PS2HOST_RENDERER=d3d11 a Direct3D 11 one (a scripted run's regressions on that
   backend), else Vulkan's. */
std::unique_ptr<ps2gpu::Gpu> DeviceOfItsOwn(std::string* error) {
    const char* api = std::getenv("PS2HOST_RENDERER");
    return api && std::strcmp(api, "d3d11") == 0 ? ps2gpu::CreateD3D11Gpu(error) : ps2gpu::CreateGpu(error);
}

/* A new internal resolution: what the GPU drew goes to its local memory
   first, the renderer drops its targets and depth buffers, and every image
   comes back from memory at the new size as it is next used. */
/* The GPU's device lost (a hang or fault the driver reset: ps2gpu::DeviceLost) - at a frame's start on the GS
   thread, the renderer made again on a new device (the window's, ResetDevice: the window kept) and everything
   the bridge knew to be on the GPU forgotten: the images back from local memory as they are next used (what the
   GPU had drawn and not written back is lost: a frame or two of what the CPU last had), every texture decoded
   again, the CLUT and memory sent again, the native meshes uploaded again from their CPU copies. The game goes
   on: before, it froze, every draw after declined (an item picked up, File #2, 2026-11-11).
   A device that cannot be made at once is tried again (three times, a while between: a driver restarting takes
   one), and one lost over and over - five times within a minute - is not made again: a GPU or a driver that
   cannot hold a device, the game ended with that said rather than resetting it for good.
   PS2HOST_GPU_LOSE_AT_FRAME=n (a test): the device taken as lost at frame n. */
bool RecoverLostGpu(Bridge& b, u64 frame) {
    // PS2HOST_TEST_MSAA=4@7500,1@8800 (a test): the player's MSAA changed at those frames, as in SETTINGS.
    static const char* const msaa_at = std::getenv("PS2HOST_TEST_MSAA");
    for (const char* at = msaa_at; at && *at; at = std::strchr(at, ',') ? std::strchr(at, ',') + 1 : nullptr) {
        unsigned samples = 0;
        unsigned long long when = 0;
        if (std::sscanf(at, "%u@%llu", &samples, &when) == 2 && when == frame) ps2gpu::SetGpuMsaa(samples);
    }
    static const u64 lose_at = std::getenv("PS2HOST_GPU_LOSE_AT_FRAME")
                                   ? std::strtoull(std::getenv("PS2HOST_GPU_LOSE_AT_FRAME"), nullptr, 10) : 0;
    static bool lost_once = false;
    if (lose_at && frame >= lose_at && !lost_once && g_meshes.size() >= 20) {      // (in a scene: its meshes to send again)
        lost_once = true;
        ps2gpu::LoseDevice();
    }
    if (!ps2gpu::DeviceLost()) return false;
    const auto began = std::chrono::steady_clock::now();
    const u32 scale = b.renderer->Scale();
    std::fprintf(stderr, "[gpu] frame %llu: the GPU's device lost - the renderer made again\n", (unsigned long long)frame);
    b.renderer.reset();                 // (the threaded renderer's thread joined: nothing of it left on the device)
    ps2gpu::Display* display = WindowDisplay();
    std::string error;
    static std::deque<std::chrono::steady_clock::time_point> losses;
    losses.push_back(began);
    while (!losses.empty() && began - losses.front() > std::chrono::seconds(60)) losses.pop_front();
    const bool over_and_over = losses.size() >= 5;
    if (over_and_over) error = "lost five times within a minute";
    for (int attempt = 0; attempt < 3 && !b.renderer && !over_and_over; ++attempt) {
        if (attempt) {
            std::fprintf(stderr, "[gpu] the device not made again (%s): tried again\n", error.c_str());
            std::this_thread::sleep_for(std::chrono::milliseconds(500 << attempt));
        }
        ps2gpu::Gpu* device = nullptr;
        if (display) {
            if (display->ResetDevice()) device = WindowGpu();
            else error = "the window's device";
        } else {
            b.gpu.reset();
            ps2gpu::DeviceMadeAgain();
            b.gpu = DeviceOfItsOwn(&error);
            if (!b.gpu) ps2gpu::LoseDevice();       // (none: lost still)
            device = b.gpu.get();
        }
        if (device) b.renderer = ps2gpu::CreateGsRenderer(*device, &error);
        if (device && !b.renderer) ps2gpu::LoseDevice();        // (made again with the device, next time round)
    }
    if (!b.renderer) {
        std::fprintf(stderr, "[gpu] the renderer could not be made again (%s): the game cannot draw\n", error.c_str());
        std::fflush(stderr);
        throw std::runtime_error("the GPU's device was lost and could not be made again");
    }
    const char* threaded = std::getenv("PS2HOST_GPU_THREAD");
    if (!threaded || std::strcmp(threaded, "0") != 0)
        b.renderer = ps2gpu::MakeThreadedGsRenderer(std::move(b.renderer));
    b.renderer->SetScaleRule(g_rule_begin, g_rule_end, g_rule_fbw);
    b.renderer->SetScale(scale);
    for (const auto& [fbp, own] : g_own_pixels) b.renderer->SetTargetPixels(fbp, own.gs_width, own.gs_height, own.width, own.height);
    // Nothing on the GPU now: the images stale (as Rescale's, nothing written back - there is nothing to read),
    for (auto& [key, o] : b.owned) {
        o.stale = true;
        o.stale_beyond = false;
        o.why = 0;
        o.by16 = false;
        o.stale_row0 = 0;
        o.stale_row1 = ~0u;
        o.stale_pages.set();
        o.gpu_newer = false;
        o.dirty_begin = ~0u;
        o.dirty_end = 0;
        o.dirty_pages.reset();
        o.rect_dirty = false;
        o.checked = 0;
    }
#if !PS2HOST_NATIVE_ONLY
    // every block the CPU's to send, the CLUT's rows too,
    std::fill(b.blocks.begin(), b.blocks.end(), Bridge::kCpuNewer);
    b.patch.blocks.clear();
    b.clut_cpu = 0xFFFF;
    b.clut_gpu = 0;
#endif
    // no texture decoded,
    b.textures.clear();
    b.texture_lru.clear();
    for (auto& page : b.texture_pages) page.clear();
    b.texture_bytes = 0;
    b.texture_budget = 0;
    b.texture_state = {~0ull, 0, 0, 0};
    // none of the game's own images uploaded (sent again as they are drawn),
    b.scene_textures.clear();
    b.scene_lru.clear();
    b.scene_moving.clear();
    b.scene_bytes = 0;
    b.drawn.clear();
    b.depth_seeded.clear();
    g_held = -1;
    // and the native meshes again, from the CPU's copies (TheVerify's, kept for a declined draw).
    g_meshes.clear();
    g_own_meshes.clear();
#if PS2HOST_NATIVE_ONLY
    if (!b.renderer->StartScene()) std::fprintf(stderr, "[own renderer] not made again after the lost device: nothing is drawn\n");
#else
    if ((g_own_rooms || g_own_figures || g_own_flat) && !b.renderer->StartScene()) NoOwnRenderer("not made again after the lost device");
#endif
    std::size_t meshes = 0;
    for (const auto& [key, m] : TheVerify().meshes) {
        if (key >> 63) {                // the characters': their vertices, four words a quadword, and the triangles of their own
            const auto own = TheVerify().indices.find(key);
            const bool has = own != TheVerify().indices.end() && !own->second.empty();
#if !PS2HOST_NATIVE_ONLY
            b.renderer->UploadMesh(key, m.data(), m.size() / 4, has ? own->second.data() : nullptr, has ? own->second.size() : 0);
#endif
            if (has) OwnFigureMesh(b, key, m.data(), u32(m.size() / 4), own->second.data(), u32(own->second.size()));
        } else {                        // the room's: quadwords, indices, then them
            if (m.size() < 2 || m.size() < 2 + std::size_t(m[0]) * 4 + m[1]) continue;
#if !PS2HOST_NATIVE_ONLY
            b.renderer->UploadMesh(key, m.data() + 2, m[0], m.data() + 2 + std::size_t(m[0]) * 4, m[1]);
#endif
            OwnMesh(b, key, m.data() + 2, m[0], m.data() + 2 + std::size_t(m[0]) * 4, m[1]);
        }
        g_meshes.insert(key);
        ++meshes;
    }
    ++b.newer_epoch;
    ++g_mutations;
    std::fprintf(stderr, "[gpu] the renderer made again in %.0f ms (%zu meshes sent again)\n",
                 std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - began).count(), meshes);
    return true;
}

void Rescale(Bridge& b, u32 scale) {
#if !PS2HOST_NATIVE_ONLY
    for (auto& [key, o] : b.owned)
        if (o.gpu_newer) WriteBack(b, o);
#endif
    b.renderer->SetScale(scale);
    for (auto& [key, o] : b.owned) {
        o.stale = true;
        o.stale_beyond = false;
        o.why = 0;
        o.by16 = false;
        o.stale_row0 = 0;
        o.stale_row1 = ~0u;
        o.stale_pages.set();
        o.gpu_newer = false;
        o.dirty_begin = ~0u;
        o.dirty_end = 0;
        o.dirty_pages.reset();
        o.rect_dirty = false;
        o.checked = 0;
    }
    ++b.newer_epoch;
    ++g_mutations;
    std::fprintf(stderr, "[gpu] internal resolution: %ux\n", unsigned(scale));
}

/* The game's scale rule changed: as Rescale, the images dropped and back
   from memory. */
void RescaleRule(Bridge& b, u32 fbp_begin, u32 fbp_end, u32 max_fbw) {
    const u32 scale = b.renderer->Scale();
#if !PS2HOST_NATIVE_ONLY
    for (auto& [key, o] : b.owned)
        if (o.gpu_newer) WriteBack(b, o);
#endif
    b.renderer->SetScaleRule(fbp_begin, fbp_end, max_fbw);
    b.renderer->SetScale(scale);
    for (auto& [key, o] : b.owned) {
        o.stale = true;
        o.stale_beyond = false;
        o.why = 0;
        o.by16 = false;
        o.stale_row0 = 0;
        o.stale_row1 = ~0u;
        o.stale_pages.set();
        o.gpu_newer = false;
        o.dirty_begin = ~0u;
        o.dirty_end = 0;
        o.dirty_pages.reset();
        o.rect_dirty = false;
        o.checked = 0;
    }
    ++b.newer_epoch;
    ++g_mutations;
}

bool ShownPicture(std::vector<u32>* pixels, u32* width, u32* height) {
#if !PS2HOST_NATIVE_ONLY
    u32 fbp = 0, fbw = 0, psm = 0;
    if (g_bridge && gs::TheGs().Displayed(&fbp, &fbw, &psm)) {
        auto found = g_bridge->owned.find(std::make_tuple(fbp, fbw, psm, false));
        if (found != g_bridge->owned.end() && found->second.gpu_newer) WriteBack(*g_bridge, found->second);
    }
#endif
    return gs::TheGs().Picture(pixels, width, height);
}

/* The game's picture as it is shown, at the internal resolution: BGRA. */
static bool FullPicture(std::vector<u32>* pixels, u32* width, u32* height) {
    u32 fbp = 0, fbw = 0, psm = 0, w = 0, h = 0;
    std::vector<u32> all;
    if (g_bridge && gs::TheGs().Displayed(&fbp, &fbw, &psm)) {
        auto found = g_bridge->owned.find(std::make_tuple(fbp, fbw, psm, false));
        if (found != g_bridge->owned.end() && !found->second.stale &&
            g_bridge->renderer->ReadTargetFull(fbp, fbw, psm, &all, &w, &h)) {
            const u32 k = g_bridge->renderer->Scale();
            *width = w, *height = h;
            PicturePart(fbp, k, std::min(gs::TheGs().ShownLines(), 448u), width, height);
            pixels->resize(std::size_t(*width) * *height);
            for (u32 y = 0; y < *height; ++y)
                for (u32 x = 0; x < *width; ++x) {
                    const u32 c = all[std::size_t(y) * w + x];
                    (*pixels)[std::size_t(y) * *width + x] = (c & 0xFF00FF00u) | ((c & 0xFF) << 16) | ((c >> 16) & 0xFF);
                }
            return true;
        }
    }
    return gs::TheGs().Picture(pixels, width, height);
}

/* Where the display cannot lay it over by itself (SetPage) - a port's page over the game's picture (SetPagePicture), put together by the processor: when the page has changed, and
   every other picture where the game goes on behind it - else twice a second, for what is changed about the picture. */
static bool PresentPage(ps2gpu::Display& display) {
    static std::vector<u32> shown;
    static u32 w = 0, h = 0;
    static u64 of = 0;
    static int since = 0;
    u64 made = 0;
    bool live = false;
    if (!PageShown(&made, &live)) {
        if (!shown.empty()) std::vector<u32>().swap(shown);
        return false;
    }
    if (shown.empty() || made != of || ++since >= (live ? 2 : 30)) {
        std::vector<u32> page, game;
        u32 game_w = 0, game_h = 0;
        if (!PagePicture(&page, &w, &h)) return false;
        if (!FullPicture(&game, &game_w, &game_h)) game_w = game_h = 0;
        PageOverPicture(page, w, h, game, game_w, game_h, &shown);
        of = made;
        since = 0;
    }
    display.Present(shown.data(), w, h);
    return true;
}

void SaveFullFrame(const std::string& path) {
    std::vector<u32> pixels;
    u32 w = 0, h = 0;
    if (!FullPicture(&pixels, &w, &h)) return;
    for (u32& c : pixels) c = (c & 0xFF00FF00u) | ((c & 0xFF) << 16) | ((c >> 16) & 0xFF);     // (WriteBmp's order)
    WriteBmp(path, pixels, w, w, h);
}

void SavePageFrame(const std::string& path) {
    std::vector<u32> page, game, both;
    u32 w = 0, h = 0, game_w = 0, game_h = 0;
    if (!PagePicture(&page, &w, &h)) return;
    if (!FullPicture(&game, &game_w, &game_h)) game_w = game_h = 0;
    PageOverPicture(page, w, h, game, game_w, game_h, &both);
    for (u32& c : both) c = (c & 0xFF00FF00u) | ((c & 0xFF) << 16) | ((c >> 16) & 0xFF);     // (WriteBmp's order)
    WriteBmp(path, both, w, w, h);
}

/* How light the game's shown picture is (ShownLightNow), looked at a few times a second - PS2HOST_LIGHT_LOG=1 (a test): each
   picture, and said. */
void LookAtLight(u64 frame) {
    static const bool each = [] { const char* e = std::getenv("PS2HOST_LIGHT_LOG"); return e && *e != '0'; }();
    static u64 last = 0;
    static auto when = std::chrono::steady_clock::time_point{};
    const auto now = std::chrono::steady_clock::now();
    if (!each && (VirtualClock() ? frame < last + 15 && frame >= last : now - when < std::chrono::milliseconds(200))) return;
    last = frame, when = now;
    u32 fbp = 0, fbw = 0, psm = 0;
    if (!g_bridge || !gs::TheGs().Displayed(&fbp, &fbw, &psm)) return;
    g_bridge->renderer->LookAtTarget(fbp, fbw, psm, std::min(gs::TheGs().ShownLines(), 448u), [frame, fbp](std::uint32_t most, float mean) {
        {
            std::lock_guard<std::mutex> hold(g_light_lock);
            ++g_light.looks, g_light.frame = frame, g_light.fbp = fbp, g_light.most = int(most), g_light.mean = mean;
        }
        if (each) std::fprintf(stderr, "[light] frame %llu FBP %X: mean %.1f, most %u, the world at %d%%\n", (unsigned long long)frame, unsigned(fbp), mean, unsigned(most), WorldScaleNow());
    });
}

/* The displayed target's labels (SendPictureLabels), for the display's next image. */
void GivePictureLabels(ps2gpu::Display& display, u32 fbp) {
    static bool given = false;
    const auto found = g_picture_labels.find(fbp);
    const bool any = found != g_picture_labels.end() && !found->second.empty();
    if (!any && !given) return;
    std::vector<ps2gpu::Display::Label> labels;
    if (any)
        for (const PictureLabel& l : found->second) labels.push_back({l.pixels, l.width, l.height, l.x, l.y, l.alpha});
    given = any;
    display.SetLabels(std::move(labels));
}

/* The picture shown last, that it is not copied, smoothed and shown again while nothing of it has changed: at FRAME RATE 30
   each came up twice, and cost a weak chip a second time what the window's every pixel costs. The screen keeps what it has.
   Shown again after three left out all the same (a window dragged out from behind another). PS2HOST_SHOW_AGAIN=1: always. */
struct LastShown {
    std::uint64_t image = 0, serial = 0, beside = 0;
    u32 width = 0, height = 0;
    int left_out = 0;
} g_shown_picture;
bool ShownAlready(ps2gpu::Display& display, std::uint64_t image, std::uint64_t serial, u32 width, u32 height) {
    static const bool always = [] { const char* e = std::getenv("PS2HOST_SHOW_AGAIN"); return e && *e != '0'; }();
    const LastShown now{image, serial, display.Beside(), width, height, 0};
    LastShown& was = g_shown_picture;
    if (!always && now.beside && !display.Vrr() && was.image == image && was.serial == serial && was.beside == now.beside &&
        was.width == width && was.height == height && was.left_out < 3) {
        ++was.left_out;
        return true;
    }
    was = now;
    return false;
}

/* What a port shows over the game's picture or in its place, given to the display to lay it there itself. */
enum class Laid { kNothing, kOver, kInPlace, kNot };
Laid LayPage(ps2gpu::Display& display) {
    const CoverPicture cover = CoverNow();
    if (!display.SetPage({cover.pixels, cover.width, cover.height, cover.made, float(cover.light) / 256.0f, cover.over})) return Laid::kNot;
    return !cover.pixels ? Laid::kNothing : cover.over ? Laid::kOver : Laid::kInPlace;
}

void PresentGpuPicture(ps2gpu::Display& display, u64 due_ns) {
    std::vector<u32> cover;
    const LastShown before = std::exchange(g_shown_picture, {});     // (another picture below: this one forgotten)
    const Laid laid = LayPage(display);
    if (laid == Laid::kInPlace) {               // a port's movie or page (once: the screen keeps it)
        g_shown_picture = before;
        if (!due_ns || !ShownAlready(display, 1, 0, 1, 1)) display.PresentPage();
        else PictureLeftOut(due_ns);
        return;
    }
    u32 cover_w = 0, cover_h = 0;
    if (laid == Laid::kNot) {
        if (MoviePicture(&cover, &cover_w, &cover_h)) {
            display.Present(cover.data(), cover_w, cover_h);
            return;
        }
        if (PresentPage(display)) return;
    }
    if (laid != Laid::kOver && LoadingScreen(&cover)) {     // a port's loading screen in its place
        display.Present(cover.data(), 640, 448);
        return;
    }
    u32 fbp = 0, fbw = 0, psm = 0;
    if (g_bridge && gs::TheGs().Displayed(&fbp, &fbw, &psm)) {
        auto found = g_bridge->owned.find(std::make_tuple(fbp, fbw, psm, false));
        std::uint64_t image = 0;
        int layout = 0;
        u32 w = 0, h = 0;
        if (found != g_bridge->owned.end() && !found->second.stale &&
            g_bridge->renderer->DisplayTarget(fbp, fbw, psm, &image, &layout, &w, &h)) {
            // The target's own pixels, as many as the picture's 640x448 at the
            // internal resolution.
            const u32 k = g_bridge->renderer->Scale();
            const u32 lines = std::min(gs::TheGs().ShownLines(), 448u);    // 224 in field mode
            PicturePart(fbp, k, lines, &w, &h);
            g_shown_picture = before;
            if (due_ns && ShownAlready(display, image, found->second.drawn_serial, w, h)) return PictureLeftOut(due_ns);
            if (laid == Laid::kNothing) GivePictureLabels(display, fbp);
            if (due_ns) display.PresentImageAt(image, layout, w, h, due_ns);
            else display.PresentImage(image, layout, w, h);
            return;
        }
    }
    std::vector<u32> pixels;
    u32 w = 0, h = 0;
    if (gs::TheGs().Picture(&pixels, &w, &h)) display.Present(pixels.data(), w, h);
}

/* The texture pack (texture_pack.h): the "texture pack" folder beside the PC
   settings - the release's own folder - or the "texture_pack_dir" setting's,
   or PS2HOST_TEXTURE_PACK's; on unless "texture_pack" is off (Tab). Not for a
   scripted run (no PC settings): it draws the game's own textures. */
std::vector<std::string> g_texture_folders;          // SetTextureFolders'

std::vector<std::string> TextureFolders() {
    namespace fs = std::filesystem;
    std::string dir = std::getenv("PS2HOST_TEXTURE_PACK") ? std::getenv("PS2HOST_TEXTURE_PACK") : "";
    if (dir.empty() && !SettingsPath().empty()) {
        dir = Setting("texture_pack_dir");
        if (dir.empty()) dir = (fs::path(SettingsPath()).parent_path() / "texture pack").u8string();
    }
    // (the player's own folder first: it goes over the port's)
    std::vector<std::string> all;
    if (!dir.empty()) all.push_back(dir);
    all.insert(all.end(), g_texture_folders.begin(), g_texture_folders.end());
    return all;
}

/* Whether there are textures of a pack or of the port's for this start. */
bool TexturesThere() {
    if (texture_pack::Count()) return true;
    for (const std::string& folder : TextureFolders()) {
        std::error_code error;
        const std::filesystem::directory_iterator at(std::filesystem::u8path(folder), error);
        if (!error && at != std::filesystem::directory_iterator()) return true;
    }
    return false;
}

static bool g_whole_blocks = false;        // the GPU's API takes block-compressed images of whole blocks only

void OpenTexturePack() {
    const std::vector<std::string> all = TextureFolders();
    if (all.empty() && !texture_pack::Count()) return;
    texture_pack::SetEnabled(SettingOn("texture_pack", true));
    texture_pack::SetBlockCompression(g_bridge->renderer->BlockCompression(), g_whole_blocks);
    const std::size_t files = texture_pack::Open(all);
    if (files)
        std::fprintf(stderr, "[texture pack] %zu textures in %s%s (%s; Tab turns it on and off)\n", files, all.front().c_str(),
                     all.size() > 1 ? (" and " + std::to_string(all.size() - 1) + " more").c_str() : "", texture_pack::Enabled() ? "on" : "off");
}

void SetTextureFolders(std::vector<std::string> folders) {
    if (folders == g_texture_folders) return;
    g_texture_folders = std::move(folders);
    if (g_bridge && g_bridge->renderer) OpenTexturePack();
}

namespace {

#if !PS2HOST_NATIVE_ONLY
/* The shown target copied into a held slot of the display's (-1: none). */
int HoldGpuPicture(ps2gpu::Display& display) {
    u32 fbp = 0, fbw = 0, psm = 0;
    if (!g_bridge || !gs::TheGs().Displayed(&fbp, &fbw, &psm)) return -1;
    auto found = g_bridge->owned.find(std::make_tuple(fbp, fbw, psm, false));
    std::uint64_t image = 0;
    int layout = 0;
    u32 w = 0, h = 0;
    if (found == g_bridge->owned.end() || found->second.stale ||
        !g_bridge->renderer->DisplayTarget(fbp, fbw, psm, &image, &layout, &w, &h))
        return -1;
    const u32 k = g_bridge->renderer->Scale();
    const u32 lines = std::min(gs::TheGs().ShownLines(), 448u);
    PicturePart(fbp, k, lines, &w, &h);
    return display.HoldImage(image, layout, w, h);
}

/* At a frame's end on the GS thread (PS2HOST_GS_BETWEEN): the picture
   between the last two, as g_between says. */
void MakeBetween() {
    gs::Gs& g = gs::TheGs();
    GsPicture& newer = g_between_input[g_between_now];
    GsPicture& older = g_between_input[g_between_now ^ 1];
    ps2gpu::Display* display = WindowDisplay();
    u32 fbp = 0, fbw = 0, psm = 0;
    if (display && !VirtualClock() && !older.entries.empty() && !newer.entries.empty() && g_held < 0 &&
        g.Displayed(&fbp, &fbw, &psm)) {
        g.KeepInput(nullptr);
        const auto saved = g.Save();
        const GsCut cut = GsFrameCut(newer, fbp);
        // The game's copy of this frame to the shown buffer, as the next
        // blank will make it: that picture held for its time.
        g.FreshDecode();
        PlayGsPicture(newer, {0, 0}, cut);
        g_held = HoldGpuPicture(*display);
        if (g_held >= 0) {
            // The picture between: drawn, then copied as the game copies.
            GsBlendOptions options;
            const u64 offset = g.XyOffset(0);
            const u32 x = u32(offset & 0xFFFF), y = u32((offset >> 32) & 0xFFFF);
            options.window[0] = x > 64 * 16 ? x - 64 * 16 : 0;
            options.window[1] = y > 64 * 16 ? y - 64 * 16 : 0;
            options.window[2] = x + (640 + 64) * 16;
            options.window[3] = y + (448 + 64) * 16;
            GsPicture between;
            BlendGsPictures(older, newer, 0.5f, between, options);
            DropKnownUploads(between);     // (memory as the newer's transfers just left it)
            g.FreshDecode();
            PlayGsPicture(between, cut, {between.entries.size(), 0});
            g.FreshDecode();
            PlayGsPicture(newer, {0, 0}, cut);
            const u64 due = g_last_due ? g_last_due + BlankPeriodNs() / 2 : 0;
            PresentGpuPicture(*display, due);
        }
        g.Restore(*saved);
    }
    g_between_now ^= 1;
    GsPicture& next = g_between_input[g_between_now];
    next.entries.clear();
    for (auto& words : next.paths) words.clear();
    g.KeepInput(&next);
}
#endif

}  // namespace

bool StartGpuRenderer(std::string* error, GpuMode mode, bool show) {
    static Bridge bridge;
    // On the window's device when there is a window: one Vulkan device for both.
    ps2gpu::Gpu* device = WindowGpu();
    if (!device && WindowPixelsOnly()) {
        // (Its pictures are pixels: the software GS's, not a device's images.)
        *error = "the window has no GPU display: the software GS draws";
        return false;
    }
    if (!device) {
        bridge.gpu = DeviceOfItsOwn(error);
        if (!bridge.gpu) return false;
        device = bridge.gpu.get();
    }
#if !PS2HOST_NATIVE_ONLY
    ps2gpu::SetPipelineHints(g_pipeline_hints.data(), g_pipeline_hints.size());
    ps2gpu::SetPipelineHintsFor(WantedScale(WindowDisplay()), true, SettingOn("texture_pack", true) && TexturesThere());
#endif
    ApplyGraphicsEnhancements();            // (MSAA's pipelines are among those the start waits for)
    // The renderer's thread named, for --frame-times' CPU of each thread (the
    // sampler's own start names it too: --sample-renderer).
    if (!SampleRendererThread()) ps2gpu::SetRendererThreadStart([] { NoteRendererThread(); });
    // The pipeline cache beside the PC settings - a player's only: a scripted
    // run's settings are beside its memory card, in %TEMP% (what every
    // game's runs there would share), and it makes every pipeline at once.
    if (!SettingsPath().empty() && !VirtualClock())
        ps2gpu::SetPipelineCacheDir(std::filesystem::path(SettingsPath()).parent_path().u8string());
    // Made on a thread of its own, the loading screen up meanwhile (a first
    // start's, behind which the window answers): its first pipelines took
    // half a minute on a cold driver, the window "not responding".
    {
        std::atomic<bool> preparing{true};
        std::string made_error;
        auto make = [&] {
            bridge.renderer = ps2gpu::CreateGsRenderer(*device, &made_error);
            preparing = false;
        };
        g_whole_blocks = device->api() == ps2gpu::Gpu::Api::kD3D11;
        if (device->api() == ps2gpu::Gpu::Api::kD3D11) {
            make();                     // (Direct3D 11's context: one thread at a time, the display's too)
            WaitForGpuPipelines();
        } else {
            std::thread maker(make);
            WaitForGpuPipelines(&preparing);
            maker.join();
        }
        if (!bridge.renderer) {
            if (error) *error = made_error;
            return false;
        }
    }
    // Vulkan's recording on a thread of its own, beside the GS thread's
    // (PS2HOST_GPU_THREAD=0: on the GS thread, as before).
    const char* threaded = std::getenv("PS2HOST_GPU_THREAD");
    if (!threaded || std::strcmp(threaded, "0") != 0)
        bridge.renderer = ps2gpu::MakeThreadedGsRenderer(std::move(bridge.renderer));
    g_bridge = &bridge;
    OpenTexturePack();
    bridge.primary = mode == GpuMode::Primary;
    // The CPU's waits for the GPU, on the profiler's timeline, by why.
    ps2gpu::SetGpuWaitObserver([](const char* why, std::uint64_t from_ns, std::uint64_t to_ns) {
        timeline::Span(why, from_ns, to_ns);
    });
    if (const char* dump = std::getenv("PS2HOST_GPU_DUMP_FRAME")) bridge.dump_frame = std::atoll(dump);
    if (const char* dir = std::getenv("PS2HOST_GPU_DUMP_DIR")) bridge.dump_passes = dir;
    bridge.targets_as_textures = mode == GpuMode::ShadowRtt;
    gs::Gs& g = gs::TheGs();
    g.on_draw = OnDraw;
    if (bridge.primary) {
        g.on_native = OnNative;
        g.on_labels = [](u32 fbp, u32 number) { g_picture_labels[fbp] = TakePictureLabels(number); };
#if !PS2HOST_NATIVE_ONLY
        // (a capture's replay.bin: the meshes held now, which its native draws may use without sending)
        g.on_record_begin = [](std::FILE* out) {
            for (const auto& [key, words] : TheVerify().meshes) {
                if (!g_meshes.count(key)) continue;
                std::fputc('M', out);
                std::fwrite(&key, 8, 1, out);
                const u32 count = u32(words.size());
                std::fwrite(&count, 4, 1, out);
                std::fwrite(words.data(), 4, count, out);
            }
        };
        if (g_native_verify) {
            g.on_held = VerifyHeld;
            g.on_held_end = VerifyEnd;
        }
#endif
        // Native draws (docs/NATIVE_RENDERER.md): on where the renderer draws meshes - every scripted run of both
        // Files' pictures as recorded with them; PC SETTINGS' NATIVE RENDERER, PS2HOST_NATIVE_DRAW=0 off.
#if PS2HOST_NATIVE_ONLY
        g_meshes_drawn = g_enhanced_drawn = true;       // (the own renderer's)
#else
        g_meshes_drawn = bridge.renderer->DrawsMeshes();
        g_enhanced_drawn = bridge.renderer->DrawsEnhancedMeshes();
#endif
        g_own_rooms = scene_own::Asked(scene_own::kRooms), g_own_figures = scene_own::Asked(scene_own::kFigures);
        g_own_flat = scene_own::Asked(scene_own::kFlat);
#if PS2HOST_NATIVE_ONLY
        g_own_rooms = g_own_figures = g_own_flat = true;
        if (!bridge.renderer->StartScene()) {
            if (error) *error = "the renderer could not be started";
            return false;
        }
#else
        if ((g_own_rooms || g_own_figures || g_own_flat) && !bridge.renderer->StartScene()) NoOwnRenderer("it could not be started");
        else
#endif
        if (g_own_rooms || g_own_figures || g_own_flat)
            std::fprintf(stderr, "[own renderer] on:%s%s%s\n", g_own_rooms ? " rooms and props" : "", g_own_figures ? " figures" : "",
                         g_own_flat ? " what is flat" : "");
        else
            std::fprintf(stderr, "[own renderer] not asked for: the other one draws\n");
        ApplyNativeRendererSetting();
        ApplyGraphicsEnhancements();
    }
    g.on_effect = OnEffect;
    if (bridge.primary) {
#if !PS2HOST_NATIVE_ONLY
        g.rasterize = false;
        g.on_memory = [](u32 begin, u32 end, bool write) {
            g_bridge->cause = write ? 2 : 1;
            Sync(*g_bridge, begin, end, write);
        };
        g.on_write = [](u32 begin, u32 end, const u8* cover) {
            g_bridge->cause = 2;
            SyncWrite(*g_bridge, begin, end, cover);
        };
        g.on_clut_load = [](u64 tex0, u64 texa) { return LoadClut(*g_bridge, tex0, texa); };
        g.on_transfer_done = [] { ApplyPatch(*g_bridge); };
#endif
        g.on_targets = OnTargets;
        g.on_picture = [](const gs::Gs::Shown& s, std::vector<u32>* pixels) {
            auto found = g_bridge->owned.find(std::make_tuple(s.fbp, s.fbw, s.psm, false));
            if (found == g_bridge->owned.end() || found->second.stale || s.x || s.y || (s.psm != gs::PSMCT32 && s.psm != gs::PSMCT24))
                return false;
            static std::vector<u32> rgba;
            u32 w = 0, h = 0;
            const u32 lines = s.field ? s.height / 2 : s.height, repeat = s.height / std::max(lines, 1u);
            if (!g_bridge->renderer->ReadTarget(s.fbp, s.fbw, s.psm, &rgba, &w, &h) || w < s.width || h < lines) return false;
            pixels->resize(std::size_t(s.width) * s.height);
            const u32 keep = s.psm == gs::PSMCT24 ? 0x00FFFFFF : ~0u;
            for (u32 y = 0; y < s.height; ++y)
                for (u32 x = 0; x < s.width; ++x) {
                    const u32 c = rgba[std::size_t(y / repeat) * w + x] & keep;
                    (*pixels)[std::size_t(y) * s.width + x] = (c & 0xFF00FF00u) | ((c & 0xFF) << 16) | ((c >> 16) & 0xFF);
                }
            return true;
        };
    }
    if (show || bridge.primary) {
        // The window shows the GPU's picture: the displayed buffer read back
        // from its target (the software picture where the GPU has none).
        SetPictureSource([](std::vector<u32>* pixels, u32* width, u32* height) {
            u32 fbp = 0, fbw = 0, psm = 0;
            if (!g_bridge || !gs::TheGs().Displayed(&fbp, &fbw, &psm)) return false;
            if (g_bridge->primary) {
                auto found = g_bridge->owned.find(std::make_tuple(fbp, fbw, psm, false));
                if (found == g_bridge->owned.end() || found->second.stale) return false;
            }
            std::vector<u32> rgba;
            u32 w = 0, h = 0;
            if (!g_bridge->renderer->ReadTarget(fbp, fbw, psm, &rgba, &w, &h)) return false;
            const u32 shown_w = std::min(w, 640u), shown_h = std::min(h, 448u);
            pixels->resize(std::size_t(shown_w) * shown_h);
            for (u32 y = 0; y < shown_h; ++y)
                for (u32 x = 0; x < shown_w; ++x) {
                    const u32 c = rgba[std::size_t(y) * w + x];
                    (*pixels)[std::size_t(y) * shown_w + x] = (c & 0xFF00FF00u) | ((c & 0xFF) << 16) | ((c >> 16) & 0xFF);
                }
            *width = shown_w;
            *height = shown_h;
            return true;
        });
    }
    if (bridge.primary) {
        // The end of each frame on the GS thread, at its place in the stream:
        // the frame to the GPU, and the window's picture straight from the
        // displayed target (no read-back) - at once, or once the stream has
        // moved past the displayed buffer (SetPresentAtBlankEnd); the EE goes
        // on meanwhile.
        SetGsFrameHandler([](u64 frame) {
            if (RecoverLostGpu(*g_bridge, frame)) g_present_waits = false;     // (its picture was the old device's)
            PresentWaiting();               // the last frame's, nothing having moved it on
#if !PS2HOST_NATIVE_ONLY
            if (g_between) MakeBetween();
#endif
            GpuShadowFrame(frame, std::string());
            // The internal resolution, between frames (the GS thread's).
            g_after_effects = g_scene_saved = false;
            MeasureSpeed();
            LookAtWorldScale();
            LookAtLight(frame);
            const u32 scale = WantedScale(WindowDisplay());
            if (scale != g_bridge->renderer->Scale()) Rescale(*g_bridge, scale);
            g_scale_now.store(g_bridge->renderer->Scale(), std::memory_order_relaxed);
            // The game's scale rule (SetGpuScaleRule), between frames too.
            static u32 rule[3] = {};
            const u32 wanted[3] = {g_rule_begin, g_rule_end, g_rule_fbw};
            if (std::memcmp(rule, wanted, sizeof rule) != 0) {
                std::memcpy(rule, wanted, sizeof rule);
                RescaleRule(*g_bridge, rule[0], rule[1], rule[2]);
            }
            g_present_frame = frame;
            g_present_waits = true;
            if (!g_present_at_blank_end || VirtualClock()) PresentWaiting();
        });
    }
#if !PS2HOST_NATIVE_ONLY
    if (bridge.primary && std::getenv("PS2HOST_GS_BETWEEN") && std::getenv("PS2HOST_GS_BETWEEN")[0] == '1') {
        g_between = true;
        gs::TheGs().KeepInput(&g_between_input[0]);
        std::fprintf(stderr, "gpu: a picture between each two of the game's, from their GS input (PS2HOST_GS_BETWEEN)\n");
    }
#endif
    g_gpu_name = device->Describe();
    std::fprintf(stderr, "gpu: drawing on %s %s\n", device->Describe().c_str(),
                 bridge.primary ? "instead of the software GS" : "beside the software GS");
    return true;
}

bool GpuPrimary() { return g_bridge && g_bridge->primary; }

void GpuSetScale(u32 scale) {
    if (g_bridge && scale != g_bridge->renderer->Scale()) Rescale(*g_bridge, scale);
}

void PresentWaiting() {
    if (!g_present_waits) return;
    g_present_waits = false;
    if (ps2gpu::Display* display = WindowDisplay()) {
        const bool pace = !VirtualClock() && (g_between || SettingOn("frame_pacing", FramePacingDefault()));    // (PC SETTINGS)
        // (Its blank, for the GPU's done time: the locked blanks' lead, NoteGpuDone.)
        if (!pace && !VirtualClock()) display->SetPresentTag(FrameEndedNs(g_present_frame));
        const u64 due = pace ? FrameDue(g_present_frame) : 0;
        if (latency::On()) {
            u32 fbp = 0, fbw = 0, psm = 0;
            gs::TheGs().Displayed(&fbp, &fbw, &psm);
            double period = 0;
            u64 blank = 0;
            WindowRefreshTiming(&period, &blank);
            latency::Note("given", 0, "%llu,%X,%llu,%llu,%llu,%.0f", (unsigned long long)g_present_frame, fbp, (unsigned long long)due,
                          (unsigned long long)FrameEndedNs(g_present_frame), (unsigned long long)blank, period);
        }
        std::vector<u32> cover;
        const Laid laid = g_held >= 0 ? LayPage(*display) : Laid::kNot;
        if (laid == Laid::kOver || (laid == Laid::kNothing && !LoadingScreen(&cover))) {
            // Copied as the frame ended (MakeBetween), before the picture
            // between was drawn over it: the shown buffer holds that one now.
            display->ShowHeld(g_held, due);
            g_held = -1;
        } else {
            PresentGpuPicture(*display, due);
        }
        g_last_due = due;
    }
}

void SetPresentAtBlankEnd(bool on) { g_present_at_blank_end = on; }

void GpuCaptureBegin(u64 frame, const std::string& passes_dir) {
    if (!g_bridge) return;
    g_bridge->dump_passes = passes_dir;
    g_bridge->dump_frame = (long long)frame;
    g_bridge->dump_last = (long long)frame + 1;     // a game drawing a picture every other blank
}

std::string GpuCaptureScreen(const std::string& dir) {
    if (!g_bridge) return "no GPU";
    Bridge& s = *g_bridge;
    u32 fbp = 0, fbw = 0, psm = 0;
    gs::TheGs().Displayed(&fbp, &fbw, &psm);
    std::vector<u32> pixels;
    u32 w = 0, h = 0;
    char text[160];
    const u32 k = s.renderer->Scale();
    if (s.renderer->ReadTargetFull(fbp, fbw, psm, &pixels, &w, &h)) {
        const u32 stride = w;
        PicturePart(fbp, k, 448, &w, &h);
        WriteBmp(dir + "/screen.bmp", pixels, stride, w, h);
    }
    if (s.renderer->ReadTarget(fbp, fbw, psm, &pixels, &w, &h)) {
        WriteBmp(dir + "/screen_1x.bmp", pixels, w, std::min(w, 640u), std::min(h, 448u));
    } else {
#if !PS2HOST_NATIVE_ONLY
        // (a picture the GPU holds no target of - a replay's first, drawn before its capture began: in local memory)
        gs::Gs& g = gs::TheGs();
        g.Finish();
        if (g.on_memory) g.on_memory(0, 16384, false);
        g.WriteBmp(dir + "/screen_1x.bmp");
#endif
    }
    std::snprintf(text, sizeof text, "shown: FBP %X FBW %u PSM %02X; internal resolution %ux", unsigned(fbp),
                  unsigned(fbw), unsigned(psm), unsigned(k));
    return text;
}

bool GpuShownPicture(std::vector<u32>* pixels, u32* width, u32* height) {
    if (!g_bridge) return false;
    u32 fbp = 0, fbw = 0, psm = 0;
    gs::TheGs().Displayed(&fbp, &fbw, &psm);
    std::vector<u32> all;
    u32 w = 0, h = 0;
    if (!g_bridge->renderer->ReadTarget(fbp, fbw, psm, &all, &w, &h)) return false;
    *width = std::min(w, 640u);
    *height = std::min(h, 448u);
    pixels->resize(std::size_t(*width) * *height);
    for (u32 y = 0; y < *height; ++y)
        std::copy_n(all.begin() + std::size_t(y) * w, *width, pixels->begin() + std::size_t(y) * *width);
    return true;
}

void SavePicture(const std::string& path, const std::vector<u32>& pixels, u32 width, u32 height) {
    WriteBmp(path, pixels, width, width, height);
}

void GpuReplayMesh(u64 key, const u32* words, u32 count) {
    if (!g_bridge || !g_bridge->primary || g_meshes.count(key)) return;
    if (key >> 63) {
#if !PS2HOST_NATIVE_ONLY
        g_bridge->renderer->UploadMesh(key, words, count / 4, nullptr, 0);
#endif
    } else {
        if (count < 2 || count < 2 + words[0] * 4 + words[1]) return;
#if !PS2HOST_NATIVE_ONLY
        g_bridge->renderer->UploadMesh(key, words + 2, words[0], words + 2 + words[0] * 4, words[1]);
#endif
        OwnMesh(*g_bridge, key, words + 2, words[0], words + 2 + words[0] * 4, words[1]);
    }
    g_meshes.insert(key);
    TheVerify().meshes[key].assign(words, words + count);
}

void GpuShadowFrame(u64 frame, const std::string& dump_dir) {
    if (!g_bridge) return;
    Bridge& s = *g_bridge;
    if (s.primary) {
        if (s.Dumping() && std::get<0>(s.last_target) != ~0u) DumpPass(s, s.last_target);
        s.frame = frame + 1;
        // The frame's drawing to the GPU now, to run while the next is made,
        // rather than when something next waits on the GPU.
        {
            Timed timed(Section::GpuRender);
            s.renderer->Kick();
        }
        if (frame % 100 == 0)
            std::fprintf(stderr, "[gpu] frame %llu: %llu draws, %llu write-backs, %llu reloads, %llu decodes, %zu images, %zu textures\n",
                         static_cast<unsigned long long>(frame), static_cast<unsigned long long>(s.serial),
                         static_cast<unsigned long long>(s.write_backs), static_cast<unsigned long long>(s.reloads),
                         static_cast<unsigned long long>(s.decodes), s.owned.size(), s.textures.size());
        {
            static const auto range = [] {
                unsigned long long from = 0, to = 0;
                double each = 2;
                const char* e = std::getenv("PS2HOST_GPU_REPORT");
                if (e) std::sscanf(e, "%llu-%llu/%lf", &from, &to, &each);
                return std::tuple(u64(from), u64(to), each);
            }();
            const auto [from, to, each] = range;
            if (to && (frame == from || frame == to)) {
                const std::string said = ps2gpu::GpuReport(std::max(1.0, double(to - from) / each), frame == from);
                if (!said.empty()) std::fprintf(stderr, "%s\n", said.c_str());
                static const bool cpu = std::getenv("PS2HOST_CPU_REPORT") != nullptr;
                if (cpu) {
                    const std::string times = timeline::CpuReport(std::max(1.0, double(to - from) / each));
                    if (frame == to) std::fprintf(stderr, "%s", times.c_str());
                }
            }
        }
        if (frame % 300 == 0 && std::getenv("PS2HOST_GPU_PROFILE") && !std::getenv("PS2HOST_GPU_REPORT"))
            std::fprintf(stderr, "[gpu] frame %llu: %s\n", static_cast<unsigned long long>(frame),
                         ps2gpu::GpuProfileReport().c_str());
        if (frame % 100 == 0 && std::getenv("PS2HOST_GPU_COUNT")) {
            std::fprintf(stderr, "[gpu]   last 100 frames: %s\n", ps2gpu::RendererCounters().c_str());
            std::vector<std::pair<u64, std::string>> kinds;
            for (const auto& [k, n] : g_decode_kinds) kinds.emplace_back(n, k);
            std::sort(kinds.rbegin(), kinds.rend());
            for (std::size_t i = 0; i < kinds.size() && i < 12; ++i)
                std::fprintf(stderr, "[gpu]     GPU decodes %llu: %s\n", (unsigned long long)kinds[i].first, kinds[i].second.c_str());
            g_decode_kinds.clear();
        }
        static const bool gpu_log = std::getenv("PS2HOST_GPU_LOG") != nullptr;
        if (gpu_log) {
            std::fprintf(stderr, "[gpu]   KB to the CPU: %llu for textures, %llu for reads, %llu for writes;",
                         static_cast<unsigned long long>(s.downloads_by[0] / 4),
                         static_cast<unsigned long long>(s.downloads_by[1] / 4),
                         static_cast<unsigned long long>(s.downloads_by[2] / 4));
            for (const auto& [kind, blocks] : s.texture_downloads)
                std::fprintf(stderr, " psm %02X tbw %u: %llu KB", unsigned(kind >> 16), unsigned(kind & 0xFFFF),
                             static_cast<unsigned long long>(blocks / 4));
            std::fprintf(stderr, "\n");
        }
        if (gpu_log)
            for (const auto& [key, o] : s.owned)
                std::fprintf(stderr, "[gpu]   %s %X/%u/%02X blocks %X-%X drawn to %X, %ux%u; reloads new %llu memory %llu draw %llu write-back %llu\n",
                             o.depth ? "Z" : "C", unsigned(o.fbp), unsigned(o.fbw), unsigned(o.psm), unsigned(o.begin),
                             unsigned(o.end), unsigned(o.drawn_end), unsigned(o.x1), unsigned(o.y1),
                             static_cast<unsigned long long>(o.reloads[0]), static_cast<unsigned long long>(o.reloads[1]),
                             static_cast<unsigned long long>(o.reloads[2]), static_cast<unsigned long long>(o.reloads[3]));
        return;
    }
#if !PS2HOST_NATIVE_ONLY
    if (!dump_dir.empty()) s.dump_dir = dump_dir;
    s.renderer->Flush();
    const gs::Gs& g = gs::TheGs();
    u32 shown_fbp = 0, shown_fbw = 0, shown_psm = 0;
    g.Displayed(&shown_fbp, &shown_fbw, &shown_psm);
    std::string line;
    u64 total = 0, close = 0;
    for (const auto& [key, extent] : s.drawn) {
        const auto [fbp, fbw, psm] = key;
        std::vector<u32> pixels;
        u32 w = 0, h = 0;
        if (!s.renderer->ReadTarget(fbp, fbw, psm, &pixels, &w, &h)) continue;
        const u32 x1 = std::min(extent.x1, w), y1 = std::min(extent.y1, h);
        const bool sixteen = psm == gs::PSMCT16 || psm == gs::PSMCT16S;
        const int slack = sixteen ? 8 : 2;
        u64 n = 0, ok = 0;
        for (u32 y = 0; y < y1; ++y)
            for (u32 x = 0; x < x1; ++x) {
                const u32 want = g.FramePixel(fbp, fbw, psm, x, y), got = pixels[std::size_t(y) * w + x];
                bool same = true;
                for (int shift = 0; shift < (psm == gs::PSMCT32 ? 32 : 24); shift += 8) {   // alpha too where it is stored
                    const int a = int((want >> shift) & 0xFF), b = int((got >> shift) & 0xFF);
                    if (std::abs(a - b) > slack) same = false;
                }
                ++n;
                ok += same;
            }
        total += n;
        close += ok;
        char text[96];
        std::snprintf(text, sizeof text, " %X/%u/%02X %ux%u %.1f%%", unsigned(fbp), unsigned(fbw), unsigned(psm),
                      unsigned(x1), unsigned(y1), n ? 100.0 * double(ok) / double(n) : 100.0);
        line += text;
        if (!s.dump_dir.empty() && x1 && y1) {
            char name[96];
            std::snprintf(name, sizeof name, "/gpu_%06llu_%X.bmp", static_cast<unsigned long long>(frame),
                          unsigned(fbp));
            WriteBmp(s.dump_dir + name, pixels, w, x1, y1);
            // The software GS's, beside it.
            std::vector<u32> reference(std::size_t(x1) * y1);
            for (u32 y = 0; y < y1; ++y)
                for (u32 x = 0; x < x1; ++x) reference[std::size_t(y) * x1 + x] = g.FramePixel(fbp, fbw, psm, x, y);
            std::snprintf(name, sizeof name, "/soft_%06llu_%X.bmp", static_cast<unsigned long long>(frame),
                          unsigned(fbp));
            WriteBmp(s.dump_dir + name, reference, x1, x1, y1);
        }
    }
    if (total) {
        ++s.frames;
        s.agreement_sum += double(close) / double(total);
        std::fprintf(stderr, "[gpu-shadow] frame %llu:%s (shown %X)\n", static_cast<unsigned long long>(frame),
                     line.c_str(), unsigned(shown_fbp));
    }
    if (!s.drawn.empty()) s.dump_dir.clear();
    s.drawn.clear();
    s.depth_seeded.clear();
#endif
}

std::string GpuShadowSummary() {
    if (!g_bridge) return "";
    char text[320];
    if (g_bridge->primary) {
        std::snprintf(text, sizeof text,
                      "gpu: %llu images into GPU local memory, %llu out of it; %llu KB to the CPU, %llu KB"
                      " from it; %llu textures decoded (%llu more found unchanged), %llu on the GPU;"
                      " %llu CLUTs loaded on the GPU",
                      static_cast<unsigned long long>(g_bridge->write_backs),
                      static_cast<unsigned long long>(g_bridge->reloads),
                      static_cast<unsigned long long>(g_bridge->downloads / 4),
                      static_cast<unsigned long long>(g_bridge->uploads / 4),
                      static_cast<unsigned long long>(g_bridge->decodes),
                      static_cast<unsigned long long>(g_bridge->unchanged),
                      static_cast<unsigned long long>(g_bridge->gpu_decodes),
                      static_cast<unsigned long long>(g_bridge->gpu_clut_loads));
        std::string summary = std::string(text) + "\ngpu: " + ps2gpu::SubmitStats();
        summary += ps2gpu::render_census::Report();
        if (texture_pack::Count())
            summary += "\ngpu: texture pack of " + std::to_string(texture_pack::Count()) + " files, " +
                       std::to_string(g_bridge->replacements) + " textures replaced";
        return summary;
    }
    if (!g_bridge->frames) return "";
    std::snprintf(text, sizeof text, "gpu-shadow: %llu frames compared, %.1f%% of pixels agree on average",
                  static_cast<unsigned long long>(g_bridge->frames), 100.0 * g_bridge->agreement_sum / double(g_bridge->frames));
    return text;
}

#else

bool StartGpuRenderer(std::string* error, GpuMode, bool) {
    if (error) *error = "built without the GPU renderer (PS2HOST_VULKAN)";
    return false;
}
void GpuSetScale(u32) {}
void GpuShadowFrame(gs::u64, const std::string&) {}
void GpuReplayMesh(gs::u64, const gs::u32*, gs::u32) {}
std::string GpuShadowSummary() { return ""; }
void SavePageFrame(const std::string&) {}
void SaveFullFrame(const std::string&) {}
bool ShownPicture(std::vector<u32>* pixels, u32* width, u32* height) {
    return gs::TheGs().Picture(pixels, width, height);
}

#endif

#if PS2HOST_NATIVE_ONLY
bool OwnFiguresDrawn() { return g_own_figures; }
#else
bool OwnFiguresDrawn() { return g_own_figures && !ps2gpu::SceneBroken(); }
#endif

bool RendererDraws() { return g_meshes_drawn; }

void ApplyNativeRendererSetting() {
#if PS2HOST_NATIVE_ONLY
    SetGsNativeDraws(true);                                         // (nothing else there to draw)
#else
    const char* native = std::getenv("PS2HOST_NATIVE_DRAW");
    SetGsNativeDraws(g_meshes_drawn && !(native && std::string(native) == "0") && SettingOn("native_renderer", true));
#endif
}

bool g_enhance_forced = false;           // (PS2HOST_ENHANCE: a test's, on the virtual clock too)

void ApplyGraphicsEnhancements() {
    u32 bits = ps2gpu::kMeshLitPixels | ps2gpu::kMeshPrecise;
    const char* test = std::getenv("PS2HOST_ENHANCE");
    g_enhance_forced = test != nullptr;
    if (test) bits = u32(std::strtoul(test, nullptr, 0));
    ps2gpu::SetMeshEnhancements(bits);
    // MSAA (the setting "msaa": off, 2x, 4x, 8x; PS2HOST_MSAA=<samples> a test's)
    const std::string msaa = Setting("msaa", "off");
    u32 samples = msaa == "2x" ? 2 : msaa == "4x" ? 4 : msaa == "8x" ? 8 : 1;
    if (const char* forced = std::getenv("PS2HOST_MSAA")) samples = u32(std::max(1, std::atoi(forced)));
    ps2gpu::SetGpuMsaa(samples);
}

u32 NativeEnhancements() {
    if (!GsNativeDraws() || !g_enhanced_drawn) return 0u;
    if (!g_enhance_forced && VirtualClock()) return 0u;      // (a scripted run's recorded pictures: the GS's)
    return ps2gpu::MeshEnhancements();
}

}  // namespace ps2host
