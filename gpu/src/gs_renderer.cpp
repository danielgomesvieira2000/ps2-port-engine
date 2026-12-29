/*
 * GsRenderer on a GPU (gs_renderer.h), through gfx (gfx.h: Vulkan, Direct3D
 * 11): triangles batched by state and drawn into R8G8B8A8 targets, one per
 * (FBP, FBW, PSM).
 *
 * One vertex and one fragment shader (shaders/gs.vert, gs.frag) do the GS's
 * per-pixel work: the texture function, the alpha test. Blending is the
 * fixed-function blender's, with the GS's factor - source alpha or FIX, where
 * 0x80 is 1.0 - as the fragment's second output (dual-source blending): the
 * GS's Cv = (A - B) * C + D becomes a source and a destination factor and an
 * operation, one pipeline per ALPHA setting, made when first used.
 *
 * Everything is synchronous for now - a flush records, submits and waits - which
 * keeps the first steps simple to check; batching across frames and keeping the
 * GPU busy come once the output matches the software GS.
 */

#include <algorithm>
#include <array>
#include <atomic>
#include <bitset>
#include <chrono>
#include <climits>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <deque>
#include <fstream>
#include <set>
#include <string>
#include <thread>
#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>
#include <tuple>
#include <unordered_map>
#include <unordered_set>

#include "gfx.h"
#include "scene_renderer.h"
#include "scene_shadows.h"
#include "scene_motion.h"
#include "gpu_shared.h"
#include "effects.h"
#include "whole_file.h"
#include "gs_frag.h"
#include "gs_frag_single.h"
#include "gs_frag_blend.h"
#include "gs_vert.h"
#include "gs_mesh_vert.h"
#include "gs_mesh_chars_vert.h"
#include "gs_mesh_rw_vert.h"
#include "gs_mesh_enh_vert.h"
#include "gs_mesh_clip_vert.h"
#include "gs_mesh_none_vert.h"
#include "gs_mesh_nofma_vert.h"
#include "gs_mesh_gen_vert.h"
#include "gs_mesh_gen_clip_vert.h"
#include "gs_mesh_gen_nofma_vert.h"
#include "gs_mesh_chars_gen_vert.h"
#include "gs_mesh_chars_gen_nofma_vert.h"
#include "gs_mesh_chars_nofma_vert.h"
#include "gs_mesh_rw_nofma_vert.h"
#include "gs_mesh_rw_gen_vert.h"
#include "gs_mesh_rw_gen_nofma_vert.h"
#include "gs_mesh_chars_enh_vert.h"
#include "gs_frag_lit.h"
#include "gs_frag_single_lit.h"
#include "gs_frag_blend_lit.h"
#include "date_frag.h"
#include "date_vert.h"
#include "swizzle_comp.h"
#include "swizzle_image_comp.h"
#include "swizzle_depth_comp.h"
#include "depth_load_frag.h"
#include "decode_comp.h"
#include "decode_image_comp.h"
#include "mipgen_comp.h"
#include "msaa_expand_vert.h"
#include "msaa_expand_frag.h"
#include "patch_comp.h"
#include "shuffle_comp.h"
#include "ps2gpu/render_census.h"
#include "flat_edges.h"

namespace ps2gpu {

namespace {

struct PackedVertex {
    float x, y;
    std::uint8_t r, g, b, a;
    float s, t, q;
    std::uint32_t z;
    std::uint8_t fog, pad[3];
};
// A sprite's S, T at its first and last pixels (gs.vert's `range`), in a
// stream of its own: only a sprite or a flat quad on a target drawn larger
// reads it (gs.frag's snap), so every other batch binds one value for all
// its vertices (stride 0) - the vertex half the size it was with it inside,
// half the bytes written, copied to the GPU and fetched there.
struct VertexRange {
    float range[4];
};
constexpr VertexRange kNoRange{{-1e9f, -1e9f, 1e9f, 1e9f}};
// The vertex ring hands out 256-byte aligned runs, a batch's first vertex
// found by its offset: whole vertices to 256 bytes.
static_assert(256 % sizeof(PackedVertex) == 0, "a vertex must divide the ring's alignment");

/* A batch's vertices so far: room handed out a primitive at a time (Grow)
   and its fields written in place - no vertex built and then copied, nor
   its padding cleared (the vertex shader reads none of it). A splitscreen
   race appends ~400,000 a picture: push_back's temporary and copy were a
   twelfth of the GS thread. */
class PendingVertices {
public:
    std::size_t size() const { return size_; }
    bool empty() const { return size_ == 0; }
    void clear() { size_ = 0; }
    PackedVertex* data() { return data_.get(); }
    PackedVertex& operator[](std::size_t i) { return data_[i]; }
    PackedVertex* Grow(std::size_t n) {
        if (size_ + n > capacity_) {
            const std::size_t capacity = std::max<std::size_t>(capacity_ * 2, std::max<std::size_t>(size_ + n, 4096));
            std::unique_ptr<PackedVertex[]> data(new PackedVertex[capacity]);
            if (size_) std::memcpy(data.get(), data_.get(), size_ * sizeof(PackedVertex));
            data_ = std::move(data);
            capacity_ = capacity;
        }
        PackedVertex* at = data_.get() + size_;
        size_ += n;
        return at;
    }

private:
    std::unique_ptr<PackedVertex[]> data_;
    std::size_t size_ = 0, capacity_ = 0;
};

/* A batch's ranges so far, in step with its vertices - kept only for a
   batch that can read them (VulkanGsRenderer::RangesWanted). */
class PendingRanges {
public:
    std::size_t size() const { return size_; }
    bool empty() const { return size_ == 0; }
    void clear() { size_ = 0; }
    VertexRange* data() { return data_.get(); }
    VertexRange& operator[](std::size_t i) { return data_[i]; }
    VertexRange* Grow(std::size_t n) {
        if (size_ + n > capacity_) {
            const std::size_t capacity = std::max<std::size_t>(capacity_ * 2, std::max<std::size_t>(size_ + n, 4096));
            std::unique_ptr<VertexRange[]> data(new VertexRange[capacity]);
            if (size_) std::memcpy(data.get(), data_.get(), size_ * sizeof(VertexRange));
            data_ = std::move(data);
            capacity_ = capacity;
        }
        VertexRange* at = data_.get() + size_;
        size_ += n;
        return at;
    }

private:
    std::unique_ptr<VertexRange[]> data_;
    std::size_t size_ = 0, capacity_ = 0;
};

/* What the fragment shader is told, after the vertex shader's 16 bytes. */
struct FragmentParams {
    std::uint32_t textured, tfx, tcc, atst, aref, fix_factor, fix, afail, fge, fogcol, pabe;
    std::uint32_t bilinear, wms, wmt, minu, maxu, minv, maxv;
    std::uint32_t tw, th, tex_format;
    std::uint32_t texa;         // TA0 in bits 0-7, TA1 8-15, AEM 16
    std::uint32_t image_size;   // the bound image's pixels: width in bits 0-15, height 16-31
    std::uint32_t logic, keep;
    std::uint32_t scale;        // the texture's pixels to a GS texel (a target drawn larger: the internal resolution)
    std::uint32_t blend_ops;    // bits 0-7: blending in the shader, ALPHA's A, B, C, D, two bits each;
                                // 8-15: a sprite on a target drawn larger, the target's scale (0: none)
    std::uint32_t soft;         // a soft particle's distance, in quarters of a unit (0: the shader's own)
};
static_assert(sizeof(FragmentParams) + 16 == 128, "push constants");
constexpr std::uint32_t kFragmentOffset = 16;

/* gs.frag's kFeatures: what a draw with these parameters may use (each bit
   as the shader has it), for a pipeline made without the rest. Kept in a
   pipeline key's bits 16-27, inverted: a key without them is the whole
   shader. */
constexpr int kFeatureShift = 16;
constexpr std::uint32_t kFeatureBits = 0xFFFu;
std::uint32_t Features(const FragmentParams& p) {
    std::uint32_t f = 0;
    if (p.textured) {
        f |= 1u;                                                    // kTextured
        if (p.tex_format & 0x100u) f |= 2u;                         // kReplaced
        if (p.bilinear & 2u) f |= 4u | 8u;                          // kMip (its levels may be bilinear)
        if (p.bilinear & 1u) f |= 8u;                               // kLinear
        if (p.tex_format & 0xFFu) f |= 16u;                         // kExpand
        if (p.scale > 1u) f |= 32u;                                 // kFine
        if (((p.blend_ops >> 8) & 255u) > 1u) f |= 64u;             // kSnap
    }
    if (p.fge) f |= 128u;                                           // kFog
    if (p.atst != 1u || p.afail == 1u) f |= 256u;                   // kAlphaTest: anything discarded by it
    if (p.pabe) f |= 512u;                                          // kPabe
    if (p.logic) f |= 1024u;                                        // kLogic
    if ((p.blend_ops >> 16) & 1u) f |= 2048u;                       // kSixteen
    return f;
}

/* How many pixels an image has to a GS pixel, each way: `scale`; or `x` and `y`, a target in a size of its own
   (SetTargetPixels), `scale` then only what goes by "drawn larger than the GS's" (2 or more). */
struct Fine {
    std::uint32_t scale = 1;
    float x = 0, y = 0;
    Fine(std::uint32_t s = 1) : scale(s) {}
};

struct Image {
    gfx::Image image = nullptr;
    gfx::View view = nullptr;
    gfx::View words = nullptr;              /* an RGBA8 image's texels as 32-bit words (gs.frag's gather) */
    std::uint32_t width = 0, height = 0;    // in GS pixels
    std::uint32_t scale = 1;                // the image's pixels to a GS pixel, each way (targets, depth)
    std::uint32_t levels = 1;               // mipmap levels (a texture pack's replacements)
    float own_x = 0, own_y = 0;             // (Fine's x and y)
    Fine fine() const { Fine f(scale); f.x = own_x, f.y = own_y; return f; }
    /* A place in GS pixels in the image's own. */
    std::int32_t Across(std::int32_t x) const { return own_x > 0 ? std::int32_t(std::lround(float(x) * own_x)) : x * std::int32_t(scale); }
    std::int32_t Down(std::int32_t y) const { return own_y > 0 ? std::int32_t(std::lround(float(y) * own_y)) : y * std::int32_t(scale); }
    gfx::Rect Pixels(std::int32_t x0, std::int32_t y0, std::int32_t x1, std::int32_t y1) const {     // (ends exclusive)
        const std::int32_t l = Across(x0), t = Down(y0);
        return {{l, t}, {std::uint32_t(std::max(0, Across(x1) - l)), std::uint32_t(std::max(0, Down(y1) - t))}};
    }
    std::uint32_t pw() const { return own_x > 0 ? std::max(1u, std::uint32_t(std::ceil(float(width) * own_x - 0.01f))) : width * scale; }
    std::uint32_t ph() const { return own_y > 0 ? std::max(1u, std::uint32_t(std::ceil(float(height) * own_y - 0.01f))) : height * scale; }
    gfx::State state = gfx::State::kUndefined;
    std::uint32_t use = 0;                  /* gfx::Use, as made (MakeImage) */
    std::uint32_t aspects = gfx::kColour;
    gfx::Set sampled = nullptr;   /* a target read by the DATE setup pass */
    gfx::Set storage = nullptr;   /* a target as the swizzle's storage image */
    gfx::View depth_view = nullptr;    /* a depth buffer's depth alone, to sample */
    gfx::View stencil_view = nullptr;  /* ...and its stencil alone (bit 2: a car's paint) */
    gfx::Set depth_sampled = nullptr;     /* ...for the swizzle */
    /* ANTI-ALIASING's MSAA (SetGpuMsaa): a target's (or depth buffer's) multisampled copy, which its passes
       draw into and resolve from - `msaa_stale` when this image was written otherwise since (it is filled
       again, ExpandTwins, before the next such pass). */
    struct Image* msaa = nullptr;
    bool msaa_stale = true;
    bool msaa_failed = false;                   // (no memory for one: not asked again)
};

std::uint64_t g_msaa_expands = 0;               // (MSAA: twins filled again from their images)

// (MSAA: the renderer's own state changes of an image with a twin - not a write that makes the twin stale)
bool g_msaa_quiet = false;

// Depth with stencil: the stencil carries the destination alpha test.
constexpr gfx::Format kDepthFormat = gfx::Format::kDepth32Stencil8;

// The GS's Z as the depth images hold it, and back: gs_depth.glsl's mapping
// (Z / 2^33 below FF800000, each Z from there its own float 2^-24 apart -
// Z / 2^32 told the top's apart to 256 only), the same on the CPU.
constexpr std::uint32_t kDepthTop = 0xFF800000u;
constexpr double kDepthTopAt = 0.4990234375;    // kDepthTop / 2^33

/* A draw that only clears its whole target, first in its pass: made the pass's own clear (its load operation), which a GPU
   does without touching the pixels. PS2HOST_PASS_CLEARS=1 (docs/native/RENDERER.md 19). */
bool PassClears() {
    static const bool on = [] {
        const char* e = std::getenv("PS2HOST_PASS_CLEARS");
        return e && *e && *e != '0';
    }();
    return on;
}
std::uint64_t g_pass_clears = 0;

float DepthOfZ(std::uint32_t z) {
    return z < kDepthTop ? float(double(z) / 8589934592.0) : float(kDepthTopAt + double(z - kDepthTop) / 16777216.0);
}

// (Rounded to the nearest.)
std::uint32_t ZOfDepth(float depth) {
    const double d = depth;
    if (d < kDepthTopAt) {
        const double v = d * 8589934592.0 + 0.5;
        return v <= 0.0 ? 0u : std::uint32_t(v);
    }
    return kDepthTop + std::uint32_t(std::min((d - kDepthTopAt) * 16777216.0 + 0.5, 8388607.0));
}

struct Texture {
    Image image;
    gfx::Set sets[28] = {};      /* by sampler (samplers_, then replacement_samplers_) */
    /* A texture drawn as a texture pack's replacement (UseReplacement): its
       id, 0 for none. A replacement itself (replacements_): gs.frag's
       tex_format for it - bit 8, levels - 1 in bits 9-11 - when it was last
       drawn (frames, Kick's), its size in memory. */
    std::uint64_t replacement = 0;
    std::uint32_t replaced = 0;
    std::uint64_t last_used = 0;
    std::uint64_t bytes = 0;
    /* Every texel's alpha is 0x80 or more (UploadTexture): never so by default. */
    bool solid = false;
};

// What the frames' command buffers hold (RendererCounters, PS2HOST_GPU_LOG).
std::uint64_t g_barriers = 0, g_transitions = 0, g_dispatches = 0, g_draws = 0, g_passes = 0, g_feedback = 0;
std::uint64_t g_feedback_blend = 0;     // of them, for the shader's blending alone (its own pixel: no texture of itself)
// Why each pass ended (RendererCounters): a draw's destination alpha test,
// its copy of its own target, a source to make readable, another target,
// another depth buffer; anything else recorded (gfx::Device::end_pass).
enum PassEnd { kEndDate, kEndFeedback, kEndSource, kEndTarget, kEndDepth, kEndOther, kEndWhys };
std::uint64_t g_pass_ends[kEndWhys] = {};
// Deferred passes (PS2HOST_GPU_COUNT): the pixels their render areas took, of
// their images' whole; the depth-stencils neither stored nor loaded.
std::uint64_t g_area_used = 0, g_area_whole = 0, g_depth_unstored = 0, g_depth_unloaded = 0;
std::uint64_t g_area_cuts = 0;                  // passes cut to their attachments (Within): none, drawn rightly
std::uint64_t g_beside = 0;     // work recorded beside an open deferred pass (RecordBeside)
std::uint64_t g_renamed = 0;    // textures decoded into another image for it (TextureFromMemory)

std::atomic<bool> g_say_targets{false};         // GpuReport: the renderer lists its targets at the next Kick

/* PS2HOST_DRAW_LIST=FILE (a check): a line for each native room draw as it is drawn - "M" by this renderer, in its numbers,
   "S" by the own one, in its - and "P" as each picture ends (games/re_outbreak2/tools/own_renderer_check.py). */
std::FILE* DrawList() {
    static std::FILE* const file = [] {
        const char* e = std::getenv("PS2HOST_DRAW_LIST");
        return e && *e ? std::fopen(e, "w") : nullptr;
    }();
    return file;
}

/* An image ready for `to` (read by `readers`' shaders, where that is what it is for), what was written to it seen. */
void Transition(gfx::Commands* cmd, Image& t, gfx::State to, gfx::Stage readers = gfx::kFragmentStage) {
    // (written otherwise than through its twin: the twin stale)
    if (t.msaa && !g_msaa_quiet &&
        (to == gfx::State::kCopyTo || to == gfx::State::kStorage || to == gfx::State::kColourTarget ||
         to == gfx::State::kDepthTarget))
        t.msaa_stale = true;
    if (t.state == to) return;
    ++g_transitions;
    cmd->Move(t.image, t.aspects, t.levels, t.state, to, readers);
    t.state = to;
}

/* Everything written so far, visible to everything after. */
void MemoryBarrier(gfx::Commands* cmd) {
    ++g_barriers;
    cmd->Barrier(gfx::Scope::kAll, gfx::Scope::kAll);
}

/* decode.comp's push constants: GsTextureDecode without the CLUT. */
struct DecodeParams {
    std::uint32_t tbp, tbw, psm, tw, th, wms, wmt, minu, maxu, minv, maxv, texa_lo, ta1, csa;
    std::uint32_t mode = 0;     // 0 a texture, 1 a CLUT load
    std::uint32_t row0 = 0;     // into the image (decode_image_pipeline_): the level's first row
};

/* swizzle.comp's push constants. */
struct SwizzleParams {
    std::uint32_t bp, bw, psm, cols, rows, stride, to_memory, depth, row0;
    std::uint32_t scale = 1;    // the image's pixels to a GS pixel: one taken to memory, a square filled from it
    std::uint32_t keep_colour = 0;  // from memory: the square's colour kept where memory differs in alpha alone
    std::uint32_t col0 = 0;         // the first column moved (`cols` the end): a write-back of the pages drawn
    float own_x = 0, own_y = 0;     // (a target in a size of its own)
};

/* shuffle.comp's push constants (ChannelShuffle). */
struct ShuffleParams {
    std::uint32_t dst_bp, dst_bw, dst_view;
    std::uint32_t view_bp;
    std::uint32_t rx0, ry0, cols, rows;
    std::int32_t qx0, qy0, qx1, qy1;
    std::int32_t period, run;
    std::int32_t du, dv;
    std::uint32_t src_bp, src_bw, src_view;
    std::uint32_t img_bp, img_w, img_h;
    std::uint32_t write16;
    std::uint32_t ta0, ta1, flags;
    std::uint32_t scale;
};

constexpr std::uint32_t kDepthRows = 512;   // a depth buffer's rows (DrawTriangles; the bridge's)
constexpr std::uint64_t kLocalMemory = 4u << 20;
constexpr std::uint64_t kLinear = std::uint64_t(2048) * 1024 * 4;    // the largest image, a value a pixel (at scale 1)
constexpr std::uint32_t kMaxScale = 8;      // 4 the resolution's, twice that supersampled

/* FBMSK as the bits of the target's RGBA bytes it keeps. FBMSK is in RGBA32
   bit positions whatever the format (the GS masks the colour before it is
   made 16-bit, as the software GS and PCSX2 do): a 16-bit format stores the
   top five bits of each colour byte and alpha's top bit (0x80F8F8F8), the
   rest stay 0 either way, so count as kept; a 24-bit format keeps the alpha
   it does not store. (Read as a 16-bit pixel's bits, Burnout 3's FBMSK
   0x3FFF wrote alpha's top two bits alone, not its byte: its depth into the
   picture's alpha - the haze, the sun's halo - came out wrong.) */
std::uint32_t KeptBits(std::uint32_t fbmsk, std::uint32_t psm) {
    if (psm == 0x02 || psm == 0x0A || psm == 0x32 || psm == 0x3A) return fbmsk | ~0x80F8F8F8u;
    if (psm == 0x01 || psm == 0x31) return fbmsk | 0xFF000000u;
    return fbmsk;
}

/* The channels written whole or in part (Vulkan's write mask: R, G, B, A in
   bits 0-3). */
std::uint32_t WriteMask(std::uint32_t kept) {
    std::uint32_t mask = 0;
    for (int channel = 0; channel < 4; ++channel)
        if (((kept >> (8 * channel)) & 0xFF) != 0xFF) mask |= 1u << channel;
    return mask;
}

/* Whether some channel is written only in part. */
bool PartlyMasked(std::uint32_t kept) {
    for (int channel = 0; channel < 4; ++channel) {
        const std::uint32_t byte = (kept >> (8 * channel)) & 0xFF;
        if (byte != 0 && byte != 0xFF) return true;
    }
    return false;
}

/* A blend the blender cannot do: FIX over 0x80 is a factor over 1.0, which
   a fixed-point target clamps to 1 (Burnout 3's glow: (Cs - Cd) * 0xFF/128,
   then Cs * 0xFF/128 - at half its strength). The shader blends instead,
   from a copy of the target. */
bool Is16Bit(std::uint32_t psm) { return psm == 0x02 || psm == 0x0A || psm == 0x32 || psm == 0x3A; }

/* Dual-source blending (the factor a second output): Blender16 needs it. */
bool g_dual_source_blend = false;
/* Without logic ops (gfx::Caps::logic_op: Mali, an older
   phone's GPU; PS2HOST_GPU_NO_LOGIC_OP=1 to compare): a channel FBMSK masks
   in part drawn with the blend in the shader, which keeps the masked bits
   from its copy of the target - exactly, whatever the blend. */
bool g_masks_in_shader = false;
// (A 16-bit target's channels are its five bits, and its alpha's one: the
// low bits it has not are zeros either way, no reason to blend here.)
bool MaskedInShader(const GsDrawState& s) {
    if (!g_masks_in_shader) return false;
    if (!Is16Bit(s.psm)) return PartlyMasked(KeptBits(s.fbmsk, s.psm));
    for (const std::uint32_t field : {0xF8u, 0xF800u, 0xF80000u, 0x80000000u}) {
        const std::uint32_t kept = s.fbmsk & field;
        if (kept != 0 && kept != field) return true;
    }
    return false;
}

/* How the blender can make a 16-bit target's blend exactly, the GS's five
   bits a channel, without the shader reading a copy of the target: where
   the target counts once (Cd's coefficient 1 - as D, or as A with FIX 0x80,
   a factor of 1) or not at all. The shader works out the rest, S (gs.frag:
   the blend with each Cd as 0), and the blender
     1  writes S (Cd not in it, or it cancels: (Cs - Cd) * 1 + Cd);
     2  adds S cut to five bits to the target;
     3  takes away -S, cut up to five bits (D - Cs, as Cd - Cs).
   The target's values are whole fives, so cutting the sum cuts only what is
   added; a sum past 255 keeps 255, which every reader of a 16-bit target
   cuts to the GS's 248. 0: the shader blends. Below Freezing Point's
   shadows, its characters added into and taken out of a 16-bit buffer: 900
   copies of it a picture, three quarters of the GPU's time at 3x. */
int Blender16(const GsDrawState& s) {
    if (!g_dual_source_blend || !s.blend || !Is16Bit(s.psm) || s.c == BlendAlpha::Dest) return 0;
    using C = BlendColour;
    const bool one = s.c == BlendAlpha::Fix && s.fix == 0x80;
    auto sign = [](C plus, C minus) { return plus == C::Zero && minus == C::Source ? 3 : 2; };
    if (s.a != C::Dest && s.b != C::Dest) return s.d == C::Dest ? sign(s.a, s.b) : 1;
    if (!one) return 0;
    if (s.a == C::Dest && s.b != C::Dest && s.d != C::Dest) return sign(s.d, s.b);     // Cd + D - B
    if (s.b == C::Dest && s.a != C::Dest && s.d == C::Dest) return 1;                  // A
    return 0;
}

bool ShaderBlend(const GsDrawState& s) {
    if (MaskedInShader(s)) return true;
    if (!s.blend) return false;
    // Into a 16-bit target: the blend's result cut to five bits a channel,
    // as the GS stores it (the blender would keep eight: the next blend over
    // it would read more than the GS has - Burnout 3's picture copied into
    // its 16-bit display buffer, blended over the last, came out 9 brighter
    // in the dark) - unless the blender can (Blender16).
    if (Is16Bit(s.psm)) return Blender16(s) == 0;
    if (s.a == s.b) return false;
    // The destination's alpha as the factor (C = Ad): over 128 on the GS,
    // over 255 as the blender reads a byte (DST_ALPHA) - at half its strength.
    // In the shader for a small target (Burnout 3's sky: its 64x32 gradient
    // blended by the alpha laid down first) and for sprites (its full-screen
    // passes - Cs * Ad + Cd over the picture, after a crash: strips side by
    // side, one copy of the picture for all), not for the race's scene: it
    // blends by Ad too, thousands of overlapping triangles, each needing a
    // fresh copy of the picture - 60 frames a second at 3x became 47. There
    // the frame's alpha is small (under 16) while the scene is drawn: half
    // strength of almost nothing.
    // Cs * (1 - Ad) + Cd * Ad always here: a layer laid under what the target
    // shows, its alpha near 128 all over - Outbreak File #2's wet ground, one
    // mesh a picture, one copy of it: with the blender's half of Ad the ground
    // showed too little of what was drawn first and too much of the layer.
    // (No other game's recorded runs blend so: their gpu_pipelines.h.)
    if (s.c == BlendAlpha::Dest)
        return s.fbw <= 2 || s.sprite_prim ||
               (s.a == BlendColour::Dest && s.b == BlendColour::Source && s.d == BlendColour::Source);
    return s.c == BlendAlpha::Fix && s.fix > 0x80;
}
/* Of ShaderBlend's, what a native mesh is drawn with all the same, in one batch from one copy of the target: the
   layer by the target's alpha, Cs * (1 - Ad) + Cd * Ad - Outbreak File #2's wet ground, a mesh whose triangles do
   not lie over each other. Declined, the CPU made its places: rounded to the GS's sixteenths of a pixel over a ground
   the GPU had placed unrounded, unlit per pixel, and its triangles across the guard band wrapped round (streaks over
   the ground, others in each picture: a hand test, 2026-12-24). */
bool MeshShaderBlend(const GsDrawState& s) {
    return !MaskedInShader(s) && s.blend && !Is16Bit(s.psm) && s.c == BlendAlpha::Dest && s.a == BlendColour::Dest &&
           s.b == BlendColour::Source && s.d == BlendColour::Source;
}
constexpr std::uint32_t kShaderBlend = 1u << 15;
// A native mesh draw's pipeline: gs_mesh.vert its vertex stage, no vertex input (the mesh in set 3).
constexpr std::uint32_t kMeshVertices = 1u << 28;
// ...the characters' (gs_mesh_chars.vert). (Not GsRenderer::kMeshCharacters, the program's number.)
constexpr std::uint32_t kMeshCharactersKey = 1u << 29;
// ...enhanced (gs_mesh_enhanced.glsl: the ENHANCED vertex stage, gs.frag's MESH_LIT).
constexpr std::uint32_t kMeshEnhancedKey = 1u << 30;
// A multisampled pass's pipeline (MSAA: the renderer's samples).
constexpr std::uint32_t kMsaaKey = 1u << 31;
// ...RenderWare's (gs_mesh_rw.vert): both of the bits above.
constexpr std::uint32_t kMeshRenderWareKey = kMeshVertices | kMeshCharactersKey;
// A key's bits that pick its vertex stage (and its samples): kept in a stand-in's key.
constexpr std::uint32_t kMeshKeys = kMeshVertices | kMeshCharactersKey | kMeshEnhancedKey | kMsaaKey;
// The bits of a key that pick its shaders (modules, features): VulkanGsRenderer::ShaderGroup.
constexpr std::uint32_t kFeatureKeys = kFeatureBits << kFeatureShift;
// The first pipeline made (Init), which says whether the device makes any: the plainest there is. (The whole shader's
// took an integrated GPU seconds, and nothing is drawn with it now but PS2HOST_GPU_UBERSHADER's.)
constexpr std::uint32_t kFirstKey = kFeatureKeys;
constexpr std::uint32_t kShaderGroupBits = kShaderBlend | (kFeatureBits << kFeatureShift) | kMeshKeys;

/* A start's list in the order the workers best take it: a pipeline of each
   shaders (ShaderGroup) first, the rest of each after. */
template <class Id>
static void FirstOfEachGroup(std::vector<Id>& ids) {
    std::unordered_set<std::uint32_t> seen;
    std::stable_partition(ids.begin(), ids.end(), [&](Id id) {
        return seen.insert(std::uint32_t(id) & kShaderGroupBits).second;
    });
}

namespace {
// WarmPipelines' progress (PipelineWarmProgress): asked, and made by the workers.
std::atomic<std::size_t> g_warm_total{0}, g_warm_made{0};
std::vector<std::uint32_t> g_pipeline_hints;    // SetPipelineHints
std::uint32_t g_hint_scale = 1;                 // SetPipelineHintsFor
bool g_hint_enhanced = true, g_hint_replaced = false;
constexpr std::uint32_t kNotReplaced = 2u << kFeatureShift, kNotTextured = 1u << kFeatureShift;    // (keys' features: inverted)
/* Whether this start draws with a key of the list from its beginning: its scale's (Features' kFine and kSnap are a
   larger scale's), its meshes' way. The others are for a setting changed later, or a page's own pictures (kReplaced:
   without a texture pack the collection's alone, and slow to make). */
bool HintNow(std::uint32_t key) {
    constexpr std::uint32_t kLarger = (32u | 64u) << kFeatureShift;             // (inverted: set is left out)
    if ((key & (kMeshVertices | kMeshCharactersKey)) && bool(key & kMeshEnhancedKey) != g_hint_enhanced) return false;
    if (!g_hint_replaced && !(key & kNotReplaced)) return false;
    if (g_hint_scale == 1) return (key & kLarger) == kLarger;
    return (key & kLarger) != kLarger ||
           std::none_of(g_pipeline_hints.begin(), g_pipeline_hints.end(), [&](std::uint32_t other) {
               return other != key && (other | kLarger) == key;
           });
}
/* For each of a list's shader kinds (vertex stage, blending in the shader) a key with every feature its draws have. */
std::vector<std::uint32_t> Covers(const std::vector<std::uint32_t>& keys) {
    std::map<std::uint32_t, std::uint32_t> kinds;           // (features inverted: what all of them leave out)
    for (std::uint32_t key : keys) {
        if ((key >> 13 & 3u) || (key & kMsaaKey)) continue;
        const std::uint32_t features = key & kFeatureKeys;
        auto [at, first] = kinds.emplace(key & (kMeshKeys | kShaderBlend), features);
        if (!first) at->second &= features;
    }
    std::vector<std::uint32_t> covers;
    for (const auto& [kind, features] : kinds)
        if (features) covers.push_back(kind | features);
    return covers;
}
/* The game's list, for this start: the keys it draws with now, and those after them - for each vertex stage one shader
   that does all its draws there may ask, what a kind of draw the list does not have is drawn with until its own is made
   (StandIn); then the keys for another scale or a setting changed (HintNow). */
void SortHints(std::vector<std::uint32_t>* now, std::vector<std::uint32_t>* later) {
    for (std::uint32_t key : g_pipeline_hints)
        if (key & kFeatureKeys) (HintNow(key) ? now : later)->push_back(key);
    if (g_hint_replaced)
        for (std::size_t i = 0, n = now->size(); i < n; ++i)
            if (!((*now)[i] & kNotTextured)) now->push_back((*now)[i] & ~kNotReplaced);
    const std::vector<std::uint32_t> covers = Covers(*now);
    later->insert(later->begin(), covers.begin(), covers.end());
}
}  // namespace

/* The pipeline a state needs: blending and its operands, and the write mask
   (bits 9-12, inverted so that 0 is the plain pipeline); bit 15 the blend
   in the shader. */
std::uint32_t PipelineKey(const GsDrawState& s) {
    const std::uint32_t masked = (~WriteMask(KeptBits(s.fbmsk, s.psm)) & 0xF) << 9;
    if (MaskedInShader(s))      // (the shader's blend: its operands are the parameters')
        return masked | (s.blend ? 1u : 0u) | kShaderBlend;
    if (!s.blend) return masked;
    if (const int way = Blender16(s)) {
        // S written, or Cd + S, Cd - |S| (the shader's S, its factor 1): as
        // the blend Cs * FIX + Cd, or (0 - Cs) * FIX + Cd.
        if (way == 1) return masked;
        const BlendColour a = way == 3 ? BlendColour::Zero : BlendColour::Source;
        const BlendColour b = way == 3 ? BlendColour::Source : BlendColour::Zero;
        return masked | 1u | std::uint32_t(a) << 1 | std::uint32_t(b) << 3 | std::uint32_t(BlendAlpha::Fix) << 5 |
               std::uint32_t(BlendColour::Dest) << 7;
    }
    return masked | 1u | std::uint32_t(s.a) << 1 | std::uint32_t(s.b) << 3 | std::uint32_t(s.c) << 5 |
           std::uint32_t(s.d) << 7 | (ShaderBlend(s) ? kShaderBlend : 0u);
}

// ZTST: NEVER, ALWAYS, GEQUAL, GREATER - the larger Z is nearer.
constexpr gfx::Compare kDepthCompare[4] = {gfx::Compare::kNever, gfx::Compare::kAlways, gfx::Compare::kGreaterOrEqual,
                                           gfx::Compare::kGreater};

/* Cv = (A - B) * C + D as the blender's src * sf (op) dst * df. Each of Cs and
   Cd ends up with a coefficient (A is it) - (B is it), times C, plus (D is it):
   0, 1, C, -C, 1 - C, or 1 + C (more than the blender's factors reach; taken
   as 1). */
gfx::Blend Blending(std::uint32_t key, bool dual_source) {
    gfx::Blend b;
    b.channels = ~(key >> 9) & 0xF;           // R, G, B, A are bits 0-3
    if (!(key & 1) || (key >> 13) & 3) return b;    // (a logic op replaces blending)
    if (key & kShaderBlend) return b;               // (the shader blends)
    const auto a = BlendColour((key >> 1) & 3), bb = BlendColour((key >> 3) & 3), d = BlendColour((key >> 7) & 3);
    const auto c = BlendAlpha((key >> 5) & 3);
    const bool dest_alpha = c == BlendAlpha::Dest;
    const gfx::Factor kC = dest_alpha    ? gfx::Factor::kDestAlpha
                           : dual_source ? gfx::Factor::kSecondAlpha : gfx::Factor::kSourceAlpha;
    const gfx::Factor kOneMinusC = dest_alpha    ? gfx::Factor::kOneMinusDestAlpha
                                   : dual_source ? gfx::Factor::kOneMinusSecondAlpha
                                                 : gfx::Factor::kOneMinusSourceAlpha;
    auto coefficient = [&](BlendColour who, bool* negative) {
        const int m = int(a == who) - int(bb == who);
        const bool plus_one = d == who;
        *negative = false;
        if (m == 0) return plus_one ? gfx::Factor::kOne : gfx::Factor::kZero;
        if (m == 1) return plus_one ? gfx::Factor::kOne : kC;
        if (plus_one) return kOneMinusC;
        *negative = true;
        return kC;
    };
    bool src_negative, dst_negative;
    b.source = coefficient(BlendColour::Source, &src_negative);
    b.dest = coefficient(BlendColour::Dest, &dst_negative);
    b.op = gfx::BlendOp::kAdd;
    if (!src_negative && dst_negative) b.op = gfx::BlendOp::kSubtract;
    else if (src_negative && !dst_negative) b.op = gfx::BlendOp::kReverseSubtract;
    else if (src_negative && dst_negative) b.source = b.dest = gfx::Factor::kZero;
    // The GS writes the source alpha as it is; blending is for colour only.
    b.source_alpha = gfx::Factor::kOne;
    b.dest_alpha = gfx::Factor::kZero;
    b.on = true;
    return b;
}

bool SameBatch(const GsDrawState& x, const GsDrawState& y) {
    // Most primitives come with the very state of the one before (the
    // bridge's fast path): the same bytes are the same fields, at once.
    if (std::memcmp(&x, &y, sizeof x) == 0) return true;
    return x.tag == y.tag && x.fbp == y.fbp && x.fbw == y.fbw && x.psm == y.psm && x.fbmsk == y.fbmsk && x.scissor_x0 == y.scissor_x0 &&
           x.scissor_y0 == y.scissor_y0 && x.scissor_x1 == y.scissor_x1 && x.scissor_y1 == y.scissor_y1 &&
           x.textured == y.textured && (!x.textured || (x.texture == y.texture && x.tfx == y.tfx &&
           x.tcc == y.tcc && x.bilinear == y.bilinear && x.mip == y.mip && x.wms == y.wms && x.wmt == y.wmt && x.minu == y.minu &&
           x.maxu == y.maxu && x.minv == y.minv && x.maxv == y.maxv && x.tw == y.tw && x.th == y.th &&
           x.texture_target == y.texture_target && x.tex_fbp == y.tex_fbp && x.tex_fbw == y.tex_fbw &&
           x.tex_target_psm == y.tex_target_psm && x.tex_format == y.tex_format && x.ta0 == y.ta0 &&
           x.ta1 == y.ta1 && x.aem == y.aem)) &&
           x.alpha_test == y.alpha_test && (!x.alpha_test || (x.atst == y.atst && x.aref == y.aref && x.afail == y.afail)) &&
           // PipelineKey's inputs compared rather than two keys built a
           // primitive: the format, mask, width and sprite kind are compared
           // already, and the blend's operands and FIX are here.
           x.blend == y.blend && (!x.blend || (x.a == y.a && x.b == y.b && x.c == y.c && x.d == y.d &&
           x.fix == y.fix && x.pabe == y.pabe)) && x.depth == y.depth &&
           (!x.depth || (x.zbp == y.zbp && x.ztst == y.ztst && x.depth_write == y.depth_write)) &&
           x.fog == y.fog && (!x.fog || x.fogcol == y.fogcol) && x.date == y.date && (!x.date || x.datm == y.datm) &&
           x.sprite == y.sprite && x.sprite_prim == y.sprite_prim;
}

// (Vulkan by name only: from when it was the one API.)
class VulkanGsRenderer final : public GsRenderer {
public:
    explicit VulkanGsRenderer(gfx::Device& gpu) : g_(gpu) {}
    ~VulkanGsRenderer() override;
    bool Init(std::string* error);
    void UploadTexture(std::uint64_t key, const std::uint32_t* pixels, std::uint32_t width,
                       std::uint32_t height) override;
    void UploadTextureLevels(std::uint64_t key, std::uint32_t width, std::uint32_t height, std::uint32_t levels,
                             const std::uint8_t* data, std::size_t bytes) override;
    bool UploadReplacement(std::uint64_t id, std::uint32_t format, std::uint32_t width, std::uint32_t height,
                           std::uint32_t levels, const std::uint8_t* data, std::size_t bytes) override;
    // (any thread: the threaded renderer asks it each draw without waiting
    // for its queue - replacements_ is the renderer thread's)
    bool HasReplacement(std::uint64_t id) const override {
        std::lock_guard<std::mutex> hold(resident_lock_);
        return resident_.count(id) != 0;
    }
    void UseReplacement(std::uint64_t key, std::uint64_t id) override { textures_[key].replacement = id; }
    void UseMaterial(std::uint64_t id, std::uint64_t material) override {
        if (material) materials_[id] = material;
        else materials_.erase(id);
    }
    void UseSurface(std::uint64_t key, std::uint64_t id, std::uint8_t kind) override { surfaces_[key] = {id, kind}; }
    bool BlockCompression() const override { return g_.caps().bc; }
    void UploadDepth(std::uint32_t zbp, std::uint32_t width, std::uint32_t height, const std::uint32_t* z) override;
    void UploadTarget(std::uint32_t fbp, std::uint32_t fbw, std::uint32_t psm, const std::uint32_t* pixels,
                      std::uint32_t width, std::uint32_t height) override;
    void ReleaseTexture(std::uint64_t key) override;
    bool DrawsMeshes() const override { return mesh_vert_ && mesh_pool_; }
    bool MakesTextureLevels() const override { return decode_image_pipeline_ && mipgen_pipeline_; }
    /* A quarter of the largest device-local heap, 256 MB to 2 GB (an 8 GB card: 2 GB; an integrated GPU's
       shared heap: its quarter) - the rest for the targets at the internal resolution, MSAA's twins, the
       meshes, the effects. PS2HOST_TEXTURE_BUDGET_MB to test another. */
    std::uint64_t TextureBudget() const override {
        if (const char* mb = std::getenv("PS2HOST_TEXTURE_BUDGET_MB")) return std::uint64_t(std::atoll(mb)) << 20;
        const std::uint64_t largest = g_.caps().local_memory;
        return std::clamp<std::uint64_t>(largest / 4, std::uint64_t(256) << 20, std::uint64_t(2) << 30);
    }
    bool DrawsEnhancedMeshes() const override {
        return DrawsMeshes() && mesh_enh_vert_ && mesh_chars_enh_vert_ && frag_lit_ && frag_blend_lit_;
    }
    bool MeshDrawable(const GsDrawState& state) const override {
        // (DrawTriangles' cases for a batch of its own per overlapping primitive)
        const bool feedback = state.textured && state.texture_target && state.tex_fbp == state.fbp &&
                              state.tex_fbw == state.fbw;
        const bool depth_written = state.depth && state.depth_write;
        const bool two_pass = state.alpha_test && state.atst != 1 &&
                              (((state.afail == 1 || state.afail == 2) && depth_written) || state.afail == 3);
        return DrawsMeshes() && !feedback && (!ShaderBlend(state) || MeshShaderBlend(state)) && !two_pass && !state.sprite;
    }
    void UploadMesh(std::uint64_t key, const void* quads, std::size_t quad_count, const std::uint32_t* indices,
                    std::size_t index_count) override;
    void ReleaseMesh(std::uint64_t key) override;
    void DrawMesh(const GsDrawState& state, std::uint64_t key, const float* header) override {
        DrawMeshWith(state, key, MeshCall{kMeshRoom, header, kMeshHeaderFloats, nullptr, 0});
    }
    void DrawMeshWith(const GsDrawState& state, std::uint64_t key, const MeshCall& call) override;
    bool StartScene() override;
    void UploadSceneMesh(std::uint64_t key, const scene::Vertex* vertices, std::size_t count, const std::uint32_t* indices,
                         std::size_t index_count) override {
        if (scene_) scene_->UploadMesh(key, vertices, count, indices, index_count);
    }
    void ReleaseSceneMesh(std::uint64_t key) override;
    void UploadSceneFigure(std::uint64_t key, const scene::FigureVertex* vertices, std::size_t count, const std::uint32_t* indices,
                           std::size_t index_count) override {
        if (scene_) scene_->UploadMesh(key, vertices, count, indices, index_count);
    }
    void DrawScene(const GsDrawState& state, const scene::Draw& draw, const scene::Extra& extra) override;
    void DrawSceneFlat(const GsDrawState& state, const scene::Flat& flat, const GsVertex* vertices, std::size_t count) override;
    bool HasTarget(std::uint32_t fbp, std::uint32_t fbw, std::uint32_t psm) const override {
        return targets_.count(Key{fbp, fbw, psm}) != 0;
    }
    void DrawTriangles(const GsDrawState& state, const GsVertex* vertices, std::size_t count) override;
    void DrawTriangleRun(const GsDrawState& state, const GsVertex* vertices, std::size_t per,
                         std::size_t prims) override;
    /* The batch's vertices (and ranges, where it keeps them) for `count`
       vertices, three a triangle, each with `range`. */
    void Append(const GsDrawState& state, const GsVertex* v, std::size_t count, const float* range);
    void Flush() override;
    void Kick() override {
        Flush();
        if (std::FILE* list = DrawList()) std::fputs("P\n", list), std::fflush(list);
        const render_census::Timed timed(render_census::kRenderer, render_census::kSubmit);
        render_census::PictureEnds();
        stretched_ = nullptr;
        if (GpuMsaa() != msaa_asked_) ApplyMsaa();
        if (g_say_targets.exchange(false)) SayTargets();
        g_.Flush();
        ++frame_;
        if (scene_ && shadows_asked_ && frame_ > shadows_asked_ + 600) scene_->KeepCasters(false), shadows_asked_ = 0;
        EvictReplacements();
        SavePipelineCache();
    }
    void SayTargets() const;
    void TargetRowsFromMemory(std::uint32_t fbp, std::uint32_t fbw, std::uint32_t psm, std::uint32_t width,
                              std::uint32_t height, std::uint32_t first_row, std::uint32_t rows, std::uint32_t first_col,
                              std::uint32_t end_col) override;
    void ReloadKeepsColour(bool keep) override { keep_colour_ = keep; }
    void DepthRowsFromMemory(std::uint32_t zbp, std::uint32_t width, std::uint32_t height, std::uint32_t fbw,
                             std::uint32_t zpsm, std::uint32_t first_row, std::uint32_t rows) override;
    bool DisplayTarget(std::uint32_t fbp, std::uint32_t fbw, std::uint32_t psm, std::uint64_t* image, int* layout,
                       std::uint32_t* width, std::uint32_t* height) override {
        auto found = targets_.find(Key{fbp, fbw, psm});
        if (found == targets_.end() || !found->second.image || found->second.state == gfx::State::kUndefined)
            return false;
        Kick();                         // the drawing, on the queue before the picture's copy
        const Image& t = found->second;
        *image = g_.NativeImage(t.image);
        *layout = g_.NativeState(t.state);
        *width = t.pw();
        *height = t.ph();
        return true;
    }
    bool ReadDepth(std::uint32_t zbp, std::uint32_t width, std::uint32_t height, std::vector<std::uint32_t>* z) override;
    std::uint32_t Scale() const override { return scale_; }
    void SetScale(std::uint32_t scale) override;
    void SetScaleRule(std::uint32_t fbp_begin, std::uint32_t fbp_end, std::uint32_t max_fbw) override;
    void SetTargetPixels(std::uint32_t fbp, std::uint32_t gs_width, std::uint32_t gs_height, std::uint32_t width,
                         std::uint32_t height) override;
    void CopyTarget(const TargetCopy& copy) override;
    void BeginWorld(const World& world) override;
    void EndWorld() override;
    double MeasurePixel() override;
    void MemoryWrite(std::uint32_t begin, std::uint32_t end, const std::uint8_t* bytes) override;
    void MemoryRead(std::uint32_t begin, std::uint32_t end, std::uint8_t* bytes) override;
    void MemoryPatch(const std::uint32_t* words, std::size_t count) override;
    bool TargetToMemory(std::uint32_t fbp, std::uint32_t fbw, std::uint32_t psm, std::uint32_t cols,
                        std::uint32_t rows, std::uint32_t first_row, std::uint32_t first_col) override;
    void TargetFromMemory(std::uint32_t fbp, std::uint32_t fbw, std::uint32_t psm, std::uint32_t width,
                          std::uint32_t height) override;
    bool DepthToMemory(std::uint32_t zbp, std::uint32_t width, std::uint32_t height, std::uint32_t fbw,
                       std::uint32_t zpsm, std::uint32_t cols, std::uint32_t rows, std::uint32_t first_row,
                       std::uint32_t first_col) override;
    void DepthFromMemory(std::uint32_t zbp, std::uint32_t width, std::uint32_t height, std::uint32_t fbw,
                         std::uint32_t zpsm) override;
    void TextureFromMemory(std::uint64_t key, const GsTextureDecode& decode) override;
    void ClutFromMemory(const GsClutLoad& load) override;
    void ClutRows(const std::uint32_t* clut, std::uint32_t rows) override;
    bool CanShuffle() const override { return shuffle_pipeline_ != nullptr; }
    void ChannelShuffle(const GsShuffle& shuffle) override;
    bool CanRunEffects() const override { return effects_.ready(); }
    void RunEffect(const GsEffect& effect) override;
    bool ReadTarget(std::uint32_t fbp, std::uint32_t fbw, std::uint32_t psm, std::vector<std::uint32_t>* pixels,
                    std::uint32_t* width, std::uint32_t* height) override;
    bool ReadTargetFull(std::uint32_t fbp, std::uint32_t fbw, std::uint32_t psm, std::vector<std::uint32_t>* pixels,
                        std::uint32_t* width, std::uint32_t* height) override;
    bool LookAtTarget(std::uint32_t fbp, std::uint32_t fbw, std::uint32_t psm, std::uint32_t gs_rows,
                      std::function<void(std::uint32_t, float)> seen) override;
    bool ReadTexture(std::uint64_t key, std::vector<std::uint32_t>* pixels, std::uint32_t* width,
                     std::uint32_t* height) override;
    bool ReadImage(Image& image, std::vector<std::uint32_t>* pixels);

private:
    using Key = std::tuple<std::uint32_t, std::uint32_t, std::uint32_t>;
    Image* TargetFor(const GsDrawState& state);
    /* The depth buffer a draw uses: ZBP's, or the target's own when it tests
       nothing (dynamic rendering wants one attachment layout throughout). */
    Image* DepthFor(std::uint32_t key, std::uint32_t width, std::uint32_t height, std::uint32_t own = 0);
    Image* FeedbackFor(const Image& t);
    /* (`use`: gfx::Use) */
    bool MakeImage(Image& image, std::uint32_t width, std::uint32_t height, std::uint32_t use,
                   gfx::Format format = gfx::Format::kRgba8, Fine fine = {}, std::uint32_t levels = 1,
                   std::uint32_t samples = 1);
    /* An image, once more after what is spare is let go where the GPU's memory is short. */
    bool NewImage(const gfx::ImageDesc& desc, gfx::Image* image);
    void DestroyImage(Image& image);
    /* What can go when the GPU's memory is short: the pooled textures (their
       images, sets) and the memory left spare by them. */
    void FreeSpareImages();
    void Fill(Texture& texture, const std::uint32_t* pixels);
    gfx::Pipeline PipelineFor(std::uint32_t key);
    /* Without extended dynamic state (gfx::Caps::states_in_pipelines): a GS draw's
       pipeline with its depth and stencil states and the ranges' stride made
       in - Baked's bits beside the key - rather than set per batch. Known by
       BakedId; made by the worker as the dynamic ones are (the whole shader's
       with the same states standing in), the last runs' from the start
       (gpu_pipelines_baked.txt). */
    static constexpr std::uint32_t kDynamicStates = ~0u;
    static constexpr std::uint32_t kBakedDepthTest = 1, kBakedDepthWrite = 2, kBakedRanges = 64;
    static std::uint32_t Baked(int depth_test, int depth_write, int compare, int stencil_test, bool ranges) {
        return (depth_test ? kBakedDepthTest : 0) | (depth_write ? kBakedDepthWrite : 0) | std::uint32_t(compare) << 2 |
               std::uint32_t(stencil_test) << 4 | (ranges ? kBakedRanges : 0);
    }
    gfx::Pipeline BakedPipelineFor(std::uint32_t key, std::uint32_t baked);
    /* A pipeline's id for the worker and the lists: the key, and above it
       its baked states + 1 (0: the dynamic pipeline). */
    static std::uint64_t BakedId(std::uint32_t key, std::uint32_t baked) {
        return (std::uint64_t(baked) + 1) << 32 | key;
    }
    void KeepBaked(std::uint64_t id, gfx::Pipeline pipeline);
    std::unordered_map<std::uint64_t, gfx::Pipeline> baked_pipelines_;
    std::set<std::uint64_t> known_baked_;
    std::uint64_t last_baked_key_ = ~0ull;
    gfx::Pipeline last_baked_ = nullptr;
    /* The pipeline cache (SetPipelineCacheDir): every pipeline is made
       through it; the keys PipelineFor has made, kept to make again at the
       next start (WarmPipelines); written back now and then as they grow
       (SavePipelineCache: on a thread of its own, the frame not waiting). */
    gfx::PipelineCache cache_ = nullptr;
    std::set<std::uint32_t> known_keys_;
    bool cache_dirty_ = false;
    std::chrono::steady_clock::time_point cache_saved_{};
    std::atomic<bool> cache_saving_{false};
    void OpenPipelineCache();
    void WarmPipelines();
    void SavePipelineCache();
    /* The destination alpha test's setup pass: stencil 1 where the target's
       alpha bit equals DATM. */
    bool MakeDatePipeline();
    void DateSetup(gfx::Commands* cmd, Image& target, Image& depth, std::uint32_t datm);
    /* A target's descriptor for sampling it. */
    gfx::Set SampledSet(Image& image);
    /* Copies of the target being drawn, when it is also the texture: one a
       size, kept (one image resized in turn - the race alternates targets of
       several sizes - waited for the GPU each time: 32 s of a race script). */
    std::map<std::pair<std::uint32_t, std::uint32_t>, Image> feedbacks_;
    /* A game has tagged its paint to be marked in the stencil (tag bit 3). */
    bool paint_mask_ = false;
    Image* feedback_ = nullptr;     /* the one the batch being recorded copies into */
    /* A batch that samples its own target reads one copy, made as it begins;
       the GS reads each primitive's texels as the ones before it left them.
       What the batch has drawn so far (GS pixels), so a primitive that reads
       there starts a batch of its own, with a new copy (Burnout 3's speed
       blur: layers each drawn over the last, as one batch read all from the
       picture before them - a fainter blur). */
    bool drawn_any_ = false;
    int drawn_x0_ = 0, drawn_y0_ = 0, drawn_x1_ = 0, drawn_y1_ = 0;     /* pixels, inclusive */
    /* How far into its texture each of the batch's sprites and flat quads reads (flat_edges.h). */
    FlatEdges edges_;
    FlatEdges::Drawn EdgesOf(const GsDrawState& state) const;
    /* ...and what it reads of its target (texels; for blending in the shader
       the pixels it draws), so the copy is of that alone - a whole target a
       copy was 60 a race frame, ten megabytes each at 3x. read_all_: what it
       reads is not a rectangle (REPEAT past the texture, REGION_REPEAT). */
    bool read_any_ = false, read_all_ = false;
    int read_x0_ = 0, read_y0_ = 0, read_x1_ = 0, read_y1_ = 0;
    void Reads(int x0, int y0, int x1, int y1) {
        if (!read_any_) {
            read_x0_ = x0;
            read_y0_ = y0;
            read_x1_ = x1;
            read_y1_ = y1;
            read_any_ = true;
            return;
        }
        read_x0_ = std::min(read_x0_, x0);
        read_y0_ = std::min(read_y0_, y0);
        read_x1_ = std::max(read_x1_, x1);
        read_y1_ = std::max(read_y1_, y1);
    }
    /* The rendering pass the last batch left open, so the next one into the
       same target and depth buffer goes on in it (thousands of batches a
       frame, each beginning and ending its own, cost the GPU most of its
       time); anything else recorded ends it (gfx::Device::end_pass). */
    std::uint32_t scale_ = 1;        // the internal resolution: targets' pixels to a GS pixel
    /* The scale an image of this width is drawn at (targets and depth
       buffers alike: one width, one scale, so the images a key names agree):
       the internal resolution, but a small one's - 320 wide or less: a
       game's scratch targets for its glow, blur and reflections, which it
       only reads blurred - at the PS2's own. Burnout 3's glow bounces
       through 64-320-wide views of one memory some fifty times a frame,
       each brought back from memory: at 4x those were a third of the GPU's
       time, and the upscaled glow ghosted (a second, offset outline around
       its words). 1024 wide or more (FBW 16 and up) too: wider than any
       picture the GS shows, a view of memory as texture pages - Burnout 3's
       1024x256 over its glow's memory, read as PSMT8H, brought back from
       memory 18 times a splitscreen frame and never drawn into: at 3x its
       reloads were a third of the swizzles. */
    std::uint32_t ScaleOf(std::uint32_t width, std::uint32_t fbp) const {
        if (fbp >= rule_begin_ && fbp < rule_end_ && width <= rule_max_fbw_ * 64) return scale_;
        return width <= 320 || width >= 1024 ? 1u : scale_;
    }
    std::uint32_t rule_begin_ = 0, rule_end_ = 0, rule_max_fbw_ = 0;       // SetScaleRule
    /* The targets in a size of their own (SetTargetPixels), two at most in use: a target's depth buffer is its own too,
       by the number (from 1) of its place here. */
    struct OwnSize { std::uint32_t fbp = 0, gs_width = 0, gs_height = 0, width = 0, height = 0; };
    std::vector<OwnSize> own_sizes_;
    /* The world's images (BeginWorld): a few sizes kept, the one in use in the target's place in targets_ (`whole` then holds
       the target's own). Their depth buffers are their own too: numbers past the targets' (kWorldOwn on). */
    struct WorldImage {
        Image image;                        // the world's; while it is drawn, the target's own
        World is;                           // ...as asked for
        std::uint64_t used = 0;
    };
    static constexpr std::uint32_t kWorldOwn = 8, kWorldImages = 3;
    WorldImage worlds_[kWorldImages];
    std::uint64_t world_count_ = 0;
    int world_ = -1;                        // the one being drawn into
    bool world_drawn_ = false;              // ...and something was
    const Image* stretched_ = nullptr;      // a target a world was put over since the last frame's end: its 2D needs no MSAA
    void DropWorld(std::uint32_t at, bool idle);
    void EmptyDepth(gfx::Commands* cmd, const World& of, const Image& target);
    std::uint32_t OwnOf(std::uint32_t fbp) const {
        if (world_ >= 0 && worlds_[world_].is.fbp == fbp) return kWorldOwn + std::uint32_t(world_);
        for (std::size_t i = 0; i < own_sizes_.size(); ++i)
            if (own_sizes_[i].width && own_sizes_[i].fbp == fbp) return std::uint32_t(i + 1);
        return 0;
    }
    Fine FineOf(std::uint32_t own) const {
        if (own >= kWorldOwn) {
            const World& w = worlds_[own - kWorldOwn].is;
            Fine f(2);
            f.x = float(w.width) / float(w.gs_width), f.y = float(w.height) / float(w.gs_height);
            return f;
        }
        const OwnSize& s = own_sizes_[own - 1];
        Fine f(2);
        f.x = float(s.width) / float(s.gs_width), f.y = float(s.height) / float(s.gs_height);
        return f;
    }
    /* Whether anything is drawn larger than the GS's. */
    bool Larger() const {
        for (const OwnSize& s : own_sizes_)
            if (s.width) return true;
        return scale_ > 1 || world_ >= 0;
    }
    void LetGo(Image& image);
    void DropImages();
    bool ClearsAll(const PackedVertex* v, std::size_t count, const Image& t, gfx::Rect* area, gfx::ClearValue* colour, gfx::ClearValue* z);
    bool open_cut_ = false;                 // (the open pass's area a clear's: pass_limit_, less than its images)
    Image* open_target_ = nullptr;
    Image* open_depth_ = nullptr;
    bool open_msaa_ = false;                // (the open pass draws into their twins)
    /* Whether the batch's scissor lets it draw past the open pass's area (pass_limit_), in `t`. */
    bool Reaches(const Image& t) const {
        const std::int32_t x0 = t.Across(std::max(0, state_.scissor_x0)), y0 = t.Down(std::max(0, state_.scissor_y0));
        const std::int32_t x1 = t.Across(std::min(std::int32_t(t.width), state_.scissor_x1 + 1));
        const std::int32_t y1 = t.Down(std::min(std::int32_t(t.height), state_.scissor_y1 + 1));
        return x0 < pass_limit_.offset.x || y0 < pass_limit_.offset.y ||
               x1 > pass_limit_.offset.x + std::int32_t(pass_limit_.extent.width) ||
               y1 > pass_limit_.offset.y + std::int32_t(pass_limit_.extent.height);
    }
    /* MSAA (SetGpuMsaa): the samples now (1 none); the pair's twins made (false: not this pair - too small,
       no sampled depth, no memory); a stale twin filled again from its image (its own pass, before the
       pass that draws into it); the samples changed - the twins and multisampled pipelines let go. */
    std::uint32_t msaa_samples_ = 1, msaa_asked_ = 1;
    bool Twins(Image& t, Image& depth);
    void ExpandTwins(gfx::Commands* cmd, Image& t, Image& depth);
    void ApplyMsaa(bool starting = false);
    gfx::Pipeline msaa_expand_[3] = {};        // colour and depth, colour alone, depth alone
    gfx::PipelineLayout msaa_expand_layout_ = nullptr;
    gfx::SetLayout msaa_set_layout_ = nullptr;
    gfx::SetPool msaa_pool_ = nullptr;
    gfx::Sampler msaa_sampler_ = nullptr;
    std::map<std::pair<gfx::View, gfx::View>, gfx::Set> msaa_sets_;
    bool MakeMsaaExpand();
    void OpenPass(gfx::Commands* cmd, Image* t, Image* depth, bool msaa, bool clears_colour, bool clears_depth,
                  bool* was_cleared, bool* depth_was_cleared);
    /* The own renderer (StartScene): its draws wait in it, all for the picture scene_state_ names, until anything else is
       drawn or asked (Flush, DrawTriangles) - it and pending_ never both hold something. */
    std::unique_ptr<SceneRenderer> scene_;
    std::unique_ptr<SceneShadows> scene_shadows_;
    std::unique_ptr<SceneMotion> scene_motion_;
    bool blur_waits_ = false;               // the figures are kept for the blur too
    std::uint64_t shadows_asked_ = 0;       // the picture they were asked for last (frame_)
    GsDrawState scene_state_;
    Image* scene_picture_ = nullptr;
    std::vector<gfx::Image> scene_sampled_;     // (a deferred pass's: what they sample)
    void FlushScene();
    bool SceneInto(const GsDrawState& state, bool reads);
    void CopyUnder(gfx::Commands* cmd, Image& t, Image& copy, int x0, int y0, int x1, int y1);
    int under_[4] = {};                     // the pixels the one that reads the picture is drawn over (inclusive)
    bool SceneImage(const GsDrawState& state, bool lit, scene::Material* material, SceneRenderer::Images* given, bool* finer);
    FlatEdges flat_edges_;                  // (edges_, of the flat pieces waiting in it)
    GsDrawState flat_state_;
    /* The first of what waits in it, where it only covers all with one colour and one depth: OpenPass's (scene_clears_:
       while it opens the pass for that). */
    std::vector<PackedVertex> scene_clear_;
    bool scene_clears_ = false, scene_clear_depth_ = false, scene_clear_colour_ = false;
    Image* scene_source_ = nullptr;         // another picture what waits is sampled from, alone then
    bool flat_before_ = false;              // the last draw it was given is one
    std::unordered_map<std::uint64_t, Texture> levelled_;       // (UploadTextureLevels', by the texture's key)
    void LetGoLevels(std::uint64_t key);
    bool LevelledTexture(std::uint32_t format, std::uint32_t width, std::uint32_t height, std::uint32_t levels,
                         const std::uint8_t* data, std::size_t bytes, Texture* made, std::uint64_t* size_made);
    void EndPass(gfx::Commands* cmd, PassEnd why = kEndOther) {
        if (!open_target_) return;
        ++g_pass_ends[why];
        if (pass_cmd_) {
            BeginDeferredPass(cmd);
        } else {
            cmd->EndPass();
        }
        g_.Mark(cmd, kProfPassEnd);
        open_target_ = open_depth_ = nullptr;
        open_msaa_ = false;
    }
    /* A pass begun, within its attachments (Within). */
    void BeginPass(gfx::Commands* cmd, gfx::Pass pass);
    /* No pass draws outside an attachment of its own - a pass larger than one writes past its memory, into
       the images beside it in their block (ImageMemory), or loses the device (the DATE setup's, over a target
       taller than its depth buffer: a room's textures noise after an item picked up, then VK_ERROR_DEVICE_LOST).
       Kept here, for every pass whatever asks for it: each attachment's size by its view (MakeImage,
       DestroyImage); a pass's area cut to the smallest of its own (Within, BeginPass); a draw's scissor
       cut to the pass's area (SetScissor). A cut is told (the first few): what asked was wrong. */
    std::unordered_map<gfx::View, gfx::Extent> attachment_extents_;
    gfx::Rect pass_limit_{};                 // the open pass's area (an empty one: nothing of it drawn)
    gfx::Extent AttachmentsExtent(const gfx::Pass& pass) const;
    gfx::Rect Within(const gfx::Pass& pass) const;
    void SetScissor(gfx::Commands* cmd, gfx::Rect rect) {
        rect = Clip(rect, pass_limit_);
        cmd->SetScissor(rect);
    }
    static gfx::Rect Clip(const gfx::Rect& rect, const gfx::Rect& limit) {
        const std::int64_t x0 = std::max<std::int64_t>(rect.offset.x, limit.offset.x);
        const std::int64_t y0 = std::max<std::int64_t>(rect.offset.y, limit.offset.y);
        const std::int64_t x1 = std::min<std::int64_t>(std::int64_t(rect.offset.x) + rect.extent.width,
                                                       std::int64_t(limit.offset.x) + limit.extent.width);
        const std::int64_t y1 = std::min<std::int64_t>(std::int64_t(rect.offset.y) + rect.extent.height,
                                                       std::int64_t(limit.offset.y) + limit.extent.height);
        if (x1 <= x0 || y1 <= y0) return gfx::Rect{{limit.offset.x, limit.offset.y}, {0, 0}};
        return gfx::Rect{{std::int32_t(x0), std::int32_t(y0)}, {std::uint32_t(x1 - x0), std::uint32_t(y1 - y0)}};
    }
    /* Deferred passes (a tiler's - Android's - or PS2HOST_GPU_DEFER_PASSES=1):
       a pass's draws recorded into a secondary command buffer, the pass
       itself begun only as it ends - its render area then the draws' own
       (tiles outside it neither loaded nor stored), the depth-stencil
       stored only if a draw wrote it, loaded only if one read it. */
    bool defer_passes_ = false;
    gfx::Commands* pass_cmd_ = nullptr;
    gfx::Attachment pass_colour_, pass_z_;
    gfx::Rect pass_area_{};                  // the image's whole, at the pass's start
    std::int32_t pass_x0_ = 0, pass_y0_ = 0, pass_x1_ = 0, pass_y1_ = 0;    // the draws' bounds (x1, y1 past)
    bool pass_drew_ = false, pass_depth_read_ = false, pass_depth_written_ = false;
    std::vector<gfx::Image> pass_sampled_;  // the images the open deferred pass's draws read
    /* Work recorded beside the open deferred pass - ahead of it, the pass
       left open - where it writes nothing the pass's draws read: no image of
       theirs (`image`, or none: null) and not the CLUT buffer
       (`clut`), which every draw reads (gs.frag's set 1). Else the pass ends
       first, as always. */
    template <typename F>
    void RecordBeside(gfx::Image image, bool clut, F&& record) {
        if (pass_cmd_ && !clut &&
            (!image || std::find(pass_sampled_.begin(), pass_sampled_.end(), image) == pass_sampled_.end())) {
            ++g_beside;
            g_.RecordInPass(std::forward<F>(record));
        } else {
            g_.Record(std::forward<F>(record));
        }
    }
    void BeginDeferredPass(gfx::Commands* cmd) {
        pass_cmd_->End();
        gfx::Commands* const drawn = pass_cmd_;
        pass_cmd_ = nullptr;
        if (!pass_drew_) return;                // (nothing drawn: no pass at all)
        const std::int32_t right = std::int32_t(pass_area_.extent.width), bottom = std::int32_t(pass_area_.extent.height);
        const std::int32_t x0 = std::clamp(pass_x0_, 0, right), y0 = std::clamp(pass_y0_, 0, bottom);
        const std::int32_t x1 = std::clamp(pass_x1_, x0, right), y1 = std::clamp(pass_y1_, y0, bottom);
        if (x1 <= x0 || y1 <= y0) return;
        gfx::Attachment colour = pass_colour_, z = pass_z_;
        if (!pass_depth_written_ && g_.caps().store_none) {
            z.store = gfx::Store::kNone;
            ++g_depth_unstored;
        }
        if (!pass_depth_read_ && !pass_depth_written_ && g_.caps().load_none) {
            z.load = gfx::Load::kNone;
            ++g_depth_unloaded;
        }
        g_area_used += std::uint64_t(x1 - x0) * std::uint64_t(y1 - y0);
        g_area_whole += std::uint64_t(right) * std::uint64_t(bottom);
        gfx::Pass pass;
        pass.area = {{x0, y0}, {std::uint32_t(x1 - x0), std::uint32_t(y1 - y0)}};
        pass.whole = pass_area_.extent;
        pass.colour = &colour;
        pass.depth = pass.stencil = &z;
        pass.secondary = true;
        BeginPass(cmd, pass);
        cmd->Execute(drawn);
        cmd->EndPass();
    }
    gfx::Pipeline date_pipeline_ = nullptr;
    gfx::Set SetFor(Texture& texture, int sampler);
    void RetireTexture(Texture texture);
    void WriteTextureSet(gfx::Set set, gfx::Sampler sampler, const Image& image);
    /* A mapped buffer (`use`: gfx::Use), let go with g_.Destroy. */
    gfx::Buffer Buffer(std::uint64_t bytes, std::uint32_t use, void** mapped);

    gfx::Device& g_;
    gfx::Shader vert_ = nullptr, frag_ = nullptr, frag_blend_ = nullptr;
    /* A native microprogram's mesh drawn (gs_mesh.vert; docs/NATIVE_RENDERER.md): its vertex stage, and set 3 -
       the mesh and the header, storage buffers (the module where the device has shaderCullDistance). Not drawn
       with yet. */
    gfx::Shader mesh_vert_ = nullptr, mesh_chars_vert_ = nullptr, mesh_rw_vert_ = nullptr;
    // (the enhanced draws': gs_mesh_enhanced.glsl - where the device has shaderClipDistance too)
    gfx::Shader mesh_enh_vert_ = nullptr, mesh_chars_enh_vert_ = nullptr,
                   frag_lit_ = nullptr, frag_blend_lit_ = nullptr;
    gfx::SetLayout mesh_set_layout_ = nullptr;
    gfx::SetPool mesh_pool_ = nullptr;          // the first of mesh_pools_ (DrawsMeshes)
    // Set 3's pools: another made when the last is full (a scene's meshes, each with a set per ring chunk its
    // headers were in - File #1's zombies: past 4,096 sets, and a mesh draw without one was dropped).
    std::vector<gfx::SetPool> mesh_pools_;
    // Mesh memory: blocks of 32 MB (host visible), meshes placed one after another; a block let go once the
    // meshes in it are (the last, the one filled, kept).
    struct MeshBlock {
        gfx::Buffer buffer = nullptr;
        void* mapped = nullptr;
        std::uint64_t size = 0, used = 0;
        std::uint32_t live = 0;
    };
    std::vector<MeshBlock*> mesh_blocks_;
    MeshBlock* MeshPlace(std::uint64_t bytes, std::uint64_t* offset);
    void MeshLetGo(MeshBlock* block);
    gfx::SetPool MeshPool(bool another);
    gfx::Set MeshSet(gfx::SetPool* pool);
    struct Mesh {
        // Its vertices and indices in a block of mesh memory (MeshBlock): one allocation a block, not two a mesh
        // (a driver's allocations are a few thousand: a scene's meshes went past them).
        struct MeshBlock* block = nullptr;
        std::uint64_t vertex_offset = 0, vertex_bytes = 0, index_offset = 0;
        std::uint32_t index_count = 0;
        float room_alpha = 0;           // the least of its vertices' alphas, read as a room's (gs_mesh.vert); 0: one is none
        // Set 3 by the vertex ring's chunk its header is in (a dynamic offset within it), and the header's size.
        struct Set { gfx::Buffer chunk; gfx::Set set; gfx::SetPool pool; };
        std::vector<Set> sets;
        std::vector<Set> large_sets;     // (the characters' headers)
    };
    std::unordered_map<std::uint64_t, Mesh> meshes_;
    void RetireMesh(Mesh mesh);
    // The mesh Flush draws instead of pending_ (DrawMesh's, for its one Flush).
    struct MeshDraw {
        const Mesh* mesh = nullptr;
        gfx::Set set = nullptr;
        std::uint32_t offset = 0;
        std::uint32_t program = kMeshRoom;
        gfx::Buffer indices = nullptr;          // this draw's own (else the mesh's)
        std::uint64_t index_offset = 0;
        std::uint32_t index_count = 0;
        std::uint32_t judged = 0;               // so many vertices, no indices (MeshCall::judged)
        bool enhanced = false;                  // (gs_mesh_enhanced.glsl's)
        std::uint32_t alpha_low = 1, alpha_high = 0;    // (its vertices' alpha, for render_census.h; not known)
        std::uint32_t alpha_least = 0;          // no vertex has less (0: not known)
    };
    MeshDraw mesh_draw_;
    gfx::SetLayout set_layout_ = nullptr;
    gfx::SetPool pool_ = nullptr;
    bool keep_colour_ = false;      /* ReloadKeepsColour */
    gfx::Sampler samplers_[28] = {};   /* bilinear << 2 | clamp_s << 1 | clamp_t; from 8 a texture pack's
                                       (ReplacementSampler) */
    /* A texture pack's replacement, filtered by the GPU (gs.frag's
       ReplacedSample): linear in and between its levels, CLAMP's REPEAT or
       CLAMP each way (clamp_s << 1 | clamp_t) and 1, 2, 4, 8 or 16 taps of
       anisotropy (the player's ANISOTROPIC: GsDrawState::tag bits 8-12) -
       one of samplers_' from 8. */
    static int ReplacementSampler(const GsDrawState& s) {
        const int clamps = int((s.wms & 1u) << 1 | (s.wmt & 1u));
        const int taps = ((s.tag >> 11) & 3u) == 3u ? int(std::min((s.tag >> 8) & 7u, 4u)) : 0;
        return 8 + clamps * 5 + taps;
    }
    gfx::PipelineLayout layout_ = nullptr;
    std::map<std::uint32_t, gfx::Pipeline> pipelines_;
    std::uint32_t last_pipeline_key_ = ~0u;
    gfx::Pipeline last_pipeline_ = nullptr;
    /* A pipeline for a kind of draw (a key with features, Features) made by
       a thread of its own while playing: until it is ready the batch draws
       with the whole shader (the same pictures) - none made in the middle of
       a frame. Scripted runs (no pipeline cache) make them at once. */
    bool async_pipelines_ = false;
    std::vector<std::thread> pipeline_workers_;
    std::mutex pipeline_lock_;
    std::condition_variable pipeline_wake_;
    std::deque<std::uint64_t> pipeline_queue_;         // (keys, and BakedIds)
    std::vector<std::pair<std::uint64_t, gfx::Pipeline>> pipelines_made_;
    std::set<std::uint64_t> pipelines_asked_;          // (keys, and BakedIds)
    std::atomic<bool> pipelines_ready_{false};
    bool pipeline_stop_ = false;
    /* The shaders a key's pipeline compiles (its modules and features -
       ShaderGroup): a driver compiles each such once, and a pipeline of the
       same after it takes a millisecond. Being made by one thread at a time
       (MakeGrouped, the workers): a cold NVIDIA driver took 28 s for the
       whole shader's, and five threads made it at once, 42 s each. */
    static std::uint32_t ShaderGroup(std::uint64_t id) {
        return std::uint32_t(id) & kShaderGroupBits;
    }
    std::unordered_set<std::uint32_t> groups_busy_;     // (pipeline_lock_'s)
    gfx::Pipeline MakeGrouped(std::uint64_t id);
    gfx::Pipeline StandIn(std::uint64_t id);
    bool states_compile_ = false;       // (a pipeline of made shaders with other states was slow to make too)
    std::unordered_map<std::uint64_t, gfx::Pipeline> stand_ins_;       // (StandIn's, until the worker's next come)
    gfx::Pipeline MakePipeline(std::uint32_t key, std::uint32_t baked = kDynamicStates);
    void AskWorker(std::uint64_t id, bool soon);
    std::unordered_set<std::uint64_t> warm_waited_;     // WarmPipelines' still to come, that the start waits for (pipeline_lock_'s)
    std::chrono::steady_clock::time_point warm_began_{};
    void KeepPipeline(std::uint32_t key, gfx::Pipeline pipeline, double ms);
    void TakeMadePipelines();
    std::map<Key, Image> targets_;
    std::map<Key, Image> depths_;   /* by (ZBP or a target's own, width, height) */
    std::map<std::uint64_t, Texture> textures_;
    /* A texture pack's replacements, by id (UploadReplacement); those not
       drawn for the longest go when they come to over kReplacementBudget. */
    std::unordered_map<std::uint64_t, Texture> replacements_;
    std::unordered_map<std::uint64_t, std::uint64_t> materials_;     // a replacement's surface detail (UseMaterial)
    struct Surface {
        std::uint64_t id = 0;
        std::uint8_t kind = 0;
    };
    std::unordered_map<std::uint64_t, Surface> surfaces_;            // a texture's own (UseSurface)
    std::uint64_t replacement_bytes_ = 0;
    // Their ids, for HasReplacement from another thread.
    mutable std::mutex resident_lock_;
    std::unordered_set<std::uint64_t> resident_;
    void Resident(std::uint64_t id, bool in) {
        std::lock_guard<std::mutex> hold(resident_lock_);
        if (in) resident_.insert(id);
        else resident_.erase(id);
    }
    std::uint64_t frame_ = 0;
    static constexpr std::uint64_t kReplacementBudget = std::uint64_t(1536) << 20;
    void EvictReplacements();
    void DestroyTexture(Texture texture);
    Texture blank_;                 /* bound when nothing is textured */
    GsDrawState state_;
    PendingVertices pending_;
    PendingRanges ranges_;          // empty, or as many as pending_ (RangesWanted)
    /* Whether a batch can read its ranges: textured on a target drawn larger,
       a sprite or a flat quad (DrawTriangles) - at the PS2's own resolution
       none. */
    bool RangesWanted(const GsDrawState& s) const {
        return s.textured && (s.sprite || !s.texture_target) && Larger();
    }
    /* Vertex data for what is recorded: appended to chunks of host-visible
       memory, all reusable once the submission that reads them has run. */
    struct VertexChunk {
        gfx::Buffer buffer;
        void* mapped;
        std::uint64_t size;
    };
    // One ring a command buffer slot: a slot's vertices are free again once
    // its submission has run, whatever the others are doing.
    struct VertexRing {
        std::vector<VertexChunk> chunks;
        std::size_t chunk = 0;
        std::uint64_t used = 0;
        bool reset_pending = false;
    };
    VertexRing vertex_rings_[gfx::Device::kSlots];
    void* Vertices(std::uint64_t bytes, gfx::Buffer* buffer, std::uint64_t* offset);
    /* Upload data, the same way: a slot's chunks, free again once its
       submission has run. A staging buffer an upload, freed (or kept, 64 at
       most, of one size) after the submission, was the driver allocating and
       freeing memory hundreds of times a frame in a race. */
    VertexRing staging_rings_[gfx::Device::kSlots];
    /* Released textures by size (width << 32 | height), image, memory, view and
       descriptor sets whole, for the next texture of that size: a race releases
       and makes textures by the hundred a frame, and each made one was a driver
       allocation and each released one a free. At most kPooledTextures kept. */
    std::unordered_map<std::uint64_t, std::vector<Texture>> texture_pool_;
    std::size_t pooled_textures_ = 0;
    std::uint64_t pooled_bytes_ = 0;        // no more than a quarter of what the textures in use may take (TextureBudget)
    static std::uint64_t SpareBytes(const Texture& t) { return std::uint64_t(t.image.width) * t.image.height * 16 / 3; }
    static constexpr std::size_t kPooledTextures = 1024;
    void* Staging(std::uint64_t bytes, gfx::Buffer* buffer, std::uint64_t* offset);
    void* RingAlloc(VertexRing* rings, std::uint32_t use, std::uint64_t bytes, gfx::Buffer* buffer,
                    std::uint64_t* offset);
    /* GS local memory on the GPU (swizzle.comp): the memory itself, and the
       linear buffer texture decodes go through (images go to and from
       memory straight: SwizzleImage, DepthOut, DepthIn). */
    bool InitMemory(std::string* error);
    /* A texture image of this size under `key`, made (or made again) if need be. */
    Texture* TextureImage(std::uint64_t key, std::uint32_t width, std::uint32_t height);
    /* The state a command buffer's draws last set: set again only when it
       changes (a race records ~2,000 batches a picture, and most set what
       the one before did - a dozen calls into the driver each). */
    struct DrawState {
        std::uint64_t recording = ~0ull;
        gfx::Pipeline pipeline = nullptr;
        gfx::Set sets[2] = {};
        gfx::Set set2 = nullptr;     // gs.frag's set 2
        int depth_test = -1, stencil_test = -1, compare = -1, depth_write = -1;
        gfx::Viewport viewport{};
        gfx::Rect scissor{};
        float size[3] = {-1, -1, -1};      // the target's, and gs.vert's edge
        gfx::Buffer vertices = nullptr;
        gfx::Buffer ranges = nullptr;       // bound for all the vertices (stride 0), with `vertices`
    } drawn_;
    // kNoRange, for a batch whose ranges are read but keep nothing in.
    gfx::Buffer no_range_ = nullptr;
    // The CLUT for the draws (gs.frag's set 1): a target read as PSMT8H.
    gfx::SetLayout clut_set_layout_ = nullptr;
    gfx::Set clut_set_ = nullptr;
    gfx::Buffer gsmem_ = nullptr, linear_ = nullptr, clut_ = nullptr;
    gfx::Buffer tables_ = nullptr;          // decode.comp's layout tables
    gfx::Shader decode_ = nullptr;
    /* The decode into a texture's own image (storage image, set 1 - the
       swizzle's image layout), each texture's set from texture_storage_pool_;
       null where it would not build: the staging buffer and a copy then. */
    gfx::Shader decode_image_ = nullptr;
    // (a texture's automatic levels, made in its image: mipgen.comp)
    gfx::Shader mipgen_ = nullptr;
    gfx::Pipeline mipgen_pipeline_ = nullptr;
    gfx::Pipeline decode_image_pipeline_ = nullptr;
    gfx::SetPool texture_storage_pool_ = nullptr;
    gfx::Set TextureStorageSet(Image& image);
    gfx::Pipeline decode_pipeline_ = nullptr;
    gfx::Shader swizzle_ = nullptr;
    gfx::SetLayout swizzle_set_layout_ = nullptr;
    gfx::SetPool swizzle_pool_ = nullptr;
    gfx::Set swizzle_set_ = nullptr;
    gfx::PipelineLayout swizzle_layout_ = nullptr;
    gfx::Pipeline swizzle_pipeline_ = nullptr;
    /* The swizzle straight to and from a colour target (StorageSet). */
    gfx::Shader swizzle_image_ = nullptr;
    gfx::SetLayout image_set_layout_ = nullptr;
    gfx::SetPool storage_pool_ = nullptr;
    gfx::PipelineLayout swizzle_image_layout_ = nullptr;
    // MemoryPatch's: memory's set (the swizzle's), eight words in the push constants.
    gfx::Shader patch_ = nullptr;
    gfx::PipelineLayout patch_layout_ = nullptr;
    gfx::Pipeline patch_pipeline_ = nullptr;
    gfx::Pipeline swizzle_image_pipeline_ = nullptr;
    /* The same for a colour format, direction and scale (InitMemory): by
       kSpecialisedFormats' index, to memory or not, scale - 1. */
    static constexpr std::uint32_t kSpecialisedFormats[4] = {0x00, 0x01, 0x02, 0x0A};    // CT32, CT24, CT16, CT16S
    gfx::Pipeline swizzle_image_specialised_[4][2][4] = {};
    gfx::Set StorageSet(Image& image);
    void SwizzleImage(gfx::Commands* cmd, const SwizzleParams& params, Image& image);
    /* Depth buffers: to memory sampled (the swizzle's DEPTH_IMAGE), back drawn
       (depth_load.frag) - no copy through a linear buffer either way. */
    gfx::Shader swizzle_depth_ = nullptr, depth_load_vert_ = nullptr,
                   depth_load_frag_ = nullptr;
    gfx::SetLayout depth_set_layout_ = nullptr;
    gfx::PipelineLayout swizzle_depth_layout_ = nullptr, depth_load_layout_ = nullptr;
    gfx::Pipeline swizzle_depth_pipeline_ = nullptr, depth_load_pipeline_ = nullptr;
    gfx::Set DepthSampledSet(Image& image);
    void DepthOut(gfx::Commands* cmd, const SwizzleParams& params, Image& depth);
    void DepthIn(gfx::Commands* cmd, const SwizzleParams& params, Image& depth);
    bool MakeDepthPipelines();
    /* The channel shuffle (shuffle.comp): the target as storage (set 0), the
       depth buffer sampled (set 1). None if it did not build: shuffles are
       then drawn as they are. */
    gfx::Shader shuffle_ = nullptr;
    gfx::PipelineLayout shuffle_layout_ = nullptr;
    gfx::Pipeline shuffle_pipeline_ = nullptr;
    void MakeShufflePipeline();
    /* Shuffles one after another, alike but for their columns - a comb of
       sprites, `run` wide every `period` (Burnout 3's fog: 40, 8 wide every
       16) - wait to be one dispatch: recorded by the next anything else
       (Flush, DrawTriangles). */
    bool shuffle_pending_ = false;
    GsShuffle shuffle_wait_;
    std::int32_t shuffle_period_ = 0, shuffle_count_ = 0;
    void RecordShuffle();
    /* The PC's effects (RunEffect, effects.cpp). */
    GsEffects effects_{g_};
    /* The scene's depth GsEffects saved, as gs.frag's set 2 (soft
       particles): made again when its view changes; null for none. */
    gfx::Set scene_set_ = nullptr;
    std::uint32_t scene_made_ = 0;
    gfx::Set SceneDepthSet() {
        const gfx::View view = effects_.SceneDepth();
        if (!view) return nullptr;
        if (scene_made_ == effects_.SceneDepthMade() && scene_set_) return scene_set_;
        // (another one, not the old written over: draws before this may still be on their way with it)
        if (scene_set_) g_.AfterSubmit([this, old = scene_set_] { g_.FreeSet(pool_, old); });
        if (!(scene_set_ = g_.MakeSet(pool_, set_layout_))) return nullptr;
        const gfx::SetWrite writes[2] = {gfx::SetWrite::Sampled(0, samplers_[3], view, gfx::State::kStorage),
                                         gfx::SetWrite::Sampled(1, samplers_[3], blank_.image.words)};
        g_.WriteSet(scene_set_, writes, blank_.image.words ? 2 : 1);
        scene_made_ = effects_.SceneDepthMade();
        return scene_set_;
    }
};

void* VulkanGsRenderer::Vertices(std::uint64_t bytes, gfx::Buffer* buffer, std::uint64_t* offset) {
    // (and a mesh draw's header: read as a storage buffer)
    return RingAlloc(vertex_rings_, gfx::kUseVertices | gfx::kUseStorage | gfx::kUseIndices, bytes, buffer, offset);
}

void* VulkanGsRenderer::Staging(std::uint64_t bytes, gfx::Buffer* buffer, std::uint64_t* offset) {
    return RingAlloc(staging_rings_, gfx::kUseCopyFrom | gfx::kUseCopyTo, bytes, buffer, offset);
}

void* VulkanGsRenderer::RingAlloc(VertexRing* rings, std::uint32_t use, std::uint64_t bytes,
                                  gfx::Buffer* buffer, std::uint64_t* offset) {
    render_census::Add(use & gfx::kUseVertices ? render_census::kRingBytes : render_census::kStagingBytes, bytes);
    // The slot the commands using these are recorded into.
    VertexRing& ring = rings[g_.slot()];
    if (!ring.reset_pending) {
        ring.reset_pending = true;
        g_.AfterSubmit([&ring] {
            ring.chunk = 0;
            ring.used = 0;
            ring.reset_pending = false;
        });
    }
    const std::uint64_t aligned = (bytes + 255) & ~std::uint64_t(255);
    while (ring.chunk < ring.chunks.size() && ring.used + aligned > ring.chunks[ring.chunk].size) {
        ++ring.chunk;
        ring.used = 0;
    }
    if (ring.chunk == ring.chunks.size()) {
        VertexChunk chunk{};
        chunk.size = std::max<std::uint64_t>(std::uint64_t(8) << 20, aligned);
        if (!(chunk.buffer = Buffer(chunk.size, use, &chunk.mapped))) return nullptr;
        ring.chunks.push_back(chunk);
        ring.used = 0;
    }
    VertexChunk& chunk = ring.chunks[ring.chunk];
    *buffer = chunk.buffer;
    *offset = ring.used;
    void* at = static_cast<std::uint8_t*>(chunk.mapped) + ring.used;
    ring.used += aligned;
    return at;
}

gfx::Buffer VulkanGsRenderer::Buffer(std::uint64_t bytes, std::uint32_t use, void** mapped) {
    return g_.MakeBuffer(bytes, use, gfx::Memory::kHost, mapped);
}

bool VulkanGsRenderer::MakeImage(Image& t, std::uint32_t width, std::uint32_t height, std::uint32_t use,
                                 gfx::Format format, Fine fine, std::uint32_t levels,
                                 std::uint32_t samples) {
    // Not made, nothing of it is left (an image without its memory or its view, drawn into or read, is a device
    // lost): the caller's `t` empty again, its size too - asked again, tried again.
    auto unmade = [&] {
        DestroyImage(t);
        return false;
    };
    t.width = width;
    t.height = height;
    t.scale = std::max(1u, fine.scale);
    t.own_x = fine.x, t.own_y = fine.y;
    t.levels = std::max(1u, levels);
    t.aspects = format == kDepthFormat ? gfx::kDepth | gfx::kStencil : gfx::kColour;
    t.use = use;
    // An RGBA8 image a draw reads is read as 32-bit words as well: four
    // texels in one gather (gs.frag's Sample).
    const bool words = format == gfx::Format::kRgba8 && (use & gfx::kUseSampled);
    gfx::ImageDesc desc;
    desc.width = t.pw();
    desc.height = t.ph();
    desc.levels = t.levels;
    desc.samples = samples;
    desc.format = format;
    desc.use = use;
    desc.words = words;
    if (!NewImage(desc, &t.image)) return unmade();
    if (!(t.view = g_.MakeView(t.image, format, t.aspects, t.levels))) return unmade();
    if (use & (gfx::kUseColour | gfx::kUseDepth)) attachment_extents_[t.view] = {t.pw(), t.ph()};
    if (words && !(t.words = g_.MakeView(t.image, gfx::Format::kR32Uint, t.aspects, t.levels))) return unmade();
    if (format == kDepthFormat && (use & gfx::kUseSampled)) {
        if (!(t.depth_view = g_.MakeView(t.image, format, gfx::kDepth, 1))) return unmade();
        if (!(t.stencil_view = g_.MakeView(t.image, format, gfx::kStencil, 1))) return unmade();
    }
    return true;
}

/* MSAA: the pair's twins (made the first time: a frame buffer's - 256 x 192 GS pixels or more - with a depth
   buffer the expansion can read). */
bool VulkanGsRenderer::Twins(Image& t, Image& depth) {
    if (t.width < 256 || t.height < 192 || !depth.depth_view || t.msaa_failed || depth.msaa_failed || &t == stretched_) return false;
    auto make = [&](Image& image, gfx::Format format, std::uint32_t use) {
        if (image.msaa) return true;
        Image* twin = new Image;
        if (!MakeImage(*twin, image.width, image.height, use, format, image.fine(), 1, msaa_samples_)) {
            DestroyImage(*twin);
            delete twin;
            image.msaa_failed = true;
            static int told = 0;
            if (told++ < 3) std::fprintf(stderr, "[ps2gpu] MSAA: no %ux%u multisampled image\n", image.pw(), image.ph());
            return false;
        }
        image.msaa = twin;
        image.msaa_stale = true;
        return true;
    };
    return make(t, gfx::Format::kRgba8, gfx::kUseColour) && make(depth, kDepthFormat, gfx::kUseDepth);
}

/* The stale twins filled again from their images: a pass of their own (the images read, not resolved into),
   each sample its pixel's colour and depth; a stale depth's stencil 0 (DATE sets it again where it is used). */
void VulkanGsRenderer::ExpandTwins(gfx::Commands* cmd, Image& t, Image& depth) {
    gfx::Set& set = msaa_sets_[{t.view, depth.view}];
    if (!set) {
        set = g_.MakeSet(msaa_pool_, msaa_set_layout_);
        if (set) {
            const gfx::SetWrite writes[2] = {
                gfx::SetWrite::Sampled(0, msaa_sampler_, t.view),
                gfx::SetWrite::Sampled(1, msaa_sampler_, depth.depth_view, gfx::State::kDepthSampled)};
            g_.WriteSet(set, writes, 2);
        }
    }
    const bool colour_stale = t.msaa_stale, depth_stale = depth.msaa_stale;
    t.msaa_stale = depth.msaa_stale = false;
    if (!set) return;
    g_msaa_quiet = true;
    Transition(cmd, t, gfx::State::kSampled);
    Transition(cmd, depth, gfx::State::kDepthSampled);
    Transition(cmd, *t.msaa, gfx::State::kColourTarget);
    Transition(cmd, *depth.msaa, gfx::State::kDepthTarget);
    g_msaa_quiet = false;
    gfx::Attachment colour;
    colour.view = t.msaa->view;
    colour.load = colour_stale ? gfx::Load::kAny : gfx::Load::kKeep;
    gfx::Attachment z;
    z.view = depth.msaa->view;
    z.load = depth_stale ? gfx::Load::kClear : gfx::Load::kKeep;
    gfx::Pass pass;
    pass.area = {{0, 0}, {std::min(t.pw(), depth.pw()), std::min(t.ph(), depth.ph())}};
    pass.whole = pass.area.extent;
    pass.colour = &colour;
    pass.depth = pass.stencil = &z;
    BeginPass(cmd, pass);
    cmd->BindPipeline(gfx::Point::kGraphics, msaa_expand_[colour_stale && depth_stale ? 0 : colour_stale ? 1 : 2]);
    cmd->BindSets(gfx::Point::kGraphics, msaa_expand_layout_, 0, 1, &set);
    const gfx::Viewport viewport{0.0f, 0.0f, float(pass.area.extent.width), float(pass.area.extent.height), 0.0f, 1.0f};
    cmd->SetViewport(viewport);
    SetScissor(cmd, pass.area);
    cmd->Draw(3, 0);
    cmd->EndPass();
    g_.Mark(cmd, kProfExpand);
    ++g_msaa_expands;
    drawn_ = DrawState{};
}

/* The expansion's pipelines, for the samples now (msaa_samples_), and what they bind. */
bool VulkanGsRenderer::MakeMsaaExpand() {
    for (gfx::Pipeline& p : msaa_expand_)
        g_.Destroy(p), p = nullptr;
    if (!msaa_set_layout_) {
        const gfx::SetLayoutEntry entries[2] = {{0, gfx::Binding::kSampledImage, gfx::kFragmentStage},
                                                {1, gfx::Binding::kSampledImage, gfx::kFragmentStage}};
        const gfx::SetPoolSize size{gfx::Binding::kSampledImage, 512};
        if (!(msaa_set_layout_ = g_.MakeSetLayout(entries, 2))) return false;
        if (!(msaa_pool_ = g_.MakeSetPool(256, &size, 1, true))) return false;
        if (!(msaa_sampler_ = g_.MakeSampler(gfx::SamplerDesc{}))) return false;
        if (!(msaa_expand_layout_ = g_.MakePipelineLayout(&msaa_set_layout_, 1, nullptr, 0))) return false;
    }
    const gfx::Shader vert = g_.MakeShader(spirv_msaa_expand_vert, sizeof spirv_msaa_expand_vert);
    const gfx::Shader frag = g_.MakeShader(spirv_msaa_expand_frag, sizeof spirv_msaa_expand_frag);
    bool ok = vert && frag;
    for (int i = 0; i < 3 && ok; ++i) {
        gfx::GraphicsDesc desc;
        desc.vertex = vert;
        desc.fragment = frag;
        desc.layout = msaa_expand_layout_;
        desc.samples = msaa_samples_;
        desc.blend.channels = i == 2 ? 0u : 0xFu;
        desc.depth_test = true;
        desc.depth_write = i != 1;
        desc.depth_compare = gfx::Compare::kAlways;
        ok = (msaa_expand_[i] = g_.MakeGraphicsPipeline(desc, cache_)) != nullptr;
    }
    g_.Destroy(vert);
    g_.Destroy(frag);
    return ok;
}

/* The player's MSAA (GpuMsaa) taken, at a frame's end: the samples the device has (at most), the twins and
   multisampled pipelines of the samples before let go - the images hold the picture (each pass resolved). */
void VulkanGsRenderer::ApplyMsaa(bool starting) {
    msaa_asked_ = GpuMsaa();
    std::uint32_t want = msaa_asked_;
    if (defer_passes_) want = 1;
    const std::uint32_t can = g_.caps().samples;
    while (want > 1 && !(can & want)) want >>= 1;
    if (want == msaa_samples_) return;
    EndWorld();
    g_.Record([&](gfx::Commands* cmd) { EndPass(cmd); });
    g_.Submit();
    g_.WaitIdle();
    for (auto& [key, t] : targets_) {
        if (t.msaa) DestroyImage(*t.msaa), delete t.msaa, t.msaa = nullptr;
        t.msaa_failed = false;
    }
    for (WorldImage& w : worlds_) {
        if (w.image.msaa) DestroyImage(*w.image.msaa), delete w.image.msaa, w.image.msaa = nullptr;
        w.image.msaa_failed = false;
    }
    for (auto& [key, d] : depths_) {
        if (d.msaa) DestroyImage(*d.msaa), delete d.msaa, d.msaa = nullptr;
        d.msaa_failed = false;
    }
    for (auto& [views, set] : msaa_sets_) g_.FreeSet(msaa_pool_, set);
    msaa_sets_.clear();
    {
        std::lock_guard<std::mutex> hold(pipeline_lock_);
        for (auto it = pipelines_.begin(); it != pipelines_.end();)
            if (it->first & kMsaaKey) g_.Destroy(it->second), it = pipelines_.erase(it);
            else ++it;
        for (auto it = baked_pipelines_.begin(); it != baked_pipelines_.end();)
            if (it->first & kMsaaKey) g_.Destroy(it->second), it = baked_pipelines_.erase(it);
            else ++it;
        for (auto it = pipelines_made_.begin(); it != pipelines_made_.end();)
            if (it->first & kMsaaKey) g_.Destroy(it->second), it = pipelines_made_.erase(it);
            else ++it;
        for (auto it = pipelines_asked_.begin(); it != pipelines_asked_.end();)
            if (*it & kMsaaKey) it = pipelines_asked_.erase(it);
            else ++it;
    }
    last_pipeline_key_ = ~0u;
    last_baked_key_ = ~0ull;
    stand_ins_.clear();
    drawn_ = DrawState{};
    open_target_ = open_depth_ = nullptr;
    open_msaa_ = false;
    msaa_samples_ = want;
    if (want > 1 && !MakeMsaaExpand()) {
        std::fprintf(stderr, "[ps2gpu] MSAA: its expansion did not load - off\n");
        msaa_samples_ = 1;
    }
    if (scene_) scene_->SetSamples(msaa_samples_);       // (the new number: its passes are of these samples from now)
    std::fprintf(stderr, "[ps2gpu] MSAA: %ux\n", msaa_samples_);
    // The multisampled pipelines the last runs drew with (WarmPipelines left
    // them for their samples), asked of the workers now: not each made the
    // first time it is drawn, in the middle of the game.
    if (msaa_samples_ > 1 && async_pipelines_) {
        std::vector<std::uint32_t> keys;
        const auto ask = [&](std::uint32_t key) {
            if (!pipelines_.count(key) && pipelines_asked_.insert(key).second) keys.push_back(key);
        };
        for (std::uint32_t key : known_keys_)
            if (key & kMsaaKey) ask(key);
        std::vector<std::uint32_t> now, later;
        SortHints(&now, &later);
        for (std::uint32_t key : now) ask(key | kMsaaKey);
        FirstOfEachGroup(keys);
        if (starting && !keys.empty()) {        // (the start waits for these too: PipelineWarmProgress)
            std::lock_guard<std::mutex> hold(pipeline_lock_);
            for (std::uint32_t key : keys) g_warm_total += warm_waited_.insert(key).second;
        }
        // (before what is still to come of the start's list: those not waited for among it)
        for (auto at = keys.rbegin(); at != keys.rend(); ++at) AskWorker(*at, true);
        keys.clear();
        for (std::uint32_t key : later) ask(key | kMsaaKey);
        for (std::uint32_t key : keys) AskWorker(key, false);
    }
}


void VulkanGsRenderer::DestroyImage(Image& t) {
    if (t.msaa) {
        Image* twin = t.msaa;
        t.msaa = nullptr;
        for (auto it = msaa_sets_.begin(); it != msaa_sets_.end();)
            if (it->first.first == t.view || it->first.second == t.view) {
                g_.FreeSet(msaa_pool_, it->second);
                it = msaa_sets_.erase(it);
            } else {
                ++it;
            }
        DestroyImage(*twin);
        delete twin;
    }
    effects_.ForgetView(t.view);
    if (t.view) attachment_extents_.erase(t.view);
    g_.Destroy(t.view);
    g_.Destroy(t.words);
    g_.Destroy(t.depth_view);
    if (t.stencil_view) effects_.ForgetView(t.stencil_view);
    g_.Destroy(t.stencil_view);
    g_.Destroy(t.image);
    t = Image{};
}

/* The device's, and on a failure (the GPU's memory short) once more after
   what is spare is let go - not an image missing at once. */
bool VulkanGsRenderer::NewImage(const gfx::ImageDesc& desc, gfx::Image* image) {
    // PS2HOST_GPU_MEMORY_SHORT=n (a test): every nth image's first try taken as failed - what is spare let go.
    static const int short_every = std::getenv("PS2HOST_GPU_MEMORY_SHORT") ? std::atoi(std::getenv("PS2HOST_GPU_MEMORY_SHORT")) : 0;
    static int tries = 0;
    const bool pretend = short_every > 0 && ++tries % short_every == 0;
    // PS2HOST_GPU_MEMORY_NONE=n (a test): every nth image not made at all - what asked for it goes without.
    static const int none_every = std::getenv("PS2HOST_GPU_MEMORY_NONE") ? std::atoi(std::getenv("PS2HOST_GPU_MEMORY_NONE")) : 0;
    static int asked = 0;
    if (none_every > 0 && ++asked % none_every == 0) return false;
    if (!pretend) {
        const gfx::Made made = g_.MakeImage(desc, image);
        if (made != gfx::Made::kNoMemory) return made == gfx::Made::kYes;
    }
    FreeSpareImages();
    const gfx::Made made = g_.MakeImage(desc, image);
    if (made != gfx::Made::kNoMemory) return made == gfx::Made::kYes;
    static int told = 0;
    if (told++ < 5)
        std::fprintf(stderr, "[ps2gpu] no GPU memory for an image of %ux%u (%zu textures, %zu blocks)\n", desc.width,
                     desc.height, textures_.size(), g_.MemoryBlocks());
    return false;
}

void VulkanGsRenderer::FreeSpareImages() {
    std::size_t freed = 0;
    std::uint64_t freed_bytes = 0;
    for (auto& [size, list] : texture_pool_) {
        for (Texture& texture : list) {
            for (gfx::Set& set : texture.sets)
                if (set) g_.FreeSet(pool_, set);
            if (texture.image.storage) g_.FreeSet(texture_storage_pool_, texture.image.storage);
            texture.image.storage = nullptr;
            freed_bytes += SpareBytes(texture);
            DestroyImage(texture.image);
            ++freed;
        }
        list.clear();
    }
    pooled_textures_ -= std::min(pooled_textures_, freed);
    pooled_bytes_ -= std::min(pooled_bytes_, freed_bytes);
    const std::size_t left = g_.LetGoSpareMemory();
    std::fprintf(stderr, "[ps2gpu] the GPU's memory short: %zu spare textures let go (%zu blocks left)\n", freed, left);
}

bool VulkanGsRenderer::Init(std::string* error) {
    // Deferred passes: a tiler's (a phone's); PS2HOST_GPU_DEFER_PASSES=1 or 0 decides.
    if (const char* defer = std::getenv("PS2HOST_GPU_DEFER_PASSES")) defer_passes_ = defer[0] == '1';
#ifdef __ANDROID__
    else defer_passes_ = true;
#endif
    OpenPipelineCache();
    auto module = [&](const std::uint32_t* code, std::size_t bytes) { return g_.MakeShader(code, bytes); };
    vert_ = module(spirv_gs_vert, sizeof spirv_gs_vert);
    // The native meshes: the guard band culled by cull distances, or (a device without them: MoltenVK's) clipped by
    // clip distances - the same triangles (gs_mesh.vert's GUARD_CLIP). PS2HOST_MESH_GUARD=clip: the second (a test).
    static const bool guard_clip = std::getenv("PS2HOST_MESH_GUARD") && std::string(std::getenv("PS2HOST_MESH_GUARD")) == "clip";
    // PS2HOST_MESH_GENERATED=1 (a test; room or chars: the one): the room's and the characters' rigid GS values by
    // the functions engine/tools/vutrans derived from their microcode (gs_mesh.vert's and gs_mesh_chars.vert's
    // GENERATED, shaders/generated/) in place of the hand-written arithmetic - the plain draws (the enhanced ones as
    // ever).
    static const std::string generated_which = std::getenv("PS2HOST_MESH_GENERATED") ? std::getenv("PS2HOST_MESH_GENERATED") : "";
    static const bool generated = generated_which == "1" || generated_which == "room";
    static const bool generated_chars = generated_which == "1" || generated_which == "chars";
    // (rw: RenderWare's - the instanced strips', the world's and the cars' values, gs_mesh_rw.vert's GENERATED)
    static const bool generated_rw = generated_which == "1" || generated_which == "rw";
    if ((!g_.caps().cull_distance || guard_clip) && g_.caps().clip_distance) {
        mesh_vert_ = generated ? module(spirv_gs_mesh_gen_clip_vert, sizeof spirv_gs_mesh_gen_clip_vert)
                               : module(spirv_gs_mesh_clip_vert, sizeof spirv_gs_mesh_clip_vert);
        mesh_chars_vert_ = generated_chars ? module(spirv_gs_mesh_chars_gen_vert, sizeof spirv_gs_mesh_chars_gen_vert)
                                           : module(spirv_gs_mesh_chars_vert, sizeof spirv_gs_mesh_chars_vert);
        // (RenderWare's: no cull distances of its own; the twin of Direct3D 11's, made without fused multiply-adds)
        mesh_rw_vert_ = generated_rw ? module(spirv_gs_mesh_rw_gen_nofma_vert, sizeof spirv_gs_mesh_rw_gen_nofma_vert)
                                     : module(spirv_gs_mesh_rw_nofma_vert, sizeof spirv_gs_mesh_rw_nofma_vert);
        mesh_enh_vert_ = module(spirv_gs_mesh_enh_vert, sizeof spirv_gs_mesh_enh_vert);
        mesh_chars_enh_vert_ = module(spirv_gs_mesh_chars_enh_vert, sizeof spirv_gs_mesh_chars_enh_vert);
        frag_lit_ = g_.caps().dual_source ? module(spirv_gs_frag_lit, sizeof spirv_gs_frag_lit)
                                   : module(spirv_gs_frag_single_lit, sizeof spirv_gs_frag_single_lit);
        frag_blend_lit_ = module(spirv_gs_frag_blend_lit, sizeof spirv_gs_frag_blend_lit);
        std::fprintf(stderr, "[gpu] native meshes: the guard band by clip distances (%s)\n",
                     g_.caps().cull_distance ? "PS2HOST_MESH_GUARD" : "no cull distances");
    } else if (g_.caps().cull_distance && std::getenv("PS2HOST_MESH_NO_FMA")) {
        // (a test: the rounding made without fused multiply-adds, as Direct3D 11's shaders make it - gs_mesh_common's
        // NO_FMA - the plain draws)
        mesh_vert_ = generated ? module(spirv_gs_mesh_gen_nofma_vert, sizeof spirv_gs_mesh_gen_nofma_vert)
                               : module(spirv_gs_mesh_nofma_vert, sizeof spirv_gs_mesh_nofma_vert);
        mesh_chars_vert_ = generated_chars ? module(spirv_gs_mesh_chars_gen_nofma_vert, sizeof spirv_gs_mesh_chars_gen_nofma_vert)
                                           : module(spirv_gs_mesh_chars_nofma_vert, sizeof spirv_gs_mesh_chars_nofma_vert);
        mesh_rw_vert_ = generated_rw ? module(spirv_gs_mesh_rw_gen_nofma_vert, sizeof spirv_gs_mesh_rw_gen_nofma_vert)
                                     : module(spirv_gs_mesh_rw_nofma_vert, sizeof spirv_gs_mesh_rw_nofma_vert);
        std::fprintf(stderr, "[gpu] native meshes: the rounding without fused multiply-adds (PS2HOST_MESH_NO_FMA)\n");
    } else if (g_.caps().cull_distance) {
        mesh_vert_ = generated ? module(spirv_gs_mesh_gen_vert, sizeof spirv_gs_mesh_gen_vert)
                               : module(spirv_gs_mesh_vert, sizeof spirv_gs_mesh_vert);
        mesh_chars_vert_ = generated_chars ? module(spirv_gs_mesh_chars_gen_vert, sizeof spirv_gs_mesh_chars_gen_vert)
                                           : module(spirv_gs_mesh_chars_vert, sizeof spirv_gs_mesh_chars_vert);
        mesh_rw_vert_ = generated_rw ? module(spirv_gs_mesh_rw_gen_vert, sizeof spirv_gs_mesh_rw_gen_vert)
                                     : module(spirv_gs_mesh_rw_vert, sizeof spirv_gs_mesh_rw_vert);
        if (g_.caps().clip_distance) {
            mesh_enh_vert_ = module(spirv_gs_mesh_enh_vert, sizeof spirv_gs_mesh_enh_vert);
            mesh_chars_enh_vert_ = module(spirv_gs_mesh_chars_enh_vert, sizeof spirv_gs_mesh_chars_enh_vert);
            frag_lit_ = g_.caps().dual_source ? module(spirv_gs_frag_lit, sizeof spirv_gs_frag_lit)
                                       : module(spirv_gs_frag_single_lit, sizeof spirv_gs_frag_single_lit);
            frag_blend_lit_ = module(spirv_gs_frag_blend_lit, sizeof spirv_gs_frag_blend_lit);
        }
    } else if (!g_.caps().copies_host_memory) {      // (not Direct3D 11's)
        // (Arm's Mali: neither. The plain draws by the vertices themselves; the enhanced ones are the own renderer's there.)
        mesh_vert_ = module(spirv_gs_mesh_none_vert, sizeof spirv_gs_mesh_none_vert);
        mesh_chars_vert_ = module(spirv_gs_mesh_chars_vert, sizeof spirv_gs_mesh_chars_vert);
        mesh_rw_vert_ = module(spirv_gs_mesh_rw_vert, sizeof spirv_gs_mesh_rw_vert);
        std::fprintf(stderr, "[gpu] native meshes: the guard band by the vertices (neither cull nor clip distances)\n");
    }
    if (generated || generated_chars)
        std::fprintf(stderr, "[gpu] native meshes: %s values by the generated functions (PS2HOST_MESH_GENERATED)\n",
                     generated && generated_chars ? "the room's and the characters' rigid" : generated ? "the room's" : "the characters' rigid");
    if (generated_rw)
        std::fprintf(stderr, "[gpu] native meshes: RenderWare's instanced strips', world's and cars' values by the generated "
                             "functions (PS2HOST_MESH_GENERATED)\n");
    frag_ = g_.caps().dual_source ? module(spirv_gs_frag, sizeof spirv_gs_frag)
                           : module(spirv_gs_frag_single, sizeof spirv_gs_frag_single);
    g_dual_source_blend = g_.caps().dual_source;
    g_masks_in_shader = !g_.caps().logic_op || std::getenv("PS2HOST_GPU_NO_LOGIC_OP") != nullptr;
    frag_blend_ = module(spirv_gs_frag_blend, sizeof spirv_gs_frag_blend);
    if (!vert_ || !frag_ || !frag_blend_) {
        if (error) *error = "the GS shaders did not load";
        return false;
    }
    // The image a draw reads, and the same as 32-bit words (an image that
    // has none: the blank texture's).
    const gfx::SetLayoutEntry entries[2] = {{0, gfx::Binding::kSampledImage, gfx::kFragmentStage},
                                            {1, gfx::Binding::kSampledImage, gfx::kFragmentStage}};
    set_layout_ = g_.MakeSetLayout(entries, 2);
    const gfx::SetLayoutEntry clut_entry{0, gfx::Binding::kStorageBuffer, gfx::kFragmentStage};
    clut_set_layout_ = g_.MakeSetLayout(&clut_entry, 1);
    const gfx::SetPoolSize sizes[2] = {{gfx::Binding::kSampledImage, 2 * 8192}, {gfx::Binding::kStorageBuffer, 4}};
    pool_ = g_.MakeSetPool(8192 + 4, sizes, 2, true);
    for (int i = 0; i < 8; ++i) {
        gfx::SamplerDesc desc;
        desc.linear = (i & 4) != 0;
        desc.clamp_x = (i & 2) != 0;
        desc.clamp_y = (i & 1) != 0;
        samplers_[i] = g_.MakeSampler(desc);
    }
    for (int i = 0; i < 20; ++i) {              // ReplacementSampler's
        const int clamps = i / 5, taps = 1 << (i % 5);
        gfx::SamplerDesc desc;
        desc.linear = desc.linear_levels = true;
        desc.clamp_x = (clamps & 2) != 0;
        desc.clamp_y = (clamps & 1) != 0;
        desc.last_level = 16.0f;
        desc.anisotropy = float(taps);
        samplers_[8 + i] = g_.MakeSampler(desc);
    }
    // Set 2: the target's copy that blending in the shader reads (a texture's
    // layout, so a target's sampled set binds there too).
    // Set 3: a native mesh draw's mesh and header (gs_mesh.vert).
    // (the header: an enhanced draw's lights, per pixel)
    const gfx::SetLayoutEntry mesh_entries[2] = {
        {0, gfx::Binding::kStorageBuffer, gfx::kVertexStage},
        {1, gfx::Binding::kStorageBufferDynamic, gfx::kVertexStage | gfx::kFragmentStage}};
    mesh_set_layout_ = g_.MakeSetLayout(mesh_entries, 2);
    if (mesh_vert_) mesh_pool_ = MeshPool(true);
    const gfx::SetLayout set_layouts[4] = {set_layout_, clut_set_layout_, set_layout_, mesh_set_layout_};
    const gfx::PushRange push[2] = {{gfx::kVertexStage, 0, 12},
                                    {gfx::kFragmentStage, kFragmentOffset, sizeof(FragmentParams)}};
    layout_ = g_.MakePipelineLayout(set_layouts, 4, push, 2);
    // The last runs' pipelines asked of the workers first: made while this
    // thread makes the rest below, not after them.
    WarmPipelines();
    const auto init_began = std::chrono::steady_clock::now();
    static const bool init_log = std::getenv("PS2HOST_PIPELINE_LOG") != nullptr;
    auto init_step = [&](const char* what) {
        if (init_log)
            std::fprintf(stderr, "[gpu] start: %s after %.0f ms\n", what,
                         std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - init_began).count());
    };
    if (!(g_.caps().states_in_pipelines ? BakedPipelineFor(kFirstKey, 0) : PipelineFor(kFirstKey)) || (init_step("the first pipeline"), !MakeDatePipeline())) {
        if (error) *error = "the GS's pipelines were not made";
        return false;
    }
    // PS2HOST_MESH_PIPELINE_TEST=1: a native mesh draw's pipeline made once (gs_mesh.vert with the layout), said.
    if (std::getenv("PS2HOST_MESH_PIPELINE_TEST")) {
        const gfx::Pipeline mesh = MakePipeline(kMeshVertices);
        std::fprintf(stderr, "[gpu] a mesh draw's pipeline: %s\n",
                     !mesh_vert_ ? "no shaderCullDistance" : mesh ? "made" : "not made");
        g_.Destroy(mesh);
    }
    const std::uint32_t white = 0xFFFFFFFFu;
    if (!MakeImage(blank_.image, 1, 1, gfx::kUseSampled | gfx::kUseCopyTo)) {
        if (error) *error = "no image for the blank texture";
        return false;
    }
    Fill(blank_, &white);
    g_.end_pass = [this](gfx::Commands* cmd) { EndPass(cmd); };
    init_step("DATE's");
    if (!InitMemory(error)) return false;
    init_step("the memory's (compute)");
    if (GpuMsaa() > 1) ApplyMsaa(true);         // (the player's already: before the first picture)
    return true;
}

bool VulkanGsRenderer::InitMemory(std::string* error) {
    const std::uint32_t use = gfx::kUseStorage | gfx::kUseCopyFrom | gfx::kUseCopyTo;
    gsmem_ = g_.MakeBuffer(kLocalMemory, use, gfx::Memory::kGpu);
    linear_ = g_.MakeBuffer(kLinear, use, gfx::Memory::kGpu);
    clut_ = g_.MakeBuffer(1024, use, gfx::Memory::kGpu);
    tables_ = g_.MakeBuffer(4096, use, gfx::Memory::kGpu);
    if (!gsmem_ || !linear_ || !clut_ || !tables_) {
        if (error) *error = "no GPU memory for GS local memory";
        return false;
    }
    {
        if (!(clut_set_ = g_.MakeSet(pool_, clut_set_layout_))) {
            if (error) *error = "no descriptor set for the CLUT";
            return false;
        }
        const gfx::SetWrite write = gfx::SetWrite::Data(0, clut_);
        g_.WriteSet(clut_set_, &write, 1);
    }
    swizzle_ = g_.MakeShader(spirv_swizzle_comp, sizeof spirv_swizzle_comp);
    gfx::SetLayoutEntry entries[4];                 // (3: decode.comp's tables)
    for (std::uint32_t i = 0; i < 4; ++i)
        entries[i] = {i, gfx::Binding::kStorageBuffer, gfx::kComputeStage | gfx::kFragmentStage};
    swizzle_set_layout_ = g_.MakeSetLayout(entries, 4);
    const gfx::SetPoolSize size{gfx::Binding::kStorageBuffer, 4};
    swizzle_pool_ = g_.MakeSetPool(1, &size, 1, false);
    if (!(swizzle_set_ = g_.MakeSet(swizzle_pool_, swizzle_set_layout_))) {
        if (error) *error = "no descriptor set for GS local memory";
        return false;
    }
    const gfx::SetWrite writes[4] = {gfx::SetWrite::Data(0, gsmem_), gfx::SetWrite::Data(1, linear_),
                                     gfx::SetWrite::Data(2, clut_), gfx::SetWrite::Data(3, tables_)};
    g_.WriteSet(swizzle_set_, writes, 4);
    const gfx::PushRange push{gfx::kComputeStage, 0, std::uint32_t(std::max(sizeof(SwizzleParams), sizeof(DecodeParams)))};
    swizzle_layout_ = g_.MakePipelineLayout(&swizzle_set_layout_, 1, &push, 1);
    if (!(swizzle_pipeline_ = g_.MakeComputePipeline(swizzle_, swizzle_layout_, cache_))) {
        if (error) *error = "the swizzle shader did not load";
        return false;
    }
    {
        // The swizzle on a target's image: set 1 the image.
        swizzle_image_ = g_.MakeShader(spirv_swizzle_image_comp, sizeof spirv_swizzle_image_comp);
        const gfx::SetLayoutEntry image_entry{0, gfx::Binding::kStorageImage, gfx::kComputeStage};
        image_set_layout_ = g_.MakeSetLayout(&image_entry, 1);
        const gfx::SetPoolSize image_size{gfx::Binding::kStorageImage, 1024};
        storage_pool_ = g_.MakeSetPool(1024, &image_size, 1, true);
        const gfx::SetLayout layouts[2] = {swizzle_set_layout_, image_set_layout_};
        swizzle_image_layout_ = g_.MakePipelineLayout(layouts, 2, &push, 1);
        if (!(swizzle_image_pipeline_ = g_.MakeComputePipeline(swizzle_image_, swizzle_image_layout_, cache_))) {
            if (error) *error = "the swizzle shader (images) did not load";
            return false;
        }
        // The common colour transfers (CT32, CT24, CT16, CT16S; each way; at
        // 1x-4x) made at start as pipelines of their own, the format,
        // direction and scale constants (swizzle.comp's specialisation) so
        // the driver drops the branches the rest take. One that fails to
        // build leaves that transfer to the general pipeline.
        // Side by side: an integrated GPU's cold driver takes a tenth of a second for each.
        std::atomic<std::uint32_t> next{0};
        const auto make = [&] {
            for (std::uint32_t i; (i = next.fetch_add(1)) < 32;) {
                const std::uint32_t f = i & 3, direction = i >> 2 & 1, scale = (i >> 3) + 1;
                const std::uint32_t values[] = {kSpecialisedFormats[f], direction, scale, 0};
                swizzle_image_specialised_[f][direction][scale - 1] =
                    g_.MakeComputePipeline(swizzle_image_, swizzle_image_layout_, cache_, values, 4);
            }
        };
        std::vector<std::thread> makers(std::clamp(std::thread::hardware_concurrency() / 2, 1u, 8u) - 1);
        for (std::thread& maker : makers) maker = std::thread(make);
        make();
        for (std::thread& maker : makers) maker.join();
    }
    if (!MakeDepthPipelines()) {
        if (error) *error = "the depth buffer shaders did not load";
        return false;
    }
    MakeShufflePipeline();
    effects_.Init(cache_);
    {
        patch_ = g_.MakeShader(spirv_patch_comp, sizeof spirv_patch_comp);
        const gfx::PushRange words{gfx::kComputeStage, 0, 128};
        patch_layout_ = g_.MakePipelineLayout(&swizzle_set_layout_, 1, &words, 1);
        if (!(patch_pipeline_ = g_.MakeComputePipeline(patch_, patch_layout_, cache_))) {
            if (error) *error = "the memory patch shader did not load";
            return false;
        }
    }
    decode_ = g_.MakeShader(spirv_decode_comp, sizeof spirv_decode_comp);
    if (!(decode_pipeline_ = g_.MakeComputePipeline(decode_, swizzle_layout_, cache_))) {
        if (error) *error = "the texture decode shader did not load";
        return false;
    }
    if (swizzle_image_layout_) {
        decode_image_ = g_.MakeShader(spirv_decode_image_comp, sizeof spirv_decode_image_comp);
        decode_image_pipeline_ = g_.MakeComputePipeline(decode_image_, swizzle_image_layout_, cache_);
        mipgen_ = g_.MakeShader(spirv_mipgen_comp, sizeof spirv_mipgen_comp);
        mipgen_pipeline_ = g_.MakeComputePipeline(mipgen_, swizzle_image_layout_, cache_);
        // A set for every texture there may be: the bridge's cache, the pool of
        // spare images, and room.
        const gfx::SetPoolSize size{gfx::Binding::kStorageImage, 8192};
        if (!(texture_storage_pool_ = g_.MakeSetPool(8192, &size, 1, true))) {
            g_.Destroy(decode_image_pipeline_);
            decode_image_pipeline_ = nullptr;
        }
    }
    // Local memory starts as zeros, the CPU's copy too; decode.comp's
    // tables copied to their buffer (mode 2), once.
    g_.Record([&](gfx::Commands* cmd) {
        cmd->FillBuffer(gsmem_, 0, kLocalMemory, 0);
        DecodeParams params{};
        params.mode = 2;
        cmd->BindPipeline(gfx::Point::kCompute, decode_pipeline_);
        cmd->BindSets(gfx::Point::kCompute, swizzle_layout_, 0, 1, &swizzle_set_);
        cmd->Push(swizzle_layout_, gfx::kComputeStage, 0, sizeof params, &params);
        cmd->Dispatch(768 / 8, 1, 1);
        MemoryBarrier(cmd);
    });
    return true;
}

void VulkanGsRenderer::MakeShufflePipeline() {
    if (!(shuffle_ = g_.MakeShader(spirv_shuffle_comp, sizeof spirv_shuffle_comp))) return;
    const gfx::SetLayout layouts[2] = {image_set_layout_, depth_set_layout_};
    const gfx::PushRange push{gfx::kComputeStage, 0, sizeof(ShuffleParams)};
    if (!(shuffle_layout_ = g_.MakePipelineLayout(layouts, 2, &push, 1))) return;
    shuffle_pipeline_ = g_.MakeComputePipeline(shuffle_, shuffle_layout_, cache_);
}

bool VulkanGsRenderer::MakeDepthPipelines() {
    swizzle_depth_ = g_.MakeShader(spirv_swizzle_depth_comp, sizeof spirv_swizzle_depth_comp);
    depth_load_vert_ = g_.MakeShader(spirv_date_vert, sizeof spirv_date_vert);
    depth_load_frag_ = g_.MakeShader(spirv_depth_load_frag, sizeof spirv_depth_load_frag);
    if (!swizzle_depth_ || !depth_load_vert_ || !depth_load_frag_) return false;
    // To memory: the swizzle with the depth buffer sampled as set 1.
    const gfx::SetLayoutEntry entry{0, gfx::Binding::kSampledImage, gfx::kComputeStage};
    if (!(depth_set_layout_ = g_.MakeSetLayout(&entry, 1))) return false;
    const gfx::PushRange push{gfx::kComputeStage, 0, std::uint32_t(std::max(sizeof(SwizzleParams), sizeof(DecodeParams)))};
    const gfx::SetLayout layouts[2] = {swizzle_set_layout_, depth_set_layout_};
    if (!(swizzle_depth_layout_ = g_.MakePipelineLayout(layouts, 2, &push, 1))) return false;
    if (!(swizzle_depth_pipeline_ = g_.MakeComputePipeline(swizzle_depth_, swizzle_depth_layout_, cache_))) return false;
    // Back: drawn, Z from memory as the depth, every pixel (ALWAYS) - the
    // stencil as it was.
    const gfx::PushRange fragment_push{gfx::kFragmentStage, 0, sizeof(SwizzleParams)};
    if (!(depth_load_layout_ = g_.MakePipelineLayout(&swizzle_set_layout_, 1, &fragment_push, 1))) return false;
    gfx::GraphicsDesc desc;
    desc.vertex = depth_load_vert_;
    desc.fragment = depth_load_frag_;
    desc.layout = depth_load_layout_;
    desc.colour = false;
    desc.depth_test = desc.depth_write = true;
    desc.depth_compare = gfx::Compare::kAlways;
    return (depth_load_pipeline_ = g_.MakeGraphicsPipeline(desc, cache_)) != nullptr;
}

gfx::Extent VulkanGsRenderer::AttachmentsExtent(const gfx::Pass& pass) const {
    gfx::Extent most{UINT32_MAX, UINT32_MAX};
    auto take = [&](gfx::View view) {
        if (!view) return;
        auto found = attachment_extents_.find(view);
        // (a view not MakeImage's: none is drawn into - nothing of it known, nothing drawn)
        const gfx::Extent extent = found != attachment_extents_.end() ? found->second : gfx::Extent{0, 0};
        most.width = std::min(most.width, extent.width);
        most.height = std::min(most.height, extent.height);
    };
    for (const gfx::Attachment* a : {pass.colour, pass.depth, pass.stencil}) {
        if (!a) continue;
        take(a->view);
        take(a->resolve);
    }
    if (most.width == UINT32_MAX) most = {0, 0};       // (no attachment at all)
    return most;
}

gfx::Rect VulkanGsRenderer::Within(const gfx::Pass& pass) const {
    const gfx::Extent most = AttachmentsExtent(pass);
    const gfx::Rect cut = Clip(pass.area, gfx::Rect{{0, 0}, most});
    if (std::memcmp(&cut, &pass.area, sizeof cut) != 0) {
        ++g_area_cuts;
        static int told = 0;
        if (told++ < 8)
            std::fprintf(stderr,
                         "[ps2gpu] a pass's area cut to its attachments': %ux%u at %d,%d asked, the smallest "
                         "attachment %ux%u (%u colour, depth %s)\n",
                         pass.area.extent.width, pass.area.extent.height, pass.area.offset.x, pass.area.offset.y,
                         most.width, most.height, pass.colour ? 1u : 0u, pass.depth ? "yes" : "no");
    }
    return cut;
}

void VulkanGsRenderer::BeginPass(gfx::Commands* cmd, gfx::Pass pass) {
    const gfx::Rect asked = pass.area;
    pass_limit_ = pass.area = Within(pass);
    // (a pass has an area: one with nothing left of it a pixel's, in which no scissor lets a draw - pass_limit_)
    const gfx::Extent most = AttachmentsExtent(pass);
    if (!pass.area.extent.width || !pass.area.extent.height) {
        if (!most.width || !most.height) {
            // (an attachment unknown or without a pixel: no pass can be begun on it - and one must be, for what
            // follows ends it. None is made so: told, each time.)
            std::fprintf(stderr, "[ps2gpu] a pass on an attachment not made: begun as asked\n");
            pass.area = asked;
        } else {
            pass.area = {{0, 0}, {1, 1}};
        }
    }
    if (most.width && most.height) {
        pass.whole.width = std::min(pass.whole.width, most.width);
        pass.whole.height = std::min(pass.whole.height, most.height);
    }
    cmd->BeginPass(pass);
}

gfx::Set VulkanGsRenderer::DepthSampledSet(Image& image) {
    if (image.depth_sampled) return image.depth_sampled;
    if (!image.depth_view) return nullptr;       // (no image made: no set of nothing)
    if (!(image.depth_sampled = g_.MakeSet(pool_, depth_set_layout_))) return nullptr;
    const gfx::SetWrite write = gfx::SetWrite::Sampled(0, samplers_[3], image.depth_view, gfx::State::kDepthSampled);
    g_.WriteSet(image.depth_sampled, &write, 1);
    return image.depth_sampled;
}

void VulkanGsRenderer::DepthOut(gfx::Commands* cmd, const SwizzleParams& params, Image& d) {
    drawn_ = DrawState{};
    Transition(cmd, d, gfx::State::kDepthSampled, gfx::kComputeStage);
    const gfx::Set sets[2] = {swizzle_set_, DepthSampledSet(d)};
    if (!sets[0] || !sets[1]) return;      // (no set to be had: nothing bound in its place)
    cmd->BindPipeline(gfx::Point::kCompute, swizzle_depth_pipeline_);
    cmd->BindSets(gfx::Point::kCompute, swizzle_depth_layout_, 0, 2, sets);
    cmd->Push(swizzle_depth_layout_, gfx::kComputeStage, 0, sizeof params, &params);
    ++g_dispatches;
    cmd->Dispatch((params.cols - params.col0 + 7) / 8, (params.rows + 7) / 8, 1);
    g_.Mark(cmd, kProfSwizzle);
}

void VulkanGsRenderer::DepthIn(gfx::Commands* cmd, const SwizzleParams& params, Image& d) {
    drawn_ = DrawState{};
    d.msaa_stale = true;
    Transition(cmd, d, gfx::State::kDepthTarget);
    gfx::Attachment z;
    z.view = d.view;
    gfx::Pass pass;
    pass.area = {{0, 0}, {d.pw(), d.ph()}};
    pass.whole = pass.area.extent;
    pass.depth = pass.stencil = &z;
    BeginPass(cmd, pass);
    cmd->BindPipeline(gfx::Point::kGraphics, depth_load_pipeline_);
    cmd->BindSets(gfx::Point::kGraphics, depth_load_layout_, 0, 1, &swizzle_set_);
    cmd->Push(depth_load_layout_, gfx::kFragmentStage, 0, sizeof params, &params);
    const gfx::Viewport vp{0, 0, float(d.pw()), float(d.ph()), 0, 1};
    cmd->SetViewport(vp);
    const std::uint32_t k = d.scale;
    const std::uint32_t y0 = std::min(params.row0, d.height) * k;
    const std::uint32_t y1 = std::min(params.row0 + params.rows, d.height) * k;
    const gfx::Rect sc{{0, std::int32_t(y0)}, {std::min(params.cols, d.width) * k, y1 - std::min(y0, y1)}};
    SetScissor(cmd, sc);
    cmd->Draw(3, 0);
    cmd->EndPass();
    g_.Mark(cmd, kProfSwizzle);
}

gfx::Set VulkanGsRenderer::StorageSet(Image& image) {
    if (image.storage) return image.storage;
    if (!image.view) return nullptr;             // (no image made: no set of nothing)
    if (!(image.storage = g_.MakeSet(storage_pool_, image_set_layout_))) return nullptr;
    const gfx::SetWrite write = gfx::SetWrite::Storage(0, image.view);
    g_.WriteSet(image.storage, &write, 1);
    return image.storage;
}

/* A texture's image as the decode's storage image (TextureFromMemory). */
gfx::Set VulkanGsRenderer::TextureStorageSet(Image& image) {
    if (image.storage) return image.storage;
    if (!image.view) return nullptr;             // (no image made: no set of nothing)
    if (!(image.storage = g_.MakeSet(texture_storage_pool_, image_set_layout_))) return nullptr;
    const gfx::SetWrite write = gfx::SetWrite::Storage(0, image.view);
    g_.WriteSet(image.storage, &write, 1);
    return image.storage;
}

/* The swizzle on a colour target's image itself (GENERAL, as storage). */
void VulkanGsRenderer::SwizzleImage(gfx::Commands* cmd, const SwizzleParams& params, Image& image) {
    drawn_ = DrawState{};
    Transition(cmd, image, gfx::State::kStorage);
    const gfx::Set sets[2] = {swizzle_set_, StorageSet(image)};
    if (!sets[0] || !sets[1]) return;      // (no set to be had: nothing bound in its place)
    gfx::Pipeline pipeline = swizzle_image_pipeline_;
    if (params.depth == 0 && params.to_memory <= 1 && params.scale >= 1 && params.scale <= 4 && image.own_x <= 0)
        for (std::uint32_t f = 0; f < 4; ++f)
            if (params.psm == kSpecialisedFormats[f] && swizzle_image_specialised_[f][params.to_memory][params.scale - 1])
                pipeline = swizzle_image_specialised_[f][params.to_memory][params.scale - 1];
    cmd->BindPipeline(gfx::Point::kCompute, pipeline);
    cmd->BindSets(gfx::Point::kCompute, swizzle_image_layout_, 0, 2, sets);
    SwizzleParams with = params;
    with.own_x = image.own_x, with.own_y = image.own_y;
    cmd->Push(swizzle_image_layout_, gfx::kComputeStage, 0, sizeof with, &with);
    ++g_dispatches;
    cmd->Dispatch((params.cols - params.col0 + 7) / 8, (params.rows + 7) / 8, 1);
    g_.Mark(cmd, kProfSwizzle);
}

void VulkanGsRenderer::MemoryWrite(std::uint32_t begin, std::uint32_t end, const std::uint8_t* bytes) {
    // (Within local memory only: a copy past the buffer's end is the GPU's memory beside it.)
    end = std::min<std::uint32_t>(end, std::uint32_t(kLocalMemory / 256));
    if (end <= begin) return;
    Flush();
    const std::uint64_t size = std::uint64_t(end - begin) * 256;
    gfx::Buffer buffer = nullptr;
    std::uint64_t offset = 0;
    void* mapped = Staging(size, &buffer, &offset);
    if (!mapped) return;
    std::memcpy(mapped, bytes, std::size_t(size));
    // (Local memory: read by decodes, swizzles and reloads, never by a draw.)
    RecordBeside(nullptr, false, [&](gfx::Commands* cmd) {
        MemoryBarrier(cmd);
        cmd->CopyBuffer(buffer, offset, gsmem_, std::uint64_t(begin) * 256, size);
        g_.Mark(cmd, kProfMemory);
        MemoryBarrier(cmd);
    });
}

void VulkanGsRenderer::MemoryPatch(const std::uint32_t* words, std::size_t count) {
    if (!count || !patch_pipeline_) return;
    Flush();
    // (Vulkan: what is pushed by one layout leaves the others' undefined - the target's size, the next draw's, pushed
    // again. An integrated GPU's draw after it went elsewhere.)
    drawn_.size[0] = -1;
    g_.Record([&](gfx::Commands* cmd) {
        MemoryBarrier(cmd);
        cmd->BindPipeline(gfx::Point::kCompute, patch_pipeline_);
        cmd->BindSets(gfx::Point::kCompute, patch_layout_, 0, 1, &swizzle_set_);
        for (std::size_t i = 0; i < count; i += 8) {
            std::uint32_t push[32] = {};
            for (std::size_t k = 0; k < 8 && i + k < count; ++k) {
                if (words[3 * (i + k) + 0] >= kLocalMemory / 4) continue;       // (past local memory: no word)
                push[4 * k + 0] = words[3 * (i + k) + 0];
                push[4 * k + 1] = words[3 * (i + k) + 1];
                push[4 * k + 2] = words[3 * (i + k) + 2];
            }
            cmd->Push(patch_layout_, gfx::kComputeStage, 0, sizeof push, push);
            ++g_dispatches;
            cmd->Dispatch(1, 1, 1);
        }
        g_.Mark(cmd, kProfMemory);
        MemoryBarrier(cmd);
    });
}

void VulkanGsRenderer::MemoryRead(std::uint32_t begin, std::uint32_t end, std::uint8_t* bytes) {
    if (end > kLocalMemory / 256) {     // (past local memory: nothing there, read as zero)
        const std::uint32_t last = std::uint32_t(kLocalMemory / 256), from = std::max(begin, last);
        std::memset(bytes + std::size_t(from - begin) * 256, 0, std::size_t(end - from) * 256);
        end = last;
    }
    if (end <= begin) return;
    Flush();
    const std::uint64_t size = std::uint64_t(end - begin) * 256;
    void* mapped = nullptr;
    const gfx::Buffer buffer = Buffer(size, gfx::kUseCopyTo, &mapped);
    if (!buffer) return;
    g_.Run([&](gfx::Commands* cmd) {
        MemoryBarrier(cmd);
        cmd->CopyBuffer(gsmem_, std::uint64_t(begin) * 256, buffer, 0, size);
        g_.Mark(cmd, kProfMemory);
        MemoryBarrier(cmd);
    }, "a memory read-back");
    std::memcpy(bytes, mapped, std::size_t(size));
    g_.Destroy(buffer);
}

bool VulkanGsRenderer::TargetToMemory(std::uint32_t fbp, std::uint32_t fbw, std::uint32_t psm, std::uint32_t cols,
                                      std::uint32_t rows, std::uint32_t first_row, std::uint32_t first_col) {
    // The batch pending first: a target it draws into for the first time is
    // made as it goes (and the answer is the same however far behind a
    // threaded caller's queue is - MakeThreadedGsRenderer).
    Flush();
    auto found = targets_.find(Key{fbp, fbw, psm});
    if (found == targets_.end()) return false;
    Image& t = found->second;
    cols = std::min(cols, t.width);
    rows = std::min(rows, t.height);
    if (first_row >= rows) return true;
    rows -= first_row;
    if (first_col >= cols) return true;
    g_.Record([&](gfx::Commands* cmd) {
        SwizzleParams params{fbp * 32, fbw, psm, cols, rows, t.pw(), 1, 0, first_row, t.scale};
        params.col0 = first_col;
        SwizzleImage(cmd, params, t);
        MemoryBarrier(cmd);
    });
    return true;
}

void VulkanGsRenderer::TargetFromMemory(std::uint32_t fbp, std::uint32_t fbw, std::uint32_t psm,
                                        std::uint32_t width, std::uint32_t height) {
    Flush();
    GsDrawState state;
    state.fbp = fbp;
    state.fbw = fbw;
    state.psm = psm;
    state.width = width;
    state.height = height;
    const bool existed = targets_.count(Key{fbp, fbw, psm}) != 0;
    Image* t = TargetFor(state);
    if (!t) return;
    SwizzleParams params{fbp * 32, fbw, psm, t->width, t->height, t->pw(), 0, 0, 0, t->scale};
    params.keep_colour = existed && keep_colour_ && t->scale > 1;
    g_.Record([&](gfx::Commands* cmd) {
        MemoryBarrier(cmd);
        SwizzleImage(cmd, params, *t);
        MemoryBarrier(cmd);
    });
}

bool VulkanGsRenderer::DepthToMemory(std::uint32_t zbp, std::uint32_t width, std::uint32_t height, std::uint32_t fbw,
                                     std::uint32_t zpsm, std::uint32_t cols, std::uint32_t rows,
                                     std::uint32_t first_row, std::uint32_t first_col) {
    Flush();                        // (as TargetToMemory)
    auto found = depths_.find(Key{zbp, width, height});
    if (found == depths_.end()) return false;
    Image& d = found->second;
    cols = std::min(cols, d.width);
    rows = std::min(rows, d.height);
    if (first_row >= rows) return true;
    rows -= first_row;
    if (first_col >= cols) return true;
    g_.Record([&](gfx::Commands* cmd) {
        SwizzleParams params{zbp * 32, fbw, zpsm, cols, rows, d.pw(), 1, 1, first_row, d.scale};
        params.col0 = first_col;
        DepthOut(cmd, params, d);
        MemoryBarrier(cmd);
    });
    return true;
}

void VulkanGsRenderer::ChannelShuffle(const GsShuffle& s) {
    if (shuffle_pending_) {
        const GsShuffle& p = shuffle_wait_;
        const bool alike = s.fbp == p.fbp && s.fbw == p.fbw && s.view_fbp == p.view_fbp &&
                           s.view_psm == p.view_psm && s.y0 == p.y0 &&
                           s.y1 == p.y1 && s.du == p.du && s.dv == p.dv && s.tbp == p.tbp && s.tbw == p.tbw &&
                           s.tex_psm == p.tex_psm && s.zbp == p.zbp && s.zwidth == p.zwidth &&
                           s.zheight == p.zheight && s.write16 == p.write16 && s.ta0 == p.ta0 && s.ta1 == p.ta1 &&
                           s.aem == p.aem && s.fba == p.fba;
        const std::int32_t run = shuffle_wait_.x1 - shuffle_wait_.x0;
        const std::int32_t at = shuffle_wait_.x0 + shuffle_count_ * shuffle_period_;
        if (alike && s.x1 - s.x0 == run &&
            (shuffle_count_ == 1 ? s.x0 >= shuffle_wait_.x0 + run : s.x0 == at)) {
            if (shuffle_count_ == 1) shuffle_period_ = s.x0 - shuffle_wait_.x0;
            ++shuffle_count_;
            return;
        }
    }
    Flush();                        // (the one pending first)
    shuffle_wait_ = s;
    shuffle_period_ = s.x1 - s.x0;
    shuffle_count_ = 1;
    shuffle_pending_ = true;
}

void VulkanGsRenderer::RecordShuffle() {
    if (!shuffle_pending_) return;
    shuffle_pending_ = false;
    GsShuffle s = shuffle_wait_;
    const std::int32_t run = s.x1 - s.x0, period = shuffle_period_;
    s.x1 = s.x0 + (shuffle_count_ - 1) * period + run;
    auto target = targets_.find(Key{s.fbp, s.fbw, 0x00});
    auto depth = depths_.find(Key{s.zbp, s.zwidth, s.zheight});
    if (!shuffle_pipeline_ || target == targets_.end() || depth == depths_.end()) return;
    Image& t = target->second;
    Image& d = depth->second;
    // The pixels to visit: the 32-bit pages the sprite's 16-bit pages are
    // (a page is 64 by 64 16-bit pixels, 64 by 32 32-bit ones, the same
    // memory) - its pixels lie among them; the view's rows into the target.
    const std::uint32_t down = s.view_fbp > s.fbp ? (s.view_fbp - s.fbp) / std::max(1u, s.fbw) * 32 : 0;
    const std::uint32_t px0 = std::uint32_t(std::max(s.x0, 0)) / 64, px1 = (std::uint32_t(std::max(s.x1, 0)) + 63) / 64;
    const std::uint32_t py0 = std::uint32_t(std::max(s.y0, 0)) / 64, py1 = (std::uint32_t(std::max(s.y1, 0)) + 63) / 64;
    const std::uint32_t rx0 = std::min(px0 * 64, t.width), rx1 = std::min(px1 * 64, t.width);
    const std::uint32_t ry0 = std::min(down + py0 * 32, t.height), ry1 = std::min(down + py1 * 32, t.height);
    if (rx1 <= rx0 || ry1 <= ry0) return;
    const ShuffleParams params{s.fbp * 32, s.fbw, s.view_psm, s.view_fbp * 32, rx0, ry0, rx1 - rx0, ry1 - ry0,
                               s.x0, s.y0, s.x1, s.y1, std::max(period, 1), run, s.du, s.dv, s.tbp, s.tbw, s.tex_psm,
                               s.zbp * 32, d.width, d.height, s.write16, s.ta0, s.ta1,
                               (s.aem ? 1u : 0u) | (s.fba ? 2u : 0u), t.scale};
    g_.Record([&](gfx::Commands* cmd) {
        drawn_ = DrawState{};
        // One after another on the same image (two sprites can write the two
        // halves of a pixel): what the one before wrote, first.
        if (t.state == gfx::State::kStorage) {
            ++g_barriers;
            cmd->Barrier(gfx::Scope::kCompute, gfx::Scope::kCompute);
        }
        Transition(cmd, d, gfx::State::kDepthSampled, gfx::kComputeStage);
        Transition(cmd, t, gfx::State::kStorage);
        const gfx::Set sets[2] = {StorageSet(t), DepthSampledSet(d)};
        if (!sets[0] || !sets[1]) return;      // (no set to be had: nothing bound in its place)
        cmd->BindPipeline(gfx::Point::kCompute, shuffle_pipeline_);
        cmd->BindSets(gfx::Point::kCompute, shuffle_layout_, 0, 2, sets);
        cmd->Push(shuffle_layout_, gfx::kComputeStage, 0, sizeof params, &params);
        ++g_dispatches;
        cmd->Dispatch((params.cols * t.scale + 7) / 8, (params.rows * t.scale + 7) / 8, 1);
        g_.Mark(cmd, kProfSwizzle);
    });
}

void VulkanGsRenderer::RunEffect(const GsEffect& e) {
    if (!effects_.ready()) return;
    if (e.id == GsEffectId::kShadows && e.params[2] != 0.0f) {      // (a scene begins: its figures are those to come)
        if (!scene_) return;
        float up[3];
        SceneShadows::Camera::From(e.params + 4).Up(up);
        scene_->KeepCasters(true, up), scene_->ForgetCasters(), shadows_asked_ = frame_ + 1;
        if (scene_shadows_) scene_shadows_->ForgetBodies();
        return;
    }
    if (e.id == GsEffectId::kFlares && e.params[21] >= 0.0f) return effects_.Flare(e);
    if (e.id == GsEffectId::kFogWake) return effects_.Wake(e);
    if (e.id == GsEffectId::kSceneBlur && e.params[0] == 0.0f) {
        if (!scene_) return;
        float up[3];
        SceneShadows::Camera::From(e.params + 4).Up(up);
        scene_->KeepCasters(true, up), scene_->ForgetCasters(), shadows_asked_ = frame_ + 1, blur_waits_ = true;
        return;
    }
    Flush();                                    // the draws before it, recorded
    if (e.id == GsEffectId::kLamps) {
        if (scene_) scene_->SetLamps(e.params[0] > 0.0f ? scene::FindRoomLight(std::uint32_t(e.params[0])) : nullptr, e.params + 4);
        drawn_ = DrawState{};
        return;
    }
    const std::shared_ptr<const scene::RoomLight> room = e.id == GsEffectId::kBeams ? scene::FindRoomLight(std::uint32_t(e.params[0])) : nullptr;
    if (e.id == GsEffectId::kBeams && (!room || std::none_of(room->lamps.begin(), room->lamps.end(), [](const auto& l) { return l.beam[0] + l.beam[1] + l.beam[2] > 0; }))) return;
    // (MSAA: the effect writes the image - its twin filled again from it)
    auto target = targets_.find(Key{e.fbp, e.fbw, e.psm});
    if (target == targets_.end() || !target->second.image) return;
    Image& t = target->second;
    t.msaa_stale = true;
    Image* d = nullptr;
    if (e.depth) {
        auto depth = depths_.find(Key{e.zbp, e.zwidth | OwnOf(e.fbp) << 16, e.zheight});
        if (depth != depths_.end() && depth->second.depth_view) d = &depth->second;
    }
    GsEffects::Target view;
    view.view = t.view;
    view.pw = t.pw();
    view.ph = t.ph();
    view.scale = t.scale;
    if (e.id == GsEffectId::kShadows) {
        if (!scene_) return;
        if (!scene_shadows_) {
            scene_shadows_ = std::make_unique<SceneShadows>(g_);
            if (!scene_shadows_->Init(cache_)) std::fprintf(stderr, "[ps2gpu] no shadows of the figures: something of theirs could not be made\n");
        }
        // PS2HOST_SHADOWS_LOG=1: what there was to throw one, now and then.
        static const bool log = std::getenv("PS2HOST_SHADOWS_LOG") != nullptr;
        static std::uint64_t told = 0;
        if (log && told++ % 30 == 0) scene_shadows_->Say(scene_->casters(), d != nullptr);
        if (!d || scene_->casters().meshes.empty()) return;
    }
    if (t.own_x > 0) view.scale = std::max(1u, std::uint32_t(std::lround(t.own_y))), view.area = t.Pixels(e.x0, e.y0, e.x1, e.y1);
    g_.Record([&](gfx::Commands* cmd) {
        drawn_ = DrawState{};
        if (d) {
            Transition(cmd, *d, gfx::State::kDepthSampled, gfx::kComputeStage);
            view.depth_view = d->depth_view;
            view.stencil_view = d->stencil_view;
        }
        if (t.state == gfx::State::kStorage) {
            ++g_barriers;
            cmd->Barrier(gfx::Scope::kAll, gfx::Scope::kCompute);
        }
        Transition(cmd, t, gfx::State::kStorage);
        gfx::View motion = nullptr;
        if (e.id == GsEffectId::kSceneBlur && scene_ && d) {
            if (!scene_motion_) {
                scene_motion_ = std::make_unique<SceneMotion>(g_);
                if (!scene_motion_->Init(cache_)) std::fprintf(stderr, "[ps2gpu] no blur of the figures: something of theirs could not be made\n");
            }
            SceneMotion::How how;
            how.view = int(e.params[19]), how.cut = e.params[21] != 0.0f, how.whole = e.params[20] != 0.0f, how.back = e.params + 4;
            how.viewport[0] = t.own_x > 0 ? float(t.width) * t.own_x : float(t.pw());
            how.viewport[1] = t.own_y > 0 ? float(t.height) * t.own_y : float(t.ph());
            how.area = t.own_x > 0 ? view.area : gfx::Rect{{std::int32_t(e.x0 * view.scale), std::int32_t(e.y0 * view.scale)}, {std::uint32_t(e.x1 - e.x0) * view.scale, std::uint32_t(e.y1 - e.y0) * view.scale}};
            const gfx::View was = scene_motion_->view();
            motion = scene_motion_->Record(cmd, scene_->casters(), how, GsEffects::SceneBlurDiv(how.area.extent.width));
            if (was && was != scene_motion_->view()) effects_.ForgetView(was);
            blur_waits_ = false;
            scene_->ForgetCasters();
        }
        if (e.id == GsEffectId::kShadows) {
            SceneShadows::Target on;
            on.colour = t.view, on.depth = view.depth_view;
            on.viewport[0] = t.own_x > 0 ? float(t.width) * t.own_x : float(t.pw());
            on.viewport[1] = t.own_y > 0 ? float(t.height) * t.own_y : float(t.ph());
            on.picture[0] = float(t.width), on.picture[1] = float(t.height);
            on.area = t.Pixels(e.x0, e.y0, e.x1, e.y1);
            on.width = t.pw(), on.height = t.ph();
            g_draws += scene_shadows_->Record(cmd, scene_->casters(), on, {e.params[0], e.params[1], e.params[3], e.params[13] != 0.0f, SceneShadows::Camera::From(e.params + 4)});
            if (!blur_waits_) scene_->ForgetCasters();
        } else {
            if (e.id == GsEffectId::kBeams) {
                effects_.Bodies(scene_shadows_ ? &scene_shadows_->bodies() : nullptr);
                if (scene_shadows_) scene_shadows_->ForgetBodies();
            }
            effects_.Record(cmd, e, view, room.get(), motion);
        }
        MemoryBarrier(cmd);                     // (what it wrote, to the draws after: the scene's depth)
        ++g_dispatches;
        g_.Mark(cmd, kProfEffects);
    });
}

void VulkanGsRenderer::TargetRowsFromMemory(std::uint32_t fbp, std::uint32_t fbw, std::uint32_t psm,
                                            std::uint32_t width, std::uint32_t height, std::uint32_t first_row,
                                            std::uint32_t rows, std::uint32_t first_col, std::uint32_t end_col) {
    // An image not made yet holds nothing: all of it, then.
    if (!targets_.count(Key{fbp, fbw, psm})) return TargetFromMemory(fbp, fbw, psm, width, height);
    Flush();
    GsDrawState state;
    state.fbp = fbp;
    state.fbw = fbw;
    state.psm = psm;
    state.width = width;
    state.height = height;
    Image* t = TargetFor(state);
    if (!t || first_row >= t->height) return;
    rows = std::min(rows, t->height - first_row);
    SwizzleParams params{fbp * 32, fbw, psm, std::min(end_col, t->width), rows, t->pw(), 0, 0, first_row, t->scale};
    params.col0 = first_col;
    if (params.col0 >= params.cols) return;
    params.keep_colour = keep_colour_ && t->scale > 1;
    g_.Record([&](gfx::Commands* cmd) {
        MemoryBarrier(cmd);
        SwizzleImage(cmd, params, *t);
        MemoryBarrier(cmd);
    });
}

void VulkanGsRenderer::DepthRowsFromMemory(std::uint32_t zbp, std::uint32_t width, std::uint32_t height,
                                           std::uint32_t fbw, std::uint32_t zpsm, std::uint32_t first_row,
                                           std::uint32_t rows) {
    // The depth images are kept by size as well: one not made yet for this
    // size holds nothing, and comes whole.
    if (!depths_.count(Key{zbp, width, height})) return DepthFromMemory(zbp, width, height, fbw, zpsm);
    Flush();
    Image* d = DepthFor(zbp, width, height);
    if (!d || first_row >= d->height) return;
    rows = std::min(rows, d->height - first_row);
    g_.Record([&](gfx::Commands* cmd) {
        MemoryBarrier(cmd);
        DepthIn(cmd, SwizzleParams{zbp * 32, fbw, zpsm, d->width, rows, d->pw(), 0, 1, first_row, d->scale}, *d);
        MemoryBarrier(cmd);
    });
}

void VulkanGsRenderer::DepthFromMemory(std::uint32_t zbp, std::uint32_t width, std::uint32_t height,
                                       std::uint32_t fbw, std::uint32_t zpsm) {
    Flush();
    Image* d = DepthFor(zbp, width, height);
    if (!d) return;
    g_.Record([&](gfx::Commands* cmd) {
        MemoryBarrier(cmd);
        DepthIn(cmd, SwizzleParams{zbp * 32, fbw, zpsm, d->width, d->height, d->pw(), 0, 1, 0, d->scale}, *d);
        MemoryBarrier(cmd);
    });
}

void VulkanGsRenderer::SetScaleRule(std::uint32_t fbp_begin, std::uint32_t fbp_end, std::uint32_t max_fbw) {
    if (fbp_begin == rule_begin_ && fbp_end == rule_end_ && max_fbw == rule_max_fbw_) return;
    DropImages();
    rule_begin_ = fbp_begin;
    rule_end_ = fbp_end;
    rule_max_fbw_ = max_fbw;
}

/* An image let go with what is bound for it. (The GPU idle, nothing pending.) */
void VulkanGsRenderer::LetGo(Image& image) {
    if (image.sampled) g_.FreeSet(pool_, image.sampled);
    if (image.storage) g_.FreeSet(storage_pool_, image.storage);
    if (image.depth_sampled) g_.FreeSet(pool_, image.depth_sampled);
    DestroyImage(image);
}

void VulkanGsRenderer::SetTargetPixels(std::uint32_t fbp, std::uint32_t gs_width, std::uint32_t gs_height, std::uint32_t width,
                                       std::uint32_t height) {
    if (!gs_width || !gs_height || !height) width = 0;
    EndWorld();
    std::uint32_t own = OwnOf(fbp);
    if (!own && !width) return;
    if (own) {
        const OwnSize& s = own_sizes_[own - 1];
        if (width && s.gs_width == gs_width && s.gs_height == gs_height && s.width == width && s.height == height) return;
    }
    Flush();
    g_.Submit();
    g_.WaitIdle();
    drawn_ = DrawState{};
    open_target_ = open_depth_ = nullptr;
    feedback_ = nullptr;
    for (auto it = targets_.begin(); it != targets_.end();)
        if (std::get<0>(it->first) == fbp) LetGo(it->second), it = targets_.erase(it);
        else ++it;
    if (own)
        for (auto it = depths_.begin(); it != depths_.end();)
            if (std::get<1>(it->first) >> 16 == own) LetGo(it->second), it = depths_.erase(it);
            else ++it;
    for (auto& [size, copy] : feedbacks_) LetGo(copy);
    feedbacks_.clear();
    effects_.Forget();
    if (!own) {
        for (own = 1; own <= own_sizes_.size() && own_sizes_[own - 1].width; ++own) {}
        if (own > own_sizes_.size()) own_sizes_.push_back({});
    }
    own_sizes_[own - 1] = {fbp, gs_width, gs_height, width, height};
}

/* A world's image let go, and what was made for it: at once with the device idle, else when what was recorded has run. */
void VulkanGsRenderer::DropWorld(std::uint32_t at, bool idle) {
    WorldImage& w = worlds_[at];
    if (!w.image.image) return;
    std::vector<Image> gone{w.image};
    for (auto it = depths_.begin(); it != depths_.end();)
        if (std::get<1>(it->first) >> 16 == kWorldOwn + at) gone.push_back(it->second), it = depths_.erase(it);
        else ++it;
    const std::uint32_t width = w.is.width, height = w.is.height;
    w = WorldImage{};
    auto go = [this, gone, width, height]() mutable {
        for (Image& image : gone) LetGo(image);
        effects_.ForgetSize(width, height);
    };
    if (idle) go();
    else g_.AfterSubmit(go);
}

void VulkanGsRenderer::EmptyDepth(gfx::Commands* cmd, const World& of, const Image& target) {
    const auto depth = depths_.find(Key{of.zbp, target.width | OwnOf(of.fbp) << 16, std::min(target.height, kDepthRows)});
    if (depth == depths_.end() || !depth->second.image) return;             // (made empty)
    Transition(cmd, depth->second, gfx::State::kCopyTo);
    cmd->ClearDepthStencil(depth->second.image, 0.0f, 0);
}

void VulkanGsRenderer::BeginWorld(const World& asked) {
    EndWorld();
    stretched_ = nullptr;
    if (!effects_.ready() || !asked.width || !asked.height || !asked.gs_width || !asked.gs_height) return;
    Flush();
    GsDrawState state;
    state.fbp = asked.fbp, state.fbw = asked.fbw, state.psm = asked.psm;
    state.width = asked.target_width, state.height = asked.target_height;
    Image* t = TargetFor(state);
    if (!t || std::int32_t(asked.width) >= t->Across(std::int32_t(asked.gs_width)) ||
        std::int32_t(asked.height) >= t->Down(std::int32_t(asked.gs_height))) return;
    // Its image: the one of its size, or a new one in the place of the one not used for longest.
    std::uint32_t at = 0;
    const auto fits = [&](const WorldImage& w) {
        return w.image.image && w.image.width == t->width && w.image.height == t->height && w.is.gs_width == asked.gs_width &&
               w.is.gs_height == asked.gs_height && w.is.width == asked.width && w.is.height == asked.height;
    };
    while (at < kWorldImages && !fits(worlds_[at])) ++at;
    if (at == kWorldImages) {
        at = 0;
        for (std::uint32_t i = 1; i < kWorldImages; ++i)
            if (worlds_[i].used < worlds_[at].used) at = i;
        DropWorld(at, false);
        if (effects_.Full()) {
            g_.Submit();
            g_.WaitIdle();
            effects_.Renew();
        }
        WorldImage& w = worlds_[at];
        w.is = asked;
        if (!MakeImage(w.image, t->width, t->height,
                       gfx::kUseColour | gfx::kUseCopyFrom | gfx::kUseCopyTo | gfx::kUseSampled | gfx::kUseStorage,
                       gfx::Format::kRgba8, FineOf(kWorldOwn + at))) {
            w = WorldImage{};               // (no memory for it: the world at the target's own pixels)
            return;
        }
        g_.Record([&](gfx::Commands* cmd) {
            Transition(cmd, w.image, gfx::State::kCopyTo);
            const float zero[4] = {};
            cmd->ClearColour(w.image.image, zero);
            g_.Mark(cmd, kProfClear);
        });
    }
    g_.Record([&](gfx::Commands* cmd) { EndPass(cmd, kEndTarget); });
    WorldImage& w = worlds_[at];
    w.is = asked;
    w.used = ++world_count_;
    std::swap(*t, w.image);
    world_ = int(at);
    world_drawn_ = false;
    // (a game may empty its depth buffer as a picture ends, for the next: that went to the target's own)
    g_.Record([&](gfx::Commands* cmd) { EmptyDepth(cmd, w.is, *t); });
    drawn_ = DrawState{};
    feedback_ = nullptr;
}

double VulkanGsRenderer::MeasurePixel() {
    if (!effects_.ready()) return 0;
    EndWorld();
    Flush();
    constexpr std::uint32_t kWidth = 1920, kHeight = 1080, kTimes = 8;
    const std::uint32_t use = gfx::kUseCopyTo | gfx::kUseSampled | gfx::kUseStorage;
    Image from, to;
    double ns = 0;
    if (MakeImage(from, kWidth / 2, kHeight / 2, use, gfx::Format::kRgba8, Fine()) &&
        MakeImage(to, kWidth, kHeight, use, gfx::Format::kRgba8, Fine())) {
        g_.Submit();
        g_.WaitIdle();
        const std::uint64_t before = g_gpu_ns.load();
        g_.Record([&](gfx::Commands* cmd) {
            const float grey[4] = {0.5f, 0.5f, 0.5f, 0.5f};
            Transition(cmd, from, gfx::State::kCopyTo);
            cmd->ClearColour(from.image, grey);
            Transition(cmd, from, gfx::State::kStorage);
            Transition(cmd, to, gfx::State::kStorage);
            for (std::uint32_t i = 0; i < kTimes; ++i) {
                effects_.Stretch(cmd, from.view, kWidth / 2, kHeight / 2, to.view, kWidth, kHeight, 0.5f);
                MemoryBarrier(cmd);
            }
        });
        g_.Submit();
        g_.WaitIdle();
        ns = double(g_gpu_ns.load() - before) / double(kWidth * kHeight * kTimes);
    }
    LetGo(from);
    LetGo(to);
    drawn_ = DrawState{};
    return ns;
}

void VulkanGsRenderer::EndWorld() {
    if (world_ < 0) return;
    Flush();                                // (its last draws: into its image)
    WorldImage& w = worlds_[world_];
    world_ = -1;
    drawn_ = DrawState{};
    feedback_ = nullptr;
    const auto found = targets_.find(Key{w.is.fbp, w.is.fbw, w.is.psm});
    if (found == targets_.end()) return;
    g_.Record([&](gfx::Commands* cmd) { EndPass(cmd, kEndTarget); });
    std::swap(found->second, w.image);
    Image &to = found->second, &from = w.image;
    if (!to.image || !from.image) return;
    if (!world_drawn_) {
        // (Nothing was drawn into it: what was meant for it went to another target. The target stays as it is - an empty
        // world put over it is a black picture with the game going on behind it.)
        static int told = 0;
        if (told++ < 5) std::fprintf(stderr, "[ps2gpu] a world with nothing drawn into it (FBP %X): left out\n", w.is.fbp);
        return;
    }
    stretched_ = &to;
    g_.Record([&](gfx::Commands* cmd) {
        g_msaa_quiet = true;                // (read, not written: its twin is as good as before)
        Transition(cmd, from, gfx::State::kStorage);
        g_msaa_quiet = false;
        if (to.state == gfx::State::kStorage) {
            ++g_barriers;
            cmd->Barrier(gfx::Scope::kAll, gfx::Scope::kCompute);
        }
        Transition(cmd, to, gfx::State::kStorage);
        effects_.Stretch(cmd, from.view, w.is.width, w.is.height, to.view, std::uint32_t(to.Across(std::int32_t(w.is.gs_width))),
                         std::uint32_t(to.Down(std::int32_t(w.is.gs_height))), w.is.sharpness);
        MemoryBarrier(cmd);
        ++g_dispatches;
        // (the target's own depth buffer: an earlier picture's. Empty: what is drawn over the world is before it)
        EmptyDepth(cmd, w.is, to);
        g_.Mark(cmd, kProfEffects);
    });
}

void VulkanGsRenderer::CopyTarget(const TargetCopy& c) {
    Flush();
    const auto from = targets_.find(Key{c.from_fbp, c.from_fbw, c.from_psm});
    if (from == targets_.end()) return;
    GsDrawState state;
    state.fbp = c.to_fbp, state.fbw = c.to_fbw, state.psm = c.to_psm;
    state.width = from->second.width, state.height = from->second.height;
    Image* to = TargetFor(state);
    if (!to || to == &from->second || c.x >= to->pw() || c.y >= to->ph()) return;
    const gfx::Rect area{{0, 0}, {std::min({c.width, from->second.pw(), to->pw() - c.x}), std::min({c.height, from->second.ph(), to->ph() - c.y})}};
    if (!area.extent.width || !area.extent.height) return;
    g_.Record([&](gfx::Commands* cmd) {
        Transition(cmd, from->second, gfx::State::kCopyFrom);
        Transition(cmd, *to, gfx::State::kCopyTo);
        cmd->CopyImage(from->second.image, to->image, area, gfx::Offset{std::int32_t(c.x), std::int32_t(c.y)});
        g_.Mark(cmd, kProfFeedback);
    });
}

void VulkanGsRenderer::SetScale(std::uint32_t scale) {
    scale = std::min(std::max(1u, scale), kMaxScale);
    if (scale == scale_) return;
    DropImages();
    scale_ = scale;
}

void VulkanGsRenderer::DropImages() {
    // Every target, depth buffer and feedback copy goes (the caller has had
    // what the GPU drew written to its local memory first); they come back
    // at the new size, from memory, as they are next asked for. The linear
    // buffer holds an image's own pixels: it grows with the scale.
    EndWorld();
    Flush();
    g_.Submit();
    g_.WaitIdle();
    drawn_ = DrawState{};
    open_target_ = open_depth_ = nullptr;
    feedback_ = nullptr;
    for (auto& [key, t] : targets_) LetGo(t);
    for (auto& [key, d] : depths_) LetGo(d);
    for (auto& [size, copy] : feedbacks_) LetGo(copy);
    targets_.clear();
    depths_.clear();
    for (std::uint32_t i = 0; i < kWorldImages; ++i) DropWorld(i, true);
    stretched_ = nullptr;
    feedbacks_.clear();
    effects_.Forget();
}

namespace {
std::string g_pipeline_cache_dir;       // SetPipelineCacheDir
std::string CacheFile(const char* name) { return g_pipeline_cache_dir + "/" + name; }
}  // namespace


void VulkanGsRenderer::OpenPipelineCache() {
    // What a last run left (taken if it is this device's own).
    std::vector<char> data;
    if (!g_pipeline_cache_dir.empty()) {
        std::ifstream in(CacheFile("gpu_pipeline_cache.bin"), std::ios::binary);
        if (in) data.assign(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
    }
    cache_ = g_.MakePipelineCache(data.data(), data.size());
    cache_saved_ = std::chrono::steady_clock::now();
}

/* The pipelines the game drew with before, made by the worker from the
   start (from the cache: a fraction of a millisecond each; after a new
   driver or shader, tens of milliseconds - seconds in all, which the start
   does not wait for) rather than when a race first needs one. */
void VulkanGsRenderer::WarmPipelines() {
    if (g_pipeline_cache_dir.empty()) return;
    async_pipelines_ = true;            // (a run that keeps a cache is a player's)
    std::string word;
    if (g_.caps().states_in_pipelines) {
        // (The game's list is of dynamic pipelines: the last runs' alone.)
        std::ifstream baked(CacheFile("gpu_pipelines_baked.txt"));
        std::vector<std::uint64_t> ids;
        while (baked && baked >> word) {
            const std::uint64_t id = std::strtoull(word.c_str(), nullptr, 16);
            if (id & kMsaaKey) continue;
            if (id == BakedId(kFirstKey, 0)) continue;      // (Init's own)
            if (!(id & kFeatureKeys)) continue;     // (the whole shader's, an older version's stand-ins)
            if (!(id >> 32) || baked_pipelines_.count(id) || !pipelines_asked_.insert(id).second) continue;
            known_baked_.insert(id);
            ids.push_back(id);
        }
        if (ids.empty()) return;
        FirstOfEachGroup(ids);
        warm_began_ = std::chrono::steady_clock::now();
        warm_waited_.insert(ids.begin(), ids.end());
        g_warm_made = 0;
        g_warm_total = ids.size();
        for (std::uint64_t id : ids) AskWorker(id, false);
        return;
    }
    std::ifstream in(CacheFile("gpu_pipelines.txt"));
    std::vector<std::uint32_t> keys, now, later;
    SortHints(&now, &later);
    while (in && in >> word) {
        const std::uint32_t key = std::uint32_t(std::strtoul(word.c_str(), nullptr, 16));
        if (!(key & kFeatureKeys)) continue;        // (the whole shader's, an older version's stand-ins)
        if (key & kMsaaKey) {               // (made as MSAA asks, for its samples then)
            known_keys_.insert(key);
            continue;
        }
        if (key == kFirstKey) {             // (Init's own)
            known_keys_.insert(key);
            continue;
        }
        known_keys_.insert(key);
        if (std::find(later.begin(), later.end(), key) != later.end()) continue;
        if (pipelines_.count(key) || !pipelines_asked_.insert(key).second) continue;
        keys.push_back(key);
    }
    // The game's own list after (SetPipelineHints): kept in the file only
    // once drawn with; those for this start waited for.
    const auto known = [&](std::uint32_t key) {
        return key == kFirstKey || pipelines_.count(key) || !pipelines_asked_.insert(key).second;
    };
    for (std::uint32_t key : now)
        if (!known(key)) keys.push_back(key);
    later.erase(std::remove_if(later.begin(), later.end(), known), later.end());
    if (keys.empty() && later.empty()) return;
    FirstOfEachGroup(keys);
    warm_began_ = std::chrono::steady_clock::now();
    warm_waited_.insert(keys.begin(), keys.end());
    g_warm_made = 0;
    g_warm_total = keys.size();
    for (std::uint32_t key : keys) AskWorker(key, false);
    for (std::uint32_t key : later) AskWorker(key, false);
}

/* A pipeline for the worker to make: a player's draw first (`soon`), the
   start's list after. */
void VulkanGsRenderer::AskWorker(std::uint64_t id, bool soon) {
    // Several workers: a first start (no cache: a driver compiling each
    // shader - a phone's tens of milliseconds and more) made in a fraction
    // of the time, the processors otherwise idle while it waits.
    if (pipeline_workers_.empty()) {
        // (Up to 8: a first start's wait shortened in proportion - each a
        // driver's compiler, a few hundred MB while it works. PS2HOST_PIPELINE_WORKERS
        // to measure another.)
        const unsigned processors = std::max(1u, std::thread::hardware_concurrency());
        unsigned workers = std::clamp(processors / 2, 1u, 8u);
        if (const char* n = std::getenv("PS2HOST_PIPELINE_WORKERS")) workers = std::clamp(unsigned(std::atoi(n)), 1u, 64u);
        for (unsigned i = 0; i < workers; ++i)
            pipeline_workers_.emplace_back([this] {
                std::unique_lock<std::mutex> hold(pipeline_lock_);
                // The first asked whose shaders no other thread is compiling.
                auto ready = [this] {
                    for (auto it = pipeline_queue_.begin(); it != pipeline_queue_.end(); ++it)
                        if (!groups_busy_.count(ShaderGroup(*it))) return it;
                    return pipeline_queue_.end();
                };
                for (;;) {
                    pipeline_wake_.wait(hold, [&] { return pipeline_stop_ || ready() != pipeline_queue_.end(); });
                    if (pipeline_stop_) return;
                    const auto at = ready();
                    const std::uint64_t next = *at;
                    pipeline_queue_.erase(at);
                    groups_busy_.insert(ShaderGroup(next));
                    hold.unlock();
                    // PS2HOST_PIPELINE_SLOW_MS: each made that much slower (a cold driver, to test).
                    static const int slow_ms = std::getenv("PS2HOST_PIPELINE_SLOW_MS") ? std::atoi(std::getenv("PS2HOST_PIPELINE_SLOW_MS")) : 0;
                    if (slow_ms > 0) std::this_thread::sleep_for(std::chrono::milliseconds(slow_ms));
                    const auto began = std::chrono::steady_clock::now();
                    const gfx::Pipeline made = MakePipeline(
                        std::uint32_t(next), next >> 32 ? std::uint32_t((next >> 32) - 1) : kDynamicStates);
                    static const bool log = std::getenv("PS2HOST_PIPELINE_LOG") != nullptr;
                    if (log)
                        std::fprintf(stderr, "[gpu] worker: pipeline %016llX made in %.0f ms\n",
                                     static_cast<unsigned long long>(next),
                                     std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - began).count());
                    hold.lock();
                    groups_busy_.erase(ShaderGroup(next));
                    pipelines_made_.emplace_back(next, made);
                    pipelines_ready_.store(true, std::memory_order_release);
                    if (warm_waited_.erase(next) && g_warm_made.fetch_add(1, std::memory_order_relaxed) + 1 == g_warm_total)
                        std::fprintf(stderr, "[gpu] the pipelines known from the start (the last runs', the game's) made ready in %.0f ms\n",
                                     std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - warm_began_).count());
                    pipeline_wake_.notify_all();        // (one its shaders held back, a MakeGrouped)
                }
            });
    }
    {
        std::lock_guard<std::mutex> hold(pipeline_lock_);
        if (soon) pipeline_queue_.push_front(id);
        else pipeline_queue_.push_back(id);
    }
    pipeline_wake_.notify_one();
}

/* A made pipeline that draws what this one would: its states, its vertex
   stage, all of its features and as few more as there are. Shaders made for
   other states only do too: their pipeline for these is made here, which
   compiles nothing (ShaderGroup) with most drivers. Null: none covers it. */
gfx::Pipeline VulkanGsRenderer::StandIn(std::uint64_t id) {
    const auto known = stand_ins_.find(id);
    if (known != stand_ins_.end()) return known->second;
    constexpr std::uint64_t kFeatureMask = kFeatureKeys;
    const auto logic = [](std::uint64_t k) { return (k >> 13 & 3u) != 0; };     // (Direct3D 11's: a shader of its own)
    // (A key's features are inverted: a bit set is one its shader leaves out.)
    const std::uint32_t may = std::uint32_t(id & kFeatureMask);
    int least = INT_MAX;
    gfx::Pipeline found = nullptr;
    std::uint64_t covering = 0;
    const auto look = [&](std::uint64_t other, gfx::Pipeline pipeline) {
        const std::uint32_t left_out = std::uint32_t(other & kFeatureMask);
        if (!pipeline || ((other ^ id) & (kMeshKeys | kShaderBlend)) || logic(other) != logic(id) || (left_out & ~may)) return;
        const bool states = !((other ^ id) & ~kFeatureMask);
        const int more = int(std::bitset<32>(may & ~left_out).count()) * 2 + (states ? 0 : 1);
        if (more >= least) return;
        least = more;
        found = states ? pipeline : nullptr;
        covering = (id & ~kFeatureMask) | left_out;
    };
    if (id >> 32) for (const auto& [other, pipeline] : baked_pipelines_) look(other, pipeline);
    else for (const auto& [other, pipeline] : pipelines_) look(other, pipeline);
    if (least != INT_MAX && !found && !states_compile_) {
        const auto began = std::chrono::steady_clock::now();
        if ((found = MakeGrouped(covering))) {
            const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - began).count();
            if (id >> 32) KeepBaked(covering, found);
            else KeepPipeline(std::uint32_t(covering), found, ms);
            // (Intel's Vulkan compiles the shader again for another blend: the draw's own is then no slower to make.)
            states_compile_ = ms > 30.0;
        }
    }
    if (found) stand_ins_[id] = found;
    return found;
}

/* A pipeline made on this thread now, after any other thread making one of
   the same shaders (ShaderGroup) - which then costs a millisecond, not the
   compiling again. */
gfx::Pipeline VulkanGsRenderer::MakeGrouped(std::uint64_t id) {
    const std::uint32_t group = ShaderGroup(id);
    {
        std::unique_lock<std::mutex> hold(pipeline_lock_);
        pipeline_wake_.wait(hold, [&] { return !groups_busy_.count(group); });
        groups_busy_.insert(group);
    }
    const gfx::Pipeline made = MakePipeline(std::uint32_t(id), id >> 32 ? std::uint32_t((id >> 32) - 1) : kDynamicStates);
    {
        std::lock_guard<std::mutex> hold(pipeline_lock_);
        groups_busy_.erase(group);
    }
    pipeline_wake_.notify_all();
    return made;
}

/* The cache and the keys, written when new pipelines came, at most every
   five seconds, by a thread of their own; a run ends by being ended
   (TerminateProcess), not by a destructor, so this is where they are kept. */
void VulkanGsRenderer::SavePipelineCache() {
    if (!cache_dirty_ || !cache_ || g_pipeline_cache_dir.empty() || cache_saving_.load()) return;
    const auto now = std::chrono::steady_clock::now();
    if (now - cache_saved_ < std::chrono::seconds(5)) return;
    cache_saved_ = now;
    cache_dirty_ = false;
    std::string keys;
    for (std::uint32_t key : known_keys_) {
        char text[12];
        std::snprintf(text, sizeof text, "%08X\n", unsigned(key));
        keys += text;
    }
    std::string baked;
    for (std::uint64_t id : known_baked_) {
        char text[20];
        std::snprintf(text, sizeof text, "%016llX\n", static_cast<unsigned long long>(id));
        baked += text;
    }
    cache_saving_ = true;
    std::thread([this, cache = cache_, keys = std::move(keys), baked = std::move(baked)] {
        const std::vector<char> data = g_.PipelineCacheData(cache);
        // Each written beside, then put in place: a run ended halfway leaves
        // the last whole one.
        auto write = [](const std::string& path, const char* bytes, std::size_t count) {
            PutWhole(path, bytes, count);
        };
        if (!data.empty()) write(CacheFile("gpu_pipeline_cache.bin"), data.data(), data.size());
        if (!keys.empty()) write(CacheFile("gpu_pipelines.txt"), keys.data(), keys.size());
        if (!baked.empty()) write(CacheFile("gpu_pipelines_baked.txt"), baked.data(), baked.size());
        cache_saving_ = false;
    }).detach();
}

gfx::Pipeline VulkanGsRenderer::PipelineFor(std::uint32_t key) {
    // Batch after batch asks for the same one.
    if (key == last_pipeline_key_ && last_pipeline_) return last_pipeline_;
    // PS2HOST_GPU_COVERS=1 (a test): every draw with a shader that does more than it asks, as StandIn's - the same pictures.
    static const bool covers = std::getenv("PS2HOST_GPU_COVERS") != nullptr;
    if (covers)
        for (std::uint32_t cover : Covers(g_pipeline_hints))
            if (!((cover ^ key) & (kMeshKeys | kShaderBlend)) && !(cover & kFeatureKeys & ~key) && !(key >> 13 & 3u))
                key = (key & ~kFeatureKeys) | (cover & kFeatureKeys);
    if (pipelines_ready_.load(std::memory_order_acquire)) TakeMadePipelines();
    auto found = pipelines_.find(key);
    if (found != pipelines_.end()) {
        last_pipeline_key_ = key;
        last_pipeline_ = found->second;
        return found->second;
    }
    // A kind of draw's own, while playing: asked of the worker, one that
    // draws all of its features and more meanwhile (the same picture). With
    // none, its own is made here: the whole shader's in its place, for a
    // native mesh, took an integrated GPU's cold driver 6 s.
    if (async_pipelines_ && ((key >> kFeatureShift) & kFeatureBits)) {
        if (!g_pipeline_hints.empty() && !(key & kMsaaKey) && key != kFirstKey && !known_keys_.count(key) && !pipelines_asked_.count(key))
            std::fprintf(stderr, "[gpu] a kind of draw the game's list does not have: %08X\n", unsigned(key));
        if (const gfx::Pipeline stand_in = StandIn(key)) {
            if (pipelines_asked_.insert(key).second) AskWorker(key, true);
            last_pipeline_key_ = key;       // (until the worker's come: TakeMadePipelines)
            last_pipeline_ = stand_in;
            return stand_in;
        }
    }
    const auto began = std::chrono::steady_clock::now();
    const gfx::Pipeline pipeline = MakeGrouped(key);
    if (!pipeline) return nullptr;
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - began).count();
    KeepPipeline(key, pipeline, ms);
    static const bool log = std::getenv("PS2HOST_PIPELINE_LOG") != nullptr;
    if (log) std::fprintf(stderr, "[gpu] pipeline %08X, made in %.1f ms\n", key, ms);
    return pipeline;
}

gfx::Pipeline VulkanGsRenderer::BakedPipelineFor(std::uint32_t key, std::uint32_t baked) {
    const std::uint64_t id = BakedId(key, baked);
    if (id == last_baked_key_ && last_baked_) return last_baked_;
    if (pipelines_ready_.load(std::memory_order_acquire)) TakeMadePipelines();
    auto found = baked_pipelines_.find(id);
    if (found != baked_pipelines_.end()) {
        last_baked_key_ = id;
        last_baked_ = found->second;
        return found->second;
    }
    // A kind of draw's own asked of the worker, one covering it meanwhile
    // (PipelineFor's way).
    if (async_pipelines_ && ((key >> kFeatureShift) & kFeatureBits)) {
        if (const gfx::Pipeline stand_in = StandIn(id)) {
            if (pipelines_asked_.insert(id).second) AskWorker(id, true);
            last_baked_key_ = id;
            last_baked_ = stand_in;
            return stand_in;
        }
    }
    const auto began = std::chrono::steady_clock::now();
    const gfx::Pipeline pipeline = MakeGrouped(id);
    if (!pipeline) return nullptr;
    KeepBaked(id, pipeline);
    static const bool log = std::getenv("PS2HOST_PIPELINE_LOG") != nullptr;
    if (log)
        std::fprintf(stderr, "[gpu] pipeline %08X, states %02X, made in %.1f ms\n", key, baked,
                     std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - began).count());
    last_baked_key_ = id;
    last_baked_ = pipeline;
    return pipeline;
}

void VulkanGsRenderer::KeepBaked(std::uint64_t id, gfx::Pipeline pipeline) {
    baked_pipelines_[id] = pipeline;
    if (known_baked_.insert(id).second) cache_dirty_ = true;
}

/* The worker's pipelines into the renderer's (the GS thread's) own. */
void VulkanGsRenderer::TakeMadePipelines() {
    std::vector<std::pair<std::uint64_t, gfx::Pipeline>> made;
    {
        std::lock_guard<std::mutex> hold(pipeline_lock_);
        made.swap(pipelines_made_);
        pipelines_ready_.store(false, std::memory_order_relaxed);
    }
    for (const auto& [id, pipeline] : made) {
        pipelines_asked_.erase(id);
        if (!pipeline) continue;
        if (id >> 32) {
            if (baked_pipelines_.count(id)) g_.Destroy(pipeline);
            else KeepBaked(id, pipeline);
            continue;
        }
        const std::uint32_t key = std::uint32_t(id);
        if (pipelines_.count(key)) g_.Destroy(pipeline);
        else KeepPipeline(key, pipeline, -1.0);
    }
    last_pipeline_key_ = ~0u;           // (it may have been another's, standing in)
    stand_ins_.clear();
    last_baked_key_ = ~0ull;
}

void VulkanGsRenderer::KeepPipeline(std::uint32_t key, gfx::Pipeline pipeline, double ms) {
    pipelines_[key] = pipeline;
    // PS2HOST_PIPELINE_LOG=1: each pipeline made, and how long it took.
    static const bool log = std::getenv("PS2HOST_PIPELINE_LOG") != nullptr;
    if (log) {
        if (ms >= 0.0)
            std::fprintf(stderr, "[gpu] pipeline %08X made in %.2f ms (%zu)\n", unsigned(key), ms, pipelines_.size());
        else
            std::fprintf(stderr, "[gpu] pipeline %08X made by the worker (%zu)\n", unsigned(key), pipelines_.size());
    }
    if (known_keys_.insert(key).second) cache_dirty_ = true;
}

/* A pipeline for a key: blending and the write mask (PipelineKey), the
   shader's features (Features) as its specialisation. Any thread. */
gfx::Pipeline VulkanGsRenderer::MakePipeline(std::uint32_t key, std::uint32_t baked) {
    gfx::GraphicsDesc desc;
    const bool enhanced = (key & kMeshEnhancedKey) != 0;
    desc.vertex = (key & kMeshRenderWareKey) == kMeshRenderWareKey ? (enhanced ? nullptr : mesh_rw_vert_)
                  : (key & kMeshCharactersKey) ? (enhanced ? mesh_chars_enh_vert_ : mesh_chars_vert_)
                  : (key & kMeshVertices)    ? (enhanced ? mesh_enh_vert_ : mesh_vert_)
                                             : vert_;
    if (!desc.vertex) return nullptr;       // (a mesh's, on a device without shaderCullDistance)
    desc.fragment = enhanced ? (key & kShaderBlend ? frag_blend_lit_ : frag_lit_) : key & kShaderBlend ? frag_blend_ : frag_;
    if (!desc.fragment) return nullptr;
    const std::uint32_t features = ~(key >> kFeatureShift);     // all of them for a key without
    desc.fragment_constant = &features;
    desc.layout = layout_;
    gfx::VertexBuffer buffers[2] = {{0, sizeof(PackedVertex)}, {1, sizeof(VertexRange)}};
    // (Baked: the ranges a vertex each, or one for all - stride 0.)
    if (baked != kDynamicStates && !(baked & kBakedRanges)) buffers[1].stride = 0;
    static const gfx::VertexField kFields[6] = {
        {0, 0, gfx::Format::kRg32Float, offsetof(PackedVertex, x)},
        {1, 0, gfx::Format::kRgba8, offsetof(PackedVertex, r)},
        {2, 0, gfx::Format::kRgb32Float, offsetof(PackedVertex, s)},
        {3, 0, gfx::Format::kR32Uint, offsetof(PackedVertex, z)},
        {4, 0, gfx::Format::kR8, offsetof(PackedVertex, fog)},
        {5, 1, gfx::Format::kRgba32Float, 0}};
    const bool mesh = (key & (kMeshVertices | kMeshCharactersKey)) != 0;     // (a mesh's program: not the samples, MSAA's bit)
    if (!mesh) {                            // (a mesh's vertices: read from the mesh by index)
        desc.vertex_buffers = buffers;
        desc.vertex_buffer_count = 2;
        desc.vertex_fields = kFields;
        desc.vertex_field_count = 6;
    }
    if (key & kMsaaKey) {
        if (msaa_samples_ < 2) return nullptr;       // (a known key's, MSAA off now)
        desc.samples = msaa_samples_;
    }
    desc.blend = Blending(key, g_.caps().dual_source);
    if ((key >> 13) & 3)                            // bits 13-14: the logic op of a partly masked draw
        desc.logic = ((key >> 13) & 3) == 1 ? gfx::Logic::kAnd : gfx::Logic::kOr;
    // Depth's test, write and comparison are set per batch.
    // The destination alpha test: drawn only where the setup pass set stencil 1.
    desc.stencil = {false, gfx::Compare::kEqual, 1, 0, 1};
    desc.set_depth_stencil = baked == kDynamicStates;
    desc.set_strides = desc.set_depth_stencil && !mesh;
    if (baked != kDynamicStates) {
        // What the draw would set (ZTST NEVER, ALWAYS, GEQUAL, GREATER; the
        // stencil as DrawPending sets it), and only the viewport and scissor
        // left to the commands.
        desc.depth_test = (baked & kBakedDepthTest) != 0;
        desc.depth_write = (baked & kBakedDepthWrite) != 0;
        desc.depth_compare = kDepthCompare[(baked >> 2) & 3];
        const std::uint32_t stencil = (baked >> 4) & 3;
        desc.stencil_test = stencil != 0;
        if (stencil != 1) desc.stencil = {stencil >= 2, gfx::Compare::kAlways, 0, stencil >= 2 ? 2u : 0u, stencil == 2 ? 2u : 0u};
    }
    return g_.MakeGraphicsPipeline(desc, cache_);
}

bool VulkanGsRenderer::MakeDatePipeline() {
    const gfx::Shader vert = g_.MakeShader(spirv_date_vert, sizeof spirv_date_vert);
    const gfx::Shader frag = g_.MakeShader(spirv_date_frag, sizeof spirv_date_frag);
    gfx::GraphicsDesc desc;
    desc.vertex = vert;
    desc.fragment = frag;
    desc.layout = layout_;
    desc.colour = false;
    desc.stencil_test = true;
    desc.stencil = {true, gfx::Compare::kAlways, 1, 1, 1};
    date_pipeline_ = g_.MakeGraphicsPipeline(desc, cache_);
    g_.Destroy(vert);
    g_.Destroy(frag);
    return date_pipeline_ != nullptr;
}

gfx::Set VulkanGsRenderer::SampledSet(Image& image) {
    if (image.sampled) return image.sampled;
    if (!image.view) return nullptr;             // (no image made: no set of nothing)
    if (!(image.sampled = g_.MakeSet(pool_, set_layout_))) return nullptr;
    WriteTextureSet(image.sampled, samplers_[3], image);
    return image.sampled;
}

/* A set of set_layout_: the image with its sampler, and its words (the
   blank texture's for an image without: a texture pack's compressed one). */
void VulkanGsRenderer::WriteTextureSet(gfx::Set set, gfx::Sampler sampler, const Image& image) {
    const gfx::View words = image.words ? image.words : blank_.image.words;
    const gfx::SetWrite writes[2] = {gfx::SetWrite::Sampled(0, sampler, image.view),
                                     gfx::SetWrite::Sampled(1, samplers_[3], words)};
    g_.WriteSet(set, writes, words ? 2 : 1);
}

void VulkanGsRenderer::DateSetup(gfx::Commands* cmd, Image& target, Image& depth, std::uint32_t datm) {
    if (!SampledSet(target)) return;
    depth.msaa_stale = true;
    if (g_.caps().labels) {
        char label[64];
        std::snprintf(label, sizeof label, "DATE setup of %p", (void*)g_.NativeImage(target.image));
        cmd->LabelBegin(label);
    }
    Transition(cmd, target, gfx::State::kSampled);
    Transition(cmd, depth, gfx::State::kDepthTarget);
    gfx::Attachment z;
    z.view = depth.view;
    gfx::Attachment stencil = z;
    stencil.load = gfx::Load::kClear;               // 0 everywhere first
    gfx::Pass pass;
    // The depth buffer's own pixels, whatever the target's: a target taller than it (a depth buffer is
    // kDepthRows tall, Flush) tests no destination alpha below - nor is drawn there by the batch (its pass's
    // area the same). Over the target's size the pass wrote past the depth buffer's memory.
    pass.area = {{0, 0}, {std::min(target.pw(), depth.pw()), std::min(target.ph(), depth.ph())}};
    pass.whole = pass.area.extent;
    pass.depth = &z;
    pass.stencil = &stencil;
    BeginPass(cmd, pass);
    drawn_ = DrawState{};           // its own pipeline, sets, viewport and scissor
    cmd->BindPipeline(gfx::Point::kGraphics, date_pipeline_);
    cmd->BindSets(gfx::Point::kGraphics, layout_, 0, 1, &target.sampled);
    gfx::Viewport vp{0, 0, float(target.pw()), float(target.ph()), 0, 1};
    cmd->SetViewport(vp);
    SetScissor(cmd, gfx::Rect{{0, 0}, {target.pw(), target.ph()}});
    FragmentParams params{};
    params.textured = datm;                         // the setup shader's first word is DATM
    cmd->Push(layout_, gfx::kFragmentStage, kFragmentOffset, sizeof params, &params);
    cmd->Draw(3, 0);
    g_.Mark(cmd, kProfDate);
    cmd->EndPass();
    cmd->LabelEnd();
}

gfx::Set VulkanGsRenderer::SetFor(Texture& texture, int sampler) {
    gfx::Set& set = texture.sets[sampler];
    if (set) return set;
    if (!texture.image.view) return nullptr;     // (no image made: no set of nothing)
    if (!(set = g_.MakeSet(pool_, set_layout_))) return nullptr;
    WriteTextureSet(set, samplers_[sampler], texture.image);
    return set;
}

void VulkanGsRenderer::Fill(Texture& texture, const std::uint32_t* pixels) {
    Image& t = texture.image;
    const std::uint64_t bytes = std::uint64_t(t.width) * t.height * 4;
    gfx::Buffer buffer = nullptr;
    std::uint64_t offset = 0;
    void* mapped = Staging(bytes, &buffer, &offset);
    if (!mapped) return;
    std::memcpy(mapped, pixels, bytes);
    g_.Record([&](gfx::Commands* cmd) {
        Transition(cmd, t, gfx::State::kCopyTo);
        gfx::BufferImageCopy copy{};
        copy.offset = offset;
        copy.width = t.width;
        copy.height = t.height;
        cmd->CopyToImage(buffer, t.image, &copy, 1);
        g_.Mark(cmd, kProfUpload);
        Transition(cmd, t, gfx::State::kSampled);
    });
}

void VulkanGsRenderer::UploadTexture(std::uint64_t key, const std::uint32_t* pixels, std::uint32_t width,
                                     std::uint32_t height) {
    Flush();                        // what is pending may sample the old contents
    Texture* texture = TextureImage(key, width, height);
    if (!texture) return;
    texture->replacement = 0;
    const render_census::Timed timed(render_census::kRenderer, render_census::kUploads);
    std::uint32_t all = ~0u;
    for (std::uint64_t i = 0, n = std::uint64_t(width) * height; i < n; ++i) all &= pixels[i];
    texture->solid = all >> 31;
    Fill(*texture, pixels);
    render_census::Texture(key, pixels, std::uint64_t(width) * height);
}

/* An image with its levels one after another in `data`; `size`: what they take of it. No image: false, `made` as it was. */
bool VulkanGsRenderer::LevelledTexture(std::uint32_t format, std::uint32_t width, std::uint32_t height, std::uint32_t levels,
                                       const std::uint8_t* data, std::size_t bytes, Texture* made, std::uint64_t* size_made) {
    static const gfx::Format kFormats[] = {gfx::Format::kRgba8, gfx::Format::kBc1, gfx::Format::kBc2,
                                           gfx::Format::kBc3, gfx::Format::kBc7};
    if (format > 4 || (format != 0 && !g_.caps().bc) || width == 0 || height == 0) return false;
    levels = std::min(8u, std::max(1u, levels));
    // Each level's place in `data`.
    std::vector<gfx::BufferImageCopy> copies;
    std::uint64_t at = 0;
    for (std::uint32_t n = 0; n < levels; ++n) {
        const std::uint32_t w = std::max(1u, width >> n), h = std::max(1u, height >> n);
        const std::uint64_t size = format == 0 ? std::uint64_t(w) * h * 4
                                              : std::uint64_t((w + 3) / 4) * ((h + 3) / 4) * (format == 1 ? 8 : 16);
        if (at + size > bytes) break;
        gfx::BufferImageCopy copy{};
        copy.offset = at;
        copy.level = n;
        copy.width = w;
        copy.height = h;
        copies.push_back(copy);
        at += size;
    }
    if (copies.empty()) return false;
    Texture texture;
    if (!MakeImage(texture.image, width, height, gfx::kUseSampled | gfx::kUseCopyTo,
                   kFormats[format], 1, std::uint32_t(copies.size()))) {
        DestroyTexture(texture);
        return false;
    }
    gfx::Buffer buffer = nullptr;
    std::uint64_t offset = 0;
    void* mapped = Staging(at, &buffer, &offset);
    if (!mapped) {
        DestroyTexture(texture);
        return false;
    }
    std::memcpy(mapped, data, std::size_t(at));
    for (gfx::BufferImageCopy& copy : copies) copy.offset += offset;
    Image& t = texture.image;
    g_.Record([&](gfx::Commands* cmd) {
        Transition(cmd, t, gfx::State::kCopyTo);
        cmd->CopyToImage(buffer, t.image, copies.data(), std::uint32_t(copies.size()));
        g_.Mark(cmd, kProfUpload);
        Transition(cmd, t, gfx::State::kSampled);
    });
    texture.replaced = 0x100u | (std::uint32_t(copies.size()) - 1) << 9;
    texture.bytes = at;
    *made = texture, *size_made = at;
    return true;
}

bool VulkanGsRenderer::UploadReplacement(std::uint64_t id, std::uint32_t format, std::uint32_t width,
                                         std::uint32_t height, std::uint32_t levels, const std::uint8_t* data,
                                         std::size_t bytes) {
    // (one that cannot be made at all - the format, or not even its first level there - leaves the one before it)
    if (format > 4 || (format != 0 && !g_.caps().bc) || width == 0 || height == 0) return false;
    if (bytes < (format == 0 ? std::uint64_t(width) * height * 4 : std::uint64_t((width + 3) / 4) * ((height + 3) / 4) * (format == 1 ? 8 : 16)))
        return false;
    Flush();
    auto old = replacements_.find(id);
    if (old != replacements_.end()) {
        replacement_bytes_ -= old->second.bytes;
        DestroyTexture(old->second);
        replacements_.erase(old);
        Resident(id, false);
    }
    Texture texture;
    std::uint64_t at = 0;
    if (!LevelledTexture(format, width, height, levels, data, bytes, &texture, &at)) return false;
    texture.last_used = frame_;
    replacement_bytes_ += at;
    replacements_[id] = texture;
    Resident(id, true);
    return true;
}

void VulkanGsRenderer::UploadTextureLevels(std::uint64_t key, std::uint32_t width, std::uint32_t height, std::uint32_t levels,
                                           const std::uint8_t* data, std::size_t bytes) {
    Texture texture;
    std::uint64_t at = 0;
    LetGoLevels(key);
    if (LevelledTexture(0, width, height, levels, data, bytes, &texture, &at)) levelled_[key] = texture;
}

void VulkanGsRenderer::LetGoLevels(std::uint64_t key) {
    const auto found = levelled_.find(key);
    if (found == levelled_.end()) return;
    Flush();
    DestroyTexture(found->second);
    levelled_.erase(found);
}

void VulkanGsRenderer::EvictReplacements() {
    if (replacement_bytes_ <= kReplacementBudget) return;
    // The longest undrawn first, down to three quarters of the budget; none
    // drawn this frame or the one before.
    std::vector<std::pair<std::uint64_t, std::uint64_t>> by_age;     // last_used, id
    for (const auto& [id, texture] : replacements_) by_age.emplace_back(texture.last_used, id);
    std::sort(by_age.begin(), by_age.end());
    for (const auto& [used, id] : by_age) {
        if (replacement_bytes_ <= kReplacementBudget / 4 * 3 || used + 2 > frame_) break;
        auto found = replacements_.find(id);
        replacement_bytes_ -= found->second.bytes;
        DestroyTexture(found->second);
        replacements_.erase(found);
        Resident(id, false);
    }
}

void VulkanGsRenderer::DestroyTexture(Texture texture) {
    // Recorded draws may still sample it: it goes after they have run.
    g_.AfterSubmit([this, texture]() mutable {
        for (gfx::Set& set : texture.sets)
            if (set) g_.FreeSet(pool_, set);
        if (texture.image.storage) g_.FreeSet(texture_storage_pool_, texture.image.storage);
        g_.Destroy(texture.image.view);
        g_.Destroy(texture.image.words);
        g_.Destroy(texture.image.image);
    });
}

Texture* VulkanGsRenderer::TextureImage(std::uint64_t key, std::uint32_t width, std::uint32_t height) {
    Texture& texture = textures_[key];
    texture.solid = false;
    // (Or none made of it yet: its memory was not to be had - asked for again.)
    if (texture.image.width != width || texture.image.height != height || !texture.image.view) {
        if (texture.image.image) g_.Submit("a texture resized");   // recorded draws may still sample it
        for (gfx::Set& set : texture.sets)
            if (set) {
                g_.FreeSet(pool_, set);
                set = nullptr;
            }
        if (texture.image.storage) g_.FreeSet(texture_storage_pool_, texture.image.storage);
        texture.image.storage = nullptr;
        DestroyImage(texture.image);
        auto pooled = texture_pool_.find(std::uint64_t(width) << 32 | height);
        if (pooled != texture_pool_.end() && !pooled->second.empty()) {
            texture = pooled->second.back();
            pooled->second.pop_back();
            --pooled_textures_;
            texture.solid = false;
            pooled_bytes_ -= std::min(pooled_bytes_, SpareBytes(texture));
            return &texture;
        }
        if (!MakeImage(texture.image, width, height,
                       gfx::kUseSampled | gfx::kUseCopyTo | gfx::kUseCopyFrom |
                           (decode_image_pipeline_ ? gfx::kUseStorage : 0)))
            return nullptr;
    }
    return &texture;
}

void VulkanGsRenderer::TextureFromMemory(std::uint64_t key, const GsTextureDecode& d) {
    Flush();                        // what is pending may sample the old contents
    // Mipmap levels below level 0, each at the left edge (gs.frag's Texel); a texture without its own, the ones
    // asked for made from level 0 (auto_levels: mipgen.comp, after the decode).
    const std::uint32_t levels = std::min(7u, std::max(1u, d.levels));
    const std::uint32_t made = levels == 1 && MakesTextureLevels() ? std::min(7u, std::max(1u, d.auto_levels)) : 1u;
    std::uint32_t height = 0;
    for (std::uint32_t n = 0; n < std::max(levels, made); ++n) height += std::max(1u, d.th >> n);
    Texture* texture = TextureImage(key, d.tw, height);
    if (!texture) return;
    // A deferred pass's draws sampled it already: they keep its image (and
    // their sets), retired once they have run; the new contents go into
    // another - the pass left open, not ended for the decode.
    if (pass_cmd_ && texture->image.image &&
        std::find(pass_sampled_.begin(), pass_sampled_.end(), texture->image.image) != pass_sampled_.end()) {
        const Texture old = *texture;
        *texture = Texture{};
        texture = TextureImage(key, d.tw, height);
        if (!texture || !texture->image.image) {
            if (texture) *texture = old;        // (no image to be had: the pass ends after all)
            else textures_[key] = old;
            texture = &textures_[key];
        } else {
            texture->replaced = old.replaced;
            texture->last_used = old.last_used;
            RetireTexture(old);
            ++g_renamed;
        }
    }
    texture->replacement = 0;
    Image& t = texture->image;
    // Straight into the image where it can be (see decode_image_pipeline_):
    // one barrier for what wrote local memory and the CLUT before, the
    // image's layout changes around the levels' dispatches - not a staging
    // buffer, a copy and two full barriers a level, which on an integrated
    // GPU were more than half its frame.
    const gfx::Set direct =
        decode_image_pipeline_ && (t.use & gfx::kUseStorage) ? TextureStorageSet(t) : nullptr;
    // (Through the linear buffer otherwise: no level larger than it holds.)
    if (!direct && std::uint64_t(d.tw) * d.th * 4 > kLinear) return;
    if (direct) {
        RecordBeside(t.image, d.clut != nullptr, [&](gfx::Commands* cmd) {
            MemoryBarrier(cmd);
            if (d.clut) {
                cmd->UpdateBuffer(clut_, 0, 1024, d.clut);
                MemoryBarrier(cmd);
            }
            drawn_ = DrawState{};
            Transition(cmd, t, gfx::State::kStorage);
            const gfx::Set sets[2] = {swizzle_set_, direct};
            cmd->BindPipeline(gfx::Point::kCompute, decode_image_pipeline_);
            cmd->BindSets(gfx::Point::kCompute, swizzle_image_layout_, 0, 2, sets);
            std::uint32_t y = 0;
            for (std::uint32_t n = 0; n < levels; ++n) {
                const std::uint32_t w = std::max(1u, d.tw >> n), h = std::max(1u, d.th >> n);
                DecodeParams params{n ? d.level_tbp[n] : d.tbp, n ? std::max(1u, d.level_tbw[n]) : d.tbw, d.psm,
                                    w, h, d.wms, d.wmt, d.minu >> n, d.maxu >> n, d.minv >> n, d.maxv >> n,
                                    d.texa_lo, d.ta1, d.csa};
                params.row0 = y;
                cmd->Push(swizzle_image_layout_, gfx::kComputeStage, 0, sizeof params, &params);
                ++g_dispatches;
                cmd->Dispatch((w + 7) / 8, (h + 7) / 8, 1);
                g_.Mark(cmd, kProfDecode);
                y += h;
            }
            if (made > 1) {
                // The levels made: each from the one above, written before it is read.
                cmd->BindPipeline(gfx::Point::kCompute, mipgen_pipeline_);
                std::uint32_t src_row = 0;
                for (std::uint32_t n = 1; n < made; ++n) {
                    MemoryBarrier(cmd);
                    const std::uint32_t sw = std::max(1u, d.tw >> (n - 1)), sh = std::max(1u, d.th >> (n - 1));
                    const std::uint32_t mg[6] = {std::max(1u, d.tw >> n), std::max(1u, d.th >> n), src_row, src_row + sh,
                                                 sw, sh};
                    cmd->Push(swizzle_image_layout_, gfx::kComputeStage, 0, sizeof mg, mg);
                    ++g_dispatches;
                    cmd->Dispatch((mg[0] + 7) / 8, (mg[1] + 7) / 8, 1);
                    src_row += sh;
                }
                g_.Mark(cmd, kProfDecode);
            }
            Transition(cmd, t, gfx::State::kSampled);
        });
        return;
    }
    RecordBeside(t.image, d.clut != nullptr, [&](gfx::Commands* cmd) {
        MemoryBarrier(cmd);
        if (d.clut) cmd->UpdateBuffer(clut_, 0, 1024, d.clut);
        MemoryBarrier(cmd);
        drawn_ = DrawState{};
        std::uint32_t y = 0;
        for (std::uint32_t n = 0; n < levels; ++n) {
            const std::uint32_t w = std::max(1u, d.tw >> n), h = std::max(1u, d.th >> n);
            const DecodeParams params{n ? d.level_tbp[n] : d.tbp, n ? std::max(1u, d.level_tbw[n]) : d.tbw, d.psm,
                                      w, h, d.wms, d.wmt, d.minu >> n, d.maxu >> n, d.minv >> n, d.maxv >> n,
                                      d.texa_lo, d.ta1, d.csa};
            cmd->BindPipeline(gfx::Point::kCompute, decode_pipeline_);
            cmd->BindSets(gfx::Point::kCompute, swizzle_layout_, 0, 1, &swizzle_set_);
            cmd->Push(swizzle_layout_, gfx::kComputeStage, 0, sizeof params, &params);
            ++g_dispatches;
            cmd->Dispatch((w + 7) / 8, (h + 7) / 8, 1);
            g_.Mark(cmd, kProfDecode);
            MemoryBarrier(cmd);
            Transition(cmd, t, gfx::State::kCopyTo);
            gfx::BufferImageCopy copy{};
            copy.row = w;
            copy.y = std::int32_t(y);
            copy.width = std::min(w, t.width);
            copy.height = std::min(h, t.height - y);
            cmd->CopyToImage(linear_, t.image, &copy, 1);
            g_.Mark(cmd, kProfDecode);
            y += h;
            // The next level's decode writes where this copy reads.
            if (n + 1 < levels) MemoryBarrier(cmd);
        }
        Transition(cmd, t, gfx::State::kSampled);
        MemoryBarrier(cmd);
    });
}

void VulkanGsRenderer::ClutFromMemory(const GsClutLoad& load) {
    Flush();                        // what is pending may draw the CLUT, or sample through the old one
    DecodeParams params{load.cbp, 1, load.cpsm, load.eight ? 256u : 16u, 1, 0, 0, 0, 0, 0, 0,
                        load.texa_lo, load.ta1, load.csa};
    params.mode = 1;
    g_.Record([&](gfx::Commands* cmd) {
        MemoryBarrier(cmd);
        drawn_ = DrawState{};
        cmd->BindPipeline(gfx::Point::kCompute, decode_pipeline_);
        cmd->BindSets(gfx::Point::kCompute, swizzle_layout_, 0, 1, &swizzle_set_);
        cmd->Push(swizzle_layout_, gfx::kComputeStage, 0, sizeof params, &params);
        cmd->Dispatch((params.tw + 7) / 8, 1, 1);
        g_.Mark(cmd, kProfDecode);
        MemoryBarrier(cmd);
    });
}

void VulkanGsRenderer::ClutRows(const std::uint32_t* clut, std::uint32_t rows) {
    rows &= 0xFFFF;
    if (!rows) return;
    Flush();                        // what is pending samples through the old rows
    g_.Record([&](gfx::Commands* cmd) {
        MemoryBarrier(cmd);
        for (std::uint32_t r = 0; r < 16;) {
            if (!(rows >> r & 1)) {
                ++r;
                continue;
            }
            std::uint32_t e = r;
            while (e < 16 && (rows >> e & 1)) ++e;
            cmd->UpdateBuffer(clut_, std::uint64_t(r) * 64, std::uint64_t(e - r) * 64, clut + r * 16);
            r = e;
        }
        MemoryBarrier(cmd);
    });
}

void VulkanGsRenderer::UploadTarget(std::uint32_t fbp, std::uint32_t fbw, std::uint32_t psm,
                                    const std::uint32_t* pixels, std::uint32_t width, std::uint32_t height) {
    Flush();                        // what is pending draws into the old contents first
    GsDrawState state;
    state.fbp = fbp;
    state.fbw = fbw;
    state.psm = psm;
    state.width = width;
    state.height = height;
    Image* t = TargetFor(state);
    if (!t) return;
    const std::uint32_t w = std::min(width, t->width), h = std::min(height, t->height);
    const std::uint64_t bytes = std::uint64_t(w) * h * 4;
    gfx::Buffer buffer = nullptr;
    std::uint64_t offset = 0;
    void* mapped = Staging(bytes, &buffer, &offset);
    if (!mapped) return;
    for (std::uint32_t y = 0; y < h; ++y)
        std::memcpy(static_cast<std::uint8_t*>(mapped) + std::size_t(y) * w * 4, pixels + std::size_t(y) * width,
                    std::size_t(w) * 4);
    g_.Record([&](gfx::Commands* cmd) {
        Transition(cmd, *t, gfx::State::kCopyTo);
        gfx::BufferImageCopy copy{};
        copy.offset = offset;
        copy.width = w;
        copy.height = h;
        cmd->CopyToImage(buffer, t->image, &copy, 1);
        g_.Mark(cmd, kProfUpload);
    });
}

void VulkanGsRenderer::ReleaseTexture(std::uint64_t key) {
    LetGoLevels(key);
    surfaces_.erase(key);
    auto found = textures_.find(key);
    if (found == textures_.end()) return;
    Flush();
    Texture texture = found->second;
    textures_.erase(found);
    RetireTexture(texture);
}

void VulkanGsRenderer::UploadMesh(std::uint64_t key, const void* quads, std::size_t quad_count,
                                  const std::uint32_t* indices, std::size_t index_count) {
    if (!DrawsMeshes() || !quad_count) return;
    ReleaseMesh(key);
    Mesh mesh;
    // (the vertices, then the indices, in one place: 256-byte aligned, a storage buffer's offset)
    const std::uint64_t vertex_bytes = quad_count * 16, index_at = (vertex_bytes + 255) & ~std::uint64_t(255);
    std::uint64_t offset = 0;
    mesh.block = MeshPlace(index_at + index_count * 4, &offset);
    if (!mesh.block) {
        static int told = 0;
        if (told++ < 5) std::fprintf(stderr, "[ps2gpu] a mesh not uploaded: no mesh memory (%zu meshes)\n", meshes_.size());
        return;
    }
    std::uint8_t* at = static_cast<std::uint8_t*>(mesh.block->mapped) + offset;
    std::memcpy(at, quads, vertex_bytes);
    if (index_count) std::memcpy(at + index_at, indices, index_count * 4);
    // (these bytes now, and the block not at every submission, where the host's memory is copied to the GPU)
    g_.HostWrote(mesh.block->buffer, offset, index_at + index_count * 4);
    render_census::Mesh(key, quads, quad_count);
    render_census::Add(render_census::kMeshes);
    render_census::Add(render_census::kMeshBytes, vertex_bytes + index_count * 4);
    {
        // (its first two vertices are the kept ones' places: empty)
        const float* q = static_cast<const float*>(quads);
        float least = 128.0f;
        for (std::size_t v = 8; v + 4 <= quad_count; v += 4) least = q[v * 4 + 11] >= 0.0f ? std::min(least, q[v * 4 + 11]) : 0.0f;
        mesh.room_alpha = quad_count > 8 ? least : 0.0f;
    }
    mesh.vertex_offset = offset;
    mesh.vertex_bytes = vertex_bytes;
    mesh.index_offset = offset + index_at;
    mesh.index_count = std::uint32_t(index_count);
    meshes_[key] = std::move(mesh);
}

void VulkanGsRenderer::ReleaseMesh(std::uint64_t key) {
    auto found = meshes_.find(key);
    if (found == meshes_.end()) return;
    Flush();
    Mesh mesh = std::move(found->second);
    meshes_.erase(found);
    RetireMesh(std::move(mesh));
}

gfx::SetPool VulkanGsRenderer::MeshPool(bool another) {
    if (!another && !mesh_pools_.empty()) return mesh_pools_.back();
    const gfx::SetPoolSize sizes[2] = {{gfx::Binding::kStorageBuffer, 4096}, {gfx::Binding::kStorageBufferDynamic, 4096}};
    const gfx::SetPool pool = g_.MakeSetPool(4096, sizes, 2, true);
    if (!pool) return nullptr;
    mesh_pools_.push_back(pool);
    return pool;
}

/* A set 3 from the mesh pools (the last one, or a new one when that is full; the earlier ones tried too - sets
   freed there by meshes released). */
gfx::Set VulkanGsRenderer::MeshSet(gfx::SetPool* pool) {
    for (size_t i = mesh_pools_.size(); i-- > 0;)
        if (const gfx::Set set = g_.MakeSet(mesh_pools_[i], mesh_set_layout_)) {
            *pool = mesh_pools_[i];
            return set;
        }
    const gfx::SetPool another = MeshPool(true);
    const gfx::Set set = another ? g_.MakeSet(another, mesh_set_layout_) : nullptr;
    if (set) *pool = another;
    return set;
}

VulkanGsRenderer::MeshBlock* VulkanGsRenderer::MeshPlace(std::uint64_t bytes, std::uint64_t* offset) {
    const std::uint64_t aligned = (bytes + 255) & ~std::uint64_t(255);
    MeshBlock* block = mesh_blocks_.empty() ? nullptr : mesh_blocks_.back();
    if (!block || block->used + aligned > block->size) {
        block = new MeshBlock;
        block->size = std::max<std::uint64_t>(std::uint64_t(32) << 20, aligned);
        block->buffer = Buffer(block->size, gfx::kUseStorage | gfx::kUseIndices, &block->mapped);
        if (!block->buffer) {
            delete block;
            return nullptr;
        }
        mesh_blocks_.push_back(block);
    }
    *offset = block->used;
    block->used += aligned;
    ++block->live;
    return block;
}

// A mesh in `block` gone (its draws run): the block let go when none is left and it is not the one filled.
void VulkanGsRenderer::MeshLetGo(MeshBlock* block) {
    if (--block->live || block == mesh_blocks_.back()) return;
    mesh_blocks_.erase(std::find(mesh_blocks_.begin(), mesh_blocks_.end(), block));
    g_.Destroy(block->buffer);
    delete block;
}

void VulkanGsRenderer::RetireMesh(Mesh mesh) {
    // Recorded draws may still read it: it goes after they have run.
    g_.AfterSubmit([this, mesh]() mutable {
        for (auto& e : mesh.sets)
            if (e.set) g_.FreeSet(e.pool, e.set);
        for (auto& e : mesh.large_sets)
            if (e.set) g_.FreeSet(e.pool, e.set);
        if (mesh.block) MeshLetGo(mesh.block);
    });
}

void VulkanGsRenderer::DrawMeshWith(const GsDrawState& state, std::uint64_t key, const MeshCall& call) {
    auto found = meshes_.find(key);
    if (found == meshes_.end() || !DrawsMeshes() || !call.header) return;
    if (call.program == kMeshCharacters && !mesh_chars_vert_) return;
    if (call.program == kMeshRenderWare && !mesh_rw_vert_) return;
    Mesh& mesh = found->second;
    RecordShuffle();
    Flush();                            // (what was drawn before it, first)
    // The header into the vertex ring (as a storage buffer), set 3 for its chunk: the room's 512 bytes, the
    // characters' kMeshHeaderMost floats' worth (the descriptor's range; what is written, the header's own).
    // (RenderWare's headers fit the room's range - but a skinned batch's, with its palette)
    const bool large = call.program == kMeshCharacters || (call.program == kMeshRenderWare && call.header_floats > kMeshHeaderFloats);
    const std::uint64_t range = large ? kMeshHeaderMost * 4 : kMeshHeaderFloats * 4;
    const std::size_t floats = std::min<std::size_t>(call.header_floats, range / 4);
    gfx::Buffer chunk = nullptr;
    std::uint64_t offset = 0;
    void* at = Vertices(range, &chunk, &offset);
    if (!at) return;
    std::memcpy(at, call.header, floats * 4);
    // (the enhancements the game made the draw for: its header's ext, y)
    const std::size_t ext = large ? kMeshCharactersExt : kMeshRoomExt;
    std::uint32_t enhancements = 0;
    if (floats > ext + 1) std::memcpy(&enhancements, call.header + ext + 1, 4);
    if (!DrawsEnhancedMeshes() || call.program == kMeshRenderWare) enhancements = 0;    // (RenderWare's: none yet)
    auto& sets = large ? mesh.large_sets : mesh.sets;
    gfx::Set set = nullptr;
    for (const auto& e : sets)
        if (e.chunk == chunk) set = e.set;
    if (!set) {
        gfx::SetPool pool = nullptr;
        set = MeshSet(&pool);
        if (!set) {
            static int told = 0;
            if (told++ < 5) std::fprintf(stderr, "[ps2gpu] a mesh draw dropped: no descriptor set (%zu meshes)\n", meshes_.size());
            return;
        }
        const gfx::SetWrite writes[2] = {
            gfx::SetWrite::Data(0, mesh.block->buffer, mesh.vertex_offset, mesh.vertex_bytes),
            gfx::SetWrite::Data(1, chunk, 0, range, gfx::Binding::kStorageBufferDynamic)};
        g_.WriteSet(set, writes, 2);
        sets.push_back(Mesh::Set{chunk, set, pool});
    }
    MeshDraw draw{&mesh, set, std::uint32_t(offset), call.program};
    draw.enhanced = enhancements != 0;
    if (call.program == kMeshRoom && floats > 7) {              // (gs_mesh.vert's: min(alpha, 128) by row 1's w, whole)
        const float least = mesh.room_alpha * call.header[7], most = 128.0f * call.header[7];
        if (least >= 1.0f && most < 256.0f) draw.alpha_least = std::uint32_t(least);
    } else if (call.program == kMeshCharacters && floats > 103) {
        std::memcpy(&draw.alpha_least, call.header + 103, 4);
        draw.alpha_least &= 0xFF;
    }
    if (render_census::On()) {
        if (call.program == kMeshRoom && floats > 7) render_census::MeshAlpha(key, call.header[7], &draw.alpha_low, &draw.alpha_high);
        if (call.program == kMeshCharacters && floats > 103) {      // (gs_mesh_chars.vert's misc.w)
            std::memcpy(&draw.alpha_low, call.header + 103, 4);
            draw.alpha_low = draw.alpha_high = draw.alpha_low & 0xFF;
        }
    }
    if (call.judged) {
        // (all its vertices but the two kept and the strips' first two, which end no triangle)
        const std::uint32_t vertices = std::uint32_t(mesh.vertex_bytes / 80);
        if (vertices < 5) return;
        draw.judged = (vertices - 4) * call.judged;
    } else if (call.indices) {
        if (!call.index_count) return;
        void* idx = Vertices(call.index_count * 4, &draw.indices, &draw.index_offset);
        if (!idx) return;
        std::memcpy(idx, call.indices, call.index_count * 4);
        draw.index_count = std::uint32_t(call.index_count);
    } else if (!mesh.index_count) {
        return;
    }
    // One batch of its own, through Flush (its target, pass, states as a batch of triangles'). What it
    // reads of its own target (feedback, the shader's blending): all of it - its place is the GPU's.
    if (std::FILE* list = call.program == kMeshRoom || call.program == kMeshCharacters ? DrawList() : nullptr)
        std::fprintf(list, "M %016llX %llX %d %d %d %d %d %u %d %u %u %d %u %d %d %u %u\n", static_cast<unsigned long long>(key),
                     static_cast<unsigned long long>(state.textured ? state.texture : 0), int(state.blend), int(state.a), int(state.b),
                     int(state.c), int(state.d), unsigned(state.fix), int(state.alpha_test), unsigned(state.atst), unsigned(state.aref),
                     int(state.depth), unsigned(state.ztst), int(state.depth_write), int(state.fog),
                     unsigned(state.textured ? state.wms : 0), unsigned(state.textured ? state.wmt : 0));
    state_ = state;
    read_all_ = true;
    mesh_draw_ = draw;
    Flush();
    mesh_draw_ = MeshDraw{};
}

void VulkanGsRenderer::RetireTexture(Texture texture) {
    texture.replacement = 0;
    // Recorded draws may still sample it: it goes after they have run - into
    // the pool, or away.
    if (texture.image.image && pooled_textures_ < kPooledTextures && pooled_bytes_ + SpareBytes(texture) <= TextureBudget() / 4) {
        ++pooled_textures_;
        pooled_bytes_ += SpareBytes(texture);
        g_.AfterSubmit([this, texture] {
            texture_pool_[std::uint64_t(texture.image.width) << 32 | texture.image.height].push_back(texture);
        });
        return;
    }
    g_.AfterSubmit([this, texture]() mutable {
        for (gfx::Set& set : texture.sets)
            if (set) g_.FreeSet(pool_, set);
        if (texture.image.storage) g_.FreeSet(texture_storage_pool_, texture.image.storage);
        g_.Destroy(texture.image.view);
        g_.Destroy(texture.image.words);
        g_.Destroy(texture.image.image);
    });
}

Image* VulkanGsRenderer::TargetFor(const GsDrawState& state) {
    Image& t = targets_[Key{state.fbp, state.fbw, state.psm}];
    if (t.image) return &t;
    const std::uint32_t own = OwnOf(state.fbp);
    if (!MakeImage(t, state.width, state.height,
                   gfx::kUseColour | gfx::kUseCopyFrom |
                       gfx::kUseCopyTo | gfx::kUseSampled | gfx::kUseStorage,
                   gfx::Format::kRgba8, own ? FineOf(own) : Fine(ScaleOf(state.width, state.fbp)))) {
        // (None: what asked goes without - a draw dropped, not one into an image half made. Asked again next time.)
        targets_.erase(Key{state.fbp, state.fbw, state.psm});
        static int told = 0;
        if (told++ < 5)
            std::fprintf(stderr, "[ps2gpu] no target of %ux%u made (FBP %X): what draws into it dropped\n",
                         state.width, state.height, state.fbp);
        return nullptr;
    }
    // Local memory starts as zeros.
    g_.Record([&](gfx::Commands* cmd) {
        Transition(cmd, t, gfx::State::kCopyTo);
        const float zero[4] = {};
        cmd->ClearColour(t.image, zero);
        g_.Mark(cmd, kProfClear);
    });
    return &t;
}

/* A target's copy, read by a batch drawing into it (its texture, or the blend's in the shader): an image of the
   target's own size in pixels - by its GS size alone, two targets of a size drawn at different scales shared one,
   and the larger's copy went past the smaller's image (into the images beside it). None made: null. */
Image* VulkanGsRenderer::FeedbackFor(const Image& t) {
    Image& copy = feedbacks_[{t.pw(), t.ph()}];
    if (copy.image) return &copy;
    if (!MakeImage(copy, t.width, t.height, gfx::kUseSampled | gfx::kUseCopyTo,
                   gfx::Format::kRgba8, t.fine())) {
        feedbacks_.erase({t.pw(), t.ph()});
        return nullptr;
    }
    return &copy;
}

Image* VulkanGsRenderer::DepthFor(std::uint32_t key, std::uint32_t width, std::uint32_t height, std::uint32_t own) {
    const Key place{key, width | own << 16, height};
    Image& d = depths_[place];
    if (d.image) return &d;
    if (!MakeImage(d, width, height,
                   gfx::kUseDepth | gfx::kUseCopyTo |
                       gfx::kUseCopyFrom | gfx::kUseSampled,
                   kDepthFormat, own ? FineOf(own) : Fine(ScaleOf(width, key & 0xFFFFu)))) {
        depths_.erase(place);
        static int told = 0;
        if (told++ < 5)
            std::fprintf(stderr, "[ps2gpu] no depth buffer of %ux%u made: what draws with it dropped\n", width, height);
        return nullptr;
    }
    // Local memory starts as zeros: the farthest Z.
    g_.Record([&](gfx::Commands* cmd) {
        Transition(cmd, d, gfx::State::kCopyTo);
        cmd->ClearDepthStencil(d.image, 0.0f, 0);
        g_.Mark(cmd, kProfClear);
    });
    return &d;
}

void VulkanGsRenderer::UploadDepth(std::uint32_t zbp, std::uint32_t width, std::uint32_t height,
                                   const std::uint32_t* z) {
    Flush();
    Image* d = DepthFor(zbp, width, height);
    if (!d) return;
    const std::uint64_t bytes = std::uint64_t(width) * height * 4;
    gfx::Buffer buffer = nullptr;
    std::uint64_t offset = 0;
    void* mapped = Staging(bytes, &buffer, &offset);
    if (!mapped) return;
    float* out = static_cast<float*>(mapped);
    for (std::size_t i = 0; i < std::size_t(width) * height; ++i) out[i] = DepthOfZ(z[i]);
    g_.Record([&](gfx::Commands* cmd) {
        Transition(cmd, *d, gfx::State::kCopyTo);
        gfx::BufferImageCopy copy{};
        copy.offset = offset;
        copy.aspect = gfx::kDepth;
        copy.width = width;
        copy.height = height;
        cmd->CopyToImage(buffer, d->image, &copy, 1);
        g_.Mark(cmd, kProfUpload);
    });
}

FlatEdges::Drawn VulkanGsRenderer::EdgesOf(const GsDrawState& state) const {
    FlatEdges::Drawn d;
    d.sprite = state.sprite;
    d.quads = Larger() && state.textured && !state.sprite && !state.texture_target;
    if (!d.sprite && !d.quads) return d;
    d.bilinear = state.bilinear;
    d.width = float(state.tw ? state.tw : 2048), d.height = float(state.th ? state.th : 2048);
    const std::uint32_t own = OwnOf(state.fbp);
    if (own) {
        const Fine fine = FineOf(own);
        d.own_size = true, d.across = fine.x, d.down = fine.y;
    } else {
        d.across = d.down = float(scale_);
        d.whole = scale_ > 1 && !state.texture_target && GpuWholeSprites();
    }
    return d;
}

void VulkanGsRenderer::DrawTriangles(const GsDrawState& state, const GsVertex* v, std::size_t count) {
    FlushScene();
    RecordShuffle();
    if (!SameBatch(state, state_)) Flush();
    // A primitive sampling the target it draws into, where the batch has
    // drawn already: the batch so far first (the next takes a new copy).
    const bool feedback = state.textured && state.texture_target && state.tex_fbp == state.fbp &&
                          state.tex_fbw == state.fbw && count >= 3;
    const bool shader_blend = ShaderBlend(state) && count >= 3;
    // An alpha test whose failing pixels still write (AFAIL FB_ONLY or
    // ZB_ONLY with depth written, RGB_ONLY) is drawn in two passes over the
    // batch - the passing pixels of all its primitives, then the failing
    // ones: a primitive over one drawn before it in the batch begins a batch
    // of its own, or the earlier one's failing pixels land on top of it
    // (Burnout 3's crash titles: the black outline drawn four times, the
    // letters' fill over them - the outline's soft edges came out on top, as
    // dark streaks through the letters).
    const bool depth_written = state.depth && state.depth_write;
    const bool two_pass = state.alpha_test && state.atst != 1 && count >= 3 &&
                          (((state.afail == 1 || state.afail == 2) && depth_written) || state.afail == 3);
    int x0 = 0, y0 = 0, x1 = 0, y1 = 0;
    if (feedback || shader_blend || two_pass) {
        float fx0 = 1e30f, fy0 = 1e30f, fx1 = -1e30f, fy1 = -1e30f;
        float u0 = 1e30f, v0 = 1e30f, u1 = -1e30f, v1 = -1e30f;
        const float tw = float(state.tw ? state.tw : 2048), th = float(state.th ? state.th : 2048);
        for (std::size_t i = 0; i < count; ++i) {
            fx0 = std::min(fx0, v[i].x);
            fy0 = std::min(fy0, v[i].y);
            fx1 = std::max(fx1, v[i].x);
            fy1 = std::max(fy1, v[i].y);
            const float q = v[i].q != 0.0f ? v[i].q : 1.0f;
            const float u = v[i].s / q * tw, w = v[i].t / q * th;
            u0 = std::min(u0, u);
            v0 = std::min(v0, w);
            u1 = std::max(u1, u);
            v1 = std::max(v1, w);
        }
        // The pixels it covers, and the texels it reads (two by two around
        // the coordinate when bilinear).
        x0 = int(std::floor(fx0));
        y0 = int(std::floor(fy0));
        x1 = int(std::ceil(fx1)) - 1;
        y1 = int(std::ceil(fy1)) - 1;
        const float b = state.bilinear ? 0.5f : 0.0f;
        const int tu0 = int(std::floor(u0 - b)), tv0 = int(std::floor(v0 - b));
        const int tu1 = int(std::ceil(u1 + b)) - 1, tv1 = int(std::ceil(v1 + b)) - 1;
        const auto overlaps = [&](int l, int t, int r, int bottom) {
            return drawn_any_ && r >= drawn_x0_ && l <= drawn_x1_ && bottom >= drawn_y0_ && t <= drawn_y1_;
        };
        if ((feedback && overlaps(tu0, tv0, tu1, tv1)) || ((shader_blend || two_pass) && overlaps(x0, y0, x1, y1)))
            Flush();
        // What the copy must hold: the texels as CLAMP leaves them.
        if (feedback) {
            const int w = int(tw), h = int(th);
            auto axis = [&](int lo, int hi, std::uint32_t mode, std::uint32_t min, std::uint32_t max, int size,
                            int* a, int* b) {
                if (mode == 1) lo = std::clamp(lo, 0, size - 1), hi = std::clamp(hi, 0, size - 1);
                else if (mode == 2) lo = std::clamp(lo, int(min), int(max)), hi = std::clamp(hi, int(min), int(max));
                else if (mode == 3 || lo < 0 || hi >= size) return false;
                *a = lo;
                *b = hi;
                return true;
            };
            int ra = 0, rb = 0, rc = 0, rd = 0;
            if (axis(tu0, tu1, state.wms, state.minu, state.maxu, w, &ra, &rb) &&
                axis(tv0, tv1, state.wmt, state.minv, state.maxv, h, &rc, &rd))
                Reads(ra, rc, rb, rd);
            else
                read_all_ = true;
        }
        if (shader_blend) Reads(x0, y0, x1, y1);
    }
    state_ = state;
    if (feedback || shader_blend || two_pass) {
        if (!drawn_any_) {
            drawn_x0_ = x0;
            drawn_y0_ = y0;
            drawn_x1_ = x1;
            drawn_y1_ = y1;
        } else {
            drawn_x0_ = std::min(drawn_x0_, x0);
            drawn_y0_ = std::min(drawn_y0_, y0);
            drawn_x1_ = std::max(drawn_x1_, x1);
            drawn_y1_ = std::max(drawn_y1_, y1);
        }
        drawn_any_ = true;
    }
    float range[4] = {-1e9f, -1e9f, 1e9f, 1e9f};
    edges_.Of(EdgesOf(state), v, count, pending_.size(), range,
              [this](std::size_t at) { return at < ranges_.size() ? ranges_[at].range : nullptr; });
    Append(state, v, count, range);
}

/* A run of primitives in one state (the bridge's fast path, handed over as
   one): appended at once where none of what DrawTriangles does a primitive
   at a time applies - a target sampled as it is drawn, a blend in the
   shader, an alpha test in two passes, a sprite's or flat quad's range on a
   target drawn larger. Else each as DrawTriangles. */
void VulkanGsRenderer::DrawTriangleRun(const GsDrawState& state, const GsVertex* v, std::size_t per,
                                       std::size_t prims) {
    const bool feedback = state.textured && state.texture_target && state.tex_fbp == state.fbp &&
                          state.tex_fbw == state.fbw;
    const bool depth_written = state.depth && state.depth_write;
    const bool two_pass = state.alpha_test && state.atst != 1 &&
                          (((state.afail == 1 || state.afail == 2) && depth_written) || state.afail == 3);
    if (per < 3 || per % 3 || feedback || ShaderBlend(state) || two_pass || state.sprite ||
        (state.textured && !state.texture_target && Larger())) {
        for (std::size_t i = 0; i < prims; ++i) DrawTriangles(state, v + i * per, per);
        return;
    }
    FlushScene();
    RecordShuffle();
    if (!SameBatch(state, state_)) Flush();
    state_ = state;
    edges_.Apart();
    Append(state, v, per * prims, kNoRange.range);
}

void VulkanGsRenderer::Append(const GsDrawState& state, const GsVertex* v, std::size_t count, const float* range) {
    // The ranges kept in step with the vertices where this batch can read
    // them (the earlier vertices' given none, should the batch start without).
    VertexRange* range_out = nullptr;
    if (RangesWanted(state) || !ranges_.empty()) {
        const std::size_t behind = pending_.size() - ranges_.size();
        VertexRange* fill = ranges_.Grow(behind + count / 3 * 3);
        for (std::size_t i = 0; i < behind; ++i) fill[i] = kNoRange;
        range_out = fill + behind;
        for (std::size_t i = 0; i < count / 3 * 3; ++i)
            for (int n = 0; n < 4; ++n) range_out[i].range[n] = range[n];
    }
    PackedVertex* out = pending_.Grow(count / 3 * 3);
    for (std::size_t i = 0; i + 2 < count; i += 3) {
        for (int k = 0; k < 3; ++k, ++out) {
            // Flat shading takes the colour of the triangle's last vertex.
            const GsVertex& c = state.gouraud ? v[i + k] : v[i + 2];
            const GsVertex& p = v[i + k];
            out->x = p.x;
            out->y = p.y;
            out->r = c.r;
            out->g = c.g;
            out->b = c.b;
            out->a = c.a;
            out->s = p.s;
            out->t = p.t;
            out->q = p.q;
            out->z = p.z;
            out->fog = p.fog;
        }
    }
}

/* The batch, one of a clear's state (Flush), is one colour and one Z over all its scissor lets it reach - `area`, in the
   target's own pixels: what it writes, as a pass's clear. Its triangles: rectangles of two, as sprites come (each three corners of the same box), laid side by side or
   one, that cover the area by its size - none over another. */
bool VulkanGsRenderer::ClearsAll(const PackedVertex* v, std::size_t count, const Image& t, gfx::Rect* area, gfx::ClearValue* colour, gfx::ClearValue* z) {
    if (!count || count % 6 || count > 6 * 64) return false;
    const std::int32_t left = std::max(0, state_.scissor_x0), top = std::max(0, state_.scissor_y0);
    const std::int32_t right = std::min(std::int32_t(t.width), state_.scissor_x1 + 1), bottom = std::min(std::int32_t(t.height), state_.scissor_y1 + 1);
    if (left >= right || top >= bottom) return false;
    const std::int32_t k = std::int32_t(t.scale);
    *area = t.Pixels(left, top, right, bottom);
    float reached = float(left);            // (the area covered from the left by whole columns, or all by one)
    for (std::size_t i = 0; i < count; i += 6) {
        float x0 = v[i].x, x1 = x0, y0 = v[i].y, y1 = y0;
        for (std::size_t k = 0; k < 6; ++k) {
            const PackedVertex& p = v[i + k];
            if (p.r != v[0].r || p.g != v[0].g || p.b != v[0].b || p.a != v[0].a || p.z != v[0].z) return false;
            x0 = std::min(x0, p.x), x1 = std::max(x1, p.x), y0 = std::min(y0, p.y), y1 = std::max(y1, p.y);
        }
        std::uint32_t corners[2] = {};
        for (std::size_t k = 0; k < 6; ++k) {
            const PackedVertex& p = v[i + k];
            if ((p.x != x0 && p.x != x1) || (p.y != y0 && p.y != y1)) return false;
            corners[k / 3] |= 1u << ((p.x == x1 ? 1 : 0) + (p.y == y1 ? 2 : 0));
        }
        // (two halves of one box: three corners each, and all four between them, the diagonal shared)
        const std::uint32_t both = corners[0] & corners[1];
        if ((corners[0] | corners[1]) != 0xFu || (both != 0x9u && both != 0x6u)) return false;
        // (the first row and column of a larger picture: gs.vert's reach, or a rectangle from before 0)
        const float edge = k > 1 && !GpuEdgeReach() ? -0.5f : 0.0f;
        if (y0 > float(top) + (top ? -0.5f : edge) || y1 < float(bottom) || x0 > (i ? reached : float(left) + (left ? -0.5f : edge))) return false;
        reached = std::max(reached, x1);
    }
    if (reached < float(right)) return false;
    std::uint8_t c[3] = {v[0].r, v[0].g, v[0].b};
    for (int k = 0; k < 3; ++k) colour->colour[k] = float(Is16Bit(state_.psm) ? c[k] & 0xF8 : c[k]) / 255.0f;
    colour->colour[3] = float(v[0].a) / 255.0f;
    z->depth = DepthOfZ(v[0].z);
    return true;
}

/* A pass into `t` and `depth` (or their twins) begun, none being open: what they hold kept - but where the draw it is for,
   which waits in pending_, only clears it all (`clears_colour`, `clears_depth`): then the pass's own clear does that,
   `cleared` and `depth_cleared` saying what of it is done. */
void VulkanGsRenderer::OpenPass(gfx::Commands* cmd, Image* t, Image* depth, bool msaa, bool clears_colour, bool clears_depth,
                                bool* was_cleared, bool* depth_was_cleared) {
    bool cleared = false, depth_cleared = false;
    if (msaa && (t->msaa_stale || depth->msaa_stale)) ExpandTwins(cmd, *t, *depth);
    if (!msaa) {
        // (drawn into the image itself: its twin, if it has one, no longer the same)
        if (t->msaa) t->msaa_stale = true;
        if (depth->msaa) depth->msaa_stale = true;
    }
    g_msaa_quiet = msaa;
    if (msaa) {
        Transition(cmd, *t->msaa, gfx::State::kColourTarget);
        Transition(cmd, *depth->msaa, gfx::State::kDepthTarget);
    }
    Transition(cmd, *t, gfx::State::kColourTarget);
    gfx::Attachment colour;
    colour.view = t->view;
    Transition(cmd, *depth, gfx::State::kDepthTarget);
    gfx::Attachment z;
    z.view = depth->view;
    g_msaa_quiet = false;
    if (msaa) {
        // (the twins drawn into, resolved into the images as the pass ends: the colour averaged, the depth
        // and stencil sample 0's)
        colour.view = t->msaa->view;
        colour.resolve = t->view;
        z.view = depth->msaa->view;
        z.resolve = depth->view;
    }
    gfx::Pass pass;
    pass.area = {{0, 0}, {std::min(t->pw(), depth->pw()), std::min(t->ph(), depth->ph())}};
    pass.whole = pass.area.extent;
    pass.colour = &colour;
    pass.depth = pass.stencil = &z;
    pass_limit_ = pass.area = Within(pass);   // (a deferred pass's draws too, before it is begun)
    gfx::Rect area{};
    gfx::ClearValue clear_colour{}, clear_z{};
    open_cut_ = false;
    if ((clears_colour || clears_depth) && !msaa && (scene_clears_ ? ClearsAll(scene_clear_.data(), scene_clear_.size(), *t, &area, &clear_colour, &clear_z)
                                                                   : ClearsAll(pending_.data(), pending_.size(), *t, &area, &clear_colour, &clear_z))) {
        // (where a pass clears its images whole, as on Direct3D 11: a pass's own buffer, of use only where it is cleared, or all of one)
        area = Clip(area, pass.area);
        const bool all = std::memcmp(&area, &pass.area, sizeof area) == 0;
        if (area.extent.width && area.extent.height && (all || !g_.caps().clears_whole_images || (state_.fbp >= 512 && !clears_depth))) {
            cleared = clears_colour, depth_cleared = clears_depth;
            if (cleared) colour.load = gfx::Load::kClear, colour.clear = clear_colour;
            // (the stencil with it, to 0: the destination alpha test sets it anew where it is used)
            if (depth_cleared) z.load = gfx::Load::kClear, z.clear = clear_z;
            pass_limit_ = pass.area = area;
            open_cut_ = !all;
            ++g_pass_clears;
        }
    }
    ++g_passes;
    if (defer_passes_)
        pass_cmd_ = g_.BeginSecondary();
    if (pass_cmd_) {
        pass_colour_ = colour;
        pass_z_ = z;
        pass_area_ = pass.area;
        pass_x0_ = pass_y0_ = INT32_MAX;
        pass_x1_ = pass_y1_ = INT32_MIN;
        pass_drew_ = pass_depth_read_ = pass_depth_written_ = false;
        if (cleared || depth_cleared) {
            // (its images' whole as before; the area the clear's, which no draw after it goes past - open_cut_)
            pass_area_ = {{0, 0}, {std::min(t->pw(), depth->pw()), std::min(t->ph(), depth->ph())}};
            pass_x0_ = area.offset.x, pass_y0_ = area.offset.y;
            pass_x1_ = area.offset.x + std::int32_t(area.extent.width), pass_y1_ = area.offset.y + std::int32_t(area.extent.height);
            pass_drew_ = true, pass_depth_written_ = depth_cleared;
        }
        pass_sampled_.clear();
        drawn_ = DrawState{};           // (a secondary inherits no state)
    } else {
        BeginPass(cmd, pass);
        g_.Mark(cmd, kProfPassBegin);
    }
    open_target_ = t;
    open_depth_ = depth;
    open_msaa_ = msaa;
    *was_cleared = cleared, *depth_was_cleared = depth_cleared;
}

// ------------------------------------------------- the own renderer beside this one (scene_renderer.h)

bool VulkanGsRenderer::StartScene() {
    if (scene_) return true;
    // PS2HOST_TEST_SCENE=start: it cannot be started; =again: not a second time (a device lost).
    static const std::string fails = std::getenv("PS2HOST_TEST_SCENE") ? std::getenv("PS2HOST_TEST_SCENE") : "";
    static bool before = false;
    if (fails == "start" || (fails == "again" && before)) return false;
    before = true;
    const gfx::Set blank = SetFor(blank_, 7);
    auto scene = std::make_unique<SceneRenderer>(g_, set_layout_);
    if (!blank || !scene->Init(cache_, blank)) return false;
    scene_ = std::move(scene);
    scene_->SetSamples(msaa_samples_);
    return true;
}

void VulkanGsRenderer::ReleaseSceneMesh(std::uint64_t key) {
    if (!scene_) return;
    FlushScene();
    scene_->ReleaseMesh(key);
}

/* The own renderer's next draw is for this picture: what waits for another, or was drawn by this one, first. */
bool VulkanGsRenderer::SceneInto(const GsDrawState& state, bool reads) {
    if (scene_->Empty()) {
        Flush();                            // (what was drawn before it, first)
    } else if (state.fbp != scene_state_.fbp || state.fbw != scene_state_.fbw || state.psm != scene_state_.psm ||
               state.width != scene_state_.width || state.height != scene_state_.height || state.depth != scene_state_.depth ||
               state.zbp != scene_state_.zbp || state.scissor_x0 != scene_state_.scissor_x0 ||
               state.scissor_x1 != scene_state_.scissor_x1 || state.scissor_y0 != scene_state_.scissor_y0 ||
               state.scissor_y1 != scene_state_.scissor_y1 || scene_->Waiting() >= 1024 || reads || scene_->Reading() || scene_source_) {
        FlushScene();
    }
    if (scene_->Empty()) {
        scene_state_ = state;
        scene_picture_ = TargetFor(scene_state_);
        if (!scene_picture_) return false;
    }
    return true;
}

/* What it samples, and how: the image under the state's key, or the finer one in its place. False: there is none. */
bool VulkanGsRenderer::SceneImage(const GsDrawState& state, bool lit, scene::Material* material, SceneRenderer::Images* given, bool* finer) {
    SceneRenderer::Images& images = *given;
    scene::Material& m = *material;
    images.opaque = 128.0f / 255.0f;        // (this renderer's images: the console's alpha)
    if (m.textured) {
        auto found = textures_.find(state.texture);
        Texture* texture = found == textures_.end() ? nullptr : &found->second;
        Texture* detail = nullptr;
        if (texture && texture->replacement) {
            const std::uint64_t id = texture->replacement;
            auto replacement = replacements_.find(id);
            if (replacement != replacements_.end()) texture = &replacement->second, texture->last_used = frame_;
            if (lit) {
                auto material = materials_.find(id);
                auto with = material == materials_.end() ? replacements_.end() : replacements_.find(material->second);
                if (with != replacements_.end()) detail = &with->second, detail->last_used = frame_;
            }
        }
        if (const auto surface = detail ? surfaces_.end() : surfaces_.find(state.texture); surface != surfaces_.end())
            if (const auto with = replacements_.find(surface->second.id); with != replacements_.end()) {
                with->second.last_used = frame_;
                if (lit) detail = &with->second, images.kind = surface->second.kind;
            }
        if (state.mip && texture && !(texture->replaced & 0x100u))
            if (const auto levels = levelled_.find(state.texture); levels != levelled_.end()) {
                images.least_alpha = texture->solid ? 128 : 0;
                texture = &levels->second;
            }
        if (!texture || !texture->image.view) return false;
        const int clamps = (m.clamp_x ? 2 : 0) | (m.clamp_y ? 1 : 0);
        int sampler = 4 | clamps;
        *finer = (texture->replaced & 0x100u) != 0;
        if (state.mip && (texture->replaced & 0x100u) && levelled_.count(state.texture) &&
            texture == &levelled_[state.texture]) {
            m.filter = scene::Filter::kTaps;
            m.anisotropy = std::uint8_t(1u << std::min((state.tag >> 8) & 7u, 4u));
            sampler = 8 + clamps * 5;
        } else if (texture->replaced & 0x100u) {
            // (one with levels of its own, filtered by the GPU: the player's filter, or the game's own)
            const std::uint32_t chosen = (state.tag >> 11) & 3u;
            m.filter = chosen == 1u || (!chosen && !state.bilinear) ? scene::Filter::kNearest
                       : chosen == 2u ? scene::Filter::kBilinear : scene::Filter::kTrilinear;
            sampler = 8 + clamps * 5 + (chosen == 3u ? int(std::min((state.tag >> 8) & 7u, 4u)) : 0);
        } else {
            m.filter = state.bilinear ? scene::Filter::kGame : scene::Filter::kNearest;
            if (texture->solid) images.least_alpha = 128;
        }
        images.width = state.tw, images.height = state.th;
        images.image = SetFor(*texture, sampler);
        if (detail) images.detail = SetFor(*detail, 8 + clamps * 5 + (((state.tag >> 11) & 3u) == 3u ? int(std::min((state.tag >> 8) & 7u, 4u)) : 0));
        if (defer_passes_) {
            scene_sampled_.push_back(texture->image.image);
            if (detail) scene_sampled_.push_back(detail->image.image);
        }
    }
    return true;
}

void VulkanGsRenderer::DrawScene(const GsDrawState& state, const scene::Draw& given, const scene::Extra& extra) {
    if (!scene_ || !scene_->HasMesh(given.mesh)) return;
    const bool reads = scene::Reads(given.material);
    if (!SceneInto(state, reads)) return;
    const render_census::Timed timed(render_census::kRenderer, state.part);
    scene::Draw draw = given;
    scene::Material& m = draw.material;
    SceneRenderer::Images images;
    bool finer = false;
    if (!SceneImage(state, draw.thing.lit == scene::Thing::kPixels, &m, &images, &finer)) return;
    if (reads) {
        Image* copy = FeedbackFor(*scene_picture_);
        if (!copy) return;
        images.under = SampledSet(*copy);
        under_[0] = 0, under_[1] = 0, under_[2] = int(scene_picture_->width) - 1, under_[3] = int(scene_picture_->height) - 1;
    }
    if (m.soft > 0.0f) images.behind = SceneDepthSet();
    flat_before_ = false;
    scene_->Add(draw, extra, images, float(scene_picture_->width), float(scene_picture_->height));
    if (std::FILE* list = DrawList())
        std::fprintf(list, "S %016llX %llX %d %u %u %d %d %d %d %d\n", static_cast<unsigned long long>(draw.mesh),
                     static_cast<unsigned long long>(m.textured ? state.texture : 0), int(m.blend), unsigned(m.alpha_least),
                     unsigned(m.alpha_most), int(m.depth), int(m.depth_write), int(m.fogged), int(m.textured && m.clamp_x),
                     int(m.textured && m.clamp_y));
}

void VulkanGsRenderer::DrawSceneFlat(const GsDrawState& state, const scene::Flat& given, const GsVertex* v, std::size_t count) {
    if (!scene_ || count < 3) return;
    const bool waiting = !scene_->Empty();
    const bool reads = scene::Reads(given.material), other = given.material.textured && state.texture_target;
    if (!SceneInto(state, reads || other)) return;
    const render_census::Timed timed(render_census::kRenderer, state.part);
    // (its neighbours are those drawn with it: the same image the same way, nothing between)
    if (!waiting || scene_->Empty() || !flat_before_ || !SameBatch(state, flat_state_)) flat_edges_.Clear();
    flat_before_ = true, flat_state_ = state;
    scene::Flat flat = given;
    SceneRenderer::Images images;
    bool finer = false;
    Image* source = nullptr;
    if (flat.material.textured && state.texture_target) {
        // (a picture drawn before, in its own pixels)
        const auto found = targets_.find(Key{state.tex_fbp, state.tex_fbw, state.tex_target_psm});
        if (found == targets_.end() || &found->second == scene_picture_) return;
        source = &found->second;
        images.image = SampledSet(*source);
        images.opaque = 128.0f / 255.0f;
        const float x = float(source->pw()) / float(source->width), y = float(source->ph()) / float(source->height);
        images.width = float(state.tw) * x, images.height = float(state.th) * y;
        flat.material.filter = state.bilinear ? scene::Filter::kGame : scene::Filter::kNearest;
        flat.material.clamp_x = flat.material.clamp_y = true;
        flat.low[0] = flat.low[1] = 0;
        flat.high[0] = std::uint16_t(source->pw() - 1), flat.high[1] = std::uint16_t(source->ph() - 1);
        if (defer_passes_) scene_sampled_.push_back(source->image);
    } else if (!SceneImage(state, false, &flat.material, &images, &finer)) {
        return;
    }
    if (reads) {
        Image* copy = FeedbackFor(*scene_picture_);
        if (!copy) return;
        images.under = SampledSet(*copy);
        float low[2] = {v[0].x, v[0].y}, high[2] = {v[0].x, v[0].y};
        for (std::size_t i = 1; i < count; ++i)
            low[0] = std::min(low[0], v[i].x), low[1] = std::min(low[1], v[i].y), high[0] = std::max(high[0], v[i].x), high[1] = std::max(high[1], v[i].y);
        const int most[2] = {int(scene_picture_->width) - 1, int(scene_picture_->height) - 1};
        for (int l = 0; l < 2; ++l)
            under_[l] = int(std::clamp(std::floor(low[l]), 0.0f, float(most[l]))), under_[2 + l] = int(std::clamp(std::ceil(high[l]), 0.0f, float(most[l])));
    }
    float range[4] = {-1e9f, -1e9f, 1e9f, 1e9f};
    flat_edges_.Of(EdgesOf(state), v, count, scene_->Flats(), range, [this](std::size_t at) { return scene_->Kept(at); });
    scene::FlatVertex made[6];
    for (std::size_t at = 0; at + 2 < count; at += 6) {
        const std::size_t n = std::min<std::size_t>(count - at, 6) / 3 * 3;
        for (std::size_t i = 0; i < n; ++i) {
            const GsVertex& p = v[at + i];
            GsVertex c = state.gouraud ? p : v[at + i / 3 * 3 + 2];
            if (flat.plain) c.r = c.g = c.b = c.a = 128;
            if (Is16Bit(state.psm))             // (what a picture of five bits a colour takes: less is cut off, and cut the other way taken away)
                for (std::uint8_t* k : {&c.r, &c.g, &c.b})
                    *k = std::uint8_t(flat.material.blend == scene::Blend::kSubtract ? std::min(255, (*k + 7) / 8 * 8) : *k & 0xF8);
            made[i] = {{p.x, p.y, DepthOfZ(p.z)}, {c.r, c.g, c.b, c.a}, {p.s, p.t, p.q}, {range[0], range[1], range[2], range[3]}};
        }
        const bool larger = scene_picture_->scale > 1, first = scene_->Empty();
        scene_->AddFlat(flat, made, n, images, finer, larger, larger && GpuEdgeReach() ? 0.5f : 0.0f, float(scene_picture_->width),
                        float(scene_picture_->height));
        // (the first of a pass: perhaps its clear)
        const scene::Material& m = flat.material;
        const bool covers = PassClears() && !m.textured && (m.blend == scene::Blend::kNone || m.blend == scene::Blend::kDepthAlone) && m.depth == scene::DepthTest::kAlways && !reads &&
                            !m.alpha_least && m.alpha_most == 255 && !paint_mask_;
        if (covers && (first || (!scene_clear_.empty() && scene_->Waiting() == 1))) {
            scene_clear_depth_ = m.depth_write, scene_clear_colour_ = m.blend == scene::Blend::kNone;
            for (std::size_t i = 0; i < n; ++i) {
                const GsVertex &p = v[at + i], &c = state.gouraud ? p : v[at + i / 3 * 3 + 2];
                PackedVertex k{};
                k.x = p.x, k.y = p.y, k.r = c.r, k.g = c.g, k.b = c.b, k.a = c.a, k.z = p.z;
                scene_clear_.push_back(k);
            }
        }
    }
    scene_source_ = source;
}

/* `t` as it is, over the game's pixels from x0, y0 to x1, y1 and one around, into `copy`, to be sampled. */
void VulkanGsRenderer::CopyUnder(gfx::Commands* cmd, Image& t, Image& copy, int x0, int y0, int x1, int y1) {
    Transition(cmd, t, gfx::State::kCopyFrom);
    Transition(cmd, copy, gfx::State::kCopyTo);
    const auto across = [&](int x) { return std::clamp(x, 0, int(t.width) - 1); };
    const auto down = [&](int y) { return std::clamp(y, 0, int(t.height) - 1); };
    const gfx::Rect region = Clip(t.Pixels(across(x0 - 1), down(y0 - 1), across(x1 + 1) + 1, down(y1 + 1) + 1),
                                  gfx::Rect{{0, 0}, {std::min(t.pw(), copy.pw()), std::min(t.ph(), copy.ph())}});
    if (region.extent.width && region.extent.height) cmd->CopyImage(t.image, copy.image, region);
    g_.Mark(cmd, kProfFeedback);
    Transition(cmd, copy, gfx::State::kSampled);
}

/* What the own renderer was given, drawn into this one's picture: its pass gone on with, or begun. */
void VulkanGsRenderer::FlushScene() {
    if (!scene_ || scene_->Empty()) return;
    const render_census::Timed timed(render_census::kRenderer, scene_state_.part);
    state_ = scene_state_;
    Image* t = TargetFor(state_);
    if (t && world_ >= 0 && OwnOf(state_.fbp) >= kWorldOwn) world_drawn_ = true;
    Image* depth = t ? DepthFor(state_.depth ? state_.zbp : 0x10000u + state_.fbp, t->width,
                                state_.depth ? std::min(t->height, kDepthRows) : t->height, OwnOf(state_.fbp)) : nullptr;
    g_.RecordInPass([&](gfx::Commands* cmd) {
        bool read_depth = false, wrote_depth = false;
        if (!t || !depth) return;
        const bool reads = scene_->Reading();
        const bool msaa = msaa_samples_ > 1 && !defer_passes_ && !reads && Twins(*t, *depth);
        const bool past = open_target_ && open_cut_ && Reaches(*t);
        if (reads || open_target_ != t || open_depth_ != depth || open_msaa_ != msaa || past)
            EndPass(cmd, reads ? kEndFeedback : open_target_ != t ? kEndTarget : kEndDepth);
        if (reads) {
            Image* copy = FeedbackFor(*t);
            if (!copy) return;
            ++g_feedback, ++g_feedback_blend;
            CopyUnder(cmd, *t, *copy, under_[0], under_[1], under_[2], under_[3]);
        }
        if (scene_source_ && scene_source_->state != gfx::State::kSampled) {
            EndPass(cmd, kEndSource);
            Transition(cmd, *scene_source_, gfx::State::kSampled);
        }
        if (!open_target_) {
            bool colour = false, z = false;
            scene_clears_ = !scene_clear_.empty();
            OpenPass(cmd, t, depth, msaa, scene_clears_ && scene_clear_colour_, scene_clears_ && scene_clear_depth_, &colour, &z);
            scene_clears_ = false;
            if (colour || z) scene_->Skip();
        }
        gfx::Commands* into = pass_cmd_ ? pass_cmd_ : cmd;
        into->SetViewport({0, 0, t->own_x > 0 ? float(t->width) * t->own_x : float(t->pw()),
                           t->own_y > 0 ? float(t->height) * t->own_y : float(t->ph()), 0, 1});
        const std::int32_t x0 = std::max(0, state_.scissor_x0), y0 = std::max(0, state_.scissor_y0);
        const std::int32_t x1 = std::min(std::int32_t(t->width) - 1, state_.scissor_x1);
        const std::int32_t y1 = std::min(std::int32_t(std::min(t->height, depth->height)) - 1, state_.scissor_y1);
        const gfx::Rect sc = Clip(t->Pixels(x0, y0, std::max(x0, x1 + 1), std::max(y0, y1 + 1)), pass_limit_);
        into->SetScissor(sc);
        const std::uint32_t tag = render_census::Any() ? state_.part << 20 | 0x800u : (state_.fbp & 0x1FFu) << 20 | 0x800u;
        g_.MarkBefore(into, tag);
        g_.CountPixels(into, true, tag);
        g_draws += scene_->Record(into, msaa ? msaa_samples_ : 1, &read_depth, &wrote_depth);
        g_.CountPixels(into, false, tag);
        g_.Mark(into, kProfDraw, tag, true);
        if (pass_cmd_ && sc.extent.width && sc.extent.height) {
            pass_drew_ = true;
            for (gfx::Image image : scene_sampled_)
                if (std::find(pass_sampled_.begin(), pass_sampled_.end(), image) == pass_sampled_.end()) pass_sampled_.push_back(image);
            pass_x0_ = std::min(pass_x0_, sc.offset.x), pass_y0_ = std::min(pass_y0_, sc.offset.y);
            pass_x1_ = std::max(pass_x1_, sc.offset.x + std::int32_t(sc.extent.width));
            pass_y1_ = std::max(pass_y1_, sc.offset.y + std::int32_t(sc.extent.height));
            pass_depth_read_ |= read_depth, pass_depth_written_ |= wrote_depth;
        }
        drawn_ = DrawState{};               // (all that was set is another's now)
    });
    scene_->Drop();
    scene_sampled_.clear();
    scene_clear_.clear();
    scene_source_ = nullptr;
    flat_before_ = false;
}

void VulkanGsRenderer::Flush() {
    FlushScene();
    RecordShuffle();
    drawn_any_ = false;
    edges_.Clear();
    // What the batch reads of its own target (DrawTriangles), for its copy.
    const bool read_all = read_all_ || !read_any_;
    const int read_x0 = read_x0_, read_y0 = read_y0_, read_x1 = read_x1_, read_y1 = read_y1_;
    read_any_ = read_all_ = false;
    const Mesh* mesh = mesh_draw_.mesh;      // (DrawMesh's: its mesh, not pending_)
    if (pending_.empty() && !mesh) return;
    const render_census::Timed timed(render_census::kRenderer, state_.part);
    const std::uint64_t bytes = pending_.size() * sizeof(PackedVertex);
    gfx::Buffer vertex_buffer = nullptr;
    std::uint64_t vertex_offset = 0;
    if (!mesh) {
        void* vertex_data = Vertices(bytes, &vertex_buffer, &vertex_offset);
        if (!vertex_data) {
            pending_.clear();
            ranges_.clear();
            return;
        }
        std::memcpy(vertex_data, pending_.data(), bytes);
    }
    Image* t = TargetFor(state_);
    if (t && world_ >= 0 && OwnOf(state_.fbp) >= kWorldOwn) world_drawn_ = true;
    if (!t) {
        pending_.clear();
        ranges_.clear();
        return;
    }
    // The ranges (gs.vert): read only on a target drawn larger (gs.frag's
    // snap) - there the batch's own, or the one that keeps nothing in for
    // all its vertices (stride 0). Elsewhere nothing reads them: the
    // vertices' own buffer stands in (stride 0), bound with them once a
    // chunk of the ring as before.
    gfx::Buffer range_buffer = vertex_buffer;   // (stride 0: one for all)
    std::uint64_t range_offset = 0;
    const bool ranges_read = !mesh && state_.textured && t->scale > 1;
    const bool own_ranges = ranges_read && !ranges_.empty() && ranges_.size() == pending_.size();
    if (own_ranges) {
        const std::uint64_t range_bytes = ranges_.size() * sizeof(VertexRange);
        void* range_data = Vertices(range_bytes, &range_buffer, &range_offset);
        if (!range_data) {
            pending_.clear();
            ranges_.clear();
            return;
        }
        std::memcpy(range_data, ranges_.data(), range_bytes);
    } else if (ranges_read) {
        if (!no_range_) {
            void* mapped = nullptr;
            if ((no_range_ = Buffer(sizeof kNoRange, gfx::kUseVertices, &mapped)))
                std::memcpy(mapped, &kNoRange, sizeof kNoRange);
        }
        range_buffer = no_range_ ? no_range_ : vertex_buffer;     // (none made: the vertices' own stands in)
    }
    // A target's own depth buffer is keyed past any ZBP (which has 9 bits).
    // A depth buffer is kDepthRows tall whatever draws with it (a 16-bit
    // target is twice as tall: the same memory), so it is one image.
    Image* depth = DepthFor(state_.depth ? state_.zbp : 0x10000u + state_.fbp, t->width,
                            state_.depth ? std::min(t->height, kDepthRows) : t->height, OwnOf(state_.fbp));
    if (!depth) {
        pending_.clear();
        ranges_.clear();
        return;
    }
    Texture* texture = &blank_;
    std::uint64_t replaced_id = 0;
    if (state_.textured) {
        auto found = textures_.find(state_.texture);
        if (found != textures_.end()) texture = &found->second;
        replaced_id = texture->replacement;
        // Drawn as a texture pack's replacement.
        if (texture->replacement) {
            auto replacement = replacements_.find(texture->replacement);
            if (replacement != replacements_.end()) {
                texture = &replacement->second;
                texture->last_used = frame_;
            }
        }
    }
    // The shader addresses and filters texels itself (texelFetch), as the GS
    // does - but a texture pack's replacement in REPEAT or CLAMP, which the
    // GPU filters (ReplacementSampler), and MODERN filtering's levels (tag
    // bit 1: gs.frag's Bilinear, linear within a level, its texelFetch the same).
    const int sampler = (texture->replaced & 0x100u) && state_.wms < 2 && state_.wmt < 2
                            ? ReplacementSampler(state_)
                            : (state_.tag & 2u) ? 7 : 3;
    gfx::Set set = SetFor(*texture, sampler);
    // A native mesh's enhanced draw of a replacement with surface detail: the detail's set where set 2 is (a mesh
    // draw blends in no shader, draws no soft particle), gs.frag's LitShade told (blend_ops bit 27).
    gfx::Set material_set = nullptr;
    if (replaced_id && mesh_draw_.mesh && mesh_draw_.enhanced && !materials_.empty()) {
        auto material = materials_.find(replaced_id);
        if (material != materials_.end()) {
            auto detail = replacements_.find(material->second);
            if (detail != replacements_.end()) {
                detail->second.last_used = frame_;
                material_set = SetFor(detail->second, ReplacementSampler(state_));
            }
        }
    }
    // Render to texture: the target itself, or a copy when it is also drawn into.
    Image* source = nullptr;
    const Image* bound = &texture->image;   // what the shader reads (its size, gs.frag's ImageSize)
    bool copy_first = false;
    const bool shader_blend = ShaderBlend(state_);
    if (state_.textured && state_.texture_target) {
        auto found = targets_.find(Key{state_.tex_fbp, state_.tex_fbw, state_.tex_target_psm});
        if (found != targets_.end()) {
            source = &found->second;
            if (source == t) {
                feedback_ = FeedbackFor(*t);
                copy_first = feedback_ != nullptr;
                set = feedback_ ? SampledSet(*feedback_) : nullptr;      // (none: the batch dropped)
                if (feedback_) bound = feedback_;
            } else {
                set = SampledSet(*source);
                bound = source;
            }
        }
    }
    // Blending in the shader reads the target as the batch began: the copy.
    gfx::Set destination_set = nullptr;
    if (shader_blend) {
        if (!copy_first && set) {
            feedback_ = FeedbackFor(*t);
            copy_first = feedback_ != nullptr;
        }
        destination_set = copy_first ? SampledSet(*feedback_) : nullptr;
        if (!destination_set) set = nullptr;     // (no copy to blend with: the batch dropped)
    }
    // The profile's tag (Mark): the target, and its texture's kind -
    // none, a target (its FBP), memory - with the shader's own blending.
    const std::uint32_t tag = render_census::Any() ? state_.part << 20 | (state_.fbp >= 512 ? 1u << 14 : 0u) | (state_.textured ? 0x800u : 0u) :
                              (state_.fbp & 0x1FFu) << 20 | (state_.psm & 0x3Fu) << 14 |
                              (shader_blend ? 1u << 13 : 0u) |
                              (!state_.textured ? 0u : state_.texture_target ? (1u << 12) | (state_.tex_fbp & 0x1FFu) : 0x800u);
    FragmentParams params{};
    params.textured = state_.textured && (texture != &blank_ || source);
    params.tfx = std::uint32_t(state_.tfx);
    params.tcc = state_.tcc;
    params.atst = state_.alpha_test ? state_.atst : 1;
    params.aref = state_.aref;
    // The test "alpha not 0" where no pixel's can be 0: none is made, and the GPU leaves out what is hidden before shading it.
    // The texture's texels are all 0x80 or more and the vertices' alphas 2 or more, so gs.frag's product - the texel, a
    // shade less by its filter's rounding, times the vertex's, over 128, less its fraction - is 1 or more; the other
    // functions' no less. PS2HOST_SOLID=0: every test as asked.
    static const bool solid_known = [] { const char* e = std::getenv("PS2HOST_SOLID"); return !e || *e != '0'; }();
    bool tested = state_.alpha_test && state_.atst != 1;
    if (tested && solid_known && state_.aref == 0 && (state_.atst == 7 || state_.atst == 6) && !source &&
        (!params.textured || (texture->solid && !replaced_id))) {
        std::uint32_t least = mesh_draw_.alpha_least;
        if (!mesh) {
            least = 255;
            for (std::size_t i = 0; i < pending_.size() && least > 1; ++i) least = std::min<std::uint32_t>(least, pending_[i].a);
        }
        if (least >= 2) tested = false, params.atst = 1;
    }
    // AFAIL: what a pixel failing the alpha test still writes. Drawn as up to
    // two passes - the passing pixels with everything, then the failing ones
    // with what AFAIL keeps (the shader's mode 0 drops failing pixels, 1
    // passing ones, 2 none).
    struct Pass { std::uint32_t mode; bool depth_write; std::uint32_t write_mask; };
    const bool depth_write = state_.depth && state_.depth_write;
    const std::uint32_t kept = KeptBits(state_.fbmsk, state_.psm);
    const std::uint32_t mask = WriteMask(kept);
    // A channel FBMSK masks only in part is drawn exactly with two logic ops -
    // which replace blending, so only where the blend leaves the source as it
    // is (Burnout 3's race writes two bits of each half of its frame's pixels
    // through a 16-bit view). Otherwise the channel is written whole.
    const bool source_only = !state_.blend || (state_.a == state_.b && state_.d == BlendColour::Source) ||
                             (state_.a == BlendColour::Source && state_.b == BlendColour::Zero &&
                              state_.c == BlendAlpha::Fix && state_.fix == 0x80 && state_.d == BlendColour::Zero);
    const bool logic = !g_masks_in_shader && PartlyMasked(kept) && source_only;
    std::vector<Pass> passes;
    if (!tested) {
        passes = {{2, depth_write, mask}};
    } else {
        switch (state_.afail) {
            case 0: passes = {{0, depth_write, mask}}; break;                                   // KEEP
            case 1:                                                                              // FB_ONLY
                if (depth_write) passes = {{0, true, mask}, {1, false, mask}};
                else passes = {{2, false, mask}};
                break;
            case 2:                                                                              // ZB_ONLY
                passes = {{0, depth_write, mask}};
                if (depth_write) passes.push_back({1, true, 0});
                break;
            default: passes = {{0, depth_write, mask}, {1, false, mask & 0x7u}}; break;          // RGB_ONLY
        }
    }
    params.fge = state_.fog;
    params.fogcol = state_.fogcol;
    params.fix_factor = state_.c == BlendAlpha::Fix;
    params.fix = state_.fix;
    params.bilinear = std::uint32_t(state_.bilinear) | (source ? 0u : state_.mip);   // gs.frag's Mip
    params.wms = state_.wms;
    params.wmt = state_.wmt;
    params.minu = state_.minu;
    params.maxu = state_.maxu;
    params.minv = state_.minv;
    params.maxv = state_.maxv;
    params.tw = state_.tw;
    params.th = state_.th;
    params.tex_format = source ? state_.tex_format : texture->replaced;     // gs.frag's Replaced
    params.texa = (state_.ta0 & 0xFFu) | (state_.ta1 & 0xFFu) << 8 | (state_.aem ? 1u : 0u) << 16;
    params.image_size = (bound->pw() & 0xFFFFu) | bound->ph() << 16;
    params.scale = source ? source->scale : 1;
    if (source && source->own_x > 0) {
        // (one in a size of its own: read as a texture finer than the GS's is, by hand - no edge wrapped to)
        params.scale = 1;
        params.tex_format = 0x100u;
        params.tw = source->width, params.th = source->height;
        if (params.wms < 2) params.wms = 2, params.minu = 0, params.maxu = source->width - 1;
        if (params.wmt < 2) params.wmt = 2, params.minv = 0, params.maxv = source->height - 1;
    }
    params.blend_ops = std::uint32_t(state_.a) | std::uint32_t(state_.b) << 2 | std::uint32_t(state_.c) << 4 |
                       std::uint32_t(state_.d) << 6;
    if (!state_.blend && shader_blend) {
        // (Only for FBMSK, MaskedInShader: the source as it is - (Cs - 0) * 128 >> 7 + 0.)
        params.blend_ops = std::uint32_t(BlendColour::Source) | std::uint32_t(BlendColour::Zero) << 2 |
                           std::uint32_t(BlendAlpha::Fix) << 4 | std::uint32_t(BlendColour::Zero) << 6;
        params.fix = 0x80;
    }
    if (state_.textured && t->scale > 1) params.blend_ops |= (t->scale & 0xFFu) << 8;
    if (Is16Bit(state_.psm)) params.blend_ops |= 1u << 16;    // gs.frag: colour cut to five bits a channel
    if (state_.tag & 1u) params.blend_ops |= 1u << 19;          // gs.frag: the paint's Fresnel term
    if (state_.tag & 2u) params.blend_ops |= 1u << 20;          // gs.frag: modern texture filtering
    params.blend_ops |= ((state_.tag >> 8) & 7u) << 22 |       // ...its taps, and the player's filter
                        ((state_.tag >> 11) & 3u) << 25;
    if ((state_.tag & 4u) && !ShaderBlend(state_) && SceneDepthSet()) {
        params.blend_ops |= 1u << 21;                           // gs.frag: a soft particle
        params.soft = state_.tag >> 16;
    }
    params.blend_ops |= std::uint32_t(Blender16(state_)) << 17;     // gs.frag: S for the blender
    if (material_set) params.blend_ops |= 1u << 27;                 // gs.frag: the surface detail in set 2
    const std::uint32_t count = !mesh ? std::uint32_t(pending_.size())
                                : mesh_draw_.judged ? mesh_draw_.judged : mesh_draw_.indices ? mesh_draw_.index_count : mesh->index_count;
    if (render_census::On()) {
        std::uint32_t low = mesh_draw_.alpha_low, high = mesh_draw_.alpha_high;
        if (!mesh) low = 255, high = 0;
        for (std::size_t i = 0; i < pending_.size(); ++i)
            low = std::min<std::uint32_t>(low, pending_[i].a), high = std::max<std::uint32_t>(high, pending_[i].a);
        render_census::Add(render_census::Draw{&state_, mesh, std::uint32_t(mesh_draw_.program), count, std::uint32_t(passes.size()),
                                               t->scale, mesh && mesh_draw_.indices, shader_blend, copy_first,
                                               mesh && mesh_draw_.enhanced, bound->width, bound->height, low, high});
    }
    // (a clear by its state: one colour over all, nothing of the target kept or asked - SetPassClears)
    const bool clears = PassClears() && !mesh && !params.textured && !shader_blend && !state_.date && source_only &&
                        !state_.pabe && !state_.fog && !(state_.tag & 7u) && !paint_mask_ && passes.size() == 1 &&
                        passes[0].mode == 2 && (!state_.depth || state_.ztst == 1);
    // (its colour too: every bit written - of a pass's own 16-bit buffer, whose other bits are 0 from its start, those it
    // has. A frame's own clear keeps red's lowest bit, FBMSK 1: its colour is drawn, its depth cleared)
    const bool clears_colour = clears && (kept == 0 || (state_.fbp >= 512 && Is16Bit(state_.psm) && kept == ~0x80F8F8F8u));
    static int complaints = 0;
    if (!set && complaints < 5) {
        ++complaints;
        std::fprintf(stderr, "[ps2gpu] a batch was dropped: no descriptor set\n");
    }
    if (set) {
        g_.RecordInPass([&](gfx::Commands* cmd) {
            // Barriers and copies cannot go inside a rendering pass: a batch
            // needing one, or drawing elsewhere, ends the open pass first.
            // MSAA: into the pair's twins - not a draw reading its own target or DATE's (single-sampled)
            const bool msaa = msaa_samples_ > 1 && !defer_passes_ && !state_.date &&
                              !copy_first && !shader_blend && source != t && Twins(*t, *depth);
            const bool outside = state_.date || copy_first ||
                                 (source && source->state != gfx::State::kSampled);
            const bool past = open_target_ && open_cut_ && Reaches(*t);
            if (outside || open_target_ != t || open_depth_ != depth || open_msaa_ != msaa || past)
                EndPass(cmd, state_.date ? kEndDate : copy_first ? kEndFeedback : outside ? kEndSource
                             : open_target_ != t ? kEndTarget : kEndDepth);
            if (state_.date) DateSetup(cmd, *t, *depth, state_.datm);
            if (copy_first) {
                ++g_feedback;
                if (shader_blend && source != t) ++g_feedback_blend;
                Transition(cmd, *t, gfx::State::kCopyFrom);
                Transition(cmd, *feedback_, gfx::State::kCopyTo);
                gfx::Rect region{{0, 0}, {t->pw(), t->ph()}};
                if (!read_all) {
                    // The texels it reads and one around (rounding), in the image's pixels.
                    region = t->Pixels(std::clamp(read_x0 - 1, 0, int(t->width) - 1), std::clamp(read_y0 - 1, 0, int(t->height) - 1),
                                       std::clamp(read_x1 + 1, 0, int(t->width) - 1) + 1, std::clamp(read_y1 + 1, 0, int(t->height) - 1) + 1);
                }
                // (Within both images, whatever their sizes: FeedbackFor's is the target's.)
                region = Clip(region, gfx::Rect{{0, 0}, {std::min(t->pw(), feedback_->pw()),
                                                        std::min(t->ph(), feedback_->ph())}});
                if (region.extent.width && region.extent.height)
                    cmd->CopyImage(t->image, feedback_->image, region);
                g_.Mark(cmd, kProfFeedback);
                Transition(cmd, *feedback_, gfx::State::kSampled);
            }
            // Another target read as the texture: a texture's layout - also
            // when the copy above is the blend's in the shader, not this one
            // (it was left a target's, read as it was being drawn as one:
            // NVIDIA drew it right, the validation layer and a stricter
            // driver not).
            if (source && source != t)
                Transition(cmd, *source, gfx::State::kSampled);
            // (a clear with no pass open yet: the pass's own, below - and nothing left to draw)
            bool cleared = false, depth_cleared = false;
            if (!open_target_)
                OpenPass(cmd, t, depth, msaa, clears_colour, clears && depth_write, &cleared, &depth_cleared);
            if (cleared) {
                ++g_draws;
                g_.Mark(cmd, kProfDraw, tag, true);
                return;
            }
            // The pass's draws into its own command buffer, when deferred.
            if (pass_cmd_) cmd = pass_cmd_;
            if (!pass_cmd_ && drawn_.recording != g_.recording_id()) drawn_ = DrawState{g_.recording_id()};
            DrawState& d = drawn_;
            // The stencil: the destination alpha test (bit 1, the setup
            // pass's), else - once a game tags paint to be marked (tag bit 3,
            // its effects' screen-space reflections) - bit 2 set where the
            // paint is drawn and cleared where anything else is, so it holds
            // the paint left on top.
            if (state_.tag & 8u) paint_mask_ = true;
            const int stencil_test = state_.date ? 1 : paint_mask_ ? ((state_.tag & 1u) ? 2 : 3) : 0;
            const int depth_test = state_.depth ? 1 : 0;
            const int compare = int(state_.ztst & 3);
            const bool baked = g_.caps().states_in_pipelines;   // (these in the pipeline, below)
            if (!baked && d.depth_test != depth_test) cmd->SetDepthTest((d.depth_test = depth_test) != 0);
            if (!baked && d.stencil_test != stencil_test) {
                d.stencil_test = stencil_test;
                cmd->SetStencilTest(stencil_test != 0);
                // (off too: a pipeline's states left to the commands are set before it draws)
                if (stencil_test == 1) cmd->SetStencil({false, gfx::Compare::kEqual, 1, 0, 1});
                else cmd->SetStencil({stencil_test >= 2, gfx::Compare::kAlways, 0, stencil_test >= 2 ? 2u : 0u,
                                      stencil_test == 2 ? 2u : 0u});
            }
            if (!baked && d.compare != compare) cmd->SetDepthCompare(kDepthCompare[d.compare = compare]);
            if (d.sets[0] != set || d.sets[1] != clut_set_) {
                d.sets[0] = set;
                d.sets[1] = clut_set_;
                cmd->BindSets(gfx::Point::kGraphics, layout_, 0, 2, d.sets);
            }
            // Set 2: the copy blending in the shader reads, the scene's depth
            // for a soft particle, or the blank texture (bound all the same).
            gfx::Set set2 = destination_set ? destination_set : material_set;
            if (!set2) set2 = (state_.tag & 4u) && SceneDepthSet() ? SceneDepthSet() : SampledSet(blank_.image);
            if (set2 && d.set2 != set2) {
                d.set2 = set2;
                cmd->BindSets(gfx::Point::kGraphics, layout_, 2, 1, &set2);
            }
            const gfx::Viewport vp{0, 0, t->own_x > 0 ? float(t->width) * t->own_x : float(t->pw()),
                                   t->own_y > 0 ? float(t->height) * t->own_y : float(t->ph()), 0, 1};
            if (std::memcmp(&vp, &d.viewport, sizeof vp) != 0) {
                d.viewport = vp;
                cmd->SetViewport(vp);
            }
            const std::int32_t x0 = std::max(0, state_.scissor_x0), y0 = std::max(0, state_.scissor_y0);
            const std::int32_t x1 = std::min(std::int32_t(t->width) - 1, state_.scissor_x1);
            const std::int32_t y1 = std::min(std::int32_t(std::min(t->height, depth->height)) - 1, state_.scissor_y1);
            const gfx::Rect sc = Clip(t->Pixels(x0, y0, std::max(x0, x1 + 1), std::max(y0, y1 + 1)), pass_limit_);
            if (std::memcmp(&sc, &d.scissor, sizeof sc) != 0) {
                d.scissor = sc;
                cmd->SetScissor(sc);
            }
            if (pass_cmd_ && sc.extent.width && sc.extent.height) {
                pass_drew_ = true;
                if (std::find(pass_sampled_.begin(), pass_sampled_.end(), bound->image) == pass_sampled_.end())
                    pass_sampled_.push_back(bound->image);
                pass_x0_ = std::min(pass_x0_, sc.offset.x);
                pass_y0_ = std::min(pass_y0_, sc.offset.y);
                pass_x1_ = std::max(pass_x1_, sc.offset.x + std::int32_t(sc.extent.width));
                pass_y1_ = std::max(pass_y1_, sc.offset.y + std::int32_t(sc.extent.height));
                // (ZTST ALWAYS - the GS's way of not testing - or NEVER reads no depth.)
                pass_depth_read_ = pass_depth_read_ || (depth_test && compare >= 2) || stencil_test == 1;
                pass_depth_written_ = pass_depth_written_ || stencil_test >= 2;
            }
            // (drawn larger: a vertex on the top or left edge half a pixel out,
            // the larger picture's first row and column reached - gs.vert)
            const float size[3] = {float(t->width), float(t->height), t->scale > 1 && GpuEdgeReach() ? 0.5f : 0.0f};
            if (size[0] != d.size[0] || size[1] != d.size[1] || size[2] != d.size[2]) {
                d.size[0] = size[0];
                d.size[1] = size[1];
                d.size[2] = size[2];
                cmd->Push(layout_, gfx::kVertexStage, 0, 12, size);
            }
            // Without ranges read: the ring's chunk bound once, at its start,
            // the batch by its first vertex. With them: the batch's vertices
            // and ranges each where they are (the ranges' stride dynamic).
            std::uint32_t first = 0;
            if (mesh) {
                // The mesh's vertices and header (set 3), its triangles by index.
                d.vertices = d.ranges = nullptr;
                cmd->BindSets(gfx::Point::kGraphics, layout_, 3, 1, &mesh_draw_.set, 1, &mesh_draw_.offset);
                if (mesh_draw_.judged)
                    ;
                else if (mesh_draw_.indices)
                    cmd->BindIndices(mesh_draw_.indices, mesh_draw_.index_offset);
                else
                    cmd->BindIndices(mesh->block->buffer, mesh->index_offset);
            } else if (!own_ranges) {
                if (d.vertices != vertex_buffer || d.ranges != range_buffer) {
                    d.vertices = vertex_buffer;
                    d.ranges = range_buffer;
                    const gfx::Buffer buffers[2] = {vertex_buffer, range_buffer};
                    const std::uint64_t offsets[2] = {0, 0};
                    const std::uint64_t strides[2] = {sizeof(PackedVertex), 0};
                    cmd->BindVertexBuffers(2, buffers, offsets, baked ? nullptr : strides);
                }
                first = std::uint32_t(vertex_offset / sizeof(PackedVertex));
            } else {
                d.vertices = d.ranges = nullptr;
                const gfx::Buffer buffers[2] = {vertex_buffer, range_buffer};
                const std::uint64_t offsets[2] = {vertex_offset, range_offset};
                const std::uint64_t strides[2] = {sizeof(PackedVertex), sizeof(VertexRange)};
                cmd->BindVertexBuffers(2, buffers, offsets, baked ? nullptr : strides);
            }
            // PABE splits each pass again: blended where As >= 0x80 (the shader's
            // pabe 1), not blended below (pabe 2, the pipeline without blending).
            const bool split = state_.blend && state_.pabe;
            char label[160] = "";
            if (g_.caps().labels) {
                std::snprintf(label, sizeof label, "batch: FBP %X PSM %X into %p; texture %s %X; DATE %d, shader blend %d, copy %d",
                              unsigned(state_.fbp), unsigned(state_.psm), (void*)g_.NativeImage(t->image),
                              !state_.textured ? "none" : state_.texture_target ? "a target" : "memory",
                              unsigned(state_.texture_target ? state_.tex_fbp : 0), int(state_.date), int(shader_blend),
                              int(copy_first));
                cmd->LabelBegin(label);
            }
            for (const Pass& pass : passes) {
                for (std::uint32_t half = split ? 1 : 0; half <= (split ? 2u : 0u); ++half) {
                    std::uint32_t key = (PipelineKey(state_) & ~(0xFu << 9)) | ((~pass.write_mask & 0xFu) << 9);
                    if (half == 2) key &= 0xFu << 9;                // blending off
                    // Partly masked: AND with the kept bits, then OR the rest
                    // in (a channel this pass leaves alone keeps every bit).
                    std::uint32_t keep = kept;
                    for (int channel = 0; channel < 4; ++channel)
                        if (!(pass.write_mask >> channel & 1)) keep |= 0xFFu << (8 * channel);
                    for (std::uint32_t op = logic ? 1 : 0; op <= (logic ? 2u : 0u); ++op) {
                        const std::uint32_t op_key = op ? ((key & (0xFu << 9)) | op << 13) : key;
                        params.afail = pass.mode;
                        params.pabe = half;
                        params.logic = op;
                        // PS2HOST_GPU_UBERSHADER=1: every draw with the whole shader.
                        static const bool whole = std::getenv("PS2HOST_GPU_UBERSHADER") != nullptr;
                        const std::uint32_t full_key =
                            (whole ? op_key : op_key | ((~Features(params) & kFeatureBits) << kFeatureShift)) |
                            (!mesh ? 0u : mesh_draw_.program == kMeshCharacters ? kMeshCharactersKey
                                        : mesh_draw_.program == kMeshRenderWare ? kMeshRenderWareKey : kMeshVertices) |
                            (mesh && mesh_draw_.enhanced ? kMeshEnhancedKey : 0u) | (msaa ? kMsaaKey : 0u);
                        const int depth_write = pass.depth_write && op != 1 && !depth_cleared ? 1 : 0;
                        const gfx::Pipeline chosen =
                            baked ? BakedPipelineFor(full_key, Baked(depth_test, depth_write, compare, stencil_test, own_ranges))
                                  : PipelineFor(full_key);
                        if (!chosen) {
                            if (complaints < 5) {
                                ++complaints;
                                std::fprintf(stderr, "[ps2gpu] a batch was dropped: no pipeline\n");
                            }
                            continue;
                        }
                        if (d.pipeline != chosen) {
                            d.pipeline = chosen;
                            cmd->BindPipeline(gfx::Point::kGraphics, chosen);
                        }
                        if (depth_write) pass_depth_written_ = true;
                        if (!baked && d.depth_write != depth_write)
                            cmd->SetDepthWrite((d.depth_write = depth_write) != 0);
                        params.keep = keep;
                        cmd->Push(layout_, gfx::kFragmentStage, kFragmentOffset, sizeof params, &params);
                        ++g_draws;
                        // PS2HOST_GPU_NO_DRAW: a measure only - everything but the
                        // primitives' drawing recorded (a software device, as
                        // SwiftShader, then times the CPU's side, not its own).
                        static const bool no_draw = std::getenv("PS2HOST_GPU_NO_DRAW") != nullptr;
                        g_.MarkBefore(cmd, tag);
                        g_.CountPixels(cmd, true, tag);
                        if (!no_draw) {
                            if (mesh && !mesh_draw_.judged) cmd->DrawIndexed(count);
                            else cmd->Draw(count, first);
                        }
                        g_.CountPixels(cmd, false, tag);
                        g_.Mark(cmd, kProfDraw, tag, true);
                    }
                }
            }
            if (label[0]) cmd->LabelEnd();
        });
    }
    pending_.clear();
    ranges_.clear();
}

bool VulkanGsRenderer::ReadDepth(std::uint32_t zbp, std::uint32_t width, std::uint32_t height,
                                 std::vector<std::uint32_t>* z) {
    Flush();
    auto found = depths_.find(Key{zbp, width, height});
    if (found == depths_.end()) return false;
    Image& d = found->second;
    const std::uint64_t bytes = std::uint64_t(d.pw()) * d.ph() * 4;
    void* mapped = nullptr;
    const gfx::Buffer buffer = Buffer(bytes, gfx::kUseCopyTo, &mapped);
    if (!buffer) return false;
    g_.Run([&](gfx::Commands* cmd) {
        Transition(cmd, d, gfx::State::kCopyFrom);
        gfx::BufferImageCopy copy{};
        copy.aspect = gfx::kDepth;
        copy.width = d.pw();
        copy.height = d.ph();
        cmd->CopyToBuffer(d.image, buffer, copy);
        g_.Mark(cmd, kProfReadback);
    }, "a depth read-back");
    // Back to the GS's Z, a GS pixel each (the middle of each square).
    const float* in = static_cast<const float*>(mapped);
    z->resize(std::size_t(width) * height);
    for (std::uint32_t y = 0; y < height; ++y)
        for (std::uint32_t x = 0; x < width; ++x)
            (*z)[std::size_t(y) * width + x] =
                ZOfDepth(in[std::size_t(y * d.scale + d.scale / 2) * d.pw() + x * d.scale + d.scale / 2]);
    g_.Destroy(buffer);
    return true;
}

bool VulkanGsRenderer::ReadImage(Image& t, std::vector<std::uint32_t>* pixels) {
    Flush();
    const std::uint64_t bytes = std::uint64_t(t.width) * t.height * 4;
    void* mapped = nullptr;
    const gfx::Buffer buffer = Buffer(bytes, gfx::kUseCopyTo, &mapped);
    if (!buffer) return false;
    g_.Run([&](gfx::Commands* cmd) {
        Transition(cmd, t, gfx::State::kCopyFrom);
        gfx::BufferImageCopy copy{};
        copy.width = t.width;
        copy.height = t.height;
        cmd->CopyToBuffer(t.image, buffer, copy);
        g_.Mark(cmd, kProfReadback);
    }, "a texture read-back");
    pixels->assign(std::size_t(t.width) * t.height, 0);
    std::memcpy(pixels->data(), mapped, bytes);
    g_.Destroy(buffer);
    return true;
}

bool VulkanGsRenderer::ReadTexture(std::uint64_t key, std::vector<std::uint32_t>* pixels, std::uint32_t* width,
                                   std::uint32_t* height) {
    auto found = textures_.find(key);
    if (found == textures_.end() || !found->second.image.image) return false;
    *width = found->second.image.width;
    *height = found->second.image.height;
    return ReadImage(found->second.image, pixels);
}

bool VulkanGsRenderer::ReadTargetFull(std::uint32_t fbp, std::uint32_t fbw, std::uint32_t psm,
                                      std::vector<std::uint32_t>* pixels, std::uint32_t* width,
                                      std::uint32_t* height) {
    Flush();
    auto found = targets_.find(Key{fbp, fbw, psm});
    if (found == targets_.end()) return false;
    Image& t = found->second;
    const std::uint64_t bytes = std::uint64_t(t.pw()) * t.ph() * 4;
    void* mapped = nullptr;
    const gfx::Buffer buffer = Buffer(bytes, gfx::kUseCopyTo, &mapped);
    if (!buffer) return false;
    g_.Run([&](gfx::Commands* cmd) {
        Transition(cmd, t, gfx::State::kCopyFrom);
        gfx::BufferImageCopy copy{};
        copy.width = t.pw();
        copy.height = t.ph();
        cmd->CopyToBuffer(t.image, buffer, copy);
        g_.Mark(cmd, kProfReadback);
    }, "a target read-back");
    const std::uint32_t* from = static_cast<const std::uint32_t*>(mapped);
    pixels->assign(from, from + std::size_t(t.pw()) * t.ph());
    *width = t.pw();
    *height = t.ph();
    g_.Destroy(buffer);
    return true;
}

bool VulkanGsRenderer::LookAtTarget(std::uint32_t fbp, std::uint32_t fbw, std::uint32_t psm, std::uint32_t gs_rows,
                                    std::function<void(std::uint32_t, float)> seen) {
    constexpr std::uint32_t kRows = 12;
    auto found = targets_.find(Key{fbp, fbw, psm});
    if (found == targets_.end() || !found->second.image || found->second.state == gfx::State::kUndefined) return false;
    Kick();                                 // (what was drawn into it, before the copy)
    Image& t = found->second;
    const std::uint32_t width = t.pw(), rows = std::min(std::uint32_t(t.Down(std::int32_t(gs_rows))), t.ph());
    if (!width || rows < kRows) return false;
    void* mapped = nullptr;
    const gfx::Buffer buffer = Buffer(std::uint64_t(width) * kRows * 4, gfx::kUseCopyTo, &mapped);
    if (!buffer) return false;
    g_.Record([&](gfx::Commands* cmd) {
        const gfx::State was = t.state;
        g_msaa_quiet = true;                // (read alone)
        Transition(cmd, t, gfx::State::kCopyFrom);
        for (std::uint32_t i = 0; i < kRows; ++i) {
            gfx::BufferImageCopy copy{};
            copy.offset = std::uint64_t(width) * i * 4;
            copy.y = std::int32_t((2 * i + 1) * rows / (2 * kRows));
            copy.width = width;
            copy.height = 1;
            cmd->CopyToBuffer(t.image, buffer, copy);
        }
        Transition(cmd, t, was);
        g_msaa_quiet = false;
        g_.Mark(cmd, kProfReadback);
    });
    g_.AfterSubmit([this, buffer, mapped, width, seen = std::move(seen)] {
        const std::uint32_t* from = static_cast<const std::uint32_t*>(mapped);
        std::uint32_t most = 0;
        std::uint64_t sum = 0;
        for (std::uint32_t i = 0; i < width * kRows; ++i)
            for (int shift = 0; shift < 24; shift += 8) {
                const std::uint32_t c = from[i] >> shift & 0xFF;
                most = std::max(most, c), sum += c;
            }
        g_.Destroy(buffer);
        seen(most, float(double(sum) / (3.0 * width * kRows)));
    });
    return true;
}

bool VulkanGsRenderer::ReadTarget(std::uint32_t fbp, std::uint32_t fbw, std::uint32_t psm,
                                  std::vector<std::uint32_t>* pixels, std::uint32_t* width, std::uint32_t* height) {
    Flush();
    auto found = targets_.find(Key{fbp, fbw, psm});
    if (found == targets_.end()) return false;
    Image& t = found->second;
    const std::uint64_t bytes = std::uint64_t(t.pw()) * t.ph() * 4;
    void* mapped = nullptr;
    const gfx::Buffer buffer = Buffer(bytes, gfx::kUseCopyTo, &mapped);
    if (!buffer) return false;
    g_.Run([&](gfx::Commands* cmd) {
        Transition(cmd, t, gfx::State::kCopyFrom);
        gfx::BufferImageCopy copy{};
        copy.width = t.pw();
        copy.height = t.ph();
        cmd->CopyToBuffer(t.image, buffer, copy);
        g_.Mark(cmd, kProfReadback);
    }, "a target read-back");
    pixels->assign(std::size_t(t.width) * t.height, 0);
    {
        const std::uint32_t* from = static_cast<const std::uint32_t*>(mapped);
        for (std::uint32_t y = 0; y < t.height; ++y)
            for (std::uint32_t x = 0; x < t.width; ++x)
                (*pixels)[std::size_t(y) * t.width + x] =
                    t.own_x > 0 ? from[std::size_t(std::min(t.ph() - 1, std::uint32_t((float(y) + 0.5f) * t.own_y))) * t.pw() +
                                       std::min(t.pw() - 1, std::uint32_t((float(x) + 0.5f) * t.own_x))]
                                : from[std::size_t(y * t.scale + t.scale / 2) * t.pw() + x * t.scale + t.scale / 2];
    }
    *width = t.width;
    *height = t.height;
    g_.Destroy(buffer);
    return true;
}

VulkanGsRenderer::~VulkanGsRenderer() {
    if (!pipeline_workers_.empty()) {
        {
            std::lock_guard<std::mutex> hold(pipeline_lock_);
            pipeline_stop_ = true;
        }
        pipeline_wake_.notify_all();
        for (std::thread& worker : pipeline_workers_) worker.join();
    }
    for (const auto& [id, pipeline] : pipelines_made_)
        if (pipeline && (id >> 32 ? !baked_pipelines_.emplace(id, pipeline).second
                                  : !pipelines_.emplace(std::uint32_t(id), pipeline).second))
            g_.Destroy(pipeline);
    while (cache_saving_.load()) std::this_thread::sleep_for(std::chrono::milliseconds(1));
    g_.Submit();
    g_.WaitIdle();
    scene_shadows_.reset();
    scene_motion_.reset();
    scene_.reset();
    for (auto& [key, t] : levelled_) DestroyTexture(t);
    for (auto& [key, t] : targets_) DestroyImage(t);
    for (WorldImage& w : worlds_) DestroyImage(w.image);
    for (auto& [key, d] : depths_) DestroyImage(d);
    for (auto& [key, texture] : textures_) DestroyImage(texture.image);
    for (auto& [size, list] : texture_pool_)
        for (Texture& texture : list) DestroyImage(texture.image);
    DestroyImage(blank_.image);
    for (auto& [size, copy] : feedbacks_) DestroyImage(copy);
    for (auto& [id, replacement] : replacements_) DestroyImage(replacement.image);      // (a texture pack's)
    g_.LetGoSpareMemory();
    for (VertexRing* rings : {vertex_rings_, staging_rings_})
        for (int slot = 0; slot < gfx::Device::kSlots; ++slot)
        for (VertexChunk& chunk : rings[slot].chunks) {
            g_.Destroy(chunk.buffer);
        }
    for (auto& [key, pipeline] : pipelines_) g_.Destroy(pipeline);
    for (auto& [key, pipeline] : baked_pipelines_) g_.Destroy(pipeline);
    g_.Destroy(date_pipeline_);
    for (gfx::Sampler s : samplers_)
        g_.Destroy(s);
    g_.Destroy(pool_);
    g_.Destroy(set_layout_);
    g_.Destroy(clut_set_layout_);
    g_.Destroy(mesh_set_layout_);
    for (MeshBlock* block : mesh_blocks_) {
        g_.Destroy(block->buffer);
        delete block;
    }
    for (gfx::SetPool pool : mesh_pools_) g_.Destroy(pool);
    g_.Destroy(layout_);
    g_.Destroy(vert_);
    g_.Destroy(mesh_vert_);
    g_.Destroy(mesh_chars_vert_);
    g_.Destroy(mesh_rw_vert_);
    for (gfx::Shader m : {mesh_enh_vert_, mesh_chars_enh_vert_, frag_lit_, frag_blend_lit_})
        g_.Destroy(m);
    for (gfx::Pipeline p : msaa_expand_)
        g_.Destroy(p);
    g_.Destroy(msaa_expand_layout_);
    g_.Destroy(msaa_pool_);
    g_.Destroy(msaa_set_layout_);
    g_.Destroy(msaa_sampler_);
    g_.Destroy(frag_);
    g_.Destroy(frag_blend_);
    g_.Destroy(swizzle_pipeline_);
    g_.Destroy(shuffle_pipeline_);
    g_.Destroy(shuffle_layout_);
    g_.Destroy(shuffle_);
    // The swizzle and decode to and from images, the memory patch, depth out and back.
    for (gfx::Pipeline p : {swizzle_image_pipeline_, decode_image_pipeline_, mipgen_pipeline_, patch_pipeline_,
                         swizzle_depth_pipeline_, depth_load_pipeline_})
        g_.Destroy(p);
    for (gfx::PipelineLayout l : {swizzle_image_layout_, patch_layout_, swizzle_depth_layout_, depth_load_layout_})
        g_.Destroy(l);
    for (gfx::Shader m : {swizzle_image_, decode_image_, mipgen_, patch_, swizzle_depth_, depth_load_vert_, depth_load_frag_})
        g_.Destroy(m);
    for (gfx::SetLayout l : {image_set_layout_, depth_set_layout_})
        g_.Destroy(l);
    g_.Destroy(storage_pool_);
    for (auto& format : swizzle_image_specialised_)
        for (auto& direction : format)
            for (gfx::Pipeline pipeline : direction)
                g_.Destroy(pipeline);
    g_.Destroy(swizzle_layout_);
    g_.Destroy(swizzle_pool_);
    g_.Destroy(texture_storage_pool_);
    g_.Destroy(cache_);
    g_.Destroy(swizzle_set_layout_);
    g_.Destroy(swizzle_);
    g_.Destroy(decode_pipeline_);
    g_.Destroy(decode_);
    for (gfx::Buffer buffer : {gsmem_, linear_, clut_, tables_, no_range_}) g_.Destroy(buffer);
}

}  // namespace

std::uint64_t GpuBusyNanoseconds() { return g_gpu_ns.load(); }

std::string GpuProfileReport() {
    static const char* const kNames[kProfKinds] = {"other", "draws", "swizzle", "image<->linear", "memory copies",
                                                   "feedback copies", "decodes", "uploads", "clears", "DATE",
                                                   "read-backs", "effects", "passes begun", "passes ended", "MSAA filled"};
    std::uint64_t total = 0, ns[kProfKinds];
    for (int i = 0; i < kProfKinds; ++i) total += ns[i] = g_profile_ns[i].exchange(0);
    if (!total) return "";
    std::string out = "GPU " + std::to_string(total / 1000000) + " ms:";
    for (int i = 0; i < kProfKinds; ++i) {
        if (!ns[i]) continue;
        char text[64];
        std::snprintf(text, sizeof text, " %s %.1f%%", kNames[i], 100.0 * double(ns[i]) / double(total));
        out += text;
    }
    // The dearest kinds of draw: target (FBP, PSM), texture (none, a target
    // by its FBP, memory), the shader's blending.
    std::vector<std::pair<std::uint64_t, std::uint32_t>> draws;
    {
        std::lock_guard<std::mutex> hold(g_draw_ns_lock);
        for (const auto& [tag, t] : g_draw_ns) draws.emplace_back(t, tag);
        g_draw_ns.clear();
    }
    std::sort(draws.rbegin(), draws.rend());
    for (std::size_t i = 0; i < draws.size() && i < 12; ++i) {
        const std::uint32_t tag = draws[i].second;
        const std::uint32_t texture = tag & 0x1FFFu;
        char what[48];
        if (!texture) std::snprintf(what, sizeof what, "untextured");
        else if (texture & (1u << 12)) std::snprintf(what, sizeof what, "from target %X", unsigned(texture & 0x1FFu));
        else std::snprintf(what, sizeof what, "textured");
        char text[128];
        std::snprintf(text, sizeof text, "\n[gpu]     draws into %X/%02X, %s%s: %.1f%%", unsigned(tag >> 20),
                      unsigned((tag >> 14) & 0x3Fu), what, (tag >> 13) & 1u ? ", shader blend" : "",
                      100.0 * double(draws[i].first) / double(total));
        out += text;
    }
    return out;
}

namespace {
void VulkanGsRenderer::SayTargets() const {
    double bytes = 0;
    const auto say = [&](const char* what, std::uint32_t at, const Image& t, double texel) {
        const double own = double(t.pw()) * t.ph() * texel, twin = t.msaa ? own * msaa_samples_ : 0;
        bytes += own + twin;
        std::fprintf(stderr, "[gpu report] target %s %X: %ux%u, %.0f bytes a pixel, %.1f MB%s\n", what, unsigned(at), t.pw(), t.ph(), texel,
                     (own + twin) / 1048576.0, t.msaa ? " with its samples" : "");
    };
    for (const auto& [key, t] : targets_) if (t.image) say("colour", std::get<0>(key), t, 4);
    for (const auto& [key, t] : depths_) if (t.image) say("depth", std::get<0>(key), t, 8);
    for (const auto& [size, t] : feedbacks_) if (t.image) say("copy", 0, t, 4);
    std::fprintf(stderr, "[gpu report] targets in all %.0f MB\n", bytes / 1048576.0);
}
}  // namespace

std::string GpuReport(double pictures, bool begin) {
    static std::uint64_t busy = 0;
    const std::uint64_t now = g_gpu_ns.load();
    std::uint64_t kinds[kProfKinds], works[kDisplayWorks];
    for (int i = 0; i < kProfKinds; ++i) kinds[i] = g_profile_ns[i].exchange(0);
    for (int i = 0; i < kDisplayWorks; ++i) works[i] = g_display_ns[i].exchange(0);
    const std::uint64_t shown = g_display_pictures.exchange(0);
    std::unordered_map<std::uint32_t, std::uint64_t> ns;
    std::unordered_map<std::uint32_t, DrawnPixels> pixels;
    {
        std::lock_guard<std::mutex> hold(g_draw_ns_lock);
        ns.swap(g_draw_ns), pixels.swap(g_draw_pixels);
    }
    const std::string counters = RendererCounters();
    const double ms = double(now - busy) / 1e6 / pictures;
    busy = now;
    if (begin) return "";
    g_say_targets = true;
    static const char* const kNames[kProfKinds] = {"other", "", "swizzle", "linear", "memory", "copies", "decodes", "uploads", "clears", "date",
                                                   "read-backs", "effects", "pass-begin", "pass-end", "msaa-fill"};
    char text[200];
    std::snprintf(text, sizeof text, "[gpu report] over %.0f: busy %.3f ms each\n", pictures, ms);
    std::string out = text;
    for (int i = 0; i < kProfKinds; ++i) {
        if (i == kProfDraw || !kinds[i]) continue;
        std::snprintf(text, sizeof text, "[gpu report] work %s: %.4f ms\n", kNames[i], double(kinds[i]) / 1e6 / pictures);
        out += text;
    }
    for (const auto& [tag, d] : pixels) ns.try_emplace(tag, 0);
    for (const auto& [tag, t] : ns) {
        const auto drawn = pixels.find(tag);
        const DrawnPixels d = drawn == pixels.end() ? DrawnPixels{} : drawn->second;
        std::snprintf(text, sizeof text, "[gpu report] draws %u/%u/%u: %.4f ms, %.1f draws, %.0f pixels\n", unsigned(tag >> 20),
                      unsigned((tag >> 14) & 1), unsigned((tag >> 11) & 1), double(t) / 1e6 / pictures, double(d.draws) / pictures, double(d.pixels) / pictures);
        out += text;
    }
    if (shown) {
        std::snprintf(text, sizeof text, "[gpu report] display, each of %llu shown: copy %.3f ms, smoothing %.3f ms, window %.3f ms\n", (unsigned long long)shown,
                      double(works[0]) / 1e6 / double(shown), double(works[1]) / 1e6 / double(shown), double(works[2]) / 1e6 / double(shown));
        out += text;
    }
    return out + "[gpu report] counts in all: " + counters;
}

std::string RendererCounters() {
    static std::uint64_t last[7] = {};
    const std::uint64_t now[7] = {g_barriers, g_transitions, g_dispatches, g_draws, g_passes, g_feedback, g_feedback_blend};
    char text[240];
    std::snprintf(text, sizeof text, "%llu barriers, %llu transitions, %llu dispatches, %llu draws, %llu passes, "
                  "%llu feedback copies (%llu for blending alone)",
                  (unsigned long long)(now[0] - last[0]), (unsigned long long)(now[1] - last[1]),
                  (unsigned long long)(now[2] - last[2]), (unsigned long long)(now[3] - last[3]),
                  (unsigned long long)(now[4] - last[4]), (unsigned long long)(now[5] - last[5]),
                  (unsigned long long)(now[6] - last[6]));
    for (int i = 0; i < 7; ++i) last[i] = now[i];
    static std::uint64_t last_ends[kEndWhys] = {};
    char ends[200];
    std::snprintf(ends, sizeof ends, "; passes ended by: alpha test %llu, own copy %llu, a source %llu, target %llu, "
                  "depth %llu, other work %llu",
                  (unsigned long long)(g_pass_ends[0] - last_ends[0]), (unsigned long long)(g_pass_ends[1] - last_ends[1]),
                  (unsigned long long)(g_pass_ends[2] - last_ends[2]), (unsigned long long)(g_pass_ends[3] - last_ends[3]),
                  (unsigned long long)(g_pass_ends[4] - last_ends[4]), (unsigned long long)(g_pass_ends[5] - last_ends[5]));
    for (int i = 0; i < kEndWhys; ++i) last_ends[i] = g_pass_ends[i];
    static std::uint64_t last_clears = 0;
    if (g_pass_clears != last_clears) {
        const std::size_t at = std::strlen(ends);
        std::snprintf(ends + at, sizeof ends - at, "; %llu clears", (unsigned long long)(g_pass_clears - last_clears));
        last_clears = g_pass_clears;
    }
    char deferred[256] = "";
    if (g_area_whole)
        std::snprintf(deferred, sizeof deferred, "; deferred passes: %.0f%% of their area drawn, depth not stored %llu, "
                      "not loaded %llu, work beside them %llu, textures renamed %llu (in all)",
                      100.0 * double(g_area_used) / double(g_area_whole),
                      (unsigned long long)g_depth_unstored, (unsigned long long)g_depth_unloaded,
                      (unsigned long long)g_beside, (unsigned long long)g_renamed);
    return std::string(text) + ends + deferred;
}

std::string SubmitStats() {
    char text[160];
    std::snprintf(text, sizeof text, "%llu submissions, the GPU busy %.1f s, %.1f s waiting for them",
                  static_cast<unsigned long long>(g_submits), double(g_gpu_ns.load()) / 1e9, g_wait_seconds);
    std::string out = text;
    for (const WaitReason& w : g_waits) {
        if (!w.why || !w.count) continue;
        std::snprintf(text, sizeof text, "; %s %llu, %.1f s", w.why, static_cast<unsigned long long>(w.count),
                      w.seconds);
        out += text;
    }
    return out;
}

void SetPipelineCacheDir(const std::string& dir) { g_pipeline_cache_dir = dir; }
void SetPipelineHints(const std::uint32_t* keys, std::size_t count) {
    // (Without MSAA's bit: its pipelines are made from these when it is on. With it, an older list's were asked for
    // twice, and the start waited for the second.)
    std::set<std::uint32_t> plain;
    for (std::size_t i = 0; i < count; ++i) plain.insert(keys[i] & ~kMsaaKey);
    g_pipeline_hints.assign(plain.begin(), plain.end());
}
void SetPipelineHintsFor(std::uint32_t scale, bool enhanced, bool replaced) {
    g_hint_scale = scale, g_hint_enhanced = enhanced, g_hint_replaced = replaced;
}

std::string PipelineCacheDir() { return g_pipeline_cache_dir; }

bool DeviceLost() { return g_device_lost.load(); }
void DeviceMadeAgain() { g_device_lost = false; }
void LoseDevice() {
    if (!g_device_lost.exchange(true)) std::fprintf(stderr, "[ps2gpu] the GPU's device taken as lost\n");
}

bool PipelineWarmProgress(std::size_t* made, std::size_t* total) {
    const std::size_t scene_all = g_scene_pipelines_asked.load();
    const std::size_t all = g_warm_total.load() + scene_all;
    const std::size_t done = std::min(all, std::min(g_warm_total.load(), g_warm_made.load()) + std::min(scene_all, g_scene_pipelines_made.load()));
    if (made) *made = done;
    if (total) *total = all;
    return done < all;
}

std::unique_ptr<GsRenderer> MakeGsRenderer(gfx::Device& device, std::string* error) {
    auto renderer = std::make_unique<VulkanGsRenderer>(device);
    if (!renderer->Init(error)) return nullptr;
    return renderer;
}

}  // namespace ps2gpu
