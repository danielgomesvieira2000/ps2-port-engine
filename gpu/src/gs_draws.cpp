/*
 * The renderer's own way of drawing (gs_renderer_class.h): triangles batched by state, and native microprograms' meshes.
 *
 * One vertex and one fragment shader (shaders/gs.vert, gs.frag) do the GS's
 * per-pixel work: the texture function, the alpha test. Blending is the
 * fixed-function blender's, with the GS's factor - source alpha or FIX, where
 * 0x80 is 1.0 - as the fragment's second output (dual-source blending): the
 * GS's Cv = (A - B) * C + D becomes a source and a destination factor and an
 * operation, one pipeline per ALPHA setting, made when first used.
 *
 * Not in a build whose port draws all by the own renderer (docs/NATIVE_ONLY.md).
 */

#include "gs_renderer_class.h"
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

namespace ps2gpu {
namespace gs {

namespace {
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
inline std::uint32_t Features(const FragmentParams& p) {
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


}  // namespace

/* The shaders, the layouts and the first pipelines (Init). */
bool VulkanGsRenderer::InitDraws(std::string* error) {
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
    const gfx::SetLayoutEntry clut_entry{0, gfx::Binding::kStorageBuffer, gfx::kFragmentStage};
    clut_set_layout_ = g_.MakeSetLayout(&clut_entry, 1);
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
    return true;
}

bool VulkanGsRenderer::MeshDrawable(const GsDrawState& state) const {
    // (DrawTriangles' cases for a batch of its own per overlapping primitive)
    const bool feedback = state.textured && state.texture_target && state.tex_fbp == state.fbp &&
                          state.tex_fbw == state.fbw;
    const bool depth_written = state.depth && state.depth_write;
    const bool two_pass = state.alpha_test && state.atst != 1 &&
                          (((state.afail == 1 || state.afail == 2) && depth_written) || state.afail == 3);
    return DrawsMeshes() && !feedback && (!ShaderBlend(state) || MeshShaderBlend(state)) && !two_pass && !state.sprite;
}

std::uint32_t VulkanGsRenderer::ShaderGroup(std::uint64_t id) { return std::uint32_t(id) & kShaderGroupBits; }

/* The samples changed (ApplyMsaa): the pipelines of the old number let go. */
void VulkanGsRenderer::ForgetMsaaPipelines() {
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
}

void VulkanGsRenderer::MsaaPipelines(bool starting) {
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

void VulkanGsRenderer::FlushDraws() {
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

}  // namespace gs

using namespace gs;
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

}  // namespace ps2gpu
