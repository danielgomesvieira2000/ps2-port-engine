#pragma once
/*
 * A game's 2D drawn natively (a port's native renderer; Outbreak File #2's
 * docs/design/RENDERER.md, section 15): the sprites, fills and glyphs a game
 * sends as small GIF packets of their own.
 *
 * The port says, as the game makes such a packet, what it means: the image
 * from the game's memory and how it is sampled, blended and tested (a
 * scene_draw.h Material). It writes the material's number into the bits of
 * the packet's GIF tag the GS does not read (16-45). VIF1's worker finds the
 * number, reads the packet's vertices and hands the renderer a native draw in
 * the packet's place; the GS never sees the packet. So the order against
 * everything still sent as packets is the game's; a list sent again, copied
 * or blended between two steps carries its materials with it; and where no
 * native draw can be made (the software picture) the GS draws the packet as
 * it always has: to it the bits are nothing.
 */

#include <cstdint>
#include <functional>
#include <vector>

#include "ps2host/scene_draw.h"

namespace ps2host::scene {

/* The native draw's payload (gs::Gs::Native): [0] the flags, [3-4] PRIM, [5]
   the material, [19] the vertices' count, then kVertexWords each: XYZ2's two
   words, RGBA, S, T, Q, UV. */
constexpr std::uint32_t kPayload2D = 0x800;
/* The blend, the wrap, the tests and the depth write are the GS's registers'
   (a packet sent later than it is made: the state is not known yet). */
constexpr std::uint32_t kPayloadLate = 0x1000;
constexpr std::uint32_t k2DHead = 5 + kMaterialWords + 1, kVertexWords = 7;

/* The number of a material, the same material the same number; 0: no more to
   be had (65,535 of them) - leave the packet as it is. Any thread. */
std::uint32_t MaterialNumber(const Material& material, bool late);
/* What a number means; false: nothing. */
bool MaterialOf(std::uint32_t number, Material* material);
/* The same for a material whose image is another each time (Image::moving): one
   of kMoving numbers kept for these, taken in turn - what the number meant
   kMoving calls ago is forgotten. The EE's thread. */
std::uint32_t MovingNumber(const Material& material, bool late);

/* A GIF tag's low half with a material's number (0: with none). */
constexpr std::uint64_t kTagMagic = 0x2A9D;             // bits 32-45
constexpr std::uint64_t kTagBits = ((std::uint64_t(1) << 30) - 1) << 16;
constexpr std::uint64_t TagWith(std::uint64_t low, std::uint32_t number) {
    return (low & ~kTagBits) | (number ? kTagMagic << 32 | std::uint64_t(number & 0xFFFF) << 16 : 0);
}

/* A pass of the game's own (its shadows' buffer, a clear): a packet of register
   writes alone (A+D) that says all its draws need - the target, the tests, the
   blend, a target read as a texture. Marked in the tag's bits as a number is,
   with this in kTagMagic's place; its draws handed to the renderer as one list,
   each with the state the packet gives it, and the registers the packet writes
   left as it would leave them. What it does not say before a draw - the wrap,
   the scissor - is the registers'.
   A pass can have a buffer that is its own from its clear to its end: the
   place it names (FBP, in FRAME and in TEX0) then stands for an image of the
   renderer's, not the GS's memory - nothing there is read, written or
   brought up to date for it. Its FBP + 1 goes in the tag's bits 16-31.
   The payload: [0] the flags, [1] that FBP + 1 (0: none), [5] the draws'
   count, then each draw: a PassDraw and its vertices (kVertexWords each). */
constexpr std::uint64_t kPassMagic = 0x2A9E;
constexpr std::uint32_t kPayloadPass = 0x8000, kPassHead = 6;
enum PassRegister { kPassTex0, kPassClamp, kPassTex1, kPassMip1, kPassMip2, kPassScissor, kPassAlpha, kPassTest, kPassFba,
                    kPassFrame, kPassZbuf, kPassRegisters };
struct PassDraw {
    std::uint64_t value[kPassRegisters] = {};
    std::uint32_t set = 0;          // bit n: value[n] is the packet's
    std::uint32_t prim = 0;         // a sprite's, a line's or a triangle's (a strip: its triangles)
    std::uint32_t vertices = 0, unused = 0;
};
constexpr std::uint32_t kPassDrawWords = sizeof(PassDraw) / 4;
constexpr std::uint64_t TagAsPass(std::uint64_t low, std::uint32_t own_buffer = 0) {
    return (low & ~kTagBits) | kPassMagic << 32 | std::uint64_t(own_buffer & 0xFFFF) << 16;
}

/* A port's own work in its place among a picture's lists: called with a thing's
   name (24 bits) and the port's own number for this draw of it (0: none). A
   port that draws its lists itself calls it where the thing is; walked as the
   console's (vif.cpp), it is called at each MARK, which nothing else there
   heeds, with its low 24 bits and those of a NOP just before it - a port puts
   a MARK where a thing's packets were. The name counts in a display list's
   keys (display_list.cpp), the number does not. */
std::function<void(std::uint32_t name, std::uint32_t number)>& OnMark();

/* A DIRECT's words on their way to the GS's path 2 - or a GIF DMA's to its
   path 3: the packets with a material sent as native draws in their places,
   the rest as they are. */
void DirectWords(const std::uint32_t* words, std::uint32_t count, std::uint32_t from, int path = 2);

/* The same with no word left to the GIF: a packet that writes registers alone
   goes as those writes (kPayloadRegisters), set by the GS as they are.
   Only for words Own says are such; an image among them is left out. */
void OwnWords(const std::uint32_t* words, std::uint32_t count, std::uint32_t from, int path = 2);
/* The words of whole packets in their parts, in order: each packet with a material as the finished native draw (its payload:
   the material, PRIM, its vertices - GsNative's), what lies between them as it is. `flats`: the payloads are put after what it
   holds. `leave_images`: transfers into the GS's memory are left out. False: a packet not whole, nothing made. */
struct Part {
    enum Kind : std::uint32_t { kWords, kFlat, kState, kClear } kind;   // (in `flats`: kState register writes alone, a kPayloadRegisters payload; kClear a picture's clear, a pass's)
    std::uint32_t at, count;        // in the words given; in `flats`
    std::uint32_t size;             // of the packet's words, both
    std::uint32_t from;             // where they are in the words given
};
bool PartsOf(const std::uint32_t* words, std::uint32_t count, bool leave_images, std::vector<Part>* parts, std::vector<std::uint32_t>* flats);
/* Whether every packet in the words is a native draw, a pass or register
   writes, each whole. `images`: a transfer into the GS's memory may be there
   too (what draws from it does not draw from there). */
bool Own(const std::uint32_t* words, std::uint32_t count, bool images);
/* Register writes: [0] the flag, then for each its address and its value's
   two halves. */
constexpr std::uint32_t kPayloadRegisters = 0x10000;
/* With kPayloadRegisters: from here the state is the native draws' own
   (gs::Gs::DrawState), not the GS's registers - a picture's set-up, below. */
constexpr std::uint32_t kPayloadOwnState = 0x20000;
/* What is displayed (gs::Shown): [0] the flag, [1] its words. */
constexpr std::uint32_t kPayloadShown = 0x40000;
/* The labels of the picture drawn into a target (SendPictureLabels): [0] the flag, [1] its FBP, [2] their number. */
constexpr std::uint32_t kPayloadLabels = 0x400000;

/* A target in a size of its own and what is put together of it (SendTargetPixels, SendTargetCopy): [0] the flag, [1] 0:
   [2] its FBP, [3-4] so many GS pixels, [5-6] are so many pixels; 1: [2] a ps2gpu::GsRenderer::TargetCopy. A picture's world at a scale
   of its own (SendWorldBegin) - 2: [2-4] its target's FBP, FBW and format, [5-6] the picture's GS pixels, [7] bit 0 a cut,
   bit 1 a film; 3: its end. */
constexpr std::uint32_t kPayloadTargets = 0x800000;

/* A picture's set-up from the game's own state, in the place of the packet of
   registers it makes of the same (the packet's tag marked as a pass's, with
   kFrameMagic, the number of this in bits 16-31): the target its next picture
   is drawn into, as it is changed; or the picture's start, its clear and the
   state after it. */
struct FrameSetUp {
    bool start = false;
    std::uint32_t width = 0, height = 0;
    float x = 0, y = 0;                         // where the picture's corner is among the vertices' coordinates
    // the target's
    std::uint32_t target = 0, target_format = 0, depth = 0, depth_format = 0;      // (places in pages: which image it is)
    std::uint32_t mask = 0;
    bool dither = false, half_line = false;
    // the start's
    std::uint32_t clear = 0;                    // RGBA
    std::uint64_t scissor[2] = {}, test[2] = {}, zbuf[2] = {}, fba = 0;     // as the game's emitters keep them
};
constexpr std::uint64_t kFrameMagic = 0x2A9F;
/* A number for it, good for the next 1,023. The EE's thread. */
std::uint32_t FrameSetUpNumber(const FrameSetUp& s);
/* What it says, for a port that puts it into its own list with no packet: the state (a kPayloadRegisters payload) and the start's
   clear before it (a pass's; empty: no start). */
void SetUpPayloads(const FrameSetUp& s, std::vector<std::uint32_t>* state, std::vector<std::uint32_t>* clear);
/* PS2HOST_FRAME_NATIVE=1 and PS2HOST_FRAME_CHECK=1 (the packets and the
   registers used as ever, and the set-ups compared with them). */
bool FrameNative();
bool FrameChecked();
void SetFrameNative(bool native, bool check);

}  // namespace ps2host::scene
