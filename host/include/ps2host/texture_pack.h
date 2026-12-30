#pragma once
/* Texture packs: PCSX2's texture replacements, used as PCSX2 uses them.

   A pack is a folder of .dds and .png files - in folders of their own if it
   likes; only a file's name counts - each named for the texture it replaces
   as PCSX2 names it (GSTextureReplacements.cpp): XXH3 hashes of the texture's
   GS memory and of its CLUT, its region, and its format and size -

     <texture>-<bits>.dds              <texture>-<clut>-<bits>.dds
     <texture>-r<w>x<h>-<bits>.dds     <texture>-<clut>-r<w>x<h>-<bits>.dds

   hashes in hex, bits PSM | TW << 6 | TH << 10 (TCC at bit 14, ignored) |
   TEXA's TA0 << 15, AEM << 23, TA1 << 24 for 24- and 16-bit formats. The
   hash covers what PCSX2's HashTextureLevel does: a texture's blocks as GS
   memory holds them, or its texels expanded (16- and 24-bit formats, a
   region, one smaller than a block) - so a pack made for PCSX2 replaces the
   same textures here.

   Files are read in the background, the first time their texture is drawn:
   the texture as the game has it until then (a frame or two).

   A replacement's surface detail (the native renderer's per-pixel lighting,
   gs.frag's LitShade): a file named as it is with _n after - <name>_n.png or
   .dds - its RGB the surface's normal in the texture's own space (OpenGL's
   way: green up; 128,128,255 flat), its alpha the shine (0 matte, 255 a
   mirror's highlight). Read with its replacement; used where the GPU draws
   the game's meshes itself. */

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "ps2host/gs.h"

namespace ps2host {
namespace texture_pack {

/* A replacement as the renderer takes it (GsRenderer::UploadReplacement),
   under its file's `id`: RGBA8 (format 0; alpha as the GS's, 0x80 is 1.0, as
   PCSX2's packs have it) or BC1, BC2, BC3, BC7 (1-4) as the DDS stores them;
   `levels` largest first, one after another in `data`. A PNG's levels below
   the first are made here; a DDS has the ones it has (as PCSX2). */
struct Image {
    std::uint64_t id = 0;
    std::uint32_t format = 0, width = 0, height = 0, levels = 1;
    std::vector<std::uint8_t> data;
    std::shared_ptr<const Image> material;      // its _n file's, if it has one (above)
};
enum Format : std::uint32_t { kRgba8 = 0, kBc1 = 1, kBc2 = 2, kBc3 = 3, kBc7 = 4 };

/* Whether the GPU takes block-compressed images; if not, DDS files are
   decoded to RGBA8 as they are read. `whole_blocks`: it takes only those
   whose sides are multiples of 4 (Direct3D 11); the others are decoded. */
void SetBlockCompression(bool on, bool whole_blocks = false);

/* Which texture: PCSX2's TextureName, as its file names spell it. */
struct Name {
    std::uint64_t texture = 0, clut = 0;
    std::uint32_t region_w = 0, region_h = 0;
    std::uint32_t bits = 0;
    bool operator==(const Name& o) const {
        return texture == o.texture && clut == o.clut && region_w == o.region_w && region_h == o.region_h &&
               bits == o.bits;
    }
    std::string Text() const;           // as a file is named, without its extension
};

/* The pack in `directory` (and its folders): the files it has, by name. The
   number of them; 0 for none or no such folder. */
std::size_t Open(const std::string& directory);
/* Several folders as one pack: a texture more than one of them has is the first's. May be called again while the
   game runs: what is drawn next is as the new folders have it. */
std::size_t Open(const std::vector<std::string>& directories);
std::size_t Count();

/* Whether replacements are drawn (Tab, the "texture_pack" setting). Each
   change bumps Generation: textures the game has already drawn come back as
   it has them, or replaced. */
bool Enabled();
void SetEnabled(bool on);
std::uint64_t Generation();

/* PCSX2's name for the texture TEX0 describes, CLAMP's region of it, with
   TEXA, from `memory` - and `clut`, the GS model's 256 entries (Gs::Clut). */
Name NameOf(const gs::Memory& memory, std::uint64_t tex0, std::uint64_t clamp, std::uint64_t texa,
            const std::uint32_t* clut);

/* The same name from an image as a game holds it in memory of its own, before any of it is in the GS's: level 0's
   texels, rows top down and tight (32-bit and 24-bit formats a word a texel, 16-bit ones two bytes, PSMT8 a byte,
   PSMT4 two a byte, the low half first), and an indexed one's 256 or 16 colours as the GS's CLUT would have them (by
   index: CSM1's order undone; expanded by TEXA). An empty name (bits 0, texture 0) for another format or too few
   bytes. `clamp`: CLAMP's region of it, where the game draws only a part (a glyph smaller than its texture). A region that
   reaches past the image names what lies beside it in the GS's memory, which is not known here: leave it 0 then. */
struct GameImage {
    std::uint32_t psm = 0, log2_width = 0, log2_height = 0;
    const std::uint8_t* texels = nullptr;
    std::size_t bytes = 0;
    const std::uint32_t* colours = nullptr;
    std::uint64_t texa = std::uint64_t(0x80) << 32, clamp = 0;
};
Name NameOf(const GameImage& image);
/* The replacement for `name`: an override's, or the pack's (when it is on);
   null if there is none - or while its file is still being read (asked for
   here: `*pending` says so; a later call has it). */
std::shared_ptr<const Image> Find(const Name& name, bool* pending);

/* A game's own replacements (overrides), beside any pack and drawn whether
   the pack is on or not: the PNG `png` (alpha as the GS's, 0x80 opaque) for
   the texture `name` names - spelt as a pack file's name, without its
   extension; null clears that one. A PNG passed again (the same pointer) is
   not decoded again. False for a name or PNG that cannot be read. Each
   change bumps Generation. */
bool SetOverride(const std::string& name, const std::uint8_t* png, std::size_t bytes);
/* A PNG's points as it has them (RGBA, a byte each, rows top down), for a port's own page; false when it is none, or larger
   than `most` either way. */
bool ReadPng(const std::vector<std::uint8_t>& png, std::uint32_t most, std::vector<std::uint32_t>* rgba, std::uint32_t* width, std::uint32_t* height);
/* An override a game draws itself: its pixels (RGBA8 as a PNG's, rows top
   down, alpha as the GS's) as an image, its smaller levels made - kept to
   use (SetOverride below) as often as the game likes, no work again. */
std::shared_ptr<const Image> MakeImage(std::vector<std::uint32_t> rgba, std::uint32_t width, std::uint32_t height);
/* That image for the texture `name` names (as SetOverride's PNG); null
   clears it. False for a name that cannot be read. */
bool SetOverride(const std::string& name, std::shared_ptr<const Image> image);
void ClearOverrides();

/* Whether anything could be replaced: overrides, or a pack that is on. */
bool Active();
/* Whether a texture of these bits (PSM | TW << 6 | TH << 10) could be: the
   cheap test before NameOf's hashing. */
bool Wanted(std::uint32_t bits);

}  // namespace texture_pack
}  // namespace ps2host
