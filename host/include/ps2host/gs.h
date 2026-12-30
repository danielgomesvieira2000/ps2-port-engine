/*
 * The Graphics Synthesizer, stage one: a software GS.
 *
 * GIF packets from the three paths (PATH1 from VU1, not yet; PATH2 from VIF1's
 * DIRECT; PATH3 from the GIF's own DMA) set GS registers, upload images into
 * the GS's 4 MB of local memory, and draw primitives into it; the display
 * registers say which part of local memory is the picture. Frames are written
 * out as BMP files on request (--frames), which is how the port's progress is
 * seen until there is a window.
 *
 * Local memory is laid out as the GS lays it out - pages, blocks and columns
 * in the order its manual gives for each pixel format (gs_memory.cpp) - since
 * games address it directly: a texture uploaded as one format and read as
 * another must come out as on the console.
 */

#ifndef PS2HOST_GS_H
#define PS2HOST_GS_H

#include <array>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <memory>
#include <new>
#include <utility>
#include <string>
#include <vector>

namespace ps2host {
struct GsPicture;       // gs_blend.h
namespace gs {

using u8 = std::uint8_t;
using u16 = std::uint16_t;
using u32 = std::uint32_t;
using u64 = std::uint64_t;
using s32 = std::int32_t;

// Pixel storage formats (PSM).
enum Psm : u32 {
    PSMCT32 = 0x00, PSMCT24 = 0x01, PSMCT16 = 0x02, PSMCT16S = 0x0A,
    PSMT8 = 0x13, PSMT4 = 0x14, PSMT8H = 0x1B, PSMT4HL = 0x24, PSMT4HH = 0x2C,
    PSMZ32 = 0x30, PSMZ24 = 0x31, PSMZ16 = 0x32, PSMZ16S = 0x3A,
};

/* Zeroes from the system, not written one by one: memory no one touches is
   never there (a port that draws all its pictures natively needs none). */
template <class T>
struct Untouched {
    using value_type = T;
    Untouched() = default;
    template <class U> Untouched(const Untouched<U>&) {}
    T* allocate(std::size_t n) {
        void* p = std::calloc(n, sizeof(T));
        if (!p) throw std::bad_alloc();
        return static_cast<T*>(p);
    }
    void deallocate(T* p, std::size_t) { std::free(p); }
    template <class U> void construct(U*) {}
    template <class U, class V> void construct(U* p, V&& v) { ::new (static_cast<void*>(p)) U(std::forward<V>(v)); }
    template <class U> bool operator==(const Untouched<U>&) const { return true; }
    template <class U> bool operator!=(const Untouched<U>&) const { return false; }
};

/* Local memory (in a build without the GS: a texture pack's names alone, which are of its layout): 4 MB, addressed by (base pointer in 256-byte blocks, buffer
   width in 64-pixel units, x, y, format). */
class Memory {
public:
    Memory() : bytes_(4u << 20) {}
    u32 Read(u32 bp, u32 bw, u32 x, u32 y, u32 psm) const;
    void Write(u32 bp, u32 bw, u32 x, u32 y, u32 psm, u32 value);
    /* `count` pixels of row y from x on (no wrap past 2047), as Write each. */
    void WriteRun(u32 bp, u32 bw, u32 x, u32 y, u32 psm, const u32* values, u32 count);
    u8* data() { return bytes_.data(); }
    const u8* data() const { return bytes_.data(); }

    /* The byte address of a pixel (for 4-bit formats, of its byte; *nibble
       says which half). Exposed for tests. */
    static u32 Address(u32 bp, u32 bw, u32 x, u32 y, u32 psm, u32* nibble);
    /* The same from the manual's block and column tables, step by step:
       Address is it precomputed a page at a time (tests compare the two). */
    static u32 AddressReference(u32 bp, u32 bw, u32 x, u32 y, u32 psm, u32* nibble);

private:
    std::vector<u8, Untouched<u8>> bytes_;
};

struct Vertex {
    float x = 0, y = 0;         // pixels, after XYOFFSET
    u32 z = 0;
    u8 r = 0, g = 0, b = 0, a = 0;
    float s = 0, t = 0, q = 1;  // ST/Q
    u32 u = 0, v = 0;           // UV, 1/16 texel
    u8 fog = 0;
};

struct Context {                // one of the two drawing contexts
    u64 tex0 = 0, clamp = 0, tex1 = 0, xyoffset = 0, scissor = 0, alpha = 0;
    u64 test = 0, fba = 0, frame = 0, zbuf = 0;
    u64 miptbp1 = 0, miptbp2 = 0;   // mipmap levels 1-3 and 4-6: TBP and TBW of each
};

/* TEX1's mipmapping. The levels a primitive samples: MXL + 1 when MMIN picks
   among them (2-5), else level 0 alone - and where each lies: MIPTBP1/2's TBP
   and TBW, or for levels 1-3 with MTBA each straight after the one before
   (TBW halved, at least 1). Level n is TW-n by TH-n. */
struct MipLevels {
    u32 count = 1;
    u32 tbp[7] = {}, tbw[7] = {};
};
MipLevels LevelsOf(const Context& c);
/* How a pixel picks among them, packed (the GPU's GsDrawState::mip): 0 none -
   MMAG or MMIN by K alone, as the whole primitive - else bit 1, MXL in bits
   2-4, MMIN 5-7, MMAG 8, LCM 9, L 10-11, K 16-27. A primitive of K alone that
   never minifies has none. */
u32 MipMode(const Context& c);
/* A pixel's choice by its Q: level n0 (and n1, mixed by f, or n1 == n0), each
   filtered bilinear or not - the GS's LOD, (log2(1/|Q|) << L) + K or K alone
   (LCM), magnifying (MMAG, level 0) up to 0, else MMIN: 2 and 4 the nearest
   level, 3 and 5 the two around; 4 and 5 bilinear within one. gs.frag's
   Sample does the same. */
struct MipChoice {
    int n0 = 0, n1 = 0;
    float f = 0.0f;
    bool linear = false;
};
MipChoice ChooseLevel(u32 mode, float q);

/* What the draws are handed on as, and what the port says of a picture. */
struct GsTypes {
    /* Every primitive as it is drawn, for a second renderer (the GPU's, which
       --gpu-shadow checks against this one): PRIM, the context it draws
       with, TEXA, and its vertices (3 for a triangle, 2 for a sprite). */
    struct DrawCall {
        u64 prim;
        const Context* context;
        u64 texa;
        const Vertex* vertices;
        u32 count;
        u64 fogcol;
        bool pabe;
        u64 generation;     // Apply's count of register writes: the same, no register changed
    };
    /* A native draw (docs/NATIVE_RENDERER.md: a microprogram's batch drawn by
       the GPU from its mesh and header): its payload, the PRIM its packet's
       tag sets (or the PRIM as it is), the context that PRIM picks. True: drawn
       - the next path-1 packet (the batch's own) then goes through the GS as
       ever, its registers and vertices, but draws nothing. */
    struct NativeCall {
        u64 prim;
        const Context* context;
        u64 texa;
        u64 fogcol;
        bool pabe;
        const u32* words;
        u32 count;
        u32 ofx, ofy;       // XYOFFSET as the decoding takes it (field mode: OFY on the whole pixel)
    };
    /* A picture's own state (scene_2d.h, FrameSetUp): from a payload that begins it (kPayloadOwnState) what the native
       draws are drawn in is this, their payloads' writes come here, and no register is written or read; until a GIF
       packet comes, whose registers these then are (counted). PS2HOST_FRAME_CHECK=1: kept beside the registers, the
       two compared at every native draw. */
    struct DrawState {
        Context ctx[2];
        u64 prim = 0, prmode = 0, prmodecont = 1, texa = 0, fogcol = 0, pabe = 0, dthe = 0, colclamp = 1;
        u32 vertex[4] = {};             // the last one of a packet's own: RGBA, S, T, Q; its UV
        u32 uv = 0;
        bool has_vertex = false, has_palette = false;
    };
    /* What the display shows, said by the game's port: the picture's place, size and format; its size on the screen;
       a field at a time. Until a privileged register is written. */
    struct Shown {
        u32 fbp = 0, fbw = 0, psm = 0, x = 0, y = 0, width = 0, height = 0, repeat = 1, field = 0, check = 0;
    };
};
/* A native draw's state written by address, as the console's registers are; false: none of a draw's. */
bool SetState(GsTypes::DrawState& state, u32 address, u64 value);
/* A picture as a BMP file, its rows top-down. */
bool WriteBmpFile(const std::string& path, const std::vector<u32>& pixels, u32 width, u32 height);

#if PS2HOST_NATIVE_ONLY
/* A build whose port draws natively: what the port says of its pictures, handed to the renderer - no registers, no
   packets, no local memory. (The console's GS, below, takes the same calls.) */
class Gs : public GsTypes {
public:
    static constexpr u32 kNoSource = ~0u;
    std::function<void(const DrawCall&)> on_draw;
    std::function<bool(const NativeCall&)> on_native;
    std::function<bool(const Shown&, std::vector<u32>*)> on_picture;
    std::function<void(u32 fbp, u32 number)> on_labels;
    std::function<void(const u32* words, u32 count)> on_targets;
    std::function<void(u64 run, const u64* params)> on_effect;
    void Native(const u32* words, u32 count);
    bool Picture(std::vector<u32>* pixels, u32* width, u32* height) const;
    bool WriteBmp(const std::string& path) const;
    bool Displayed(u32* fbp, u32* fbw, u32* psm) const;
    u32 ShownLines() const { return shown_.field ? shown_.height / 2 : shown_.height; }
    bool FieldMode() const { return shown_.field != 0; }

private:
    DrawState state_;
    Shown shown_;
    u64 effect_params_[14] = {};
};
#else
/* What the GIF's decoding keeps (gs_decode.h): each path's place in its
   packet, the registers only it reads (RGBAQ, ST, UV, FOG, Q), its own copies
   of those that place a vertex (PRIM, PRMODE, PRMODECONT, XYOFFSET, SMODE2),
   and the counts for the report. One thread at a time: the GS's own, or the
   decoding's (PS2HOST_GS_SPLIT) - read by the others only with the GS
   synced (SyncGs). */
struct GifState {
    struct Path {
        u64 tag_low = 0, tag_high = 0;
        u32 loops = 0, reg = 0, nregs = 0, format = 0;
        u32 pending[4] = {};
        u32 pending_count = 0;
    };
    Path paths[4];
    float q = 1;
    u64 rgbaq = 0, st = 0, uv = 0;
    u8 fog = 0;                                 // FOG: F for XYZ2/XYZ3 vertices
    u64 prim = 0, prmode = 0, prmodecont = 1, xyoffset[2] = {}, smode2 = 0;
    u32 dma_source = 0;                         // where the word being taken came from (--gs-trace)
    u32 rgba_source = 0;                        // where the last RGBAQ came from (trace)
    u32 xyz_source = 0;                         // ...and the last vertex (trace)
    u64 tag = 0;                                // the last GIF tag's low half, its path and its words' address
    u32 tag_path = 0, tag_source = 0;           //   (PS2HOST_GS_CENSUS: GsCensus)
    u64 tags[4] = {}, image_qwords = 0;
    std::array<u64, 256> register_writes{};
};

/* PS2HOST_FRAME_CENSUS=1: what is still written to and read from this GS, whatever sent it, said every 600 frames:
   registers by address - by a native payload, by a GIF packet -, privileged ones, the reads of what is displayed,
   local memory's accesses by kind. */
struct UseCensus {
    u64 payload[128] = {}, packet[128] = {}, privileged = 0, natives = 0, displayed = 0, picture = 0, words = 0;
    u64 memory_read = 0, memory_written = 0, cluts = 0;
    u32 in_native = 0;
};

class Gs : public GsTypes {
public:
    Memory memory;
    /* --gs-trace: log image transfers and primitives (stderr). */
    bool trace = false;
    std::FILE* trace_out = stderr;      // where the trace goes (a capture's trace.txt)

    /* A GS register write by address (A+D, REGLIST, or the GIF's own). */
    void WriteRegister(u32 address, u64 value);

    /* A quadword of GIF data on a path (1, 2 or 3). */
    void Qword(int path, u64 low, u64 high);
    /* 32-bit words, gathered into quadwords. */
    void Word(int path, u32 word);
    /* `count` words, as Word each - g_dma_source following them from guest
       address `from` (kNoSource: left alone) - except that an IMAGE packet's
       whole quadwords go to the transfer together. */
    static constexpr u32 kNoSource = ~0u;
    void Words(int path, const u32* words, u32 count, u32 from = kNoSource);
    /* Recording a GS stream as --gs-replay reads it (GSRP1): local memory and
       the registers now, then every GIF word and privileged register write,
       and Blank's vertical blanks, until EndRecord. Memory must be current
       (Finish, the GPU's drawing brought back). */
    void BeginRecord(std::FILE* out);
    void RecordBlank();
    void EndRecord();

    /* Privileged registers (the 0x12000000 window): what is displayed. */
    void SetPrivileged(u32 address, u64 value);

    /* The decoding's state (gs_decode.h) and what it hands on - the GS as
       its own sink, or the GS thread's for a decoding on a thread of its own
       (gs_thread.cpp): a register the GS keeps, a vertex (`draw`: XYZ2, it
       may draw), IMAGE data, a privileged register; the stream recorded. */
    GifState gif;
    void Apply(u32 address, u64 value);
    void PushVertex(const Vertex& v, bool draw);
    void Image(const u8* data, u32 qwords) { TransferBlock(data, qwords); }
    void ApplyPrivileged(u32 address, u64 value);
    void Record(int path, const u32* words, u32 count) {
        if (keep_) Keep(path, words, count);
        if (!record_) return;
        std::fputc('W', record_);
        std::fputc(path, record_);
        const u32 bytes = count * 4;
        std::fwrite(&bytes, 4, 1, record_);
        std::fwrite(words, 4, count, record_);
    }
    void RecordPrivileged(u32 address, u64 value) {
        if (!record_) return;
        std::fputc('P', record_);
        std::fwrite(&address, 4, 1, record_);
        std::fwrite(&value, 8, 1, record_);
    }
    bool Tracing() const { return trace; }
    void TraceLine(const char* text) const { std::fputs(text, trace_out); }
    bool Recording() const { return record_ != nullptr; }
    /* Every GIF word kept in `to` too ('W' entries, as a replay's picture),
       until KeepInput(nullptr): a picture's input, for one made between two
       (gs_blend.h). */
    void KeepInput(GsPicture* to) { keep_ = to; }
    /* The registers a GIF stream sets and the decoding's state, to put back
       after a stream played that the game did not send (a picture made
       between two): the GS goes on as the game's own stream left it. Not
       local memory, not the counters. */
    struct Saved;
    std::shared_ptr<Saved> Save() const;
    void Restore(const Saved& saved);
    /* The decoding's state as a stream's start has it (every path between
       packets). */
    void FreshDecode();
    u64 XyOffset(int context) const { return ctx_[context & 1].xyoffset; }

    /* The displayed picture, 32-bit BGRA, and its size. False if nothing is.
       In field mode (SMODE2 INT and FFMD) each field shows every line of the
       frame buffer, half the display's height: those lines, each twice. */
    bool Picture(std::vector<u32>* pixels, u32* width, u32* height) const;
    /* How many lines of the frame buffer the display shows. */
    u32 ShownLines() const;
    /* SMODE2's interlaced field mode (INT and FFMD): a field shown at a time. */
    bool FieldMode() const;
    bool WriteBmp(const std::string& path) const;

    std::function<void(const DrawCall&)> on_draw;
    std::function<bool(const NativeCall&)> on_native;
    /* (PS2HOST_NATIVE_VERIFY's) each primitive a held packet would have drawn, and the packet's end. */
    std::function<void(const DrawCall&)> on_held;
    std::function<void()> on_held_end;
    /* The payload's words 3-4: the tag's PRIM (~0: none - PRIM as it is). Recorded ('N') as it comes. */
    void Native(const u32* words, u32 count);
    /* Its pixels (as Picture gives them) from where the second renderer has them, not by way of local memory; false: it
       has none. */
    std::function<bool(const Shown&, std::vector<u32>*)> on_picture;
    /* The labels number `number` are the picture's in the target at `fbp` (kPayloadLabels). */
    std::function<void(u32 fbp, u32 number)> on_labels;
    /* A payload of targets' sizes and copies (kPayloadTargets). */
    std::function<void(const u32* words, u32 count)> on_targets;
    u64 states_taken = 0, states_given_back = 0;        // (pictures begun with their own state; the registers' again)
    /* BeginRecord's, after the registers: what a recording needs of its own that the stream does not carry - the
       native draws' meshes uploaded before it began ('M' records: the bridge's). */
    std::function<void(std::FILE*)> on_record_begin;
    /* --gpu: the GS model draws nothing itself (rasterize false) and a second
       renderer draws instead; to keep its images and local memory in step it
       hears of every other access to local memory first - blocks
       [begin, end), read or written: image transfers, local copies, CLUT
       loads, the displayed picture. */
    bool rasterize = true;
    std::function<void(u32 begin, u32 end, bool write)> on_memory;
    /* An image transfer about to write blocks [begin, end), when set (else
       on_memory): cover[i] for block begin + i - 0 not written, 1 written in
       part, 2 written whole. A block written whole needs nothing of what was
       there before. */
    std::function<void(u32 begin, u32 end, const u8* cover)> on_write;
    /* --gpu: a CLUT load (TEX0 with its CLD, and TEXA) about to happen; true
       if the second renderer made it from its own copy of local memory - the
       model's CLUT then keeps its old entries for those (on_memory is not
       called, and nothing reads them but that renderer). */
    std::function<bool(u64 tex0, u64 texa)> on_clut_load;
    /* A transfer into local memory that Touch announced is done: its last
       pixel written (the GPU bridge patches what it holds newer then). */
    std::function<void()> on_transfer_done;
    /* PC effects: A+D writes to GS register addresses 0x70-0x7F, which no
       GS has (the console's, PCSX2's and the software GS ignore them). A
       game's port writes them into its own packet stream, so that an effect
       of the PC's (ambient occlusion, a speed blur) runs at that point of the
       frame: 0x70-0x7D are its parameters, kept here, and 0x7E runs it -
       its value and the 14 parameters to this. */
    std::function<void(u64 run, const u64* params)> on_effect;
    /* The texture the primitive being drawn samples, decoded as the software
       rasteriser reads it (CLUT, TEXA): RGBA in memory, rows top-down. */
    void DecodeTexture(std::vector<u32>* pixels, u32* width, u32* height) const;
    /* The CLUT as the last TEX0 loaded it. */
    const std::array<u32, 256>& Clut() const { return *clut_; }
    /* Changes whenever a CLUT is loaded. */
    u64 clut_loads() const { return clut_loads_; }
    /* Which frame buffer is displayed: FBP (as FRAME has it), FBW, PSM. */
    bool Displayed(u32* fbp, u32* fbw, u32* psm) const;
    /* A pixel of a frame buffer as RGBA, whatever its format (alpha 0x80 for
       24-bit formats). */
    u32 FramePixel(u32 fbp, u32 fbw, u32 psm, u32 x, u32 y) const;

    mutable UseCensus census;
    static bool Counting();
    void SayCensus(u64 frame);

    /* Changes whenever an image transfer or a local copy writes local memory. */
    u64 uploads() const { return uploads_; }

    u64 primitives() const { return primitives_; }
    u64 pixels_drawn() const { Finish(); return pixels_; }

    /* Draws what is queued. Primitives are queued and drawn in batches, rows
       spread over threads (each pixel still sees them in order); anything
       that reads local memory - the picture, transfers, CLUT loads - finishes
       them first, and so must a caller reading `memory` directly. */
    void Finish() const;
    /* For the report: GIF tags per path, register writes, image data. */
    std::string Summary() const;

private:
    /* The drawing state a primitive's pixels all use, decoded from the
       registers once per primitive (Prepare) rather than once per pixel, and
       kept with the primitive while it waits to be drawn. */
    struct Setup {
        u64 prim, texa;                             // PRIM (with PRMODE), TEXA
        std::shared_ptr<const std::array<u32, 256>> clut;
        u32 tex_end, frame_end, z_end;              // the blocks it reads and writes, exclusive
        int sx0, sx1, sy0, sy1;                     // SCISSOR, inclusive
        u32 tfx;
        bool tcc, linear;
        u32 tbp, tbw, tpsm, tw, th, csa;            // TEX0
        u32 mip;                                    // MipMode: levels 1 and on in `levels`
        MipLevels levels;
        u32 wms, wmt, minu, maxu, minv, maxv;       // CLAMP
        bool ate, date, zte, zmsk, abe, colclamp, fba, pabe, fge;
        u32 fcr, fcg, fcb;                          // FOGCOL
        u32 atst, aref, afail, datm;                // TEST
        u32 ztst, zbp, zpsm;                        // TEST, ZBUF
        u32 fbp, fbw, fpsm, fbmsk;                  // FRAME
        u32 a, b, c, d, fix;                        // ALPHA
    };
    Setup setup_{};
    bool setup_stale_ = false;          // !rasterize: Prepare left to DecodeTexture, which alone reads it
    void Prepare();
    /* A primitive waiting to be drawn. */
    struct Job {
        Setup s;
        Vertex v[3];
        u32 count;
        long long pixels;                       // about how many, for spreading the work
    };
    std::vector<Job> jobs_;
    void FinishJobs();
    /* One primitive, the rows of band `band` of `bands` (rows in groups of 8
       dealt round). */
    void DrawJob(const Job& job, int band, int bands);
    void Kick(bool draw);
    void Draw();
    void DrawSprite(const Job& job, int band, int bands);
    void DrawTriangle(const Job& job, int band, int bands);
    void DrawLine(const Job& job, int band, int bands);
    void Plot(const Setup& st, int x, int y, u32 z, u8 r, u8 g, u8 b, u8 a, float u, float v, bool textured, u8 fog,
              float q = 1.0f);
    u32 Texel(const Setup& st, float u, float v, float q) const;     /* filtered as TEX1 says, by Q */
    u32 Texel(const Setup& st, float u, float v, int n, bool linear) const;    /* in level n */
    u32 TexelAt(const Setup& st, int u, int v, int n = 0) const;      /* one texel, wrapped or clamped */
    void Transfer(u64 low, u64 high);           // HWREG data: host to local
    void TransferBlock(const u8* data, u32 qwords);     // IMAGE data, quadwords of it
    /* Tells on_memory of a rectangle of a buffer about to be read or written. */
    void Touch(u32 bp, u32 bw, u32 psm, u32 x, u32 y, u32 w, u32 h, bool write) const;
public:
    /* The transfer Touch last looked at (PS2HOST_GPU_WRITE_LOG: what made the
       GPU's memory come back for a write). */
    struct TouchSeen { u32 bp, bw, psm, x, y, w, h; bool write; };
    mutable TouchSeen last_transfer{};
private:
    void LocalToLocal();

    DrawState state_;
    bool own_ = false, own_check_ = false;
    Shown shown_;
    bool own_shown_ = false;
    void Set(u32 address, u64 value);
    void GiveBack();                            // the registers, as the state and the display have it
    void SetShown(const Shown& s);
    void CompareState(const NativeCall& call);
    std::FILE* record_ = nullptr;               // BeginRecord's stream
    GsPicture* keep_ = nullptr;                 // KeepInput's
    void Keep(int path, const u32* words, u32 count);
    Context ctx_[2];
    u64 prim_ = 0, prmode_ = 0, prmodecont_ = 1;
    u64 register_writes_ = 0;           // Apply's (DrawCall::generation)
    u64 texclut_ = 0, texa_ = 0, fogcol_ = 0, dthe_ = 0, colclamp_ = 1, pabe_ = 0;
    u64 bitbltbuf_ = 0, trxpos_ = 0, trxreg_ = 0, trxdir_ = 3;
    Vertex queue_[3];
    u32 queued_ = 0;
    u32 strip_ = 0;                             // vertices since the primitive started
    // Image transfer progress.
    u32 trx_x_ = 0, trx_y_ = 0;
    bool trx_active_ = false;
    u32 trx_partial_ = 0, trx_partial_bytes_ = 0;    // 24-bit pixels across quadwords
    u32 cbp0_ = 0, cbp1_ = 0;                       // CLUT bases CLD compares with
    // Privileged.
    u64 pmode_ = 0, smode2_ = 0, dispfb_[2] = {}, display_[2] = {}, bgcolor_ = 0;
    u64 primitives_ = 0, uploads_ = 0;
    std::atomic<u64> pixels_{0};               // written by the row workers too
    u64 effect_params_[14] = {};                // 0x70-0x7D (on_effect)
    // CLUT, loaded per TEX0's CLD; copied when it changes, so that queued
    // primitives keep the one they were drawn with.
    std::shared_ptr<std::array<u32, 256>> clut_ = std::make_shared<std::array<u32, 256>>();
    u64 clut_loads_ = 0;
    void LoadClut(u64 tex0);
    u64 Prim() const { return (prmodecont_ & 1) ? prim_ : ((prim_ & 7) | (prmode_ & ~7ull)); }
    bool hold_next_ = false;        // Native drew: the next path-1 packet's primitives not drawn
    bool hold_draws_ = false;       // ...that packet, going through
    const Context& Ctx() const { return ctx_[(Prim() >> 9) & 1]; }
};
#endif

/* The one GS. Inline, through a pointer set when it is made: it is asked
   for once a word of every GIF transfer. */
namespace detail {
extern Gs* g_the_gs;
Gs& MakeGs();
}  // namespace detail
#if !PS2HOST_NATIVE_ONLY
/* PS2HOST_GS_CENSUS=1: what the GS still draws from packets, said now (a run's end; and every 600 pictures). */
void SayCensus();
/* An image about to be sent into local memory (HOST to LOCAL), for that count. */
void CensusUpload(const GifState& gif, u64 bitbltbuf, u64 trxreg);
#endif

inline Gs& TheGs() {
    Gs* gs = detail::g_the_gs;
    return gs ? *gs : detail::MakeGs();
}

}  // namespace gs

/* What the display shows from here on, in turn with the draws (a port's flip: no privileged register written). */
void ShowPicture(const gs::Gs::Shown& shown);

}  // namespace ps2host

#endif  /* PS2HOST_GS_H */
