/* MPEG-1 and MPEG-2 video, decoded natively (ps2host/mpeg_video.h). */

#include "ps2host/mpeg_video.h"

#include <algorithm>
#include <array>
#include <cstring>
#include <deque>

#include "mpeg_idct.h"

namespace ps2host::mpeg {

namespace {

using s32 = std::int32_t;
using u16 = std::uint16_t;
using u64 = std::uint64_t;

// ---------------------------------------------------------------- tables

// The VLC tables the IPU decodes with (ipu_tables.inc), and its kinds of value.
struct Vlc {
    u16 code;
    u8 length;
    s32 value;
};
constexpr s32 kEscape = -1, kEndOfBlock = -2;

#include "ipu_tables.inc"

// A VLC table as a lookup on the next 16 bits: the length (0: no such code)
// and the value.
struct Lookup {
    std::vector<u8> length;
    std::vector<s32> value;
};

template <std::size_t N>
Lookup Build(const Vlc (&codes)[N]) {
    Lookup t{std::vector<u8>(65536, 0), std::vector<s32>(65536, 0)};
    for (const Vlc& v : codes) {
        const u32 first = u32(v.code) << (16 - v.length), count = 1u << (16 - v.length);
        for (u32 i = 0; i < count; ++i) {
            t.length[first + i] = v.length;
            t.value[first + i] = v.value;
        }
    }
    return t;
}

const Lookup& DcLuminance() { static const Lookup t = Build(kDcLuminance); return t; }
const Lookup& DcChrominance() { static const Lookup t = Build(kDcChrominance); return t; }
const Lookup& AddressIncrement() { static const Lookup t = Build(kAddressIncrement); return t; }
const Lookup& BlockPattern() { static const Lookup t = Build(kBlockPattern); return t; }
const Lookup& MotionCode() { static const Lookup t = Build(kMotionCode); return t; }
const Lookup& CoefficientsB14() { static const Lookup t = Build(kCoefficientsB14); return t; }
const Lookup& CoefficientsB15() { static const Lookup t = Build(kCoefficientsB15); return t; }

// B.2-B.4 macroblock_type by picture type: quant 0x10 | motion_forward 8 |
// motion_backward 4 | pattern 2 | intra 1 (as ipu.cpp).
const Vlc kTypeI[] = {{0x1, 1, 0x01}, {0x1, 2, 0x11}};
const Vlc kTypeP[] = {{0x1, 1, 0x0A}, {0x1, 2, 0x02}, {0x1, 3, 0x08}, {0x3, 5, 0x01},
                      {0x2, 5, 0x1A}, {0x1, 5, 0x12}, {0x1, 6, 0x11}};
const Vlc kTypeB[] = {{0x2, 2, 0x0C}, {0x3, 2, 0x0E}, {0x2, 3, 0x04}, {0x3, 3, 0x06},
                      {0x2, 4, 0x08}, {0x3, 4, 0x0A}, {0x3, 5, 0x01}, {0x2, 5, 0x1E},
                      {0x3, 6, 0x1A}, {0x2, 6, 0x16}, {0x1, 6, 0x11}};
const Lookup& MacroblockType(int picture) {
    static const Lookup i = Build(kTypeI), p = Build(kTypeP), b = Build(kTypeB);
    return picture == 1 ? i : picture == 2 ? p : b;
}
constexpr u32 kQuant = 0x10, kForward = 8, kBackward = 4, kPattern = 2, kIntra = 1;

constexpr u8 kZigZag[64] = {0,  1,  8,  16, 9,  2,  3,  10, 17, 24, 32, 25, 18, 11, 4,  5,
                            12, 19, 26, 33, 40, 48, 41, 34, 27, 20, 13, 6,  7,  14, 21, 28,
                            35, 42, 49, 56, 57, 50, 43, 36, 29, 22, 15, 23, 30, 37, 44, 51,
                            58, 59, 52, 45, 38, 31, 39, 46, 53, 60, 61, 54, 47, 55, 62, 63};
constexpr u8 kAlternate[64] = {0,  8,  16, 24, 1,  9,  2,  10, 17, 25, 32, 40, 48, 56, 57, 49,
                               41, 33, 26, 18, 3,  11, 4,  12, 19, 27, 34, 42, 50, 58, 35, 43,
                               51, 59, 20, 28, 5,  13, 6,  14, 21, 29, 36, 44, 52, 60, 37, 45,
                               53, 61, 22, 30, 7,  15, 23, 31, 38, 46, 54, 62, 39, 47, 55, 63};
constexpr u8 kNonLinearScale[32] = {0,  1,  2,  3,  4,  5,  6,  7,  8,  10, 12, 14, 16, 18,  20,  22,
                                    24, 28, 32, 36, 40, 44, 48, 52, 56, 64, 72, 80, 88, 96, 104, 112};
// The default intra matrix, in natural order (6.3.11).
constexpr u8 kDefaultIntra[64] = {8,  16, 19, 22, 26, 27, 29, 34, 16, 16, 22, 24, 27, 29, 34, 37,
                                  19, 22, 26, 27, 29, 34, 34, 38, 22, 22, 26, 27, 29, 34, 37, 40,
                                  22, 26, 27, 29, 32, 35, 40, 48, 26, 27, 29, 32, 35, 40, 48, 58,
                                  26, 27, 29, 34, 38, 46, 56, 69, 27, 29, 35, 38, 46, 56, 69, 83};
constexpr double kFrameRates[16] = {0, 24000.0 / 1001, 24, 25, 30000.0 / 1001, 30, 50, 60000.0 / 1001, 60,
                                    0, 0, 0, 0, 0, 0, 0};

// ---------------------------------------------------------------- bits

struct Bits {
    const u8* data = nullptr;
    std::size_t size = 0;             // bytes
    u64 bit = 0;

    u32 Peek(u32 n) const {           // n <= 32; zeros past the end
        u64 window = 0;
        const std::size_t at = std::size_t(bit >> 3);
        for (std::size_t i = 0; i < 5; ++i) window = (window << 8) | (at + i < size ? data[at + i] : 0);
        return u32((window >> (40 - (bit & 7) - n)) & ((u64(1) << n) - 1));
    }
    u32 Get(u32 n) {
        const u32 v = Peek(n);
        bit += n;
        return v;
    }
    s32 Signed(u32 n) { return s32(Get(n) << (32 - n)) >> (32 - n); }
    void Skip(u32 n) { bit += n; }
    bool Over() const { return (bit >> 3) >= size; }
    s32 Vlc(const Lookup& t, u32* length) {
        const u32 window = Peek(16);
        *length = t.length[window];
        bit += *length;
        return t.value[window];
    }
};

// Where the next start code (00 00 01) is at or after `from`, or `size`.
std::size_t FindStart(const u8* data, std::size_t size, std::size_t from) {
    for (std::size_t i = from; i + 3 <= size; ++i)
        if (data[i] == 0 && data[i + 1] == 0 && data[i + 2] == 1) return i;
    return size;
}

struct Frame {
    std::vector<u8> plane[3];
    char type = 'I';
};

}  // namespace

// ---------------------------------------------------------------- the decoder

struct VideoDecoder::Impl {
    std::vector<u8> es;               // elementary stream bytes not yet used
    std::size_t scan = 0;             // where the next unit starts in `es`
    bool finished = false;

    // The sequence.
    bool have_sequence = false, mpeg2 = false;
    int width = 0, height = 0, mb_width = 0, mb_height = 0, rate_code = 0;
    u8 intra_matrix[64], non_intra_matrix[64];     // natural order

    // The picture.
    int type = 0;                     // 1 I, 2 P, 3 B
    int f_code[2][2] = {{1, 1}, {1, 1}};
    bool full_pel[2] = {false, false};
    int intra_dc_precision = 0, structure = 3;
    bool frame_pred_frame_dct = true, concealment = false, q_scale_type = false;
    bool intra_vlc_format = false, alternate_scan = false;

    // The slice and macroblock.
    int quantiser_code = 1;
    s32 dc_pred[3] = {128, 128, 128};
    int pmv[2][2] = {{0, 0}, {0, 0}};               // [direction][x, y], half pels
    u32 last_type = 0;                              // the last coded macroblock's (B skips)
    int last_motion[2][2] = {{0, 0}, {0, 0}};       // its vectors, for skipped B macroblocks

    // Pictures: the references (older, newer) and the one being made.
    std::unique_ptr<Frame> refs[2], current;
    std::deque<Picture> ready;
    long shown = 0;

    std::string error;

    Impl() {
        std::copy(kDefaultIntra, kDefaultIntra + 64, intra_matrix);
        std::fill(non_intra_matrix, non_intra_matrix + 64, u8(16));
    }

    bool Failed() const { return !error.empty(); }
    // Where decoding is, for an error's message.
    long decoded = 0;                 // pictures, in stream order
    int at_row = -1, at_macroblock = -1;

    // A slice that cannot be read to its end (damaged data): the rest of it
    // is concealed - the previous picture's pixels there - and decoding goes
    // on at the next slice, as a player's decoder does. Counted (Damaged).
    bool damaged_now = false;
    long damaged = 0;
    std::string damage;
    void Damage(const std::string& why) {
        if (damaged_now) return;
        damaged_now = true;
        ++damaged;
        damage = why + " (picture " + std::to_string(decoded) + ", slice " + std::to_string(at_row) +
                 ", macroblock " + std::to_string(at_macroblock) + ")";
    }
    bool Stopped() const { return damaged_now || Failed(); }

    void Fail(const std::string& why) {
        if (!error.empty()) return;
        error = why;
        if (at_row >= 0)
            error += " (picture " + std::to_string(decoded) + ", " + "?IPB"[type >= 0 && type <= 3 ? type : 0] + ", slice " +
                     std::to_string(at_row) + ", macroblock " + std::to_string(at_macroblock) + ")";
    }

    // ---- headers

    void SequenceHeader(Bits& b) {
        const int w = int(b.Get(12)), h = int(b.Get(12));
        b.Skip(4);                                   // aspect ratio
        rate_code = int(b.Get(4));
        b.Skip(18 + 1 + 10 + 1);                     // bit rate, marker, VBV, constrained
        if (b.Get(1))
            for (int i = 0; i < 64; ++i) intra_matrix[kZigZag[i]] = u8(b.Get(8));
        else
            std::copy(kDefaultIntra, kDefaultIntra + 64, intra_matrix);
        if (b.Get(1))
            for (int i = 0; i < 64; ++i) non_intra_matrix[kZigZag[i]] = u8(b.Get(8));
        else
            std::fill(non_intra_matrix, non_intra_matrix + 64, u8(16));
        if (w <= 0 || h <= 0 || w > 4096 || h > 4096) return Fail("a sequence header's size is wrong");
        if (have_sequence && (w != width || h != height)) {
            // A new size: the references go (a stream of several movies).
            Flush();
            refs[0].reset();
            refs[1].reset();
        }
        width = w;
        height = h;
        mb_width = (w + 15) / 16;
        mb_height = (h + 15) / 16;
        have_sequence = true;
        mpeg2 = false;                               // until a sequence extension says so
    }

    void Extension(Bits& b, bool in_picture) {
        const u32 id = b.Get(4);
        if (id == 1 && !in_picture) {                // sequence extension
            mpeg2 = true;
            b.Skip(8);                               // profile and level
            const bool progressive = b.Get(1);
            const u32 chroma = b.Get(2);
            if (chroma != 1) Fail("not 4:2:0 video");
            (void)progressive;                       // the pictures say (structure, progressive_frame)
        } else if (id == 8 && in_picture) {          // picture coding extension
            f_code[0][0] = int(b.Get(4));
            f_code[0][1] = int(b.Get(4));
            f_code[1][0] = int(b.Get(4));
            f_code[1][1] = int(b.Get(4));
            intra_dc_precision = int(b.Get(2));
            structure = int(b.Get(2));
            b.Skip(1);                               // top_field_first
            frame_pred_frame_dct = b.Get(1);
            concealment = b.Get(1);
            q_scale_type = b.Get(1);
            intra_vlc_format = b.Get(1);
            alternate_scan = b.Get(1);
        } else if (id == 3) {                        // quant matrix extension
            if (b.Get(1))
                for (int i = 0; i < 64; ++i) intra_matrix[kZigZag[i]] = u8(b.Get(8));
            if (b.Get(1))
                for (int i = 0; i < 64; ++i) non_intra_matrix[kZigZag[i]] = u8(b.Get(8));
        }
    }

    // ---- units

    /* Decodes what is complete in `es` (everything at the stream's end). */
    void Run() {
        while (!Failed() && !Enough()) {
            const std::size_t start = FindStart(es.data(), es.size(), scan);
            if (start >= es.size()) {
                scan = es.size() > 2 ? es.size() - 2 : 0;
                break;
            }
            if (start + 4 > es.size()) {
                scan = start;
                break;
            }
            const u8 code = es[start + 3];
            std::size_t end;
            if (code == 0x00) {                      // a picture: to the next picture or header
                end = start + 4;
                for (;;) {
                    end = FindStart(es.data(), es.size(), end);
                    if (end + 4 > es.size()) { end = es.size(); break; }
                    const u8 next = es[end + 3];
                    if (next == 0x00 || next == 0xB3 || next == 0xB7 || next == 0xB8) break;
                    end += 3;
                }
                if (end >= es.size() && !finished) {
                    if (end - start > kLongestPicture) Fail("a picture without an end");
                    scan = start;
                    break;
                }
                DecodePicture(start, end);
            } else {
                end = FindStart(es.data(), es.size(), start + 4);
                if (end >= es.size() && !finished && code != 0xB7) { scan = start; break; }
                Bits b{es.data() + start + 4, end - start - 4, 0};
                if (code == 0xB3) SequenceHeader(b);
                else if (code == 0xB5) Extension(b, false);
                else if (code == 0xB7) {             // the sequence's end: nothing until a new header
                    Flush();
                    have_sequence = false;
                }
            }
            scan = end;
        }
        // What is used is dropped now and then.
        if (scan > (1u << 20)) {
            es.erase(es.begin(), es.begin() + std::ptrdiff_t(scan));
            scan = 0;
        }
    }

    /* Pictures waiting to be taken (Next): past so many bytes of them decoding pauses, and goes on as they are taken.
       A few bytes of a file can say a picture of 4096 x 4096: decoded as fast as they are fed, they filled the memory. */
    static constexpr std::size_t kMostWaiting = std::size_t(256) << 20;
    static constexpr std::size_t kLongestPicture = std::size_t(16) << 20;     // coded, in bytes
    std::size_t waiting = 0;
    bool Enough() const { return waiting >= kMostWaiting; }

    void DecodePicture(std::size_t start, std::size_t end) {
        if (!have_sequence) return;                  // pictures before any header: passed over
        Bits b{es.data() + start + 4, end - start - 4, 0};
        b.Skip(10);                                  // temporal reference
        type = int(b.Get(3));
        b.Skip(16);                                  // vbv delay
        full_pel[0] = full_pel[1] = false;
        if (type == 2 || type == 3) {
            full_pel[0] = b.Get(1);
            f_code[0][0] = f_code[0][1] = int(b.Get(3));
        }
        if (type == 3) {
            full_pel[1] = b.Get(1);
            f_code[1][0] = f_code[1][1] = int(b.Get(3));
        }
        if (type < 1 || type > 3) return Fail("a D picture or an unknown picture type");
        ++decoded;
        // MPEG-1's defaults; a picture coding extension sets MPEG-2's.
        intra_dc_precision = 0;
        structure = 3;
        frame_pred_frame_dct = true;
        concealment = q_scale_type = intra_vlc_format = alternate_scan = false;

        // B pictures need both references; P one (an open GOP's first B pictures go).
        if (type == 3 && !(refs[0] && refs[1])) return;
        if (type == 2 && !refs[1]) return;

        current = std::make_unique<Frame>();
        const std::size_t luma = std::size_t(mb_width) * 16 * mb_height * 16;
        current->plane[0].assign(luma, 16);
        current->plane[1].assign(luma / 4, 128);
        current->plane[2].assign(luma / 4, 128);
        current->type = "?IPB"[type];

        std::size_t at = start + 4;
        for (;;) {
            at = FindStart(es.data(), end, at);
            if (at + 4 > end) break;
            const u8 code = es[at + 3];
            const std::size_t next = FindStart(es.data(), end, at + 4);
            Bits u{es.data() + at + 4, next - at - 4, 0};
            if (code == 0xB5) {
                Extension(u, true);
                if (mpeg2 && structure != 3) return Fail("an interlaced (field) picture");
            } else if (code >= 0x01 && code <= 0xAF) {
                Slice(u, code - 1);
                if (Failed()) return;
            }
            at = next;
        }

        if (type == 3) {
            Output(*current);
            current.reset();
        } else {
            if (refs[1]) Output(*refs[1]);
            refs[0] = std::move(refs[1]);
            refs[1] = std::move(current);
        }
    }

    /* Decodes what there is, and gives out the last pictures at the stream's end - as far as they are taken. */
    bool flushed = false;
    void Go() {
        const bool failed = Failed();
        Run();
        if (finished && !failed && !flushed && !Enough()) flushed = true, Flush();
    }

    void Flush() {
        if (refs[1]) Output(*refs[1]);
        refs[0].reset();
        refs[1].reset();
    }

    void Output(const Frame& f) {
        Picture p;
        p.width = width;
        p.height = height;
        p.coded_width = mb_width * 16;
        p.coded_height = mb_height * 16;
        p.y = f.plane[0];
        p.cb = f.plane[1];
        p.cr = f.plane[2];
        p.type = f.type;
        p.number = shown++;
        waiting += p.y.size() + p.cb.size() + p.cr.size();
        ready.push_back(std::move(p));
    }

    // ---- slices and macroblocks

    void ResetDc() { dc_pred[0] = dc_pred[1] = dc_pred[2] = 128 << intra_dc_precision; }
    void ResetVectors() { pmv[0][0] = pmv[0][1] = pmv[1][0] = pmv[1][1] = 0; }

    void Slice(Bits& b, int row) {
        if (row >= mb_height) return;
        at_row = row;
        quantiser_code = int(b.Get(5));
        while (b.Get(1)) b.Skip(8);                  // extra slice information
        ResetDc();
        ResetVectors();
        int address = row * mb_width - 1;
        bool first = true;
        while (!b.Over()) {
            // macroblock_address_increment, its escapes and stuffing
            int increment = 0;
            for (;;) {
                u32 length = 0;
                const s32 v = b.Vlc(AddressIncrement(), &length);
                if (!length) {
                    if (b.Peek(23) == 0) return;     // the slice's end (zero stuffing)
                    Damage("a bad macroblock address increment");
                    damaged_now = false;
                    Conceal(address + 1, (row + 1) * mb_width);
                    return;
                }
                if (v == 0x22) continue;             // stuffing (MPEG-1)
                if (v == 0x23) { increment += 33; continue; }
                increment += v;
                break;
            }
            // Its place before the skipped ones are written: a damaged slice may skip past the picture's end.
            if (increment >= mb_width * mb_height - address) {
                Damage("a macroblock past the picture");
                damaged_now = false;
                Conceal(address + 1, (row + 1) * mb_width);
                return;
            }
            if (!first && increment > 1) {
                if (type == 1) {                     // (an I picture has every macroblock, and may have no reference)
                    Damage("a skipped macroblock in an I picture");
                    damaged_now = false;
                    Conceal(address + 1, (row + 1) * mb_width);
                    return;
                }
                for (int k = 1; k < increment; ++k) Skipped(address + k);
            }
            address += increment;
            first = false;
            at_macroblock = address;
            Macroblock(b, address);
            if (damaged_now) {
                damaged_now = false;
                Conceal(address, (address / mb_width + 1) * mb_width);
                return;
            }
            if (Failed()) return;
            if (b.Peek(23) == 0) return;             // the slice ends here
        }
    }

    /* Macroblocks [from, to) as the newest reference has them (grey without one). */
    void Conceal(int from, int to) {
        const Frame* ref = refs[1].get();
        for (int address = from; address < to && address < mb_width * mb_height; ++address) {
            const int mx = (address % mb_width) * 16, my = (address / mb_width) * 16;
            for (int plane = 0; plane < 3; ++plane) {
                const int size = plane ? 8 : 16, w = mb_width * size;
                const int x = plane ? mx / 2 : mx, y = plane ? my / 2 : my;
                for (int row = 0; row < size; ++row) {
                    u8* out = current->plane[plane].data() + std::size_t(y + row) * w + x;
                    if (ref) std::memcpy(out, ref->plane[plane].data() + std::size_t(y + row) * w + x, std::size_t(size));
                    else std::memset(out, plane ? 128 : 16, std::size_t(size));
                }
            }
        }
    }

    void Skipped(int address) {
        ResetDc();
        const int mx = (address % mb_width) * 16, my = (address / mb_width) * 16;
        if (type == 2) {                             // P: copied from the reference
            ResetVectors();
            Predict(mx, my, kForward, 0, 0, 0, 0);
        } else {                                     // B: as the last macroblock predicted
            Predict(mx, my, last_type & (kForward | kBackward), last_motion[0][0], last_motion[0][1],
                    last_motion[1][0], last_motion[1][1]);
        }
    }

    int MotionVector(Bits& b, int direction, int axis) {
        const int r_size = f_code[direction][axis] - 1;
        if (r_size < 0) { Damage("a motion vector of no size"); return 0; }
        u32 length = 0;
        int code = b.Vlc(MotionCode(), &length);
        if (!length) { Damage("a bad motion code"); return 0; }
        if (code && b.Get(1)) code = -code;
        int delta = code;
        if (r_size > 0 && code != 0) {
            const int residual = int(b.Get(u32(r_size)));
            delta = ((std::abs(code) - 1) << r_size) + residual + 1;
            if (code < 0) delta = -delta;
        }
        const int f = 1 << r_size, low = -16 * f, high = 16 * f - 1, range = 32 * f;
        int vector = pmv[direction][axis] + delta;
        if (vector < low) vector += range;
        else if (vector > high) vector -= range;
        pmv[direction][axis] = vector;
        return vector;
    }

    void Macroblock(Bits& b, int address) {
        const int mx = (address % mb_width) * 16, my = (address / mb_width) * 16;
        u32 length = 0;
        u32 mb = u32(b.Vlc(MacroblockType(type), &length));
        if (!length) return Damage("a bad macroblock type");
        bool field_dct = false;
        if (mpeg2 && structure == 3 && !frame_pred_frame_dct) {
            if (mb & (kForward | kBackward)) {
                if (b.Get(2) != 2) return Fail("field prediction (interlaced video)");
            }
            if (mb & (kIntra | kPattern)) field_dct = b.Get(1);
        }
        if (mb & kQuant) quantiser_code = int(b.Get(5));

        int vectors[2][2] = {{0, 0}, {0, 0}};
        const auto read = [&](int d) {
            vectors[d][0] = MotionVector(b, d, 0);
            vectors[d][1] = MotionVector(b, d, 1);
        };
        if (mb & kIntra) {
            if (mpeg2 && concealment) {
                read(0);
                b.Skip(1);                           // marker
            }
        } else {
            if (mb & kForward) read(0);
            if (mb & kBackward) read(1);
        }
        if (Stopped()) return;

        u32 pattern = 0;
        if (mb & kIntra) {
            pattern = 63;
            if (!(mpeg2 && concealment)) ResetVectors();
        } else {
            ResetDc();
            if (mb & kPattern) {
                pattern = u32(b.Vlc(BlockPattern(), &length));
                if (!length) return Damage("a bad coded block pattern");
            }
            if (type == 2 && !(mb & kForward)) {     // P, no motion: a zero vector
                ResetVectors();
                mb |= kForward;
            }
            // MPEG-1 full-pel vectors in half pels.
            for (int d = 0; d < 2; ++d)
                if (full_pel[d]) vectors[d][0] *= 2, vectors[d][1] *= 2;
            Predict(mx, my, mb & (kForward | kBackward), vectors[0][0], vectors[0][1], vectors[1][0], vectors[1][1]);
            last_type = mb;
            std::memcpy(last_motion, vectors, sizeof vectors);
        }

        const u32 scale = (mpeg2 && q_scale_type) ? kNonLinearScale[quantiser_code] : u32(quantiser_code) << 1;
        for (int k = 0; k < 6; ++k) {
            if (!(pattern & (32u >> k))) continue;
            s32 coefficients[64], pixels[64];
            if (!Block(b, (mb & kIntra) != 0, k < 4 ? 0 : k - 3, scale, coefficients)) return;
            mpeg_dsp::Idct(coefficients, pixels);
            Place(mx, my, k, field_dct, (mb & kIntra) != 0, pixels);
        }
    }

    /* One block's coefficients, dequantised, in natural order - ipu.cpp's Block. */
    bool Block(Bits& b, bool intra, int component, u32 scale, s32 coefficients[64]) {
        std::fill(coefficients, coefficients + 64, 0);
        const u8* scan = alternate_scan ? kAlternate : kZigZag;
        const u8* matrix = intra ? intra_matrix : non_intra_matrix;
        int index = 0;
        if (intra) {
            u32 length = 0;
            const s32 size = b.Vlc(component == 0 ? DcLuminance() : DcChrominance(), &length);
            if (!length) { Damage("a bad DC size"); return false; }
            s32 differential = 0;
            if (size) {
                const u32 bits = b.Get(u32(size));
                differential = (bits >> (size - 1)) ? s32(bits) : s32(bits) - (1 << size) + 1;
            }
            dc_pred[component] += differential;
            coefficients[0] = dc_pred[component] << (3 - intra_dc_precision);
            index = 1;
        }
        const Lookup& table = (intra && intra_vlc_format) ? CoefficientsB15() : CoefficientsB14();
        bool first = !intra;
        for (;;) {
            s32 run, level;
            if (first && b.Peek(1)) {                // the first coefficient: "1s" is run 0, level 1
                b.Skip(1);
                run = 0;
                level = b.Get(1) ? -1 : 1;
            } else {
                u32 length = 0;
                const s32 value = b.Vlc(table, &length);
                if (!length) { Damage("a bad coefficient code"); return false; }
                if (value == kEndOfBlock) break;
                if (value == kEscape) {
                    run = s32(b.Get(6));
                    if (!mpeg2) {
                        level = b.Signed(8);
                        if (level == -128) level = s32(b.Get(8)) - 256;
                        else if (level == 0) level = s32(b.Get(8));
                    } else {
                        level = b.Signed(12);
                    }
                } else {
                    run = value >> 8;
                    level = value & 0xFF;
                    if (b.Get(1)) level = -level;
                }
            }
            first = false;
            index += run;
            if (index > 63) { Damage("a block of more than 64 coefficients"); return false; }
            const int position = scan[index];
            const s32 magnitude = level < 0 ? -level : level;
            // The matrix by the coefficient's place (ipu.cpp indexes it by scan
            // position: the same for the zig-zag scan the IPU's matrices are in).
            const s32 weight = matrix[position];
            s32 value = intra ? (magnitude * s32(scale) * weight) >> 4
                              : ((2 * magnitude + 1) * s32(scale) * weight) >> 5;
            if (!mpeg2 && value) value = (value - 1) | 1;                 // oddification
            if (level < 0) value = -value;
            coefficients[position] = std::clamp(value, -2048, 2047);
            ++index;
        }
        if (mpeg2) {                                  // mismatch control
            s32 sum = 0;
            for (int i = 0; i < 64; ++i) sum += coefficients[i];
            if ((sum & 1) == 0) coefficients[63] ^= 1;
        }
        return true;
    }

    /* A block's pixels into the picture: an intra block's as they are (0-255),
       another's added to the prediction already there. */
    void Place(int mx, int my, int k, bool field_dct, bool intra, const s32 pixels[64]) {
        int plane, x0, y0, stride, line_step = 1;
        if (k < 4) {
            plane = 0;
            stride = mb_width * 16;
            x0 = mx + (k & 1) * 8;
            if (field_dct) {
                y0 = my + (k >> 1);
                line_step = 2;
            } else {
                y0 = my + (k >> 1) * 8;
            }
        } else {
            plane = k - 3;
            stride = mb_width * 8;
            x0 = mx / 2;
            y0 = my / 2;
        }
        u8* out = current->plane[plane].data();
        for (int row = 0; row < 8; ++row) {
            u8* line = out + std::size_t(y0 + row * line_step) * stride + x0;
            for (int col = 0; col < 8; ++col) {
                const s32 p = pixels[row * 8 + col];
                line[col] = u8(std::clamp(intra ? p : line[col] + p, 0, 255));
            }
        }
    }

    /* The macroblock's prediction from the references, half-pel, averaged
       when both directions predict. */
    void Predict(int mx, int my, u32 directions, int fx, int fy, int bx, int by) {
        const bool forward = directions & kForward, backward = directions & kBackward;
        if (!forward && !backward) return;
        const Frame* from_f = type == 3 ? refs[0].get() : refs[1].get();
        const Frame* from_b = refs[1].get();
        for (int plane = 0; plane < 3; ++plane) {
            const int size = plane ? 8 : 16, w = mb_width * size, h = mb_height * size;
            const int x = plane ? mx / 2 : mx, y = plane ? my / 2 : my;
            u8 a[256], c[256];
            if (forward) Fetch(from_f->plane[plane].data(), w, h, x, y, size, plane ? fx / 2 : fx, plane ? fy / 2 : fy, a);
            if (backward) Fetch(from_b->plane[plane].data(), w, h, x, y, size, plane ? bx / 2 : bx, plane ? by / 2 : by, c);
            u8* out = current->plane[plane].data();
            for (int row = 0; row < size; ++row)
                for (int col = 0; col < size; ++col) {
                    const int i = row * size + col;
                    out[std::size_t(y + row) * w + x + col] =
                        forward && backward ? u8((a[i] + c[i] + 1) >> 1) : forward ? a[i] : c[i];
                }
        }
    }

    /* A size x size block of `ref` at (x, y) moved by the half-pel vector
       (vx, vy). Positions past the picture's edge are clamped to it. */
    static void Fetch(const u8* ref, int w, int h, int x, int y, int size, int vx, int vy, u8* out) {
        const int ix = x + (vx >> 1), iy = y + (vy >> 1), hx = vx & 1, hy = vy & 1;
        const auto at = [&](int px, int py) {
            return int(ref[std::size_t(std::clamp(py, 0, h - 1)) * w + std::clamp(px, 0, w - 1)]);
        };
        for (int row = 0; row < size; ++row)
            for (int col = 0; col < size; ++col) {
                const int px = ix + col, py = iy + row;
                int v;
                if (!hx && !hy) v = at(px, py);
                else if (hx && !hy) v = (at(px, py) + at(px + 1, py) + 1) >> 1;
                else if (!hx && hy) v = (at(px, py) + at(px, py + 1) + 1) >> 1;
                else v = (at(px, py) + at(px + 1, py) + at(px, py + 1) + at(px + 1, py + 1) + 2) >> 2;
                out[row * size + col] = u8(v);
            }
    }
};

VideoDecoder::VideoDecoder() : impl_(std::make_unique<Impl>()) {}
VideoDecoder::~VideoDecoder() = default;

void VideoDecoder::Feed(const u8* data, std::size_t n) {
    if (impl_->Failed() || impl_->finished) return;
    impl_->es.insert(impl_->es.end(), data, data + n);
    impl_->Go();
}

void VideoDecoder::Finish() {
    if (impl_->finished) return;
    impl_->finished = true;
    impl_->Go();
}

bool VideoDecoder::Next(Picture* out) {
    if (impl_->ready.empty()) return false;
    *out = std::move(impl_->ready.front());
    impl_->ready.pop_front();
    const bool paused = impl_->Enough();
    impl_->waiting -= out->y.size() + out->cb.size() + out->cr.size();
    if (paused) impl_->Go();
    return true;
}

int VideoDecoder::Width() const { return impl_->width; }
int VideoDecoder::Height() const { return impl_->height; }
double VideoDecoder::FrameRate() const { return kFrameRates[impl_->rate_code & 15]; }
bool VideoDecoder::Failed() const { return impl_->Failed(); }
long VideoDecoder::Damaged() const { return impl_->damaged; }
const std::string& VideoDecoder::Damage() const { return impl_->damage; }
const std::string& VideoDecoder::Error() const { return impl_->error; }

// ---------------------------------------------------------------- the program stream

void ProgramStream::Feed(const u8* data, std::size_t n, std::vector<u8>* video, std::vector<u8>* audio) {
    if (kind_ == 2) {                                 // an elementary stream: as it is
        video->insert(video->end(), data, data + n);
        return;
    }
    pending_.insert(pending_.end(), data, data + n);
    std::size_t at = 0;
    while (at + 4 <= pending_.size()) {
        const u8* p = pending_.data() + at;
        if (!(p[0] == 0 && p[1] == 0 && p[2] == 1)) {   // lost: on to the next start code
            const std::size_t next = FindStart(pending_.data(), pending_.size(), at + 1);
            if (next >= pending_.size()) { at = pending_.size() > 3 ? pending_.size() - 3 : at; break; }
            at = next;
            continue;
        }
        const u8 id = p[3];
        if (kind_ == 0) {
            kind_ = id == 0xBA ? 1 : 2;
            if (kind_ == 2) {
                video->insert(video->end(), pending_.begin() + std::ptrdiff_t(at), pending_.end());
                pending_.clear();
                return;
            }
        }
        if (id == 0xBA) {                             // a pack header
            if (at + 14 > pending_.size()) break;
            const std::size_t length = (p[4] >> 6) == 1 ? 14 + (p[13] & 7) : 12;
            if (at + length > pending_.size()) break;
            at += length;
            continue;
        }
        if (id == 0xB9) { at += 4; continue; }        // the program's end
        if (id < 0xBB) { at += 4; continue; }         // not a packet: passed over
        if (at + 6 > pending_.size()) break;
        const std::size_t length = 6 + ((std::size_t(p[4]) << 8) | p[5]);
        if (at + length > pending_.size()) break;
        const bool audio_stream = audio && id >= 0xC0 && id <= 0xDF && (audio_id_ < 0 || audio_id_ == id);
        if (id == 0xE0 || audio_stream) {             // the video, or the sound
            if (audio_stream) audio_id_ = id;
            std::vector<u8>* to = id == 0xE0 ? video : audio;
            std::size_t h = 6;
            if (length > 6 && (p[6] >> 6) == 2) {     // MPEG-2's PES header
                h = length > 8 ? 9 + p[8] : length;
            } else {                                  // MPEG-1's
                while (h < length && p[h] == 0xFF) ++h;
                if (h < length && (p[h] >> 6) == 1) h += 2;
                if (h < length) {
                    if ((p[h] >> 4) == 2) h += 5;
                    else if ((p[h] >> 4) == 3) h += 10;
                    else h += 1;
                }
            }
            if (h < length) to->insert(to->end(), p + h, p + length);
        }
        at += length;
    }
    pending_.erase(pending_.begin(), pending_.begin() + std::ptrdiff_t(std::min(at, pending_.size())));
}

void ProgramStream::Finish(std::vector<u8>* video) {
    if (kind_ == 2) video->insert(video->end(), pending_.begin(), pending_.end());
    pending_.clear();
}

// ---------------------------------------------------------------- colour

void ToRgba(const Picture& picture, u32* out, std::size_t stride, u8 alpha) {
    static const auto kLuma = [] {
        std::array<int, 256> t{};
        for (int y = 0; y < 256; ++y) t[y] = (0x95 * std::max(0, y - 16)) >> 6;
        return t;
    }();
    const int cw = picture.coded_width / 2;
    std::vector<int> red(static_cast<std::size_t>(cw)), green(static_cast<std::size_t>(cw)),
        blue(static_cast<std::size_t>(cw));
    for (int y = 0; y < picture.height; ++y) {
        if ((y & 1) == 0) {                           // the chroma line's terms (the IPU's CSC)
            const u8* cb = picture.cb.data() + std::size_t(y / 2) * cw;
            const u8* cr = picture.cr.data() + std::size_t(y / 2) * cw;
            for (int i = 0; i < cw; ++i) {
                const int b = int(cb[i]) - 128, r = int(cr[i]) - 128;
                red[i] = ((0xCC * r) >> 6) + 1;
                green[i] = ((-0x68 * r) >> 6) + ((-0x32 * b) >> 6) + 1;
                blue[i] = ((0x102 * b) >> 6) + 1;
            }
        }
        const u8* luma = picture.y.data() + std::size_t(y) * picture.coded_width;
        u32* line = out + std::size_t(y) * stride;
        for (int x = 0; x < picture.width; ++x) {
            const int l = kLuma[luma[x]], c = x >> 1;
            const int r = std::clamp((l + red[c]) >> 1, 0, 255);
            const int g = std::clamp((l + green[c]) >> 1, 0, 255);
            const int b = std::clamp((l + blue[c]) >> 1, 0, 255);
            line[x] = u32(r) | u32(g) << 8 | u32(b) << 16 | u32(alpha) << 24;
        }
    }
}

}  // namespace ps2host::mpeg
