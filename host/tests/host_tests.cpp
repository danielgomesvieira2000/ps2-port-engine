/*
 * The host's own tests, independent of any game: built with every port and run
 * by engine/tools/port.py before the port itself.
 */

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iterator>
#include <memory>
#include <string>
#include <system_error>
#include <thread>
#include <vector>

#include "ps2host/direct_call.h"
#include "ps2host/disc.h"
#include "ps2host/dma.h"
#include "ps2host/gs.h"
#include "ps2host/bindings.h"
#include "ps2host/custom_songs.h"
#include "ps2host/host.h"
#include "ps2host/hud.h"
#include "ps2host/libnet.h"
#include "ps2host/world_scale.h"
#include "ps2host/save_file.h"
#include "ps2host/settings.h"
#include "ps2host/run.h"
#include "ps2host/scene_2d.h"
#if !PS2HOST_NATIVE_ONLY            // (their tests go with them: a native-only build has none of the three)
#include "ps2host/ipu.h"
#include "iop_vm_internal.h"
#include "spu2.h"
#endif
#include "ps2host/mixer.h"
#include "ps2host/music.h"
#include "ps2host/mc2.h"
#include "ps2host/memory.h"
#if !PS2HOST_NATIVE_ONLY
#include "ps2host/vif.h"
#endif
#include "ps2host/path3.h"
#include "ps2host/picture_fit.h"
#include "ps2host/texture_pack.h"
#if !PS2HOST_NATIVE_ONLY
#include "ps2host/vu.h"
#endif
#if !PS2HOST_NATIVE_ONLY
#include "ps2host/vu_core.h"
#endif
#include "ps2rt/generated.h"

#if PS2HOST_VULKAN
#include "ps2gpu/gs_renderer.h"
#include "ps2gpu/vblank_fit.h"
#endif
#include "ps2host/refresh_lock.h"
#include "damaged_files.h"

#if !PS2HOST_NATIVE_ONLY
/* vu_corpus.cpp (vurecomp.py --corpus, as the build goes): the random programs, compiled. */
const ps2host::VuCompiled* VuGeneratedPrograms(std::size_t* count);
#endif

namespace {

int g_failures = 0;

void Check(bool ok, const char* what) {
    if (!ok) {
        std::printf("FAIL: %s\n", what);
        ++g_failures;
    }
}

/* A test's folder or file in the temporary folder, of this run alone: several trees run these tests at once. */
std::filesystem::path OwnTestPath(const char* name) {
    static const std::string run = std::to_string(std::chrono::steady_clock::now().time_since_epoch().count());
    return std::filesystem::temp_directory_path() / (run + "_" + name);
}

/* A film on a picture (picture_fit.h): the same scale both ways for every film and picture shape, all of the video in the
   picture, as large as that allows; on 4:3 what the console shows. */
void FilmsAreNeverStretched() {
    using ps2host::FitBox;
    struct Film { ps2host::ConsoleFilm film; FitBox at_4_3; };      // (its place on the console's picture, in 512 x 448)
    constexpr double k76 = 7.0 / 6;
    const Film films[] = {
        {{{0, 0, 512, 320}, {0, 0, 512, 320}, k76, 1.25}, {0, 64, 512, 384}}, {{{0, 0, 512, 320}, {0, 0, 512, 319}, k76, 1.25}, {0, 64, 512, 384}},
        {{{0, 0, 512, 368}, {0, 4, 512, 364}, k76, 1.25}, {0, 40, 512, 408}}, {{{0, 0, 512, 448}, {0, 74, 512, 374}, k76, 1.25}, {0, 0, 512, 448}},
        {{{0, 0, 512, 448}, {0, 0, 512, 448}, k76, 1}, {0, 0, 512, 448}}, {{{0, 0, 512, 448}, {0, 0, 512, 448}, k76, 1.25}, {0, 0, 512, 448}},
        {{{0, 0, 512, 448}, {0, 0, 512, 448}, k76, k76}, {0, 0, 512, 448}}, {{{0, 0, 512, 416}, {0, 0, 512, 416}, k76, k76}, {0, 16, 512, 432}},
        {{{0, 0, 256, 224}, {0, 0, 256, 224}, k76, k76}, {0, 0, 512, 448}},
        // (a player's own: square pixels, whole)
        {{{0, 0, 1920, 1080}, {0, 0, 1920, 1080}, 1, 1}, {0, 56, 512, 392}}, {{{0, 0, 640, 480}, {0, 0, 640, 480}, 1, 1}, {0, 0, 512, 448}},
        {{{0, 0, 1080, 1920}, {0, 0, 1080, 1920}, 1, 1}, {148, 0, 364, 448}}, {{{0, 0, 17, 5}, {0, 0, 17, 5}, 1, 1}, {0, 224 - 448 / 5.1, 512, 224 + 448 / 5.1}}};
    const auto near = [](double a, double b) { return std::abs(a - b) < 1e-9; };
    const auto same = [&near](const FitBox& a, const FitBox& b) { return near(a.x0, b.x0) && near(a.y0, b.y0) && near(a.x1, b.x1) && near(a.y1, b.y1); };
    bool console = true;
    for (const Film& f : films) {
        const FitBox to = ps2host::FitConsoleFilm(f.film, 4.0 / 3).to;
        const double off = std::abs(to.x0 * 512 - f.at_4_3.x0) + std::abs(to.y0 * 448 - f.at_4_3.y0) + std::abs(to.x1 * 512 - f.at_4_3.x1) + std::abs(to.y1 * 448 - f.at_4_3.y1);
        console = console && off < 1e-6;
    }
    Check(console, "a film on 4:3 is where the console shows it");
    bool even = true, whole = true, inside = true, touching = true, middle = true;
    for (const Film& f : films)
        for (const double shape : {0.25, 0.5, 9.0 / 16, 1.0, 1.2, 1.25, 4.0 / 3, 1.34, 1.4, 1.5, 1.6, 16.0 / 9, 2.0, 21.0 / 9, 2.39, 3.0, 32.0 / 9, 5.0, 12.0}) {
            const ps2host::PictureFit fit = ps2host::FitConsoleFilm(f.film, shape);
            const bool wide = shape > 1.3334;
            const FitBox& to = fit.to;
            even = even && std::abs(ps2host::ShownPixel(fit, shape) / (wide ? f.film.pixel : f.film.console) - 1) < 1e-9;
            whole = whole && same(fit.from, wide ? f.film.film : f.film.frame);
            inside = inside && to.x0 >= 0 && to.y0 >= 0 && to.x1 <= 1 && to.y1 <= 1;
            touching = touching && ((near(to.x0, 0) && near(to.x1, 1)) || (near(to.y0, 0) && near(to.y1, 1)));
            middle = middle && near(to.x0 + to.x1, 1) && near(to.y0 + to.y1, 1);
        }
    Check(even, "a film's pixel keeps its shape at every picture shape");
    Check(whole, "nothing of a film's video is cut");
    Check(inside, "all of a film is in the picture");
    Check(touching, "a film is as large as the picture allows");
    Check(middle, "a film is in the picture's middle");
}

void MirrorsReachTheSameRam() {
    ps2host::Memory& m = ps2host::GuestMemory();
    m.Write(0x00100000u, 0x11223344u, 4);
    Check(m.Read(0x20100000u, 4) == 0x11223344u, "uncached mirror");
    Check(m.Read(0x30100000u, 4) == 0x11223344u, "uncached-accelerated mirror");
    Check(m.Read(0x80100000u, 4) == 0x11223344u, "kseg0");
    Check(m.Read(0xA0100000u, 4) == 0x11223344u, "kseg1");
}

void LoadsExtendAsTheEeDoes() {
    generated::Write32(0x00100010u, 0x80000001u);
    Check(generated::ReadS32(0x00100010u) == 0xFFFFFFFF80000001ull, "lw sign-extends");
    Check(generated::ReadU32(0x00100010u) == 0x80000001ull, "lwu zero-extends");
    generated::Write8(0x00100014u, 0xF0);
    Check(generated::ReadS8(0x00100014u) == 0xFFFFFFFFFFFFFFF0ull, "lb sign-extends");
}

void OutsideMemoryFaults() {
    bool faulted = false;
    try {
        ps2host::GuestMemory().Read(0x40000000u, 4);
    } catch (const ps2host::MemoryFault& fault) {
        faulted = fault.address == 0x40000000u && !fault.write;
    }
    Check(faulted, "an unmapped read faults");
}

void ScratchpadAndHooks() {
    ps2host::Memory& m = ps2host::GuestMemory();
    m.Write(ps2host::kScratchpadBase + 8, 0x55u, 1);
    Check(m.Read(ps2host::kScratchpadBase + 8, 1) == 0x55u, "scratchpad");
    int writes = 0;
    m.OnWrite(0x10003000u, [&](u32, u64 value) { writes += value == 7; });
    m.OnRead(0x10003000u, [](u32, u64 stored) { return stored + 1; });
    m.Write(0x10003000u, 7, 4);
    Check(writes == 1, "a write hook sees the value");
    Check(m.Read(0x10003000u, 4) == 8, "a read hook shapes the value");
}

// UseRam: another 32 MB seen by every way in, and the first again as it was.
void AnotherRam() {
    ps2host::Memory& m = ps2host::GuestMemory();
    m.Write(0x00100040u, 0x11111111u, 4);
    m.Write(ps2host::kScratchpadBase + 16, 0x22222222u, 4);
    std::vector<u8> ram(ps2host::kRdramSize), scratchpad(ps2host::kScratchpadSize);
    m.UseRam(ram.data(), scratchpad.data());
    Check(m.Read(0x00100040u, 4) == 0 && generated::ReadU32(0x80100040u) == 0, "another RAM is read");
    m.Write(0x20100040u, 0x33333333u, 4);
    generated::Write32(ps2host::kScratchpadBase + 16, 0x44444444u);
    Check(ram[0x100040] == 0x33 && scratchpad[16] == 0x44 && m.rdram() == ram.data(), "another RAM is written");
    m.UseRam(nullptr, nullptr);
    Check(m.Read(0x00100040u, 4) == 0x11111111u && generated::ReadU32(0x00100040u) == 0x11111111u, "the first RAM again");
    Check(m.Read(ps2host::kScratchpadBase + 16, 4) == 0x22222222u, "the first scratchpad again");
}

// KeepElsewhere and Guard: a value kept outside main RAM is each memory's own, and a use of its old place is seen.
u32 g_elsewhere = 0, g_uses = 0;
void ValueKeptElsewhere() {
    ps2host::Memory& m = ps2host::GuestMemory();
    constexpr u32 kAt = 0x00100080u;
    m.KeepElsewhere([] { ps2host::GuestMemory().Write(kAt, g_elsewhere, 4); }, [] { g_elsewhere = u32(ps2host::GuestMemory().Read(kAt, 4)); });
    std::vector<u8> ram(ps2host::kRdramSize), scratchpad(ps2host::kScratchpadSize);
    g_elsewhere = 5;
    ram[kAt] = 9;
    m.UseRam(ram.data(), scratchpad.data());
    Check(g_elsewhere == 9, "the other memory's value");
    g_elsewhere = 10;
    Check(m.whole()[kAt] == 10, "a whole memory has the value");
    m.UseRam(nullptr, nullptr);
    Check(g_elsewhere == 5 && ram[kAt] == 10, "each memory its own value");
    m.KeepElsewhere(nullptr, nullptr);
    m.Guard({{kAt, 4}}, [](u32, u32) { ++g_uses; });
    generated::Write32(kAt - 4, 1);
    generated::ReadU32(kAt + 4);
    Check(g_uses == 0, "what is beside a guarded place is nobody's business");
    generated::ReadU8(kAt + 3);
    generated::Write64(0x80000000u | (kAt - 4) & ~7u, 1);
    Check(g_uses == 1, "a use of a guarded place");
    m.Translate(kAt - 32, 64);
    Check(g_uses == 2, "a block over a guarded place");
    m.Guard({}, nullptr);
    Check(generated::ram_base == m.rdram(), "no guard: the short way again");
}

void Kseg1ReachesDeviceRegisters() {
    ps2host::Memory& m = ps2host::GuestMemory();
    m.Write(0xB0001010u, 0x1234u, 4);                 // T1_MODE through kseg1
    Check(m.Read(0x10001010u, 4) == 0x1234u, "kseg1 reaches the EE registers");
    Check(m.Read(0x80100000u, 4) == m.Read(0x00100000u, 4), "kseg0 reaches RDRAM");
}

// A directory record: its length, extent, size, flags and name.
void Record(std::vector<u8>& image, u32 at, u32 lsn, u32 size, u8 flags, const std::string& name) {
    const u8 length = u8(33 + name.size() + (name.size() % 2 == 0 ? 1 : 0));
    image[at] = length;
    for (int i = 0; i < 4; ++i) {
        image[at + 2 + i] = u8(lsn >> (8 * i));
        image[at + 10 + i] = u8(size >> (8 * i));
    }
    image[at + 25] = flags;
    image[at + 32] = u8(name.size());
    std::memcpy(&image[at + 33], name.data(), name.size());
}

void DiscFindsFilesByPath() {
    using ps2host::kSectorSize;
    std::vector<u8> image(24 * kSectorSize, 0);
    u8* pvd = &image[16 * kSectorSize];
    pvd[0] = 1;
    std::memcpy(pvd + 1, "CD001", 5);
    Record(image, 16 * kSectorSize + 156, 20, kSectorSize, 2, std::string(1, '\0'));
    u32 at = 20 * kSectorSize;
    Record(image, at, 20, kSectorSize, 2, std::string(1, '\0')); at += 34;
    Record(image, at, 20, kSectorSize, 2, std::string(1, '\1')); at += 34;
    Record(image, at, 21, 5, 0, "FILE.BIN;1"); at += image[at];
    Record(image, at, 22, kSectorSize, 2, "DIR");
    Record(image, 22 * kSectorSize, 23, 3, 0, "INNER.DAT;1");
    std::memcpy(&image[21 * kSectorSize], "hello", 5);
    ps2host::Disc disc;
    disc.Use(image);
    ps2host::Disc::File file;
    Check(disc.Find("\\FILE.BIN;1", &file) && file.lsn == 21 && file.size == 5, "a file in the root");
    Check(disc.Find("/dir/inner.dat", &file) && file.lsn == 23 && file.size == 3,
          "a file in a directory, any case, no version");
    Check(!disc.Find("\\MISSING.BIN", &file), "a missing file");
    u8 sector[ps2host::kSectorSize];
    Check(disc.Read(21, 1, sector) && std::memcmp(sector, "hello", 5) == 0, "reading a sector");
    Check(!disc.Read(30, 1, sector), "reading past the end");
    Check(disc.IsCd(), "a small .iso counts as a CD");

    // The same disc as a raw CD image: Mode 2 sectors, data after the subheader.
    std::vector<u8> raw(image.size() / kSectorSize * ps2host::kRawSectorSize, 0);
    for (std::size_t i = 0; i < image.size() / kSectorSize; ++i) {
        u8* s = &raw[i * ps2host::kRawSectorSize];
        std::memset(s + 1, 0xFF, 10);
        s[15] = 2;
        s[16] = 0xAB;                                   // a subheader byte to see in 2340/2328 reads
        std::memcpy(s + 24, &image[i * kSectorSize], kSectorSize);
    }
    ps2host::Disc cd;
    cd.Use(raw);
    Check(cd.IsCd(), "a raw image is a CD");
    Check(cd.Find("/dir/inner.dat", &file) && file.lsn == 23 && file.size == 3, "a raw image's files");
    Check(cd.Read(21, 1, sector) && std::memcmp(sector, "hello", 5) == 0, "a raw sector's data");
    std::vector<u8> big(2340);
    Check(cd.ReadPattern(21, 1, 2, big.data()) && big[3] == 2 && big[4] == 0xAB &&
              std::memcmp(&big[12], "hello", 5) == 0,
          "a 2340-byte read: header, subheader, data");
    Check(cd.ReadPattern(21, 1, 1, big.data()) && std::memcmp(&big[0], "hello", 5) == 0,
          "a 2328-byte read starts at the data");
    Check(disc.ReadPattern(21, 1, 2, big.data()) && big[3] == 2 && std::memcmp(&big[12], "hello", 5) == 0,
          "an .iso's 2340-byte read has a made header");
    Check(!cd.Read(24, 1, sector), "reading past a raw image's end");

    // Files laid over the disc: one replaced, one added to a directory, one
    // in a directory of its own - the image untouched.
    std::vector<u8> long_one(kSectorSize + 7, 0x5A);
    disc.AddFile("FILE.BIN", long_one);
    disc.AddFile("dir/added.dat", {'n', 'e', 'w'});
    disc.AddFile("NEW/DEEP/MADE.BIN", {'m', 'a', 'd', 'e'});
    std::vector<u8> got;
    Check(disc.ReadFile("/FILE.BIN;1", &got) && got == long_one, "a file replaced, past a sector");
    Check(disc.ReadFile("/DIR/ADDED.DAT", &got) && got == std::vector<u8>{'n', 'e', 'w'}, "a file added");
    Check(disc.ReadFile("/dir/inner.dat", &got) && got.size() == 3, "the directory's own file still there");
    Check(disc.ReadFile("/new/deep/made.bin", &got) && got == std::vector<u8>{'m', 'a', 'd', 'e'},
          "a file in directories made for it");
    Check(disc.Read(21, 1, sector) && std::memcmp(sector, "hello", 5) == 0, "the image's own sectors unchanged");
    disc.Use(image);
    Check(!disc.Find("/dir/added.dat", &file), "a new image has no overlay");
}

void BiosIsReadOnly() {
    ps2host::Memory& m = ps2host::GuestMemory();
    m.Write(ps2host::kBiosBase, 0xFFu, 1);
    Check(m.Read(ps2host::kBiosBase, 1) == 0, "the BIOS window ignores writes");
}

void WideWritesReachEveryWordsHook() {
    ps2host::Memory& m = ps2host::GuestMemory();
    u32 seen[2] = {0, 0};
    m.OnWrite(0x10006000u, [&seen](u32, u64 value) { seen[0] = u32(value); });
    m.OnWrite(0x10006004u, [&seen](u32, u64 value) { seen[1] = u32(value); });
    m.Write(0x10006000u, 0x2222222211111111ull, 8);
    Check(seen[0] == 0x11111111u && seen[1] == 0x22222222u, "a 64-bit write reaches both words");
    m.OnWrite(0x10006000u, nullptr);
    m.OnWrite(0x10006004u, nullptr);
}

#if !PS2HOST_NATIVE_ONLY
void VifSkipsDataAndAppliesMaskPath3() {
    ps2host::VifStream vif;
    int masks = 0;
    bool masked = false;
    vif.on_mask_path3 = [&](bool on) { ++masks; masked = on; };
    // DIRECT of one quadword whose data looks like MSKPATH3: it must be skipped.
    vif.Word(0x50000001u);
    for (int i = 0; i < 4; ++i) vif.Word(0x06008000u);
    Check(masks == 0, "DIRECT data is not decoded");
    vif.Word(0x06008000u);
    Check(masks == 1 && masked, "MSKPATH3 masks");
    vif.Word(0x06000000u);
    Check(masks == 2 && !masked, "MSKPATH3 unmasks");
    // UNPACK V4-32 of 2 elements: 8 words. V2-16 of 3: 3 words.
    vif.Word(0x6C020000u);
    for (int i = 0; i < 8; ++i) vif.Word(0x06008000u);
    vif.Word(0x65030000u);
    for (int i = 0; i < 3; ++i) vif.Word(0x06008000u);
    Check(masks == 2 && vif.data_words() == 4 + 8 + 3, "UNPACK lengths");
    // STCYCL CL=1 WL=2: an UNPACK V4-32 of 4 reads 2 elements (filling writes).
    vif.Word(0x01000201u);
    vif.Word(0x6C040000u);
    for (int i = 0; i < 8; ++i) vif.Word(0);
    vif.Word(0x06008000u);
    Check(masks == 3, "UNPACK with WL > CL reads CL of every WL");
    // MPG of 1 instruction pair: 2 words.
    vif.Word(0x4A010000u);
    vif.Word(0x06000000u);
    vif.Word(0x06000000u);
    Check(masks == 3, "MPG data is not decoded");
}
#endif

void PutTag(u32 at, u32 qwc, u32 id, u32 address, u32 upper0, u32 upper1) {
    ps2host::Memory& m = ps2host::GuestMemory();
    m.Write(at, qwc | (id << 28), 4);
    m.Write(at + 4, address, 4);
    m.Write(at + 8, upper0, 4);
    m.Write(at + 12, upper1, 4);
}

void DmaChainsAreWalked() {
    ps2host::Memory& m = ps2host::GuestMemory();
    const u32 chain = 0x00200000u, table = 0x00210000u, sub = 0x00220000u;
    // cnt (1 qword after it) -> ref (1 qword at table) -> call sub -> end
    PutTag(chain, 1, 1, 0, 0xA0000001u, 0xA0000002u);
    for (u32 i = 0; i < 4; ++i) m.Write(chain + 16 + 4 * i, 0xD0 + i, 4);
    PutTag(chain + 32, 1, 3, table, 0, 0);
    for (u32 i = 0; i < 4; ++i) m.Write(table + 4 * i, 0xE0 + i, 4);
    PutTag(chain + 48, 0, 5, sub, 0, 0);
    PutTag(sub, 0, 6, 0, 0, 0);                     // ret: back to chain + 64
    PutTag(chain + 64, 0, 7, 0, 0, 0);              // end
    ps2host::DmaChannelState ch{0x145u, 0, 0, chain, 0, 0};    // chain, TTE, STR
    std::vector<u32> words;
    const ps2host::DmaOutcome out = ps2host::SendDma(ch, [&words](u32 w) { words.push_back(w); });
    Check(out.ended && out.tags == 5 && out.quadwords == 2, "a chain is walked to its end tag");
    Check(words.size() == 2 * 5 + 8 && words[0] == 0xA0000001u && words[2] == 0xD0u &&
          words[8] == 0xE0u, "tags' upper halves, then each tag's data, in order");
    Check(((ch.chcr >> 28) & 7) == 7 && ((ch.chcr >> 4) & 3) == 0,
          "the TAG field and the call depth are left as at the end");
    // The GIF takes no tags: with TTE set, only the data reaches it (Resident
    // Evil Outbreak's PATH3 after a door, its register packet misaligned).
    PutTag(chain, 1, 7, 0, 0, 0);                   // end, its one qword after it
    for (u32 i = 0; i < 4; ++i) m.Write(chain + 16 + 4 * i, 0xF0 + i, 4);
    ps2host::DmaChannelState gif{0x145u, 0, 0, chain, 0, 0};
    std::vector<u32> gif_words;
    ps2host::SendDma(gif, [&gif_words](u32 w) { gif_words.push_back(w); }, 1u << 16, false);
    Check(gif_words.size() == 4 && gif_words[0] == 0xF0u, "a channel taking no tags ignores TTE");
    // A chain that never ends is stopped, not followed forever.
    PutTag(chain, 0, 2, chain, 0, 0);               // next -> itself
    ps2host::DmaChannelState loop{0x105u, 0, 0, chain, 0, 0};
    Check(!ps2host::SendDma(loop, [](u32) {}, 100).ended, "a looping chain is cut off");
}

// Every format's layout maps a page's pixels onto distinct bytes (nibbles).
void GsLayoutsArePermutations() {
    using namespace ps2host::gs;
    struct Case { u32 psm, w, h, bw; };
    const Case cases[] = {{PSMCT32, 64, 32, 1}, {PSMZ32, 64, 32, 1}, {PSMCT16, 64, 64, 1},
                          {PSMCT16S, 64, 64, 1}, {PSMZ16, 64, 64, 1}, {PSMZ16S, 64, 64, 1},
                          {PSMT8, 128, 64, 2}, {PSMT4, 128, 128, 2}};
    for (const Case& c : cases) {
        std::vector<int> seen(8192 * 2, 0);
        bool ok = true;
        const u32 bytes = c.psm == PSMT4 ? 0 : c.psm == PSMT8 ? 1 : (c.psm & 2) ? 2 : 4;
        for (u32 y = 0; y < c.h; ++y)
            for (u32 x = 0; x < c.w; ++x) {
                u32 nibble = 0;
                const u32 a = Memory::Address(0, c.bw, x, y, c.psm, &nibble);
                if (a >= 8192) { ok = false; continue; }
                const u32 slot = bytes ? a / bytes : a * 2 + nibble;
                if (seen[slot]++) ok = false;
            }
        char what[64];
        std::snprintf(what, sizeof what, "GS layout 0x%02X covers one page exactly", unsigned(c.psm));
        Check(ok, what);
    }
    // The precomputed pages give what the manual's tables give, anywhere.
    const u32 psms[] = {PSMCT32, PSMCT24, PSMCT16, PSMCT16S, PSMT8, PSMT4, PSMT8H, PSMT4HL, PSMT4HH,
                        PSMZ32, PSMZ24, PSMZ16, PSMZ16S};
    u32 seed = 99, wrong = 0;
    for (u32 psm : psms)
        for (int i = 0; i < 20000; ++i) {
            seed = seed * 1664525u + 1013904223u;
            const u32 bp = seed >> 18, bw = 1 + ((seed >> 8) & 15);
            seed = seed * 1664525u + 1013904223u;
            const u32 x = (seed >> 5) & 2047, y = (seed >> 17) & 2047;
            u32 n1 = 0, n2 = 0;
            if (Memory::Address(bp, bw, x, y, psm, &n1) != Memory::AddressReference(bp, bw, x, y, psm, &n2) ||
                n1 != n2)
                ++wrong;
        }
    Check(wrong == 0, "GS addresses from precomputed pages match the step-by-step layout");
    // A row's run (image transfers) stores what one pixel at a time stores.
    auto one = std::make_unique<Memory>(), run = std::make_unique<Memory>();
    for (u32 psm : psms)
        for (int i = 0; i < 300; ++i) {
            seed = seed * 1664525u + 1013904223u;
            const u32 bp = seed >> 18, bw = 1 + ((seed >> 8) & 15);
            seed = seed * 1664525u + 1013904223u;
            const u32 x = (seed >> 5) & 2047, y = (seed >> 17) & 2047, count = std::min(1 + (seed & 255), 2048 - x);
            std::vector<u32> values(count);
            for (u32& v : values) v = seed = seed * 1664525u + 1013904223u;
            for (u32 k = 0; k < count; ++k) one->Write(bp, bw, x + k, y, psm, values[k]);
            run->WriteRun(bp, bw, x, y, psm, values.data(), count);
        }
    Check(std::memcmp(one->data(), run->data(), 4u << 20) == 0, "GS row runs store as single pixels do");
}

#if !PS2HOST_NATIVE_ONLY
void GsTakesRegisterPacketsInBlocks() {
    using namespace ps2host::gs;
    std::vector<u32> words;
    auto quad = [&](u64 low, u64 high) {
        words.insert(words.end(), {u32(low), u32(low >> 32), u32(high), u32(high >> 32)});
    };
    quad(3ull | 1ull << 60, 0xE); // PACKED A+D: configure a 64-pixel target.
    quad(1ull << 16, 0x4C);
    quad(63ull << 16 | 63ull << 48, 0x40);
    quad(6, 0x00);
    quad(1ull | 1ull << 58 | 3ull << 60, 0x551); // odd REGLIST, with padding.
    quad(0x80402010, 4ull << 4 | (4ull << 4) << 16);
    quad(8ull << 4 | (6ull << 4) << 16, ~0ull);
    quad(0, 0); // empty tag, then another PACKED sprite.
    quad(2ull | 2ull << 60, 0x51);
    quad(0x10ull | 0x20ull << 32, 0x40ull | 0x80ull << 32);
    quad(10ull << 4 | (10ull << 4) << 32, 0);
    quad(0x10ull | 0x20ull << 32, 0x40ull | 0x80ull << 32);
    quad(14ull << 4 | (12ull << 4) << 32, 0);
    auto reference = std::make_unique<Gs>();
    for (u32 word : words) reference->Word(3, word);
    reference->Finish();
    Check(reference->primitives() == 2, "mixed GIF fixture draws two sprites");
    for (u32 chunk = 1; chunk <= 19; ++chunk) {
        auto blocks = std::make_unique<Gs>();
        for (u32 i = 0; i < words.size();) {
            const u32 n = std::min(chunk, u32(words.size()) - i);
            blocks->Words(3, words.data() + i, n);
            i += n;
        }
        blocks->Finish();
        Check(blocks->Summary() == reference->Summary() &&
              blocks->primitives() == reference->primitives() &&
              std::memcmp(blocks->memory.data(), reference->memory.data(), 4u << 20) == 0,
              "batched and fragmented register packets match single words");
    }
}

void GsDrawsASprite() {
    using namespace ps2host::gs;
    Gs gs;
    gs.WriteRegister(0x4C, (u64(0) << 0) | (u64(1) << 16) | (u64(PSMCT32) << 24));   // FRAME: fbp 0, 64 wide
    gs.WriteRegister(0x40, u64(63) << 16 | u64(63) << 48);                          // SCISSOR 0..63
    gs.WriteRegister(0x00, 6);                                                      // PRIM: sprite
    gs.WriteRegister(0x01, 0x80402010ull);                                          // RGBAQ
    gs.WriteRegister(0x05, (u64(4) << 4) | (u64(4) << 4) << 16);                    // XYZ2 (4,4)
    gs.WriteRegister(0x05, (u64(8) << 4) | (u64(6) << 4) << 16);                    // XYZ2 (8,6)
    gs.Finish();                                                                    // the queued draws
    Check(gs.memory.Read(0, 1, 5, 5, PSMCT32) == 0x80402010u, "a sprite's pixels take its colour");
    Check(gs.memory.Read(0, 1, 8, 5, PSMCT32) == 0 && gs.memory.Read(0, 1, 5, 6, PSMCT32) == 0,
          "a sprite stops short of its far edges");
    Check(gs.primitives() == 1 && gs.pixels_drawn() == 8, "one sprite of 4x2 pixels");
}

// PATH3 held by MSKPATH3: an unmask lets one EOP-ended group of packets go,
// as Burnout 3's texture uploads need (one group per window, five a picture).
void GsLoadsACsm2Clut() {
    using namespace ps2host::gs;
    Gs gs;
    // CSM2: 16 CT16 entries in a row, at (32..47, 3) of a 64-wide buffer at
    // block 0x40 - TEXCLUT CBW 1, COU 2, COV 3 - loaded in order, CSA aside.
    for (u32 i = 0; i < 16; ++i) gs.memory.Write(0x40, 1, 32 + i, 3, PSMCT16, 0x8000u | (i * 0x0421u));
    gs.WriteRegister(0x1C, 1 | (2u << 6) | (3u << 12));
    gs.WriteRegister(0x06, (u64(PSMT4) << 20) | (u64(0x40) << 37) | (u64(PSMCT16) << 51) | (u64(1) << 55) |
                               (u64(5) << 56) | (u64(1) << 61));
    bool ok = true;
    for (u32 i = 0; i < 16; ++i) ok = ok && (gs.Clut()[i] & 0xFFFFFF) == (i << 3) * 0x010101u;
    Check(ok, "a CSM2 CLUT loads from TEXCLUT's row, in order");
}

// UNPACKs given at once (UnpackRun's runs: V4-32 a block at a time, the
// rest an element at a time) store what the same words a word at a time do
// (the byte buffer): wrapping past data memory's end, skipping (WL < CL),
// and the other formats of whole words.
void VifUnpacksInRunsAsWordByWord() {
    std::vector<u32> words;
    u32 seed = 7;
    auto unpack = [&](u32 cl, u32 wl, u32 format, u32 num, u32 address, u32 per) {
        words.push_back(0x01000000u | wl << 8 | cl);                    // STCYCL
        words.push_back((0x60u | format) << 24 | num << 16 | address);  // UNPACK
        for (u32 i = 0; i < num * per; ++i) words.push_back(seed = seed * 1664525u + 1013904223u);
    };
    unpack(4, 4, 0xC, 8, 0x3FC, 4);         // V4-32 over the end of data memory
    unpack(4, 4, 0xC, 37, 0x010, 4);
    unpack(4, 2, 0xC, 6, 0x100, 4);         // V4-32 skipping
    unpack(1, 1, 0x8, 5, 0x200, 3);         // V3-32
    unpack(1, 1, 0xD, 9, 0x240, 2);         // V4-16
    unpack(1, 1, 0xE, 4, 0x260, 1);         // V4-8
    // Elements that are not whole words: V3-16 (6 bytes), S-16, V2-8,
    // V3-8, S-8, V4-5, unsigned too, the last word part-used.
    auto bytes = [&](u32 cl, u32 wl, u32 format, u32 num, u32 address, u32 size, bool unsigned_ = false) {
        words.push_back(0x01000000u | wl << 8 | cl);
        words.push_back((0x60u | format) << 24 | num << 16 | address | (unsigned_ ? 0x4000u : 0u));
        for (u32 i = 0; i < (num * size + 3) / 4; ++i) words.push_back(seed = seed * 1664525u + 1013904223u);
    };
    bytes(1, 1, 0x9, 7, 0x270, 6);          // V3-16
    bytes(4, 4, 0x9, 9, 0x278, 6, true);
    bytes(1, 1, 0x1, 5, 0x288, 2);          // S-16
    bytes(1, 1, 0x6, 7, 0x290, 2);          // V2-8
    bytes(4, 2, 0xA, 9, 0x2A0, 3);          // V3-8, skipping
    bytes(1, 1, 0x2, 11, 0x2C0, 1, true);   // S-8
    bytes(1, 1, 0xF, 5, 0x2D0, 2);          // V4-5
    // Masked and added (STMOD 1, as Burnout 3's offset rows), accumulated
    // (STMOD 2), each with a mask using all four sources and the cycle's
    // positions past 3 (WL 6): what UnpackRun's selects store.
    auto set = [&](u32 command, std::initializer_list<u32> data) {
        words.push_back(command);
        for (u32 d : data) words.push_back(d);
    };
    set(0x20000000u, {0xE4B1D872u});                        // STMASK: 0-3 in every arrangement
    set(0x30000000u, {0x47800000u, 0x11111111u, 0x22222222u, 0x33333333u});      // STROW
    set(0x31000000u, {0x44444444u, 0x55555555u, 0x66666666u, 0x77777777u});      // STCOL
    for (u32 mode : {0u, 1u, 2u}) {
        words.push_back(0x05000000u | mode);               // STMOD
        auto masked = [&](u32 cl, u32 wl, u32 format, u32 num, u32 address, u32 per) {
            words.push_back(0x01000000u | wl << 8 | cl);
            words.push_back((0x70u | format) << 24 | num << 16 | address);     // UNPACK, masked
            for (u32 i = 0; i < num * per; ++i) words.push_back(seed = seed * 1664525u + 1013904223u);
        };
        const u32 at = 0x280 + mode * 0x40;
        masked(4, 4, 0xC, 9, at, 4);                        // V4-32
        masked(6, 6, 0x8, 7, at + 0x10, 3);                 // V3-32, positions past 3
        masked(4, 2, 0xD, 6, at + 0x20, 2);                 // V4-16 skipping
        masked(1, 1, 0xE, 5, at + 0x30, 1);                 // V4-8
        unpack(4, 4, 0xC, 5, at + 0x38, 4);                 // unmasked, added (modes 1, 2)
        unpack(1, 1, 0x8, 3, at + 0x3D, 3);
        bytes(1, 1, 0x9, 3, at + 0x2E, 6);                  // V3-16, added
        auto masked_bytes = [&](u32 cl, u32 wl, u32 format, u32 num, u32 address, u32 size) {
            words.push_back(0x01000000u | wl << 8 | cl);
            words.push_back((0x70u | format) << 24 | num << 16 | address);
            for (u32 i = 0; i < (num * size + 3) / 4; ++i) words.push_back(seed = seed * 1664525u + 1013904223u);
        };
        masked_bytes(6, 6, 0x9, 7, at + 0x08, 6);           // V3-16 masked, positions past 3
        masked_bytes(4, 2, 0x1, 5, at + 0x18, 2);           // S-16 masked, skipping
        masked_bytes(1, 1, 0xA, 3, at + 0x1E, 3);           // V3-8 masked
        masked_bytes(1, 1, 0xF, 3, at + 0x25, 2);           // V4-5 masked
    }
    words.push_back(0x05000000u);                           // STMOD 0 again
    ps2host::Vu bulk(1), single(1), chunked(1);
    ps2host::VifStream a, b, c;
    a.vu = &bulk;
    b.vu = &single;
    c.vu = &chunked;
    a.Words(words.data(), u32(words.size()), 0);
    for (u32 w : words) b.Word(w);              // the byte buffer's way, word by word
    for (u32 i = 0; i < words.size(); i += 5) c.Words(words.data() + i, std::min<u32>(5, u32(words.size()) - i), 0);
    Check(std::memcmp(bulk.Quad(0), single.Quad(0), 1024 * 16) == 0,
          "UNPACKs in runs store what they do a word at a time");
    Check(std::memcmp(chunked.Quad(0), single.Quad(0), 1024 * 16) == 0,
          "UNPACKs in runs of five words (elements split between runs) store what they do a word at a time");
}

void Path3GoesOneGroupPerWindow() {
    ps2host::Path3Queue queue;
    auto tag = [&](u32 nloop, bool eop, u32 flg, u32 nreg) {
        const u64 low = u64(nloop) | u64(eop) << 15 | u64(flg) << 58 | u64(nreg) << 60;
        queue.Push(u32(low));
        queue.Push(u32(low >> 32));
        queue.Push(0);
        queue.Push(0);
    };
    auto data = [&](u32 qwords) { for (u32 i = 0; i < 4 * qwords; ++i) queue.Push(0xD0D0D0D0u); };
    tag(1, false, 0, 4); data(4);                   // PACKED: A+D setup, no EOP
    tag(3, true, 2, 0); data(3);                    // IMAGE, EOP: the first group ends here
    tag(2, true, 1, 3); data(3);                    // REGLIST 2 x 3 registers: 3 quadwords
    std::vector<u32> sent;
    queue.Release(false, [&](u32 word) { sent.push_back(word); });
    Check(sent.size() == 4 * (1 + 4 + 1 + 3), "an unmask lets the packets up to the first EOP go");
    sent.clear();
    queue.Release(false, [&](u32 word) { sent.push_back(word); });
    Check(sent.size() == 4 * (1 + 3) && queue.empty(), "the next unmask the next group (REGLIST sized by halves)");
    tag(1, false, 2, 0); data(1);
    queue.Release(false, [&](u32 word) { sent.push_back(word); });
    Check(queue.empty(), "a group without its EOP yet goes whole");
    // Borrowed words (an owner keeps them), a tag split between two runs.
    auto words = std::make_shared<std::vector<u32>>();
    auto push_tag = [&](u32 nloop, bool eop) {
        const u64 low = u64(nloop) | u64(eop) << 15 | u64(2) << 58;
        for (u32 w : {u32(low), u32(low >> 32), 0u, 0u}) words->push_back(w);
        for (u32 i = 0; i < 4 * nloop; ++i) words->push_back(0x1000u + i);
    };
    push_tag(2, true);
    push_tag(1, true);
    queue.Push(words->data(), 10, words);       // the second tag's first two words in this run
    queue.Push(words->data() + 10, 2);
    queue.Push(words->data() + 12, words->size() - 12, words);
    sent.clear();
    queue.Release(false, [&](u32 word) { sent.push_back(word); });
    const bool first = sent.size() == 12 && std::equal(sent.begin(), sent.end(), words->begin());
    sent.clear();
    queue.Release(false, [&](u32 word) { sent.push_back(word); });
    Check(first && sent.size() == 8 && std::equal(sent.begin(), sent.end(), words->begin() + 12) && queue.empty(),
          "held runs, borrowed or copied, go a group at a time with a tag split between them");
}

// CLUT loads (TEX0, CLD 1) from random memory: every CSM1 CLUT format, 8- and
// 4-bit textures, CSA, a base at memory's end (the entries wrap), against the
// entries Memory::Read finds where the GS manual puts them.
void GsLoadsCluts() {
    using namespace ps2host::gs;
    Gs gs;
#if !PS2HOST_NATIVE_ONLY
    gs.rasterize = false;
#endif
    u32 seed = 11;
    for (u32 i = 0; i < (4u << 20); i += 4) {
        seed = seed * 1664525u + 1013904223u;
        std::memcpy(gs.memory.data() + i, &seed, 4);
    }
    gs.WriteRegister(0x3B, u64(0x80) | u64(1) << 15 | u64(0x40) << 32);       // TEXA: TA0 0x80, AEM, TA1 0x40
    bool all = true;
    for (u32 cpsm : {0x0u, 0x1u, 0x2u, 0xAu})
        for (u32 psm : {u32(PSMT8), u32(PSMT4)})
            for (u32 cbp : {0x2C40u, 0x3FFCu, 0x1234u})
                for (u32 csa : {0u, 5u, 31u}) {
                    const u64 tex0 = u64(psm) << 20 | u64(cbp) << 37 | u64(cpsm) << 51 | u64(csa) << 56 | u64(1) << 61;
                    gs.WriteRegister(0x06, tex0);
                    const auto& clut = gs.Clut();
                    const bool eight = psm == PSMT8;
                    for (u32 i = 0; i < (eight ? 256u : 16u); ++i) {
                        const u32 p = eight ? (i & 0xE7) | ((i & 0x08) << 1) | ((i & 0x10) >> 1) : i;
                        const u32 x = eight ? p % 16 : p % 8, y = eight ? p / 16 : p / 8;
                        const u32 raw = gs.memory.Read(cbp, 1, x, y, cpsm == 0 ? PSMCT32 : cpsm);
                        u32 want;
                        if (cpsm == 0) want = raw;
                        else if (cpsm == 1) want = (raw & 0xFFFFFF) | (!(raw & 0xFFFFFF) ? 0u : 0x80u) << 24;
                        else want = (raw & 0x1F) << 3 | ((raw >> 5) & 0x1F) << 11 | ((raw >> 10) & 0x1F) << 19 |
                                    ((raw & 0x8000) ? 0x40u : ((raw & 0x7FFF) ? 0x80u : 0u)) << 24;
                        if (clut[eight ? i : (csa * 16 + i) % 256] != want) all = false;
                    }
                }
    Check(all, "CLUT loads take every entry from where the GS keeps it, each format, with TEXA's alpha");
}

// Fog (PRIM.FGE): C = (F * C + (255 - F) * FOGCOL) >> 8, F from XYZF2 or the
// FOG register for XYZ2.
void GsFogsTowardsFogcol() {
    using namespace ps2host::gs;
    Gs gs;
    gs.WriteRegister(0x4C, (u64(0) << 0) | (u64(1) << 16) | (u64(PSMCT32) << 24));   // FRAME: fbp 0, 64 wide
    gs.WriteRegister(0x40, u64(63) << 16 | u64(63) << 48);                          // SCISSOR 0..63
    gs.WriteRegister(0x3D, 0x0000FFull);                                            // FOGCOL: red
    gs.WriteRegister(0x00, 6 | 1 << 5);                                             // PRIM: sprite, FGE
    gs.WriteRegister(0x01, 0x80FFFFFFull);                                          // RGBAQ: white
    gs.WriteRegister(0x04, (u64(0) << 4) | (u64(0) << 4) << 16 | u64(0x80) << 56);  // XYZF2 (0,0) F 0x80
    gs.WriteRegister(0x04, (u64(4) << 4) | (u64(4) << 4) << 16 | u64(0x80) << 56);  // XYZF2 (4,4)
    gs.Finish();
    Check(gs.memory.Read(0, 1, 1, 1, PSMCT32) == 0x807F7FFEu, "fog halfway to red: (128 * 255 + 127 * FOGCOL) >> 8");
    gs.WriteRegister(0x0A, u64(0) << 56);                                           // FOG: F 0 for XYZ2
    gs.WriteRegister(0x05, (u64(8) << 4) | (u64(0) << 4) << 16);                    // XYZ2 (8,0)
    gs.WriteRegister(0x05, (u64(12) << 4) | (u64(4) << 4) << 16);                   // XYZ2 (12,4)
    gs.Finish();
    Check(gs.memory.Read(0, 1, 9, 1, PSMCT32) == 0x800000FEu, "F 0 from the FOG register: FOGCOL (* 255 / 256)");
}

// A flat depth stays exact across a triangle: Burnout 3's loading bar is drawn at
// z 0xFFFFFF with GEQUAL over a buffer cleared to 0xFFFFFF, and float
// interpolation once lost the last bit and carved it into stripes.
void GsKeepsAFlatDepthExact() {
    using namespace ps2host::gs;
    Gs gs;
    gs.WriteRegister(0x4C, (u64(0) << 0) | (u64(1) << 16) | (u64(PSMCT32) << 24));   // FRAME: fbp 0, 64 wide
    gs.WriteRegister(0x4E, u64(8) | (u64(PSMZ24 & 0xF) << 24));                      // ZBUF: zbp 8 (blocks 256)
    gs.WriteRegister(0x40, u64(63) << 16 | u64(63) << 48);                          // SCISSOR 0..63
    for (u32 y = 0; y < 64; ++y)
        for (u32 x = 0; x < 64; ++x) gs.memory.Write(256, 1, x, y, PSMZ24, 0xFFFFFF);
    gs.WriteRegister(0x47, 1ull << 16 | 2ull << 17);                                // TEST: Z GEQUAL
    gs.WriteRegister(0x00, 3);                                                      // PRIM: triangle
    gs.WriteRegister(0x01, 0x80FFFFFFull);
    const u64 z = u64(0xFFFFFF) << 32;
    gs.WriteRegister(0x05, (u64(3) << 4) | (u64(1) << 4) << 16 | z);
    gs.WriteRegister(0x05, (u64(61) << 4) | (u64(1) << 4) << 16 | z);
    gs.WriteRegister(0x05, (u64(3) << 4) | (u64(37) << 4) << 16 | z);
    gs.Finish();
    u32 missing = 0;
    for (u32 y = 2; y < 18; ++y)
        for (u32 x = 4; x < 20; ++x)
            if (gs.memory.Read(0, 1, x, y, PSMCT32) != 0x80FFFFFFu) ++missing;
    Check(missing == 0, "a flat depth passes GEQUAL against itself everywhere");
}
#endif

// Triangles fill top-left: a pixel on an edge is drawn only when the edge is a
// left or top one, so two triangles sharing an edge draw it once, and a right
// or bottom edge on a pixel leaves it alone. Burnout 3's text-entry keys are
// An IMAGE packet taken a run of words at a time (Gs::Words: its quadwords
// to the transfer together) stores what it stores a word at a time, for
// every format, 24-bit pixels across quadwords and a transfer that ends
// inside the packet included.
/* PCSX2's names for a texture pack: a 64x64 PSMT4 texture's blocks hashed as
   PCSX2 hashes them (the reference from xxhash's own XXH3 over the same
   blocks, in PCSX2's order), its CLUT's 16 entries from CSA's; and file
   names of every form read back. */
void TexturePackNamesAsPcsx2() {
    namespace texture_pack = ps2host::texture_pack;
    ps2host::gs::Memory memory;
    for (std::size_t i = 0; i < (4u << 20); ++i) memory.data()[i] = std::uint8_t((i * 7) % 251);
    std::uint32_t clut[256];
    for (std::uint32_t i = 0; i < 256; ++i) clut[i] = i * 0x01020304u + 5;
    const std::uint64_t tex0 = 0x100 | 2ull << 14 | 0x14ull << 20 | 6ull << 26 | 6ull << 30 | 3ull << 56;
    const texture_pack::Name name = texture_pack::NameOf(memory, tex0, 0, 0, clut);
    Check(name.Text() == "c7671cbbc91ae787-c31b5682050eba5e-00001994", "a 4-bit texture's PCSX2 name");
    // The same from the image itself, as a game has it before its upload.
    std::uint8_t texels[64 * 64 / 2] = {};
    for (std::uint32_t i = 0; i < 64 * 64; ++i)
        texels[i / 2] |= memory.Read(0x100, 2, i % 64, i / 64, 0x14) << (4 * (i & 1));
    texture_pack::GameImage game;
    game.psm = 0x14, game.log2_width = game.log2_height = 6;
    game.texels = texels, game.bytes = sizeof texels, game.colours = clut + 3 * 16;
    Check(texture_pack::NameOf(game) == name, "a 4-bit texture's PCSX2 name from the game's own image");
    game.bytes -= 1;
    Check(texture_pack::NameOf(game).bits == 0, "no name for an image cut short");
    // A pack's files by name, in a folder of their own: the forms PCSX2 reads.
    namespace fs = std::filesystem;
    const fs::path dir = OwnTestPath("ps2host_texture_pack_test");
    fs::remove_all(dir);
    fs::create_directories(dir / "sub");
    for (const char* file : {"c7671cbbc91ae787-c31b5682050eba5e-00005994.dds", "sub/1a2b-00001980.png",
                             "3c4d-r64x32-00001980.png", "5e6f-7a8b-r0x16-00001993.dds", "not-a-texture.png",
                             "1234-5678.txt"}) {
        std::FILE* f = std::fopen((dir / file).string().c_str(), "wb");
        if (f) std::fclose(f);
    }
    Check(texture_pack::Open(dir.string()) == 4, "a pack's files of every form, in folders too");
    bool pending = false;
    texture_pack::Find(name, &pending);
    Check(pending, "a texture the pack has (TCC's bit ignored): its file read in the background");
    // The background read done before the folder goes: a file it still had
    // open could not be removed (Windows), and remove_all threw - the tests
    // ended there, now and then.
    for (int i = 0; i < 200 && pending; ++i) {
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
        texture_pack::Find(name, &pending);
    }
    texture_pack::Open("");
    std::error_code ignored;
    fs::remove_all(dir, ignored);
}

#if !PS2HOST_NATIVE_ONLY
void GsTakesImagesInBlocks() {
    using namespace ps2host::gs;
    const u32 psms[] = {PSMCT32, PSMCT24, PSMCT16, PSMCT16S, PSMT8, PSMT4, PSMT8H, PSMT4HL, PSMT4HH,
                        PSMZ32, PSMZ24, PSMZ16, PSMZ16S};
    u32 seed = 7, wrong = 0;
    for (u32 psm : psms) {
        std::vector<u32> stream;
        auto qword = [&](u64 low, u64 high) {
            stream.insert(stream.end(), {u32(low), u32(low >> 32), u32(high), u32(high >> 32)});
        };
        const u32 w = 37, h = 9, qwords = 60;   // 60 quadwords: more than 37x9 pixels of most formats
        qword(4 | u64(1) << 60, 0xE);           // A+D, four registers
        qword(u64(0x40) << 32 | u64(2) << 48 | u64(psm) << 56, 0x50);  // BITBLTBUF: DBP 0x40, DBW 2
        qword(u64(5) << 32 | u64(3) << 48, 0x51);                      // TRXPOS: 5, 3
        qword(w | u64(h) << 32, 0x52);                                 // TRXREG
        qword(0, 0x53);                                                // TRXDIR: host to local
        qword(qwords | u64(2) << 58, 0);        // IMAGE
        for (u32 i = 0; i < 4 * qwords; ++i) stream.push_back(seed = seed * 1664525u + 1013904223u);
        auto one = std::make_unique<Gs>(), blocks = std::make_unique<Gs>();
        for (u32 word : stream) one->Word(3, word);
        for (std::size_t at = 0, step = 1; at < stream.size(); at += step, step = step * 3 % 23 + 1)
            blocks->Words(3, stream.data() + at, u32(std::min(step, stream.size() - at)));
        if (std::memcmp(one->memory.data(), blocks->memory.data(), 4u << 20) != 0 || !one->uploads() ||
            !blocks->uploads())
            ++wrong;
    }
    Check(wrong == 0, "GS image packets taken in blocks store as a word at a time");
}

// cells whose right edge lies on a whole pixel, translucent: drawn on both
// sides they doubled a column.
void GsFillsTopLeft() {
    using namespace ps2host::gs;
    Gs gs;
    gs.WriteRegister(0x4C, (u64(0) << 0) | (u64(1) << 16) | (u64(PSMCT32) << 24));   // FRAME: fbp 0, 64 wide
    gs.WriteRegister(0x40, u64(63) << 16 | u64(63) << 48);                          // SCISSOR 0..63
    gs.WriteRegister(0x42, 0ull | 2ull << 2 | 2ull << 4 | 1ull << 6 | 0x80ull << 32); // ALPHA: Cs * FIX 1.0 + Cd
    gs.WriteRegister(0x00, 3 | 1 << 6);                                             // PRIM: triangle, ABE
    gs.WriteRegister(0x01, 0x80101010ull);
    const auto xy = [](u32 x, u32 y) { return (u64(x) << 4) | (u64(y) << 4) << 16; };
    gs.WriteRegister(0x05, xy(2, 2));                                               // the square (2,2)-(10,10)
    gs.WriteRegister(0x05, xy(10, 2));                                              // in two halves on its diagonal
    gs.WriteRegister(0x05, xy(10, 10));
    gs.WriteRegister(0x05, xy(2, 2));
    gs.WriteRegister(0x05, xy(10, 10));
    gs.WriteRegister(0x05, xy(2, 10));
    gs.Finish();
    u32 once = 0, twice = 0, outside = 0;
    for (u32 y = 0; y < 12; ++y)
        for (u32 x = 0; x < 12; ++x) {
            const u32 rgb = gs.memory.Read(0, 1, x, y, PSMCT32) & 0xFFFFFF;
            const bool inside = x >= 2 && x < 10 && y >= 2 && y < 10;
            if (inside && rgb == 0x101010) ++once;
            if (rgb == 0x202020) ++twice;
            if (!inside && rgb != 0) ++outside;
        }
    Check(once == 64, "every pixel of the square drawn once");
    Check(twice == 0, "the shared diagonal drawn once, not by both halves");
    Check(outside == 0, "the right and bottom edges, on whole pixels, not drawn");
}
#endif

#if PS2HOST_VULKAN
// The two devices the GS renderer draws on, each checked below; a check's name says which one failed it.
struct GpuApi {
    const char* name;
    std::unique_ptr<ps2gpu::Gpu> (*create)(std::string* error);
};
void CheckOn(const GpuApi& api, bool ok, const std::string& what) { Check(ok, (std::string(api.name) + ": " + what).c_str()); }

#if !PS2HOST_NATIVE_ONLY
// GS local memory on the GPU (--gpu): targets and depth buffers swizzled into it
// and out of it by a compute shader must land where the GS model puts them,
// byte for byte, in every format a target or depth buffer takes.
void GpuMemorySwizzlesAsTheGs(const GpuApi& api) {
    using namespace ps2host::gs;
    std::string error;
    auto gpu = api.create(&error);
    if (!gpu) {
        std::printf("  (no %s device, the GPU's work on it unchecked: %s)\n", api.name, error.c_str());
        return;
    }
    auto renderer = ps2gpu::CreateGsRenderer(*gpu, &error);
    CheckOn(api, renderer != nullptr, "the GPU renderer starts");
    if (!renderer) return;
    const u32 w = 128, h = 64, fbw = 2;
    u32 seed = 12345;
    auto next = [&] { seed = seed * 1664525u + 1013904223u; return seed; };
    auto to16 = [](u32 c) {
        return ((c >> 3) & 31) | (((c >> 11) & 31) << 5) | (((c >> 19) & 31) << 10) | ((c >> 31) << 15);
    };
    auto from16 = [](u32 c) {
        return ((c & 31) << 3) | (((c >> 5) & 31) << 11) | (((c >> 10) & 31) << 19) | ((c & 0x8000) ? 0x80000000u : 0);
    };
    Memory reference;                               // what the GPU's copy must hold, all along
    std::vector<u8> gpu_bytes(4u << 20);
    auto same_memory = [&] {
        renderer->MemoryRead(0, 16384, gpu_bytes.data());
        return std::memcmp(gpu_bytes.data(), reference.data(), gpu_bytes.size()) == 0;
    };
    struct Format { u32 psm; bool depth; const char* name; };
    const Format formats[] = {{PSMCT32, false, "CT32"}, {PSMCT24, false, "CT24"}, {PSMCT16, false, "CT16"},
                              {PSMCT16S, false, "CT16S"}, {PSMZ32, true, "Z32"}, {PSMZ24, true, "Z24"},
                              {PSMZ16, true, "Z16"}, {PSMZ16S, true, "Z16S"}};
    u32 base = 0x40;                                // FBP, in 2048-word units; a new place each time
    for (const Format& f : formats) {
        const bool sixteen = f.psm == PSMCT16 || f.psm == PSMCT16S || f.psm == PSMZ16 || f.psm == PSMZ16S;
        // Image to memory.
        std::vector<u32> pixels(w * h);
        for (u32& p : pixels) p = f.depth ? next() & (sixteen ? 0xFFFFu : 0xFFFFFFu) : next();
        if (f.depth) {
            renderer->UploadDepth(base, w, h, pixels.data());
            CheckOn(api, renderer->DepthToMemory(base, w, h, fbw, f.psm, w, h), "a depth buffer goes to GPU memory");
        } else {
            renderer->UploadTarget(base, fbw, f.psm, pixels.data(), w, h);
            CheckOn(api, renderer->TargetToMemory(base, fbw, f.psm, w, h), "a target goes to GPU memory");
        }
        for (u32 y = 0; y < h; ++y)
            for (u32 x = 0; x < w; ++x) {
                const u32 c = pixels[y * w + x];
                reference.Write(base * 32, fbw, x, y, f.psm, !f.depth && sixteen ? to16(c) : c);
            }
        std::string what = std::string(f.name) + ": an image swizzled on the GPU as the GS lays it out";
        CheckOn(api, same_memory(), what);
        // Memory to image: other bytes there, from the CPU.
        const u32 blocks = fbw * (sixteen ? 1 : 2) * 32;   // the 64 rows' pages
        for (u32 i = base * 32 * 256; i < (base * 32 + blocks) * 256; ++i) reference.data()[i] = u8(next() >> 24);
        renderer->MemoryWrite(base * 32, base * 32 + blocks, reference.data() + base * 32 * 256);
        std::vector<u32> back;
        u32 bw_ = 0, bh = 0;
        if (f.depth) {
            renderer->DepthFromMemory(base, w, h, fbw, f.psm);
            CheckOn(api, renderer->ReadDepth(base, w, h, &back), "a depth buffer reads back");
        } else {
            renderer->TargetFromMemory(base, fbw, f.psm, w, h);
            CheckOn(api, renderer->ReadTarget(base, fbw, f.psm, &back, &bw_, &bh) && bw_ == w, "a target reads back");
        }
        u32 wrong = 0;
        for (u32 y = 0; y < h && back.size() == w * h; ++y)
            for (u32 x = 0; x < w; ++x) {
                const u32 raw = reference.Read(base * 32, fbw, x, y, f.psm);
                // Depth goes through a float (gs_depth.glsl): Z / 2^33, exact
                // to 24 bits, below FF800000; each Z its own from there up.
                const u32 want = f.depth ? (raw >= 0xFF800000u ? raw : u32(float(raw)))
                                         : sixteen ? from16(raw) : raw;
                if (back[y * w + x] != want) ++wrong;
            }
        what = std::string(f.name) + ": memory unswizzled on the GPU as the GS reads it";
        CheckOn(api, back.size() == w * h && wrong == 0, what);
        base += 8;
    }
}

// A target drawn at 2x-4x taken to memory and back (swizzle.comp, its
// specialised pipelines): GS memory and every pixel as the scalar GS has them.
void GpuScaledColourTransfersAsTheGs(const GpuApi& api) {
    using namespace ps2host::gs;
    std::string error;
    auto gpu = api.create(&error);
    if (!gpu) return;
    auto renderer = ps2gpu::CreateGsRenderer(*gpu, &error);
    CheckOn(api, renderer != nullptr, "scaled transfer renderer starts");
    if (!renderer) return;
    Memory reference;
    renderer->MemoryWrite(0, 16384, reference.data());
    const u32 w = 384, h = 64, fbw = 6;
    u32 base = 0x20, seed = 52413;
    auto next = [&] { return seed = seed * 1664525u + 1013904223u; };
    for (u32 scale : {2u, 3u, 4u}) {
        renderer->SetScale(scale);
        for (u32 psm : {PSMCT32, PSMCT24, PSMCT16, PSMCT16S}) {
            const bool sixteen = psm == PSMCT16 || psm == PSMCT16S;
            renderer->TargetFromMemory(base, fbw, psm, w, h);
            ps2gpu::GsDrawState state;
            state.fbp = base; state.fbw = fbw; state.psm = psm;
            state.width = w; state.height = h;
            state.scissor_x1 = w - 1; state.scissor_y1 = h - 1;
            const ps2gpu::GsVertex vertices[] = {
                {0, 0, 0, 16, 32, 64, 128, 0, 0, 1},
                {float(w), 0, 0, 16, 32, 64, 128, 0, 0, 1},
                {0, float(h), 0, 16, 32, 64, 128, 0, 0, 1},
                {float(w), 0, 0, 16, 32, 64, 128, 0, 0, 1},
                {float(w), float(h), 0, 16, 32, 64, 128, 0, 0, 1},
                {0, float(h), 0, 16, 32, 64, 128, 0, 0, 1}};
            renderer->DrawTriangles(state, vertices, 6);
            CheckOn(api, renderer->TargetToMemory(base, fbw, psm, w, h), "scaled target swizzles to memory");
            for (u32 y = 0; y < h; ++y)
                for (u32 x = 0; x < w; ++x) {
                    u32 c = 0x80402010u;
                    if (sixteen) c = ((c >> 3) & 31) | (((c >> 11) & 31) << 5) |
                        (((c >> 19) & 31) << 10) | ((c >> 31) << 15);
                    reference.Write(base * 32, fbw, x, y, psm, c);
                }
            std::vector<u8> bytes(4u << 20);
            renderer->MemoryRead(0, 16384, bytes.data());
            CheckOn(api, std::memcmp(bytes.data(), reference.data(), bytes.size()) == 0,
                  "2x/3x/4x color transfer matches scalar GS memory");
            const u32 begin = base * 32, end = begin + fbw * (sixteen ? 1 : 2) * 32;
            for (u32 i = begin * 256; i < end * 256; ++i) reference.data()[i] = u8(next() >> 24);
            renderer->MemoryWrite(begin, end, reference.data() + begin * 256);
            renderer->TargetFromMemory(base, fbw, psm, w, h);
            std::vector<u32> back;
            u32 width = 0, height = 0;
            CheckOn(api, renderer->ReadTarget(base, fbw, psm, &back, &width, &height) && width == w && height == h,
                  "scaled reloaded image reads at native dimensions");
            u32 wrong = 0;
            if (back.size() == w * h)
                for (u32 y = 0; y < h; ++y)
                    for (u32 x = 0; x < w; ++x) {
                        const u32 raw = reference.Read(begin, fbw, x, y, psm);
                        const u32 want = sixteen ? ((raw & 31) << 3) | (((raw >> 5) & 31) << 11) |
                            (((raw >> 10) & 31) << 19) | ((raw & 0x8000) ? 0x80000000u : 0) : raw;
                        if (back[y * w + x] != want) ++wrong;
                    }
            CheckOn(api, back.size() == w * h && wrong == 0, "scaled reload preserves every native color pixel");
            base += 16;
        }
    }
}

// Textures decoded on the GPU from its copy of local memory (--gpu, when the
// GPU holds their blocks) must come out texel for texel as the GS model
// decodes them: every format, CLUTs (CSA for 4-bit ones), TEXA, region modes.
void GpuDecodesTexturesAsTheGs(const GpuApi& api) {
    using namespace ps2host::gs;
    std::string error;
    auto gpu = api.create(&error);
    if (!gpu) return;                               // reported by GpuMemorySwizzlesAsTheGs
    auto renderer = ps2gpu::CreateGsRenderer(*gpu, &error);
    if (!renderer) return;
    Gs gs;
#if !PS2HOST_NATIVE_ONLY
    gs.rasterize = false;
#endif
    u32 seed = 777;
    for (u32 i = 0; i < (4u << 20); ++i) {
        seed = seed * 1664525u + 1013904223u;
        gs.memory.data()[i] = u8(seed >> 24);
    }
    renderer->MemoryWrite(0, 16384, gs.memory.data());
    std::vector<u32> decoded;
    gs.on_draw = [&](const Gs::DrawCall&) {
        u32 w = 0, h = 0;
        gs.DecodeTexture(&decoded, &w, &h);
    };
    struct Case { u32 psm, cpsm, csa; u64 clamp; const char* name; };
    const u64 region_clamp = 2 | 2 << 2 | u64(5) << 4 | u64(40) << 14 | u64(3) << 24 | u64(20) << 34;
    const u64 region_repeat = 3 | 3 << 2 | u64(15) << 4 | u64(32) << 14 | u64(7) << 24 | u64(8) << 34;
    const Case cases[] = {
        {PSMCT32, 0, 0, 0, "CT32"}, {PSMCT24, 0, 0, 0, "CT24"}, {PSMCT16, 0, 0, 0, "CT16"},
        {PSMCT16S, 0, 0, region_clamp, "CT16S, region clamp"}, {PSMT8, 0, 0, 0, "T8, CT32 CLUT"},
        {PSMT8, PSMCT16, 0, region_repeat, "T8, CT16 CLUT, region repeat"}, {PSMT4, 0, 3, 0, "T4, CSA 3"},
        {PSMT8H, 0, 0, 0, "T8H"}, {PSMT4HL, 0, 5, 0, "T4HL"}, {PSMT4HH, 0, 1, 0, "T4HH"},
        {PSMZ32, 0, 0, 0, "Z32"}, {PSMZ24, 0, 0, 0, "Z24"}, {PSMZ16, 0, 0, 0, "Z16"}, {PSMZ16S, 0, 0, 0, "Z16S"}};
    u64 key = 1;
    for (const Case& k : cases) {
        const u32 tbp = 0x480, tbw = 2, lw = 6, lh = 6;             // 64 x 64
        const u64 texa = 0x40 | 1ull << 15 | 0x90ull << 32;           // TA0 0x40, AEM, TA1 0x90
        const u64 tex0 = u64(tbp) | u64(tbw) << 14 | u64(k.psm) << 20 | u64(lw) << 26 | u64(lh) << 30 |
                         u64(0x2400) << 37 | u64(k.cpsm) << 51 | u64(k.csa) << 56 | 1ull << 61;   // CLD 1
        gs.WriteRegister(0x3B, texa);
        gs.WriteRegister(0x08, k.clamp);
        gs.WriteRegister(0x06, tex0);
        gs.WriteRegister(0x00, 6 | 1 << 4);                           // a textured sprite
        gs.WriteRegister(0x05, 0);
        gs.WriteRegister(0x05, (u64(16) << 4) | (u64(16) << 4) << 16);
        ps2gpu::GsTextureDecode d;
        d.tbp = tbp;
        d.tbw = tbw;
        d.psm = k.psm;
        d.tw = 1u << lw;
        d.th = 1u << lh;
        d.wms = u32(k.clamp & 3);
        d.wmt = u32(k.clamp >> 2 & 3);
        d.minu = u32(k.clamp >> 4 & 1023);
        d.maxu = u32(k.clamp >> 14 & 1023);
        d.minv = u32(k.clamp >> 24 & 1023);
        d.maxv = u32(k.clamp >> 34 & 1023);
        d.texa_lo = u32(texa & 0x80FF);
        d.ta1 = u32(texa >> 32 & 0xFF);
        d.csa = k.csa;
        d.clut = gs.Clut().data();
        renderer->TextureFromMemory(key, d);
        std::vector<u32> back;
        u32 w = 0, h = 0;
        const bool read = renderer->ReadTexture(key, &back, &w, &h);
        u32 wrong = 0;
        for (std::size_t i = 0; i < back.size() && i < decoded.size(); ++i) wrong += back[i] != decoded[i];
        const std::string what = std::string(k.name) + ": decoded on the GPU as the GS model decodes it";
        CheckOn(api, read && back.size() == decoded.size() && decoded.size() == 64 * 64 && wrong == 0, what);
        ++key;
        if (k.psm != PSMT8 && k.psm != PSMT4 && k.psm != PSMT8H && k.psm != PSMT4HL && k.psm != PSMT4HH) continue;
        // The same through a CLUT the GPU loads from its own copy of memory
        // (--gpu, a CLUT drawn on the GPU): its other rows garbage first, so
        // a texture reading any row the load did not set fails.
        std::vector<u32> garbage(256);
        for (u32 i = 0; i < 256; ++i) garbage[i] = i * 0x9E3779B9u;
        const bool eight = k.psm == PSMT8 || k.psm == PSMT8H;
        renderer->ClutRows(garbage.data(), 0xFFFF);
        if (!eight) renderer->ClutRows(gs.Clut().data(), ~(1u << (k.csa % 16)));
        ps2gpu::GsClutLoad load;
        load.cbp = 0x2400;
        load.cpsm = k.cpsm;
        load.csa = k.csa;
        load.eight = eight;
        load.texa_lo = d.texa_lo;
        load.ta1 = d.ta1;
        renderer->ClutFromMemory(load);
        d.clut = nullptr;
        renderer->TextureFromMemory(key, d);
        back.clear();
        const bool again = renderer->ReadTexture(key, &back, &w, &h);
        wrong = 0;
        for (std::size_t i = 0; i < back.size() && i < decoded.size(); ++i) wrong += back[i] != decoded[i];
        const std::string loaded = std::string(k.name) + ": through a CLUT loaded on the GPU";
        CheckOn(api, again && back.size() == decoded.size() && wrong == 0, loaded);
        ++key;
    }
}

// The levels made for a texture with none of its own (TEXTURE FILTER's trilinear and anisotropic: mipgen.comp), below
// it in its image: each texel the four above it averaged, the colour by its alpha.
void GpuMakesTextureLevels(const GpuApi& api) {
    std::string error;
    auto gpu = api.create(&error);
    if (!gpu) return;                               // reported by GpuMemorySwizzlesAsTheGs
    auto renderer = ps2gpu::CreateGsRenderer(*gpu, &error);
    if (!renderer) return;
    CheckOn(api, renderer->MakesTextureLevels(), "the renderer makes a texture's levels");
    if (!renderer->MakesTextureLevels()) return;
    const u32 size = 64, levels = 7;                // 64 x 64 down to 1 x 1
    std::vector<u8> memory(size * size * 4);
    u32 seed = 4242;
    for (std::size_t i = 0; i < memory.size(); ++i) {
        seed = seed * 1664525u + 1013904223u;
        memory[i] = i % 4 == 3 && (seed >> 8 & 3) == 0 ? 0 : u8(seed >> 24);      // (a quarter of them transparent)
    }
    renderer->MemoryWrite(0, u32(memory.size() / 256), memory.data());
    ps2gpu::GsTextureDecode d;
    d.tbp = 0;
    d.tbw = 1;
    d.psm = ps2host::gs::PSMCT32;
    d.tw = d.th = size;
    d.auto_levels = levels;
    renderer->TextureFromMemory(1, d);
    std::vector<u32> image;
    u32 w = 0, h = 0;
    const bool read = renderer->ReadTexture(1, &image, &w, &h);
    CheckOn(api, read && w == size && h == 2 * size - 1, "a texture's image holds its levels");
    if (!read || w != size || h != 2 * size - 1) return;
    float farthest = 0;
    for (u32 n = 1, above = 0; n < levels; ++n) {
        const u32 from = size >> (n - 1), to = size >> n, row = above + from;
        for (u32 y = 0; y < to; ++y)
            for (u32 x = 0; x < to; ++x) {
                float sum[3] = {}, plain[3] = {}, alpha = 0;
                for (u32 k = 0; k < 4; ++k) {
                    const u32 c = image[(above + 2 * y + k / 2) * w + 2 * x + k % 2];
                    const float a = float(c >> 24);
                    for (u32 i = 0; i < 3; ++i) sum[i] += float(c >> 8 * i & 255) * a, plain[i] += float(c >> 8 * i & 255);
                    alpha += a;
                }
                const u32 c = image[(row + y) * w + x];
                farthest = std::max(farthest, std::abs(float(c >> 24) - alpha / 4));
                for (u32 i = 0; i < 3; ++i)
                    farthest = std::max(farthest, std::abs(float(c >> 8 * i & 255) - (alpha > 0 ? sum[i] / alpha : plain[i] / 4)));
            }
        above = row;
    }
    // (A store into an RGBA8 image may round 0.6 of a step off, by Direct3D's rules; NVIDIA's Vulkan was seen at 0.561.)
    CheckOn(api, farthest <= 0.6f, "a texture's levels are averages of the ones above");
}
#endif
#endif

#if !PS2HOST_NATIVE_ONLY
// VIF1 into a VU: a microprogram loaded with MPG and run with MSCAL, UNPACK's
// formats, mask and skipping writes, and XGKICK.
void VifRunsMicroprogramsOnAVu() {
    ps2host::Vu vu(1);
    ps2host::VifStream vif;
    vif.vu = &vu;
    vif.double_buffered = true;
    std::vector<std::uint64_t> kicked;
    vu.on_kick = [&](std::uint64_t low, std::uint64_t) { kicked.push_back(low); };
    auto f = [](float x) { std::uint32_t u; std::memcpy(&u, &x, 4); return u; };
    const std::uint32_t kNopU = 0x000002FF, kNopL = 0x8000033C, kEnd = 0x40000000;
    const std::uint32_t program[] = {
        // 0: lq.xyzw vf1, 0(vi0)              1: add.xyzw vf2, vf1, vf1
        0x01E10000, kNopU, kNopL, 0x01E108A8,
        // 2: sq.xyzw vf2, 1(vi0) [E]          3: (the pair after the end)
        0x03E01001, kNopU | kEnd, kNopL, kNopU,
        // 4: iaddiu vi1, vi0, 2               5: xgkick vi1 [E]          6: -
        0x10010002, kNopU, 0x80000EFC, kNopU | kEnd, kNopL, kNopU};
    vif.Word(0x4A000000u | (7u << 16));                     // MPG 7 pairs at 0
    for (std::uint32_t w : program) vif.Word(w);
    vif.Word(0x01000101u);                                  // STCYCL CL 1 WL 1
    vif.Word(0x6C010000u);                                  // UNPACK V4-32, 1 at 0
    for (float x : {1.0f, 2.0f, 3.0f, 4.0f}) vif.Word(f(x));
    vif.Word(0x14000000u);                                  // MSCAL 0
    const std::uint32_t* q = vu.Quad(1);
    Check(q[0] == f(2) && q[1] == f(4) && q[2] == f(6) && q[3] == f(8), "VU: lq, add, sq");
    Check(vu.resume == 4 * 8, "VU: a program ends after the pair following its E bit");

    // V3-16 masked: w from the row register.
    vif.Word(0x20000000u);                                  // STMASK
    vif.Word(0x40u);                                        // cycle 0, w: row
    vif.Word(0x30000000u);                                  // STROW
    for (std::uint32_t w : {0u, 0u, 0u, f(1)}) vif.Word(w);
    vif.Word(0x79010003u);                                  // UNPACK V3-16 masked, 1 at 3
    vif.Word(0x0002FFFFu);
    vif.Word(0x00000003u);
    q = vu.Quad(3);
    Check(q[0] == 0xFFFFFFFFu && q[1] == 2 && q[2] == 3 && q[3] == f(1), "UNPACK V3-16, sign-extended, masked");

    // CL 2, WL 1: every other quadword.
    vif.Word(0x01000102u);                                  // STCYCL CL 2 WL 1
    vif.Word(0x6002000Au);                                  // UNPACK S-32, 2 at 10
    vif.Word(5);
    vif.Word(6);
    Check(vu.Quad(10)[3] == 5 && vu.Quad(11)[0] == 0 && vu.Quad(12)[1] == 6, "UNPACK skipping writes");

    // A GIF packet at quadword 2: one A+D register write, then EOP.
    std::uint32_t* tag = vu.Quad(2);
    tag[0] = 1u | 1u << 15;                                 // NLOOP 1, EOP
    tag[1] = 1u << 28;                                      // FLG PACKED, NREG 1
    tag[2] = 0xE;                                           // A+D
    tag[3] = 0;
    vif.Word(0x01000101u);
    vif.Word(0x14000004u);                                  // MSCAL 4 (byte 32)
    Check(kicked.size() == 2 && (kicked[0] & 0x7FFF) == 1, "XGKICK sends the tag and its data");
}

// The VU's visible timing: the flags reach FMAND four cycles after the FMAC
// operation, Q seven after DIV (WAITQ waits for it), and an upper beside a LOI
// reads the I from before - as Burnout 3's microcode depends on.
// The FMAC's four lanes at once (single precision, SSE) give what the
// arithmetic model gives a lane at a time in double: every operation, operand
// form, dest mask and destination, on bit patterns rich in zeros, denormals,
// infinities, NaNs and values near overflow and underflow.
void VuLanesAreTheModel() {
    auto context = std::make_unique<lifted::Context>(), scalar = std::make_unique<lifted::Context>();
    u32 seed = 2024, wrong = 0, runs = 0;
    auto next = [&] { return seed = seed * 1664525u + 1013904223u; };
    auto value = [&]() -> u32 {
        const u32 r = next(), sign = r & 0x80000000u;
        switch ((r >> 8) % 8) {
            case 0: return sign;                                            // zero
            case 1: return sign | (r & 0x007FFFFFu);                        // denormal
            case 2: return sign | 0x7F800000u | ((r >> 4) & 1);             // infinity, NaN
            case 3: return sign | 0x7F000000u | (next() & 0x007FFFFFu);     // near the top
            case 4: return sign | 0x00800000u | (next() & 0x00FFFFFFu);     // near the bottom
            case 5: return sign | 0x3F800000u | (next() & 0x007FFFFFu);     // about one
            default: return next();
        }
    };
    for (int i = 0; i < 200000; ++i) {
        for (auto& v : context->vf) for (u32& lane : v) lane = value();
        for (u32& lane : context->vacc) lane = value();
        context->vc[20 + 1] = value();                                       // I
        context->vc[20 + 2] = value();                                       // Q
        lifted::FmacOp f;
        f.op = int(next() % 7);
        f.operand = int(next() % 7);
        f.to_acc = (next() & 3) == 0;
        f.fd = next() % 32;
        f.fs = next() % 32;
        f.ft = next() % 32;
        f.dest = next() % 16;
        *scalar = *context;
        lifted::RunFmac(*context, f);
        lifted::RunFmacScalar(*scalar, f);
        ++runs;
        if (std::memcmp(context->vf, scalar->vf, sizeof context->vf) != 0 ||
            std::memcmp(context->vacc, scalar->vacc, sizeof context->vacc) != 0)
            ++wrong;
    }
    char what[96];
    std::snprintf(what, sizeof what, "VU FMAC lanes at once match the model (%u of %u differ)", wrong, runs);
    Check(wrong == 0, what);
}
#endif

// libmc2's handlers over a directory (mc2.h): a save made and read back, the
// listing the game's "open" reads sizes from, the answers it maps to errors.
void MemoryCardKeepsSaves() {
    namespace mc2 = ps2host::mc2;
    namespace fs = std::filesystem;
    const fs::path card = OwnTestPath("ps2host_tests_memcard");
    std::error_code error;
    fs::remove_all(card, error);
    mc2::SetCardDirectory(card.u8string());
    auto context = std::make_unique<lifted::Context>();
    lifted::Context& c = *context;
    constexpr u32 kName = 0x00100100, kBuffer = 0x00100200, kEntries = 0x00100400, kCount = 0x00100300;
    auto name = [&](const char* text) {
        for (u32 i = 0;; ++i) {
            generated::Write8(kName + i, u8(text[i]));
            if (!text[i]) break;
        }
        c.r[5] = kName;
    };
    auto call = [&](void (*handler)(lifted::Context&)) { handler(c); return u32(c.r[2]); };
    c.r[4] = 0;
    name("SAVE");
    c.r[6] = 0x8427;
    Check(call(mc2::Create) == 0, "memory card: a directory made");
    Check(call(mc2::Create) == 0x81010011, "memory card: making it again is EEXIST");
    name("SAVE/data");
    c.r[6] = 0x8417;
    Check(call(mc2::Create) == 0, "memory card: a file made");
    for (u32 i = 0; i < 1500; ++i) generated::Write8(kBuffer + i, u8(i * 7));
    c.r[6] = kBuffer; c.r[7] = 0; c.r[8] = 1500;
    Check(call(mc2::WriteFile) == 1500, "memory card: written");
    for (u32 i = 0; i < 1500; ++i) generated::Write8(kBuffer + i, 0);
    c.r[6] = kBuffer; c.r[7] = 100; c.r[8] = 0;
    bool same = call(mc2::ReadFile) == 1400;
    for (u32 i = 0; i < 1400 && same; ++i) same = generated::ReadU8(kBuffer + i) == u8((i + 100) * 7);
    Check(same, "memory card: read back from an offset to the end");
    name("SAVE/data");
    c.r[6] = 0; c.r[7] = 1; c.r[8] = kEntries; c.r[9] = kCount;
    Check(call(mc2::GetDir) == 0 && generated::ReadU32(kCount) == 1 && generated::ReadU32(kEntries + 0x10) == 1500 &&
              (generated::ReadU32(kEntries + 0x14) & 0xFFFF) == 0x8497,
          "memory card: the listing gives the size and a written file's mode");
    name("SAVE/missing");
    Check(call(mc2::GetDir) == 0 && generated::ReadU32(kCount) == 0, "memory card: listing nothing is no error");
    name("NONE/data");
    Check(call(mc2::GetDir) == 0x81010002, "memory card: listing in no directory is ENOENT");
    name("SAVE/missing");
    c.r[6] = kBuffer; c.r[7] = 0; c.r[8] = 0;
    Check(call(mc2::ReadFile) == 0x81010002, "memory card: reading what is not there is ENOENT");
    name("../outside");
    c.r[6] = 0x8417;
    Check(call(mc2::Create) == 0x81010016 && !fs::exists(card.parent_path() / "outside"),
          "memory card: a path out of the card is refused");
    name("SAVE");
    c.r[6] = kEntries;
    Check(call(mc2::Lookup) == 0x81010011 && (generated::ReadU32(kEntries) & 0x20) != 0,
          "memory card: the lookup finds a directory");
    c.r[5] = kBuffer;
    Check(call(mc2::GetInfo) == 0 && generated::ReadU32(kBuffer) == 2 && generated::ReadU32(kBuffer + 4) == 1 &&
              generated::ReadU32(kBuffer + 8) < 8000,
          "memory card: a formatted PS2 card, its free space less the save");
    mc2::SetCardDirectory("");
    fs::remove_all(card, error);
}

#if !PS2HOST_NATIVE_ONLY
// Random microprograms (vu_corpus.cpp, from engine/tools/vurecomp.py
// --corpus), compiled ahead of time, run as the interpreter runs them: from
// random registers and memory, every register, flag, pipeline, cycle and
// byte of data memory the same at the end - and the pairs counted.
/* A program of the test corpus in a VU's instruction memory (NOPs around
   it), and random registers, flags and data memory from `seed`, which goes
   on: two VUs given the same seed start the same. */
void PrepareVuRun(ps2host::Vu& vu, const ps2host::VuCompiled& program, u32& seed) {
    auto next = [&] { return seed = seed * 1664525u + 1013904223u; };
    auto number = [&]() -> u32 {
        const u32 r = next();
        switch (r % 6) {
            case 0: return 0;
            case 1: return 0x3F800000u ^ (r & 0x80000000u);                    // +-1
            case 2: return (r & 0x807FFFFFu) | 0x3F000000u;                     // about one
            case 3: return (r & 0x807FFFFFu) | 0x43000000u;                     // about 128-256
            default: return next();
        }
    };
    for (std::size_t at = 0; at < vu.micro.size(); at += 8) {
        const u32 nop[2] = {0x8000033Cu, 0x000002FFu};
        std::memcpy(vu.micro.data() + at, nop, 8);
    }
    const u32* code = program.code;
    const u32 runs_in = *code++;
    for (u32 r = 0; r < runs_in; ++r) {
        std::memcpy(vu.micro.data() + code[0], code + 2, 4 * code[1]);
        code += 2 + code[1];
    }
    for (int r = 1; r < 32; ++r)
        for (u32& lane : vu.regs.vf[r]) lane = number();
    for (u32& lane : vu.regs.vacc) lane = number();
    for (int r = 1; r < 16; ++r) vu.regs.vc[r] = next() % ((next() & 1) ? 16 : 0x10000);
    vu.regs.vc[20] = 0x3F800000u | (next() & 0x7FFFFF);
    vu.regs.vc[21] = number();
    vu.regs.vc[22] = number();
    for (std::size_t b = 0; b < vu.data.size(); b += 4) {
        const u32 value = number();
        std::memcpy(vu.data.data() + b, &value, 4);
    }
    vu.mac = next() & 0xFFFF;
    vu.status = next() & 0xFFF;
    vu.clip = next() & 0xFFFFFF;
    vu.p = number();
}

void VuCompiledIsTheInterpreter() {
    std::size_t count = 0;
    const ps2host::VuCompiled* programs = VuGeneratedPrograms(&count);
    u32 seed = 77;
    u32 wrong = 0, runs = 0, entered = 0;
    for (std::size_t i = 0; i < count; ++i) {
        const ps2host::VuCompiled& program = programs[i];
        if (!program.block_count) continue;
        for (int trial = 0; trial < 6; ++trial) {
            auto interpreted = std::make_unique<ps2host::Vu>(program.unit);
            auto ahead = std::make_unique<ps2host::Vu>(program.unit);
            const u32 start = seed;
            for (ps2host::Vu* vu : {interpreted.get(), ahead.get()}) {
                seed = start;
                PrepareVuRun(*vu, program, seed);
            }
            interpreted->use_compiled = false;
            const u64 limit = 3000;
            const u64 a = interpreted->Run(program.entry, limit), b = ahead->Run(program.entry, limit);
            ++runs;
            if (ahead->compiled_pairs()) ++entered;
            if (a != b || !interpreted->SameState(*ahead)) {
                ++wrong;
                std::fprintf(stderr, "[compiled] program %zu entry %X trial %d: pairs %llu %llu (PS2HOST_VU_SAY_DIFF: what)\n",
                             i, program.entry, trial, (unsigned long long)a, (unsigned long long)b);
            }
        }
    }
    char what[128];
    std::snprintf(what, sizeof what, "VU programs compiled ahead run as interpreted (%u of %u runs differ)", wrong, runs);
    Check(wrong == 0 && runs > 0, what);
    // (A jump to a register's address mostly leaves for the NOPs around: the
    // interpreter goes on there.)
    std::snprintf(what, sizeof what, "VU compiled programs taken where they are (%u of %u runs)", entered, runs);
    Check(entered == runs, what);
}

// --vu-fast: the corpus's VU1 programs that never read MAC or STATUS
// (vurecomp's fast_eligible) run their flag-free blocks, and end as the
// exact blocks do in everything else - registers, memory, CLIP, Q and P,
// every pipeline and cycle - and in the pairs counted.
void VuFastIsTheExactButFlags() {
    std::size_t count = 0;
    const ps2host::VuCompiled* programs = VuGeneratedPrograms(&count);
    u32 seed = 991;
    u32 wrong = 0, runs = 0, flags_differ = 0, ended = 0;
    for (std::size_t i = 0; i < count; ++i) {
        const ps2host::VuCompiled& program = programs[i];
        if (!program.block_count || !program.fast_blocks) continue;
        for (int trial = 0; trial < 20; ++trial) {
            auto exact = std::make_unique<ps2host::Vu>(program.unit);
            auto fast = std::make_unique<ps2host::Vu>(program.unit);
            const u32 start = seed;
            for (ps2host::Vu* vu : {exact.get(), fast.get()}) {
                seed = start;
                PrepareVuRun(*vu, program, seed);
            }
            fast->fast = true;
            const u64 limit = 3000;
            const u64 a = exact->Run(program.entry, limit), b = fast->Run(program.entry, limit);
            ++runs;
            if (a != b || !exact->SameState(*fast, false) || !fast->compiled_pairs()) {
                ++wrong;
                std::fprintf(stderr, "[fast] program %zu entry %X trial %d: pairs %llu %llu, compiled %llu\n", i,
                             program.entry, trial, (unsigned long long)a, (unsigned long long)b,
                             (unsigned long long)fast->compiled_pairs());
                for (int r = 0; r < 32; ++r)
                    for (int l = 0; l < 4; ++l)
                        if (exact->regs.vf[r][l] != fast->regs.vf[r][l]) std::fprintf(stderr, "  vf%d.%d\n", r, l);
                for (int r = 0; r < 32; ++r)
                    if (exact->regs.vc[r] != fast->regs.vc[r])
                        std::fprintf(stderr, "  vc%d %X %X\n", r, exact->regs.vc[r], fast->regs.vc[r]);
                if (exact->clip != fast->clip) std::fprintf(stderr, "  clip\n");
                if (std::memcmp(exact->data.data(), fast->data.data(), exact->data.size())) std::fprintf(stderr, "  data\n");
            }
            // A run stopped by the limit ends in the interpreter (the last
            // block does not fit), with the flags exact: only the others tell.
            if (b < limit) {
                ++ended;
                if (!exact->SameState(*fast)) ++flags_differ;
            }
        }
    }
    char what[160];
    std::snprintf(what, sizeof what, "VU fast blocks run as the exact ones but for MAC and STATUS (%u of %u runs differ)",
                  wrong, runs);
    Check(wrong == 0 && runs >= 100, what);
    // The fast blocks do leave the flags alone (else they were not taken).
    std::snprintf(what, sizeof what, "VU fast blocks taken: the flags differ in %u of the %u runs that end themselves",
                  flags_differ, ended);
    Check(ended >= 50 && flags_differ > ended / 2, what);
}

void VuTimingIsVisible() {
    ps2host::Vu vu(0);
    auto f = [](float x) { std::uint32_t u; std::memcpy(&u, &x, 4); return u; };
    const std::uint32_t kNopU = 0x000002FF, kNopL = 0x8000033C, kI = 0x80000000, kEnd = 0x40000000;
    const std::uint32_t program[] = {
        0x100200FF, 0x0100006C,         // iaddiu vi2, vi0, 0xFF    sub.x vf1, vf0, vf0 (zero: MAC Zx)
        0x34011000, kNopU,              // fmand vi1, vi2: the flags from before
        0x81E003BC, kNopU,              // div Q, vf0w, vf0w
        kNopL, 0x002000DC,              // mulq.w vf3, vf0, Q: the Q from before
        0x34031000, kNopU,              // fmand vi3, vi2: four cycles on, the sub's
        0x800003BF, kNopU,              // waitq
        kNopL, 0x0020011C,              // mulq.w vf4, vf0, Q
        f(3), kI | kNopU,               // loi 3
        f(5), kI | 0x0020015E,          // loi 5                    muli.w vf5, vf0, I
        kNopL, kEnd | 0x0020019E,       //                          muli.w vf6, vf0, I [E]
        kNopL, kNopU};
    std::memcpy(vu.micro.data(), program, sizeof program);
    vu.Run(0);
    Check(vu.regs.vc[1] == 0 && vu.regs.vc[3] == 8, "VU: FMAND sees the MAC flags four cycles late");
    Check(vu.regs.vf[3][3] == 0 && vu.regs.vf[4][3] == f(1), "VU: Q arrives after DIV's latency; WAITQ waits");
    Check(vu.regs.vf[5][3] == f(3) && vu.regs.vf[6][3] == f(5), "VU: an upper beside LOI reads the old I");
}

// An upper operation into VF0 writes nowhere, but its flags are its result's:
// Burnout 3 tests a box against planes with `msubz.xyzw vf00, ...` and FMAND,
// and with VF0's 0, 0, 0, 1 read back instead culled and clipped nothing.
void VuFlagsOfAResultIntoVf0() {
    ps2host::Vu vu(0);
    auto f = [](float x) { std::uint32_t u; std::memcpy(&u, &x, 4); return u; };
    const std::uint32_t kNopU = 0x000002FF, kNopL = 0x8000033C, kEnd = 0x40000000;
    const std::uint32_t program[] = {
        0x100200FF, 0x01E1002C,         // iaddiu vi2, vi0, 0xFF    sub.xyzw vf0, vf0, vf1
        kNopL, kNopU,
        kNopL, kNopU,
        kNopL, kNopU,
        0x34011000, kNopU,              // fmand vi1, vi2: the sub's flags
        kNopL, kEnd | kNopU,
        kNopL, kNopU};
    std::memcpy(vu.micro.data(), program, sizeof program);
    const std::uint32_t vf1[4] = {f(1), f(-2), f(0), f(3)};
    std::memcpy(vu.regs.vf[1], vf1, sizeof vf1);
    vu.Run(0);
    // 0 - (1, -2, 0, 3): x and w negative (MAC 0x80, 0x10), z zero (0x02).
    Check(vu.regs.vc[1] == 0x92, "VU: an upper into VF0 sets the flags of its result");
    Check(vu.regs.vf[0][0] == 0 && vu.regs.vf[0][2] == 0 && vu.regs.vf[0][3] == f(1), "VU: VF0 stays 0, 0, 0, 1");
}

// The IPU: FDEC and VDEC on known bits, and BDEC on two intra macroblocks of
// flat blocks (DC only), the second split over the input FIFO's quadwords
// so that it runs out of data after its first block's DC - retried, the
// DC predictor must not have moved (a retry once added the luma DC again
// each time, and a movie's slice went white from there).
void IpuDecodesAndRetriesCleanly() {
    ps2host::InstallIpu();
    ps2host::Memory& m = ps2host::GuestMemory();
    auto command = [&](u32 word) { m.Write(0x10002000u, word, 4); };
    auto busy = [&] { return (m.Read(0x10002000u, 8) >> 63) & 1; };
    std::vector<u8> bytes;
    auto pack = [&](const std::string& bits) {      // MSB first, as the stream is read
        bytes.assign((bits.size() + 7) / 8, 0);
        for (std::size_t i = 0; i < bits.size(); ++i)
            if (bits[i] == '1') bytes[i / 8] |= u8(0x80 >> (i % 8));
        bytes.resize((bytes.size() + 15) / 16 * 16, 0);
    };
    auto push = [&](std::size_t quadword) {
        for (u32 w = 0; w < 4; ++w) {
            u32 word = 0;
            std::memcpy(&word, &bytes[quadword * 16 + w * 4], 4);
            m.Write(0x10007010u + 4 * w, word, 4);
        }
    };
    auto first_luma = [&] {                         // the macroblock's Y[0][0], the rest drained
        const u64 q = m.Read(0x10007000u, 8);
        m.Read(0x10007008u, 8);
        for (int i = 1; i < 48; ++i) { m.Read(0x10007000u, 8); m.Read(0x10007008u, 8); }
        return s16(q & 0xFFFF);
    };
    m.Write(0x10002010u, 1u << 30, 4);              // reset; MPEG-2, IDP 0, zig-zag, B.14
    // FDEC and VDEC: 0x000001B3, then a 1-bit address increment of 1.
    pack("00000000000000000000000110110011" "1");
    command(0x00000000u);                           // BCLR, BP 0
    push(0);
    command(0x40000000u);                           // FDEC
    Check(!busy() && u32(m.Read(0x10002000u, 4)) == 0x000001B3u, "IPU: FDEC reads 32 bits");
    command(0x40000000u | 32);                      // FDEC past them
    command(0x30000000u);                           // VDEC, address increment
    Check(u32(m.Read(0x10002000u, 4)) == 0x00010001u, "IPU: VDEC gives the increment and its length");
    // Two macroblocks: luma blocks "100" (DC size 0) "10" (end of block),
    // chroma "00" "10"; the second's first luma DC "00" "1" (+1).
    const std::string flat = std::string("10010") + "10010" + "10010" + "10010" + "0010" + "0010";
    const std::string plus = std::string("00110") + "10010" + "10010" + "10010" + "0010" + "0010";
    // The first at bit 210, the second at 238: its first DC in the second
    // quadword, the end-of-block code after it running into the third.
    // Then the slice's stuffing to the byte and a start code (SCD).
    pack(std::string(210, '0') + flat + plus + "000000" + "00000000" "00000000" "00000001" "10110011");
    command(0x0000007Fu);                           // BCLR, BP 127
    push(0);
    push(1);
    command(0x40000000u | 63);                      // FDEC past 63 more: bit 190
    command(0x2C000000u | 20);                      // BDEC past 20: intra, DC reset, QSC 0
    Check(!busy() && first_luma() == 128, "IPU: BDEC of a flat intra block");
    command(0x28000000u);                           // BDEC: intra
    for (int i = 0; i < 5; ++i) busy();             // tried, and tried again, short of data
    Check(busy(), "IPU: BDEC waits for data");
    push(2);
    Check(!busy() && first_luma() == 129, "IPU: a retried BDEC keeps its DC predictor");
    Check(((m.Read(0x10002010u, 4) >> 15) & 1) && u32(m.Read(0x10002030u, 4)) == 0x000001B3u,
          "IPU: BDEC goes over a slice's stuffing to the start code (SCD)");
}
#endif

// MAX and MINI hand back an operand as it is: Burnout 3's car microcode
// builds its GIF tag's REGS (0x412, a denormal as a float) with LOI and MAXI;
// cleaned to 0, every vertex went to PRIM and no car was drawn.
// The MMI lane operations and PEXTL* in SSE2 (lifted_support.cpp) give
// what the lane-by-lane model gives, over random values and lanes at their
// limits (0, 1, the signed extremes, all ones).
void MmiLanesAreScalar() {
    u64 seed = 0x9E3779B97F4A7C15ull;
    auto next = [&] {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        return seed;
    };
    static const u64 kEdges[] = {0, 1, 0x7F7F7F7F7F7F7F7Full, 0x8080808080808080ull, 0x7FFF7FFF7FFF7FFFull,
                                 0x8000800080008000ull, 0x7FFFFFFF7FFFFFFFull, 0x8000000080000000ull, ~0ull,
                                 0xFF00FF00FF00FF00ull};
    auto value = [&]() -> u64 {
        const u64 r = next();
        if (r % 3 == 0) return kEdges[(r >> 8) % (sizeof kEdges / sizeof kEdges[0])];
        if (r % 3 == 1) return next() & next();     // more zero lanes
        return next();
    };
    u32 wrong = 0, checked = 0;
    for (int op = lifted::kPmaxw; op <= lifted::kPminh; ++op)
        for (int trial = 0; trial < 4000; ++trial) {
            const u64 alo = value(), ahi = value(), blo = trial & 1 ? alo : value(), bhi = value();
            u64 lo1, hi1, lo2, hi2;
            lifted::Lanes(op, lo1, hi1, alo, ahi, blo, bhi);
            lifted::LanesScalar(op, lo2, hi2, alo, ahi, blo, bhi);
            ++checked;
            if (lo1 != lo2 || hi1 != hi2) ++wrong;
        }
    for (u32 width : {8u, 16u, 32u})
        for (int trial = 0; trial < 4000; ++trial) {
            const u64 a = value(), b = value();
            u64 lo1, hi1, lo2, hi2;
            lifted::Interleave(lo1, hi1, a, b, width);
            lifted::InterleaveScalar(lo2, hi2, a, b, width);
            ++checked;
            if (lo1 != lo2 || hi1 != hi2) ++wrong;
        }
    for (u32 width : {16u, 32u, 64u})
        for (u32 kind = 0; kind < 3; ++kind)
            for (int trial = 0; trial < 2000; ++trial) {
                const u64 blo = value(), bhi = value();
                const u32 amount = u32(value());
                u64 lo1, hi1, lo2, hi2;
                lifted::ShiftLanes(lo1, hi1, blo, bhi, width, kind, amount);
                lifted::ShiftLanesScalar(lo2, hi2, blo, bhi, width, kind, amount);
                ++checked;
                if (lo1 != lo2 || hi1 != hi2) ++wrong;
            }
    char what[128];
    std::snprintf(what, sizeof what, "MMI lanes in SSE2 are the model's (%u of %u differ)", wrong, checked);
    Check(wrong == 0, what);
}

#if !PS2HOST_NATIVE_ONLY
void VuMaxKeepsADenormal() {
    ps2host::Vu vu(0);
    const std::uint32_t kNopU = 0x000002FF, kNopL = 0x8000033C, kI = 0x80000000, kEnd = 0x40000000;
    const std::uint32_t program[] = {
        0x00000412, kI | kNopU,         // loi 0x412
        kNopL, 0x0040005D,              //                          maxi.z vf1, vf0, I
        0x00000412, kI | kNopU,         // loi 0x412
        kNopL, 0x0040009F,              //                          minii.z vf2, vf0, I
        kNopL, kEnd | kNopU,
        kNopL, kNopU};
    std::memcpy(vu.micro.data(), program, sizeof program);
    vu.Run(0);
    Check(vu.regs.vf[1][2] == 0x412 && vu.regs.vf[2][2] == 0, "VU: MAXI and MINII compare and keep the bits");
}

// The IOP interpreter against emu.py, the verified R5900 interpreter: one MIPS I
// instruction per vector (engine/tools/iop_vectors.py).
struct CpuVector {
    const char* name;
    u32 word;
    u32 regs[32];
    u8 data[64];
    u32 out[32];
    u32 hi, lo;
    u8 data_out[64];
};

const CpuVector kCpuVectors[] = {
#include "iop_cpu_vectors.inc"
};

void IopInstructionsMatchTheR5900() {
    using namespace ps2host::iop;
    Vm& vm = TheVm();
    int failures = 0;
    for (const CpuVector& v : kCpuVectors) {
        vm.Write(0x00100000u, v.word, 4);
        for (u32 i = 0; i < 64; ++i) vm.Write(0x00100100u + i, v.data[i], 1);
        Context c;
        for (u32 i = 1; i < 32; ++i) c.r[i] = v.regs[i];
        c.hi = v.regs[0];
        c.lo = v.regs[0] ^ 0x5A5A5A5Au;
        c.pc = 0x00100000u;
        c.npc = 0x00100004u;
        vm.Step(c, 1);
        bool ok = c.hi == v.hi && c.lo == v.lo;
        for (u32 i = 1; i < 32; ++i) ok = ok && c.r[i] == v.out[i];
        for (u32 i = 0; i < 64; ++i) ok = ok && vm.Read(0x00100100u + i, 1) == v.data_out[i];
        if (!ok && failures++ < 5) {
            char what[96];
            std::snprintf(what, sizeof what, "IOP %s (0x%08X) matches the R5900", v.name, unsigned(v.word));
            Check(false, what);
        }
    }
    Check(failures == 0, "every IOP instruction vector matches");
}
#endif

// ---- a port's own save files (save_file.h)

void SaveValuesReadBack() {
    using ps2host::save::Value;
    Value data;
    data.At("wallet/points") = 1200;
    data.At("text") = "a \"quote\", a \\ and a\nline";
    data.At("list") = Value::List();
    data.At("list").Add(Value(-3));
    data.At("list").Add(Value(std::int64_t(4000000000)));
    data["on"] = true;
    Value back;
    std::string why;
    Check(Value::Parse(data.Write(), &back, &why) && back == data, "a save's values read back as written");
    Check(back.Find("wallet/points").Number() == 1200 && back.Find("wallet/none/deeper").Number(7) == 7,
          "a save's values by their paths");
    Check(back.members().front().first == "list", "a save's members are in the order of their names");
    for (const char* bad : {"", "{", "{\"a\":1", "{\"a\":1}x", "{\"a\":1,\"a\":2}", "[1,]", "1.5", "\"a", "{\"a\" 1}",
                            "[1e3]", "\"\\u12\"", "nul"})
        Check(!Value::Parse(bad, &back), "what is no JSON is refused");
    Check(!Value::Parse(std::string(100, '['), &back), "JSON too deep is refused");
    for (std::size_t size = 0; size < 6; ++size) {
        const std::vector<std::uint8_t> bytes = {0, 255, 16, 77, 128, 3};
        const std::vector<std::uint8_t> part(bytes.begin(), bytes.begin() + long(size));
        std::vector<std::uint8_t> read;
        Check(ps2host::save::FromBase64(ps2host::save::ToBase64(part.data(), part.size()), &read) && read == part,
              "bytes as text and back");
    }
    std::vector<std::uint8_t> read;
    Check(!ps2host::save::FromBase64("AB=C", &read) && !ps2host::save::FromBase64("ABC", &read), "a cut text is no bytes");
}

std::filesystem::path SaveTestFolder(const char* name) {
    const std::filesystem::path folder = std::filesystem::temp_directory_path() /
        ("ps2host_save_" + std::string(name) + "_" +
         std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    std::filesystem::create_directories(folder);
    return folder;
}
std::string FileText(const std::filesystem::path& path) {
    std::ifstream in(path, std::ios::binary);
    return std::string(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
}
void SetFileText(const std::filesystem::path& path, const std::string& text) {
    std::ofstream(path, std::ios::binary | std::ios::trunc) << text;
}

void SaveFilesSurviveDamage() {
    using ps2host::save::File;
    using ps2host::save::Status;
    using ps2host::save::Value;
    const std::filesystem::path folder = SaveTestFolder("damage");
    const auto at = [&](const char* name) { return folder / name; };
    ps2host::save::Options options;
    options.format = "test save";
    File file(folder.u8string(), "save", options);
    const auto set = [](File& to, int points) {
        return to.Change([&](Value& data) { data["points"] = points; return true; });
    };
    Value data;
    Check(file.Read(&data) == Status::kNone && data.is_object(), "no save yet");
    Check(set(file, 1) == Status::kNone && set(file, 2) == Status::kOk, "a save is written");
    Check(file.Read(&data) == Status::kOk && data.Get("points").Number() == 2, "and read");
    Check(!std::filesystem::exists(at("save.new.json")) && std::filesystem::exists(at("save.backup.json")),
          "the last one is the backup, nothing else is left");
    Check(file.Change([](Value& d) { d["points"] = 99; return false; }) == Status::kOk &&
              file.Read(&data) == Status::kOk && data.Get("points").Number() == 2, "a change given up writes nothing");

    // Every place a write may be cut short at, and a byte changed.
    const std::string whole = FileText(at("save.json"));
    for (std::size_t cut = 0; cut + 2 < whole.size(); cut += 7) {
        SetFileText(at("save.json"), whole.substr(0, cut));
        const Status status = file.Read(&data);
        Check(status == Status::kRecovered && data.Get("points").Number() == 1, "a save cut short: the backup is taken");
        Check(file.Read(&data) == Status::kOk && data.Get("points").Number() == 1, "and is the save from then on");
    }
    std::string changed = whole;
    changed[changed.rfind('2')] = '9';
    SetFileText(at("save.json"), changed);
    Check(file.Read(&data) == Status::kRecovered && data.Get("points").Number() == 1, "a changed number is damage");
    Check(file.set_aside().size() == 1 && FileText(at(file.set_aside()[0].c_str())) == changed, "and the name it is kept under is told");
    bool kept = false;
    for (const auto& entry : std::filesystem::directory_iterator(folder))
        kept = kept || (entry.path().filename().u8string().find(".damaged-") != std::string::npos &&
                        FileText(entry.path()) == changed);
    Check(kept, "the damaged file is set aside as it was");

    // The program ended between the backup and the swap, or while the new file was written.
    set(file, 3);
    std::filesystem::rename(at("save.json"), at("save.backup.json"));
    SetFileText(at("save.new.json"), "{\"half");
    Check(file.Read(&data) == Status::kRecovered && data.Get("points").Number() == 3, "a swap cut short loses nothing");
    Check(file.set_aside().empty(), "nor is anything set aside");
    Check(set(file, 4) == Status::kOk && file.Read(&data) == Status::kOk && data.Get("points").Number() == 4,
          "and the save goes on");

    // Both damaged: a new one, the two kept.
    SetFileText(at("save.json"), "a");
    SetFileText(at("save.backup.json"), "b");
    Check(set(file, 5) == Status::kDamaged && file.set_aside().size() == 2 && file.Read(&data) == Status::kOk && data.Get("points").Number() == 5,
          "both damaged: a new save");
    int a = 0, b = 0;
    for (const auto& entry : std::filesystem::directory_iterator(folder)) {
        const std::string text = FileText(entry.path());
        a += text == "a", b += text == "b";
    }
    Check(a == 1 && b == 1, "and neither damaged file is written over");

    // Versions.
    ps2host::save::Options newer = options;
    newer.version = 2;
    newer.upgrade = [](Value& d, int from) {
        if (from != 1) return false;
        d["coins"] = d.Get("points");
        return d.Erase("points");
    };
    File next(folder.u8string(), "save", newer);
    Check(next.Read(&data) == Status::kOk && data.Get("coins").Number() == 5 && !data.Has("points"),
          "an older version is brought up to date");
    Check(file.Read(&data) == Status::kOk, "which reading does not write");
    Check(next.Change([](Value& d) { d["coins"] = 6; return true; }) == Status::kOk, "the next change does");
    const std::string text = FileText(at("save.json"));
    Check(file.Read(&data) == Status::kNewer && set(file, 7) == Status::kNewer && FileText(at("save.json")) == text,
          "a newer version's save is left alone");
    ps2host::save::Options other = options;
    other.format = "another save";
    other.version = 2;
    SetFileText(at("other.json"), text);
    Check(File(folder.u8string(), "other", other).Read(&data) == Status::kDamaged, "another kind of file is not taken");
    const std::vector<std::string> names = File::Names(folder.u8string(), "sa");
    Check(names.size() == 1 && names[0] == "save", "a folder's saves, without their backups");
    Check(file.Remove([](const Value&) { return true; }) == Status::kNewer && next.Remove([](const Value&) { return false; }) == Status::kNone &&
          FileText(at("save.json")) == text, "a file is removed only by who knows it, and when it is the one meant");
    Check(next.Remove([](const Value& d) { return d.Get("coins").Number() == 6; }) == Status::kOk && next.Read(&data) == Status::kNone,
          "a removed file's backup does not come back in its place");
    std::error_code error;
    std::filesystem::remove_all(folder, error);
}

/* A second program (this one again, "--save-worker FOLDER"): 100 points, one at a time. */
int SaveWorker(const std::string& folder) {
    ps2host::save::Options options;
    options.format = "test save";
    options.lock_ms = 60000;
    ps2host::save::File file(folder, "save", options);
    for (int i = 0; i < 100; ++i) {
        const auto status = file.Change([](ps2host::save::Value& data) {
            data["points"] = data.Get("points").Number() + 1;
            return true;
        });
        if (status != ps2host::save::Status::kOk && status != ps2host::save::Status::kNone) return 1;
    }
    return 0;
}

void SaveFilesAreSharedByPrograms(const std::string& program) {
    const std::filesystem::path folder = SaveTestFolder("shared");
    std::vector<std::thread> threads;
    int ended[3] = {-1, -1, -1};
    for (int i = 0; i < 3; ++i)
        threads.emplace_back([&, i] {
            std::string line = "\"" + program + "\" --save-worker \"" + folder.string() + "\"";
#ifdef _WIN32
            line = "\"" + line + "\"";                  // cmd takes the outer pair off
#endif
            ended[i] = std::system(line.c_str());
        });
    for (std::thread& thread : threads) thread.join();
    ps2host::save::Options options;
    options.format = "test save";
    ps2host::save::Value data;
    ps2host::save::File file(folder.u8string(), "save", options);
    Check(ended[0] == 0 && ended[1] == 0 && ended[2] == 0, "three programs change one save");
    Check(file.Read(&data) == ps2host::save::Status::kOk && data.Get("points").Number() == 300,
          "and nothing of any of them is lost");
    std::error_code error;
    std::filesystem::remove_all(folder, error);
}

/* The PC settings panel: F9 opens it, unless the port has left it out (SetPcMenu). */
void PanelOpensUnlessLeftOut() {
#ifdef _WIN32
    Check(ps2host::ScriptKey("0x78", 0, ~0ull), "F9 held by a script");
    ps2host::SetPcMenu(false);
    ps2host::UpdatePcMenu();
    Check(!ps2host::PcMenuOpen(), "the panel left out: F9 opens nothing");
    ps2host::OpenPcMenu();
    Check(!ps2host::PcMenuOpen(), "the panel left out: a menu's call opens nothing");
    ps2host::SetPcMenu(true);
    ps2host::UpdatePcMenu();
    Check(ps2host::PcMenuOpen(), "F9 opens the panel");
    ps2host::SetPcMenu(false);
    Check(!ps2host::PcMenuOpen(), "the panel left out while it is open: closed");
#endif
}

}  // namespace

#if !PS2HOST_NATIVE_ONLY
// A core's sound-data input (a block transfer's PCM): heard at its BVOL in the
// dry mix MMIX lets it into; silent at BVOL 0, and once stopped.
void SpuPlaysItsSoundDataInput() {
    using ps2host::iop::Spu2;
    std::vector<Spu2::u8> pcm(0x800);
    for (int block = 0; block < 2; ++block)
        for (int i = 0; i < 256; ++i) {
            const Spu2::s16 left = 8192, right = -8192;
            std::memcpy(&pcm[block * 0x400 + i * 2], &left, 2);
            std::memcpy(&pcm[block * 0x400 + 0x200 + i * 2], &right, 2);
        }
    auto play = [&](Spu2::u32 bvol, bool stop) {
        Spu2 spu;
        std::vector<Spu2::s16> heard;
        spu.SetOutput([&](const Spu2::s16* frames, Spu2::u32 count) { heard.assign(frames, frames + 2 * count); });
        spu.SetParam(0x0801, 0x00C0);                   // MMIX, core 1: the input, dry
        spu.SetParam(0x0F01, bvol);                     // BVOLL
        spu.SetParam(0x1001, bvol);                     // BVOLR
        spu.SetInput(1, pcm.data(), Spu2::u32(pcm.size()));
        if (stop) spu.SetInput(1, nullptr, 0);
        spu.Advance(1000, [](Spu2::u32) {});
        spu.Advance(11000, [](Spu2::u32) {});           // 10 ms: 480 samples
        return heard;
    };
    const std::vector<Spu2::s16> loud = play(0x7FFF, false);
    Check(loud.size() >= 2 && loud[loud.size() - 2] > 1000 && loud.back() < -1000,
          "SPU2: the sound-data input, left and right");
    const std::vector<Spu2::s16> muted = play(0, false), stopped = play(0x7FFF, true);
    Check(!muted.empty() && muted[muted.size() - 2] == 0 && muted.back() == 0,
          "SPU2: the sound-data input at BVOL 0 is silent");
    Check(!stopped.empty() && stopped.back() == 0, "SPU2: a stopped input is silent");
}

// The cores' routing (PCSX2's mixer): core 0's output is core 1's external
// input, heard at core 1's AVOL (silent at 0); MMIX's external bits (0-3) do
// not let the sound-data input in - its own are 4-7.
void SpuRoutesCore0ThroughCore1() {
    using ps2host::iop::Spu2;
    auto play = [](Spu2::u32 avol) {
        Spu2 spu;
        Spu2::u8 loop[16] = {0x00, 0x07};
        for (int i = 2; i < 16; ++i) loop[i] = 0x11;
        spu.Write(0x5000, loop, 16);
        std::vector<Spu2::s16> heard;
        spu.SetOutput([&](const Spu2::s16* frames, Spu2::u32 count) { heard.assign(frames, frames + 2 * count); });
        spu.SetAddr(0x2000, 0x5000);                // voice 0 of core 0
        spu.SetParam(0x0000, 0x3FFF);
        spu.SetParam(0x0100, 0x3FFF);
        spu.SetParam(0x0200, 0x1000);
        spu.SetParam(0x0300, 0x000F);
        spu.SetParam(0x0400, 0x1FC0);
        spu.SetParam(0x0D01, avol);                 // AVOLL, core 1
        spu.SetParam(0x0E01, avol);
        spu.SetSwitch(0x1800, 1);
        spu.SetSwitch(0x1A00, 1);
        spu.SetSwitch(0x1500, 1);
        spu.Advance(1000, [](Spu2::u32) {});
        spu.Advance(2000, [](Spu2::u32) {});
        return heard.size() == 96 ? int(heard[90]) : -1;
    };
    Check(play(0x7FFF) > 3500, "SPU2: core 0 heard through core 1");
    Check(play(0) == 0, "SPU2: core 0 silent at core 1's AVOL 0");
    std::vector<Spu2::u8> pcm(0x800, 0x40);
    Spu2 spu;
    std::vector<Spu2::s16> heard;
    spu.SetOutput([&](const Spu2::s16* frames, Spu2::u32 count) { heard.assign(frames, frames + 2 * count); });
    spu.SetParam(0x0801, 0x000F);                   // MMIX, core 1: the external input only
    spu.SetInput(1, pcm.data(), Spu2::u32(pcm.size()));
    spu.Advance(1000, [](Spu2::u32) {});
    spu.Advance(2000, [](Spu2::u32) {});
    Check(!heard.empty() && heard.back() == 0, "SPU2: the external bits keep the sound-data input out");
}

// A voice's samples go through the hardware's Gaussian interpolation, whose
// four taps sum to 0x7F80, not 0x8000: a block of 4096s plays as ~4080 (4095
// through linear interpolation, as before).
void SpuInterpolatesAsTheHardware() {
    using ps2host::iop::Spu2;
    Spu2 spu;
    Spu2::u8 loop[16] = {0x00, 0x07};
    for (int i = 2; i < 16; ++i) loop[i] = 0x11;
    spu.Write(0x5000, loop, 16);
    std::vector<Spu2::s16> heard;
    spu.SetOutput([&](const Spu2::s16* frames, Spu2::u32 count) { heard.assign(frames, frames + 2 * count); });
    spu.SetAddr(0x2000, 0x5000);
    spu.SetParam(0x0000, 0x3FFF);
    spu.SetParam(0x0100, 0x3FFF);
    spu.SetParam(0x0200, 0x1000);
    spu.SetParam(0x0300, 0x000F);
    spu.SetParam(0x0400, 0x1FC0);
    spu.SetSwitch(0x1800, 1);
    spu.SetSwitch(0x1A00, 1);
    spu.SetSwitch(0x1500, 1);
    spu.Advance(1000, [](Spu2::u32) {});
    spu.Advance(2000, [](Spu2::u32) {});
    Check(heard.size() == 96 && heard[90] >= 4070 && heard[90] <= 4088,
          "SPU2: a voice's samples through the Gaussian table");
}

// The reverb runs at 24 kHz, its input and output resampled by the hardware's
// half-band FIR: a 1.5 kHz tone through it, its 24 kHz image (22.5 kHz) below
// -40 dB of the tone. A step's output held for two samples left it at -20 dB.
void SpuReverbHasNoImage() {
    using ps2host::iop::Spu2;
    std::vector<Spu2::u8> pcm(0x1000);              // 1,024 samples: 32 periods of 1.5 kHz
    for (int block = 0; block < 4; ++block)
        for (int i = 0; i < 256; ++i) {
            const double t = double(block * 256 + i) / 48000.0;
            const Spu2::s16 s = Spu2::s16(8000.0 * std::sin(2.0 * 3.14159265358979 * 1500.0 * t));
            std::memcpy(&pcm[block * 0x400 + i * 2], &s, 2);
            std::memcpy(&pcm[block * 0x400 + 0x200 + i * 2], &s, 2);
        }
    Spu2 spu;
    std::vector<Spu2::s16> heard;
    spu.SetOutput([&](const Spu2::s16* frames, Spu2::u32 count) { heard.insert(heard.end(), frames, frames + 2 * count); });
    spu.SetParam(0x0801, 0x0030);                   // MMIX, core 1: the input, wet only
    spu.SetParam(0x0F01, 0x7FFF);
    spu.SetParam(0x1001, 0x7FFF);
    Check(spu.SetEffectAttr(1, 0x101, 0x3FFF, 0x3FFF, 0, 0) == 0, "SPU2: the Room preset on core 1");
    spu.SetCoreAttr(0x3, 1);                        // SD_CORE_EFFECT_ENABLE, core 1
    spu.SetInput(1, pcm.data(), Spu2::u32(pcm.size()));
    spu.Advance(1000, [](Spu2::u32) {});
    spu.Advance(1000 + 300000, [](Spu2::u32) {});   // 300 ms
    auto bin = [&](double hz) {
        double re = 0, im = 0;
        const std::size_t from = heard.size() / 2 - 9600;
        for (std::size_t k = 0; k < 9600; ++k) {
            const double w = 2.0 * 3.14159265358979 * hz * double(k) / 48000.0;
            re += heard[2 * (from + k)] * std::cos(w);
            im += heard[2 * (from + k)] * std::sin(w);
        }
        return std::sqrt(re * re + im * im);
    };
    const double tone = bin(1500), image = bin(22500);
    Check(tone > 1e5, "SPU2: the reverb passes the tone");
    Check(image < tone * 0.01, "SPU2: the reverb's output has no 24 kHz image");
}

// The input's half-buffer interrupt comes from where the SPU2 plays: each half
// begun stops the Advance there (the IOP refills the half before it is read
// again), InputHalf says which half plays, and PlayedUs where it stopped.
void SpuInputInterruptsAtEachHalf() {
    using ps2host::iop::Spu2;
    std::vector<Spu2::u8> pcm(0x1000);              // two halves of 512 samples
    Spu2 spu;
    Spu2::u32 played = 0;
    spu.SetOutput([&](const Spu2::s16*, Spu2::u32 count) { played += count; });
    spu.SetInput(1, pcm.data(), Spu2::u32(pcm.size()));
    std::vector<Spu2::u32> halves;
    auto half = [&](Spu2::u32 core) { halves.push_back(spu.InputHalf(core)); };
    spu.Advance(1000, [](Spu2::u32) {}, half);
    spu.Advance(1000 + 30000, [](Spu2::u32) {}, half);  // 30 ms: 1,440 samples due
    Check(played == 512 && halves.size() == 1 && halves[0] == 1, "SPU2: the input stops at its second half");
    Check(spu.PlayedUs() < 1000 + 30000, "SPU2: an input's stop leaves the rest owed");
    spu.Advance(1000 + 30000, [](Spu2::u32) {}, half);
    spu.Advance(1000 + 30000, [](Spu2::u32) {}, half);
    Check(played == 1440 && halves.size() == 2 && halves[1] == 0, "SPU2: the rest played, a half at a time");
}

void SpuDecodesAdpcmAndPlaysAVoice() {
    using ps2host::iop::Spu2;
    // Shift 0, filter 0: a nibble is the sample's top four bits.
    Spu2::u8 block[16] = {0x00, 0x00, 0x81};
    Spu2::s32 out[28], older = 0, old = 0;
    Spu2::DecodeBlock(block, out, &older, &old);
    Check(out[0] == 4096 && out[1] == -32768 && out[2] == 0, "ADPCM: shift 0, filter 0");
    // Filter 1 predicts 60/64 of the previous sample.
    Spu2::u8 predicted[16] = {0x1C};
    older = 0;
    old = 64;
    Spu2::DecodeBlock(predicted, out, &older, &old);
    Check(out[0] == 60, "ADPCM: filter 1 predicts from the previous sample");

    // A voice looping one block of 4096s, at full volume once its attack is done.
    Spu2 spu;
    Spu2::u8 loop[16] = {0x00, 0x07};
    for (int i = 2; i < 16; ++i) loop[i] = 0x11;
    spu.Write(0x5000, loop, 16);
    std::vector<Spu2::s16> heard;
    spu.SetOutput([&](const Spu2::s16* frames, Spu2::u32 count) { heard.assign(frames, frames + 2 * count); });
    spu.SetAddr(0x2000, 0x5000);                    // SSA, voice 0 of core 0
    spu.SetParam(0x0000, 0x3FFF);                   // VOLL
    spu.SetParam(0x0100, 0x3FFF);                   // VOLR
    spu.SetParam(0x0200, 0x1000);                   // pitch: 48 kHz
    spu.SetParam(0x0300, 0x000F);                   // ADSR1: fastest attack, full sustain
    spu.SetParam(0x0400, 0x1FC0);                   // ADSR2: sustain holds
    spu.SetSwitch(0x1800, 1);                       // VMIXL
    spu.SetSwitch(0x1A00, 1);                       // VMIXR
    spu.SetSwitch(0x1500, 1);                       // KON
    auto none = [](Spu2::u32) {};
    spu.Advance(1000, none);
    spu.Advance(2000, none);                        // 48 samples
    Check(heard.size() == 96, "SPU2: a millisecond is 48 stereo frames");
    Check(heard.size() == 96 && heard[90] > 3500 && heard[90] < 4200 && heard[91] == heard[90],
          "SPU2: a voice sounds at its volume");
    Check(spu.GetSwitch(0x1700) & 1, "SPU2: ENDX after the loop's end");
    Check(spu.GetParam(0x0500) == 0x7FFF, "SPU2: ENVX after the attack");
    // A sweep: VOLL 0xA020 (linear, decreasing, rate 0x20 - a step of 64 a
    // sample) fades the voice from where it was to nothing in about 512
    // samples; VOLR stays. Burnout 3 quiets the voices it leaves running so:
    // played at full volume instead, a race's twenty of them clipped.
    spu.SetParam(0x0000, 0xA020);
    spu.Advance(3000, none);                        // 48 samples on
    const int fading = heard[90];
    spu.Advance(15000, none);                       // 576 more
    Check(fading > 2500 && fading < heard[91], "SPU2: a decreasing sweep lowers the volume from where it was");
    Check(heard[2 * 575] == 0 && heard[2 * 575 + 1] > 3500, "SPU2: the sweep reaches silence, the other side plays on");
    Check(spu.GetParam(0x0600) == 0, "SPU2: VOLXL, the current volume, is the sweep's");

    // Wet-only voices need their capture buffers even with reverb disabled.
    // Burnout 3 DMA-reads this mix to process the player's engine sound.
    Spu2 captured;
    captured.Write(0x5000, loop, 16);
    std::vector<Spu2::s16> capture_output;
    captured.SetOutput([&](const Spu2::s16* frames, Spu2::u32 count) { capture_output.assign(frames, frames + 2 * count); });
    captured.SetAddr(0x2000, 0x5000);
    captured.SetParam(0x0000, 0x3FFF);
    captured.SetParam(0x0100, 0x3FFF);
    captured.SetParam(0x0200, 0x1000);
    captured.SetParam(0x0300, 0x000F);
    captured.SetParam(0x0400, 0x1FC0);
    captured.SetSwitch(0x1900, 1);
    captured.SetSwitch(0x1B00, 1);
    captured.SetSwitch(0x1500, 1);
    captured.SetAddr(0x1F00, 0x2820);
    captured.SetAddr(0x1F01, 0x2820);
    captured.SetCoreAttr(0x04, 1);
    captured.SetCoreAttr(0x05, 1);
    unsigned capture_irqs = 0;
    auto capture_irq = [&](Spu2::u32 core) { capture_irqs |= 1u << core; };
    captured.Advance(1000, capture_irq);
    captured.Advance(2000, capture_irq);
    // The interrupt (IRQA 0x2820: the ring's 16th sample) ends the batch
    // there, for the IOP to answer it; the rest plays on the next Advance.
    Check(capture_output.size() == 2 * 17, "SPU2: a batch stops at the sample its interrupt came on");
    captured.Advance(2000, capture_irq);
    auto capture_sample = [&](unsigned address) {
        Spu2::u8 bytes[2]; captured.Read(address, bytes, 2);
        return int(Spu2::s16(unsigned(bytes[0]) | unsigned(bytes[1]) << 8));
    };
    Check(capture_sample(0x2800 + 94) > 3500 && capture_sample(0x2C00 + 94) > 3500,
          "SPU2: wet capture is written at 48 kHz without audible reverb");
    Check(capture_sample(0x2000 + 94) == 0 && capture_sample(0x2400 + 94) == 0 &&
          capture_output.back() == 0, "SPU2: a wet-only voice does not leak into the dry output");
    Check(capture_irqs == 3, "SPU2: both cores see a capture-buffer write at their IRQA");
    captured.Advance(12000, none);                  // Fill the complete ring before fading.
    captured.SetParam(0x0000, 0);
    captured.SetParam(0x0100, 0);
    captured.Advance(14000, none);                  // 624 samples total: wrapped at 512
    Check(capture_sample(0x2800 + 94) == 0 && capture_sample(0x2C00 + 94) == 0 &&
          capture_sample(0x2800 + 400) > 3500,
          "SPU2: 512-sample captures wrap and retain the unoverwritten part");
    // Voice 1 and 3 taps are before voice volume and mix routing.
    captured.SetAddr(0x2002, 0x5000);
    captured.SetParam(0x0202, 0x1000);
    captured.SetParam(0x0302, 0x000F);
    captured.SetParam(0x0402, 0x1FC0);
    captured.SetSwitch(0x1500, 2);
    captured.Advance(15000, none);
    Check(capture_sample(0x0800 + 300) > 3500,
          "SPU2: the raw voice-1 tap captures post-envelope audio at zero volume");

    // B3ROUTE returns planar, signed PCM to core 1's input RAM. BVOL is
    // signed 16-bit (unlike a voice volume's signed 15-bit fixed mode).
    Spu2 pcm;
    std::vector<Spu2::s16> pcm_output;
    pcm.SetOutput([&](const Spu2::s16* frames, Spu2::u32 count) { pcm_output.assign(frames, frames + 2 * count); });
    std::vector<Spu2::u8> pcm_data(0x800);
    for (unsigned i = 0; i < 512; ++i) {
        pcm_data[i*2] = 0x10; pcm_data[i*2+1] = 0x27;     // left: +10000
        pcm_data[0x400+i*2] = 0xF0; pcm_data[0x401+i*2] = 0xD8; // right: -10000
    }
    pcm.Write(0x4800, pcm_data.data(), unsigned(pcm_data.size()));
    pcm.SetParam(0x0801, 0x0C0);                   // PCM directly to both speakers
    pcm.SetParam(0x0F81, 0x7FFF);
    pcm.SetParam(0x1081, 0x4000);
    pcm.Advance(1000, none); pcm.Advance(2000, none);
    Check(pcm_output[90] > 9900 && pcm_output[90] < 10000 &&
          pcm_output[91] >= -5000 && pcm_output[91] < -4900,
          "SPU2: planar PCM input plays at independent signed 16-bit volumes");
    Check(pcm.GetParam(0x0801) == 0x0C0 && pcm.GetParam(0x0F81) == 0x7FFF &&
          pcm.GetParam(0x1081) == 0x4000, "SPU2: input parameters read back");
    pcm.SetParam(0x0801, 0x040);                   // gate off only the left input
    pcm.Advance(3000, none);
    Check(pcm_output[90] == 0 && pcm_output[91] < -4900,
          "SPU2: MMIX gates PCM separately on each side");
    pcm.SetParam(0x0801, 0x0C0);
    pcm.SetParam(0x0F81, 0x8000);                  // negative unity, not a sweep
    pcm.SetParam(0x1081, 0);
    pcm.Advance(4000, none);
    Check(pcm_output[90] < -9900 && pcm_output[91] == 0,
          "SPU2: signed PCM volume can invert or silence the input");
    pcm.Advance(15000, none);                     // crosses the 512-sample ring
    Check(pcm_output[900] < -9900 && pcm_output[901] == 0,
          "SPU2: PCM input wraps at 512 samples");

    // Host engine gain changes only returned PCM, with a 5 ms ramp. The
    // guest's samples and volume registers remain untouched.
    pcm.SetParam(0x0F81, 0x7FFF);
    pcm.SetParam(0x1081, 0x7FFF);
    pcm.Advance(16000, none);
    const int unity_left = pcm_output[90], unity_right = pcm_output[91];
    pcm.SetInputVolume(1, 50);
    pcm.Advance(25000, none);
    Check(pcm_output[700] >= 4990 && pcm_output[700] <= 5000 &&
          pcm_output[701] >= -5000 && pcm_output[701] <= -4990,
          "SPU2: host PCM gain halves both channels after the ramp");
    pcm.SetInputVolume(1, 0);
    pcm.Advance(35000, none);
    Check(pcm_output[0] > 0 && pcm_output[700] == 0 && pcm_output[701] == 0,
          "SPU2: gain fades smoothly to silence");
    pcm.SetInputVolume(1, 200);
    pcm.Advance(45000, none);
    Check(pcm_output[700] >= 19980 && pcm_output[700] <= 20000,
          "SPU2: host PCM gain can boost to 200 percent");
    pcm.SetInputVolume(1, 100);
    pcm.Advance(55000, none);
    Check(pcm_output[700] == unity_left && pcm_output[701] == unity_right,
          "SPU2: 100 percent preserves the original PCM exactly");
    Spu2::u8 retained[2] = {};
    pcm.Read(0x4800, retained, 2);
    Check(retained[0] == 0x10 && retained[1] == 0x27 &&
          pcm.GetParam(0x0F81) == 0x7FFF,
          "SPU2: host gain preserves guest input RAM and BVOL");

    // Voices (traffic/effects/music) remain audible with player PCM muted.
    Spu2::u8 traffic[16] = {0x00, 0x07};
    for (int i = 2; i < 16; ++i) traffic[i] = 0x11;
    pcm.Write(0x5000, traffic, 16);
    pcm.SetAddr(0x2001, 0x5000);
    pcm.SetParam(0x0001, 0x3FFF);
    pcm.SetParam(0x0101, 0x3FFF);
    pcm.SetParam(0x0201, 0x1000);
    pcm.SetParam(0x0301, 0x000F);
    pcm.SetParam(0x0401, 0x1FC0);
    pcm.SetParam(0x0801, 0x0CC0);
    pcm.SetSwitch(0x1801, 1);
    pcm.SetSwitch(0x1A01, 1);
    pcm.SetSwitch(0x1501, 1);
    pcm.SetInputVolume(1, 0);
    pcm.Advance(70000, none);
    Check(pcm_output[1000] > 3500 && pcm_output[1001] > 3500,
          "SPU2: PCM mute does not mute the other ADPCM voices");

    // The reverb: one loud sample sent only to it (VMIXEL/VMIXER, not the dry
    // mix) comes out later, and keeps coming out after the voice has ended.
    Spu2 wet;
    Spu2::u8 burst[16] = {0x00, 0x01};              // loop end, no repeat: one block, then silence
    for (int i = 2; i < 16; ++i) burst[i] = 0x77;   // 28 loud samples (the envelope rises through them)
    wet.Write(0x5000, burst, 16);
    std::vector<Spu2::s16> tail;
    wet.SetOutput([&](const Spu2::s16* frames, Spu2::u32 count) { tail.assign(frames, frames + 2 * count); });
    wet.SetAddr(0x2000, 0x5000);
    wet.SetParam(0x0000, 0x3FFF);
    wet.SetParam(0x0100, 0x3FFF);
    wet.SetParam(0x0200, 0x1000);
    wet.SetParam(0x0300, 0x000F);
    wet.SetParam(0x0400, 0x1FC0);
    wet.SetSwitch(0x1900, 1);                       // VMIXEL
    wet.SetSwitch(0x1B00, 1);                       // VMIXER
    Check(wet.SetEffectAttr(0, 0x101, 0x3FFF, 0x3FFF, 0, 0) == 0, "SPU2: the Room preset, its work area cleared");
    wet.SetCoreAttr(0x2, 1);                        // SD_CORE_EFFECT_ENABLE
    wet.SetSwitch(0x1500, 1);
    wet.Advance(1000, none);
    wet.Advance(201000, none);                      // 200 ms
    int loud_late = 0;
    for (std::size_t i = 2 * 4800; i < tail.size(); ++i) loud_late += std::abs(int(tail[i])) > 8;
    Check(tail.size() == 2 * 9600 && tail[0] == 0, "SPU2: nothing dry");
    Check(loud_late > 100, "SPU2: the reverb's tail, long after the sound ended");
    Check(wet.SetEffectAttr(0, 10, 0, 0, 0, 0) == -1, "SPU2: no eleventh preset");
}
#endif

// Two overlays loaded at the same address: a call runs the function of the one
// whose code is in memory, and FlushCache makes a call look again.
int g_overlay_ran = 0;
void OverlayA(lifted::Context&) { g_overlay_ran = 1; }
void OverlayB(lifted::Context&) { g_overlay_ran = 2; }

void OverlaysRunWhatIsLoaded() {
    static const ps2host::FunctionEntry a[] = {{0x00500000u, OverlayA, "a", 16u}};
    static const ps2host::FunctionEntry b[] = {{0x00500000u, OverlayB, "b", 16u}};
    static const u32 a_checks[] = {0x11111111u, 0x22222222u, 0x33333333u, 0x44444444u};
    static const u32 b_checks[] = {0x55555555u, 0x66666666u, 0x77777777u, 0x88888888u};
    static const ps2host::OverlayEntry overlays[] = {
        {"a", 0x00500000u, 0x00500100u, a, 1, a_checks},
        {"b", 0x00500000u, 0x00500100u, b, 1, b_checks},
    };
    ps2host::RegisterOverlays(overlays, 2);
    ps2host::Memory& m = ps2host::GuestMemory();
    lifted::Context c{};
    for (int i = 0; i < 4; ++i) m.Write(0x00500000u + 4 * i, b_checks[i], 4);
    ps2host::CodeChanged();
    ps2host::Dispatch(c, 0x00500000u);
    Check(g_overlay_ran == 2, "overlays: the loaded one's function runs");
    for (int i = 0; i < 4; ++i) m.Write(0x00500000u + 4 * i, a_checks[i], 4);
    ps2host::CodeChanged();
    ps2host::Dispatch(c, 0x00500000u);
    Check(g_overlay_ran == 1, "overlays: another loaded over it, and flushed: its function runs");
    m.Write(0x00500000u, 0u, 4);
    ps2host::CodeChanged();
    bool refused = false;
    try {
        ps2host::Dispatch(c, 0x00500000u);
    } catch (const ps2host::Unimplemented&) {
        refused = true;
    }
    Check(refused, "overlays: code neither overlay's is not run as either");
    ps2host::OverlaysThere({"b"});
    ps2host::Dispatch(c, 0x00500000u);
    Check(g_overlay_ran == 2, "overlays: no code in memory, the one that is said to be there runs");
    ps2host::OverlaysThere({"a"});
    ps2host::Dispatch(c, 0x00500000u);
    Check(g_overlay_ran == 1, "overlays: another said to be there: its function runs");
    ps2host::RegisterOverlays(nullptr, 0);
}

// Calls by name (direct_call.h): each address its cell, filled at the first call, emptied when a port replaces
// the function or other code is loaded there; the guest call stack as the dispatch keeps it.
std::vector<u32> g_seen_calls;
void SeesWhoCalled(lifted::Context&) { g_overlay_ran = 3; g_seen_calls = ps2host::CurrentCalls(); }
void Throws(lifted::Context&) { throw lifted::Abort{0x00601000u, 1}; }
void CallsWhatThrows(lifted::Context& c) { ps2host::CallByName<0x00601000u>(c); }

void CallsByName() {
    static const ps2host::FunctionEntry a[] = {{0x00500010u, OverlayA, "a", 16u}};
    static const ps2host::FunctionEntry b[] = {{0x00500010u, OverlayB, "b", 16u}};
    static const u32 a_checks[] = {1u, 2u, 3u, 4u}, b_checks[] = {5u, 6u, 7u, 8u};
    static const ps2host::OverlayEntry overlays[] = {
        {"a", 0x00500000u, 0x00500100u, a, 1, a_checks},
        {"b", 0x00500000u, 0x00500100u, b, 1, b_checks},
    };
    ps2host::RegisterOverlays(overlays, 2);
    ps2host::Memory& m = ps2host::GuestMemory();
    lifted::Context c{};
    const auto load = [&](const u32* code) {
        for (int i = 0; i < 4; ++i) m.Write(0x00500010u + 4 * i, code[i], 4);
        ps2host::CodeChanged();
    };
    load(a_checks);
    ps2host::CallByName<0x00500010u>(c);
    Check(g_overlay_ran == 1 && ps2host::CallCell<0x00500010u> == OverlayA, "calls by name: the first call fills the cell");
    load(b_checks);
    ps2host::CallByName<0x00500010u>(c);
    Check(g_overlay_ran == 2, "calls by name: another overlay loaded there, its function runs");
    ps2host::OverrideInOverlay("b", 0x00500010u, SeesWhoCalled, "a port's");
    for (int i = 0; i < 2; ++i) {                   // the first by the dispatch, the second by the cell
        g_seen_calls.clear();
        ps2host::CallByName<0x00500010u>(c);
        Check(g_overlay_ran == 3 && g_seen_calls == std::vector<u32>{0x00500010u}, "calls by name: a port's override, and who called");
    }
    ps2host::Override(0x00601000u, Throws, "throws");
    ps2host::Override(0x00600000u, CallsWhatThrows, "calls what throws");
    for (int i = 0; i < 2; ++i) {
        ps2host::RunStats().stopped_in.clear();
        bool stopped = false;
        try {
            ps2host::Dispatch(c, 0x00600000u);
        } catch (const lifted::Abort&) {
            stopped = true;
        }
        Check(stopped && ps2host::RunStats().stopped_in == std::vector<u32>{0x00600000u, 0x00601000u},
              "calls by name: the stack where a run stopped, whole");
        Check(ps2host::CurrentCalls().empty(), "calls by name: the stack empty again after it");
    }
    ps2host::RunStats().stopped_in.clear();
    bool refused = false;
    try {
        ps2host::CallByName<0x00602000u>(c);
    } catch (const ps2host::Unimplemented&) {
        refused = true;
    }
    ps2host::g_call_top = const_cast<u32*>(ps2host::CurrentCalls().begin());
    Check(refused, "calls by name: an address with no function is refused as the dispatch does");
    ps2host::RegisterOverlays(nullptr, 0);
}

// The HUD's anchors: an element's key, its anchor from a setting or the
// port's defaults (a key ending in '.' for every cell), and its placing.
void HudAnchorsAndPlaces() {
    namespace hud = ps2host::hud;
    static const std::pair<const char*, hud::Anchor> defaults[] = {
        {"hud.000010.000020.TL", hud::Anchor::kLeft},
        {"hud.000010.000030.", hud::Anchor::kStretch},
    };
    hud::Game game;
    game.defaults = defaults;
    game.default_count = 2;
    game.width = 512.0f;
    hud::SetGame(game);
    hud::ElementId id;
    id.context = 0x10;
    id.object = 0x20;
    hud::CellOf(10.0f, 10.0f, id.cell);
    Check(id.Key() == "hud.000010.000020.TL", "hud: an element's key names its context, object and cell");
    Check(hud::AnchorOf(id) == hud::Anchor::kLeft && hud::AnchoringOf(id).given, "hud: a default anchor");
    hud::ElementId other = id;
    other.object = 0x30;
    hud::CellOf(400.0f, 400.0f, other.cell);
    Check(other.cell[0] == 'B' && other.cell[1] == 'R', "hud: a cell of the game's own picture (512 wide)");
    Check(hud::AnchorOf(other) == hud::Anchor::kStretch, "hud: a default for the object in every cell");
    hud::ElementId set = id;
    set.object = 0x40;
    ps2host::RunSetting(set.Key(), "right");
    Check(hud::AnchorOf(set) == hud::Anchor::kRight, "hud: a setting's anchor");
    set.object = 0x50;
    Check(hud::AnchorOf(set) == hud::Anchor::kCentre && !hud::AnchoringOf(set).given, "hud: none named: centred");
    Check(id < other && !(other < id), "hud: the editor's list goes top to bottom");
    Check(hud::Place(100.0f, 320.0f, 320.0f, 0.75f, hud::Anchor::kCentre) == 155.0f, "hud: centred, brought in");
    Check(hud::Place(100.0f, 320.0f, 320.0f, 0.75f, hud::Anchor::kLeft) == 75.0f, "hud: anchored left");
    Check(hud::Place(600.0f, 320.0f, 320.0f, 0.75f, hud::Anchor::kRight) == 610.0f, "hud: anchored right");
    Check(hud::Place(600.0f, 320.0f, 320.0f, 0.75f, hud::Anchor::kStretch) == 600.0f, "hud: stretched as drawn");
    Check(hud::PlaceGs(0x8000 - 1600, 0x8000, 4096, 0.75f, hud::Anchor::kCentre) == 0x8000 - 1200,
          "hud: GS units, rounded");
    hud::SetGame(hud::Game{});
}

// libnet answered with the PC's sockets: two datagram sockets on the
// loopback, one sending to the other, as a game's client wrappers call them
// (client, buffer, then the arguments in a2, a3, t0..t3, the stack).
void LibnetSendsDatagrams() {
    namespace libnet = ps2host::libnet;
    libnet::Client client;
    client.create = 0x00510000u;
    client.open = 0x00510100u;
    client.close = 0x00510200u;
    client.recv_from = 0x00510300u;
    client.send_to = 0x00510400u;
    libnet::Options options;
    options.address_env = "PS2HOST_TEST_LAN_IP";
    options.dump_env = nullptr;
#ifdef _WIN32
    _putenv_s("PS2HOST_TEST_LAN_IP", "127.0.0.1");
#else
    setenv("PS2HOST_TEST_LAN_IP", "127.0.0.1", 1);
#endif
    libnet::Register(client, options);
    ps2host::Memory& m = ps2host::GuestMemory();
    lifted::Context c{};
    const auto call = [&](u32 at, std::initializer_list<u32> args) {
        int i = 0;
        for (u32 a : args) {
            if (i < 6) c.r[6 + i] = a;
            else m.Write(0x00520000u + u32(i - 6) * 4, a, 4);
            ++i;
        }
        c.r[29] = 0x00520000u;
        ps2host::Dispatch(c, at);
        return s32(c.r[2]);
    };
    const u32 param = 0x00530000u, data = 0x00531000u, got = 0x00532000u, from = 0x00533000u;
    const u32 kPortA = 39457, kPortB = 39458;
    const auto create = [&](u32 port) {
        for (u32 i = 0; i < 0x40; i += 4) m.Write(param + i, 0u, 4);
        m.Write(param + 4, port, 4);                    // type 0 (datagram), the local port
        return call(client.create, {param});
    };
    const s32 a = create(kPortA), b = create(kPortB);
    Check(a > 0 && b > 0 && a != b, "libnet: sockets made");
    Check(call(client.open, {u32(a), 0}) == 0 && call(client.open, {u32(b), 0}) == 0, "libnet: sockets opened");
    const char hello[] = "hello";
    for (u32 i = 0; i < 5; ++i) m.Write(data + i, u8(hello[i]), 1);
    m.Write(from + 4, 0x7F000001u, 4);                  // 127.0.0.1, the EE's order
    Check(call(client.send_to, {u32(a), data, 5, 0, from, kPortB, 0}) == 5, "libnet: a datagram sent");
    s32 n = 0;
    for (int tries = 0; tries < 200 && n <= 0; ++tries) {
        n = call(client.recv_from, {u32(b), got, 64, 0, from, from + 0x20, 0});
        if (n <= 0) std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    bool same = n == 5;
    for (u32 i = 0; same && i < 5; ++i) same = m.Read(got + i, 1) == u8(hello[i]);
    Check(same, "libnet: the datagram received");
    Check(m.Read(from + 4, 4) == 0x7F000001u && m.Read(from + 0x20, 4) == kPortA, "libnet: from whom, in the EE's order");
    Check(call(client.recv_from, {u32(b), got, 64, 0, 0, 0, 0}) == 0, "libnet: nothing more: no wait");
    Check(call(client.close, {u32(a), 0}) == 0 && call(client.close, {u32(b), 0}) == 0, "libnet: sockets closed");
}

// A player's bindings: the settings over the defaults, a binding taking its
// key from the input that had it, and back to the settings as names.
/* The timer locked to a screen (refresh_lock.h): the multiples, pulling in
   to a 60 Hz screen from 59.94 and holding there, and giving up on a screen
   whose refresh follows the pictures (VRR). */
void BlanksLockToTheScreen() {
    namespace rl = ps2host::refresh_lock;
    Check(rl::Refreshes(16683000, 16666667) == 1 && rl::Refreshes(16683000, 8333333) == 2 &&
              rl::Refreshes(16683000, 4166667) == 4 && rl::Refreshes(6944444, 6944000) == 1,
          "refresh lock: whole multiples within half a percent");
    Check(rl::Refreshes(8341500, 6944444) == 0 && rl::Refreshes(16683000, 6944444) == 0 &&
              rl::Refreshes(16683000, 16000000) == 0,
          "refresh lock: none where the rates do not divide");
    Check(std::fabs(rl::Phase(16666667 + 1000, 16666667) - 1000) < 1 &&
              std::fabs(rl::Phase(-1000, 16666667) + 1000) < 1,
          "refresh lock: the phase, either side of a blank");
    Check(std::fabs(rl::ToMiddle(1000, 10000) - 4000) < 1 && std::fabs(rl::ToMiddle(6000, 10000) - 9000) < 1,
          "refresh lock: the next middle of a refresh");

    // A 60 Hz screen whose blanks are 5 ms off the timer's, the game's 59.94.
    const double screen = 1e9 / 60.0;
    const std::uint64_t anchor = 5'000'000;
    rl::Lock lock;
    double next = 1e9;
    double steps = 0;
    int counted = 0;
    for (int blank = 0; blank < 60 * 30; ++blank) {
        const double step = lock.Step(16683000, std::uint64_t(next), true, screen, anchor);
        next += step;
        if (blank >= 60 * 20) steps += step, ++counted;
    }
    Check(lock.state() == rl::Lock::State::kLocked, "refresh lock: locked to a 60 Hz screen");
    Check(std::fabs(rl::Phase(next - double(anchor), screen)) < 20'000,
          "refresh lock: the blanks on the screen's (within 20 us)");
    Check(std::fabs(steps / counted - screen) < 1.0, "refresh lock: a blank the screen's period");

    // Knocked off (a stall): in again.
    lock.Pull();
    next += 4'000'000;
    for (int blank = 0; blank < 60 * 10; ++blank) next += lock.Step(16683000, std::uint64_t(next), true, screen, anchor);
    Check(lock.state() == rl::Lock::State::kLocked && std::fabs(rl::Phase(next - double(anchor), screen)) < 20'000,
          "refresh lock: back on after a stall");

    // A screen that is not known, or a rate that does not divide: the game's own.
    Check(lock.Step(16683000, std::uint64_t(next), false, screen, anchor) == 16683000 &&
              lock.state() == rl::Lock::State::kOff,
          "refresh lock: off when the screen is not known");

    // A lead: each blank 3 ms before one of the screen's (a picture done
    // 2 ms after its blank, shown at once), then 9 ms at 144 (as the
    // refreshes go: 2.06 ms) - taken up at the slew's pace, locked all along.
    rl::Lock leading;
    next = 1e9;
    for (int blank = 0; blank < 60 * 20; ++blank)
        next += leading.Step(16683000, std::uint64_t(next), true, screen, anchor, 3'000'000);
    Check(leading.state() == rl::Lock::State::kLocked &&
              std::fabs(rl::Phase(next + 3'000'000 - double(anchor), screen)) < 20'000,
          "refresh lock: the blanks a lead before the screen's (within 20 us)");
    rl::Lock fast;
    const double screen144 = 1e9 / 144.0;
    next = 1e9;
    for (int blank = 0; blank < 144 * 10; ++blank)
        next += fast.Step(6944444, std::uint64_t(next), true, screen144, anchor);
    bool held = fast.state() == rl::Lock::State::kLocked;
    for (int blank = 0; blank < 144 * 10; ++blank) {
        next += fast.Step(6944444, std::uint64_t(next), true, screen144, anchor, 9'000'000);
        held = held && fast.state() == rl::Lock::State::kLocked;
    }
    Check(held && std::fabs(rl::Phase(next + 9'000'000 - double(anchor), screen144)) < 20'000,
          "refresh lock: a new lead taken up, locked throughout");

    // A VRR screen: its blank 7 ms after each of the timer's, whatever the timer does.
    rl::Lock follower;
    next = 1e9;
    for (int blank = 0; blank < 144 * 15; ++blank) {
        const double step = follower.Step(6944444, std::uint64_t(next), true, 6944444, std::uint64_t(next) + 7'000'000);
        next += step;
    }
    Check(follower.state() == rl::Lock::State::kGaveUp, "refresh lock: gives up on a screen that follows");
    Check(follower.Step(6944444, std::uint64_t(next), true, 6944444, std::uint64_t(next) + 7'000'000) == 6944444,
          "refresh lock: given up, the game's own blank");

#if PS2HOST_VULKAN
    // The blanks as a thread sees them: 144 Hz on a clock 40 ppm off, each
    // seen up to 0.1 ms late, every 37th missed, one 3 ms late.
    ps2gpu::VblankFit fit;
    const double period = 1e9 / 144.0 * (1.0 + 40e-6);
    const double start = 5e9 + 123456;
    unsigned seed = 12345;
    for (int n = 0; n < 600; ++n) {
        if (n % 37 == 36) continue;
        seed = seed * 1103515245u + 12345u;
        double late = double((seed >> 16) % 100000);
        if (n == 300) late = 3'000'000;
        fit.Add(std::uint64_t(start + period * n + late), 1e9 / 144.0);
    }
    Check(fit.Valid(), "vblank fit: valid");
    Check(std::fabs(fit.Period() - period) < 200.0, "vblank fit: the period (within 0.2 us)");
    Check(std::fabs(rl::Phase(double(fit.Anchor()) - start, period) - 50'000) < 40'000,
          "vblank fit: a blank's time (within its wake-ups' lateness)");
    // The screen's mode changed (60 Hz): again, and right.
    for (int n = 0; n < 200; ++n) fit.Add(std::uint64_t(start + 1e10 + n * (1e9 / 60.0)), 1e9 / 60.0);
    Check(fit.Valid() && std::fabs(fit.Period() - 1e9 / 60.0) < 50.0, "vblank fit: a new mode's period");
#endif
}

void CustomSongsScanAndName() {
    namespace fs = std::filesystem;
    const fs::path dir = OwnTestPath("ps2host_custom_songs_test");
    std::error_code ignored;
    fs::remove_all(dir, ignored);
    fs::create_directories(dir);
    for (const wchar_t* name : {L"b band - Second Song.mp3", L"A Band - First Song.MP3", L"Lonely.mp3", L"notes.txt",
                                L"Caf\u00E9  Tacuba - Ojal\u00E1   que.mp3"})
        std::ofstream(dir / fs::path(name), std::ios::binary);
    const std::vector<ps2host::CustomSong> songs = ps2host::ScanCustomSongs(dir, 3, 12);
    Check(songs.size() == 3, "custom songs: MP3s alone, the first 3 by name");
    Check(songs[0].artist == u"A Band" && songs[0].title == u"First Song", "custom songs: Artist - Title, any case's .mp3");
    Check(songs[1].artist == u"b band", "custom songs: by file name in any case");
    Check(songs[2].artist == u"Cafe Tacuba" && songs[2].title == u"Ojala que", "custom songs: accents plain, spaces squeezed");
    const ps2host::CustomSong alone = ps2host::CustomSongOf(dir / "Lonely.mp3", 12);
    Check(alone.title == u"Lonely" && alone.artist == u"Unknown Artist", "custom songs: no dash, the name is the title");
    Check(ps2host::CustomSongText(L"A Very Long Song Name", 12) == u"A Very Lo...", "custom songs: cut with ...");
    fs::remove_all(dir, ignored);
}

void BindingsKeepAndSwap() {
    namespace b = ps2host::bindings;
    b::Table defaults{};
    for (int i = 0; i < b::kInputs; ++i) defaults.physical[i] = 0;
    defaults.physical[b::kCross] = 'X';
    defaults.physical[b::kSquare] = 'Z';
    ps2host::RunSetting(b::SettingKey(b::Device::kKeyboard, "test", b::kCircle), "LEFT SHIFT");
    ps2host::RunSetting(b::SettingKey(b::Device::kKeyboard, "test", b::kSquare), "NONE");
    ps2host::RunSetting(b::SettingKey(b::Device::kKeyboard, "test", b::kL1), "NOT A KEY");
    b::Table t = b::Load(b::Device::kKeyboard, "test", defaults);
    Check(t.physical[b::kCross] == 'X', "bindings: a default kept");
    Check(t.physical[b::kCircle] == b::KeyByName("LEFT SHIFT") && t.physical[b::kCircle] != 0,
          "bindings: a setting's key");
    Check(t.physical[b::kSquare] == 0, "bindings: NONE");
    Check(t.physical[b::kL1] == 0, "bindings: a name not known keeps the default");
    b::Bind(t, b::kCircle, 'X');
    Check(t.physical[b::kCircle] == 'X' && t.physical[b::kCross] == b::KeyByName("LEFT SHIFT"),
          "bindings: the key's old input gets the bound one's");
    b::Save(b::Device::kKeyboard, "test", t);
    Check(ps2host::Setting(b::SettingKey(b::Device::kKeyboard, "test", b::kCross)) == "LEFT SHIFT" &&
              ps2host::Setting(b::SettingKey(b::Device::kKeyboard, "test", b::kSelect)) == "NONE",
          "bindings: saved as names");
    Check(b::Same(b::Load(b::Device::kKeyboard, "test", defaults), t), "bindings: what was saved loads");
    Check(std::string(b::ButtonName(b::kCross, b::Style::kXbox)) == "A" &&
              std::string(b::ButtonName(b::kCross, b::Style::kPlayStation)) == "CROSS" &&
              b::ButtonByName("TRIANGLE") == b::kTriangle && std::string(b::ButtonName(-1, b::Style::kXbox)) == "NONE",
          "bindings: the buttons' names");
}

// The settings' file read past a UTF-8 byte order mark: its first line's key
// is the setting's, not the mark's (then the run's settings again: none, and
// nowhere to write them).
void SettingsReadPastAByteOrderMark() {
    const std::filesystem::path path = OwnTestPath("ps2host_settings_bom.ini");
    {
        std::ofstream out(path, std::ios::binary);
        out << "\xEF\xBB\xBF" "disc=C:\\games\\disc.iso\r\nfullscreen=on\r\n";
    }
    ps2host::LoadSettings(path.string());
    Check(ps2host::Setting("disc") == "C:\\games\\disc.iso", "settings: the first key after a byte order mark");
    Check(ps2host::Setting("fullscreen") == "on", "settings: a line after it, its CR trimmed");
    ps2host::LoadSettings("");
    std::error_code e;
    std::filesystem::remove(path, e);
}

// A 2D packet with a material's number in its tag becomes a native draw in its
// place, its neighbours still the GS's; with no native draws, or a number no
// one gave, the GS has it whole (scene_2d.h).
void NumberedPacketsDrawNatively() {
    using namespace ps2host;
    scene::Material m;
    m.image = 0x1234, m.blend = 0x44, m.log2_width = 5, m.log2_height = 4;
    const u32 number = scene::MaterialNumber(m, true);
    Check(number != 0 && scene::MaterialNumber(m, true) == number, "2D: the same material, the same number");
    Check(scene::MaterialNumber(m, false) != number, "2D: a late one is another");
    const u64 low = 0x8001ull | 1ull << 58 | 6ull << 60;           // REGLIST: PRIM, RGBAQ, UV, XYZ2, UV, XYZ2
    auto packet = [&](u64 tag, u32 x) {
        std::vector<u32> w = {u32(tag), u32(tag >> 32), 0x00535310, 0,
                              0x156, 0, 0x80402010, 0x3F800000, 0x00080008, 0, 0x80008000u + x, 7, 0x01000100, 0, 0x80808080, 7};
        return w;
    };
    std::vector<u32> words;
    for (const std::vector<u32>& p : {packet(low, 1), packet(scene::TagWith(low, number), 2), packet(low, 3)})
        words.insert(words.end(), p.begin(), p.end());
    gs::Gs& gs = gs::TheGs();
    const auto draw_before = gs.on_draw;
    const auto native_before = gs.on_native;
    const bool on_before = GsNativeDraws();
#if !PS2HOST_NATIVE_ONLY
    const bool rasterize_before = gs.rasterize;
    gs.rasterize = false;
#endif
    std::vector<int> drawn;                                         // the GS's by x, a native one 100 + x
    bool right = true;
    gs.on_draw = [&](const gs::Gs::DrawCall& d) { drawn.push_back(int(d.vertices[0].x * 16.0f) & 15); };
    gs.on_native = [&](const gs::Gs::NativeCall& d) {
        const u32* v = d.words + scene::k2DHead;
        right = d.count == scene::k2DHead + 2 * scene::kVertexWords && d.prim == 0x156 &&
                d.words[0] == (scene::kPayload2D | scene::kPayloadMaterial | scene::kPayloadLate | 4) &&
                std::memcmp(d.words + 5, &m, sizeof m) == 0 && v[1] == 7 && v[2] == 0x80402010 && v[6] == 0x00080008 &&
                v[scene::kVertexWords] == 0x80808080 && v[scene::kVertexWords + 6] == 0x01000100;
        drawn.push_back(100 + int(v[0] & 15));
        return true;
    };
    SetGsNativeDraws(true);
    scene::DirectWords(words.data(), u32(words.size()), ~0u);
#if PS2HOST_NATIVE_ONLY
    Check(drawn == std::vector<int>{102}, "2D: drawn natively, a packet with no number left out");
#else
    Check(drawn == std::vector<int>{1, 102, 3}, "2D: drawn natively in its place");
#endif
    Check(right, "2D: its material and vertices");
#if !PS2HOST_NATIVE_ONLY
    drawn.clear();
    SetGsNativeDraws(false);
    scene::DirectWords(words.data(), u32(words.size()), ~0u);
    Check(drawn == std::vector<int>{1, 2, 3}, "2D: the GS's with no native draws");
#endif
    SetGsNativeDraws(on_before);
    gs.on_draw = draw_before;
    gs.on_native = native_before;
#if !PS2HOST_NATIVE_ONLY
    gs.rasterize = rasterize_before;
#endif
}

// A packet of register writes marked as a pass: its draws handed over whole,
// each with the state written before it, the registers left as the packet
// leaves them; one with a write no pass has, the GS's (scene_2d.h).
void PassesDrawNatively() {
    using namespace ps2host;
    auto packet = [](std::vector<std::pair<u32, u64>> writes) {
        const u64 low = scene::TagAsPass(0x8000ull | writes.size() | 1ull << 60);
        std::vector<u32> w = {u32(low), u32(low >> 32), 0xE, 0};
        for (const auto& [to, value] : writes) w.insert(w.end(), {u32(value), u32(value >> 32), to, 0});
        return w;
    };
    const std::vector<std::pair<u32, u64>> writes = {
        {0x47, 0x30000}, {0x4C, 0xA080151}, {0x00, 6}, {0x01, 0x80808080}, {0x05, 0x00010001}, {0x05, 0x00200020},
        {0x42, 0x68}, {0x00, 0x44}, {0x05, 1}, {0x05, 2}, {0x05, 3}, {0x05, 4}, {0x47, 0x7000F}};
    gs::Gs& gs = gs::TheGs();
    const auto draw_before = gs.on_draw;
    const auto native_before = gs.on_native;
    const bool on_before = GsNativeDraws();
#if !PS2HOST_NATIVE_ONLY
    const bool rasterize_before = gs.rasterize;
    gs.rasterize = false;
#endif
    int drawn = 0, passes = 0;
    bool right = true;
    u64 test = 0;
    gs.on_draw = [&](const gs::Gs::DrawCall& d) { ++drawn, test = d.context->test; };
    gs.on_native = [&](const gs::Gs::NativeCall& d) {
        ++passes;
        scene::PassDraw a, b;
        const u32 second = scene::kPassHead + scene::kPassDrawWords + 2 * scene::kVertexWords;
        right = d.words[5] == 2 && d.count == second + scene::kPassDrawWords + 6 * scene::kVertexWords;
        if (!right) return true;
        std::memcpy(&a, d.words + scene::kPassHead, sizeof a);
        std::memcpy(&b, d.words + second, sizeof b);
        const u32* v = d.words + second + scene::kPassDrawWords;
        right = a.prim == 6 && a.vertices == 2 && a.set == (1u << scene::kPassTest | 1u << scene::kPassFrame) &&
                a.value[scene::kPassTest] == 0x30000 && a.value[scene::kPassFrame] == 0xA080151 && b.prim == 0x43 &&
                b.vertices == 6 && b.set == (a.set | 1u << scene::kPassAlpha) && b.value[scene::kPassAlpha] == 0x68;
        for (int k = 0; k < 6; ++k) right = right && v[k * scene::kVertexWords] == u32(k < 3 ? k + 1 : k - 1);
        return true;
    };
    SetGsNativeDraws(true);
    std::vector<u32> words = packet(writes);
    scene::DirectWords(words.data(), u32(words.size()), ~0u);
    Check(passes == 1 && drawn == 0 && right, "a pass: its draws, each in its state");
    words = packet({{0x00, 6}, {0x01, 0}, {0x05, 0}, {0x05, 0x00200020}});
    words[1] &= ~0x3FFFu;                                           // (not marked: the GS's)
    scene::DirectWords(words.data(), u32(words.size()), ~0u);
#if PS2HOST_NATIVE_ONLY
    Check(passes == 1 && drawn == 0 && test == 0, "a pass: a packet with no mark left out");
#else
    Check(passes == 1 && drawn == 1 && test == 0x7000F, "a pass: the registers left as its packet leaves them");
    drawn = 0;
#endif
    words = packet({{0x00, 6}, {0x01, 0}, {0x18, 0}, {0x05, 0}, {0x05, 0x00200020}});
    scene::DirectWords(words.data(), u32(words.size()), ~0u);
#if PS2HOST_NATIVE_ONLY
    Check(passes == 1 && drawn == 0, "a pass: another kind of packet left out");
#else
    Check(passes == 1 && drawn == 1, "a pass: another kind of packet the GS's");
#endif
    SetGsNativeDraws(on_before);
    gs.on_draw = draw_before;
    gs.on_native = native_before;
#if !PS2HOST_NATIVE_ONLY
    gs.rasterize = rasterize_before;
#endif
}

// The port's own mixer against the SPU2's model: notes of made-up samples (one
// shots and loops, every filter), envelopes, rates, volumes, let go, cut and
// started again at random on both - what a driver reads back the same at every
// step, the sound within the SPU2's own rounding; the reverb's presets too.
/* The world's scale by a GPU that needs `whole` ms for a picture at 100, `fixed` of them whatever the scale. */
void WorldScaleFollowsTheGpu() {
    struct Pc {
        ps2host::WorldScaleRule rule;
        double now = 0, busy = 0, rate = 60;
        std::uint64_t pictures = 0;
        int changes = 0;
        void Play(double seconds, double whole, double fixed) {
            for (const double end = now + seconds; now < end;) {
                const double s = rule.percent() / 100.0, cost = fixed + (whole - fixed) * s * s;
                now += std::max(cost, 1000.0 / rate) / 1000.0, busy += cost, ++pictures;
                const int before = rule.percent();
                changes += rule.Look(now, busy, pictures, rate, 50) != before;
            }
        }
    };
    {   // A strong one: never less than whole.
        Pc pc;
        pc.Play(60, 6, 1);
        Check(pc.rule.percent() == 100 && !pc.changes, "the world whole on a GPU with time to spare");
    }
    {   // A weak one: down within two seconds to what fits, and it stays there.
        Pc pc;
        pc.Play(2, 23, 4);
        const int fits = pc.rule.percent();
        Check(fits < 85 && fits >= 60, "a weak GPU's world smaller within two seconds");
        pc.changes = 0;
        pc.Play(120, 23, 4);
        Check(pc.changes <= 1, "...and no to and fro");
        // An easier room: up again, a step at a time; a harder one: down at once.
        pc.Play(60, 8, 2);
        Check(pc.rule.percent() == 100, "whole again where there is room");
        pc.Play(1.5, 23, 4);
        Check(pc.rule.percent() < 85, "down again");
    }
    {   // One long picture, or a room being loaded, changes nothing; nor does a slow processor.
        Pc pc;
        pc.Play(5, 9, 2);
        pc.busy += 60, pc.now += 0.06;
        pc.Play(5, 9, 2);
        pc.now += 6;
        pc.Play(5, 9, 2);
        for (int i = 0; i < 7; ++i) {       // (a door's: a quarter of a second at four times the cost)
            pc.now += 0.04, pc.busy += 40, ++pc.pictures;
            pc.changes += pc.rule.Look(pc.now, pc.busy, pc.pictures, 60, 50) != 100;
        }
        pc.Play(5, 9, 2);
        Check(pc.rule.percent() == 100 && !pc.changes, "a hitch is no reason");
        for (int i = 0; i < 600; ++i) pc.now += 0.05, pc.busy += 9, ++pc.pictures, pc.rule.Look(pc.now, pc.busy, pc.pictures, 60, 50);
        Check(pc.rule.percent() == 100, "nor is a slow processor");
    }
    {   // At the least there is, no further.
        Pc pc;
        pc.Play(20, 90, 30);
        Check(pc.rule.percent() == 50, "never under the least");
    }
}

#if !PS2HOST_NATIVE_ONLY
void MixerPlaysAsTheSpu2() {
    using ps2host::iop::Spu2;
    namespace mixer = ps2host::mixer;
    std::uint32_t seed = 12345;
    const auto random = [&](std::uint32_t below) {
        seed = seed * 1664525u + 1013904223u;
        return (seed >> 8) % below;
    };
    // Samples: 6 to 60 blocks, their data at 0x10000 on in sound memory.
    std::vector<std::uint8_t> data;
    std::vector<std::uint32_t> places;
    for (int i = 0; i < 24; ++i) {
        places.push_back(std::uint32_t(data.size()));
        const std::uint32_t blocks = 6 + random(54), from = random(blocks - 1);
        const bool looped = i % 2 != 0;
        for (std::uint32_t b = 0; b < blocks; ++b) {
            data.push_back(std::uint8_t((5 + random(8)) | random(5) << 4));
            data.push_back(std::uint8_t((b + 1 == blocks ? (looped ? 3 : 1) : 0) | (looped && b == from ? 4 : 0)));
            for (int k = 0; k < 14; ++k) data.push_back(std::uint8_t(random(256)));
        }
    }
    std::vector<mixer::SamplePtr> samples;
    for (std::uint32_t at : places) samples.push_back(mixer::DecodeAdpcm(&data[at], data.size() - at));

    for (int run = 0; run < 11; ++run) {
        // Every preset with core 0's reverb in memory of its own; the last, the
        // game's preset with both at the same place, as its driver sets them.
        const bool shared = run == 10;
        const int preset = shared ? 4 : run;
        Spu2 spu;
        mixer::Mixer mix;
        mix.ConsoleEcho(true);
        const std::uint32_t kAt = 0x10000;
        spu.Write(kAt, data.data(), Spu2::u32(data.size()));
        for (std::uint32_t core = 0; core < 2; ++core) {
            spu.SetEffectAttr(core, core && preset ? preset | 0x100 : 0x100, 0x1800, 0x1800, 40, 50);
            spu.SetCoreAttr(2 | core, 1);
            spu.SetParam(0x0F80 | core, 0);
            spu.SetParam(0x1080 | core, 0);
            spu.SetParam(0x0980 | core, core ? 0x3FFF : 0x3000);
            spu.SetParam(0x0A80 | core, 0x3FFF);
            mix.Volume(int(core), (core ? 0x3FFF : 0x3000) / 16384.0f, 0x3FFF / 16384.0f);
        }
        spu.SetAddr(0x1D00, shared ? 0x1FFFFF : 0x1BFFFF);
        spu.SetEffectAttr(0, 0x100, 0, 0, 0, 0);
        spu.SetParam(0x0801, 0xFCF);
        mix.SetReverb(1, preset, 0x1800 / 16384.0f, 0x1800 / 16384.0f, 40, 50, true);
        if (!shared) mix.SetReverb(0, 1, 0, 0, 0, 0, true);     // (any but "off": its own memory)
        spu.SetNativeMix(true);
        const std::function<void(Spu2::u32)> none = [](Spu2::u32) {};
        std::uint32_t wet[2] = {0, 0};
        bool gone[2][24];                       // let go, or never started: its end asked by no driver
        for (auto& core : gone)
            for (bool& g : core) g = true;
        double sound = 0, error = 0, most = 0, steady[2] = {};
        std::uint64_t clock = 0, compared = 0;
        int differences = 0;
        std::vector<float> out;
        for (int turn = 0; turn < 1500; ++turn) {
            for (int k = 0; turn < 1100 && k < 2; ++k) {
                const std::uint32_t core = random(2), v = random(24), bit = 1u << v, at = v << 1 | core;
                const std::uint32_t left = random(0x800), right = random(0x800), pitch = 0x200 + random(0x2000);
                switch (random(5)) {
                case 0: case 1: {
                    const std::uint32_t which = random(24);
                    const std::uint32_t a = random(2) << 15 | random(50) << 8 | random(256), s = random(4) << 14 | (random(100) << 6) | random(2) << 5 | random(20);
                    spu.SetParam(0x0000 | at, left);
                    spu.SetParam(0x0100 | at, right);
                    spu.SetParam(0x0200 | at, pitch);
                    spu.SetAddr(0x2000 | at, kAt + places[which]);
                    // (No start of a loop marked before: a one-shot never goes back, a loop's is marked.)
                    spu.SetParam(0x0300 | at, a);
                    spu.SetParam(0x0400 | at, s);
                    const bool sent = random(2) != 0;
                    wet[core] = sent ? wet[core] | bit : wet[core] & ~bit;
                    spu.SetSwitch(0x1800 | core, 0xFFFFFF);
                    spu.SetSwitch(0x1A00 | core, 0xFFFFFF);
                    spu.SetSwitch(0x1900 | core, wet[core]);
                    spu.SetSwitch(0x1B00 | core, wet[core]);
                    spu.SetSwitch(0x1500 | core, bit);
                    mixer::Note note;
                    note.sample = samples[which];
                    note.rate = pitch / 4096.0;
                    note.left = left / 16384.0f;
                    note.right = right / 16384.0f;
                    note.attack_decay = a;
                    note.sustain_release = s;
                    note.wet_left = note.wet_right = sent;
                    mix.Start(int(core), int(v), note);
                    gone[core][v] = false;
                    break;
                }
                case 2:
                    spu.SetSwitch(0x1600 | core, bit);
                    mix.Release(int(core), int(v));
                    gone[core][v] = true;
                    break;
                case 3:
                    if (random(4)) break;
                    spu.SetParam(0x0400 | at, 0xC021);
                    spu.SetSwitch(0x1600 | core, bit);
                    mix.Cut(int(core), int(v));
                    gone[core][v] = true;
                    break;
                default:
                    spu.SetParam(0x0000 | at, left);
                    spu.SetParam(0x0100 | at, right);
                    spu.SetParam(0x0200 | at, pitch);
                    mix.Gains(int(core), int(v), left / 16384.0f, right / 16384.0f);
                    mix.Rate(int(core), int(v), pitch / 4096.0);
                }
            }
            // (Once, everything cut and 20 seconds of silence: the mixer's reverb sleeps, and wakes in step.)
            const bool pause = turn == 400;
            for (int i = 0; pause && i < 48; ++i) {
                const std::uint32_t core = i & 1, v = i / 2;
                spu.SetParam(0x0400 | v << 1 | core, 0xC021);
                spu.SetSwitch(0x1600 | core, 1u << v);
                mix.Cut(int(core), int(v));
                gone[core][v] = true;
            }
            const std::uint32_t count = pause ? 960001 : 1 + random(400);
            spu.Mix(clock, count, none, none);
            out.resize(2 * std::size_t(count));
            mix.Mix(clock, count, nullptr, out.data());
            clock += count;
            for (std::size_t i = 0; i < out.size(); ++i) {
                // (The SPU2 rounds every product down: a steady few units a
                // voice, inaudible, taken out here below some 20 Hz.)
                const double a = spu.Mixed()[i] / 32768.0, all = out[i] - a;
                steady[i & 1] += (all - steady[i & 1]) * 0.0026;
                const double d = all - steady[i & 1];
                most = std::max(most, std::fabs(all));
                if (pause) continue;                // (the silence is no part of the averages)
                sound += a * a;
                error += d * d;
                ++compared;
            }
            for (std::uint32_t core = 0; core < 2; ++core)
                for (std::uint32_t v = 0; v < 24; ++v) {
                    const int level = int(spu.GetParam(0x0500 | v << 1 | core));
                    const bool ended = (spu.GetSwitch(0x1700 | core) >> v) & 1;
                    if (level != mix.Level(int(core), int(v))) ++differences;
                    if (!gone[core][v] && ended != mix.Ended(int(core), int(v))) ++differences;
                }
        }
        const double samples_out = double(compared);
        const double level = 10 * std::log10(sound / samples_out + 1e-15), wrong = 10 * std::log10(error / samples_out + 1e-15);
        std::printf("  mixer, reverb %d%s: %.1f dBFS, the difference %.1f dBFS (most %.5f), read back differently %d\n", preset, shared ? " beside core 0's" : "", level, wrong, most, differences);
        Check(differences == 0, "mixer: levels and ends as the SPU2's");
        Check(level > -45 && wrong < -80 && most < 0.003, "mixer: the SPU2's sound, within its rounding");
    }
}
#endif

// The console's gap in the echo (Reverb::Beside) is not in the game's sound:
// the same as with bus 0's reverb in memory of its own, for as long as 5 turns
// of the memory; asked for, as when measured, it is there.
void EchoHasNoGap() {
    using namespace ps2host;
    std::vector<std::uint8_t> data;
    std::uint32_t seed = 7;
    for (int b = 0; b < 16; ++b) {
        data.push_back(0x05);
        data.push_back(std::uint8_t(b == 15 ? 3 : b == 0 ? 4 : 0));
        for (int k = 0; k < 14; ++k) data.push_back(std::uint8_t((seed = seed * 1103515245 + 12345) >> 16));
    }
    const mixer::SamplePtr sample = mixer::DecodeAdpcm(data.data(), data.size());
    constexpr std::size_t kCount = 480, kTurns = 300;
    const auto play = [&](bool own_memory, bool console) {
        mixer::Mixer mix;
        mix.ConsoleEcho(console);
        mix.Reset();                            // (which keeps what was asked)
        mix.SetReverb(0, own_memory ? 1 : 0, 0, 0, 0, 0, true);
        mix.SetReverb(1, 4, 0.4f, 0.4f, 0, 0, true);
        mixer::Note note;
        note.sample = sample;
        note.left = note.right = 0.3f;
        note.attack_decay = 0x000F, note.sustain_release = 0x1FC0;
        note.wet_left = note.wet_right = true;
        mix.Start(1, 0, note);
        std::vector<float> all(2 * kCount * kTurns);
        for (std::size_t t = 0; t < kTurns; ++t) mix.Mix(t * kCount, kCount, nullptr, &all[2 * t * kCount]);
        return all;
    };
    const std::vector<float> own = play(true, false), shared = play(false, false), console = play(false, true);
    double sound = 0, gap = 0;
    for (std::size_t i = 0; i < own.size(); ++i) {
        sound += double(own[i]) * own[i];
        gap += double(console[i] - own[i]) * (console[i] - own[i]);
    }
    Check(sound > 1, "mixer: the echo's test sounds");
    Check(shared == own, "mixer: no gap in the echo");
    Check(gap > 0, "mixer: the console's gap, asked for");
}

// The host's inputs - streams at their gains, a movie's sound in the game's
// place, the player's music - in the port's own mix as MusicApply adds them.
void MixerTakesTheHostsInputs() {
    using ps2host::MixTaken;
    constexpr unsigned kCount = 700;
    for (int kind = 0; kind < 3; ++kind) {
        MixTaken taken;
        taken.mixing = true;
        for (int i = 0; i < 3; ++i) {               // (the third runs out part of the way; together past full scale)
            MixTaken::Input in;
            in.left = 1.0f - 0.3f * i;
            in.right = 0.4f + 0.3f * i;
            std::vector<int> sums;
            for (unsigned n = 0; n < (i == 2 ? 300u : kCount); ++n)
                for (int side = 0; side < 2; ++side) {
                    in.frames.push_back(short(20000 * std::sin(0.01 * (i + 1) * n + side)));
                    sums.push_back(int(std::lround(in.frames.back() * (side ? in.right : in.left))));
                }
            taken.inputs.push_back(in);
            taken.streams.push_back(sums);
        }
        if (kind >= 1) {
            taken.movie = true;
            for (int n = 0; n < 2 * 500; ++n) taken.movie_frames.push_back(short(n * 31));
        }
        if (kind == 2)
            for (int n = 0; n < 2 * 650; ++n) taken.music.push_back(n * 17 - 9000);
        std::vector<short> frames(2 * kCount, 0);
        ps2host::MusicApply(taken, frames.data(), kCount);
        ps2host::mixer::Mixer mixer;
        std::vector<float> mixed(2 * kCount);
        mixer.Mix(0, kCount, &taken, mixed.data());
        float most = 0;
        for (std::size_t i = 0; i < mixed.size(); ++i) most = std::max(most, std::fabs(mixed[i] * 32768.0f - frames[i]));
        Check(most <= 2.0f, "mixer: the streams, a movie's sound and the music as MusicMix adds them");
    }
}

// A split screen's parts: alone, part 0 is a mixer as ever; two sound together and stay below full scale; one at level 0
// stands still and goes on where it was; one that has ended is gone.
void PartsOfTheMixer() {
    using namespace ps2host;
    std::vector<std::uint8_t> data;
    std::uint32_t seed = 11;
    for (int b = 0; b < 64; ++b) {
        data.push_back(0x00);
        data.push_back(std::uint8_t(b == 63 ? 3 : b == 0 ? 4 : 0));
        for (int k = 0; k < 14; ++k) data.push_back(std::uint8_t((seed = seed * 1103515245 + 12345) >> 16));
    }
    mixer::Note note;
    note.sample = mixer::DecodeAdpcm(data.data(), data.size());
    note.left = note.right = 0.9f;
    note.attack_decay = 0x000F, note.sustain_release = 0x1FC0;
    constexpr std::size_t kCount = 480;
    u64 at = 0;
    std::vector<float> out(2 * kCount), alone(2 * kCount);
    const auto most = [&] { float m = 0; for (float v : out) m = std::max(m, std::fabs(v)); return m; };
    mixer::Mixer one;
    one.Start(1, 0, note);
    mixer::UsePart(0);
    mixer::Main().Start(1, 0, note);
    const auto step = [&] { mixer::MixParts(at, kCount, nullptr, out.data()), at += kCount; };
    bool same = true;
    for (int t = 0; t < 20; ++t) one.Mix(at, kCount, nullptr, alone.data()), step(), same = same && out == alone;
    Check(same && most() > 0.1f, "mixer: part 0 alone is a mixer as it was");
    mixer::UsePart(1);
    mixer::Main().SetUpAs(one);
    mixer::Main().Start(1, 0, note);
    mixer::PartBegins(1, 1);
    float loudest = 0;
    for (int t = 0; t < 20; ++t) step(), loudest = std::max(loudest, most());
    Check(loudest > 0.5f && loudest <= 0.98f, "mixer: two parts together stay below full scale");
    mixer::PartLevel(0, 0, 0);
    mixer::PartLevel(1, 0, 0);
    step();
    Check(most() == 0 && mixer::PartStands(0) && mixer::PartStands(1), "mixer: parts at level 0 stand still");
    mixer::SwapParts(0, 1);
    mixer::PartLevel(0, 1, 0);
    step();
    Check(most() > 0.1f, "mixer: a part goes on");
    mixer::PartEnds(1, 0);
    mixer::PartEnds(0, 0.001f);
    step(), step();
    Check(most() == 0, "mixer: a part ended is silent");
    mixer::UsePart(0);
    mixer::Main().Reset();
    mixer::PartBegins(0, 1);
}

#include "ps2host/native_chars.h"
#include "mpeg_idct.h"

/* What this processor and compiler make of the same arithmetic, against what a PC's build made of it (its results' hash,
   recorded): on another kind of processor the tests above say that its two ways agree, this one that they are the PC's. */
void ArithmeticIsAsRecorded() {
    struct Hash {
        std::uint64_t value = 1469598103934665603ull;
        void Add(const void* from, std::size_t n) {
            for (std::size_t i = 0; i < n; ++i) value = (value ^ static_cast<const unsigned char*>(from)[i]) * 1099511628211ull;
        }
    };
    std::uint32_t seed = 20261227;
    const auto next = [&] { return seed = seed * 1664525u + 1013904223u, seed ^ seed >> 15; };
    const auto number = [&](float most) { return (float(int(next() & 0xFFFF)) - 32768.0f) / 32768.0f * most; };
    const auto say = [](const Hash& of, std::uint64_t recorded, const char* what) {
        if (of.value != recorded) std::printf("(%s: %016llx, recorded %016llx)\n", what, (unsigned long long)of.value, (unsigned long long)recorded);
        Check(of.value == recorded, what);
    };
    const unsigned saved = lifted::FpuControl();
    lifted::SetFpuControl(lifted::VuFpuControl(saved));
    Hash vu;
    for (int i = 0; i < 200000; ++i) {
        const std::uint32_t a = next() ^ next() << 16, b = next() ^ next() << 16, acc = next() ^ next() << 16;
        const std::uint32_t r = lifted::Binary(i % 7, a, i % 3 ? b : (a & 0xFF800000u) | (b & 0x7FFFFF), acc);
        vu.Add(&r, 4);
    }
    Hash chars;
    std::vector<float> header(std::size_t(ps2host::native_chars::kRows + 64) * 4);
    for (int i = 0; i < 20000; ++i) {
        if (i % 100 == 0) {
            for (float& f : header) f = number(i % 200 ? 2.0f : 900.0f);
            const std::uint32_t first = 0;
            std::memcpy(&header[102], &first, 4);
        }
        float q[20];
        for (float& f : q) f = number(1.0f);
        std::uint32_t rows[4] = {(next() % 15) * 4, (next() % 15) * 4, (next() % 15) * 4, (next() % 15) * 4};
        if (i & 1) rows[0] |= ps2host::native_chars::kVertexBlended;
        std::memcpy(q + 12, rows, sizeof rows);
        ps2host::native_chars::Vertex out{};
        ps2host::native_chars::MakeVertex(header.data(), q, true, &out);
        chars.Add(&out, sizeof out);
        float guard[4], screen[4];
        ps2host::native_chars::MakeView(header.data(), q, guard, screen);
        chars.Add(guard, sizeof guard), chars.Add(screen, sizeof screen);
    }
    lifted::SetFpuControl(saved);
    Hash idct;
    for (int i = 0; i < 2000; ++i) {
        std::int32_t in[64] = {}, out[64] = {};
        for (int k = 0; k < 1 + i % 64; ++k) in[next() % 64] = std::int32_t(next() % 4096) - 2048;
        ps2host::mpeg_dsp::Idct(in, out);
        idct.Add(out, sizeof out);
    }
    say(vu, 0x96f24388f33a0044ull, "the VU's arithmetic is as recorded");
    say(chars, 0xda822460b91f3943ull, "the characters' vertices are as recorded");
    say(idct, 0xdaa9d62aed5308cfull, "the films' transform is as recorded");
}

#if PS2HOST_TESTS_BUILT_IN
int HostTests();
int HostTests() {
    int argc = 0;
    char** argv = nullptr;
#else
int main(int argc, char** argv) {
#endif
    if (argc == 3 && std::strcmp(argv[1], "--save-worker") == 0) return SaveWorker(argv[2]);
    if (argc == 2 && std::strcmp(argv[1], "--worker-fails") == 0) return DrawingWorkerFails();
    const std::string program = argc > 0 ? std::filesystem::absolute(argv[0]).string() : std::string();
    NumberedPacketsDrawNatively();
    PassesDrawNatively();
    SettingsReadPastAByteOrderMark();
    BlanksLockToTheScreen();
    BindingsKeepAndSwap();
    CustomSongsScanAndName();
    HudAnchorsAndPlaces();
    FilmsAreNeverStretched();
    LibnetSendsDatagrams();
    OverlaysRunWhatIsLoaded();
    CallsByName();
    MirrorsReachTheSameRam();
    LoadsExtendAsTheEeDoes();
    OutsideMemoryFaults();
    AnotherRam();
    ValueKeptElsewhere();
    ScratchpadAndHooks();
    BiosIsReadOnly();
    Kseg1ReachesDeviceRegisters();
    DiscFindsFilesByPath();
    WideWritesReachEveryWordsHook();
#if !PS2HOST_NATIVE_ONLY
    VifSkipsDataAndAppliesMaskPath3();
#endif
    DmaChainsAreWalked();
    GsLayoutsArePermutations();
#if !PS2HOST_NATIVE_ONLY
    GsDrawsASprite();
    GsLoadsCluts();
    GsFogsTowardsFogcol();
    GsLoadsACsm2Clut();
    Path3GoesOneGroupPerWindow();
    VifUnpacksInRunsAsWordByWord();
    GsKeepsAFlatDepthExact();
    GsFillsTopLeft();
    GsTakesImagesInBlocks();
    GsTakesRegisterPacketsInBlocks();
#endif
    TexturePackNamesAsPcsx2();
#if PS2HOST_VULKAN
#if !PS2HOST_NATIVE_ONLY
    // (Each check makes its own device: the second and third are also a device made after another was let go.)
    for (const GpuApi& api : {GpuApi{"Vulkan", ps2gpu::CreateGpu}, GpuApi{"Direct3D 11", ps2gpu::CreateD3D11Gpu}}) {
        GpuMemorySwizzlesAsTheGs(api);
        GpuScaledColourTransfersAsTheGs(api);
        GpuDecodesTexturesAsTheGs(api);
        GpuMakesTextureLevels(api);
    }
#endif
#endif
#if !PS2HOST_NATIVE_ONLY
    VifRunsMicroprogramsOnAVu();
#endif
    MemoryCardKeepsSaves();
    SaveValuesReadBack();
    SaveFilesSurviveDamage();
#if !PS2HOST_TESTS_BUILT_IN                             // (these two start this program again)
    SaveFilesAreSharedByPrograms(program);
#endif
    DamagedFilesAreRefused(Check);
    ArithmeticIsAsRecorded();
#if !PS2HOST_TESTS_BUILT_IN
    {
        std::string line = "\"" + program + "\" --worker-fails";
#ifdef _WIN32
        line = "\"" + line + "\"";                      // cmd takes the outer pair off
#endif
        Check(std::system(line.c_str()) == 0, "an error on the drawing worker reaches the main thread");
    }
#endif
#if !PS2HOST_NATIVE_ONLY
    VuLanesAreTheModel();
    VuCompiledIsTheInterpreter();
    VuFastIsTheExactButFlags();
    VuTimingIsVisible();
    VuFlagsOfAResultIntoVf0();
    VuMaxKeepsADenormal();
#endif
    MmiLanesAreScalar();
#if !PS2HOST_NATIVE_ONLY
    IpuDecodesAndRetriesCleanly();
    IopInstructionsMatchTheR5900();
    SpuDecodesAdpcmAndPlaysAVoice();
    SpuPlaysItsSoundDataInput();
    SpuInputInterruptsAtEachHalf();
    SpuReverbHasNoImage();
    SpuInterpolatesAsTheHardware();
    SpuRoutesCore0ThroughCore1();
#endif
    WorldScaleFollowsTheGpu();
#if !PS2HOST_NATIVE_ONLY
    MixerPlaysAsTheSpu2();
#endif
    EchoHasNoGap();
    MixerTakesTheHostsInputs();
    PartsOfTheMixer();
    PanelOpensUnlessLeftOut();              // (the last: its key stays held)
    std::printf(g_failures ? "host tests: %d failed\n" : "host tests: all passed\n", g_failures);
    return g_failures ? EXIT_FAILURE : EXIT_SUCCESS;
}
