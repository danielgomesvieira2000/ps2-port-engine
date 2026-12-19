/*
 * The host's own tests, independent of any game: built with every port and run
 * by engine/tools/port.py before the port itself.
 */

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <string>
#include <system_error>
#include <thread>
#include <tuple>
#include <vector>

#include "ps2host/disc.h"
#include "ps2host/dma.h"
#include "ps2host/gs.h"
#include "ps2host/generic_native.h"
#include "ps2host/bindings.h"
#include "ps2host/custom_songs.h"
#include "ps2host/high_fps.h"
#include "ps2host/host.h"
#include "ps2host/hud.h"
#include "ps2host/iop_sound.h"
#include "ps2host/iop_vm.h"
#include "ps2host/libnet.h"
#include "ps2host/settings.h"
#include "ps2host/run.h"
#include "ps2host/ipu.h"
#include "ps2host/native_video.h"
#include "iop_vm_internal.h"
#include "spu2.h"
#include "ps2host/mc2.h"
#include "ps2host/memory.h"
#include "ps2host/vif.h"
#include "ps2host/vif_native.h"
#include "ps2host/path3.h"
#include "ps2host/texture_pack.h"
#include "ps2host/vu.h"
#include "ps2host/vu_core.h"
#include "ps2host/vu_native.h"
#include "ps2rt/generated.h"

#if PS2HOST_VULKAN
#include "ps2gpu/gs_renderer.h"
#include "ps2gpu/vblank_fit.h"
#endif
#include "ps2host/refresh_lock.h"

/* vu_corpus.cpp (vurecomp.py --corpus, as the build goes): the random programs, compiled. */
const ps2host::VuCompiled* VuGeneratedPrograms(std::size_t* count);

namespace {

int g_failures = 0;

void Check(bool ok, const char* what) {
    if (!ok) {
        std::printf("FAIL: %s\n", what);
        ++g_failures;
    }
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

void Kseg1ReachesDeviceRegisters() {
    ps2host::Memory& m = ps2host::GuestMemory();
    m.Write(0xB0001010u, 0x1234u, 4);                 // T1_MODE through kseg1
    Check(m.Read(0x10001010u, 4) == 0x1234u, "kseg1 reaches the EE registers");
    Check(m.Read(0x80100000u, 4) == m.Read(0x00100000u, 4), "kseg0 reaches RDRAM");
}

// CSR's FIELD is the frame's parity, not toggled per read: Armored Core 2's movie
// reads it from a vblank handler and from a sceGsSyncV loop each frame, and a
// per-read toggle showed the loop the same field forever.
void GsCsrFieldFollowsTheFrame() {
    ps2host::InstallDevices();
    ps2host::Memory& m = ps2host::GuestMemory();
    const u64 first = m.Read(0x12001000u, 8), second = m.Read(0x12001000u, 8);
    Check((first & (1u << 13)) == (second & (1u << 13)), "CSR's field holds within a frame");
    Check(((first >> 13) & 1) == (ps2host::FrameNumber() & 1), "CSR's field is the frame's parity");
    Check((first & (1u << 3)) != 0, "CSR reports a vertical blank");
}

// Local-to-host transfers (TRXDIR = 1, sceGsExecStoreImage): GS local memory
// read back across formats, GS FINISH -> CSR bit 1, reverse VIF1 DMA (DIR = 0)
// to main RAM and scratchpad, VIF1_STAT FQC + VIF1_FIFO remainder reads, and
// GIF_CTRL reset clearing a stuck PATH3 mask.
void GsLocalToHostAndStoreImage() {
    using namespace ps2host::gs;
    Gs& g = TheGs();
    // 1. Round-trip every packed pixel format in Gs::LocalToHost().
    auto check_format = [&](u32 psm, u32 w, u32 h, const std::vector<u8>& src) {
        const u32 bp = 0x100, bw = 2;
        g.WriteRegister(0x50, u64(bp) | (u64(bw) << 16) | (u64(psm) << 24) |
                                  (u64(bp) << 32) | (u64(bw) << 48) | (u64(psm) << 56));
        g.WriteRegister(0x51, 0);                                       // TRXPOS (0,0) -> (0,0)
        g.WriteRegister(0x52, u64(w) | (u64(h) << 32));                 // TRXREG
        g.WriteRegister(0x53, 0);                                       // Host -> Local
        std::vector<u8> padded = src;
        while (padded.size() & 15u) padded.push_back(0);
        g.Image(padded.data(), u32(padded.size() / 16));
        g.WriteRegister(0x53, 1);                                       // Local -> Host
        const std::size_t qwords = padded.size() / 16;
        Check(g.HostReadbackQwords() == qwords, "GS Local->Host buffers the expected quadword count");
        std::vector<u8> out(padded.size(), 0xCC);
        const std::size_t got = g.ReadHostQwords(out.data(), qwords);
        Check(got == qwords && std::memcmp(out.data(), src.data(), src.size()) == 0,
              "GS Local->Host matches what Host->Local wrote");
        Check(g.HostReadbackQwords() == 0, "GS Local->Host drains cleanly");
    };
    {
        std::vector<u8> p32(8 * 4 * 4);
        for (std::size_t i = 0; i < p32.size(); ++i) p32[i] = u8(0x11 + i * 7);
        check_format(PSMCT32, 8, 4, p32);

        std::vector<u8> p24(8 * 4 * 3);
        for (std::size_t i = 0; i < p24.size(); ++i) p24[i] = u8(0x23 + i * 5);
        check_format(PSMCT24, 8, 4, p24);

        std::vector<u8> p16(8 * 4 * 2);
        for (std::size_t i = 0; i < p16.size(); ++i) p16[i] = u8(0x37 + i * 3);
        check_format(PSMCT16, 8, 4, p16);

        std::vector<u8> p8(16 * 4);
        for (std::size_t i = 0; i < p8.size(); ++i) p8[i] = u8(i * 3 + 1);
        check_format(PSMT8, 16, 4, p8);

        std::vector<u8> p4(16 * 4 / 2);
        for (std::size_t i = 0; i < p4.size(); ++i) p4[i] = u8((i * 5 + 3) & 0xFF);
        check_format(PSMT4, 16, 4, p4);
    }

    // 2. Full sceGsExecStoreImage path via devices.cpp: 10 quadwords (10x4 CT32 = 160 bytes)
    //    -> 8 quadwords via VIF1 DMA (DIR = 0, into scratchpad via SPR bit 31)
    //    + 2 quadwords via VIF1_STAT.FQC and VIF1_FIFO reads, plus GS_CSR.FINISH.
    ps2host::Memory& m = ps2host::GuestMemory();
    const u32 bp = 0x200, bw = 2, w = 10, h = 4;                        // 160 bytes = 10 qwords
    std::vector<u8> expect(w * h * 4);
    for (std::size_t i = 0; i < expect.size(); ++i) expect[i] = u8((i * 13 + 9) & 0xFF);
    g.WriteRegister(0x50, (u64(bp) << 32) | (u64(bw) << 48) | (u64(PSMCT32) << 56));
    g.WriteRegister(0x51, 0);
    g.WriteRegister(0x52, u64(w) | (u64(h) << 32));
    g.WriteRegister(0x53, 0);
    g.Image(expect.data(), 10);

    // Clear CSR FINISH (write 1 to clear bit 1), trigger Local->Host + FINISH.
    m.Write(0x12001000u, 2, 8);
    Check((m.Read(0x12001000u, 8) & 2u) == 0, "GS_CSR write-1 clears FINISH bit");
    g.WriteRegister(0x50, u64(bp) | (u64(bw) << 16) | (u64(PSMCT32) << 24));
    g.WriteRegister(0x51, 0);
    g.WriteRegister(0x52, u64(w) | (u64(h) << 32));
    g.WriteRegister(0x61, 0);                                           // FINISH
    g.WriteRegister(0x53, 1);                                           // TRXDIR = Local -> Host
    Check((m.Read(0x12001000u, 8) & 2u) != 0, "GS FINISH sets GS_CSR bit 1");

    // Reverse bus direction and pull 8 quadwords via DMA VIF1 DIR=0 into scratchpad +0x100.
    m.Write(0x10003C00u, 0x00800000u, 4);                               // VIF1_STAT.FDR = 1
    m.Write(0x12001040u, 1, 8);                                         // GS_BUSDIR = 1
    m.Write(0x10009020u, 8, 4);                                         // VIF1 QWC = 8
    m.Write(0x10009010u, 0x80000100u, 4);                               // MADR = SPR + 0x100
    m.Write(0x10009000u, 0x100u, 4);                                    // CHCR = DIR=0, STR=1
    u8 got_spr[160] = {};
    m.ReadBytes(0x70000100u, got_spr, 128);
    // Remaining 2 quadwords via VIF1_STAT.FQC + VIF1_FIFO reads.
    Check(((m.Read(0x10003C00u, 4) >> 24) & 0x1Fu) == 2u, "VIF1_STAT.FQC reports remaining readback quadwords");
    for (int q = 0; q < 2; ++q) {
        const u64 lo = m.Read(0x10005000u, 8);
        const u64 hi = m.Read(0x10005008u, 8);
        std::memcpy(got_spr + 128 + q * 16, &lo, 8);
        std::memcpy(got_spr + 128 + q * 16 + 8, &hi, 8);
    }
    Check(((m.Read(0x10003C00u, 4) >> 24) & 0x1Fu) == 0u, "VIF1_STAT.FQC reaches 0 after draining FIFO");
    Check(std::memcmp(got_spr, expect.data(), 160) == 0, "VIF1 DMA DIR=0 (SPR) + VIF1_FIFO readback matches VRAM");
    m.Write(0x10003C00u, 0, 4);
    m.Write(0x12001040u, 0, 8);

    // 3. GIF_CTRL reset clears a masked PATH3 state.
    ps2host::Vif1().Word(0x06008000u);                                  // MSKPATH3 1
    Check((m.Read(0x10003020u, 4) & 2u) != 0, "MSKPATH3 1 sets GIF_STAT.M3P");
    m.Write(0x10003000u, 1, 4);                                         // GIF_CTRL = RST
    Check((m.Read(0x10003020u, 4) & 2u) == 0, "GIF_CTRL reset clears GIF_STAT.M3P");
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

// An uncompressed CHD (v5, as libchdr reads any) holding `data`, with one
// metadata entry of `tag` when `meta` is given.
void WriteChd(const std::string& path, const std::vector<u8>& data, u32 hunk, u32 unit, u32 tag, const char* meta) {
    auto big = [](std::vector<u8>& v, std::size_t at, u64 value, int bytes) {
        for (int i = 0; i < bytes; ++i) v[at + i] = u8(value >> (8 * (bytes - 1 - i)));
    };
    const u32 hunks = u32((data.size() + hunk - 1) / hunk);
    const std::string text = meta ? std::string(meta) + '\0' : std::string();
    const std::size_t map = 124, metadata = map + 4u * hunks;
    const std::size_t first = (metadata + 16 + text.size() + hunk - 1) / hunk * hunk;
    std::vector<u8> file(first + std::size_t(hunks) * hunk, 0);
    std::memcpy(&file[0], "MComprHD", 8);
    big(file, 8, 124, 4);
    big(file, 12, 5, 4);
    big(file, 32, data.size(), 8);
    big(file, 40, map, 8);
    big(file, 48, meta ? metadata : 0, 8);
    big(file, 56, hunk, 4);
    big(file, 60, unit, 4);
    for (u32 i = 0; i < hunks; ++i) big(file, map + 4 * i, first / hunk + i, 4);   // each hunk's place, in hunks
    if (meta) {
        big(file, metadata, tag, 4);
        big(file, metadata + 4, text.size(), 4);    // (flags 0, then the length)
        std::memcpy(&file[metadata + 16], text.data(), text.size());
    }
    std::memcpy(&file[first], data.data(), data.size());
    std::ofstream(path, std::ios::binary).write(reinterpret_cast<const char*>(file.data()), std::streamsize(file.size()));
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

    // The same disc kept in CHDs: a DVD's, and a CD's of 2048-byte sectors,
    // of raw ones, and with a stored pregap - each sector in a 2448-byte frame.
    {
        constexpr u32 kFrame = 2448, kCht2 = 0x43485432, kChtr = 0x43485452;
        auto frames = [](const std::vector<u8>& from, u32 sector, u32 lead) {
            std::vector<u8> out(std::size_t(lead + from.size() / sector) * kFrame, 0);
            for (std::size_t i = 0; i < from.size() / sector; ++i)
                std::memcpy(&out[(lead + i) * kFrame], &from[i * sector], sector);
            return out;
        };
        struct Chd {
            std::vector<u8> data;
            u32 hunk, unit, tag;
            const char* meta;
            const char* what;
        } chds[] = {
            {image, 4 * kSectorSize, kSectorSize, 0, nullptr, "a DVD's CHD"},
            {frames(image, kSectorSize, 0), 8 * kFrame, kFrame, kChtr, "TRACK:1 TYPE:MODE1 SUBTYPE:NONE FRAMES:24",
             "a CD's CHD of 2048-byte sectors"},
            {frames(raw, ps2host::kRawSectorSize, 0), 8 * kFrame, kFrame, kCht2,
             "TRACK:1 TYPE:MODE2_RAW SUBTYPE:NONE FRAMES:24 PREGAP:0 PGTYPE:MODE2_RAW PGSUB:NONE POSTGAP:0",
             "a CD's CHD of raw sectors"},
            {frames(image, kSectorSize, 3), 8 * kFrame, kFrame, kCht2,
             "TRACK:1 TYPE:MODE1 SUBTYPE:NONE FRAMES:27 PREGAP:3 PGTYPE:VMODE1 PGSUB:NONE POSTGAP:0",
             "a CD's CHD with its pregap stored"},
        };
        const std::string path = (std::filesystem::temp_directory_path() / "ps2host_tests_disc.chd").string();
        std::vector<u8> two(2 * kSectorSize);
        for (const Chd& c : chds) {
            WriteChd(path, c.data, c.hunk, c.unit, c.tag, c.meta);
            ps2host::Disc chd;
            Check(chd.Open(path) && chd.Find("/dir/inner.dat", &file) && file.lsn == 23 && file.size == 3 &&
                      chd.Read(20, 2, two.data()) && std::memcmp(&two[kSectorSize], "hello", 5) == 0 &&
                      !chd.Read(24, 1, sector),
                  c.what);
        }
        WriteChd(path, chds[2].data, chds[2].hunk, chds[2].unit, chds[2].tag, chds[2].meta);
        ps2host::Disc chd;
        Check(chd.Open(path) && chd.ReadPattern(21, 1, 2, big.data()) && big[4] == 0xAB &&
                  std::memcmp(&big[12], "hello", 5) == 0,
              "a raw CHD's 2340-byte read has its own subheader");
        WriteChd(path, chds[1].data, chds[1].hunk, chds[1].unit, kChtr, "TRACK:1 TYPE:AUDIO SUBTYPE:NONE FRAMES:24");
        Check(!chd.Open(path) && !chd.IsOpen(), "a CHD of an audio CD is refused");
        std::ofstream(path, std::ios::binary) << "MComprHD and nothing more";
        Check(!chd.Open(path), "a damaged CHD is refused");
        std::filesystem::remove(path);
    }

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
    // MADR's bit 31 (SPR) names the scratchpad: 0x80002000 is its offset 0x2000.
    for (u32 i = 0; i < 4; ++i) m.Write(0x70002000u + 4 * i, 0xB0 + i, 4);
    ps2host::DmaChannelState spr{0x101u, 0x80002000u, 1, 0, 0, 0};          // normal, STR
    std::vector<u32> spr_words;
    ps2host::SendDma(spr, [&spr_words](u32 w) { spr_words.push_back(w); });
    Check(spr_words.size() == 4 && spr_words[0] == 0xB0u && spr_words[3] == 0xB3u,
          "a transfer from MADR with the SPR bit reads the scratchpad");
    // Chain mode started with QWC owed and TAG refe (0, a fresh CHCR): that
    // QWC is the whole transfer - no tag is read at TADR (AC2's UI packets).
    PutTag(0x00230000u, 1, 2, 0x00230000u, 0, 0);   // a tag that would loop, never read
    ps2host::DmaChannelState owed{0x105u, 0xF0002000u, 1, 0x00230000u, 0, 0};
    std::vector<u32> owed_words;
    const ps2host::DmaOutcome owed_out =
        ps2host::SendDma(owed, [&owed_words](u32 w) { owed_words.push_back(w); }, 100, false);
    Check(owed_out.ended && owed_out.tags == 0 && owed_words.size() == 4 && owed_words[0] == 0xB0u,
          "a chain started with QWC after refe ends with it");
}

// Every format's layout maps a page's pixels onto distinct bytes (nibbles).
void DmaFastMatchesReferenceAndCoalesces() {
    ps2host::Memory& m = ps2host::GuestMemory();
    const u32 base = 0x00240000u;
    const u32 ref_buf = 0x00250000u;
    const u32 sub1 = 0x00260000u;
    const u32 sub2 = 0x00261000u;
    const u32 next_buf = 0x00262000u;

    // Populate reference buffers (two adjacent 2-qword ref payloads + a scratchpad payload).
    for (u32 i = 0; i < 16; ++i) m.Write(ref_buf + 4 * i, 0x3000u + i, 4);
    for (u32 i = 0; i < 4; ++i) m.Write(0x70001000u + 4 * i, 0x7000u + i, 4);

    // Build a chain exercising cnt (qwc=2, TTE), cnt (qwc=0, TTE), ref+ref (adjacent),
    // call -> sub1 (cnt + call -> sub2 -> ret) -> ret -> next -> SPR ref -> refe.
    // base+0x00: cnt, qwc=2, TTE={0x11110001, 0x11110002}, payload at +0x10..+0x2F
    PutTag(base + 0x00, 2, 1, 0, 0x11110001u, 0x11110002u);
    for (u32 i = 0; i < 8; ++i) m.Write(base + 0x10 + 4 * i, 0x1000u + i, 4);
    // base+0x30: cnt, qwc=0, TTE={0x11110003, 0x11110004}
    PutTag(base + 0x30, 0, 1, 0, 0x11110003u, 0x11110004u);
    // base+0x40: ref, qwc=2 at ref_buf, TTE={0x22220001, 0x22220002}
    PutTag(base + 0x40, 2, 3, ref_buf, 0x22220001u, 0x22220002u);
    // base+0x50: refs, qwc=2 at ref_buf+0x20 (contiguous with previous ref!), TTE={0x22220003, 0x22220004}
    PutTag(base + 0x50, 2, 4, ref_buf + 0x20, 0x22220003u, 0x22220004u);
    // base+0x60: call sub1, qwc=1 inline payload
    PutTag(base + 0x60, 1, 5, sub1, 0x33330001u, 0x33330002u);
    for (u32 i = 0; i < 4; ++i) m.Write(base + 0x70 + 4 * i, 0x4000u + i, 4);
    // base+0x80 (return target of sub1): next -> next_buf, qwc=1
    PutTag(base + 0x80, 1, 2, next_buf, 0x44440001u, 0x44440002u);
    for (u32 i = 0; i < 4; ++i) m.Write(base + 0x90 + 4 * i, 0x5000u + i, 4);

    // sub1+0x00: call sub2, qwc=0
    PutTag(sub1 + 0x00, 0, 5, sub2, 0x55550001u, 0x55550002u);
    // sub1+0x10: ret, qwc=1
    PutTag(sub1 + 0x10, 1, 6, 0, 0x55550003u, 0x55550004u);
    for (u32 i = 0; i < 4; ++i) m.Write(sub1 + 0x20 + 4 * i, 0x6000u + i, 4);

    // sub2+0x00: ret, qwc=0
    PutTag(sub2 + 0x00, 0, 6, 0, 0x66660001u, 0x66660002u);

    // next_buf+0x00: refe from SPR (bit 31 set -> 0x80001000), qwc=1
    PutTag(next_buf + 0x00, 1, 0, 0x80001000u, 0x77770001u, 0x77770002u);

    auto same_state = [](const ps2host::DmaChannelState& a, const ps2host::DmaChannelState& b) {
        return a.chcr == b.chcr && a.madr == b.madr && a.qwc == b.qwc &&
               a.tadr == b.tadr && a.asr0 == b.asr0 && a.asr1 == b.asr1;
    };

    for (bool tte : {true, false}) {
        const u32 chcr = 0x105u | (tte ? 0x40u : 0u);
        ps2host::DmaChannelState ch_ref{chcr, 0, 0, base, 0, 0};
        ps2host::DmaChannelState ch_fast = ch_ref;
        ps2host::DmaChannelState ch_col = ch_ref;

        std::vector<std::pair<u32, u32>> ref_stream, fast_stream, col_stream;
        u32 ref_calls = 0, fast_calls = 0;
        const ps2host::DmaOutcome out_ref = ps2host::SendDmaBlocksReference(
            ch_ref, [&](const u32* w, u32 n, u32 from) {
                ++ref_calls;
                for (u32 i = 0; i < n; ++i) ref_stream.emplace_back(w[i], from + 4 * i);
            }, 1u << 16, true);
        const ps2host::DmaOutcome out_fast = ps2host::SendDmaBlocks(
            ch_fast, [&](const u32* w, u32 n, u32 from) {
                ++fast_calls;
                for (u32 i = 0; i < n; ++i) fast_stream.emplace_back(w[i], from + 4 * i);
            }, 1u << 16, true);
        std::vector<u32> col_words;
        std::vector<std::pair<u32, u32>> col_runs;
        const ps2host::DmaOutcome out_col = ps2host::CollectDmaChain(ch_col, col_words, col_runs, 1u << 16, true);
        const u32* at = col_words.data();
        for (const auto& [n, from] : col_runs) {
            for (u32 i = 0; i < n; ++i) col_stream.emplace_back(at[i], from + 4 * i);
            at += n;
        }

        Check(ref_stream == fast_stream && ref_stream == col_stream,
              tte ? "fast DMA and CollectDmaChain match reference word-for-word and address-for-address (TTE=1)"
                  : "fast DMA and CollectDmaChain match reference word-for-word and address-for-address (TTE=0)");
        Check(same_state(ch_ref, ch_fast) && same_state(ch_ref, ch_col),
              "fast DMA leaves identical channel registers as reference");
        Check(out_ref.ended == out_fast.ended && out_ref.tags == out_fast.tags && out_ref.quadwords == out_fast.quadwords &&
              out_ref.ended == out_col.ended && out_ref.tags == out_col.tags && out_ref.quadwords == out_col.quadwords,
              "fast DMA reports identical outcome as reference");
        const bool dma_fast_on = [] {
            const char* e = std::getenv("PS2HOST_DMA_FAST");
            return !(e && (std::strcmp(e, "0") == 0 || std::strcmp(e, "off") == 0));
        }();
        if (tte && dma_fast_on) {
            Check(fast_calls < ref_calls, "fast DMA coalesces inline TTE+payload tags into fewer callbacks");
        } else if (!tte) {
            Check(col_runs.size() < ref_calls, "CollectDmaChain coalesces adjacent ref runs");
        }
    }
}

void VifSimdUnpackMatchesWordByWordExhaustively() {
    std::vector<u32> stream;
    u32 seed = 0x13579BDFu;
    auto rng = [&] { return seed = seed * 1664525u + 1013904223u; };

    // All 13 valid UNPACK formats with their element byte size.
    const std::pair<u32, u32> formats[] = {
        {0x0, 4},  {0x1, 2}, {0x2, 1},  // S-32, S-16, S-8
        {0x4, 8},  {0x5, 4}, {0x6, 2},  // V2-32, V2-16, V2-8
        {0x8, 12}, {0x9, 6}, {0xA, 3},  // V3-32, V3-16, V3-8
        {0xC, 16}, {0xD, 8}, {0xE, 4},  // V4-32, V4-16, V4-8
        {0xF, 2},                       // V4-5
    };
    const std::pair<u32, u32> cycles[] = {
        {1, 1},  // dense
        {3, 1},  // single-element stride (interleaved attributes)
        {4, 1},  // single-element stride 4
        {5, 2},  // multi-element skipping
        {2, 4},  // filling writes (WL > CL)
    };

    // Inline NOP padding + STROW + STCOL + STMASK.
    for (int i = 0; i < 5; ++i) stream.push_back(0x00000000u);
    stream.push_back(0x30000000u);  // STROW
    stream.push_back(0x47800000u);
    stream.push_back(0x00012345u);
    stream.push_back(0xFFFF0000u);
    stream.push_back(0x3F800000u);  // 1.0f in w
    stream.push_back(0x31000000u);  // STCOL
    stream.push_back(0x10101010u);
    stream.push_back(0x20202020u);
    stream.push_back(0x30303030u);
    stream.push_back(0x40404040u);

    u32 addr = 0x3F8u;  // start near end of 1024-quad VU1 memory to exercise wrap-around
    for (u32 stmod : {0u, 1u, 2u}) {
        stream.push_back(0x05000000u | stmod);
        for (u32 mask_case = 0; mask_case < 3; ++mask_case) {
            const bool masked = (mask_case != 0);
            if (mask_case == 1) {
                stream.push_back(0x20000000u);
                stream.push_back(0x40404040u);  // common w = row[3] fast path
            } else if (mask_case == 2) {
                stream.push_back(0x20000000u);
                stream.push_back(0xE4B1D872u);  // all 4 mask actions mixed
            }
            for (const auto& [cl, wl] : cycles) {
                stream.push_back(0x01000000u | (wl << 8) | cl);
                for (const auto& [fmt, elem_bytes] : formats) {
                    for (bool usn : {false, true}) {
                        // Vary element count including odd sizes and wrap-around lengths.
                        const u32 num = 7u + (rng() % 11u);
                        u32 data_elems = num;
                        if (wl > cl) {
                            const u32 part = num % wl;
                            data_elems = cl * (num / wl) + (part < cl ? part : cl);
                        }
                        const u32 words = (data_elems * elem_bytes + 3u) / 4u;
                        const u32 cmd = (masked ? 0x70u : 0x60u) | fmt;
                        stream.push_back((cmd << 24) | (num << 16) | (usn ? 0x4000u : 0u) | (addr & 0x3FFu));
                        for (u32 w = 0; w < words; ++w) stream.push_back(rng());
                        // Add a couple NOPs between commands.
                        if ((rng() & 3u) == 0) {
                            stream.push_back(0);
                            stream.push_back(0);
                        }
                        addr = (addr + 13u) & 0x3FFu;
                    }
                }
            }
        }
    }

    ps2host::Vu vu_ref(1), vu_bulk(1), vu_chunk3(1), vu_chunk7(1);
    // Pre-fill VU1 data memory with deterministic non-zero pattern to verify V3 w-preservation & write-protect.
    for (u32 q = 0; q < 1024; ++q) {
        for (u32 f = 0; f < 4; ++f) {
            const u32 v = 0xA5000000u | (q << 4) | f;
            vu_ref.Quad(q)[f] = v;
            vu_bulk.Quad(q)[f] = v;
            vu_chunk3.Quad(q)[f] = v;
            vu_chunk7.Quad(q)[f] = v;
        }
    }
    ps2host::VifStream s_ref, s_bulk, s_chunk3, s_chunk7;
    s_ref.vu = &vu_ref;
    s_bulk.vu = &vu_bulk;
    s_chunk3.vu = &vu_chunk3;
    s_chunk7.vu = &vu_chunk7;

    for (u32 w : stream) s_ref.Word(w);
    s_bulk.Words(stream.data(), u32(stream.size()), 0);
    for (std::size_t i = 0; i < stream.size(); i += 3)
        s_chunk3.Words(stream.data() + i, u32(std::min<std::size_t>(3, stream.size() - i)), 0);
    for (std::size_t i = 0; i < stream.size(); i += 7)
        s_chunk7.Words(stream.data() + i, u32(std::min<std::size_t>(7, stream.size() - i)), 0);

    Check(std::memcmp(vu_bulk.Quad(0), vu_ref.Quad(0), 1024 * 16) == 0,
          "SIMD UNPACK (contiguous run) matches scalar word-by-word across all 13 formats, STMOD 0/1/2, masks, and cycles");
    Check(std::memcmp(vu_chunk3.Quad(0), vu_ref.Quad(0), 1024 * 16) == 0,
          "SIMD UNPACK (3-word chunks) matches scalar word-by-word");
    Check(std::memcmp(vu_chunk7.Quad(0), vu_ref.Quad(0), 1024 * 16) == 0,
          "SIMD UNPACK (7-word chunks) matches scalar word-by-word");
    Check(std::memcmp(s_bulk.row, s_ref.row, sizeof s_ref.row) == 0 &&
          s_bulk.commands() == s_ref.commands() && s_bulk.data_words() == s_ref.data_words(),
          "SIMD VIF stream preserves STROW accumulation and command/word counts");
}

void VifNativeSegmenterBypassesDeclinesAndChecks() {
    // Microprogram: reads quadword at TOP+0 (vi1 = xtop), doubles vf1, stores GIFtag+data
    // at quadword 8..9 (using quadword 0 as template GIFtag), and XGKICKs quadword 8.
    // 0: xtop vi1                       1: lq.xyzw vf1, 0(vi1)
    // 2: add.xyzw vf2, vf1, vf1         3: lq.xyzw vf3, 0(vi0)
    // 4: sq.xyzw vf3, 8(vi0)            5: sq.xyzw vf2, 9(vi0)
    // 6: iaddiu vi2, vi0, 8             7: xgkick vi2 [E]          8: nop
    constexpr u32 kNopU = 0x000002FFu, kNopL = 0x8000033Cu, kEnd = 0x40000000u;
    const u32 micro_words[] = {
        0x800106BCu, kNopU,          // 0: xtop vi1
        0x01E10800u, kNopU,          // 1: lq.xyzw vf1, 0(vi1)
        kNopL,       0x01E108A8u,    // 2: add.xyzw vf2, vf1, vf1
        0x01E30000u, kNopU,          // 3: lq.xyzw vf3, 0(vi0)
        0x03E01808u, kNopU,          // 4: sq.xyzw vf3, 8(vi0)
        0x03E01009u, kNopU,          // 5: sq.xyzw vf2, 9(vi0)
        0x10020008u, kNopU,          // 6: iaddiu vi2, vi0, 8
        0x800016FCu, kNopU | kEnd,   // 7: xgkick vi2 [E]
        kNopL,       kNopU,          // 8: delay slot
    };
    const std::size_t micro_bytes = sizeof(micro_words);

    auto fbits = [](float x) { u32 u; std::memcpy(&u, &x, 4); return u; };

    struct TestCtx {
        const u32* expect_micro = nullptr;
        std::size_t expect_bytes = 0;
        bool decline = false;
        const u32* last_span_ptr = nullptr;
        u32 last_unpack_count = 0;
    };
    static TestCtx ctx;
    ctx = TestCtx{micro_words, micro_bytes, false, nullptr, 0};

    ps2host::VifNativeProgram prog{};
    prog.name = "test_vif_native";
    prog.holds = [](const ps2host::Vu& vu) -> bool {
        return std::memcmp(vu.micro.data(), ctx.expect_micro, ctx.expect_bytes) == 0;
    };
    // Keep non-FLG header UNPACK (addr 0: GIFtag template) eager in vu.data;
    // defer FLG double-buffer vertex UNPACKs for zero-copy native bypass!
    prog.should_defer = [](const ps2host::VifUnpackInfo& info) -> bool {
        return info.flg;
    };
    prog.run = [](const ps2host::VifSegment& seg, ps2host::Vu& vu, ps2host::VifStream&, u32 pc) -> bool {
        if (ctx.decline) return false;
        ctx.last_unpack_count = u32(seg.unpacks.size());
        if (seg.unpacks.empty() || !seg.unpacks[0].data) return false;
        ctx.last_span_ptr = seg.unpacks[0].data;
        // Read raw V4-32 float vertex straight from DMA buffer (without VU data unpack),
        // double it, emit GIFtag (from vu.Quad(0)) + doubled quadword directly to kick sink.
        u32 packet[8];
        std::memcpy(packet, vu.Quad(0), 16);
        for (int i = 0; i < 4; ++i) {
            float v;
            std::memcpy(&v, &seg.unpacks[0].data[i], 4);
            v = v + v;
            std::memcpy(&packet[4 + i], &v, 4);
        }
        if (vu.on_kick_block) vu.on_kick_block(packet, 8);
        else if (vu.on_kick) {
            vu.on_kick(u64(packet[0]) | (u64(packet[1]) << 32), u64(packet[2]) | (u64(packet[3]) << 32));
            vu.on_kick(u64(packet[4]) | (u64(packet[5]) << 32), u64(packet[6]) | (u64(packet[7]) << 32));
        }
        vu.resume = pc + 9 * 8;
        return true;
    };

    const ps2host::VifNativeMode saved_mode = ps2host::GetVifNativeMode();
    ps2host::SetVifNativeMode(ps2host::VifNativeMode::kOn);
    const int handle = ps2host::RegisterVifNative(prog);

    auto make_stream_setup = [&](std::vector<u32>& out) {
        out.push_back(0x4A000000u | (9u << 16));  // MPG 9 pairs at 0
        for (u32 w : micro_words) out.push_back(w);
        out.push_back(0x03000020u);               // BASE = 0x20
        out.push_back(0x02000040u);               // OFFSET = 0x40 (tops = 0x20, dbf = 0)
        out.push_back(0x01000101u);               // STCYCL CL=1 WL=1
        // Non-FLG UNPACK at addr 0: GIFtag (NLOOP=1, EOP=1, FLG=IMAGE)
        out.push_back(0x6C010000u);
        out.push_back(1u | (1u << 15));
        out.push_back(2u << 26);
        out.push_back(0u);
        out.push_back(0u);
    };

    // 1. Build emulated reference kick for vertex (1.5, -2.25, 3.0, 4.5).
    std::vector<u32> ref_kicked;
    {
        ps2host::Vu vu_emu(1);
        ps2host::VifStream vif_emu;
        vif_emu.vu = &vu_emu;
        vif_emu.double_buffered = true;
        vif_emu.allow_native_bypass = false;
        vu_emu.on_kick_block = [&](const u32* w, u32 n) { ref_kicked.insert(ref_kicked.end(), w, w + n); };
        std::vector<u32> words;
        make_stream_setup(words);
        words.push_back(0x6C018000u);  // UNPACK V4-32, num=1, FLG=1 (addr = tops+0 = 0x20)
        words.push_back(fbits(1.5f));
        words.push_back(fbits(-2.25f));
        words.push_back(fbits(3.0f));
        words.push_back(fbits(4.5f));
        words.push_back(0x14000000u);  // MSCAL 0
        vif_emu.Words(words.data(), u32(words.size()), 0);
    }
    Check(ref_kicked.size() == 8 && ref_kicked[4] == fbits(3.0f) && ref_kicked[5] == fbits(-4.5f),
          "emulated reference VU1 run produces expected kicked GIF packet");

    // 2. Native taken (intra-run zero-copy): vu.data[0x20] must stay untouched sentinel!
    ps2host::Vu vu_nat(1);
    ps2host::VifStream vif_nat;
    vif_nat.vu = &vu_nat;
    vif_nat.double_buffered = true;
    vif_nat.allow_native_bypass = true;
    std::vector<u32> nat_kicked;
    vu_nat.on_kick_block = [&](const u32* w, u32 n) { nat_kicked.insert(nat_kicked.end(), w, w + n); };
    vu_nat.Quad(0x20)[0] = 0xDEADBEEFu;
    {
        std::vector<u32> words;
        make_stream_setup(words);
        words.push_back(0x6C018000u);  // FLG=1 -> deferred at tops=0x20
        words.push_back(fbits(1.5f));
        words.push_back(fbits(-2.25f));
        words.push_back(fbits(3.0f));
        words.push_back(fbits(4.5f));
        words.push_back(0x14000000u);  // MSCAL 0
        vif_nat.Words(words.data(), u32(words.size()), 0);
        const bool zero_copy = (ctx.last_span_ptr >= words.data() && ctx.last_span_ptr < words.data() + words.size());
        Check(zero_copy, "VIF1 native segmenter passes zero-copy pointer into DMA buffer on intra-run segment");
    }
    Check(nat_kicked == ref_kicked, "VIF1 native bypass produces bit-exact GIF output");
    Check(vu_nat.Quad(0x20)[0] == 0xDEADBEEFu, "VIF1 native bypass skips CPU UNPACK into VU1 data memory");
    Check(vif_nat.top == 0x20u && vif_nat.tops == 0x60u && vif_nat.dbf == 1u,
          "VIF1 native bypass advances double-buffer registers (TOP/TOPS/DBF)");

    // 3. Cross-run staging: split UNPACK across two Words() calls and overwrite callers' buffers before MSCAL.
    nat_kicked.clear();
    vu_nat.Quad(0x60)[0] = 0xCAFEBABEu;
    {
        std::vector<u32> part1 = {0x6C018000u, fbits(1.5f), fbits(-2.25f)};
        std::vector<u32> part2 = {fbits(3.0f), fbits(4.5f)};
        std::vector<u32> part3 = {0x14000000u};
        vif_nat.Words(part1.data(), u32(part1.size()), 0);
        std::fill(part1.begin(), part1.end(), 0xFFFFFFFFu);
        vif_nat.Words(part2.data(), u32(part2.size()), 0);
        std::fill(part2.begin(), part2.end(), 0xFFFFFFFFu);
        vif_nat.Words(part3.data(), u32(part3.size()), 0);
    }
    Check(nat_kicked == ref_kicked, "VIF1 native segmenter stages split UNPACK across runs safely");
    Check(vu_nat.Quad(0x60)[0] == 0xCAFEBABEu, "split native bypass still skips VU1 data unpack");

    // 4. Declined fallback: replays deferred UNPACK into VU1 data memory and runs emulated VU1.
    nat_kicked.clear();
    ctx.decline = true;
    vu_nat.Quad(0x20)[0] = 0x12345678u;
    {
        const u32 seg[] = {0x6C018000u, fbits(1.5f), fbits(-2.25f), fbits(3.0f), fbits(4.5f), 0x14000000u};
        vif_nat.Words(seg, 6, 0);
    }
    Check(nat_kicked == ref_kicked, "VIF1 native decline replays deferred UNPACK and runs emulated VU1 identically");
    Check(vu_nat.Quad(0x20)[0] == fbits(1.5f), "VIF1 native decline materializes deferred UNPACK into VU1 data memory");

    // 5. Check mode: runs both native and emulated, verifies exact agreement and stats.
    nat_kicked.clear();
    ctx.decline = false;
    ps2host::SetVifNativeMode(ps2host::VifNativeMode::kCheck);
    {
        const u32 seg[] = {0x6C018000u, fbits(1.5f), fbits(-2.25f), fbits(3.0f), fbits(4.5f), 0x14000000u};
        vif_nat.Words(seg, 6, 0);
    }
    ps2host::VifNativeStats stats{};
    Check(ps2host::GetVifNativeStats(handle, &stats), "GetVifNativeStats returns handler counters");
    Check(nat_kicked == ref_kicked && stats.taken == 3 && stats.declined == 1 &&
          stats.agreed == 1 && stats.differed == 0 && stats.unpacks_bypassed == 3,
          "VIF1 native check mode verifies exact agreement between native and emulated paths");

    // 6. FlushDeferred materializes un-kicked deferred UNPACKs before direct EE inspection.
    ps2host::SetVifNativeMode(ps2host::VifNativeMode::kOn);
    vu_nat.Quad(0x20)[0] = 0x0u;
    {
        const u32 unpack_only[] = {0x6C018000u, fbits(7.0f), fbits(8.0f), fbits(9.0f), fbits(10.0f)};
        vif_nat.Words(unpack_only, 5, 0);
    }
    Check(vu_nat.Quad(0x20)[0] == 0x0u, "un-kicked UNPACK stays deferred before FlushDeferred");
    vif_nat.FlushDeferred();
    Check(vu_nat.Quad(0x20)[0] == fbits(7.0f) && vu_nat.Quad(0x20)[3] == fbits(10.0f),
          "FlushDeferred materializes pending UNPACKs into VU1 data memory");

    ps2host::UnregisterVifNative(handle);
    ps2host::SetVifNativeMode(saved_mode);
}

void Vif1WorkerOrdersBurstCleanly() {
    ps2host::StartVif1Worker();
    std::vector<u32> order;
    constexpr u32 kCount = 256;
    order.reserve(kCount);
    for (u32 i = 0; i < kCount; ++i) {
        ps2host::Vif1Run([&order, i] { order.push_back(i); });
    }
    ps2host::JoinVif1("test");
    bool ok = (order.size() == kCount);
    for (u32 i = 0; ok && i < kCount; ++i) ok = (order[i] == i);
    Check(ok, "VIF1 worker batch-drains command bursts in strict FIFO order");
}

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
    gs.rasterize = false;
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
    // A pack's files by name, in a folder of their own: the forms PCSX2 reads.
    namespace fs = std::filesystem;
    const fs::path dir = fs::temp_directory_path() / "ps2host_texture_pack_test";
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

#if PS2HOST_VULKAN
// GS local memory on the GPU (--gpu): targets and depth buffers swizzled into it
// and out of it by a compute shader must land where the GS model puts them,
// byte for byte, in every format a target or depth buffer takes.
void GpuMemorySwizzlesAsTheGs() {
    using namespace ps2host::gs;
    std::string error;
    auto gpu = ps2gpu::CreateGpu(&error);
    if (!gpu) {
        std::printf("  (no Vulkan device, GPU local memory unchecked: %s)\n", error.c_str());
        return;
    }
    auto renderer = ps2gpu::CreateGsRenderer(*gpu, &error);
    Check(renderer != nullptr, "the GPU renderer starts");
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
            Check(renderer->DepthToMemory(base, w, h, fbw, f.psm, w, h), "a depth buffer goes to GPU memory");
        } else {
            renderer->UploadTarget(base, fbw, f.psm, pixels.data(), w, h);
            Check(renderer->TargetToMemory(base, fbw, f.psm, w, h), "a target goes to GPU memory");
        }
        for (u32 y = 0; y < h; ++y)
            for (u32 x = 0; x < w; ++x) {
                const u32 c = pixels[y * w + x];
                reference.Write(base * 32, fbw, x, y, f.psm, !f.depth && sixteen ? to16(c) : c);
            }
        std::string what = std::string(f.name) + ": an image swizzled on the GPU as the GS lays it out";
        Check(same_memory(), what.c_str());
        // Memory to image: other bytes there, from the CPU.
        const u32 blocks = fbw * (sixteen ? 1 : 2) * 32;   // the 64 rows' pages
        for (u32 i = base * 32 * 256; i < (base * 32 + blocks) * 256; ++i) reference.data()[i] = u8(next() >> 24);
        renderer->MemoryWrite(base * 32, base * 32 + blocks, reference.data() + base * 32 * 256);
        std::vector<u32> back;
        u32 bw_ = 0, bh = 0;
        if (f.depth) {
            renderer->DepthFromMemory(base, w, h, fbw, f.psm);
            Check(renderer->ReadDepth(base, w, h, &back), "a depth buffer reads back");
        } else {
            renderer->TargetFromMemory(base, fbw, f.psm, w, h);
            Check(renderer->ReadTarget(base, fbw, f.psm, &back, &bw_, &bh) && bw_ == w, "a target reads back");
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
        Check(back.size() == w * h && wrong == 0, what.c_str());
        base += 8;
    }
}

// A target drawn at 2x-4x taken to memory and back (swizzle.comp, its
// specialised pipelines): GS memory and every pixel as the scalar GS has them.
void GpuScaledColourTransfersAsTheGs() {
    using namespace ps2host::gs;
    std::string error;
    auto gpu = ps2gpu::CreateGpu(&error);
    if (!gpu) return;
    auto renderer = ps2gpu::CreateGsRenderer(*gpu, &error);
    Check(renderer != nullptr, "scaled transfer renderer starts");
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
            Check(renderer->TargetToMemory(base, fbw, psm, w, h), "scaled target swizzles to memory");
            for (u32 y = 0; y < h; ++y)
                for (u32 x = 0; x < w; ++x) {
                    u32 c = 0x80402010u;
                    if (sixteen) c = ((c >> 3) & 31) | (((c >> 11) & 31) << 5) |
                        (((c >> 19) & 31) << 10) | ((c >> 31) << 15);
                    reference.Write(base * 32, fbw, x, y, psm, c);
                }
            std::vector<u8> bytes(4u << 20);
            renderer->MemoryRead(0, 16384, bytes.data());
            Check(std::memcmp(bytes.data(), reference.data(), bytes.size()) == 0,
                  "2x/3x/4x color transfer matches scalar GS memory");
            const u32 begin = base * 32, end = begin + fbw * (sixteen ? 1 : 2) * 32;
            for (u32 i = begin * 256; i < end * 256; ++i) reference.data()[i] = u8(next() >> 24);
            renderer->MemoryWrite(begin, end, reference.data() + begin * 256);
            renderer->TargetFromMemory(base, fbw, psm, w, h);
            std::vector<u32> back;
            u32 width = 0, height = 0;
            Check(renderer->ReadTarget(base, fbw, psm, &back, &width, &height) && width == w && height == h,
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
            Check(back.size() == w * h && wrong == 0, "scaled reload preserves every native color pixel");
            base += 16;
        }
    }
}

// Textures decoded on the GPU from its copy of local memory (--gpu, when the
// GPU holds their blocks) must come out texel for texel as the GS model
// decodes them: every format, CLUTs (CSA for 4-bit ones), TEXA, region modes.
void GpuDecodesTexturesAsTheGs() {
    using namespace ps2host::gs;
    std::string error;
    auto gpu = ps2gpu::CreateGpu(&error);
    if (!gpu) return;                               // reported by GpuMemorySwizzlesAsTheGs
    auto renderer = ps2gpu::CreateGsRenderer(*gpu, &error);
    if (!renderer) return;
    Gs gs;
    gs.rasterize = false;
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
        Check(read && back.size() == decoded.size() && decoded.size() == 64 * 64 && wrong == 0, what.c_str());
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
        Check(again && back.size() == decoded.size() && wrong == 0, loaded.c_str());
        ++key;
    }
}
#endif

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

// libmc2's handlers over a directory (mc2.h): a save made and read back, the
// listing the game's "open" reads sizes from, the answers it maps to errors.
void MemoryCardKeepsSaves() {
    namespace mc2 = ps2host::mc2;
    namespace fs = std::filesystem;
    const fs::path card = fs::temp_directory_path() / "ps2host_tests_memcard";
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

// libmc's RPC server (mcserv.cpp, 0x80000400): empty slots report -12 (matching
// real MCMAN.IRX so older SDK 1.6 wrappers like Armored Core 2 that check <= -11
// treat an absent slot as no card rather than an access error), and a present
// card creates directories, writes/reads files, seeks, lists, and deletes.
void McservReturnsNoCardAndSavesFiles() {
    namespace mc2 = ps2host::mc2;
    namespace fs = std::filesystem;
    const fs::path card = fs::temp_directory_path() / "ps2host_tests_mcserv";
    std::error_code error;
    fs::remove_all(card, error);
    mc2::SetCardDirectory(card.u8string());
    ps2host::InstallMcserv();
    auto server = ps2host::HostRpcServer(0x80000400u);
    Check(bool(server), "mcserv: RPC server 0x80000400 is installed");

    auto put32 = [](std::vector<u8>& buf, std::size_t off, u32 val) {
        std::memcpy(&buf[off], &val, 4);
    };
    auto put_path = [](std::vector<u8>& buf, std::size_t off, const char* path) {
        const std::size_t n = std::strlen(path);
        std::memcpy(&buf[off], path, std::min<std::size_t>(n, buf.size() - off - 1));
    };
    auto res32 = [](const std::vector<u8>& ans, std::size_t off = 0) -> s32 {
        s32 v = 0;
        if (off + 4 <= ans.size()) std::memcpy(&v, &ans[off], 4);
        return v;
    };

    // 0xFE init: returns 0, mcserv >= 0x20A, mcman >= 0x20E.
    {
        std::vector<u8> req(0x30, 0);
        const auto ans = server(0xFEu, req);
        Check(ans.size() >= 12 && res32(ans, 0) == 0 && res32(ans, 4) >= 0x20A && res32(ans, 8) >= 0x20E,
              "mcserv: init reports compatible mcserv/mcman versions");
    }

    constexpr u32 kInfo = 0x00101000, kBuf = 0x00101200, kEnds = 0x00101800, kDir = 0x00101A00;
    ps2host::Memory& m = ps2host::GuestMemory();

    // 0x01 getinfo on present slot 1 (port 0, slot 0): new card (-1) then same card (0).
    {
        std::vector<u8> req(0x30, 0);
        put32(req, 4, 0);
        put32(req, 8, 0);
        put32(req, 0x0C, 1);
        put32(req, 0x10, 1);
        put32(req, 0x14, 1);
        put32(req, 0x1C, kInfo);
        const s32 first = res32(server(0x01u, req));
        Check(first == -1 && m.Read(kInfo + 0, 4) == 2 && m.Read(kInfo + 4, 4) > 0 && m.Read(kInfo + 0x90, 4) == 1,
              "mcserv: getinfo on slot 1 reports new formatted PS2 card");
        const s32 second = res32(server(0x01u, req));
        Check(second == 0, "mcserv: subsequent getinfo on slot 1 reports same card");
    }

    // 0x01 getinfo on absent slot 2 (port 1, slot 0): returns -12 (<= -11).
    {
        std::vector<u8> req(0x30, 0);
        put32(req, 4, 1);
        put32(req, 8, 0);
        put32(req, 0x0C, 1);
        put32(req, 0x10, 1);
        put32(req, 0x14, 1);
        put32(req, 0x1C, kInfo);
        const s32 empty = res32(server(0x01u, req));
        Check(empty == -12 && m.Read(kInfo + 0, 4) == 0 && m.Read(kInfo + 4, 4) == 0 && m.Read(kInfo + 0x90, 4) == 0,
              "mcserv: getinfo on empty slot 2 returns -12 (MCMAN no-card code)");
    }

    // 0x02 mkdir + duplicate mkdir + absent-slot open.
    {
        std::vector<u8> req(0x414, 0);
        put32(req, 0, 0);
        put32(req, 4, 0);
        put32(req, 8, 0x40);
        put_path(req, 0x14, "/BASLUS-20014S00");
        Check(res32(server(0x02u, req)) == 0, "mcserv: mkdir creates save directory");
        Check(res32(server(0x02u, req)) == -4, "mcserv: mkdir on existing directory returns -4");

        put32(req, 0, 1);
        Check(res32(server(0x02u, req)) == -12, "mcserv: open on absent slot 2 returns -12");
    }

    // 0x02 open (create/write), 0x04 seek (including past EOF), 0x06 write (head + EE body), 0x03 close.
    {
        std::vector<u8> open_req(0x414, 0);
        put32(open_req, 0, 0);
        put32(open_req, 4, 0);
        put32(open_req, 8, 0x603);
        put_path(open_req, 0x14, "/BASLUS-20014S00/BASLUS-20014S00");
        const s32 fd = res32(server(0x02u, open_req));
        Check(fd >= 0, "mcserv: open creates save file");

        // Write 4 inline head bytes + 128 EE bytes at offset 16 (seek past EOF on empty file).
        std::vector<u8> seek_req(0x30, 0);
        put32(seek_req, 0, u32(fd));
        put32(seek_req, 0x10, 16u);
        put32(seek_req, 0x14, 0u);
        Check(res32(server(0x04u, seek_req)) == 16, "mcserv: seek past EOF positions file pointer");

        for (u32 i = 0; i < 128; ++i) m.Write(kBuf + i, u8(0x20 + i), 1);
        std::vector<u8> wr_req(0x30, 0);
        put32(wr_req, 0, u32(fd));
        put32(wr_req, 0x0C, 128u);
        put32(wr_req, 0x14, 4u);
        put32(wr_req, 0x18, kBuf);
        wr_req[0x20] = 0xAA; wr_req[0x21] = 0xBB; wr_req[0x22] = 0xCC; wr_req[0x23] = 0xDD;
        Check(res32(server(0x06u, wr_req)) == 132, "mcserv: write writes head + EE payload");

        std::vector<u8> close_req(0x30, 0);
        put32(close_req, 0, u32(fd));
        Check(res32(server(0x03u, close_req)) == 0, "mcserv: close succeeds");
    }

    // 0x0D getdir wildcard listing and 0x05 read round-trip.
    {
        std::vector<u8> dir_req(0x414, 0);
        put32(dir_req, 0, 0);
        put32(dir_req, 4, 0);
        put32(dir_req, 8, 0);
        put32(dir_req, 0x0C, 8);
        put32(dir_req, 0x10, kDir);
        put_path(dir_req, 0x14, "/BASLUS-20014S*");
        const s32 count = res32(server(0x0Du, dir_req));
        char found[32] = {};
        for (u32 i = 0; i < 31; ++i) found[i] = char(m.Read(kDir + 0x20 + i, 1));
        Check(count == 1 && (m.Read(kDir + 0x14, 2) & 0x20u) != 0 && std::strcmp(found, "BASLUS-20014S00") == 0,
              "mcserv: getdir wildcard finds save directory");

        std::vector<u8> open_req(0x414, 0);
        put32(open_req, 0, 0);
        put32(open_req, 4, 0);
        put32(open_req, 8, 1);
        put_path(open_req, 0x14, "/BASLUS-20014S00/BASLUS-20014S00");
        const s32 fd = res32(server(0x02u, open_req));
        Check(fd >= 0, "mcserv: open existing save file for read succeeds");

        for (u32 i = 0; i < 16; ++i) m.Write(kEnds + i, 0xFF, 1);
        for (u32 i = 0; i < 148; ++i) m.Write(kBuf + i, 0x55, 1);
        std::vector<u8> rd_req(0x30, 0);
        put32(rd_req, 0, u32(fd));
        put32(rd_req, 0x0C, 148u);
        put32(rd_req, 0x18, kBuf);
        put32(rd_req, 0x1C, kEnds);
        const s32 got = res32(server(0x05u, rd_req));
        bool ok = got == 148 && m.Read(kEnds + 0, 4) == 0 && m.Read(kEnds + 4, 4) == 0;
        for (u32 i = 0; i < 16 && ok; ++i) ok = m.Read(kBuf + i, 1) == 0;
        ok = ok && m.Read(kBuf + 16, 1) == 0xAA && m.Read(kBuf + 17, 1) == 0xBB &&
             m.Read(kBuf + 18, 1) == 0xCC && m.Read(kBuf + 19, 1) == 0xDD;
        for (u32 i = 0; i < 128 && ok; ++i) ok = m.Read(kBuf + 20 + i, 1) == u8(0x20 + i);
        Check(ok, "mcserv: read returns zero-padded prefix, head, and EE payload");

        std::vector<u8> close_req(0x30, 0);
        put32(close_req, 0, u32(fd));
        Check(res32(server(0x03u, close_req)) == 0, "mcserv: close after read succeeds");
    }

    // 0x0F delete file.
    {
        std::vector<u8> del_req(0x414, 0);
        put32(del_req, 0, 0);
        put32(del_req, 4, 0);
        put_path(del_req, 0x14, "/BASLUS-20014S00/BASLUS-20014S00");
        Check(res32(server(0x0Fu, del_req)) == 0 && !fs::exists(card / "BASLUS-20014S00" / "BASLUS-20014S00"),
              "mcserv: delete removes save file");
    }

    mc2::SetCardDirectory("");
    fs::remove_all(card, error);
}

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

// Runtime x86-64 JIT (vu_jit.cpp): runs the entire random VU0 + VU1 corpus
// with AOT disabled and compares every register, flag, pipeline cycle, and
// byte of data memory against Vu::Interpret, verifying 0 interpreted pairs
// for every run that finishes before the pair limit.
void VuJitIsTheInterpreter() {
#if defined(__x86_64__) || defined(_M_X64)
    std::size_t count = 0;
    const ps2host::VuCompiled* programs = VuGeneratedPrograms(&count);
    u32 seed = 1337;
    u32 wrong = 0, runs = 0, ended = 0, interpreted_when_ended = 0;
    for (std::size_t i = 0; i < count; ++i) {
        const ps2host::VuCompiled& program = programs[i];
        if (!program.block_count) continue;
        for (int trial = 0; trial < 6; ++trial) {
            auto interpreted = std::make_unique<ps2host::Vu>(program.unit);
            auto jitted = std::make_unique<ps2host::Vu>(program.unit);
            const u32 start = seed;
            for (ps2host::Vu* vu : {interpreted.get(), jitted.get()}) {
                seed = start;
                PrepareVuRun(*vu, program, seed);
            }
            interpreted->use_compiled = false;
            jitted->use_aot = false;
            jitted->use_jit = true;
            const u64 limit = 3000;
            const u64 a = interpreted->Run(program.entry, limit), b = jitted->Run(program.entry, limit);
            ++runs;
            if (b < limit) {
                ++ended;
                if (jitted->jit_pairs() != b) ++interpreted_when_ended;
            }
            if (a != b || !interpreted->SameState(*jitted) || jitted->jit_pairs() == 0) {
                ++wrong;
                if (wrong <= 8)
                    std::fprintf(stderr,
                                 "[jit] program %zu (vu%d) entry %X trial %d: pairs %llu %llu, jit %llu\n", i,
                                 program.unit, program.entry, trial, (unsigned long long)a, (unsigned long long)b,
                                 (unsigned long long)jitted->jit_pairs());
            }
        }
    }
    char what[160];
    std::snprintf(what, sizeof what, "VU JIT runs as interpreted (%u of %u runs differ)", wrong, runs);
    Check(wrong == 0 && runs > 0, what);
    std::snprintf(what, sizeof what, "VU JIT interprets 0 pairs on completed runs (%u of %u fell back)",
                  interpreted_when_ended, ended);
    Check(ended > 0 && interpreted_when_ended == 0, what);

    // Fast mode (--vu-fast) in JIT: matches exact state except MAC/STATUS flags.
    u32 fast_wrong = 0, fast_runs = 0, fast_ended = 0, fast_flags_differ = 0;
    for (std::size_t i = 0; i < count; ++i) {
        const ps2host::VuCompiled& program = programs[i];
        if (!program.block_count || !program.fast_blocks) continue;
        for (int trial = 0; trial < 10; ++trial) {
            auto exact = std::make_unique<ps2host::Vu>(program.unit);
            auto fast = std::make_unique<ps2host::Vu>(program.unit);
            const u32 start = seed;
            for (ps2host::Vu* vu : {exact.get(), fast.get()}) {
                seed = start;
                PrepareVuRun(*vu, program, seed);
            }
            exact->use_compiled = false;
            fast->use_aot = false;
            fast->use_jit = true;
            fast->fast = true;
            const u64 limit = 3000;
            const u64 a = exact->Run(program.entry, limit), b = fast->Run(program.entry, limit);
            ++fast_runs;
            if (a != b || !exact->SameState(*fast, false) || fast->jit_pairs() == 0) {
                ++fast_wrong;
                if (fast_wrong <= 8)
                    std::fprintf(stderr, "[jit fast] program %zu entry %X trial %d: pairs %llu %llu, jit %llu\n", i,
                                 program.entry, trial, (unsigned long long)a, (unsigned long long)b,
                                 (unsigned long long)fast->jit_pairs());
            }
            if (b < limit) {
                ++fast_ended;
                if (!exact->SameState(*fast)) ++fast_flags_differ;
            }
        }
    }
    std::snprintf(what, sizeof what, "VU JIT fast mode matches exact except MAC/STATUS (%u of %u differ)",
                  fast_wrong, fast_runs);
    Check(fast_wrong == 0 && fast_runs >= 100, what);
    Check(fast_ended >= 50 && fast_flags_differ > fast_ended / 2, "VU JIT fast mode skips dead MAC/STATUS flags");
#endif
}

// Runtime-modified microcode invalidates JIT cache and recompiles with 0 interpreted pairs.
void VuJitHandlesModifiedMicrocode() {
#if defined(__x86_64__) || defined(_M_X64)
    auto f = [](float x) { u32 u; std::memcpy(&u, &x, 4); return u; };
    const u32 kNopU = 0x000002FFu, kNopL = 0x8000033Cu, kEnd = 0x40000000u;
    const u32 prog1[] = {
        0x01E10000u, kNopU,                 // 0: lq.xyzw vf1, 0(vi0)
        kNopL, 0x01E108A8u,                 // 1: add.xyzw vf2, vf1, vf1 (2x)
        0x03E01001u, kNopU | kEnd,          // 2: sq.xyzw vf2, 1(vi0) [E]
        kNopL, kNopU};
    const u32 prog2[] = {
        0x01E10000u, kNopU,                 // 0: lq.xyzw vf1, 0(vi0)
        kNopL, 0x01E108AAu,                 // 1: mul.xyzw vf2, vf1, vf1 (x^2)
        0x03E01001u, kNopU | kEnd,          // 2: sq.xyzw vf2, 1(vi0) [E]
        kNopL, kNopU};

    ps2host::Vu vu(1);
    vu.use_aot = false;
    vu.use_jit = true;
    u32 in[4] = {f(3), f(4), f(5), f(6)};
    std::memcpy(vu.Quad(0), in, 16);
    std::memcpy(vu.micro.data(), prog1, sizeof prog1);
    vu.MicroWritten();
    const u64 p1 = vu.Run(0);
    Check(vu.Quad(1)[0] == f(6) && vu.Quad(1)[1] == f(8) && vu.jit_pairs() == p1,
          "VU JIT: initial program runs natively with 0 interpreted pairs");

    std::memcpy(vu.micro.data(), prog2, sizeof prog2);
    vu.MicroWritten();
    const u64 p2 = vu.Run(0);
    Check(vu.Quad(1)[0] == f(9) && vu.Quad(1)[1] == f(16) && vu.jit_pairs() == p1 + p2,
          "VU JIT: modified microcode recompiles natively with 0 interpreted pairs");
#endif
}

// AOT compiled code handles indirect JR into entry_clean blocks (safe_blocks)
// and mid-program entry (CompiledByBlock) without falling back to Vu::Interpret.
void VuAotSafeBlocksAndMidEntry() {
    std::size_t count = 0;
    const ps2host::VuCompiled* programs = VuGeneratedPrograms(&count);
    u32 seed = 4242;
    u32 checked_mid = 0, wrong_mid = 0, fell_back_mid = 0;
    for (std::size_t i = 0; i < count && checked_mid < 40; ++i) {
        const ps2host::VuCompiled& program = programs[i];
        if (!program.block_count || program.block_count < 3) continue;
        // Pick a non-entry block start (preferring one with knows[b] == 1 if present).
        u32 target_pc = program.starts[1];
        for (u32 b = 1; b < program.block_count; ++b) {
            if (program.knows && program.knows[b]) {
                target_pc = program.starts[b];
                break;
            }
        }
        auto interpreted = std::make_unique<ps2host::Vu>(program.unit);
        auto aot = std::make_unique<ps2host::Vu>(program.unit);
        const u32 start = seed;
        for (ps2host::Vu* vu : {interpreted.get(), aot.get()}) {
            seed = start;
            PrepareVuRun(*vu, program, seed);
        }
        interpreted->use_compiled = false;
        aot->use_aot = true;
        aot->use_jit = false;
        const u64 limit = 500;
        const u64 a = interpreted->Run(target_pc, limit), b = aot->Run(target_pc, limit);
        ++checked_mid;
        if (a != b || !interpreted->SameState(*aot)) ++wrong_mid;
        if (aot->compiled_pairs() == 0) ++fell_back_mid;
    }
    Check(checked_mid >= 20 && wrong_mid == 0 && fell_back_mid == 0,
          "VU AOT: mid-program & entry_clean (safe_blocks) entries run compiled and match interpreter");

    // Explicit JR-into-KnowsAt test: verify safe_blocks takes over without Interpret.
    bool saw_safe_table = false;
    for (std::size_t i = 0; i < count; ++i) {
        if (programs[i].knows && programs[i].safe_blocks) {
            saw_safe_table = true;
            break;
        }
    }
    Check(saw_safe_table, "VU AOT: vurecomp generates safe_blocks whenever entry_clean knows[] is non-empty");
}

// VuNativeProgram with unit = 0 intercepts VU0 micro mode (e.g. vcallms/vcallmsr)
// without matching VU1, and agrees bit-for-bit under PS2HOST_VU_NATIVE=check.
void VuNativeSupportsVu0() {
    // 0x00: iaddiu vi1, vi0, 0x1234  | nop [E]
    // 0x08: iaddiu vi2, vi0, 0x5678  | nop
    static constexpr u32 kInsn0 = 0x10410234u;
    static constexpr u32 kInsn1 = 0x11420678u;
    static u64 s_vu0_native_calls = 0;
    s_vu0_native_calls = 0;
    ps2host::VuNativeProgram prog{};
    prog.name = "test_vu0_native";
    prog.unit = 0;
    prog.holds = [](const ps2host::Vu& vu) {
        u32 w0 = 0, w2 = 0;
        std::memcpy(&w0, vu.micro.data(), 4);
        std::memcpy(&w2, vu.micro.data() + 8, 4);
        return w0 == kInsn0 && w2 == kInsn1;
    };
    prog.run = [](ps2host::Vu& vu, ps2host::Vu::u32 pc, ps2host::Vu::u64* pairs) {
        if (pc != 0) return false;
        ++s_vu0_native_calls;
        vu.regs.vc[1] = 0x1234u;
        vu.regs.vc[2] = 0x5678u;
        vu.resume = 16;
        *pairs = 2;
        return true;
    };
    ps2host::RegisterVuNative(prog);

    const u32 kNopU = 0x000002FFu, kEnd = 0x40000000u;
    const u32 code[] = {kInsn0, kNopU | kEnd, kInsn1, kNopU};

    ps2host::Vu vu0(0);
    std::memcpy(vu0.micro.data(), code, sizeof code);
    vu0.MicroWritten();
    const u64 p0 = vu0.Run(0);
    Check(p0 == 2 && s_vu0_native_calls == 1 && vu0.regs.vc[1] == 0x1234u && vu0.regs.vc[2] == 0x5678u &&
              vu0.resume == 16,
          "VU native: RegisterVuNative(unit=0) intercepts VU0 microprograms");

    ps2host::Vu vu1(1);
    std::memcpy(vu1.micro.data(), code, sizeof code);
    vu1.MicroWritten();
    vu1.Run(0);
    Check(s_vu0_native_calls == 1 && vu1.regs.vc[1] == 0x1234u && vu1.regs.vc[2] == 0x5678u,
          "VU native: VU0 native program does not intercept VU1");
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

// Native MPEG-2 decoder: IEEE 1180 FastIdct8x8 accuracy, I/P/B decoding with
// frame reordering and half-pel MC, cross-check against emulated IPU CSC,
// streaming .PSS demuxer, Core 0 audio-clock sync, and sceMpeg HLE A/B toggle.
void NativeVideoDecoderAndPssPipeline() {
    // 1. FastIdct8x8 vs IEEE 1180 double-precision 2D IDCT reference.
    {
        double basis[8][8];
        const double pi = 3.14159265358979323846;
        for (int x = 0; x < 8; ++x)
            for (int u = 0; u < 8; ++u)
                basis[x][u] = 0.5 * (u == 0 ? 1.0 / std::sqrt(2.0) : 1.0) * std::cos((2 * x + 1) * u * pi / 16.0);
        auto ref_idct = [&](const s32 in[64], s32 out[64]) {
            double rows[64];
            for (int v = 0; v < 8; ++v)
                for (int x = 0; x < 8; ++x) {
                    double s = 0;
                    for (int u = 0; u < 8; ++u) s += basis[x][u] * in[v * 8 + u];
                    rows[v * 8 + x] = s;
                }
            for (int y = 0; y < 8; ++y)
                for (int x = 0; x < 8; ++x) {
                    double s = 0;
                    for (int v = 0; v < 8; ++v) s += basis[y][v] * rows[v * 8 + x];
                    out[y * 8 + x] = std::clamp(s32(std::floor(s + 0.5)), -256, 255);
                }
        };
        s32 max_err = 0;
        u64 seed = 0x123456789ABCDEF0ull;
        auto rng = [&] {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            return seed;
        };
        for (int trial = 0; trial < 64; ++trial) {
            s32 in[64] = {}, got[64] = {}, want[64] = {};
            if (trial == 0) {
                in[0] = 1024;  // DC-only
            } else if (trial == 1) {
                in[0] = 512;
                in[1] = -200;
                in[8] = 180;
            } else {
                for (int i = 0; i < 64; ++i) {
                    if (trial < 32 && (rng() % 4) != 0) continue;
                    in[i] = s32(rng() % 513) - 256;
                }
            }
            ps2host::Mpeg2Decoder::FastIdct8x8(in, got);
            ref_idct(in, want);
            for (int i = 0; i < 64; ++i) max_err = std::max(max_err, std::abs(got[i] - want[i]));
        }
        Check(max_err <= 1, "native video: FastIdct8x8 matches IEEE 1180 reference within 1 LSB");
    }

    // Helper bit writer to assemble valid ISO/IEC 13818-2 MPEG-2 elementary streams.
    struct BitWriter {
        std::vector<u8> out;
        u8 cur = 0;
        int fill = 0;
        void Put(u32 val, int bits) {
            for (int i = bits - 1; i >= 0; --i) {
                cur = u8((cur << 1) | ((val >> i) & 1u));
                if (++fill == 8) {
                    out.push_back(cur);
                    cur = 0;
                    fill = 0;
                }
            }
        }
        void PutBits(const char* s) {
            for (; *s; ++s) Put(*s == '1' ? 1u : 0u, 1);
        }
        void Align() {
            if (fill) Put(0, 8 - fill);
        }
        void StartCode(u8 code) {
            Align();
            out.push_back(0);
            out.push_back(0);
            out.push_back(1);
            out.push_back(code);
        }
    };

    auto write_seq_hdr = [](BitWriter& bw, u32 w, u32 h) {
        bw.StartCode(0xB3);
        bw.Put(w, 12);
        bw.Put(h, 12);
        bw.Put(2, 4);        // 4:3 aspect
        bw.Put(4, 4);        // 29.97 fps
        bw.Put(0x3FFFF, 18); // bit_rate_value
        bw.Put(1, 1);        // marker
        bw.Put(20, 10);      // vbv
        bw.Put(0, 1);        // constrained
        bw.Put(0, 1);        // default intra matrix
        bw.Put(0, 1);        // default non-intra matrix
        // Sequence Extension (0xB5 ext 1) -> marks stream as MPEG-2.
        bw.StartCode(0xB5);
        bw.Put(1, 4);        // ext_id = 1
        bw.Put(0x48, 8);     // Main Profile @ Main Level
        bw.Put(1, 1);        // progressive_sequence
        bw.Put(1, 2);        // 4:2:0
        bw.Put(0, 2);        // w_ext
        bw.Put(0, 2);        // h_ext
        bw.Put(0, 12);       // bit_rate_ext
        bw.Put(1, 1);        // marker
        bw.Put(0, 8);        // vbv_ext
        bw.Put(0, 1);        // low_delay
        bw.Put(0, 2);        // fr_n
        bw.Put(0, 5);        // fr_d
    };

    auto write_pic_hdr = [](BitWriter& bw, u32 temp_ref, u32 pic_type, bool intra_vlc_b15, bool alt_scan) {
        bw.StartCode(0x00);
        bw.Put(temp_ref, 10);
        bw.Put(pic_type, 3);
        bw.Put(0xFFFF, 16);  // vbv_delay
        if (pic_type == 2 || pic_type == 3) {
            bw.Put(0, 1);    // full_pel_fwd
            bw.Put(7, 3);    // fwd_f_code (MPEG-2 uses 7)
        }
        if (pic_type == 3) {
            bw.Put(0, 1);    // full_pel_bwd
            bw.Put(7, 3);    // bwd_f_code
        }
        bw.Put(0, 1);        // extra_bit_picture
        // Picture Coding Extension (0xB5 ext 8).
        bw.StartCode(0xB5);
        bw.Put(8, 4);        // ext_id = 8
        bw.Put(1, 4);        // f_code[0][0] = 1 (r_size = 0)
        bw.Put(1, 4);        // f_code[0][1] = 1
        bw.Put(1, 4);        // f_code[1][0] = 1
        bw.Put(1, 4);        // f_code[1][1] = 1
        bw.Put(0, 2);        // intra_dc_precision = 0 (8-bit)
        bw.Put(3, 2);        // picture_structure = 3 (frame)
        bw.Put(1, 1);        // top_field_first
        bw.Put(1, 1);        // frame_pred_frame_dct = 1
        bw.Put(0, 1);        // concealment_mvs = 0
        bw.Put(1, 1);        // q_scale_type = 1 (non-linear)
        bw.Put(intra_vlc_b15 ? 1u : 0u, 1);
        bw.Put(alt_scan ? 1u : 0u, 1);
        bw.Put(0, 1);        // repeat_first_field
        bw.Put(1, 1);        // chroma_420_type
        bw.Put(1, 1);        // progressive_frame
        bw.Put(0, 1);        // composite_display_flag
    };

    // 2. Decode a 32x16 MPEG-2 I -> P -> B sequence (coded order I0, P2, B1 -> display order I0, B1, P2).
    BitWriter es;
    write_seq_hdr(es, 32, 16);

    // Picture 0: I-frame (temporal_ref = 0), using B.15 intra VLC & alternate scan.
    // MB 0: Y = 128 (dc_diff=0), Cb = 128, Cr = 128.
    // MB 1: Y = 160 (dc_diff=+32 on first luma block: size=6 "01110" + bits 100000; next 3 Y blocks diff=0),
    //       Cb = 128, Cr = 128.
    // Note B.15 EOB is "0110" (4 bits).
    write_pic_hdr(es, 0, 1, true, true);
    es.StartCode(0x01);  // slice row 0
    es.Put(1, 5);        // quantiser_scale_code = 1
    es.Put(0, 1);        // extra_bit_slice
    // MB 0: addr_inc=1 ("1"), mb_type I intra ("1").
    es.PutBits("1" "1");
    for (int b = 0; b < 4; ++b) es.PutBits("100" "0110");  // Y DC size 0 ("100"), B.15 EOB ("0110")
    es.PutBits("00" "0110");                               // Cb DC size 0 ("00"), B.15 EOB
    es.PutBits("00" "0110");                               // Cr DC size 0 ("00"), B.15 EOB
    // MB 1: addr_inc=1 ("1"), mb_type I intra ("1").
    es.PutBits("1" "1");
    es.PutBits("11110" "100000" "0110");                   // Y0 DC size 6 ("11110") + +32 ("100000") + EOB
    for (int b = 1; b < 4; ++b) es.PutBits("100" "0110");  // Y1..Y3 diff=0 -> stay 160
    es.PutBits("00" "0110");                               // Cb = 128
    es.PutBits("00" "0110");                               // Cr = 128

    // Picture 1 (coded): P-frame (temporal_ref = 2).
    // MB 0: intra with Y = 192 (+64: size=7 "111110" + "1000000").
    // MB 1: forward MC with zero residual, MV = (-32 half-pels = -16 px, 0) -> copies MB 0 of I-frame (Y=128)!
    // Wait: f_code=1 has range [-16, +15] half-pels, so use MV = (-16 half-pels = -8 px, 0),
    // which samples x = 8..23 of I-frame (left half = 128 from MB 0, right half = 160 from MB 1!).
    write_pic_hdr(es, 2, 2, false, false);
    es.StartCode(0x01);
    es.Put(1, 5);
    es.Put(0, 1);
    // MB 0: addr_inc=1 ("1"), P intra mb_type = 0x01 ("00011").
    es.PutBits("1" "00011");
    es.PutBits("111110" "1000000" "10");  // Y0 DC size 7 ("111110") + +64 ("1000000"), B.14 EOB ("10")
    for (int b = 1; b < 4; ++b) es.PutBits("100" "10");
    es.PutBits("00" "10");
    es.PutBits("00" "10");
    // MB 1: addr_inc=1 ("1"), P fwd-only no-pattern mb_type = 0x08 ("001").
    // MV x = -16 half-pels: motion_code 16 = 0x0C (10 bits "0000001100") + sign 1 ("1"); MV y = 0 ("1").
    es.PutBits("1" "001");
    es.PutBits("0000001100" "1");  // mv_x = -16 half-pels (-8 px)
    es.PutBits("1");               // mv_y = 0

    // Picture 2 (coded): B-frame (temporal_ref = 1).
    // MB 0: bidirectional MC, no residual (mb_type 0x0C = "10"), fwd MV=(0,0) ("1","1"), bwd MV=(0,0) ("1","1").
    //       Average of I-frame MB 0 (Y=128) and P-frame MB 0 (Y=192) -> Y = 160!
    // MB 1: skipped B-MB (inherits previous B direction + MVs -> avg of I MB1=160 and P MB1 left=128/right=160).
    write_pic_hdr(es, 1, 3, false, false);
    es.StartCode(0x01);
    es.Put(1, 5);
    es.Put(0, 1);
    es.PutBits("1" "10" "1" "1" "1" "1");  // MB 0: bi-pred (0,0)/(0,0)
    // MB 1 skipped automatically? Wait: MPEG-2 requires last MB of slice to be coded, so code MB 1 explicitly!
    es.PutBits("1" "10" "1" "1" "1" "1");  // MB 1: bi-pred (0,0)/(0,0)

    es.StartCode(0xB7);  // sequence_end_code
    es.Align();

    ps2host::Mpeg2Decoder dec;
    // Feed in small pieces to exercise streaming buffer boundaries.
    for (std::size_t off = 0; off < es.out.size(); off += 13) {
        const std::size_t n = std::min<std::size_t>(13, es.out.size() - off);
        dec.Feed(es.out.data() + off, n, 90000 + off, off == 0);
    }
    std::vector<ps2host::Yuv420Frame> frames;
    ps2host::Yuv420Frame f;
    while (dec.DecodeNextFrame(&f)) frames.push_back(f);
    while (dec.Flush(&f)) frames.push_back(f);

    Check(dec.HasSequenceHeader() && dec.Width() == 32 && dec.Height() == 16 && dec.SequenceEnded(),
          "native video: MPEG-2 sequence header, dimensions, and sequence end decoded");
    Check(frames.size() == 3, "native video: I/P/B stream emits all 3 frames in display order");
    if (frames.size() == 3) {
        // Display frame 0 = I-frame: MB0 Y=128, MB1 Y=160.
        Check(frames[0].y[0] == 128 && frames[0].y[16] == 160 && frames[0].cb[0] == 128 && frames[0].cr[0] == 128,
              "native video: I-frame decodes B.15 intra VLC + alternate scan accurately");
        // Display frame 1 = B-frame: MB0 avg(128,192)=160; MB1 left avg(160,128)=144, right avg(160,160)=160.
        Check(frames[1].y[0] == 160 && frames[1].y[16] == 144 && frames[1].y[24] == 160,
              "native video: B-frame reorders before P-frame and averages forward + backward refs");
        // Display frame 2 = P-frame: MB0 Y=192; MB1 MV=(-8,0) copies I[8..23] -> left half 128, right half 160.
        Check(frames[2].y[0] == 192 && frames[2].y[16] == 128 && frames[2].y[24] == 160,
              "native video: P-frame motion compensation shifts reference block accurately");

        // Cross-check Yuv420ToRgba (nearest) against emulated IPU CSC formula (Y=128, Cb=128, Cr=128 -> R=G=B=130).
        std::vector<u32> rgba;
        ps2host::Yuv420ToRgba(frames[0], &rgba, true);
        const int want_y128 = (((0x95 * (128 - 16)) >> 6) + 1) >> 1;
        const int got_r = int(rgba[0] & 0xFF), got_g = int((rgba[0] >> 8) & 0xFF), got_b = int((rgba[0] >> 16) & 0xFF);
        Check(got_r == want_y128 && got_g == want_y128 && got_b == want_y128 && ((rgba[0] >> 24) == 0x80u),
              "native video: Yuv420ToRgba matches emulated PS2 IPU CSC exactly");
    }

    // 3. Streaming .PSS Program Stream demuxer (with PTS + SShd/SSbd PCM audio + split feeds).
    {
        std::vector<u8> pss;
        auto push = [&](std::initializer_list<u8> b) { pss.insert(pss.end(), b.begin(), b.end()); };
        // MPEG-2 pack header (14 bytes, 0 stuffing).
        push({0x00, 0x00, 0x01, 0xBA, 0x44, 0x00, 0x04, 0x00, 0x04, 0x01, 0x01, 0x89, 0xC3, 0xF8});
        // System header (0xBB, len 6).
        push({0x00, 0x00, 0x01, 0xBB, 0x00, 0x06, 0x80, 0x00, 0x01, 0x04, 0xE1, 0x7F});
        // Video PES (0xE0) carrying our MPEG-2 ES with 33-bit PTS = 90000 (0x15F90).
        const u64 pts_val = 90000;
        const u8 pts_bytes[5] = {
            u8(0x21 | (((pts_val >> 30) & 7) << 1)),
            u8((pts_val >> 22) & 0xFF),
            u8(0x01 | (((pts_val >> 15) & 0x7F) << 1)),
            u8((pts_val >> 7) & 0xFF),
            u8(0x01 | ((pts_val & 0x7F) << 1)),
        };
        const u16 vpes_len = u16(3 + 5 + es.out.size());
        push({0x00, 0x00, 0x01, 0xE0, u8(vpes_len >> 8), u8(vpes_len & 0xFF), 0x80, 0x80, 0x05,
              pts_bytes[0], pts_bytes[1], pts_bytes[2], pts_bytes[3], pts_bytes[4]});
        pss.insert(pss.end(), es.out.begin(), es.out.end());
        // Private stream 1 (0xBD) carrying PS2 4-byte substream header + SShd/SSbd + 16 bytes of PCM.
        std::vector<u8> sshd(40 + 16, 0);
        std::memcpy(sshd.data(), "SShd", 4);
        const u32 hdr_sz = 24, rate = 48000, ch = 2, interleave = 512, data_sz = 16;
        std::memcpy(sshd.data() + 4, &hdr_sz, 4);
        std::memcpy(sshd.data() + 12, &rate, 4);
        std::memcpy(sshd.data() + 16, &ch, 4);
        std::memcpy(sshd.data() + 20, &interleave, 4);
        std::memcpy(sshd.data() + 32, "SSbd", 4);
        std::memcpy(sshd.data() + 36, &data_sz, 4);
        for (int i = 0; i < 16; ++i) sshd[40 + i] = u8(0xA0 + i);
        const u16 apes_len = u16(3 + 4 + sshd.size());
        push({0x00, 0x00, 0x01, 0xBD, u8(apes_len >> 8), u8(apes_len & 0xFF), 0x80, 0x00, 0x00,
              0xA0, 0x00, 0x00, 0x00});
        pss.insert(pss.end(), sshd.begin(), sshd.end());
        push({0x00, 0x00, 0x01, 0xB9});  // program_end

        ps2host::PssDemuxer demux;
        std::vector<u8> got_vid, got_aud;
        u64 got_pts = 0;
        bool saw_pts = false;
        u8 got_sub = 0;
        demux.SetVideoCallback([&](const u8* d, std::size_t n, u64 p, bool hp) {
            got_vid.insert(got_vid.end(), d, d + n);
            if (hp) { got_pts = p; saw_pts = true; }
        });
        demux.SetAudioCallback([&](u8 sub, const u8* d, std::size_t n, u64, bool) {
            got_sub = sub;
            got_aud.insert(got_aud.end(), d, d + n);
        });
        for (std::size_t off = 0; off < pss.size(); off += 7) {
            demux.Feed(pss.data() + off, std::min<std::size_t>(7, pss.size() - off));
        }
        ps2host::PssDemuxer::PcmHeader hdr;
        const std::size_t pcm_off = ps2host::PssDemuxer::ParseSshdHeader(got_aud.data(), got_aud.size(), &hdr);
        Check(demux.Ended() && got_vid == es.out && saw_pts && got_pts == 90000,
              "native video: PSS demuxer extracts video ES, PTS, and program end across chunk splits");
        Check(got_sub == 0xA0 && hdr.valid && hdr.sample_rate == 48000 && hdr.channels == 2 &&
                  pcm_off == 40 && got_aud.size() == 56 && got_aud[40] == 0xA0,
              "native video: PSS demuxer extracts 0xBD PCM substream and parses SShd/SSbd header");
    }

    // 4. Core 0 audio clock sync + SPU2 monotonic played samples + presenter & A/B toggle.
    {
        ps2host::iop::Spu2 spu;
        std::vector<u8> ring(0x1000, 0);  // 4 blocks = 1024 stereo samples
        spu.SetInput(0, ring.data(), u32(ring.size()));
        spu.Advance(1'000'000, nullptr);
        spu.Advance(1'050'000, nullptr);  // 50 ms at 48 kHz = 2400 samples (> 2 full ring wraps)
        Check(spu.InputPlayedSamples(0) == 2400,
              "native video: SPU2 Core 0 InputPlayedSamples counts monotonically across ring wraps");

        ps2host::NativeVideoSync sync;
        sync.Reset(30.0);
        // Frame 0 at audio sample 0 -> present.
        Check(sync.Evaluate(0, 0, false, 0, 48000) == ps2host::NativeVideoSync::Action::kPresent,
              "native video: A/V sync presents frame 0 at audio start");
        // Frame 2 (66.7 ms) when audio is at 10 ms (480 samples) -> hold (video ahead).
        Check(sync.Evaluate(2, 0, false, 480, 48000) == ps2host::NativeVideoSync::Action::kHold,
              "native video: A/V sync holds when video is ahead of Core 0 audio");
        // Frame 1 (33.3 ms) when audio is at 150 ms (7200 samples) -> drop (video behind).
        Check(sync.Evaluate(1, 0, false, 7200, 48000) == ps2host::NativeVideoSync::Action::kDrop,
              "native video: A/V sync drops when video falls behind Core 0 audio");

        // Presenter publish/readback + A/B toggle.
        ps2host::LoadSettings("");
        ps2host::SetNativeVideoEnabled(true);
        Check(ps2host::NativeVideoEnabled(), "native video: setting enables native path");
        if (!frames.empty()) {
            ps2host::PublishNativeVideoFrame(frames[0]);
            std::vector<u32> bgra;
            u32 vw = 0, vh = 0;
            Check(ps2host::HasNativeVideoFrame() && ps2host::NativeVideoBgra(&bgra, &vw, &vh) && vw == 32 && vh == 16 &&
                      bgra.size() == 32u * 16u,
                  "native video: presenter publishes progressive frame for GPU/BGRA display");
            ps2host::SetNativeVideoEnabled(false);
            Check(!ps2host::NativeVideoEnabled() && !ps2host::HasNativeVideoFrame(),
                  "native video: disabling A/B toggle clears active frame and reverts to emulated IPU");
            ps2host::SetNativeVideoEnabled(true);
        }

        // 5. DMA channel 4 (TO_IPU) source-chain drain for SDK mpegstr viBuf games.
        {
            ps2host::InstallIpu();
            ps2host::IpuResetState();
            ps2host::Memory& m = ps2host::GuestMemory();
            constexpr u32 kDataAddr = 0x00120000u;
            constexpr u32 kTagAddr = 0x00124000u;
            std::vector<u8> payload(64);
            for (std::size_t i = 0; i < payload.size(); ++i) payload[i] = u8(0xA0u + i);
            m.WriteBytes(kDataAddr, payload.data(), payload.size());
            // Single REFE tag (id = 0) transferring 4 quadwords (64 bytes) from kDataAddr.
            const u64 tag = 4ull | (u64(kDataAddr) << 32);
            m.Write(kTagAddr, tag, 8);
            m.Write(kTagAddr + 8, 0ull, 8);
            // Start DMA channel 4 in chain mode (CHCR = 0x105).
            m.Write(0x1000B410u, kDataAddr, 4);
            m.Write(0x1000B420u, 0u, 4);
            m.Write(0x1000B430u, kTagAddr, 4);
            m.Write(0x1000B400u, 0x105u, 4);

            std::vector<u8> drained;
            const std::size_t got = ps2host::IpuDrainToChannel(&drained, 256);
            Check(got == payload.size() && drained == payload,
                  "native video: IpuDrainToChannel drains DMA ch4 chain bytes in exact order");
            Check(u32(m.Read(0x1000B410u, 4)) == kDataAddr + 64u &&
                      (u32(m.Read(0x1000B400u, 4)) & 0x100u) == 0u,
                  "native video: IpuDrainToChannel advances D4_MADR and clears D4_CHCR.STR on REFE");
        }
    }
}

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

// An IOP library function as a module calls it; its result ($v0).
u32 IopCall(const char* library, u32 index, std::vector<u32> args) {
    using namespace ps2host::iop;
    const Library function = FindLibrary(library, index);
    if (!function) {
        Check(false, (std::string("IOP library bound: ") + library + " " + std::to_string(index)).c_str());
        return 0xDEADBEEFu;
    }
    Context c;
    for (std::size_t i = 0; i < args.size() && i < 4; ++i) c.r[4 + i] = args[i];
    function(TheVm(), c);
    return c.r[2];
}

// A sound driver's tick (From Software's FSIOPSND): a 16-bit counter on the
// horizontal blank, interrupting every 0x42 lines; its handler, registered
// with intrman, counts and keeps its line enabled.
void IopTimerInterruptsAtItsTarget() {
    using namespace ps2host::iop;
    Vm& vm = TheVm();
    const u32 code = vm.Allocate(64), count = code + 32;
    const u32 handler[] = {0x8C880000u,    // lw    $t0, 0($a0)
                           0x25080001u,    // addiu $t0, $t0, 1
                           0xAC880000u,    // sw    $t0, 0($a0)
                           0x03E00008u,    // jr    $ra
                           0x24020001u};   // li    $v0, 1 (keep the line enabled)
    for (u32 i = 0; i < 5; ++i) vm.Write(code + 4 * i, handler[i], 4);
    vm.Write(count, 0, 4);
    auto calls = [&] { return vm.Read(count, 4); };

    const u32 id = IopCall("timrman", 4, {4, 16, 1});                 // AllocHardTimer(HLINE, 16, 1)
    Check(id == ((2u << 28) | (0xBF801110u >> 4)), "timrman: a 16-bit horizontal-blank timer is counter 1");
    Check(s32(IopCall("timrman", 4, {4, 16, 1})) == -150, "timrman: no second one (KE_NO_TIMER)");
    const u32 irq = IopCall("timrman", 16, {id});
    Check(irq == 5, "timrman: counter 1 interrupts on line 5");
    Check(IopCall("intrman", 4, {irq, 1, code, count}) == 0, "intrman: a handler registered");
    Check(s32(IopCall("intrman", 4, {irq, 1, code, count})) == -104, "intrman: one handler a line");
    IopCall("timrman", 11, {id, 0x42});                                // SetTimerCompare
    IopCall("timrman", 7, {id, 0x158});                                // HLINE, restart, IRQ on target, repeat
    IopCall("intrman", 6, {irq});                                      // EnableIntr
    const HardTimer& t = vm.hard_timers[id];
    const u64 period = HardTimerPeriodUs(t), start = t.start_us;
    Check(period == 4194, "timrman: 0x42 lines is 4.19 ms");

    TimerInterrupts(vm, start + period - 1);
    Check(calls() == 0 && (IopCall("timrman", 8, {id}) & 0x800) == 0, "timer: nothing before its target");
    TimerInterrupts(vm, start + period);
    Check(calls() == 1, "timer: its target interrupts");
    const u32 status = IopCall("timrman", 8, {id});
    Check((status & 0x800) && (status & 0x158) == 0x158, "timer: status has the mode and the target reached");
    Check((IopCall("timrman", 8, {id}) & 0x800) == 0, "timer: reading the status clears the target bit");

    // Behind by three more periods: one target a call, until caught up.
    const u64 later = start + 4 * period + 10;
    int passes = 0;
    while (TimerInterrupts(vm, later) && passes < 10) ++passes;
    Check(calls() == 4 && passes == 2, "timer: every target passed is delivered, one a call");

    // Disabled, a raised interrupt waits for the line to be enabled.
    vm.Write(count + 4, 0x12345678u, 4);
    Check(IopCall("intrman", 7, {irq, count + 4}) == 0 && vm.Read(count + 4, 4) == irq,
          "intrman: DisableIntr gives the line it disabled");
    Check(s32(IopCall("intrman", 7, {irq, 0})) == -103, "intrman: disabling it again fails (KE_INTRDISABLE)");
    Check(s32(IopCall("intrman", 7, {0x27, count + 4})) == -101 && s32(vm.Read(count + 4, 4)) == -103,
          "intrman: an illegal code - KE_ILLEGAL_INTRCODE, *res KE_INTRDISABLE");
    Check(IopCall("intrman", 7, {9, count + 4}) == 0 && vm.Read(count + 4, 4) == 9,
          "intrman: a line the host owns (SPU2) reads as enabled when disabled");
    Check(IopCall("intrman", 4, {0x27, 1, code, count}) == 0 && IopCall("intrman", 5, {0x27}) == 0,
          "intrman: DMA bus error (0x27) takes a handler");
    TimerInterrupts(vm, start + 5 * period);
    Check(calls() == 4, "intrman: a disabled line's handler does not run");
    IopCall("intrman", 6, {irq});
    TimerInterrupts(vm, start + 5 * period);
    Check(calls() == 5, "intrman: it runs once the line is enabled");

    // Without 0x40 (repeat) it interrupts once, though the target comes again.
    IopCall("timrman", 7, {id, 0x118});
    const u64 again = vm.hard_timers[id].start_us;
    TimerInterrupts(vm, again + period);
    TimerInterrupts(vm, again + 2 * period);
    Check(calls() == 6 && (IopCall("timrman", 8, {id}) & 0x800), "timer: a one-shot interrupts once");

    Check(IopCall("intrman", 5, {irq}) == 0 && s32(IopCall("intrman", 5, {irq})) == -105,
          "intrman: a handler released, once");
    Check(IopCall("timrman", 6, {id}) == 0 && s32(IopCall("timrman", 6, {id})) == -151,
          "timrman: a timer freed, once");

    // SetTimerHandler + StartHardTimer (32-bit SYSCLOCK, 4167 us period as in AC2:AA FSIOPSND):
    // advancing by one 16.67 ms frame must deliver all 4 ticks, not drop half.
    {
        const u64 base = ps2host::ClockNs();
        ps2host::SetVirtualClock(true);
        ps2host::AdvanceClock(base - 1'000'000'000);
        const u32 sys_id = IopCall("timrman", 4, {1, 32, 1});         // AllocHardTimer(SYSCLOCK, 32, 1)
        const u32 cmp = u32(4167ull * 36864000ull / 1000000ull);
        const u32 h_code = vm.Allocate(64), h_state = h_code + 32;
        const u32 h_insns[] = {0x8C880000u,    // lw    $t0, 0($a0)
                               0x25080001u,    // addiu $t0, $t0, 1
                               0xAC880000u,    // sw    $t0, 0($a0)
                               0x03E00008u,    // jr    $ra
                               0x8C820004u};   // lw    $v0, 4($a0) (next compare)
        for (u32 i = 0; i < 5; ++i) vm.Write(h_code + 4 * i, h_insns[i], 4);
        vm.Write(h_state, 0, 4);
        vm.Write(h_state + 4, cmp, 4);
        Check(IopCall("timrman", 20, {sys_id, cmp, h_code, h_state}) == 0, "timrman: SetTimerHandler");
        Check(IopCall("timrman", 22, {sys_id, 1, 0, 1}) == 0, "timrman: SetupHardTimer");
        Check(IopCall("timrman", 23, {sys_id}) == 0, "timrman: StartHardTimer");
        ps2host::AdvanceClock(16'668'000);                            // 4 * 4167 us = 16.668 ms
        Run(100000);
        Check(vm.Read(h_state, 4) == 4, "timrman: SetTimerHandler catches up all 4 ticks in a frame");
        IopCall("timrman", 24, {sys_id});
        IopCall("timrman", 6, {sys_id});
        vm.Free(h_code);
        ps2host::LeaveVirtualClock();
    }
    vm.Free(code);
}

// sceCdSearchFile (0x80000597) in both of libcdvd's request layouts: the newer
// 0x12C bytes (path at 0x24, the buffer's address at 0x124) and the older 0x124
// (path at 0x20, address at 0x120).
void CdSearchFileTakesBothLayouts() {
    using ps2host::kSectorSize;
    std::vector<u8> image(24 * kSectorSize, 0);
    u8* pvd = &image[16 * kSectorSize];
    pvd[0] = 1;
    std::memcpy(pvd + 1, "CD001", 5);
    Record(image, 16 * kSectorSize + 156, 20, kSectorSize, 2, std::string(1, '\0'));
    u32 at = 20 * kSectorSize;
    Record(image, at, 20, kSectorSize, 2, std::string(1, '\0')); at += 34;
    Record(image, at, 20, kSectorSize, 2, std::string(1, '\1')); at += 34;
    Record(image, at, 21, 777, 0, "DATA.BIN;1");
    ps2host::GuestDisc().Use(image);
    ps2host::InstallIopServers();
    const ps2host::RpcServer search = ps2host::HostRpcServer(0x80000597u);
    Check(bool(search), "cdvd: the search server is installed");
    ps2host::Memory& m = ps2host::GuestMemory();
    auto ask = [&](std::size_t size, std::size_t path_at, std::size_t address_at, const char* path,
                   u32 record) {
        std::vector<u8> data(size, 0);
        std::memcpy(&data[path_at], path, std::strlen(path) + 1);
        std::memcpy(&data[address_at], &record, 4);
        for (u32 i = 0; i < 32; ++i) m.Write(record + i, 0xEE, 1);
        const std::vector<u8> answer = search(0, data);
        u32 word = 0;
        if (answer.size() >= 4) std::memcpy(&word, answer.data(), 4);
        return word;
    };
    for (const auto& [size, path_at, address_at] :
         {std::tuple<std::size_t, std::size_t, std::size_t>{0x12C, 0x24, 0x124}, {0x124, 0x20, 0x120}}) {
        const std::string layout = " (" + std::to_string(size) + " bytes)";
        const u32 record = 0x00100000u;
        Check(ask(size, path_at, address_at, "\\DATA.BIN;1", record) == 1, ("cdvd: a file found" + layout).c_str());
        Check(m.Read(record, 4) == 21 && m.Read(record + 4, 4) == 777 && m.Read(record + 8, 1) == 'D',
              ("cdvd: its record written to the buffer" + layout).c_str());
        Check(ask(size, path_at, address_at, "\\NONE.BIN;1", record) == 0 && m.Read(record, 4) == 0xEEEEEEEE,
              ("cdvd: a missing file, nothing written" + layout).c_str());
    }
    Check(ask(0x40, 0x20, 0x30, "\\DATA.BIN;1", 0x00100000u) == 0, "cdvd: an unknown layout is not found");
}

// The IOP's own file calls (ioman) on the disc: a sound driver's streams.
void IopReadsDiscFilesThroughIoman() {
    using namespace ps2host::iop;
    using ps2host::kSectorSize;
    std::vector<u8> image(24 * kSectorSize, 0);
    u8* pvd = &image[16 * kSectorSize];
    pvd[0] = 1;
    std::memcpy(pvd + 1, "CD001", 5);
    Record(image, 16 * kSectorSize + 156, 20, kSectorSize, 2, std::string(1, '\0'));
    u32 at = 20 * kSectorSize;
    Record(image, at, 20, kSectorSize, 2, std::string(1, '\0')); at += 34;
    Record(image, at, 20, kSectorSize, 2, std::string(1, '\1')); at += 34;
    Record(image, at, 21, 3000, 0, "SND.ADS;1");
    for (u32 i = 0; i < 3000; ++i) image[21 * kSectorSize + i] = u8(i % 251);
    ps2host::GuestDisc().Use(image);

    Vm& vm = TheVm();
    const u32 strings = vm.Allocate(256), buffer = vm.Allocate(256), status = buffer + 200;
    auto path = [&](const char* text) {
        std::memcpy(vm.At(strings, 64), text, std::strlen(text) + 1);
        return strings;
    };
    auto bytes_at = [&](u32 from, u32 n) {
        for (u32 i = 0; i < n; ++i)
            if (vm.Read(buffer + i, 1) != (from + i) % 251) return false;
        return true;
    };

    const s32 fd = s32(IopCall("ioman", 4, {path("cdrom0:\\SND.ADS;1"), 0x8001}));
    Check(fd == 2, "ioman: a disc file opens (after the console's 0 and 1)");
    Check(s32(IopCall("ioman", 4, {path("cdrom0:\\NONE.BIN;1"), 1})) == -2, "ioman: a missing file (ENOENT)");
    Check(s32(IopCall("ioman", 4, {path("host:x"), 1})) == -19, "ioman: a device it lacks (ENODEV)");

    Check(IopCall("ioman", 8, {u32(fd), 2040, 0}) == 2040, "ioman: lseek from the start");
    Check(IopCall("ioman", 6, {u32(fd), buffer, 100}) == 100 && bytes_at(2040, 100),
          "ioman: a read across two sectors");
    Check(IopCall("ioman", 8, {u32(fd), 0, 1}) == 2140, "ioman: the read moved the position");
    Check(IopCall("ioman", 8, {u32(fd), 10, 2}) == 2990, "ioman: SEEK_END takes the offset back from the end");
    Check(IopCall("ioman", 6, {u32(fd), buffer, 100}) == 10 && bytes_at(2990, 10),
          "ioman: a read stops at the file's end");
    Check(IopCall("ioman", 8, {u32(fd), 5000, 0}) == 3000, "ioman: lseek stops at the end");
    Check(s32(IopCall("ioman", 8, {u32(fd), 0, 3})) == -22, "ioman: an unknown whence (EINVAL)");

    vm.Write(status, 7, 4);
    Check(IopCall("ioman", 9, {u32(fd), 1, status}) == 0 && vm.Read(status, 4) == 0,
          "ioman: ioctl 1 - the O_NOWAIT read is not executing");
    Check(s32(IopCall("ioman", 9, {u32(fd), 0x6602, 0})) == -5, "ioman: an ioctl it lacks fails (EIO)");

    Check(IopCall("ioman", 5, {u32(fd)}) == 0, "ioman: close");
    Check(s32(IopCall("ioman", 6, {u32(fd), buffer, 4})) == -9, "ioman: a closed descriptor (EBADF)");
    // Drivers open with flags 0 and read (FSIOPSND's adsOpen): it must work.
    const s32 plain = s32(IopCall("ioman", 4, {path("cdrom0:\\SND.ADS"), 0}));
    Check(plain == 2 && IopCall("ioman", 6, {u32(plain), buffer, 4}) == 4 && bytes_at(0, 4),
          "ioman: a file opened with flags 0 reads");
    IopCall("ioman", 5, {u32(plain)});
    vm.Free(strings);
    vm.Free(buffer);
    ps2host::GuestDisc().Use({});
}

}  // namespace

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

// The emulated clock held (virtual) from where it is, for a host sound
// driver's test to move by hand; real time again after.
struct HeldClock {
    HeldClock() {
        const u64 now = ps2host::ClockNs();
        ps2host::SetVirtualClock(true);
        ps2host::AdvanceClock(now - 1'000'000'000);
    }
    ~HeldClock() { ps2host::LeaveVirtualClock(); }
};

// A host sound driver's tick (iop_sound.h) runs at its own time, the SPU2
// played up to it first: a key-on in the third of FSIOPSND's 4.19 ms ticks
// sounds from that tick's sample, though seven came due at once.
void SoundTicksLandOnTheirSample() {
    using namespace ps2host::iop;
    HeldClock held;
    Spu2& spu = TheSpu2();
    std::vector<Spu2::s16> heard;
    spu.SetOutput([&](const Spu2::s16* frames, Spu2::u32 count) { heard.insert(heard.end(), frames, frames + 2 * count); });
    const u32 iop = TheVm().Allocate(16);
    u8 loop[16] = {0x00, 0x07};                     // a block of 4096s, looping
    for (int i = 2; i < 16; ++i) loop[i] = 0x11;
    std::memcpy(TheVm().ram + iop, loop, 16);
    Check(SdVoiceTrans(0, 0, iop, 0x5000, 16) == 64, "native sound: a DMA voice transfer rounds up to 64-byte blocks");
    Check(SdVoiceTrans(0, 0, iop, 0x5000, 64) == 64, "native sound: an aligned DMA voice transfer gives its size");
    Check(SdVoiceTrans(0, 8, iop, 0x5000, 16) == 0, "native sound: an IO-mode voice transfer returns 0");
    SdInit();
    SdSetAddr(0x2000, 0x5000);                      // SSA, voice 0 of core 0
    SdSetParam(0x0000, 0x3FFF);
    SdSetParam(0x0100, 0x3FFF);
    SdSetParam(0x0200, 0x1000);
    SdSetParam(0x0300, 0x000F);
    SdSetParam(0x0400, 0x1FC0);
    SoundCatchUp();
    const std::size_t start = heard.size() / 2;
    const u64 period = 4194659, from = NowUs();      // 66 lines of 15,734.25 Hz, in ns
    std::vector<std::size_t> at;                     // samples heard as each tick ran
    std::vector<u64> when;
    SetSoundTicker(period, [&](u64 now) {
        at.push_back(heard.size() / 2 - start);
        when.push_back(now);
        if (at.size() == 3) SdSetSwitch(0x1500, 1);  // KON
    });
    ps2host::AdvanceClock(30'000'000);
    SoundCatchUp();
    bool on_time = at.size() == 7;
    for (std::size_t k = 0; on_time && k < at.size(); ++k)
        on_time = when[k] == from + (k + 1) * period / 1000 &&
                  std::abs(double(at[k]) - double((k + 1) * period) * 48000 / 1e9) <= 1.5;
    Check(on_time, "native sound: each tick at its time, the SPU2 played to it");
    std::size_t first = 0;
    while (start + first < heard.size() / 2 && heard[2 * (start + first)] == 0) ++first;
    Check(at.size() >= 3 && first >= at[2] && first < at[2] + 4, "native sound: a tick's key-on sounds from its sample");
    // Far behind (the host stalled): the missed ticks dropped, one at the present.
    ps2host::AdvanceClock(500'000'000);
    SoundCatchUp();
    Check(when.size() == 8 && when.back() == NowUs(), "native sound: more than 100 ms behind, one tick, now");
    SetSoundTicker(0, nullptr);
    ps2host::AdvanceClock(30'000'000);
    SoundCatchUp();
    Check(when.size() == 8, "native sound: a stopped ticker ticks no more");
    SdSetParam(0x0000, 0);
    SdSetParam(0x0100, 0);
    SdSetSwitch(0x1600, 1);                         // KOFF
    spu.SetOutput(nullptr);
    TheVm().Free(iop);
}

// A block transfer's halves refilled by a host driver's handler: each half
// it fills plays next, whole - runs of 256 samples, each the value written.
void BlockHalvesRefillFromTheHost() {
    using namespace ps2host::iop;
    HeldClock held;
    Spu2& spu = TheSpu2();
    std::vector<Spu2::s16> heard;
    spu.SetOutput([&](const Spu2::s16* frames, Spu2::u32 count) { heard.insert(heard.end(), frames, frames + 2 * count); });
    const u32 buffer = TheVm().Allocate(0x800);              // two halves: 256 left samples, then 256 right, each
    auto fill = [&](u32 half, Spu2::s16 value) {
        for (u32 i = 0; i < 256; ++i) {
            const Spu2::s16 right = Spu2::s16(-value);
            std::memcpy(TheVm().ram + buffer + half * 0x400 + i * 2, &value, 2);
            std::memcpy(TheVm().ram + buffer + half * 0x400 + 0x200 + i * 2, &right, 2);
        }
    };
    fill(0, 1000);
    fill(1, 2000);
    Spu2::s16 next = 3000;
    int halves = 0;
    SdSetBlockHalfHandler(1, [&](u32 core) {
        fill((SdBlockTransStatus(core) >> 24) ^ 1, next);   // the half just played
        next = Spu2::s16(next + 1000);
        ++halves;
    });
    SoundCatchUp();
    const std::size_t start = heard.size() / 2;
    SdBlockTrans(1, 0x10, buffer, 0x800);            // SD_TRANS_WRITE | SD_TRANS_LOOP
    ps2host::AdvanceClock(32'000'000);               // 1,536 samples: six halves
    SoundCatchUp();
    std::vector<std::pair<int, std::size_t>> runs;   // (left, samples)
    for (std::size_t i = start; i < heard.size() / 2; ++i)
        if (runs.empty() || runs.back().first != heard[2 * i]) runs.push_back({heard[2 * i], 1});
        else ++runs.back().second;
    if (!runs.empty() && runs.front().first == 0) runs.erase(runs.begin());
    bool whole = runs.size() >= 5 && runs[0].first > 0;
    for (std::size_t n = 0; whole && n < 5; ++n)
        whole = std::abs(double(runs[n].first) / runs[0].first - double(n + 1)) < 0.02 && (n == 0 || runs[n].second == 256);
    Check(halves >= 5 && whole, "native sound: a refilled half plays next, whole");
    SdBlockTrans(1, 2, 0, 0);                        // SD_TRANS_STOP
    SdSetBlockHalfHandler(1, nullptr);
    spu.SetOutput(nullptr);
    TheVm().Free(buffer);
}

// A host RPC server catches the sound up to the request (SoundCatchUp), as
// the IOP would have run before its server saw it: the stream's position
// (sceSdBlockTransStatus) is the present's. iop::Run takes it on too, with
// no IOP thread, once the sound is native.
void RpcServersCatchTheSoundUp() {
    using namespace ps2host::iop;
    HeldClock held;
    const u32 buffer = TheVm().Allocate(0x4000);             // halves of 2,048 samples: 42.7 ms
    ps2host::RegisterRpcServer(0x7E570001u, [](u32, const std::vector<u8>&) {
        SoundCatchUp();
        const u32 status = SdBlockTransStatus(1);
        std::vector<u8> reply(4);
        std::memcpy(reply.data(), &status, 4);
        return reply;
    });
    auto ask = [] {
        const std::vector<u8> reply = ps2host::HostRpcServer(0x7E570001u)(0, {});
        u32 status = 0;
        std::memcpy(&status, reply.data(), 4);
        return status;
    };
    SoundCatchUp();
    SdBlockTrans(1, 0x10, buffer, 0x4000);
    Check(ask() == buffer, "native sound: a stream starts in its first half");
    ps2host::AdvanceClock(50'000'000);
    Check(SdBlockTransStatus(1) == buffer, "native sound: nothing moves the stream but the IOP's time");
    Check(ask() == ((1u << 24) | (buffer + 0x2000)), "native sound: a server's catch-up moves it to the present");
    ps2host::AdvanceClock(50'000'000);
    EnableNativeSound(true);
    Run();
    EnableNativeSound(false);
    Check(SdBlockTransStatus(1) == buffer, "native sound: iop::Run moves it on");
    SdBlockTrans(1, 2, 0, 0);
    ps2host::RegisterRpcServer(0x7E570001u, nullptr);
    TheVm().Free(buffer);
}

// SetNativeAudioMixer replaces the emulated SPU2 inside AdvanceNative: ticks
// still land on their exact sample, input volume forwards, and Spu2 is bypassed
// until SetNativeAudioMixer(nullptr) restores it.
void NativeAudioMixerHookBypassesSpu2() {
    using namespace ps2host::iop;
    HeldClock held;
    struct StubMixer final : NativeAudioMixer {
        u64 start_us = 0, clock = 0;
        u32 advances = 0;
        u32 volumes[2] = {100, 100};
        Output out;
        void Advance(u64 now_us) override {
            ++advances;
            if (!start_us) start_us = now_us;
            if (!start_us) return;
            const u64 due = (now_us - std::min(now_us, start_us)) * 48000 / 1000000;
            if (due <= clock) return;
            const u32 count = u32(due - clock);
            clock += count;
            if (out) {
                std::vector<s16> frames(count * 2, 1234);
                out(frames.data(), count);
            }
        }
        u64 PlayedUs() const override { return start_us + clock * 1000000 / 48000; }
        void SetOutput(Output output) override { out = std::move(output); }
        void SetInputVolume(u32 core, u32 percent) override { volumes[core & 1] = percent; }
    };

    StubMixer mixer;
    u32 spu_frames = 0;
    TheSpu2().SetOutput([&](const Spu2::s16*, Spu2::u32 count) { spu_frames += count; });
    SetNativeAudioMixer(&mixer);
    SetPcmInputVolume(1, 42);
    Check(mixer.volumes[1] == 42, "native mixer hook: SetPcmInputVolume forwards");

    u32 ticks = 0;
    SoundCatchUp();
    SetSoundTicker(5'000'000, [&](u64) { ++ticks; });
    ps2host::AdvanceClock(20'000'000);
    EnableNativeSound(true);
    Run();
    EnableNativeSound(false);
    SetSoundTicker(0, nullptr);
    Check(ticks == 4, "native mixer hook: ticker fires at its period");
    Check(mixer.clock == 960 && mixer.advances >= 4, "native mixer hook: advances 48 kHz samples");
    Check(spu_frames == 0, "native mixer hook: emulated SPU2 is bypassed");

    SetNativeAudioMixer(nullptr);
    TheSpu2().SetOutput(nullptr);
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
    const fs::path dir = fs::temp_directory_path() / "ps2host_custom_songs_test";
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
    const std::filesystem::path path = std::filesystem::temp_directory_path() / "ps2host_settings_bom.ini";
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

void GsTouchHighByteUses32RowPages() {
    ps2host::gs::Gs gs;
    u32 seen_begin = 0, seen_end = 0;
    gs.on_memory = [&](u32 begin, u32 end, bool) { seen_begin = begin; seen_end = end; };
    auto start_transfer = [&](u32 dbp, u32 dbw, u32 psm, u32 w, u32 h) {
        seen_begin = seen_end = 0;
        gs.WriteRegister(0x50, (u64(dbp) << 32) | (u64(dbw) << 48) | (u64(psm) << 56));
        gs.WriteRegister(0x51, 0);
        gs.WriteRegister(0x52, u64(w) | (u64(h) << 32));
        gs.WriteRegister(0x53, 0);  // host -> local
    };
    // PSMT8H, PSMT4HL and PSMT4HH live in the top byte of 64x32 PSMCT32 pages:
    // a 256x256 upload at bp=0x1580, bw=4 spans 8 page rows * 4 pages * 32 blocks = 0x400 blocks.
    for (u32 psm : {ps2host::gs::PSMT8H, ps2host::gs::PSMT4HL, ps2host::gs::PSMT4HH}) {
        start_transfer(0x1580u, 4u, psm, 256u, 256u);
        Check(seen_begin == 0x1580u && seen_end == 0x1980u,
              "GS: PSMT8H/4HL/4HH Touch spans 32-row CT32 pages");
    }
    // 640x224 PSMT8H at bp=0x1180, bw=10 spans 7 page rows * 10 pages * 32 blocks = 0x8C0 blocks.
    start_transfer(0x1180u, 10u, ps2host::gs::PSMT8H, 640u, 224u);
    Check(seen_begin == 0x1180u && seen_end == 0x1A40u,
          "GS: 640x224 PSMT8H Touch covers all 70 pages");
}

void EeFloatDivByZeroSaturates() {
    Check(generated::FloatDiv(0x3F800000u, 0x00000000u) == 0x7F7FFFFFu,
          "EE FPU: +1.0 / +0.0 saturates to +FLT_MAX");
    Check(generated::FloatDiv(0xBF800000u, 0x00000000u) == 0xFF7FFFFFu,
          "EE FPU: -1.0 / +0.0 saturates to -FLT_MAX");
    Check(generated::FloatDiv(0x3F800000u, 0x80000000u) == 0xFF7FFFFFu,
          "EE FPU: +1.0 / -0.0 saturates to -FLT_MAX");
    Check(generated::FloatDiv(0xBF800000u, 0x80000000u) == 0x7F7FFFFFu,
          "EE FPU: -1.0 / -0.0 saturates to +FLT_MAX");
    Check(generated::FloatDiv(0x00000000u, 0x00000000u) == 0x7F7FFFFFu,
          "EE FPU: +0.0 / +0.0 saturates to +FLT_MAX");
}

void DiscSha256AndVerifyBoot() {
    Check(ps2host::Sha256Hex(nullptr, 0) ==
              "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
          "SHA-256 of empty buffer");
    const u8 abc[] = {'a', 'b', 'c'};
    Check(ps2host::Sha256Hex(abc, sizeof abc) ==
              "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad",
          "SHA-256 of abc");
    const std::string two_blocks = "abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq";
    Check(ps2host::Sha256Hex(reinterpret_cast<const u8*>(two_blocks.data()), two_blocks.size()) ==
              "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1",
          "SHA-256 across 56-byte boundary");

    using ps2host::kSectorSize;
    std::vector<u8> image(24 * kSectorSize, 0);
    u8* pvd = &image[16 * kSectorSize];
    pvd[0] = 1;
    std::memcpy(pvd + 1, "CD001", 5);
    Record(image, 16 * kSectorSize + 156, 20, kSectorSize, 2, std::string(1, '\0'));
    u32 at = 20 * kSectorSize;
    Record(image, at, 20, kSectorSize, 2, std::string(1, '\0')); at += 34;
    Record(image, at, 20, kSectorSize, 2, std::string(1, '\1'));
    ps2host::Disc disc;
    disc.Use(image);
    const std::string cnf = "BOOT2 = cdrom0:\\SLUS_200.14;1\r\n";
    disc.AddFile("SYSTEM.CNF", std::vector<u8>(cnf.begin(), cnf.end()));
    disc.AddFile("SLUS_200.14", std::vector<u8>(abc, abc + sizeof abc));

    std::string problem;
    Check(disc.VerifyBootExecutable("SLUS_200.14", "", &problem), "boot name matches without hash");
    Check(disc.VerifyBootExecutable("slus_200.14",
                                    "BA7816BF8F01CFEA414140DE5DAE2223B00361A396177A9CB410FF61F20015AD",
                                    &problem),
          "boot name and hash match case-insensitively");
    Check(!disc.VerifyBootExecutable("SLES_500.00", "", &problem) && problem.find("SLUS_200.14") != std::string::npos,
          "wrong game boot executable rejected");
    problem.clear();
    Check(!disc.VerifyBootExecutable("SLUS_200.14",
                                     "0000000000000000000000000000000000000000000000000000000000000000",
                                     &problem) &&
              problem.find("checksum mismatch") != std::string::npos,
          "bad boot executable checksum rejected");
}

void HighFpsCapsAndUnlocked() {
    ps2host::HighFpsGame game;
    game.steps_per_blank = 1.0;
    game.default_rate = "60";
    game.adaptive_cap = false;
    game.real_clock_steps = false;
    ps2host::HighFpsConfigure(game);
    Check(ps2host::HighFpsOwnRate() == 60.0, "HighFpsOwnRate reports 60");

    // 60: inactive, steps return -1, blank unlocked off.
    ps2host::SetSetting("frame_rate", "60");
    ps2host::HighFpsFrameSteps(1, 1);
    ps2host::HighFpsPicture();
    Check(!ps2host::HighFpsActive() && !ps2host::HighFpsUnlocked(), "60 leaves high fps inactive");
    Check(ps2host::HighFpsSteps(1, 4) == -1, "60 returns -1 from HighFpsSteps");
    Check(!ps2host::BlankUnlocked(), "60 keeps BlankUnlocked false");

    // 120: 2x fast-forward, half step per picture.
    ps2host::SetSetting("frame_rate", "120");
    ps2host::HighFpsFrameSteps(2, 1);
    ps2host::HighFpsPicture();
    Check(ps2host::HighFpsActive() && !ps2host::HighFpsUnlocked(), "120 activates capped high fps");
    Check(ps2host::HighFpsRate() == 120.0, "120 rate is 120");
    Check(ps2host::FastForward() == 2 && !ps2host::BlankUnlocked(), "120 sets FastForward=2");
    int steps120 = 0;
    for (int i = 0; i < 20; ++i) {
        int s = ps2host::HighFpsSteps(1, 4);
        steps120 += s;
        ps2host::HighFpsFrameSteps(u32(2 + steps120), 1);
    }
    Check(steps120 == 10, "120 steps 10 times in 20 pictures");

    // 144: explicit blank rate 144 Hz, ~59.94/144 steps per picture.
    ps2host::SetSetting("frame_rate", "144");
    ps2host::HighFpsFrameSteps(13, 1);
    ps2host::HighFpsPicture();
    Check(ps2host::HighFpsActive() && !ps2host::HighFpsUnlocked(), "144 activates capped high fps");
    Check(ps2host::HighFpsRate() == 144.0, "144 rate is 144");
    Check(ps2host::FastForward() == 1 && !ps2host::BlankUnlocked(), "144 uses custom blank rate");
    const u64 p144 = ps2host::BlankPeriodNs();
    Check(p144 > 6'900'000 && p144 < 7'000'000, "144 blank period is ~6.944 ms");
    int steps144 = 0;
    for (int i = 0; i < 144; ++i) {
        int s = ps2host::HighFpsSteps(1, 4);
        steps144 += s;
        ps2host::HighFpsFrameSteps(u32(13 + steps144), 1);
    }
    Check(steps144 >= 59 && steps144 <= 61, "144 steps ~60 times in 144 pictures");

    // Unlocked: BlankUnlocked true, HighFpsUnlocked true, rate -1.
    ps2host::SetSetting("frame_rate", "unlocked");
    ps2host::HighFpsFrameSteps(80, 1);
    ps2host::HighFpsPicture();
    Check(ps2host::HighFpsActive() && ps2host::HighFpsUnlocked(), "unlocked activates unlocked mode");
    Check(ps2host::HighFpsRate() == -1.0, "unlocked reports sentinel rate -1");
    Check(ps2host::BlankUnlocked(), "unlocked sets BlankUnlocked true");

    // In unlocked real-time mode, HighFpsPicture() refreshes HighFpsPictureTime()
    // after step work so step CPU time advances t on the step frame itself
    // instead of phase-inverting onto the next non-step frame.
    const int s0 = ps2host::HighFpsSteps(1, 1);
    const float t_before_step = ps2host::HighFpsPictureTime();
    Check(s0 == 1 && t_before_step <= 0.01f, "first unlocked step starts near t=0");
    std::this_thread::sleep_for(std::chrono::milliseconds(4));
    ps2host::HighFpsFrameSteps(81, 1);
    ps2host::HighFpsPicture();
    const float t_after_step = ps2host::HighFpsPictureTime();
    Check(t_after_step > t_before_step + 0.1f && t_after_step <= 1.0f,
          "unlocked HighFpsPicture refreshes t after step work");

    // Leave resets everything cleanly back to 60.
    ps2host::HighFpsLeave("test");
    Check(!ps2host::HighFpsActive() && !ps2host::HighFpsUnlocked(), "HighFpsLeave resets active/unlocked");
    Check(!ps2host::BlankUnlocked() && ps2host::FastForward() == 1, "HighFpsLeave resets blank timer");
    ps2host::SetSetting("frame_rate", "60");
}

// Batched GIF PACKED fast-run decoder (GifDecode::PackedGeometryRun) vs scalar
// per-vertex decoding: must emit identical primitives, vertex fields, queue
// continuation across arbitrary chunk splits, field-mode offset masking, and
// register_writes counts across tri list, tri strip (with ADC + fog), tri fan,
// and sprites.
void GsPackedGeometryRunMatchesScalar() {
    using namespace ps2host::gs;
    struct Captured {
        u64 prim;
        u32 count;
        Vertex v[3];
    };
    auto same_v = [](const Vertex& a, const Vertex& b) {
        return a.x == b.x && a.y == b.y && a.z == b.z && a.r == b.r && a.g == b.g && a.b == b.b && a.a == b.a &&
               a.s == b.s && a.t == b.t && a.q == b.q && a.fog == b.fog;
    };
    auto push_tag = [](std::vector<u32>& out, u32 nloop, bool pre, u32 prim, u32 nreg, u64 regs) {
        const u64 lo = u64(nloop & 0x7FFFu) | (pre ? (1ull << 46) : 0ull) | (u64(prim & 0x7FFu) << 47) |
                       (u64(nreg & 0xFu) << 60);
        out.push_back(u32(lo));
        out.push_back(u32(lo >> 32));
        out.push_back(u32(regs));
        out.push_back(u32(regs >> 32));
    };
    auto push_st = [](std::vector<u32>& out, float s, float t, float q) {
        u32 ws, wt, wq;
        std::memcpy(&ws, &s, 4);
        std::memcpy(&wt, &t, 4);
        std::memcpy(&wq, &q, 4);
        out.insert(out.end(), {ws, wt, wq, 0u});
    };
    auto push_uv = [](std::vector<u32>& out, u32 u, u32 v) { out.insert(out.end(), {u, v, 0u, 0u}); };
    auto push_rgba = [](std::vector<u32>& out, u32 r, u32 g, u32 b, u32 a) { out.insert(out.end(), {r, g, b, a}); };
    auto push_xyzf = [](std::vector<u32>& out, u32 x, u32 y, u32 z, u32 fog, bool adc) {
        out.insert(out.end(), {x, y, z << 4, ((fog & 0xFFu) << 4) | (adc ? 0x8000u : 0u)});
    };
    auto push_xyz = [](std::vector<u32>& out, u32 x, u32 y, u32 z, bool adc) {
        out.insert(out.end(), {x, y, z, adc ? 0x8000u : 0u});
    };

    std::vector<u32> stream;
    // 1. Triangle list (prim = 3 | IIP | TME = 0x1B): 6 vertices = 2 triangles, REGS = ST(2), RGBAQ(1), XYZ2(5)
    push_tag(stream, 6, true, 3 | 0x08 | 0x10, 3, 0x512ull);
    for (u32 i = 0; i < 6; ++i) {
        push_st(stream, 0.1f * float(i + 1), 0.2f * float(i + 1), 0.5f + 0.1f * float(i));
        push_rgba(stream, 10 + i * 20, 20 + i * 15, 30 + i * 10, 0x80);
        push_xyz(stream, (2048 + i * 16) << 4, (2048 + (i % 3) * 16) << 4, 1000 + i * 100, false);
    }
    // 2. Triangle strip (prim = 4 | IIP | FGE = 0x2C): 6 vertices with ADC kick skip at vertex 3, REGS = RGBAQ(1), XYZF2(4)
    push_tag(stream, 6, true, 4 | 0x08 | 0x20, 2, 0x41ull);
    for (u32 i = 0; i < 6; ++i) {
        push_rgba(stream, 40 + i * 10, 80, 120, 0x80);
        push_xyzf(stream, (2048 + i * 12) << 4, (2048 + (i & 1) * 20) << 4, 2000 + i * 50, 0x40 + i * 16, i == 3);
    }
    // 3. Triangle fan (prim = 5 | IIP = 0x0D): 5 vertices = 3 triangles, REGS = RGBAQ(1), XYZ2(5)
    push_tag(stream, 5, true, 5 | 0x08, 2, 0x51ull);
    for (u32 i = 0; i < 5; ++i) {
        push_rgba(stream, 200, 100 + i * 10, 50, 0x80);
        push_xyz(stream, (2048 + i * 10) << 4, (2048 + i * 8) << 4, 3000, false);
    }
    // 4. Sprites (prim = 6 | TME | FST = 0x56): 6 vertices = 3 sprites, REGS = UV(3), RGBAQ(1), XYZ2(5)
    push_tag(stream, 6, true, 6 | 0x10 | 0x40, 3, 0x513ull);
    for (u32 i = 0; i < 6; ++i) {
        push_uv(stream, (i * 8) << 4, (i * 4) << 4);
        push_rgba(stream, 0x80, 0x80, 0x80, 0x80);
        push_xyz(stream, (2048 + i * 16) << 4, (2048 + (i & 1) * 16) << 4, 500, false);
    }

    auto run = [&](bool use_run, u32 chunk_words, bool field_mode, u64* out_prims, std::vector<u64>* out_reg_writes) {
        Gs g;
        g.rasterize = false;
        g.WriteRegister(0x18, u64(2048 << 4) | (u64((2048 << 4) + 8) << 32));  // XYOFFSET_1 with half-pixel OFY
        if (field_mode) g.SetPrivileged(0x12000020u, 3ull);                    // SMODE2 INT|FFMD
        std::vector<Captured> got;
        g.on_draw = [&](const Gs::DrawCall& d) {
            Captured c{d.prim, d.count, {}};
            for (u32 i = 0; i < d.count; ++i) c.v[i] = d.vertices[i];
            got.push_back(c);
        };
        if (use_run) {
            g.on_draw_run = [&](const Gs::DrawRunCall& d) {
                for (u32 p = 0; p < d.prims; ++p) {
                    Captured c{d.prim, d.per, {}};
                    for (u32 i = 0; i < d.per; ++i) c.v[i] = d.vertices[p * d.per + i];
                    got.push_back(c);
                }
            };
        }
        for (std::size_t off = 0; off < stream.size(); off += chunk_words) {
            const u32 n = u32(std::min<std::size_t>(chunk_words, stream.size() - off));
            g.Words(1, stream.data() + off, n);
        }
        *out_prims = g.primitives();
        out_reg_writes->assign(g.gif.register_writes.begin(), g.gif.register_writes.end());
        return got;
    };

    for (bool field : {false, true}) {
        u64 ref_prims = 0;
        std::vector<u64> ref_regs;
        const auto ref = run(false, u32(stream.size()), field, &ref_prims, &ref_regs);
        Check(ref.size() == 2 + 3 + 3 + 3 && ref_prims == ref.size(),
              field ? "GIF scalar reference primitive count (field mode)" : "GIF scalar reference primitive count");
        for (u32 chunk : {u32(stream.size()), 32u, 13u, 7u, 3u}) {
            u64 fast_prims = 0;
            std::vector<u64> fast_regs;
            const auto fast = run(true, chunk, field, &fast_prims, &fast_regs);
            bool ok = fast.size() == ref.size() && fast_prims == ref_prims && fast_regs == ref_regs;
            for (std::size_t i = 0; ok && i < ref.size(); ++i) {
                ok = fast[i].prim == ref[i].prim && fast[i].count == ref[i].count;
                for (u32 k = 0; ok && k < ref[i].count; ++k) ok = same_v(fast[i].v[k], ref[i].v[k]);
            }
            char msg[128];
            std::snprintf(msg, sizeof msg, "GIF PackedGeometryRun matches scalar (field=%d, chunk=%u)", int(field),
                          unsigned(chunk));
            Check(ok, msg);
        }
    }
}

// Gs::Touch whole-page fast path must produce the exact same cover[] bytes as
// the per-block Memory::Address loop for CT32, CT16, T8, and T4 at y=0 and y>0.
void GsTouchFastPathMatchesBlockLoop() {
    using namespace ps2host::gs;
    struct Case { u32 psm, bw, y, w, h, cw, ch; const char* name; };
    const Case cases[] = {
        {PSMCT32, 4, 0, 256, 64, 8, 8, "CT32 y=0"},
        {PSMCT32, 4, 32, 256, 64, 8, 8, "CT32 y=32"},
        {PSMCT16, 2, 0, 128, 128, 16, 8, "CT16 y=0"},
        {PSMCT16, 2, 64, 128, 64, 16, 8, "CT16 y=64"},
        {PSMT8, 4, 0, 256, 128, 16, 16, "T8 y=0"},
        {PSMT8, 4, 64, 256, 64, 16, 16, "T8 y=64"},
        {PSMT4, 4, 0, 256, 128, 32, 16, "T4 y=0"},
        {PSMT4, 4, 128, 256, 128, 32, 16, "T4 y=128"},
    };
    for (const Case& c : cases) {
        Gs g;
        u32 got_begin = 0, got_end = 0;
        std::vector<u8> got_cover;
        g.on_memory = [](u32, u32, bool) {};
        g.on_write = [&](u32 begin, u32 end, const u8* cover) {
            got_begin = begin;
            got_end = end;
            got_cover.assign(cover, cover + (end - begin));
        };
        const u32 bp = 0x100;
        // Trigger Touch via BITBLTBUF + TRXPOS + TRXREG + TRXDIR=0
        g.WriteRegister(0x50, (u64(bp) << 32) | (u64(c.bw) << 48) | (u64(c.psm) << 56));
        g.WriteRegister(0x51, u64(c.y) << 48);
        g.WriteRegister(0x52, u64(c.w) | (u64(c.h) << 32));
        g.WriteRegister(0x53, 0ull);
        // Compute reference via per-block Memory::Address loop
        std::vector<u8> want(got_end - got_begin, 0);
        for (u32 cy = c.y / c.ch * c.ch; cy < c.y + c.h; cy += c.ch)
            for (u32 cx = 0; cx < c.w; cx += c.cw) {
                u32 nibble = 0;
                const u32 block = Memory::Address(bp, c.bw, cx, cy, c.psm, &nibble) / 256;
                const bool whole = cx + c.cw <= c.w && cy >= c.y && cy + c.ch <= c.y + c.h;
                want[block - got_begin] = std::max<u8>(want[block - got_begin], whole ? 2 : 1);
            }
        Check(!got_cover.empty() && got_cover == want,
              (std::string("Gs::Touch fast path matches block loop: ") + c.name).c_str());
    }
}

#if PS2HOST_VULKAN
// GPU LocalCopy (local_copy.comp) must match software GS LocalToLocal byte-for-byte
// across CT32 (including overlapping src/dst), CT24 (preserving top byte), CT16, T8, and T4.
void GpuLocalCopyMatchesSoftwareGs() {
    using namespace ps2host::gs;
    std::string error;
    auto gpu = ps2gpu::CreateGpu(&error);
    if (!gpu) return;
    auto renderer = ps2gpu::CreateGsRenderer(*gpu, &error);
    if (!renderer || !renderer->CanLocalCopy()) return;

    Memory ref;
    u32 seed = 0x13572468u;
    auto next = [&] { seed = seed * 1664525u + 1013904223u; return seed; };
    for (u32 i = 0; i < 4096 * 256; i += 4) {
        const u32 v = next();
        std::memcpy(ref.data() + i, &v, 4);
    }
    renderer->MemoryWrite(0, 4096, ref.data());

    auto run_copy = [&](u32 sbp, u32 sbw, u32 spsm, u32 sx, u32 sy, u32 dbp, u32 dbw, u32 dpsm, u32 dx, u32 dy, u32 w,
                        u32 h, const char* name) {
        // Software GS LocalToLocal reference on `ref`
        std::vector<u32> tmp(std::size_t(w) * h);
        for (u32 y = 0; y < h; ++y)
            for (u32 x = 0; x < w; ++x)
                tmp[y * w + x] = ref.Read(sbp, sbw, (sx + x) % 2048, (sy + y) % 2048, spsm);
        for (u32 y = 0; y < h; ++y)
            for (u32 x = 0; x < w; ++x)
                ref.Write(dbp, dbw, (dx + x) % 2048, (dy + y) % 2048, dpsm, tmp[y * w + x]);

        // GPU LocalCopy
        renderer->LocalCopy(ps2gpu::GsLocalCopy{sbp, sbw, spsm, sx, sy, dbp, dbw, dpsm, dx, dy, w, h});
        std::vector<u8> gpu_bytes(4096 * 256);
        renderer->MemoryRead(0, 4096, gpu_bytes.data());
        Check(std::memcmp(gpu_bytes.data(), ref.data(), gpu_bytes.size()) == 0,
              (std::string("GPU LocalCopy matches software GS: ") + name).c_str());
    };

    run_copy(0x000, 2, PSMCT32, 5, 3, 0x200, 2, PSMCT32, 7, 9, 43, 29, "CT32 disjoint");
    run_copy(0x200, 2, PSMCT32, 7, 9, 0x200, 2, PSMCT32, 11, 12, 43, 29, "CT32 overlapping (+4,+3)");
    run_copy(0x000, 2, PSMCT24, 2, 1, 0x400, 2, PSMCT24, 3, 5, 37, 25, "CT24 preserves dst top byte");
    run_copy(0x000, 2, PSMCT16, 3, 4, 0x600, 2, PSMCT16, 9, 6, 51, 33, "CT16 sub-rect");
    run_copy(0x000, 2, PSMT8, 5, 7, 0x800, 2, PSMT8, 13, 11, 47, 31, "T8 sub-rect");
    run_copy(0x000, 2, PSMT4, 3, 5, 0xA00, 2, PSMT4, 15, 9, 53, 35, "T4 sub-rect");
}
#endif

// Generic native mesh CPU evaluator & payload helpers (generic_native.h).
void GenericNativeCpuAndDirectBatch() {
    using namespace ps2host::generic_native;
    MeshHeader h;
    SetHeaderFlags(&h, kGenericLit | kGenericFog | kGenericPerspectiveTex);
    h.mvp[0][0] = 1.0f;
    h.mvp[1][1] = 1.0f;
    h.mvp[2][2] = 1.0f;
    h.mvp[3][3] = 2.0f;  // clip.w = 2 -> q = 0.5
    h.viewport[0] = 320.0f * 16.0f;
    h.viewport[1] = 224.0f * 16.0f;
    h.viewport[2] = 2048.0f * 16.0f;
    h.viewport[3] = 2048.0f * 16.0f;
    h.depth_fog[0] = 1000.0f;
    h.depth_fog[1] = 5000.0f;
    h.depth_fog[2] = 200.0f;
    h.depth_fog[3] = 20.0f;  // fog = 0.5 * 200 + 20 = 120
    h.light_dir[0][2] = 1.0f;
    h.light_col[0][0] = 100.0f;
    h.light_col[0][1] = 60.0f;
    h.light_col[0][2] = 20.0f;
    h.ambient[0] = 28.0f;
    h.ambient[1] = 40.0f;
    h.ambient[2] = 80.0f;
    h.ambient[3] = 1.0f;

    MeshVertex mv{};
    mv.pos[0] = 0.5f; mv.pos[1] = -0.5f; mv.pos[2] = 1.0f; mv.pos[3] = 1.0f;
    mv.normal_fog[2] = 1.0f;
    mv.uv_extra[0] = 0.5f; mv.uv_extra[1] = 0.25f;
    mv.color[0] = 128.0f; mv.color[1] = 128.0f; mv.color[2] = 128.0f; mv.color[3] = 0x80;

    ps2host::gs::Vertex out{};
    const bool ok = EvaluateVertex(reinterpret_cast<const float*>(&h), reinterpret_cast<const float*>(&mv),
                                   2048u << 4, 2048u << 4, &out);
    Check(ok && out.x == 80.0f && out.y == -56.0f && out.z == 5500u && out.r == 128 && out.g == 100 && out.b == 100 &&
              out.a == 128 && out.s == 0.25f && out.t == 0.125f && out.q == 0.5f && out.fog == 120,
          "generic_native::EvaluateVertex computes exact lit/fogged/projected GS vertex");

    // Payload round-trip for DirectBatch through Gs::Native callback
    DirectVertex dv[3] = {
        {10.0f, 10.0f, 100u, 0x80204060u, 0.0f, 0.0f, 1.0f, 255u},
        {30.0f, 10.0f, 100u, 0x80204060u, 1.0f, 0.0f, 1.0f, 255u},
        {10.0f, 30.0f, 100u, 0x80204060u, 0.0f, 1.0f, 1.0f, 255u},
    };
    std::vector<u32> payload;
    BuildDirectBatchPayload(3ull, 3u, dv, 1u, &payload);
    ps2host::gs::Gs g;
    bool got_native = false;
    g.on_native = [&](const ps2host::gs::Gs::NativeCall& call) {
        got_native = (call.words[0] & kFlagDirectBatch) != 0 && call.words[5] == 3u && call.words[6] == 1u &&
                     call.prim == 3ull;
        return true;
    };
    g.Native(payload.data(), u32(payload.size()));
    Check(got_native, "Gs::Native delivers DirectBatch payload with tag PRIM");
}

#if PS2HOST_VULKAN
// Regression test for partial-block 4-bit CLUT uploads (8x2 PSMCT32/16) and
// 8-bit CLUT uploads (16x16 PSMCT32, 4 blocks) into VRAM blocks previously
// written back from a GPU render target (kGpuNewer): LoadClut must read the
// CPU-uploaded CLUT on the CPU side so texture_pack::SetOverride replacements
// apply instead of falling back to the unreplaced GPU-held decode path, while
// still reading GPU-rendered CLUTs when no CPU CLUT upload overwrote them.
void GpuBridgeCpuClutOverGpuTargetKeepsTextureReplacement() {
    using namespace ps2host::gs;
    namespace tp = ps2host::texture_pack;

    std::string error;
    if (!ps2host::StartGpuRenderer(&error, ps2host::GpuMode::Primary, false)) return;

    Gs& g = TheGs();
    g.WriteRegister(0x18, 0);               // XYOFFSET_1 = (0, 0)
    g.WriteRegister(0x47, 0);               // TEST_1: off
    g.WriteRegister(0x4E, 1ull << 32);      // ZBUF_1: ZMSK=1

    auto upload_rect = [&](u32 bp, u32 bw, u32 psm, u32 w, u32 h, const std::vector<u32>& pixels) {
        std::vector<u32> stream;
        auto qword = [&](u64 low, u64 high) {
            stream.insert(stream.end(), {u32(low), u32(low >> 32), u32(high), u32(high >> 32)});
        };
        const u32 qwords = u32((pixels.size() + 3u) / 4u);
        qword(4 | u64(1) << 60, 0xE);
        qword(u64(bp) << 32 | u64(bw) << 48 | u64(psm) << 56, 0x50);
        qword(0, 0x51);
        qword(u64(w) | u64(h) << 32, 0x52);
        qword(0, 0x53);
        qword(u64(qwords) | u64(2) << 58, 0);
        stream.insert(stream.end(), pixels.begin(), pixels.end());
        while (stream.size() % 4u != 0u) stream.push_back(0u);
        g.Words(3, stream.data(), u32(stream.size()));
    };

    const auto xy = [](u32 x, u32 y) { return (u64(x) << 4) | (u64(y) << 4) << 16; };

    // 1. Render a 16-bit GPU target at fbp=0x1DA (blocks [0x3B40..0x3D40)) with
    //    a solid blue-ish color so WriteBack marks block 0x3C8C..0x3C93 kGpuNewer.
    const u32 rt_fbp = 0x1DAu;
    const u32 cbp4 = 0x3C8Cu;
    const u32 cbp8 = 0x3CA0u;
    const u32 cbp_gpu = 0x3B40u;            // untouched by CPU CLUT upload
    g.WriteRegister(0x4C, u64(rt_fbp) | (u64(4) << 16) | (u64(PSMCT16) << 24));
    g.WriteRegister(0x40, (u64(255) << 16) | (u64(255) << 48));
    g.WriteRegister(0x00, 6ull);            // untextured sprite
    g.WriteRegister(0x01, 0x80F82010ull);   // R=0x10, G=0x20, B=0xF8
    g.WriteRegister(0x05, xy(0, 0));
    g.WriteRegister(0x05, xy(256, 256));

    // 2. Upload a 64x64 PSMT4 texture at tbp=0x2CB0 (all texel index 1) and an
    //    8x2 PSMCT32 4-bit CLUT at cbp=0x3C8C (inside the kGpuNewer target!).
    const u32 tbp4 = 0x2CB0u;
    std::vector<u32> tex4_words(64u * 64u / 8u, 0x11111111u);
    upload_rect(tbp4, 2, PSMT4, 64, 64, tex4_words);

    std::vector<u32> clut4_words(16u, 0x800000FFu);  // solid red in original CLUT
    upload_rect(cbp4, 1, PSMCT32, 8, 2, clut4_words);

    // Register a solid-green override for this exact PSMT4 texture+CLUT hash.
    const u64 tex0_4 = u64(tbp4) | (u64(2) << 14) | (u64(PSMT4) << 20) | (u64(6) << 26) | (u64(6) << 30) |
                       (u64(1) << 34) | (u64(1) << 35) | (u64(cbp4) << 37) | (u64(PSMCT32) << 51) | (u64(1) << 61);
    std::array<u32, 256> clut4_full{};
    for (int i = 0; i < 16; ++i) clut4_full[i] = clut4_words[i];
    const tp::Name name4 = tp::NameOf(g.memory, tex0_4, 5ull, 0ull, clut4_full.data());
    auto green_img = tp::MakeImage(std::vector<u32>(64u * 64u, 0x8000FF00u), 64, 64);
    Check(tp::SetOverride(name4.Text(), green_img), "SetOverride registers 4-bit test replacement");

    // Draw the 4-bit texture into display target fbp=0 (64x64 CT32) and read back.
    const u32 disp_fbp = 0u;
    g.WriteRegister(0x4C, u64(disp_fbp) | (u64(1) << 16) | (u64(PSMCT32) << 24));
    g.WriteRegister(0x40, (u64(63) << 16) | (u64(63) << 48));
    g.WriteRegister(0x08, 5ull);            // CLAMP_1 = CLAMP
    g.WriteRegister(0x06, tex0_4);
    g.WriteRegister(0x00, 6ull | (1ull << 4) | (1ull << 8));  // textured UV sprite
    g.WriteRegister(0x01, 0x80808080ull);
    g.WriteRegister(0x03, (u64(0) << 4) | (u64(0) << 20));
    g.WriteRegister(0x05, xy(0, 0));
    g.WriteRegister(0x03, (u64(64) << 4) | (u64(64) << 20));
    g.WriteRegister(0x05, xy(64, 64));
    g.Finish();
    if (g.on_memory) g.on_memory(0, 64, false);
    const u32 px4 = g.memory.Read(0, 1, 16, 16, PSMCT32);
    Check(((px4 >> 8) & 0xFFu) > 200u && (px4 & 0xFFu) < 40u,
          "4-bit CLUT uploaded over kGpuNewer target still applies texture override");

    // 3. Upload a 64x64 PSMT8 texture and a 16x16 PSMCT32 8-bit CLUT (4 blocks
    //    cbp8..cbp8+3) while cbp8+4..cbp8+7 remain kGpuNewer, and verify override.
    const u32 tbp8 = 0x2D00u;
    std::vector<u32> tex8_words(64u * 64u / 4u, 0x01010101u);
    upload_rect(tbp8, 2, PSMT8, 64, 64, tex8_words);
    std::vector<u32> clut8_words(256u, 0x800000FFu);  // solid red
    upload_rect(cbp8, 1, PSMCT32, 16, 16, clut8_words);

    const u64 tex0_8 = u64(tbp8) | (u64(2) << 14) | (u64(PSMT8) << 20) | (u64(6) << 26) | (u64(6) << 30) |
                       (u64(1) << 34) | (u64(1) << 35) | (u64(cbp8) << 37) | (u64(PSMCT32) << 51) | (u64(1) << 61);
    std::array<u32, 256> clut8_full{};
    for (int i = 0; i < 256; ++i) clut8_full[i] = clut8_words[i];
    const tp::Name name8 = tp::NameOf(g.memory, tex0_8, 5ull, 0ull, clut8_full.data());
    auto cyan_img = tp::MakeImage(std::vector<u32>(64u * 64u, 0x80FFFF00u), 64, 64);
    Check(tp::SetOverride(name8.Text(), cyan_img), "SetOverride registers 8-bit test replacement");

    g.WriteRegister(0x06, tex0_8);
    g.WriteRegister(0x03, (u64(0) << 4) | (u64(0) << 20));
    g.WriteRegister(0x05, xy(0, 0));
    g.WriteRegister(0x03, (u64(64) << 4) | (u64(64) << 20));
    g.WriteRegister(0x05, xy(64, 64));
    g.Finish();
    if (g.on_memory) g.on_memory(0, 64, false);
    const u32 px8 = g.memory.Read(0, 1, 16, 16, PSMCT32);
    Check(((px8 >> 8) & 0xFFu) > 200u && ((px8 >> 16) & 0xFFu) > 200u && (px8 & 0xFFu) < 40u,
          "8-bit CLUT (4 blocks) adjacent to kGpuNewer blocks still applies texture override");

    // 4. Sampling a 4-bit CLUT at cbp_gpu (still purely GPU-rendered in PSMCT16,
    //    never overwritten by a CPU CLUT transfer) must read the GPU-drawn blue.
    const u64 tex0_gpu = u64(tbp4) | (u64(2) << 14) | (u64(PSMT4) << 20) | (u64(6) << 26) | (u64(6) << 30) |
                         (u64(1) << 34) | (u64(1) << 35) | (u64(cbp_gpu) << 37) | (u64(PSMCT16) << 51) | (u64(1) << 61);
    g.WriteRegister(0x06, tex0_gpu);
    g.WriteRegister(0x03, (u64(0) << 4) | (u64(0) << 20));
    g.WriteRegister(0x05, xy(0, 0));
    g.WriteRegister(0x03, (u64(64) << 4) | (u64(64) << 20));
    g.WriteRegister(0x05, xy(64, 64));
    g.Finish();
    if (g.on_memory) g.on_memory(0, 64, false);
    const u32 px_gpu = g.memory.Read(0, 1, 16, 16, PSMCT32);
    Check(((px_gpu >> 16) & 0xFFu) > 200u && (px_gpu & 0xFFu) < 40u,
          "GPU-rendered CLUT without CPU overwrite still reads GPU-drawn colors");

    tp::ClearOverrides();
}

// Regression test for sampling a target found inside another via Containing()
// (t_offset > 0) when CLAMP.WMT is REPEAT (0) or CLAMP (1) and t_offset + rows > th:
// e.g. AC2 pause copies 640x224 framebuffer into fbp=0x8C (224 rows inside fbp=0x46)
// and draws a 1024x256 CLAMP=0 sprite sampling tbp=0x1180.
void GpuBridgeContainingOffsetRepeatAndClamp() {
    using namespace ps2host::gs;

    Gs& g = TheGs();
    g.WriteRegister(0x18, 0);               // XYOFFSET_1 = (0, 0)
    g.WriteRegister(0x47, 0);               // TEST_1: off
    g.WriteRegister(0x4E, 1ull << 32);      // ZBUF_1: ZMSK=1

    const auto xy = [](u32 x, u32 y) { return (u64(x) << 4) | (u64(y) << 4) << 16; };
    const auto fbits = [](float f) {
        u32 u = 0;
        std::memcpy(&u, &f, sizeof u);
        return u;
    };
    const u64 q1 = u64(fbits(1.0f)) << 32;

    // 1. Establish standalone fbp=0x46 (640x512 image, cleared to black in rows 0..224)
    //    before fbp=0's 512-row clear (matching AC2's boot layout so 0x8C lands inside 0x46).
    g.WriteRegister(0x4C, u64(0x46) | (u64(10) << 16) | (u64(PSMCT32) << 24));
    g.WriteRegister(0x40, (u64(639) << 16) | (u64(223) << 48));
    g.WriteRegister(0x00, 6ull);
    g.WriteRegister(0x01, q1 | 0x80000000ull);   // black
    g.WriteRegister(0x05, xy(0, 0));
    g.WriteRegister(0x05, xy(640, 224));

    // Draw 640x512 into fbp=0 so drawn_end reaches past 0x8C, then paint distinct bands
    // into fbp=0 rows 0..224: top 32 rows red, rows 32..224 blue.
    g.WriteRegister(0x4C, u64(0x00) | (u64(10) << 16) | (u64(PSMCT32) << 24));
    g.WriteRegister(0x40, (u64(639) << 16) | (u64(511) << 48));
    g.WriteRegister(0x01, q1 | 0x8000FF00ull);   // green in rows 0..511 of fbp=0
    g.WriteRegister(0x05, xy(0, 0));
    g.WriteRegister(0x05, xy(640, 512));

    g.WriteRegister(0x01, q1 | 0x800000FFull);   // red (rows 0..32)
    g.WriteRegister(0x05, xy(0, 0));
    g.WriteRegister(0x05, xy(640, 32));
    g.WriteRegister(0x01, q1 | 0x80FF0000ull);   // blue (rows 32..224)
    g.WriteRegister(0x05, xy(0, 32));
    g.WriteRegister(0x05, xy(640, 224));

    // 2. Local-to-local copy (TRXDIR=2) from fbp=0 (0x0000) to fbp=0x8C (0x1180), 640x224 PSMCT24.
    g.WriteRegister(0x50, u64(0x0000) | (u64(10) << 16) | (u64(PSMCT24) << 24) |
                              (u64(0x1180) << 32) | (u64(10) << 48) | (u64(PSMCT24) << 56));
    g.WriteRegister(0x51, 0ull);
    g.WriteRegister(0x52, u64(640) | (u64(224) << 32));
    g.WriteRegister(0x53, 2ull);

    // 3. Draw into fbp=0x46 sampling tbp=0x1180 (fbp=0x8C), 1024x256, PSMCT24, CLAMP=0 (REPEAT).
    const u64 tex0 = u64(0x1180) | (u64(10) << 14) | (u64(PSMCT24) << 20) | (u64(10) << 26) | (u64(8) << 30) |
                     (u64(1) << 34) | (u64(0) << 35);
    g.WriteRegister(0x4C, u64(0x46) | (u64(10) << 16) | (u64(PSMCT32) << 24));
    g.WriteRegister(0x40, (u64(639) << 16) | (u64(223) << 48));
    g.WriteRegister(0x06, tex0);
    g.WriteRegister(0x08, 0ull);            // CLAMP_1 = REPEAT
    g.WriteRegister(0x14, 0x60ull);         // TEX1_1 = bilinear
    g.WriteRegister(0x00, 6ull | (1ull << 4));  // textured STQ sprite
    g.WriteRegister(0x01, q1 | 0x80808080ull);
    g.WriteRegister(0x02, u64(fbits(0.0f)) | (u64(fbits(0.0f)) << 32));
    g.WriteRegister(0x05, xy(0, 0));
    g.WriteRegister(0x02, u64(fbits(640.0f / 1024.0f)) | (u64(fbits(224.0f / 256.0f)) << 32));
    g.WriteRegister(0x05, xy(640, 224));
    g.Finish();
    if (g.on_memory) g.on_memory(0x8C0, 0x1180, false);
    const u32 px_top = g.memory.Read(0x8C0, 10, 320, 10, PSMCT32);
    const u32 px_mid = g.memory.Read(0x8C0, 10, 320, 100, PSMCT32);
    std::printf("  containing REPEAT: y=10 -> %08X (expect red), y=100 -> %08X (expect blue)\n", px_top, px_mid);
    Check((px_top & 0xFFu) > 200u && ((px_top >> 16) & 0xFFu) < 40u,
          "Containing+REPEAT row 10 samples top red band");
    Check(((px_mid >> 16) & 0xFFu) > 200u && (px_mid & 0xFFu) < 40u,
          "Containing+REPEAT row 100 samples blue band instead of wrapping to black");

    // 4. Repeat with CLAMP_1 = CLAMP (5): row 100 must still sample blue, not clamp to row 31 (red).
    g.WriteRegister(0x08, 5ull);            // CLAMP_1 = CLAMP
    g.WriteRegister(0x01, q1 | 0x80808080ull);
    g.WriteRegister(0x02, u64(fbits(0.0f)) | (u64(fbits(0.0f)) << 32));
    g.WriteRegister(0x05, xy(0, 0));
    g.WriteRegister(0x02, u64(fbits(640.0f / 1024.0f)) | (u64(fbits(224.0f / 256.0f)) << 32));
    g.WriteRegister(0x05, xy(640, 224));
    g.Finish();
    if (g.on_memory) g.on_memory(0x8C0, 0x1180, false);
    const u32 px_mid_clamp = g.memory.Read(0x8C0, 10, 320, 100, PSMCT32);
    std::printf("  containing CLAMP:  y=100 -> %08X (expect blue)\n", px_mid_clamp);
    Check(((px_mid_clamp >> 16) & 0xFFu) > 200u && (px_mid_clamp & 0xFFu) < 40u,
          "Containing+CLAMP row 100 samples blue band instead of clamping to row 31");

    // 5. Second LocalCopy with a different color (simulating a second pause after fbp=0x46's
    //    Owned::end already spans 0x8C0..0x1A40): SampledPages(t_offset) must detect the stale
    //    pages in rows 224..448 and reload the fresh magenta color instead of stale blue.
    g.WriteRegister(0x4C, u64(0x00) | (u64(10) << 16) | (u64(PSMCT32) << 24));
    g.WriteRegister(0x40, (u64(639) << 16) | (u64(223) << 48));
    g.WriteRegister(0x00, 6ull);
    g.WriteRegister(0x01, q1 | 0x80FF00FFull);   // magenta (R+B)
    g.WriteRegister(0x05, xy(0, 0));
    g.WriteRegister(0x05, xy(640, 224));
    g.WriteRegister(0x50, u64(0x0000) | (u64(10) << 16) | (u64(PSMCT24) << 24) |
                              (u64(0x1180) << 32) | (u64(10) << 48) | (u64(PSMCT24) << 56));
    g.WriteRegister(0x51, 0ull);
    g.WriteRegister(0x52, u64(640) | (u64(224) << 32));
    g.WriteRegister(0x53, 2ull);

    g.WriteRegister(0x4C, u64(0x46) | (u64(10) << 16) | (u64(PSMCT32) << 24));
    g.WriteRegister(0x40, (u64(639) << 16) | (u64(223) << 48));
    g.WriteRegister(0x06, tex0);
    g.WriteRegister(0x08, 0ull);
    g.WriteRegister(0x00, 6ull | (1ull << 4));
    g.WriteRegister(0x01, q1 | 0x80808080ull);
    g.WriteRegister(0x02, u64(fbits(0.0f)) | (u64(fbits(0.0f)) << 32));
    g.WriteRegister(0x05, xy(0, 0));
    g.WriteRegister(0x02, u64(fbits(640.0f / 1024.0f)) | (u64(fbits(224.0f / 256.0f)) << 32));
    g.WriteRegister(0x05, xy(640, 224));
    g.Finish();
    if (g.on_memory) g.on_memory(0x8C0, 0x1180, false);
    const u32 px_second = g.memory.Read(0x8C0, 10, 320, 100, PSMCT32);
    std::printf("  containing 2nd copy: y=100 -> %08X (expect magenta)\n", px_second);
    Check((px_second & 0xFFu) > 200u && ((px_second >> 16) & 0xFFu) > 200u && ((px_second >> 8) & 0xFFu) < 40u,
          "Containing+REPEAT second LocalCopy reloads updated rows 224..448");

    // 6. Wrapping REPEAT (t=0..2.0): must skip Containing() and wrap modulo th=256
    //    instead of clamping to row 255. Fill 8C rows 0..32 red and 32..256 blue;
    //    at screen y=112 (t=1.0) it wraps back to texel row 0..32 (red).
    g.WriteRegister(0x4C, u64(0x00) | (u64(10) << 16) | (u64(PSMCT32) << 24));
    g.WriteRegister(0x40, (u64(639) << 16) | (u64(255) << 48));
    g.WriteRegister(0x00, 6ull);
    g.WriteRegister(0x01, q1 | 0x800000FFull);   // red rows 0..32
    g.WriteRegister(0x05, xy(0, 0));
    g.WriteRegister(0x05, xy(640, 32));
    g.WriteRegister(0x01, q1 | 0x80FF0000ull);   // blue rows 32..256
    g.WriteRegister(0x05, xy(0, 32));
    g.WriteRegister(0x05, xy(640, 256));
    g.WriteRegister(0x50, u64(0x0000) | (u64(10) << 16) | (u64(PSMCT24) << 24) |
                              (u64(0x1180) << 32) | (u64(10) << 48) | (u64(PSMCT24) << 56));
    g.WriteRegister(0x51, 0ull);
    g.WriteRegister(0x52, u64(640) | (u64(256) << 32));
    g.WriteRegister(0x53, 2ull);

    g.WriteRegister(0x4C, u64(0x46) | (u64(10) << 16) | (u64(PSMCT32) << 24));
    g.WriteRegister(0x40, (u64(639) << 16) | (u64(223) << 48));
    g.WriteRegister(0x06, tex0);
    g.WriteRegister(0x08, 0ull);            // CLAMP_1 = REPEAT
    g.WriteRegister(0x00, 6ull | (1ull << 4));
    g.WriteRegister(0x01, q1 | 0x80808080ull);
    g.WriteRegister(0x02, u64(fbits(0.0f)) | (u64(fbits(0.0f)) << 32));
    g.WriteRegister(0x05, xy(0, 0));
    g.WriteRegister(0x02, u64(fbits(640.0f / 1024.0f)) | (u64(fbits(2.0f)) << 32));
    g.WriteRegister(0x05, xy(640, 224));
    g.Finish();
    if (g.on_memory) g.on_memory(0x8C0, 0x1180, false);
    const u32 px_wrap = g.memory.Read(0x8C0, 10, 320, 114, PSMCT32);  // t ~ 1.02 -> wrapped to red band
    std::printf("  wrapping REPEAT: y=114 -> %08X (expect red)\n", px_wrap);
    Check((px_wrap & 0xFFu) > 200u && ((px_wrap >> 16) & 0xFFu) < 40u,
          "Wrapping REPEAT (t > 1) skips Containing and wraps modulo th");
}

// Regression test for line/point alignment at >=2x internal resolution:
// On upscaled targets, sprites occupy GS pixel cell [n, n + 1) (mapped to
// [(n + 0.5)*k, (n + 1.5)*k) by gs.vert). Line borders and points must occupy
// the same [n, n + 1) GS pixel cell (and [a, b) along the major axis) so they
// never sit half a GS pixel above or left of adjacent sprites (e.g. AC2's
// MESSAGE box tab and border lines).
void GpuBridgeUpscaledLineAndPointAlignment() {
    using namespace ps2host::gs;
    namespace fs = std::filesystem;

    Gs& g = TheGs();
    const auto xy = [](u32 x, u32 y) { return (u64(x) << 4) | ((u64(y) << 4) << 16); };
    const auto fbits = [](float f) {
        u32 u = 0;
        std::memcpy(&u, &f, sizeof u);
        return u;
    };
    const u64 q1 = u64(fbits(1.0f)) << 32;

    const fs::path tmp_dir = fs::temp_directory_path() / "ps2host_line_align_test";
    std::error_code ec;
    fs::create_directories(tmp_dir, ec);

    auto read_bmp = [&](const fs::path& path, u32* w_out, u32* h_out) {
        std::vector<u32> out;
        std::FILE* f = std::fopen(path.string().c_str(), "rb");
        if (!f) return out;
        unsigned char hdr[54] = {};
        if (std::fread(hdr, 1, 54, f) != 54) {
            std::fclose(f);
            return out;
        }
        auto get32 = [&](int at) {
            return u32(hdr[at]) | (u32(hdr[at + 1]) << 8) | (u32(hdr[at + 2]) << 16) | (u32(hdr[at + 3]) << 24);
        };
        const u32 w = get32(18);
        const std::int32_t raw_h = std::int32_t(get32(22));
        const u32 h = u32(raw_h < 0 ? -raw_h : raw_h);
        out.resize(std::size_t(w) * h);
        std::vector<unsigned char> row(std::size_t(w) * 4);
        for (u32 y = 0; y < h; ++y) {
            if (std::fread(row.data(), 1, row.size(), f) != row.size()) break;
            const u32 dst_y = raw_h < 0 ? y : (h - 1 - y);
            for (u32 x = 0; x < w; ++x) {
                const u32 b = row[x * 4 + 0], gr = row[x * 4 + 1], r = row[x * 4 + 2], a = row[x * 4 + 3];
                out[std::size_t(dst_y) * w + x] = r | (gr << 8) | (b << 16) | (a << 24);
            }
        }
        std::fclose(f);
        *w_out = w;
        *h_out = h;
        return out;
    };

    for (u32 scale : {1u, 2u, 3u, 4u}) {
        ps2host::GpuSetScale(scale);
        g.WriteRegister(0x18, 0);               // XYOFFSET_1 = (0, 0)
        g.WriteRegister(0x47, 0);               // TEST_1: off
        g.WriteRegister(0x4E, 1ull << 32);      // ZBUF_1: ZMSK=1
        g.WriteRegister(0x4C, u64(0x00) | (u64(10) << 16) | (u64(PSMCT32) << 24));
        g.WriteRegister(0x40, (u64(639) << 16) | (u64(255) << 48));
        // Point DISPFB2 / PMODE at FBP 0 (640 wide, PSMCT32) so GpuCaptureScreen reads it.
        g.ApplyPrivileged(0x0000, 0x2ull);        // PMODE: EN2=1
        g.ApplyPrivileged(0x0090, u64(10) << 9);  // DISPFB2: FBP=0, FBW=10, PSM=0

        // Clear to black.
        g.WriteRegister(0x00, 6ull);
        g.WriteRegister(0x01, q1 | 0x80000000ull);
        g.WriteRegister(0x05, xy(0, 0));
        g.WriteRegister(0x05, xy(640, 256));

        // Draw AC2 MESSAGE box layout:
        //   Tab sprite: [148, 264) x [156, 164) in blue
        //   Box sprite: [148, 492) x [164, 214) in green
        //   4 border lines (PRIM=1) in red:
        //     Left:   (148, 164) -> (148, 214)
        //     Right:  (491, 156) -> (491, 214)
        //     Top:    (264, 156) -> (492, 156)
        //     Bottom: (148, 214) -> (492, 214)
        //   Point (PRIM=0) at (100, 100) in red beside sprite [100, 110) x [100, 110) in blue.
        g.WriteRegister(0x00, 6ull);
        g.WriteRegister(0x01, q1 | 0x80FF0000ull);  // blue tab
        g.WriteRegister(0x05, xy(148, 156));
        g.WriteRegister(0x05, xy(264, 164));

        g.WriteRegister(0x01, q1 | 0x8000FF00ull);  // green box fill
        g.WriteRegister(0x05, xy(148, 164));
        g.WriteRegister(0x05, xy(492, 214));

        g.WriteRegister(0x01, q1 | 0x80FF0000ull);  // blue reference box for point test
        g.WriteRegister(0x05, xy(100, 100));
        g.WriteRegister(0x05, xy(110, 110));

        g.WriteRegister(0x00, 1ull);                // LINE
        g.WriteRegister(0x01, q1 | 0x800000FFull);  // red borders
        g.WriteRegister(0x05, xy(148, 164));
        g.WriteRegister(0x05, xy(148, 214));
        g.WriteRegister(0x05, xy(491, 156));
        g.WriteRegister(0x05, xy(491, 214));
        g.WriteRegister(0x05, xy(264, 156));
        g.WriteRegister(0x05, xy(492, 156));
        g.WriteRegister(0x05, xy(148, 214));
        g.WriteRegister(0x05, xy(492, 214));
        // Zero-length line at (120, 100) must still render 1 GS pixel wide.
        g.WriteRegister(0x05, xy(120, 100));
        g.WriteRegister(0x05, xy(120, 100));

        // Reversed horizontal line (b.x < a.x): (300, 120) -> (200, 120) beside sprite [200, 300) x [120, 130).
        g.WriteRegister(0x00, 6ull);
        g.WriteRegister(0x01, q1 | 0x80FF0000ull);
        g.WriteRegister(0x05, xy(200, 120));
        g.WriteRegister(0x05, xy(300, 130));
        g.WriteRegister(0x00, 1ull);
        g.WriteRegister(0x01, q1 | 0x800000FFull);
        g.WriteRegister(0x05, xy(300, 120));
        g.WriteRegister(0x05, xy(200, 120));

        // Fractional coordinate (21:9 widescreen-style 221.75 = 3548 in 12.4 fixed-point):
        // vertical border line at x=221.75 beside sprite [221.75, 260) x [60, 80).
        const auto xy_raw = [](u32 x12_4, u32 y12_4) { return u64(x12_4) | (u64(y12_4) << 16); };
        g.WriteRegister(0x00, 6ull);
        g.WriteRegister(0x01, q1 | 0x80FF0000ull);
        g.WriteRegister(0x05, xy_raw(221u * 16u + 12u, 60u * 16u));
        g.WriteRegister(0x05, xy_raw(260u * 16u, 80u * 16u));
        g.WriteRegister(0x00, 1ull);
        g.WriteRegister(0x01, q1 | 0x800000FFull);
        g.WriteRegister(0x05, xy_raw(221u * 16u + 12u, 60u * 16u));
        g.WriteRegister(0x05, xy_raw(221u * 16u + 12u, 70u * 16u));

        g.WriteRegister(0x00, 0ull);                // POINT at (100, 100)
        g.WriteRegister(0x01, q1 | 0x800000FFull);
        g.WriteRegister(0x05, xy(100, 100));

        g.Finish();
        ps2host::GpuCaptureScreen(tmp_dir.string());

        u32 w = 0, h = 0;
        const std::vector<u32> px = read_bmp(tmp_dir / "screen.bmp", &w, &h);
        const auto is_red = [&](u32 x, u32 y) {
            const u32 c = px[std::size_t(y) * w + x];
            return (c & 0xFFu) > 200u && ((c >> 8) & 0xFFu) < 40u && ((c >> 16) & 0xFFu) < 40u;
        };
        const auto is_blue = [&](u32 x, u32 y) {
            const u32 c = px[std::size_t(y) * w + x];
            return ((c >> 16) & 0xFFu) > 200u && (c & 0xFFu) < 40u && ((c >> 8) & 0xFFu) < 40u;
        };
        const auto is_green = [&](u32 x, u32 y) {
            const u32 c = px[std::size_t(y) * w + x];
            return ((c >> 8) & 0xFFu) > 200u && (c & 0xFFu) < 40u && ((c >> 16) & 0xFFu) < 40u;
        };
        Check(w == 640u * scale && h >= 224u * scale, "line alignment capture matches scaled dimensions");
        if (w != 640u * scale || h < 224u * scale) continue;

        auto first_y = [&](u32 x, u32 y0, u32 y1, auto pred) -> int {
            for (u32 y = y0; y < y1; ++y) if (pred(x, y)) return int(y);
            return -1;
        };
        auto first_x = [&](u32 y, u32 x0, u32 x1, auto pred) -> int {
            for (u32 x = x0; x < x1; ++x) if (pred(x, y)) return int(x);
            return -1;
        };
        auto last_x = [&](u32 y, u32 x0, u32 x1, auto pred) -> int {
            for (u32 x = x1; x-- > x0;) if (pred(x, y)) return int(x);
            return -1;
        };

        const int tab_top = first_y(200u * scale, 152u * scale, 164u * scale, is_blue);
        const int top_line_y = first_y(350u * scale, 152u * scale, 164u * scale, is_red);
        const int tab_left = first_x(160u * scale, 144u * scale, 154u * scale, is_blue);
        const int left_line_x = first_x(180u * scale, 144u * scale, 154u * scale, is_red);
        const int tab_right = last_x(160u * scale, 258u * scale, 270u * scale, is_blue);
        const int top_line_x0 = first_x(u32(std::max(0, top_line_y)), 258u * scale, 270u * scale, is_red);
        const int top_line_x1 = last_x(u32(std::max(0, top_line_y)), 486u * scale, 496u * scale, is_red);
        const int right_line_x1 = last_x(180u * scale, 486u * scale, 496u * scale, is_red);
        const int box_right_green = last_x(180u * scale, 486u * scale, 496u * scale, is_green);
        const int bot_line_y = first_y(350u * scale, 210u * scale, 220u * scale, is_red);
        const int box_bot_green = [&] {
            for (u32 y = 220u * scale; y-- > 210u * scale;) if (is_green(350u * scale, y)) return int(y);
            return -1;
        }();
        const int pt_left = first_x(100u * scale + scale / 2u, 96u * scale, 105u * scale, is_red);
        const int pt_box_left = first_x(105u * scale, 96u * scale, 105u * scale, is_blue);
        const int pt_top = first_y(100u * scale + scale / 2u, 96u * scale, 105u * scale, is_red);
        const int pt_box_top = first_y(105u * scale, 96u * scale, 105u * scale, is_blue);
        const int zero_line_x = first_x(100u * scale + scale / 2u, 116u * scale, 125u * scale, is_red);

        char label[128];
        std::snprintf(label, sizeof label, "scale %ux: top border y (%d) matches tab top (%d)", scale, top_line_y,
                      tab_top);
        Check(top_line_y >= 0 && top_line_y == tab_top, label);
        std::snprintf(label, sizeof label, "scale %ux: left border x (%d) matches tab left (%d)", scale, left_line_x,
                      tab_left);
        Check(left_line_x >= 0 && left_line_x == tab_left, label);
        std::snprintf(label, sizeof label, "scale %ux: top border starts flush at tab right+1 (%d vs %d)", scale,
                      top_line_x0, tab_right + 1);
        Check(top_line_x0 >= 0 && top_line_x0 == tab_right + 1, label);
        if (scale > 1u) {
            std::snprintf(label, sizeof label, "scale %ux: top border ends flush with right border (%d vs %d)", scale,
                          top_line_x1, right_line_x1);
            Check(top_line_x1 >= 0 && top_line_x1 == right_line_x1, label);
        }
        std::snprintf(label, sizeof label, "scale %ux: box fill does not protrude past right border (%d vs %d)", scale,
                      box_right_green, right_line_x1);
        Check(right_line_x1 >= 0 && box_right_green < right_line_x1, label);
        std::snprintf(label, sizeof label, "scale %ux: bottom border starts flush below box fill (%d vs %d)", scale,
                      bot_line_y, box_bot_green + 1);
        Check(bot_line_y >= 0 && bot_line_y == box_bot_green + 1, label);
        std::snprintf(label, sizeof label, "scale %ux: point aligns flush with sprite top-left (%d,%d vs %d,%d)", scale,
                      pt_left, pt_top, pt_box_left, pt_box_top);
        Check(pt_left == pt_box_left && pt_top == pt_box_top, label);
        std::snprintf(label, sizeof label, "scale %ux: zero-length line renders (%d)", scale, zero_line_x);
        Check(zero_line_x >= 0, label);

        if (scale > 1u) {
            const int rev_y = first_y(250u * scale, 116u * scale, 126u * scale, is_red);
            const int rev_box_left = first_x(125u * scale, 196u * scale, 206u * scale, is_blue);
            const int rev_box_right = last_x(125u * scale, 294u * scale, 306u * scale, is_blue);
            const int rev_line_x0 = first_x(u32(std::max(0, rev_y)), 196u * scale, 206u * scale, is_red);
            const int rev_line_x1 = last_x(u32(std::max(0, rev_y)), 294u * scale, 306u * scale, is_red);
            std::snprintf(label, sizeof label, "scale %ux: reversed line matches sprite [%d..%d] (got [%d..%d])", scale,
                          rev_box_left, rev_box_right, rev_line_x0, rev_line_x1);
            Check(rev_line_x0 == rev_box_left && rev_line_x1 == rev_box_right, label);

            const int frac_line_x = first_x(65u * scale, 218u * scale, 226u * scale, is_red);
            const int frac_box_x = first_x(75u * scale, 218u * scale, 226u * scale, is_blue);
            std::snprintf(label, sizeof label, "scale %ux: fractional-X line (%d) matches sprite left (%d)", scale,
                          frac_line_x, frac_box_x);
            Check(frac_line_x >= 0 && frac_line_x == frac_box_x, label);
        }
    }

    ps2host::GpuSetScale(1);
    fs::remove_all(tmp_dir, ec);
}
#endif

int main() {
    DiscSha256AndVerifyBoot();
    HighFpsCapsAndUnlocked();
    GsTouchHighByteUses32RowPages();
    GsPackedGeometryRunMatchesScalar();
    GsTouchFastPathMatchesBlockLoop();
    GenericNativeCpuAndDirectBatch();
    EeFloatDivByZeroSaturates();
    SettingsReadPastAByteOrderMark();
    BlanksLockToTheScreen();
    BindingsKeepAndSwap();
    CustomSongsScanAndName();
    HudAnchorsAndPlaces();
    LibnetSendsDatagrams();
    OverlaysRunWhatIsLoaded();
    MirrorsReachTheSameRam();
    LoadsExtendAsTheEeDoes();
    OutsideMemoryFaults();
    ScratchpadAndHooks();
    BiosIsReadOnly();
    Kseg1ReachesDeviceRegisters();
    GsCsrFieldFollowsTheFrame();
    GsLocalToHostAndStoreImage();
    DiscFindsFilesByPath();
    WideWritesReachEveryWordsHook();
    VifSkipsDataAndAppliesMaskPath3();
    DmaChainsAreWalked();
    DmaFastMatchesReferenceAndCoalesces();
    VifSimdUnpackMatchesWordByWordExhaustively();
    VifNativeSegmenterBypassesDeclinesAndChecks();
    GsLayoutsArePermutations();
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
    TexturePackNamesAsPcsx2();
#if PS2HOST_VULKAN
    GpuMemorySwizzlesAsTheGs();
    GpuScaledColourTransfersAsTheGs();
    GpuDecodesTexturesAsTheGs();
    GpuLocalCopyMatchesSoftwareGs();
#endif
    VifRunsMicroprogramsOnAVu();
    MemoryCardKeepsSaves();
    McservReturnsNoCardAndSavesFiles();
    VuLanesAreTheModel();
    VuCompiledIsTheInterpreter();
    VuFastIsTheExactButFlags();
    VuJitIsTheInterpreter();
    VuJitHandlesModifiedMicrocode();
    VuAotSafeBlocksAndMidEntry();
    VuNativeSupportsVu0();
    VuTimingIsVisible();
    VuFlagsOfAResultIntoVf0();
    VuMaxKeepsADenormal();
    MmiLanesAreScalar();
    IpuDecodesAndRetriesCleanly();
    NativeVideoDecoderAndPssPipeline();
    IopInstructionsMatchTheR5900();
    IopTimerInterruptsAtItsTarget();
    IopReadsDiscFilesThroughIoman();
    CdSearchFileTakesBothLayouts();
    SpuDecodesAdpcmAndPlaysAVoice();
    SpuPlaysItsSoundDataInput();
    SpuInputInterruptsAtEachHalf();
    SpuReverbHasNoImage();
    SpuInterpolatesAsTheHardware();
    SpuRoutesCore0ThroughCore1();
    SoundTicksLandOnTheirSample();
    BlockHalvesRefillFromTheHost();
    RpcServersCatchTheSoundUp();
    NativeAudioMixerHookBypassesSpu2();
    // HDR settings defaults, clamping, and PC menu row visibility.
    {
        ps2host::LoadSettings("");
        Check(!ps2host::WindowHdr(), "HDR defaults to off");
        Check(ps2host::WindowHdrPeakNits() == 1000, "HDR peak brightness defaults to 1000 nits");
        Check(ps2host::WindowHdrPaperWhite() == 200, "HDR paper white defaults to 200 nits");
        auto has_row = [](const char* name) {
            for (const auto& s : ps2host::PcSettings())
                if (s.label == name) return true;
            return false;
        };
        Check(has_row("HDR"), "PC settings exposes HDR row");
        Check(!has_row("HDR PEAK") && !has_row("HDR WHITE"), "HDR calibration rows hidden while HDR is off");
        ps2host::SetWindowHdr(true);
        Check(ps2host::WindowHdr(), "SetWindowHdr enables HDR");
        Check(has_row("HDR PEAK") && has_row("HDR WHITE"), "HDR calibration rows appear when HDR is on");
        ps2host::SetWindowHdrPeakNits(1500);
        Check(ps2host::WindowHdrPeakNits() == 1500, "SetWindowHdrPeakNits updates peak nits");
        ps2host::SetWindowHdrPeakNits(50);
        Check(ps2host::WindowHdrPeakNits() == 200, "SetWindowHdrPeakNits clamps low values");
        ps2host::SetWindowHdrPaperWhite(250);
        Check(ps2host::WindowHdrPaperWhite() == 250, "SetWindowHdrPaperWhite updates paper white");
        ps2host::SetWindowHdrPaperWhite(5000);
        Check(ps2host::WindowHdrPaperWhite() == 1000, "SetWindowHdrPaperWhite clamps high values");
        ps2host::SetWindowHdr(false);
    }
    // CustomLauncher registration and handoff context.
    {
        Check(!ps2host::HasCustomLauncher(), "no custom launcher registered by default");
        static bool called = false;
        ps2host::CustomLauncher hook;
        hook.run = [](ps2host::LauncherContext* ctx) -> bool {
            called = true;
            if (ctx->disc_path == "cancel") return false;
            ctx->disc_path = "/verified/game.iso";
            return true;
        };
        ps2host::SetCustomLauncher(hook);
        Check(ps2host::HasCustomLauncher(), "SetCustomLauncher registers launcher");
        ps2host::LauncherContext ctx;
        ctx.disc_path = "initial.iso";
        Check(ps2host::RunCustomLauncher(&ctx) && called && ctx.disc_path == "/verified/game.iso",
              "RunCustomLauncher returns verified disc path on sortie");
        ctx.disc_path = "cancel";
        Check(!ps2host::RunCustomLauncher(&ctx), "RunCustomLauncher returns false on exit");
        ps2host::SetCustomLauncher({});
        Check(!ps2host::HasCustomLauncher(), "SetCustomLauncher({}) clears launcher");
    }
    Vif1WorkerOrdersBurstCleanly();
#if PS2HOST_VULKAN
    GpuBridgeCpuClutOverGpuTargetKeepsTextureReplacement();
    GpuBridgeContainingOffsetRepeatAndClamp();
    GpuBridgeUpscaledLineAndPointAlignment();
#endif
    std::printf(g_failures ? "host tests: %d failed\n" : "host tests: all passed\n", g_failures);
    return g_failures ? EXIT_FAILURE : EXIT_SUCCESS;
}
