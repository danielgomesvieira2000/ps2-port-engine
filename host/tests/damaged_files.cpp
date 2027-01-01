/*
 * Files that are damaged, or made with bad intent: each is refused with a word, never a write past the end, a hang or
 * an end of the program. Made up here, byte by byte; part of the host's tests (host_tests.cpp). Outbreak's port has
 * a test that tries many more, under AddressSanitizer (files_fuzz.py).
 */

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#endif

#include "damaged_files.h"
#include "ps2host/adx.h"
#include "ps2host/disc.h"
#include "ps2host/media_file.h"
#include "ps2host/mpeg_video.h"
#include "ps2host/run.h"
#include "ps2host/save_file.h"
#include "ps2host/settings.h"
#include "ps2host/texture_pack.h"
#include "ps2host/updater.h"

namespace {

namespace fs = std::filesystem;
using Bytes = std::vector<std::uint8_t>;

void (*Check)(bool, const char*) = nullptr;

fs::path Folder(const char* name) {
    static const std::string run = std::to_string(std::chrono::steady_clock::now().time_since_epoch().count());
    const fs::path folder = fs::temp_directory_path() / (run + "_" + name);
    fs::create_directories(folder);
    return folder;
}
void Put(const fs::path& path, const std::string& text) { std::ofstream(path, std::ios::binary | std::ios::trunc) << text; }
void Put(const fs::path& path, const Bytes& bytes) { Put(path, std::string(bytes.begin(), bytes.end())); }
std::string Get(const fs::path& path) {
    std::ifstream in(path, std::ios::binary);
    return std::string(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
}

/* Bits, the highest first, as "0101" or a number of so many. */
struct BitsOut {
    Bytes bytes;
    int free = 0;
    void Bit(int b) {
        if (!free) bytes.push_back(0), free = 8;
        --free;
        bytes.back() |= std::uint8_t(b << free);
    }
    void Text(const char* bits) {
        for (; *bits; ++bits)
            if (*bits != ' ') Bit(*bits == '1');
    }
    void Number(std::uint32_t value, int count) {
        for (int i = count; i-- > 0;) Bit(int(value >> i & 1));
    }
    void Start(std::uint8_t code) {
        free = 0;
        for (const std::uint8_t b : {std::uint8_t(0), std::uint8_t(0), std::uint8_t(1), code}) bytes.push_back(b);
    }
};

void Sequence(BitsOut& out, int width, int height) {
    out.Start(0xB3);
    out.Number(std::uint32_t(width), 12), out.Number(std::uint32_t(height), 12);
    out.Number(1, 4), out.Number(4, 4);                 // square, 29.97 a second
    out.Number(0x3FFFF, 18), out.Bit(1), out.Number(20, 10), out.Bit(0), out.Bit(0), out.Bit(0);
}
void PictureHead(BitsOut& out, int type) {              // 1 I, 2 P
    out.Start(0x00);
    out.Number(0, 10), out.Number(std::uint32_t(type), 3), out.Number(0xFFFF, 16);
    if (type == 2) out.Bit(0), out.Number(1, 3);
    out.Bit(0);
}
void GreyBlock(BitsOut& out) {                          // an intra macroblock, each block's DC as the one before
    out.Text("1");
    for (int k = 0; k < 4; ++k) out.Text("100 10");
    for (int k = 0; k < 2; ++k) out.Text("00 10");
}
void GreyPicture(BitsOut& out, int mb_width, int mb_height) {
    PictureHead(out, 1);
    for (int row = 0; row < mb_height; ++row) {
        out.Start(std::uint8_t(row + 1));
        out.Number(4, 5), out.Bit(0);
        for (int x = 0; x < mb_width; ++x) out.Text("1"), GreyBlock(out);
    }
}

long Decode(const Bytes& film, long* damaged, std::string* error) {
    ps2host::mpeg::VideoDecoder video;
    ps2host::mpeg::Picture picture;
    long pictures = 0;
    for (std::size_t at = 0; at < film.size(); at += 4096) {
        video.Feed(film.data() + at, std::min<std::size_t>(4096, film.size() - at));
        while (video.Next(&picture)) ++pictures;
    }
    video.Finish();
    while (video.Next(&picture)) ++pictures;
    *damaged = video.Damaged();
    *error = video.Error();
    return pictures;
}

void FilmsSkipNothingPastThePicture() {
    long damaged = 0;
    std::string error;
    BitsOut good;
    Sequence(good, 32, 32);
    GreyPicture(good, 2, 2);
    good.Start(0xB7);
    Check(Decode(good.bytes, &damaged, &error) == 1 && !damaged && error.empty(), "a made-up film is whole");

    for (const int type : {1, 2}) {
        BitsOut film;
        Sequence(film, 32, 32);
        if (type == 2) GreyPicture(film, 2, 2);
        PictureHead(film, type);
        film.Start(0x01);
        film.Number(4, 5), film.Bit(0);
        film.Text("1");
        if (type == 1) GreyBlock(film);
        else film.Text("001 1 1");                      // a motion vector, none
        for (int k = 0; k < 400; ++k) film.Text("0000 0001 000");      // 33 macroblocks further, each
        film.Text("1");
        if (type == 1) GreyBlock(film);
        else film.Text("001 1 1");
        film.Start(0xB7);
        Check(Decode(film.bytes, &damaged, &error) == type && damaged > 0, type == 1 ? "an I picture's skip past the picture is refused" : "a P picture's skip past the picture is refused");
    }
    // A skip that stays inside: an I picture has none, a P picture has.
    for (const int type : {1, 2}) {
        BitsOut film;
        Sequence(film, 64, 16);
        if (type == 2) GreyPicture(film, 4, 1);
        PictureHead(film, type);
        film.Start(0x01);
        film.Number(4, 5), film.Bit(0);
        film.Text("1");
        if (type == 1) GreyBlock(film);
        else film.Text("001 1 1");
        film.Text("010");                               // three further: two skipped
        if (type == 1) GreyBlock(film);
        else film.Text("001 1 1");
        film.Start(0xB7);
        const long pictures = Decode(film.bytes, &damaged, &error);
        Check(pictures == type && (damaged > 0) == (type == 1), type == 1 ? "an I picture skips nothing" : "a P picture's own skips are no damage");
    }
}

/* A few bytes a picture, 4080 x 4080 each: as many as are taken, not as many as there are. */
void FilmsWaitToBeTaken() {
    BitsOut film;
    Sequence(film, 4080, 4080);
    for (int i = 0; i < 60; ++i) PictureHead(film, 1);
    film.Start(0xB7);
    ps2host::mpeg::VideoDecoder video;
    video.Feed(film.bytes.data(), film.bytes.size());
    video.Finish();
    ps2host::mpeg::Picture picture;
    long pictures = 0, in_order = 0;
    while (video.Next(&picture)) in_order += picture.number == pictures++;
    Check(pictures == 60 && in_order == 60, "a film's waiting pictures all come, in their order");
}

void PacketsWithoutRoom() {
    // The program stream's last packet says no length at all: its own header is not read past the end.
    for (const int length : {0, 1, 2}) {
        Bytes stream = {0, 0, 1, 0xBA, 0x44, 0, 4, 0, 4, 1, 0, 0, 3, 0xF8, 0, 0, 1, 0xE0, 0, std::uint8_t(length)};
        for (int i = 0; i < length; ++i) stream.push_back(0x80);
        stream.shrink_to_fit();
        ps2host::mpeg::ProgramStream packets;
        Bytes video;
        packets.Feed(stream.data(), stream.size(), &video);
        Check(video.empty(), "a packet without room for its header has nothing in it");
    }
}

void WebmSaysAnySize() {
    const fs::path folder = Folder("damaged_webm");
    const Bytes head = {0x1A, 0x45, 0xDF, 0xA3, 0x80, 0x18, 0x53, 0x80, 0x67, 0x01, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF};
    // Its track's name said to be 2^55 bytes long, then 1 GB.
    for (const Bytes& size : {Bytes{0x01, 0x80, 0, 0, 0, 0, 0, 0}, Bytes{0x08, 0x40, 0, 0, 0}}) {
        Bytes film = head;
        for (const int b : {0x16, 0x54, 0xAE, 0x6B, 0xC0, 0xAE, 0xBE, 0x86}) film.push_back(std::uint8_t(b));
        film.insert(film.end(), size.begin(), size.end());
        film.push_back('V');
        Put(folder / "film.webm", film);
        bool threw = false;
        std::unique_ptr<ps2host::media::File> file;
        std::string why;
        try {
            file = ps2host::media::File::Open((folder / "film.webm").u8string(), &why);
        } catch (const std::exception&) {
            threw = true;
        }
        Check(!threw && !file && !why.empty(), "a film whose track says any size is refused");
    }
    std::error_code error;
    fs::remove_all(folder, error);
}

/* A PNG of one IDAT piece of stored bytes, its checksums left out (stb_image looks at none). */
Bytes Png(std::uint32_t width, std::uint32_t height, const Bytes& packed) {
    Bytes png = {0x89, 'P', 'N', 'G', 13, 10, 26, 10};
    const auto number = [&](std::uint32_t v) { for (int i = 24; i >= 0; i -= 8) png.push_back(std::uint8_t(v >> i)); };
    const auto piece = [&](const char* name, const Bytes& bytes) {
        number(std::uint32_t(bytes.size()));
        png.insert(png.end(), name, name + 4);
        png.insert(png.end(), bytes.begin(), bytes.end());
        number(0);
    };
    Bytes head(13);
    for (int i = 0; i < 4; ++i) head[std::size_t(i)] = std::uint8_t(width >> (24 - 8 * i)), head[std::size_t(4 + i)] = std::uint8_t(height >> (24 - 8 * i));
    head[8] = 8, head[9] = 6;                           // eight bits, RGBA
    piece("IHDR", head);
    piece("IDAT", packed);
    piece("IEND", {});
    return png;
}

void PicturesSayAnySize() {
    std::vector<std::uint32_t> rgba;
    std::uint32_t w = 0, h = 0;
    const Bytes one = {0x78, 0x01, 0x01, 5, 0, 0xFA, 0xFF, 0, 1, 2, 3, 4, 0, 0, 0, 0};
    Check(ps2host::texture_pack::ReadPng(Png(1, 1, one), 8192, &rgba, &w, &h) && w == 1 && h == 1 && rgba[0] == 0x04030201, "a made-up PNG is read");
    Check(!ps2host::texture_pack::ReadPng(Png(60000, 60000, one), 8192, &rgba, &w, &h), "a PNG of 60,000 points each way is refused");
    Check(!ps2host::texture_pack::ReadPng(Png(4000, 4000, one), 8192, &rgba, &w, &h), "a PNG with fewer lines than it says is refused");
    // One point, unpacking to 64 MB: no more is unpacked than one point can need.
    Bytes bomb = {0x78, 0x01};
    for (int i = 0; i < 1024; ++i) {
        const bool last = i == 1023;
        for (const int b : {last ? 1 : 0, 0xFF, 0xFF, 0, 0}) bomb.push_back(std::uint8_t(b));
        bomb.insert(bomb.end(), 65535, std::uint8_t(0));
    }
    Check(ps2host::texture_pack::ReadPng(Png(1, 1, one), 1, &rgba, &w, &h), "and a small one after it is read as ever");
    (void)ps2host::texture_pack::ReadPng(Png(1, 1, bomb), 8192, &rgba, &w, &h);     // (either way: no memory gone, no end)
}

void DiscsSayAnySize() {
    using ps2host::kSectorSize;
    const auto put32 = [](Bytes& image, std::size_t at, std::uint32_t v) { for (int i = 0; i < 4; ++i) image[at + std::size_t(i)] = std::uint8_t(v >> 8 * i); };
    const auto image = [&](std::uint32_t root_size, std::uint32_t file_size, std::uint8_t record, std::uint8_t name) {
        Bytes bytes(24 * kSectorSize, 0);
        const std::size_t volume = 16 * kSectorSize, root = 20 * kSectorSize;
        bytes[volume] = 1;
        std::memcpy(&bytes[volume + 1], "CD001", 5);
        bytes[volume + 156] = 34;
        put32(bytes, volume + 156 + 2, 20), put32(bytes, volume + 156 + 10, root_size);
        bytes[root] = record;
        put32(bytes, root + 2, 21), put32(bytes, root + 10, file_size);
        bytes[root + 32] = name;
        std::memcpy(&bytes[root + 33], "FILE.BIN;1", 10);
        return bytes;
    };
    ps2host::Disc disc;
    Bytes out;
    disc.Use(image(kSectorSize, 5, 44, 10));
    Check(disc.ReadFile("FILE.BIN", &out) && out.size() == 5, "a made-up disc's file");
    ps2host::Disc::File file;
    for (const std::uint32_t size : {0xFFFFFFFFu, 0xFFFFF801u, 0x7FFFFFFFu, 0x00100000u}) {
        disc.Use(image(size, 5, 44, 10));
        Check(!disc.Find("FILE.BIN", &file), "a directory larger than the disc is refused");
        disc.Use(image(kSectorSize, size, 44, 10));
        bool threw = false, read = true;
        try {
            read = disc.ReadFile("FILE.BIN", &out);
        } catch (const std::exception&) {
            threw = true;
        }
        Check(!read && !threw, "a file larger than the disc is refused");
    }
    disc.Use(image(kSectorSize, 5, 44, 255));
    Check(!disc.Find("FILE.BIN", &file), "a name longer than its record is refused");
    // A record at the directory's very end, cut off there.
    Bytes cut = image(kSectorSize, 5, 200, 10);
    for (std::size_t at = 20 * kSectorSize; at < 21 * kSectorSize; at += 200) cut[at] = 200, cut[at + 32 < cut.size() ? at + 32 : at] = 1;
    disc.Use(cut);
    Check(!disc.Find("NONE", &file), "a record past its directory's end is refused");
}

void SettingsAreWholeOrAsBefore() {
    const fs::path folder = Folder("damaged_settings"), file = folder / "pc_settings.ini", copy = folder / "pc_settings.backup.ini";
    ps2host::LoadSettings(file.string());
    ps2host::SetSetting("fullscreen", "on");
    ps2host::SetSetting("resolution", "4");
    Check(!fs::exists(folder / "pc_settings.ini.new") && Get(copy).find("fullscreen=on") != std::string::npos && Get(copy).find("resolution") == std::string::npos,
          "the settings from before the last change are kept, nothing half written is");
    // What a power cut leaves: nothing, or zeros.
    for (const std::string& damaged : {std::string(), std::string(300, '\0'), std::string("fullscreen=on\r\nresol\0\0\0\0", 24)}) {
        Put(file, damaged);
        ps2host::LoadSettings(file.string());
        Check(ps2host::Setting("fullscreen") == "on", "damaged settings: the copy from before is used");
    }
    ps2host::SetSetting("resolution", "2");
    Check(Get(copy).find("fullscreen=on") != std::string::npos && Get(copy).find('\0') == std::string::npos, "the damaged ones do not go over the copy");
    ps2host::LoadSettings(file.string());
    Check(ps2host::Setting("fullscreen") == "on" && ps2host::Setting("resolution") == "2", "and the settings go on from there");
    // The power gone between the old file's going to the copy and the new one's coming.
    fs::remove(copy);
    fs::rename(file, copy);
    ps2host::LoadSettings(file.string());
#ifdef __ANDROID__
    const bool first = false;                                       // (there a first start is one until the app ends, and the settings above were new)
#else
    const bool first = ps2host::SettingsWereNew();
#endif
    Check(!first && ps2host::Setting("fullscreen") == "on" && ps2host::Setting("resolution") == "2",
          "settings gone, their copy there: the copy is used, and it is no first start");
    ps2host::SetSetting("volume", "7");
    ps2host::SetSetting("volume", "8");
    Check(Get(file).find("resolution=2") != std::string::npos && Get(copy).find("resolution=2") != std::string::npos && Get(copy).find("volume=7") != std::string::npos,
          "and all of it is in the file and its copy again");
    // Another program changes one meanwhile.
    Put(file, Get(file) + "theirs=1\r\n");
    ps2host::SetSetting("volume", "9");
    Check(Get(file).find("theirs=1") != std::string::npos && Get(file).find("volume=9") != std::string::npos, "a change leaves what another program changed");
#ifdef _WIN32
    // The file held by another program as it is read: nothing is written over it, and no first start.
    HANDLE held = CreateFileW(file.c_str(), GENERIC_READ, 0, nullptr, OPEN_EXISTING, 0, nullptr);
    ps2host::LoadSettings(file.string());
    Check(!ps2host::SettingsWereNew() && ps2host::Setting("volume") == "8", "settings that cannot be read: the copy's for now");
    ps2host::SetSetting("volume", "10");
    Check(ps2host::SettingsNotWritten() && !fs::exists(folder / "pc_settings.ini.new"), "...and nothing is written");
    CloseHandle(held);
    ps2host::SetSetting("fullscreen", "off");
    Check(!ps2host::SettingsNotWritten() && Get(file).find("theirs=1") != std::string::npos && Get(file).find("volume=10") != std::string::npos &&
              Get(file).find("fullscreen=off") != std::string::npos,
          "let go, it takes both changes and keeps the rest");
#endif
    // Not to be written: the old ones stay as they are.
    const std::string before = Get(file);
    fs::create_directory(folder / "pc_settings.ini.new");
    ps2host::SetSetting("resolution", "8");
    Check(Get(file) == before && ps2host::SettingsNotWritten(), "settings that cannot be written leave the file as it is");
    fs::remove(folder / "pc_settings.ini.new");
    ps2host::SetSetting("volume", "11");                             // (one that is a change on every system)
    Check(!ps2host::SettingsNotWritten() && Get(file).find("resolution=8") != std::string::npos, "they go with the next that can be");
    fs::remove(file);
    fs::remove(copy);
    ps2host::LoadSettings(file.string());
    Check(ps2host::SettingsWereNew(), "neither there: the first start");
    ps2host::LoadSettings("");
    std::error_code error;
    fs::remove_all(folder, error);
}

void UpdatesDeleteTheirOwn() {
#ifdef _WIN32
    const fs::path folder = Folder("update_tidy"), from = Folder("update_new");
    std::string why;
    Put(from / "game.exe", "new");
    Put(from / "sub.dll", "new");
    Put(folder / "game.exe", "old");
    Put(folder / "sub.dll", "old");
    Put(folder / "game.exe.old", "the player's");
    Put(folder / "notes.old", "the player's");
    fs::create_directory(folder / "update");
    Put(folder / "update" / "mine.txt", "the player's");
    Check(ps2host::InstallUpdate(from, folder, &why) && Get(folder / "game.exe") == "new" && Get(folder / "sub.dll") == "new", "an update is put in place");
    Check(Get(folder / "game.exe.old") == "the player's", "what is moved aside takes no other file's name");
    ps2host::TidyAfterUpdate(folder);
    Check(Get(folder / "game.exe.old") == "the player's" && Get(folder / "notes.old") == "the player's" && Get(folder / "update" / "mine.txt") == "the player's",
          "a start deletes nothing of the player's");
    int files = 0;
    for (const auto& entry : fs::directory_iterator(folder)) files += entry.is_regular_file();
    Check(files == 4, "and what the updater left is gone");
    // A list with anything else in it.
    Put(from / "game.exe.old", "outside");
    Put(folder / "update_aside.txt", "game.exe\n..\\" + from.filename().string() + "\\game.exe.old\n" + (from / "game.exe.old").string() + "\n");
    ps2host::TidyAfterUpdate(folder);
    Check(fs::exists(folder / "game.exe") && fs::exists(from / "game.exe.old"), "a list with other files in it deletes none of them");
    std::error_code error;
    fs::remove_all(folder, error);
    fs::remove_all(from, error);
#endif
}

void SoundsSayAnyRate() {
    Bytes adx(0x40, 0);
    adx[0] = 0x80, adx[3] = 0x20, adx[4] = 3, adx[5] = 18, adx[6] = 4, adx[7] = 1;
    adx[8] = adx[9] = adx[10] = 0, adx[11] = 1;         // one a second
    adx[0x12] = 3;
    ps2host::adx::Info info;
    if (ps2host::adx::ParseHeader(adx.data(), adx.size(), &info)) Check(info.rate == 1, "an ADX's own rate is told");
}

}  // namespace

void DamagedFilesAreRefused(void (*check)(bool ok, const char* what)) {
    Check = check;
    FilmsSkipNothingPastThePicture();
    FilmsWaitToBeTaken();
    PacketsWithoutRoom();
    WebmSaysAnySize();
    PicturesSayAnySize();
    DiscsSayAnySize();
    SettingsAreWholeOrAsBefore();
    UpdatesDeleteTheirOwn();
    SoundsSayAnyRate();
}

int DrawingWorkerFails() {
    // (a hang is the fault looked for: this program ends itself)
    std::thread([] {
        std::this_thread::sleep_for(std::chrono::seconds(20));
        std::printf("the drawing worker's failure never came\n");
        std::fflush(stdout);
        std::_Exit(3);
    }).detach();
    ps2host::StartVif1Worker();
    int came = 0;
    for (int round = 0; round < 3; ++round) {
        try {
            ps2host::Vif1Run([] { throw std::runtime_error("made up"); });
            for (int frame = 0; frame < 20; ++frame) ps2host::Vif1RunFrame([] {});
        } catch (const std::runtime_error&) {
            ++came;
        }
    }
    int drawn = 0;                                      // (and after it the worker works as before)
    ps2host::Vif1RunFrame([&] { ++drawn; });
    ps2host::JoinVif1();
    std::fflush(stdout);
    std::_Exit(came == 3 && drawn == 1 ? 0 : 1);
}
