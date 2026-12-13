#include "ps2host/platform.h"
#ifndef _WIN32
#include <cstdlib>
#include <unistd.h>
#endif
#include "ps2host/disc.h"

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <cstring>
#include <string>

#include <libchdr/chd.h>
#include <libchdr/cdrom.h>

namespace ps2host {

namespace {

u32 Le32(const u8* p) { return u32(p[0]) | u32(p[1]) << 8 | u32(p[2]) << 16 | u32(p[3]) << 24; }

std::string Upper(std::string s) {
    for (char& ch : s) ch = char(std::toupper(static_cast<unsigned char>(ch)));
    return s;
}

// A directory record's name without its version (";1") and trailing dot.
std::string Bare(std::string name) {
    const auto semicolon = name.find(';');
    if (semicolon != std::string::npos) name.resize(semicolon);
    if (!name.empty() && name.back() == '.') name.pop_back();
    return Upper(name);
}

}  // namespace

Disc::~Disc() { Close(); }

void Disc::Close() {
    if (chd_) chd_close(chd_);
    chd_ = nullptr;
    if (file_) std::fclose(file_);
    file_ = nullptr;
    memory_.clear();
    hunk_.clear();
    hunk_index_ = 0xFFFFFFFF;
    chd_frame_ = chd_sector_ = chd_first_ = 0;
}

namespace {

// The image a .cue sheet names in its first FILE line, beside the sheet.
std::string CueImage(const std::string& cue_path) {
    std::FILE* cue = std::fopen(cue_path.c_str(), "rb");
    if (!cue) return "";
    std::string text;
    char chunk[4096];
    for (std::size_t n; (n = std::fread(chunk, 1, sizeof chunk, cue)) > 0;) text.append(chunk, n);
    std::fclose(cue);
    for (std::size_t at = 0; at < text.size();) {
        std::size_t end = text.find_first_of("\r\n", at);
        if (end == std::string::npos) end = text.size();
        std::string line = text.substr(at, end - at);
        at = end + 1;
        line.erase(0, line.find_first_not_of(" \t"));
        if (Upper(line.substr(0, 5)) != "FILE ") continue;
        std::string name = line.substr(5);
        name.erase(0, name.find_first_not_of(" \t"));
        if (!name.empty() && name[0] == '"') {
            const std::size_t close = name.find('"', 1);
            name = name.substr(1, close == std::string::npos ? std::string::npos : close - 1);
        } else {
            name = name.substr(0, name.find_first_of(" \t"));
        }
        const std::size_t slash = cue_path.find_last_of("/\\");
        return slash == std::string::npos ? name : cue_path.substr(0, slash + 1) + name;
    }
    return "";
}

const u8 kSync[12] = {0x00, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0x00};

u8 ToBcd(u32 v) { return u8((v / 10) << 4 | (v % 10)); }

void (*g_on_open)() = nullptr;

}  // namespace

void Disc::OnOpen(void (*hook)()) { g_on_open = hook; }

bool Disc::Open(const std::string& path) {
    Close();
    std::string image = path;
    if (image.size() > 4 && Upper(image.substr(image.size() - 4)) == ".CUE") {
        image = CueImage(path);
        if (image.empty()) return false;
    }
#ifndef _WIN32
    // "fd:N": a descriptor already open (Android's document picker's), read
    // through a copy of it - the image's own path is not the app's to open.
    if (image.compare(0, 3, "fd:") == 0) {
        const int fd = dup(std::atoi(image.c_str() + 3));
        file_ = fd >= 0 ? fdopen(fd, "rb") : nullptr;
        if (!file_ && fd >= 0) close(fd);
    } else
#endif
    file_ = std::fopen(image.c_str(), "rb");
    if (!file_) return false;
    _fseeki64(file_, 0, SEEK_END);
    size_ = u64(_ftelli64(file_));
    if (!OpenChd()) {
        Close();
        return false;
    }
    DetectFormat();
    files_.clear();
    patched_.clear();
    opening_ = true;                    // (AddFile then only keeps the file)
    if (g_on_open) g_on_open();
    opening_ = false;
    ApplyFiles();
    return true;
}

void Disc::Use(std::vector<u8> image) {
    memory_ = std::move(image);
    size_ = memory_.size();
    DetectFormat();
    files_.clear();
    patched_.clear();
}

// A CHD (by its magic, whatever the file is called): opened through libchdr,
// size_ then the bytes of the image it holds. True when it is not one.
bool Disc::OpenChd() {
    char magic[8] = {};
    if (_fseeki64(file_, 0, SEEK_SET) != 0 || std::fread(magic, 1, 8, file_) != 8 ||
        std::memcmp(magic, "MComprHD", 8) != 0)
        return true;
    // (libchdr reads through file_, which stays ours to close)
    if (chd_open_file(file_, CHD_OPEN_READ, nullptr, &chd_) != CHDERR_NONE) {
        chd_ = nullptr;     // (one needing a parent CHD, or damaged)
        return false;
    }
    const chd_header* header = chd_get_header(chd_);
    if (!header || header->hunkbytes == 0) return false;
    hunk_.resize(header->hunkbytes);
    // A CD's tracks are in its metadata: the first, the data track, is the disc.
    char meta[256] = {};
    u32 length = 0;
    if (chd_get_metadata(chd_, CDROM_TRACK_METADATA2_TAG, 0, meta, sizeof meta - 1, &length, nullptr, nullptr) !=
            CHDERR_NONE &&
        chd_get_metadata(chd_, CDROM_TRACK_METADATA_TAG, 0, meta, sizeof meta - 1, &length, nullptr, nullptr) !=
            CHDERR_NONE) {
        // (a CD of the oldest CHDs, its tracks in binary: not read)
        if (chd_get_metadata(chd_, CDROM_OLD_METADATA_TAG, 0, meta, sizeof meta - 1, &length, nullptr, nullptr) == CHDERR_NONE)
            return false;
        size_ = header->logicalbytes;   // a DVD's: the .iso's bytes
        return true;
    }
    int track = 0, frames = 0, pregap = 0;
    char type[32] = {}, subtype[32] = {}, pregap_type[32] = {};
    if (std::sscanf(meta, "TRACK:%d TYPE:%31s SUBTYPE:%31s FRAMES:%d PREGAP:%d PGTYPE:%31s", &track, type, subtype,
                    &frames, &pregap, pregap_type) < 4 || frames <= 0)
        return false;
    const std::string kind = type;
    if (kind == "MODE1" || kind == "MODE2_FORM1")
        chd_sector_ = kSectorSize;
    else if (kind == "MODE1_RAW" || kind == "MODE2_RAW")
        chd_sector_ = kRawSectorSize;
    else
        return false;       // audio first, or a form the disc's reads have no use for (2336 bytes)
    // A pregap of type V is stored, in the track's frames before its first sector.
    chd_first_ = pregap_type[0] == 'V' && pregap > 0 ? u32(pregap) : 0;
    if (chd_first_ >= u32(frames)) return false;
    chd_frame_ = CD_FRAME_SIZE;
    size_ = u64(u32(frames) - chd_first_) * chd_sector_;
    return true;
}

// A raw image: every sector starts with the sync pattern, and sector 16 - the
// volume descriptor, on every PS2 disc - says the mode.
void Disc::DetectFormat() {
    data_offset_ = 0;
    u8 head[16];
    if (size_ >= 17 * u64(kRawSectorSize) && ReadBytes(16 * u64(kRawSectorSize), 16, head) &&
        std::memcmp(head, kSync, 12) == 0 && (head[15] == 1 || head[15] == 2))
        data_offset_ = head[15] == 1 ? 16 : 24;
    sectors_ = u32(size_ / (data_offset_ ? kRawSectorSize : kSectorSize));
}

bool Disc::IsCd() const {
    // A CD holds at most about 360,000 sectors (80 minutes); a DVD image is raw-less.
    return data_offset_ != 0 || sectors_ <= 360000;
}

bool Disc::ReadBytes(u64 offset, u64 length, u8* out) {
    if (offset + length > size_) return false;
    if (!memory_.empty()) {
        std::memcpy(out, memory_.data() + offset, size_t(length));
        return true;
    }
    std::lock_guard<std::mutex> lock(read_);
    if (chd_) return ChdBytes(offset, length, out);
    if (!file_ || _fseeki64(file_, s64(offset), SEEK_SET) != 0) return false;
    return std::fread(out, 1, size_t(length), file_) == length;
}

bool Disc::ChdBytes(u64 offset, u64 length, u8* out) {
    const u32 hunk_bytes = u32(hunk_.size());
    while (length) {
        // Where the byte is in the CHD's own: a CD's sector within its frame.
        u64 at = offset, take = length;
        if (chd_frame_) {
            const u64 within = offset % chd_sector_;
            at = (offset / chd_sector_ + chd_first_) * chd_frame_ + within;
            take = std::min<u64>(take, chd_sector_ - within);
        }
        const u32 hunk = u32(at / hunk_bytes), within = u32(at % hunk_bytes);
        take = std::min<u64>(take, hunk_bytes - within);
        if (hunk != hunk_index_) {
            hunk_index_ = 0xFFFFFFFF;
            if (chd_read(chd_, hunk, hunk_.data()) != CHDERR_NONE) return false;
            hunk_index_ = hunk;
        }
        std::memcpy(out, &hunk_[within], size_t(take));
        out += take;
        offset += take;
        length -= take;
    }
    return true;
}

bool Disc::Read(u32 lsn, u32 count, u8* out) {
    if (patched_.empty() && files_.empty()) return BaseRead(lsn, count, out);
    // The overlay's sectors one at a time, a run of the image's own at once.
    for (u32 i = 0; i < count;) {
        u8* dst = out + std::size_t(i) * kSectorSize;
        if (SectorAt(lsn + i, dst)) {
            ++i;
            continue;
        }
        u32 run = 1;
        while (i + run < count) {
            const u32 next = lsn + i + run;
            bool overlaid = next >= sectors_;
            for (const auto& p : patched_) overlaid = overlaid || p.first == next;
            if (overlaid) break;
            ++run;
        }
        if (!BaseRead(lsn + i, run, dst)) return false;
        i += run;
    }
    return true;
}

bool Disc::BaseRead(u32 lsn, u32 count, u8* out) {
    if (u64(lsn) + count > sectors_) return false;
    if (!data_offset_) return ReadBytes(u64(lsn) * kSectorSize, u64(count) * kSectorSize, out);
    // Raw: read the whole run at once, then keep each sector's data.
    std::vector<u8> raw(std::size_t(count) * kRawSectorSize);
    if (!ReadBytes(u64(lsn) * kRawSectorSize, raw.size(), raw.data())) return false;
    for (u32 i = 0; i < count; ++i)
        std::memcpy(out + std::size_t(i) * kSectorSize, &raw[std::size_t(i) * kRawSectorSize + data_offset_],
                    kSectorSize);
    return true;
}

bool Disc::ReadPattern(u32 lsn, u32 count, u32 pattern, u8* out) {
    if (pattern != 1 && pattern != 2) return Read(lsn, count, out);
    if (u64(lsn) + count > sectors_) return false;
    const u32 size = PatternSize(pattern);
    // 2340 starts at the header (offset 12), 2328 after the subheader (24).
    const u32 from = pattern == 2 ? 12 : 24;
    std::vector<u8> raw(kRawSectorSize);
    for (u32 i = 0; i < count; ++i) {
        u8* dst = out + std::size_t(i) * size;
        if (data_offset_) {
            if (!ReadBytes(u64(lsn + i) * kRawSectorSize, kRawSectorSize, raw.data())) return false;
            std::memcpy(dst, &raw[from], size);
            continue;
        }
        // An .iso: a Mode 2 Form 1 sector made around its data.
        std::memset(raw.data(), 0, raw.size());
        const u32 address = lsn + i + 150;          // the 2-second lead-in
        raw[12] = ToBcd(address / 75 / 60);
        raw[13] = ToBcd(address / 75 % 60);
        raw[14] = ToBcd(address % 75);
        raw[15] = 2;
        raw[18] = raw[22] = 0x08;                   // subheader submode: data
        if (!Read(lsn + i, 1, &raw[24])) return false;
        std::memcpy(dst, &raw[from], size);
    }
    return true;
}

bool Disc::Find(const std::string& path, File* out) {
    // The primary volume descriptor, sector 16, holds the root directory's record.
    std::vector<u8> sector(kSectorSize);
    if (!Read(16, 1, sector.data()) || sector[0] != 1 || std::memcmp(&sector[1], "CD001", 5) != 0)
        return false;
    File directory{Le32(&sector[156 + 2]), Le32(&sector[156 + 10])};
    std::string rest = path;
    for (char& ch : rest) if (ch == '/') ch = '\\';
    while (!rest.empty()) {
        while (!rest.empty() && rest[0] == '\\') rest.erase(0, 1);
        if (rest.empty()) break;
        const auto end = rest.find('\\');
        const std::string part = Bare(rest.substr(0, end));
        rest = end == std::string::npos ? "" : rest.substr(end);
        // Scan the directory's records for this part.
        const u32 sectors = (directory.size + kSectorSize - 1) / kSectorSize;
        std::vector<u8> data(size_t(sectors) * kSectorSize);
        if (!Read(directory.lsn, sectors, data.data())) return false;
        bool found = false;
        for (u32 at = 0; at < directory.size;) {
            const u8 length = data[at];
            if (length == 0) {                  // records never cross a sector boundary
                at = (at / kSectorSize + 1) * kSectorSize;
                continue;
            }
            const u8 name_length = data[at + 32];
            const std::string name(reinterpret_cast<const char*>(&data[at + 33]), name_length);
            if (name_length > 1 || (name_length == 1 && name[0] > 1)) {
                if (Bare(name) == part) {
                    directory = File{Le32(&data[at + 2]), Le32(&data[at + 10])};
                    found = true;
                    break;
                }
            }
            at += length;
        }
        if (!found) return false;
    }
    *out = directory;
    return true;
}

bool Disc::ReadFile(const std::string& path, std::vector<u8>* out) {
    File file;
    if (!Find(path, &file)) return false;
    out->assign(size_t(file.size + kSectorSize - 1) / kSectorSize * kSectorSize, 0);
    if (!Read(file.lsn, u32(out->size() / kSectorSize), out->data())) return false;
    out->resize(file.size);
    return true;
}

std::string Disc::BootPath() {
    std::vector<u8> cnf;
    if (!ReadFile("SYSTEM.CNF", &cnf)) return "";
    const std::string text(cnf.begin(), cnf.end());
    for (std::size_t at = 0; at < text.size();) {
        std::size_t end = text.find_first_of("\r\n", at);
        if (end == std::string::npos) end = text.size();
        const std::string line = text.substr(at, end - at);
        at = end + 1;
        // BOOT2 = cdrom0:\SLUS_210.50;1
        const std::size_t equals = line.find('=');
        if (equals == std::string::npos) continue;
        std::string key = line.substr(0, equals);
        key.erase(key.find_last_not_of(" \t") + 1);
        if (Upper(key) != "BOOT2") continue;
        std::string value = line.substr(equals + 1);
        value.erase(0, value.find_first_not_of(" \t"));
        value.erase(value.find_last_not_of(" \t") + 1);
        const std::size_t colon = value.find(':');
        return colon == std::string::npos ? value : value.substr(colon + 1);
    }
    return "";
}

std::string Sha256Hex(const u8* data, std::size_t size) {
    static constexpr u32 k[64] = {
        0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
        0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
        0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
        0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
        0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
        0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
        0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
        0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u,
    };
    u32 h[8] = {
        0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
        0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u,
    };
    auto rotr = [](u32 x, u32 n) { return (x >> n) | (x << (32 - n)); };
    auto compress = [&](const u8 block[64]) {
        u32 w[64];
        for (int i = 0; i < 16; ++i) {
            w[i] = (u32(block[i * 4]) << 24) | (u32(block[i * 4 + 1]) << 16) |
                   (u32(block[i * 4 + 2]) << 8) | u32(block[i * 4 + 3]);
        }
        for (int i = 16; i < 64; ++i) {
            const u32 s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
            const u32 s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        u32 a = h[0], b = h[1], c = h[2], d = h[3], e = h[4], f = h[5], g = h[6], hh = h[7];
        for (int i = 0; i < 64; ++i) {
            const u32 S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
            const u32 ch = (e & f) ^ (~e & g);
            const u32 t1 = hh + S1 + ch + k[i] + w[i];
            const u32 S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
            const u32 maj = (a & b) ^ (a & c) ^ (b & c);
            const u32 t2 = S0 + maj;
            hh = g; g = f; f = e; e = d + t1;
            d = c; c = b; b = a; a = t1 + t2;
        }
        h[0] += a; h[1] += b; h[2] += c; h[3] += d;
        h[4] += e; h[5] += f; h[6] += g; h[7] += hh;
    };

    std::size_t pos = 0;
    while (pos + 64 <= size) {
        compress(data + pos);
        pos += 64;
    }
    u8 tail[128] = {};
    const std::size_t rem = size - pos;
    if (rem) std::memcpy(tail, data + pos, rem);
    tail[rem] = 0x80;
    const std::size_t total_tail = rem + 1 + 8 <= 64 ? 64 : 128;
    const u64 bits = u64(size) * 8;
    for (int i = 0; i < 8; ++i) tail[total_tail - 8 + i] = u8(bits >> ((7 - i) * 8));
    compress(tail);
    if (total_tail == 128) compress(tail + 64);

    static constexpr char hex[] = "0123456789abcdef";
    std::string out(64, '0');
    for (int i = 0; i < 8; ++i) {
        for (int j = 0; j < 8; ++j) {
            out[i * 8 + j] = hex[(h[i] >> ((7 - j) * 4)) & 0xF];
        }
    }
    return out;
}

bool Disc::VerifyBootExecutable(const std::string& expected_name,
                                const std::string& expected_sha256,
                                std::string* problem) {
    const std::string boot_path = BootPath();
    if (boot_path.empty()) {
        if (problem) *problem = "not a PlayStation 2 disc (no SYSTEM.CNF BOOT2 entry)";
        return false;
    }
    std::string boot = boot_path;
    const std::size_t semicolon = boot.find(';');
    if (semicolon != std::string::npos) boot.resize(semicolon);
    while (!boot.empty() && (boot[0] == '\\' || boot[0] == '/')) boot.erase(0, 1);
    if (Upper(boot) != Upper(expected_name)) {
        if (problem) *problem = "boots " + boot + " instead of " + expected_name;
        return false;
    }
    if (!expected_sha256.empty()) {
        std::vector<u8> elf;
        if (!ReadFile(boot_path, &elf)) {
            if (problem) *problem = "missing boot executable " + boot + " on disc";
            return false;
        }
        const std::string actual = Sha256Hex(elf.data(), elf.size());
        if (Upper(actual) != Upper(expected_sha256)) {
            if (problem) {
                *problem = boot + " checksum mismatch (bad dump or unsupported revision; got " +
                           actual.substr(0, 12) + "...)";
            }
            return false;
        }
    }
    return true;
}

// ---------------------------------------------------------------- the overlay (AddFile)

namespace {

void PutBoth32(u8* p, u32 v) {              // ISO 9660's both-endian word
    p[0] = u8(v); p[1] = u8(v >> 8); p[2] = u8(v >> 16); p[3] = u8(v >> 24);
    p[4] = u8(v >> 24); p[5] = u8(v >> 16); p[6] = u8(v >> 8); p[7] = u8(v);
}

// A directory record: a file ("NAME.EXT;1") or a directory (flags 2).
std::vector<u8> Record(const std::string& name, u32 lsn, u32 size, bool directory) {
    const std::size_t length = (33 + name.size() + 1) & ~std::size_t(1);
    std::vector<u8> r(length, 0);
    r[0] = u8(length);
    PutBoth32(&r[2], lsn);
    PutBoth32(&r[10], size);
    const u8 date[7] = {104, 9, 7, 12, 0, 0, 0};        // 2004-09-07 12:00
    std::memcpy(&r[18], date, 7);
    r[25] = directory ? 2 : 0;
    r[28] = 1;                                          // volume sequence number 1, both-endian
    r[31] = 1;
    r[32] = u8(name.size());
    std::memcpy(&r[33], name.data(), name.size());
    return r;
}

}  // namespace

void Disc::AddFile(const std::string& path, std::vector<u8> data) {
    std::string key = path;
    for (char& ch : key) if (ch == '\\') ch = '/';
    key = Upper(key);
    auto same = std::find_if(files_.begin(), files_.end(), [&](const Overlaid& f) { return f.path == key; });
    if (same != files_.end()) same->data = std::move(data);
    else files_.push_back(Overlaid{key, std::move(data)});
    if (IsOpen() && !opening_) ApplyFiles();
}

bool Disc::SectorAt(u32 lsn, u8* out) {
    for (const auto& p : patched_)
        if (p.first == lsn) {
            std::memcpy(out, p.second.data(), kSectorSize);
            return true;
        }
    for (const Overlaid& f : files_)
        if (f.sectors && lsn >= f.lsn && lsn < f.lsn + f.sectors) {
            std::memset(out, 0, kSectorSize);
            const std::size_t from = std::size_t(lsn - f.lsn) * kSectorSize;
            if (from < f.data.size())
                std::memcpy(out, f.data.data() + from, std::min<std::size_t>(kSectorSize, f.data.size() - from));
            return true;
        }
    return false;
}

u8* Disc::Patch(u32 lsn) {
    for (auto& p : patched_)
        if (p.first == lsn) return p.second.data();
    std::vector<u8> sector(kSectorSize, 0);
    if (!SectorAt(lsn, sector.data()) && lsn < sectors_) BaseRead(lsn, 1, sector.data());
    patched_.emplace_back(lsn, std::move(sector));
    return patched_.back().second.data();
}

void Disc::ApplyFiles() {
    patched_.clear();
    for (Overlaid& f : files_) f.sectors = 0;
    if (files_.empty() || !IsOpen()) return;
    next_virtual_ = (sectors_ + 0xFFF) & ~0xFFFu;      // past the image, a round number
    for (Overlaid& f : files_)
        if (!PlaceFile(f)) std::fprintf(stderr, "[disc] %s: not laid over the disc\n", f.path.c_str());
}

/* One file of the overlay: its directories found (or made) from the root,
   its data placed past the image, then its record changed (a file of the
   disc's) or added. */
bool Disc::PlaceFile(Overlaid& file) {
    std::vector<std::string> parts;
    for (std::size_t at = 0; at <= file.path.size();) {
        std::size_t end = file.path.find('/', at);
        if (end == std::string::npos) end = file.path.size();
        if (end > at) parts.push_back(file.path.substr(at, end - at));
        at = end + 1;
    }
    if (parts.empty() || file.data.size() > 0xFFFFFFFFull) return false;
    // A directory, and where its own record is: (sector, offset) - the
    // root's in the volume descriptor.
    struct Dir {
        u32 lsn = 0, size = 0;
        u32 record_lsn = 0, record_at = 0;
    };
    std::vector<u8> sector(kSectorSize);
    if (!Read(16, 1, sector.data()) || sector[0] != 1 || std::memcmp(&sector[1], "CD001", 5) != 0) return false;
    Dir dir{Le32(&sector[156 + 2]), Le32(&sector[156 + 10]), 16, 156};
    // A record of `d` by name: its sector and offset.
    auto find = [&](const Dir& d, const std::string& name, u32* at_lsn, u32* at) {
        const u32 sectors = (d.size + kSectorSize - 1) / kSectorSize;
        for (u32 s = 0; s < sectors; ++s) {
            if (!Read(d.lsn + s, 1, sector.data())) return false;
            for (u32 o = 0; o < kSectorSize;) {
                const u8 length = sector[o];
                if (length == 0 || o + length > kSectorSize) break;
                const u8 n = sector[o + 32];
                const std::string got(reinterpret_cast<const char*>(&sector[o + 33]), n);
                if ((n > 1 || (n == 1 && got[0] > 1)) && Bare(got) == Bare(name)) {
                    *at_lsn = d.lsn + s;
                    *at = o;
                    return true;
                }
                o += length;
            }
        }
        return false;
    };
    // A record added to `d`: in its last sector, or - that one full - the
    // directory moved past the image's end with a sector more.
    auto append = [&](Dir& d, const std::vector<u8>& record) {
        const u32 sectors = (d.size + kSectorSize - 1) / kSectorSize;
        u8* tail = Patch(d.lsn + sectors - 1);
        u32 used = 0;
        while (used < kSectorSize && tail[used] != 0) used += tail[used];
        if (used + record.size() <= kSectorSize) {
            std::memcpy(tail + used, record.data(), record.size());
            return;
        }
        const u32 moved = next_virtual_;
        next_virtual_ += sectors + 1;
        for (u32 s = 0; s < sectors; ++s) {
            std::vector<u8> copy(kSectorSize);
            Read(d.lsn + s, 1, copy.data());
            std::memcpy(Patch(moved + s), copy.data(), kSectorSize);
        }
        u8* fresh = Patch(moved + sectors);
        std::memset(fresh, 0, kSectorSize);
        std::memcpy(fresh, record.data(), record.size());
        d.lsn = moved;
        d.size = (sectors + 1) * kSectorSize;
        // Its own "." record, and its record in its parent (or the volume's).
        u8* self = Patch(moved);
        PutBoth32(self + 2, d.lsn);
        PutBoth32(self + 10, d.size);
        u8* parent = Patch(d.record_lsn);
        PutBoth32(parent + d.record_at + 2, d.lsn);
        PutBoth32(parent + d.record_at + 10, d.size);
    };
    for (std::size_t i = 0; i + 1 < parts.size(); ++i) {
        u32 at_lsn = 0, at = 0;
        if (find(dir, parts[i], &at_lsn, &at)) {
            Read(at_lsn, 1, sector.data());
            if (!(sector[at + 25] & 2)) return false;           // a file of that name
            dir = Dir{Le32(&sector[at + 2]), Le32(&sector[at + 10]), at_lsn, at};
            continue;
        }
        // A new directory: "." and "..", then its record in this one.
        const u32 made = next_virtual_++;
        u8* first = Patch(made);
        std::memset(first, 0, kSectorSize);
        const std::vector<u8> self = Record(std::string(1, char(0)), made, kSectorSize, true);
        const std::vector<u8> up = Record(std::string(1, char(1)), dir.lsn, dir.size, true);
        std::memcpy(first, self.data(), self.size());
        std::memcpy(first + self.size(), up.data(), up.size());
        append(dir, Record(parts[i], made, kSectorSize, true));
        if (!find(dir, parts[i], &at_lsn, &at)) return false;
        dir = Dir{made, kSectorSize, at_lsn, at};
    }
    // The file's data past the image's end.
    const u32 size = u32(file.data.size());
    file.lsn = next_virtual_;
    file.sectors = std::max<u32>(1, (size + kSectorSize - 1) / kSectorSize);
    next_virtual_ += file.sectors;
    u32 at_lsn = 0, at = 0;
    const std::string& name = parts.back();
    if (find(dir, name, &at_lsn, &at)) {
        u8* record = Patch(at_lsn);
        PutBoth32(record + at + 2, file.lsn);
        PutBoth32(record + at + 10, size);
        return true;
    }
    append(dir, Record(name.find(';') == std::string::npos ? name + ";1" : name, file.lsn, size, false));
    return true;
}

Disc& GuestDisc() {
    static Disc disc;
    return disc;
}

}  // namespace ps2host
