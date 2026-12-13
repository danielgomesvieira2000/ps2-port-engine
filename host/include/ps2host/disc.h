/*
 * The game disc, read from the user's own image of it: 2048-byte sectors and the
 * ISO 9660 file system on them, as the CD/DVD services the game calls (through
 * the IOP) need them. Nothing from the disc is part of a port.
 *
 * An image is an .iso (2048-byte sectors, a DVD's usual form) or a raw CD image
 * (.bin of 2352-byte sectors: sync, header, Mode 1 data at 16 or Mode 2 data at
 * 24), opened directly or through the .cue sheet naming it, or either kept in a
 * CHD (MAME's compressed image: a DVD's, or a CD's first track, 2048 or 2352
 * bytes a sector), read through libchdr a hunk at a time.
 */

#ifndef PS2HOST_DISC_H
#define PS2HOST_DISC_H

#include <cstdio>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

#include "ps2rt/types.h"

struct _chd_file;      // libchdr's

namespace ps2host {

constexpr u32 kSectorSize = 2048;
constexpr u32 kRawSectorSize = 2352;

class Disc {
public:
    struct File {
        u32 lsn = 0;        // first sector
        u32 size = 0;       // bytes
    };

    ~Disc();

    /* Open an image file: an .iso, a raw .bin, a .cue naming one, or a .chd. */
    bool Open(const std::string& path);
    /* Use an image held in memory instead (the host's own tests): 2048-byte
       sectors, or raw 2352-byte ones when it starts with a sector's sync. */
    void Use(std::vector<u8> image);
    bool IsOpen() const { return file_ != nullptr || !memory_.empty(); }
    /* Close the image (the destructor's, and Open's before it opens another). */
    void Close();
    /* A CD rather than a DVD: a raw image, or an .iso small enough for a CD. */
    bool IsCd() const;

    /* Read `count` sectors' 2048 data bytes from `lsn`; false past the end. */
    bool Read(u32 lsn, u32 count, u8* out);
    /* Read sectors as sceCdRead's data pattern asks: 2048 bytes (0), 2328 (1:
       Mode 2 data with the form 2 area) or 2340 (2: header, subheader, data).
       An .iso has no raw bytes: the header is made, the subheader zero. */
    bool ReadPattern(u32 lsn, u32 count, u32 pattern, u8* out);
    static u32 PatternSize(u32 pattern) { return pattern == 1 ? 2328 : pattern == 2 ? 2340 : kSectorSize; }

    /* Look a path up - "\\DATA\\CARS.BIN;1" as the SDK writes it; separators may
       be either slash, the version suffix is optional, case does not matter. */
    bool Find(const std::string& path, File* out);
    /* A whole file's bytes (a path as Find takes it); false if it is not there. */
    bool ReadFile(const std::string& path, std::vector<u8>* out);
    /* The executable the console boots: SYSTEM.CNF's BOOT2 line, as a path on
       the disc ("\\SLUS_210.50;1"); "" when the image has none (not a PS2 disc). */
    std::string BootPath();
    /* Verify that this disc boots `expected_name` (case-insensitive, ignoring
       leading slashes and version suffix) and, when `expected_sha256` is non-empty,
       that the boot executable's SHA-256 matches it. On failure, writes a short
       human-readable reason into `problem` if provided. */
    bool VerifyBootExecutable(const std::string& expected_name,
                              const std::string& expected_sha256,
                              std::string* problem = nullptr);

    /* A file laid over the disc's (a port's own, made from the disc's files):
       the disc's file of that path replaced, or one added to its directory
       (made if need be) - case does not matter. The game sees it through the
       directory sectors it reads, changed here, and its data in sectors past
       the image's end; the image itself is never written. Kept until the
       next Open. */
    void AddFile(const std::string& path, std::vector<u8> data);
    /* Called as a disc opens, before anything is read from it: a port's
       chance to AddFile (reading the disc's own files for them). */
    static void OnOpen(void (*hook)());

private:
    void DetectFormat();
    bool OpenChd();
    bool ReadBytes(u64 offset, u64 length, u8* out);
    bool ChdBytes(u64 offset, u64 length, u8* out);
    bool BaseRead(u32 lsn, u32 count, u8* out);
    // The overlay (AddFile): sectors changed or made, and the files' data.
    struct Overlaid {
        std::string path;
        std::vector<u8> data;
        u32 lsn = 0, sectors = 0;
    };
    void ApplyFiles();
    bool PlaceFile(Overlaid& file);
    bool SectorAt(u32 lsn, u8* out);
    u8* Patch(u32 lsn);
    std::vector<Overlaid> files_;
    std::vector<std::pair<u32, std::vector<u8>>> patched_;     // (lsn, 2048 bytes), few
    u32 next_virtual_ = 0;
    bool opening_ = false;

    std::FILE* file_ = nullptr;
    std::vector<u8> memory_;
    std::mutex read_;           // the image's reads (the sound's streams read from their own thread)
    // A CHD: its hunks read whole, the last one kept. A CD's are frames of
    // 2352 + 96 (subcode), the track's sectors (chd_sector_ bytes) from
    // chd_first_; a DVD's (chd_frame_ 0) are the image's bytes in order.
    _chd_file* chd_ = nullptr;
    std::vector<u8> hunk_;
    u32 hunk_index_ = 0xFFFFFFFF;
    u32 chd_frame_ = 0, chd_sector_ = 0, chd_first_ = 0;
    u64 size_ = 0;
    u32 data_offset_ = 0;       // within a raw sector: 16 (Mode 1), 24 (Mode 2); 0 for an .iso
    u32 sectors_ = 0;
};

/* Lowercase hex SHA-256 digest of `data` (64 hex chars). */
std::string Sha256Hex(const u8* data, std::size_t size);

/* The disc the running game reads. */
Disc& GuestDisc();

}  // namespace ps2host

#endif  /* PS2HOST_DISC_H */
