/*
 * A modern video file, decoded by the system: MP4, MOV, MKV, WebM, AVI or WMV
 * with whatever codecs the system has - H.264, HEVC, AV1 and VP9 (as their
 * Windows extensions provide them), AAC, MP3, Opus... - read through Windows
 * Media Foundation (its source reader, hardware decoding where there is
 * some). What a port plays in place of a game's movie: a player's own,
 * at its own resolution and with its own sound.
 *
 * Pictures come as BGRA (B first, alpha 0xFF), rows top-down, in display
 * order with their times; sound as 16-bit stereo at 48 kHz (the SPU2's rate:
 * what ps2host's mixer takes), resampled when the file's is another.
 *
 * A file of sound alone (an Opus WebM, an M4A) opens too: HasVideo false.
 * AV1 and Opus in WebM/Matroska are decoded by the engine itself on every
 * system (webm_file.cpp); other files by the system's decoders, on Windows.
 */
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace ps2host::media {

class File {
public:
    /* The file at `path` (UTF-8), or nullptr and why. */
    static std::unique_ptr<File> Open(const std::string& path, std::string* error);
    virtual ~File() = default;

    virtual int Width() const = 0;
    virtual int Height() const = 0;
    virtual double FrameRate() const = 0;        // 0 when the file does not say
    virtual bool HasVideo() const = 0;
    virtual bool HasAudio() const = 0;
    /* Whose decoders: "the engine (AV1, Opus)" or "the system (Media Foundation)". */
    virtual const char* Decoder() const = 0;

    /* The next picture and its time (seconds from the start); false at the end. */
    virtual bool NextVideo(std::vector<std::uint32_t>* bgra, double* seconds) = 0;
    /* Up to `frames` more stereo frames (48 kHz) appended to `out`; 0 at the end. */
    virtual std::size_t ReadAudio(std::vector<short>* out, std::size_t frames) = 0;
};

}  // namespace ps2host::media
