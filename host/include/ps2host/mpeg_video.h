/*
 * MPEG-1 and MPEG-2 video, decoded natively: what a game's movies (CRI
 * Sofdec's .sfd, MPEG-2 in an MPEG-1 program stream) play through instead of
 * the IPU and the game's own decoder, and what a player's own movie (.mpg,
 * .m2v) can be anywhere the engine runs - no codec of the system's needed.
 *
 * The decoder covers progressive pictures, all a PS2 game's movies use
 * (Resident Evil Outbreak File #2: 182 movies, MP@ML, frame pictures,
 * progressive_sequence 1): I, P and B pictures, MPEG-1's and MPEG-2's
 * quantisation, intra VLC tables, scans and matrices. Interlaced pictures
 * (field pictures, field prediction, dual prime) it reports as not supported
 * (Failed), and its caller plays the movie another way.
 *
 * Its pixels are the IPU's: the same IDCT (mpeg_idct.h), the same
 * dequantisation and mismatch control as ipu.cpp, and ToRgba the IPU's CSC
 * - a movie looks as it did through the emulated IPU, to the bit.
 */
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace ps2host::mpeg {

using u8 = std::uint8_t;
using u32 = std::uint32_t;

/* A decoded picture: 4:2:0 planes at the coded size (whole macroblocks),
   `width` x `height` of it shown. */
struct Picture {
    int width = 0, height = 0;               // shown
    int coded_width = 0, coded_height = 0;   // the planes' size (16s)
    std::vector<u8> y, cb, cr;               // cb and cr at half the size each way
    char type = 'I';                         // I, P or B
    long number = 0;                         // in display order, from 0
};

/* The video stream (0xE0) of an MPEG program stream - MPEG-1's system layer
   (Sofdec's) or MPEG-2's - as the bytes arrive; other streams are passed over.
   An elementary video stream (.m2v) is recognised and passed through. */
class ProgramStream {
public:
    /* Adds `n` bytes; appends the video stream's bytes they complete to
       `video`, and the first audio stream's (MPEG audio, 0xC0-0xDF) to `audio`
       when given. */
    void Feed(const u8* data, std::size_t n, std::vector<u8>* video, std::vector<u8>* audio = nullptr);
    /* The stream's end: what is left. */
    void Finish(std::vector<u8>* video);

private:
    std::vector<u8> pending_;
    int kind_ = 0;                           // 0 not yet known, 1 program stream, 2 elementary
    int audio_id_ = -1;                      // the audio stream taken (the first seen)
};

class VideoDecoder {
public:
    VideoDecoder();
    ~VideoDecoder();
    VideoDecoder(const VideoDecoder&) = delete;
    VideoDecoder& operator=(const VideoDecoder&) = delete;

    /* Adds elementary stream bytes; pictures they complete are decoded. */
    void Feed(const u8* data, std::size_t n);
    /* The stream's end: the last pictures are decoded and given out. */
    void Finish();
    /* The next picture in display order, if one is ready. */
    bool Next(Picture* out);

    /* The sequence's size and rate (0 before its first header). */
    int Width() const;
    int Height() const;
    double FrameRate() const;
    /* A stream the decoder cannot play (an interlaced picture, a damaged
       header): no more pictures come, and Error says why. */
    bool Failed() const;
    const std::string& Error() const;
    /* Slices that could not be read to their end (damaged data), concealed
       with the previous picture's pixels; the last one's why. */
    long Damaged() const;
    const std::string& Damage() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

/* MPEG-1/2 audio (layers I, II and III: a program stream's own sound, or an
   .mp2/.mp3) as 16-bit stereo at 48 kHz, resampled when it is another rate. */
class AudioDecoder {
public:
    AudioDecoder();
    ~AudioDecoder();
    AudioDecoder(const AudioDecoder&) = delete;
    AudioDecoder& operator=(const AudioDecoder&) = delete;
    void Feed(const u8* data, std::size_t n);
    /* Up to `frames` stereo frames appended to `out`; how many. */
    std::size_t Read(std::vector<short>* out, std::size_t frames);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

/* A picture as RGBA8 (R in the lowest byte), `stride` pixels a row, `width`
   x `height` of it: the IPU's colour conversion (its CSC, RGB32), alpha the
   given value (the IPU's 0x80: opaque to the GS). */
void ToRgba(const Picture& picture, u32* out, std::size_t stride, u8 alpha = 0x80);

}  // namespace ps2host::mpeg
