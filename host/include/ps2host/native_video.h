/*
 * Native MPEG-2 video decoder, PS2 .PSS Program Stream demuxer, direct-to-GPU
 * texture video presenter, Core 0 (sdr) audio-clock synchronization, and Sony
 * libmpeg (sceMpeg*) HLE.
 *
 * Replaces per-macroblock PS2 IPU hardware emulation (BDEC/VDEC/FDEC/CSC,
 * DMA channels 3 & 4) and interlaced 224-line GS field kicks with a clean-room
 * native MPEG-2 MP@ML 4:2:0 decoder presenting progressive YUV420 directly to
 * a GPU texture. Controlled by PS2HOST_NATIVE_VIDEO=0|1 or the `native_video`
 * setting (emulated ipu.cpp stays underneath as the A/B fallback).
 */

#ifndef PS2HOST_NATIVE_VIDEO_H
#define PS2HOST_NATIVE_VIDEO_H

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <vector>

#include "ps2host/host.h"
#include "ps2rt/types.h"

namespace ps2gpu {
class Display;
}

namespace ps2host {

/* A decoded progressive 4:2:0 video picture in contiguous planar YCbCr. */
struct Yuv420Frame {
    u32 width = 0;            // visible width in pixels (e.g., 640)
    u32 height = 0;           // visible height in pixels (e.g., 448)
    u32 y_stride = 0;         // bytes per Y row (>= width, multiple of 16)
    u32 c_stride = 0;         // bytes per Cb/Cr row (>= width/2, multiple of 8)
    std::vector<u8> y;        // y_stride * coded_height
    std::vector<u8> cb;       // c_stride * (coded_height / 2)
    std::vector<u8> cr;       // c_stride * (coded_height / 2)
    u64 pts_90khz = 0;        // 90 kHz presentation timestamp (if has_pts)
    bool has_pts = false;
    u32 frame_index = 0;      // display-order picture counter
    double fps = 30000.0 / 1001.0;
    bool progressive = true;
    bool top_field_first = true;
};

/* Clean-room ISO/IEC 13818-2 (MPEG-2 MP@ML 4:2:0) and ISO/IEC 11172-2 (MPEG-1)
   streaming video elementary-stream decoder. */
class Mpeg2Decoder {
public:
    Mpeg2Decoder();
    ~Mpeg2Decoder();
    Mpeg2Decoder(const Mpeg2Decoder&) = delete;
    Mpeg2Decoder& operator=(const Mpeg2Decoder&) = delete;

    void Reset();

    /* Appends elementary video stream bytes (0x000001xx start codes).
       Optional 90 kHz PTS applies to the next picture starting in this chunk. */
    void Feed(const u8* data, std::size_t size, u64 pts_90khz = 0, bool has_pts = false);

    /* Decodes from the buffered bitstream until one display-order frame is
       ready (written to `out`, returning true), or returns false when more
       bitstream bytes are needed. */
    bool DecodeNextFrame(Yuv420Frame* out);

    /* Flushes the final buffered future reference frame (I/P) at end of stream
       and finishes any pending picture in the buffer. */
    bool Flush(Yuv420Frame* out);

    bool HasSequenceHeader() const;
    bool SequenceEnded() const;
    u32 Width() const;
    u32 Height() const;
    double Fps() const;
    u32 DecodedPictures() const;

    /* Exposed for tests: fast IEEE-1180-compliant integer 8x8 2D IDCT. */
    static void FastIdct8x8(const s32 in[64], s32 out[64]);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

/* Streaming ISO/IEC 13818-1 PS2 .PSS (MPEG-2 Program Stream) demuxer. */
class PssDemuxer {
public:
    using VideoCallback = std::function<void(const u8* data, std::size_t size, u64 pts_90khz, bool has_pts)>;
    /* Private stream 1 (0xBD) payload: PS2 PSS packets carry a 4-byte substream
       header (id, 0, 0, 0) followed by PCM data (512B L / 512B R blocks or
       SShd/SSbd header). `payload` points after the 4-byte substream header. */
    using AudioCallback =
        std::function<void(u8 substream_id, const u8* payload, std::size_t size, u64 pts_90khz, bool has_pts)>;

    struct PcmHeader {
        bool valid = false;
        u32 sample_rate = 48000;
        u32 channels = 2;
        u32 interleave = 512;
        u32 data_size = 0;
    };

    PssDemuxer();
    ~PssDemuxer();

    void Reset();
    void SetVideoCallback(VideoCallback cb);
    void SetAudioCallback(AudioCallback cb);

    /* Feeds arbitrary chunks of a .PSS stream (safe across packet/ring wraps). */
    void Feed(const u8* data, std::size_t size);

    /* Parses an SShd/SSbd header if present at the start of a PCM audio stream;
       returns the byte offset to the first PCM sample block (0 if no header). */
    static std::size_t ParseSshdHeader(const u8* data, std::size_t size, PcmHeader* out);

    bool Ended() const;
    u64 VideoBytes() const;
    u64 AudioBytes() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

/* Studio-swing ITU-R BT.601 YCbCr 4:2:0 -> packed pixel conversions (matching
   PS2 IPU CSC coefficients, AVX2/SSE4.1/scalar). */
void Yuv420ToBgra(const Yuv420Frame& frame, std::vector<u32>* bgra, bool nearest_chroma = false);
void Yuv420ToRgba(const Yuv420Frame& frame, std::vector<u32>* rgba, bool nearest_chroma = false);
/* Packs a decoded frame into PS2 sceIpuRGB32 16x16 macroblock order (1024 B/MB)
   for games that composite guest GS graphics over sceMpegGetPicture output. */
void Yuv420ToIpuMacroblocks(const Yuv420Frame& frame, u32* out_rgba_mbs, u32 mb_count, bool nearest_chroma = true);

/* Audio-clock synchronizer pacing decoded video frames against SPU2 Core 0's
   48 kHz block-transfer playback clock (sdr / SdBlockTransPlayedSamples). */
class NativeVideoSync {
public:
    enum class Action : u8 { kHold, kPresent, kDrop };

    void Reset(double fps = 30000.0 / 1001.0);
    /* Evaluates whether a frame with `frame_index` (and optional 90 kHz PTS)
       should be held, presented now, or dropped to catch up to `audio_samples`
       played at `sample_rate` Hz (typically 48000). */
    Action Evaluate(u32 frame_index, u64 pts_90khz, bool has_pts, u64 audio_samples, u32 sample_rate = 48000);
    double LastDriftMs() const { return last_drift_ms_; }

private:
    double fps_ = 30000.0 / 1001.0;
    bool has_base_pts_ = false;
    u64 base_pts_90khz_ = 0;
    u64 base_audio_samples_ = 0;
    bool has_base_audio_ = false;
    double last_drift_ms_ = 0.0;
};

/* A/B toggle: PS2HOST_NATIVE_VIDEO=0|1 overrides the `native_video` setting
   (default on). Off reverts cleanly to emulated ipu.cpp + guest libmpeg. */
bool NativeVideoEnabled();
void SetNativeVideoEnabled(bool on);
/* Forces nearest-neighbor chroma in GPU/CPU CSC for A/B pixel checks
   (PS2HOST_NATIVE_VIDEO_NEAREST=1). */
bool NativeVideoNearestChroma();

/* Thread-safe active native video frame slot (similar to LoadingScreen):
   while a native progressive frame is published, PresentGpuPicture /
   PresentFrame / ShownPicture display it directly at full resolution without
   going through GS VRAM or 224-line interlaced field buffers. */
void PublishNativeVideoFrame(const Yuv420Frame& frame);
void ClearNativeVideoFrame();
bool HasNativeVideoFrame();
u64 NativeVideoGeneration();

/* Presents the currently published native video frame directly to `display`
   via Display::PresentYuv420 (returns false if no native video frame is active). */
bool PresentNativeVideoFrame(ps2gpu::Display& display, u64 due_ns = 0);

/* Software/headless/capture snapshot of the active native video frame (BGRA,
   rows top-down). Returns false if no native video frame is active. */
bool NativeVideoBgra(std::vector<u32>* pixels, u32* width, u32* height);

/* Sony PS2 SDK libmpeg (sceMpeg*) HLE registration.
   Called automatically by ApplySdkOverrides when symbols are named in
   names.csv, and callable explicitly by game ports for stripped binaries. */
void InstallSceMpegOverrides(const FunctionEntry* table, std::size_t count);
bool RegisterSceMpegFunction(const char* name, u32 address);
/* Returns true if a native sceMpeg session is currently active and supplying
   progressive frames directly to the presenter (so a port's GS field kick
   override, e.g. AC2's 0x0026B320, can skip the 1,120-MB GIF transfer). */
bool SceMpegNativeActive();
/* Called by a port's FMV player hook when an FMV ends, guaranteeing the
   presenter returns cleanly to the GS frame buffer. */
void OnFmvPlaybackEnd();

}  // namespace ps2host

#endif  /* PS2HOST_NATIVE_VIDEO_H */
