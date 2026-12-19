/* MPEG audio, decoded natively (ps2host/mpeg_video.h's AudioDecoder): minimp3
   (music.cpp holds its implementation), resampled to the SPU2's 48 kHz. */

#include <algorithm>
#include <cstring>

#include "minimp3.h"
#include "ps2host/mpeg_video.h"

namespace ps2host::mpeg {

struct AudioDecoder::Impl {
    mp3dec_t decoder{};
    std::vector<u8> bytes;          // not yet decoded
    std::vector<short> out;         // stereo, 48 kHz, not yet read
    double phase = 0;
    short last[2] = {0, 0};

    Impl() { mp3dec_init(&decoder); }

    /* One more frame decoded into `out`; false when more bytes are needed. */
    bool Decode() {
        if (bytes.size() < 2048) return false;
        mp3d_sample_t pcm[MINIMP3_MAX_SAMPLES_PER_FRAME];
        mp3dec_frame_info_t info{};
        const int samples = mp3dec_decode_frame(&decoder, bytes.data(), int(bytes.size()), pcm, &info);
        if (info.frame_bytes <= 0) {                // nothing found in what there is
            bytes.erase(bytes.begin(), bytes.end() - 1024);
            return false;
        }
        bytes.erase(bytes.begin(), bytes.begin() + info.frame_bytes);
        const int channels = std::max(1, info.channels), hz = info.hz > 0 ? info.hz : 48000;
        for (int i = 0; i < samples; ++i) {
            const short l = pcm[i * channels], r = channels > 1 ? pcm[i * channels + 1] : l;
            if (hz == 48000) {
                out.push_back(l);
                out.push_back(r);
                continue;
            }
            while (phase < 1.0) {
                out.push_back(short(last[0] + (l - last[0]) * phase));
                out.push_back(short(last[1] + (r - last[1]) * phase));
                phase += double(hz) / 48000.0;
            }
            phase -= 1.0;
            last[0] = l;
            last[1] = r;
        }
        return true;
    }
};

AudioDecoder::AudioDecoder() : impl_(std::make_unique<Impl>()) {}
AudioDecoder::~AudioDecoder() = default;

void AudioDecoder::Feed(const u8* data, std::size_t n) {
    impl_->bytes.insert(impl_->bytes.end(), data, data + n);
    while (impl_->Decode()) {
    }
}

std::size_t AudioDecoder::Read(std::vector<short>* out, std::size_t frames) {
    const std::size_t n = std::min(frames, impl_->out.size() / 2);
    out->insert(out->end(), impl_->out.begin(), impl_->out.begin() + std::ptrdiff_t(2 * n));
    impl_->out.erase(impl_->out.begin(), impl_->out.begin() + std::ptrdiff_t(2 * n));
    return n;
}

}  // namespace ps2host::mpeg
