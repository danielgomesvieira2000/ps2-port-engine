/*
 * Streaming ISO/IEC 13818-1 PS2 .PSS (MPEG-2 Program Stream) demuxer
 * (ps2host/native_video.h).
 *
 * Splits arbitrary chunks (including ring-buffer wraps) into:
 *   - 0xE0..0xEF video PES elementary stream chunks (with 90 kHz PTS),
 *   - 0xBD private stream 1 audio chunks (4-byte PS2 substream header stripped,
 *     with optional SShd/SSbd PCM header parser),
 *   - 0xB9 program end.
 */

#include "ps2host/native_video.h"

#include <cstring>
#include <vector>

namespace ps2host {

namespace {

u32 ReadLe32(const u8* p) {
    return u32(p[0]) | (u32(p[1]) << 8) | (u32(p[2]) << 16) | (u32(p[3]) << 24);
}

u16 ReadBe16(const u8* p) { return u16((u16(p[0]) << 8) | u16(p[1])); }

bool ParsePesPts(const u8* p, u64* out_pts) {
    // ISO/IEC 13818-1 §2.4.3.7 33-bit PTS encoded across 5 bytes.
    if ((p[0] & 0x01) == 0 || (p[2] & 0x01) == 0 || (p[4] & 0x01) == 0) return false;
    const u64 hi = u64((p[0] >> 1) & 0x07) << 30;
    const u64 mid = (u64(p[1]) << 22) | (u64((p[2] >> 1) & 0x7F) << 15);
    const u64 lo = (u64(p[3]) << 7) | u64((p[4] >> 1) & 0x7F);
    *out_pts = hi | mid | lo;
    return true;
}

}  // namespace

struct PssDemuxer::Impl {
    std::vector<u8> buf;
    std::size_t pos = 0;
    VideoCallback on_video;
    AudioCallback on_audio;
    bool ended = false;
    u64 video_bytes = 0;
    u64 audio_bytes = 0;

    void Reset() {
        buf.clear();
        pos = 0;
        ended = false;
        video_bytes = 0;
        audio_bytes = 0;
    }

    void Compact() {
        if (pos == 0) return;
        if (pos >= buf.size()) {
            buf.clear();
            pos = 0;
            return;
        }
        if (pos >= 32768) {
            const std::size_t rem = buf.size() - pos;
            std::memmove(buf.data(), buf.data() + pos, rem);
            buf.resize(rem);
            pos = 0;
        }
    }

    void Parse() {
        for (;;) {
            // Find next 0x000001 start code prefix.
            while (pos + 4 <= buf.size()) {
                if (buf[pos] == 0 && buf[pos + 1] == 0 && buf[pos + 2] == 1) break;
                ++pos;
            }
            if (pos + 4 > buf.size()) {
                Compact();
                return;
            }

            const u8 id = buf[pos + 3];

            if (id == 0xB9) {  // program_end_code
                pos += 4;
                ended = true;
                Compact();
                return;
            }

            if (id == 0xBA) {  // pack_header
                if (pos + 12 > buf.size()) { Compact(); return; }
                if ((buf[pos + 4] & 0xC0) == 0x40) {
                    // MPEG-2 pack header: 14 bytes + pack_stuffing_length.
                    if (pos + 14 > buf.size()) { Compact(); return; }
                    const std::size_t stuff = buf[pos + 13] & 0x07;
                    if (pos + 14 + stuff > buf.size()) { Compact(); return; }
                    pos += 14 + stuff;
                } else {
                    // MPEG-1 pack header: 12 bytes.
                    pos += 12;
                }
                continue;
            }

            if (id == 0xBB || id == 0xBE || id == 0xBF || id == 0xF0 || id == 0xF1 || id == 0xFF) {
                // System header / padding / private stream 2 / ECM / EMM / directory.
                if (pos + 6 > buf.size()) { Compact(); return; }
                const std::size_t len = ReadBe16(buf.data() + pos + 4);
                if (pos + 6 + len > buf.size()) { Compact(); return; }
                pos += 6 + len;
                continue;
            }

            if ((id >= 0xE0 && id <= 0xEF) || id == 0xBD || (id >= 0xC0 && id <= 0xDF)) {
                if (pos + 6 > buf.size()) { Compact(); return; }
                const std::size_t pes_len = ReadBe16(buf.data() + pos + 4);
                if (pos + 6 + pes_len > buf.size()) { Compact(); return; }

                const u8* pes = buf.data() + pos + 6;
                std::size_t hdr_bytes = 0;
                u64 pts = 0;
                bool has_pts = false;

                if (pes_len >= 3 && (pes[0] & 0xC0) == 0x80) {
                    // MPEG-2 PES header.
                    const u8 pts_dts_flags = (pes[1] >> 6) & 3;
                    const std::size_t opt_len = pes[2];
                    hdr_bytes = 3 + opt_len;
                    if (hdr_bytes <= pes_len && (pts_dts_flags == 2 || pts_dts_flags == 3) && opt_len >= 5) {
                        has_pts = ParsePesPts(pes + 3, &pts);
                    }
                } else {
                    // MPEG-1 PES header: skip 0xFF stuffing, optional STD buffer scale/size, optional PTS/DTS.
                    std::size_t p = 0;
                    while (p < pes_len && pes[p] == 0xFF) ++p;
                    if (p + 2 <= pes_len && (pes[p] & 0xC0) == 0x40) p += 2;
                    if (p < pes_len) {
                        if ((pes[p] & 0xF0) == 0x20 && p + 5 <= pes_len) {
                            has_pts = ParsePesPts(pes + p, &pts);
                            p += 5;
                        } else if ((pes[p] & 0xF0) == 0x30 && p + 10 <= pes_len) {
                            has_pts = ParsePesPts(pes + p, &pts);
                            p += 10;
                        } else if (pes[p] == 0x0F) {
                            ++p;
                        }
                    }
                    hdr_bytes = p;
                }

                if (hdr_bytes < pes_len) {
                    const u8* payload = pes + hdr_bytes;
                    const std::size_t payload_len = pes_len - hdr_bytes;
                    if (id >= 0xE0 && id <= 0xEF) {
                        video_bytes += payload_len;
                        if (on_video) on_video(payload, payload_len, pts, has_pts);
                    } else if (id == 0xBD) {
                        // PS2 PSS private stream 1: 4-byte substream header (id, 0, 0, 0) + audio payload.
                        if (payload_len > 4) {
                            const u8 sub_id = payload[0];
                            const std::size_t audio_len = payload_len - 4;
                            audio_bytes += audio_len;
                            if (on_audio) on_audio(sub_id, payload + 4, audio_len, pts, has_pts);
                        }
                    }
                }

                pos += 6 + pes_len;
                continue;
            }

            // Unknown start code: advance past prefix to resynchronize.
            pos += 3;
        }
    }
};

PssDemuxer::PssDemuxer() : impl_(std::make_unique<Impl>()) {}
PssDemuxer::~PssDemuxer() = default;

void PssDemuxer::Reset() { impl_->Reset(); }
void PssDemuxer::SetVideoCallback(VideoCallback cb) { impl_->on_video = std::move(cb); }
void PssDemuxer::SetAudioCallback(AudioCallback cb) { impl_->on_audio = std::move(cb); }

void PssDemuxer::Feed(const u8* data, std::size_t size) {
    if (!data || size == 0) return;
    const std::size_t old = impl_->buf.size();
    impl_->buf.resize(old + size);
    std::memcpy(impl_->buf.data() + old, data, size);
    impl_->Parse();
}

std::size_t PssDemuxer::ParseSshdHeader(const u8* data, std::size_t size, PcmHeader* out) {
    if (out) *out = PcmHeader{};
    if (!data || size < 40) return 0;
    if (std::memcmp(data, "SShd", 4) != 0) return 0;
    const u32 hdr_size = ReadLe32(data + 4);
    if (hdr_size < 24 || 8 + hdr_size + 8 > size) return 0;
    const u32 sample_rate = ReadLe32(data + 12);
    const u32 channels = ReadLe32(data + 16);
    const u32 interleave = ReadLe32(data + 20);
    const std::size_t bd_at = 8 + std::size_t(hdr_size);
    if (std::memcmp(data + bd_at, "SSbd", 4) != 0) return 0;
    const u32 data_size = ReadLe32(data + bd_at + 4);
    if (out) {
        out->valid = true;
        out->sample_rate = sample_rate ? sample_rate : 48000;
        out->channels = channels ? channels : 2;
        out->interleave = interleave ? interleave : 512;
        out->data_size = data_size;
    }
    return bd_at + 8;
}

bool PssDemuxer::Ended() const { return impl_->ended; }
u64 PssDemuxer::VideoBytes() const { return impl_->video_bytes; }
u64 PssDemuxer::AudioBytes() const { return impl_->audio_bytes; }

}  // namespace ps2host
