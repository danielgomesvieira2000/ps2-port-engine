/* AV1 + Opus in WebM or Matroska, decoded by the engine itself on every system
   (ps2host/media_file.h): a streaming Matroska reader, dav1d for the
   pictures, libopus for the sound (engine/host/av1_opus.cmake). */

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cerrno>
#include <cstring>
#include <deque>
#include <fstream>
#include <memory>
#include <string>
#include <vector>

#include <dav1d/dav1d.h>

#include "opus_multistream.h"
#include "ps2host/media_file.h"

namespace ps2host::media {

namespace {

using u8 = std::uint8_t;
using u32 = std::uint32_t;
using u64 = std::uint64_t;

constexpr u64 kUnknown = ~u64(0);
// The largest picture taken: 8K, and some (7680 x 4320 is 33 million).
constexpr u32 kLongestSide = 16384, kMostPixels = 64u << 20;
// Packets of a track waiting while the other's are read: a damaged file's could be without number.
constexpr std::size_t kMostWaiting = 1u << 20;

// Matroska's element IDs (with their length markers, as written).
enum : u32 {
    kEbml = 0x1A45DFA3, kSegment = 0x18538067, kInfo = 0x1549A966, kTimestampScale = 0x2AD7B1,
    kTracks = 0x1654AE6B, kTrackEntry = 0xAE, kTrackNumber = 0xD7, kTrackType = 0x83, kCodecId = 0x86,
    kCodecPrivate = 0x63A2, kDefaultDuration = 0x23E383, kVideo = 0xE0, kPixelWidth = 0xB0, kPixelHeight = 0xBA,
    kAudio = 0xE1, kChannels = 0x9F, kCluster = 0x1F43B675, kClusterTime = 0xE7, kSimpleBlock = 0xA3,
    kBlockGroup = 0xA0, kBlock = 0xA1,
};

/* A file read in order, a buffer at a time. */
class Reader {
public:
    explicit Reader(const std::string& path) : in_(path, std::ios::binary) {
        in_.seekg(0, std::ios::end);
        const std::streamoff end = in_.tellg();
        file_size_ = end > 0 ? u64(end) : 0;
        in_.seekg(0);
    }
    bool Ok() const { return bool(in_); }
    u64 Position() const { return pos_; }
    bool Byte(u8* b) {
        if (at_ == size_) {
            in_.read(reinterpret_cast<char*>(buffer_), sizeof buffer_);
            size_ = std::size_t(in_.gcount());
            at_ = 0;
            if (!size_) return false;
        }
        *b = buffer_[at_++];
        ++pos_;
        return true;
    }
    bool Bytes(std::vector<u8>* out, u64 n) {
        if (pos_ > file_size_ || n > file_size_ - pos_) return false;     // (its size is what the file says: a damaged one's, anything)
        out->resize(std::size_t(n));
        for (u64 i = 0; i < n; ++i)
            if (!Byte(&(*out)[std::size_t(i)])) return false;
        return true;
    }
    bool Skip(u64 n) {
        if (pos_ > file_size_ || n > file_size_ - pos_) return false;
        u8 b;
        for (u64 i = 0; i < n; ++i)
            if (!Byte(&b)) return false;
        return true;
    }
    /* An element's ID (its marker kept) and size (kUnknown: unknown). */
    bool Id(u32* id) {
        u8 b;
        if (!Byte(&b)) return false;
        int length = 1;
        while (length <= 4 && !(b & (0x80 >> (length - 1)))) ++length;
        if (length > 4) return false;
        u32 v = b;
        for (int i = 1; i < length; ++i) {
            if (!Byte(&b)) return false;
            v = (v << 8) | b;
        }
        *id = v;
        return true;
    }
    bool Size(u64* size) {
        u8 b;
        if (!Byte(&b)) return false;
        int length = 1;
        while (length <= 8 && !(b & (0x80 >> (length - 1)))) ++length;
        if (length > 8) return false;
        u64 v = b & (0xFF >> length);
        bool all_ones = v == (0xFFu >> length);
        for (int i = 1; i < length; ++i) {
            if (!Byte(&b)) return false;
            v = (v << 8) | b;
            all_ones = all_ones && b == 0xFF;
        }
        *size = all_ones ? kUnknown : v;
        return true;
    }

private:
    std::ifstream in_;
    u8 buffer_[1 << 16];
    std::size_t size_ = 0, at_ = 0;
    u64 pos_ = 0, file_size_ = 0;
};

u64 Unsigned(const std::vector<u8>& v) {
    u64 x = 0;
    for (u8 b : v) x = (x << 8) | b;
    return x;
}

/* A variable-length number inside a block (a track number, a lace size). */
bool Vint(const u8*& p, const u8* end, u64* out, bool* all_ones = nullptr) {
    if (p >= end) return false;
    int length = 1;
    while (length <= 8 && !(*p & (0x80 >> (length - 1)))) ++length;
    if (length > 8 || length > end - p) return false;
    u64 v = *p & (0xFF >> length);
    bool ones = v == (0xFFu >> length);
    for (int i = 1; i < length; ++i) {
        v = (v << 8) | p[i];
        ones = ones && p[i] == 0xFF;
    }
    p += length;
    *out = v;
    if (all_ones) *all_ones = ones;
    return true;
}

struct Packet {
    std::vector<u8> data;
    double seconds = 0;
};

struct Track {
    u64 number = 0, type = 0;
    std::string codec;
    std::vector<u8> codec_private;
    u64 width = 0, height = 0, channels = 0;
    u64 default_duration = 0;
};

/* The BT.601 or BT.709 matrix, limited or full range, from a picture's own
   description (BT.709 when it says nothing: an HD video's). */
struct Matrix {
    float y = 1, rv = 0, gu = 0, gv = 0, bu = 0, offset = 16;
};

Matrix MatrixOf(const Dav1dPicture& p) {
    const bool full = p.seq_hdr && p.seq_hdr->color_range;
    double kr = 0.2126, kb = 0.0722;                        // BT.709
    if (p.seq_hdr && (p.seq_hdr->mtrx == DAV1D_MC_BT601 || p.seq_hdr->mtrx == DAV1D_MC_BT470BG))
        kr = 0.299, kb = 0.114;
    else if (p.seq_hdr && (p.seq_hdr->mtrx == DAV1D_MC_BT2020_NCL || p.seq_hdr->mtrx == DAV1D_MC_BT2020_CL))
        kr = 0.2627, kb = 0.0593;
    const double kg = 1 - kr - kb;
    const double ys = full ? 1.0 : 255.0 / 219.0, cs = full ? 1.0 : 255.0 / 224.0;
    Matrix m;
    m.y = float(ys);
    m.offset = full ? 0.0f : 16.0f;
    m.rv = float(2 * (1 - kr) * cs);
    m.bu = float(2 * (1 - kb) * cs);
    m.gu = float(-2 * (1 - kb) * kb / kg * cs);
    m.gv = float(-2 * (1 - kr) * kr / kg * cs);
    return m;
}

class WebmFile final : public File {
public:
    ~WebmFile() override {
        if (dav1d_) dav1d_close(&dav1d_);
        if (opus_) opus_multistream_decoder_destroy(opus_);
    }

    bool Open(const std::string& path, std::string* error) {
        reader_ = std::make_unique<Reader>(path);
        if (!reader_->Ok()) return Fail(error, "it cannot be read");
        u32 id = 0;
        u64 size = 0;
        if (!reader_->Id(&id) || id != kEbml || !reader_->Size(&size) || !reader_->Skip(size))
            return Fail(error, "not a WebM or Matroska file");
        if (!reader_->Id(&id) || id != kSegment || !reader_->Size(&size)) return Fail(error, "no segment");
        // The segment's top-level elements up to the first cluster: its
        // timestamp scale and tracks.
        while (reader_->Id(&id) && reader_->Size(&size)) {
            if (id == kCluster) {
                in_cluster_ = true;
                cluster_end_ = size == kUnknown ? kUnknown : reader_->Position() + size;
                break;
            }
            if (id == kInfo) {
                if (!ReadInfo(size)) return Fail(error, "a damaged segment information");
            } else if (id == kTracks) {
                if (!ReadTracks(size)) return Fail(error, "damaged tracks");
            } else if (size == kUnknown || !reader_->Skip(size)) {
                return Fail(error, "a damaged segment");
            }
        }
        for (const Track& t : tracks_) {
            if (t.type == 1 && t.codec == "V_AV1" && !video_) video_ = &t;
            if (t.type == 2 && t.codec == "A_OPUS" && !audio_) audio_ = &t;
        }
        if (audio_ && !OpenOpus()) audio_ = nullptr;
        if (!video_ && !audio_)
            return Fail(error, "no AV1 picture or Opus sound (WebM and MKV play natively with those)");
        if (!video_) return true;                          // sound alone (a stream's replacement)
        Dav1dSettings settings;
        dav1d_default_settings(&settings);
        settings.n_threads = 0;                             // as many as the processor has
        settings.max_frame_delay = 0;
        settings.frame_size_limit = kMostPixels;
        if (dav1d_open(&dav1d_, &settings) < 0) return Fail(error, "the AV1 decoder did not start");
        if (video_->width > kLongestSide || video_->height > kLongestSide || video_->width * video_->height > kMostPixels)
            return Fail(error, "its picture's size is wrong, or larger than 8K");
        width_ = int(video_->width);
        height_ = int(video_->height);
        if (video_->default_duration) rate_ = 1e9 / double(video_->default_duration);
        if (rate_ > 1000) rate_ = 0;                        // (no film's: a damaged duration)
        return true;
    }

    int Width() const override { return width_; }
    int Height() const override { return height_; }
    double FrameRate() const override { return rate_; }
    bool HasVideo() const override { return video_ != nullptr; }
    bool HasAudio() const override { return audio_ != nullptr; }
    const char* Decoder() const override { return "the engine (AV1, Opus)"; }

    bool NextVideo(std::vector<u32>* bgra, double* seconds) override {
        if (!video_) return false;
        for (;;) {
            Dav1dPicture picture{};
            const int got = dav1d_get_picture(dav1d_, &picture);
            if (got == 0) {
                Convert(picture, bgra);
                *seconds = double(picture.m.timestamp) / 1e6;
                dav1d_picture_unref(&picture);
                return true;
            }
            if (got != DAV1D_ERR(EAGAIN)) return false;
            if (pending_.sz) {                                  // data the decoder had no room for
                if (dav1d_send_data(dav1d_, &pending_) < 0 && pending_.sz) return false;
                continue;
            }
            Packet packet;
            if (!NextPacket(video_queue_, video_, &packet)) {
                if (draining_) return false;
                draining_ = true;                               // the stream's end: what is held comes out
                Dav1dPicture last{};
                if (dav1d_get_picture(dav1d_, &last) == 0) {
                    Convert(last, bgra);
                    *seconds = double(last.m.timestamp) / 1e6;
                    dav1d_picture_unref(&last);
                    draining_ = false;
                    return true;
                }
                return false;
            }
            u8* data = dav1d_data_create(&pending_, packet.data.size());
            if (!data) return false;
            std::memcpy(data, packet.data.data(), packet.data.size());
            pending_.m.timestamp = std::int64_t(std::llround(packet.seconds * 1e6));
            const int sent = dav1d_send_data(dav1d_, &pending_);
            if (sent < 0 && sent != DAV1D_ERR(EAGAIN)) {
                dav1d_data_unref(&pending_);
                return false;
            }
        }
    }

    std::size_t ReadAudio(std::vector<short>* out, std::size_t frames) override {
        std::size_t given = 0;
        while (given < frames) {
            if (sound_.empty()) {
                Packet packet;
                if (!audio_ || !NextPacket(audio_queue_, audio_, &packet)) break;
                DecodeOpus(packet);
                continue;
            }
            const std::size_t n = std::min(frames - given, sound_.size() / 2);
            out->insert(out->end(), sound_.begin(), sound_.begin() + std::ptrdiff_t(2 * n));
            sound_.erase(sound_.begin(), sound_.begin() + std::ptrdiff_t(2 * n));
            given += n;
        }
        return given;
    }

private:
    static bool Fail(std::string* error, const char* why) {
        *error = why;
        return false;
    }

    bool ReadInfo(u64 size) {
        const u64 end = reader_->Position() + size;
        u32 id;
        u64 n;
        while (reader_->Position() < end && reader_->Id(&id) && reader_->Size(&n)) {
            std::vector<u8> v;
            if (id == kTimestampScale) {
                if (!reader_->Bytes(&v, n)) return false;
                timestamp_scale_ = Unsigned(v);
            } else if (!reader_->Skip(n)) {
                return false;
            }
        }
        return true;
    }

    bool ReadTracks(u64 size) {
        const u64 end = reader_->Position() + size;
        u32 id;
        u64 n;
        while (reader_->Position() < end && reader_->Id(&id) && reader_->Size(&n)) {
            if (id != kTrackEntry) {
                if (!reader_->Skip(n)) return false;
                continue;
            }
            Track t;
            if (!ReadTrack(n, &t)) return false;
            tracks_.push_back(t);
        }
        return true;
    }

    bool ReadTrack(u64 size, Track* t) {
        const u64 end = reader_->Position() + size;
        u32 id;
        u64 n;
        while (reader_->Position() < end && reader_->Id(&id) && reader_->Size(&n)) {
            std::vector<u8> v;
            switch (id) {
            case kVideo: case kAudio: {                         // their children read in place
                const u64 inner_end = reader_->Position() + n;
                u32 cid;
                u64 cn;
                while (reader_->Position() < inner_end && reader_->Id(&cid) && reader_->Size(&cn)) {
                    if (!reader_->Bytes(&v, cn)) return false;
                    if (cid == kPixelWidth) t->width = Unsigned(v);
                    else if (cid == kPixelHeight) t->height = Unsigned(v);
                    else if (cid == kChannels) t->channels = Unsigned(v);
                }
                break;
            }
            default:
                if (!reader_->Bytes(&v, n)) return false;
                if (id == kTrackNumber) t->number = Unsigned(v);
                else if (id == kTrackType) t->type = Unsigned(v);
                else if (id == kCodecId) t->codec.assign(v.begin(), v.end());
                else if (id == kCodecPrivate) t->codec_private = v;
                else if (id == kDefaultDuration) t->default_duration = Unsigned(v);
            }
        }
        return true;
    }

    /* The next packet of `track`: queued, or read on through the clusters,
       other tracks' packets queued for theirs. */
    bool NextPacket(std::deque<Packet>& queue, const Track* track, Packet* out) {
        while (queue.empty()) {
            if (!ReadBlock()) return false;
        }
        (void)track;
        *out = std::move(queue.front());
        queue.pop_front();
        return true;
    }

    /* The next block of the file (or the end): its frames to their tracks' queues. */
    bool ReadBlock() {
        u32 id;
        u64 n;
        for (;;) {
            if (in_cluster_ && cluster_end_ != kUnknown && reader_->Position() >= cluster_end_) in_cluster_ = false;
            if (!reader_->Id(&id) || !reader_->Size(&n)) return false;
            if (id == kCluster) {
                in_cluster_ = true;
                cluster_end_ = n == kUnknown ? kUnknown : reader_->Position() + n;
                continue;
            }
            if (!in_cluster_) {                                 // other top-level elements (cues, tags...)
                if (n == kUnknown || !reader_->Skip(n)) return false;
                continue;
            }
            if (id == kClusterTime) {
                std::vector<u8> v;
                if (!reader_->Bytes(&v, n)) return false;
                cluster_time_ = Unsigned(v);
                continue;
            }
            if (id == kBlockGroup) {                            // its Block read in place
                const u64 end = reader_->Position() + n;
                bool found = false;
                while (reader_->Position() < end && reader_->Id(&id) && reader_->Size(&n)) {
                    if (id == kBlock) {
                        std::vector<u8> v;
                        if (!reader_->Bytes(&v, n)) return false;
                        found = Block(v) || found;
                    } else if (!reader_->Skip(n)) {
                        return false;
                    }
                }
                if (found) return true;
                continue;
            }
            if (id == kSimpleBlock) {
                std::vector<u8> v;
                if (!reader_->Bytes(&v, n)) return false;
                if (Block(v)) return true;
                continue;
            }
            if (n == kUnknown || !reader_->Skip(n)) return false;
        }
    }

    /* A block's frames (laced or not) to its track's queue; false if it is
       no track of ours. */
    bool Block(const std::vector<u8>& block) {
        const u8* p = block.data();
        const u8* end = p + block.size();
        u64 number = 0;
        if (!Vint(p, end, &number) || p + 3 > end) return false;
        const std::int16_t relative = std::int16_t((p[0] << 8) | p[1]);
        const u8 flags = p[2];
        p += 3;
        std::deque<Packet>* queue = nullptr;
        if (video_ && number == video_->number) queue = &video_queue_;
        else if (audio_ && number == audio_->number) queue = &audio_queue_;
        if (!queue) return false;
        const double seconds = (double(cluster_time_) + relative) * double(timestamp_scale_) / 1e9;
        if (!std::isfinite(seconds)) return false;
        std::vector<std::size_t> sizes;
        const int lacing = (flags >> 1) & 3;
        if (lacing == 0) {
            sizes.push_back(std::size_t(end - p));
        } else {
            if (p >= end) return false;
            const int count = *p++ + 1;
            std::size_t total = 0;
            if (lacing == 1) {                                  // Xiph
                for (int i = 0; i < count - 1; ++i) {
                    std::size_t s = 0;
                    while (p < end && *p == 255) s += *p++;
                    if (p >= end) return false;
                    s += *p++;
                    sizes.push_back(s);
                    total += s;
                }
            } else if (lacing == 3) {                           // EBML
                u64 first = 0;
                if (!Vint(p, end, &first)) return false;
                sizes.push_back(std::size_t(first));
                total = std::size_t(first);
                std::int64_t last = std::int64_t(first);
                for (int i = 1; i < count - 1; ++i) {
                    const u8* q = p;
                    u64 raw = 0;
                    if (!Vint(p, end, &raw)) return false;
                    const int length = int(p - q);
                    const std::int64_t bias = (std::int64_t(1) << (7 * length - 1)) - 1;
                    last += std::int64_t(raw) - bias;
                    if (last < 0) return false;
                    sizes.push_back(std::size_t(last));
                    total += std::size_t(last);
                }
            } else {                                            // fixed
                const std::size_t each = std::size_t(end - p) / std::size_t(count);
                for (int i = 0; i < count - 1; ++i) sizes.push_back(each), total += each;
            }
            // (each by itself first: their sum may wrap)
            for (const std::size_t s : sizes)
                if (s > std::size_t(end - p)) return false;
            if (total > std::size_t(end - p)) return false;
            sizes.push_back(std::size_t(end - p) - total);
        }
        const double step = queue == &audio_queue_ ? 0.0 : (rate_ > 0 ? 1.0 / rate_ : 0.0);
        for (std::size_t i = 0; i < sizes.size(); ++i) {
            if (sizes[i] > std::size_t(end - p)) return false;
            if (sizes[i] == 0) continue;                        // (nothing to decode)
            if (queue->size() >= kMostWaiting) return false;
            Packet packet;
            packet.data.assign(p, p + sizes[i]);
            packet.seconds = seconds + step * double(i);
            queue->push_back(std::move(packet));
            p += sizes[i];
        }
        return true;
    }

    bool OpenOpus() {
        // OpusHead (RFC 7845): channels at 9, pre-skip at 10, mapping family at 18.
        const std::vector<u8>& head = audio_->codec_private;
        if (head.size() < 19 || std::memcmp(head.data(), "OpusHead", 8) != 0) return false;
        channels_ = head[9];
        pre_skip_ = head[10] | (head[11] << 8);
        const int family = head[18];
        int streams = 1, coupled = channels_ > 1 ? 1 : 0;
        unsigned char mapping[255] = {0, 1};
        if (family != 0) {
            if (head.size() < std::size_t(21 + channels_)) return false;
            streams = head[19];
            coupled = head[20];
            std::memcpy(mapping, &head[21], std::size_t(channels_));
        } else if (channels_ > 2) {
            return false;
        }
        int err = 0;
        opus_ = opus_multistream_decoder_create(48000, channels_, streams, coupled, mapping, &err);
        return opus_ && err == OPUS_OK && channels_ > 0;
    }

    /* A packet's samples, as stereo (more channels mixed down: Vorbis's order). */
    void DecodeOpus(const Packet& packet) {
        static thread_local std::vector<float> pcm;
        pcm.resize(std::size_t(5760) * std::size_t(channels_));
        const int n = opus_multistream_decode_float(opus_, packet.data.data(), opus_int32(packet.data.size()), pcm.data(),
                                                    5760, 0);
        for (int i = 0; i < n; ++i) {
            if (pre_skip_ > 0) {
                --pre_skip_;
                continue;
            }
            const float* s = &pcm[std::size_t(i) * std::size_t(channels_)];
            float l, r;
            if (channels_ == 1) l = r = s[0];
            else if (channels_ == 2) l = s[0], r = s[1];
            else if (channels_ >= 6) l = s[0] + 0.707f * s[1] + 0.707f * s[3], r = s[2] + 0.707f * s[1] + 0.707f * s[4];
            else l = s[0], r = s[channels_ >= 3 ? 2 : 1];
            sound_.push_back(short(std::clamp(l * 32767.0f, -32768.0f, 32767.0f)));
            sound_.push_back(short(std::clamp(r * 32767.0f, -32768.0f, 32767.0f)));
        }
    }

    /* A picture as BGRA: 4:2:0, 4:2:2 or 4:4:4, 8 to 12 bits, by its matrix. */
    void Convert(const Dav1dPicture& p, std::vector<u32>* out) {
        width_ = p.p.w;
        height_ = p.p.h;
        out->resize(std::size_t(width_) * height_);
        const Matrix m = MatrixOf(p);
        const int shift = p.p.bpc - 8;
        const int sx = p.p.layout == DAV1D_PIXEL_LAYOUT_I444 ? 0 : 1;
        const int sy = p.p.layout == DAV1D_PIXEL_LAYOUT_I420 ? 1 : 0;
        const bool grey = p.p.layout == DAV1D_PIXEL_LAYOUT_I400;
        // In 16.16 fixed point, a row at a time: a 1080p picture in a few
        // milliseconds (a float per pixel took several times that).
        const int ky = int(std::lround(m.y * 65536)), krv = int(std::lround(m.rv * 65536)),
                  kgu = int(std::lround(m.gu * 65536)), kgv = int(std::lround(m.gv * 65536)),
                  kbu = int(std::lround(m.bu * 65536)), offset = int(m.offset);
        static thread_local std::vector<int> yrow, urow, vrow;
        yrow.resize(std::size_t(width_));
        urow.resize(std::size_t(width_));
        vrow.resize(std::size_t(width_));
        const auto line = [&](int plane, int y, int count, std::vector<int>& to) {
            const u8* base = static_cast<const u8*>(p.data[plane]) + std::ptrdiff_t(y) * p.stride[plane ? 1 : 0];
            if (shift == 0)
                for (int i = 0; i < count; ++i) to[std::size_t(i)] = base[i];
            else
                for (int i = 0; i < count; ++i)
                    to[std::size_t(i)] = reinterpret_cast<const std::uint16_t*>(base)[i] >> shift;
        };
        const auto clamp = [](int c) { return u32(std::clamp((c + 32768) >> 16, 0, 255)); };
        const int chroma_w = (width_ + sx) >> sx;
        for (int y = 0; y < height_; ++y) {
            line(0, y, width_, yrow);
            if (!grey) {
                line(1, y >> sy, chroma_w, urow);
                line(2, y >> sy, chroma_w, vrow);
            }
            u32* row = &(*out)[std::size_t(y) * width_];
            for (int x = 0; x < width_; ++x) {
                const int Y = (yrow[std::size_t(x)] - offset) * ky;
                const int u = grey ? 0 : urow[std::size_t(x >> sx)] - 128, v = grey ? 0 : vrow[std::size_t(x >> sx)] - 128;
                const u32 r = clamp(Y + krv * v), g = clamp(Y + kgu * u + kgv * v), b = clamp(Y + kbu * u);
                row[x] = 0xFF000000u | (r << 16) | (g << 8) | b;
            }
        }
    }

    std::unique_ptr<Reader> reader_;
    std::vector<Track> tracks_;
    const Track* video_ = nullptr;
    const Track* audio_ = nullptr;
    u64 timestamp_scale_ = 1000000;
    bool in_cluster_ = false;
    u64 cluster_end_ = kUnknown, cluster_time_ = 0;
    std::deque<Packet> video_queue_, audio_queue_;
    Dav1dContext* dav1d_ = nullptr;
    Dav1dData pending_{};
    bool draining_ = false;
    OpusMSDecoder* opus_ = nullptr;
    int channels_ = 0, pre_skip_ = 0;
    std::vector<short> sound_;
    int width_ = 0, height_ = 0;
    double rate_ = 0;
};

}  // namespace

std::unique_ptr<File> OpenMatroska(const std::string& path, std::string* error) {
    auto file = std::make_unique<WebmFile>();
    if (!file->Open(path, error)) return nullptr;
    return file;
}

}  // namespace ps2host::media
