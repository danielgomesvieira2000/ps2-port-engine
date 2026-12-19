/* CRI ADX, decoded natively (ps2host/adx.h). */

#include "ps2host/adx.h"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace ps2host::adx {

namespace {

std::uint32_t Be32(const std::uint8_t* p) { return std::uint32_t(p[0]) << 24 | std::uint32_t(p[1]) << 16 | p[2] << 8 | p[3]; }
std::uint16_t Be16(const std::uint8_t* p) { return std::uint16_t(p[0] << 8 | p[1]); }

}  // namespace

bool ParseHeader(const std::uint8_t* b, std::size_t size, Info* out) {
    if (size < 0x14 || b[0] != 0x80 || b[1] != 0x00) return false;
    const std::uint32_t copyright = Be16(b + 2);                // the "(c)CRI" mark ends the header
    const int encoding = b[4], block = b[5], bits = b[6], channels = b[7], version = b[0x12], flags = b[0x13];
    if (encoding != 3 || bits != 4 || block < 3 || channels < 1 || channels > 8 || flags != 0) return false;
    Info info;
    info.channels = channels;
    info.block = block;
    info.rate = int(Be32(b + 8));
    info.samples = Be32(b + 0x0C);
    info.data = copyright + 4;
    if (info.rate <= 0) return false;
    // The loop: version 3's at 0x18, version 4's at 0x24 (flag, start sample,
    // start byte, end sample, end byte), where the header is that long.
    const std::uint32_t base = version == 3 ? 0x18 : version == 4 ? 0x24 : 0;
    if (base && copyright >= base + 0x14 && size >= base + 0x14 && Be32(b + base)) {
        info.loop = true;
        info.loop_start = Be32(b + base + 4);
        info.loop_start_byte = Be32(b + base + 8);
        info.loop_end = Be32(b + base + 12);
        if (info.loop_end <= info.loop_start || info.loop_end > info.samples) info.loop = false;
    }
    // The prediction coefficients from the high-pass cutoff (CRI's formula).
    const double cutoff = Be16(b + 0x10), rate = info.rate;
    const double pi = 3.14159265358979323846, root2 = 1.41421356237309504880;
    const double z = std::cos(2.0 * pi * cutoff / rate), a = root2 - z, c1 = root2 - 1.0;
    const double c = (a - std::sqrt((a + c1) * (a - c1))) / c1;
    info.coef1 = std::int32_t(c * 8192.0);
    info.coef2 = std::int32_t(c * c * -4096.0);
    *out = info;
    return true;
}

Decoder::Decoder(const Info& info, Reader read) : info_(info), read_(std::move(read)) {
    at_ = info_.data;
    group_.resize(std::size_t(info_.block) * info_.channels);
    decoded_.resize(std::size_t(info_.block - 2) * 2 * info_.channels);
    used_ = decoded_.size() / info_.channels;
}

/* The next group of blocks (one per channel), decoded. */
bool Decoder::FillBlock() {
    const std::size_t want = group_.size();
    if (read_(at_, group_.data(), want) != want) return false;
    const int per = (info_.block - 2) * 2;                     // samples a block
    for (int ch = 0; ch < info_.channels; ++ch) {
        const std::uint8_t* blk = &group_[std::size_t(ch) * info_.block];
        const std::uint16_t raw = Be16(blk);
        if (raw & 0x8000) return false;                         // the stream's end mark
        const std::int32_t scale = std::int32_t(raw & 0x1FFF) + 1;
        std::int32_t h1 = hist_[ch][0], h2 = hist_[ch][1];
        for (int i = 0; i < per; ++i) {
            const std::uint8_t byte = blk[2 + i / 2];
            int nibble = (i & 1) ? (byte & 0x0F) : (byte >> 4);
            if (nibble & 8) nibble -= 16;
            std::int32_t s = nibble * scale + ((info_.coef1 * h1 + info_.coef2 * h2) >> 12);
            s = std::clamp(s, -32768, 32767);
            h2 = h1;
            h1 = s;
            decoded_[std::size_t(i) * info_.channels + ch] = std::int16_t(s);
        }
        hist_[ch][0] = h1;
        hist_[ch][1] = h2;
    }
    at_ += want;
    used_ = 0;
    return true;
}

std::size_t Decoder::Decode(std::int16_t* out, std::size_t frames, bool loop) {
    const std::size_t per = std::size_t(info_.block - 2) * 2;
    std::size_t given = 0;
    while (given < frames && !ended_) {
        const bool looping = loop && info_.loop;
        const std::uint32_t end = looping ? info_.loop_end : info_.samples;
        if (position_ >= end) {
            if (!looping) {
                ended_ = true;
                break;
            }
            // Back to the loop's start: its block, the samples before it in
            // that block passed over; the prediction goes on as it was.
            const std::uint32_t into = info_.loop_start % std::uint32_t(per);
            at_ = info_.loop_start_byte;
            position_ = info_.loop_start - into;
            used_ = per;
            if (!FillBlock()) {
                ended_ = true;
                break;
            }
            used_ = into;
            position_ += into;
            continue;
        }
        if (used_ >= per && !FillBlock()) {
            ended_ = true;
            break;
        }
        const std::size_t n = std::min({frames - given, per - used_, std::size_t(end - position_)});
        std::memcpy(out + given * info_.channels, &decoded_[used_ * info_.channels],
                    n * info_.channels * sizeof(std::int16_t));
        given += n;
        used_ += n;
        position_ += std::uint32_t(n);
    }
    return given;
}

}  // namespace ps2host::adx
