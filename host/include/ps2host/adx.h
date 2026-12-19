/*
 * CRI ADX, decoded natively: what a game's streamed sound (music, voices,
 * ambience - CRI ADXT players) plays through instead of CRI's decoder and its
 * IOP driver feeding the SPU2's sound-data input.
 *
 * Standard ADX (encoding 3: 4-bit ADPCM, 18-byte blocks, two prediction
 * coefficients from the header's high-pass cutoff), header versions 3 and 4
 * with their loop points, any number of channels (blocks interleaved). The
 * bytes come from a reader the caller gives (a disc's sectors, a file), read
 * as they are needed; a loop goes back to its start byte, the prediction
 * carried on as CRI's players do. Not covered: the encrypted kinds (header
 * flags 8, 9), the "exponential" and fixed-coefficient encodings (4, 2) -
 * File #2's 4,186 ADX files have none.
 */
#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <vector>

namespace ps2host::adx {

struct Info {
    int channels = 0;
    int rate = 0;                       // samples a second
    std::uint32_t samples = 0;          // per channel, in all
    std::uint32_t data = 0;             // the first block's byte
    int block = 18;                     // bytes a block (per channel)
    bool loop = false;
    std::uint32_t loop_start = 0, loop_start_byte = 0, loop_end = 0;   // samples, byte
    std::int32_t coef1 = 0, coef2 = 0;
};

/* The header at the start of `bytes` (at least its first 0x40, and up to its
   data's start); false if it is not standard ADX. */
bool ParseHeader(const std::uint8_t* bytes, std::size_t size, Info* out);

class Decoder {
public:
    /* Reads up to `n` bytes at `offset` of the ADX file into `out`; how many. */
    using Reader = std::function<std::size_t(std::uint64_t offset, std::uint8_t* out, std::size_t n)>;

    Decoder(const Info& info, Reader read);
    /* Up to `frames` frames, the channels interleaved (16-bit), at the file's
       own rate; how many - fewer only at its end. `loop`: a looping file goes
       back to its loop start at its loop end (else it plays to its end). */
    std::size_t Decode(std::int16_t* out, std::size_t frames, bool loop);
    bool Ended() const { return ended_; }

private:
    bool FillBlock();

    Info info_;
    Reader read_;
    std::uint64_t at_ = 0;              // the next block group's byte
    std::uint32_t position_ = 0;        // the next sample's number
    std::vector<std::uint8_t> group_;   // a block per channel
    std::vector<std::int16_t> decoded_; // the group's 32 samples per channel, interleaved
    std::size_t used_ = 32;             // of the group's samples
    std::int32_t hist_[8][2] = {};
    bool ended_ = false;
    bool looping_ = false;
};

}  // namespace ps2host::adx
