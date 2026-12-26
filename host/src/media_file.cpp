/* A modern video file, decoded by the system (ps2host/media_file.h). */

#include "ps2host/media_file.h"

#include <algorithm>
#include <cctype>

namespace ps2host::media {
#ifdef PS2HOST_AV1
/* AV1 + Opus in WebM or Matroska, decoded by the engine itself (webm_file.cpp). */
std::unique_ptr<File> OpenMatroska(const std::string& path, std::string* error);
#endif
std::unique_ptr<File> OpenSystem(const std::string& path, std::string* error);

std::unique_ptr<File> File::Open(const std::string& path, std::string* error) {
    std::string ext = path.substr(std::min(path.size(), path.find_last_of('.')));
    for (char& ch : ext) ch = char(std::tolower(static_cast<unsigned char>(ch)));
#ifdef PS2HOST_AV1
    std::string native_why;
    if (ext == ".webm" || ext == ".mkv") {
        if (auto file = OpenMatroska(path, &native_why)) return file;
    }
#endif
    auto file = OpenSystem(path, error);
#ifdef PS2HOST_AV1
    if (!file && !native_why.empty()) *error = native_why + "; and the system: " + *error;
#endif
    return file;
}
}  // namespace ps2host::media

#ifdef _WIN32

#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#include <mfapi.h>
#include <mferror.h>
#include <mfidl.h>
#include <mfreadwrite.h>

#include <algorithm>
#include <cstring>
#include <mutex>

namespace ps2host::media {

namespace {

template <typename T>
struct Com {
    T* p = nullptr;
    Com() = default;
    Com(const Com&) = delete;
    Com& operator=(const Com&) = delete;
    ~Com() { if (p) p->Release(); }
    T** operator&() { return &p; }
    T* operator->() const { return p; }
    explicit operator bool() const { return p != nullptr; }
};

std::wstring Wide(const std::string& utf8) {
    if (utf8.empty()) return {};
    const int n = MultiByteToWideChar(CP_UTF8, 0, utf8.data(), int(utf8.size()), nullptr, 0);
    std::wstring w(std::size_t(n), L'\0');
    MultiByteToWideChar(CP_UTF8, 0, utf8.data(), int(utf8.size()), w.data(), n);
    return w;
}

bool Started() {
    static const bool ok = [] {
        CoInitializeEx(nullptr, COINIT_MULTITHREADED);     // (already initialised otherwise: fine either way)
        return SUCCEEDED(MFStartup(MF_VERSION, MFSTARTUP_LITE));
    }();
    return ok;
}

constexpr DWORD kVideo = DWORD(MF_SOURCE_READER_FIRST_VIDEO_STREAM);
constexpr DWORD kAudio = DWORD(MF_SOURCE_READER_FIRST_AUDIO_STREAM);
constexpr int kRate = 48000;

class MfFile final : public File {
public:
    ~MfFile() override {
        if (reader_) reader_->Release();
    }

    /* With the PC's hardware decoders, if they give a picture: some are found
       and set up, and then fail at the first (motion JPEG's, which wants a
       Direct3D device). Without them then. */
    bool Open(const std::string& path, std::string* error) {
        if (OpenWith(path, true, error) && (!video_ || FirstVideo())) return true;
        if (reader_) reader_->Release();
        reader_ = nullptr;
        video_ = audio_ = video_done_ = false;
        width_ = height_ = audio_rate_ = channels_ = 0;
        if (!OpenWith(path, false, error)) return false;
        if (video_ && !FirstVideo()) {
            *error = "the system's decoder gives no picture of it";
            return false;
        }
        return true;
    }

    int Width() const override { return int(width_); }
    int Height() const override { return int(height_); }
    double FrameRate() const override { return rate_; }
    bool HasVideo() const override { return video_; }
    bool HasAudio() const override { return audio_; }
    const char* Decoder() const override { return "the system (Media Foundation)"; }

    bool NextVideo(std::vector<std::uint32_t>* bgra, double* seconds) override {
        if (first_ready_) {
            first_ready_ = false;
            *bgra = std::move(first_);
            *seconds = first_seconds_;
            return true;
        }
        return ReadVideo(bgra, seconds);
    }

private:
    /* The first picture, kept for the first NextVideo. */
    bool FirstVideo() { return first_ready_ = ReadVideo(&first_, &first_seconds_); }

    bool OpenWith(const std::string& path, bool hardware, std::string* error) {
        Com<IMFAttributes> attributes;
        MFCreateAttributes(&attributes, 3);
        attributes->SetUINT32(MF_SOURCE_READER_ENABLE_ADVANCED_VIDEO_PROCESSING, TRUE);
        attributes->SetUINT32(MF_READWRITE_ENABLE_HARDWARE_TRANSFORMS, hardware);
        if (FAILED(MFCreateSourceReaderFromURL(Wide(path).c_str(), attributes.p, &reader_))) {
            *error = "the system cannot open it (no decoder for its format?)";
            return false;
        }
        reader_->SetStreamSelection(DWORD(MF_SOURCE_READER_ALL_STREAMS), FALSE);
        // Pictures as RGB32 (the reader converts).
        {
            Com<IMFMediaType> type;
            MFCreateMediaType(&type);
            type->SetGUID(MF_MT_MAJOR_TYPE, MFMediaType_Video);
            type->SetGUID(MF_MT_SUBTYPE, MFVideoFormat_RGB32);
            if (SUCCEEDED(reader_->SetStreamSelection(kVideo, TRUE)) &&
                SUCCEEDED(reader_->SetCurrentMediaType(kVideo, nullptr, type.p))) {
                video_ = true;
                ReadVideoType();
            } else {
                reader_->SetStreamSelection(kVideo, FALSE);
            }
        }
        // Sound as 16-bit PCM at 48 kHz, stereo; else as the file has it, resampled here.
        if (SUCCEEDED(reader_->SetStreamSelection(kAudio, TRUE))) {
            Com<IMFMediaType> type;
            MFCreateMediaType(&type);
            type->SetGUID(MF_MT_MAJOR_TYPE, MFMediaType_Audio);
            type->SetGUID(MF_MT_SUBTYPE, MFAudioFormat_PCM);
            type->SetUINT32(MF_MT_AUDIO_BITS_PER_SAMPLE, 16);
            type->SetUINT32(MF_MT_AUDIO_SAMPLES_PER_SECOND, kRate);
            type->SetUINT32(MF_MT_AUDIO_NUM_CHANNELS, 2);
            bool ok = SUCCEEDED(reader_->SetCurrentMediaType(kAudio, nullptr, type.p));
            if (!ok) {
                Com<IMFMediaType> plain;
                MFCreateMediaType(&plain);
                plain->SetGUID(MF_MT_MAJOR_TYPE, MFMediaType_Audio);
                plain->SetGUID(MF_MT_SUBTYPE, MFAudioFormat_PCM);
                plain->SetUINT32(MF_MT_AUDIO_BITS_PER_SAMPLE, 16);
                ok = SUCCEEDED(reader_->SetCurrentMediaType(kAudio, nullptr, plain.p));
            }
            if (ok) {
                Com<IMFMediaType> actual;
                if (SUCCEEDED(reader_->GetCurrentMediaType(kAudio, &actual))) {
                    actual->GetUINT32(MF_MT_AUDIO_SAMPLES_PER_SECOND, &audio_rate_);
                    actual->GetUINT32(MF_MT_AUDIO_NUM_CHANNELS, &channels_);
                }
                audio_ = audio_rate_ > 0 && channels_ > 0;
            }
            if (!audio_) reader_->SetStreamSelection(kAudio, FALSE);
        }
        if (!video_ && !audio_) {
            *error = "no picture or sound the system can decode";
            return false;
        }
        return true;
    }

    bool ReadVideo(std::vector<std::uint32_t>* bgra, double* seconds) {
        while (video_ && !video_done_) {
            DWORD flags = 0;
            LONGLONG time = 0;
            Com<IMFSample> sample;
            if (FAILED(reader_->ReadSample(kVideo, 0, nullptr, &flags, &time, &sample))) {
                video_done_ = true;
                break;
            }
            if (flags & MF_SOURCE_READERF_CURRENTMEDIATYPECHANGED) ReadVideoType();
            if (flags & MF_SOURCE_READERF_ENDOFSTREAM) video_done_ = true;
            if (!sample) continue;
            Com<IMFMediaBuffer> buffer;
            if (FAILED(sample->ConvertToContiguousBuffer(&buffer))) continue;
            BYTE* data = nullptr;
            DWORD length = 0;
            if (FAILED(buffer->Lock(&data, nullptr, &length))) continue;
            if (!width_ || !height_ || width_ > 16384 || height_ > 16384 || std::size_t(width_) * height_ > (64u << 20)) {
                buffer->Unlock();
                video_done_ = true;             // (no film's size, or past 8K)
                break;
            }
            const LONG stride = stride_ ? stride_ : LONG(width_ * 4);
            const std::size_t row = std::size_t(width_) * 4;
            bgra->resize(std::size_t(width_) * height_);
            for (UINT32 y = 0; y < height_; ++y) {
                const LONG offset = stride > 0 ? LONG(y) * stride : LONG(height_ - 1 - y) * -stride;
                if (offset < 0 || DWORD(offset) + row > length) break;
                std::memcpy(&(*bgra)[std::size_t(y) * width_], data + offset, row);
            }
            buffer->Unlock();
            for (std::uint32_t& px : *bgra) px |= 0xFF000000u;       // RGB32's fourth byte is undefined
            *seconds = double(time) / 1e7;
            return true;
        }
        return false;
    }

public:
    std::size_t ReadAudio(std::vector<short>* out, std::size_t frames) override {
        std::size_t given = 0;
        while (given < frames) {
            if (pending_.empty()) {
                if (!audio_ || audio_done_ || !Refill()) break;
                continue;
            }
            const std::size_t n = std::min(frames - given, pending_.size() / 2);
            out->insert(out->end(), pending_.begin(), pending_.begin() + std::ptrdiff_t(n * 2));
            pending_.erase(pending_.begin(), pending_.begin() + std::ptrdiff_t(n * 2));
            given += n;
        }
        return given;
    }

private:
    void ReadVideoType() {
        Com<IMFMediaType> type;
        if (FAILED(reader_->GetCurrentMediaType(kVideo, &type))) return;
        MFGetAttributeSize(type.p, MF_MT_FRAME_SIZE, &width_, &height_);
        UINT32 num = 0, den = 0;
        if (SUCCEEDED(MFGetAttributeRatio(type.p, MF_MT_FRAME_RATE, &num, &den)) && den) rate_ = double(num) / den;
        UINT32 stride = 0;
        stride_ = SUCCEEDED(type->GetUINT32(MF_MT_DEFAULT_STRIDE, &stride)) ? LONG(INT32(stride)) : LONG(width_ * 4);
    }

    /* The next block of sound, as stereo at 48 kHz, into pending_. */
    bool Refill() {
        DWORD flags = 0;
        LONGLONG time = 0;
        Com<IMFSample> sample;
        if (FAILED(reader_->ReadSample(kAudio, 0, nullptr, &flags, &time, &sample))) return audio_done_ = true, false;
        if (flags & MF_SOURCE_READERF_ENDOFSTREAM) audio_done_ = true;
        if (!sample) return !audio_done_;
        Com<IMFMediaBuffer> buffer;
        if (FAILED(sample->ConvertToContiguousBuffer(&buffer))) return true;
        BYTE* data = nullptr;
        DWORD length = 0;
        if (FAILED(buffer->Lock(&data, nullptr, &length))) return true;
        const short* in = reinterpret_cast<const short*>(data);
        const std::size_t count = length / (2 * channels_);
        for (std::size_t i = 0; i < count; ++i) {
            const short l = in[i * channels_], r = channels_ > 1 ? in[i * channels_ + 1] : l;
            if (audio_rate_ == UINT32(kRate)) {
                pending_.push_back(l);
                pending_.push_back(r);
                continue;
            }
            // Another rate: linearly between the file's frames.
            while (phase_ < 1.0) {
                pending_.push_back(short(last_[0] + (l - last_[0]) * phase_));
                pending_.push_back(short(last_[1] + (r - last_[1]) * phase_));
                phase_ += double(audio_rate_) / kRate;
            }
            phase_ -= 1.0;
            last_[0] = l;
            last_[1] = r;
        }
        buffer->Unlock();
        return true;
    }

    IMFSourceReader* reader_ = nullptr;
    std::vector<std::uint32_t> first_;
    double first_seconds_ = 0;
    bool first_ready_ = false;
    bool video_ = false, audio_ = false, video_done_ = false, audio_done_ = false;
    UINT32 width_ = 0, height_ = 0, audio_rate_ = 0, channels_ = 0;
    LONG stride_ = 0;
    double rate_ = 0;
    std::vector<short> pending_;
    double phase_ = 0;
    short last_[2] = {0, 0};
};

}  // namespace

std::unique_ptr<File> OpenSystem(const std::string& path, std::string* error) {
    if (!Started()) {
        *error = "Media Foundation is not available";
        return nullptr;
    }
    auto file = std::make_unique<MfFile>();
    if (!file->Open(path, error)) return nullptr;
    return file;
}

}  // namespace ps2host::media

#else

namespace ps2host::media {

std::unique_ptr<File> OpenSystem(const std::string&, std::string* error) {
    *error = "no system decoder here (AV1 + Opus in WebM/MKV, and MPEG-1/2, play on every system)";
    return nullptr;
}

}  // namespace ps2host::media

#endif
