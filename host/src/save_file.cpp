/*
 * A port's own save files (save_file.h).
 */

#include "ps2host/save_file.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <system_error>
#include <thread>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/file.h>
#include <unistd.h>
#endif

namespace ps2host {
namespace save {

namespace fs = std::filesystem;

// ---- values -----------------------------------------------------------------

namespace {

const Value kNothing;

bool NameBefore(const std::pair<std::string, Value>& member, const std::string& name) { return member.first < name; }

void WriteText(std::string* out, const std::string& text) {
    out->push_back('"');
    for (const char ch : text) {
        const unsigned char byte = static_cast<unsigned char>(ch);
        if (ch == '"' || ch == '\\') {
            out->push_back('\\');
            out->push_back(ch);
        } else if (ch == '\n') {
            *out += "\\n";
        } else if (byte < 0x20) {
            char code[8];
            std::snprintf(code, sizeof code, "\\u%04x", byte);
            *out += code;
        } else {
            out->push_back(ch);
        }
    }
    out->push_back('"');
}

/* Reads one JSON document; no deeper than a save ever is. */
class Reader {
public:
    explicit Reader(const std::string& text) : text_(text) {}

    bool Document(Value* out) {
        if (!Read(out, 0)) return false;
        Space();
        if (at_ != text_.size()) return Fail("something after the end");
        return true;
    }
    const std::string& why() const { return why_; }

private:
    static constexpr int kDeepest = 32;

    bool Fail(const char* what) {
        if (why_.empty()) why_ = std::string(what) + " at byte " + std::to_string(at_);
        return false;
    }
    void Space() {
        while (at_ < text_.size() && std::strchr(" \t\r\n", text_[at_]) && text_[at_]) ++at_;
    }
    bool Take(char ch) {
        Space();
        if (at_ >= text_.size() || text_[at_] != ch) return false;
        ++at_;
        return true;
    }
    bool Word(const char* word) {
        const std::size_t size = std::strlen(word);
        if (text_.compare(at_, size, word) != 0) return false;
        at_ += size;
        return true;
    }

    bool Text(std::string* out) {
        if (!Take('"')) return Fail("a text expected");
        for (;;) {
            if (at_ >= text_.size()) return Fail("a text without an end");
            const char ch = text_[at_++];
            if (ch == '"') return true;
            if (static_cast<unsigned char>(ch) < 0x20) return Fail("a line end in a text");
            if (ch != '\\') {
                out->push_back(ch);
                continue;
            }
            if (at_ >= text_.size()) return Fail("a text without an end");
            const char code = text_[at_++];
            switch (code) {
                case '"': case '\\': case '/': out->push_back(code); break;
                case 'b': out->push_back('\b'); break;
                case 'f': out->push_back('\f'); break;
                case 'n': out->push_back('\n'); break;
                case 'r': out->push_back('\r'); break;
                case 't': out->push_back('\t'); break;
                case 'u': {
                    unsigned value = 0;
                    if (at_ + 4 > text_.size()) return Fail("a \\u without four digits");
                    for (int i = 0; i < 4; ++i) {
                        const char d = text_[at_++];
                        value = value * 16;
                        if (d >= '0' && d <= '9') value += unsigned(d - '0');
                        else if (d >= 'a' && d <= 'f') value += unsigned(d - 'a' + 10);
                        else if (d >= 'A' && d <= 'F') value += unsigned(d - 'A' + 10);
                        else return Fail("a \\u without four digits");
                    }
                    if (value >= 0xD800 && value < 0xE000) return Fail("a character a save never has");
                    if (value < 0x80) {
                        out->push_back(char(value));
                    } else if (value < 0x800) {
                        out->push_back(char(0xC0 | (value >> 6)));
                        out->push_back(char(0x80 | (value & 0x3F)));
                    } else {
                        out->push_back(char(0xE0 | (value >> 12)));
                        out->push_back(char(0x80 | ((value >> 6) & 0x3F)));
                        out->push_back(char(0x80 | (value & 0x3F)));
                    }
                    break;
                }
                default: return Fail("an unknown \\ code");
            }
        }
    }

    bool Read(Value* out, int depth) {
        if (depth > kDeepest) return Fail("too deep");
        Space();
        if (at_ >= text_.size()) return Fail("the end too early");
        const char ch = text_[at_];
        if (ch == '{') {
            ++at_;
            *out = Value::Object();
            if (Take('}')) return true;
            do {
                std::string name;
                if (!Text(&name)) return false;
                if (out->Has(name)) return Fail("a member twice");
                if (!Take(':')) return Fail("':' expected");
                Value member;
                if (!Read(&member, depth + 1)) return false;
                (*out)[name] = std::move(member);
            } while (Take(','));
            return Take('}') || Fail("'}' expected");
        }
        if (ch == '[') {
            ++at_;
            *out = Value::List();
            if (Take(']')) return true;
            do {
                Value item;
                if (!Read(&item, depth + 1)) return false;
                out->Add(std::move(item));
            } while (Take(','));
            return Take(']') || Fail("']' expected");
        }
        if (ch == '"') {
            std::string text;
            if (!Text(&text)) return false;
            *out = Value(std::move(text));
            return true;
        }
        if (Word("true")) { *out = Value(true); return true; }
        if (Word("false")) { *out = Value(false); return true; }
        if (Word("null")) { *out = Value(); return true; }
        // A whole number.
        const bool negative = ch == '-';
        if (negative) ++at_;
        std::uint64_t value = 0;
        int digits = 0;
        while (at_ < text_.size() && text_[at_] >= '0' && text_[at_] <= '9') {
            if (++digits > 18) return Fail("a number too long");
            value = value * 10 + std::uint64_t(text_[at_++] - '0');
        }
        if (!digits) return Fail("a value expected");
        if (at_ < text_.size() && (text_[at_] == '.' || text_[at_] == 'e' || text_[at_] == 'E'))
            return Fail("a number that is not whole");
        *out = Value(negative ? -std::int64_t(value) : std::int64_t(value));
        return true;
    }

    const std::string& text_;
    std::size_t at_ = 0;
    std::string why_;
};

}  // namespace

const Value& Value::Get(const std::string& name) const {
    const auto at = std::lower_bound(members_.begin(), members_.end(), name, NameBefore);
    return at != members_.end() && at->first == name ? at->second : kNothing;
}

bool Value::Has(const std::string& name) const {
    const auto at = std::lower_bound(members_.begin(), members_.end(), name, NameBefore);
    return at != members_.end() && at->first == name;
}

Value& Value::operator[](const std::string& name) {
    if (kind_ != Kind::kObject) *this = Object();
    auto at = std::lower_bound(members_.begin(), members_.end(), name, NameBefore);
    if (at == members_.end() || at->first != name) at = members_.insert(at, {name, Value()});
    return at->second;
}

bool Value::Erase(const std::string& name) {
    const auto at = std::lower_bound(members_.begin(), members_.end(), name, NameBefore);
    if (at == members_.end() || at->first != name) return false;
    members_.erase(at);
    return true;
}

void Value::Add(Value item) {
    if (kind_ != Kind::kList) *this = List();
    items_.push_back(std::move(item));
}

Value& Value::At(const std::string& path) {
    Value* value = this;
    for (std::size_t from = 0;;) {
        const std::size_t slash = path.find('/', from);
        value = &(*value)[path.substr(from, slash == std::string::npos ? slash : slash - from)];
        if (slash == std::string::npos) return *value;
        from = slash + 1;
    }
}

const Value& Value::Find(const std::string& path) const {
    const Value* value = this;
    for (std::size_t from = 0;;) {
        const std::size_t slash = path.find('/', from);
        value = &value->Get(path.substr(from, slash == std::string::npos ? slash : slash - from));
        if (slash == std::string::npos) return *value;
        from = slash + 1;
    }
}

bool Value::operator==(const Value& other) const {
    return kind_ == other.kind_ && number_ == other.number_ && text_ == other.text_ && items_ == other.items_ &&
           members_ == other.members_;
}

std::string Value::Write(int indent) const {
    std::string out;
    switch (kind_) {
        case Kind::kNull: return "null";
        case Kind::kBool: return number_ ? "true" : "false";
        case Kind::kNumber: return std::to_string(number_);
        case Kind::kText: WriteText(&out, text_); return out;
        case Kind::kList: {
            bool plain = true;                       // no list or object in it: one line
            for (const Value& item : items_) plain = plain && !item.is_list() && !item.is_object();
            const std::string line = plain ? "" : "\n" + std::string(std::size_t(indent + 2), ' ');
            out = "[";
            for (std::size_t i = 0; i < items_.size(); ++i) {
                if (i) out += plain ? ", " : ",";
                out += line + items_[i].Write(indent + 2);
            }
            if (!plain) out += "\n" + std::string(std::size_t(indent), ' ');
            return out + "]";
        }
        case Kind::kObject: {
            if (members_.empty()) return "{}";
            out = "{";
            bool first = true;
            for (const auto& [name, value] : members_) {
                if (!first) out += ",";
                first = false;
                out += "\n" + std::string(std::size_t(indent + 2), ' ');
                WriteText(&out, name);
                out += ": " + value.Write(indent + 2);
            }
            return out + "\n" + std::string(std::size_t(indent), ' ') + "}";
        }
    }
    return "null";
}

bool Value::Parse(const std::string& text, Value* out, std::string* why) {
    Reader reader(text);
    if (reader.Document(out)) return true;
    *out = Value();
    if (why) *why = reader.why();
    return false;
}

// ---- files ------------------------------------------------------------------

namespace {

/* FNV-1a, 64 bits: against damage, not against a player who edits their own save. */
std::string Checksum(const std::string& text) {
    std::uint64_t hash = 0xCBF29CE484222325ull;
    for (const char ch : text) hash = (hash ^ static_cast<unsigned char>(ch)) * 0x100000001B3ull;
    char out[20];
    std::snprintf(out, sizeof out, "%016llx", static_cast<unsigned long long>(hash));
    return out;
}

fs::path Utf8Path(const std::string& path) { return fs::u8path(path); }

bool ReadAll(const fs::path& path, std::string* out) {
    std::ifstream in(path, std::ios::binary);
    if (!in) return false;
    out->assign(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
    return !in.bad();
}

/* PS2HOST_TEST_SAVE_FAULT=WHAT:NAME (a test's), for the files whose name starts so: "full", the disk takes half of it and no
   more; "half", "new" and "moved", the program ends there, as with the power gone - half of the new file written, all of it
   but not in its place yet, the old one the backup already and the new one still without its name. */
bool Fault(const char* what, const fs::path& path) {
    static const std::string fault = [] { const char* v = std::getenv("PS2HOST_TEST_SAVE_FAULT"); return std::string(v ? v : ""); }();
    if (fault.empty()) return false;
    const std::size_t colon = std::min(fault.find(':'), fault.size());
    return fault.compare(0, colon, what) == 0 && path.filename().u8string().compare(0, fault.size() - std::min(colon + 1, fault.size()), fault.substr(std::min(colon + 1, fault.size()))) == 0;
}
[[noreturn]] void PowerGone(const char* where) {
    std::fprintf(stderr, "[test] the program ends in the middle of a save: %s\n", where);
    std::fflush(stderr);
    std::_Exit(9);
}

bool WriteText(const fs::path& path, const std::string& text);

/* Writes a whole file and has the disk take it before it says so. */
bool WriteAll(const fs::path& path, const std::string& text) {
    if (const bool full = Fault("full", path); full || Fault("half", path)) {
        WriteText(path, text.substr(0, text.size() / 2));
        if (!full) PowerGone("half of the new file");
        return false;
    }
    return WriteText(path, text);
}

bool WriteText(const fs::path& path, const std::string& text) {
#ifdef _WIN32
    const HANDLE file = CreateFileW(path.c_str(), GENERIC_WRITE, 0, nullptr, CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (file == INVALID_HANDLE_VALUE) return false;
    DWORD written = 0;
    bool ok = WriteFile(file, text.data(), DWORD(text.size()), &written, nullptr) && written == text.size();
    ok = ok && FlushFileBuffers(file);
    CloseHandle(file);
    return ok;
#else
    const int file = open(path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
    if (file < 0) return false;
    std::size_t done = 0;
    while (done < text.size()) {
        const ssize_t n = write(file, text.data() + done, text.size() - done);
        if (n <= 0) break;
        done += std::size_t(n);
    }
    const bool ok = done == text.size() && fsync(file) == 0;
    close(file);
    return ok;
#endif
}

/* Moves a file over another in one step: whoever looks sees the old one or the new one. */
bool MoveOver(const fs::path& from, const fs::path& to) {
#ifdef _WIN32
    // (a virus scanner or a sync program may hold the file for a moment)
    for (int i = 0; i < 50; ++i) {
        if (MoveFileExW(from.c_str(), to.c_str(), MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH)) return true;
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
    }
    return false;
#else
    std::error_code error;
    fs::rename(from, to, error);
    return !error;
#endif
}

/* The lock two programs (or two threads) take turns with. The system drops it
   when a program ends, however it ends; the file itself stays. */
class Lock {
public:
    Lock(const fs::path& path, int wait_ms) {
        const auto until = std::chrono::steady_clock::now() + std::chrono::milliseconds(wait_ms);
        for (;;) {
#ifdef _WIN32
            file_ = CreateFileW(path.c_str(), GENERIC_READ | GENERIC_WRITE, 0, nullptr, OPEN_ALWAYS,
                                FILE_ATTRIBUTE_NORMAL, nullptr);
            if (file_ != INVALID_HANDLE_VALUE) { held_ = true; return; }
            const DWORD error = GetLastError();
            if (error != ERROR_SHARING_VIOLATION) return;
#else
            if (file_ < 0) file_ = open(path.c_str(), O_RDWR | O_CREAT | O_CLOEXEC, 0644);
            if (file_ < 0) return;
            if (flock(file_, LOCK_EX | LOCK_NB) == 0) { held_ = true; return; }
#endif
            busy_ = true;
            if (std::chrono::steady_clock::now() >= until) return;
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
        }
    }
    ~Lock() {
#ifdef _WIN32
        if (file_ != INVALID_HANDLE_VALUE) CloseHandle(file_);
#else
        if (file_ >= 0) close(file_);
#endif
    }
    Lock(const Lock&) = delete;
    Lock& operator=(const Lock&) = delete;
    bool held() const { return held_; }
    bool busy() const { return busy_; }

private:
#ifdef _WIN32
    HANDLE file_ = INVALID_HANDLE_VALUE;
#else
    int file_ = -1;
#endif
    bool held_ = false, busy_ = false;
};

enum class Found { kGood, kNone, kBad, kNewer, kUnreadable };

/* One file's data, checked and brought up to date. */
Found Open(const fs::path& path, const Options& options, Value* data) {
    std::error_code error;
    if (!fs::exists(path, error)) return error ? Found::kUnreadable : Found::kNone;
    std::string text, why;
    if (!ReadAll(path, &text)) return Found::kUnreadable;
    Value document;
    if (!Value::Parse(text, &document, &why)) {
        std::fprintf(stderr, "[save] %s: %s\n", path.filename().u8string().c_str(), why.c_str());
        return Found::kBad;
    }
    if (document.Get("format").Text() != options.format) {
        std::fprintf(stderr, "[save] %s is not a file of this kind\n", path.filename().u8string().c_str());
        return Found::kBad;
    }
    // The version first: a newer port may count its checksum another way.
    const std::int64_t version = document.Get("version").Number(-1);
    if (version > options.version) return Found::kNewer;
    const Value& held = document.Get("data");
    if (version < 1 || !held.is_object() || document.Get("checksum").Text() != Checksum(held.Write())) {
        std::fprintf(stderr, "[save] %s: its checksum does not fit\n", path.filename().u8string().c_str());
        return Found::kBad;
    }
    *data = held;
    if (version < options.version) {
        if (!options.upgrade || !options.upgrade(*data, int(version))) {
            std::fprintf(stderr, "[save] %s: version %d cannot be brought up to date\n",
                         path.filename().u8string().c_str(), int(version));
            return Found::kBad;
        }
        std::fprintf(stderr, "[save] %s: version %d brought up to %d\n", path.filename().u8string().c_str(),
                     int(version), options.version);
    }
    return Found::kGood;
}

/* A damaged file under a name of its own; false when it could not be moved (it then stays, and nothing is written). */
bool SetAside(const fs::path& path, const fs::path& folder, const std::string& name, std::vector<std::string>* kept) {
    std::error_code error;
    for (int n = 1; n < 10000; ++n) {
        const fs::path to = folder / Utf8Path(name + ".damaged-" + std::to_string(n) + ".json");
        if (fs::exists(to, error)) continue;
        if (!MoveOver(path, to)) return false;
        std::fprintf(stderr, "[save] the damaged file is kept as %s\n", to.filename().u8string().c_str());
        kept->push_back(to.filename().u8string());
        return true;
    }
    return false;
}

}  // namespace

const char* StatusText(Status status) {
    switch (status) {
        case Status::kOk: return "ok";
        case Status::kNone: return "no save yet";
        case Status::kRecovered: return "damaged or gone: the backup was taken";
        case Status::kDamaged: return "damaged, and the backup too: both set aside";
        case Status::kNewer: return "written by a newer version of the port";
        case Status::kBusy: return "in use by another program";
        case Status::kFailed: return "could not be read or written";
    }
    return "?";
}

File::File(std::string folder, std::string name, Options options)
    : folder_(std::move(folder)), name_(std::move(name)), options_(std::move(options)) {}

std::string File::path() const { return (Utf8Path(folder_) / Utf8Path(name_ + ".json")).u8string(); }

/* The file's data, or the backup's. Called with the lock held. */
Status File::Load(Value* data) {
    const fs::path folder = Utf8Path(folder_);
    const fs::path file = folder / Utf8Path(name_ + ".json");
    const fs::path backup = folder / Utf8Path(name_ + ".backup.json");
    *data = Value::Object();
    set_aside_.clear();
    const Found found = Open(file, options_, data);
    if (found == Found::kGood) return Status::kOk;
    if (found == Found::kNewer) return Status::kNewer;
    if (found == Found::kUnreadable) return Status::kFailed;       // there, but not to be had: never taken for a new player's
    *data = Value::Object();
    const Found second = Open(backup, options_, data);
    if (second == Found::kNewer) return Status::kNewer;
    if (second == Found::kUnreadable) return Status::kFailed;
    if (found == Found::kBad && !SetAside(file, folder, name_, &set_aside_)) return Status::kFailed;
    if (second == Found::kGood) {
        // Put back at once, a copy of it: the next program finds a whole file.
        std::string text;
        const fs::path fresh = folder / Utf8Path(name_ + ".new.json");
        if (!ReadAll(backup, &text) || !WriteAll(fresh, text) || !MoveOver(fresh, file)) return Status::kFailed;
        return Status::kRecovered;
    }
    *data = Value::Object();
    if (second == Found::kBad && !SetAside(backup, folder, name_, &set_aside_)) return Status::kFailed;
    return found == Found::kBad || second == Found::kBad ? Status::kDamaged : Status::kNone;
}

bool PutWhole(const fs::path& file, const std::string& text, const fs::path& backup) {
    const fs::path fresh = fs::path(file) += ".new";
    if (!WriteAll(fresh, text)) {
        std::error_code error;
        fs::remove(fresh, error);
        return false;
    }
    std::error_code error;
    if (!backup.empty() && fs::exists(file, error)) {
#ifdef _WIN32
        for (int i = 0; i < 50; ++i) {
            if (ReplaceFileW(file.c_str(), fresh.c_str(), backup.c_str(), REPLACEFILE_IGNORE_MERGE_ERRORS, nullptr,
                             nullptr))
                return true;
            // (the file may have become the backup already: the new one then only has to take its name)
            if (GetLastError() == ERROR_UNABLE_TO_MOVE_REPLACEMENT_2 || !fs::exists(file, error)) break;
            std::this_thread::sleep_for(std::chrono::milliseconds(20));
        }
        if (fs::exists(file, error)) {
            // A drive without ReplaceFile (some network and card file systems).
            if (!CopyFileW(file.c_str(), backup.c_str(), FALSE)) return false;
        }
#else
        std::string before;
        const fs::path old = fs::path(file) += ".old";
        if (!ReadAll(file, &before) || !WriteAll(old, before) || !MoveOver(old, backup)) return false;
#endif
    }
    return MoveOver(fresh, file);
}

/* The data to a new file, the file to the backup, the new file in its place. Called with the lock held. */
bool File::Store(const Value& data) {
    const fs::path folder = Utf8Path(folder_);
    const fs::path file = folder / Utf8Path(name_ + ".json");
    const fs::path backup = folder / Utf8Path(name_ + ".backup.json");
    const fs::path fresh = folder / Utf8Path(name_ + ".new.json");
    Value document = Value::Object();
    document["format"] = options_.format;
    document["version"] = options_.version;
    document["checksum"] = Checksum(data.Write());
    document["data"] = data;
    std::error_code error;
    if (!WriteAll(fresh, document.Write() + "\n")) {
        fs::remove(fresh, error);                                  // (a full disk: the half of it only takes room)
        return false;
    }
    if (Fault("new", fresh)) PowerGone("the new file not in its place");
    if (Fault("moved", fresh) && fs::exists(file, error) && MoveOver(file, backup)) PowerGone("the old file moved, the new one not");
#ifdef _WIN32
    if (fs::exists(file, error)) {
        for (int i = 0; i < 50; ++i) {
            if (ReplaceFileW(file.c_str(), fresh.c_str(), backup.c_str(), REPLACEFILE_IGNORE_MERGE_ERRORS, nullptr,
                             nullptr))
                return true;
            // (the file may have become the backup already: the new one then only has to take its name)
            if (GetLastError() == ERROR_UNABLE_TO_MOVE_REPLACEMENT_2 || !fs::exists(file, error)) break;
            std::this_thread::sleep_for(std::chrono::milliseconds(20));
        }
        if (fs::exists(file, error)) {
            // A drive without ReplaceFile (some network and card file systems).
            if (!CopyFileW(file.c_str(), backup.c_str(), FALSE)) return false;
        }
    }
#else
    if (fs::exists(file, error)) {
        std::string text;
        const fs::path old = folder / Utf8Path(name_ + ".old.json");
        if (!ReadAll(file, &text) || !WriteAll(old, text) || !MoveOver(old, backup)) return false;
    }
#endif
    return MoveOver(fresh, file);
}

Status File::Read(Value* data) {
    *data = Value::Object();
    std::error_code error;
    if (!fs::exists(Utf8Path(folder_), error)) return Status::kNone;
    const Lock lock(Utf8Path(folder_) / Utf8Path(name_ + ".lock"), options_.lock_ms);
    if (lock.held()) return Load(data);
    if (lock.busy()) return Status::kBusy;
    // Nothing can be written here, not even the lock (a write-protected folder): a whole file is read all the same.
    const Found found = Open(Utf8Path(folder_) / Utf8Path(name_ + ".json"), options_, data);
    if (found == Found::kNewer) return Status::kNewer;
    if (found == Found::kNone && Open(Utf8Path(folder_) / Utf8Path(name_ + ".backup.json"), options_, data) == Found::kNone) return Status::kNone;
    if (found != Found::kGood) *data = Value::Object();
    return found == Found::kGood ? Status::kOk : Status::kFailed;
}

Status File::Change(const std::function<bool(Value& data)>& change, Value* after) {
    std::error_code error;
    fs::create_directories(Utf8Path(folder_), error);
    const Lock lock(Utf8Path(folder_) / Utf8Path(name_ + ".lock"), options_.lock_ms);
    if (!lock.held()) return lock.busy() ? Status::kBusy : Status::kFailed;
    Value data;
    const Status found = Load(&data);
    if (found == Status::kNewer || found == Status::kFailed) return found;
    if (change(data) && !Store(data)) return Status::kFailed;
    if (after) *after = std::move(data);
    return found;
}

Status File::Remove(const std::function<bool(const Value& data)>& sure) {
    std::error_code error;
    if (!fs::exists(Utf8Path(folder_), error)) return Status::kNone;
    const Lock lock(Utf8Path(folder_) / Utf8Path(name_ + ".lock"), options_.lock_ms);
    if (!lock.held()) return lock.busy() ? Status::kBusy : Status::kFailed;
    Value data;
    const Status found = Load(&data);
    if (found == Status::kNewer || found == Status::kFailed) return found;
    if (found == Status::kNone || found == Status::kDamaged || !sure(data)) return Status::kNone;
    const fs::path folder = Utf8Path(folder_);
    for (const char* end : {".backup.json", ".json"}) {
        const fs::path file = folder / Utf8Path(name_ + end);
        // (a virus scanner may hold a file for a moment)
        for (int i = 0; i < 50 && !fs::remove(file, error) && error; ++i) std::this_thread::sleep_for(std::chrono::milliseconds(20));
        if (fs::exists(file, error)) return Status::kFailed;
    }
    return Status::kOk;
}

std::vector<std::string> File::Names(const std::string& folder, const std::string& start) {
    std::vector<std::string> names;
    std::error_code error;
    const std::string end = ".json";
    for (const auto& entry : fs::directory_iterator(Utf8Path(folder), error)) {
        std::string name = entry.path().filename().u8string();
        if (name.size() <= end.size() || name.compare(name.size() - end.size(), end.size(), end) != 0) continue;
        name.resize(name.size() - end.size());
        if (name.compare(0, start.size(), start) != 0) continue;
        // Not the files beside a save: "<name>.backup", ".new", ".old", ".damaged-<n>".
        const std::size_t dot = name.rfind('.');
        const std::string last = dot == std::string::npos ? "" : name.substr(dot + 1);
        if (last == "backup" || last == "new" || last == "old" || last.compare(0, 8, "damaged-") == 0) continue;
        names.push_back(name);
    }
    std::sort(names.begin(), names.end());
    return names;
}

// ---- bytes as text ------------------------------------------------------------

namespace {
const char kDigits[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
}

std::string ToBase64(const std::uint8_t* bytes, std::size_t size) {
    std::string out;
    out.reserve((size + 2) / 3 * 4);
    for (std::size_t i = 0; i < size; i += 3) {
        const unsigned have = unsigned(std::min<std::size_t>(size - i, 3));
        const unsigned group = unsigned(bytes[i]) << 16 | (have > 1 ? unsigned(bytes[i + 1]) << 8 : 0u) |
                               (have > 2 ? unsigned(bytes[i + 2]) : 0u);
        out.push_back(kDigits[group >> 18]);
        out.push_back(kDigits[(group >> 12) & 63]);
        out.push_back(have > 1 ? kDigits[(group >> 6) & 63] : '=');
        out.push_back(have > 2 ? kDigits[group & 63] : '=');
    }
    return out;
}

bool FromBase64(const std::string& text, std::vector<std::uint8_t>* bytes) {
    bytes->clear();
    if (text.size() % 4 != 0) return false;
    for (std::size_t i = 0; i < text.size(); i += 4) {
        unsigned group = 0;
        int missing = 0;
        for (std::size_t k = 0; k < 4; ++k) {
            const char ch = text[i + k];
            const char* digit = ch ? std::strchr(kDigits, ch) : nullptr;
            if (ch == '=' && i + 4 == text.size() && k >= 2) ++missing;
            else if (!digit || missing) return false;
            group = group << 6 | (digit ? unsigned(digit - kDigits) : 0u);
        }
        bytes->push_back(std::uint8_t(group >> 16));
        if (missing < 2) bytes->push_back(std::uint8_t(group >> 8));
        if (missing < 1) bytes->push_back(std::uint8_t(group));
    }
    return true;
}

}  // namespace save
}  // namespace ps2host
