/*
 * A port's own save files: a player's progress kept as readable JSON instead
 * of on an emulated memory card. No game's name or data in here: what is in a
 * file is the port's.
 *
 *   - One file is one JSON document: {"format", "version", "checksum",
 *     "data"}. The checksum is over the data as written, so a damaged file (or
 *     one cut short) is known for one.
 *   - It is written to a new file, flushed to the disk, and swapped in; the
 *     one before is kept as "<name>.backup.json".
 *   - A damaged file is never written over: it is set aside as
 *     "<name>.damaged-<n>.json" and the backup takes its place.
 *   - A file of a newer version than the port knows is left alone: neither
 *     read nor written. One of an older version is brought up to date in
 *     memory (Options::upgrade) and written so at the next change.
 *   - Two programs may use one file: every read and every change holds the
 *     lock "<name>.lock", and a change always starts from the file as it is
 *     now, not from what the program read before (Change).
 */

#ifndef PS2HOST_SAVE_FILE_H
#define PS2HOST_SAVE_FILE_H

#include <cstdint>
#include <filesystem>
#include <functional>
#include <string>
#include <utility>
#include <vector>

namespace ps2host {
namespace save {

/* A JSON value: null, true/false, a whole number (a save holds no others), a
   text, a list, or named members in the order of their names (so that two
   files can be compared line by line). */
class Value {
public:
    enum class Kind { kNull, kBool, kNumber, kText, kList, kObject };

    Value() = default;
    Value(bool on) : kind_(Kind::kBool), number_(on ? 1 : 0) {}
    Value(int n) : kind_(Kind::kNumber), number_(n) {}
    Value(std::int64_t n) : kind_(Kind::kNumber), number_(n) {}
    Value(const char* text) : kind_(Kind::kText), text_(text) {}
    Value(std::string text) : kind_(Kind::kText), text_(std::move(text)) {}
    static Value List() { return Value(Kind::kList); }
    static Value Object() { return Value(Kind::kObject); }

    Kind kind() const { return kind_; }
    bool is_object() const { return kind_ == Kind::kObject; }
    bool is_list() const { return kind_ == Kind::kList; }
    /* The value, or `fallback` when it is of another kind. */
    std::int64_t Number(std::int64_t fallback = 0) const { return kind_ == Kind::kNumber ? number_ : fallback; }
    bool Bool(bool fallback = false) const { return kind_ == Kind::kBool ? number_ != 0 : fallback; }
    const std::string& Text() const { return text_; }            // "" when it is no text

    /* An object's member: a null one when there is none (or this is no object). */
    const Value& Get(const std::string& name) const;
    /* The member, made when there is none; a value of another kind becomes an object. */
    Value& operator[](const std::string& name);
    bool Has(const std::string& name) const;
    bool Erase(const std::string& name);
    const std::vector<std::pair<std::string, Value>>& members() const { return members_; }

    /* A list's values. */
    const std::vector<Value>& items() const { return items_; }
    std::vector<Value>& items() { return items_; }
    void Add(Value item);

    /* Down a path of members, "a/b/c": At makes what is missing, Find gives a null value for it. */
    Value& At(const std::string& path);
    const Value& Find(const std::string& path) const;

    /* As JSON, indented by two spaces; a list of numbers or texts in one line. */
    std::string Write(int indent = 0) const;
    /* From JSON; false (and why) when it is none, or holds what a save cannot. */
    static bool Parse(const std::string& text, Value* out, std::string* why = nullptr);

    bool operator==(const Value& other) const;

private:
    explicit Value(Kind kind) : kind_(kind) {}
    Kind kind_ = Kind::kNull;
    std::int64_t number_ = 0;
    std::string text_;
    std::vector<Value> items_;
    std::vector<std::pair<std::string, Value>> members_;     // sorted by name
};

enum class Status {
    kOk,
    kNone,          // there is no file yet
    kRecovered,     // it was damaged (or gone) and the backup was taken
    kDamaged,       // it and its backup are damaged: both set aside, a new one is started
    kNewer,         // written by a newer version of the port: left alone, nothing is saved
    kBusy,          // another program held the lock for too long
    kFailed         // the disk would not have it
};
const char* StatusText(Status status);

struct Options {
    std::string format;                 // what the file is ("... save"): one of another kind is not taken
    int version = 1;
    /* Brings data of `from` (lower than version) up to date; false: it cannot. */
    std::function<bool(Value& data, int from)> upgrade;
    int lock_ms = 5000;                 // how long another program's lock is waited for
};

class File {
public:
    File() = default;
    /* "<folder>/<name>.json"; the folder is made at the first write. */
    File(std::string folder, std::string name, Options options);

    /* The data as it is on the disk now. *data is an empty object when there is none. */
    Status Read(Value* data);
    /* Under one lock: the file read again, `change` applied to it, and it
       written, when `change` returns true. *after (if given) is the data as it
       is on the disk then. kOk, kNone, kRecovered and kDamaged say how the file
       was found, and that the change is on the disk; the others that it is not. */
    Status Change(const std::function<bool(Value& data)>& change, Value* after = nullptr);

    /* The file gone, its backup first (which else would come back in its place), when `sure` says so of the data as it is on the
       disk then - under the same lock, so that nobody's new file goes in place of the one meant. One of a newer version, or one
       that cannot be read, is never removed. kOk: it is gone; kNone: there was none, or `sure` said no. */
    Status Remove(const std::function<bool(const Value& data)>& sure);

    /* The names ("<name>.damaged-<n>.json") the last Read or Change set damaged files aside under: for a word to the player. */
    const std::vector<std::string>& set_aside() const { return set_aside_; }

    std::string path() const;
    const std::string& folder() const { return folder_; }
    /* The names ("<name>" of "<name>.json") of the save files in a folder that start so, sorted. */
    static std::vector<std::string> Names(const std::string& folder, const std::string& start);

private:
    Status Load(Value* data);
    bool Store(const Value& data);
    std::string folder_, name_;
    Options options_;
    std::vector<std::string> set_aside_;
};

/* A file of any kind written whole: to "<file>.new" beside it, the disk made to take it, then put in its place in one
   step - whoever looks, and a power cut, finds the old one or the new one. With `backup` the one before is kept there.
   False: not written, the old one is as it was. */
bool PutWhole(const std::filesystem::path& file, const std::string& text, const std::filesystem::path& backup = {});

/* Bytes as text and back (a block of a game's state no one has named yet). */
std::string ToBase64(const std::uint8_t* bytes, std::size_t size);
bool FromBase64(const std::string& text, std::vector<std::uint8_t>* bytes);

}  // namespace save
}  // namespace ps2host

#endif  /* PS2HOST_SAVE_FILE_H */
