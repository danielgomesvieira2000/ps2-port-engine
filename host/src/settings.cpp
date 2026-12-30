/*
 * The port's settings (settings.h): a map of keys to values, read from and
 * written to one text file. Lines are `key=value`; anything else (comments,
 * blank lines) is left out when the file is written again.
 */

#include "ps2host/settings.h"

#include <chrono>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <map>
#include <mutex>
#include <sstream>
#include <thread>
#include <vector>

#include "ps2host/save_file.h"

namespace ps2host {

namespace {

std::mutex g_lock;
std::map<std::string, std::string> g_values;    // in effect: the file's, and a run's own (RunSetting)
std::map<std::string, std::string> g_file;      // the file's: what is written
std::map<std::string, std::string> g_session;   // SessionSetting: over g_values, never written
std::string g_path;
std::map<std::string, std::string> g_owed;      // changes that are not in the file yet: it could not be written
std::chrono::steady_clock::time_point g_tried;  // ... when it was tried last
bool g_damaged = false;                          // the file was no settings file: not to go over the copy before it

std::string Trim(const std::string& text) {
    const auto first = text.find_first_not_of(" \t\r\n");
    if (first == std::string::npos) return "";
    return text.substr(first, text.find_last_not_of(" \t\r\n") - first + 1);
}

/* The settings as they were before the last change, beside them. */
std::filesystem::path Backup() { return std::filesystem::path(g_path).replace_extension(".backup.ini"); }

/* A file's text; kHeld: it is there and cannot be read (another program has it). */
enum class Found { kNone, kHeld, kRead };
Found Text(const std::filesystem::path& path, std::string* out) {
    std::error_code error;
    if (!std::filesystem::exists(path, error)) return error ? Found::kHeld : Found::kNone;
    std::ifstream in(path, std::ios::binary);
    if (!in) return Found::kHeld;
    out->assign(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
    return in.bad() ? Found::kHeld : Found::kRead;
}

/* What a power cut leaves of a file: nothing, or zeros. (A player's own, with whatever they wrote, is read as it is.) */
bool Damaged(const std::string& text) { return text.empty() || text.find('\0') != std::string::npos; }

std::map<std::string, std::string> Parse(const std::string& text) {
    std::map<std::string, std::string> values;
    std::istringstream in(text);
    std::string line;
    bool first = true;
    while (std::getline(in, line)) {
        // A UTF-8 byte order mark before the first line (a file saved so by
        // an editor, or PowerShell's Set-Content -Encoding utf8): not its
        // key's - the first setting was lost to it.
        if (first && line.compare(0, 3, "\xEF\xBB\xBF") == 0) line.erase(0, 3);
        first = false;
        const auto equals = line.find('=');
        if (line.empty() || line[0] == '#' || equals == std::string::npos) continue;
        const std::string key = Trim(line.substr(0, equals));
        if (!key.empty()) values[key] = Trim(line.substr(equals + 1));
    }
    return values;
}

/* The changes owed put into the file as it is now: what another program
   changed in it meanwhile stays. */
void Write() {
    if (g_path.empty()) return;
    g_tried = std::chrono::steady_clock::now();
    std::string text;
    const Found found = Text(g_path, &text);
    if (found == Found::kHeld) {
        std::fprintf(stderr, "[settings] cannot read %s: not written over\n", g_path.c_str());
        return;
    }
    if (found == Found::kRead && !Damaged(text)) {
        g_file = Parse(text);
        for (const auto& [key, value] : g_owed) g_file[key] = value;
    }
    g_damaged = found == Found::kRead ? Damaged(text) : g_damaged;
#ifdef _WIN32
    const char* const end = "\r\n";
#else
    const char* const end = "\n";
#endif
    std::string out = std::string("# The PC port's settings (PC SETTINGS in the main menu).") + end;
    for (const auto& [key, value] : g_file) out += key + "=" + value + end;
    // Whole, or not at all: written in place, a power cut or a full disk at that moment lost every setting.
    if (!save::PutWhole(g_path, out, g_damaged ? std::filesystem::path() : Backup())) {
        std::fprintf(stderr, "[settings] cannot write %s (the one before is kept)\n", g_path.c_str());
        return;
    }
    g_damaged = false;
    g_owed.clear();
}

}  // namespace

namespace {
bool g_new = false;
}
bool SettingsWereNew() { return g_new; }

void LoadSettings(const std::string& path) {
    std::lock_guard<std::mutex> hold(g_lock);
    g_path = path;
    g_values.clear();
    g_file.clear();
    g_owed.clear();
    std::string text, before;
    Found found = Text(path, &text);
    // (Held by another program - a scanner, a sync: only for a moment.)
    for (int i = 0; i < 50 && found == Found::kHeld; ++i) {
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
        found = Text(path, &text);
    }
    g_damaged = found == Found::kRead && Damaged(text);
    // Gone, as a power cut in the middle of a change leaves it: no first
    // start while the copy is there. (Held: this run has the copy's, and
    // nothing is written until the file can be read.)
    const bool other = (g_damaged || found != Found::kRead) && Text(Backup(), &before) == Found::kRead && !Damaged(before);
    if (g_damaged || found == Found::kHeld || other) {
        std::fprintf(stderr, "[settings] %s %s: %s\n", path.c_str(), g_damaged ? "is damaged" : found == Found::kHeld ? "cannot be read" : "is gone",
                     other ? "the copy from before the last change is used" : "the settings start anew");
        text = other ? before : std::string();
    }
    const bool none = found == Found::kNone && !other;
#ifdef __ANDROID__
    // (read twice in a start, the disc images already kept by the second time: a first start all the same)
    static bool first_start = false;
    first_start |= none;
    g_new = first_start;
#else
    g_new = none;
#endif
    g_values = g_file = Parse(text);
}

const std::string& SettingsPath() { return g_path; }

std::string Setting(const std::string& key, const std::string& fallback) {
    std::lock_guard<std::mutex> hold(g_lock);
    const auto session = g_session.find(key);
    if (session != g_session.end()) return session->second;
    const auto found = g_values.find(key);
    return found == g_values.end() ? fallback : found->second;
}

namespace {
bool g_players_run = false;
}
bool PlayersRun() { return g_players_run; }
void SetPlayersRun() { g_players_run = true; }

bool SettingOn(const std::string& key, bool fallback) {
    const std::string value = Setting(key, fallback ? "on" : "off");
    return value == "on" || value == "1" || value == "true" || value == "yes";
}

void SetSetting(const std::string& key, const std::string& value) {
    std::lock_guard<std::mutex> hold(g_lock);
    g_values[key] = value;
    // (One that could not be written is tried again as it is set again, at most every few seconds: a try may take one.)
    const bool same = g_file.count(key) && g_file[key] == value;
    if (same && (g_owed.empty() || std::chrono::steady_clock::now() - g_tried < std::chrono::seconds(5))) return;
    g_file[key] = value;
    if (!same) g_owed[key] = value;
    Write();
}

bool SettingsNotWritten() {
    std::lock_guard<std::mutex> hold(g_lock);
    return !g_owed.empty() && !g_path.empty();
}

void SetSettingOn(const std::string& key, bool on) { SetSetting(key, on ? "on" : "off"); }

void RunSetting(const std::string& key, const std::string& value) {
    std::lock_guard<std::mutex> hold(g_lock);
    g_values[key] = value;          // (not the file's: --setting was written with the next change of any)
}

void SessionSetting(const std::string& key, const std::string& value) {
    std::lock_guard<std::mutex> hold(g_lock);
    g_session[key] = value;
}

void ClearSessionSettings() {
    std::lock_guard<std::mutex> hold(g_lock);
    g_session.clear();
}

namespace {
struct Scheduled {
    std::string key, value;
    std::uint64_t frame;
};
std::vector<Scheduled> g_scheduled;
}  // namespace

void ScheduleSetting(const std::string& key, const std::string& value, std::uint64_t frame) {
    std::lock_guard<std::mutex> hold(g_lock);
    g_scheduled.push_back({key, value, frame});
}

void ApplyScheduledSettings(std::uint64_t frame) {
    std::lock_guard<std::mutex> hold(g_lock);
    for (const Scheduled& s : g_scheduled)
        if (s.frame == frame) g_values[s.key] = s.value;
}

}  // namespace ps2host
