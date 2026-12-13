/*
 * The port's settings (settings.h): a map of keys to values, read from and
 * written to one text file. Lines are `key=value`; anything else (comments,
 * blank lines) is left out when the file is written again.
 */

#include "ps2host/settings.h"

#include <cstdio>
#include <fstream>
#include <map>
#include <mutex>
#include <vector>

namespace ps2host {

namespace {

std::mutex g_lock;
std::map<std::string, std::string> g_values;    // in effect: the file's, and a run's own (RunSetting)
std::map<std::string, std::string> g_file;      // the file's: what is written
std::map<std::string, std::string> g_session;   // SessionSetting: over g_values, never written
std::string g_path;

std::string Trim(const std::string& text) {
    const auto first = text.find_first_not_of(" \t\r\n");
    if (first == std::string::npos) return "";
    return text.substr(first, text.find_last_not_of(" \t\r\n") - first + 1);
}

void Write() {
    if (g_path.empty()) return;
    std::ofstream out(g_path, std::ios::trunc);
    if (!out) {
        std::fprintf(stderr, "[settings] cannot write %s\n", g_path.c_str());
        return;
    }
    out << "# The PC port's settings (PC SETTINGS in the main menu).\n";
    for (const auto& [key, value] : g_file) out << key << '=' << value << '\n';
}

}  // namespace

void LoadSettings(const std::string& path) {
    std::lock_guard<std::mutex> hold(g_lock);
    g_path = path;
    g_values.clear();
    g_file.clear();
    std::ifstream in(path);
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
        if (!key.empty()) g_values[key] = g_file[key] = Trim(line.substr(equals + 1));
    }
}

const std::string& SettingsPath() { return g_path; }

std::string Setting(const std::string& key, const std::string& fallback) {
    std::lock_guard<std::mutex> hold(g_lock);
    const auto session = g_session.find(key);
    if (session != g_session.end()) return session->second;
    const auto found = g_values.find(key);
    return found == g_values.end() ? fallback : found->second;
}

bool SettingOn(const std::string& key, bool fallback) {
    const std::string value = Setting(key, fallback ? "on" : "off");
    return value == "on" || value == "1" || value == "true" || value == "yes";
}

void SetSetting(const std::string& key, const std::string& value) {
    std::lock_guard<std::mutex> hold(g_lock);
    g_values[key] = value;
    if (g_file.count(key) && g_file[key] == value) return;
    g_file[key] = value;
    Write();
}

void SetSettingOn(const std::string& key, bool on) { SetSetting(key, on ? "on" : "off"); }

void RemoveSetting(const std::string& key) {
    std::lock_guard<std::mutex> hold(g_lock);
    g_values.erase(key);
    if (g_file.erase(key)) Write();
}

bool HasSetting(const std::string& key) {
    std::lock_guard<std::mutex> hold(g_lock);
    return g_session.count(key) || g_values.count(key);
}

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
