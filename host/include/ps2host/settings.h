/*
 * The port's own settings: the PC enhancements a player chooses (fullscreen,
 * ...), kept between runs in a small text file of `key=value` lines and
 * written whenever one changes. A game's hooks offer them in its own menus
 * (Burnout 3: port/overrides.cpp, "PC SETTINGS"); the host applies them.
 */

#ifndef PS2HOST_SETTINGS_H
#define PS2HOST_SETTINGS_H

#include <cstdint>
#include <string>

namespace ps2host {

/* Reads the settings from `path` (none yet is no error) and keeps it as the
   file later changes go to. */
void LoadSettings(const std::string& path);
/* Where they are kept ("" before LoadSettings). */
const std::string& SettingsPath();

/* A setting's value, or `fallback` when it has none. */
std::string Setting(const std::string& key, const std::string& fallback = "");
bool SettingOn(const std::string& key, bool fallback = false);
/* Sets one and writes the file. */
void SetSetting(const std::string& key, const std::string& value);
void SetSettingOn(const std::string& key, bool on);
/* Removes a setting (reverting it to its default) and writes the file. */
void RemoveSetting(const std::string& key);
/* Whether a key has an explicit value set in the file or for this run. */
bool HasSetting(const std::string& key);
/* Sets one for this run only (--setting): the file is not written. */
void RunSetting(const std::string& key, const std::string& value);
/* Sets one for a session (a LAN game's host's, say): read before the file's
   value, never written to the file, until ClearSessionSettings. */
void SessionSetting(const std::string& key, const std::string& value);
void ClearSessionSettings();
/* --setting-at KEY=VALUE@FRAME: a scripted run's setting changed at a frame
   (a mod turned on or off mid-race), as RunSetting; applied as that frame's
   blank is delivered (ApplyScheduledSettings). */
void ScheduleSetting(const std::string& key, const std::string& value, std::uint64_t frame);
void ApplyScheduledSettings(std::uint64_t frame);

}  // namespace ps2host

#endif  /* PS2HOST_SETTINGS_H */
