#pragma once
/*
 * A phone's figures in its log (Android; phone_log.cpp): one play tells what a PC cannot - how long pictures take, the GPU,
 * the threads and their cores, the clocks as the phone gets warm, the memory. And the check, once a version, that the
 * phone's processor computes as the PC's does.
 */
#ifndef PS2HOST_PHONE_LOG_H
#define PS2HOST_PHONE_LOG_H

#include <string>

namespace ps2host {
#ifdef __ANDROID__
void PhoneLogStart();                   // the thread that writes a line every ten seconds
void PhoneLogPicture();                 // a picture is made
std::string PhoneLine();                // the short form, for the picture counter
void SelfCheck(const std::string& folder, const std::string& version);
#else
inline void PhoneLogPicture() {}
#endif
}  // namespace ps2host

#endif  /* PS2HOST_PHONE_LOG_H */
