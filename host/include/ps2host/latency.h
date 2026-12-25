#pragma once
/*
 * How long an input takes to the screen, and inputs made at set times to measure it with.
 *
 * PS2HOST_LATENCY_LOG=FILE: a line for each thing on the way, `what,ns,...` (the steady clock): an input taken, a step made,
 * a picture handed over, given to the display, shown. What a picture shows is the game's own (its port notes it).
 *
 * PS2HOST_TEST_INPUT=FILE (a test's): inputs by the real clock, at any moment - not a frame's, as --press is: lines
 * `MS mouse DX DY` or `MS pad BUTTONS RX RY LX LY` (hexadecimal buttons in libpad's order; sticks 0 to 255, 128 the middle; held until the
 * next), MS from when real time and the frame PS2HOST_TEST_INPUT_FROM came. The mouse's as a captured mouse's, the pad's as a controller's.
 */

#include <cstdint>

namespace ps2host {
struct HostPadState;
namespace latency {
bool On();
std::uint64_t Now();
/* A line: `what`, the time (0: now), then `format`'s. Any thread. */
void Note(const char* what, std::uint64_t ns, const char* format, ...);
}  // namespace latency

bool TestInputOn();
void TestInputMouse(float* dx, float* dy);          // what has come since the last call
bool TestInputPad(HostPadState* pad);               // as it is now; false: none asked for
}  // namespace ps2host
