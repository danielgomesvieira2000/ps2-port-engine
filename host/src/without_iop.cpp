/*
 * A native-only build (PS2HOST_NATIVE_ONLY): what the scheduler, the devices
 * and the program's start ask of the second processor, where there is none.
 * Its module interpreter, its libraries, its sound chip's model, its servers
 * for files, modules and memory cards and the SIF's packets are not compiled;
 * the port answers all of it natively. What is left is the sound's clock.
 */

#include <cstdio>

#include "ps2host/host.h"
#include "ps2host/iop_vm.h"
#include "ps2host/run.h"
#include "sound_clock.h"

namespace ps2host {

namespace iop {
void Run(std::uint64_t) { sound_clock::Run(); }
void EnableSound() { sound_clock::Hear(); }
void SetTrace(bool on) {
    if (on) std::fprintf(stderr, "[host] --iop-trace: this build has no second processor to trace\n");
}
std::string Report() { return {}; }
}  // namespace iop

/* Nothing answers a packet: the port takes the calls where they are made
   (BoundRpcServer, AnswerRpc), so a transfer here is one it does not know. */
void SifDma(u32, u32 count) {
    Note("sif none", "SIF: " + std::to_string(count) + " transfer(s) for the second processor, which this build does not have (dropped)");
}
bool IopReplyPending() { return false; }
size_t IopRepliesQueued() { return 0; }
bool DeliverIopReply() { return false; }

/* The controllers' server alone: the host's own, asked by the game's library. */
void InstallIopServers() { InstallDbc(); }

}  // namespace ps2host
