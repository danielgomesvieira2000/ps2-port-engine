/*
 * The host's RPC servers (RegisterRpcServer, host.h), by number: who calls
 * them - the SIF's commands (iop.cpp) or a port at the call itself (AnswerRpc,
 * run.h) - is not their matter.
 */

#ifndef PS2HOST_RPC_SERVERS_H
#define PS2HOST_RPC_SERVERS_H

#include <string>
#include <vector>

#include "ps2host/host.h"
#include "ps2host/run.h"

namespace ps2host {

// Where the host pretends each bound server lives in IOP memory: never read by
// the EE, only compared with zero (bound or not) and handed back on calls.
constexpr u32 kRpcServerBase = 0x00180000u;

/* A server's number and, for the census, whose it is. */
std::string RpcServerName(u32 sid);
bool HasRpcServer(u32 sid);
/* Where it pretends to live, given one when first bound; and whose an address is. */
u32 RpcServerAddress(u32 sid);
u32 BoundRpcId(u32 server, u32 otherwise = 0);
/* A call: what the server returns written to the EE; zeros, and a note, where
   the host has none. `counted`: the census' name for the way it came. */
void CallRpcServer(const char* counted, u32 server, u32 procedure, const std::vector<u8>& data, u32 receive, u32 receive_size);

}  // namespace ps2host

#endif  /* PS2HOST_RPC_SERVERS_H */
