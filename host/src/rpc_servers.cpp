/*
 * The host's RPC servers (rpc_servers.h): a service the console's software
 * asked its second processor for, as a function of the host's.
 */

#include "rpc_servers.h"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <map>
#include <utility>

#include "ps2host/iop_census.h"
#include "ps2host/iop_vm.h"
#include "ps2host/memory.h"

namespace ps2host {

namespace {

std::map<u32, RpcServer>& Servers() {
    static std::map<u32, RpcServer> servers;
    return servers;
}

// Those bound: server id -> pretended address.
std::map<u32, u32>& Bound() {
    static std::map<u32, u32> bound;
    return bound;
}

std::string Hex(u32 value) {
    char text[16];
    std::snprintf(text, sizeof text, "0x%08X", value);
    return text;
}

}  // namespace

std::string RpcServerName(u32 sid) {
    const char* name = "";
    switch (sid) {
        case 0x80000001u: name = "files (fileio)"; break;
        case 0x80000003u: name = "IOP memory (iopheap)"; break;
        case 0x80000006u: name = "modules (loadfile)"; break;
        case 0x80000592u: name = "the drive's start"; break;
        case 0x80000593u: name = "the drive's S-commands"; break;
        case 0x80000595u: name = "the drive's N-commands"; break;
        case 0x80000597u: name = "the drive's file search"; break;
        case 0x8000059Au: case 0x8000059Cu: name = "the drive's readiness"; break;
        case 0x80000400u: name = "memory cards (mcserv)"; break;
        case 0x80000211u: name = "a USB keyboard"; break;
        case 0x80001300u: name = "controllers (dbcman)"; break;
        case 0x90000200u: name = "CRI's sound driver"; break;
        case 0x00000000u: name = "the game's sound driver"; break;
        case 0x00000001u: name = "the game's sound driver, questions"; break;
    }
    return Hex(sid) + (*name ? std::string(" ") + name : std::string());
}

bool HasRpcServer(u32 sid) { return Servers().count(sid) != 0; }

u32 BoundRpcId(u32 server, u32 otherwise) {
    for (const auto& [id, address] : Bound())
        if (address == server) otherwise = id;
    return otherwise;
}

u32 RpcServerAddress(u32 sid) {
    u32& server = Bound()[sid];
    if (!server) server = kRpcServerBase + 0x400 * u32(Bound().size());
    return server;
}

void CallRpcServer(const char* counted, u32 server, u32 procedure, const std::vector<u8>& data, u32 receive, u32 receive_size) {
    const u32 sid = BoundRpcId(server);
    if (iop_census::On())
        iop_census::Count(counted, RpcServerName(sid) + " procedure " + Hex(procedure), data.size() + receive_size);
    std::vector<u8> reply;
    auto implemented = Servers().find(sid);
    if (implemented != Servers().end()) {
        reply = implemented->second(procedure, data);
    } else {
        // Who called: the library function behind the RPC, for naming it.
        std::string callers;
        const std::vector<u32>& calls = CurrentCalls();
        for (std::size_t i = calls.size() > 4 ? calls.size() - 4 : 0; i < calls.size(); ++i)
            callers += " " + Hex(calls[i]);
        Note("call " + Hex(sid) + " " + std::to_string(procedure),
             "SIF: call to IOP server " + Hex(sid) + ", procedure " +
             std::to_string(procedure) + ", " + std::to_string(data.size()) +
             " bytes sent (no host implementation: answered with zeros); from" + callers);
    }
    Memory& m = GuestMemory();
    if (receive && receive_size) {
        std::vector<u8> answer(receive_size, 0);
        std::memcpy(answer.data(), reply.data(), std::min<std::size_t>(reply.size(), receive_size));
        m.WriteBytes(receive, answer.data(), answer.size());
    }
}

void RegisterRpcServer(u32 sid, RpcServer server) { Servers()[sid] = std::move(server); }

u32 BoundRpcServer(u32 sid) {
#if !PS2HOST_NATIVE_ONLY
    u32 server = 0, buffer = 0, cbuffer = 0;
    if (iop::RpcServer(sid, &server, &buffer, &cbuffer)) return 0;      // (a module's that is interpreted)
#endif
    if (iop_census::On()) iop_census::Count("servers bound without the SIF", RpcServerName(sid));
    return RpcServerAddress(sid);
}

void AnswerRpc(u32 server, u32 procedure, const std::vector<u8>& data, u32 receive, u32 receive_size) {
    CallRpcServer("calls answered without the SIF", server, procedure, data, receive, receive_size);
#if !PS2HOST_NATIVE_ONLY
    DelayRpcReply(0);
#endif
}

}  // namespace ps2host
