/*
 * The IOP, as the EE sees it over SIF: high-level emulation of the I/O
 * processor's side of the SIF command and RPC protocol.
 *
 * The EE's SDK sends commands with SifSetDma: a 16-byte header - packet size,
 * extra-data size and address, command id - and the command's fields. The IOP
 * answers by DMA-ing a packet into the EE's receive buffer, whose address the EE
 * sent first (command 0x80000000), and raising the SIF0 DMA interrupt; the
 * game's own handler reads it from there. Here the answer is written into that
 * buffer and the interrupt raised by the scheduler, between threads, as the
 * hardware's would arrive.
 *
 * RPC: binding to a server (0x80000009) and calling one (0x8000000A) are
 * answered with an RPC-end packet (0x80000008). A call runs a host
 * implementation of the server, if there is one, with the data the EE sent;
 * what it returns is written to the EE's receive buffer. A server with no host
 * implementation still binds, so the game goes on; its calls are noted - server
 * and procedure - so the report says which IOP services the game needs.
 */

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <map>
#include <string>
#include <vector>

#include "ps2host/host.h"
#include "ps2host/iop_census.h"
#include "ps2host/iop_vm.h"
#include "ps2host/memory.h"
#include "ps2host/run.h"
#include "ps2host/system_census.h"

namespace ps2host {

namespace {

constexpr u32 kChangeSaddr = 0x80000000u, kSetSreg = 0x80000001u, kReset = 0x80000003u;
constexpr u32 kRpcEnd = 0x80000008u, kRpcBind = 0x80000009u, kRpcCall = 0x8000000Au;
constexpr u32 kSif0Channel = 5;
// Where the host pretends each bound server lives in IOP memory: never read by
// the EE, only compared with zero (bound or not) and handed back on calls.
constexpr u32 kServerBase = 0x00180000u;

struct Reply {
    std::vector<u8> packet;
    u64 due_ns = 0;                      // not before (ClockNs); 0: at once
};

struct Iop {
    u32 receive_buffer = 0;              // the EE's, from command 0x80000000
    std::map<u32, u32> sregs;            // software registers, command 0x80000001
    std::map<u32, u32> servers;          // server id -> pretended IOP address
    std::deque<Reply> replies;           // packets for the EE, not yet delivered
    u64 next_delay_ns = 0;               // DelayRpcReply's, for the next RPC end
};

Iop& I() {
    static Iop iop;
    return iop;
}

std::map<u32, RpcServer>& Servers() {
    static std::map<u32, RpcServer> servers;
    return servers;
}

u32 Word(const std::vector<u8>& bytes, std::size_t at) {
    u32 value = 0;
    if (at + 4 <= bytes.size()) std::memcpy(&value, bytes.data() + at, 4);
    return value;
}

void PutWord(std::vector<u8>& bytes, std::size_t at, u32 value) {
    if (bytes.size() < at + 4) bytes.resize(at + 4);
    std::memcpy(bytes.data() + at, &value, 4);
}

std::vector<u8> ReadGuest(u32 address, u32 size) {
    std::vector<u8> bytes(size);
    Memory& m = GuestMemory();
    m.ReadBytes(address, bytes.data(), size);
    return bytes;
}

// An RPC-end packet answering `request`: its header fields, then client, the
// command it answers, the server, and the server's receive buffers.
void QueueEnd(const std::vector<u8>& request, u32 answered, u32 server,
              u32 buffer, u32 cbuffer) {
    std::vector<u8> packet(0x40, 0);
    PutWord(packet, 0, 0x40);                   // packet size; no extra data
    PutWord(packet, 8, kRpcEnd);
    PutWord(packet, 16, Word(request, 16));     // rec_id
    PutWord(packet, 20, Word(request, 20));     // pkt_addr
    PutWord(packet, 24, Word(request, 24));     // rpc_id
    PutWord(packet, 28, Word(request, 28));     // client
    PutWord(packet, 32, answered);
    PutWord(packet, 36, server);
    PutWord(packet, 40, buffer);                // the server's receive buffer
    PutWord(packet, 44, cbuffer);               // and its command buffer
    Iop& iop = I();
    const u64 due = iop.next_delay_ns ? ClockNs() + iop.next_delay_ns : 0;
    iop.next_delay_ns = 0;
    iop.replies.push_back({std::move(packet), due});
    if (OneThread()) SetOneThread(false, "an answer from a module on the IOP");
    RequestDelivery();
}

std::string Hex(u32 value) {
    char text[16];
    std::snprintf(text, sizeof text, "0x%08X", value);
    return text;
}

// An RPC server's number and, for the census, whose it is.
std::string ServerName(u32 sid) {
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

// Where a server of the host's pretends to live, given one when first bound.
u32 ServerAddress(u32 sid) {
    Iop& iop = I();
    u32& server = iop.servers[sid];
    if (!server) server = kServerBase + 0x400 * u32(iop.servers.size());
    return server;
}

// A call to a server of the host's: what it returns written to the EE.
void Answer(const char* counted, u32 server, u32 procedure, const std::vector<u8>& data, u32 receive, u32 receive_size) {
    Iop& iop = I();
    u32 sid = 0;
    for (const auto& [id, address] : iop.servers)
        if (address == server) sid = id;
    if (iop_census::On())
        iop_census::Count(counted, ServerName(sid) + " procedure " + Hex(procedure), data.size() + receive_size);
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

void Command(const std::vector<u8>& packet, const std::vector<u8>& data) {
    Iop& iop = I();
    const u32 command = Word(packet, 8);
    if (iop_census::On() && command != kRpcBind && command != kRpcCall)
        iop_census::Count("SIF commands", command == kSetSreg ? "a software register set" : command == kReset ? "the IOP restarted"
                          : command == kChangeSaddr ? "the EE's receive buffer" : "command " + Hex(command));
    switch (command) {
        case kChangeSaddr:
            iop.receive_buffer = Word(packet, 16);
            Note("sif saddr", "SIF: the EE receives at " + Hex(iop.receive_buffer));
            return;
        case kSetSreg:
            iop.sregs[Word(packet, 16)] = Word(packet, 20);
            return;
        case kReset: {
            // sceSifRebootIop: { header, s32 size, s32 flag, char arg[80] }, the
            // argument "rom0:UDNL cdrom0:\\IRX\\IOPRP234.IMG" - reboot the IOP with
            // the modules of that replacement image. Nothing runs on an IOP here,
            // but the image says which releases the game's modules will find.
            const u32 size = Word(packet, 16);
            std::string arg;
            for (u32 i = 0; i < size && i < 80 && 24 + i < packet.size() && packet[24 + i]; ++i)
                arg += char(packet[24 + i]);
            const std::size_t space = arg.find(' ');
            const std::string image = space == std::string::npos ? "" : arg.substr(space + 1);
            Note("sif reset", "SIF: IOP reboot: " + (arg.empty() ? std::string("(the ROM's modules)") : arg));
            if (!image.empty()) UseIopImage(image);
            return;
        }
        case kRpcBind: {
            const u32 sid = Word(packet, 32);
            if (iop_census::On()) iop_census::Count("RPC servers bound", ServerName(sid));
            u32 vm_server = 0, buffer = 0, cbuffer = 0;
            if (iop::RpcServer(sid, &vm_server, &buffer, &cbuffer)) {
                Note("bind " + Hex(sid), "SIF: bound to IOP server " + Hex(sid) +
                     " (a module the host runs)");
                QueueEnd(packet, kRpcBind, vm_server, buffer, cbuffer);
                return;
            }
            const u32 server = ServerAddress(sid);
            Note("bind " + Hex(sid), "SIF: bound to IOP server " + Hex(sid) +
                 (Servers().count(sid) ? "" : " (no host implementation yet)"));
            QueueEnd(packet, kRpcBind, server, server + 0x100, server + 0x200);
            return;
        }
        case kRpcCall: {
            // struct SifRpcCallPkt: header, rec_id, pkt_addr, rpc_id, client,
            // rpc_number, send_size, receive, recv_size, rmode, server
            const u32 procedure = Word(packet, 32), receive = Word(packet, 40);
            const u32 receive_size = Word(packet, 44), server = Word(packet, 52);
            if (census::On()) {
                u32 id = server;                // (a module's own server by its address: sceSifBindRpc's note names it)
                for (const auto& [known, address] : iop.servers)
                    if (address == server) id = known;
                census::Count(census::Kind::Rpc, id, procedure);
            }
            if (iop::OwnsServer(server)) {
                if (iop_census::On())
                    iop_census::Count("RPC calls to a module interpreted", "server " + Hex(server) + " procedure " + Hex(procedure), data.size());
                iop::RpcCall(server, procedure, Word(packet, 36), receive, receive_size, packet);
                return;
            }
            Answer("RPC calls", server, procedure, data, receive, receive_size);
            QueueEnd(packet, kRpcCall, server, server + 0x100, server + 0x200);
            return;
        }
        default:
            if (!(command & 0x80000000u)) {
                // A command for a module's own handler (sceSifAddCmdHandler on
                // the IOP): run it there, if a module the host runs added one.
                if (iop::HasCommandHandler(command)) {
                    iop::Command(command, packet);
                    return;
                }
                Note("sif user " + Hex(command), "SIF: command " + Hex(command) +
                     " for a module the host does not run (dropped)");
                return;
            }
            Note("sif command " + Hex(command), "SIF: command " + Hex(command) + " (not handled)");
            return;
    }
}

}  // namespace

void RegisterRpcServer(u32 sid, RpcServer server) { Servers()[sid] = std::move(server); }

u32 BoundRpcServer(u32 sid) {
    u32 server = 0, buffer = 0, cbuffer = 0;
    if (iop::RpcServer(sid, &server, &buffer, &cbuffer)) return 0;
    if (iop_census::On()) iop_census::Count("servers bound without the SIF", ServerName(sid));
    return ServerAddress(sid);
}

void AnswerRpc(u32 server, u32 procedure, const std::vector<u8>& data, u32 receive, u32 receive_size) {
    Answer("calls answered without the SIF", server, procedure, data, receive, receive_size);
    I().next_delay_ns = 0;
}

// SifSetDma: the transfers the EE queues for the IOP. A command packet is the
// one that starts with a header naming a SIF command; a transfer before it in
// the same list is the command's extra data (an RPC call's arguments).
void SifDma(u32 transfers, u32 count) {
    Memory& m = GuestMemory();
    std::vector<u8> data;
    for (u32 i = 0; i < count; ++i) {
        // struct SifDmaTransfer { void* src; void* dest; int size; int attr; }
        const u32 t = transfers + 16 * i;
        const u32 src = u32(m.Read(t, 4)), dest = u32(m.Read(t + 4, 4));
        const u32 size = u32(m.Read(t + 8, 4));
        if (iop_census::On()) iop_census::Count("SIF transfers", "from the EE", size);
        std::vector<u8> bytes = ReadGuest(src, size);
        const u32 command = Word(bytes, 8);
        // A command packet's header gives its own size; user commands (below
        // 0x80000000) are a module's, system ones the SIF library's. A user
        // command no module handles is not one: data that only looks like a
        // header (its first byte the transfer's size, its third word small) -
        // Mister Mosquito's music stream control, 16 bytes - goes to memory.
        const bool user = command < 0x100u && iop::HasCommandHandler(command);
        if (size >= 16 && (command & 0x80000000u || user) && (Word(bytes, 0) & 0xFF) == size) {
            Command(bytes, data);
            data.clear();
        } else {
            // Extra data, DMA'd into IOP memory where the sender said - a
            // module reads it there. The address may be a segment's
            // (0x80000000, 0xA0000000: EA's DirtySock sends its RPC ring's
            // descriptor to 0xA0xxxxxx); the IOP's RAM is what it names. Data
            // for the host's own servers is bound for their pretended
            // addresses, above any module's memory.
            const u32 physical = dest & 0x1FFFFFFFu;
            if (physical < kServerBase)
                m.WriteBytes(kIopRamBase + physical, bytes.data(), size);
            static const bool sif_log = std::getenv("PS2HOST_SIF_LOG") != nullptr;
            if (sif_log)
                std::fprintf(stderr, "[sif] data %u bytes from 0x%08X to IOP 0x%08X: %08X %08X %08X %08X\n",
                             unsigned(size), unsigned(src), unsigned(dest), unsigned(Word(bytes, 0)),
                             unsigned(Word(bytes, 4)), unsigned(Word(bytes, 8)), unsigned(Word(bytes, 12)));
            data = std::move(bytes);
        }
    }
}

void QueueRpcEnd(const std::vector<u8>& request, u32 server, u32 buffer, u32 cbuffer) {
    QueueEnd(request, kRpcCall, server, buffer, cbuffer);
}

void QueueIopPacket(std::vector<u8> packet) {
    I().replies.push_back({std::move(packet), 0});
    if (OneThread()) SetOneThread(false, "an answer from a module on the IOP");
    RequestDelivery();
}

void DelayRpcReply(u64 ns) { I().next_delay_ns = ns; }

// Deliver one queued answer: into the EE's receive buffer, then the SIF0 DMA
// interrupt. False when none is waiting - or the first is not due yet (the
// IOP answers in order: nothing overtakes it).
bool IopReplyPending() {
    const Iop& iop = I();
    return !iop.replies.empty() && iop.receive_buffer && iop.replies.front().due_ns <= ClockNs();
}

size_t IopRepliesQueued() { return I().replies.size(); }

bool DeliverIopReply() {
    Iop& iop = I();
    if (!IopReplyPending()) return false;
    std::vector<u8> packet = std::move(iop.replies.front().packet);
    iop.replies.pop_front();
    if (iop_census::On()) iop_census::Count("SIF transfers", "to the EE, with an interrupt", packet.size());
    Memory& m = GuestMemory();
    m.WriteBytes(iop.receive_buffer, packet.data(), packet.size());
    RaiseDmac(kSif0Channel);
    return true;
}

}  // namespace ps2host
