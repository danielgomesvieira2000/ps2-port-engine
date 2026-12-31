/*
 * Guest memory: the Emotion Engine's address space, as the game sees it.
 *
 *   RDRAM        32 MB at physical 0, seen through the kuseg (0x00000000),
 *                uncached (0x20000000), uncached-accelerated (0x30000000),
 *                kseg0 (0x80000000) and kseg1 (0xA0000000) windows
 *   scratchpad   16 KB at 0x70000000
 *   EE registers 64 KB at 0x10000000: timers, IPU, GIF, VIF, DMA, INTC, SIF
 *   VU memory    64 KB at 0x11000000: VU0/VU1 micro and data memory
 *   GS registers 8 KB at 0x12000000, the GS's privileged registers
 *   IOP RAM      2 MB at 0x1C000000, the I/O processor's memory as the EE sees it
 *   BIOS         4 MB at 0x1FC00000, read-only and zero unless supplied
 *   the port's   16 MB at 0x18000000, no part of the machine: data a port keeps
 *                for code it brings of its own (MapPortData; nothing until then)
 *
 * Everything else faults. Register windows are plain memory by default; a
 * Device can claim a register to give reads and writes their hardware meaning
 * (a DMA channel completing, the GS reporting a vertical blank).
 */

#ifndef PS2HOST_MEMORY_H
#define PS2HOST_MEMORY_H

#include <cstddef>
#include <cstdlib>
#include <functional>
#include <map>
#include <memory>
#include <vector>

#include "ps2rt/generated.h"
#include "ps2rt/types.h"

namespace ps2host {

constexpr u32 kRdramSize = generated::kRamSize;         /* (a port may have more than the console's: generated.h) */
constexpr u32 kConsoleRamSize = 32u << 20;              /* where the system puts the first stack and ends the heap */
constexpr u32 kScratchpadBase = 0x70000000u, kScratchpadSize = 16u << 10;
constexpr u32 kEeRegisterBase = 0x10000000u, kEeRegisterSize = 64u << 10;
constexpr u32 kVuMemoryBase = 0x11000000u, kVuMemorySize = 64u << 10;
constexpr u32 kGsRegisterBase = 0x12000000u, kGsRegisterSize = 8u << 10;
constexpr u32 kIopRamBase = 0x1C000000u, kIopRamSize = 2u << 20;
constexpr u32 kBiosBase = 0x1FC00000u, kBiosSize = 4u << 20;
constexpr u32 kPortDataBase = 0x18000000u, kPortDataSize = 16u << 20;

/* The top of the stack interrupt handlers run on. The first megabyte is the
   kernel's on the console, no game's: a stack among the game's own memory writes
   over what lies there. (Ports keep things of theirs from 0x00040000 up,
   so 0x00010000 to here is left to it; with UseRam each memory has its own.) */
constexpr u32 kInterruptStack = 0x0003FF00u;

/* A guest access that hits no memory. */
struct MemoryFault {
    u32 address;
    bool write;
};

class Memory {
public:
    Memory();
    Memory(const Memory&) = delete;         /* (ram_ points into it) */
    Memory& operator=(const Memory&) = delete;

    /* The port's own window made (zeroes); once is enough. */
    void MapPortData() { port_data_.resize(kPortDataSize); }

    /* Where `size` bytes at `address` live, or null if they span no memory. */
    u8* Translate(u32 address, u32 size, bool write = true);      /* (`write` matters to a port's own objects alone: generated.h) */

    u64 Read(u32 address, u32 size);
    void Write(u32 address, u64 value, u32 size);
    /* `count` bytes, as that many one-byte Writes would store them: at once where
       they land in plain memory and no store is watched (a disc read, an RPC's
       answer - byte by byte, a megabyte took a million Writes). */
    void WriteBytes(u32 address, const u8* bytes, std::size_t count);
    /* And `count` bytes read, as one-byte Reads would. */
    void ReadBytes(u32 address, u8* bytes, std::size_t count);

    /* Device registers: a read hook returns the value to read; a write hook
       receives the value written (already stored as plain memory). Hooks are
       per 32-bit word, in the EE and GS register windows. */
    using ReadHook = std::function<u64(u32 address, u64 stored)>;
    using WriteHook = std::function<void(u32 address, u64 value)>;
    void OnRead(u32 address, ReadHook hook);
    void OnWrite(u32 address, WriteHook hook);

    u8* rdram() { return ram_; }
    u8* scratchpad() { return scratch_; }

    /* Another main RAM (kRdramSize) and another scratchpad in the place of the ones in use, the
       caller's own (a port that holds several states of its game: two rooms at
       once), generated::ram_base and scratchpad_base with them; null: the first
       again. On the game's thread, with nothing under way that reads them. */
    void UseRam(u8* rdram, u8* scratchpad);

    /* Data of the game a port keeps in variables of its own instead of in main
       RAM: `put` writes them to their places there, `take` sets them from those.
       UseRam puts before it changes the memory and takes after, so a memory not
       in use is whole; whole() is main RAM with them put, for a copy or a file. */
    void KeepElsewhere(void (*put)(), void (*take)()) { put_ = put, take_ = take; }
    u8* whole();

    /* What a port's own window shows from now on (generated.h, kPortWindow): 8 MB of the caller's, or null. */
    void ShowInWindow(u32 window, u8* shown);

    /* A test's: every access to these places reported to `touched`, whoever makes
       it (all of main RAM's loads and stores then come through Translate: slow).
       A port that keeps such data elsewhere shows with it that nothing uses the
       places any more. Set again when they change; empty: none are watched. */
    struct Place { u32 address, size; };
    void Guard(const std::vector<Place>& places, void (*touched)(u32 address, u32 size));
    /* The same for the port's windows: an access to anything there but these places is reported (with Guard on). */
    void GuardWindows(const std::vector<Place>& places);

    /* Log every store that touches one of these guest addresses (--watch-write),
       with the value and the function storing it. */
    void WatchWrites(const std::vector<u32>& addresses);
    /* Whether any store is being watched: if not, a store to main RAM or the
       scratchpad (no register hooks there) may go straight through Translate. */
    bool watching() const { return !watched_.empty(); }

    /* The device registers the EE's thread read or wrote, by address, and how
       often (the run's report). Counted in arrays like the hooks: a map's
       lookup on each of the millions of accesses a game makes cost more than
       the access. */
    std::map<u32, u64> RegisterCounts(bool written) const;

private:
    struct Freed { void operator()(u8* p) const { std::free(p); } };
    std::unique_ptr<u8, Freed> rdram_;      /* (calloc's: what no one touches costs no memory) */
    std::vector<u8> scratchpad_, ee_registers_, vu_memory_, gs_registers_, iop_ram_, bios_, port_data_;
    u8* windows_[generated::kPortWindows] = {};     /* the port's own; generated::port_windows, but there while no access is guarded */
    std::vector<u64> in_windows_;           /* a bit a byte of them that is in use, for the guard; empty: not guarded */
    u8* ram_;                               /* main RAM and the scratchpad in use: rdram_ and scratchpad_, or UseRam's */
    u8* scratch_;
    std::vector<ReadHook> read_hooks_;      /* per register word, both windows */
    std::vector<WriteHook> write_hooks_;
    std::vector<u64> read_counts_, write_counts_;   /* per register word, as the hooks */
    std::vector<u32> watched_;               /* physical addresses */
    void Watched(u32 address, u64 value, u32 size);
    void (*put_)() = nullptr, (*take_)() = nullptr;
    void (*touched_)(u32, u32) = nullptr;
    std::vector<u64> guarded_;               /* a bit a byte of main RAM; empty: no guard */
    void Guarded(u32 offset, u32 size);
};

/* The one guest address space; the generated Read/Write hooks use it. */
Memory& GuestMemory();

}  // namespace ps2host

#endif  /* PS2HOST_MEMORY_H */
