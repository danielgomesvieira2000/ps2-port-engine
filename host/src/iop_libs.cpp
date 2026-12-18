/*
 * The IOP libraries a module imports, implemented by the host (iop_vm.h).
 *
 * Each function is bound by library and export number; the numbers and names
 * are the SDK's (engine/data/iop_exports.csv, from ps2sdk's export tables), and
 * the error codes are the kernel's (ps2sdk kerr.h). Arguments arrive as the
 * IOP's calling convention passes them: $a0-$a3, then the stack.
 *
 *   sysmem, sysclib, stdio   memory, C library, console output (logged as [iop])
 *   intrman                  interrupts: handlers by line, enabled and disabled;
 *                            the hardware timers' raised (TimerInterrupts).
 *                            Threads' CPU masking only marks the thread.
 *   timrman                  the six root counters, by handler or by register
 *   ioman                    the IOP's own file calls, on the disc
 *   thbase, thsemap, thevent the IOP kernel's threads, semaphores, event flags,
 *                            clock and alarms, on the interpreter's scheduler
 *   sifman, sifcmd           SIF DMA and commands, to and from the EE (iop.cpp)
 *   libsd                    the sound processor (SPU2): state is kept, sound
 *                            data is copied into SPU RAM, and transfer interrupts
 *                            arrive at the rate the hardware's would - nothing
 *                            is played yet.
 *
 * A function the host lacks stops the run with its name (iop_vm.cpp).
 */

#include <algorithm>
#include <array>
#include <cstdarg>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <cctype>
#include <map>
#include <memory>
#include <sstream>

#include "iop_vm_internal.h"
#include "spu2.h"
#include "ps2host/disc.h"
#include "ps2host/iop_sound.h"
#include "ps2host/memory.h"
#include "ps2host/run.h"
#include "ps2host/profile.h"

namespace ps2host {
namespace iop {

namespace {

constexpr s32 KE_OK = 0, KE_ILLEGAL_CONTEXT = -100, KE_UNKNOWN_THID = -407;
constexpr s32 KE_NOT_DORMANT = -414, KE_NOT_WAIT = -416, KE_CAN_NOT_WAIT = -417;
constexpr s32 KE_RELEASE_WAIT = -418, KE_SEMA_ZERO = -419, KE_EVF_COND = -421, KE_UNKNOWN_SEMID = -408;
constexpr u32 WEF_OR = 1, WEF_CLEAR = 0x10;
constexpr u64 kClockHz = 36864000;              // the IOP's system clock

using Map = LibraryTable;

u32 A(Vm& vm, Context& c, int i) { return Arg(vm, c, i); }

Outcome Ret(Context& c, u32 value) {
    Return(c, value);
    return Outcome::Return;
}

u64 UsToClock(u64 us) { return us * kClockHz / 1000000; }
u64 ClockToUs(u64 clock) { return clock * 1000000 / kClockHz; }

void Log(const std::string& text) {
    std::string line = text;
    while (!line.empty() && (line.back() == '\n' || line.back() == '\r')) line.pop_back();
    if (!line.empty()) std::fprintf(stderr, "[iop] %s\n", line.c_str());
}

// ---------------------------------------------------------------- threads

Outcome CreateThread(Vm& vm, Context& c) {
    const u32 p = A(vm, c, 0);           // iop_thread_t: attr, option, thread, stacksize, priority
    Thread t;
    t.id = vm.next_id++;
    t.entry = vm.Read(p + 8, 4);
    t.stack_size = (vm.Read(p + 12, 4) + 15) & ~15u;
    t.priority = s32(vm.Read(p + 16, 4));
    t.stack = vm.Allocate(t.stack_size);
    if (!t.stack) return Ret(c, u32(-400));          // KE_NO_MEMORY
    t.wait = Wait::Dormant;
    vm.threads[t.id] = t;
    return Ret(c, t.id);
}

Outcome Start(Vm& vm, Context& c, u32 id, u32 arg) {
    auto found = vm.threads.find(id);
    if (found == vm.threads.end()) return Ret(c, u32(KE_UNKNOWN_THID));
    Thread& t = found->second;
    if (t.wait != Wait::Dormant) return Ret(c, u32(KE_NOT_DORMANT));
    t.c = Context{};
    t.c.r[4] = arg;
    t.c.r[28] = c.r[28];
    t.c.r[29] = t.stack + t.stack_size - 16;
    t.c.r[31] = kThreadExit;
    t.c.pc = t.entry;
    t.c.npc = t.entry + 4;
    vm.MakeReady(t);
    Return(c, KE_OK);
    return vm.reschedule && !vm.in_interrupt ? Outcome::Yield : Outcome::Return;
}

Outcome StartThread(Vm& vm, Context& c) { return Start(vm, c, A(vm, c, 0), A(vm, c, 1)); }
Outcome StartThreadArgs(Vm& vm, Context& c) { return Start(vm, c, A(vm, c, 0), A(vm, c, 2)); }

Outcome ExitThread(Vm& vm, Context& c) {
    Thread* t = vm.Current();
    if (!t) return Ret(c, u32(KE_ILLEGAL_CONTEXT));
    t->ready = false;
    t->wait = Wait::Dormant;
    return Outcome::Block;
}

Outcome DeleteThread(Vm& vm, Context& c) {
    auto found = vm.threads.find(A(vm, c, 0));
    if (found == vm.threads.end()) return Ret(c, u32(KE_UNKNOWN_THID));
    if (found->second.wait != Wait::Dormant || found->first == vm.current) return Ret(c, u32(KE_NOT_DORMANT));
    vm.Free(found->second.stack);
    vm.threads.erase(found);
    return Ret(c, KE_OK);
}

/* A thread taken out of the queue of the semaphore or message box it waits
   on (it is terminated): left there, the next SignalSema handed its release
   to the dead thread and the waiter after it waited for ever - RenderWare
   Audio terminates a stream's thread waiting on the stream's lock as the
   stream stops (Burnout 3: its music stopped for good, and a screen waiting
   on a stream with it). */
void LeaveWaitQueue(Vm& vm, const Thread& t) {
    if (t.ready) return;
    if (t.wait == Wait::Sema) {
        auto found = vm.semaphores.find(t.object);
        if (found != vm.semaphores.end()) {
            auto& waiting = found->second.waiting;
            waiting.erase(std::remove(waiting.begin(), waiting.end(), t.id), waiting.end());
        }
    } else if (t.wait == Wait::Mbx) {
        auto found = vm.mailboxes.find(t.object);
        if (found != vm.mailboxes.end()) {
            auto& waiting = found->second.waiting;
            waiting.erase(std::remove_if(waiting.begin(), waiting.end(),
                                         [&](const std::pair<u32, u32>& w) { return w.first == t.id; }),
                          waiting.end());
        }
    }
}

Outcome TerminateThread(Vm& vm, Context& c) {
    auto found = vm.threads.find(A(vm, c, 0));
    if (found == vm.threads.end()) return Ret(c, u32(KE_UNKNOWN_THID));
    LeaveWaitQueue(vm, found->second);
    found->second.ready = false;
    found->second.wait = Wait::Dormant;
    return Ret(c, KE_OK);
}

Outcome GetThreadId(Vm& vm, Context& c) {
    return Ret(c, vm.in_interrupt ? u32(KE_ILLEGAL_CONTEXT) : vm.current);
}

Outcome ChangeThreadPriority(Vm& vm, Context& c) {
    u32 id = A(vm, c, 0);
    if (id == 0) id = vm.current;
    auto found = vm.threads.find(id);
    if (found == vm.threads.end()) return Ret(c, u32(KE_UNKNOWN_THID));
    found->second.priority = s32(A(vm, c, 1));
    Return(c, KE_OK);
    return vm.in_interrupt ? Outcome::Return : Outcome::Yield;
}

Outcome RotateThreadReadyQueue(Vm& vm, Context& c) {
    Return(c, KE_OK);
    return vm.in_interrupt ? Outcome::Return : Outcome::Yield;
}

Outcome GetThreadCurrentPriority(Vm& vm, Context& c) {
    Thread* t = vm.Current();
    return Ret(c, t ? u32(t->priority) : u32(KE_ILLEGAL_CONTEXT));
}

Outcome SleepThread(Vm& vm, Context& c) {
    Thread* t = vm.Current();
    if (!t) return Ret(c, u32(KE_CAN_NOT_WAIT));
    Return(c, KE_OK);
    if (t->wakeups > 0) {
        --t->wakeups;
        return Outcome::Return;
    }
    vm.Block(c, Wait::Sleep, 0);
    return Outcome::Block;
}

Outcome WakeupThread(Vm& vm, Context& c) {
    auto found = vm.threads.find(A(vm, c, 0));
    if (found == vm.threads.end()) return Ret(c, u32(KE_UNKNOWN_THID));
    Thread& t = found->second;
    if (!t.ready && t.wait == Wait::Sleep) {
        t.c.r[2] = KE_OK;
        vm.MakeReady(t);
    } else {
        ++t.wakeups;
    }
    Return(c, KE_OK);
    return vm.reschedule && !vm.in_interrupt ? Outcome::Yield : Outcome::Return;
}

// (i)ReleaseWaitThread(id): a waiting thread's wait ends in KE_RELEASE_WAIT.
Outcome ReleaseWaitThread(Vm& vm, Context& c) {
    auto found = vm.threads.find(A(vm, c, 0));
    if (found == vm.threads.end()) return Ret(c, u32(KE_UNKNOWN_THID));
    Thread& t = found->second;
    if (t.ready || t.wait == Wait::Dormant || t.wait == Wait::None) return Ret(c, u32(KE_NOT_WAIT));
    if (t.wait == Wait::Sema) {
        auto& waiting = vm.semaphores[t.object].waiting;
        waiting.erase(std::remove(waiting.begin(), waiting.end(), t.id), waiting.end());
    }
    t.c.r[2] = u32(KE_RELEASE_WAIT);
    vm.MakeReady(t);
    Return(c, KE_OK);
    return vm.reschedule && !vm.in_interrupt ? Outcome::Yield : Outcome::Return;
}

Outcome CancelWakeupThread(Vm& vm, Context& c) {
    u32 id = A(vm, c, 0);
    if (id == 0) id = vm.current;
    auto found = vm.threads.find(id);
    if (found == vm.threads.end()) return Ret(c, u32(KE_UNKNOWN_THID));
    const s32 count = found->second.wakeups;
    found->second.wakeups = 0;
    return Ret(c, u32(count));
}

// WaitVblankStart / WaitVblankEnd (vblank): the thread waits until the next
// field starts or ends - here, until the next 1/59.94 s boundary of the IOP's
// clock, which is when the host delivers the vertical blank.
Outcome WaitVblank(Vm& vm, Context& c) {
    Thread* t = vm.Current();
    if (!t) return Ret(c, u32(KE_CAN_NOT_WAIT));
    constexpr u64 kFieldUs = 16683;
    t->until_us = (vm.NowUs() / kFieldUs + 1) * kFieldUs;
    Return(c, KE_OK);
    vm.Block(c, Wait::Delay, 0);
    return Outcome::Block;
}

Outcome DelayThread(Vm& vm, Context& c) {
    Thread* t = vm.Current();
    if (!t) return Ret(c, u32(KE_CAN_NOT_WAIT));
    t->until_us = vm.NowUs() + A(vm, c, 0);
    Return(c, KE_OK);
    vm.Block(c, Wait::Delay, 0);
    return Outcome::Block;
}

void PutClock(Vm& vm, u32 p, u64 clock) {
    vm.Write(p, u32(clock), 4);
    vm.Write(p + 4, u32(clock >> 32), 4);
}

u64 GetClock(Vm& vm, u32 p) { return u64(vm.Read(p, 4)) | (u64(vm.Read(p + 4, 4)) << 32); }

Outcome GetSystemTime(Vm& vm, Context& c) {
    PutClock(vm, A(vm, c, 0), UsToClock(vm.NowUs()));
    return Ret(c, KE_OK);
}

Outcome GetSystemTimeLow(Vm& vm, Context& c) { return Ret(c, u32(UsToClock(vm.NowUs()))); }

Outcome USec2SysClock(Vm& vm, Context& c) {
    PutClock(vm, A(vm, c, 1), UsToClock(A(vm, c, 0)));
    return Ret(c, KE_OK);
}

Outcome SysClock2USec(Vm& vm, Context& c) {
    const u64 us = ClockToUs(GetClock(vm, A(vm, c, 0)));
    vm.Write(A(vm, c, 1), u32(us / 1000000), 4);
    vm.Write(A(vm, c, 2), u32(us % 1000000), 4);
    return Ret(c, KE_OK);
}

Outcome SetAlarm(Vm& vm, Context& c) {
    const u64 clock = GetClock(vm, A(vm, c, 0));
    const u32 handler = A(vm, c, 1), arg = A(vm, c, 2);
    vm.alarms[handler] = {vm.NowUs() + ClockToUs(clock), handler, arg};
    return Ret(c, KE_OK);
}

Outcome CancelAlarm(Vm& vm, Context& c) {
    vm.alarms.erase(A(vm, c, 0));
    return Ret(c, KE_OK);
}

// look_ctype_table() (sysclib): the character classes, a byte a character as
// the C library's ctype macros index them: upper 0x01, lower 0x02, digit 0x04,
// space 0x08, punctuation 0x10, control 0x20, hex digit 0x40, blank 0x80. Kept
// in IOP memory, made the first time it is asked for.
Outcome LookCtypeTable(Vm& vm, Context& c) {
    static u32 table = 0;
    if (!table) {
        table = vm.Allocate(256);
        if (!table) return Ret(c, 0);
        for (u32 ch = 0; ch < 256; ++ch) {
            u32 flags = 0;
            if (ch >= 'A' && ch <= 'Z') flags |= 0x01;
            if (ch >= 'a' && ch <= 'z') flags |= 0x02;
            if (ch >= '0' && ch <= '9') flags |= 0x04;
            if (ch == ' ' || (ch >= '\t' && ch <= '\r')) flags |= 0x08;
            if (ch > ' ' && ch < 0x7F && !(flags & 0x07)) flags |= 0x10;
            if (ch < ' ' || ch == 0x7F) flags |= 0x20;
            if ((ch >= '0' && ch <= '9') || (ch >= 'A' && ch <= 'F') || (ch >= 'a' && ch <= 'f'))
                flags |= 0x40;
            if (ch == ' ') flags |= 0x80;
            vm.Write(table + ch, flags, 1);
        }
    }
    return Ret(c, table);
}

// ---------------------------------------------------------------- message boxes

constexpr s32 KE_UNKNOWN_MBXID = -410, KE_MBOX_NOMSG = -424, KE_WAIT_DELETE = -425;

Outcome CreateMbx(Vm& vm, Context& c) {
    MessageBox box;
    box.attr = vm.Read(A(vm, c, 0), 4);          // iop_mbx_t: attr, option
    const u32 id = vm.next_id++;
    vm.mailboxes[id] = box;
    return Ret(c, id);
}

Outcome DeleteMbx(Vm& vm, Context& c) {
    auto found = vm.mailboxes.find(A(vm, c, 0));
    if (found == vm.mailboxes.end()) return Ret(c, u32(KE_UNKNOWN_MBXID));
    for (const auto& waiter : found->second.waiting) {
        Thread& t = vm.threads[waiter.first];
        t.c.r[2] = u32(KE_WAIT_DELETE);
        vm.MakeReady(t);
    }
    vm.mailboxes.erase(found);
    return Ret(c, KE_OK);
}

// SendMbx / iSendMbx(id, message): to the first thread waiting, or queued.
Outcome SendMbx(Vm& vm, Context& c) {
    auto found = vm.mailboxes.find(A(vm, c, 0));
    if (found == vm.mailboxes.end()) return Ret(c, u32(KE_UNKNOWN_MBXID));
    MessageBox& box = found->second;
    const u32 message = A(vm, c, 1);
    // The first queued that still waits here (as SignalSema: LeaveWaitQueue).
    bool given = false;
    while (!given && !box.waiting.empty()) {
        const std::pair<u32, u32> waiter = box.waiting.front();
        box.waiting.pop_front();
        auto t = vm.threads.find(waiter.first);
        if (t == vm.threads.end() || t->second.ready || t->second.wait != Wait::Mbx) continue;
        vm.Write(waiter.second, message, 4);
        t->second.c.r[2] = KE_OK;
        vm.MakeReady(t->second);
        given = true;
    }
    if (!given) box.messages.push_back(message);
    Return(c, KE_OK);
    return vm.reschedule && !vm.in_interrupt ? Outcome::Yield : Outcome::Return;
}

// ReceiveMbx(&message, id): waits for one; PollMbx: KE_MBOX_NOMSG if none.
Outcome ReceiveMbx(Vm& vm, Context& c) {
    const u32 where = A(vm, c, 0);
    auto found = vm.mailboxes.find(A(vm, c, 1));
    if (found == vm.mailboxes.end()) return Ret(c, u32(KE_UNKNOWN_MBXID));
    MessageBox& box = found->second;
    if (!box.messages.empty()) {
        vm.Write(where, box.messages.front(), 4);
        box.messages.pop_front();
        return Ret(c, KE_OK);
    }
    if (!vm.Block(c, Wait::Mbx, found->first)) return Ret(c, u32(KE_CAN_NOT_WAIT));
    box.waiting.push_back({vm.current, where});
    return Outcome::Block;
}

Outcome PollMbx(Vm& vm, Context& c) {
    const u32 where = A(vm, c, 0);
    auto found = vm.mailboxes.find(A(vm, c, 1));
    if (found == vm.mailboxes.end()) return Ret(c, u32(KE_UNKNOWN_MBXID));
    MessageBox& box = found->second;
    if (box.messages.empty()) return Ret(c, u32(KE_MBOX_NOMSG));
    vm.Write(where, box.messages.front(), 4);
    box.messages.pop_front();
    return Ret(c, KE_OK);
}

// ---------------------------------------------------------------- hardware timers

constexpr s32 KE_NO_TIMER = -150, KE_ILLEGAL_TIMERID = -151;

// The IOP's six counters as timrman hands them out (ps2sdk timrman.c): the
// clocks each can count (1 system, 2 pixel, 4 horizontal blank, 8 gated), its
// width, largest prescale, register address and interrupt code; AllocHardTimer
// tries them in kAllocOrder.
struct Counter { u32 sources, size, max_prescale, address, irq; };
constexpr Counter kCounters[6] = {
    {0xB, 16, 1, 0xBF801100u, 4},   {0xD, 16, 1, 0xBF801110u, 5},   {0x1, 16, 8, 0xBF801120u, 6},
    {0x5, 32, 1, 0xBF801480u, 14},  {0x1, 32, 256, 0xBF801490u, 15}, {0x1, 32, 256, 0xBF8014A0u, 16}};
constexpr u32 kAllocOrder[6] = {2, 5, 4, 3, 0, 1};

// AllocHardTimer(source, size, prescale): the first free counter that can
// count that clock, of that width, with that prescale. Its id, as timrman's:
// the counter's number + 1 in the top bits, its register address >> 4 below.
Outcome AllocHardTimer(Vm& vm, Context& c) {
    const u32 source = A(vm, c, 0), size = A(vm, c, 1), prescale = A(vm, c, 2);
    for (u32 index : kAllocOrder) {
        const Counter& k = kCounters[index];
        const u32 id = ((index + 1) << 28) | (k.address >> 4);
        if (vm.hard_timers.count(id) || !(k.sources & source) || k.size != size || k.max_prescale < prescale)
            continue;
        HardTimer t;
        t.source = source;
        t.prescale = std::max(1u, prescale);
        t.index = index;
        t.size = k.size;
        vm.hard_timers[id] = t;
        vm.interrupts[k.irq].enabled = false;               // timrman: DisableIntr(irq)
        return Ret(c, id);
    }
    return Ret(c, u32(KE_NO_TIMER));
}

HardTimer* TimerOf(Vm& vm, Context& c) {
    auto found = vm.hard_timers.find(A(vm, c, 0));
    return found == vm.hard_timers.end() ? nullptr : &found->second;
}

Outcome FreeHardTimer(Vm& vm, Context& c) {
    return Ret(c, vm.hard_timers.erase(A(vm, c, 0)) ? u32(KE_OK) : u32(KE_ILLEGAL_TIMERID));
}

// GetHardTimerIntrCode(id): the counter's interrupt code, for intrman.
Outcome GetHardTimerIntrCode(Vm& vm, Context& c) {
    const HardTimer* t = TimerOf(vm, c);
    return Ret(c, t ? kCounters[t->index].irq : u32(KE_ILLEGAL_TIMERID));
}

// Writes to a counter's registers, as the IOP's root counters take them
// (psx-spx; PCSX2's psxcounters): the mode word's clock bits pick the
// counter's clock (0x100: its external one - pixel for counter 0, horizontal
// blank for 1 and 3; prescales 0x200 on counter 2, bits 13-14 on 4 and 5);
// 0x08 counts from 0 again at the target, 0x10 interrupts there, 0x40 every
// time rather than once. Writing the mode restarts the counter from 0.
// When the counter, at 0 at start_us, next reaches its target.
void Schedule(HardTimer& t, u64 now) {
    const u64 width = u64(1) << t.size;
    t.due_us = t.start_us + HardTimerTicksUs(t, t.compare ? t.compare : width);
    // Already past a new target: the counter goes round its width to it (as
    // many times as it has wrapped since start_us, without 0x08).
    const u64 round = HardTimerTicksUs(t, width);
    if (t.due_us < now) t.due_us += ((now - t.due_us) / round + 1) * round;
}

// SetTimerMode(id, mode)
Outcome SetTimerMode(Vm& vm, Context& c) {
    HardTimer* t = TimerOf(vm, c);
    if (!t) return Ret(c, 0);
    const u32 mode = A(vm, c, 1) & 0xE3FFu;                  // bits 10-12 are status, not written
    const bool external = mode & 0x100;
    t->mode = mode;
    t->source = !external ? 1 : t->index == 0 ? 2 : (t->index == 1 || t->index == 3) ? 4 : 1;
    t->prescale = t->index == 2 ? (mode & 0x200 ? 8 : 1)
                : t->index >= 4 ? std::array<u32, 4>{1, 8, 16, 256}[(mode >> 13) & 3] : 1;
    t->flags = 0;
    t->interrupted = false;
    t->start_us = vm.NowUs();
    if (mode) Schedule(*t, t->start_us);
    return Ret(c, 0);
}

// GetTimerStatus(id): the mode register as read - its mode, bit 10 (no
// interrupt request pending: pulses are over at once here), 0x800 the target
// and 0x1000 overflow reached since the last read, which the read clears.
Outcome GetTimerStatus(Vm& vm, Context& c) {
    HardTimer* t = TimerOf(vm, c);
    if (!t) return Ret(c, u32(KE_ILLEGAL_TIMERID));
    const u32 status = t->mode | 0x400 | t->flags;
    t->flags = 0;
    return Ret(c, status);
}

// SetTimerCompare(id, compare): the target, of the counter's width; a counter
// already counting reaches the new one from where it is.
Outcome SetTimerCompare(Vm& vm, Context& c) {
    HardTimer* t = TimerOf(vm, c);
    if (!t) return Ret(c, 0);
    t->compare = t->size == 16 ? A(vm, c, 1) & 0xFFFF : A(vm, c, 1);
    if (t->mode) Schedule(*t, vm.NowUs());
    return Ret(c, 0);
}

// ---------------------------------------------------------------- interrupts (intrman)

constexpr s32 KE_ILLEGAL_INTRCODE = -101, KE_INTRDISABLE = -103;
constexpr s32 KE_FOUND_HANDLER = -104, KE_NOTFOUND_HANDLER = -105;

// The codes intrman takes: the interrupt controller's lines (0-0x1F), DMA
// channels 0-6 (0x20-0x26) and 7-13 (0x28-0x2E). A DMA code's mode bits
// (0x100, 0x200: its DICR's) are not kept.
bool IntrCode(u32 code) { return code < 0x27 || (code >= 0x28 && code <= 0x2E); }
// The handler table also has DMA's bus error (0x27) and the software
// interrupts (0x30, 0x31).
bool HandlerCode(u32 code) { return code <= 0x2E || code == 0x30 || code == 0x31; }

// RegisterIntrHandler(code, mode, handler, arg): one handler a line.
Outcome RegisterIntrHandler(Vm& vm, Context& c) {
    const u32 code = A(vm, c, 0);
    if (!HandlerCode(code)) return Ret(c, u32(KE_ILLEGAL_INTRCODE));
    Interrupt& line = vm.interrupts[code];
    if (line.handler) return Ret(c, u32(KE_FOUND_HANDLER));
    line.handler = A(vm, c, 2);
    line.arg = A(vm, c, 3);
    return Ret(c, KE_OK);
}

Outcome ReleaseIntrHandler(Vm& vm, Context& c) {
    const u32 code = A(vm, c, 0);
    if (!HandlerCode(code)) return Ret(c, u32(KE_ILLEGAL_INTRCODE));
    Interrupt& line = vm.interrupts[code];
    if (!line.handler) return Ret(c, u32(KE_NOTFOUND_HANDLER));
    line.handler = 0;
    return Ret(c, KE_OK);
}

Outcome EnableIntr(Vm& vm, Context& c) {
    const u32 code = A(vm, c, 0) & 0xFF;
    if (!IntrCode(code)) return Ret(c, u32(KE_ILLEGAL_INTRCODE));
    vm.interrupts[code].enabled = true;
    return Ret(c, KE_OK);
}

// DisableIntr(code, &was): *was is the code if it was enabled, else
// KE_INTRDISABLE, which it then returns too (an illegal code: *was is
// KE_INTRDISABLE, the return KE_ILLEGAL_INTRCODE).
Outcome DisableIntr(Vm& vm, Context& c) {
    const u32 code = A(vm, c, 0) & 0xFF, was = A(vm, c, 1);
    if (!IntrCode(code)) {
        if (was) vm.Write(was, u32(KE_INTRDISABLE), 4);
        return Ret(c, u32(KE_ILLEGAL_INTRCODE));
    }
    Interrupt& line = vm.interrupts[code];
    // A line no guest module handles is one the host's own services own (vblank,
    // SPU2, CDVD, SIF DMA): on the console their modules enabled it, so it reads
    // as enabled, as the engine answered before intrman was modelled.
    const bool enabled = line.enabled || !line.handler;
    line.enabled = false;
    if (was) vm.Write(was, enabled ? code : u32(KE_INTRDISABLE), 4);
    return Ret(c, enabled ? u32(KE_OK) : u32(KE_INTRDISABLE));
}

}  // namespace

bool TimerInterrupts(Vm& vm, u64 now) {
    bool behind = false;
    for (auto& [id, t] : vm.hard_timers) {
        if (!t.mode || t.handler || now < t.due_us) continue;
        t.flags |= 0x800;
        if ((t.mode & 0x10) && ((t.mode & 0x40) || !t.interrupted)) {
            t.interrupted = true;
            vm.interrupts[kCounters[t.index].irq].pending = true;
        }
        const u64 width = u64(1) << t.size;
        if (t.mode & 0x08) {
            t.start_us = t.due_us;
            t.due_us += HardTimerTicksUs(t, t.compare ? t.compare : width);
        } else {
            t.due_us += HardTimerTicksUs(t, width);
        }
        // shortcut: more than 100 ms behind (a stalled host) the targets
        // missed are dropped, not delivered in a burst.
        if (now > t.due_us + 100000) {
            t.start_us = now;
            Schedule(t, now);
        }
        behind = behind || now >= t.due_us;
    }
    // The dispatcher masks a line while its handler runs, and enables it
    // again when the handler returns nonzero (intrman).
    for (auto& [code, line] : vm.interrupts) {
        if (!line.pending || !line.enabled || !line.handler) continue;
        line.pending = false;
        line.enabled = false;
        if (vm.Call(line.handler, {line.arg})) line.enabled = true;
    }
    return behind;
}

namespace {

// SetTimerHandler(id, compare, handler, common)
Outcome SetTimerHandler(Vm& vm, Context& c) {
    HardTimer* t = TimerOf(vm, c);
    if (!t) return Ret(c, u32(KE_ILLEGAL_TIMERID));
    t->compare = A(vm, c, 1);
    t->handler = A(vm, c, 2);
    t->common = A(vm, c, 3);
    return Ret(c, KE_OK);
}

// SetupHardTimer(id, source, mode, prescale)
Outcome SetupHardTimer(Vm& vm, Context& c) {
    HardTimer* t = TimerOf(vm, c);
    if (!t) return Ret(c, u32(KE_ILLEGAL_TIMERID));
    t->source = A(vm, c, 1);
    t->prescale = std::max(1u, A(vm, c, 3));
    return Ret(c, KE_OK);
}

Outcome StartHardTimer(Vm& vm, Context& c) {
    HardTimer* t = TimerOf(vm, c);
    if (!t) return Ret(c, u32(KE_ILLEGAL_TIMERID));
    t->running = true;
    t->due_us = vm.NowUs() + HardTimerPeriodUs(*t);
    return Ret(c, KE_OK);
}

Outcome StopHardTimer(Vm& vm, Context& c) {
    HardTimer* t = TimerOf(vm, c);
    if (!t) return Ret(c, u32(KE_ILLEGAL_TIMERID));
    t->running = false;
    return Ret(c, KE_OK);
}

// sceSifGetOtherData(receive data, EE source, IOP destination, size, mode):
// EE memory read into IOP memory; done at once.
Outcome SifGetOtherData(Vm& vm, Context& c) {
    const u32 source = A(vm, c, 1), dest = A(vm, c, 2), size = A(vm, c, 3);
    Memory& ee = GuestMemory();
    for (u32 i = 0; i < size; ++i) vm.Write(dest + i, u32(ee.Read(source + i, 1)), 1);
    return Ret(c, 0);
}

// ---------------------------------------------------------------- semaphores

Outcome CreateSema(Vm& vm, Context& c) {
    const u32 p = A(vm, c, 0);           // iop_sema_t: attr, option, initial, max
    Semaphore s;
    s.attr = vm.Read(p, 4);
    s.count = s32(vm.Read(p + 8, 4));
    s.max = s32(vm.Read(p + 12, 4));
    const u32 id = vm.next_id++;
    vm.semaphores[id] = s;
    return Ret(c, id);
}

Outcome DeleteSema(Vm& vm, Context& c) {
    auto found = vm.semaphores.find(A(vm, c, 0));
    if (found == vm.semaphores.end()) return Ret(c, u32(KE_UNKNOWN_SEMID));
    for (u32 id : found->second.waiting) {
        Thread& t = vm.threads[id];
        t.c.r[2] = u32(-425);                        // KE_WAIT_DELETE
        vm.MakeReady(t);
    }
    vm.semaphores.erase(found);
    return Ret(c, KE_OK);
}

Outcome SignalSema(Vm& vm, Context& c) {
    auto found = vm.semaphores.find(A(vm, c, 0));
    if (found == vm.semaphores.end()) return Ret(c, u32(KE_UNKNOWN_SEMID));
    Semaphore& s = found->second;
    // PS2HOST_IOP_LOSE_WAKE=<pc, hex> (a test's): once, after
    // PS2HOST_IOP_LOSE_AFTER_US (20 s), a signal for a thread waiting there
    // is lost - neither wakes it nor counts - as #16's lost wake-up did, to
    // try what is meant to recover from one (a game's watchdog).
    static const u32 lose_pc = std::getenv("PS2HOST_IOP_LOSE_WAKE")
                                   ? u32(std::strtoul(std::getenv("PS2HOST_IOP_LOSE_WAKE"), nullptr, 16)) : 0;
    if (lose_pc && !s.waiting.empty()) {
        static bool lost = false;
        static const u64 after = std::getenv("PS2HOST_IOP_LOSE_AFTER_US")
                                     ? std::strtoull(std::getenv("PS2HOST_IOP_LOSE_AFTER_US"), nullptr, 10) : 20'000'000ull;
        auto waiter = vm.threads.find(s.waiting.front());
        if (!lost && vm.NowUs() >= after && waiter != vm.threads.end() && waiter->second.c.pc == lose_pc) {
            lost = true;
            std::fprintf(stderr, "[iop] a signal to semaphore %u lost on purpose (PS2HOST_IOP_LOSE_WAKE): thread %u waits on\n",
                         unsigned(found->first), unsigned(waiter->first));
            Return(c, KE_OK);
            return Outcome::Return;
        }
    }
    // The first queued that still waits here (one no longer - terminated,
    // deleted - is dropped, not given the count: LeaveWaitQueue).
    bool woke = false;
    while (!woke && !s.waiting.empty()) {
        const u32 id = s.waiting.front();
        s.waiting.pop_front();
        auto waiter = vm.threads.find(id);
        if (waiter == vm.threads.end() || waiter->second.ready || waiter->second.wait != Wait::Sema ||
            waiter->second.object != found->first)
            continue;
        waiter->second.c.r[2] = KE_OK;
        vm.MakeReady(waiter->second);
        woke = true;
        s.taker = id;
        s.taker_ra = waiter->second.c.pc;
        s.taken_us = vm.NowUs();
    }
    if (!woke && (s.count < s.max || s.max <= 0)) ++s.count;
    s.giver = vm.in_interrupt ? 0 : vm.current;
    s.giver_ra = c.r[31];
    s.given_us = vm.NowUs();
    // PS2HOST_SEMA_TRACE=<id>: each signal of that semaphore - by whom, from
    // where, whether it woke a waiter - to find what gives it.
    static const long trace_id = std::getenv("PS2HOST_SEMA_TRACE") ? std::atol(std::getenv("PS2HOST_SEMA_TRACE")) : -1;
    if (long(found->first) == trace_id) {
        static std::map<std::pair<u32, u32>, u64> seen;
        const u64 n = ++seen[{s.giver, s.giver_ra}];
        if (n <= 3 || (n & (n - 1)) == 0)
            std::fprintf(stderr, "[sema] %u given by thread %u at 0x%08X (%s), %llu times so far\n", unsigned(found->first),
                         unsigned(s.giver), s.giver_ra, woke ? "woke its waiter" : "counted", (unsigned long long)n);
    }
    Return(c, KE_OK);
    return vm.reschedule && !vm.in_interrupt ? Outcome::Yield : Outcome::Return;
}

Outcome WaitSema(Vm& vm, Context& c) {
    auto found = vm.semaphores.find(A(vm, c, 0));
    if (found == vm.semaphores.end()) return Ret(c, u32(KE_UNKNOWN_SEMID));
    Semaphore& s = found->second;
    if (s.count > 0) {
        --s.count;
        s.taker = vm.current;
        s.taker_ra = c.r[31];
        s.taken_us = vm.NowUs();
        return Ret(c, KE_OK);
    }
    if (!vm.Block(c, Wait::Sema, found->first)) return Ret(c, u32(KE_CAN_NOT_WAIT));
    s.waiting.push_back(vm.current);
    return Outcome::Block;
}

Outcome PollSema(Vm& vm, Context& c) {
    auto found = vm.semaphores.find(A(vm, c, 0));
    if (found == vm.semaphores.end()) return Ret(c, u32(KE_UNKNOWN_SEMID));
    if (found->second.count <= 0) return Ret(c, u32(KE_SEMA_ZERO));
    --found->second.count;
    found->second.taker = vm.current;
    found->second.taker_ra = c.r[31];
    found->second.taken_us = vm.NowUs();
    return Ret(c, KE_OK);
}

Outcome ReferSemaStatus(Vm& vm, Context& c) {
    auto found = vm.semaphores.find(A(vm, c, 0));
    if (found == vm.semaphores.end()) return Ret(c, u32(KE_UNKNOWN_SEMID));
    const u32 p = A(vm, c, 1);           // attr, option, initial, max, current, waiting, ...
    const Semaphore& s = found->second;
    vm.Write(p, s.attr, 4);
    vm.Write(p + 4, 0, 4);
    vm.Write(p + 8, 0, 4);
    vm.Write(p + 12, u32(s.max), 4);
    vm.Write(p + 16, u32(s.count), 4);
    vm.Write(p + 20, u32(s.waiting.size()), 4);
    return Ret(c, KE_OK);
}

// ---------------------------------------------------------------- event flags

bool Satisfied(u32 bits, u32 want, u32 mode) {
    return (mode & WEF_OR) ? (bits & want) != 0 : (bits & want) == want;
}

// Wakes the threads whose wait an event flag's new bits satisfy.
void CheckWaiters(Vm& vm, u32 id) {
    EventFlag& e = vm.events[id];
    for (auto& [tid, t] : vm.threads) {
        if (t.ready || t.wait != Wait::Event || t.object != id) continue;
        if (!Satisfied(e.bits, t.event_bits, t.event_mode)) continue;
        if (t.event_result) vm.Write(t.event_result, e.bits, 4);
        if (t.event_mode & WEF_CLEAR) e.bits &= ~t.event_bits;
        t.c.r[2] = KE_OK;
        vm.MakeReady(t);
    }
}

Outcome CreateEventFlag(Vm& vm, Context& c) {
    const u32 p = A(vm, c, 0);           // iop_event_t: attr, option, bits
    EventFlag e;
    e.attr = vm.Read(p, 4);
    e.bits = vm.Read(p + 8, 4);
    const u32 id = vm.next_id++;
    vm.events[id] = e;
    return Ret(c, id);
}

Outcome DeleteEventFlag(Vm& vm, Context& c) {
    vm.events.erase(A(vm, c, 0));
    return Ret(c, KE_OK);
}

Outcome SetEventFlag(Vm& vm, Context& c) {
    const u32 id = A(vm, c, 0);
    if (!vm.events.count(id)) return Ret(c, u32(-409));     // KE_UNKNOWN_EVFID
    vm.events[id].bits |= A(vm, c, 1);
    CheckWaiters(vm, id);
    Return(c, KE_OK);
    return vm.reschedule && !vm.in_interrupt ? Outcome::Yield : Outcome::Return;
}

Outcome ClearEventFlag(Vm& vm, Context& c) {
    const u32 id = A(vm, c, 0);
    if (!vm.events.count(id)) return Ret(c, u32(-409));
    vm.events[id].bits &= A(vm, c, 1);
    return Ret(c, KE_OK);
}

Outcome WaitEventFlag(Vm& vm, Context& c) {
    const u32 id = A(vm, c, 0), want = A(vm, c, 1), mode = A(vm, c, 2), result = A(vm, c, 3);
    if (!vm.events.count(id)) return Ret(c, u32(-409));
    EventFlag& e = vm.events[id];
    if (Satisfied(e.bits, want, mode)) {
        if (result) vm.Write(result, e.bits, 4);
        if (mode & WEF_CLEAR) e.bits &= ~want;
        return Ret(c, KE_OK);
    }
    if (!vm.Block(c, Wait::Event, id)) return Ret(c, u32(KE_CAN_NOT_WAIT));
    Thread* t = vm.Current();
    t->event_bits = want;
    t->event_mode = mode;
    t->event_result = result;
    return Outcome::Block;
}

Outcome PollEventFlag(Vm& vm, Context& c) {
    const u32 id = A(vm, c, 0), want = A(vm, c, 1), mode = A(vm, c, 2), result = A(vm, c, 3);
    if (!vm.events.count(id)) return Ret(c, u32(-409));
    EventFlag& e = vm.events[id];
    if (!Satisfied(e.bits, want, mode)) return Ret(c, u32(KE_EVF_COND));
    if (result) vm.Write(result, e.bits, 4);
    if (mode & WEF_CLEAR) e.bits &= ~want;
    return Ret(c, KE_OK);
}

Outcome ReferEventFlagStatus(Vm& vm, Context& c) {
    const u32 id = A(vm, c, 0), p = A(vm, c, 1);    // attr, option, initBits, currBits, numThreads
    if (!vm.events.count(id)) return Ret(c, u32(-409));
    const EventFlag& e = vm.events[id];
    vm.Write(p, e.attr, 4);
    vm.Write(p + 4, 0, 4);
    vm.Write(p + 8, 0, 4);
    vm.Write(p + 12, e.bits, 4);
    vm.Write(p + 16, 0, 4);
    return Ret(c, KE_OK);
}

// ---------------------------------------------------------------- memory, C library

Outcome AllocSysMemory(Vm& vm, Context& c) { return Ret(c, vm.Allocate(A(vm, c, 1))); }
Outcome FreeSysMemory(Vm& vm, Context& c) { vm.Free(A(vm, c, 0)); return Ret(c, KE_OK); }
Outcome QueryMemSize(Vm&, Context& c) { return Ret(c, kRamSize); }
Outcome QueryMaxFreeMemSize(Vm& vm, Context& c) { return Ret(c, vm.LargestFree()); }

Outcome Memcpy(Vm& vm, Context& c) {
    const u32 d = A(vm, c, 0), s = A(vm, c, 1), n = A(vm, c, 2);
    if (n) std::memmove(vm.At(d, n), vm.At(s, n), n);
    return Ret(c, d);
}

Outcome Bcopy(Vm& vm, Context& c) {
    const u32 s = A(vm, c, 0), d = A(vm, c, 1), n = A(vm, c, 2);
    if (n) std::memmove(vm.At(d, n), vm.At(s, n), n);
    return Ret(c, 0);
}

Outcome Memset(Vm& vm, Context& c) {
    const u32 d = A(vm, c, 0), n = A(vm, c, 2);
    if (n) std::memset(vm.At(d, n), int(A(vm, c, 1) & 0xFF), n);
    return Ret(c, d);
}

Outcome Bzero(Vm& vm, Context& c) {
    const u32 d = A(vm, c, 0), n = A(vm, c, 1);
    if (n) std::memset(vm.At(d, n), 0, n);
    return Ret(c, 0);
}

Outcome Memcmp(Vm& vm, Context& c) {
    const u32 n = A(vm, c, 2);
    return Ret(c, n ? u32(std::memcmp(vm.At(A(vm, c, 0), n), vm.At(A(vm, c, 1), n), n)) : 0);
}

Outcome Strlen(Vm& vm, Context& c) { return Ret(c, u32(vm.String(A(vm, c, 0), 1u << 20).size())); }

Outcome Strcpy(Vm& vm, Context& c) {
    const std::string s = vm.String(A(vm, c, 1), 1u << 20);
    std::memcpy(vm.At(A(vm, c, 0), u32(s.size()) + 1), s.c_str(), s.size() + 1);
    return Ret(c, A(vm, c, 0));
}

Outcome Strncpy(Vm& vm, Context& c) {
    const u32 d = A(vm, c, 0), n = A(vm, c, 2);
    const std::string s = vm.String(A(vm, c, 1), n);
    for (u32 i = 0; i < n; ++i) vm.Write(d + i, i < s.size() ? u8(s[i]) : 0, 1);
    return Ret(c, d);
}

Outcome Strcmp(Vm& vm, Context& c) {
    return Ret(c, u32(std::strcmp(vm.String(A(vm, c, 0), 1u << 20).c_str(),
                                  vm.String(A(vm, c, 1), 1u << 20).c_str())));
}

Outcome Strncmp(Vm& vm, Context& c) {
    const u32 n = A(vm, c, 2);
    return Ret(c, u32(std::strncmp(vm.String(A(vm, c, 0), n).c_str(),
                                   vm.String(A(vm, c, 1), n).c_str(), n)));
}

Outcome Strcat(Vm& vm, Context& c) {
    const u32 d = A(vm, c, 0);
    const std::string joined = vm.String(d, 1u << 20) + vm.String(A(vm, c, 1), 1u << 20);
    std::memcpy(vm.At(d, u32(joined.size()) + 1), joined.c_str(), joined.size() + 1);
    return Ret(c, d);
}

Outcome Strchr(Vm& vm, Context& c) {
    const u32 s = A(vm, c, 0);
    const char want = char(A(vm, c, 1));
    const std::string text = vm.String(s, 1u << 20);
    if (!want) return Ret(c, s + u32(text.size()));
    const std::size_t at = text.find(want);
    return Ret(c, at == std::string::npos ? 0 : s + u32(at));
}

Outcome Strrchr(Vm& vm, Context& c) {
    const u32 s = A(vm, c, 0);
    const std::string text = vm.String(s, 1u << 20);
    const std::size_t at = text.rfind(char(A(vm, c, 1)));
    return Ret(c, at == std::string::npos ? 0 : s + u32(at));
}

Outcome Tolower(Vm& vm, Context& c) { (void)vm; return Ret(c, u32(std::tolower(int(c.r[4] & 0xFF)))); }
Outcome Toupper(Vm& vm, Context& c) { (void)vm; return Ret(c, u32(std::toupper(int(c.r[4] & 0xFF)))); }

Outcome Strtol(Vm& vm, Context& c) {
    const u32 s = A(vm, c, 0), end = A(vm, c, 1);
    const std::string text = vm.String(s, 256);
    char* stop = nullptr;
    const long value = std::strtol(text.c_str(), &stop, int(A(vm, c, 2)));
    if (end) vm.Write(end, s + u32(stop - text.c_str()), 4);
    return Ret(c, u32(value));
}

Outcome Strtoul(Vm& vm, Context& c) {
    const u32 s = A(vm, c, 0), end = A(vm, c, 1);
    const std::string text = vm.String(s, 256);
    char* stop = nullptr;
    const unsigned long value = std::strtoul(text.c_str(), &stop, int(A(vm, c, 2)));
    if (end) vm.Write(end, s + u32(stop - text.c_str()), 4);
    return Ret(c, u32(value));
}

Outcome Strstr(Vm& vm, Context& c) {
    const u32 s = A(vm, c, 0);
    const std::string text = vm.String(s, 1u << 20);
    const std::size_t at = text.find(vm.String(A(vm, c, 1), 1u << 20));
    return Ret(c, at == std::string::npos ? 0 : s + u32(at));
}

// Arguments of a variadic call: from argument `first` on.
std::function<u32()> Varargs(Vm& vm, Context& c, int first) {
    auto index = std::make_shared<int>(first);
    return [&vm, &c, index]() { return Arg(vm, c, (*index)++); };
}

// Arguments from a va_list: on the IOP, a pointer to consecutive words.
std::function<u32()> VaList(Vm& vm, u32 list) {
    auto at = std::make_shared<u32>(list);
    return [&vm, at]() { const u32 v = vm.Read(*at, 4); *at += 4; return v; };
}

Outcome Sprintf(Vm& vm, Context& c) {
    const std::string text = Format(vm, A(vm, c, 1), Varargs(vm, c, 2));
    std::memcpy(vm.At(A(vm, c, 0), u32(text.size()) + 1), text.c_str(), text.size() + 1);
    return Ret(c, u32(text.size()));
}

Outcome Vsprintf(Vm& vm, Context& c) {
    const std::string text = Format(vm, A(vm, c, 1), VaList(vm, A(vm, c, 2)));
    std::memcpy(vm.At(A(vm, c, 0), u32(text.size()) + 1), text.c_str(), text.size() + 1);
    return Ret(c, u32(text.size()));
}

Outcome Printf(Vm& vm, Context& c) {
    const std::string text = Format(vm, A(vm, c, 0), Varargs(vm, c, 1));
    Log(text);
    return Ret(c, u32(text.size()));
}

Outcome Puts(Vm& vm, Context& c) {
    Log(vm.String(A(vm, c, 0)));
    return Ret(c, 0);
}

// ---------------------------------------------------------------- interrupts

/* A thread's interrupts off until it turns them on again: no interrupt and
   no other thread between (Execute runs its quantum on). Left out, a
   quantum's end split RenderWare Audio's critical sections - a stream's
   flags read, an interrupt's changed, the old ones written back - and its
   stream threads waited for a wake-up that had come and gone (Burnout 3:
   the music stopped mid race and a later load waited for it). The state
   given back is 1 if they were on, 0 if already off, so nested pairs keep
   them off until the outer one ends. An interrupt handler's are off anyway. */
Outcome CpuSuspendIntr(Vm& vm, Context& c) {
    Thread* t = vm.in_interrupt ? nullptr : vm.Current();
    const bool were_on = t && !t->interrupts_off;
    if (t) t->interrupts_off = true;
    if (const u32 state = A(vm, c, 0)) vm.Write(state, were_on ? 1u : 0u, 4);
    return Ret(c, KE_OK);
}

Outcome CpuResumeIntr(Vm& vm, Context& c) {
    if (Thread* t = vm.in_interrupt ? nullptr : vm.Current()) t->interrupts_off = A(vm, c, 0) == 0;
    return Ret(c, KE_OK);
}

Outcome CpuDisableIntr(Vm& vm, Context& c) {
    if (Thread* t = vm.in_interrupt ? nullptr : vm.Current()) t->interrupts_off = true;
    return Ret(c, KE_OK);
}

Outcome CpuEnableIntr(Vm& vm, Context& c) {
    if (Thread* t = vm.in_interrupt ? nullptr : vm.Current()) t->interrupts_off = false;
    return Ret(c, KE_OK);
}

Outcome Succeed(Vm&, Context& c) { return Ret(c, KE_OK); }

Outcome QueryIntrContext(Vm& vm, Context& c) { return Ret(c, vm.in_interrupt ? 1 : 0); }

// ---------------------------------------------------------------- SIF

// sceSifSetCmdBuffer(table, entries): where a module's own command handlers are
// listed. The host keeps handlers itself (command_handlers), so only the
// previous table is answered.
Outcome SetCmdBuffer(Vm& vm, Context& c) {
    const u32 previous = vm.handler_table;
    vm.handler_table = A(vm, c, 0);
    return Ret(c, previous);
}

Outcome AddCmdHandler(Vm& vm, Context& c) {
    vm.command_handlers[A(vm, c, 0)] = {A(vm, c, 1), A(vm, c, 2)};
    return Ret(c, KE_OK);
}

Outcome RemoveCmdHandler(Vm& vm, Context& c) {
    vm.command_handlers.erase(A(vm, c, 0));
    return Ret(c, KE_OK);
}

// sceSifSendCmd(command, packet, packet_size, src, dest, size): the packet goes
// to the EE's receive buffer and `size` bytes from IOP `src` to EE `dest`.
Outcome SendCmd(Vm& vm, Context& c) {
    const u32 command = A(vm, c, 0), packet = A(vm, c, 1), psize = A(vm, c, 2);
    const u32 src = A(vm, c, 3), dest = A(vm, c, 4), size = A(vm, c, 5);
    Memory& ee = GuestMemory();
    for (u32 i = 0; i < size; ++i) ee.Write(dest + i, vm.Read(src + i, 1), 1);
    vm.Write(packet, (psize & 0xFF) | (size << 8), 4);
    vm.Write(packet + 4, dest, 4);
    vm.Write(packet + 8, command, 4);
    std::vector<u8> bytes(psize);
    std::memcpy(bytes.data(), vm.At(packet, psize), psize);
    if (vm.trace) {
        std::string words;
        for (u32 i = 16; i + 4 <= psize && i < 48; i += 4) {
            char w[12];
            std::snprintf(w, sizeof w, " %08X", unsigned(vm.Read(packet + i, 4)));
            words += w;
        }
        std::fprintf(stderr, "[iop] to the EE: command %u,%s\n", unsigned(command), words.c_str());
    }
    QueueIopPacket(std::move(bytes));
    // From an interrupt handler (sceSifSendCmd in one: Burnout 3's B3ROUTE
    // sends each capture of the player's engine so, every 256 samples): the
    // EE's handler runs now, as on the console. Its answer - the processed
    // sound, DMA'd back - is there for the handler 128 samples on, not one
    // frame on (the input ring played stale pieces: crackle).
    if (vm.current == 0 && !(command & 0x80000000u)) ps2host::DeliverIopPacketNow();
    return Ret(c, 1);
}

// sceSifSetDma(transfers, count): IOP memory to EE memory, each
// { src, dest, size, attr }; done at once.
Outcome SetDma(Vm& vm, Context& c) {
    const u32 list = A(vm, c, 0), count = A(vm, c, 1);
    Memory& ee = GuestMemory();
    for (u32 k = 0; k < count; ++k) {
        const u32 src = vm.Read(list + 16 * k, 4), dest = vm.Read(list + 16 * k + 4, 4);
        const u32 size = vm.Read(list + 16 * k + 8, 4);
        if (std::getenv("PS2HOST_SIF_LOG"))
            std::fprintf(stderr, "[sif] IOP 0x%08X -> EE 0x%08X, %u bytes: %08X %08X %08X %08X\n",
                         unsigned(src), unsigned(dest), unsigned(size), unsigned(vm.Read(src, 4)),
                         unsigned(vm.Read(src + 4, 4)), unsigned(vm.Read(src + 8, 4)), unsigned(vm.Read(src + 12, 4)));
        for (u32 i = 0; i < size; ++i) ee.Write(dest + i, vm.Read(src + i, 1), 1);
    }
    return Ret(c, 1);
}

// sceSifSetRpcQueue(queue, thread): the thread that serves the queue.
Outcome SetRpcQueue(Vm& vm, Context& c) {
    vm.rpc_queues[A(vm, c, 0)] = A(vm, c, 1);
    return Ret(c, KE_OK);
}

// sceSifRegisterRpc(server, sid, function, buffer, cfunction, cbuffer, queue)
Outcome RegisterRpc(Vm& vm, Context& c) {
    RpcServerEntry e;
    e.server = A(vm, c, 0);
    e.sid = A(vm, c, 1);
    e.function = A(vm, c, 2);
    e.buffer = A(vm, c, 3);
    e.cfunction = A(vm, c, 4);
    e.cbuffer = A(vm, c, 5);
    e.queue = A(vm, c, 6);
    vm.rpc_servers[e.server] = e;
    char text[128];
    std::snprintf(text, sizeof text, "IOP: a module serves RPC 0x%08X (function 0x%08X)",
                  unsigned(e.sid), unsigned(e.function));
    Note("iop rpc " + std::to_string(e.sid), text);
    return Ret(c, KE_OK);
}

// sceSifRpcLoop(queue): the thread serves requests for ever. It waits here;
// each request runs the server's function in it (ServeNext), and returning
// from that sends the answer and waits for the next (iop_vm.cpp).
Outcome RpcLoop(Vm& vm, Context& c) {
    Thread* t = vm.Current();
    if (!t) return Ret(c, u32(KE_CAN_NOT_WAIT));
    t->rpc_queue = A(vm, c, 0);
    vm.rpc_queues[t->rpc_queue] = t->id;
    vm.Block(c, Wait::Rpc, t->rpc_queue);
    return Outcome::Block;          // the scheduler starts serving (ServeNext)
}

// sceSifSetDmaIntr(transfers, count, callback, data): sceSifSetDma, then the
// callback once the transfer is done - as an interrupt, after this returns.
Outcome SetDmaIntr(Vm& vm, Context& c) {
    const u32 callback = A(vm, c, 2), data = A(vm, c, 3);
    SetDma(vm, c);
    if (callback) vm.completions.push_back({callback, data});
    return Ret(c, 1);
}

Outcome DmaStat(Vm&, Context& c) { return Ret(c, u32(-1)); }    // < 0: finished

// ---------------------------------------------------------------- cdvdman
// The disc, read from the user's image. Reads finish at once.

// sceCdRead(lsn, sectors, buffer, mode): mode points at sceCdRMode
// { u8 trycount, spindlctrl, datapattern, pad }; the pattern picks 2048, 2328
// or 2340 bytes a sector.
Outcome CdRead(Vm& vm, Context& c) {
    const u32 lsn = A(vm, c, 0), sectors = A(vm, c, 1), buffer = A(vm, c, 2), mode = A(vm, c, 3);
    const u32 pattern = mode ? *vm.At(mode + 2, 1) : 0;
    std::vector<u8> data(std::size_t(sectors) * Disc::PatternSize(pattern));
    if (!GuestDisc().IsOpen() || !GuestDisc().ReadPattern(lsn, sectors, pattern, data.data()))
        return Ret(c, 0);
    std::memcpy(vm.At(buffer, u32(data.size())), data.data(), data.size());
    return Ret(c, 1);
}

Outcome CdSync(Vm&, Context& c) { return Ret(c, 0); }              // done
Outcome CdGetError(Vm&, Context& c) { return Ret(c, 0); }          // SCECdErNO
Outcome CdGetDiskType(Vm&, Context& c) {                          // SCECdPS2CD, SCECdPS2DVD
    return Ret(c, GuestDisc().IsCd() ? 0x12 : 0x14);
}
Outcome CdDiskReady(Vm&, Context& c) { return Ret(c, 2); }         // SCECdComplete

// ---------------------------------------------------------------- files (ioman)

// The IOP's own file calls (the old ioman: open, close, read, lseek, ioctl)
// on the disc's "cdrom0:" device, as cdvdman serves them; reads finish at once.
// Errors are negative errno values. Descriptors are ioman's table indices, 0
// and 1 being the console's (stdin, stdout) and 16 at most.
constexpr s32 kENOENT = -2, kEIO = -5, kEBADF = -9, kEFAULT = -14, kENODEV = -19, kEINVAL = -22;
constexpr s32 kEMFILE = -24;
constexpr u32 kMaxFiles = 16;

// open(path, flags)
Outcome IoOpen(Vm& vm, Context& c) {
    const std::string path = vm.String(A(vm, c, 0));
    const u32 flags = A(vm, c, 1);
    s32 fd = 2;
    while (fd < s32(kMaxFiles) && vm.files.count(fd)) ++fd;
    if (fd == s32(kMaxFiles)) return Ret(c, u32(kEMFILE));
    const std::size_t colon = path.find(':');
    if (colon == std::string::npos || path.rfind("cdrom", 0) != 0) {
        Note("ioman open " + path, "IOP ioman: open " + path + " (no such device: fails)");
        return Ret(c, u32(kENODEV));
    }
    Disc::File file;
    if (!GuestDisc().IsOpen() || !GuestDisc().Find(path.substr(colon + 1), &file)) {
        Note("ioman open " + path, "IOP ioman: open " + path + " (not found)");
        return Ret(c, u32(kENOENT));
    }
    Note("ioman open " + path, "IOP ioman: open " + path);
    vm.files[fd] = IoFile{file.lsn, file.size, 0, flags};
    return Ret(c, u32(fd));
}

IoFile* FileOf(Vm& vm, Context& c) {
    auto found = vm.files.find(s32(A(vm, c, 0)));
    return found == vm.files.end() ? nullptr : &found->second;
}

Outcome IoClose(Vm& vm, Context& c) {
    return Ret(c, vm.files.erase(s32(A(vm, c, 0))) ? u32(KE_OK) : u32(kEBADF));
}

// read(fd, buffer, size): up to the file's end; the bytes read. The open
// flags are not checked: shipped drivers open cdrom files with flags 0 (no
// O_RDONLY) and read them - AC2's FSIOPSND adsOpen retries such a read
// forever until it gets its header - so the console's ioman cannot refuse
// it, though ps2sdk's reimplementation does (-EBADF).
Outcome IoRead(Vm& vm, Context& c) {
    IoFile* f = FileOf(vm, c);
    if (!f) return Ret(c, u32(kEBADF));
    const u32 buffer = A(vm, c, 1);
    const s32 asked = s32(A(vm, c, 2));
    if (asked < 0) return Ret(c, u32(kEINVAL));
    const u32 size = std::min(u32(asked), f->size > f->position ? f->size - f->position : 0u);
    if (!size) return Ret(c, 0);
    u8* out = vm.At(buffer, size);
    if (!out) return Ret(c, u32(kEFAULT));
    // Whole sectors from the disc, then the bytes asked for out of them.
    const u32 first = f->position / kSectorSize, last = (f->position + size + kSectorSize - 1) / kSectorSize;
    std::vector<u8> sectors(std::size_t(last - first) * kSectorSize);
    if (!GuestDisc().Read(f->lsn + first, last - first, sectors.data())) return Ret(c, u32(kEIO));
    std::memcpy(out, sectors.data() + (f->position - first * kSectorSize), size);
    f->position += size;
    return Ret(c, size);
}

// lseek(fd, offset, whence) as cdvdman's: from the start, the position, or
// back from the end (SEEK_END takes the offset away); never past the end.
Outcome IoLseek(Vm& vm, Context& c) {
    IoFile* f = FileOf(vm, c);
    if (!f) return Ret(c, u32(kEBADF));
    const s64 offset = s32(A(vm, c, 1));
    const u32 whence = A(vm, c, 2);
    if (whence > 2) return Ret(c, u32(kEINVAL));
    s64 position = whence == 0 ? offset : whence == 1 ? s64(f->position) + offset : s64(f->size) - offset;
    if (position < 0) return Ret(c, u32(kEINVAL));
    position = std::min<s64>(position, f->size);
    f->position = u32(position);
    return Ret(c, u32(position));
}

// ioctl(fd, request, arg). 1 is SCE_FS_EXECUTING (Sony's sifdev.h): whether
// the operation of a file opened with O_NOWAIT (0x8000) still runs, written
// to *arg - never here, every read is done when it returns. Others fail
// visibly, as cdvdman's ioctl does (-EIO).
Outcome IoIoctl(Vm& vm, Context& c) {
    if (!FileOf(vm, c)) return Ret(c, u32(kEBADF));
    const u32 request = A(vm, c, 1), arg = A(vm, c, 2);
    if (request == 1) {
        if (arg) vm.Write(arg, 0, 4);
        return Ret(c, KE_OK);
    }
    char hex[16];
    std::snprintf(hex, sizeof hex, "0x%X", request);
    Note(std::string("ioman ioctl ") + hex, std::string("IOP ioman: ioctl ") + hex + " (not implemented: fails)");
    return Ret(c, u32(kEIO));
}

Outcome FlushDcache(Vm&, Context& c) { return Ret(c, 0); }
// RegisterLibraryEntries(table): a module offers its functions to the modules
// loaded after it (iop_vm.cpp links their imports to them).
Outcome RegisterLibraryEntries(Vm& vm, Context& c) {
    const u32 table = Arg(vm, c, 0);
    const std::string name = vm.String(table + 12, 8);
    vm.exports[name] = table;
    Note("iop exports " + name, "IOP: a module exports the library " + name);
    return Ret(c, 0);
}
Outcome CheckInit(Vm&, Context& c) { return Ret(c, 1); }
Outcome GetSreg(Vm&, Context& c) { return Ret(c, 0); }

// ---------------------------------------------------------------- libsd

struct Sound {
    Spu2 spu;
    struct Handler { u32 function = 0, arg = 0; };
    Handler transfer[2], spu2;
    // The older API (libsd 2.x): a callback per transfer channel and one for
    // the SPU2's interrupt, each called with 0 - when no handler of the newer
    // kind (sceSdSetTransIntrHandler, sceSdSetSpu2IntrHandler) is set.
    u32 transfer_callback[2] = {0, 0}, irq_callback = 0;
    struct Block {
        bool active = false;
        u32 address = 0, size = 0, half = 0;
        u64 period_us = 0, due_us = 0;
    } block[2];
    std::vector<u32> pending;       // channels whose transfer interrupt is due now
    // The IOP's instructions at the last SoundInterrupts: while the IOP
    // catches up, the sound goes no faster than they.
    u64 sound_instructions = 0;
    // A host driver's (iop_sound.h): its block halves' handlers, ahead of the
    // IOP's; its tick, due at next_tick_ns of IOP time - in nanoseconds, as
    // FSIOPSND's 66 horizontal blanks are no whole number of microseconds.
    std::function<void(u32)> host_half[2];
    std::function<void(u64)> ticker;
    u64 tick_period_ns = 0, next_tick_ns = 0;
    bool native = false;            // EnableNativeSound
    bool guest_half = false;        // the IOP's half handler ran: its threads go before the SPU2 reads on
    NativeAudioMixer* mixer = nullptr;
    bool sound_enabled = false;
    u32 input_volume[2] = {100, 100};
    bool input_volume_set[2] = {false, false};
};

Sound& S() {
    static Sound sound;
    return sound;
}

// PS2HOST_SD_LOG=<file>: a line per libsd call that changes the SPU2 - the
// time (us), the call, its entry and value - from the interpreter's modules
// and host drivers alike, so two runs' compare (sdlogdiff.py). The time is
// the emulated clock's (ClockNs), not NowUs: the IOP's clock starts at its
// first use, which differs as the modules do, the emulated clock's does not
// (--virtual-time). IOP addresses are marked iop= (they differ as the heap
// does) and a transfer's data is hashed. PS2HOST_SD_LOG_ALL=1 adds the reads,
// which drivers poll.
std::FILE* SdLogFile() {
    static std::FILE* const file = [] {
        const char* path = std::getenv("PS2HOST_SD_LOG");
        return path && *path ? std::fopen(path, "w") : nullptr;
    }();
    return file;
}

bool SdLogAll() {
    static const bool all = SdLogFile() && std::getenv("PS2HOST_SD_LOG_ALL");
    return all;
}

void SdLog(const char* format, ...) {
    std::FILE* file = SdLogFile();
    if (!file) return;
    std::fprintf(file, "%llu ", static_cast<unsigned long long>(ClockNs() / 1000));
    va_list args;
    va_start(args, format);
    std::vfprintf(file, format, args);
    va_end(args);
    std::fputc('\n', file);
}

u32 Fnv(const u8* data, u32 size) {
    u32 hash = 2166136261u;
    for (u32 i = 0; i < size; ++i) hash = (hash ^ data[i]) * 16777619u;
    return hash;
}

// The SPU2's interrupt traffic (SoundIrqTrace): the last 1,024 events, the
// same one again counted rather than kept.
struct IrqEvent {
    u64 us = 0, last_us = 0, repeats = 0;
    char kind = 0;              // A IRQA set, E interrupts on/off, F fired
    u32 core = 0, value = 0, by = 0;
};
std::array<IrqEvent, 1024> g_irq_events;
std::size_t g_irq_next = 0;

void NoteIrq(u64 us, char kind, u32 core, u32 value, u32 by) {
    if (g_irq_next) {
        IrqEvent& last = g_irq_events[(g_irq_next - 1) % g_irq_events.size()];
        if (last.kind == kind && last.core == core && last.value == value && last.by == by) {
            ++last.repeats;
            last.last_us = us;
            return;
        }
    }
    g_irq_events[g_irq_next++ % g_irq_events.size()] = IrqEvent{us, 0, 0, kind, core, value, by};
}

// An address or core attribute set: IRQA or the interrupt's enable noted.
void NoteSet(u64 us, bool addr, u32 entry, u32 value, u32 by) {
    if (addr && (entry >> 8) == 0x1F) NoteIrq(us, 'A', entry & 1, value, by);
    if (!addr && (entry & ~1u) == 0x4) NoteIrq(us, 'E', entry & 1, value, by);
}

// The IOP code calling libsd now (its return address), for NoteSet; 0 the host.
u32 g_by = 0;

}  // namespace

// libsd itself: for the interpreter's modules (the stubs after it unpack
// their registers) and for host drivers (iop_sound.h), the one SPU2.

// sceSdInit: libsd leaves every voice of both cores mixed, dry and into the
// effect (VMIXL, VMIXR, VMIXEL, VMIXER all 24 bits; PCSX2's SPU2 resets so).
// A driver that only clears the effect mix and never sets the dry one -
// Mister Mosquito's SNDN2DRV - relies on it: at 0 its narration and music
// voice went nowhere.
void SdInit() {
    SdLog("Init");
    for (u32 core = 0; core < 2; ++core)
        for (u32 which : {0x18u, 0x19u, 0x1Au, 0x1Bu}) S().spu.SetSwitch((which << 8) | core, 0xFFFFFF);
}

void SdSetParam(u32 entry, u32 value) {
    SdLog("SetParam 0x%04X 0x%04X", entry & 0xFFFF, value & 0xFFFF);
    S().spu.SetParam(entry & 0xFFFF, value & 0xFFFF);
}

u32 SdGetParam(u32 entry) {
    const u32 value = S().spu.GetParam(entry & 0xFFFF);
    if (SdLogAll()) SdLog("GetParam 0x%04X 0x%04X", entry & 0xFFFF, value);
    return value;
}

void SdSetSwitch(u32 entry, u32 value) {
    SdLog("SetSwitch 0x%04X 0x%06X", entry & 0xFFFF, value);
    S().spu.SetSwitch(entry & 0xFFFF, value);
}

u32 SdGetSwitch(u32 entry) {
    const u32 value = S().spu.GetSwitch(entry & 0xFFFF);
    if (SdLogAll()) SdLog("GetSwitch 0x%04X 0x%06X", entry & 0xFFFF, value);
    return value;
}

void SdSetAddr(u32 entry, u32 value) {
    NoteSet(TheVm().NowUs(), true, entry & 0xFFFF, value, g_by);
    SdLog("SetAddr 0x%04X 0x%06X", entry & 0xFFFF, value);
    S().spu.SetAddr(entry & 0xFFFF, value);
}

void SdSetCoreAttr(u32 entry, u32 value) {
    NoteSet(TheVm().NowUs(), false, entry & 0xFFFF, value & 0xFFFF, g_by);
    SdLog("SetCoreAttr 0x%04X 0x%04X", entry & 0xFFFF, value & 0xFFFF);
    S().spu.SetCoreAttr(entry & 0xFFFF, value & 0xFFFF);
}

int SdSetEffectAttr(u32 core, u32 mode, s32 depth_l, s32 depth_r, u32 delay, u32 feedback) {
    const int result = S().spu.SetEffectAttr(core & 1, mode, depth_l, depth_r, delay, feedback);
    SdLog("SetEffectAttr %u 0x%X %d %d %u %u = %d", core & 1, mode, depth_l, depth_r, delay, feedback, result);
    return result;
}

void SdGetEffectAttr(u32 core, u32 out[6]) {
    s32 depth_left = 0, depth_right = 0;
    out[0] = core & 1;
    S().spu.GetEffectAttr(core & 1, &out[1], &depth_left, &depth_right, &out[4], &out[5]);
    out[2] = u32(depth_left);
    out[3] = u32(depth_right);
}

// sceSdVoiceTrans(channel, mode, iop_address, spu_address, size): into (or
// out of) SPU RAM at once. The DMA's completion interrupt is the stub's.
u32 SdVoiceTrans(u32 ch, u32 mode, u32 iop_address, u32 spu_address, u32 size) {
    mode &= 0xFFFF;
    u8* data = size ? TheVm().At(iop_address, size) : nullptr;
    if ((mode & 3) == 0) {
        if (data) S().spu.Write(spu_address, data, size);   // a range outside IOP RAM moves nothing
    } else if ((mode & 3) == 1) {
        if (data) S().spu.Read(spu_address, data, size);
    }
    if (SdLogFile())
        SdLog("VoiceTrans %u 0x%X spu=0x%X size=0x%X data=%08X iop=0x%X", ch & 1, mode, spu_address, size,
              data ? Fnv(data, size) : 0, iop_address);
    // Sony's libsd transfers in 64-byte DMA blocks and returns the rounded byte
    // count (0 for IO mode). SDK 2.1 callers compare against ((size + 63) & ~63).
    const u32 dma_size = (size + 63u) & ~63u;
    return (mode & 8) ? 0 : dma_size;
}

// sceSdBlockTrans(channel, mode, iop_address, size, ...): with SD_TRANS_LOOP,
// the hardware streams the buffer's two halves in turn and interrupts after
// each, at the output rate (48 kHz, 16-bit stereo: 192,000 bytes a second).
u32 SdBlockTrans(u32 ch, u32 mode, u32 iop_address, u32 size) {
    const u32 channel = ch & 1;
    mode &= 0xFFFF;
    SdLog("BlockTrans %u 0x%X size=0x%X iop=0x%X", channel, mode, size, iop_address);
    Sound::Block& b = S().block[channel];
    if ((mode & 3) == 2) {                   // SD_TRANS_STOP
        b.active = false;
        S().spu.SetInput(channel, nullptr, 0);
        return 0;
    }
    b.active = true;
    // Written to the core (SD_TRANS_WRITE): its sound-data input plays the
    // buffer, from IOP memory, as the half-buffer interrupts below pace it.
    if ((mode & 3) == 0 && iop_address < kRamSize && size <= kRamSize - iop_address)
        S().spu.SetInput(channel, TheVm().ram + iop_address, size);
    b.address = iop_address;
    b.size = size;
    b.half = 0;
    const u32 bytes = (mode & 0x10) ? size / 2 : size;
    b.period_us = u64(bytes) * 1000000 / 192000;
    b.due_us = TheVm().NowUs() + b.period_us;
    return 0;
}

u32 SdBlockTransStatus(u32 ch) {
    const u32 channel = ch & 1;
    const Sound::Block& b = S().block[channel];
    // A buffer the SPU2 plays: the half it is playing.
    const u32 half = S().spu.InputActive(channel) ? S().spu.InputHalf(channel) : b.half;
    const u32 address = (b.address + half * (b.size / 2)) & 0xFFFFFF;
    if (SdLogAll()) SdLog("BlockTransStatus %u half=%u iop=0x%X", channel, half, address);
    return (half << 24) | address;
}

bool SdBlockTransActive(u32 ch) {
    const u32 channel = ch & 1;
    return S().spu.InputActive(channel) || S().block[channel].active;
}

u64 SdBlockTransPlayedSamples(u32 ch) {
    const u32 channel = ch & 1;
    return S().spu.InputPlayedSamples(channel);
}

namespace {

Outcome SdQuit(Vm&, Context& c) { return Ret(c, KE_OK); }
Outcome SdInitStub(Vm&, Context& c) { SdInit(); return Ret(c, KE_OK); }
Outcome SdSetParamStub(Vm&, Context& c) { SdSetParam(c.r[4], c.r[5]); return Ret(c, 0); }
Outcome SdGetParamStub(Vm&, Context& c) { return Ret(c, SdGetParam(c.r[4])); }
Outcome SdSetSwitchStub(Vm&, Context& c) { SdSetSwitch(c.r[4], c.r[5]); return Ret(c, 0); }
Outcome SdGetSwitchStub(Vm&, Context& c) { return Ret(c, SdGetSwitch(c.r[4])); }
Outcome SdSetAddrStub(Vm&, Context& c) {
    g_by = u32(c.r[31]);
    SdSetAddr(c.r[4], c.r[5]);
    g_by = 0;
    return Ret(c, 0);
}
Outcome SdGetAddr(Vm&, Context& c) { return Ret(c, S().spu.GetAddr(c.r[4] & 0xFFFF)); }
Outcome SdSetCoreAttrStub(Vm&, Context& c) {
    g_by = u32(c.r[31]);
    SdSetCoreAttr(c.r[4], c.r[5]);
    g_by = 0;
    return Ret(c, 0);
}
Outcome SdGetCoreAttr(Vm&, Context& c) { return Ret(c, S().spu.GetCoreAttr(c.r[4] & 0xFFFF)); }

// Pitch: 0x1000 plays a sample at its recorded rate; a semitone is 2^(1/12).
Outcome SdNote2Pitch(Vm&, Context& c) {
    const double semitones = (double(s32(c.r[6] & 0xFFFF)) - double(c.r[4] & 0xFFFF)) +
                             (double(s16(c.r[7] & 0xFFFF)) - double(c.r[5] & 0xFFFF)) / 128.0;
    const double pitch = 4096.0 * std::pow(2.0, semitones / 12.0);
    return Ret(c, u32(pitch > 0x3FFF ? 0x3FFF : pitch));
}

Outcome SdPitch2Note(Vm&, Context& c) {
    const double pitch = double(c.r[6] & 0xFFFF);
    if (pitch <= 0) return Ret(c, 0);
    const double semitones = 12.0 * std::log2(pitch / 4096.0) + double(c.r[4] & 0xFFFF);
    const s32 note = s32(std::floor(semitones));
    const s32 fine = s32((semitones - note) * 128.0);
    return Ret(c, u32((note << 8) | (fine & 0xFF)));
}

u32 Batch(u32 func, u32 entry, u32 value) {
    switch (func) {
        case 0x01: SdSetParam(entry, value); return 0;
        case 0x02: SdSetSwitch(entry, value); return 0;
        case 0x03: SdSetAddr(entry, value); return 0;
        case 0x04: SdSetCoreAttr(entry, value); return 0;
        case 0x11: return SdGetParam(entry);
        case 0x12: return SdGetSwitch(entry);
        case 0x13: return S().spu.GetAddr(entry);
        case 0x14: return S().spu.GetCoreAttr(entry);
        default: throw Unimplemented{"IOP: sceSdProcBatch function " + std::to_string(func)};
    }
}

Outcome SdProcBatch(Vm& vm, Context& c) {
    const u32 batch = A(vm, c, 0), rets = A(vm, c, 1), count = A(vm, c, 2);
    g_by = u32(c.r[31]);
    for (u32 i = 0; i < count; ++i) {
        const u32 head = vm.Read(batch + 8 * i, 4), value = vm.Read(batch + 8 * i + 4, 4);
        const u32 result = Batch(head & 0xFFFF, head >> 16, value);
        if (rets) vm.Write(rets + 4 * i, result, 4);
    }
    g_by = 0;
    return Ret(c, count);
}

Outcome SdProcBatchEx(Vm& vm, Context& c) {
    const u32 batch = A(vm, c, 0), rets = A(vm, c, 1), count = A(vm, c, 2), voices = A(vm, c, 3);
    g_by = u32(c.r[31]);
    u32 done = 0;
    for (u32 i = 0; i < count; ++i) {
        const u32 head = vm.Read(batch + 8 * i, 4), value = vm.Read(batch + 8 * i + 4, 4);
        for (u32 v = 0; v < 24; ++v) {
            if (!(voices & (1u << v))) continue;
            // The entry's voice field is the low bits of the parameter number.
            const u32 result = Batch(head & 0xFFFF, (head >> 16) | (v << 1), value);
            if (rets) vm.Write(rets + 4 * done, result, 4);
            ++done;
        }
    }
    g_by = 0;
    return Ret(c, done);
}

// The channel's transfer interrupt follows a voice transfer, as the DMA's
// would - only a DMA's: SD_TRANS_MODE_IO (8) is the CPU writing through the
// SPU2's registers, finished when the call returns.
Outcome SdVoiceTransStub(Vm& vm, Context& c) {
    const u32 size = SdVoiceTrans(c.r[4], c.r[5], A(vm, c, 2), A(vm, c, 3), A(vm, c, 4));
    if (!(c.r[5] & 8)) S().pending.push_back(c.r[4] & 1);
    return Ret(c, size);
}

Outcome SdVoiceTransStatus(Vm&, Context& c) { return Ret(c, 1); }     // complete

Outcome SdBlockTransStub(Vm& vm, Context& c) { return Ret(c, SdBlockTrans(c.r[4], c.r[5], A(vm, c, 2), A(vm, c, 3))); }
Outcome SdBlockTransStatusStub(Vm&, Context& c) { return Ret(c, SdBlockTransStatus(c.r[4])); }

Outcome SdStopTrans(Vm&, Context& c) {
    S().block[c.r[4] & 1].active = false;
    S().spu.SetInput(c.r[4] & 1, nullptr, 0);
    return Ret(c, 0);
}

Outcome SdSetTransIntrHandler(Vm&, Context& c) {
    Sound::Handler& h = S().transfer[c.r[4] & 1];
    const u32 previous = h.function;
    h = {c.r[5], c.r[6]};
    return Ret(c, previous);
}

// sceSdSetTransCallback(channel, function), sceSdSetIRQCallback(function):
// the previous one back.
Outcome SdSetTransCallback(Vm&, Context& c) {
    u32& f = S().transfer_callback[c.r[4] & 1];
    const u32 previous = f;
    f = u32(c.r[5]);
    return Ret(c, previous);
}

Outcome SdSetIrqCallback(Vm&, Context& c) {
    u32& f = S().irq_callback;
    const u32 previous = f;
    f = u32(c.r[4]);
    return Ret(c, previous);
}

Outcome SdSetSpu2IntrHandler(Vm&, Context& c) {
    const u32 previous = S().spu2.function;
    S().spu2 = {c.r[4], c.r[5]};
    return Ret(c, previous);
}

Outcome SdGetTransIntrHandlerArgument(Vm&, Context& c) { return Ret(c, S().transfer[c.r[4] & 1].arg); }
Outcome SdGetSpu2IntrHandlerArgument(Vm&, Context& c) { return Ret(c, S().spu2.arg); }
Outcome SdReturnsPrevious(Vm&, Context& c) { return Ret(c, 0); }

// sceSdEffectAttr: int core, int mode, short depth_L, short depth_R, int delay, int feedback.
Outcome SdSetEffectAttrStub(Vm& vm, Context& c) {
    const u32 p = A(vm, c, 1);
    const s32 depth_left = s32(std::int16_t(vm.Read(p + 8, 2))), depth_right = s32(std::int16_t(vm.Read(p + 10, 2)));
    return Ret(c, u32(SdSetEffectAttr(c.r[4], vm.Read(p + 4, 4), depth_left, depth_right, vm.Read(p + 12, 4),
                                      vm.Read(p + 16, 4))));
}

Outcome SdGetEffectAttrStub(Vm& vm, Context& c) {
    const u32 p = A(vm, c, 1);
    u32 attr[6];
    SdGetEffectAttr(c.r[4], attr);
    vm.Write(p, attr[0], 4);
    vm.Write(p + 4, attr[1], 4);
    vm.Write(p + 8, attr[2] & 0xFFFF, 2);
    vm.Write(p + 10, attr[3] & 0xFFFF, 2);
    vm.Write(p + 12, attr[4], 4);
    vm.Write(p + 16, attr[5], 4);
    return Ret(c, 0);
}

const Map& Table() {
    static const Map table = {
        {{"sysmem", 4}, AllocSysMemory}, {{"sysmem", 5}, FreeSysMemory},
        {{"sysmem", 6}, QueryMemSize}, {{"sysmem", 7}, QueryMaxFreeMemSize},
        {{"sysmem", 8}, QueryMaxFreeMemSize},
        {{"sysmem", 14}, Printf},                                    // Kprintf
        {{"stdio", 4}, Printf}, {{"stdio", 7}, Puts},
        {{"sysclib", 7}, Tolower}, {{"sysclib", 6}, Toupper},
        {{"sysclib", 11}, Memcmp}, {{"sysclib", 12}, Memcpy}, {{"sysclib", 13}, Memcpy},
        {{"sysclib", 14}, Memset}, {{"sysclib", 15}, Memcmp}, {{"sysclib", 16}, Bcopy},
        {{"sysclib", 17}, Bzero}, {{"sysclib", 19}, Sprintf}, {{"sysclib", 20}, Strcat},
        {{"sysclib", 21}, Strchr}, {{"sysclib", 22}, Strcmp}, {{"sysclib", 23}, Strcpy},
        {{"sysclib", 27}, Strlen}, {{"sysclib", 29}, Strncmp}, {{"sysclib", 30}, Strncpy},
        {{"sysclib", 32}, Strrchr}, {{"sysclib", 34}, Strstr}, {{"sysclib", 36}, Strtol},
        {{"sysclib", 38}, Strtoul}, {{"sysclib", 42}, Vsprintf},
        {{"intrman", 4}, RegisterIntrHandler}, {{"intrman", 5}, ReleaseIntrHandler},
        {{"intrman", 6}, EnableIntr}, {{"intrman", 7}, DisableIntr},
        {{"intrman", 8}, CpuDisableIntr}, {{"intrman", 9}, CpuEnableIntr},
        {{"ioman", 4}, IoOpen}, {{"ioman", 5}, IoClose}, {{"ioman", 6}, IoRead},
        {{"ioman", 8}, IoLseek}, {{"ioman", 9}, IoIoctl},
        {{"intrman", 17}, CpuSuspendIntr}, {{"intrman", 18}, CpuResumeIntr},
        {{"intrman", 23}, QueryIntrContext},
        {{"thbase", 4}, CreateThread}, {{"thbase", 5}, DeleteThread},
        {{"thbase", 6}, StartThread}, {{"thbase", 7}, StartThreadArgs},
        {{"thbase", 8}, ExitThread}, {{"thbase", 10}, TerminateThread},
        {{"thbase", 11}, TerminateThread}, {{"thbase", 14}, ChangeThreadPriority},
        {{"thbase", 15}, ChangeThreadPriority}, {{"thbase", 16}, RotateThreadReadyQueue},
        {{"thbase", 18}, ReleaseWaitThread}, {{"thbase", 19}, ReleaseWaitThread},
        {{"thbase", 20}, GetThreadId}, {{"thbase", 24}, SleepThread},
        {{"thbase", 25}, WakeupThread}, {{"thbase", 26}, WakeupThread},
        {{"thbase", 27}, CancelWakeupThread}, {{"thbase", 28}, CancelWakeupThread},
        {{"thbase", 33}, DelayThread}, {{"thbase", 34}, GetSystemTime},
        {{"thbase", 35}, SetAlarm}, {{"thbase", 36}, SetAlarm},
        {{"thbase", 37}, CancelAlarm}, {{"thbase", 38}, CancelAlarm},
        {{"thbase", 39}, USec2SysClock}, {{"thbase", 40}, SysClock2USec},
        {{"thbase", 42}, GetThreadCurrentPriority}, {{"thbase", 43}, GetSystemTimeLow},
        {{"thsemap", 4}, CreateSema}, {{"thsemap", 5}, DeleteSema},
        {{"thsemap", 6}, SignalSema}, {{"thsemap", 7}, SignalSema},
        {{"thsemap", 8}, WaitSema}, {{"thsemap", 9}, PollSema},
        {{"thsemap", 11}, ReferSemaStatus}, {{"thsemap", 12}, ReferSemaStatus},
        {{"thevent", 4}, CreateEventFlag}, {{"thevent", 5}, DeleteEventFlag},
        {{"thevent", 6}, SetEventFlag}, {{"thevent", 7}, SetEventFlag},
        {{"thevent", 8}, ClearEventFlag}, {{"thevent", 9}, ClearEventFlag},
        {{"thevent", 10}, WaitEventFlag}, {{"thevent", 11}, PollEventFlag},
        {{"thevent", 13}, ReferEventFlagStatus}, {{"thevent", 14}, ReferEventFlagStatus},
        {{"sifman", 5}, Succeed}, {{"sifman", 7}, SetDma}, {{"sifman", 8}, DmaStat},
        {{"sifman", 29}, CheckInit},
        {{"sifcmd", 4}, Succeed}, {{"sifcmd", 5}, Succeed}, {{"sifcmd", 6}, GetSreg},
        {{"sifcmd", 7}, Succeed}, {{"sifcmd", 8}, SetCmdBuffer}, {{"sifcmd", 9}, Succeed},
        {{"sifcmd", 10}, AddCmdHandler}, {{"sifcmd", 11}, RemoveCmdHandler},
        {{"sifcmd", 12}, SendCmd}, {{"sifcmd", 13}, SendCmd}, {{"sifcmd", 14}, Succeed},
        {{"sifcmd", 17}, RegisterRpc}, {{"sifcmd", 19}, SetRpcQueue}, {{"sifcmd", 22}, RpcLoop},
        {{"sifman", 32}, SetDmaIntr},
        {{"cdvdman", 4}, Succeed}, {{"cdvdman", 6}, CdRead}, {{"cdvdman", 8}, CdGetError},
        {{"cdvdman", 11}, CdSync}, {{"cdvdman", 12}, CdGetDiskType}, {{"cdvdman", 13}, CdDiskReady},
        {{"loadcore", 5}, FlushDcache}, {{"loadcore", 6}, RegisterLibraryEntries},
        {{"thmsgbx", 4}, CreateMbx}, {{"thmsgbx", 5}, DeleteMbx},
        {{"thmsgbx", 6}, SendMbx}, {{"thmsgbx", 7}, SendMbx},
        {{"thmsgbx", 8}, ReceiveMbx}, {{"thmsgbx", 9}, PollMbx},
        {{"timrman", 4}, AllocHardTimer}, {{"timrman", 6}, FreeHardTimer},
        {{"timrman", 7}, SetTimerMode}, {{"timrman", 8}, GetTimerStatus},
        {{"timrman", 11}, SetTimerCompare}, {{"timrman", 16}, GetHardTimerIntrCode},
        {{"timrman", 20}, SetTimerHandler}, {{"timrman", 22}, SetupHardTimer},
        {{"timrman", 23}, StartHardTimer}, {{"timrman", 24}, StopHardTimer},
        {{"sifcmd", 23}, SifGetOtherData},
        {{"sysclib", 8}, LookCtypeTable},
        {{"vblank", 4}, WaitVblank}, {{"vblank", 5}, WaitVblank},
        {{"libsd", 2}, SdQuit}, {{"libsd", 4}, SdInitStub},
        {{"libsd", 5}, SdSetParamStub}, {{"libsd", 6}, SdGetParamStub},
        {{"libsd", 7}, SdSetSwitchStub}, {{"libsd", 8}, SdGetSwitchStub},
        {{"libsd", 9}, SdSetAddrStub}, {{"libsd", 10}, SdGetAddr},
        {{"libsd", 11}, SdSetCoreAttrStub}, {{"libsd", 12}, SdGetCoreAttr},
        {{"libsd", 13}, SdNote2Pitch}, {{"libsd", 14}, SdPitch2Note},
        {{"libsd", 15}, SdProcBatch}, {{"libsd", 16}, SdProcBatchEx},
        {{"libsd", 17}, SdVoiceTransStub}, {{"libsd", 18}, SdBlockTransStub},
        {{"libsd", 19}, SdVoiceTransStatus}, {{"libsd", 20}, SdBlockTransStatusStub},
        {{"libsd", 21}, SdSetTransCallback}, {{"libsd", 22}, SdSetIrqCallback},
        {{"libsd", 23}, SdSetEffectAttrStub}, {{"libsd", 24}, SdGetEffectAttrStub},
        {{"libsd", 25}, Succeed}, {{"libsd", 26}, SdSetTransIntrHandler},
        {{"libsd", 27}, SdSetSpu2IntrHandler}, {{"libsd", 28}, SdGetTransIntrHandlerArgument},
        {{"libsd", 29}, SdGetSpu2IntrHandlerArgument}, {{"libsd", 30}, SdStopTrans},
        {{"libsd", 31}, Succeed}, {{"libsd", 32}, Succeed}, {{"libsd", 33}, Succeed},
    };
    return table;
}

std::map<std::pair<std::string, u32>, std::string> LoadNames() {
    std::map<std::pair<std::string, u32>, std::string> names;
    // engine/data/iop_exports.csv, built in (engine/host/CMakeLists.txt).
    static const char kExports[] =
#include "iop_exports.inc"
        ;
    std::istringstream in(kExports);
    std::string line;
    while (std::getline(in, line)) {
        if (line.empty() || line[0] == '#' || line.rfind("library,", 0) == 0) continue;
        std::stringstream fields(line);
        std::string library, index, name;
        std::getline(fields, library, ',');
        std::getline(fields, index, ',');
        std::getline(fields, name, ',');
        names[{library, u32(std::stoul(index))}] = name;
    }
    return names;
}

}  // namespace

Library FindLibrary(const std::string& library, u32 index) {
    const auto found = Table().find({library, index});
    if (found != Table().end()) return found->second;
    const auto network = NetworkLibraries().find({library, index});
    return network == NetworkLibraries().end() ? Library() : network->second;
}

std::string ExportName(const std::string& library, u32 index) {
    static const auto names = LoadNames();
    const auto found = names.find({library, index});
    return found == names.end() ? "?" : found->second;
}

namespace {
NativeAudioMixer::Output AudioSink() {
    return [](const s16* frames, u32 count) { AudioFrames(frames, count); };
}
NativeAudioMixer::OutputFloat AudioFloatSink() {
    return [](const float* frames, u32 count, u32 channels) { AudioFramesFloat(frames, count, channels); };
}
}  // namespace

void SetPcmInputVolume(u32 core, u32 percent) {
    Sound& s = S();
    s.input_volume[core & 1] = percent;
    s.input_volume_set[core & 1] = true;
    s.spu.SetInputVolume(core, percent);
    if (s.mixer) s.mixer->SetInputVolume(core, percent);
}

void EnableSound() {
    Sound& s = S();
    s.sound_enabled = true;
    if (s.mixer) {
        s.spu.SetOutput(nullptr);
        s.mixer->SetOutput(AudioSink());
        s.mixer->SetOutputFloat(AudioFloatSink());
    } else {
        s.spu.SetOutput(AudioSink());
    }
}

void SetNativeAudioMixer(NativeAudioMixer* mixer) {
    Sound& s = S();
    if (s.mixer && s.mixer != mixer) {
        s.mixer->SetOutput(nullptr);
        s.mixer->SetOutputFloat(nullptr);
    }
    s.mixer = mixer;
    if (s.mixer) {
        for (u32 c = 0; c < 2; ++c)
            if (s.input_volume_set[c]) s.mixer->SetInputVolume(c, s.input_volume[c]);
    }
    if (s.sound_enabled) {
        if (s.mixer) {
            s.spu.SetOutput(nullptr);
            s.mixer->SetOutput(AudioSink());
            s.mixer->SetOutputFloat(AudioFloatSink());
        } else {
            s.spu.SetOutput(AudioSink());
        }
    }
}

Spu2& TheSpu2() { return S().spu; }

namespace {

// The SPU2's own interrupt: playback (or a transfer) reached IRQA.
void SpuIrq(Vm& vm, u32 core) {
    Sound& s = S();
    NoteIrq(vm.NowUs(), 'F', core, s.spu.GetAddr((0x1Fu << 8) | core), s.spu2.function ? s.spu2.function : s.irq_callback);
    if (s.spu2.function) vm.Call(s.spu2.function, {1u << core, s.spu2.arg});
    else if (s.irq_callback) vm.Call(s.irq_callback, {0});
}

// A block transfer's half begun: the host driver's handler, else the IOP's
// (true: the IOP's ran).
bool BlockHalf(Vm& vm, u32 core) {
    Sound& s = S();
    if (s.host_half[core]) {
        const std::function<void(u32)> handler = s.host_half[core];    // it may replace itself
        handler(core);
        return false;
    }
    if (s.transfer[core].function) vm.Call(s.transfer[core].function, {core, s.transfer[core].arg});
    else if (s.transfer_callback[core]) vm.Call(s.transfer_callback[core], {0});
    else return false;
    return true;
}

void InputHalfBegun(Vm& vm, u32 core) {
    S().block[core].half = S().spu.InputHalf(core);
    if (BlockHalf(vm, core)) S().guest_half = true;
}

// Due transfer interrupts besides the SPU2's input: a voice transfer's
// completion (the IOP's handler only: a host driver's VoiceTrans has none),
// a block transfer's half where no input plays it (timed).
void TransferInterrupts(Vm& vm, u64 now) {
    Sound& s = S();
    std::vector<u32> done, halves;
    done.swap(s.pending);
    for (u32 ch = 0; ch < 2; ++ch) {
        Sound::Block& b = s.block[ch];
        // A buffer the SPU2 plays interrupts as it plays it (Advance).
        if (s.spu.InputActive(ch)) continue;
        if (b.active && b.period_us && now >= b.due_us) {
            b.half ^= 1;
            b.due_us += b.period_us;
            if (b.due_us < now) b.due_us = now + b.period_us;   // fell behind: don't burst
            halves.push_back(ch);
        }
    }
    for (u32 ch : done) {
        if (s.transfer[ch].function) vm.Call(s.transfer[ch].function, {ch, s.transfer[ch].arg});
        else if (s.transfer_callback[ch]) vm.Call(s.transfer_callback[ch], {0});
    }
    for (u32 ch : halves) BlockHalf(vm, ch);
}

}  // namespace

// Due sound interrupts: a voice transfer's completion, a block transfer's
// half-buffer. Called by the interpreter's scheduler (iop_vm.cpp).
bool SoundInterrupts(Vm& vm, bool idle) {
    Sound& s = S();
    const u64 now = vm.NowUs();
    if (s.native) {
        AdvanceNative(now);
        const u64 played = s.mixer ? s.mixer->PlayedUs() : s.spu.PlayedUs();
        return played + 21 < now;
    }
    TransferInterrupts(vm, now);
    // The SPU2 runs beside the IOP, and a stream's decoder (CRI's ADX) on the
    // IOP keeps a half of the buffer ahead of it. The IOP here runs in bursts
    // (between the EE's frames, or as it idles): through a burst the sound
    // goes on only as fast as the IOP's work (36.864 MHz, an instruction a
    // cycle), never more than 50 ms behind; once the IOP has nothing to do,
    // to the present. Each half the input begins stops it, its interrupt
    // delivered, so the decoder runs before the SPU2 reads on. Only while a
    // stream plays (a block transfer's input): otherwise to the present, the
    // sound's interrupts when the IOP's clock gives them (Burnout 3's
    // audio-paced movies are recorded so).
    const u64 executed = vm.instructions - s.sound_instructions;
    s.sound_instructions = vm.instructions;
    const u64 played = s.spu.PlayedUs();
    const bool streaming = s.spu.InputActive(0) || s.spu.InputActive(1);
    u64 to = idle || !played || !streaming ? now : std::min(now, played + executed * 1000 / 36864);
    if (to + 50'000 < now) to = now - 50'000;
    Timed timed(Section::Spu2);
    s.spu.Advance(to, [&](u32 core) { SpuIrq(vm, core); }, [&](u32 core) { InputHalfBegun(vm, core); });
    s.guest_half = false;
    return s.spu.PlayedUs() + 21 < now;     // a sample (20.8 us) or more to play
}

// A host driver's sound (iop_sound.h) to `now`: the SPU2 played up to each
// tick due, the tick run at its own time, and on - a half the input begins
// stops the SPU2 and its handler runs there, as on the console. Not paced by
// the IOP's instructions: a host driver has none, its work done as it is
// called. Only an IOP module's half handler (a module still in the
// interpreter) ends it early, for its threads to run before the SPU2 reads on
// (iop::Run comes back: SoundInterrupts).
void AdvanceNative(u64 now) {
    Sound& s = S();
    Vm& vm = TheVm();
    // A tick or a half handler catching up (SoundCatchUp) is already inside.
    static bool advancing = false;
    if (advancing) return;
    struct Inside {
        Inside() { advancing = true; }
        ~Inside() { advancing = false; }
    } inside;
    for (;;) {
        // More than 100 ms behind (the host stalled): the missed ticks dropped,
        // as the IOP's timers drop theirs (TimerInterrupts).
        if (s.ticker && s.next_tick_ns + 100'000'000 < now * 1000) s.next_tick_ns = now * 1000;
        const bool tick = s.ticker && s.next_tick_ns <= now * 1000;
        const u64 target = tick ? s.next_tick_ns / 1000 : now;
        TransferInterrupts(vm, target);
        if (s.mixer) {
            for (u64 played = ~0ull; s.mixer->PlayedUs() + 21 < target && s.mixer->PlayedUs() != played;) {
                played = s.mixer->PlayedUs();
                Timed timed(Section::Spu2);
                s.mixer->Advance(target);
            }
        } else {
            for (u64 played = ~0ull; s.spu.PlayedUs() + 21 < target && s.spu.PlayedUs() != played && !s.guest_half;) {
                played = s.spu.PlayedUs();
                Timed timed(Section::Spu2);
                s.spu.Advance(target, [&](u32 core) { SpuIrq(vm, core); }, [&](u32 core) { InputHalfBegun(vm, core); });
            }
            if (s.guest_half) {
                s.guest_half = false;
                return;
            }
        }
        if (!tick) return;
        s.next_tick_ns += s.tick_period_ns;
        const std::function<void(u64)> ticker = s.ticker;   // it may stop itself
        ticker(target);
    }
}

bool NativeSound() { return S().native; }

void SdSetBlockHalfHandler(u32 core, std::function<void(u32 core)> fn) { S().host_half[core & 1] = std::move(fn); }

void SetSoundTicker(u64 period_ns, std::function<void(u64 now_us)> fn) {
    Sound& s = S();
    if (!period_ns || !fn) {
        s.ticker = nullptr;
        return;
    }
    s.ticker = std::move(fn);
    s.tick_period_ns = period_ns;
    s.next_tick_ns = NowUs() * 1000 + period_ns;
}

u64 NowUs() { return TheVm().NowUs(); }
void SoundCatchUp() { AdvanceNative(NowUs()); }
void EnableNativeSound(bool on) { S().native = on; }

std::string Format(Vm& vm, u32 format, const std::function<u32()>& next) {
    const std::string f = vm.String(format, 4096);
    std::string out;
    for (std::size_t i = 0; i < f.size(); ++i) {
        if (f[i] != '%') {
            out += f[i];
            continue;
        }
        std::string spec = "%";
        ++i;
        while (i < f.size() && std::strchr("-+ #0", f[i])) spec += f[i++];
        if (i < f.size() && f[i] == '*') { spec += std::to_string(s32(next())); ++i; }
        while (i < f.size() && std::isdigit(static_cast<unsigned char>(f[i]))) spec += f[i++];
        if (i < f.size() && f[i] == '.') {
            spec += f[i++];
            if (i < f.size() && f[i] == '*') { spec += std::to_string(s32(next())); ++i; }
            while (i < f.size() && std::isdigit(static_cast<unsigned char>(f[i]))) spec += f[i++];
        }
        while (i < f.size() && std::strchr("hlLqjzt", f[i])) ++i;  // all words on the IOP
        if (i >= f.size()) break;
        const char conversion = f[i];
        char buffer[512];
        switch (conversion) {
            case 'd': case 'i':
                std::snprintf(buffer, sizeof buffer, (spec + "d").c_str(), s32(next())); break;
            case 'u': case 'x': case 'X': case 'o':
                std::snprintf(buffer, sizeof buffer, (spec + conversion).c_str(), unsigned(next())); break;
            case 'p':
                std::snprintf(buffer, sizeof buffer, "0x%08X", unsigned(next())); break;
            case 'c':
                std::snprintf(buffer, sizeof buffer, (spec + "c").c_str(), int(next() & 0xFF)); break;
            case 's':
                std::snprintf(buffer, sizeof buffer, (spec + "s").c_str(), vm.String(next(), 400).c_str()); break;
            case '%': std::snprintf(buffer, sizeof buffer, "%%"); break;
            default: std::snprintf(buffer, sizeof buffer, "%%%c", conversion); break;
        }
        out += buffer;
    }
    return out;
}

std::string SoundIrqTrace() {
    std::string out = "  the SPU2's interrupts (us; A IRQA set, E on/off, F fired - by the caller, or the handler):\n";
    char line[160];
    for (std::size_t k = 0; k < g_irq_events.size(); ++k) {
        const IrqEvent& e = g_irq_events[(g_irq_next + k) % g_irq_events.size()];
        if (!e.kind) continue;
        std::snprintf(line, sizeof line, "  %12llu %c core %u 0x%05X by 0x%08X", static_cast<unsigned long long>(e.us),
                      e.kind, unsigned(e.core), unsigned(e.value), unsigned(e.by));
        out += line;
        if (e.repeats) {
            std::snprintf(line, sizeof line, "  (and %llu times more, to %llu)", static_cast<unsigned long long>(e.repeats),
                          static_cast<unsigned long long>(e.last_us));
            out += line;
        }
        out += "\n";
    }
    return out;
}

}  // namespace iop
}  // namespace ps2host
