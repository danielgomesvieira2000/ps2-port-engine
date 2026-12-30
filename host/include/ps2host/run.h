/*
 * The host's run state, shared by its parts: dispatch, the kernel, devices and
 * the report. Not part of the interface a game port uses (host.h).
 */

#ifndef PS2HOST_RUN_H
#define PS2HOST_RUN_H

#include <array>
#include <atomic>
#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <functional>
#include <vector>

#include "ps2host/host.h"
#include "ps2rt/lifted.h"

namespace ps2gpu {
class Display;
}

namespace ps2host {

/* Thrown when the guest asks for something the host does not provide yet: the
   run stops there and the report says what it was. */
struct Unimplemented {
    std::string what;
};

/* Thrown when the guest program exits through the kernel. */
struct GuestExit {
    s32 code;
};

/* Run a guest function: an override if there is one, else the translated code. */
void Dispatch(lifted::Context& c, u32 address);

/* A fresh EE register context. VU0's vf0 reads (0, 0, 0, 1) in hardware: macro
   code multiplies by vf0w for a 1.0 (Burnout 3's menu fades do), so it starts
   so, and nothing writes it (lifted::Cop2 drops writes to vf0). */
inline lifted::Context NewContext() {
    lifted::Context c{};
    c.vf[0][3] = 0x3F800000u;
    return c;
}

/* What the run touched, for the report at the end. */
struct Stats {
    std::map<u32, u64> calls;                  /* function -> times called */
    std::map<s32, u64> syscalls;               /* service -> times called, beyond the array's */
    u64 syscall_counts[0x200] = {};            /* service + 0x100 -> times called */
    std::vector<u32> stopped_in;               /* the stack when the run stopped */
    std::vector<u32> interrupted_in;           /* ...and, if that was a handler, the thread's */
    std::vector<std::string> notes;            /* one line per first-time event */
    /* Code run where it was copied to: (run address, the executable's copy). */
    std::vector<std::pair<u32, u32>> discovered;
};
Stats& RunStats();

/* Whether --trace was given: log every call and kernel service, not only the first. */
bool Tracing();

/* A one-time note: logged the first time `key` is seen, then only counted. */
void Note(const std::string& key, const std::string& text);
/* Whether a Note under `key` would be logged (so its text is worth making). */
bool Noting(const std::string& key);
// --notes: every event noted, repeats included (Noting's answer for any key).
bool NotingAll();

/* Threads (threads.cpp): run the program's first thread from `entry` under the
   kernel's scheduler; returns only by throwing why the run ended. */
void RunThreads(const lifted::Context& initial, u32 entry, s64 loop_budget);
/* A guest call stack, outermost first, read in its place: good until the next
   call or return. As a vector: a copy. */
struct GuestCalls {
    const u32* first = nullptr;
    const u32* last = nullptr;
    const u32* begin() const { return first; }
    const u32* end() const { return last; }
    std::size_t size() const { return std::size_t(last - first); }
    bool empty() const { return first == last; }
    u32 back() const { return last[-1]; }
    u32 operator[](std::size_t i) const { return first[i]; }
    operator std::vector<u32>() const { return {first, last}; }
};
/* The running thread's guest call stack (or the interrupt handlers'). Its end is
   g_call_top (direct_call.h), which every call moves. */
GuestCalls CurrentCalls();
/* The sampler's (profile.cpp): the guest call stack now, innermost first, up
   to max entries, read while the EE's host thread is suspended. */
int GuestCallsNow(u32* out, int max);
/* Guest coroutines: code that switches guest stacks itself - a game's own task
   system, saving a task's registers and jumping into another's - cannot run
   as nested native calls. Each guest stack runs on a host fiber of the EE
   thread running it instead, and the port's overrides of the game's switch
   routines switch fibers where the game switched stacks. The thread keeps its
   own fiber (null below); blocking in the kernel inside a coroutine resumes it
   there. Never in an interrupt handler. */
struct Coroutine;
/* A coroutine of the running thread that runs `body` once first switched to;
   when body returns, it is finished and the thread's own fiber resumes. */
Coroutine* CreateCoroutine(std::function<void()> body);
/* Run `to` (null: the thread's own fiber) until something switches back. */
void SwitchCoroutine(Coroutine* to);
/* The coroutine running now; null on the thread's own fiber. */
Coroutine* CurrentCoroutine();
bool CoroutineFinished(const Coroutine* co);
/* Free a coroutine that is not running; native frames left on it are dropped. */
void DeleteCoroutine(Coroutine* co);
/* In an interrupt handler: the call stack of the thread it interrupted. */
std::vector<u32> InterruptedCalls();
/* Every guest register context: the threads' and the interrupt handlers'. */
void ForEachContext(void (*visit)(lifted::Context&));
/* Each thread's state, for the report. */
std::string ThreadReport();
/* The thread, semaphore and interrupt services; false for any other service. */
bool ThreadSyscall(lifted::Context& c, s32 number, u64& result);

/* The IOP over SIF (iop.cpp): the transfers SifSetDma queues, and delivering
   one queued answer to the EE (false when none waits). */
void SifDma(u32 transfers, u32 count);
bool DeliverIopReply();
/* The answers queued for the EE, delivered or not yet due. */
size_t IopRepliesQueued();
/* Whether an answer from the IOP waits to be delivered. */
bool IopReplyPending();
/* A packet from the IOP to the EE (a module's sceSifSendCmd): queued, and
   delivered as the SIF0 interrupt at the next safe point. */
void QueueIopPacket(std::vector<u8> packet);
/* A module's command sent from an IOP interrupt handler (sceSifSendCmd in
   one): delivered now when nothing waits before it, unless the EE is in an
   interrupt itself - so the EE's handler for it runs before the IOP goes
   on, as on the console, where it takes microseconds. Behind other answers
   it waits its turn (at the next loop head, the EE's threads let run). */
void DeliverIopPacketNow();
/* A host RPC server's: its answer (the RPC end) reaches the EE `ns` later, on
   the host clock (virtual under --virtual-time) - a device's time, such as a
   CD read's. */
void DelayRpcReply(u64 ns);
/* How long the drive takes for a read of so many bytes (cdvd.cpp; FastDisc). */
u64 DiscReadNs(std::size_t bytes);
/* Ask for interrupts to be delivered at the running thread's next loop head. */
void RequestDelivery();
/* The RPC-end packet answering an RPC request packet, for a server at
   `server` with receive buffers `buffer`/`cbuffer` (IOP addresses). */
void QueueRpcEnd(const std::vector<u8>& request, u32 server, u32 buffer, u32 cbuffer);
/* For a port that answers the SIF library's calls where the game makes them
   (File #2's no_iop.cpp): no packet, no transfer, no interrupt. The address a
   bind to server `sid` gives, 0 when an interpreted module has that server;
   and a call to such a server, the answer written at `receive`. A device's
   time (DelayRpcReply) is dropped: the port keeps it, if it matters. */
u32 BoundRpcServer(u32 sid);
void AnswerRpc(u32 server, u32 procedure, const std::vector<u8>& data, u32 receive, u32 receive_size);
/* The console's clock as sceCdReadClock gives it (sceCdCLOCK: stat, second,
   minute, hour, pad, day, month, year, in BCD). */
std::array<u8, 8> DiscClock();
/* The IOP services the engine implements: CD/DVD (cdvd.cpp), ... */
void InstallIopServers();
void InstallFileIo();
void InstallLoadFile();
/* The release of the IOP's SDK modules ("2800"): the ROM's, or the replacement
   image's the IOP was rebooted with. Four characters, not terminated. */
const char* IopRelease();
/* The IOP rebooted with a replacement image from the disc (IOPRPnnn.IMG):
   the releases of its modules - loadfile's answers its version check. */
void UseIopImage(const std::string& path);
/* A module a port loads nothing for, still found by its name
   (sceSifSearchModuleByName). */
void NameIopModule(const std::string& name);
void InstallDbc();
void InstallIopHeap();
/* libmc's memory card server (mcserv.cpp) over --memcard's directory. */
void InstallMcserv();
/* Signal an EE semaphore from the host (the IOP finishing a request); the
   running thread is not preempted. */
void SignalSemaphore(u32 id);
/* A semaphore's count (-1: there is none), for a port that takes it itself. */
s32 SemaphoreCount(u32 id);
void SetSemaphoreCount(u32 id, s32 count);
/* Run the DMA-completion handlers registered for a channel, as its interrupt. */
void RaiseDmac(u32 channel);
/* A channel's transfer has completed: its interrupt is delivered at the running
   thread's next loop head, or between threads - never inside the store that
   started the transfer, since code goes on to set up for the interrupt. */
void PostDmac(u32 channel);
/* A channel a device moves at its own pace (the IPU's) has finished: its
   D_STAT bit, and its interrupt as PostDmac (devices.cpp). */
void DmaChannelEnded(u32 channel);
/* Set (before budgets are spent) when the run must end, so the loop-head hook
   does not take a spent budget for its own request. */
std::atomic<bool>& StopRequested();

/* SDK library routines the host implements, applied by name (sdk.cpp). */
void ApplySdkOverrides(const FunctionEntry* table, std::size_t count);
/* ...and those found by their instructions in the executable (its bytes,
   loaded at start..end): applied as it is loaded, where the game's port has
   no override of its own. */
void ApplySdkPatterns(u32 start, u32 end);
/* Whether an override (the host's or the game's) replaces the function at
   `address`. */
bool Overridden(u32 address);
bool OverriddenInOverlay(const char* overlay, u32 address);

/* The EE kernel: lifted::Syscall's implementation (kernel.cpp). */
void KernelSyscall(lifted::Context& c);
const char* SyscallName(s32 service);

/* Device registers with hardware meaning (devices.cpp). */
void InstallDevices();
/* Each vertical blank: write the displayed picture to `dir` every `every`
   frames, at most `limit` of them (--frames). */
void SetFrameDumps(const std::string& dir, int every, int limit, u64 from = 0);
/* The GPU renderer (gpu_bridge.cpp). Shadow: it draws beside the software GS;
   each frame its targets are compared with local memory (and written as BMP
   files into `dump_dir` when that is not empty); ShadowRtt also samples GPU
   targets as textures. Primary (--gpu): it draws instead of the software GS. */
enum class GpuMode { Shadow, ShadowRtt, Primary };
bool StartGpuRenderer(std::string* error, GpuMode mode, bool show);
void GpuShadowFrame(u64 frame, const std::string& dump_dir);
/* A capture's mesh ('M' in replay.bin: --gs-replay), as the native draws had it when the capture began: the room's
   (key bit 63 clear) its quadword and index counts, quadwords, indices; the characters' their vertices' quadwords. */
void GpuReplayMesh(u64 key, const u32* words, u32 count);
/* A capture (F12): the GPU's passes of `frame` dumped into `passes_dir`;
   then the picture shown, at the internal resolution and the PS2's, into
   `dir` (screen.bmp, screen_1x.bmp) - what it was, as text. GpuPrimary:
   the GPU draws (--gpu), so there is something to capture. */
void GpuCaptureBegin(u64 frame, const std::string& passes_dir);
std::string GpuCaptureScreen(const std::string& dir);
/* The picture shown now at the PS2's own size (640x448 at most: 1x), each
   pixel's bytes R, G, B, A - for a port that compares pictures as it runs
   (SyncGs first). False without the GPU. SavePicture writes such a picture
   as a BMP. */
bool GpuShownPicture(std::vector<u32>* pixels, u32* width, u32* height);
void SavePicture(const std::string& path, const std::vector<u32>& pixels, u32 width, u32 height);
bool GpuPrimary();
/* The GPU renderer's internal resolution, now (a GS replay's; a run takes
   the "resolution" setting between frames). */
void GpuSetScale(u32 scale);
/* That resolution as a run draws now: 1 the PS2's own, or without the GPU. Any thread. */
u32 GpuScaleNow();
/* A port that narrows its game's 2D on a wider picture: a sprite keeps all its texels across (ps2gpu's). Any thread. */
void SetGpuWholeSprites(bool on);
/* F12 or L3+R3 (the window's): capture the next frame. */
void RequestCapture();
/* Whether L3+R3 captures too (it does unless a port says no, at its start): the two sticks' clicks come together in play as
   well, and a capture holds the game for a quarter of a second. */
void SetPadCapture(bool on);
/* A port's own at each capture, given its folder (Burnout 3: the threads,
   its sound's last words and both memories - a hang looked into). */
void SetCaptureHook(void (*hook)(const std::string& dir));
std::string GpuShadowSummary();
/* --until-frame: stop the run when frame N is done (with --virtual-time, the
   same point every time). */
void SetUntilFrame(u64 frame);
/* --frame-times N: every N frames, a line with the frame rate over them. */
void SetFrameTimes(unsigned every);
/* PS2HOST_STEP_COST=FROM-TO: the EE thread's cycles and calls between two frames (each frame's end asks). */
void StepCost(u64 frame);
/* The GS on a thread of its own (gs_thread.cpp; --gs-inline keeps it on the
   EE's): what feeds the GS goes through these, in order; SyncGs waits until
   the GS has taken all of it, before anything reads the GS's state. */
void StartGsThread();
/* On the EE: wait until VIF1's worker and the GS thread have taken all that
   was given them (a backlog run up while fast-forwarding, drained before
   frames are paced again). */
void GsDrain();
void StopGsThread();
void SyncGs();
#if !PS2HOST_NATIVE_ONLY
void GsQword(int path, u64 low, u64 high);
void GsWord(int path, u32 word);
void GsWords(int path, const u32* words, u32 count, u32 from = ~0u);
#endif
/* A native draw's payload (gs::Gs::Native), in turn before the packet it
   stands for. Only where GsNativeDraws: not with the GS split. */
void GsNative(const u32* words, u32 count);
/* The same, written in place: GsNativeBegin's `count` words filled, then GsNativeEnd (nothing else sent between). */
u32* GsNativeBegin(u32 count);
void GsNativeEnd(u32 count);
/* Whether native draws are drawn: the GPU bridge's renderer draws meshes and
   PS2HOST_NATIVE_DRAW=1 (SetGsNativeDraws, the bridge's). */
bool GsNativeDraws();
/* The characters are drawn by the own renderer (it knows them as figures: GsEffectId::kShadows). */
bool OwnFiguresDrawn();
void SetGsNativeDraws(bool on);
/* The player's NATIVE RENDERER (PC SETTINGS; the setting native_renderer, on by default): native draws on where
   the renderer draws meshes, now (PS2HOST_NATIVE_DRAW=0 off whatever it says). */
void ApplyNativeRendererSetting();
/* The native draws' enhancements (ps2gpu::SetMeshEnhancements: 1 lit per pixel, 2 precise places): always,
   with the native renderer - but a scripted run on its virtual clock draws the GS's picture to the pixel (its
   recorded pictures; PS2HOST_ENHANCE=<bits> a test's, either way). NativeEnhancements: their bits for a draw
   made now, where the renderer draws them - a game's native programs then send what they need (the kept
   vertices' places and lighting: the headers' ext, gs_mesh_enhanced.glsl). */
void ApplyGraphicsEnhancements();
u32 NativeEnhancements();
#if !PS2HOST_NATIVE_ONLY
void GsPrivileged(u32 address, u64 value);
/* A GS register write, as A+D would (the replay's recorded registers). */
void GsRegister(u32 address, u64 value);
#endif
/* PS2HOST_GS_SPLIT=1: the GIF's decoding on a thread of its own in front of
   the GS thread (gs_thread.cpp). */
bool GsSplit();
/* The end of frame N, in the GS's stream: the handler (the GPU bridge's, when
   the GPU draws: hand the frame to the GPU, show its picture) runs on the GS
   thread once the frame's packets are taken, so the EE need not wait for
   them. False when there is no handler: the EE syncs and does it itself. */
void SetGsFrameHandler(std::function<void(u64)> handler);
/* Whether the run was started with --gpu: known before a game registers its
   overrides (main.cpp), so it can choose what draws. */
void SetDrawsWithGpu(bool on);
bool DrawsWithGpu();

/* A game's choice (default off; real time, --gpu): a frame's picture is
   taken at its blank's end, not its start - when the GS stream has moved
   past the displayed buffer (the first draw to another, or the next frame's
   end). What the game does to the displayed buffer in the blank - a copy of
   its finished frame there (Burnout 3), DISPFB flipped by its vertical blank
   handler - the console's CRTC shows in the very next field; taken at the
   blank's start, every picture went out a frame late. For a game that draws
   its next frame into the displayed buffer itself, the picture would go out
   only at the next frame's end: it keeps this off. */
void SetPresentAtBlankEnd(bool on);
/* VIF1, VU1 and what feeds the GS on a thread of their own, in real time
   (vif1_worker.cpp): Vif1Run queues a command the worker runs in order (at
   once without the worker, or on it); JoinVif1 waits until all have run. */
void StartVif1Worker();
/* Whether real time runs VIF1 on its worker (default yes; --vif1-sync: no). */
void SetVif1Worker(bool on);
/* A VIF1 DMA chain as it is sent: its words, in runs (each: how many, and
   the address they were read from) - the chain walked, its tags followed. */
struct Vif1Chain {
    std::vector<u32> words;
    std::vector<std::pair<u32, u32>> runs;
};
/* Each VIF1 chain about to be sent goes to `filter` first (on the EE's
   thread), which may keep it or change it - its words and runs - before it
   is sent: a game's display list kept, or replaced by another (a high frame
   rate's pictures between its steps). Empty: none (the default). */
void SetVif1ChainFilter(std::function<void(Vif1Chain&)> filter);
/* Each VIF1 or GIF transfer as it is walked (on the EE's thread), before any
   filter: `words` null as it starts, then each run - a tag's two words, its
   data - with the address it was read from; null again, `count` ~0, as it
   has ended, with where MADR is left. To count or to compare. */
void SetDmaWatch(std::function<void(u32 channel, const u32* words, u32 count, u32 from)> watch);
/* A VIF1 or GIF transfer the port draws itself: asked as each starts (on the
   EE's thread). True: nothing of it is walked. `draw` runs where the
   transfer's words would have been taken (VIF1's worker, in order), and
   `regs` are the channel's registers as the walk would have left them. */
struct DmaRegisters { u32 chcr, madr, qwc, tadr; };
/* The GIF's own transfer's words (scene_2d.h's Own), from a `draw` as above:
   held back where the console's path 3 would be masked. */
void Path3Own(const u32* words, u32 count, u32 from, std::shared_ptr<const void> owner);
void SetDmaTaker(std::function<bool(u32 channel, DmaRegisters& regs, std::function<void()>* draw)> taker);
/* The same with no transfer started: the chain at `tadr`, which the game was about to send. True: the taker draws it, in
   its turn; the channel is not touched and nothing ends later. */
bool TakeTransfer(u32 channel, u32 tadr);
/* Words of a port's own in their turn (scene_2d.h's OwnWords), copied. */
void SendOwnWords(const u32* words, u32 count, u32 from);
/* A write to a GS privileged register, whole: true - the port has it, the GS does not. */
void SetPrivilegedTaker(std::function<bool(u32 address, u64 value)> taker);
/* A run's end, one line: what of the console's graphics hardware was used, and by which functions of the game's
   ("[native] ..."): the GS model, VIF, GIF, DMA. */
void SayNative();
/* Real time: vertical blanks `factor` times as often as the display's (1:
   as they come) - for stretches the game only waits through, a loading
   screen counting frames while it loads (a game's hook turns it on and
   off). */
void SetFastForward(unsigned factor);
/* Real time: vertical blanks at `hz` a second instead of the display's
   59.94 - a game's pictures at a screen's own refresh (a high frame rate's
   DISPLAY); 0 for the display's again. SetFastForward above 1 comes first. */
void SetBlankRate(double hz);
/* Real time, from a guest thread (a game's override): the IOP runs a short
   slice and what it answered is delivered - its replies, due timers, a
   better thread woken - as in the EE's idle wait, so a loading step the game
   takes once a frame can be taken again within the frame (the vertical
   blanks, and what the screen shows, at their own pace). False, at once,
   outside real time: there the step waits for its frame. */
bool RunIopBetweenSteps();
/* Real time: the next vertical blank is due (the EE has not taken it yet). */
bool BlankDue();
/* --fast-until N[:F]: in real time, the blanks F times as fast (8 unless
   said) until frame N - a scripted run's way to what is to be measured -
   then at their rate. Faster than the EE keeps up with, the game falls
   behind its frame count and the run's presses miss. */
void SetFastUntil(u64 frame, unsigned factor);
/* --real-time-from N: a --virtual-time run goes on in real time from frame
   N (the clock carrying on from where it was, the blanks' timer and VIF1's
   worker started): a scripted run's exact way to what is to be measured,
   measured as it is played. */
void SetRealTimeFrom(u64 frame);
/* The clock out of virtual time, carrying on from where it was. */
void LeaveVirtualClock();
/* The factor SetFastForward set (1: none). */
unsigned FastForward();
/* The vertical blanks' period now, in nanoseconds: the display's (59.94 a
   second), SetFastForward's part of it or SetBlankRate's. */
u64 BlankPeriodNs();
/* The frames the game has drawn so far (a scripted run's --until-frame,
   --frames-from count these). */
u64 FrameNumber();
/* Real time: when the last vertical blank was due (ClockNs), on the timer's
   own grid - not when the EE took it, which it does at its next loop head. */
u64 LastVblankNs();
/* The calling thread runs the game in real time (the EE's, the GS thread,
   VIF1's worker): Windows is asked not to slow it for power (on a hybrid
   processor, not to park it on an efficiency core) and to run it above
   normal priority. */
void FastThread();
/* The calling thread's priority: Windows' levels, Linux's nice values. */
enum class HostPriority : u8 { kBelowNormal, kAboveNormal, kHighest, kTimeCritical };
void SetHostPriority(HostPriority priority);
bool Vif1Async();
bool OnVif1Worker();
bool Vif1Busy();
void Vif1Run(std::function<void()> command);
/* Vif1Run for a frame's end: the EE waits while the worker is two frames
   behind. */
void Vif1RunFrame(std::function<void()> command);
/* `why` and `address` name the wait for PS2HOST_JOIN_LOG. */
void JoinVif1(const char* why = nullptr, u32 address = 0);
/* GIF_STAT read while the worker has work (memory.cpp): what it will hold
   once the worker has run what is queued, as the EE can tell (devices.cpp),
   checked on the worker in turn; false when it cannot tell, and the read
   waits. Vif1Settled: a read with the queue run (the EE's). */
bool Vif1Guessable(u32 address, u32 size);
bool Vif1Guess(u32 address, u32* value);
void Vif1Settled(u32 address, u32 value);
/* Guesses made, and those found wrong. */
void Vif1Guesses(u64* guesses, u64* wrong);
/* --check-guesses (virtual time): every status read compared with the guess
   real time would have made, as if the worker were always behind. */
void SetCheckGuesses(bool on);
/* How long the worker has worked, in all (microseconds). */
u64 Vif1BusyMicroseconds();
/* How long the EE has waited for it, in all (microseconds): for its queue to
   empty, for it to catch up a frame, for room in the queue. */
void Vif1WaitMicroseconds(u64* join, u64* frame, u64* full);
bool GsFrame(u64 frame);
/* When the EE ended frame `frame` (GsFrame; ClockNs), 0 if not known. */
u64 FrameEndedNs(u64 frame);
/* On the GS thread, as frame `frame` is finished (real time): when it should
   be shown (ClockNs) so frames reach the screen evenly spaced - each the
   same time after the EE ended it, the longest delay of the last few -
   rather than as each happened to come through VIF1's worker and the GS
   thread. The display's own thread waits for it (Display::PresentImageAt). */
u64 FrameDue(u64 frame);
/* When `frame`'s picture went to the screen, any thread; ~0: not yet, or it never did; 0: not known (its pictures are not timed).
   FrameShown: the display's word for it, by the time it was due. */
u64 FrameWasShown(u64 frame);
void FrameShown(u64 due_ns, u64 shown_ns);
/* The picture due then was the one on the screen already: not shown again, and not late. */
void PictureLeftOut(u64 due_ns);
/* How long the GS thread has worked, in all (microseconds). */
u64 GsBusyMicroseconds();
/* How long the GPU has worked on what --gpu handed it, in all (microseconds;
   0 without it, or where the GPU keeps no time). */
u64 GpuBusyMicroseconds();
bool UntilFrameReached();
/* --gs-trace-frame: trace the GS during one frame. */
void SetGsTraceFrame(long long frame);
/* --gs-dump-frame N: GS local memory, all 4 MB, written to
   <frames dir or .>/gsmem_<N>.bin when frame N is done (with --gpu, as the
   GPU has it) - to set beside another run's (engine/tools/gsmem.py). */
void SetGsDumpFrame(long long frame);
void FrameDone(u64 frame);
/* The window (window.cpp): opened with --window, presented each frame. */
bool OpenWindow(const wchar_t* title, int width, int height);
/* A few words in a box of their own, and in the log; a scripted run: the log alone. */
void SayToPlayer(const std::string& text, bool error);
/* Run ended because of something the player has been told already: no crash report for it. */
constexpr int kPlayerTold = 71;
bool RendererDraws();                   // the renderer started, and draws models (gpu_bridge.cpp)
/* The game's name, for the window's title (instead of the host's own, "PS2
   port"): set before the window opens. */
void SetGameTitle(const std::string& title);
const std::string& GameTitle();
bool WindowOpen();
bool WindowClosed();
void PresentFrame();
/* The window's events alone (PresentFrame without the picture, which the GS
   thread presents): false once it has been closed. */
bool PumpWindow();
/* The GPU's start pipelines made before the game runs, behind a loading
   screen when that takes a while (a first start on a device) - and, while
   `preparing` is true, whatever another thread is still making (the
   renderer itself: its first pipelines). The window answers meanwhile. */
void WaitForGpuPipelines(const std::atomic<bool>* preparing = nullptr);
/* A wait of the window's thread (the EE's, for the GS thread or VIF1's
   worker) that may be long: the window told to Windows as answering, every
   quarter of a second, without taking its events - not "not responding"
   while a GPU pipeline is made in the middle of a game. Any thread; only
   the window's does anything. */
void KeepWindowAnswering();
/* When the window's thread last answered (read its events, or said it
   waits: KeepWindowAnswering), steady_clock nanoseconds; 0 before it has a
   window. And that thread (Windows' id; 0 none). For the freeze watch
   (crash_report.h). PS2HOST_TEST_HANG=AFTER:FOR (a test's): the window's
   thread stops answering FOR seconds once, AFTER seconds into the run. */
std::int64_t WindowAnsweredNs();
unsigned long WindowThreadId();
/* Fullscreen on or off (saved as the "fullscreen" setting, settings.h, which
   the window opens with); and whether it is. */
void SetWindowFullscreen(bool on);
bool WindowFullscreen();
/* How fullscreen takes the screen (the "fullscreen_mode" setting):
   "borderless", the default - the screen's own mode, no switch, another
   screen clicked without losing the picture - or "exclusive": a mode 60
   divides evenly (120 Hz on a 144 Hz screen: no judder at 60), taken by
   switching the screen. */
void SetWindowFullscreenMode(const std::string& mode);
/* The refresh rate of the screen the window is on, in Hz (0 when not known,
   or no window). */
float WindowRefreshRate();
/* The screen's refresh as measured (Display::RefreshTiming): its period and
   the time of one of its blanks, steady clock ns. False when not known. */
bool WindowRefreshTiming(double* period_ns, u64* blank_ns);
/* The vertical blank timer locked to the screen's refresh (refresh_lock.h):
   the screen's period and one of its blanks while it is - false when not
   (off, pulling in, given up, or the rates not whole multiples). The
   "refresh_lock" setting (on by default; off with VRR) or
   PS2HOST_REFRESH_LOCK=0/1. */
bool RefreshLocked(double* period_ns, u64* blank_ns);
/* The locked blanks' lead (refresh_lock.h): each this long before one of the
   screen's, the picture it makes then done just before a refresh. The
   window's (NoteGpuDone), from when the GPU finished each picture; 0 none. */
void SetRefreshLead(u64 ns);
/* Fullscreen at the screen's own refresh (Display::SetKeepRefresh; the
   window opens so when the "frame_rate" setting is "display"), not one 60
   divides evenly. */
void SetWindowKeepRefresh(bool keep);
/* Pictures the window showed late, so far: dropped, or more than a blank
   period and a half after the one before (a game's high frame rate steps
   down on them). */
u64 LatePictures();
/* Vertical sync on or off (the "vsync" setting): no tearing, or the least
   delay. */
void SetWindowVsync(bool on);
bool WindowVsync();
/* A variable refresh screen (G-Sync, FreeSync: the "vrr" setting, off by
   default): pictures at once without vertical sync (IMMEDIATE, not
   MAILBOX), fullscreen at the screen's own refresh, and a high frame rate's
   DISPLAY a little under it (high_fps.cpp) - VRR's range, not its ceiling.
   Off, all is as on a fixed refresh. */
void SetWindowVrr(bool on);
bool WindowVrr();
/* The GPU's clocks kept up (the "gpu_boost" setting, on by default:
   Display::SetGpuBoost - NVIDIA's low-latency boost): no slow first frames
   at a new scene after a light one; off saves a laptop's battery. */
void SetWindowGpuBoost(bool on);
bool WindowGpuBoost();
/* Whether the boost is on now (wanted, and the driver took it). */
bool WindowGpuBoosted();
/* The picture's shape (the "aspect" setting: "4:3", "16:9" or "auto", the
   window's own), shown so; and as width over height, for a game to draw it
   so - auto's the window's now. */
void SetWindowAspect(const std::string& aspect);
/* The same for this run alone (not written to the settings: a split screen's half). */
void RunWindowAspect(const std::string& aspect);
float PictureAspect();
/* Anti-aliasing (the "antialiasing" setting): "off", the default; "fxaa"
   or "smaa" (SMAA 1x, gpu/third_party/smaa), the picture's edges smoothed
   before it is scaled to the window; "ssaa2" or "ssaa4", supersampling -
   drawn at 2 or 4 times the internal resolution (SupersamplingFactor) and
   averaged down to the window's size. */
void SetWindowAntiAliasing(const std::string& mode);
u32 SupersamplingFactor();
/* A line after the window's title (a game's tool says what it is doing);
   empty for the title alone. */
void SetWindowStatus(const std::string& status);
/* A panel of text over the picture (a game's tool, its menu): the lines,
   the first a heading, one starting with '>' picked out; none when empty. */
void SetWindowOverlay(const std::vector<std::string>& lines);
/* The port's own folders of replaced textures (texture_pack.h), the first over the others and the player's "texture pack"
   folder over all; before the start or while the game runs. */
void SetTextureFolders(std::vector<std::string> folders);
/* Told of each file (its path, UTF-8) the player drops on the window, on the window's thread; set before the window is there. */
void SetFileDropHandler(std::function<void(const std::string& path)> handler);
/* A few words over the picture for some seconds, as the texture pack's switch has them; from any thread. */
void ShowWindowNotice(const std::string& words, int seconds = 3);
/* A few words at the top right, in yellow (a game's state the player should
   see at a glance - Resident Evil Outbreak's LAN skip vote); hidden while a
   panel (SetWindowOverlay) is up; none when empty. */
void SetWindowBadge(const std::string& text);
/* A loading screen in place of the game's picture (a port running the
   game's own screens unseen behind it): its lines, the first the heading,
   the second under it; the game's picture again when empty. Or a picture
   (SetLoadingPicture: the game's own loading screen, as ShownPicture gave
   it, scaled to 640 x 448; none when empty). The picture shown is
   LoadingScreen's (640 x 448), false when there is none; the game's sound
   is silent meanwhile (LoadingScreenShown). */
/* A movie's picture in place of the game's (a port playing a movie of its
   own - a replacement at its own resolution, beyond what the game's frame
   can hold): BGRA (B first), width x height, shown letterboxed into the
   picture's shape (PictureAspect, or the window's) at full resolution,
   until ClearMoviePicture. MoviePicture gives it as it is shown (the
   presenters' and the frame dumps'), false when there is none. */
void SetMoviePicture(const std::vector<u32>& pixels, u32 width, u32 height, u32 light = 256);     // (light: SetPageLight's)
/* The same, by a port that has laid the film on the picture itself (picture_fit.h): shown over the whole picture as
   it is, no black added. (Its pixels need not be square.) */
void SetFittedPicture(const std::vector<u32>& pixels, u32 width, u32 height);
void ClearMoviePicture();
bool MoviePicture(std::vector<u32>* pixels, u32* width, u32* height);
/* A page of a port's own over the game's picture, which goes on being drawn
   and is seen through it: as SetMoviePicture, in the picture's own shape,
   with an alpha in each pixel's highest byte, its colours already multiplied
   by it. `live`: the game goes on behind it (a network game), so its picture
   is taken anew all the time; else now and then. ClearMoviePicture ends it.
   PagePicture gives it as set, false when there is none; `made` counts what
   was set. MoviePicture has nothing meanwhile. */
void SetPagePicture(const std::vector<u32>& pixels, u32 width, u32 height, bool live, u32 light = 256);
bool PageShown(u64* made = nullptr, bool* live = nullptr);
/* The picture or page set last as light as this, 0 (none of it: black, or the game's picture alone) to 256 (as set) - a
   fade, without its pixels sent again: a new one is whole. PictureMade counts what was set and taken away. */
void SetPageLight(u32 light);
u64 PictureMade();
/* What is shown in place of the game's picture or over it (`over`: SetPagePicture's), as it was set; no pixels: nothing.
   (The display lays it over the picture by itself; MoviePicture and PagePicture copy it, its light in it.) */
struct CoverPicture {
    std::shared_ptr<const std::vector<u32>> pixels;
    u32 width = 0, height = 0, light = 256;
    u64 made = 0;
    bool over = false, live = false;
};
CoverPicture CoverNow();
bool PagePicture(std::vector<u32>* pixels, u32* width, u32* height);
/* Such a page (page_w x page_h) over a picture of any size: BGRA, opaque, the page's size. */
void PageOverPicture(const std::vector<u32>& page, u32 page_w, u32 page_h, const std::vector<u32>& game, u32 game_w,
                     u32 game_h, std::vector<u32>* out);
/* The page over the game's picture at the internal resolution, into a file (PS2HOST_PAGE_FRAMES: beside --frames' own). */
void SavePageFrame(const std::string& path);
/* The picture shown, every pixel of it, as a BMP (PS2HOST_FULL_FRAMES: beside each frame of --frames). */
void SaveFullFrame(const std::string& path);
void SetLoadingScreen(const std::vector<std::string>& lines);
void SetLoadingPicture(const std::vector<u32>& pixels, u32 width, u32 height);
bool LoadingScreen(std::vector<u32>* pixels);
bool LoadingScreenShown();
/* The picture the game shows now - its displayed frame buffer, the GPU
   renderer's written back to the GS's memory first. */
bool ShownPicture(std::vector<u32>* pixels, u32* width, u32* height);
/* The PC settings panel (pc_menu.cpp): F1, or L3 + R3 on a controller, over
   any game - resolution, aspect, fullscreen, v-sync, frame pacing, the
   texture pack. UpdatePcMenu reads its keys (PumpWindow calls it); while it
   is open the game gets no input (PcMenuOpen). */
void UpdatePcMenu();
bool PcMenuOpen();
/* Whether there is such a panel, for a port that has every setting on pages of its own (PcChoices, AddPortOptions and
   bindings::AddedPanelPages stay): off, neither its keys nor OpenPcMenu open it, and L3 + R3 are the game's. On unless a
   port says so, at its start. */
void SetPcMenu(bool on);
/* The panel's picture (BGRA, width x height) in the window's middle - none:
   gone, the overlay's lines again; the window's size in pixels; the
   pointer for it (in the window's pixels, its own clicks, not the game's). */
struct PanelMouseState {
    bool over = false;
    float px = 0.0f, py = 0.0f;
    u32 held = 0, pressed = 0;
    float wheel = 0.0f;
    bool moved = false;
};
void SetWindowPanel(std::vector<u32> pixels, u32 width, u32 height);
/* A reticle in the picture's middle, under any panel (a first-person
   style's dot): BGRA pixels, alpha 0 not drawn, at most 64 x 64; none when
   empty. */
void SetWindowReticle(std::vector<u32> pixels, u32 width, u32 height);
/* Small pictures over the game's (names over heads), at the window's own resolution: those of the picture being drawn into
   the target at `fbp`, in their turn among its drawing, shown with it and until that target's next (none: an empty list).
   Pixels 0xAARRGGBB, the colours multiplied by the alpha; `x`, `y`: the middle of the lower edge, as shares of the picture
   (0 to 1). In the window alone: no saved picture has them. The EE's thread. */
struct PictureLabel {
    std::shared_ptr<const std::vector<u32>> pixels;
    u32 width = 0, height = 0;
    float x = 0, y = 0, alpha = 1;
};
void SendPictureLabels(u32 fbp, std::vector<PictureLabel> labels);
/* ...those a number stands for, taken once (the GS thread's). */
std::vector<PictureLabel> TakePictureLabels(u32 number);
bool WindowPixelSize(u32* width, u32* height);
/* The internal resolution is at least this many times the game's own, whatever the setting "resolution" is (1: the setting's
   alone). A port's whose pictures have a size of their own (SendTargetPixels): what is drawn beside them - shadows - goes by
   it still. */
void SetGpuLeastScale(u32 scale);
/* The size of the picture on the window, in the window's pixels (its shape PictureAspect's), times supersampling's factor;
   without a window PS2HOST_TEST_PICTURE's (2560x1440), a test's. False: not known. */
bool ShownPixelSize(u32* width, u32* height);
/* A port that puts its picture together of parts, each drawn into one target and copied into the one shown: from here on,
   in its turn among the drawing, the first gs_width x gs_height GS pixels of the target at `fbp` are width x height pixels,
   whatever the internal resolution (width 0: as the others again). What it held is gone. */
void SendTargetPixels(u32 fbp, u32 gs_width, u32 gs_height, u32 width, u32 height);
/* ...and width x height pixels from its corner put into another at (x, y), pixel for pixel. Both `fbw` wide, in `psm`. */
void SendTargetCopy(u32 from_fbp, u32 to_fbp, u32 fbw, u32 psm, u32 x, u32 y, u32 width, u32 height);
/* A picture's world and its 2D: from SendWorldBegin on, in its turn among the drawing, what goes into the target at `fbp`
   (its first gs_width x gs_height GS pixels a picture) is drawn at WorldScaleNow() hundredths of the target's pixels each
   way, until SendWorldEnd stretches it over the target: what follows is at its own pixels again. The scale is the setting
   "world_scale"'s - "auto": by the GPU's time (world_scale.h), 100 to 50 - and never less than the game's own pixels; at 100
   the two do nothing. `cut`: the camera jumped here; `film`: a scene plays - there "auto" changes with a cut alone, unless
   the pictures come late. */
void SendWorldBegin(u32 fbp, u32 fbw, u32 psm, u32 gs_width, u32 gs_height, bool cut, bool film);
void SendWorldEnd();
/* The two as payloads (scene_2d.h), for a list of draws of the port's own. */
std::vector<u32> WorldBeginWords(u32 fbp, u32 fbw, u32 psm, u32 gs_width, u32 gs_height, u32 zbp, bool cut, bool film);
std::vector<u32> WorldEndWords();
/* The GPU's speed measured, between frames, some rounds within two seconds or so (a GPU just woken is slow at first: the
   fastest counts): asked for, and its nanoseconds for a pixel of a fixed work (GsRenderer::MeasurePixel) - 0 until it is
   done, below 0: it cannot be. Any thread. */
void AskGpuSpeed();
double GpuSpeed();
/* As the last picture had it (100: whole). Any thread. */
int WorldScaleNow();
/* How light the game's shown picture was at the last look (by some of its rows, a few looks a second, nothing waited for): the
   most of any colour in it and the mean, 0 to 255; `looks` counts them. `frame`: the picture's. Any thread. */
struct ShownLight {
    u64 looks = 0, frame = 0;
    u32 fbp = 0;
    int most = 0;
    float mean = 0;
};
ShownLight ShownLightNow();
bool TakePanelMouse(PanelMouseState* state);
/* The PC settings for a game's own menu (a port's PC SETTINGS screen): each
   one's short name and value in capitals (RESOLUTION, 2X) and a line of help;
   a texture pack's only when one is loaded. StepPcSetting changes the n-th to
   its next value (step 1) or the one before (-1), applied and saved. */
struct PcSetting { std::string label, value, help; };
std::vector<PcSetting> PcSettings();
void StepPcSetting(int index, int step);
/* The same settings with all their values at once, for a page of a port's own: each by its key in the settings
   ("frame_rate"), its values as the panel says them, which it has now and which one is usual. SetPcChoice makes another
   the setting: applied and saved. */
struct PcChoice {
    std::string key;
    std::vector<std::string> values;
    int now = 0, usual = 0;
};
std::vector<PcChoice> PcChoices();
void SetPcChoice(const std::string& key, int value);
/* The panel opened from a game's own menu (a port's PC SETTINGS entry). */
void OpenPcMenu();
/* A port's own settings, in the panel too: a page for each `page` named,
   after the engine's rows, opened to its options - the same table a port's
   own PC SETTINGS pages show (Burnout 3's GRAPHICS, MODS...), so either
   place changes them. `now` is the value's index among `values` (as shown,
   in capitals), `set` makes another the setting. Added once, at start. */
struct PortOption {
    std::string page, name, help;
    std::vector<std::string> values;
    int (*now)() = nullptr;
    void (*set)(int) = nullptr;
};
void AddPortOptions(const std::vector<PortOption>& options);
/* The engine's graphics rows for a port's page (its GRAPHICS): ANTI-ALIASING (OFF, FXAA, SMAA:
   SetWindowAntiAliasing), MSAA (OFF, 2X, 4X, 8X: the 3D's edges sampled finer - ps2gpu::SetGpuMsaa). */
std::vector<PortOption> EnhancedGraphicsOptions(const std::string& page);
/* Their values for a preset: the game's look (all off), or each at its best. */
void SetEnhancedGraphics(bool on);
bool EnhancedGraphicsAll();         // (every one at its best)
bool EnhancedGraphicsNone();        // (every one the game's)
/* A port's EXIT GAME: the run ends as when the window is closed. */
void QuitGame();
/* The platform's (platform.cpp), for a port's settings - the rows that mean
   something there: a phone (Android: always full screen, synced, its touch
   controls), a keyboard attached (a PC's always), the touch controls shown
   (the activity's toggle button does the same; false without them). */
bool OnPhone();
bool KeyboardPresent();
bool TouchControlsShown();
void SetTouchControls(bool shown);
/* A phone's tilt, held as a wheel: degrees turned clockwise from level in
   the screen's plane (its right side down: positive), whatever it leans back.
   False with no reading in the last half second (no phone, no sensor, the
   app in the background). */
bool Tilt(float* degrees);
/* A phone's heavy threads (platform.cpp; timeline::NameThread notes each by
   its name): on the big cores, and the busiest one's work each frame told
   to the system (HeavyThreadsFrame, once a frame) to clock for it. Nothing
   elsewhere. PS2HOST_PIN=0, PS2HOST_ADPF=0: either off. */
void NoteHeavyThread(const char* name);
void HeavyThreadsFrame();
/* "CPU EE 80%  GS 61%  VU1 93%  RENDER 40%": each heavy thread's share of a
   core since the last call (the overlay's FPS + CPU); "" off a phone. */
std::string HeavyThreadLoad();
/* A port's look at the 2D on its way to the GS (VIF1 DIRECT, PATH2): each
   block of words, `from` the guest address of the first, before the GS takes
   it. A copy - the guest's packets stay as the game wrote them - on the EE
   thread, in order. Widescreen: a port places its HUD in a wider picture. */
void SetPath2Filter(std::function<void(u32* words, u32 count, u32 from)> filter);
/* The window's display, null when there is none (or no Vulkan one). */
ps2gpu::Display* WindowDisplay();
/* What the window shows instead of the software GS's picture (BGRA, as
   Gs::Picture gives it); false falls back to the software picture. */
void SetPictureSource(std::function<bool(std::vector<u32>*, u32*, u32*)> source);
/* Whether the window has the keyboard (input is read only then). */
bool WindowFocused();
/* Whether the app came back from the background in the last three seconds, said once (Android: the run stood still
   meanwhile). */
bool TakeCameBack();
/* Whether the window is minimised (high fps drops to the game's own rate). */
bool WindowMinimized();
/* Whether a key (a Win32 virtual key) is down, on the window's keyboard. */
bool HostKeyDown(int key);
/* The window's game controller, as a DualShock 2 reads (window.cpp): false
   when none is plugged in. `buttons` bit n is input n held; the sticks are
   right X, Y, left X, Y (0x80 centred); l2, r2 the triggers' travel. */
enum class ControllerFamily : u8 { kOther, kPlayStation, kXbox };
struct HostPadState {
    u16 buttons = 0;
    u8 sticks[4] = {0x80, 0x80, 0x80, 0x80};
    u8 l2 = 0, r2 = 0;
    u8 pressure[16] = {};       // each input's pressure (a controller filter's to change; 0xFF pressed)
    ControllerFamily family = ControllerFamily::kOther;     // whose: its buttons' names and marks
    u8 port = 0;                // the controller port it drives (a controller filter's to tell players apart)
};
bool HostPad(HostPadState* state);
/* The players' devices: the keyboard, each controller plugged in (in the
   order they were) and each scripted one (--press padN:...), by an id that
   stays while it is there. HostDevicePad reads one controller as HostPad
   does (false: gone, or the keyboard). */
constexpr u32 kKeyboardDevice = 0;
constexpr u32 kScriptedDevice = 0xFFFF0000u;        // + n: --press padN:BUTTON@FRAME
struct HostDevice {
    u32 id = kKeyboardDevice;
    std::string name;           // "Keyboard", the controller's own name
    ControllerFamily family = ControllerFamily::kOther;
    std::string path;           // a controller's device path: the same in every process (ids are not)
};
std::vector<HostDevice> HostDevices();
bool HostDevicePad(u32 id, HostPadState* state);
/* Which devices drive each controller port, 0 and 1 (players 1 and 2). By
   default port 0 has every device - the keyboard, every controller, every
   scripted press - and port 1 none: nothing plugged in. SetPortDevices
   seats a port's players: port 1 then has a controller plugged in. While
   SetPortsSplit(true) - a game's two players playing - each port is driven
   by its own devices alone, its rumble theirs, the trigger effects
   (HostTriggerEffects) port 0's; otherwise (its menus) every device drives
   both ports, as player 1 - the game's screens for player 2 (its car's
   choice) answering any. ResetPortDevices: the default again. */
void SetPortDevices(u32 port, const std::vector<u32>& devices);
void SetPortsSplit(bool on);
/* The window's controllers alone (window.cpp; HostDevices adds the rest),
   one's state, one's motors, and the controllers trigger effects are for
   (none: every one). */
std::vector<HostDevice> WindowControllers();
bool WindowControllerPad(u32 id, HostPadState* state);
/* Frame `frame`'s reports are made: what went down before them is not held any longer (Display::PressesRead). */
void WindowPressesRead(u64 frame);
void HostRumbleOf(u32 id, u8 large, u8 small);
void HostTriggerTargets(const std::vector<u32>& ids);
void ResetPortDevices();
bool PortsAssigned();
/* The mouse over the window (window.cpp), in the picture's terms: x and y
   from 0 to 1 across the game's picture as shown (past them outside it);
   `held` the buttons down (bit 0 left, 1 middle, 2 right), and since the last
   call `pressed` those that went down, `wheel` the notches turned (up
   positive), `moved` whether it moved. False without a window that has one. */
struct HostMouseState {
    bool over = false;
    float x = 0.0f, y = 0.0f;
    u32 held = 0, pressed = 0;
    float wheel = 0.0f;
    bool moved = false;
    float dx = 0.0f, dy = 0.0f;     // its moves since the last call, in pixels (captured too: SetMouseCaptured)
};
bool TakeHostMouse(HostMouseState* state);
/* Only how far a captured mouse has moved since either was asked, added to `dx`, `dy`: its buttons and the rest wait for
   TakeHostMouse. For a picture's view, between the game's own reads. */
void TakeHostMouseMove(float* dx, float* dy, u32* pressed = nullptr);      // (`pressed`: the buttons that went down with it, added)
/* The mouse captured (hidden, held in the window, its moves alone read:
   HostMouseState::dx, dy) - a game's mouse look; let go whenever the window
   has not the focus. */
void SetMouseCaptured(bool on);
/* The window placed: its client area at x, y on the desktop, w x h pixels,
   framed or borderless (a split screen's half; out of fullscreen first) -
   at the window's next pump. WindowDesktopArea: the usable area of the
   screen it is on (false: not known yet). RaiseWindow: it to the front, the
   keyboard's. */
void SetWindowPlacement(int x, int y, int w, int h, bool borderless);
bool WindowDesktopArea(int* x, int* y, int* w, int* h);
void RaiseWindow();
/* The game's own pointer (RGBA pixels, rows top-down, clicking at hot_x,
   hot_y), scaled with the window; shown while ShowHostCursor(true), the
   system's otherwise (hidden in fullscreen). */
void SetHostCursor(const u32* rgba, u32 width, u32 height, u32 hot_x, u32 hot_y);
void ShowHostCursor(bool on);
/* No pointer at all over the window, the game's or the system's, while
   HideHostPointer(true) (the keys or a controller in use, say). */
void HideHostPointer(bool hidden);
/* The window's controller's motors, as a DualShock 2's: the large one 0-255,
   the small one 0-255 (a DualShock 2's is on or off: 0 or 255). */
void HostRumble(u8 large, u8 small);
/* A controller's adaptive triggers (a DualSense's), left and right: off, a
   resistance from `start` (0-255 of the travel) of `force` (0-255), or a
   vibration from `start` of `force` at `frequency` Hz; or by zones, the
   travel in ten (zone 0 the first tenth of the pull): each zone's resistance
   (kZones), or each zone's vibration at `frequency` Hz (kZoneVibration),
   from 0 (none) to 8 - until set again. A shape: a spring that firms up, a
   step where a stop is - what a constant resistance cannot be. */
struct HostTriggerEffect {
    enum Kind : u8 { kOff, kResistance, kVibration, kZones, kZoneVibration } kind = kOff;
    u8 start = 0, force = 0, frequency = 0;
    u8 zones[10] = {};
};
void HostTriggerEffects(const HostTriggerEffect& left, const HostTriggerEffect& right);
/* The controller left as it was found (the game ending): motors stopped,
   trigger effects off. */
void ReleaseController();
/* Controllers (dbc.cpp): each frame, the devices write their state. */
void DbcFrame();
/* The DualShock 2's buttons as the game last read them (bit n: input n held,
   libpad's order - 3 is Start): the keyboard, the game controller and
   --press together. For hooks that act on a button as the game would. */
u16 PadButtonsHeld();
/* The device the player last pressed something on - a key, or a
   controller's button or stick (scripted presses are neither) - and the pad
   read (frame) it was, a press later than the last: kNone before any. */
enum class InputDevice { kNone, kController, kKeyboard };
InputDevice LastInputDevice(u64* frame = nullptr);
/* A game's own input, as DualShock 2 buttons held (bit n: input n), asked for
   each time the pad is read (once a frame, on the EE's thread, at the
   vertical blank): what the mouse means, say. */
void SetPadHook(u16 (*hook)());
/* The game given no input while on (a port's own screen over the game - a
   split screen's controller choice - reading the devices itself), as while
   the PC settings panel is up. */
void SetGameInputHeld(bool on);
/* Buttons the game is not given (bit n: input n, libpad's order), whatever
   holds them - a port that takes one for itself (a split screen's Select,
   its pause). 0: none. */
void SetGameButtonsMasked(u16 mask);
/* --press: hold `button` (cross, start, up, ...) for 6 frames from `frame` -
   the player's, on port 0; `padN:button` scripted controller N's (from 1), a
   device of its own (HostDevices) a game can give a port (SetPortDevices). */
bool ScriptPress(const std::string& button, u64 from, u64 to, u8 pressure = 0xFF);
/* --key: hold a key (a Win32 virtual key) from frame `from` to `to`, as if
   the player held it in a window with the focus - a game's own keys
   (SetKeyboardMapper) tested in a scripted run. `key` is a letter or digit,
   a name (enter, escape, space, backspace, tab, up, down, left, right,
   lshift, rshift, lctrl, rctrl) or a virtual key's number (0x20). */
bool ScriptKey(const std::string& key, u64 from, u64 to);
/* Whether a scripted key is held now (HostKeyDown), and whether there are
   any (a scripted run's keys count as the focused window's). */
bool ScriptedKeyDown(int key);
bool KeysScripted();
/* --record-input FILE: every pad report the game reads that differs from the
   one before, as `frame byte byte ...` lines - buttons, sticks and pressures,
   whatever gave them. --replay-input FILE: those reports instead of the pad's,
   each from its frame on. With --virtual-time a recorded session replays
   exactly: a bug met by playing becomes a scripted run. False when the file
   cannot be opened or read. */
bool RecordInput(const std::string& path);
bool ReplayInput(const std::string& path);
/* --paced: a --virtual-time run's vertical blanks no closer than the
   display's, so a person can play it (and record it) at the game's speed. */
void SetPaced(bool on);
/* A game's own controls: the controller's state each pad read, before the
   game sees it - its buttons (DualShock 2 inputs, libpad's order) and their
   pressures to change as the filter likes; the keyboard and scripted presses
   are not given to it. LastInputDevice sees what the player pressed. */
void SetControllerFilter(void (*filter)(HostPadState* pad));
/* A game's own keys: the DualShock 2 inputs the keyboard holds (bit n: input
   n), asked each pad read in place of the host's keys (Backspace Select,
   Enter Start, the arrows the D-pad, 1 3 Q E L2 R2 L1 R1, V C X Z Triangle
   Circle Cross Square) - a game whose player chooses them. Read with
   HostKeyDown while WindowFocused. */
void SetKeyboardMapper(u16 (*mapper)());
/* --mouse FRAME:X,Y[,L|R|U|D|H]: the mouse at (X, Y) of the picture (0 to 1)
   from that frame - and its left or right button clicked, or the wheel
   turned up or down, then. With any, the window's own mouse is not read. */
bool ScriptMouse(const std::string& spec);
bool ScriptedMouse(HostMouseState* state);
/* Real time: vertical blanks that came while the last was still undelivered (threads.cpp). */
u64 LostVblanks();
/* Real time: how long the EE has slept with every thread waiting - its
   headroom (threads.cpp). */
u64 IdleNanoseconds();
/* The EE timers (timers.cpp): their registers, the host time to their next
   interrupt (< 0: none), and raising the interrupts that are due. */
void InstallTimers();
s64 NanosToNextTimerEvent();
void DeliverTimers();
/* The host's clock, in nanoseconds (timers.cpp), which the EE timers, alarms
   and the IOP's time follow. Real time by default. With --virtual-time it is
   the scheduler's: each spent loop budget advances it by a fixed slice and
   waiting skips it to the next event, so a scripted run is the same run on any
   machine, under any load. Chosen before anything reads it. */
u64 ClockNs();
void SetVirtualClock(bool on);
bool VirtualClock();
/* Disc reads: in a drive's time (a 24x CD's, after a seek - the console's), or
   fast, as quickly as a PC reads the image (cdvd.cpp). Fast with --fast-disc,
   or in real time when the player's "fast_loading" setting says so - off
   unless the game's port defaults it on (SetFastLoadingDefault), as a game may
   time things by its reads (Mister Mosquito's stage loader does). Scripted
   runs keep the drive's time, so their pictures stay as recorded. */
bool FastDisc();
/* Fast or not from now on: a settings menu's "fast_loading" taking effect at
   once (a scripted run's stays the drive's). */
void SetFastDisc(bool on);
void SetFastLoadingDefault(bool on);
/* VU1's fast mode (--vu-fast: no MAC/STATUS flags where nothing can read
   them - the same pictures, less VU1 time) as the default, for a game whose
   scripted runs draw every picture the same with it; --vu-exact turns it
   off again. */
void SetVuFastDefault(bool on);
/* Frame pacing (the "frame_pacing" setting: pictures shown evenly spaced,
   a little more delay) when the player has not chosen: on, unless the game's
   port defaults it off. */
void SetFramePacingDefault(bool on);
bool FramePacingDefault();
/* The GPU pipelines a game is known to draw with (the keys of a
   gpu_pipelines.txt a run kept beside its settings), made from the start in
   the background - none made in the middle of a player's first race
   (ps2gpu::SetPipelineHints). Called as the game's overrides register. */
void SetGpuPipelineHints(const u32* keys, std::size_t count);
/* A game's tag on the GPU's draws that sample the texture at TBP
   (ps2gpu::GsDrawState::tag; 0 none): bit 0 a car's paint reflecting a
   sphere map, its blend's share by a Fresnel term. One texture at a time. */
void SetGpuDrawTag(u32 tbp, u32 tag);
/* Mipmapped textures filtered as a modern GPU filters them - the level from
   the footprint on screen (finer at an internal resolution), trilinear - not
   by the GS's depth-based level (GsDrawState::tag bit 1). Anisotropic taps
   are SetGpuTextureFilter's (4), the player's choice: they cost. */
void SetGpuModernTextures(bool on);
/* ps2gpu::SetGpuEdgeReach: drawn larger, a vertex on a target's top or left edge half a pixel out (on, the default)
   - off for a game that draws its last picture back over itself (its pictures as recorded before it). */
void SetGpuEdgeReach(bool on);
/* The texture filtering a player chose, over the game's own (TEX1) on its
   3D draws - not on sprites (the HUD, text, a picture's copies and effects,
   drawn texel for texel) or a draw that samples a target (render to
   texture), which the game's filtering keeps exact. 0 the game's (with
   SetGpuModernTextures as it says); 1 nearest; 2 bilinear (the nearest
   mipmap level); 3 trilinear (the level from the footprint on screen, two
   mixed); 4 anisotropic, `taps` (2-16) along the footprint's long axis -
   both of those as SetGpuModernTextures filters, on mipmapped textures. */
void SetGpuTextureFilter(int filter, int taps = 8);
/* In real time, the EE asleep until something it waits on may have come - a
   blank, a timer, an interrupt to deliver, an IOP reply - for a game's wait
   loop whose turns call a function (Burnout 3's packet wait): its turns
   then one an event, not thousands. At once in virtual time. */
void WaitForGuestEvent();
/* A game's particle textures (TBPs, up to four; none to stop): their draws
   blended and depth tested after a view's effects are soft particles, faded
   near the scene's depth the game's kSceneDepth effect saved (tag bit 2). */
void SetGpuSoftParticles(const u32* tbps, std::size_t count);
/* The GPU drawing the game ("" before it is started, or with none): its
   name as the driver gives it - a game's defaults may weigh it (an
   integrated GPU's). */
std::string GpuName();
/* Small targets at FBP [fbp_begin, fbp_end), at most max_fbw pages wide,
   drawn at the internal resolution (GsRenderer::SetScaleRule): a game's
   reflection maps. Applied between frames; an empty range none. */
void SetGpuScaleRule(u32 fbp_begin, u32 fbp_end, u32 max_fbw);
void AdvanceClock(u64 ns);
/* Run the INTC handlers for `cause`, if it is enabled (threads.cpp). */
void RaiseIntc(u32 cause);
/* INTC_STAT: the causes raised (a frame's vertical blanks, RaiseIntc's), and
   clearing those written as 1 (threads.cpp). */
/* The calling guest thread waits for the next vertical blank: what a loop that
   polls INTC_STAT for it does, without the polls. The time that passes, the
   interrupts delivered meanwhile and who may run are the loop's (a scripted
   run counts the same); in real time the EE sleeps. Not from an interrupt. */
void WaitForBlank(lifted::Context& c);
/* One thread: a port whose game has no thread left but its own, and calls
   the handlers of its interrupts itself, where it waits. While it is on, a
   vertical blank and a DMA transfer's end interrupt nothing: they are kept,
   for the port to take (TakeBlank, TakeDmaEnd) and call what they are for,
   and a loop head only lets the time pass and the host do its part of a
   frame. Turned off - by the port, or by the host when the program makes a
   thread or a packet from the IOP comes - the interrupts are as ever, those
   kept delivered first; it does not come on again. */
void SetOneThread(bool on, const char* why);
bool OneThread();
bool TakeBlank();
bool TakeDmaEnd(u32 channel);
/* What to do at a loop head with many blanks kept (over kKeptBlanks): a loop
   that waits where the port has no word (its address is given). */
void SetOneThreadLost(void (*lost)(lifted::Context& c, u32 address));
u32 IntcStat();
void ClearIntcStat(u32 bits);
/* Sound (audio.cpp): opened with --audio; the SPU2 hands it 16-bit stereo
   frames at 48 kHz. False: no device yet; one that comes later is taken. */
bool OpenAudio();
/* Stops the sound and finishes the WAV recording (--audio-wav), before the
   process ends. */
void CloseAudio();
/* The pad's report held as it last was (true), the presses made meanwhile
   shown at the next report not held: for a game whose menus run only in
   some of the frames that read the pad (a high frame rate's frames between
   its steps), so no press falls in a frame they never see. */
void SetPadHold(bool hold);
/* ...and/or recorded to a WAV file (--audio-wav). */
bool OpenWavDump(const std::string& path);
void AudioFrames(const short* frames, unsigned count);
/* AudioFrames in two (music.h's MixTaken): the host's sound taken for
   `count` frames, then the game's frames given out with it - the second
   possibly on another thread (iop_libs.cpp's sound worker). */
struct MixTaken;
MixTaken AudioTake(unsigned count, bool for_mixer = false);
void AudioFramesTaken(const short* frames, unsigned count, const MixTaken& taken);
/* The port's own mixer's frames (mixer.h: stereo, 1.0 full, the host's sound
   already in them), given out. */
void AudioFramesMixed(const float* frames, unsigned count);
/* Whether the SPU2's output goes anywhere (a device or --audio-wav). */
bool AudioActive();
/* What the ring holds beyond its target dropped (faded in from where it
   resumes): a run leaving virtual time (--real-time-from) made the sound of
   its virtual frames faster than the device played it - the ring full, the
   sound 0.7 s behind the picture and samples dropped for a minute. */
void AudioResync();
/* The master volume, 0 to 100 percent (the PC settings panel's AUDIO): the
   device's output scaled by it, squared (half way sounds half as loud) - not
   --audio-wav's recording. Kept as the "master_volume" setting (50 at first). */
int AudioVolume();
void SetAudioVolume(int percent);

}  // namespace ps2host

#endif  /* PS2HOST_RUN_H */
