# Decompiled functions: source a person wrote, checked at the calling convention

Lifted code (METHODOLOGY.md, `lifted`) is complete and verified, but it is the
machine code restated: `c.r[2] = c.r[4] + 5`. Derived code is readable but
covers only what symbolic derivation can finish, with placeholder names. A
port that is to be maintained as source - its features written against the
game's own logic, not its registers - needs the game's functions as a
programmer would have written them: named, typed, structured. This is that
tier, and the path from a recompiled port to a decompiled one, one function at
a time, with the game running throughout.

## The shape of a decompiled function

A game keeps its sources in `games/<name>/decomp/*.cpp` (one file per original
source file, as far as that is known), written against `ps2rt/decomp.h`:

* **Data stays in guest memory** at its PS2 addresses, where the rest of the
  game - lifted, overridden, decompiled - expects it. A struct is a *view*: an
  address with an accessor per field (`Field<T>`, an lvalue in guest memory).
* **Calls go through the dispatch** by guest address (`Invoke`, `Invoke64`,
  `InvokeFloat`, `InvokeVariadic` for printf's family), so an override, a
  lifted function and a decompiled one all answer a call alike. (`Invoke`, not
  `Call`: `lifted::Call` is found first for a Context by argument-dependent
  lookup.)
* **Floats are the EE's** (`Float`: its bit pattern, the EE FPU's arithmetic -
  no infinities, rounding toward zero).
* **A local whose address is passed on** lives in a `Frame` - the stack frame
  the original allocated - so callees run on the stack pointer they had.
* **A loop that waits** on something another thread changes calls `LoopTick`,
  where the lifted form's loop head ticked.

Each function ends in its entry and a registration:

```cpp
void D_00138F50(lifted::Context& c) {
    Entry e(c);
    sound_bank::Step(c);
}
DECOMP(0x00138F50, D_00138F50, "SoundBank_Step", void)
```

The last argument says what it returns - `void`, `int` ($v0's low word),
`int64`, `float` ($f0) or `pair` ($v0 and $v1) - which is what is compared.

**Overlays that share addresses.** Two overlays loaded at the same place have
functions at the same addresses. Their entries (`D_XXXXXXXX`) then have one
name: declare the second one's `static void D_XXXXXXXX(lifted::Context& c);`
ahead of it, or the port does not link. And what installs them must look them
up by overlay AND address, never by address alone (File #2's
port/decomp_overlay.h gives every entry its overlay's name).

## What "decompiled" means: two checks

`engine/tools/decomp.py --game games/<name>` checks every function, and only
one that passes both counts:

1. **Against the original machine code**, in the interpreter, on the cases
   the lifted form is verified on (liftverify's plan), the callees being the
   original code.
2. **Against the plain lifted form**, natively, on 50,000 cases (5 s at most
   per function), the callees being stubs whose results depend on their
   target, their place in the sequence and the arguments they read.

Both compare at the calling convention, not the register file: the declared
result, $sp, $gp, $ra, the callee-saved registers whole and $f20-$f31, every
byte written outside the function's own frame, and the calls made in order
with their arguments. What no caller can read - $v1 after a void function, a
dead temporary left in $a2 at a call taking one argument - is not compared,
since a person's source does not reproduce it.

What the native check does to be worth its 50,000 cases, each learnt from a
function that passed when it should not have:

* **Arguments by what the callee reads.** A callee's stub reads the arguments
  `calls.live_parameters` says it reads; a call that passes fewer (not being
  variadic) is a difference. A callee the analysis says reads all eight
  integer arguments - what it says of one that calls through a pointer or
  makes a syscall - is compared on the arguments the call passes, and the
  interpreter's check, with the real callee, tests the claim.
* **What a call leaves behind** (`ps2decomp/callfacts.py`). The convention says
  a call destroys the temporaries; the compiler kept values in them across
  calls to functions it had seen not to touch them, and a check that took the
  convention at its word passed source that was wrong. Three facts per
  function, found from the machine code (kept in
  `build/decomp_call_facts.json`), decide what a stand-in does:
  * *kept*: the registers it never writes stay as they were - `$v1` set to 1
    before a call and compared after it. And an argument register read after
    such a call is an argument: File #2's icon routine reads x, y and the
    brightness only after its first call, so a caller that did not pass them
    was "right", and the inventory had no icons.
  * *relied*: the kept registers some caller reads after it are compared at
    the function's end too.
  * *wide*: a result of 64 bits (a double from the float library) comes back
    as 64 bits, so an `Invoke` where `Invoke64` is needed differs: the virus
    percentage was printed from half a double.

  These found 50 installed functions wrong or unproved of 3,028 (2026-12-22; all corrected since), most of them
  creatures and partners asking for a route without saying from where.
* **Results nobody declared.** For a `void` function the checks compare no
  result, so one that really returns something passes, and its callers in the
  port read whatever its last call left in `$v0`. Its callers' checks cannot
  see it either: their stand-in callees always return something proper.
  `python engine/tools/decomp_results.py --game games/<name>` asks the callers
  instead: it lists every `void` entry whose `$v0` or `$f0` some caller reads,
  by direct calls, results passed down through returns and tail calls, and
  calls through tables, over the executable and all overlays (`--sources` for
  drafts). It reads all of a caller: the cases of its jump tables and its cold
  blocks (`chunks` in the database), code the database has in no function, and
  past a call that leaves the register alone. It exits with 1 when it finds
  any. Run it before installing a batch. It found two item menu steps, reached
  only through a table, whose "finished" was lost; a third was missed until it
  read the chunks, as the call was in a jump table's case. Pointers from
  objects or parameters are not resolved (`--verbose` counts them, and lists
  what rests on a call that may lead to several overlays), so an empty list is
  not a proof.
* **Branches the cases never take.** 50,000 cases of hashed memory compare only
  what they reach: a menu that asks for a depth of 2, a screen of 7 and a button
  at once passes with anything written there.
  `python engine/tools/decomp_cover.py --game games/<name>` (`--file`, `--only`;
  `--sources <drafts> --out <directory>` for drafts) says what those cases reach
  of each function and steers to the rest. It compiles the lifted form - the
  original's control flow, not the source's - with each side of its branches, its
  calls and its jump table targets counted, runs the native check's own cases
  unchanged, and then changes what a case that came to a branch had read by then
  (bytes of memory, arguments, what a call returns or writes: to the other operand
  of a comparison, a constant of the function's, a bit of one) until the other side
  is reached or the budget ends. The decompiled form is compared on every steered
  case, with the bytes behind the pointers into the function's own frame that it
  hands to a callee, and a difference is made as small as it goes. (Which bytes a
  callee reads is found from its code; of a list only the first entry's. The usual
  check compares the pointer alone: a drawing file wants the cover, or a wrong
  coordinate in a sprite built in the frame passes.) A difference is
  a question, not a verdict: the case may be nothing the game ever has there (those
  with structures on top of each other, or a callee writing what it never does, are
  marked); a branch never reached is one too, as some are contradictions the
  compiler left. For `void` functions `$v0` and `$f0` are listed as notes
  (decomp_results.py says which are read). Outcomes are kept a source file at a
  time in the game's build directory (`decomp_cover/`) until something they rest on
  changes. It decides nothing about what the port installs, and exits with 1 when
  anything differed. Run it before installing a batch.
* **Results as functions give them**: a word, sign-extended - an `int` tested
  whole (`bgtz $v0`) reads as its low word.
* **The function's jump tables as the image has them.** Hashed memory sent
  the lifted form's `jr` anywhere.
* **Its constants.** Two of six cases read memory, and take callees' results,
  from the values the function compares with (slti, sltiu, andi, li - each one
  off either side): random words never equal a state of 1 or a slot of 14.
  File #2's sound bank loader with a slot compared one past its end first
  differed at case 19,553 - hence the 50,000.
* **A case the lifted form does not finish** (its loop budget, a fault) is set
  aside; one where it finishes and the decompiled form does not is a
  difference. A function with fewer than 200 compared cases is run again
  alone with a loop budget 64 times as long (4000 iterations a case at
  first): long loops by design, such as File #2's save packing (128 things of
  4 parts), finished none of their cases in the first budget and were
  "untestable natively"; they compare on 1,000-2,000 cases now, and the verdict
  says `loop budget x64`. Still fewer than 200 is "untestable natively".

**Loop ticks.** A `--virtual-time` run's clock advances as loops spend their
budget (`Tick` at the lifted form's loop heads), so a function that ticks
less shifts every event after it: File #2's sound loader and stream update,
right in every other way, changed a scripted run's sound until they ticked
(`LoopTick`) where the lifted form does. The native check counts the cases
whose ticks differ and reports them with the verdict - not a difference a
caller sees, and nothing in real time, but a recorded run will not repeat
exactly until they match or it is recorded again.

It compares with the form the port ships (`src/lifted`: structured where
that verified), so what it says of ticks is what a run of the game sees. A
function with a jump table ticks like any other: at its loops' heads, and at
an indirect jump only when it goes backward (a loop closed by the jump
itself) - `if (backward) LoopTick(c, target)` in source. (Until 2026-12-18
the lifted form ticked before every instruction of such a function, each
being a possible target, which no source could match.)

**Overlays.** An overlay's functions are checked with its own directory
(`--game games/<name>/overlays/<overlay>`, sources in its `decomp/`), its
callees in the executable analysed with it; a function's chunks count in its
size and their jump tables come from the image too. `--emit` keeps each
part's list and writes one file for the port with each function's overlay,
installed there with `OverrideInOverlay`.

`--emit` writes `build/port/generated/decomp_verified.cpp`, the list a port
installs: only those functions replace their lifted forms. A port installs
them before its own overrides, so its hooks keep their addresses.

**Callees stood in for.** A function whose original the interpreter cannot
run with its real callees - a callee searches a route, waits on the DMA, plays
a movie - is checked again with them stood in for (`CalleeStandIn`): only the
function's own machine code runs, and each call (or jump out of it) is
answered as the native check's stubs answer, from the call's target, its place
in the sequence, the arguments its callee reads and the case's seed: hashed
registers where a callee may change them, a result from zero, small counts,
the function's constants or a pointer into scratch. The calls themselves are
compared - target and arguments read, in order - with the decompiled form's,
whose calls the same stand-in answers. A stood-in callee writes no memory, so
the globals the function reads (fixed addresses it loads, or builds with
lui/addiu) are given words of each case's own, the same for both forms: a
movie function that tests the player a callee creates is run both ways.
Twelve seeds per input, as these runs are cheap. Verdicts say
`[callees stood in for]`; each callee is checked on its own. On File #2's
movie player this took 35 of 35 functions from 17 (the rest untestable after
minutes each), and a call given the wrong file name (`PS2title2` for
`PS2title1`) was caught by this check, not only the native one.

`--native-only` runs just the second check: with `--cases 3000` it goes over a
whole game in some fifteen minutes, to see what an edit to the check finds. It
verifies nothing.

**What is kept between runs.** `--emit` checks each file in a process of its
own (`--jobs` at a time) and keeps its outcome under a key of the file's code
(comments and blank lines left out, so editing notes re-checks nothing), the
forms it is compared with, the headers, the image, the database, the case
count and `CHECK_VERSION` - not the tools' own bytes. A header in a folder named `structs`
(`decomp/include/<game>/structs/`) is part of the key of the files that include it
only; every other header of `decomp/include` of all of them. Change `CHECK_VERSION`
with any edit that can change an outcome, or run `--recheck`. Separately, a
function found untestable keeps that verdict under its machine code, the image
and `CHECK_VERSION` (`build/decomp_cache/untestable/`): it is learnt from the
original alone, and it is the dearest thing to find out, so it is paid once,
not each time its file is checked again. Long emits are best run as processes
of their own with their output in a file (two runs from a session's background
shell ended without a word).

**Inputs of the game's own making.** Some functions no random input fits: one
that walks a list to its -1 never ends on words nobody made. A game (an
overlay) can say in `decomp/check_inputs.py` what such a function is given:
the arguments and the bytes laid over the case's random memory, nothing else.
The original and the decompiled form run on them, with the real callees, and
are compared as in every other case; the verdict then says
`[inputs of its own]`. It is the weaker check of the two: it covers only the
shapes of input someone thought of, so it is for functions that have no other.

**Tables a function walks.** The native check has the same trouble with a
function that walks a fixed table to its end mark: on hashed memory its lifted
form never ends ("untestable natively"). `decomp/interpreter.json` can name the
table - `"tables": [{"function": "0x..", "address": "0x..", "size": "0x..",
"why": ".."}]` - and the check's memory then holds the image's words there, as it
holds the jump tables. The arguments and all other memory stay random.

## Code that ran on VU0

A game's matrix library is often VU0 macro code (COP2). As source it is
written with `ps2rt/vu_vec.h`: vectors with `+ - *`, `Dot`, `Cross`,
`ReciprocalSqrt`, matrices of four rows, compiled to SSE or NEON, with VU0's
results bit for bit. A function's arithmetic goes in a block with a `vu::Mode`
in it, and what it computes is stored (or read with `number()`, `bits()`)
before the block ends. Things that went wrong while it was written:

* A sum's order is the original's: `m0 * x + m1 * y + m2 * z` is
  MULA, MADDA, MADD; three colours added in another order differ.
* `0 + v` is `Copied(v)` (-0 becomes 0) and `0 - v` is `Negated(v)`: MSVC
  folds `_mm_add_ps` with a zero away.
* clang may compute before the rounding mode is set when an operand is already
  in a register; making a `Vec` from `Bits` holds it back (`Ordered`).
* An angle that the original passes on with `mov.s` goes through
  `generated::FloatMove`.
* A register one function leaves and another stores (`LeaveW`) is not
  something the check compares. Look for a lane read before it is written.

The native check starts with VF0 as the hardware has it (0, 0, 0, 1) and the
other VF registers random. It runs with the host's rounding, as the
interpreter does; the port runs with VU0's. So such a library also wants a
check compiled as the port is: File #2's is
`games/re_outbreak2/tests/vu0_native/check.py` (real memory, real callees,
VU0's special patterns, and calls captured in play).

## Its limits, said plainly

* It is behavioural evidence on the inputs tried, as every check here is
  (METHODOLOGY.md) - stronger than the structured forms get, weaker than a
  byte match.
* The original compiler may be obtainable after all: the stamp
  `MW MIPS C Compiler (2.4.1.01)` is in Burnout 3 too, which another project
  byte-matches with MWCC 3.0.1 - the stamp names the C front end inside the
  3.0.x packages - and decomp.me hosts the `mwcps2` 2.3-3.0.1 builds. A
  byte-matching check over this one would then be possible
  (`engine/tools/matchdiff.py`), for source written as plain C with real
  structs.
* Views over guest memory, not C structs over a host pointer: the checks run
  against interpreter memory and hashed memory, which no host pointer can
  reach. Moving to real structs (as a byte-matching decompilation would have)
  is a later step that needs the checks to give the code a host buffer.
