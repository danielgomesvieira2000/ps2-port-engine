# A build without the console's parts

`PS2HOST_NATIVE_ONLY` (CMake, off unless asked for; `port.py build --native-only`, which builds in
`build/port/cmake-native`) leaves out of the program what a wholly native port no longer runs. It is not compiled at all.
The ordinary build has both ways and stays the one to test with: its recorded runs hold a port to the original.

| Left out | Files | What stands there instead |
|---|---|---|
| The second processor, its libraries and servers | `iop_vm`, `iop_libs`, `iop_inet`, `iop`, `cdvd`, `fileio`, `loadfile`, `iopheap`, `mcserv` | `without_iop.cpp`: nothing waits, nothing comes |
| The sound chip | `spu2`, `sound_check` | the port's own mixer |
| The film decoder | `ipu` | the port's own films |
| The vector units and what feeds them | `vu`, `vu_native`, `vif`, the translated microprograms | draws of the port's own (`scene_2d.h`, `scene_own.h`) |
| The graphics chip: packets, its memory, drawing by the processor | `gs`, `gs_draw`, `gs_blend`, the packet half of `gs_thread` | `gs_state.cpp`: the state that native draws carry, and which picture is shown |

| The renderer's way of drawing by the chip's rules, and the chip's memory on the GPU | `gpu/src/gs_draws.cpp`, `gpu/src/gs_memory.cpp`, their shaders and pipelines | the own renderer (`scene_renderer.cpp`), which draws all there is |

## The translated code

A port that has functions in readable form (`decomp.py`) installs them over the translated ones, and the translated form of
those never runs again. With `"native_only_without_replaced": true` in `game.json` this build leaves them out: `port.py`
writes the generated folder and the translated sources a second time (`build/port/generated_native`), without the functions
of `decomp_verified.cpp`; their places in the dispatch tables are empty until the port installs its own. What the port
installs must be the whole list, so there is no way back in such a build (a switch that asks for the translated form ends
the program and says so). The port's CMakeLists takes the translated sources from `PS2_TRANSLATED_DIR` when it is set. A
function of the port's that calls a translated one directly (`F_...`) which is left out does not link.

## Sound

- In native play nothing is written to the SPU2's registers and nothing read back, so there is no store of them either:
  `mixer::Native()` is always true, and the driver's libsd calls are empty.
- `sound_clock.cpp` is in both builds: the sound worker, the 240 Hz ticks and the count of the samples due. With the IOP
  in the build its loop (`iop::Run`) calls the ticks and the mixing between its own steps; without it
  `sound_clock::Run` is the loop, in the same order.
- The controllers' server (`dbc.cpp`) and a port's own (`RegisterRpcServer`) stay, called where the game asks
  (`BoundRpcServer`, `AnswerRpc`, `rpc_servers.cpp`).

## Drawing

- `gs::Gs` is a small class here: native draws in (`Native`), the picture shown out (`Picture`, `Displayed`). There are
  no 4 MB of local memory: the renderer's images are all there is (`gpu_bridge.cpp`, the short `Use` and `Drew`). A new
  image is empty; a change of resolution starts them all anew.
- The renderer's class is in three files (`gpu/src/gs_renderer_class.h`): pictures, passes, textures and effects
  (`gs_renderer.cpp`), and the two left out here. Of `GsRenderer`'s calls those that only they answer are not there
  either, so what asks for one does not compile. A first start prepares the own renderer's pipelines alone.
- What the own renderer does not take is not drawn: `a draw the own renderer does not take, left out` in the log, with
  its state. A pipeline of its that cannot be made: what it would draw is missing, the rest is there. One that cannot
  start: no renderer.
- A draw whose texture is not an image the port gave is not drawn. The log says so once ("a draw without an image").
- `scene::DirectWords` and `OwnWords` draw what carries a number of the port's and leave out the rest, said once.
- DMA: a transfer to VIF1 or the GIF is the port's (`SetDmaTaker`) or nobody's. One that nobody takes is followed to its
  end and dropped (a program waits for where it ended); the log counts them: `transfers dropped: none` is what a port
  that draws everything itself shows.
- The picture lies in a renderer's image only, so there has to be a renderer: Vulkan, then Direct3D 11, then Direct3D 11
  on the processor (`SetD3D11OnProcessor`: slow, the player is told once). With none of them the player is told and
  the program ends with 71 (`kPlayerTold`), without a crash report. `PS2HOST_TEST_NO_CARD=vulkan,d3d11,processor`
  leaves those out, for a test.
- A capture (F12) has the pictures, the passes and the log; no `replay.bin`, which is the chip's.

## What the port must do

Files, streams, films, the sound driver, the memory card, every draw. One that runs a module of its game's
(`iop::RunModule`) or a microprogram does not link in this build. What a run asks for of the parts left out
(`native_sound=0`, `PS2HOST_SOUND_NATIVE=0` or `=check`, `--gs-replay`, `--vu-record` ...) is said in the log and passed over, or not known.

The host's tests of the left out parts are left out too.
