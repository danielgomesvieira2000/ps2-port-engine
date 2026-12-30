# gfx: the renderers' graphics API

`gpu/src/gfx.h` is what a renderer of `ps2gpu` asks of a GPU: device, images,
buffers, samplers, descriptor sets, pipelines, passes, draws, barriers, uploads,
read-backs, timestamps, and the frame's work handed over in a ring. No header of
a graphics API is included there, nor by what uses it.

| File | What it is |
|---|---|
| `gfx.h` | The interface: `gfx::Device`, `gfx::Commands`, `gfx::Caps`, and the descriptions |
| `gpu_shared.h` | What the sources share whatever the API: the device lost, the GPU's time and waits as counted |
| `gpu.cpp`, `gfx_vulkan.cpp`, `gpu_internal.h` | Vulkan: the device and its ring; objects and commands; the class |
| `gfx_d3d11.cpp`, `d3d11_gpu.cpp`, `d3d11_renderer.cpp` | Direct3D 11: the same, on the display's device |
| `gs_renderer.cpp`, `gs_draws.cpp`, `gs_memory.cpp`, `effects.cpp` | The users: the GS's renderer and the enhancements' passes |
| `scene_renderer.cpp`, `ps2gpu/scene.h` | The other user: a renderer in a game's own terms (things, meshes, materials), begun; it draws into the GS renderer's picture in turn with it |

## The shape of it

It is the renderer's needs written down, not a general library: every call has a
user. It is close to Vulkan, because that is the stricter of the two and the
nearest to Metal and the consoles; an API that needs less ignores what it is told.

- **Handles** are opaque pointers, made and destroyed by the `Device`. Nothing is
  counted or freed by itself: what the GPU may still use is destroyed in
  `AfterSubmit`.
- **States.** The renderer keeps the state of each image (`gfx::State`: sampled,
  storage, colour target, ...) and moves it with `Commands::Move`. Direct3D 11
  ignores this.
- **Sets.** A shader's resources come in descriptor sets of a layout. Small
  constants are pushed: 128 bytes at most.
- **Passes** have at most one RGBA8 colour and one depth-stencil, with what
  happens to each as the pass begins (`Load`) and ends (`Store`, `resolve`).
- **Pipelines** are triangles, both faces drawn, viewport and scissor set by the
  commands. Depth, stencil and vertex strides are set by the commands too, or made
  into the pipeline where the GPU cannot (`Caps::states_in_pipelines`).
- **Shaders** are SPIR-V 1.3. An implementation may have its own form of each:
  Direct3D 11 finds its HLSL by the SPIR-V's words.
- **The ring.** `Record` adds to the open command list; `Flush` hands it over
  without waiting (three at most under way), `Submit` waits for everything.
- **Instances.** A vertex buffer may be stepped an instance (`VertexBuffer::per_instance`)
  and a draw begin at any one: that is how a draw finds its own record in a buffer
  of a picture's. The shader's own instance number is not used: in Direct3D it
  begins at 0 whatever the draw says.
- **Threads.** One thread records and submits. Pipelines are made on any thread.

## Required and optional

Required is what Vulkan 1.1 and Direct3D 11 at feature level 11_0 both have:
compute shaders with storage images and buffers, copies, a D32S8 depth-stencil
that can be sampled, 128 bytes of pushed constants, one timestamp queue.
Everything else is asked for in `Caps`, and the renderer does without it:

| `Caps` | Without it |
|---|---|
| `dual_source`, `logic_op` | Blended in the shader, from a copy of the target |
| `bc` | Texture packs unpacked on the CPU |
| `cull_distance`, `clip_distance` | Meshes' guard band on the CPU |
| `samples` | No MSAA |
| `anisotropy` | Plain linear filtering |
| `load_none`, `store_none` | Depth loaded and stored though not used (tilers pay) |
| `states_in_pipelines` | (a need, not a gift: more pipelines) |
| `copies_host_memory` | (a need: `HostWrote` says what was written) |
| `clears_whole_images` | (a need: a partial clear is drawn) |

Dynamic rendering, render passes and framebuffers are the Vulkan implementation's
own business: the renderer describes the pass, and does not know which is used.

## What is not behind it: presenting

`Display` (`include/ps2gpu/display.h`) is the seam there, and was before this.
The two displays (`vulkan_display.cpp`, `d3d11_display.cpp`) share the window
(`window_display.cpp`) and little else, for good reasons: swapchain, pacing,
V-sync, variable refresh, full screen and the lost device are where the APIs
differ most. The renderer hands over an image and its state in the API's own terms
(`NativeImage`, `NativeState`). What the displays do twice and could do once on
gfx is the last picture's passes: the scaling, FXAA and SMAA. They need a pass
into a swapchain's image, which gfx does not have yet.

## Another implementation

Metal or a console: derive `gfx::Device` and `gfx::Commands`, a `Display`, and the
shaders' own form (SPIRV-Cross gives MSL as it gives HLSL). `CreateGsRenderer`
(`gpu.cpp`) picks the device by `Gpu::Api`. `ps2gpu_tests` and the recorded runs
say whether it draws the same.

## Known limits

- One Direct3D 11 device at a time: what its functions share is the process's (as
  it was in the layer this came from). A device made after another was let go
  starts with none of it (`ForgetDevice`: what a function keeps goes there too).
- On Direct3D 11 a compute shader's specialisation constants are left to their
  defaults.
- A pass's formats are fixed (RGBA8 and D32S8), and there is one colour target.
  A renderer with targets of its own will want them in `GraphicsDesc` and `Pass`.
- No indirect draws, no bindless images, no instances: nothing asks for them yet.
