---
paths:
  - "**/*.hip"
  - "include/DemandLoading/**"
  - "include/ShaderUtil/**"
---
# HIP device code and device headers

Read `AGENTS.md` "Sampling and capability support" first. The device headers of
`include/DemandLoading/` and `include/ShaderUtil/` are a contract with the client: Arnold compiles
them into its shaders, and its OptiX build compiles the headers that it shares with OptiX. A change
here can break a client that this repository does not build.

## Hard rules

- **No `printf`, no hostcall and no device `malloc`** in a header or a kernel of a default path. A
  hostcall adds the hidden hostcall buffer and its host listener to every kernel that includes it,
  which costs seconds at teardown in a client.
- **No static LDS (`__shared__`) in a header that a client includes.** A ray tracing client can
  use LDS from address 0 for its own stack.
- **No exceptions, RTTI or virtual dispatch** in device code.
- **No fixed wave size.** Use `getWaveSize()` and the lane and mask helpers of the headers.
- A header that the hardware backend or the client includes compiles without the VMM headers, and
  the reverse (`tests/DeviceContextBlockHeaderAlone.cpp`, `tests/LoaderHeaderAlone.cpp`).
- A shared device layout (`Contracts.h`, `DeviceContext.h`, `DeviceContextBlock.h`,
  `VmmDeviceContext.h`, `TextureSampler.h`) changes only with an approved plan. Its
  `static_assert`s of size, alignment and offset change with it, and every host and device consumer
  is built again (`.claude/rules/public-api.instructions.md`).
- Each kernel that includes a header names it in the `DEPENDS` list of its `hip_add_executable`
  call. The VMM kernels of the library (`src/DemandLoading/vmm/VmmTextureLoaderKernels.hip`) are
  embedded into the DLL by `cmake/EmbedCodeObject.cmake`.

## Sampling semantics

- Keep the coordinate, address mode, LOD, gradient, mip filter, channel format and color space
  semantics, and the authored mip levels. Point, linear, cubic and anisotropic sampling changes
  need a numerical reference test.
- Keep strict sampling and the coarse preview apart. Do not replace a requested filter, mip chain
  or quality level without saying so.
- The hardware mip blend of gfx1201 is not linear. A comparison with the native texture unit must
  allow for it (`.claude/rules/tests.instructions.md` "Counts": the two known VMM failures).
- A lookup that finds a texture not resident records a request. Keep the request list bounded
  and the overflow explicit (the hardware backend sets `requestOverflow`).

## Register pressure and code objects

After a kernel or device header change, compare the code-object notes before and after. The `.co`
files are in the build folder (`HIP_CODE_OBJECT` property of each `hip_add_executable` target).
Use `llvm-readelf --notes` of the selected SDK (`$HIP_PATH/lib/llvm/bin`). Report per kernel and
architecture: `.vgpr_count`, `.sgpr_count`, `.vgpr_spill_count`, `.sgpr_spill_count`,
`.private_segment_fixed_size` (scratch) and `.group_segment_fixed_size` (LDS). A new spill, more
scratch or any LDS needs a reason. Static counts are not GPU throughput.

## Debugging

- Windows has no `rocgdb` and no GPU core dump: write values into a device buffer and read them
  back.
- Reproduce a failure with the smallest test before a change. GPU runs follow
  `.claude/rules/tests.instructions.md` "GPU runs".
