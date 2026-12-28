---
paths:
  - "CMakeLists.txt"
  - "**/CMakeLists.txt"
  - "cmake/**"
  - "vcpkg.json"
  - "scripts/**"
  - ".gitignore"
---
# CMake, the HIP SDK and dependencies

Read `AGENTS.md` "Cross-platform build rules" and `BUILD.md` first.

| File | Owns |
|---|---|
| `CMakeLists.txt` | the options, the HIP SDK and runtime DLLs, `hip_demand_texture`, `TEXTURE_LOADER_SOURCES` and `TEXTURE_LOADER_HEADERS`, the embedded VMM kernels, the install |
| `cmake/FindHIP.cmake` | `hip_add_executable`: device code compiled with `hipcc --genco` into a `.co` per target, one `--offload-arch` per entry of `HIP_ARCHITECTURES` |
| `cmake/EmbedCodeObject.cmake` | the VMM kernels code object as a source file inside the library |
| `cmake/VcpkgBootstrap.cmake`, `vcpkg.json` | vcpkg manifest mode and its pinned `builtin-baseline` |
| `cmake/Mempulse.cmake` | the `external/mempulse` dependency |
| `tests/CMakeLists.txt`, `examples/CMakeLists.txt` | the test and example targets and their kernels |

## Rules

- The SDK comes from `HIP_PATH`. Use the compiler, device libraries and runtime of that SDK only.
  Do not mix the runtime DLLs of two SDKs. A different SDK, compiler, triplet or dependency
  provider needs a new build folder.
- On Windows the build copies the HIP runtime (`amdhip64_*.dll`) and the matching COMGR DLL from
  `HIP_PATH/bin` next to the library, the tests and the examples, and installs them. Keep that:
  Windows searches `System32` before `PATH`.
- A new library source goes into `TEXTURE_LOADER_SOURCES` (a header into
  `TEXTURE_LOADER_HEADERS`). No globs.
- A kernel names each header that it includes in the `DEPENDS` list of its `hip_add_executable`
  call.
- `.gitignore` ignores `*.cmake`, `*.co`, `*.dll` and `build/`. A new CMake script needs an
  exception line (`!cmake/<name>.cmake`) or it is not committed.
- Every dependency is in `vcpkg.json` (pinned by `builtin-baseline`) and in the existing CMake
  configuration. `USE_VCPKG=OFF` and the `add_subdirectory` embedding (vcpkg off by default) keep
  working.
- `USE_OIIO`, `BUILD_TESTS` and `BUILD_EXAMPLES` default to `OFF`. Keep Visual Studio 2022
  (multi-config) and single-config generators working, and position-independent code on Linux.
- No workstation path in a CMake file, a script or a portable default (`AGENTS.md`).
- C++17.

## Verify

- Configure a new build folder and build the affected targets, with the exit code kept
  (`verification-loop`).
- A change of options or dependencies builds the default and the changed configuration
  (`USE_OIIO=ON`, `BUILD_EXAMPLES=ON`) and runs `vcpkg_bootstrap_config`.
- Say on which platform each build ran. Linux is a required target; without a Linux build, say
  "not verified on Linux" (`AGENTS.md`: a Windows result does not show Linux support).
