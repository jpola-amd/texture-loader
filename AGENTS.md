# Agent guide

## Project purpose

This project provides demand-loaded textures and GPU sampling for client renderers through ROCm/HIP.
Arnold Renderer is the main client.
NVIDIA OptiX Demand Loading is the behavioral reference, not a runtime dependency.
Windows and Linux are required target platforms.
A Windows-first milestone does not establish Linux support.

The current implementation includes whole-texture loading and whole-mip storage.
Sparse-tile support is not an implied requirement.
The proposed API and the current implementation are separate.

## Start here

1. Read the relevant public headers and implementation before you change behavior.
2. Read the corresponding tests.
3. Read [README.md](README.md) for the project overview.
4. Read [BUILD.md](BUILD.md) for dependencies and build procedures.

Use [simple english](.github/skills/simple-english/SKILL.md) to communicate.

Treat drafts and reviews as design evidence, not proof of implemented behavior.
Do not treat historical line numbers, SDK results, or missing documents as current evidence.
If the task requires an unresolved contract decision, ask the user before the dependent change.
Do not start the full review backlog unless the user requests it.

## Local references

These paths describe the current Windows workstation.
They are not portable build defaults or required directory names.

| Reference | Local path | Purpose |
| --- | --- | --- |
| OptiX Demand Loading | `D:\optix-toolkit\DemandLoading` | Request processing, residency, image sources, and sampling behavior |
| ROCm/HIP SDK | `D:\opt\rocm\therock-dist-windows-gfx120X-all-10.0.0` | HIP headers, libraries, runtime, compiler, and device libraries |
| LLVM toolchain | `D:\opt\rocm\therock-dist-windows-gfx120X-all-10.0.0\lib\llvm` | Compiler tools and device-code inspection |
| Arnold source | `D:\autodesk\arnold-core\core\src` | Renderer integration requirements |

- Keep external checkouts read-only unless the user explicitly requests changes there.
- Do not copy proprietary Arnold source into this repository.
- For OptiX comparisons, inspect the relevant local implementation rather than assume CUDA and HIP equivalence.
- Record deliberate differences from the reference behavior.
- For Arnold integration, inspect the relevant texture adapter, render loop, image source, and shader call sites.
- Verify device ownership, stream ownership, external launch boundaries, callback lifetime, and shutdown order.
- Do not infer successful Arnold integration from source inspection alone.
- On other machines, locate equivalent dependencies through explicit configuration.
- Keep workstation paths out of source code and portable build defaults.

## Repository map

| Area | Location |
| --- | --- |
| Public host API and contracts | [include/DemandLoading](include/DemandLoading), especially [Contracts.h](include/DemandLoading/Contracts.h) |
| Host implementation and resource management | [src/DemandLoading](src/DemandLoading) |
| Device sampling | [TextureSampling.h](include/DemandLoading/TextureSampling.h) |
| Image sources and metadata | [include/ImageSource](include/ImageSource) and [src/ImageSource](src/ImageSource) |
| Build and HIP discovery | [CMakeLists.txt](CMakeLists.txt) and [cmake](cmake) |
| Regression tests and device kernels | [tests](tests) |
| Example clients | [examples](examples) |
| Historical design material | [docs/ideas](docs/ideas) |
| Agents, skills and folder rules | [.claude](.claude) |

## Agent workflow

- For a change of standard size or larger, use the gated skills in [.claude/skills](.claude/skills):
  `orch-add-feature`, `orch-fix-defect` and `orch-change-feature`.
  They share [orch-pipeline](.claude/skills/orch-pipeline/SKILL.md), which has the size classifier, the risk table and the two gates.
- Gate 1 is the user's approval of the plan. Gate 2 is the user's approval of the merge into `develop`.
- The files in [.claude/rules](.claude/rules) load for the paths that they name.
  They add the rules of an area: tests and GPU runs, device code, public headers, requests and threads, lifetime, image sources and CMake.
- Use `verification-loop` before Gate 2, and use `texture-loader-perf` for performance claims.

## Implementation rules

### Contracts and renderer behavior

- Preserve public behavior unless the selected task explicitly changes its contract.
- For an approved API replacement, migrate the affected callers, tests, examples, and documentation together.
- Do not freeze a legacy API merely because existing code uses it.
- Keep host ABI requirements separate from the device schema.
- Verify sizes, alignment, field offsets, and version rules for shared structures.
- Rebuild affected host and device consumers after a shared-layout change.
- Keep renderer launches under caller control unless the approved contract explicitly transfers ownership.
- Keep registration, request completion, residency, and sampling qualification distinct.
- Never report a completed ticket as proof that every requested texture became resident.

### Requests, memory, and concurrency

- Trace changes through request emission, readback, loading, upload, publication, sampling, and resource retirement.
- Preserve bounded request capacity and explicit overflow behavior.
- Keep stale requests and stale handles from accessing replacement resources.
- Publish device-visible state only after the required uploads and synchronization complete.
- Retain resources until all GPU consumers and host tasks release them.
- Preserve shared-image ownership across sampler variants, refresh, unload, and eviction.
- Account for pending allocations, resident resources, and resources that remain allocated after cleanup errors.
- Keep texel-payload statistics separate from physical memory measurements and budget guarantees.
- Report primary errors and cleanup errors through the existing status and logging mechanisms.
- Do not remove synchronization without a demonstrated replacement for its lifetime and ordering guarantees.

### Sampling and capability support

- Preserve coordinate, address-mode, LOD, gradient, mip-filter, channel-format, and color-space semantics.
- Preserve authored mip levels under the selected image-source contract.
- Keep strict sampling and coarse preview behavior distinct.
- Use numerical reference tests for point, linear, cubic, and anisotropic sampling changes.
- Do not equate a successful HIP call or descriptor readback with correct pixels.
- Keep unsupported capabilities and allowed fallback behavior explicit.
- Do not silently replace a requested filter, mip chain, or quality level.
- Do not infer HIP support from an OptiX feature or an SDK directory name.
- Keep existing capability guards until the required runtime and numerical evidence supports their removal.

### Performance and code quality

- Measure the affected workload before and after an optimization.
- Record request volume, texture sizes, cache state, memory limits, and hardware with the results.
- Separate host processing time, transfer time, device sampling time, and synchronization costs.
- Do not present test duration or static instruction counts as GPU throughput.
- Use existing helpers before you add another allocator, scheduler, error wrapper, or sampling implementation.
- Preserve C++17 support and the style in [.clang-format](.clang-format).
- Keep changes limited to the requested behavior and directly related defects.
- Preserve unrelated worktree changes.
- Update directly affected documentation.

## Cross-platform build rules

The project uses CMake and C++17.
Host code uses the platform compiler.
[FindHIP.cmake](cmake/FindHIP.cmake) compiles device kernels with `hipcc --genco` into `.co` modules.
The HIP Module API loads these modules.

- Preserve the separate host and device build paths, including Visual Studio support.
- Select the SDK through `HIP_PATH`.
- Use compiler tools and device libraries from the selected SDK.
- Do not mix runtime libraries from unrelated SDK installations.
- On Windows, preserve application-local deployment of the matching HIP and COMGR DLLs and required SDK support DLLs.
- On Linux, preserve position-independent code and installed library discovery.
- Keep compiler flags, library names, exports, and shell commands valid for each platform.
- Keep dependencies in [vcpkg.json](vcpkg.json) and the existing CMake configuration.
- Use a fresh build directory after a compiler, SDK, triplet, or dependency-provider change.

Standalone builds use vcpkg by default.
`USE_OIIO`, `BUILD_TESTS`, and `BUILD_EXAMPLES` default to `OFF`.
`USE_VCPKG=OFF` selects system or manually supplied dependencies.
The first dependency restore can require network access.

### Build examples

Run these commands from the repository root.
Replace `<gfx-target>` with the required GPU architecture before configuration.
Use the actual device target rather than infer it from the SDK directory name.
For image-source changes, add `-DUSE_OIIO=ON` and cover the stb-only configuration separately.
For example-client changes, add `-DBUILD_EXAMPLES=ON`.

Windows PowerShell:

```powershell
$env:HIP_PATH = "D:\opt\rocm\therock-dist-windows-gfx120X-all-10.0.0"
$env:PATH = "$env:HIP_PATH\bin;$env:PATH"
cmake -S . -B build\windows -G "Visual Studio 17 2022" -A x64 `
    -DBUILD_TESTS=ON -DHIP_ARCHITECTURES="<gfx-target>"
cmake --build build\windows --config Release --parallel
ctest --test-dir build\windows -C Release --output-on-failure
```

Linux shell:

```bash
export HIP_PATH=/opt/rocm
export PATH="$HIP_PATH/bin:$PATH"
cmake -S . -B build/linux-release -DCMAKE_BUILD_TYPE=Release \
    -DBUILD_TESTS=ON -DHIP_ARCHITECTURES="<gfx-target>"
cmake --build build/linux-release --parallel
ctest --test-dir build/linux-release --output-on-failure
```

The Linux SDK location is an example.
Visual Studio uses `--config Debug` and `-C Debug` for Debug builds and tests.
Single-configuration generators use a separate build directory with `CMAKE_BUILD_TYPE=Debug`.

## Validation and completion

The existing test targets are:

| Target | Coverage |
| --- | --- |
| `shared_contract_tests` | Host contract state and ABI without GPU initialization |
| `image_data_tests` | Host image data, reference sampling, and related contracts without GPU initialization |
| `texture_loader_tests` | Loader runtime and device sampling, including tests that require a HIP GPU |

Host-only tests still require their configured build and runtime dependencies.
[tests/CMakeLists.txt](tests/CMakeLists.txt) defines the authoritative target and test registration.

With a multi-configuration generator, add `-C Release` or `-C Debug` to each CTest command.

1. Add a regression test for changed behavior or a corrected defect.
2. Build the affected targets.
3. Inspect registered tests with `ctest --test-dir <build-dir> -N` before you select a filter.
4. Run the smallest relevant selection with `ctest --test-dir <build-dir> -R "<pattern>" --output-on-failure`.
5. Verify that the selection ran the intended tests.
6. For shared runtime, ABI, build, or sampling changes, expand coverage to the affected dependent targets.
7. For platform qualification, run the required Debug and Release coverage on Windows and Linux.
8. Record the commands, build configuration, GPU architecture, SDK, runtime, and driver for GPU results.

- Use `HIP_DEMAND_TEST_DEVICE` to select a nondefault test device.
- Do not count disabled, skipped, or unregistered tests as passing coverage.
- Report unavailable platforms or GPU capabilities as unverified, with the specific blocker.
- Do not weaken assertions or remove test registration to obtain a passing result.
- For documentation-only changes, verify paths, commands, and consistency without an unrelated build.
- Summarize the behavior change, validation results, and remaining qualification limits.
- Do not commit or push unless the user requests it or explicitly invokes a workflow that authorizes it.
