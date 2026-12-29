# Build Instructions

Complete guide for building the HIP Demand Texture Loader on Windows and Linux.

The root [CMakeLists.txt](CMakeLists.txt) configures dependencies and the loader
library. Optional targets are defined in
[examples/CMakeLists.txt](examples/CMakeLists.txt) and
[tests/CMakeLists.txt](tests/CMakeLists.txt). Continue configuring from the
repository root; build commands, executable locations and top-level CTest
discovery are unchanged.

## Table of Contents

- [Prerequisites](#prerequisites)
- [Windows Build](#windows-build-visual-studio-2022)
- [Linux Build](#linux-build)
- [Examples](#examples)
- [HIP Module API](#hip-module-api)
- [GPU Architecture](#gpu-architecture-configuration)
- [Troubleshooting](#troubleshooting)

## Prerequisites

### All Platforms

- **ROCm/HIP**: an SDK with HIP texture anisotropy, 10.3.0a20261124 or newer. With an older runtime, HIP returns `hipErrorNotSupported` and textures fail to load
- **CMake**: Version 3.21+
- **Git** and internet access for the first dependency restore
- **C++17 Compiler**:
  - Windows: Visual Studio 2022
  - Linux: GCC 9+ or Clang 10+

### Automatic dependencies

CMake uses **vcpkg manifest mode by default** for standalone builds on Windows
and Linux. No separate clone, bootstrap, `vcpkg install`, or global
`vcpkg integrate install` step is needed.

| Dependency | Downloaded when |
|------------|-----------------|
| stb (image loading and example image writing) | Always |
| OpenImageIO and its transitive dependencies | `USE_OIIO=ON` |
| GoogleTest | `BUILD_TESTS=ON` |

`USE_OIIO` remains **OFF** by default. Enabling it adds EXR, TIFF and other
OpenImageIO formats; it does not remove stb. Unneeded OIIO tools, viewers,
Python bindings and optional codecs are not enabled by the manifest.

The `builtin-baseline` in [vcpkg.json](vcpkg.json) pins dependency versions
and the automatically downloaded vcpkg checkout. Checkouts are cached under
`external/vcpkg/<baseline>`; installed packages belong to each build directory
under `vcpkg_installed`. vcpkg's normal binary/download caches can be reused.
The first OIIO restore builds a substantial dependency tree and may take a while.

An existing vcpkg can be selected with the `VCPKG_ROOT` environment variable or
`CMAKE_TOOLCHAIN_FILE`. Its checkout is not modified by this project. To use
another compiler toolchain with vcpkg, pass `VCPKG_CHAINLOAD_TOOLCHAIN_FILE`.
Start a new build directory when changing toolchains, triplets, or dependency
providers. For offline builds, prepopulate vcpkg's download/binary caches and
provide an existing vcpkg checkout.

When updating `builtin-baseline`, configure a fresh build directory to select
the new pinned checkout as well as the new dependency versions.

ROCm/HIP, the GPU driver, and the host compiler are **not** installed by vcpkg.
Linux also needs the standard native build utilities (for example, on Debian/
Ubuntu: `build-essential git curl zip unzip tar pkg-config`).

Use `-DUSE_VCPKG=OFF` for system/custom packages or an embedding parent project.
When included via `add_subdirectory`, dependency management defaults to OFF;
the parent must select its toolchain before its own `project()` call.

### Supported GPUs

- RDNA2 (gfx1030): RX 6000 series
- RDNA3 (gfx1100): RX 7000 series
- CDNA2 (gfx90a): MI200 series
- Vega (gfx900/906): RX Vega, Radeon VII

## Windows Build (Visual Studio 2022)

### Method 1: Using vcpkg (Recommended)

Configure once and build either configuration with matching dependencies:

```powershell
$env:HIP_PATH = "C:\path\to\hip-sdk" # 10.3.0a20261124 or newer
$env:PATH = "$env:HIP_PATH\bin;$env:PATH"
cmake -B build\oiio -S . `
      -G "Visual Studio 17 2022" -A x64 `
      -DBUILD_EXAMPLES=ON `
      -DBUILD_TESTS=ON `
      -DUSE_OIIO=ON

cmake --build build\oiio --config Release --parallel
cmake --build build\oiio --config Debug --parallel
ctest --test-dir build\oiio -C Release --output-on-failure
ctest --test-dir build\oiio -C Debug --output-on-failure

# An example loads its kernels file from the current folder.
Push-Location build\oiio\Release
.\texture_loader_example.exe
Pop-Location
```

The standard `x64-windows` triplet provides both Release and Debug libraries.
CMake selects the correct imported libraries and `/MD` (Release) or `/MDd`
(Debug) CRT automatically. Do not point Debug at Release-only OIIO libraries or
use HART's release-only triplet: STL/CRT ABIs must match. vcpkg copies dependency
DLLs next to build-tree binaries.
The build also copies the HIP runtime (`amdhip64_<major>.dll` or `amdhip64.dll`)
and matching COMGR DLL from the configured `HIP_PATH/bin` next to the loader,
examples and tests. These two DLLs are also installed into `bin`. Application-local
copies take precedence over a different HIP runtime supplied by the graphics
driver in Windows `System32`; adding the SDK to `PATH` alone does not guarantee
that the intended runtime is loaded. Other SDK support files and third-party
dependencies still need to be available when deploying the installation.

### Method 2: Basic Build (stb_image only)

For basic image format support (PNG, JPEG, BMP, TGA, HDR):

```powershell
# 1. Set HIP_PATH
$env:HIP_PATH = "C:\path\to\hip-sdk"

# 2. Configure (stb is restored automatically; OIIO is not downloaded)
cmake -S . -B build -G "Visual Studio 17 2022" -A x64 -DBUILD_EXAMPLES=ON
cmake --build build --config Release
cmake --build build --config Debug

# 3. Run. An example loads its kernels file from the current folder.
Push-Location build\Release
.\texture_loader_example.exe
Pop-Location
```

### Custom HIP Path

If using a custom ROCm installation:

```powershell
cmake -S . -B build -G "Visual Studio 17 2022" -A x64 -DHIP_PATH="E:\Custom\Path\To\hip\win64"
```

### Building with Examples

Examples are disabled by default. To enable:

```powershell
cmake -S . -B build -G "Visual Studio 17 2022" -A x64 -DBUILD_EXAMPLES=ON
```

### Method 3: Custom OpenImageIO Build

Set `USE_VCPKG=OFF` for existing OpenImageIO installations. The sample script
sets this option and shows explicit dependency paths. Alternatively, pass
`CMAKE_PREFIX_PATH` containing your package installation prefixes. All libraries
must provide compatible Debug and Release configurations.

If you have OpenImageIO built from source or installed elsewhere:

1. Copy the example configuration script:
   ```powershell
   Copy-Item cmake_configure_vs17_oiio.cmd.example cmake_configure_vs17.cmd
   ```

2. Edit `cmake_configure_vs17.cmd` and update all `<PATH_TO_*>` placeholders with your actual installation paths

3. Run the configuration script:
   ```powershell
   .\cmake_configure_vs17.cmd
   cmake --build build --config Release
   ```

The example script includes:
- Detailed path configuration for OpenImageIO and all dependencies
- Multiple installation examples (vcpkg, custom builds, Conan)
- Complete troubleshooting guide
- Dependency overview

**Required Dependencies** (when building OIIO from source):
- Imath 3.1+
- OpenEXR 3.1+
- libtiff 4.0+
- libpng 1.6+
- libjpeg or libjpeg-turbo
- zlib 1.2+

## Linux Build

### Automatic vcpkg Build (Recommended)

```bash
# Install a supported ROCm SDK and host build utilities first.
export HIP_PATH=/opt/rocm
cmake -S . -B build/release -DCMAKE_BUILD_TYPE=Release \
      -DUSE_OIIO=ON -DBUILD_TESTS=ON -DBUILD_EXAMPLES=ON
cmake --build build/release --parallel
ctest --test-dir build/release --output-on-failure

cmake -S . -B build/debug -DCMAKE_BUILD_TYPE=Debug \
      -DUSE_OIIO=ON -DBUILD_TESTS=ON -DBUILD_EXAMPLES=ON
cmake --build build/debug --parallel
ctest --test-dir build/debug --output-on-failure
```

For stb-only builds, omit `-DUSE_OIIO=ON`; no OIIO dependency is restored.
The standard `x64-linux` triplet provides both dependency configurations and
position-independent static libraries suitable for the shared loader. Other
supported target triplets can be selected with `VCPKG_TARGET_TRIPLET`.

### Using System Packages Instead

```bash
sudo apt install libopenimageio-dev libstb-dev libgtest-dev
cmake -S . -B build/system -DCMAKE_BUILD_TYPE=Release \
      -DUSE_VCPKG=OFF -DUSE_OIIO=ON -DBUILD_TESTS=ON \
      -DSTB_INCLUDE_DIR=/usr/include/stb
cmake --build build/system --parallel
```

With vcpkg disabled, stb defaults to the bundled `external/stb` headers unless
overridden. Tests use an installed GTest package if available, otherwise the
existing FetchContent fallback downloads GoogleTest.

## Examples

`BUILD_EXAMPLES=ON` builds the example programs. [README.md](README.md#the-examples) says what each example does.

| Target | Built with | Kernels file |
|--------|------------|--------------|
| `texture_loader_example` | `BUILD_EXAMPLES=ON` | `render_kernel.co` |
| `tiled_render_example` | `BUILD_EXAMPLES=ON` | `tiled_render_kernel.co` |
| `mega_texture_example` | `BUILD_EXAMPLES=ON` | `mega_texture_kernel.co` |
| `atlas_render_example` | `BUILD_EXAMPLES=ON` | `atlas_render_kernel.co` |
| `path_tracing_example` | `BUILD_EXAMPLES=ON` | `path_tracing_kernel.co` |
| `benchmark_suite` | `BUILD_EXAMPLES=ON` | `benchmark_kernel.co` |
| `oiio_formats_example` | `BUILD_EXAMPLES=ON` and `USE_OIIO=ON` | None |
| `vmm_loader_sampler_benchmark` | `BUILD_EXAMPLES=ON` and `USE_OIIO=ON` | `vmm_loader_sampler_benchmark_kernel.co` |
| `vmm_loader_vram_usage` | `BUILD_EXAMPLES=ON` and `USE_OIIO=ON` | `vmm_loader_vram_usage_kernel.co` |

- The first six examples use the hardware backend. `vmm_loader_sampler_benchmark` and `vmm_loader_vram_usage` use the VMM backend.
- `oiio_formats_example` and the two VMM examples read image files with OpenImageIO. So the build has them only with `USE_OIIO=ON`.
- `vmm_loader_vram_usage` uses MemPulse. The build downloads MemPulse from GitHub and builds it. On Linux, MemPulse needs the package `libdrm_amdgpu`.
- The build puts each kernels file beside its program. The first five examples load the file from the current folder.
- The two VMM examples read the images of `test_images` in the source tree. The build compiles that path into the programs.
- Each example writes its output files into the current folder.

```powershell
# Windows
cmake -S . -B build -G "Visual Studio 17 2022" -A x64 -DBUILD_EXAMPLES=ON -DUSE_OIIO=ON
cmake --build build --config Release

# Build one example only
cmake --build build --config Release --target vmm_loader_sampler_benchmark

# Run the examples from the folder of the programs
Push-Location build\Release
.\texture_loader_example.exe
.\path_tracing_example.exe -w 800 -h 600 -s 4 -f 64 -b 4 -i 8
.\benchmark_suite.exe --requesters 256
.\oiio_formats_example.exe ..\..\test_images\checker.exr ..\..\test_images\gradient.hdr
.\vmm_loader_sampler_benchmark.exe
Pop-Location
```

```bash
# Linux
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DBUILD_EXAMPLES=ON -DUSE_OIIO=ON
cmake --build build
(cd build && ./texture_loader_example)
```

- `path_tracing_example --help` prints the options of that example. The command above has their default values.
- `benchmark_suite` takes `--debug` and `--requesters <number>`.
- `oiio_formats_example` takes one image file or more.
- The other examples take no argument.

### Examples That Are Not Built

Three examples use the interfaces of before the one loader class. Their sources do not compile now, and
[examples/CMakeLists.txt](examples/CMakeLists.txt) does not build them:

| Example | Sources | Cause |
|---------|---------|-------|
| `streaming_scene_example` | `examples/streaming_scene.cpp`, `examples/streaming_scene_kernel.hip` | It sets an eviction priority for each texture. The public class has no function for that now |
| `async_vs_sync_example` | `examples/async_vs_sync.cpp` | It compared the two request passes of the class of before. The one class has one request pass |
| `vmm_loader_udim` | `examples/vmm_loader_udim.cpp`, `examples/vmm_loader_udim.hip` | It registers a UDIM grid as one texture. The public class has no function for that now |

`examples/CMakeLists.txt` has one variable for each of them, set to `OFF`: `BUILD_STREAMING_SCENE_EXAMPLE`,
`BUILD_ASYNC_VS_SYNC_EXAMPLE` and `BUILD_VMM_LOADER_UDIM_EXAMPLE`. The variables are no cache options. Do not set
one of them to `ON`: the sources of its example do not compile with the one class.

### Known Results of the Examples

- `vmm_loader_vram_usage` ends with exit code 1. It evicts no tile, and it fails its own check for an eviction.
- `mega_texture_example` and `atlas_render_example` hold more texture memory than the budget that they set. Each of their textures stays resident.

## HIP Module API

For a HIP-only cross-platform mip-filtering comparison, use the
[standalone LOD reproducer](examples/lod_repro/README.md). Configure its
directory directly; it does not build the loader or download its dependencies.
It prints expected versus measured mip blends and distinguishes numerical
differences from unsupported/setup failures.

### Why Module API?

Visual Studio 2022 doesn't support HIP language in CMake. We use Module API to:
- Compile device code separately with `hipcc`
- Load compiled kernels at runtime
- Support any CMake generator

### Build Process

```
.hip source → hipcc → .co (code object) → Runtime loading
```

### Kernel Requirements

Kernels must use `extern "C"`:

```cpp
// Correct
extern "C" __global__ void myKernel(int* data) { }

// Wrong - name mangling
__global__ void myKernel(int* data) { }
```

### Runtime Loading

```cpp
hipModule_t module;
hipModuleLoad(&module, "kernel.co");
hipFunction_t kernel;
hipModuleGetFunction(&kernel, module, "myKernel");
hipModuleLaunchKernel(kernel, ...);
```

### Kernels of the VMM Loader

The VMM loader has four kernels of its own, in `src/DemandLoading/vmm/VmmTextureLoaderKernels.hip`.
These kernels are a part of the library:

1. `hipcc` compiles them into `hip_demand_texture_kernels.co` in the build folder.
2. `cmake/EmbedCodeObject.cmake` writes `generated/VmmKernelsCodeObject.cpp` in the build folder.
   This file has the bytes of the code object as an array.
3. The library compiles this file. The loader gives the array to `hipModuleLoadData()`.

The loader reads no code object file at run time. An install has no
`hip_demand_texture_kernels.co`, and a client does not deploy one. If a file with this name is
beside the library, the loader ignores it.

The examples and the tests load the code objects of their own kernels from files.

## GPU Architecture Configuration

### Find Your Architecture

```bash
# Linux
rocminfo | grep gfx

# Windows
& "$env:HIP_PATH\bin\rocminfo.exe" | Select-String "gfx"
```

### Architecture Table

| GPU | Architecture | CMake Value |
|-----|-------------|-------------|
| RX 6000 series | RDNA2 | gfx1030 |
| RX 7000 series | RDNA3 | gfx1100 |
| RX Vega | Vega | gfx900 |
| Radeon VII | Vega 20 | gfx906 |
| MI100 | CDNA | gfx908 |
| MI200 | CDNA2 | gfx90a |

### Set Architecture

In `CMakeLists.txt`:

```cmake
hip_add_executable(
    TARGET render_kernel
    SOURCES examples/simple_render_kernel.hip
    ARCHITECTURES gfx1030 gfx1100  # Your GPU(s)
    OPTIONS -O3 --std=c++17
    INCLUDES ${CMAKE_CURRENT_SOURCE_DIR}/include
)
```

## Unit Tests

The project includes a comprehensive test suite using Google Test.

### Building Tests

```powershell
# Windows
cmake -S . -B build -G "Visual Studio 17 2022" -A x64 -DBUILD_TESTS=ON
cmake --build build --config Release --target texture_loader_tests image_data_tests
cmake --build build --config Debug --target texture_loader_tests image_data_tests
```

```bash
# Linux
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_PREFIX_PATH=/opt/rocm -DBUILD_TESTS=ON
cmake --build build -j$(nproc)
```

**Note**: Configuring with tests enabled restores GoogleTest through vcpkg.

### CTest Discovery

Individual GoogleTest cases, including parameterized cases, are registered with
CTest automatically after the test executables are built. The
`vcpkg_bootstrap_config` CMake regression test is registered during configuration.

```powershell
ctest --test-dir build -C Release -N
ctest --test-dir build -C Debug -N
```

With Visual Studio, specify `-C Release` or `-C Debug` and build that configuration
first. A `texture_loader_tests_NOT_BUILT` or `image_data_tests_NOT_BUILT` entry
means the corresponding test target still needs to be built; configuring alone
does not enumerate its GoogleTest cases. Use the build directory, not the source
directory, when invoking CTest.

### Running Tests

```powershell
# Windows - Run all tests
ctest --test-dir build -C Release --output-on-failure

# Run with verbose output
ctest --test-dir build -C Release -V

# Run specific test suite
ctest --test-dir build -C Release -R TextureInfo

# List available tests
ctest --test-dir build -C Release -N
```

```bash
# Linux - Run all tests
ctest --test-dir build --output-on-failure

# Or run the test executable directly
./build/texture_loader_tests
```

### Test Coverage

For registration and real sampling validation, use a separate test-enabled
build with `USE_OIIO=ON` and explicit `HIP_ARCHITECTURES` for the target device.
`image_data_tests` remains GPU-independent. Loader/sampling fixtures accept
`HIP_DEMAND_TEST_DEVICE` (default zero); an unavailable device is a test failure,
not a successful skip.

The sampling code object is built and staged beside `texture_loader_tests`.
It is also installed with the test executables through the `tests` install
component. `HIP_DEMAND_TEST_KERNEL_DIR` can override code-object discovery;
an invalid override fails rather than loading a stale build-tree module.
Installed tests still require their GoogleTest/OIIO dependencies in the
platform's supported library search path.

```powershell
ctest --test-dir build -C Release -N -R "^Registration|/Registration|SamplingTestUtils|LegacyTextureSamplingTest|SamplingHarnessDeviceTest"
ctest --test-dir build -C Release -R "^Registration|/Registration|SamplingTestUtils|LegacyTextureSamplingTest|SamplingHarnessDeviceTest" --output-on-failure
```

The two authored-mip tests run all checks. On Windows with gfx1201 they then
report **skipped: expected incorrect behavior**. They report it only for
numerical differences that match the known upstream mip-blend defect on that target.
Different errors still fail; a corrected runtime passes normally. Expected
pixels and tolerances are unchanged, and neither these skips nor descriptor
readback count as filtering qualification. The standalone reproducer remains
strict and still returns a numerical-difference exit code. Private fault seams
are compiled only with `BUILD_TESTS=ON`; production calls are real by default.

For generated byte-mip rounding and preservation, use the same test-enabled
build and explicit device architecture:

```text
ctest --test-dir build -C Release -N -R "ImageData|SamplingTestUtils|MipRoundingUploadTest|GeneratedByteRoundingKeeps"
ctest --test-dir build -C Release -R "ImageData|SamplingTestUtils|MipRoundingUploadTest|GeneratedByteRoundingKeeps" --output-on-failure
```

The command finds 84 tests: 64 host tests that need no GPU, and 20 device
tests. Base-only capability fallback does not pass the new multilevel
preservation tests.

The loader builds no mip level now: a texture has the mip levels of its image
source. The device tests of this command give an image that needs a chain in a
`MipMapImageSource`. The half-up rounding of item 03 is that of
`internal::downsampleImage()`. The host tests of `image_data_tests` still hold
it, and no code of the loader calls that function.

The test suite covers:

| Test Suite | Description |
|------------|-------------|
| `TextureInfoTests` | `TextureInfo` struct, `getBytesPerChannel()`, `getTextureSizeInBytes()` |
| `DemandTextureLoaderTests` | Loader creation, texture creation, device context, statistics, abort |
| `HardwareAbortTests` | `abort()` of the hardware loader (`VmmRunHardwareAbortTest`): `abort()`, each function after it and the destructor make no HIP call and free nothing. The tests count the HIP calls through the hook of the library |
| `LoaderClassTests` | The one loader class: its constructor makes the backend of `Options::backend`, it refuses options with no backend and a client that was compiled with another header, and its destructor keeps an aborted implementation of each backend alive. `LoaderHeaderAlone.cpp` is the code of a client with the HIP header and `DemandTextureLoader.h` only |
| `LoaderContractTests` | The contract of the one loader class. One test body runs for each backend, with the backend as its parameter (`HardwareTextures/LoaderContractTest.*` and `Vmm/LoaderContractTest.*`). The constructor: a loader of each backend, both backends in one process, and options that both refuse. A texture: from its registration to the texels of its image, and one image object through both backends. Two calls of `createTexture()` with one image source: each backend gives two ids that share the image, and each id samples with its own descriptor. An sRGB id and a linear id of one 8-bit image. An image that does not open: the hardware backend throws in `createTexture()`, and the VMM backend makes the texture empty. A read of the image that fails: in both backends what failed is resident and reads as zero. The launches of a client come to their end, the log has one line, and `Statistics::numFailedReads` counts. `unloadTexture()` and `unloadAll()`, and an id that no texture has. The block of the other backend, the option group of the other backend, and the end of a loader. `VmmRun/LoaderAbortContractTest.*` has the rules of `abort()` for both backends: what each function does after it, and that `wait( &event )` records nothing. `LoaderContractTestKernel.hip` is the launch of a client that serves both backends |
| `TextureLevelsTests` | The mip levels of a texture of the hardware loader: one level, the full chain, a part of the chain, and an image in a `MipMapImageSource` |
| `ThreadPoolTests` | Thread pool construction, task execution, concurrency, shutdown |
| `TicketTests` | A ticket with no pass, and the ticket of the request pass of the hardware loader: its counts, `wait()`, `abort()`, and no thread for a pass |
| `VmmPassFailureTests` | The ends of a request pass of the VMM loader: a failure at each boundary of a pass, what it leaves, and its count in `Statistics::numFailedRequests` |
| `VmmStatisticsTests` | `getStatistics()` of the VMM loader: each field that the loader fills, and the fields of the hardware loader at 0 |
| `VmmSharedImageTests` | The ids of one image source share the image in the VMM loader (`VmmSharedImageTest`): the records of two ids have the same pages and their own descriptor, the statistics show one set of tiles and of mappings, the image is opened one time, a read that fails counts one time and is logged for each id, two objects with one hash are two images, two threads that register one object get one image, and the cells of a UDIM grid with one image source. The tests of two ids through the sampler are in `VmmSamplerTests`, those of the unload in `VmmLifecycleTests`, those of the budget in `VmmEvictionTests`, those of the cascades in `VmmCascadeTests`, and those of a registration whose allocation fails in `VmmTextureTests` |
| `VmmTextureTests`, `VmmPreloadTests`, `VmmSamplerTests` | An image that does not open with the VMM loader, on a worker and in `launchPrepare()` with `VmmOptions::preloadTextures`: the texture is loaded and empty, each lookup of `VmmTextureSampling.h` returns zero and says "resident", the launches of a client come to their end, the log has one line, and `Statistics::numFailedOpens` counts the texture. `VmmSamplerTests` also holds the rule of each lookup for an id that no texture has, through the block of the loader and through an empty block |
| `RegistrationErrorTests` | Invalid identities, all-overload capacity boundaries, transaction rollback, failure injection, and device non-aliasing. Also `getStatistics()` of the hardware loader (`HardwareStatisticsTest`): each field that the loader fills, the fields of the VMM loader at 0, and no HIP call. Also a read of the image that fails in a load of the hardware loader: the texture is resident with one texel of zero, `Statistics::numFailedReads` counts each such load and the log has one line for the texture, an unload and an eviction free it and the loader reads the image again, a HIP error of the texture of zeros is the HIP error of each load, and an allocation of the loader that fails is no failed read |
| `SamplingTestUtilsTests` | GPU-independent authored mip/boundary fixtures and device/module selection |
| `TextureSamplingTests` | Real HIP implicit/LOD/gradient sampling, native comparison, and fixture cleanup. Also a texture of one texel of zero, and the texture of an image whose read failed, through each lookup of `TextureSampling.h` with each descriptor: each sample is zero and each lookup says "resident" |

### Test Requirements

- **GPU Required**: Most tests require a HIP-compatible AMD GPU
- **ROCm/HIP**: Must be properly installed and configured
- **Internet**: First configure restores enabled dependencies, unless cached

### Combining Build Options

```powershell
# Build everything: library, examples, and tests
cmake -S . -B build -G "Visual Studio 17 2022" -A x64 `
      -DBUILD_EXAMPLES=ON `
      -DBUILD_TESTS=ON `
      -DUSE_OIIO=ON
cmake --build build --config Release

# Run tests
ctest --test-dir build -C Release --output-on-failure
```

## Troubleshooting

### GPU tests hang during loader construction

Rebuild the test targets so the selected SDK's HIP runtime and COMGR DLLs are
copied next to the executables. A mismatched driver/runtime/compiler combination
can hang in `hipStreamCreateWithFlags`; HIP tracing may report missing ROCm
device libraries or failure to create internal blit kernels.

```powershell
cmake --build build --config Release --target texture_loader_tests image_data_tests
ctest --test-dir build -C Release -R '^HipTestFixture\.DefaultConstruction$' `
      --timeout 30 --output-on-failure
```

For diagnostics, set `$env:AMD_LOG_LEVEL = "4"` and `$env:AMD_LOG_MASK = "1"`
before running CTest with `-V` to see HIP API calls. These settings are not
required for normal test execution.

### "HIP not found"

**Solution**:
```powershell
# Windows - set HIP_PATH
$env:HIP_PATH = "C:\path\to\hip-sdk"

# Linux - check installation
ls /opt/rocm
```

### "amd_comgr not found"

**Solution**: FindHIP.cmake automatically tries multiple library names (amd_comgr_2, amd_comgr0604, amd_comgr). If still failing:

```powershell
# Check what's available
ls "$env:HIP_PATH\lib" | Select-String comgr
```

### "stb_image.h not found"

**Solution**: Check the vcpkg restore log in the build directory and configure
again. If using `USE_VCPKG=OFF`, set `STB_INCLUDE_DIR` to a directory containing
`stb_image.h` (and `stb_image_write.h` when building examples). A stale
`STB_INCLUDE_DIR` cache entry may need to be removed or updated when switching
providers; use a fresh build directory.

### "Failed to load HIP module"

**Solution**: Check .co file exists:
```powershell
ls build\Release\render_kernel.co
```

`texture_loader_example` loads its kernels file from the current folder. Run it from the folder of the program.

### "Failed to get kernel function"

**Solution**:
1. Verify kernel has `extern "C"`
2. Check name matches exactly (case-sensitive)
3. List symbols: `llvm-nm render_kernel.co`

### "Request buffer overflow"

**Solution**: Increase buffer size:
```cpp
options.maxRequests = renderWidth * renderHeight;
```

### Slow Loading

**Optimize**: The loader reads each mip level of the image source of a texture. An image source with fewer levels
loads faster. A `MipMapImageSource` builds its chain at the first read of a texture.

## Build Options

### CMake Variables

| Variable | Default | Description |
|----------|---------|-------------|
| `HIP_PATH` | Auto | Path to HIP installation |
| `USE_VCPKG` | ON (standalone) | Automatically provision vcpkg and restore dependencies |
| `STB_INCLUDE_DIR` | Auto with vcpkg; otherwise `external/stb` | Path to stb headers |
| `BUILD_EXAMPLES` | OFF | Build example applications |
| `BUILD_TESTS` | OFF | Build unit tests (restores GoogleTest) |
| `USE_OIIO` | OFF | Enable OpenImageIO support |
| `CMAKE_BUILD_TYPE` | Generator default | Set Release or Debug for single-config generators |
| `VCPKG_TARGET_TRIPLET` | vcpkg platform default | Target architecture/linkage; normally `x64-windows` or `x64-linux` |

### Compiler Flags

```cmake
# Optimize for speed
OPTIONS -O3 --std=c++17 -ffast-math

# Debug with symbols
OPTIONS -O0 -g --std=c++17
```

### Clean Build

```powershell
# Windows
Remove-Item -Recurse -Force build
cmake -S . -B build -G "Visual Studio 17 2022" -A x64

# Linux
rm -rf build && cmake -S . -B build
```

## Advanced

### Multiple Architectures

```cmake
ARCHITECTURES gfx900 gfx906 gfx1030 gfx1100 gfx90a
```

Creates "fat binary" supporting multiple GPUs.

### Verbose Build

```powershell
cmake -S . -B build --trace-expand
cmake --build build --config Release --verbose
```

### Verify Installation

```powershell
& "$env:HIP_PATH\bin\hipcc.bat" --version
& "$env:HIP_PATH\bin\rocminfo.exe"
```

## Getting Help

Include in bug reports:
- ROCm version
- GPU model (from `rocminfo`)
- CMake version
- Full error message

See [README.md](README.md) for API reference and usage examples.
