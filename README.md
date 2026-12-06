# HIP Demand Texture Loader

**Efficient on-demand texture streaming for AMD GPUs using HIP/ROCm.** Inspired by NVIDIA OptiX Demand Loading but simplified for whole-texture loading. Features multi-pass rendering, LRU eviction, the mip levels of the image source, and Visual Studio 2022 support via HIP Module API.

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![ROCm](https://img.shields.io/badge/ROCm-6.4+-green.svg)](https://rocmdocs.amd.com/)
[![C++17](https://img.shields.io/badge/C%2B%2B-17-orange.svg)](https://en.cppreference.com/w/cpp/17)

## Features

- ✅ **On-Demand Loading**: Stream textures only when needed by shaders
- ✅ **Memory Management**: LRU eviction keeps memory usage under control
- ✅ **Mip Levels**: A texture has the mip levels of its image source. `createMipMapImageSource()` builds a chain with a box filter for an image with one level
- ✅ **Multi-Pass Rendering**: Automatically handles missing textures across passes
- ✅ **Thread-Safe**: Concurrent texture loading and rendering
- ✅ **Visual Studio 2022**: Full support via HIP Module API
- ✅ **Error Handling**: Comprehensive HIP error checking on all API calls
- ✅ **Request Overflow Detection**: Monitors and reports request buffer status
- ✅ **Flexible Image Loading**: Built-in stb_image support with optional OpenImageIO for advanced formats (EXR, HDR, etc.)
- ✅ **Unit Tests**: Comprehensive test suite using Google Test

## Quick Start

### Windows (Visual Studio 2022)

**Using vcpkg (Recommended)**:
```powershell
# Set your supported HIP SDK path. CMake downloads vcpkg and dependencies.
$env:HIP_PATH = "C:\Program Files\AMD\ROCm\6.4"
$env:PATH = "$env:HIP_PATH\bin;$env:PATH"
cmake -B build -S . -G "Visual Studio 17 2022" -A x64 `
      -DBUILD_EXAMPLES=ON -DUSE_OIIO=ON
cmake --build build --config Release
cmake --build build --config Debug
.\build\Release\texture_loader_example.exe
```

The pinned [vcpkg manifest](vcpkg.json) always supplies stb, adds OpenImageIO
only with `USE_OIIO=ON` (default OFF), and GoogleTest only with `BUILD_TESTS=ON`.
Both Debug and Release dependencies are built. Git, a host compiler and ROCm/HIP
must already be installed. Existing vcpkg installations can be selected using
`VCPKG_ROOT`; use `USE_VCPKG=OFF` for system or manually built dependencies.

**Basic Build (without OpenImageIO)**:
```powershell
# Set HIP_PATH
$env:HIP_PATH = "C:\Program Files\AMD\ROCm\6.4"

# Build (library only)
cmake -S . -B build -G "Visual Studio 17 2022" -A x64
cmake --build build --config Release

# Build with examples
cmake -S . -B build -G "Visual Studio 17 2022" -A x64 -DBUILD_EXAMPLES=ON
cmake --build build --config Release
.\build\Release\texture_loader_example.exe
```

**Advanced: Custom OpenImageIO Build**:
```powershell
# For manually built OIIO (copy and edit example script)
Copy-Item cmake_configure_vs17_oiio.cmd.example cmake_configure_vs17.cmd
# Edit cmake_configure_vs17.cmd with your paths
.\cmake_configure_vs17.cmd
```

### Linux

```bash
# Library only
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build

# With examples
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DBUILD_EXAMPLES=ON
cmake --build build
./build/texture_loader_example

# With unit tests
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTS=ON
cmake --build build
ctest --test-dir build --output-on-failure

# With OpenImageIO (automatically restored by vcpkg)
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DUSE_OIIO=ON -DBUILD_EXAMPLES=ON
cmake --build build

# Debug uses a separate build tree with a single-config generator
cmake -S . -B build/debug -DCMAKE_BUILD_TYPE=Debug -DUSE_OIIO=ON
cmake --build build/debug
```

See [BUILD.md](BUILD.md) for detailed build instructions.

## Architecture

### Core Components

1. **DemandTextureLoader**: Main API for creating and managing demand-loaded textures
2. **DeviceContext**: GPU-side data structure passed to kernels for texture access
3. **TextureSampling.h**: Device-side sampling functions that check residency and record requests
4. **Request Buffer**: Tracks which textures were requested during kernel execution

### How It Works

```
┌─────────────────┐
│  Create Textures│  (Not loaded yet)
│  (metadata only)│
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│ Launch Prepare  │  Update device context
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│  Render Kernel  │  Sample textures
│                 │  → Record missing IDs
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│Process Requests │  Load requested textures
│                 │  → Create HIP texture objects
└────────┬────────┘
         │
         ▼
    (Repeat until all textures resident)
```

## Building

See [BUILD.md](BUILD.md) for comprehensive build instructions including:
- Prerequisites and dependencies
- Windows Visual Studio 2022 setup
- Linux build instructions  
- HIP Module API configuration
- Troubleshooting guide

## Usage

### The Client Code

The client code is the same for both backends. `Options::backend` selects the backend.

```cpp
#include <hip/hip_runtime.h>  // Before the headers of the loader.

#include <DemandLoading/DemandTextureLoader.h>
#include <ImageSource/ImageSource.h>

#include <memory>
#include <stdexcept>

// The launch of the client. Its kernel gets the block by value and samples through it.
void launchKernel( hipStream_t stream, const hip_demand::DeviceContextBlock& block, uint32_t textureId );

void render( hip_demand::Backend backend, std::shared_ptr<hip_demand::ImageSource> image, hipStream_t stream )
{
    hip_demand::Options options;
    options.backend         = backend;                    // Backend::HardwareTextures or Backend::Vmm.
    options.maxTextureBytes = 2ull * 1024 * 1024 * 1024;  // The budget in bytes. The default is 0: no limit.
    hip_demand::DemandTextureLoader loader( options );

    // The call registers the image and returns the id of the texture. The loader loads no pixel here.
    const uint32_t textureId = loader.createTexture( image, hip_demand::TextureDescriptor{} );

    const int maxPasses = 16;
    for( int pass = 0; pass < maxPasses; ++pass )
    {
        hip_demand::DeviceContextBlock block;
        loader.launchPrepare( stream, block );  // The loader fills the block.
        if( !hip_demand::matches( block, backend ) )
            throw std::runtime_error( "the block does not hold the context of the backend of the kernel" );

        launchKernel( stream, block, textureId );

        // The request pass loads what the launch requested.
        hip_demand::Ticket ticket = loader.processRequests( stream, block );
        ticket.wait();  // Before the next launchPrepare().
        if( ticket.numTasksTotal() == 0 )
            break;  // The launch requested nothing.
    }

    // Before the destructor of the loader: each ticket is complete, and the stream is synchronized.
    if( hipStreamSynchronize( stream ) != hipSuccess )
        throw std::runtime_error( "the stream of the loader did not synchronize" );
}
```

- Include `<hip/hip_runtime.h>` before the headers of the loader.
- The loader takes each image as a `hip_demand::ImageSource`. [docs/ImageSource.md](docs/ImageSource.md) describes the interface and has examples.
- Use one stream for each `launchPrepare()` and each `processRequests()` of one loader.
- Limit the number of passes. A request that fails with a HIP error comes again with each launch. With `VmmOptions::strictPhysicalLimit` a request can stay refused.
- Synchronize the stream before the destructor of the loader. Do this also for an exception that leaves the loop. `examples::LaunchStream` in [examples/example_utils.h](examples/example_utils.h) does it in its destructor.

### The Device Context Block

`DeviceContextBlock` (`DemandLoading/DeviceContextBlock.h`) holds the device context of a loader for one launch, with a backend tag. The steps of the client for each launch are the same for both backends:

1. Give a block to `launchPrepare()`. The loader fills it.
2. Compare the block with `matches( block, backend )`. `backend` is the backend that the kernel was compiled for.
3. Put the block into the launch parameters. The kernel takes the typed context out of it.
4. After the launch, give the same block to `processRequests()` of the same loader.

- The block has 256 bytes and holds device pointers. It is valid for the launch that follows its `launchPrepare()`, and for no other launch.
- A kernel for the hardware backend calls `hip_demand::deviceContext( block )`. A kernel for the VMM backend calls `hip_demand::vmm::deviceContext( block )`. Each function is a cast and does no check, so the host does step 2.
- The block has the textures that are registered at its `launchPrepare()`. Prepare the launch after the last `createTexture()`.
- `processRequests()` refuses a block that is empty, that has another layout version, or that the other backend filled. It throws `std::invalid_argument` and reads no pointer of such a block.
- The example `vmm_loader_sampler_benchmark` has many kernel launches between one `launchPrepare()` and one `processRequests()`. It takes them as one launch.

### Device-Side Sampling

A kernel for the hardware backend samples with `DemandLoading/TextureSampling.h`:

```cpp
#include <hip/hip_runtime.h>

#include <DemandLoading/TextureSampling.h>

// A kernel for Backend::HardwareTextures.
extern "C" __global__ void shadeHardware( hip_demand::DeviceContextBlock block, uint32_t textureId, float4* output,
                                          int width, int height )
{
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if( x >= width || y >= height )
        return;

    // The typed context of the block: a cast, with no check.
    const hip_demand::DeviceContext& context = hip_demand::deviceContext( block );

    float4     color;
    const bool resident = hip_demand::tex2D( context, textureId, ( x + 0.5f ) / width, ( y + 0.5f ) / height, color );
    // For a texture that is not resident, the lookup recorded a request, and color is the default color: magenta.
    output[y * width + x] = resident ? color : make_float4( 0.0f, 0.0f, 0.0f, 1.0f );
}
```

A kernel for the VMM backend samples with `DemandLoading/VmmTextureSampling.h`:

```cpp
#include <hip/hip_runtime.h>

#include <DemandLoading/VmmTextureSampling.h>

// A kernel for Backend::Vmm.
extern "C" __global__ void shadeVmm( hip_demand::DeviceContextBlock block, uint32_t textureId, float4* output,
                                     int width, int height )
{
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if( x >= width || y >= height )
        return;

    // The typed context of the block: a cast, with no check.
    const hip_demand::vmm::DeviceContext& context = hip_demand::vmm::deviceContext( block );

    bool         resident = false;
    const float4 color =
        hip_demand::vmm::tex2D<float4>( context, textureId, ( x + 0.5f ) / width, ( y + 0.5f ) / height, resident );
    // If resident is false, the lookup recorded a request, and color is not the sample of the texture.
    output[y * width + x] = resident ? color : make_float4( 0.0f, 0.0f, 0.0f, 1.0f );
}
```

- Compile a kernel that includes `TextureSampling.h` with `-DHIP_ENABLE_WARP_SYNC_BUILTINS`, as the examples do. Without the definition the header gives a warning.
- One kernel can serve both backends. [tests/LoaderContractTestKernel.hip](tests/LoaderContractTestKernel.hip) includes both headers and selects the lookup with `block.backend`.
- "Device-Side API" in the API reference has the lookups of each header.

### The Examples

`BUILD_EXAMPLES=ON` builds the examples. [BUILD.md](BUILD.md#examples) has the commands.

| Target | Source | Backend | Arguments | What it does |
|---|---|---|---|---|
| `texture_loader_example` | `examples/simple_render.cpp` | Hardware | None | Renders 16 textures in passes. It has the shortest client code of the one class |
| `tiled_render_example` | `examples/tiled_render.cpp` | Hardware | None | Renders a grid of 4 x 4 screen tiles, with one texture for each tile |
| `mega_texture_example` | `examples/mega_texture_render.cpp` | Hardware | None | Renders three textures of 8192 x 8192 texels with a budget of 256 MB |
| `atlas_render_example` | `examples/atlas_render.cpp` | Hardware | None | Renders 128 textures of 512 x 512 texels with a budget of 96 MB |
| `path_tracing_example` | `examples/path_tracing.cpp` | Hardware | `-w`, `-h`, `-s`, `-f`, `-b`, `-i`, each with a number. `--help` prints them | Samples the textures from the bounces of a path tracer |
| `benchmark_suite` | `examples/benchmark_suite.cpp` | Hardware | `--debug`, `--requesters <number>` | Four benchmarks of `launchPrepare()`, of the request pass and of the load of 500 textures |
| `oiio_formats_example` | `examples/oiio_formats.cpp` | Hardware | `<image1> [image2] ...` | Reads image files with `OIIOReader`, prints their info, and registers each file |
| `vmm_loader_sampler_benchmark` | `examples/vmm_loader_sampler_benchmark.cpp` | VMM | None | Compares the time of `vmm::tex2DLod()` with the time of a native texture, for the images of `test_images` |
| `vmm_loader_vram_usage` | `examples/vmm_loader_vram_usage.cpp` | VMM | None | Renders the images of `test_images/png` in tiles and samples the memory of the device |

- `oiio_formats_example` and the two VMM examples are built only with `USE_OIIO=ON`: they read image files with OpenImageIO.
- The first six examples make their pixels in memory. They give them to the loader in `examples::MemoryImage`, an image source in [examples/example_utils.h](examples/example_utils.h).
- Three examples are not built: `streaming_scene_example`, `async_vs_sync_example` and `vmm_loader_udim`. Their sources use the interfaces of before the one class. The comments in [examples/CMakeLists.txt](examples/CMakeLists.txt) give the cause for each.
- `vmm_loader_vram_usage` ends with exit code 1 now: it fails its own check for an eviction. Do not use it as an example of an eviction.
- `mega_texture_example` and `atlas_render_example` set a budget that is smaller than their textures. Each of them holds more memory than its budget: see "The Memory Budget".

## API Reference

### Core Classes

#### DemandTextureLoader

Main interface for texture management:

```cpp
// Create loader
hip_demand::Options options;
options.maxTextureBytes = 512 * 1024 * 1024;  // 512 MB
options.maxRequests = 1920 * 1080;            // Per-pixel requests
hip_demand::DemandTextureLoader loader(options);

// Create textures. Each call returns the id of its texture.
uint32_t tex = loader.createTexture("texture.png");
uint32_t mem = loader.createTextureFromMemory(data, width, height, 4);

// Rendering loop
hip_demand::DeviceContextBlock block;
loader.launchPrepare(stream, block);
myKernel<<<grid, threads>>>(block, tex);  // The kernel calls hip_demand::deviceContext(block).
hip_demand::Ticket ticket = loader.processRequests(stream, block);
```

#### Key Methods

| Method | Description |
|--------|-------------|
| `createTexture(filename, desc)` | Create texture from file |
| `createTextureFromMemory(data, w, h, c, desc)` | Create from memory |
| `launchPrepare(stream, block)` | Prepare the launch and fill a `DeviceContextBlock` |
| `processRequests(stream, block)` | Load the requests of the launch that used the block |
| `unloadTexture(id)` / `unloadTextureTiles(id)` | Unload a texture immediately |
| `getStatistics()` | The counters of the loader, as one `Statistics` struct |
| `abort()` | Stop the loader after a GPU fault, when a HIP call can never return. The call makes no HIP call, waits for no thread and frees nothing. After it each function returns with no HIP call, and the destructor frees nothing: the memory of the loader is lost. To get the memory back, destroy the loader and do not call `abort()` |

#### The device context block

`DeviceContextBlock` (`DemandLoading/DeviceContextBlock.h`) holds the device context of a loader for one launch, with
a backend tag. The hardware loader and the VMM loader have the same two calls for it:

```cpp
hip_demand::DeviceContextBlock block;
loader.launchPrepare(stream, block);                 // The loader fills the block.
if (!hip_demand::matches(block, backend)) { ... }    // The client compares it before the launch.
myKernel<<<grid, threads>>>(block, tex);             // The kernel calls hip_demand::deviceContext(block).
loader.processRequests(stream, block);               // The loader loads what was missing.
```

- `backend` is the backend that the kernel was compiled for: `Backend::HardwareTextures` or `Backend::Vmm`.
- A VMM kernel calls `hip_demand::vmm::deviceContext(block)`. Neither device function does a check.
- The block holds device pointers. It is valid for the launch that follows the `launchPrepare()` that filled it.
- A loader refuses a block in `processRequests()` that is empty, that has another layout version, or that the other
  backend filled. It reads no pointer of such a block. Each loader throws `std::invalid_argument`.
- These two calls are the launch calls of each loader. Their forms with a typed context are gone: a kernel takes
  the typed context out of the block.

#### The ticket of a request pass

`processRequests()` returns a `hip_demand::Ticket` in each loader. The class is in `DemandLoading/DemandTextureLoader.h`.

- `numTasksTotal()` is the number of requests of the pass. 0 says that the launch asked for nothing.
- `numTasksRemaining()` is 0 when the pass is at its end. `wait()` returns then.
- The hardware loader does the work of the pass in the call, so its ticket is complete when the call returns. It
  starts no thread for a pass. The VMM loader does the work on its threads.
- `wait(&event)` then records the event on the stream of the pass. After `abort()` it records nothing.
- A complete ticket does not say that a texture is resident. A request can fail, and the next launch requests it
  again.
- Each ticket completes, also when its pass fails. A ticket can live longer than its loader.
- The context of a hardware block has the number of textures that are registered at its `launchPrepare()`. A block
  of before a registration does not have the new id: prepare the launch after the last registration.

### Configuration

```cpp
// One options struct for the hardware loader and for the VMM loader.
struct Options {
    Backend backend = Backend::HardwareTextures;  // Each loader refuses the tag of the other backend.
    uint32_t maxTextures = 4096;
    uint32_t maxRequests = 8192;   // Hardware loader: set to width×height for best results
    size_t maxTextureBytes = 0;    // The memory budget in bytes. 0: no limit.
    bool enableEviction = true;
    uint32_t maxThreads = 0;       // 0: the backend selects the number.
    HardwareOptions hardware;      // minResidentFrames. The VMM loader ignores the group.
    VmmOptions vmm;                // maxVirtualPages, strictPhysicalLimit, maxEvictedPages, enableCascades,
                                   // coalesceWhiteBlackTiles, preloadTextures. The hardware loader ignores the group.
};

// One descriptor for the hardware loader and for the VMM loader.
struct TextureDescriptor {
    hipTextureAddressMode addressMode[2] = {hipAddressModeWrap, hipAddressModeWrap};
    hipTextureFilterMode filterMode = hipFilterModeLinear;
    hipTextureFilterMode mipmapFilterMode = hipFilterModeLinear;
    bool normalizedCoords = true;
    bool sRGB = false;
    unsigned int maxAnisotropy = 1;  // 1 to 16
};
```

- The descriptor has no field for the mip levels. A texture has the mip levels of its image source, and no loader
  builds a level. See "Mip Levels".
- The descriptor has no field for the eviction priority. Each texture of the hardware loader starts with
  `EvictionPriority::Normal`, and `updateEvictionPriority()` changes it.
- A function that takes a descriptor examines it first. An address mode or a filter mode that HIP does not name, and
  a `maxAnisotropy` outside 1 to 16, give `std::invalid_argument`. The call registers nothing and uses no id.

### Device-Side API

```cpp
#include "DemandLoading/TextureSampling.h"

__global__ void myKernel(hip_demand::DeviceContextBlock block, uint32_t texId) {
    // The typed context of the block: a cast, with no check.
    const hip_demand::DeviceContext& ctx = hip_demand::deviceContext(block);
    float u = ..., v = ...;
    float4 color;
    
    // Sample with automatic request recording
    bool resident = hip_demand::tex2D(ctx, texId, u, v, color);
    
    if (!resident) {
        // color = magenta (1,0,1,1) - texture not loaded
        // Will be loaded in next pass
    }
}
```

#### OptiX Toolkit-style device API

`TextureSampling.h` also provides the call shapes of the OptiX Toolkit
`demandLoading` device API, so renderer code can use one form for both backends:

```cpp
bool resident = false;
float4 color = hip_demand::tex2DGrad<float4>(ctx, texId, u, v, ddx, ddy, &resident);

const auto* sampler = reinterpret_cast<const hip_demand::TextureSampler*>(
    hip_demand::pagingMapOrRequest(ctx, texId, &resident));
float level = getMipLevel(ddx, ddy, sampler->width, sampler->height,
                          1.0f / sampler->desc.maxAnisotropy);
```

- `tex2D`, `tex2DLod`, and `tex2DGrad` accept `float`, `float2`, or `float4` samples.
  A sample that is not resident returns `(1, 0, 1, 0)`, as in the OptiX Toolkit.
- `pagingMapOrRequest` returns the device address of the `TextureSampler` record,
  or records a request and returns 0.
- `getMipLevel` is in the global namespace in `ShaderUtil/TextureUtil.h`, as in the OptiX Toolkit.

These deliberate differences apply:

- The loader stores whole textures. A resident sampler has every mip level
  resident, `mipTailFirstLevel` is 0, and `isSparseTexture` is 0.
- The loader does not publish base-color pages. Pages at or above
  `DeviceContext::maxTextures` return 0 and do not record a request. There is
  no `getBaseColor`.
- `DeviceContext::maxTextures` is the number of registered textures, not
  `Options::maxTextures`. An id at or above it is an id that no texture
  has. A lookup with such an id returns zero in each channel and says
  "resident", and records no request. The VMM sampler has the same rule. The
  OptiX Toolkit does not compare the id with a limit.
- The hardware texture object has no anisotropic filter. `desc.maxAnisotropy` of the sampler record is the
  `maxAnisotropy` of the `TextureDescriptor`, which is 1 by default. No lookup reads it from the record: a client
  reads it and gives it to `tex2DGradLinearMip()`, which takes the anisotropic samples in software.
  `tex2DCubic()` filters in software too.
- `unloadTextureTiles` unloads immediately. The OptiX Toolkit defers the unload to the next `launchPrepare`.

### Error Handling

The hardware loader reports an error with a standard exception, as the VMM loader does:

- `std::invalid_argument` for a wrong option or argument.
- `std::runtime_error` for a HIP error or a limit.

The functions that throw are the constructor, `createTexture()` and `createTextureFromMemory()`,
`launchPrepare()`, and `processRequests()`. The loader has no error code and no `getLastError()`.

```cpp
try {
    hip_demand::DemandTextureLoader loader(options);
    const uint32_t texture = loader.createTexture(imageSource);
    // Publish the id to the sampler table of the application.
} catch (const std::invalid_argument& e) {
    std::cerr << "Wrong option or argument: " << e.what() << "\n";
} catch (const std::runtime_error& e) {
    std::cerr << "HIP error or limit: " << e.what() << "\n";
}
```

The constructor:

- `Options::backend` must be the tag of the loader: `Backend::HardwareTextures` for `DemandTextureLoader`, and
  `Backend::Vmm` for `vmm::createDemandTextureLoader()`. Another tag throws `std::invalid_argument` before the first
  HIP call. A loader does not examine the option group of the other backend.
- `maxTextures` and `maxRequests` must each be 1 or more. 0 throws `std::invalid_argument` before the first HIP
  call of the hardware loader.
- A HIP error throws `std::runtime_error`. A constructor that throws leaves no HIP resource and no thread.

A registration:

- `createTexture()` returns the id as `uint32_t`. Texture zero is valid. The loader gives
  `InvalidTextureId` (`UINT32_MAX`) to no texture, and `createTexture()` never returns it.
- A call that throws registers nothing: it uses no id and leaves no lookup alias.
- At capacity 4096, registrations use the ids 0 through 4095. Each call after them throws `std::runtime_error`,
  also for an image source that is registered: each call needs a new id. The loader does not use an id again.
- A registration with a file name does not open the file. A file that is missing or cannot be read registers.
  When a launch requests the texture, that is a read that fails: see "A launch and its request pass".
- With `Backend::HardwareTextures` the first registration with an ImageSource opens the source. A source that does
  not open, and a source whose `open()` throws a standard exception, gives `std::runtime_error`. Metadata that is
  not valid gives `std::invalid_argument`. The pixels are still read only on demand. A later registration with the
  same source makes no call of the source.
- With `Backend::Vmm` a registration does not open the source. The loader opens it when a launch first samples the
  texture, or in `launchPrepare()` with `VmmOptions::preloadTextures`. A source that does not open then makes the
  texture empty: a device lookup returns zero and `true`, and no launch requests the texture again. The loader logs
  the failure one time for the texture, and `Statistics::numFailedOpens` counts the texture.
- Each call of `createTexture()` returns a new id, also for the same image source. The ids of one image source
  share the image: the loader opens the image one time, and it reads it and holds it on the device one time. Each
  id samples with its own descriptor. The same image source is the same `ImageSource` object: `getHash()` has no
  part, the loader does not call it, and a wrapper around a source is another image source. `unloadTexture()` of
  one id frees the memory of both ids, and the other id requests it again.
- With `Backend::Vmm` the loader reads, copies and maps each tile and the mip tail one time. A tile that one id
  loaded is resident for the other.
- With `Backend::HardwareTextures` each id has a texture object of its own on the pixels of the image. When the
  pixels load, each id of the image that is registered then becomes resident. An id that is registered later is
  requested when a launch first samples it, and the loader then reads nothing. For an image that is not of
  `HIP_AD_FORMAT_UNSIGNED_INT8` the loader converts the pixels from sRGB itself. So the ids of such an image with
  `TextureDescriptor::sRGB` and its ids without it have pixels of their own, where the VMM backend lets them share.
- `std::bad_alloc` leaves each function as it is.

A launch and its request pass:

- `launchPrepare()` throws `std::runtime_error` for a HIP error. The next call queues the uploads again.
- `processRequests()` throws `std::invalid_argument` for a block that it refuses.
- `processRequests()` throws `std::runtime_error` for a HIP error on the thread of the caller. A pass evicts on
  that thread, and it loads one texture on that thread. So a HIP error of the eviction or of that load throws too.
- A pass loads two or more textures on the threads of the loader. An error there cannot reach the caller. It goes
  to the log of the loader one time for each texture. So the same HIP error throws when the pass has one texture,
  and goes to the log when it has more. A client must handle both.
- In each of these cases the texture is not resident, and the next launch requests it again.
- A read that the image source failed does not throw, with each backend. What failed is resident and reads as
  zero, and `Statistics::numFailedReads` counts it. The loader logs it one time for the texture, at the level
  `Warn`. No launch requests it again, so the launches of a client come to their end.
  - With `Backend::Vmm`, what failed is a tile or a mip tail. A tile or a mip tail that the ids of one image
    source share is one read: it counts 1, and the log has one line for each of these ids.
  - With `Backend::HardwareTextures`, it is the whole texture: the loader gives it one texel of zero in place of
    the image. Each lookup then returns `(0, 0, 0, 0)` and `true`. A read fails when `readMipLevel()` returns
    false, or when a call of the image source in the load throws an exception of each type. A read that fails
    for one mip level makes the whole texture zero. `unloadTexture()`, `unloadAll()` and an eviction free such a
    texture as each other one, and the next request reads the image again.
  - A HIP error of the texture of zeros is a HIP error of the load: the rules above hold for it, and the failed
    read has its count and its log line.

`unloadTexture()` and `updateEvictionPriority()` ignore an id that no texture has. The call makes no HIP call, and
the loader logs the first such id. A device lookup with such an id returns zero and `true`, and records no demand.
The default color of the caller is for a registered texture that is not resident yet.

The log of the loader is off by default. `hip_demand::setLogLevel(hip_demand::LogLevel::Error)` turns the error
lines on.

Registration success and ticket completion do not guarantee residency or successful sampling.

## Performance Considerations

### Request Buffer Sizing

The `maxRequests` parameter is critical for performance:

```cpp
// Worst case: every pixel requests a texture
options.maxRequests = renderWidth * renderHeight;

// Example for 1920×1080:
options.maxRequests = 1920 * 1080;  // ~8 MB GPU memory
```

**Too small** → Buffer overflow → Multiple passes to discover all textures  
**Optimal** → width×height → Single pass texture discovery  
**Too large** → Wastes GPU memory

### Memory Management

- `maxTextureBytes` is the memory budget in bytes. The default is 0, which is no limit. The number has another
  meaning in each backend:
  - Hardware loader: bytes of whole textures. The loader evicts whole textures. Set it to 50-70% of GPU memory.
  - VMM loader: bytes of tiles. The loader rounds the value down to pages of 64 KiB. A value from 1 to 65,535 throws
    `std::invalid_argument`. The tiles of one launch can go beyond the budget: see `VmmOptions::strictPhysicalLimit`.
- Enable `enableEviction` for large texture sets
- Disable eviction if working set fits in memory (faster)
- Monitor with `getStatistics()`: `residentTextureBytes` and `numResidentTextures` (hardware loader),
  `residentTileBytes` (VMM loader)

### Mip Levels

A texture has the mip levels of its image source. The loader builds no level.

- An image source with the full chain gives a texture with that chain.
- An image source with one level gives a texture with one level. Such a texture aliases when it is minified.
- An image source with a part of the chain gives a texture with that part. A lookup beyond the last level reads
  the last level.
- `createTexture(filename)` gives one level. In a build with OpenImageIO it gives the levels of the file.
- `createTextureFromMemory()` gives one level.

For an image with one level and a full chain, give the image in a `MipMapImageSource`. It builds the chain with a
box filter at the first read:

```cpp
#include "ImageSource/MipMapImageSource.h"

auto image = hip_demand::createMipMapImageSource(source);
uint32_t id = loader.createTexture(image, desc);
```

A full chain increases the memory of a texture by about 33%.

## Implementation Notes

### Architecture Comparison

| Feature | OptiX Demand Loading | HIP Demand Loader |
|---------|---------------------|-------------------|
| Granularity | 64KB tiles | Whole textures |
| Hardware | CUDA sparse textures | Standard HIP textures |
| Memory Efficiency | Excellent (sub-texture) | Good (whole texture) |
| Complexity | High | Low |
| Best For | Huge textures (8K+) | Many medium textures |
| AMD GPU Support | ❌ No | ✅ Yes |

### Key Differences from OptiX

**OptiX Approach**:
- Tile-based sparse textures (requires hardware support)
- 64KB tiles loaded on demand
- Virtual texture addressing
- CUDA-only

**Our Approach**:
- Whole-texture loading (simpler, more compatible)
- LRU eviction manages memory
- Standard HIP texture objects
- Works on all AMD GPUs with HIP support

### Image Loading Backends

The loader supports two image loading backends:

**Built-in (stb_image)**:
- Default backend, always available
- Supports: PNG, JPG, BMP, TGA, PSD, GIF
- Lightweight, no external dependencies
- UINT8 format only

**Optional (OpenImageIO)**:
- Enable with `-DUSE_OIIO=ON` during CMake configuration
- Supports: EXR, HDR, TIFF (16/32-bit), and 100+ formats
- Production-grade format handling
- Automatic format detection and conversion
- Thread-safe with statistics tracking
- Used automatically when available, falls back to stb_image

```bash
# Build with OpenImageIO support
cmake -S . -B build -DUSE_OIIO=ON
cmake --build build
```

**When to use OpenImageIO**:
- HDR/EXR workflows (VFX, film production)
- 16/32-bit per channel textures
- Advanced format requirements
- Professional production pipelines

The loader automatically tries OIIO first (if enabled), then falls back to stb_image if OIIO fails or isn't available.

### Visual Studio 2022 Support

This project uses the **HIP Module API** for Visual Studio compatibility:

- Device code compiled separately with `hipcc` to `.co` files
- Runtime loading via `hipModuleLoad` and `hipModuleLaunchKernel`
- The kernels of the VMM loader are inside the library. A client deploys no `.co` file for the loader
- Works with any CMake generator (VS, Ninja, Make)
- Custom `cmake/FindHIP.cmake` module handles compilation

See [BUILD.md](BUILD.md) for details on the Module API approach.

### Thread Safety

- `processRequests()`: Fully thread-safe with mutex protection
- Multiple loaders can coexist (use separate streams)
- Texture loading gathers metadata under lock, loads outside lock
- No race conditions in request processing

### Error Handling

All HIP API calls are checked with progressive cleanup:

```cpp
hipError_t err = hipMallocArray(&array, ...);
if (err != hipSuccess) {
    // Clean up partial allocations
    if (texObj) hipDestroyTextureObject(texObj);
    return false;
}
```

No memory leaks even on error paths.

## Project Status

### Completed Features

- ✅ Core demand loading system
- ✅ Multi-pass rendering with request recording
- ✅ LRU eviction with accurate memory tracking
- ✅ Mip levels of the image source, and `MipMapImageSource` for an image with one level (box filter)
- ✅ Thread-safe texture loading
- ✅ Comprehensive HIP error checking
- ✅ Request buffer overflow detection
- ✅ Visual Studio 2022 support (Module API)
- ✅ File and memory-based texture creation
- ✅ Flexible addressing and filtering modes

### Future Enhancements

- [ ] Parallel texture loading (multi-threaded CPU)
- [ ] Texture compression (BC/DXT formats)
- [ ] OpenEXR/HDR texture support
- [ ] Texture atlasing for small textures
- [ ] Advanced eviction (frequency-based, priority-based)
- [ ] Async texture creation (overlap with rendering)
- [ ] UDIM texture support for production rendering
- [ ] Preloading hints API

## License

MIT License - See [LICENSE](LICENSE) file for details.

## Credits

Inspired by **NVIDIA OptiX Toolkit Demand Loading**:  
https://github.com/NVIDIA/optix-toolkit/tree/master/DemandLoading

Reference implementation studied for architectural patterns, adapted for whole-texture loading on HIP/ROCm.

## Contributing

Contributions welcome! Please:

1. Fork the repository
2. Create a feature branch
3. Make your changes with tests
4. Submit a pull request

For bugs or feature requests, open an issue on GitHub.

## Contact

For questions or support:
- Open an issue on GitHub
- Check [BUILD.md](BUILD.md) for troubleshooting

---

**Built with ❤️ for the AMD GPU community**
