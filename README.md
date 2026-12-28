# HIP Demand Texture Loader

**On-demand texture loading for AMD GPUs with HIP and ROCm.** The demand loading library of the NVIDIA OptiX Toolkit is the model for the design. One loader class, `hip_demand::DemandTextureLoader`, has two backends. The hardware backend holds whole textures in HIP texture objects. The VMM backend holds tiles of 64 KiB in virtual memory. A client selects the backend in the options of the loader. The build supports Visual Studio 2022 through the HIP Module API.

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![HIP SDK](https://img.shields.io/badge/HIP%20SDK-10.3.0a20261124+-green.svg)](https://rocmdocs.amd.com/)
[![C++17](https://img.shields.io/badge/C%2B%2B-17-orange.svg)](https://en.cppreference.com/w/cpp/17)

## Features

- ✅ **On-Demand Loading**: A registration reads no pixel. The loader reads the pixels that a launch requests
- ✅ **One Class, Two Backends**: `Options::backend` selects the hardware backend or the VMM backend. The client code is the same for both
- ✅ **Memory Budget**: `Options::maxTextureBytes` is one field in bytes. The hardware backend evicts whole textures, and the VMM backend evicts tiles
- ✅ **Mip Levels**: A texture has the mip levels of its image source. `createMipMapImageSource()` builds a chain with a box filter for an image with one level
- ✅ **Multi-Pass Rendering**: A launch records what is missing. The request pass loads it, and the next launch samples it
- ✅ **Loader Threads**: The loader reads the images on threads of its own. `Options::maxThreads` sets their number
- ✅ **Visual Studio 2022**: Full support via HIP Module API
- ✅ **Errors**: A function reports an error with a standard exception. A failure on a thread of the loader goes to the log and into the statistics
- ✅ **Request Overflow**: The hardware backend reports a launch with more requests than `Options::maxRequests` in `Statistics::requestOverflow`
- ✅ **Image Sources**: The loader reads each image through the interface `hip_demand::ImageSource`. A build with OpenImageIO has an image source for files (EXR, HDR, TIFF and more)
- ✅ **Unit Tests**: A test suite with Google Test

## Quick Start

### Windows (Visual Studio 2022)

**Using vcpkg (Recommended)**:
```powershell
# Set your supported HIP SDK path. CMake downloads vcpkg and dependencies.
$env:HIP_PATH = "C:\path\to\hip-sdk" # 10.3.0a20261124 or newer
$env:PATH = "$env:HIP_PATH\bin;$env:PATH"
cmake -B build -S . -G "Visual Studio 17 2022" -A x64 `
      -DBUILD_EXAMPLES=ON -DUSE_OIIO=ON
cmake --build build --config Release
cmake --build build --config Debug
# An example loads its kernels file from the current folder.
Push-Location build\Release
.\texture_loader_example.exe
Pop-Location
```

The pinned [vcpkg manifest](vcpkg.json) always supplies stb, adds OpenImageIO
only with `USE_OIIO=ON` (default OFF), and GoogleTest only with `BUILD_TESTS=ON`.
Both Debug and Release dependencies are built. Git, a host compiler and ROCm/HIP
must already be installed. Existing vcpkg installations can be selected using
`VCPKG_ROOT`; use `USE_VCPKG=OFF` for system or manually built dependencies.

**Basic Build (without OpenImageIO)**:
```powershell
# Set HIP_PATH
$env:HIP_PATH = "C:\path\to\hip-sdk" # 10.3.0a20261124 or newer

# Build (library only)
cmake -S . -B build -G "Visual Studio 17 2022" -A x64
cmake --build build --config Release

# Build with examples
cmake -S . -B build -G "Visual Studio 17 2022" -A x64 -DBUILD_EXAMPLES=ON
cmake --build build --config Release
Push-Location build\Release
.\texture_loader_example.exe
Pop-Location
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

# With examples. An example loads its kernels file from the current folder.
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DBUILD_EXAMPLES=ON
cmake --build build
(cd build && ./texture_loader_example)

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

1. **`DemandTextureLoader`**: The host class. It registers the images, prepares each launch and loads what a launch requested
2. **`DeviceContextBlock`**: The device context of the loader for one launch, with a backend tag. The client gives it to its kernels
3. **`TextureSampling.h` and `VmmTextureSampling.h`**: The device lookups of the hardware backend and of the VMM backend. A lookup examines the residence and records a request
4. **`ImageSource`**: The interface through which the loader reads the pixels of an image

### How It Works

```
┌─────────────────┐
│ Create Textures │  (Not loaded yet)
│ (register only) │
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│ Launch Prepare  │  Fill the device context block
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│  Render Kernel  │  Sample textures
│                 │  → Record what is missing
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│Process Requests │  Load what the launch requested:
│                 │  whole textures, or tiles
└────────┬────────┘
         │
         ▼
    (Repeat until a launch requests nothing)
```

## Building

See [BUILD.md](BUILD.md) for comprehensive build instructions including:
- Prerequisites and dependencies
- Windows Visual Studio 2022 setup
- Linux build instructions  
- HIP Module API configuration
- The example programs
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

The comments of the public headers are the contract. If this document and a header differ, the header is correct.

| Header | What it has |
|---|---|
| `DemandLoading/DemandTextureLoader.h` | `DemandTextureLoader`, `Options`, `TextureDescriptor`, `Statistics`, `Ticket` |
| `DemandLoading/DeviceContextBlock.h` | `Backend`, `DeviceContextBlock`, `matches()` |
| `DemandLoading/TextureSampling.h` | The device lookups of the hardware backend |
| `DemandLoading/VmmTextureSampling.h` | The device lookups of the VMM backend |
| `DemandLoading/Logging.h` | `setLogLevel()` and `LogLevel` |
| `ImageSource/ImageSource.h` | `ImageSource`: see [docs/ImageSource.md](docs/ImageSource.md) |

### DemandTextureLoader

| Function | What it does |
|--------|-------------|
| `DemandTextureLoader( options )` | Creates the loader of `options.backend`, for the HIP device that is current |
| `~DemandTextureLoader()` | Frees each resource of the loader. After `abort()` it frees nothing |
| `createTexture( image, desc )` | Registers an image source and returns the id of its texture. The first id is 0, and each new id is the last one plus 1 |
| `launchPrepare( stream, block )` | Prepares the next launch and fills a `DeviceContextBlock` |
| `processRequests( stream, block )` | Starts the request pass for the launch that used the block, and returns its `Ticket` |
| `getStatistics()` | Returns the counters of the loader as one `Statistics` struct. The call makes no HIP call |
| `unloadTexture( id )` | Frees the memory of one texture. The texture stays registered and keeps its id. A launch that samples it requests it again |
| `unloadAll()` | Does `unloadTexture()` for each texture that is registered |
| `abort()` | Stops the loader after a GPU fault. See "abort()" |
| `isAborted()` | Returns true after `abort()` |

- A loader has no copy.
- `createTexture()` gives `InvalidTextureId` (`UINT32_MAX`) to no texture.
- The constructor refuses a client that was compiled with another `InterfaceVersion` of the header. It throws `std::invalid_argument`.
- Two loaders can be alive in one process, also one of each backend. Each loader has its own ids. Give each loader a stream of its own, as the contract tests do.

Do these steps before the destructor of a loader that is not aborted:

1. Complete the ticket of each pass with `Ticket::wait()`.
2. Synchronize the stream of the loader. The loader queues copies and kernels of its own on that stream.
3. Make sure that no other thread is inside a function of the loader.

The destructor does not make sure of these steps. Without them, work that is still queued uses memory that the destructor frees.

- The loader keeps each image source until the loader is destroyed. The code of an image source must stay loaded for that time.
- The DLL of the loader must stay loaded until the loader and each ticket are destroyed.

### Options

```cpp
struct HardwareOptions
{
    uint32_t minResidentFrames = 3;
};

struct VmmOptions
{
    uint32_t maxVirtualPages         = 4 * 1024 * 1024;
    bool     strictPhysicalLimit     = false;
    uint32_t maxEvictedPages         = 8192;
    bool     enableCascades          = false;
    bool     coalesceWhiteBlackTiles = false;
    bool     preloadTextures         = false;
};

struct Options
{
    Backend  backend         = Backend::HardwareTextures;
    uint32_t maxTextures     = 4096;
    uint32_t maxRequests     = 8192;
    size_t   maxTextureBytes = 0;
    bool     enableEviction  = true;
    uint32_t maxThreads      = 0;

    HardwareOptions hardware;
    VmmOptions      vmm;
};
```

| Field | Meaning |
|---|---|
| `backend` | The backend of the loader: `Backend::HardwareTextures` or `Backend::Vmm` |
| `maxTextures` | The most textures that the loader can register. 1 or more. VMM backend: 1,048,576 at the most |
| `maxRequests` | The most requests that one request pass takes from one launch. 1 or more. See "The Request List" |
| `maxTextureBytes` | The memory budget of the textures, in bytes. 0 is no limit. See "The Memory Budget" |
| `enableEviction` | The loader evicts to stay in the budget |
| `maxThreads` | The number of threads that load textures. 0 lets the backend select the number. Hardware backend: half of the hardware threads, and 16 threads at the most. VMM backend: the number of the hardware threads |
| `hardware.minResidentFrames` | The loader does not evict a texture that became resident less than this number of launches before |
| `vmm.maxVirtualPages` | The pages of 64 KiB of virtual addresses that the loader reserves for the tiles of all textures. 1 to 16,777,216. The default reserves 256 GiB of addresses |
| `vmm.strictPhysicalLimit` | The loader refuses the requests that do not fit the budget. See "The Memory Budget" |
| `vmm.maxEvictedPages` | The most tiles that one pass can evict. With 0 the loader evicts nothing |
| `vmm.enableCascades` | A texture gets the virtual pages of its mip levels on demand, from the mip tail up |
| `vmm.coalesceWhiteBlackTiles` | The tiles that are all white or all black share one physical page for each texel value |
| `vmm.preloadTextures` | The first `launchPrepare()` after a registration opens the image and loads its metadata and its mip tail |

- The hardware backend ignores the group `vmm`, and the VMM backend ignores the group `hardware`. A backend does not examine the group of the other backend.
- The constructor throws `std::invalid_argument` for a value of `backend` that names no backend, and for `maxTextures` or `maxRequests` of 0. It throws before its first HIP call.
- The comments of `VmmOptions::maxVirtualPages` in the header have the limits of the HIP runtime for the reserved addresses.

### The Memory Budget

`Options::maxTextureBytes` is the memory budget of the textures, in bytes. 0 is no limit, and 0 is the default. The number has another meaning in each backend.

| | Hardware backend | VMM backend |
|---|---|---|
| What the bytes are | The texels of the whole textures that are resident, with each mip level. The pixels that the ids of one image source share count one time | The tiles and the mip tails that are mapped, in pages of 64 KiB |
| How the loader takes the value | As it is | Rounded down to pages of 64 KiB. For a value from 1 to 65,535 the constructor throws `std::invalid_argument` |
| What the loader evicts | Whole textures, least recently used first. A request pass evicts before it loads | Tiles that the last launch did not read, least recently used first. The next pass serves the requests that they make room for |
| What is not evicted | A texture that the pass loads, a texture that another thread loads, and a texture that became resident less than `hardware.minResidentFrames` launches before | A tile that the last launch read. The metadata of a texture |
| When the memory goes beyond the budget | The pass loads each texture that it has a request for, with or without room in the budget | The tiles that one launch read do not fit. The loader then maps beyond the budget. With `vmm.strictPhysicalLimit` it refuses these requests |
| With `enableEviction` false | The budget does nothing | The loader evicts nothing. It maps beyond the budget, or it refuses the requests with `vmm.strictPhysicalLimit` |
| The fields of `Statistics` | `residentTextureBytes`, `numResidentTextures` | `residentTileBytes`, `peakResidentTileBytes`, `numEvictions`, `numDeniedRequests`, `budgetExhausted` |

- Hardware backend: the budget is no hard limit. If one launch requests more textures than the budget has room for, the loader holds all of them.
- VMM backend: with `vmm.strictPhysicalLimit`, `Statistics::budgetExhausted` is true after a pass that refused requests and had no tile to evict. A client that launches until nothing is requested must stop on it.
- VMM backend: with a budget, each tile has a memory mapping of its own. With no limit, the loader maps the tiles of a pass in runs.

### TextureDescriptor

```cpp
struct TextureDescriptor
{
    hipTextureAddressMode addressMode[2]   = { hipAddressModeWrap, hipAddressModeWrap };
    hipTextureFilterMode  filterMode       = hipFilterModeLinear;
    hipTextureFilterMode  mipmapFilterMode = hipFilterModeLinear;
    bool                  normalizedCoords = true;
    bool                  sRGB             = false;
    unsigned int          maxAnisotropy    = 16;
};
```

- Each backend obeys each field. The descriptor has no field that only one backend has.
- The descriptor has no field for the mip levels. A texture has the mip levels of its image source, and no backend builds a level. See "Mip Levels".
- `sRGB` says that the image is sRGB encoded. The sampler gives linear values. VMM backend: only for an image of `HIP_AD_FORMAT_UNSIGNED_INT8`.
- `maxAnisotropy` is the most samples along the long axis of the footprint of a pixel, 1 to 16. 1 selects isotropic filtering. The default is 16, as in the OptiX Toolkit. The loader clamps another value: 0 gives 1, and a value above 16 gives 16.
- Hardware backend: the texture object has `maxAnisotropy`, so `tex2DGrad()` filters anisotropically. With linear filtering, HIP sharpens the blend between mip levels, also for `tex2DLod()` at a fractional level. This occurs at each ratio, also at 1, and it is much stronger at 4 or more. With the default of 16 on gfx1201, levels 0.25 and 0.75 do not blend: they give the same result as the point mip filter. `tex2DGradLinearMip()` blends the levels linearly. These results are from HIP SDK 10.3.0a20261124 on Windows.
- Hardware backend: the HIP SDK must have texture anisotropy (10.3.0a20261124 or newer). With an older runtime, HIP returns `hipErrorNotSupported` and textures fail to load.
- A function that takes a descriptor examines it first. An address mode or a filter mode that HIP does not name gives `std::invalid_argument`. The call registers nothing and uses no id.

### Statistics

`getStatistics()` returns one struct for both backends. A field that a backend does not count is 0 or false for that backend.

| Field | Backend | Meaning |
|---|---|---|
| `numTextures` | Both | The textures that are registered |
| `numImageSources` | Both | The different image sources of these textures. Two ids of one image source count one time |
| `numFailedOpens` | VMM | The textures whose image did not open. Each such texture is empty. The hardware backend gives 0: its `createTexture()` throws |
| `numFailedReads` | Both | The reads that the image source failed. What failed is resident and reads as zero |
| `numFailedRequests` | Both | The requests that a thread of the loader left with a HIP error or a limit. Such a request is not resident, and the next launch requests it again |
| `numResidentTextures` | Hardware | The textures that are resident now |
| `residentTextureBytes` | Hardware | The bytes of the texels of the resident textures. `Options::maxTextureBytes` limits this number |
| `numRequests` | Hardware | The requests of the last launch, as the device counted them. The number can be more than `Options::maxRequests` |
| `requestOverflow` | Hardware | The last launch had more requests than `Options::maxRequests` |
| `numTilesRead`, `numBytesRead`, `readTime` | VMM | The tiles and the bytes that the image sources read, and the time of these reads in seconds |
| `virtualTextureBytes` | VMM | The bytes of each mip level of each image source |
| `deviceMemoryUsed` | VMM | The device memory of the loader: the pages of the tiles and the buffers of the loader |
| `bytesTransferredToDevice` | VMM | The bytes of the tiles and the mip tails that the loader copied to the device |
| `numEvictions` | VMM | The tiles that the loader evicted |
| `residentTileBytes`, `peakResidentTileBytes` | VMM | The memory of the tiles that are mapped now, and the largest value so far. `Options::maxTextureBytes` limits this number |
| `numDeniedRequests` | VMM | The requests for a tile that a pass did not serve because the budget had no room, over all passes |
| `budgetExhausted` | VMM | The last pass refused requests and had no tile to evict |
| `numUnloadedPages` | VMM | The tiles and the mip tails that `unloadTexture()` and `unloadAll()` took |

- The call takes a lock of the loader. It waits while another thread is inside a function of the loader that holds that lock.
- While a request pass is in work, the fields are not from one moment: the loader reads them one after the other.
- VMM backend: the call reads the info and the counters of each image source, also of an image that the loader did not open yet. See [docs/ImageSource.md](docs/ImageSource.md), "Threads".

### Ticket

`processRequests()` returns a `hip_demand::Ticket` for each backend. A copy of a ticket shares its state.

| Function | What it does |
|---|---|
| `numTasksTotal()` | Returns the number of requests of the pass. 0 says that the launch requested nothing. VMM backend: -1 while the pass does not know the number yet |
| `numTasksRemaining()` | Returns the number of requests that are not done. 0 says that the ticket is complete |
| `wait( event )` | Waits until the pass is complete. With an event, it then records the event on the stream of the pass |

- Hardware backend: the pass does its work in the call, so `processRequests()` returns a complete ticket. The loader starts no thread for a pass.
- VMM backend: the pass runs on the threads of the loader, and the ticket completes later.
- Call `wait()` before the next `launchPrepare()`.
- A complete ticket says that the pass is at its end. It does not say that a texture is resident: a request can fail, or wait for a later pass.
- Each ticket completes, also the ticket of a pass that fails, and each ticket of an aborted loader.
- A ticket can live longer than its loader. The stream of the pass must be valid for a `wait()` with an event.
- After `abort()`, `wait()` records nothing and makes no HIP call.

### abort()

`abort()` stops the loader after a GPU fault. After such a fault, a HIP call can stay with no return.

- `abort()` makes no HIP call, waits for no thread and frees nothing. It completes each ticket, so that `Ticket::wait()` returns.
- The rule for the client: call no function of the loader after `abort()`.
- A function that is called after `abort()` makes no HIP call. `launchPrepare()` leaves the block as it is. `processRequests()` returns a complete ticket with no request. `unloadTexture()` and `unloadAll()` do nothing.
- `getStatistics()` and `createTexture()` make no HIP call after `abort()`, but they take a lock of the loader. If another thread holds that lock inside a HIP call that does not return, these two functions do not return.
- The destructor of an aborted loader frees nothing: the memory of the loader is lost. To get the memory back, destroy the loader and do not call `abort()`.
- `abort()` cannot stop a thread that is inside a HIP call or inside a read of an image source. A thread that is inside a function of the loader ends that function, with each HIP call that the function has left.
- After `abort()` the threads of the loader are not stopped. The DLL of the loader and the code of the image sources must then stay loaded until the process ends.

### Device-Side API

A kernel takes the typed context out of the block and gives it to a lookup. The two headers have lookups with the same names and with other signatures.

| | `DemandLoading/TextureSampling.h` | `DemandLoading/VmmTextureSampling.h` |
|---|---|---|
| Backend | Hardware | VMM |
| Namespace | `hip_demand` | `hip_demand::vmm` |
| The context | `hip_demand::deviceContext( block )` | `hip_demand::vmm::deviceContext( block )` |
| Lookups | `tex2D()`, `tex2DLod()`, `tex2DGrad()`, `tex2DCubic()`, `tex2DGradLinearMip()`, `pagingMapOrRequest()` | `tex2D()`, `tex2DLod()`, `tex2DGrad()`, `tex2DCubic()`, `tex2DGradLinearMip()`, `tex2DGradUdim()` |
| The sample types | `float4`. The template forms also give `float` and `float2` | `float`, `float2`, `float3`, `float4` |
| How a lookup says "resident" | The functions with a result argument return a `bool`. The template forms write to a `bool*` | Each lookup writes to a `bool&` |
| A texture that is not resident | The lookup records a request. The result is the default color of the call | The lookup records a request. The value is not the sample of the texture |
| An id that no texture has | Zero in each channel, "resident", and no request | The same |
| A texture that reads as zero | Zero in each channel, and "resident" | The same |
| The filter | The texture unit of the GPU. `tex2DCubic()` and `tex2DGradLinearMip()` filter in software | Software, in the kernel |

The hardware header in more detail:

```cpp
// The forms with a result argument. The default color is magenta: (1, 0, 1, 1).
float4 color;
bool   resident = hip_demand::tex2D( context, textureId, u, v, color );
resident        = hip_demand::tex2DLod( context, textureId, u, v, lod, color );
resident        = hip_demand::tex2DGrad( context, textureId, u, v, ddx, ddy, color );

// The template forms, with the call shapes of the OptiX Toolkit. A sample that is not resident is (1, 0, 1, 0).
color = hip_demand::tex2DGrad<float4>( context, textureId, u, v, ddx, ddy, &resident );

// The sampler record of a texture, and the mip level of a footprint.
const auto* sampler =
    reinterpret_cast<const hip_demand::TextureSampler*>( hip_demand::pagingMapOrRequest( context, textureId, &resident ) );
if( sampler )
{
    const float level = getMipLevel( ddx, ddy, sampler->width, sampler->height, 1.0f / sampler->desc.maxAnisotropy );
    resident          = hip_demand::tex2DLod( context, textureId, u, v, level, color );
}
```

- `pagingMapOrRequest()` returns the device address of the `TextureSampler` record, or it records a request and returns 0.
- `getMipLevel()` is in the global namespace in `ShaderUtil/TextureUtil.h`, as in the OptiX Toolkit.
- `DeviceContext::maxTextures` is the number of registered textures. It is not `Options::maxTextures`. An id at or above it is an id that no texture has.
- `tex2DGrad()` uses the anisotropic filter of the texture object. A client that wants a linear blend between mip levels reads `desc.maxAnisotropy` of the sampler record and gives it to `tex2DGradLinearMip()`, which takes the anisotropic samples in software.
- The hardware backend stores whole textures. A resident sampler has each mip level resident, `mipTailFirstLevel` is 0, and `isSparseTexture` is 0.
- The hardware backend does not publish base-color pages. There is no `getBaseColor`.

The VMM header in more detail:

```cpp
bool   resident = false;
float4 color    = hip_demand::vmm::tex2D<float4>( context, textureId, u, v, resident );
color           = hip_demand::vmm::tex2DLod<float4>( context, textureId, u, v, lod, resident );
color           = hip_demand::vmm::tex2DGrad<float4>( context, textureId, u, v, ddx, ddy, resident );
color           = hip_demand::vmm::tex2DGradLinearMip<float4>( context, textureId, u, v, ddx, ddy, maxAnisotropy, resident );
color           = hip_demand::vmm::tex2DCubic<float4>( context, textureId, u, v, ddx, ddy, filterMode, resident );
```

- `tex2DGradLinearMip()` and `tex2DCubic()` give the filtering of the functions with the same names in `TextureSampling.h`. A renderer then gets the same filtering from both backends.
- `tex2DGradUdim()` samples a UDIM grid. The public class has no function that registers a grid now: see "Not in the Public Class Now".

### Error Handling

A function of the loader reports an error with a standard exception:

- `std::invalid_argument` for a wrong option or argument.
- `std::runtime_error` for a HIP error or a limit.

The functions that throw are the constructor, `createTexture()`, `launchPrepare()` and `processRequests()`. The loader has no error code and no "last error". `std::bad_alloc` leaves each function as it is.

```cpp
try
{
    hip_demand::DemandTextureLoader loader( options );
    const uint32_t                  textureId = loader.createTexture( image, hip_demand::TextureDescriptor{} );
    // Publish the id to the sampler table of the application.
}
catch( const std::invalid_argument& e )
{
    std::cerr << "Wrong option or argument: " << e.what() << "\n";
}
catch( const std::runtime_error& e )
{
    std::cerr << "HIP error or limit: " << e.what() << "\n";
}
```

An error on a thread of the loader cannot reach the caller:

- The loader writes it to its log one time for each texture.
- `Statistics::numFailedRequests` counts it.
- The request is not resident, and the next launch requests it again. A count that grows with each launch says that the cause stays.
- Hardware backend: a pass loads one texture on the thread of the caller, and two or more textures on the threads of the loader. So the same HIP error throws from `processRequests()` for a pass with one texture, and goes to the log for a pass with more. A client must handle both.
- VMM backend: the requests of a pass run on the threads of the loader. Only an error on the thread of the caller throws from `processRequests()`.

The constructor:

- `Options::backend` must name a backend. `Backend::None` and each other value throw `std::invalid_argument` before the first HIP call.
- `maxTextures` and `maxRequests` must each be 1 or more.
- A field of the selected backend outside its range throws `std::invalid_argument` before the first HIP call.
- A HIP error throws `std::runtime_error`. A device with no virtual memory management throws `std::runtime_error` for `Backend::Vmm`.
- A constructor that throws leaves no HIP resource and no thread.

A registration:

- `createTexture()` returns the id as `uint32_t`. Texture zero is valid.
- A call that throws registers nothing: it uses no id.
- `createTexture()` throws `std::invalid_argument` for no image source and for a wrong descriptor.
- When `Options::maxTextures` textures exist, each call throws `std::runtime_error`, also for an image source that is registered. Each call needs a new id, and the loader does not use an id again.
- Hardware backend: the first registration with an image source opens the image. An image that does not open gives `std::runtime_error`. Metadata that is not valid gives `std::invalid_argument`.
- VMM backend: a registration does not open the image. An image that does not open later makes the texture empty: see "Where the Backends Differ".

A launch and its request pass:

- `launchPrepare()` throws `std::runtime_error` for a HIP error.
- `processRequests()` throws `std::invalid_argument` for a block that it refuses.
- `processRequests()` throws `std::runtime_error` for a HIP error or a limit on the thread of the caller.
- A read that the image source failed does not throw, in each backend. What failed is resident and reads as zero, and `Statistics::numFailedReads` counts it. The loader logs it one time for the texture, at the level `Warn`. No launch requests it again, so the launches of a client come to their end.
- A read fails in two cases: the read function of the image source returns false, or it throws an exception. The type of the exception makes no difference.

`unloadTexture()` ignores an id that no texture has. The call makes no HIP call, and the loader logs the first such id.

By default the loader writes no log. After `hip_demand::setLogLevel( hip_demand::LogLevel::Error )` of `DemandLoading/Logging.h`, it writes its error lines. The log goes to the standard error stream.

### Where the Backends Differ

One class cannot hide each difference of the two backends. The table has the common rule for each case, and what each backend does.

| Topic | The rule | Hardware backend | VMM backend |
|---|---|---|---|
| When an image is opened | In `createTexture()`, or later | The first `createTexture()` with the image source opens the image. A later call with the same image source makes no call of the source | The loader opens the image after the first launch that samples one of its textures, or in `launchPrepare()` with `vmm.preloadTextures`. It opens the image one time |
| A source that cannot be opened | No endless loop | `createTexture()` throws, and it registers nothing | The texture is empty: a lookup returns zero and says "resident", and no launch requests the texture again. The loader logs the failure one time, and `Statistics::numFailedOpens` counts the texture |
| A read that fails | No endless loop. What failed is resident and reads as zero | The whole texture reads as zero, also after a failed read of one mip level only | The tile or the mip tail that failed reads as zero |
| Two calls with one image source | A new id for each call. The image is shared: the loader reads it and holds it on the device one time. Each id samples with its own descriptor | Each id has a texture object of its own on the pixels of the image. See the notes below for `sRGB` | The loader reads, copies and maps each tile and each mip tail one time. A tile that one id loaded is resident for the other |
| When an unload frees memory | At the latest in the `launchPrepare()` of the next launch. Complete the ticket of the last pass before that call | In the call, with HIP calls. While another thread loads the image in a request pass, the memory goes at the end of that load | In the next `launchPrepare()`. The call makes no HIP call. While a ticket is not complete, the unload waits for a later `launchPrepare()` |
| `abort()` | No HIP call. Nothing is called after it | No ticket is in work: a pass does its work in the call of `processRequests()` | `abort()` completes each ticket that is in work |
| What a complete ticket means | The pass is at its end. It does not say that a texture is resident | `processRequests()` returns a complete ticket | The ticket completes at the end of the work of the loader threads |
| The memory budget | One field in bytes, `Options::maxTextureBytes` | Bytes of whole textures | Bytes of tiles. See "The Memory Budget" |
| What a request is | One entry of the request list of a launch | One texture | One resource: a tile, a mip tail, the metadata of a texture or a cascade |
| More requests than `Options::maxRequests` | The requests that have no room are lost. A later launch records them again | `Statistics::requestOverflow` is true, and the loader logs a line at the level `Warn` | The statistics give no sign |
| An error on a thread of the loader | The log, one time for each texture, and `Statistics::numFailedRequests` | Only for a pass that loads two or more textures | For each request of a pass |
| The blend between mip levels | A fractional level blends two mip levels | With linear filtering, HIP sharpens the blend, also for `tex2DLod()` at a fractional level, much more with `maxAnisotropy` 4 or more (the default is 16). `tex2DGradLinearMip()` prevents this. `maxAnisotropy = 1` only decreases it | `tex2DLod()` ignores `maxAnisotropy` |
| What the device needs | - | HIP texture objects and texture anisotropy | HIP virtual memory management |
| The kernels of the loader | The client deploys no kernels file for the loader | The loader has no kernel of its own | The kernels are inside the DLL. No file goes beside it |

Notes:

- The same image source is the same `ImageSource` object. `getHash()` has no part, and the loader does not call it. A wrapper around a source is another image source.
- `unloadTexture()` of one id frees the memory of each id of its image source. The other ids request it again.
- Hardware backend: a load of the pixels of an image makes each id resident that is registered for the image at that time. The first launch that samples a later id of the image requests that id, and the loader then reads nothing.
- Hardware backend and `sRGB`: an image of `HIP_AD_FORMAT_UNSIGNED_INT8` shares its pixels between its ids with `TextureDescriptor::sRGB` and its ids without it. For another format the loader converts the pixels from sRGB itself. The ids of such an image with `sRGB` and its ids without it then have pixels of their own.
- VMM backend: an image that did not open stays empty until the loader is destroyed. The loader does not open it again, also not after `unloadTexture()`.
- Hardware backend: `unloadTexture()`, `unloadAll()` and an eviction free a texture that reads as zero, and the next request reads the image again.

### Not in the Public Class Now

These functions are not in the public class now. They come later:

- **UDIM.** A function that registers a grid of images as one texture. The device header of the VMM backend has the lookup `vmm::tex2DGradUdim()` already.
- **A texture from a file name.** In a build with OpenImageIO, `createImageSource( filename )` makes an image source for a file, and `createTexture()` takes it.
- **A texture from pixels in memory.** The client gives the pixels in an image source of its own. [docs/ImageSource.md](docs/ImageSource.md) has an example of such a class.
- **The controls of the eviction.** A priority for each texture. For a loader that exists: a change of the budget, and a switch for the eviction. `Options::maxTextureBytes` and `Options::enableEviction` set the budget and the switch for the life of the loader.

## Performance Considerations

### The Request List

`Options::maxRequests` is the most requests that one request pass takes from one launch.

- If a launch records more requests, the requests that have no room are lost. A later launch records them again, so the render needs more passes.
- Hardware backend: a request is one texture. After a `launchPrepare()`, each texture takes one entry of the list at the most, however many lanes and waves sample it.
- Hardware backend: a list with an entry for each texture of the loader has room for each request:

```cpp
options.maxRequests = options.maxTextures;
```

- Hardware backend: the request list has 4 bytes for each entry, on the device and in pinned host memory. `Statistics::requestOverflow` and `Statistics::numRequests` show a list that is too small.
- VMM backend: a request is one resource. A resource is a tile, a mip tail, the metadata of a texture or a cascade.

### Memory

- "The Memory Budget" says what `Options::maxTextureBytes` means in each backend.
- With no budget (`maxTextureBytes` of 0) the loader evicts nothing.
- Monitor the memory with `getStatistics()`: `residentTextureBytes` and `numResidentTextures` (hardware backend), `residentTileBytes` and `peakResidentTileBytes` (VMM backend).

### Mip Levels

A texture has the mip levels of its image source. No backend builds a level.

- An image source with the full chain gives a texture with that chain.
- An image source with one level gives a texture with one level. Such a texture aliases when it is minified.
- An image source with a part of the chain gives a texture with that part. A lookup beyond the last level reads the last level.

For an image with one level and a full chain, give the image in a `MipMapImageSource`. It builds the chain with a
box filter at the first read:

```cpp
#include "ImageSource/MipMapImageSource.h"

auto image = hip_demand::createMipMapImageSource( source );
uint32_t id = loader.createTexture( image, desc );
```

A full chain increases the memory of a texture by about 33%.

## Implementation Notes

### The Two Backends and the OptiX Toolkit

| | OptiX Toolkit Demand Loading | Hardware backend | VMM backend |
|---------|---------------------|-------------------|-------------------|
| What is loaded | 64KB tiles | Whole textures | Tiles of 64 KiB, and one mip tail for each texture |
| Where the pixels are | CUDA sparse textures | HIP texture objects | Pages of virtual memory that the loader maps |
| AMD GPU | ❌ No | ✅ Yes | ✅ Yes, on a device with HIP virtual memory management |

- The hardware backend needs the device memory of each whole texture that a launch samples.
- The VMM backend needs the device memory of the tiles that a launch samples.

### Image Sources

The loader reads each image through `hip_demand::ImageSource`. [docs/ImageSource.md](docs/ImageSource.md) has the rules for an image source.

**With OpenImageIO** (`-DUSE_OIIO=ON`):
- The library has `OIIOReader`, an image source for a file. `createImageSource( filename )` makes one.
- OpenImageIO reads EXR, HDR, TIFF (16/32-bit) and more formats.

```bash
# Build with OpenImageIO support
cmake -S . -B build -DUSE_OIIO=ON
cmake --build build
```

**Without OpenImageIO** (the default):
- The library has no image source for a file. The client writes an image source of its own.
- `MipMapImageSource` and `TiledImageSource` are in each build. They give a mip chain and tiles to an image source that has none.

### Visual Studio 2022 Support

This project uses the **HIP Module API** for Visual Studio compatibility:

- Device code compiled separately with `hipcc` to `.co` files
- Runtime loading via `hipModuleLoad` and `hipModuleLaunchKernel`
- The kernels of the VMM backend are inside the library. A client deploys no `.co` file for the loader
- Works with any CMake generator (VS, Ninja, Make)
- Custom `cmake/FindHIP.cmake` module handles compilation

See [BUILD.md](BUILD.md) for details on the Module API approach.

### Threads

- Use one stream for the launches of one loader. The loader is not made for more than one stream.
- Complete the ticket of a pass before the next `launchPrepare()`.
- The loader reads the images on threads of its own. An image source must be safe to call from more than one thread at the same time.
- `abort()` can come from each thread, also while another thread is inside a function of the loader.
- Before the destructor, make sure that no other thread is inside a function of the loader.

### HIP Errors

What a HIP error leaves:

- A constructor that throws leaves no HIP resource and no thread.
- A registration that throws registers nothing.
- A load that fails with a HIP error leaves its texture not resident, and a later request loads it again.

## Project Status

### Completed Features

- ✅ One loader class for the hardware backend and the VMM backend
- ✅ Multi-pass rendering with request recording
- ✅ A memory budget, with the eviction of whole textures (hardware backend) and of tiles (VMM backend)
- ✅ Mip levels of the image source, and `MipMapImageSource` for an image with one level (box filter)
- ✅ Image reads on the threads of the loader
- ✅ Standard exceptions for the errors of each function
- ✅ Request overflow detection (hardware backend)
- ✅ Visual Studio 2022 support (Module API)
- ✅ Address modes and filter modes for each texture
- ✅ An image source for files, with OpenImageIO

### Future Enhancements

- [ ] The functions of "Not in the Public Class Now"
- [ ] Texture compression (BC/DXT formats)
- [ ] Texture atlasing for small textures

## License

MIT License - See [LICENSE](LICENSE) file for details.

## Credits

Inspired by **NVIDIA OptiX Toolkit Demand Loading**:  
https://github.com/NVIDIA/optix-toolkit/tree/master/DemandLoading

Reference implementation studied for architectural patterns, adapted for HIP/ROCm.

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
