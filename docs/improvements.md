# Improvement Notes

## Completed Improvements

### Thread Safety (High Priority)
- ✅ **No race in a load**: The `resident` flag of a texture and the `loading` flag of an image are `std::atomic<bool>`. `loadImage()` claims an image with an atomic compare-exchange of `loading`, so two threads do not load one image at the same time.
- ✅ **One request pass**: The hardware backend does the work of a request pass in the call of `processRequests()`. It starts no thread for a pass, and the destructor waits for no pass.

### AMD GPU Optimizations (Medium Priority)
- ✅ **Wave size**: `getWaveSize()` returns `__builtin_amdgcn_wavefrontsize()` for an AMD GPU target (`__AMDGCN__`), and 64 for another target.
- ✅ **Native AMD intrinsics**: `getLaneId()` and `getActiveMask()` use `__lane_id()`, `__activemask()` and `__builtin_amdgcn_read_exec()`.
- ✅ **Improved overflow check**: Uses `__atomic_load_n` with `__ATOMIC_RELAXED` for overflow flag check.
- ✅ **Reduced redundant bounds checks**: Combined bounds check with residency check in `tex2D()` family of functions.

### Performance (Medium Priority)
- ✅ **Lock-free logging**: Replaced `std::mutex` with a spinlock using `std::atomic_flag`. Uses exponential backoff with `_mm_pause()` (MSVC/x86) or `__builtin_ia32_pause()` (GCC/Clang) to reduce cache-line contention.
- ✅ **Thread-local log buffer**: Formats messages into thread-local buffer before acquiring lock to minimize lock hold time.
- ✅ **Parallel texture loading**: Added `Internal/ThreadPool.h` with configurable worker count for concurrent I/O-bound image loading. Textures are loaded in parallel when multiple requests arrive in the same frame.
- ✅ **Pinned memory pooling**: The VMM backend takes the pinned buffers of its uploads from a pool, `vmm/PinnedUploadPool.h`. The pool uses the memory of a buffer again after the stream ran the copies from it.
- ✅ **HIP event pooling**: `vmm/HipEventPool.h` keeps HIP events for the pinned upload pool, so the pool uses each event again.

### Eviction Policy (Medium Priority)
- ✅ **Priority hints**: Inside the library, the hardware backend has an eviction priority for each texture: `Low`, `Normal`, `High` and `KeepResident`. The eviction takes the textures with a lower priority first, and it does not take a `KeepResident` texture. The public class has no function that sets the priority now, so each texture has the priority `Normal`.
- ✅ **Thrashing prevention**: Added `minResidentFrames` option (default: 3). Textures must be resident for this many frames before becoming eviction candidates, preventing rapid load-evict-reload cycles.
- ✅ **Improved eviction scoring**: Eviction now considers both priority and age (LRU within same priority tier).

### Code Quality (Low Priority)
- ✅ **Separated STB_IMAGE_IMPLEMENTATION**: Moved `#define STB_IMAGE_IMPLEMENTATION` to dedicated `stb_image_impl.cpp` file to prevent multiple definition issues when library is linked multiple times.
- ✅ **File organization**: Split `DemandTextureLoaderImpl.cpp` into modular components: `Internal/TextureMetadata.h`, `Internal/Utils.h`, `DemandTextureLoaderImpl.h`.

## Remaining Improvements

### Performance
- Consider block-level request aggregation using shared memory to further reduce global atomics.

### AMD-Specific
- Add support for BC7/DXT compressed textures which are highly efficient on AMD GPUs.
- Add image sources for the DDS and KTX formats, with the mip levels of the file.
- Consider using `hipMallocAsync`/`hipFreeAsync` with memory pools (HIP 5.3+) for texture allocations.
- Investigate Infinity Cache (L3) optimization for texture access patterns on RDNA2/3.

### Architecture
- Add per-stream DeviceContext for multi-stream rendering scenarios.

### Testing
- Add unit tests for concurrent texture creation and eviction.
- Add stress tests for loader lifetime in multi-threaded scenarios.
