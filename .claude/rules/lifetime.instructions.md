---
paths:
  - "src/DemandLoading/LoaderImpl.h"
  - "src/DemandLoading/DemandTextureLoader.cpp"
  - "src/DemandLoading/DemandTextureLoaderImpl.*"
  - "src/DemandLoading/vmm/DemandTextureLoaderImpl.*"
  - "src/DemandLoading/vmm/PageSystem.*"
  - "src/DemandLoading/vmm/Lru.h"
  - "src/DemandLoading/vmm/WhiteBlackTile.h"
  - "src/DemandLoading/Internal/HipCalls.*"
  - "src/DemandLoading/Internal/TextureMetadata.h"
---
# Residency, memory and teardown

Read `AGENTS.md` "Requests, memory, and concurrency" first. This area is High risk in
`orch-pipeline`, like `.claude/rules/sync.instructions.md`, which also applies here.

## The two backends

| | Hardware backend | VMM backend |
|---|---|---|
| Implementation | `src/DemandLoading/DemandTextureLoaderImpl.*` | `src/DemandLoading/vmm/DemandTextureLoaderImpl.*` |
| Holds | whole textures in HIP arrays and texture objects | 64 KiB tiles in virtual memory (`vmm/PageSystem.*`) |
| Evicts | whole textures, by priority and age (`minResidentFrames`) | tiles, LRU (`vmm/Lru.h`) |
| A source that cannot be opened | `createTexture()` throws and registers nothing | the texture is empty: it reads as zero and resident |
| A read that fails | the whole texture reads as zero | the tile or mip tail that failed reads as zero |

`LoaderImpl.h` is the seam between the one class (`DemandTextureLoader.cpp`) and the two
implementations. `README.md` has the full table of where the backends differ; keep it true.

## Rules

- Retain a resource until every GPU consumer and host task released it. Free or reuse memory only
  after the work of every stream that can read it completed.
- A stale handle, a stale id or an evicted texture never reads a replacement resource. An unknown
  id samples as zero and resident in the hardware backend (clients depend on it).
- The ids of one image source share its pixel memory in both backends. Keep the sharing across
  sampler variants, refresh, unload and eviction.
- Account for pending allocations, resident resources and resources that stay allocated after a
  cleanup error. `Options::maxTextureBytes` is a budget of texel payload, not a measurement of
  physical memory; keep the two apart in `Statistics` and in claims.
- Report the primary error and each cleanup error through the existing exceptions, log and
  `Statistics`. The teardown continues after a cleanup error and does not throw from a destructor.
- `abort()` (after a GPU fault) makes no HIP call, waits for no thread and frees nothing, in both
  backends; after it each function returns with no HIP call, and the destructor frees nothing
  (`DemandTextureLoader.h`). Keep all of that when you change a path that `abort()` reaches.
- HIP virtual memory on Windows (HIP 7.18, measured): `hipMemMap` and `hipMemUnmap` cost about
  0.2 ms per call whatever the size, and `hipMemUnmap` waits while any kernel of the device runs.
  Do not call them from a stream callback, and batch them; a plan that maps per tile in a hot path
  states its cost.

## Tests

- Inject allocation and HIP failures with `internal::HipCalls` (`HipOperation` values such as
  `DeviceAllocation`, `AllocateArray`, `Upload`, `FreeArray`, `Teardown`, `LoadAllocation`,
  `VmmRegistration`, `HardwareRegistration`); a new value goes at the end of the enum.
- Reach the inner state through `LoaderTestAccess.h` only.
- Eviction, shared image, refresh and teardown changes test both backends, or say why one does not
  apply (`README.md` table).
