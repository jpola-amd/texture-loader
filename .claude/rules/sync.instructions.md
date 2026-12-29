---
paths:
  - "src/DemandLoading/Ticket.cpp"
  - "src/DemandLoading/TicketImpl.h"
  - "src/DemandLoading/Logging.cpp"
  - "src/DemandLoading/Internal/ThreadPool.h"
  - "src/DemandLoading/vmm/RequestProcessor.*"
  - "src/DemandLoading/vmm/HipEventPool.h"
  - "src/DemandLoading/vmm/PinnedUploadPool.h"
---
# Requests, threads and stream order

Read `AGENTS.md` "Requests, memory, and concurrency" first. This area is High risk in
`orch-pipeline`: the user reads these files, `test-author` writes the tests and
`high-risk-reviewer` reviews the slice. Its mistakes show as a hang, a race or a texture that
samples stale memory in a renderer, often only under load.

## The request pass

Trace every change through the whole path: the kernel records a request → `processRequests()`
reads the requests of the launch → the image is read → uploaded → published → the next
`launchPrepare()` gives the client a block that samples it → eviction and retirement.

- The hardware backend does the work of a pass in the call of `processRequests()`
  (`src/DemandLoading/DemandTextureLoaderImpl.cpp`). Its reads run on `Internal/ThreadPool.h`.
- The VMM backend plans the pass in a stream callback and runs the requests on its own workers
  (`vmm/RequestProcessor.*`); the uploads take pinned buffers from `vmm/PinnedUploadPool.h`, which
  uses a buffer again only after its HIP event (`vmm/HipEventPool.h`) completed.
- `Ticket` (`TicketImpl.h`, `Ticket.cpp`) is the one end of a pass for both backends. A completed
  ticket says the pass ended, not that every requested texture is resident.

## Rules

- Publish device-visible state only after its uploads completed in stream order. Never publish from
  a host thread what a stream has not finished writing.
- A stream callback (`hipLaunchHostFunc`) makes no HIP call that waits for a stream or the device,
  and takes no lock that a thread waiting on that stream holds.
- Every thread has an owner that joins it. The destructor ends the threads in a known order.
  `abort()` makes no HIP call and waits for no thread, in both backends; it completes each ticket
  so that `Ticket::wait()` returns.
- State shared between threads is either atomic with the memory order written next to it, or under
  one documented mutex. Two mutexes are always taken in the same order.
- Keep the request capacity bounded and the overflow explicit (hardware backend:
  `Statistics::requestOverflow`). A stale request or a stale id never reaches a replacement
  resource.
- A failure on a loader thread is logged and counted in `Statistics`; it is not lost and it does
  not throw across a thread.
- Do not remove a synchronization without a shown replacement for its lifetime and order
  guarantee.

## Tests

- Make failures through `internal::HipCalls` and its `HipOperation` values (`VmmStartPass`,
  `VmmPlanPass`, `VmmSubmitPass`, `VmmRequest`, `VmmPublish`, `VmmWorkerStart`,
  `VmmRetireUpload`, `PrepareLaunch`, `ReadRequests`), never with a real GPU fault
  (`.claude/rules/tests.instructions.md`).
- A race test repeats enough to fail before the fix, with a time limit, and says how often it ran.
- Measure the timing effect of a synchronization change (`texture-loader-perf`); a hang that a
  test cannot show is described in the review with its trigger.
