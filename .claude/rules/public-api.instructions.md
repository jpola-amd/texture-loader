---
paths:
  - "include/**"
  - "src/DemandLoading/Contracts.cpp"
  - "src/DemandLoading/DemandTextureLoader.cpp"
---
# Public headers and the host contract

Read `AGENTS.md` "Contracts and renderer behavior" first. The installed headers of `include/` are
a contract with clients; Arnold is the main one and builds against an install of this library.

## What the contract is

| Header | Contract |
|---|---|
| `DemandLoading/DemandTextureLoader.h` | the one host class `hip_demand::DemandTextureLoader` for both backends, its `Options`, `TextureDescriptor`, `Statistics`, `Ticket`, `InterfaceVersion`, `InvalidTextureId` |
| `DemandLoading/Contracts.h` | the versioned host/device structs (`AbiHeader`, `Version`) and their `static_assert`s of size and offset |
| `DemandLoading/DeviceContextBlock.h`, `DeviceContext.h`, `VmmDeviceContext.h`, `TextureSampler.h` | the device context of a launch, with its backend tag |
| `DemandLoading/TextureSampling.h`, `VmmTextureSampling.h` and the other device headers | the device lookups (`.claude/rules/hip.instructions.md`) |
| `ImageSource/*.h` | the image source interface (`.claude/rules/image-source.instructions.md`) |

`README.md` "API reference" describes the contract in words, and the table of the cases where the
two backends differ. `src/DemandLoading/LoaderTestAccess.h` and everything under `src/` are not
installed and are not a contract.

## Rules

- Keep public behavior unless the approved task changes its contract. For an approved change,
  migrate the callers, tests, examples and documentation together (`AGENTS.md`).
- Keep the host ABI apart from the device schema. A change of a shared struct changes its
  `static_assert`s, its `Version` or `InterfaceVersion` where clients must see it, and the tests
  `SharedContractAbiTests`, `DeviceContextBlockTests` and `LoaderContractTests`.
- Errors are reported with standard exceptions from the host class. A failure on a thread of the
  loader goes to the log and into `Statistics`. Do not add another error channel.
- A registration reads no pixel. Keep registration, request completion, residency and sampling
  qualification distinct; a completed ticket is no proof that a texture is resident.
- Each header compiles alone after `<hip/hip_runtime.h>` (the `*HeaderAlone.cpp` tests).
- The library exports all its symbols on Windows (`WINDOWS_EXPORT_ALL_SYMBOLS`). A new public name
  is a new export; a removed one can break a client that links it.
- C++17. Keep the style of `.clang-format`.
- Any change here is at least "standard" size and High risk in `orch-pipeline`. Build and run all
  three test programs, and `BUILD_EXAMPLES=ON` when an example calls the changed name.
- When a client builds against an install, install into a new, empty folder, never into an
  install folder that a client already uses, and say which commit it came from.
