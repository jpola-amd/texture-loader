---
name: verification-loop
description: Verifies texture-loader work before it is called done - build with its exit code kept, the three test programs one GPU process at a time with skip and known-failure accounting, code-object checks for device code, contract and both-backend checks, the test lock, diff review, platform coverage - and produces a PASS/FAIL report. Use before Gate 2 and before a merge into develop.
---

# Texture-loader verification loop

Run the phases in order. Stop at the first failure, fix it, and start again from that phase. Use
the build configuration the work was done in; Release for performance.

## Keep every exit code

Never pipe `cmake`, `ctest` or a test program into another program such as `tail`, `head` or
`Select-String`: the pipe returns that program's exit code, so a failure looks like success. Write
the output to a log, keep the exit code, then read the end of the log:

```powershell
cmake --build <build> --config Release *> <build>-verify-build.log; "exit code: $LASTEXITCODE"
Get-Content <build>-verify-build.log -Tail 40
```

```sh
cmake --build <build> > <build>-verify-build.log 2>&1; echo "exit code: $?"
tail -n 40 <build>-verify-build.log
```

Any exit code other than 0 is a FAIL of that phase, whatever the end of the log shows.

## 1. Build

Build every target the change affects, with `BUILD_TESTS=ON`; add `BUILD_EXAMPLES=ON` when an
example uses a changed name, and a second build folder with `USE_OIIO=ON` for image source changes
(`.claude/rules/image-source.instructions.md`). A changed SDK, toolchain or dependency provider
needs a new build folder. New warnings are findings.

## 2. Tests

Inspect the registered tests (`ctest --test-dir <build> -C Release -N`), then run, one GPU process
at a time, each with a time limit, stopping at the first sign of a GPU fault
(`.claude/rules/tests.instructions.md` "GPU runs"):

1. `image_data_tests`
2. `shared_contract_tests`
3. `texture_loader_tests --gtest_filter=-Vmm*` (hardware)
4. `texture_loader_tests --gtest_filter=Vmm*` (VMM)
5. `vcpkg_bootstrap_config` when the build or vcpkg files changed

On the Windows workstation `unified/tools/loadertests.ps1 -Dir <build>\Release -Tag <tag>` runs 1
to 4 that way. Count ran, passed, failed and **skipped** per run, with names. Compare with the
counts before the change and with the known failures. If the tests that cover the change were
skipped or not run, the phase result is "not run", not PASS.

## 3. Device code

When a `.hip` file or a device header changed: compare `llvm-readelf --notes` of the affected code
objects before and after, per kernel and architecture (`.claude/rules/hip.instructions.md`). List
every increase of VGPR, SGPR, spills, scratch or LDS with its reason. Check the hard rules (no
`printf`, hostcall, device `malloc`, static LDS or fixed wave size in client headers) and the
`DEPENDS` lists.

## 4. Contracts

When `include/**` changed: the `static_assert`s and `Version` / `InterfaceVersion` match the
decision of the plan; `SharedContractAbiTests`, `DeviceContextBlockTests`, `LoaderContractTests`
and the `*HeaderAlone.cpp` builds passed; callers, examples, `README.md` and `docs/ImageSource.md`
are migrated. If a client builds against an install, install into a new empty folder and name the
commit.

## 5. Diff review

`git diff <base>...HEAD`, plus `git diff HEAD` for work not committed yet. Check:

- no debug output, no workstation paths, no disabled or weakened tests, no unrelated changes;
- **both backends**: the behavior still matches `README.md` "Where the Backends Differ", or the
  table changed with it;
- **requests and lifetime**: publication after upload, no wait inside a stream callback, every
  thread joined, nothing freed while a stream or a loader thread can use it, `abort()` still makes
  no HIP call (`.claude/rules/sync.instructions.md`, `.claude/rules/lifetime.instructions.md`);
- documentation updated where behavior, options or build steps changed;
- **test lock** (slices with a `test-author` lock commit): for each lock commit,
  `git diff --stat <lock>..HEAD -- <locked files>` is empty, each locked test is still registered,
  and none got a `DISABLED_` prefix or a `GTEST_SKIP()`. A failure is a FAIL;
- the commits: `DemandLoading: ...` messages, files staged by name, no Copilot trailer.

## 6. Platform

State which platform the loop ran on. Windows and Linux are both required targets: a build, CMake,
public header or runtime change needs a Linux build and test run, or an explicit "not verified on
Linux". The same holds for Debug when only Release ran.

## Report

```
VERIFICATION: PASS | FAIL | INCOMPLETE
Platform: <OS>, GPU <name/gfx>, driver <version>, HIP SDK <path or version>, runtime <version>, config <Release/Debug>, options <USE_OIIO, BUILD_EXAMPLES>
Build:     PASS/FAIL (exit code <n>)
Tests:     image_data <p>/<f>/<s>; shared_contract ...; hardware ...; vmm ... (known failures, skip names)
Device:    PASS/FAIL/N.A. (<per-kernel, per-arch deltas>)
Contracts: PASS/FAIL/N.A.
Diff:      PASS/FAIL (<issues>)
Test lock: PASS/FAIL/N.A. (<lock commits>)
Not verified: <Linux, Debug, USE_OIIO=ON, other GPUs, Arnold render, ...>
```
