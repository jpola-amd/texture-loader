---
name: tdd-workflow
description: Test-first workflow for the HIP demand texture loader with GoogleTest - red, green, refactor - across shared_contract_tests, image_data_tests and texture_loader_tests, with failure injection through HipCalls, safe GPU runs one process at a time, and honest skip handling. Use when implementing any slice of a texture-loader feature, bug fix or enhancement.
---

# Texture-loader TDD workflow

## When to use

Every implementation slice from an `orch-*` plan, and any bug fix. Read
`.claude/rules/tests.instructions.md` first.

## Cycle

1. **Pick the test level** (the smallest that can show the behavior):
   - contract state, ABI sizes and offsets, a header that compiles alone: `shared_contract_tests`
     (no GPU);
   - host image data and reference sampling: `image_data_tests` (no GPU);
   - the loader, either backend, device sampling: `texture_loader_tests` (GPU), in the existing
     file of the area (`tdd-guide` has the table); suites of the VMM backend are named `Vmm*`;
   - a failure path: inject it with `internal::HipCalls` at a `HipOperation`, and reach the inner
     state through `LoaderTestAccess.h`.

   Prefer a test through `DemandTextureLoader` over a test of internals. Test both backends when
   the behavior is common to both.
2. **Red.** Add the test; a new file goes into the `add_executable` list of its program in
   `tests/CMakeLists.txt`, and a new kernel names its headers in `DEPENDS`. Build the program and
   run only the test:
   ```powershell
   cmake --build <build> --config Release --target texture_loader_tests *> <build>-red.log; "exit code: $LASTEXITCODE"
   Push-Location <build>\Release
   .\texture_loader_tests.exe --gtest_filter=<Suite>.<Test>
   Pop-Location
   ```
   (Linux or single-config: `cmake --build <build> --target <program>`, then
   `(cd <build> && ./<program> --gtest_filter=<Suite>.<Test>)`.) It must fail, for the reason you
   expect. Record the failure output.
3. **Green.** The smallest change that passes. Run the single test again.
4. **Refactor.** Keep the test green. No restructuring for its own sake.
5. **Widen.** Run the programs the change can affect, one GPU process at a time with a time limit,
   in the order of `.claude/rules/tests.instructions.md` "GPU runs": `image_data_tests`,
   `shared_contract_tests`, `texture_loader_tests --gtest_filter=-Vmm*`,
   `texture_loader_tests --gtest_filter=Vmm*`. With CTest:
   `ctest --test-dir <build> -C Release -R "<pattern>" --timeout 180 --output-on-failure`
   (inspect the names with `-N` first). For a kernel or device header change, compare the
   code-object notes (`.claude/rules/hip.instructions.md`).

## Locked tests

In a slice that touches a High file of "requests and synchronization" or "lifetime and memory",
the `test-author` agent does step 2 and commits the failing tests with the stubs they need. The
implementer starts at step 3 from that commit and does not change its files under `tests/`
(`orch-pipeline`, "Synchronization and lifetime slices").

## GPU tests

```cpp
class MyLoaderTest : public hip_demand::test::HipTestFixture {};  // tests/TestUtils.h

TEST_F(MyLoaderTest, AStaleIdReadsZero) {
    // The fixture selected the device (HIP_DEMAND_TEST_DEVICE) and printed its name.
    ...
}
```

Expected values come from a host reference or an independent computation, never from another run
of the same code. Never fault the GPU on purpose. Stop at the first sign of a fault (`719`, `PAL`,
a time-out) and start no other GPU job. When the GPU is not available or the tests skipped, the
slice is reported as "implemented, GPU test not run on <gfx target>"; it is not done until it ran.

## Bug fixes

The reproduction becomes the regression test: it fails on the unfixed code and passes after. If
the bug only reproduces in Arnold, reduce it to a loader test (the same calls of the public class,
the same image sizes and formats) before the fix. If that is impossible, say why and describe the
manual check.

## Evidence for the review

- the failing output before, the passing output after;
- per program or run: ran, passed, failed, skipped, with the names of the failures and skips, and
  the known failures (`.claude/rules/tests.instructions.md` "Counts");
- GPU and gfx target, OS, driver, HIP SDK and runtime version (the fixture prints them), build
  configuration.
