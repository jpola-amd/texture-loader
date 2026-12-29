---
name: texture-loader-perf
description: Measure and explain the performance of the HIP demand texture loader - A/B timing of two builds with the benchmark programs (benchmark_suite, vmm_loader_sampler_benchmark, vmm_mapping_cost) in alternating rounds, the cost of the request pass, uploads and HIP virtual memory calls, code-object register, spill, scratch and LDS numbers of the kernels, and Radeon GPU Profiler or rocprofv3 for device time. Use for any performance change, regression or "why is this slow" question in the texture loader.
---

# Texture-loader performance

Use with `benchmark-optimization-loop` (goal, baseline, one hypothesis per variant, promotion
gate). This skill gives the tools of this repository and their limits. Read `AGENTS.md`
"Performance and code quality" first.

## What a claim records

- the hardware (GPU, gfx target, VRAM), OS, driver, HIP SDK and runtime version, build
  configuration (Release) and options;
- the workload: texture count, sizes and formats, backend, request volume per launch, cache state
  (cold or warm), `maxTextureBytes` and the other options;
- the commands, the commits of A and B, the number of rounds and their order;
- the result per arm: median and spread, and a correctness check (the same output image, hash or
  verdict in A and B);
- separately: host processing, transfers, device sampling and synchronization. Test duration and
  static instruction counts are not GPU throughput.

## Tools

| Question | Tool |
|---|---|
| Did it get faster? | the benchmark programs below, A and B in alternating rounds |
| What does a HIP virtual memory call cost? | `vmm_mapping_cost` (`tests/VmmMappingCostBenchmark.cpp`, built with `BUILD_TESTS=ON`) |
| Is `launchPrepare()` cheap, does the pass overlap the CPU, how fast do textures load? | `benchmark_suite` (`examples/benchmark_suite.cpp`, `BUILD_EXAMPLES=ON`) |
| How fast does the VMM sampler render, and what does its request pass cost? | `vmm_loader_sampler_benchmark` (`BUILD_EXAMPLES=ON` and `USE_OIIO=ON`) |
| What did the compiler make of a kernel? | `llvm-readelf --notes` on its `.co` (`.claude/rules/hip.instructions.md`) |
| Where does device time go? | Radeon GPU Profiler on Windows; `rocprofv3` (kernel trace, PC sampling, `--att`) on Linux |
| What does it do in Arnold? | an Arnold render with the install of each build (render times drift; see Noise) |

Run each program from its build folder (it loads its `.co` from the current folder, and needs the
SDK's `amdhip64_*.dll` beside it on Windows). One GPU program at a time; no build, test or other
GPU work during a recorded run, and say so in the record.

## A/B

1. Build A (baseline commit) and B (candidate) in two build folders with the same options, Release.
2. Run an A/A comparison first: the same build twice. Its difference is the noise floor.
3. Run A and B in alternating rounds (ABBA), one discarded warm-up each, at least 3 rounds. Compare
   medians; a difference smaller than the spread is not a result.
4. Check correctness separately: the same output images or verdicts.

## Noise and known costs (measured on the gfx1201 Windows workstation)

- Arnold render times on this machine drift 7 to 10 % over hours with the same build. Compare
  builds only in alternating rounds with identical steps.
- HIP 7.18 on Windows: `hipMemMap` and `hipMemUnmap` take about 0.2 ms per call whatever the size
  (64 KiB to 4 MiB), CPU-bound, one at a time per process; `hipMemMap` takes about 1.6 ms while a
  kernel runs on another stream, and `hipMemUnmap` waits while any kernel runs.
  `hipMemCreate`, `hipMemSetAccess` and `hipMemRelease` take about 1 µs.
- `rocprof-compute` does not support gfx1201. `rocprofv3` works on Linux (PC sampling `host_trap`,
  thread trace `--att`). None of the ROCm profilers runs on Windows.

Never carry numbers across machines, GPUs, drivers or SDKs.

## Report

The record above, the A/A result, the A/B table (median, spread, correctness per arm), and the
code-object numbers when a kernel changed. Profiles explain a result; only the alternating A/B run
establishes it. Keep raw logs outside the repository; write a durable record only where the user
says.
