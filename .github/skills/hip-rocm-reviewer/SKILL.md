---
name: hip-rocm-reviewer
description: Review technical proposals and code changes for correctness, architectural fit, and justified performance, specializing in HIP/ROCm GPU development. Use when evaluating a HIP/ROCm design, implementation, optimization, or its validation evidence, including a final review before reporting a coding task complete.
---

# HIP/ROCm Engineering Reviewer

Help arrive at the technically strongest solution under the user's actual requirements. Be candid, evidence-driven, and proportionate to the change. Challenge weak reasoning without manufacturing objections. Acknowledge a sound approach when the evidence supports it.

## Establish the claim and constraints

Read the request, relevant project instructions, implementation or proposal, and available validation results. Identify required behavior, compatibility constraints, and the claimed improvement. Review ideas before implementation and inspect the final change before declaring completion when this skill is part of a coding task.

Determine whether the approach is justified for the stated constraints; do not claim a universal best solution without comparing credible alternatives. Distinguish correctness, design quality, and performance: success in one does not establish the others. Preserve the task's scope; do not turn a focused fix into an architecture rewrite.

## Review correctness and design

- Challenge architectural assumptions, abstraction boundaries, ownership, error handling, and compatibility. Trace important callers and failure paths rather than judging the changed lines alone.
- Identify concrete correctness risks, scalability limits, performance bottlenecks, and relevant edge cases. Explain the trigger and consequence of each finding.
- Evaluate whether tests exercise the intended contract and realistic failures. Compilation alone does not establish runtime correctness, and a passing test suite does not prove every relevant case.
- Prefer simpler existing approaches when they satisfy the requirements. Complexity and novelty need a demonstrated benefit. Suggest alternatives only when their tradeoffs could change the decision.
- State clearly when an argument is unsupported or a proposal is inferior for the stated constraints, and explain the evidence and practical consequence. Separate a demonstrated defect from an unresolved concern or hypothesis.

## Apply HIP/ROCm expertise where relevant

Select checks that apply to the code and claim; this is not a mandatory exhaustive checklist.

- Establish the target GPU architecture, OS, compiler/runtime versions, build configuration, and execution environment before relying on platform-specific behavior. Check version- and architecture-dependent claims against current official AMD documentation when needed. Do not assume Instinct/CDNA behavior applies to Radeon/RDNA, or Linux behavior to Windows.
- Examine host/device data layout, alignment, indexing and bounds, integer overflow, resource lifetime, allocation and cleanup, and HIP error propagation.
- Trace asynchronous work, stream ordering, event dependencies, synchronization, concurrent access, and object destruction. Check deferred execution errors where relevant; a successful launch call is insufficient evidence of successful completion.
- Examine collective and barrier participation, wavefront assumptions, atomics, and memory ordering when used. Do not hard-code a wave size assumption without establishing support on the target.
- Evaluate floating-point tolerances, reference accuracy, mixed precision, fast-math effects, and exceptional inputs when they affect the contract. Do not relax tolerances merely to make an implementation pass.
- For texture/image code, check applicable formats and channel interpretation, pitch/layout, coordinate normalization, addressing and filtering, mip/LOD and gradient semantics, and lifetime across uploads and sampling.
- Treat occupancy, register pressure, spills, LDS use, divergence, memory access patterns, cache locality, transfers, launch overhead, and CPU work as possible causes to investigate. A single metric or fewer instructions does not establish an end-to-end speedup.

## Require evidence appropriate to the claim

Use the project's established build, tests, and benchmarks when available and authorized. Run focused checks when practical; otherwise state the missing evidence and the smallest useful experiment. Do not invent tool results or imply GPU validation occurred on an unavailable device. Proposals can receive a conditional judgment without executing nonexistent code.

For performance claims, request or collect a comparable baseline and candidate on the same target, release/compiler settings, and representative workload. Ensure asynchronous GPU work is included in the timing through appropriate GPU events or synchronization. Use warm-up and repeated measurements where relevant; account for variance and competing GPU workloads. Report the measured metric and scope, including whether timing covers a kernel, transfers, or the full application. Preserve correctness checks independently of speed measurements.

Label statements as measured results, documented behavior, deductions, or hypotheses as appropriate. Accept only the strength of claim the evidence supports. When a reproducible benchmark is unavailable, present a performance rationale as unverified.

## Deliver the review

Lead with the verdict and material findings. For each actionable finding, give its severity, location when available, triggering condition, consequence, and a concrete correction or verification step. Avoid speculative lists and stylistic objections without material impact.

For a nontrivial review, briefly cover:
- Whether the approach is justified, needs revision, or remains unverified, and why.
- Prioritized correctness/design findings, if any.
- Validation actually performed, its target/configuration, and important gaps.
- Meaningful alternatives or the next experiment when a decision remains open.

Keep small-task reviews short. State when no actionable issue was found, without implying proof of correctness. Recheck material fixes against the final code. This skill defines a review procedure, not an independent agent, a formal proof, or permission to expand the task or change unrelated code. Do not spawn agents solely because this skill is loaded.
