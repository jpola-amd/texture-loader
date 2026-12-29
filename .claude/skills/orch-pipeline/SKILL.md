---
name: orch-pipeline
description: Shared orchestration engine behind the orch-* skill family of the HIP demand texture loader — the gated Research-Plan-TDD-Review-Commit pipeline, size classifier, risk table, agent map, and two human gates (plan approval, merge approval) that orch-* operation skills delegate to. Use indirectly via orch-add-feature, orch-fix-defect or orch-change-feature; read directly only when adding an orch operation or tuning shared phases.
metadata:
  origin: ECC
---

# Orchestrator pipeline (shared engine)

The `orch-*` skills are thin wrappers. They classify the request, choose which phases of this
pipeline run, and give each phase to an agent in `.claude/agents/`.

`AGENTS.md` holds the rules of the repository. The code, its tests and the public headers are the
source of truth for behavior. `README.md` (API reference), `BUILD.md`, `docs/ImageSource.md` and
the header comments describe the contract. The drafts in `docs/ideas/` and `unified/` are design
evidence, not proof of what the code does.

## The operation family

| Skill | Operation | Trigger | First move |
|-------|-----------|---------|------------|
| `orch-add-feature` | feature | the capability does not exist yet | research and plan a new slice |
| `orch-change-feature` | tweak | it works, but the desired behavior differs | change the existing behavior *and its tests* |
| `orch-fix-defect` | fix | it is broken | reproduce it as a failing test, then fix |

The wrappers give every phase to an agent. The `tdd-guide` agent uses `tdd-workflow`; the
orchestrator never runs it inline.

## Step 0 — Classify the size

Ceremony scales with the blast radius. Score the request on three signals, take the **highest**
size that any signal reaches, and state the result in one line so the user can change it:

| Size | Files touched | New dependency / contract | Design ambiguity | Phases that run |
|------|---------------|---------------------------|------------------|-----------------|
| trivial | 1, a few lines | none | none | 4 → 5 → 6 |
| small | 1 file / 1 function | none | clear once you read the code | (1 light) → 4 → 5 → 6 |
| standard | 2–5 files | maybe a new internal module | one real choice | 1 → 2 → 4 → 5 → 6 |
| large | many / cross-cutting | new external dependency, public header, device layout | several open questions | 1 → 2 → 4 → 5 → 6 |

Phase 0 (Intake) always runs. There is no phase 3. A change to a public header
(`include/**`), a shared device layout, the request pass, residency or eviction, or the HIP SDK
selection and DLL staging is **at least** standard, whatever the file count.

## Risk tier

The size sets the phases. The risk tier, from the paths, sets what the user reads. An agent may
raise a tier, never lower it. Take the highest tier of any file in the plan (at Gate 1) or in the
real diff (at each review and at Gate 2: `git diff --name-only <base>...HEAD` and
`git status --porcelain -uall`).

| Tier | Area | Paths | Rule files |
|---|---|---|---|
| High | requests and synchronization | `src/DemandLoading/Ticket.cpp`, `TicketImpl.h`, `Internal/ThreadPool.h`, `vmm/RequestProcessor.*`, `vmm/HipEventPool.h`, `vmm/PinnedUploadPool.h`, `Logging.cpp`, the request pass of `DemandTextureLoaderImpl.cpp` (`processRequests`, `launchPrepare`) | `sync`, `lifetime` |
| High | lifetime and memory | `src/DemandLoading/LoaderImpl.h`, `DemandTextureLoader.cpp`, `DemandTextureLoaderImpl.*`, `vmm/DemandTextureLoaderImpl.*`, `vmm/PageSystem.*`, `vmm/Lru.h`, `vmm/WhiteBlackTile.h`, `Internal/HipCalls.*`, `Internal/TextureMetadata.h` | `lifetime`, `sync` |
| High | public and device contract | `include/DemandLoading/Contracts.h`, `DeviceContext.h`, `DeviceContextBlock.h`, `VmmDeviceContext.h`, `TextureSampler.h`, `DemandTextureLoader.h`, `src/DemandLoading/Contracts.cpp` | `public-api`, `hip` |
| Medium | device sampling | `**/*.hip`, the other headers of `include/DemandLoading/` and `include/ShaderUtil/` | `hip` |
| Medium | image sources | `include/ImageSource/**`, `src/ImageSource/**`, `src/DemandLoading/Internal/ImageData.h`, `stb_image_impl.cpp` | `image-source` |
| Medium | build | `CMakeLists.txt`, `**/CMakeLists.txt`, `cmake/**`, `vcpkg.json`, `scripts/**` | `cmake` |
| Low | tests, examples, documents | `tests/**` alone, `examples/**`, `*.md` | `tests` |

The rule files are in `.claude/rules/`. Each one loads by itself for the files that its `paths`
list matches. Name them in each agent task anyway: a diff opens no file.

- State the tier in both gate messages. If it is higher at Gate 2 than at Gate 1, return to Gate 1.
- High: the user reads the High files. Medium: the user reads the summary. Low: light review.

## Synchronization and lifetime slices

These are the slices with a High file of the area "requests and synchronization" or "lifetime and
memory". If such a file first shows at Gate 2, return to Gate 1.

- Gate 1 approves the public **and internal** signatures and the test names of each slice.
- Phase 4 starts with `test-author`. It gets the slice, its sources, the signatures, the test
  names and the rule files, but not how to implement it. It commits failing tests and stubs: the
  lock commit. `tdd-guide` then gets the slice and the lock commits, and must not edit the locked
  tests. A `BLOCKED` about a test goes back to `test-author`; its repair commit joins the lock
  commits.
- Phase 5 adds `high-risk-reviewer` to `code-reviewer` and `cpp-reviewer`. It gets `<base>`, the
  slice, its sources, the rule files and the lock commits, not the implementer's reasoning.
- The lock check (`verification-loop`, phase 5):
  `git diff --stat <lock>..HEAD -- <locked files>` is empty for each lock commit, each locked test
  is still in `tests/CMakeLists.txt`, and no locked test got a `DISABLED_` prefix or a
  `GTEST_SKIP()`.

## The phases

Each phase delegates. It does not do the work inline.

- **0. Intake** — restate the request.
- **1. Research and reuse** — search this repository first (`code-explorer`). Then the OptiX
  Demand Loading reference (behavior, not code to copy; `AGENTS.md` "Local references"), the
  Arnold call sites when the change reaches the client, and the HIP documentation. Prefer a
  proven implementation over new code.
- **2. Plan** — delegate to `planner` (or `architect` / `code-architect` for structural
  decisions). The output is a `task_list` of thin vertical slices. Each slice must be complete for
  a Sonnet implementer that sees only that slice: files to create or change, signatures, test
  names, and the behavior or contract it implements. → **GATE 1.**
- **4. Implement (TDD)** — give each slice to `tdd-guide`: red → green → refactor. Honor the
  first-move rule of the operation. The orchestrator never writes implementation code. It passes
  the slice verbatim with its rule files, and handles each `BLOCKED` reply (see Escalation).
- **5. Review** — `code-reviewer` and `cpp-reviewer`, then the `verification-loop` skill before
  Gate 2. Add `security-reviewer` when the diff touches a security trigger (below).
- **6. Commit** — small commits on the slice branch, one per logical change, each one builds and
  passes its tests. → **GATE 2.**

## Branches and commits

- Base branch: `develop`. A slice branch is `feat/<topic>` off `develop`. A series has an
  integration branch `feat/<series>` and slice branches `feat/<series>_<ID>_<topic>` off it.
- Commit message: `DemandLoading: <what changed, in simple English>`, as `git log` shows. No
  `Co-authored-by` or `Copilot-Session` trailer.
- Stage each file by name. Do not use `git add -A`, `git add .` or `git commit -a`: the tree has
  untracked plan files (`docs/ideas/`, `unified/`, `.claude/`). Do not use `git clean`,
  `git stash -u`, `git reset --hard` or `git checkout .`.
- Never push, never open a pull request, never delete a branch.

## The two gates

This family is **gated, not autonomous**. Agents may commit on their slice branch. Gate 2 is the
user's approval of the merge.

1. **GATE 1 — after Plan.** Present the `task_list` and the risk tier. Write no implementation
   code until the user approves.
2. **GATE 2 — before the merge** into `develop` (or into the integration branch of a series; its
   merge into `develop` is another Gate 2). With the whole slice committed, present:
   - the diff summary and the commits;
   - the risk tier and, when High, the High files;
   - each existing test file that the diff changed or deleted, with one reason per file;
   - the test counts before and after, per run, with the skips and the known failures;
   - "What should become a check?": the finding and the kind of check (test, assertion,
     `static_assert`, CMake check), or "nothing".

   Merge with `git merge --no-ff` only after the user approves.

Everything between the gates flows without stopping.

## Agent map

| Phase | Primary | Fallback / escalation | Model |
|-------|---------|----------------------|-------|
| Orchestration (this pipeline, all `orch-*`) | main session | — | Opus |
| Intake / understand | `code-explorer` | trace the existing paths before a tweak or fix | Sonnet |
| Plan | `planner` | `architect`, `code-architect` for structural calls | Opus |
| Tests, sync and lifetime slices | `test-author` | — | Opus |
| Implement | `tdd-guide` | `build-error-resolver` / `cpp-build-resolver` on build breaks | Sonnet |
| Review | `code-reviewer`, `cpp-reviewer` | `silent-failure-hunter`, `pr-test-analyzer` | Sonnet |
| Review, sync and lifetime slices | `high-risk-reviewer`, besides the two above | — | Opus |
| Security | `security-reviewer` | — | Sonnet |
| Spec extraction | `spec-miner` | — | Sonnet |

Each agent pins its model in its frontmatter. Do not pass a model override when you delegate.
Ask for an agent by name (Claude's Agent tool, Copilot's `task` tool).

## Escalation (hard blockers → Opus)

Sonnet agents do not make design decisions. They return one of:

- `BLOCKED: …` (implementers and build resolvers) — the plan does not answer a design question,
  an `AGENTS.md` rule would break, the same failure persists after 2 fix attempts, or the fix
  reaches a public header, a device layout, the request pass or the lifetime of resources beyond
  the slice.
- `NEEDS-DESIGN` (reviewers) — a finding that cannot be fixed locally.
- `OPEN QUESTION:` (explorers) — an ambiguity, or code that contradicts its contract.

The orchestrator decides when the answer follows from the code, `AGENTS.md` and the approved plan.
Otherwise it sends the question to `architect` or `planner`. If the decision changes the approved
plan (scope, public interface, device layout, new dependency), return to **GATE 1** with the
amended slice. Otherwise give the amended slice to the Sonnet agent again and continue.

The user decides these, always (`AGENTS.md`: ask before an unresolved contract decision):

- a change of the public interface or of a device layout that the plan does not have;
- a GPU fault, or a sign of one (a HIP error 719, a `PAL` line, a test process that its time
  limit ended);
- an action that cannot be taken back: a merge, a push, the removal of a branch or of a file that
  is not part of the slice, a change of an install folder that a client builds against;
- a result that misses a goal: a new test verdict with no known cause, or a slower measurement
  beyond the noise.

## Security-review trigger

Add `security-reviewer` when the diff touches: image file parsing or decoding (stb, OpenImageIO,
sizes and channel counts from a file), file paths from the client, sizes, counts or indices from
the client (`TextureDescriptor`, `Options`, texture ids), device indexing from texture ids or
request records, an environment variable, the deployment of the HIP runtime DLLs, dependencies
(`vcpkg.json`, `FetchContent`), or secrets and credentials.

## Handoff artifacts

The pipeline carries no hidden state.

- The approved plan is the handoff for the slices. Write a plan or a design note into a file only
  where the user says (earlier work used `docs/ideas/` and `unified/design/`, both untracked).
- A decision that changes a documented contract goes into the documentation that it changes
  (`README.md` API reference, `docs/ImageSource.md`, the header comments) in the same slice.
- Review findings of the levels CRITICAL and HIGH are resolved before Gate 2.

## Verification

- the size and the risk tier were stated and matched the work; sync and lifetime slices used
  `test-author` and `high-risk-reviewer`;
- all implementation code came from `tdd-guide`, none from the orchestrator;
- each `BLOCKED` and `NEEDS-DESIGN` was resolved before the work continued;
- Gate 1 (plan) and Gate 2 (merge) were both honored;
- `security-reviewer` ran when, and only when, a security trigger was touched;
- the commits follow "Branches and commits";
- the changed behavior has tests that fail before the change. No coverage percentage is used.
