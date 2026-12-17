---
name: qa-plan
description: Owner-invoked, advisory test plan for a proposed InferenceLab work package or feature, produced before implementation. Writes and runs no tests.
argument-hint: "<work package or feature>"
disable-model-invocation: true
---

# QA plan

Target: $ARGUMENTS

If no target was given, ask for one and stop without reading anything. This plans tests for work that is yet to be done. If asked to review or judge existing code, a diff or a commit, decline: retrospective AI review is separately owner-authorized.

## Read

Only the parts relevant to the target:

- `docs/STATUS.md` for authorization state and open findings
- `docs/TASKS.md` for the milestone's acceptance criteria
- `docs/BENCHMARK_PROTOCOL.md` §9 and the protocol sections governing the target
- `docs/ARCHITECTURE.md` §7 and the contracts or error codes involved
- Affected modules in `src/inference_lab/` and their existing tests in `tests/`

## Output

Aim for one or two screens. Say so if the target is not currently authorized for implementation.

1. **Scope**: what is being tested and what is left out.
2. **Scenarios**, highest priority first: expected behavior, proposed test file, and environment (offline unit, cached model or GPU).
3. **Acceptance gaps**: criteria with no adequate test, and what would close each.
4. **Open decisions** for the owner.

Consider where relevant: numerical boundaries and floating-point behavior, synchronized versus dispatch-only CUDA timing, lifecycle and failure paths, regressions for open findings, and reproducibility metadata.

Label each substantive statement as one of:

- **Requirement**: documented, with file and section
- **Verified**: observed in the repository, with file and line
- **Assumption**: not established by what you read
- **Recommendation**: your proposal, not an approved requirement

Cite tolerances, thresholds and counts from their source. Do not invent or adjust them. Never report a test as passing or existing without having seen the evidence.

## Boundaries for this invocation

These apply while producing this plan and end once it is delivered. They do not restrict work the owner authorizes afterward. They are instructions, not an enforced sandbox.

- Use only Read, Grep and Glob, scoped to the material above and project metadata. No shell, file changes, network access, subagents or other skills. Do not write or execute tests.
- Do not read credentials, `.env*` files, local settings or `data/`.
- Do not start or perform an AI review by any route.
- On a document conflict, a blocked operation or an exhausted allowance, report it and stop. Do not retry or work around it.

Deliver the plan in the conversation only, then stop. It is advisory and authorizes nothing.
