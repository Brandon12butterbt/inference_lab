# InferenceLab — Project Status

Source of truth for current progress and authorization. Requirements live in the other `docs/` files; operating rules live in [AGENTS.md](../AGENTS.md).

**Last updated:** 2026-12-16, against `main` at `b9ef79c`.

## Project state

Current milestone: **M2 — Measurement engine, metrics, profiling and headless benchmarking.**

| Work | State | Commits |
|---|---|---|
| M0 — specifications and environment baseline | Implemented, committed | `3844651`, `03b4752` |
| M1 — config, fixture, model loading, parity | Implemented, committed | `b95cf5c`, `e9d436b`, `a71ef2a`, `255bf5d` |
| M2.1 — CPU/CUDA timing component | Implemented, committed | `51c9cf0` |
| M2.2 — metrics and stability | Implemented, committed; independently reviewed (static), **findings unresolved** | `b9ef79c` |
| M2.3 — memory and hardware profiling | Next planned, **not authorized** | — |
| M2.4 — integrated headless benchmark | Future | — |
| M3–M5 | Future | — |

"Implemented" and "committed" do not imply freshly tested or accepted; see Verification.

## Open review findings

Both are static findings from independent Codex review: not yet reproduced, not fixed. References checked against `b9ef79c`.

1. **Medium — median rounding may hide an unstable spread.** [metrics.py:188-196](../src/inference_lab/metrics.py#L188-L196) computes the spread from float64 trial medians. Reported case: two trials of constant 10 ms and a third with 25 samples of `11.0` and 25 of `math.nextafter(11.0, math.inf)`. The exact spread is strictly above the 10% threshold, but the third median may round to `11.0` and be flagged `stable`.
2. **Medium — oversized integer samples may escape as `OverflowError`.** A sample such as `10**400` passes the `int` type check and reaches `math.isfinite` at [timing.py:229](../src/inference_lab/timing.py#L229), called from [metrics.py:131](../src/inference_lab/metrics.py#L131). Both that call and the float conversion at [metrics.py:132](../src/inference_lab/metrics.py#L132) precede the `try` at [metrics.py:133-136](../src/inference_lab/metrics.py#L133-L136), so the error may surface unstructured instead of as `INVALID_MEASUREMENT`.

## Verification

- **Historical, reported only:** the M2.2 development report recorded 595 tests passed, 9 skipped, and successful Ruff checks. Not re-run for this document.
- **No current claim** of passing tests or GPU acceptance.
- Real-model integration tests are opt-in (`INFERENCE_LAB_RUN_MODEL_INTEGRATION=1`) and cache-only.
- **Outstanding M2 acceptance objective:** an explicit test demonstrating that synchronized CUDA timing is not merely dispatch timing (Protocol §9). No such test exists at `b9ef79c`.
- No `gpu` pytest marker is configured or used at `b9ef79c`; the real-model tests are gated by `skipif` (tool configuration is open in `SPEC.md` §8).

## Operating model

See [AGENTS.md](../AGENTS.md). Default roles: Claude Code implements, Codex reviews independently, ChatGPT advises, the owner gives final approval.

## Authorization and next action

- **Currently authorized:** no application implementation.
- **Requires separate owner approval:** reproduction and remediation of the M2.2 findings; implementation of M2.3 and anything later.
- No automatic commits, pushes, delegation or review loops.
- Step 7 (shared agent instructions) and Step 8 (persistent project context) are accepted by the owner.

## Maintaining this file

Update after approved work packages, verification runs, review findings and owner decisions. Keep implemented, tested, reviewed, approved and committed distinct, and cite evidence. Replace stale state instead of appending a log; do not duplicate the roadmap or specifications.
