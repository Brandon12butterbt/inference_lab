# InferenceLab — Project Status

Source of truth for current progress and authorization. Requirements live in the other `docs/` files; operating rules live in [AGENTS.md](../AGENTS.md).

**Last updated:** 2026-12-17, against Step 9A (based on `03cecc1`).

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

- **Run on 2026-12-16** (Step 9 working tree before commit, via `scripts/validate.ps1`, process-level RemoteSigned):
  - `quick`: exit 0; Ruff check passed; 599 passed, 9 deselected.
  - `standard`: exit 0; Ruff check and format check passed; 599 passed, 9 skipped.
- The suite has 608 tests: the 604 that existed at `ccdf814` plus 4 validation infrastructure regression tests (`tests/test_validation_infrastructure.py`).
- Markers: `integration` (9 tests), `gpu` (3), `slow` (2). Real-model tests remain opt-in (`INFERENCE_LAB_RUN_MODEL_INTEGRATION=1`) and cache-only.
- `tests/conftest.py` establishes Hugging Face offline mode before `huggingface_hub` is imported and refuses to run otherwise. The socket block covers `socket.connect` only; it is not a general network sandbox.
- **No GPU acceptance claim.** Hardware mode was not run against the real model or GPU; its failure paths were checked with stub tests only.
- **Outstanding M2 acceptance objective:** an explicit test demonstrating that synchronized CUDA timing is not merely dispatch timing (Protocol §9). No such test exists. A passing hardware-mode run would not by itself complete M2 GPU acceptance.

## Operating model

See [AGENTS.md](../AGENTS.md). Default roles: Claude Code implements, Codex reviews independently, ChatGPT advises, the owner gives final approval.

## Authorization and next action

- **Currently authorized:** no application implementation.
- **Step 9 (automated validation):** implemented, validated as above and **accepted by the owner** on 2026-12-16, including both review corrections. One independent Codex review (static) was run on 2026-12-16; the owner accepted both findings:
  1. *P1, local Claude permission settings not excluded by a repository rule* (only a global Git ignore rule covered it). Remediated in `.gitignore`; verified that the repository rule matches and the file is neither tracked nor staged.
  2. *P2, hardware mode did not detect a required GPU test losing its `gpu` marker.* Reproduced with stub tests (exit 0), then remediated with an independent `-m gpu` collection check before the integration run. All 24 simulated checks pass, including each required marker removed, all removed, and uninterpretable collection output. No real hardware run. No second review.
- **Step 9A (project README):** completed on 2026-12-17. Documentation only: no application changes, test runs, hardware runs or model downloads.
- **For the Step 11 configuration audit (security):** review the broad permission entries in the local `.claude/settings.local.json`, flagged by the Codex review. Not modified in Step 9.
- **Requires separate owner approval:** reproduction and remediation of the M2.2 findings; implementation of M2.3 and anything later.
- No automatic commits, pushes, delegation or review loops.
- Step 7 (shared agent instructions) and Step 8 (persistent project context) are accepted by the owner.

## Maintaining this file

Update after approved work packages, verification runs, review findings and owner decisions. Keep implemented, tested, reviewed, approved and committed distinct, and cite evidence. Replace stale state instead of appending a log; do not duplicate the roadmap or specifications.
