# InferenceLab — Project Status

Source of truth for current progress and authorization. Requirements live in the other `docs/` files; operating rules live in [AGENTS.md](../AGENTS.md).

**Last updated:** 2026-12-18, at the M2.3 closeout (Step 17), based on `c5c10b1`.

## Project state

Current milestone: **M2 — Measurement engine, metrics, profiling and headless benchmarking.**

| Work | State | Commits |
|---|---|---|
| M0 — specifications and environment baseline | Implemented, committed | `3844651`, `03b4752` |
| M1 — config, fixture, model loading, parity | Implemented, committed | `b95cf5c`, `e9d436b`, `a71ef2a`, `255bf5d` |
| M2.1 — CPU/CUDA timing component | Implemented, committed | `51c9cf0` |
| M2.2 — metrics and stability | Implemented; both independent review findings reproduced, remediated, validated and accepted by the owner. Remediation not independently re-reviewed | `b9ef79c` (implementation); remediation included in the M2.2 remediation closeout commit |
| M2.3 — memory and hardware profiling | Implemented, validated, independently reviewed once, both findings remediated (remediation not re-reviewed) and **accepted by the owner** (Step 17). Two owner-approved hardware-mode runs passed; this is not complete M2 GPU acceptance | Implementation included in the M2.3 closeout commit; scope documentation in `c5c10b1` |
| M2.4 — integrated headless benchmark | Future | — |
| M3–M5 | Future | — |

"Implemented" and "committed" do not imply freshly tested or accepted; see Verification.

## Resolved review findings (M2.2)

Two static findings from the independent Codex review of `b9ef79c`, both Medium. Both were reproduced, remediated, validated and **accepted by the owner** on 2026-12-17. The remediation was **not independently re-reviewed**; the owner decided not to request another review. It is included in the M2.2 remediation closeout commit.

1. **Median rounding hid an unstable spread.**
   - *Reproduction (deterministic synthetic inputs; exact `Fraction` arithmetic as the reference; no files changed):* two trials of constant 10 ms and a third with 25 samples of `11.0` and 25 of `math.nextafter(11.0, math.inf)`. The exact spread is 10% plus about 8.9e-15, so the run is `unstable`; the code reported `10.0` and flagged it `stable`.
   - *Cause:* `np.median` averaged the two middle samples in float64 and rounded the half-ulp excess away; the float subtraction and division then gave exactly `10.0`, which the strict `> 10.0` test does not flag.
   - *Remediation:* trial medians, spread and the threshold comparison use exact `Fraction` arithmetic. The reported `trial_median_ms` and `trial_median_spread_pct` are the correctly rounded floats of the exact values, so the result schema is unchanged. `stability_flag` also accepts a `Fraction`.
2. **Oversized integer samples escaped as `OverflowError`.**
   - *Reproduction:* `10**400` and `-(10**400)` raised a raw `OverflowError` from both `validate_samples` and `compute_metrics`; `10**308` was accepted as a control.
   - *Cause:* the `int` type check accepts unbounded ints, and `math.isfinite` in `validate_samples` raises `OverflowError` outside any `try`.
   - *Remediation:* `validate_samples` rejects any int that cannot convert to a finite float64 as `INVALID_MEASUREMENT`. The message gives the bit length and never uses `repr`, which raises `ValueError` for ints over 4300 digits. `compute_metrics` is covered through its existing call to the shared validator.
3. **Regression coverage (18 new tests in `tests/test_metrics.py`):**
   - Table-driven boundary cases checked against an independent `Fraction` oracle: exactly 10, one ulp above and below, half-ulp medians above and below, and an equal middle pair.
   - The original reproduction, with reported spread `10.000000000000009`.
   - Sub-resolution cases where the exact spread is above or below 10 but its rounded float is exactly `10.0`.
   - Oversized ints (`10**400`, `-(10**400)`, `2**1024`, `±10**5000`) through the validator and through `compute_metrics`, with bounded message length.
   - A valid `10**308` sample still accepted; the `Fraction` form of `stability_flag`; exact odd and even medians.
4. **Remaining limitations:**
   - The reported `trial_median_spread_pct` is a rounded float, so it can read `10.0` while the flag is `unstable`. The flag follows the exact value; this is documented in the `metrics.py` docstring and no schema field was added.
   - `trial_median_ms` can differ by up to 1 ulp from the earlier `np.median` value in rare cases; no existing test changed.
   - Ints that convert to float64 inexactly (for example `2**53 + 1`) are still accepted and rounded; this is unchanged valid-input behavior.
   - Percentiles, min/max and throughput remain float64 calculations.
   - No GPU or real-model run was part of this work.
5. **Procedural notes:** a mistaken background shell command (a malformed heredoc) was stopped by task ID and had no effect; the working tree contained only the three approved files. A pytest collection error in the new tests (huge ints used as test IDs) was found and fixed before validation.

## Verification

- **Run on 2026-12-16** (Step 9 working tree before commit, via `scripts/validate.ps1`, process-level RemoteSigned):
  - `quick`: exit 0; Ruff check passed; 599 passed, 9 deselected.
  - `standard`: exit 0; Ruff check and format check passed; 599 passed, 9 skipped.
- **Run on 2026-12-17** (M2.2 remediation working tree before commit, `scripts/validate.ps1 -Mode standard`, process-level RemoteSigned, after `ruff format`): exit 0; Ruff check and format check passed; 617 passed, 9 skipped (the opt-in model and GPU integration tests). Two earlier targeted runs of `tests/test_metrics.py` and `tests/test_timing.py` passed (152).
- **Run on 2026-12-18** (M2.3 working tree on `c5c10b1`, before the closeout commit):
  - `standard`, after the Codex remediation: exit 0; Ruff check and format check passed; 833 passed, 11 skipped (the opt-in integration tests). An earlier `standard` run failed with exit 3 ("819 selected, 818 reported") because two test IDs differed only by case; fixed with an explicit ID and rerun (808 passed, 11 skipped). The script was rerun after its output was truncated before `RESULT:`, which deviated from the skill's "run once".
  - `hardware` (`-Mode hardware -AuthorizeHardware`), two owner-approved runs, one each before and after the remediation: both exit 0, `RESULT: PASSED (hardware)`, 11 passed, 0 skipped. All four required GPU tests passed in both: `test_cuda_placement_keeps_the_pinned_model`, `test_real_cpu_cuda_parity_batch_4_position_10`, `test_real_cuda_timing_smoke_batch_4` and `test_real_cuda_memory_profile_batch_4`. The script itself reports that this is not complete M2 GPU acceptance.
- **Historical, at Step 9:** the suite had 608 tests: the 604 that existed at `ccdf814` plus 4 validation infrastructure regression tests (`tests/test_validation_infrastructure.py`). **Previous suite (M2.2):** 626 tests. **Current suite:** 844 tests (833 passed + 11 skipped); the test count is not an invariant, but all 626 earlier test IDs were confirmed still present before the M2.3 changes were validated.
- Markers: `integration` (11 tests), `gpu` (4), `slow` (4). Real-model tests remain opt-in (`INFERENCE_LAB_RUN_MODEL_INTEGRATION=1`) and cache-only.
- `tests/conftest.py` establishes Hugging Face offline mode before `huggingface_hub` is imported and refuses to run otherwise. The socket block covers `socket.connect` only; it is not a general network sandbox.
- **No complete M2 GPU acceptance claim.** Hardware mode ran on 2026-12-18 (two runs, above), so the four required GPU tests have been executed and passed on the reference machine. M2 GPU acceptance as a whole remains open (see the outstanding objective below).
- **Outstanding M2 acceptance objective:** an explicit test demonstrating that synchronized CUDA timing is not merely dispatch timing (Protocol §9). No such test exists. A passing hardware-mode run would not by itself complete M2 GPU acceptance.

## Operating model

See [AGENTS.md](../AGENTS.md). Default roles: Claude Code implements, Codex reviews independently, ChatGPT advises, the owner gives final approval.

## Authorization and next action

- **Currently authorized:** closeout of M2.3 as the owner approves each step (documentation, staging, commit, push). No application implementation; M2.4 and later are not authorized.
- **Step 9 (automated validation):** implemented, validated as above and **accepted by the owner** on 2026-12-16, including both review corrections. One independent Codex review (static) was run on 2026-12-16; the owner accepted both findings:
  1. *P1, local Claude permission settings not excluded by a repository rule* (only a global Git ignore rule covered it). Remediated in `.gitignore`; verified that the repository rule matches and the file is neither tracked nor staged.
  2. *P2, hardware mode did not detect a required GPU test losing its `gpu` marker.* Reproduced with stub tests (exit 0), then remediated with an independent `-m gpu` collection check before the integration run. All 24 simulated checks pass, including each required marker removed, all removed, and uninterpretable collection output. No real hardware run. No second review.
- **Step 9A (project README):** completed on 2026-12-17. Documentation only: no application changes, test runs, hardware runs or model downloads.
- **Step 10 (reusable skills):** implemented on 2026-12-17 and **accepted by the owner** on 2026-12-17; not independently reviewed. Claude skills in `.claude/skills/`: `develop`, `validate-gpu`, `closeout` (manual only) and `validate` (wrapper for the procedure shared with Codex in `.agents/skills/validate/`). Smoke tests on 2026-12-17:
  - *Passed, live VS Code session (Claude Code 2.1.351):* only `validate` exposed to the model; `validate quick` via the wrapper ran the script, exit 0, 599 passed, 9 deselected.
  - *Passed, headless Claude Code 2.1.346 in a scratch clone (project settings only, default permission mode, subscription auth, one sample each):* all four slash commands discovered; `develop` stopped for plan approval despite "go ahead" wording, on a STATUS authorization conflict and on an unexpected untracked file; `validate-gpu` stopped despite approval text in its arguments; `validate` refused hardware arguments and did not retry a blocked command; `closeout` changed nothing on an ambiguous approval; `develop` printed the review command without invoking Codex and stopped on simulated usage-limit and Codex-not-installed errors; an unrelated question loaded no skill.
  - *Passed, no model call:* Codex 0.178.0 lists `validate` and none of the three Claude-only skills; `validate.ps1 -Mode hardware` without `-AuthorizeHardware` exits 2.
  - *Passed, real Codex turn using the shared `validate` skill (owner-run and owner-reported):* the initial `quick` run had 576 passed and 23 filesystem setup errors. One authorized retry with a fresh, Git-ignored temporary directory under `data/` gave 599 passed, 9 deselected, exit 0. The procedure is recorded in the shared skill; `validate.ps1` was not changed. One nonfatal pytest cache permission warning remains.
  - *Not verified at Step 10:* the post-approval paths of `develop` and `validate-gpu`. No hardware run. The `/codex:review` hand-off was never verified and is superseded by Step 11.
  - Three persistent `Edit` allow rules for the manual-only skill folders, added to the local Claude settings during the session, were removed at the owner's request.
- **Step 11 (agent permissions and review hardening):** implemented and **accepted by the owner** on 2026-12-17; the changes themselves were not independently reviewed. Broad Claude allow rules were removed, the Codex plugin is disabled for this project in local settings, Codex reviews moved to the manual-only `/codex-review` skill with a launcher kept outside the repository, and `closeout` approvals are bound to file content.
  - *Verified:* one real read-only Codex review of `779c109` using the equivalent manual command (both P2 findings accepted and addressed in `closeout`); 35/35 closeout checks in synthetic repositories; 42/42 launcher checks using refusal cases and stub processes; launcher preflight without a model call. The check scripts were temporary and are not committed.
  - *Unverified launcher execution paths:* the launcher has not driven a real model-backed review, so launch, live monitoring and result reporting are unproven end to end. Working-tree reviews have never run for real. `/codex-review` has not been run from invocation through report.
  - *Security summary:*
    - The hardened reviewer protections apply only to the approved launcher. Other Codex launch methods are not authorized for this project.
    - Reviewers can read workspace contents, including ignored files. Secrets must remain outside the workspace.
    - Sandbox protection depends on version-specific permission profiles and must be reverified after upgrades.
    - Runtime monitoring, pattern-based secret scanning and agent-driven approval checks are defense-in-depth measures, not absolute security guarantees.
    - Local security configuration is maintained privately and is not distributed with the repository.
- **Step 12 (Git worktrees):** on-demand strategy tested and **accepted by the owner** on 2026-12-17; not independently reviewed. Operating rules are in [AGENTS.md](../AGENTS.md#worktrees). Independent agent sessions in separate worktrees require future approval.
  - *Verified with a disposable worktree at `4df73ce`:* tracked-file isolation; local settings and `.venv` absent; package resolution to main's `src` by default and to the worktree's with a process-scoped `PYTHONPATH`; launcher refusal outside the pinned root, with no model call; removal refused with an untracked file present; non-forced cleanup.
  - *Not verified:* bringing kept changes back into main, running application tests against worktree code, and concurrent sessions or workloads. `/closeout` was not run in a worktree; static inspection indicates its path handling would fail there.
- **Step 13 (review gate and usage protection):** owner selected manual independent reviews, manual permission mode and no automatic AI review or remediation loops; auto permission mode is not adopted. Policy is in [AGENTS.md](../AGENTS.md#agent-roles).
  - *Verified by read-only audit on 2026-12-17:* no active review hooks or gate, manual-only review and closeout skills, single-use launcher approvals with no retry path, project-level Codex plugin disablement. No model-backed review or test run. Account-side billing settings were not inspected.
  - *Known limitations:* delegation and review restrictions rely partly on instructions and manual permission prompts. The launcher labels commit reviews a verified path based on the equivalent manual command; this is not evidence of an end-to-end launcher run.
- **Step 14 (specialist skills):** `qa-plan`, `security-assess` and `ui-design` added as advisory skills configured for manual-only invocation and **accepted by the owner** on 2026-12-17; not independently reviewed.
  - *Verified:* static checks of files, frontmatter (including `disable-model-invocation: true`) and references; one successful manual invocation of each. `/qa-plan` output and tool use were observed, in a conversation that was not fresh; the other two results are owner-reported and their tool use is unverified. Tracked files, skill files and settings hashes were unchanged afterward.
  - *Not verified:* runtime enforcement that model-initiated invocation is disabled for these three skills, adherence to instruction-based boundaries in general (they are not a sandbox), and manual permission prompts as a backstop. Auto mode was reported during Step 14 but was not independently confirmed in each smoke-test conversation.
  - *Procedural deviation:* implementation proceeded while Auto mode appeared active, although the approval required stopping in that case. The owner chose not to revert.
- **Step 15 (permission optimization):** hybrid permission policy configured, runtime-tested and **adopted by the owner** on 2026-12-17; not independently reviewed. **This supersedes the Manual-only permission policy recorded in Step 13.** The Step 13 and Step 14 entries above remain as records of the policy and events at the time. Manual independent reviews and content-bound closeout are unchanged.
  - *Policy:* Auto mode for routine, authorized development; native Ask rules for consequential operations; native Deny rules for selected tools and commands. No autonomous delegation, persistent allow rules, Bypass mode or additional paid services. Permission rules are not a sandbox or a substitute for owner authorization.
  - *Configuration:* 53 Ask, 10 Deny and 0 Allow rules in `.claude/settings.local.json`. Ask covers selected Git operations, `uv` and pip, the hardware-validation and review-launcher run commands, and built-in edits to agent configuration, `scripts/`, `docs/`, agent instructions and dependency files. Deny covers the `Agent` tool, direct `codex` commands, Codex plugin rescue/setup entry points and reads of two credential files. The file is Git-ignored, untracked and machine-local: clones and worktrees do not receive it.
  - *Rollback:* the pre-Step 15 settings file is saved outside the repository at `%USERPROFILE%\.inferencelab\backups\settings.local.pre-step15.json` (SHA-256 `0B81263E…3D3C`; matched the original before editing and unchanged after runtime testing). To revert, copy it over `.claude/settings.local.json`, start a new session and confirm in `/permissions`.
  - *Verified statically:* valid JSON; 51 Ask and 3 Deny rules added as approved; the 2 Ask and 7 Deny rules already present were intact; Allow list empty; unrelated project settings and user-level settings unchanged.
  - *Verified at runtime (Claude Code VS Code extension, Auto mode, 2026-12-17; prompt behavior owner-observed):*
    - All 16 Ask probes prompted and the owner's denials were enforced: 7 Git, 3 dependency, 2 dummy-path hardware/review commands and 4 protected-directory writes.
    - `codex --version` was blocked without a prompt. `Agent` was absent from a fresh session's tools and was not invoked.
    - Controls ran without prompts: a temporary file created and removed under ignored `data/`, and `validate.ps1 -Mode quick` (Ruff check passed; 599 passed, 9 deselected). Reading `AGENTS.md` succeeded.
    - Local settings, user settings and backup hashes were unchanged; the tree stayed clean at `614d887`; no probe files remained.
    - An earlier attempt at the first probe, in the session that had edited the settings, prompted but did not establish denial enforcement. One owner-authorized repeat in a fresh session passed.
  - *Not verified:* most rules and other-shell counterparts individually; runtime behavior of the Ask rules for `AGENTS.md`, `CLAUDE.md`, `pyproject.toml` and `uv.lock` (static only); the approve path as a controlled probe; the standalone CLI; behavior after a Claude Code upgrade.
  - *Accepted residual risks:* command rules match text, so alternate spellings, options, wrappers or unlisted commands (including some Git writes, `uvx` and `pip3`) can avoid them. `Edit` rules do not stop shell commands or scripts from writing protected files, including the settings file itself. Edits under `src/` and `tests/` do not normally prompt, so implementation scope remains instruction-based. Model downloads and GPU work launched another way are not reliably caught.
  - *Procedural deviations:*
    - At the Step 14 closeout, Manual mode could not be confirmed. The owner explicitly waived that precondition for staging, commit and push of `614d887`; all four content-bound checks passed. The waiver postdates the text of the Step 14 entry.
    - During Step 15 planning, Claude invoked a web-fetch subagent (~124k tokens) without owner authorization, contrary to AGENTS.md. The `Agent` Deny rule was subsequently approved and added.
  - *Application authorization:* unchanged. Step 15 authorizes no application implementation, M2.2 remediation or M2.3 work.
- **M2.2 remediation (2026-12-17):** reproduction was authorized first; the remediation plan was then approved with refinements (exact rational stability calculation, safe oversized-int validation, deterministic table-driven tests). Implementation and `standard` validation followed (see Verification), and the owner accepted the results and decided not to request another independent review. The remediation is included in the M2.2 remediation closeout commit. Outstanding GPU acceptance criteria are unchanged.
- **Step 16 (M2.3 scope and documentation amendment, 2026-12-18):** the owner approved the M2.3 QA plan with refinements and authorized a documentation-only work package. Edited `BENCHMARK_PROTOCOL.md` (revision r2.1, a clarification), `SPEC.md`, `ARCHITECTURE.md`, `TASKS.md` and this file. No application code, tests, dependencies, GPU or model runs, review, staging or commit were part of it. The methodology identifier `inferencelab-protocol-v0.2` is retained because the measurement procedure is unchanged. Approved decisions:
  - *Representation:* unavailable memory and hardware values are `None`/JSON `null`; "N/A" is a UI label only. The memory-profile field set is identical for CPU and CUDA runs, with CUDA fields `null` on CPU runs. Above-baseline fields are `cuda_peak_allocated_above_baseline_bytes` and `cuda_peak_reserved_above_baseline_bytes`.
  - *Allocator:* `torch.cuda.memory.get_allocator_backend()` must return `native`; native tuning options (including `expandable_segments`) are accepted and recorded, never changed. Other or unrecognized backends and configurations with caching disabled fail with `CONFIG_INVALID` before any allocator state changes.
  - *Validation (`INVALID_MEASUREMENT`; nothing clamped; JSON-compatible diagnostics that preserve raw readings where safely serializable and otherwise give a bounded type/bit-length description):* non-negative integer readings; allocated ≤ reserved; peak ≥ baseline; allocated baseline > 0; `peak_wset` ≥ RSS within one `memory_info()` snapshot. No theoretical model-size check.
  - *Host baseline:* captured by a separate call before warm-up; RSS reads are best-effort (`null`); cyclic-GC state is untouched; the pass runs under inference mode.
  - *Hardware discovery:* GPU name, capability and VRAM for CUDA runs come from PyTorch properties of the selected device; `nvidia-smi` rows are never assumed to match it. On CPU runs GPU identity is recorded only from a single `nvidia-smi` row; an unambiguous driver version may still be recorded. CPU model comes from a read-only registry read. cuDNN version and SDPA flags are recorded on CPU runs only if no CUDA API is invoked, otherwise `null`.
  - *CPU isolation:* tested by patching the CUDA availability, enumeration, device-property and allocator APIs to raise; a fresh-process `is_initialized()` check is supplementary only.
  - *Code structure:* `inputs.py` is extracted from `timing.py` without compatibility aliases, with timing and validation behavior unchanged; thread and precision settings are reused from the timing result.
  - *Tests:* existing regression coverage is preserved without treating the test count as an invariant; the required GPU test list in `scripts/validate.ps1` is updated as needed.
  - *Approved implementation scope (subject to the `/develop` plan):* new `inputs.py`, `memory.py`, `hardware.py` and their tests; `timing.py` reduced; only the affected tests in `test_timing.py` and `test_timing_integration.py` retargeted; `scripts/validate.ps1`. No dependency, `pyproject.toml` or `uv.lock` change.
  - *Status of these decisions:* approved by the owner as documentation for the M2.3 documentation closeout and recorded by that closeout commit. No implementation, test or validation run, GPU or model run, or independent review has occurred.
  - *Open assumptions:* the `torch.cuda.memory.get_allocator_backend()` API, CUDA-API-free behavior of the cuDNN and SDPA getters and the psutil snapshot semantics are assumptions to be verified during implementation.
- **Step 17 (M2.3 implementation closeout, 2026-12-18):** M2.3 was implemented after the owner approved the `/develop` plan with clarifications, validated, independently reviewed once and remediated; the owner **accepted** the result. The implementation is included in the M2.3 closeout commit. Implemented per the Step 16 decisions (unchanged): `inputs.py` extracted from `timing.py` with no compatibility aliases; `memory.py` (memory profile, native-allocator check, exact integer validation with JSON-compatible diagnostics); `hardware.py` (hardware and environment snapshot with `null` for unavailable values); the required GPU test list in `scripts/validate.ps1` gained the CUDA memory test. No dependency, `pyproject.toml` or `uv.lock` change; methodology id `inferencelab-protocol-v0.2` unchanged.
  - *Independent review:* one Codex working-tree review (session verified by the launcher; the launcher still labels its invocation path unverified). Two findings, both accepted by the owner, reproduced first with offline tests, then remediated:
    - *P2 (`hardware.py`):* `powercfg` output was decoded as UTF-8, which could corrupt localized power-plan names. Remediation: raw bytes are captured and decoded strictly with the Windows OEM code page (ASCII always accepted; unknown code page, undecodable bytes or a replacement character yield a `null` plan name; the plan GUID is still recorded).
    - *P3 (`test_memory_integration.py`):* the real memory tests failed with `MODEL_LOAD_FAILED` instead of skipping when the model cache was absent. Remediation: a cache-only guard skips only on a missing cache entry or required file and lets every other error propagate.
    - The remediation was **not independently re-reviewed**.
  - *Exploratory measurements, not protocol results:* the two integration tests (batch 4, `shared_process` isolation) printed real values on the reference machine: native allocator backend, a CUDA allocated baseline of 279,016,960 B and a peak reserved of 329,252,864 B (identical across the two hardware runs, so consistent but not independent), CUDA fields `null` on the CPU run, power plan "Balanced" and driver `621.40`. These are smoke-test readings. They are not finalized benchmark results, were not collected under the full protocol (trials, process isolation, repetition) and support no performance claim.
  - *Limitations and unverified items:*
    - Non-ASCII power-plan decoding is covered only by synthetic-byte tests using code pages chosen by the test author; behavior on a localized Windows is unverified. This machine's OEM code page is `cp437` and its plan name is ASCII. `power_source` is `null` here because `psutil` reports no battery on this desktop.
    - The cache guard's skip path was verified with an empty process-scoped cache and offline guard tests, not in the hardware runs, where the cache was present.
    - The `NO_CUDA_MEMORY_CACHING` truthy-value set in `memory.py` is an assumption about PyTorch's parsing.
    - The outstanding M2 objective is unchanged: no explicit test shows that synchronized CUDA timing is not merely dispatch timing (Protocol §9). Two passing hardware-mode runs do not complete M2 GPU acceptance.
    - CPU isolation is established by counting stubs (zero calls to the CUDA availability, enumeration, device-property and allocator APIs), plus a supplementary fresh-process check; it is not a proof for every PyTorch version.
  - *Deferred technical debt (owner decision):* `test_model_integration.py`, `test_timing_integration.py` and `test_parity_integration.py` have the same missing-cache failure mode that P3 fixed for the memory tests; they were intentionally left unchanged.
  - *Procedural deviations:*
    - Two read-only shell commands ran before the `qa-plan` skill was loaded, although it restricts tools to Read, Grep and Glob; disclosed at the time.
    - The `validate.ps1` rerun and the case-colliding test ID described under Verification.
    - Two pasted `/closeout` lines could not be run through the Skill tool (manual-only); the owner typed the command.
  - *Not run:* M2.4 or any later work; benchmark runs under the full protocol; a re-review of the remediation.
- **Requires separate owner approval:** the staging, commit and push of the M2.3 closeout; further GPU runs; implementation of M2.4 and anything later. M2.4 remains **not authorized**.
- No automatic commits, pushes, delegation or review loops.
- Step 7 (shared agent instructions) and Step 8 (persistent project context) are accepted by the owner.

## Maintaining this file

Update after approved work packages, verification runs, review findings and owner decisions. Keep implemented, tested, reviewed, approved and committed distinct, and cite evidence. Replace stale state instead of appending a log; do not duplicate the roadmap or specifications.
