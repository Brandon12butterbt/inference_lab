# InferenceLab — Project Status

Source of truth for current progress and authorization. Requirements live in the other `docs/` files; operating rules live in [AGENTS.md](../AGENTS.md).

**Last updated:** 2026-12-17, against Step 15 (based on `614d887`).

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
- **Requires separate owner approval:** reproduction and remediation of the M2.2 findings; implementation of M2.3 and anything later.
- No automatic commits, pushes, delegation or review loops.
- Step 7 (shared agent instructions) and Step 8 (persistent project context) are accepted by the owner.

## Maintaining this file

Update after approved work packages, verification runs, review findings and owner decisions. Keep implemented, tested, reviewed, approved and committed distinct, and cite evidence. Replace stale state instead of appending a log; do not duplicate the roadmap or specifications.
