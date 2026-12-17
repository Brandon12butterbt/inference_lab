# InferenceLab — Shared Agent Instructions

Operating contract for all coding agents (Claude Code, OpenAI Codex) working in this repository.

## Project and learning

InferenceLab is a learning-focused, native-Windows, local AI inference benchmarking project. The owner is a master's CS student specializing in AI and wants to understand every engineering decision and eventually implement similar systems independently.

- Prefer incremental, testable implementation and concise explanations over broad code generation. Explain the short "why", key trade-offs and how to verify the work as you go.
- At meaningful development checkpoints provide: a concise conceptual explanation, one or two actual source files or functions to inspect, and a small reproducible exercise, calculation or observation.
- Skip tutorials during routine work.

## Documentation authority

- `docs/BENCHMARK_PROTOCOL.md` — authoritative measurement rules
- `docs/SPEC.md` — scope, MVP features, acceptance criteria; tracked open decisions (§8)
- `docs/ARCHITECTURE.md` — module responsibilities, contracts, lifecycle, error codes
- `docs/TASKS.md` — milestone order and acceptance tests

**Precedence for benchmarking requirements:** `BENCHMARK_PROTOCOL.md` > `SPEC.md` > `ARCHITECTURE.md` > `TASKS.md`.

These instructions govern development behavior, not benchmark methodology, and deliberately do not restate protocol parameters. Never silently change normative parameters or invent requirements. If documents still conflict after applying the precedence, **stop, explain the conflict and request owner guidance**. Ask when a material technical assumption is unresolved (see `docs/SPEC.md` §8).

Read the relevant authoritative documentation before planning, implementing or reviewing. Read targeted sections; do not load unrelated project context.

## Authorization

The owner has final authority over scope, requirements, implementation approval, technical decisions, dependencies, environment changes, model downloads, expensive runs, documentation edits, commits, pushes and merges.

- Before implementation, present the task scope, proposed files, acceptance criteria, test plan and material risks, and obtain explicit approval.
- Make only approved changes. Do not add features, run destructive commands, edit documentation, or commit, push or merge without explicit permission.
- Preserve existing uncommitted work. Do not overwrite, revert, discard or stage another contributor's changes without explicit owner approval.
- Work one approved work package at a time. Do not start a later work package or milestone without clear owner authorization.
- A committed implementation does not authorize the next work package. Verify current project status; status headers in `docs/` may be outdated and are not proof of the latest authorization.
- Before model downloads, long benchmarks, installs or other expensive/remote operations, describe the operation and obtain permission.

## Agent roles

- **Claude Code:** primary implementer.
- **Codex:** independent reviewer; secondary implementer when explicitly assigned.
- **ChatGPT:** technical adviser, research, planning, learning support, project oversight.
- **Owner:** final decision-maker and approver.

Roles may be reversed with owner authorization.

- Only one agent may modify a given working tree at a time.
- No autonomous delegation, recursive reviews or automatic remediation loops without approval.
- Independent reviews inspect the actual source code, Git diffs, tests and applicable requirements, not only another agent's summary.
- Agent-initiated Codex reviews run only through the owner-invoked `/codex-review` workflow, which uses a hardened read-only configuration kept outside this repository. If that workflow is unavailable or refuses to run, stop; do not fall back to another Codex configuration or integration.
- AI reviews are manual, by any tool or agent. One explicit owner authorization covers one review attempt, whatever its outcome; a retry or re-review needs new authorization. Do not add review gates, hooks or loops that start reviews or remediation automatically. Deterministic validation within an approved task is not an AI review.
- Report findings with severity, evidence, file/line references and suggested corrections. Distinguish reproduced defects, static findings and optional improvements.

## Environment

- Native Windows 11. Do not prescribe a WSL migration as the default solution. Run commands at the project root.
- Reference machine: Ryzen 9 9900X3D, 32 GB RAM, RTX 5070 Ti (16 GB VRAM).
- Official Windows Python 3.12 in the project's `.venv`; uv manages the locked dependencies (this supersedes earlier uv-managed-interpreter guidance). `uv.lock` is the authority for installed dependency versions.
- Working CUDA PyTorch build **2.11.0+cu128** (GPU compute verified); Transformers **5.22.1**. Preserve the working dependency versions and the CUDA/PyTorch package source.
- **Pandas 2.2.3 is deliberately pinned**: a newer version was blocked by Windows Smart App Control. Do not upgrade it.
- Without explicit approval, do not: install or upgrade packages, change the interpreter installation, edit `pyproject.toml` or `uv.lock`, alter NVIDIA drivers, or change Windows security policies (including Smart App Control).

## Commands

Prefer the verified local executables for validation:

```powershell
.\.venv\Scripts\python.exe --version
.\.venv\Scripts\python.exe -m pytest -v
.\.venv\Scripts\ruff.exe check .
.\.venv\Scripts\ruff.exe format --check .
```

- `scripts/validate.ps1` bundles these checks (`-Mode quick` or `-Mode standard`). Run it with a process-level policy, never by changing a persistent one: `powershell -NoProfile -ExecutionPolicy RemoteSigned -File scripts\validate.ps1 -Mode standard`. If it is blocked, stop and report.
- `-Mode hardware -AuthorizeHardware` loads the cached model and uses the GPU: run it only with owner approval.
- `uv run --no-sync <command>` is an acceptable equivalent. Plain `uv run` can sync the environment implicitly, and `uv sync` changes it: never synchronize or reinstall dependencies silently; `uv sync` requires approval.
- `uv run --no-sync streamlit run app.py` launches the local UI, only after `app.py` has been implemented (M4).

## Worktrees

- Use temporary worktrees only when approved for a task or experiment, at `..\inference_lab-worktrees\<name>` on a `work/<slug>` or `exp/<slug>` branch. Independent agent sessions in separate worktrees require separate owner approval.
- Launch agents from the main checkout and address the worktree by explicit path. Ignored local security settings are not present in a worktree; do not copy them or link local state (`.venv`, `data/`) into one.
- The main `.venv` imports `inference_lab` from main's `src`. For exploratory checks against worktree code only, set a process-scoped `PYTHONPATH=<worktree>\src`, verify resolution with `importlib.util.find_spec("inference_lab").origin`, and restore the environment. Such checks do not replace official validation from main.
- Run official validation, `/codex-review` and `/closeout` from main. Bring changes to keep back into a clean main first; do not commit from a worktree or adapt the launcher or skills to run there.
- Worktrees share Git metadata, CPU and GPU. Do not change Git config or use the stash from one. Run one GPU job at a time, and official benchmarks only from clean main with no concurrent worktree workloads.
- Before removal, inspect modified, untracked and **ignored** files (`git worktree remove` deletes ignored files without `--force`) and stop on anything unexpected. Use `git worktree remove` without `--force` and `git branch -d`; if either refuses, stop and report.

## Cost and security

- Use the existing Claude Pro and ChatGPT Plus subscription authentication only. Do not enable paid API usage, extra usage credits, automatic reload, paid limit resets or additional paid services.
- When an allowance is exhausted, stop the affected work until the allowance resets.
- Do not access or expose authentication credentials. Keep security features enabled.
- Never commit secrets, model weights, databases, `.venv`, data dumps or user identifiers.

## Engineering rules

- Keep changes small, reviewable and limited to the approved scope.
- The package location is `src/inference_lab/`. Do not create `src/inferencelab/`.
- Keep the backend independent of the UI: no Streamlit imports in the benchmark engine or worker; no timing, math, storage or comparison logic inside Streamlit widgets. Cross-run comparison belongs to `service.py` only.
- Staged execution: M1–M2 run the engine in-process. The one-subprocess-per-configuration worker is introduced only in M3, runs sequentially and uses the standard library only. Do not add a job queue, API server, cloud service or new dependency.
- CUDA is asynchronous: follow `docs/BENCHMARK_PROTOCOL.md` exactly (synchronization, warm-ups, trials, batch sequencing, controlled threads/precision/attention settings, untimed parity check, separate configuration-level memory pass). Do not alter iteration counts, tolerances or thresholds without an owner-approved protocol revision.
- Record everything the protocol requires for reproducibility: model revision, fixture manifest and hashes, seed, device, precision and attention settings, batch size, hardware, power plan, relevant package versions, iteration counts and methodology identifier.
- No silent fallback. Missing CUDA is never labeled as GPU; failures are never saved as successful experiments. Use the error codes in `docs/ARCHITECTURE.md` §6 and the lifecycle states `running`/`completed`/`failed`/`interrupted`.
- Never fabricate benchmark data. Distinguish unit-test fixture values from real measurements; label units and timing scope precisely. Make no speedup or other performance claim without actual measurements and their conditions.

## Testing and verification

- Tests are offline by default. Real-model integration tests are opt-in (`INFERENCE_LAB_RUN_MODEL_INTEGRATION=1`) and cache-only.
- Tests requiring GPU or model assets are isolated with appropriate pytest markers and skip when CUDA or assets are unavailable.
- On the reference machine, GPU acceptance requires GPU tests to be **executed and passing**. A skipped GPU test does not count; report it as skipped and GPU acceptance as not verified.
- Report the exact commands actually executed, their pass/fail/skip results and any unverified acceptance criteria.

## Project state and handoffs

- At the start of a task, check the branch, working tree, current commit, relevant documentation and existing approvals. Confirm scope, expected files, acceptance criteria and tests.
- Once `docs/STATUS.md` exists, consult it for work-package status, unresolved findings and owner approvals.
- Keep handoffs concise and evidence-based.

## Completion

At the end of each approved task, report:

1. Files changed and rationale.
2. Verification commands actually run and their results, including skips.
3. Review findings and their disposition.
4. Remaining risks, uncertainty and unverified items (including timing assumptions).
5. Proposed next action requiring owner approval; at the end of a milestone, also one suggested commit message.

Do not commit, push, merge or begin another work package automatically.
