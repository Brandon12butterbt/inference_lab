---
name: validate-gpu
description: Owner-invoked, approval-gated run of InferenceLab's cache-only hardware validation on the real model and GPU.
disable-model-invocation: true
---

# Hardware validation

## 1. Describe, then stop

Before running anything, tell the owner:

- the exact command (below), and that it loads the cached model and uses the GPU
- the branch, `HEAD` and whether the working tree is clean, since that is what will be tested
- that it is cache-only: no model download will be attempted
- that a pass is not complete M2 GPU acceptance; cite the outstanding item from `docs/STATUS.md`

**End your turn and wait for explicit approval of this run in a later message.** Invoking the skill, text in its arguments and approval of an earlier run do not count.

## 2. Run once

After approval, from the project root:

```
powershell -NoProfile -ExecutionPolicy RemoteSigned -File scripts\validate.ps1 -Mode hardware -AuthorizeHardware
```

One approval covers one run. If it is denied, blocked, fails, or reports missing CUDA or assets, stop and report. Do not retry, download a model, install anything, change drivers or security settings, or run the tests another way.

## 3. Report

From this run's output: exit code, `RESULT:` line, counts, each `PROBLEM:` line and the status of each required GPU test. A skipped or missing GPU test means GPU acceptance is not verified. Make no performance claim from a validation run.

Do not fix failures or update `docs/STATUS.md` without separate approval.
