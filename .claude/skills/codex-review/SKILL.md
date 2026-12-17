---
name: codex-review
description: Owner-invoked independent Codex review of a commit or the working tree, through the hardened read-only launcher. One approved, bounded run.
argument-hint: "commit <sha> | working-tree"
disable-model-invocation: true
---

# Independent Codex review

Target: $ARGUMENTS

All enforcement is in a launcher that lives outside this repository, at `$env:USERPROFILE\.inferencelab\codex-review\review.ps1`. Use only that launcher. If it is missing or refuses to proceed, stop and report: do not run `codex` yourself, assemble its flags, edit or work around the launcher or its pinned values, use a plugin command or subagent, or switch to another reviewer.

Do not add an allow rule for the launcher.

## 1. Check, then stop

Accept exactly `commit <sha>` or `working-tree`. For anything else, show the two forms and stop. From the project root, run the matching command. It makes no model call:

```powershell
powershell -NoProfile -ExecutionPolicy RemoteSigned -File "$env:USERPROFILE\.inferencelab\codex-review\review.ps1" -Action check -Target commit -Commit <sha>
powershell -NoProfile -ExecutionPolicy RemoteSigned -File "$env:USERPROFILE\.inferencelab\codex-review\review.ps1" -Action check -Target working-tree
```

If it prints `SESSION NOT RUN`, report the message and stop. Do not retry or try to make the check pass.

Otherwise show the owner its `TARGET`, `INVOCATION`, `READABLE` and `COST` lines, and say that whatever Codex reads can be sent to OpenAI. If the invocation path is marked `UNVERIFIED`, say so prominently: that path has never completed a real run.

**End your turn and wait for explicit approval of this review in a later message.** Invoking the skill, text in its arguments and approval of an earlier review do not count.

## 2. Run once

After approval, run the following with the `APPROVAL` id from that check, in the background since it can take ten minutes:

```powershell
powershell -NoProfile -ExecutionPolicy RemoteSigned -File "$env:USERPROFILE\.inferencelab\codex-review\review.ps1" -Action run -Approval <id>
```

The launcher repeats every check before it starts Codex and monitors the session afterward. One approval covers one attempt. Whatever the outcome, do not run it again without a new check and a new owner approval. If the allowance is exhausted, stop; do not suggest a paid option.

## 3. Report, then stop

Keep the launcher's two labels separate: `INVOCATION` says whether this kind of review has ever been proven end to end, and `SESSION` says what was established about this run.

- `VERIFIED`: give the findings.
- `UNVERIFIED`: give the findings, led by every `NOTE` line. Do not describe the run as verified.
- `STOPPED`, `FAILED` or `NOT RUN`: no review was obtained. Give the reason. Do not substitute your own review.

Include the exit code and the current `git status --short --branch`. Report findings with severity and file/line references, and keep Codex's findings distinguishable from any assessment of your own.

Do not fix anything, run tests, stage, commit or request another review. Wait for the owner's disposition of each finding.
