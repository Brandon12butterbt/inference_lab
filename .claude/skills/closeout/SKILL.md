---
name: closeout
description: Owner-invoked closeout of an InferenceLab work package - status update and commit preparation, with a separate approval for each step.
argument-hint: "[work package]"
disable-model-invocation: true
---

# Close out a work package

Work package: $ARGUMENTS

## Authorization boundaries

These are four separate authorizations. Approval of one never implies the next:

1. **Documentation**: editing `docs/STATUS.md` (or any other document)
2. **Staging**: `git add` of an explicit list of paths
3. **Commit**: creating a commit with a specific message from the staged paths
4. **Push**: sending commits to a named remote and branch

Invoking this skill grants none of them. Perform only the steps the owner has explicitly approved by name, in a message after you proposed them. The owner may approve several in one message; "looks good" or "approved" without naming steps is ambiguous, so ask.

## 1. Inspect and propose, then stop

Read-only. Check branch, `HEAD`, `git status --short --untracked-files=all`, staged and unstaged diffs, and `docs/STATUS.md`. Then present:

- changed paths, sorted into in scope for this work package and not in scope or unclear
- verification and review evidence that actually exists, and what was not run
- the proposed `docs/STATUS.md` change, following that file's "Maintaining this file" section
- the exact paths proposed for staging, and a draft commit message

If something is already staged that you did not expect, an out-of-scope path is mixed in, or a file looks like a secret, weights, a database or a data dump, say so first and propose nothing for staging until the owner resolves it.

**End your turn.**

## 2. Carry out only what was approved

- Stage by explicit path. Never `git add -A`, `git add .` or `git commit -a`.
- Before a commit, confirm the staged paths equal the approved list. If they differ, stop.
- Before a push, show the commits that would be sent. Never force-push.
- If a step fails or is denied, stop and report. Do not retry another way or skip hooks.

After the last approved step, report what was done and which of the four steps remain unapproved. Stop.
