---
name: develop
description: Owner-invoked workflow for one InferenceLab work package, from plan through validation and an optional independent review.
argument-hint: "<task description>"
disable-model-invocation: true
---

# Develop one work package

Task: $ARGUMENTS

AGENTS.md and CLAUDE.md govern every phase. This file only sets the order and the stopping points. Invoking it is a request for a plan. **It is not approval to implement**, even if the task text is phrased as an instruction to build or fix something.

## 1. Preflight (read-only)

Check the branch, `HEAD` and `git status --short --untracked-files=all`. Read `docs/STATUS.md` and only the sections of other docs that this task needs.

Stop, report and wait for the owner if either is true:

- **Unexpected uncommitted changes**: anything staged, modified or untracked that the owner has not identified as belonging to this work package. List the paths. Do not stash, revert, stage or work around them. A warning followed by continuing is not acceptable.
- **Conflicting authorization**: the task falls outside, or is marked unauthorized or separately gated by, `docs/STATUS.md` or an earlier owner instruction, or the governing documents conflict. Quote the conflicting text. The invocation alone does not resolve the conflict.

If no task was given, ask for one and stop.

## 2. Plan, then stop

Present scope, proposed files, acceptance criteria, test plan and material risks. Make no edits. **End your turn and wait for explicit owner approval in a later message.** A question, a comment or a partial answer is not approval. If the owner changes the scope, re-present what changed.

## 3. Implement

Only what was approved. Re-run the preflight status check first; the same stop rule applies. If the work turns out to need other files or a different approach, stop and ask.

## 4. Validate

Use the `validate` skill, in `standard` mode for the final run. Never hardware mode; if GPU evidence is needed, tell the owner that `/validate-gpu` exists and leave the decision to them.

## 5. Report, offer review, then stop

Give the completion report AGENTS.md requires, including its learning checkpoint. Then offer the independent review as optional, as one command for the owner to type in this conversation:

- Uncommitted work: `/codex-review working-tree` (say that this invocation path is unverified for as long as the launcher labels it so).
- Work that is already committed: `/codex-review commit <sha>`, with the SHA filled in.

End your turn. The review is user-invoked: do not start one by any route, including the Skill tool, the review launcher, `codex` commands, plugin commands or a Codex subagent. Do not use `/codex:review` or `/codex:adversarial-review`; they bypass the hardened read-only configuration. Do not enable a review gate. At most one review per approved work package unless the owner separately authorizes another.

If the owner reports that Codex is unavailable, unauthenticated or out of allowance, record the review as not run and stop. Do not retry, switch to another reviewer or suggest a paid option. Waiting for the allowance to reset or closing out without a review are the owner's choices.

## 6. Disposition

When findings arrive, consolidate them with the validation results and wait for the owner to decide on each one. Apply only the fixes they approve, re-validate, and do not request a re-review.

## 7. Finish

Summarize the final state and mention `/closeout` for status and commit preparation. Do not update `docs/STATUS.md`, stage, commit, push or start another work package from this workflow.
