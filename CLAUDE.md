# InferenceLab — Claude Code Project Instructions

@AGENTS.md

## Claude Code specifics

The shared operating contract is in `AGENTS.md`, imported above. Change shared rules there; do not copy them into this file.

- Permission policy (adopted in Step 15; supersedes the earlier Manual-only policy): use Auto mode for routine, owner-authorized development, with native Ask rules for consequential operations and native Deny rules for selected tools and commands. Do not use Bypass mode, add persistent allow rules or delegate autonomously.
- Explicit owner authorization is still required before implementation or scope expansion. Auto mode, a missing prompt or a granted tool permission is not owner approval of scope, a commit or the next work package.
- Permission rules are not a sandbox. Do not work around a prompt or a denial with a different command form, tool or script.
- The rules live in untracked, machine-local settings. If the approved local permission rules are absent or materially different (for example in a fresh clone or a worktree), report the discrepancy and stop before consequential operations until the owner provides guidance. See `docs/STATUS.md`, Step 15.
- Codex reviews use the owner-invoked `/codex-review` skill, one approved run at a time. Do not use the Codex plugin's review commands: they bypass the hardened configuration. Present findings for owner disposition; do not apply them without approval.
- Do not enable the automatic Codex stop-time review gate.
