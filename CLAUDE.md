# InferenceLab — Claude Code Project Instructions

@AGENTS.md

## Claude Code specifics

The shared operating contract is in `AGENTS.md`, imported above. Change shared rules there; do not copy them into this file.

- Work under manual permission prompts. Do not switch to auto-accept or bypass modes, or add permission allowlist entries, unless the owner asks. A granted tool permission is not owner approval of scope, a commit or the next work package.
- Codex reviews use the owner-invoked `/codex-review` skill, one approved run at a time. Do not use the Codex plugin's review commands: they bypass the hardened configuration. Present findings for owner disposition; do not apply them without approval.
- Do not enable the automatic Codex stop-time review gate.
