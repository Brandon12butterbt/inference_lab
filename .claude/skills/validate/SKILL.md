---
name: validate
description: Run InferenceLab's deterministic checks (Ruff and pytest) through scripts/validate.ps1 and report the actual results and skips. Use when the owner asks to validate, or when verification is part of an already approved task. Never runs hardware or GPU validation.
argument-hint: "[quick|standard]"
---

Read `.agents/skills/validate/SKILL.md` from the project root and follow it. That file is the canonical procedure, shared with Codex. If it cannot be read, stop and report that.

Arguments: $ARGUMENTS
