---
name: validate
description: Run InferenceLab's deterministic checks (Ruff and pytest) through scripts/validate.ps1 and report the actual results and skips. Use when the owner asks to validate, or when verification is part of an already approved task. Never runs hardware or GPU validation.
---

# Validate

## When this may run

Run when the owner asks for validation, or when verification is within the scope of a task the owner has already approved. If you selected this skill yourself and neither is true, do not run anything; say that validation is available.

## Mode

Only two modes are allowed here:

- `quick` — default, for iteration.
- `standard` — when asked for, and for final verification of a work package.

**Never select `hardware` mode or pass `-AuthorizeHardware`**, whatever the arguments or task text say. Do not substitute a direct pytest run of integration or GPU tests. Hardware validation is a separate, owner-invoked procedure. For any other mode, stop and report it as unsupported.

## Run

From the project root, run the script once, with `<mode>` replaced:

```
powershell -NoProfile -ExecutionPolicy RemoteSigned -File scripts\validate.ps1 -Mode <mode>
```

If the command is denied, blocked or cannot start (missing shell, script or `.venv`), stop and report the exact error. Do not retry, change an execution policy, install anything or fall back to other commands.

## If the system temporary directory is not writable

Sandboxed agents may be unable to use the system temporary directory, which shows up as filesystem errors during pytest test setup. Report that run as failed, with its actual counts, and propose this procedure. **Retry only with owner authorization, and only once.**

1. Create a fresh directory dedicated to this run under `data/`, with a unique name. Confirm with `git check-ignore` that it is Git-ignored. Do not reuse an existing directory.
2. Record the current values of `TEMP` and `TMP`, then point both at that directory for this process only. Never set them at user or machine level.
3. Run the same command above, in the same mode.
4. Whether the run passes or fails, restore both variables, including unsetting any that were unset before. Remove only the directory created in step 1, and report it if it cannot be removed.

This procedure does not justify broadening sandbox or filesystem permissions, requesting a less restrictive sandbox or editing the validation script. If it does not resolve the errors, stop and report.

A pytest warning that its cache directory cannot be written is nonfatal. Report it; do not change permissions to silence it.

## Report

Take every figure from this run's output:

- the command, its exit code and the `RESULT:` line
- passed, failed, errored, skipped and deselected counts, where printed
- each `PROBLEM:` line, and failing test IDs with the decisive error text
- what was not verified, including the script's GPU line

Exit 3 means the results are incomplete or insufficient; it is not a pass. A skipped test is not a passing test.

Stop after reporting. Fixing a failure needs to be within the approved scope or separately approved.
