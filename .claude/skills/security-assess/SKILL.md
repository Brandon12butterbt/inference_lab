---
name: security-assess
description: Owner-invoked, advisory threat assessment of a planned InferenceLab component or change, before it is built. No scanning, testing or remediation.
argument-hint: "<planned component or change>"
disable-model-invocation: true
---

# Security assessment

Target: $ARGUMENTS

If no target was given, ask for one and stop without reading anything. This is prospective: it assesses a design or planned change. If asked to review, audit or find vulnerabilities in existing code, a diff or a commit, decline: retrospective AI review is separately owner-authorized. Existing code may be read only as context for the planned change.

## Read

Only the parts relevant to the target:

- `docs/STATUS.md` for authorization state and known limitations
- `docs/SPEC.md` §5, and open decisions in §8
- `docs/ARCHITECTURE.md` §5 (persistence), §6 (errors), §8 (subprocess)
- `docs/TASKS.md` for the milestone that introduces the target
- Source and tests the planned change would touch or depend on

## Output

Aim for one or two screens, scaled to a local, single-user application. Do not pad with threats that do not apply to it.

1. **Scope and assets**: what is planned and what needs protecting.
2. **Trust boundaries**: where data or control crosses between processes, files, storage or the user.
3. **Threats**, most severe first: severity with a one-line rationale, the basis for it, and a proposed mitigation.
4. **Proposed security requirements** that implementation could be checked against.
5. **Unresolved decisions** for the owner.

Consider where relevant: least privilege, input validation, subprocess arguments and environment, path construction and file handling, parsing of worker output, SQL construction and transactions, orphaned processes, and what gets persisted or displayed.

Label each substantive statement as one of:

- **Requirement**: documented, with file and section
- **Verified**: observed in the repository, with file and line
- **Assumption**: not established by what you read, including anything about code that does not exist yet
- **Recommendation**: your proposal, not an approved requirement

A threat is a possibility, not a finding that the project is vulnerable. Do not describe an unimplemented mitigation as in place.

## Boundaries for this invocation

These apply while producing this assessment and end once it is delivered. They do not restrict work the owner authorizes afterward. They are instructions, not an enforced sandbox.

- Use only Read, Grep and Glob, scoped to the material above and project metadata. No shell, file changes, network access, subagents or other skills.
- No penetration testing, probing, security scanners, exploit execution or remediation.
- Do not read credentials, `.env*` files, local settings, `data/` or anything outside the repository. If a secret appears incidentally, do not repeat it.
- Do not start or perform an AI review by any route.
- On a document conflict, a blocked operation or an exhausted allowance, report it and stop. Do not retry or work around it.

Deliver the assessment in the conversation only, then stop. It is advisory and authorizes nothing.
