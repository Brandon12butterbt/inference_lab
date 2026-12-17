---
name: ui-design
description: Owner-invoked, advisory UI/UX design specification for a planned InferenceLab screen, view or interaction in Streamlit. Implements nothing.
argument-hint: "<screen, view or interaction>"
disable-model-invocation: true
---

# UI design

Target: $ARGUMENTS

If no target was given, ask for one and stop without reading anything. This produces a design for work that is yet to be done. If asked to review or critique an existing implementation, a diff or a commit, decline: retrospective AI review is separately owner-authorized.

## Read

Only the parts relevant to the target:

- `docs/STATUS.md` for authorization state
- `docs/SPEC.md` F4 and F6 in §4, and §5
- `docs/TASKS.md` M4
- `docs/ARCHITECTURE.md` §6 for error states and §9 for comparison ownership
- `docs/BENCHMARK_PROTOCOL.md` sections defining any metric to be displayed
- `uv.lock` for the installed Streamlit version, and `app.py` if it exists

## Output

Aim for one or two screens. Say so if the target is not currently authorized for implementation.

1. **User task and information hierarchy**: what the user needs to decide or learn, in priority order.
2. **Layout and components**: a compact wireframe where it helps.
3. **Data presentation**: tables and chart types, with units and measurement scope for every value.
4. **Interaction states**: those that apply, such as empty, running, completed, unstable, failed, interrupted, CUDA unavailable and comparability warnings.
5. **Accessibility and visual consistency**: including meaning that does not depend on color alone.
6. **Streamlit feasibility**: native components first, rerun behavior, and anything needing a new dependency or setting flagged for owner approval.
7. **Implementation acceptance criteria and open decisions.**

Keep logic where the architecture assigns it: a design must not move timing, statistics, storage or comparison into widgets.

Label each substantive statement as one of:

- **Requirement**: documented, with file and section
- **Verified**: observed in the repository, with file and line
- **Assumption**: not established by what you read, including unverified Streamlit behavior
- **Recommendation**: your proposal, not an approved requirement

Never present invented values as measurements. Use placeholders such as `<p95_ms>` in wireframes, and make no performance claims.

## Boundaries for this invocation

These apply while producing this specification and end once it is delivered. They do not restrict work the owner authorizes afterward. They are instructions, not an enforced sandbox.

- Use only Read, Grep and Glob, scoped to the material above and project metadata. No shell, file changes, network access, subagents or other skills. Do not implement the UI or install anything.
- Do not read credentials, `.env*` files, local settings or `data/`.
- Do not start or perform an AI review by any route.
- On a document conflict, a blocked operation or an exhausted allowance, report it and stop. Do not retry or work around it.

Deliver the specification in the conversation only, then stop. It is advisory and authorizes nothing.
