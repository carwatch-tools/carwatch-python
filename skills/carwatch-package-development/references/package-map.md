# Package map and validation

## Public API modules

| Module | Responsibility |
| --- | --- |
| `carwatch.io` | Load raw logs, diaries, saliva data, and canonical results; save results and summarize source audit. |
| `carwatch.logs` | Reconstruct registrations, convert raw logs, load/edit conversion reports, and extract day/sample tables. |
| `carwatch.merge` | Merge physical-ID or position-indexed laboratory values into wide results. |
| `carwatch.compliance` | Summarize, inspect, and remove non-compliant observations. |
| `carwatch.saliva` | Generic saliva metrics and CARWatch-adapted response features. |
| `carwatch.plotting` | Static and interactive quality-control and saliva plots. |
| `carwatch.example_data` | Generate ignored local synthetic study data for examples and tests. |

## Critical invariants

- Preserve raw source provenance whenever normalized events are reassigned.
- Use registration metadata and `day_expected`, not source files, to infer
  canonical protocol structure.
- Keep registration and study-name provenance after flattening canonical days.
- Retain stable issue IDs across changes to descriptions or proposed actions.
- Apply decisions only through the second conversion pass.
- Preserve the wide result format after saliva merging and compliance filtering.

## Required checks

Run `uv run --no-sync poe ci_check` for Ruff format/lint checks, `uv run --no-sync poe test` for
tests and coverage, and `uv run --no-sync poe docs_clean` after documentation changes.
For release changes additionally run `uv build` and `uvx twine check dist/*`.
In a git worktree, prefix each command as described in `AGENTS.md`.
