---
name: carwatch-package-development
description: Extend, refactor, test, or document the CARWatch Python package without breaking its registration-aware data contracts. Use when changing public APIs, raw-log conversion, reports, manual diaries, saliva merging, compliance, plotting, example data, notebooks, or package documentation.
---

# CARWatch Package Development

Use this skill for repository changes. Read `references/package-map.md` before
changing a public function or data representation.

## Preserve the public contracts

- Raw logs are append-only evidence. Corrections are represented by submitted
  conversion decisions, never source-event mutation.
- Canonical Study Results are wide: index `participant`; columns `day`,
  `sample`, `variable`; day fields use `sample="day"`.
- Sample IDs are opaque. Registration chronology, ordered metadata, and
  `sample_position` define structure. Never add A/B/C/D, filename, or tube
  prefix parsing.
- `merge_saliva()` returns canonical wide Study Results. Public analysis,
  compliance, and plotting functions should accept this form and reshape
  internally when required.
- `simple=True` is display-only. Reject it explicitly from operations needing
  complete schedule or provenance fields.

## Locate the change boundary

- `src/carwatch/io/`: source import, diary/laboratory loading, Study Results
  persistence.
- `src/carwatch/_registrations.py`: registration reconstruction and protocol
  order.
- `src/carwatch/logs.py`: conversion, reports, explicit day/sample extractors.
- `src/carwatch/_conversion_report.py`: stable issue identity, decision
  normalization, prioritization, and scope/supersession.
- `src/carwatch/compliance.py`: validation and analysis-ready filtering.
- `src/carwatch/merge.py`: physical-ID and positional laboratory merging.
- `src/carwatch/saliva/`: generic and CARWatch-adapted saliva features.
- `src/carwatch/plotting.py`: complete-results quality-control visualisations.

Preserve the two-pass conversion semantics: an initial report is advisory even
when it prepopulates `user_decision="accept"`; only a supplied decision report
executes actions. Keep issue IDs stable when modifying wording or proposals.

## Implement narrowly and test at the contract boundary

1. Read the relevant public docstring, guide, tests, and the package map.
2. Add or update the smallest public API needed. Export it through the relevant
   module `__init__` or `__all__` when it is public.
3. Add focused tests for the requested behavior and regression tests for the
   affected data contract.
4. Update docstrings, the matching guide, and a notebook/example when users
   need to see the workflow.
5. Preserve unrelated worktree changes and stage explicit files only.

## Validate

```bash
uv run --no-sync poe ci_check
uv run --no-sync poe test
uv run --no-sync poe docs_clean
```

In a git worktree, prefix each command as described in `AGENTS.md`.

Run only the relevant notebook when it is changed, then run its complete
workflow before release-level changes. Do not claim that generated examples,
interactive widgets, or notebooks passed unless they were actually executed.
