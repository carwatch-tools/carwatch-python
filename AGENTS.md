# CARWatch agent guidance

CARWatch reconstructs registration-aware saliva sampling studies. Select the
relevant repository skill before modifying code or analysing data:

- `skills/carwatch-study-workflow/SKILL.md`: raw logs, registrations,
  conversion reports, manual diaries, and canonical Study Results.
- `skills/carwatch-saliva-analysis/SKILL.md`: laboratory merging, compliance,
  saliva features, and quality-control plots.
- `skills/carwatch-package-development/SKILL.md`: package architecture,
  invariants, tests, documentation, and public API changes.

Read the selected skill fully. Read its linked reference before the task it
names. For package changes, also read `carwatch-package-development`.

Non-negotiable package contracts:

- Raw events are immutable evidence; use conversion decisions for corrections.
- Sample IDs and filenames are opaque audit values. Do not infer protocol
  structure from their spelling.
- Complete Study Results are wide with participant index and day/sample/variable
  column levels. `simple=True` is display-only.
- Preserve registration, study-name, sample-position, timing, and source
  provenance through transformations.
- Use `uv run poe ci_check`, `uv run poe test`, and `uv run poe docs_clean`
  when the affected scope requires validation.
