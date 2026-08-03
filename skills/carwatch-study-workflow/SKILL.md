---
name: carwatch-study-workflow
description: Process CARWatch raw logs into validated canonical Study Results. Use when loading participant folders, reconstructing registration-aware study days, reviewing conversion issues, applying manual diary patches, configuring compliance, or preparing CARWatch data for downstream analysis.
---

# CARWatch Study Workflow

Use this skill for researcher-facing raw-log processing. Read
`references/conversion-decisions.md` before interpreting an issue report or
proposing a resolution.

## Preserve the data model

- Treat raw logs as immutable event history. Never patch a CSV event in place.
- Treat `study_metadata` as a registration/configuration event. A registration
  is not necessarily one study day.
- Treat every `saliva_ids` entry as an opaque physical identifier. Never infer
  a day, position, or condition from a filename or an ID prefix such as `A`,
  `B`, `C`, or `D`.
- Use chronological registration metadata and `day_expected` to reconstruct
  canonical `D1`, `D2`, ... days. Preserve registration and study-name fields
  as provenance.
- Use `sample_position`, not tube text, for schedule-aware and positional work.

## Follow the two-pass workflow

```python
from pathlib import Path

import carwatch as cw

raw_logs, source_audit = cw.io.load_raw_logs_from_participant_folders(
    participant_folders,
    create_report=True,
)

# Advisory pass: do not treat prefilled accept values as already applied.
_, report = cw.logs.convert_raw_logs_to_study_manager_summary(
    raw_logs,
    errors="warn",
    create_report=True,
)
issues = report["issues"]

# Apply only submitted non-empty decisions to the original logs.
final_results = cw.logs.convert_raw_logs_to_study_manager_summary(
    raw_logs,
    issue_decisions=decisions,
    manual_diary=manual_diary,
    errors="raise",
)
```

Use `errors="warn"` only to inspect and resolve anomalies. Use the second,
strict conversion for analysis results. `resolution_status="unresolved"` means
an advisory default was not submitted; `resolved` means a decision was applied;
`superseded` means an upstream decision already covers that issue.

## Select the appropriate review route

- Use `cw.logs.interactive_conversion_issue_report(...)` in Jupyter when a
  researcher wants an in-memory editor. Refresh after upstream decisions; use
  `editor.decisions` for the final strict conversion.
- Use `issues.to_csv(...)` and `cw.logs.load_conversion_issue_report(...)` for
  spreadsheet review. Retain `issue_id` and all context columns unchanged.
- Use `cw.io.load_manual_diary(...)` for a wide diary. Diary sampling columns
  are `sampling_time_1`, `sampling_time_2`, ... and refer to sample position.
  Existing app timestamps are never overwritten.

## Produce the canonical result

The final result is a complete wide dataframe:

- index: `participant`;
- column levels: `day`, `sample`, `variable`;
- day-level values: `sample="day"`;
- sample-level values: one registered expected sample per position.

Keep this complete form for package operations. `load_study_results(...,
simple=True)` is display-only and is intentionally rejected by merge,
compliance, feature, and plotting functions.

Use explicit extractors only for inspection or custom tabular work:

```python
study_days = cw.logs.extract_day_summary_from_summary(final_results)
study_samples = cw.logs.extract_sample_events_from_summary(final_results)
```

## Check and save

```python
overview = cw.io.summarize_source_audit(source_audit)
sample_anomalies = cw.compliance.find_sampling_anomalies(final_results)
analysis_results = cw.compliance.drop_non_compliant_samples(final_results)

cw.io.save_study_results(final_results, "study_results.csv")
```

Run compliance during conversion. Later relative samples are evaluated against
the app-updated target created by the preceding successful scan; absolute
samples are evaluated against their registered clock time.
