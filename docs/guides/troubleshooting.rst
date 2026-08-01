Troubleshooting
===============

Why are issues still present after the second conversion?
    A first-pass ``accept`` is advisory. Supply the edited report as
    ``issue_decisions`` in a second conversion. Inspect ``resolution_status``:
    ``unresolved`` still requires a decision, while ``superseded`` was covered
    by an accepted upstream decision.

Why does strict conversion stop despite a diary?
    The submitted decision requires a diary cell that is missing, has an
    incompatible participant/day, or contains an invalid local timestamp. The
    error names the required context and diary column.

Why is a sample unassessed?
    Compliance was not requested, the schedule is incomplete, or required
    timing context is unavailable. A checked but indeterminate sample is
    ``False`` rather than missing.

Why is AUC or slope missing?
    The curve has a missing biomarker value or lacks a complete, strictly
    increasing actual time series. Resolve timing issues or exclude that day;
    CARWatch does not substitute nominal timing for these metrics.

Why did a participant-folder source not load?
    Inspect ``source_audit``. The loader excludes foreign participant files,
    generic daily files without a participant ID, and duplicate CSV/ZIP copies
    according to its recorded selection reason.

Why does positional saliva merging fail?
    Laboratory data must have unique ``participant``, canonical ``day``, and
    positive ``sample_position`` combinations. Canonical days are ``D1``,
    ``D2``, and so on; do not use raw tube prefixes or laboratory-specific day
    labels without study-specific renaming.

Why does the report mention a registration-order violation?
    The participant's metadata sequence differs from the consistent cohort
    protocol order. The warning identifies both configurations and source
    files. It remains an auditable issue until a valid decision is submitted.
