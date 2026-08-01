Registration-aware raw-log processing
=====================================

CARWatch raw-log conversion uses a two-pass workflow. The first pass reconstructs
the protocol and reports anomalies. Researchers review the proposed decisions
either in a spreadsheet or in the optional interactive notebook editor. The
second pass applies those decisions to the original logs.
Conversion requires usable ``study_metadata`` registration events. Historical
metadata-free logs are loadable for inspection but are no longer converted by
assigning one study day per file.

Load participant folders
------------------------

Studies commonly store one folder per participant, with extracted combined CSV
files, ZIP exports, or both. Map the study-specific folder names to the exact
participant identifiers used in CARWatch filenames:

.. code-block:: python

    from pathlib import Path

    import carwatch as cw

    participant_folders = {
        "vp01": Path("logs/01_WE31"),
        "vp02": Path("logs/02_MU02"),
    }
    raw_logs, source_audit = cw.io.load_raw_logs_from_participant_folders(
        participant_folders,
        create_report=True,
    )

The loader searches recursively, prefers matching extracted combined CSV files,
uses matching ZIP members as a fallback, and reports every selected or excluded
source. The source audit contains the raw-event count for each selected source,
so it can be aggregated into an import overview. It excludes generic daily
files without a participant identifier and files naming a different participant.

Display the compact import overview with:

.. code-block:: python

    cw.io.summarize_source_audit(source_audit)

Create and edit the issue report
--------------------------------

Run the converter in warning mode to retain usable data and create the
resolution queue:

.. code-block:: python

    initial_results, conversion_report = (
        cw.logs.convert_raw_logs_to_study_manager_summary(
            raw_logs,
            errors="warn",
            create_report=True,
        )
    )
    conversion_report["issues"].to_csv("conversion_issues.csv")

The issue table is indexed by participant, canonical day, sample identifier,
and issue code. Upstream protocol and
day-assignment issues appear before sample-level consequences. The predefined
``user_decision="accept"`` cells are recommendations only; the first pass does
not execute them. Use ``resolution_status`` to distinguish ``unresolved``
recommendations from ``resolved`` decisions that were explicitly submitted.
``superseded`` means that a broader submitted decision, such as dropping the
day or participant, already covers that issue.

Edit ``user_decision`` and, where required, ``user_decision_value`` in the CSV.
Clear a decision to leave the issue unresolved. The complete proposed-action
and decision reference is part of the
:func:`carwatch.logs.convert_raw_logs_to_study_manager_summary` API
documentation.

Manual diary format
-------------------

When an accepted issue action uses a manual diary timestamp, provide one wide
CSV row per participant and canonical day. ``sampling_time_1`` corresponds to
the first registered sample position, independent of the physical tube ID.
Times use local 24-hour ``HH:MM`` notation; unused sampling positions may be
empty.

.. code-block:: text

    participant,day,date,awakening_time,sampling_time_1,sampling_time_2,sampling_time_3,sampling_time_4
    vp01,D1,2026-03-02,06:15,06:18,06:48,07:03,07:18
    vp01,D2,2026-03-03,06:20,06:22,06:52,07:07,07:22

``participant``, ``day``, ``date``, and ``awakening_time`` are mandatory.
The loader validates dates, times, duplicate participant-day rows, and gaps in
the numbered sampling columns before conversion.

Review issues interactively
---------------------------

Install the optional interactive dependencies with ``uv add "carwatch[interactive]"``.
The editor keeps decisions in memory, exposes only valid actions for each
issue, and refreshes the queue after applying upstream decisions in warning
mode. The final strict conversion still uses ``editor.decisions``.

.. code-block:: python

    from IPython.display import display

    editor = cw.logs.interactive_conversion_issue_report(
        raw_logs,
        conversion_report["issues"],
        manual_diary=manual_diary,
    )
    display(editor.widget)

    # Select an issue, set its decision, then click "Refresh remaining issues".
    study_results = cw.logs.convert_raw_logs_to_study_manager_summary(
        raw_logs,
        errors="raise",
        issue_decisions=editor.decisions,
        manual_diary=manual_diary,
    )

Apply decisions
---------------

Load the edited report and optional wide-format diary, then reconvert the
original logs:

.. code-block:: python

    decisions = cw.logs.load_conversion_issue_report("conversion_issues.csv")
    manual_diary = cw.io.load_manual_diary("manual_diary.csv")

    study_results, final_report = (
        cw.logs.convert_raw_logs_to_study_manager_summary(
            raw_logs,
            errors="raise",
            create_report=True,
            issue_decisions=decisions,
            manual_diary=manual_diary,
        )
    )

Diary sampling columns refer to ordered ``sample_position`` values, never to
letters or prefixes in physical sample IDs. Existing CARWatch timestamps are
not overwritten.

Check sampling compliance
-------------------------

Compliance is evaluated during conversion, after issue decisions and diary
patches have been applied. Relative samples are checked against awakening or
the preceding relative sample. Samples registered with
``saliva_absolute_times`` are checked against their fixed local clock time.

The default rules allow five minutes for the first awakening-relative sample,
five minutes for later relative intervals, and 15 minutes for fixed-time
samples:

.. code-block:: python

    checker = cw.compliance.SamplingComplianceChecker(
        awakening_delay_tolerance_min=5,
        sampling_delay_tolerance_min=5,
        absolute_time_tolerance_min=15,
        check_absolute_times=True,
    )

    study_results = cw.logs.convert_raw_logs_to_study_manager_summary(
        raw_logs,
        issue_decisions=decisions,
        manual_diary=manual_diary,
        compliance_checker=checker,
    )

``saliva_times`` describes intervals: its first value is measured from
awakening and each later value from the preceding relative sample.
``saliva_absolute_times`` follows the relative samples in registration order.
The sample IDs themselves are never interpreted.

When registration metadata contains no complete schedule, provide
``sampling_schedule``. Numeric fallback values are cumulative minutes from
awakening; clock values are absolute times. Set ``check_compliance=False`` only
when compliance cannot or should not be assessed.

Create analysis tables
----------------------

The converter returns the canonical wide Study Manager representation. Derive
one row per canonical day or expected sample only after the decisions have been
applied:

.. code-block:: python

    study_days = cw.logs.extract_day_summary_from_summary(study_results)
    study_samples = cw.logs.extract_sample_events_from_summary(study_results)

Remove study days containing a non-compliant sample without writing a pandas
filter:

.. code-block:: python

    analysis_results = cw.compliance.drop_non_compliant_samples(study_results)

The complete participant-day is removed by default because one invalid sample
can invalidate a curve-level feature. Use ``drop_entire_day=False`` to remove
only the failed sample observations. The default retains samples whose compliance was
intentionally not checked; use ``drop_unassessed=True`` to remove unassessed
days or samples as well. Canonical wide results remain wide, including after
laboratory merging.

Save and restore the canonical dataframe without flattening its participant
index or ``day``/``sample``/``variable`` column levels:

.. code-block:: python

    cw.io.save_study_results(study_results, "study_results.csv")
    study_results = cw.io.load_study_results("study_results.csv")

For display-only inspection without registration and log provenance:

.. code-block:: python

    study_results = cw.io.load_study_results(
        "study_results.csv",
        simple=True,
    )

The simplified representation retains the day-level collection and awakening
fields plus ``day_compliant``. Sample-level output includes ``sampling_time``,
``recorded_sample``, ``sample_position``, and ``sample_compliant``. The two
sample identifiers are required for physical-ID swap correction and
position-based laboratory matching, respectively. It is deliberately rejected
by merging, quality-control, plotting, and feature functions. Load the full
representation for those operations.

``load_study_results`` reads package-generated canonical results.
``load_study_manager_export`` instead reads the original flat CSV export from
the CARWatch Study Manager.

Use :func:`carwatch.logs.extract_registration_schedule_from_raw_logs` only when
detailed registration timestamps, source provenance, or manifest-defined
missing registrations require a separate audit. The converter reconstructs the
same schedule internally.

Use :func:`carwatch.logs.summarize_protocol` when only the cohort-level ordered
registration configurations need to be reviewed.
