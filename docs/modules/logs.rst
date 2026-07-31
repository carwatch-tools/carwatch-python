Raw-log processing
==================

.. currentmodule:: carwatch.logs

.. autosummary::
    :toctree: generated

    convert_raw_logs_to_study_manager_summary
    SamplingComplianceChecker
    drop_non_compliant_samples
    summarize_compliance
    load_conversion_issue_report
    summarize_protocol
    extract_registration_schedule_from_raw_logs
    extract_sample_events_from_summary
    extract_day_summary_from_summary

Deprecated forensic conveniences
---------------------------------

These functions bypass the final conversion decisions or duplicate a simple
selection from the canonical day view. They remain temporarily available for
migration.

.. autosummary::
    :toctree: generated

    extract_sample_events_from_raw_logs
    extract_awakening_events_from_raw_logs
    extract_awakening_events_from_summary
