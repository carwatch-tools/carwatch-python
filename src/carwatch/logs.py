"""Extract events and summaries from CARWatch log data."""

from __future__ import annotations

import json
import math
import warnings
from collections.abc import Callable, Mapping, Sequence
from datetime import date, datetime, time
from pathlib import Path
from typing import Any, Literal, overload

import pandas as pd
from pytz.exceptions import AmbiguousTimeError, NonExistentTimeError

from carwatch._conversion_report import (
    _COLLECTION_DATE_MODES,
    _DROP_DECISIONS,
    _details,
    _json_object,
    _RejectedDecisionWarning,
    ConversionReport,
    handle_conversion_issue,
    normalize_issue_decisions,
)
from carwatch._registrations import (
    RegistrationModel,
    build_registration_model,
    has_registration_metadata,
)
from carwatch.compliance import (
    SamplingComplianceChecker,
)
from carwatch.exceptions import SchemaError
from carwatch.io._manual_diary import normalize_manual_diary

__all__ = [
    "extract_registration_schedule_from_raw_logs",
    "summarize_protocol",
    "convert_raw_logs_to_study_manager_summary",
    "interactive_conversion_issue_report",
    "load_conversion_issue_report",
    "extract_day_summary_from_summary",
    "extract_sample_events_from_summary",
    "filter_unresolved_issues",
]

_RAW_LOG_INDEX = ["participant", "date", "timestamp"]
_REQUIRED_RAW_LOG_COLUMNS = {"action", "payload"}
_SUMMARY_COLUMN_LEVELS = ["day", "sample", "variable"]
_DAY_SAMPLE = "day"
_DAY_VARIABLES = (
    "date",
    "awakening_time",
    "awakening_type",
    "mismatch_summary",
)
_SAMPLE_VARIABLES = ("sampling_time", "barcode", "recorded_sample")
_TIMING_SOURCE_SAMPLE_VARIABLES = ("sampling_time_source",)
_COMPLIANCE_DAY_VARIABLES = (
    "day_compliant",
    "expected_sample_count",
    "recorded_sample_count",
    "assessed_sample_count",
    "compliant_sample_count",
    "non_compliant_samples",
)
_COMPLIANCE_SAMPLE_VARIABLES = (
    "schedule_type",
    "expected_interval_min",
    "actual_interval_min",
    "scheduled_sampling_time",
    "time_deviation_min",
    "sample_compliant",
)
_REGISTRATION_DAY_VARIABLES = (
    "registration",
    "study_name",
    "registration_day",
    "registration_sources",
    "possible_reregistration",
)
_REGISTRATION_SAMPLE_VARIABLES = (
    "sample_position",
    "day_expected",
    "day_scanned",
)


def load_conversion_issue_report(path: str | Path) -> pd.DataFrame:
    """Load an edited raw-log conversion issue report.

    This function implements the file boundary of the two-pass conversion
    workflow. Save ``conversion_report["issues"]`` with
    :meth:`pandas.DataFrame.to_csv`, edit ``user_decision`` and
    ``user_decision_value``, load the CSV with this function, and pass the
    result to :func:`convert_raw_logs_to_study_manager_summary`.

    Parameters
    ----------
    path
        CSV report containing at least ``participant``, ``issue_id``, and
        ``user_decision``. ``participant`` may be an ordinary column or an
        exported index column. Reports produced by the converter also contain
        the resolution-priority index level ``code`` and the complete issue
        context.

    Returns
    -------
    pandas.DataFrame
        Validated issue decisions indexed by ``participant``, ``day``,
        ``sample_id``, and ``code``.
        Rows are sorted in conversion-resolution order. Empty decision cells
        remain empty and therefore leave the corresponding issue unresolved.
        An existing ``resolution_status`` column is retained for audit purposes
        but does not itself execute a decision.

    Raises
    ------
    FileNotFoundError
        If ``path`` does not exist.
    ValueError
        If the file is not CSV, issue IDs are missing or duplicated, a decision
        is unsupported, a parameterized decision has no value, or the report
        contains obsolete diary action names.

    Notes
    -----
    Allowed ``user_decision`` values and their issue-specific parameters are
    documented in :func:`convert_raw_logs_to_study_manager_summary`. Keep the
    remaining report columns unchanged: stable issue IDs are used to match
    decisions to the same anomalies when the raw logs are converted again.

    """
    path = Path(path)
    if path.suffix.lower() != ".csv":
        raise ValueError("Conversion issue reports must be CSV files.")
    issues = pd.read_csv(path, dtype="string", keep_default_na=False)
    return normalize_issue_decisions(issues)


def interactive_conversion_issue_report(
    raw_logs: pd.DataFrame,
    issues: pd.DataFrame,
    *,
    protocol_manifest: Sequence[Mapping] | None = None,
    sampling_schedule: Any = None,
    manual_diary: pd.DataFrame | None = None,
    check_compliance: bool = True,
    compliance_checker: SamplingComplianceChecker | None = None,
) -> Any:
    """Create an interactive Jupyter editor for conversion decisions.

    This is the in-notebook alternative to exporting and reloading the
    ``conversion_report["issues"]`` CSV. It presents unresolved conversion
    issues in a read-only table and provides context-specific controls for
    ``user_decision`` and ``user_decision_value``. The editor does not modify
    the supplied dataframe or convert the logs until its **Refresh remaining
    issues** button is selected. Mouse and arrow-key row selection both update
    the adjacent issue details and decision controls.

    Refresh applies the current decisions to the original logs with
    ``errors="warn"`` and replaces the table with only still-unresolved issues.
    If a diary-backed decision cannot be applied, the editor leaves that issue
    unresolved for manual correction and continues refreshing the remaining
    decisions. Other conversion failures keep the current table unchanged.
    After a successful refresh, the editor selects the first decision requiring
    manual correction or otherwise the first remaining issue.
    It retains accepted upstream decisions internally, so
    :attr:`~carwatch._issue_editor.ConversionIssueEditor.decisions` remains the
    complete executable decision dataframe for final strict conversion.

    Parameters
    ----------
    raw_logs
        Event dataframe returned by :func:`carwatch.io.load_raw_logs`.
    issues
        Editable issue dataframe from ``conversion_report["issues"]``. The
        initial report is advisory: its prefilled ``accept`` values become
        effective only when the editor is refreshed or the dataframe is passed
        directly to :func:`convert_raw_logs_to_study_manager_summary`.
    protocol_manifest, sampling_schedule, manual_diary, check_compliance,
    compliance_checker
        Conversion settings forwarded unchanged whenever the editor refreshes.
        Supply the same settings that were used to create ``issues``.

    Returns
    -------
    carwatch._issue_editor.ConversionIssueEditor
        Handle containing ``widget`` for display, ``grid`` for inspection, and
        ``decisions`` for the final conversion. The visible grid contains only
        unresolved issues; ``decisions`` includes the cumulative decision
        history required to retain accepted upstream corrections.

    Raises
    ------
    ImportError
        If the optional interactive dependencies are unavailable. Install them
        with ``pip install "carwatch[interactive]"`` or
        ``uv add "carwatch[interactive]"``.
    ValueError
        If ``issues`` is not a valid conversion issue report.

    Examples
    --------
    Create an advisory report, then resolve it interactively:

    >>> _, report = convert_raw_logs_to_study_manager_summary(
    ...     raw_logs, errors="warn", create_report=True
    ... )
    >>> editor = interactive_conversion_issue_report(
    ...     raw_logs, report["issues"], manual_diary=manual_diary
    ... )
    >>> display(editor.widget)
    >>> final = convert_raw_logs_to_study_manager_summary(
    ...     raw_logs,
    ...     errors="raise",
    ...     issue_decisions=editor.decisions,
    ...     manual_diary=manual_diary,
    ... )

    Notes
    -----
    The interactive editor is intended for Jupyter. CSV export through
    :meth:`pandas.DataFrame.to_csv` and
    :func:`load_conversion_issue_report` remains supported for external review
    or spreadsheet-based decisions.

    """
    from carwatch._issue_editor import ConversionIssueEditor

    return ConversionIssueEditor(
        raw_logs=raw_logs,
        issues=issues,
        convert=convert_raw_logs_to_study_manager_summary,
        protocol_manifest=protocol_manifest,
        sampling_schedule=sampling_schedule,
        manual_diary=manual_diary,
        check_compliance=check_compliance,
        compliance_checker=compliance_checker,
    )


@overload
def convert_raw_logs_to_study_manager_summary(
    raw_logs: pd.DataFrame,
    *,
    protocol_manifest: Sequence[Mapping] | None = None,
    errors: str = "raise",
    create_report: Literal[False] = False,
    issue_decisions: pd.DataFrame | None = None,
    sampling_schedule=None,
    manual_diary: pd.DataFrame | None = None,
    check_compliance: bool = True,
    compliance_checker: SamplingComplianceChecker | None = None,
) -> pd.DataFrame: ...


@overload
def convert_raw_logs_to_study_manager_summary(
    raw_logs: pd.DataFrame,
    *,
    protocol_manifest: Sequence[Mapping] | None = None,
    errors: str = "raise",
    create_report: Literal[True],
    issue_decisions: pd.DataFrame | None = None,
    sampling_schedule=None,
    manual_diary: pd.DataFrame | None = None,
    check_compliance: bool = True,
    compliance_checker: SamplingComplianceChecker | None = None,
) -> tuple[pd.DataFrame, dict[str, object]]: ...


def convert_raw_logs_to_study_manager_summary(
    raw_logs: pd.DataFrame,
    *,
    protocol_manifest: Sequence[Mapping] | None = None,
    errors: str = "raise",
    create_report: bool = False,
    issue_decisions: pd.DataFrame | None = None,
    sampling_schedule=None,
    manual_diary: pd.DataFrame | None = None,
    check_compliance: bool = True,
    compliance_checker: SamplingComplianceChecker | None = None,
) -> pd.DataFrame | tuple[pd.DataFrame, dict[str, object]]:
    """Convert raw CARWatch logs to a canonical Study Manager summary.

    This is the main entry point for reconstructing research data from CARWatch
    app logs. The function combines all participant events chronologically,
    reconstructs registrations from ``study_metadata``, and flattens each
    ``(registration, registration_day)`` pair into canonical study days
    ``D1``, ``D2``, and so on.

    A registration represents one app configuration event, not necessarily one
    study day. ``registration`` is its numeric canonical protocol position,
    ``study_name`` is its human-readable identifier, and ``registration_day``
    is the day within that configuration. Sample identifiers are treated as
    opaque strings. Their order in ``saliva_ids`` defines the one-based
    ``sample_position``; identifier prefixes and filenames never define
    protocol order.

    Parameters
    ----------
    raw_logs
        Event dataframe returned by :func:`carwatch.io.load_raw_logs`.
    protocol_manifest
        Optional ordered registration configurations. Each entry uses the same
        schedule fields as ``study_metadata``, including ordered ``saliva_ids``
        and ``study_days``. Use a manifest when cohort order cannot be inferred,
        registrations use participant-specific identifiers, or a completely
        missing registration must retain its protocol position.
    errors
        ``"raise"`` stops at the first unresolved registration or scan anomaly.
        ``"warn"`` emits warnings and returns the usable, conservatively
        normalized data. Decisions supplied through ``issue_decisions`` resolve
        matching anomalies before strictness is applied.
    create_report
        Return the structured conversion report together with the summary. The
        first report contains predefined ``user_decision="accept"`` values as
        recommendations only; they are not executed until that report is passed
        back through ``issue_decisions``.
    issue_decisions
        Edited issue dataframe produced by an earlier conversion or loaded with
        :func:`load_conversion_issue_report`. Non-empty decisions are validated
        and applied while reconverting the original raw logs. A decision whose
        issue disappears after an accepted upstream correction does not count as
        unrelated: it stays quiet if nothing entered is lost and is reported
        otherwise (see Notes). Unrelated stale issue IDs are rejected.
    sampling_schedule
        Final sampling-time fallback for ``change`` decisions with
        ``user_decision_value="use_default"`` when registration metadata does
        not contain usable relative ``saliva_times`` or absolute
        ``saliva_absolute_times``. Numeric values are minutes relative to
        awakening; clock strings are absolute times. A mapping can provide
        separate schedules by canonical day. The same fallback is used for
        compliance when metadata contains no complete schedule. Numeric
        fallback values are cumulative offsets; compliance converts them to
        the corresponding consecutive intervals.
    manual_diary
        Wide-format diary returned by :func:`carwatch.io.load_manual_diary`.
        Accepted ``use_manual_diary_awakening_time`` and
        ``use_manual_diary_sampling_time`` actions use the exact matching diary
        timestamp. Existing CARWatch timestamps are never overwritten.
    check_compliance
        Evaluate sample- and day-level timing compliance after all submitted
        issue decisions have been applied. Registration metadata supplies the
        schedule. If it contains no complete usable schedule,
        ``sampling_schedule`` is required. Set this parameter to ``False`` to
        skip the check and leave compliance fields missing.
    compliance_checker
        Optional :class:`~carwatch.compliance.SamplingComplianceChecker`
        containing the compliance tolerances. The default permits a
        five-minute deviation for the first awakening-relative sample, a
        five-minute deviation for later relative intervals, and a 15-minute
        deviation for fixed-time samples. Fixed-time checking is enabled by
        default.

    Returns
    -------
    pandas.DataFrame or tuple[pandas.DataFrame, dict]
        One row per participant with the same ``day``/``sample``/``variable``
        column levels as :func:`carwatch.io.load_study_manager_export`. When
        ``create_report=True``, the dataframe and its structured conversion
        report are returned as a tuple. When compliance is enabled, the
        dataframe also stores the resolved schedule, signed timing deviations,
        sample compliance, and aggregated day compliance. Each sample's
        ``sampling_time_source`` is ``"app"``, ``"manual_diary"``, or
        ``"schedule"``; :func:`carwatch.merge.merge_saliva` preserves it.

    Raises
    ------
    carwatch.exceptions.SchemaError
        If input schemas are invalid or an unresolved anomaly is encountered
        with ``errors="raise"``, including an entered decision that is not
        applied.
    ValueError
        If issue decisions, parameter values, diary timestamps, or fallback
        schedules are invalid.

    Notes
    -----
    **Structured report**

    The returned dictionary contains:

    - ``summary``: input/output counts, canonical day count, expected sampling
      positions, recorded sample events, and issue count;
    - ``issues``: a resolution-priority dataframe with the non-unique
      ``participant``/``day``/``sample_id``/``code`` index. Context columns identify registration,
      registration day, canonical day, sample position, and sample ID.
      ``details`` contains machine-readable JSON, and ``issue_id`` is the stable
      key used during reconversion. ``resolution_status`` is ``unresolved``
      when the issue has no submitted decision or its decision was entered but
      not applied, ``resolved`` when the matching issue ID had an explicit
      submitted decision that was not rejected or an awakening time submitted
      for an earlier ID of the issue was applied, and ``superseded`` when a
      broader submitted decision such as dropping its day or participant already
      covers the issue. A prefilled
      ``user_decision="accept"`` remains advisory while the status is
      ``unresolved``.

    **Issue codes and proposed actions**

    The converter can report the following issues. ``accept`` executes the
    listed ``proposed_action`` during the second conversion:

    - ``invalid_study_metadata`` -> ``ignore_metadata_event``;
    - ``scan_before_registration_metadata`` -> ``drop_sample``;
    - ``ambiguous_protocol_order`` and ``cyclic_protocol_order`` ->
      ``use_deterministic_protocol_order``;
    - ``registration_order_violation`` -> ``reuse_registration``;
    - ``manifest_registration_missing`` -> ``keep_missing_registration``;
    - ``invalid_day_expected`` -> ``drop_sample``;
    - ``multiple_collection_dates`` -> ``use_earliest_collection_date``;
    - ``possible_reregistration`` -> ``reuse_registration``;
    - ``missing_awakening_time`` ->
      ``use_manual_diary_awakening_time``;
    - ``expected_sample_not_in_active_metadata`` ->
      ``override_expected_sample`` when the recorded sample is a safe target,
      otherwise ``drop_sample``;
    - ``duplicate_scheduled_sample_events`` -> ``keep_earliest_scan`` or
      ``reassign_to_recorded_sample`` when the recorded sample identifies a
      free scheduled position;
    - ``non_increasing_sampling_times`` -> ``drop_day``;
    - ``missing_scheduled_sample_event`` ->
      ``use_manual_diary_sampling_time``.

    **User decisions**

    ``user_decision`` supports:

    - an empty cell to leave the issue unresolved;
    - ``accept`` to execute ``proposed_action``;
    - ``keep`` to decline the proposal and retain the conservative unresolved
      treatment;
    - ``drop_sample``, ``drop_day``, or ``drop_participant`` to clear the
      corresponding scope;
    - ``override_expected_sample`` with an exact, case-sensitive registered
      sample ID in ``user_decision_value``;
    - ``change`` with an issue-specific ``user_decision_value``.

    A drop on an issue that is still part of the report applies to the day or
    sample as it is after all corrections, including data that a
    re-registration or collection-date decision moved there.

    Another submitted correction can also change or remove the issue that
    carries a drop, so that its ``issue_id`` is not reproduced. The drop is
    then applied from the ``participant``, ``day``, and ``sample_id`` of the
    submitted row, so keep these columns unchanged. This includes scans of that
    day that were left out until the correction was accepted. For example, if
    accepting a re-registration brings back scans of day 2, an older
    ``drop_day`` on day 2 removes them too. Such a drop is not applied
    if its participant, day, or sample is not part of the results, if the day
    belongs to a registration that a re-registration or collection-date
    decision moved data into or out of (this covers all days of that
    registration), or, for ``drop_sample``, if the sample holds a scan that
    another decision assigned to it. ``drop_participant`` on a cohort-wide
    issue is never applied. In these cases ``errors="raise"`` raises, and
    ``errors="warn"`` warns and keeps the data. If no suitable issue is left to
    carry the drop, remove the data from the results after conversion.

    An accepted ``drop_day`` proposal is not a ``drop_day`` decision: if
    another correction removes the anomaly, the day is kept.

    Supported ``change`` values are:

    - for ``multiple_collection_dates``:
      ``use_earliest_collection_date``,
      ``use_latest_collection_date``, or a complete JSON mapping such as
      ``{"2025-06-03":"D1","2025-06-05":"D3"}``;
    - for ``possible_reregistration``: JSON such as
      ``{"registration":2}`` or
      ``{"registration":"study-name"}``;
    - for ``missing_scheduled_sample_event``:
      ``use_manual_diary_sampling_time`` or ``use_default``. ``use_default``
      tries registered relative times, registered absolute times, and then
      ``sampling_schedule``. Relative times require an awakening time;
    - for ``missing_awakening_time``:
      ``use_manual_diary_awakening_time`` or an explicit local timestamp in
      ``YYYY-MM-DD HH:MM`` format. ``use_default`` is not valid for awakening.
    - for ``non_increasing_sampling_times``:
      ``sort_samples_by_time`` to assign complete scan events chronologically
      to the registered sample positions. Sampling time, barcode, recorded
      sample, and source provenance move together.

    Another submitted correction can also change or remove a
    ``missing_awakening_time`` issue, so that its ``issue_id`` is not
    reproduced. A submitted decision on the current issue of that day replaces
    the earlier one. Otherwise a ``change`` decision (typed time or
    ``use_manual_diary_awakening_time``) is applied to the ``participant`` and
    ``day`` of the submitted row if the day has no awakening time after all
    corrections and the date of the time matches the collection date of the
    day. It is not applied if the participant or day is not part of the
    results, the day already has an awakening time, the dates differ, the day
    has no collection date and another day has data of the date of the time,
    the submitted rows give different times, or, for the diary time, a
    re-registration or collection-date decision moved data into or out of the
    day's registration. In these cases ``errors="raise"`` raises, and
    ``errors="warn"`` warns and keeps the data. A submitted drop of the day or
    participant takes precedence. An accepted
    ``use_manual_diary_awakening_time`` proposal is not applied to a changed
    issue; if the diary has an awakening time for the day, the day has none, and
    no issue of the report asks for one, this raises or warns as well.

    The same holds for every other entered decision (``change``,
    ``override_expected_sample``, or a drop): if it is not applied,
    ``errors="raise"`` raises and ``errors="warn"`` warns. This includes a
    decision whose effect is discarded, such as an override of a scan that
    stays excluded. Nothing is applied by guessing a new target.

    A decision that is not applied stays quiet if an applied drop covers it, if
    a decision on the current issue of the same kind and target replaces it, or
    if the results already hold what it asks for. Drops follow the scans of an
    override, date mapping, or sorting to where they are now. A date mapping
    needs dropped days, a sorting a day or sample drop for each of its scans.
    ``sort_samples_by_time`` replaces the assignment of the scans it sorts: an
    override that was in effect before is not reported when the sorting moves
    its scan to another sample of the day. ``keep`` and empty cells ask for
    nothing, and an ``accept`` ends with its anomaly, except for the diary
    proposals: a sampling time is reported like the awakening time above if the
    diary has a usable value, the sample has no time, and no issue asks for
    one.

    Diary actions require the exact participant/day/position cell and fail
    explicitly if it is absent. Raw timestamps, barcodes, source files, and
    payload provenance are preserved during reassignment. Former
    ``patch_sampling_time`` and ``patch_awakening_time`` reports are rejected
    and must be regenerated.

    Examples
    --------
    First create an advisory report:

    >>> summary, report = convert_raw_logs_to_study_manager_summary(
    ...     raw_logs, errors="warn", create_report=True
    ... )
    >>> report["issues"].to_csv("conversion_issues.csv")

    After editing the CSV, apply the non-empty decisions to the original logs:

    >>> decisions = load_conversion_issue_report("conversion_issues.csv")
    >>> final = convert_raw_logs_to_study_manager_summary(
    ...     raw_logs,
    ...     errors="raise",
    ...     issue_decisions=decisions,
    ...     manual_diary=manual_diary,
    ... )

    """
    if not isinstance(check_compliance, bool):
        raise TypeError("'check_compliance' must be a boolean.")
    if compliance_checker is not None and not isinstance(
        compliance_checker, SamplingComplianceChecker
    ):
        raise TypeError(
            "'compliance_checker' must be a SamplingComplianceChecker or None."
        )
    if not check_compliance and compliance_checker is not None:
        raise ValueError(
            "'compliance_checker' cannot be supplied when 'check_compliance=False'."
        )
    raw_logs = _normalize_raw_logs(raw_logs)
    diary = normalize_manual_diary(manual_diary) if manual_diary is not None else None
    collect_issues = create_report or issue_decisions is not None
    if "source_file" not in raw_logs:
        raise SchemaError("Raw logs require a 'source_file' column for conversion.")
    if has_registration_metadata(raw_logs):
        report = (
            ConversionReport.from_raw_logs(
                raw_logs,
                issue_decisions=issue_decisions,
            )
            if collect_issues
            else None
        )
        model = build_registration_model(
            raw_logs,
            protocol_manifest=protocol_manifest,
            errors=errors,
            report=report,
        )
        result = _registration_summary(
            model,
            errors=errors,
            report=report,
            sampling_schedule=sampling_schedule,
        )
        if report is not None:
            result = _apply_issue_decisions(
                result,
                issues=report.decision_frame(),
                schedule=model.schedule,
                sampling_schedule=sampling_schedule,
                manual_diary=diary,
                timezone=model.events["timestamp"].dt.tz,
                events=model.events,
                errors=errors,
                report=report,
            )
        if check_compliance:
            result = _add_sampling_compliance(
                result,
                schedule=model.schedule,
                sampling_schedule=sampling_schedule,
                checker=compliance_checker or SamplingComplianceChecker(),
            )
        if not create_report:
            if report is not None:
                report.validate_decisions_encountered()
            return result
        conversion_report = report.finalize(
            output_participant_count=len(result),
            canonical_day_count=model.schedule["day"].nunique(),
            expected_sample_position_count=len(model.schedule),
            recorded_sample_event_count=_recorded_sample_event_count(result),
        )
        return result, conversion_report
    raise SchemaError(
        "Raw-log conversion requires usable 'study_metadata' registration events. "
        "Metadata-free legacy conversion is no longer supported."
    )


def extract_registration_schedule_from_raw_logs(
    raw_logs: pd.DataFrame,
    *,
    protocol_manifest: Sequence[Mapping] | None = None,
    errors: str = "raise",
) -> pd.DataFrame:
    """Reconstruct the expected registration and sampling schedule.

    This is an optional audit view of the model used internally by
    :func:`convert_raw_logs_to_study_manager_summary`. It is not required before
    conversion. Use it when individual registration timestamps, source files,
    configuration days, or expected sample positions must be inspected.

    ``study_metadata.study_name`` is retained as the human-readable
    ``study_name``. Numeric ``registration`` records canonical protocol order.
    Each registration may contribute one or more ``registration_day`` values,
    which are flattened to canonical ``day`` values. Sample IDs remain opaque;
    their ordered metadata position defines ``sample_position``.

    Parameters
    ----------
    raw_logs
        Event dataframe returned by :func:`carwatch.io.load_raw_logs`.
    protocol_manifest
        Optional ordered registration configurations. Manifest entries can
        retain registrations that are entirely absent from a participant's
        logs.
    errors
        ``"raise"`` rejects reconstruction anomalies. ``"warn"`` retains the
        usable schedule and emits warnings. This function does not create an
        editable conversion report.

    Returns
    -------
    pandas.DataFrame
        One row per participant and expected sampling position. Columns are
        ``participant``, ``registration``, ``study_name``,
        ``registration_day``, ``day``, ``sample_position``, ``sample_id``,
        ``registered_at``, ``source_files``, ``study_days``, ``saliva_times``,
        ``saliva_absolute_times``, and ``possible_reregistration``. Missing
        manifest-defined registrations retain their canonical positions with a
        missing ``registered_at`` value.

    Notes
    -----
    Registration order is inferred from chronological cohort transitions unless
    ``protocol_manifest`` is supplied. Identifier text, including A/B/C/D-style
    prefixes, is never interpreted.

    """
    frame = _normalize_raw_logs(raw_logs)
    model = build_registration_model(
        frame,
        protocol_manifest=protocol_manifest,
        errors=errors,
    )
    return model.schedule.copy()


def summarize_protocol(
    raw_logs: pd.DataFrame,
    *,
    protocol_manifest: Sequence[Mapping] | None = None,
    errors: str = "raise",
) -> pd.DataFrame:
    """Summarize the cohort's canonical registration protocol.

    Use this optional overview to inspect the configuration inferred from raw
    CARWatch logs or imposed through ``protocol_manifest``. It contains one row
    per canonical registration, unlike
    :func:`extract_registration_schedule_from_raw_logs`, which contains one row
    per participant, canonical day, and expected sample position.

    Parameters
    ----------
    raw_logs
        Event dataframe returned by :func:`carwatch.io.load_raw_logs`.
    protocol_manifest
        Optional ordered registration configurations. Supply it when protocol
        order is ambiguous or an entirely missing registration must retain its
        canonical position.
    errors
        ``"raise"`` rejects reconstruction anomalies. ``"warn"`` retains the
        usable protocol and emits warnings.

    Returns
    -------
    pandas.DataFrame
        One row per canonical registration, ordered by ``registration``. It
        contains ``study_name``, ``canonical_days`` (a list of registration-day
        and canonical-day mappings), ``study_days``, ordered ``saliva_ids``,
        timing configuration, duplicate-check settings, and ``order_source``
        (``"cohort_inference"`` or ``"manifest"``). Sample identifiers remain
        opaque and are never interpreted.

    Notes
    -----
    This function replaces the former ``conversion_report["protocol"]`` field.
    It is not required for conversion; call it when the cohort-level protocol
    itself needs to be reviewed. Use
    :func:`extract_registration_schedule_from_raw_logs` for participant-specific
    registration timestamps and source provenance.

    """
    from carwatch._registrations import _protocol_report_entries

    frame = _normalize_raw_logs(raw_logs)
    model = build_registration_model(
        frame,
        protocol_manifest=protocol_manifest,
        errors=errors,
    )
    return pd.DataFrame(
        _protocol_report_entries(
            model.protocol,
            order_source=(
                "manifest" if protocol_manifest is not None else "cohort_inference"
            ),
        )
    )


def _registration_summary(
    model: RegistrationModel,
    *,
    errors: str,
    report: ConversionReport | None,
    sampling_schedule,
) -> pd.DataFrame:
    schedule = model.schedule
    events = model.events
    scans = _registration_scans(
        events,
        schedule=schedule,
        protocol=model.protocol,
        errors=errors,
        report=report,
    )
    participants = schedule["participant"].drop_duplicates().tolist()
    days = schedule["day"].drop_duplicates().tolist()
    samples_by_day = {
        day: group["sample_id"].drop_duplicates().tolist()
        for day, group in schedule.groupby("day", sort=False)
    }
    columns = _registration_summary_columns(days, samples_by_day)
    rows = [
        _registration_participant_row(
            participant,
            days=days,
            samples_by_day=samples_by_day,
            schedule=schedule,
            events=events,
            scans=scans,
        )
        for participant in participants
    ]
    result = pd.DataFrame(
        rows,
        index=pd.Index(participants, name="participant", dtype="string"),
    ).reindex(columns=columns)
    result.columns = pd.MultiIndex.from_tuples(columns, names=_SUMMARY_COLUMN_LEVELS)
    raw_recorded_keys = scans.attrs.get("raw_recorded_keys", set())
    covered_missing_keys = scans.attrs.get("covered_missing_keys", set())
    _record_missing_awakening_issues(
        result,
        schedule=schedule,
        raw_recorded_keys=raw_recorded_keys,
        covered_missing_keys=covered_missing_keys,
        fallback_schedule=sampling_schedule,
        timezone=events["timestamp"].dt.tz,
        errors=errors,
        report=report,
    )
    _record_missing_sample_issues(
        schedule,
        raw_recorded_keys=raw_recorded_keys,
        covered_missing_keys=covered_missing_keys,
        errors=errors,
        report=report,
    )
    return _set_summary_string_dtypes(result)


def _record_missing_awakening_issues(
    summary: pd.DataFrame,
    *,
    schedule: pd.DataFrame,
    raw_recorded_keys: set[tuple[str, str, str]],
    covered_missing_keys: set[tuple[str, str, str]],
    fallback_schedule,
    timezone,
    errors: str,
    report: ConversionReport | None,
) -> None:
    if report is None:
        return
    missing = schedule.loc[
        [
            (
                row.participant,
                row.day,
                row.sample_id,
            )
            not in raw_recorded_keys | covered_missing_keys
            for row in schedule.itertuples(index=False)
        ]
    ]
    for (participant, day), day_schedule in missing.groupby(
        ["participant", "day"], sort=False
    ):
        awakening_time = summary.at[participant, (day, _DAY_SAMPLE, "awakening_time")]
        if pd.notna(awakening_time):
            continue
        relative_samples = []
        for _, expected in day_schedule.iterrows():
            try:
                scheduled_value, _ = _scheduled_patch_value(
                    expected,
                    fallback_schedule=fallback_schedule,
                )
            except ValueError:
                continue
            if isinstance(scheduled_value, float):
                relative_samples.append(str(expected["sample_id"]))
        if not relative_samples:
            continue
        first = day_schedule.iloc[0]
        collection_date = summary.at[participant, (day, _DAY_SAMPLE, "date")]
        handle_conversion_issue(
            "A canonical study day has missing samples with relative scheduled "
            "times but no awakening time: "
            f"participant={participant!r}, day={day!r}, "
            f"study_name={first['study_name']!r}.",
            errors=errors,
            report=report,
            code="missing_awakening_time",
            participant=str(participant),
            registration=int(first["registration"]),
            registration_day=int(first["registration_day"]),
            day=str(day),
            details={
                "collection_date": collection_date,
                "relative_sample_ids": relative_samples,
                "source_files": first["source_files"],
                "timezone": str(timezone) if timezone is not None else None,
                "input_format": "YYYY-MM-DD HH:MM",
            },
            proposed_action="use_manual_diary_awakening_time",
            proposed_action_description=(
                "Use the awakening time from the manual diary."
            ),
        )


def _record_missing_sample_issues(
    schedule: pd.DataFrame,
    *,
    raw_recorded_keys: set[tuple[str, str, str]],
    covered_missing_keys: set[tuple[str, str, str]],
    errors: str,
    report: ConversionReport | None,
) -> None:
    if report is None:
        return
    for expected in schedule.itertuples(index=False):
        key = (expected.participant, expected.day, expected.sample_id)
        if key in raw_recorded_keys or key in covered_missing_keys:
            continue
        handle_conversion_issue(
            "An expected scheduled sample has no barcode scan: "
            f"participant={expected.participant!r}, day={expected.day!r}, "
            f"sample={expected.sample_id!r}, "
            f"study_name={expected.study_name!r}.",
            errors=errors,
            report=report,
            code="missing_scheduled_sample_event",
            participant=expected.participant,
            registration=int(expected.registration),
            registration_day=int(expected.registration_day),
            day=expected.day,
            sample_position=int(expected.sample_position),
            sample_id=expected.sample_id,
            details={
                "registered_at": expected.registered_at,
                "source_files": expected.source_files,
                "saliva_times": expected.saliva_times,
                "saliva_absolute_times": expected.saliva_absolute_times,
            },
            proposed_action="use_manual_diary_sampling_time",
            proposed_action_description=(
                "Use the sampling time from the manual diary."
            ),
        )


def _registration_scans(
    events: pd.DataFrame,
    *,
    schedule: pd.DataFrame,
    protocol: Sequence,
    errors: str,
    report: ConversionReport | None = None,
) -> pd.DataFrame:
    rows = []
    proposed_override_targets: set[tuple[str, str, str]] = set()
    occupied_expected_samples = _occupied_expected_samples(events)
    # Decisions whose effect can still be discarded below: overrides by the
    # event of their scan, and date choices by their participant day.
    overrides: dict[object, str] = {}
    date_choices: list[tuple[str, tuple[str, str]]] = []
    for _, row in events.loc[events["action"].eq("barcode_scanned")].iterrows():
        config = row["_config"]
        day = row["_day"]
        if config is None or pd.isna(day):
            continue
        payload = row["payload"] or {}
        scheduled_sample = _normalized_event_sample(
            row,
            override_column="_scheduled_sample_override",
            payload_value=_scheduled_sample(payload),
        )
        if scheduled_sample not in config.saliva_ids:
            recorded_sample = _normalized_event_sample(
                row,
                override_column="_recorded_sample_override",
                payload_value=payload.get("sample_scanned") or scheduled_sample,
            )
            override_target = _automatic_expected_sample_override(
                participant=str(row["participant"]),
                day=str(day),
                scheduled_sample=scheduled_sample,
                recorded_sample=recorded_sample,
                active_saliva_ids=config.saliva_ids,
                occupied_expected_samples=occupied_expected_samples,
            )
            if override_target is None:
                proposed_action = "drop_sample"
                proposed_action_description = (
                    "The scan is excluded because its scheduled sample cannot be "
                    "resolved to an active sample position. Set "
                    "user_decision='override_expected_sample' and provide an exact "
                    "registered ID in user_decision_value to reassign it manually."
                )
            else:
                proposed_action = "override_expected_sample"
                proposed_action_description = (
                    f"Replace invalid expected sample {scheduled_sample!r} with "
                    f"valid recorded sample {override_target!r}, preserving the "
                    "original sampling time, barcode, and recorded sample."
                )
                proposed_override_targets.add(
                    (str(row["participant"]), str(day), override_target)
                )
            message = (
                "Barcode scan expected sample is absent from active registration "
                f"metadata: participant={row['participant']!r}, "
                f"sample={scheduled_sample!r}, study_name={config.study_name!r}, "
                f"source_file={row['source_file']!r}."
            )
            decision = handle_conversion_issue(
                message,
                errors=errors,
                report=report,
                code="expected_sample_not_in_active_metadata",
                participant=str(row["participant"]),
                registration=int(row["_registration"]),
                registration_day=int(row["_registration_day"]),
                day=str(day),
                details={
                    "scheduled_sample": scheduled_sample,
                    "active_saliva_ids": config.saliva_ids,
                    "timestamp": row["timestamp"],
                    "source_file": row["source_file"],
                },
                proposed_action=proposed_action,
                proposed_action_description=proposed_action_description,
            )
            if decision == "accept" and override_target is not None:
                scheduled_sample = override_target
                report.assigned_samples.add(
                    (str(row["participant"]), str(day), override_target)
                )
            elif decision == "override_expected_sample":
                overrides[row.name] = decision.issue_id
                scheduled_sample = decision.value
                if not scheduled_sample:
                    raise ValueError(
                        "'override_expected_sample' requires a non-empty "
                        "'user_decision_value'."
                    )
                if scheduled_sample not in config.saliva_ids:
                    raise ValueError(
                        "Cannot override an expected sample with an ID outside the "
                        "active registration: "
                        f"participant={row['participant']!r}, "
                        f"source_file={row['source_file']!r}, "
                        f"requested_sample={scheduled_sample!r}, "
                        f"active_saliva_ids={list(config.saliva_ids)!r}."
                    )
                report.assigned_samples.add(
                    (str(row["participant"]), str(day), scheduled_sample)
                )
            else:
                continue
        sample_position = config.saliva_ids.index(scheduled_sample) + 1
        recorded_sample = _normalized_event_sample(
            row,
            override_column="_recorded_sample_override",
            payload_value=payload.get("sample_scanned") or scheduled_sample,
        )
        rows.append(
            {
                "_event": row.name,
                "participant": str(row["participant"]),
                "registration": int(row["_registration"]),
                "study_name": config.study_name,
                "registration_day": int(row["_registration_day"]),
                "day": str(day),
                "scheduled_sample": scheduled_sample,
                "sample_position": sample_position,
                "sampling_time": _floor_seconds(row["timestamp"]),
                "barcode": payload.get("barcode_value"),
                "recorded_sample": recorded_sample,
                "day_expected": payload.get("day_expected"),
                "day_scanned": payload.get("day_scanned"),
                "source_file": row["source_file"],
                "_active_saliva_ids": config.saliva_ids,
                "_registration_unresolved": bool(
                    row.get("_registration_unresolved", False)
                ),
            }
        )
    scans = pd.DataFrame(rows)
    if scans.empty:
        scans.attrs["raw_recorded_keys"] = set()
        scans.attrs["covered_missing_keys"] = proposed_override_targets
        scans.attrs["unresolved_day_dates"] = set()
        scans.attrs["selected_day_dates"] = {}
        return scans
    unresolved_day_dates: set[tuple[str, str]] = set()
    covered_missing_keys = set(proposed_override_targets)
    selected_day_dates: dict[tuple[str, str], str] = {}
    scans["_day_date_unresolved"] = False
    initial_details = _ambiguous_collection_date_details(scans)
    initial_signatures = {
        _collection_date_detail_signature(detail) for detail in initial_details
    }
    mapping_applied = False
    for detail in initial_details:
        mapping_applied |= _resolve_collection_date_issue(
            detail,
            scans=scans,
            events=events,
            schedule=schedule,
            protocol=protocol,
            errors=errors,
            report=report,
            unresolved_day_dates=unresolved_day_dates,
            selected_day_dates=selected_day_dates,
            date_choices=date_choices,
        )
    if mapping_applied:
        for detail in _ambiguous_collection_date_details(scans):
            if _collection_date_detail_signature(detail) in initial_signatures:
                continue
            _resolve_collection_date_issue(
                detail,
                scans=scans,
                events=events,
                schedule=schedule,
                protocol=protocol,
                errors=errors,
                report=report,
                unresolved_day_dates=unresolved_day_dates,
                selected_day_dates=selected_day_dates,
                date_choices=date_choices,
            )
    raw_recorded_keys = set(
        scans[["participant", "day", "scheduled_sample"]].itertuples(
            index=False, name=None
        )
    )
    keys = ["participant", "day", "scheduled_sample"]
    duplicates = scans.duplicated(keys, keep=False)
    if duplicates.any():
        values = _duplicate_scan_details(scans.loc[duplicates], keys=keys)
        drop_indices = []
        for detail in values:
            group_mask = (
                scans["participant"].eq(detail["participant"])
                & scans["day"].eq(detail["day"])
                & scans["scheduled_sample"].eq(detail["scheduled_sample"])
            )
            group = scans.loc[group_mask].sort_values("sampling_time", kind="stable")
            first = group.iloc[0]
            reassignment = _duplicate_reassignment(group, raw_recorded_keys)
            if reassignment is None:
                proposed_action = "keep_earliest_scan"
                proposed_action_description = (
                    "Use the earliest occurrence for sampling_time, barcode, and "
                    "recorded_sample."
                )
                extra_details = {}
            else:
                covered_missing_keys.add(reassignment["target_key"])
                proposed_action = "reassign_to_recorded_sample"
                proposed_action_description = (
                    "Keep the correctly assigned occurrence and move the mismatched "
                    "occurrence, including sampling_time and barcode, to its valid "
                    "recorded_sample position."
                )
                extra_details = {
                    "proposed_reassignment": {
                        "from_sample": detail["scheduled_sample"],
                        "to_sample": reassignment["target_sample"],
                        "occurrence": reassignment["occurrence"],
                    }
                }
            decision = handle_conversion_issue(
                "A registration contains duplicate events for one scheduled "
                f"sample: participant={detail['participant']!r}, "
                f"day={detail['day']!r}, "
                f"sample={detail['scheduled_sample']!r}, "
                f"occurrences={detail['occurrences']!r}.",
                errors=errors,
                report=report,
                code="duplicate_scheduled_sample_events",
                participant=detail["participant"],
                registration=int(first["registration"]),
                registration_day=int(first["registration_day"]),
                day=detail["day"],
                sample_position=int(first["sample_position"]),
                sample_id=detail["scheduled_sample"],
                details={
                    **detail,
                    "retained_occurrence": detail["occurrences"][0],
                    "other_occurrences": detail["occurrences"][1:],
                    "supplied_fields": [
                        "sampling_time",
                        "barcode",
                        "recorded_sample",
                    ],
                    **extra_details,
                },
                proposed_action=proposed_action,
                proposed_action_description=proposed_action_description,
            )
            if decision == "accept" and reassignment is not None:
                target_index = reassignment["target_index"]
                # The scan leaves the sample that an override gave it.
                overrides.pop(scans.at[target_index, "_event"], None)
                scans.at[target_index, "scheduled_sample"] = reassignment[
                    "target_sample"
                ]
                scans.at[target_index, "sample_position"] = reassignment[
                    "target_position"
                ]
                raw_recorded_keys.add(reassignment["target_key"])
                report.assigned_samples.add(reassignment["target_key"])
            else:
                drop_indices.extend(
                    group.index[1:] if decision == "accept" else group.index
                )
        _record_override_scans(report, overrides, scans)
        scans = scans.drop(index=drop_indices)
    else:
        _record_override_scans(report, overrides, scans)
    scans = scans.loc[~scans["_registration_unresolved"]].copy()
    scans = _resolve_non_increasing_sampling_times(
        scans,
        schedule=schedule,
        errors=errors,
        report=report,
    )
    if report is not None:
        report.kept_scans = scans
        report.scan_samples.update(zip(scans["_event"], scans["scheduled_sample"]))
        report.mark_handled(
            *(overrides[event] for event in scans["_event"] if event in overrides),
            *(
                issue_id
                for issue_id, key in date_choices
                if key not in unresolved_day_dates
            ),
        )
    scans.attrs["raw_recorded_keys"] = raw_recorded_keys
    scans.attrs["covered_missing_keys"] = covered_missing_keys
    scans.attrs["unresolved_day_dates"] = unresolved_day_dates
    scans.attrs["selected_day_dates"] = selected_day_dates
    return scans


def _record_override_scans(
    report: ConversionReport | None,
    overrides: Mapping[object, str],
    scans: pd.DataFrame,
) -> None:
    """Remember the samples of the scans and of the submitted overrides."""
    if report is None:
        return
    samples = dict(zip(scans["_event"], scans["scheduled_sample"]))
    report.scan_samples = samples
    report.override_scans = {
        issue_id: (event, samples[event]) for event, issue_id in overrides.items()
    }


def _resolve_non_increasing_sampling_times(
    scans: pd.DataFrame,
    *,
    schedule: pd.DataFrame,
    errors: str,
    report: ConversionReport | None,
) -> pd.DataFrame:
    if scans.empty:
        return scans
    result = scans.copy()
    for (participant, day), group in result.groupby(["participant", "day"], sort=False):
        ordered = group.sort_values("sample_position", kind="stable")
        times = ordered["sampling_time"]
        invalid_positions = [
            position
            for position, difference in enumerate(times.diff().iloc[1:], start=1)
            if difference <= pd.Timedelta(0)
        ]
        if not invalid_positions:
            continue

        recordings = [
            {
                "sample_position": int(row.sample_position),
                "scheduled_sample": row.scheduled_sample,
                "recorded_sample": row.recorded_sample,
                "sampling_time": row.sampling_time,
                "barcode": row.barcode,
                "source_file": row.source_file,
            }
            for row in ordered.itertuples()
        ]
        transitions = [
            {
                "from_sample_position": int(
                    ordered.iloc[position - 1]["sample_position"]
                ),
                "from_sample": ordered.iloc[position - 1]["scheduled_sample"],
                "from_time": ordered.iloc[position - 1]["sampling_time"],
                "to_sample_position": int(ordered.iloc[position]["sample_position"]),
                "to_sample": ordered.iloc[position]["scheduled_sample"],
                "to_time": ordered.iloc[position]["sampling_time"],
            }
            for position in invalid_positions
        ]
        first = ordered.iloc[0]
        expected_positions = (
            schedule.loc[
                schedule["participant"].eq(participant) & schedule["day"].eq(day),
                "sample_position",
            ]
            .astype(int)
            .sort_values()
            .tolist()
        )
        recorded_positions = ordered["sample_position"].astype(int).tolist()
        complete_positions = recorded_positions == expected_positions
        message = _non_increasing_sampling_time_message(
            participant=str(participant),
            day=str(day),
            recordings=recordings,
            transitions=transitions,
            complete_positions=complete_positions,
            expected_positions=expected_positions,
        )
        decision = handle_conversion_issue(
            message,
            errors=errors,
            report=report,
            code="non_increasing_sampling_times",
            participant=str(participant),
            registration=int(first["registration"]),
            registration_day=int(first["registration_day"]),
            day=str(day),
            details={
                "recordings": recordings,
                "non_increasing_transitions": transitions,
                "warning_treatment": (
                    "Keep the original scan assignments and timestamps unchanged."
                ),
                "change_value": "sort_samples_by_time",
                "sort_samples_by_time_available": complete_positions,
                "expected_sample_positions": expected_positions,
                "recorded_sample_positions": recorded_positions,
            },
            proposed_action="drop_day",
            proposed_action_description=(
                "Drop this study day because its sampling times do not follow "
                "sample-position order."
            ),
        )
        if decision != "change":
            continue
        if decision.value != "sort_samples_by_time":
            raise ValueError(
                "'non_increasing_sampling_times' only supports "
                "user_decision='change' with "
                "user_decision_value='sort_samples_by_time'."
            )
        if not complete_positions:
            raise ValueError(
                "Cannot sort scan events by time because the sampling series is "
                "incomplete: "
                f"participant={participant!r}, day={day!r}, "
                f"expected_sample_positions={expected_positions!r}, "
                f"recorded_sample_positions={recorded_positions!r}."
            )
        report.mark_handled(decision.issue_id)
        _sort_scan_events_by_time(result, ordered)
        moved = result.loc[ordered.index, "sampling_time"].ne(ordered["sampling_time"])
        report.assigned_samples |= {
            (str(participant), str(day), str(sample_id))
            for sample_id in ordered.loc[moved, "scheduled_sample"]
        }
        corrected = result.loc[ordered.index].sort_values(
            "sample_position", kind="stable"
        )
        if corrected["sampling_time"].diff().iloc[1:].le(pd.Timedelta(0)).any():
            raise ValueError(
                "Sorting scan events by time did not create a strictly increasing "
                "sampling series: "
                f"participant={participant!r}, day={day!r}. Equal timestamps "
                "cannot be resolved automatically."
            )
    return result


def _sort_scan_events_by_time(scans: pd.DataFrame, ordered: pd.DataFrame) -> None:
    event_columns = [
        "_event",
        "sampling_time",
        "barcode",
        "recorded_sample",
        "day_expected",
        "day_scanned",
        "source_file",
    ]
    chronological = ordered.sort_values("sampling_time", kind="stable")
    scans.loc[ordered.index, event_columns] = chronological[event_columns].to_numpy()


def _non_increasing_sampling_time_message(
    *,
    participant: str,
    day: str,
    recordings: Sequence[Mapping],
    transitions: Sequence[Mapping],
    complete_positions: bool,
    expected_positions: Sequence[int],
) -> str:
    recording_lines = [
        (
            f"position {recording['sample_position']} "
            f"({recording['scheduled_sample']!r}) at "
            f"{recording['sampling_time'].isoformat()}"
        )
        for recording in recordings
    ]
    transition_lines = [
        (
            f"position {transition['from_sample_position']} at "
            f"{transition['from_time'].isoformat()} -> position "
            f"{transition['to_sample_position']} at "
            f"{transition['to_time'].isoformat()}"
        )
        for transition in transitions
    ]
    reassignment_note = (
        "Chronological sample reassignment is available for this complete series."
        if complete_positions
        else (
            "Chronological sample reassignment is unavailable because the series "
            f"is incomplete; expected positions are {list(expected_positions)!r}."
        )
    )
    return (
        "Sampling times do not follow registered sample-position order: "
        f"participant={participant!r}, day={day!r}. "
        f"Recordings: {'; '.join(recording_lines)}. "
        f"Non-increasing transitions: {'; '.join(transition_lines)}. "
        f"{reassignment_note} "
        "With errors='warn', the original scan assignments and timestamps are "
        "retained unchanged."
    )


def _occupied_expected_samples(
    events: pd.DataFrame,
) -> set[tuple[str, str, str]]:
    occupied = set()
    for _, row in events.loc[events["action"].eq("barcode_scanned")].iterrows():
        config = row["_config"]
        day = row["_day"]
        if config is None or pd.isna(day):
            continue
        scheduled_sample = _normalized_event_sample(
            row,
            override_column="_scheduled_sample_override",
            payload_value=_scheduled_sample(row["payload"] or {}),
        )
        if scheduled_sample in config.saliva_ids:
            occupied.add((str(row["participant"]), str(day), str(scheduled_sample)))
    return occupied


def _normalized_event_sample(
    event: pd.Series,
    *,
    override_column: str,
    payload_value,
) -> str | None:
    override = event.get(override_column, pd.NA)
    if pd.notna(override):
        return str(override)
    if payload_value is None:
        return None
    return str(payload_value)


def _automatic_expected_sample_override(
    *,
    participant: str,
    day: str,
    scheduled_sample: str | None,
    recorded_sample,
    active_saliva_ids: Sequence[str],
    occupied_expected_samples: set[tuple[str, str, str]],
) -> str | None:
    if recorded_sample is None:
        return None
    target = str(recorded_sample)
    if (
        target == scheduled_sample
        or target not in active_saliva_ids
        or (participant, day, target) in occupied_expected_samples
    ):
        return None
    return target


def _duplicate_reassignment(
    group: pd.DataFrame,
    raw_recorded_keys: set[tuple[str, str, str]],
) -> dict | None:
    if len(group) != 2:
        return None
    scheduled_sample = group["scheduled_sample"].iloc[0]
    correctly_assigned = group.loc[group["recorded_sample"].eq(scheduled_sample)]
    mismatched = group.loc[group["recorded_sample"].ne(scheduled_sample)]
    if len(correctly_assigned) != 1 or len(mismatched) != 1:
        return None
    candidate = mismatched.iloc[0]
    target_sample = candidate["recorded_sample"]
    active_saliva_ids = tuple(candidate["_active_saliva_ids"])
    if target_sample not in active_saliva_ids:
        return None
    target_key = (
        str(candidate["participant"]),
        str(candidate["day"]),
        str(target_sample),
    )
    if target_key in raw_recorded_keys:
        return None
    return {
        "target_index": candidate.name,
        "target_key": target_key,
        "target_sample": str(target_sample),
        "target_position": active_saliva_ids.index(target_sample) + 1,
        "occurrence": {
            "timestamp": candidate["sampling_time"],
            "recorded_sample": target_sample,
            "source_file": candidate["source_file"],
            "barcode": candidate["barcode"],
        },
    }


def _ambiguous_collection_date_details(scans: pd.DataFrame) -> list[dict]:
    scan_dates = scans["sampling_time"].dt.normalize()
    dates_per_day = scan_dates.groupby(
        [scans["participant"], scans["day"]], sort=False
    ).nunique()
    ambiguous_days = dates_per_day.loc[dates_per_day.gt(1)]
    if ambiguous_days.empty:
        return []
    return _multiple_collection_date_details(scans, ambiguous_days.index)


def _collection_date_detail_signature(detail: Mapping) -> tuple:
    return (
        str(detail["participant"]),
        str(detail["day"]),
        tuple(entry["date"] for entry in detail["dates"]),
    )


def _resolve_collection_date_issue(
    detail: Mapping,
    *,
    scans: pd.DataFrame,
    events: pd.DataFrame,
    schedule: pd.DataFrame,
    protocol: Sequence,
    errors: str,
    report: ConversionReport | None,
    unresolved_day_dates: set[tuple[str, str]],
    selected_day_dates: dict[tuple[str, str], str],
    date_choices: list[tuple[str, tuple[str, str]]],
) -> bool:
    participant = str(detail["participant"])
    day = str(detail["day"])
    detail_mask = scans["participant"].eq(participant) & scans["day"].eq(day)
    detail_scans = scans.loc[detail_mask]
    repeated_samples = sorted(
        detail_scans.loc[
            detail_scans.duplicated("scheduled_sample", keep=False),
            "scheduled_sample",
        ].unique()
    )
    first = detail_scans.iloc[0]
    spread_type = (
        "repeated_samples_across_dates"
        if repeated_samples
        else "unique_samples_spread_across_dates"
    )
    decision = handle_conversion_issue(
        "A canonical registration day contains barcode scans on multiple "
        f"collection dates: participant={participant!r}, "
        f"day={day!r}, dates={detail['dates']!r}.",
        errors=errors,
        report=report,
        code="multiple_collection_dates",
        participant=participant,
        registration=int(first["registration"]),
        registration_day=int(first["registration_day"]),
        day=day,
        details={
            "classification": spread_type,
            "dates": detail["dates"],
            "repeated_scheduled_samples": repeated_samples,
        },
        proposed_action="use_earliest_collection_date",
        proposed_action_description=(
            "Use the earliest retained scan date as the canonical day date. "
            "Original sample timestamps remain unchanged. Use "
            "user_decision='change' with user_decision_value set to "
            "'use_latest_collection_date' or a complete JSON date-to-day "
            "mapping for another resolution."
        ),
    )
    dates = [entry["date"] for entry in detail["dates"]]
    key = (participant, day)
    if decision == "accept":
        selected_day_dates[key] = min(dates)
        return False
    if decision == "change":
        if decision.value in _COLLECTION_DATE_MODES:
            date_choices.append((decision.issue_id, key))
        if decision.value == "use_earliest_collection_date":
            selected_day_dates[key] = min(dates)
            return False
        if decision.value == "use_latest_collection_date":
            selected_day_dates[key] = max(dates)
            return False
        mapping = _validate_collection_date_mapping(
            decision.value,
            participant=participant,
            issue_day=day,
            reported_dates=dates,
            schedule=schedule,
        )
        report.moved_days |= _apply_collection_date_mapping(
            mapping,
            participant=participant,
            scans=scans,
            events=events,
            schedule=schedule,
            protocol=protocol,
        )
        unresolved_day_dates.discard(key)
        report.mark_handled(decision.issue_id)
        return True
    scans.loc[detail_mask, "_day_date_unresolved"] = True
    unresolved_day_dates.add(key)
    return False


def _validate_collection_date_mapping(
    value: str,
    *,
    participant: str,
    issue_day: str,
    reported_dates: Sequence[str],
    schedule: pd.DataFrame,
) -> dict[str, str]:
    try:
        mapping = json.loads(value)
    except json.JSONDecodeError as error:
        raise ValueError(
            "Collection-date reassignment requires either a supported scalar "
            "value or a JSON date-to-day object: "
            f"participant={participant!r}, day={issue_day!r}, error={error.msg!r}."
        ) from error
    if not isinstance(mapping, Mapping):
        raise ValueError(
            "Collection-date reassignment must be a JSON object: "
            f"participant={participant!r}, day={issue_day!r}."
        )
    normalized = {str(key): str(target) for key, target in mapping.items()}
    expected_dates = set(reported_dates)
    supplied_dates = set(normalized)
    if supplied_dates != expected_dates:
        raise ValueError(
            "Collection-date reassignment must define every reported date exactly "
            f"once: participant={participant!r}, day={issue_day!r}, "
            f"expected_dates={sorted(expected_dates)!r}, "
            f"supplied_dates={sorted(supplied_dates)!r}."
        )
    invalid_dates = []
    for collection_date in normalized:
        try:
            parsed = date.fromisoformat(collection_date)
        except ValueError:
            invalid_dates.append(collection_date)
            continue
        if parsed.isoformat() != collection_date:
            invalid_dates.append(collection_date)
    if invalid_dates:
        raise ValueError(
            f"Collection-date reassignment keys must be ISO dates: {invalid_dates!r}."
        )
    targets = list(normalized.values())
    if len(set(targets)) != len(targets):
        raise ValueError(
            "Collection-date reassignment requires distinct canonical target days: "
            f"participant={participant!r}, targets={targets!r}."
        )
    participant_days = set(
        schedule.loc[schedule["participant"].eq(participant), "day"].astype(str)
    )
    unknown_days = sorted(set(targets).difference(participant_days))
    if unknown_days:
        raise ValueError(
            "Collection-date reassignment references unknown canonical days: "
            f"participant={participant!r}, unknown_days={unknown_days!r}, "
            f"available_days={sorted(participant_days)!r}."
        )
    return normalized


def _apply_collection_date_mapping(
    mapping: Mapping[str, str],
    *,
    participant: str,
    scans: pd.DataFrame,
    events: pd.DataFrame,
    schedule: pd.DataFrame,
    protocol: Sequence,
) -> set[tuple[str, str]]:
    """Move scans and events to their mapped days.

    Returns the participant days whose data can differ afterwards: if anything
    moves, every day of all source and target registrations, because moved
    awakening events can change other days of a registration.
    """
    registrations: set[int] = set()
    moved = False
    for collection_date, target_day in mapping.items():
        scan_mask = scans["participant"].eq(participant) & scans[
            "sampling_time"
        ].dt.strftime("%Y-%m-%d").eq(collection_date)
        date_scans = scans.loc[scan_mask]
        if date_scans.empty:
            raise ValueError(
                "Collection-date reassignment found no scans for "
                f"participant={participant!r}, date={collection_date!r}."
            )
        target_schedule = schedule.loc[
            schedule["participant"].eq(participant)
            & schedule["day"].astype(str).eq(target_day)
        ].sort_values("sample_position", kind="stable")
        target_ids = target_schedule["sample_id"].astype(str).tolist()
        target_context = target_schedule.iloc[0]
        target_registration = int(target_context["registration"])
        target_registration_day = int(target_context["registration_day"])
        target_config = protocol[target_registration - 1]
        source_files = sorted(date_scans["source_file"].dropna().astype(str).unique())
        date_events = events.loc[
            events["participant"].astype(str).eq(participant)
            & events["timestamp"].dt.strftime("%Y-%m-%d").eq(collection_date)
            & events["action"].isin(
                ["barcode_scanned", "spontaneous_awakening", "alarm_stop"]
            )
        ]
        source_registrations = {
            *date_scans["registration"].astype(int),
            *date_events["_registration"].dropna().astype(int),
        }
        registrations |= {*source_registrations, target_registration}
        moved |= bool(
            date_scans["day"].astype(str).ne(target_day).any()
            or source_registrations - {target_registration}
        )

        for row_index, scan in date_scans.iterrows():
            source_ids = tuple(str(value) for value in scan["_active_saliva_ids"])
            if len(source_ids) != len(target_ids):
                raise ValueError(
                    "Collection-date reassignment requires compatible source and "
                    "target sampling schedules: "
                    f"participant={participant!r}, date={collection_date!r}, "
                    f"source_ids={list(source_ids)!r}, target_ids={target_ids!r}."
                )
            scheduled_sample = str(scan["scheduled_sample"])
            if scheduled_sample not in source_ids:
                raise ValueError(
                    "Collection-date reassignment cannot resolve the scheduled "
                    "sample position: "
                    f"participant={participant!r}, date={collection_date!r}, "
                    f"sample={scheduled_sample!r}, source_ids={list(source_ids)!r}."
                )
            scheduled_position = source_ids.index(scheduled_sample)
            recorded_sample = scan["recorded_sample"]
            if pd.notna(recorded_sample) and str(recorded_sample) in source_ids:
                recorded_position = source_ids.index(str(recorded_sample))
                scans.at[row_index, "recorded_sample"] = target_ids[recorded_position]
            scans.at[row_index, "scheduled_sample"] = target_ids[scheduled_position]
            scans.at[row_index, "sample_position"] = scheduled_position + 1
            scans.at[row_index, "registration"] = target_registration
            scans.at[row_index, "registration_day"] = target_registration_day
            scans.at[row_index, "day"] = target_day
            scans.at[row_index, "_active_saliva_ids"] = tuple(target_ids)
            scans.at[row_index, "_registration_unresolved"] = False
            scans.at[row_index, "_day_date_unresolved"] = False

        event_mask = (
            events["participant"].astype(str).eq(participant)
            & events["timestamp"].dt.strftime("%Y-%m-%d").eq(collection_date)
            & ~events["action"].isin(
                [
                    "study_metadata",
                    "participant_id_set",
                    "phone_metadata",
                    "app_metadata",
                ]
            )
        )
        events.loc[event_mask, "_registration"] = target_registration
        events.loc[event_mask, "_registration_day"] = target_registration_day
        events.loc[event_mask, "_day"] = target_day
        events.loc[event_mask, "_registration_unresolved"] = False
        for event_index in events.index[event_mask]:
            events.at[event_index, "_config"] = target_config

        target_mask = schedule["participant"].eq(participant) & schedule["day"].astype(
            str
        ).eq(target_day)
        for schedule_index in schedule.index[target_mask]:
            existing_sources = tuple(schedule.at[schedule_index, "source_files"])
            schedule.at[schedule_index, "source_files"] = tuple(
                dict.fromkeys([*existing_sources, *source_files])
            )
    if not moved:
        return set()
    affected = schedule["participant"].eq(participant) & schedule["registration"].isin(
        registrations
    )
    return {(participant, str(day)) for day in schedule.loc[affected, "day"]}


def _multiple_collection_date_details(
    scans: pd.DataFrame,
    ambiguous_days,
) -> list[dict]:
    details = []
    for participant, day in ambiguous_days:
        day_scans = scans.loc[
            scans["participant"].eq(participant) & scans["day"].eq(day)
        ].copy()
        day_scans["collection_date"] = day_scans["sampling_time"].dt.strftime(
            "%Y-%m-%d"
        )
        dates = []
        for collection_date, date_scans in day_scans.groupby(
            "collection_date", sort=True
        ):
            dates.append(
                {
                    "date": collection_date,
                    "scheduled_samples": list(
                        dict.fromkeys(date_scans["scheduled_sample"])
                    ),
                    "source_files": sorted(date_scans["source_file"].unique()),
                }
            )
        details.append(
            {
                "participant": participant,
                "day": day,
                "dates": dates,
            }
        )
    return details


def _duplicate_scan_details(
    duplicate_scans: pd.DataFrame,
    *,
    keys: Sequence[str],
) -> list[dict]:
    details = []
    for group_key, group in duplicate_scans.groupby(
        list(keys), sort=False, dropna=False
    ):
        participant, day, scheduled_sample = group_key
        occurrences = [
            {
                "timestamp": row.sampling_time.isoformat(),
                "recorded_sample": row.recorded_sample,
                "source_file": row.source_file,
                "barcode": row.barcode,
            }
            for row in group.sort_values("sampling_time", kind="stable").itertuples()
        ]
        details.append(
            {
                "participant": participant,
                "day": day,
                "scheduled_sample": scheduled_sample,
                "occurrences": occurrences,
            }
        )
    return details


def _registration_summary_columns(
    days: Sequence[str],
    samples_by_day: Mapping[str, Sequence[str]],
) -> list[tuple[str, str, str]]:
    columns = []
    for day in days:
        columns.extend(
            (day, _DAY_SAMPLE, variable)
            for variable in (
                *_DAY_VARIABLES,
                *_REGISTRATION_DAY_VARIABLES,
                *_COMPLIANCE_DAY_VARIABLES,
            )
        )
        for sample in samples_by_day[day]:
            columns.extend(
                (day, sample, variable)
                for variable in (
                    *_SAMPLE_VARIABLES,
                    *_TIMING_SOURCE_SAMPLE_VARIABLES,
                    *_REGISTRATION_SAMPLE_VARIABLES,
                    *_COMPLIANCE_SAMPLE_VARIABLES,
                )
            )
    return columns


def _registration_participant_row(
    participant: str,
    *,
    days: Sequence[str],
    samples_by_day: Mapping[str, Sequence[str]],
    schedule: pd.DataFrame,
    events: pd.DataFrame,
    scans: pd.DataFrame,
) -> dict[tuple[str, str, str], object]:
    row: dict[tuple[str, str, str], object] = {}
    participant_schedule = schedule.loc[schedule["participant"].eq(participant)]
    participant_events = events.loc[events["participant"].astype(str).eq(participant)]
    participant_scans = (
        scans.loc[scans["participant"].eq(participant)] if not scans.empty else scans
    )
    for day in days:
        day_schedule = participant_schedule.loc[participant_schedule["day"].eq(day)]
        schedule_row = day_schedule.iloc[0]
        day_scans = (
            participant_scans.loc[participant_scans["day"].eq(day)]
            if not participant_scans.empty
            else participant_scans
        )
        registration = int(schedule_row["registration"])
        registration_day = int(schedule_row["registration_day"])
        day_events = participant_events.loc[
            participant_events["_registration"].eq(registration)
        ]
        selected_collection_date = scans.attrs.get("selected_day_dates", {}).get(
            (participant, day)
        )
        context_scans = day_scans
        if selected_collection_date is not None and not day_scans.empty:
            context_scans = day_scans.loc[
                day_scans["sampling_time"]
                .dt.strftime("%Y-%m-%d")
                .eq(selected_collection_date)
            ]
        collection_date, awakening = _registration_day_context(
            day_events,
            day_scans=context_scans,
            registration_day=registration_day,
            preferred_date=selected_collection_date,
        )
        if (participant, day) in scans.attrs.get("unresolved_day_dates", set()):
            collection_date = pd.NaT
        row[(day, _DAY_SAMPLE, "date")] = collection_date
        row[(day, _DAY_SAMPLE, "awakening_time")] = (
            awakening.get("awakening_time", pd.NaT) if awakening else pd.NaT
        )
        row[(day, _DAY_SAMPLE, "awakening_type")] = (
            awakening.get("awakening_type", pd.NA) if awakening else pd.NA
        )
        row[(day, _DAY_SAMPLE, "registration")] = registration
        row[(day, _DAY_SAMPLE, "study_name")] = schedule_row["study_name"]
        row[(day, _DAY_SAMPLE, "registration_day")] = registration_day
        row[(day, _DAY_SAMPLE, "registration_sources")] = ";".join(
            schedule_row["source_files"]
        )
        row[(day, _DAY_SAMPLE, "possible_reregistration")] = bool(
            schedule_row["possible_reregistration"]
        )
        for variable in _COMPLIANCE_DAY_VARIABLES:
            row[(day, _DAY_SAMPLE, variable)] = pd.NA

        scan_by_sample = (
            day_scans.set_index("scheduled_sample") if not day_scans.empty else None
        )
        mismatches = []
        for expected in day_schedule.itertuples(index=False):
            sample = expected.sample_id
            scan = (
                scan_by_sample.loc[sample]
                if scan_by_sample is not None and sample in scan_by_sample.index
                else None
            )
            recorded_sample = scan["recorded_sample"] if scan is not None else pd.NA
            if (
                scan is not None
                and pd.notna(recorded_sample)
                and sample != str(recorded_sample)
            ):
                mismatches.append(f"{sample}->{recorded_sample}")
            row[(day, sample, "sampling_time")] = (
                scan["sampling_time"] if scan is not None else pd.NaT
            )
            row[(day, sample, "sampling_time_source")] = (
                "app" if scan is not None else pd.NA
            )
            row[(day, sample, "barcode")] = (
                scan["barcode"] if scan is not None else pd.NA
            )
            row[(day, sample, "recorded_sample")] = recorded_sample
            row[(day, sample, "sample_position")] = expected.sample_position
            row[(day, sample, "day_expected")] = (
                scan["day_expected"] if scan is not None else registration_day
            )
            row[(day, sample, "day_scanned")] = (
                scan["day_scanned"] if scan is not None else pd.NA
            )
            for variable in _COMPLIANCE_SAMPLE_VARIABLES:
                row[(day, sample, variable)] = pd.NA
        row[(day, _DAY_SAMPLE, "mismatch_summary")] = (
            ";".join(mismatches) if mismatches else pd.NA
        )
    return row


def _registration_day_context(
    registration_events: pd.DataFrame,
    *,
    day_scans: pd.DataFrame,
    registration_day: int,
    preferred_date: str | None = None,
) -> tuple[pd.Timestamp, dict | None]:
    if preferred_date is not None:
        preferred_events = registration_events.loc[
            registration_events["timestamp"].dt.strftime("%Y-%m-%d").eq(preferred_date)
        ]
        collection_date = (
            preferred_events["timestamp"].iloc[0].normalize()
            if not preferred_events.empty
            else pd.Timestamp(preferred_date)
        )
    elif not day_scans.empty:
        dates = day_scans["sampling_time"].dt.normalize().drop_duplicates().tolist()
        collection_date = dates[0]
    else:
        collection_date = pd.NaT

    awakening_events = registration_events.loc[
        registration_events["action"].isin(["spontaneous_awakening", "alarm_stop"])
    ].sort_values("timestamp", kind="stable")
    if pd.notna(collection_date):
        same_date = awakening_events.loc[
            awakening_events["timestamp"].dt.normalize().eq(collection_date)
        ]
        candidate = same_date.iloc[0] if not same_date.empty else None
    else:
        awakening_dates = list(
            dict.fromkeys(awakening_events["timestamp"].dt.normalize().tolist())
        )
        if registration_day <= len(awakening_dates):
            collection_date = awakening_dates[registration_day - 1]
            candidate_rows = awakening_events.loc[
                awakening_events["timestamp"].dt.normalize().eq(collection_date)
            ]
            candidate = candidate_rows.iloc[0]
        else:
            candidate = None
    if candidate is None:
        return collection_date, None
    return collection_date, {
        "awakening_time": _floor_seconds(candidate["timestamp"]),
        "awakening_type": {
            "spontaneous_awakening": "spontaneous_awakening",
            "alarm_stop": "alarm",
        }[candidate["action"]],
    }


def extract_sample_events_from_summary(summary: pd.DataFrame) -> pd.DataFrame:
    """Convert a wide Study Manager summary to one row per expected sample.

    Parameters
    ----------
    summary
        Canonical wide dataframe returned by
        :func:`convert_raw_logs_to_study_manager_summary` or
        :func:`carwatch.io.load_study_manager_export`.

    Returns
    -------
    pandas.DataFrame
        Data indexed by ``participant``, ``day``, and ``scheduled_sample``.
        Columns contain ``sampling_time``, minutes from awakening
        (``time_min``), ``recorded_sample``, ``sample_position``, registration
        provenance, expected/scanned day values, and boolean recorded-event and
        mismatch indicators. Registration-aware converted summaries also
        contain the resolved ``schedule_type``, expected and actual intervals,
        fixed ``scheduled_sampling_time``, signed ``time_deviation_min``,
        ``sample_compliant``, and ``sampling_time_source``. The latter is
        ``"app"`` for a raw barcode scan, ``"manual_diary"`` for an accepted
        diary patch, or ``"schedule"`` for a timing fallback. The latter may
        originate in the registration metadata or supplied
        ``sampling_schedule``. This nullable boolean is ``True`` when timing
        is compliant, ``False`` when the check fails or lacks the information
        required to determine compliance, and missing when timing was not
        checked. Expected positions without a scan remain present.

    Notes
    -----
    This explicit long view is intended for advanced tabular inspection.
    Standard merging, compliance functions, plotting, and CARWatch feature
    calculation accept canonical wide Study Results directly and reshape
    internally. Any sample-level laboratory variables and day-level metadata
    added by :func:`carwatch.merge.merge_saliva` are retained here.
    ``sample_mismatch`` compares opaque scheduled and recorded identifiers; it
    does not interpret their text.

    """
    _validate_summary(summary)
    _ensure_complete_study_results(summary)
    day_variables = _summary_day_variables(summary)
    sample_variables = _summary_sample_variables(summary)
    base_variables = {
        "sampling_time",
        "sampling_time_source",
        "recorded_sample",
        "barcode",
        "sample_position",
        "day_expected",
        "day_scanned",
        *_COMPLIANCE_SAMPLE_VARIABLES,
    }
    extra_day_variables = [
        variable
        for variable in day_variables
        if variable
        not in {
            "date",
            "awakening_time",
            "awakening_type",
            "mismatch_summary",
            "registration",
            "study_name",
            "registration_day",
        }
    ]
    extra_sample_variables = [
        variable for variable in sample_variables if variable not in base_variables
    ]
    rows: list[dict] = []
    index: list[tuple] = []
    for participant in summary.index:
        for day in _days(summary):
            awakening_time = _summary_value(
                summary,
                participant,
                (day, _DAY_SAMPLE, "awakening_time"),
            )
            awakening_type = _summary_value_or_na(
                summary,
                participant,
                (day, _DAY_SAMPLE, "awakening_type"),
            )
            registration = _summary_value_or_na(
                summary,
                participant,
                (day, _DAY_SAMPLE, "registration"),
            )
            registration_day = _summary_value_or_na(
                summary,
                participant,
                (day, _DAY_SAMPLE, "registration_day"),
            )
            study_name = _summary_value_or_na(
                summary,
                participant,
                (day, _DAY_SAMPLE, "study_name"),
            )
            for position, sample in enumerate(_samples(summary, day), start=1):
                sampling_time = _summary_value(
                    summary,
                    participant,
                    (day, sample, "sampling_time"),
                )
                sampling_time_source = _summary_value_or_na(
                    summary,
                    participant,
                    (day, sample, "sampling_time_source"),
                )
                recorded_sample = _summary_value(
                    summary,
                    participant,
                    (day, sample, "recorded_sample"),
                )
                barcode = _summary_value_or_na(
                    summary,
                    participant,
                    (day, sample, "barcode"),
                )
                sample_position = _summary_value_or_na(
                    summary,
                    participant,
                    (day, sample, "sample_position"),
                )
                if _is_missing(sample_position):
                    sample_position = position
                row = {
                    "sampling_time": sampling_time,
                    "sampling_time_source": sampling_time_source,
                    "awakening_time": awakening_time,
                    "awakening_type": awakening_type,
                    "time_min": _minutes_between(sampling_time, awakening_time),
                    "recorded_sample": recorded_sample,
                    "sample_position": sample_position,
                    "registration": registration,
                    "study_name": study_name,
                    "registration_day": registration_day,
                    "day_expected": _summary_value_or_na(
                        summary,
                        participant,
                        (day, sample, "day_expected"),
                    ),
                    "day_scanned": _summary_value_or_na(
                        summary,
                        participant,
                        (day, sample, "day_scanned"),
                    ),
                    "sampling_event_recorded": (
                        sampling_time_source == "app"
                        if pd.notna(sampling_time_source)
                        else any(
                            pd.notna(value)
                            for value in (sampling_time, recorded_sample, barcode)
                        )
                    ),
                    "sample_mismatch": _sample_mismatch(sample, recorded_sample),
                    **{
                        variable: _summary_value_or_na(
                            summary,
                            participant,
                            (day, sample, variable),
                        )
                        for variable in _COMPLIANCE_SAMPLE_VARIABLES
                    },
                    **{
                        variable: _summary_value_or_na(
                            summary,
                            participant,
                            (day, _DAY_SAMPLE, variable),
                        )
                        for variable in extra_day_variables
                    },
                    **{
                        variable: _summary_value_or_na(
                            summary,
                            participant,
                            (day, sample, variable),
                        )
                        for variable in extra_sample_variables
                    },
                }
                rows.append(row)
                index.append((participant, day, sample))

    result = pd.DataFrame(
        rows,
        index=pd.MultiIndex.from_tuples(
            index, names=["participant", "day", "scheduled_sample"]
        ),
        columns=[
            "sampling_time",
            "sampling_time_source",
            "awakening_time",
            "awakening_type",
            "time_min",
            "recorded_sample",
            "sample_position",
            "registration",
            "study_name",
            "registration_day",
            "day_expected",
            "day_scanned",
            "sampling_event_recorded",
            "sample_mismatch",
            *_COMPLIANCE_SAMPLE_VARIABLES,
            *extra_day_variables,
            *extra_sample_variables,
        ],
    )
    result["recorded_sample"] = pd.array(result["recorded_sample"], dtype="string")
    if "sampling_time_source" in result:
        result["sampling_time_source"] = pd.array(
            result["sampling_time_source"], dtype="string"
        )
    result["sampling_event_recorded"] = result["sampling_event_recorded"].astype(bool)
    result["sample_mismatch"] = pd.array(result["sample_mismatch"], dtype="boolean")
    for column in ["schedule_type"]:
        result[column] = pd.array(result[column], dtype="string")
    for column in ["sample_compliant"]:
        result[column] = pd.array(result[column], dtype="boolean")
    return result


def extract_day_summary_from_summary(summary: pd.DataFrame) -> pd.DataFrame:
    """Convert a wide Study Manager summary to one row per canonical day.

    Parameters
    ----------
    summary
        Canonical wide dataframe returned by
        :func:`convert_raw_logs_to_study_manager_summary` or
        :func:`carwatch.io.load_study_manager_export`.

    Returns
    -------
    pandas.DataFrame
        Data indexed by ``participant`` and ``day``. Standard columns are
        collection ``date``, ``awakening_time``, ``awakening_type``, and
        ``mismatch_summary``. Registration-aware summaries additionally expose
        canonical ``registration``, ``study_name``, ``registration_day``,
        registration source provenance, ``possible_reregistration``,
        ``day_compliant``, sample counts, and ``non_compliant_samples``.

    """
    _validate_summary(summary)
    _ensure_complete_study_results(summary)
    variables = _summary_day_variables(summary)
    rows: list[dict] = []
    index: list[tuple] = []
    for participant in summary.index:
        for day in _days(summary):
            rows.append(
                {
                    variable: _summary_value_or_na(
                        summary,
                        participant,
                        (day, _DAY_SAMPLE, variable),
                    )
                    for variable in variables
                }
            )
            index.append((participant, day))

    result = pd.DataFrame(
        rows,
        index=pd.MultiIndex.from_tuples(index, names=["participant", "day"]),
        columns=variables,
    )
    for column in [
        "awakening_type",
        "mismatch_summary",
        "study_name",
        "non_compliant_samples",
    ]:
        if column not in result:
            continue
        result[column] = pd.array(result[column], dtype="string")
    if "day_compliant" in result:
        result["day_compliant"] = pd.array(result["day_compliant"], dtype="boolean")
    return result


def filter_unresolved_issues(conversion_report: pd.DataFrame) -> pd.DataFrame:
    """Filter the conversion report to only include unresolved issues.


    Parameters
    ----------
    conversion_report : pandas.DataFrame
        The conversion report dataframe returned by
        :func:`convert_raw_logs_to_study_manager_summary`.

    Returns
    -------
    pandas.DataFrame
        A filtered dataframe containing only the unresolved issues from the
        conversion report.


    """
    return conversion_report[conversion_report["resolution_status"] != "resolved"]


def _scheduled_sample(payload: dict) -> str | None:
    if "sample_expected" in payload:
        value = payload["sample_expected"]
        return "" if value is None else str(value)
    saliva_id = payload.get("saliva_id")
    if saliva_id is None:
        return None
    return f"S{saliva_id}"


def _recorded_sample_event_count(summary: pd.DataFrame) -> int:
    sampling_columns = [
        column for column in summary.columns if column[-1] == "sampling_time"
    ]
    if not sampling_columns:
        return 0
    return int(summary.loc[:, sampling_columns].notna().to_numpy().sum())


def _apply_issue_decisions(
    summary: pd.DataFrame,
    *,
    issues: pd.DataFrame,
    schedule: pd.DataFrame,
    sampling_schedule,
    manual_diary: pd.DataFrame | None,
    timezone,
    events: pd.DataFrame,
    errors: str,
    report: ConversionReport,
) -> pd.DataFrame:
    lost_drops = report.unreproduced_drops()
    lost_awakenings = report.unreproduced_awakening_decisions()
    selected = issues.reset_index().loc[
        lambda frame: frame["user_decision"].fillna("").ne("")
    ]
    if selected.empty and not lost_awakenings:
        return summary
    result = summary.copy()
    dropped_participants: set[str] = set()
    for _, row in selected.loc[
        selected["user_decision"].eq("drop_participant")
    ].iterrows():
        if row["participant"] != "__cohort__":
            report.mark_handled(row["issue_id"])
            dropped_participants.add(str(row["participant"]))
            continue
        _reject_drop(
            report,
            "drop_participant",
            ("__cohort__",),
            "the issue concerns the whole cohort, not one participant",
            errors=errors,
            issue_id=row["issue_id"],
        )
    for decision, context in lost_drops:
        if decision != "drop_participant":
            continue
        participant = str(context["participant"])
        if participant in set(schedule["participant"]):
            report.mark_handled(context["issue_id"])
            dropped_participants.add(participant)
        else:
            _reject_drop(
                report,
                decision,
                (participant,),
                "the participant is not part of the results",
                errors=errors,
                issue_id=context["issue_id"],
            )
    result = result.drop(index=list(dropped_participants), errors="ignore")

    dropped_days: set[tuple[str, str]] = set()
    dropped_samples: set[tuple[str, str, str]] = set()
    awakening_patches: list[tuple[str, pd.Series]] = []
    awakening_changes: list[tuple[str, pd.Series]] = []
    patches: list[tuple[str, pd.Series, bool]] = []
    for _, row in selected.iterrows():
        participant = str(row["participant"])
        decision = row["user_decision"]
        if participant in dropped_participants:
            continue
        if decision == "drop_day" or (
            decision == "accept" and row["proposed_action"] == "drop_day"
        ):
            if participant == "__cohort__" or pd.isna(row["day"]):
                raise ValueError(
                    "'drop_day' requires a participant-specific issue with a day."
                )
            report.mark_handled(row["issue_id"])
            dropped_days.add((participant, str(row["day"])))
        elif decision == "drop_sample":
            if (
                participant == "__cohort__"
                or pd.isna(row["day"])
                or pd.isna(row["sample_id"])
            ):
                raise ValueError(
                    "'drop_sample' requires participant, day, and sample_id context."
                )
            report.mark_handled(row["issue_id"])
            dropped_samples.add((participant, str(row["day"]), str(row["sample_id"])))
        elif (
            decision == "accept"
            and row["proposed_action"] == "use_manual_diary_sampling_time"
        ) or (
            decision == "change"
            and row["user_decision_value"] == "use_manual_diary_sampling_time"
        ):
            if (
                participant == "__cohort__"
                or pd.isna(row["day"])
                or pd.isna(row["sample_id"])
            ):
                raise ValueError(
                    "'use_manual_diary_sampling_time' requires participant, day, "
                    "and sample_id context."
                )
            patches.append((participant, row, True))
        elif decision == "change" and row["user_decision_value"] == "use_default":
            if (
                participant == "__cohort__"
                or row["code"] != "missing_scheduled_sample_event"
                or pd.isna(row["day"])
                or pd.isna(row["sample_id"])
            ):
                raise ValueError(
                    "'use_default' requires a participant-specific "
                    "'missing_scheduled_sample_event' with day and sample_id."
                )
            patches.append((participant, row, False))
        elif (
            decision == "accept"
            and row["proposed_action"] == "use_manual_diary_awakening_time"
        ) or (
            decision == "change"
            and row["user_decision_value"] == "use_manual_diary_awakening_time"
        ):
            if participant == "__cohort__" or pd.isna(row["day"]):
                raise ValueError(
                    "'use_manual_diary_awakening_time' requires participant and "
                    "day context."
                )
            awakening_patches.append((participant, row))
        elif decision == "change" and row["code"] == "missing_awakening_time":
            if participant == "__cohort__" or pd.isna(row["day"]):
                raise ValueError(
                    "A manual awakening-time change requires participant and day "
                    "context."
                )
            awakening_changes.append((participant, row))

    # Days before samples: a dropped day already covers its samples.
    for scope, dropped, keys in (
        ("drop_day", dropped_days, ("participant", "day")),
        ("drop_sample", dropped_samples, ("participant", "day", "sample_id")),
    ):
        for decision, context in lost_drops:
            if decision != scope:
                continue
            target = tuple(str(context[key] or "") for key in keys)
            if (
                target[0] in dropped_participants
                or target[:2] in dropped_days
                or target in dropped
            ):
                continue
            reason = _lost_drop_conflict(
                target, result=result, schedule=schedule, report=report
            )
            if reason is None:
                report.mark_handled(context["issue_id"])
                dropped.add(target)
            else:
                _reject_drop(
                    report,
                    decision,
                    target,
                    reason,
                    errors=errors,
                    issue_id=context["issue_id"],
                )

    for participant, day in dropped_days:
        if participant not in result.index:
            continue
        for column in result.columns:
            if column[0] == day:
                result[column] = result[column].astype(object)
                result.at[participant, column] = _missing_summary_value(column)
    for participant, day, sample_id in dropped_samples:
        if participant not in result.index or (participant, day) in dropped_days:
            continue
        for column in result.columns:
            if column[0] == day and column[1] == sample_id:
                result[column] = result[column].astype(object)
                result.at[participant, column] = _missing_summary_value(column)
    for use_diary, participant, row in [
        *((True, participant, row) for participant, row in awakening_patches),
        *((False, participant, row) for participant, row in awakening_changes),
    ]:
        day = str(row["day"])
        if participant not in result.index or (participant, day) in dropped_days:
            continue
        report.mark_handled(row["issue_id"])
        if use_diary:
            timestamp = _diary_patch_timestamp(
                manual_diary,
                participant=participant,
                day=day,
                column="awakening_time",
                timezone=timezone,
            )
        else:
            timestamp = _parse_manual_awakening_time(
                str(row["user_decision_value"]),
                timezone=timezone,
                participant=participant,
                day=day,
            )
        current_date = result.at[participant, (day, _DAY_SAMPLE, "date")]
        if pd.notna(current_date) and timestamp.normalize() != current_date.normalize():
            raise ValueError(
                "Manual awakening date does not match the canonical collection "
                f"date: participant={participant!r}, day={day!r}, "
                f"awakening_time={timestamp!s}, collection_date={current_date!s}."
            )
        _set_awakening_time(
            result,
            participant=participant,
            day=day,
            timestamp=timestamp,
            use_diary=use_diary,
        )
    _apply_lost_awakening_decisions(
        result,
        lost_awakenings,
        summary=summary,
        events=events,
        schedule=schedule,
        dropped_participants=dropped_participants,
        dropped_days=dropped_days,
        manual_diary=manual_diary,
        timezone=timezone,
        errors=errors,
        report=report,
    )
    # Applied, replaced, dropped, or reported above.
    report.mark_handled(*(context["issue_id"] for _, context in lost_awakenings))
    for participant, row, use_manual_diary in patches:
        day = str(row["day"])
        sample_id = str(row["sample_id"])
        if (
            participant not in result.index
            or (participant, day) in dropped_days
            or (participant, day, sample_id) in dropped_samples
        ):
            continue
        report.mark_handled(row["issue_id"])
        try:
            _patch_sampling_time(
                result,
                participant=participant,
                day=day,
                sample_id=sample_id,
                schedule=schedule,
                fallback_schedule=sampling_schedule,
                manual_diary=manual_diary,
                use_manual_diary=use_manual_diary,
                timezone=timezone,
            )
        except ValueError as error:
            if errors == "raise" or use_manual_diary:
                raise
            warnings.warn(
                _RejectedDecisionWarning(
                    f"{error} The accepted sampling-time patch was not applied.",
                    [row["issue_id"]],
                    str(error),
                ),
                stacklevel=3,
            )
    _report_unapplied_decisions(
        result,
        schedule=schedule,
        events=events,
        sampling_schedule=sampling_schedule,
        dropped_participants=dropped_participants,
        dropped_days=dropped_days,
        dropped_samples=dropped_samples,
        manual_diary=manual_diary,
        timezone=timezone,
        errors=errors,
        report=report,
    )
    return result


def _report_unapplied_decisions(
    result: pd.DataFrame,
    *,
    schedule: pd.DataFrame,
    events: pd.DataFrame,
    sampling_schedule,
    dropped_participants: set[str],
    dropped_days: set[tuple[str, str]],
    dropped_samples: set[tuple[str, str, str]],
    manual_diary: pd.DataFrame | None,
    timezone,
    errors: str,
    report: ConversionReport,
) -> None:
    """Raise or warn about every entered decision that nothing has applied.

    Entered decisions are ``change``, ``override_expected_sample``, and drops.
    They are reported unless nothing the user entered is lost. ``accept`` may
    be a prefilled value and ends with its anomaly, except for a diary sampling
    time that the results lack. Nothing is applied here.
    """
    messages = []
    for issue_id, decision, context in report.unhandled_decisions():
        participant = str(context["participant"])
        day = str(context.get("day"))
        sample_id = str(context.get("sample_id"))
        if participant in dropped_participants or _is_dropped(
            issue_id,
            decision,
            context,
            events=events,
            override_scans=report.override_scans,
            scan_samples=report.scan_samples,
            dropped_days=dropped_days,
            dropped_samples=dropped_samples,
        ):
            continue
        lost = not report.was_reproduced(issue_id)
        # Only an applied drop, checked above, makes up for a lost drop.
        if (
            lost
            and decision not in _DROP_DECISIONS
            and report.is_replaced(context, decision)
        ):
            continue
        expected = schedule.loc[
            schedule["participant"].astype(str).eq(participant)
            & schedule["day"].astype(str).eq(day)
            & schedule["sample_id"].astype(str).eq(sample_id)
        ]
        value = decision.value

        def patched_time(
            use_manual_diary: bool,
            expected=expected,
            participant=participant,
            day=day,
            sample_id=sample_id,
        ) -> pd.Timestamp | None:
            return _patched_sampling_time(
                result,
                participant=participant,
                day=day,
                sample_id=sample_id,
                schedule=expected,
                fallback_schedule=sampling_schedule,
                manual_diary=manual_diary,
                use_manual_diary=use_manual_diary,
                timezone=timezone,
            )

        if decision == "accept":
            if not (
                lost
                and context.get("code") == "missing_scheduled_sample_event"
                and len(expected) == 1
                and pd.isna(result.at[participant, (day, sample_id, "sampling_time")])
                and patched_time(True) is not None
                and not any(
                    issue["code"] == "missing_scheduled_sample_event"
                    and issue["participant"] == participant
                    and issue["day"] == day
                    and issue["sample_id"] == sample_id
                    for issue in report.issues
                )
            ):
                continue
            value = "use_manual_diary_sampling_time"
            reason = (
                "an accepted proposal is not applied once its issue has changed, "
                "and the sample has no sampling time"
            )
        elif _is_in_place(
            result,
            decision,
            context,
            events=events,
            kept=report.kept_scans,
            patched_time=patched_time,
        ):
            continue
        elif lost:
            reason = "its issue is not part of the current report"
            if context.get("code") == "missing_scheduled_sample_event":
                if expected.empty:
                    reason += ", and the results contain no such sample"
                else:
                    current = result.at[participant, (day, sample_id, "sampling_time")]
                    if pd.notna(current):
                        reason += f", and the sample already has the sampling time {current!s}"
        elif (
            context.get("code") == "expected_sample_not_in_active_metadata"
            and decision == "override_expected_sample"
        ):
            reason = "the scan it reassigns is not part of the results at that sample"
        elif (
            context.get("code") == "multiple_collection_dates"
            and value in _COLLECTION_DATE_MODES
        ):
            reason = "the collection date of the day stays open"
        else:
            reason = "this decision has no effect on this issue"
        label = ", ".join(
            f"{name}={str(context[name])!r}"
            for name in ("participant", "day", "sample_id", "code")
            if context.get(name)
        )
        label += f", issue_id={issue_id!r}"
        entered = f"{str(decision)!r}" + (f" ({value!r})" if value else "")
        message = (
            f"Submitted {entered} was not applied: {label}: {reason}. Set the "
            "decision on an issue of the current report or clear it. If no suitable "
            "issue is left, correct the results after conversion."
        )
        report.mark_handled(issue_id)
        report.mark_unresolved(issue_id)
        messages.append((message, issue_id, reason))
    if messages and errors == "raise":
        raise SchemaError(" ".join(message for message, _, _ in messages))
    for message, issue_id, reason in messages:
        warnings.warn(
            _RejectedDecisionWarning(message, [issue_id], reason), stacklevel=4
        )


def _is_dropped(
    issue_id: str,
    decision: str,
    context: Mapping,
    *,
    events: pd.DataFrame,
    override_scans: Mapping[str, tuple[object, str]],
    scan_samples: Mapping[object, str],
    dropped_days: set[tuple[str, str]],
    dropped_samples: set[tuple[str, str, str]],
) -> bool:
    """Whether applied drops of days or samples cover an unapplied decision.

    A decision about scans follows them to the day and sample they are on now,
    which need not be those of the old row. Scans that cannot be found are not
    covered.
    """
    participant = str(context["participant"])
    code = context.get("code")
    value = getattr(decision, "value", "")
    details = _details(context)

    if (
        decision == "override_expected_sample"
        and code == "expected_sample_not_in_active_metadata"
    ):
        if issue_id in override_scans:
            event, sample_id = override_scans[issue_id]
        else:
            event, sample_id = _find_scan(events, participant, details), value
        if event is None or pd.isna(events.at[event, "_day"]):
            return False
        day = str(events.at[event, "_day"])
        return (participant, day) in dropped_days or (
            participant,
            day,
            sample_id,
        ) in dropped_samples

    scans = events.loc[
        events["participant"].astype(str).eq(participant)
        & events["action"].eq("barcode_scanned")
        & events["_day"].notna()
    ]
    if (
        decision == "change"
        and code == "multiple_collection_dates"
        and value not in _COLLECTION_DATE_MODES
    ):
        # Each date is where it was asked to be, or neither place is kept.
        mapping = _date_mapping(value)
        scan_dates = scans["timestamp"].dt.strftime("%Y-%m-%d")
        for collection_date, target in mapping.items():
            days = set(scans.loc[scan_dates.eq(collection_date), "_day"])
            if not days or any(
                day != target
                and not {(participant, day), (participant, target)} <= dropped_days
                for day in days
            ):
                return False
        return bool(mapping)
    if decision == "change" and code == "non_increasing_sampling_times":
        recordings = _detail_entries(details, "recordings")
        for recording in recordings:
            recorded = _instant(recording.get("sampling_time"))
            matches = [
                (index, str(scan["_day"]))
                for index, scan in scans.iterrows()
                if str(scan["source_file"]) == recording.get("source_file")
                and _is_same_second(scan["timestamp"], recorded)
                and (scan["payload"] or {}).get("barcode_value")
                == recording.get("barcode")
            ]
            if len(matches) != 1:
                return False
            event, day = matches[0]
            if (participant, day) not in dropped_days and (
                participant,
                day,
                scan_samples.get(event),
            ) not in dropped_samples:
                return False
        return bool(recordings)

    day = str(context.get("day"))
    return (participant, day) in dropped_days or (
        participant,
        day,
        str(context.get("sample_id")),
    ) in dropped_samples


def _find_scan(events: pd.DataFrame, participant: str, details: Mapping) -> object:
    """Return the event of the one raw scan that an override row describes."""
    if not {"source_file", "timestamp", "scheduled_sample"} <= set(details):
        return None
    scans = events.loc[
        events["participant"].astype(str).eq(participant)
        & events["action"].eq("barcode_scanned")
    ]
    matches = [
        index
        for index, scan in scans.iterrows()
        if str(scan["source_file"]) == details["source_file"]
        and scan["timestamp"].isoformat() == details["timestamp"]
        and _scheduled_sample(scan["payload"] or {}) == details["scheduled_sample"]
    ]
    return matches[0] if len(matches) == 1 else None


def _instant(value: object) -> pd.Timestamp | None:
    """Return a recorded time from issue details, with its UTC offset if any."""
    if not isinstance(value, str):
        return None
    try:
        time = pd.Timestamp(value)
    except ValueError:
        return None
    return None if pd.isna(time) else time


def _floor_seconds(timestamp: pd.Timestamp) -> pd.Timestamp:
    """Floor to whole seconds without re-interpreting the local time.

    Flooring a local time directly fails in the repeated hour of a clock change,
    so timezone-aware values are floored as instants.
    """
    if timestamp.tzinfo is None:
        return timestamp.floor("s")
    return timestamp.tz_convert("UTC").floor("s").tz_convert(timestamp.tz)


def _is_same_second(timestamp: pd.Timestamp, recorded: pd.Timestamp | None) -> bool:
    """Compare a scan time with a recorded time, both with or without timezone."""
    if recorded is None or (timestamp.tzinfo is None) != (recorded.tzinfo is None):
        return False
    return _floor_seconds(timestamp) == recorded


def _date_mapping(value: object) -> dict:
    """Return a collection-date mapping, or nothing if a target is no day label."""
    mapping = _json_object(value)
    if not all(isinstance(target, str) for target in mapping.values()):
        return {}
    return mapping


def _detail_entries(details: Mapping, key: str) -> list[dict]:
    """Return a list of entries from the details of an edited row."""
    entries = details.get(key)
    if not isinstance(entries, list):
        return []
    return [entry for entry in entries if isinstance(entry, dict)]


def _patched_sampling_time(
    result: pd.DataFrame, *, participant: str, day: str, sample_id: str, **kwargs
) -> pd.Timestamp | None:
    """Return the time a sampling-time patch would set, without setting it.

    ``None`` means that the patch cannot be applied, whatever the reason. A
    check of an unapplied decision must not fail the conversion.
    """
    patched = result.copy()
    try:
        _patch_sampling_time(
            patched,
            participant=participant,
            day=day,
            sample_id=sample_id,
            **kwargs,
        )
    except (
        AmbiguousTimeError,
        NonExistentTimeError,
        OverflowError,
        TypeError,
        ValueError,
    ):
        return None
    return patched.at[participant, (day, sample_id, "sampling_time")]


def _is_in_place(
    result: pd.DataFrame,
    decision: str,
    context: Mapping,
    *,
    events: pd.DataFrame,
    kept: pd.DataFrame,
    patched_time: Callable[[bool], pd.Timestamp | None],
) -> bool:
    """Whether the results already hold what a decision asks for.

    Without proof this is ``False``, so that the decision is reported.
    """
    participant = str(context["participant"])
    if participant not in result.index:
        return False
    day = str(context.get("day"))
    code = context.get("code")
    value = getattr(decision, "value", "")
    details = _details(context)
    # Only the checks of scans need one; the table has no columns without any.
    if not kept.empty:
        kept = kept.loc[kept["participant"].eq(participant)]

    if decision == "override_expected_sample":
        # The one raw scan of the old row, which must still hold the sample.
        event = _find_scan(events, participant, details)
        if event is None or kept.empty:
            return False
        holder = kept.loc[kept["_event"].eq(event) & kept["scheduled_sample"].eq(value)]
        return any(
            pd.notna(result.at[participant, (other, value, "sampling_time")])
            for other in holder["day"]
        )
    if decision != "change":
        return False
    if code == "missing_scheduled_sample_event":
        if (day, str(context.get("sample_id")), "sampling_time") not in result:
            return False
        current = result.at[
            participant, (day, str(context["sample_id"]), "sampling_time")
        ]
        wanted = patched_time(value == "use_manual_diary_sampling_time")
        return bool(pd.notna(current) and current == wanted)
    if code == "multiple_collection_dates":
        if value in _COLLECTION_DATE_MODES:
            dates = [
                entry["date"]
                for entry in _detail_entries(details, "dates")
                if isinstance(entry.get("date"), str)
            ]
            column = (day, _DAY_SAMPLE, "date")
            if not dates or column not in result.columns:
                return False
            current = result.at[participant, column]
            pick = min if value == "use_earliest_collection_date" else max
            return bool(
                pd.notna(current) and current.strftime("%Y-%m-%d") == pick(dates)
            )
        if kept.empty:
            return False
        scan_dates = kept["sampling_time"].dt.strftime("%Y-%m-%d")
        mapping = _date_mapping(value)
        return bool(mapping) and all(
            scan_dates.eq(collection_date).any()
            and kept.loc[scan_dates.eq(collection_date), "day"].eq(target).all()
            for collection_date, target in mapping.items()
        )
    if code == "non_increasing_sampling_times":
        # Every scan of the old row is on this day, in the order of the samples.
        recordings = _detail_entries(details, "recordings")
        if kept.empty:
            return False
        held = []
        for recording in recordings:
            match = kept.loc[
                kept["day"].eq(day)
                & kept["source_file"].eq(recording.get("source_file"))
                & kept["barcode"].eq(recording.get("barcode"))
                & kept["sampling_time"]
                .map(lambda time: time.isoformat())
                .eq(recording.get("sampling_time"))
            ]
            if len(match) != 1:
                return False
            held.append((match["sample_position"].iloc[0], match["_event"].iloc[0]))
        times = [events.at[event, "timestamp"] for _, event in sorted(held)]
        return len(times) > 1 and all(a < b for a, b in zip(times, times[1:]))
    return False


def _lost_drop_conflict(
    target: tuple[str, ...],
    *,
    result: pd.DataFrame,
    schedule: pd.DataFrame,
    report: ConversionReport,
) -> str | None:
    """Explain why an unreproduced day or sample drop cannot be applied."""
    matches = schedule
    for column, value in zip(("participant", "day", "sample_id"), target):
        matches = matches.loc[matches[column].astype(str).eq(value)]
    if matches.empty:
        return "the results contain no such participant, day, or sample"
    if target in report.assigned_samples:
        participant, day, sample_id = target
        # An assigned scan can be gone again, e.g. as an unresolved duplicate.
        if pd.notna(result.at[participant, (day, sample_id, "sampling_time")]):
            return "another submitted decision assigns a scan to this sample"
    if target[:2] in report.moved_days:
        return (
            "another submitted decision moves data into or out of this day's "
            "registration, so the day may no longer hold the data the drop was "
            "chosen for"
        )
    return None


def _reject_drop(
    report: ConversionReport,
    decision: str,
    target: tuple[str, ...],
    reason: str,
    *,
    errors: str,
    issue_id: str | None = None,
) -> None:
    """Raise or warn about a submitted drop that is not applied."""
    report.reject_drop(target, issue_id=issue_id)
    report.mark_handled(issue_id)
    context = ", ".join(
        f"{name}={value!r}"
        for name, value in zip(("participant", "day", "sample_id"), target)
    )
    message = (
        f"Submitted {decision!r} was not applied: {context}: {reason}. Set the drop "
        "on an issue of the current report or clear the decision. If no suitable "
        "issue is left, remove the data from the results after conversion."
    )
    if errors == "raise":
        raise SchemaError(message)
    warnings.warn(_RejectedDecisionWarning(message, [issue_id], reason), stacklevel=4)


def _set_awakening_time(
    result: pd.DataFrame,
    *,
    participant: str,
    day: str,
    timestamp: pd.Timestamp,
    use_diary: bool,
) -> None:
    for variable, value in [
        ("date", timestamp.normalize()),
        ("awakening_time", timestamp),
        ("awakening_type", "manual_diary" if use_diary else "manual_override"),
    ]:
        column = (day, _DAY_SAMPLE, variable)
        result[column] = result[column].astype(object)
        result.at[participant, column] = value


def _apply_lost_awakening_decisions(
    result: pd.DataFrame,
    lost: list,
    *,
    summary: pd.DataFrame,
    events: pd.DataFrame,
    schedule: pd.DataFrame,
    dropped_participants: set[str],
    dropped_days: set[tuple[str, str]],
    manual_diary: pd.DataFrame | None,
    timezone,
    errors: str,
    report: ConversionReport,
) -> None:
    """Apply or reject awakening times whose issue was not reproduced.

    A decision on the current issue of the day replaces them. A time entered
    with ``change`` is applied to its day if that is safe. An accepted proposal
    is never applied, but reported if a diary time would be lost by that.
    """
    # Per participant day: the issue IDs of each entered value, and of accepts.
    entered: dict[tuple[str, str], tuple[dict[str, list], list]] = {}
    for decision, context in lost:
        participant = str(context["participant"])
        if participant == "__cohort__" or context.get("day") is None:
            raise ValueError(
                "A manual awakening-time change requires participant and day context."
            )
        values, accepted = entered.setdefault(
            (participant, str(context["day"])), ({}, [])
        )
        if decision == "change":
            values.setdefault(decision.value, []).append(context["issue_id"])
        else:
            accepted.append(context["issue_id"])

    # Dates before this function sets any, whatever order it works in.
    patched = result.copy()
    for (participant, day), (values, accepted) in sorted(entered.items()):
        issues = report.awakening_issues(participant, day)
        if participant in dropped_participants or (participant, day) in dropped_days:
            for issue in issues:
                if values and issue["resolution_status"] == "unresolved":
                    issue["resolution_status"] = "superseded"
            continue
        if any(issue["resolution_status"] == "resolved" for issue in issues):
            continue
        in_results = bool(
            (
                schedule["participant"].astype(str).eq(participant)
                & schedule["day"].astype(str).eq(day)
            ).any()
        )
        current = (
            result.at[participant, (day, _DAY_SAMPLE, "awakening_time")]
            if in_results
            else pd.NaT
        )
        if not values:
            if (
                in_results
                and pd.isna(current)
                and not issues
                and _diary_has_awakening(manual_diary, participant, day)
            ):
                _reject_awakening_time(
                    "use_manual_diary_awakening_time",
                    participant,
                    day,
                    "an accepted proposal is not applied once its issue has changed, "
                    "and the day has no awakening time",
                    errors=errors,
                    issue_ids=accepted,
                )
            continue

        value = ", ".join(sorted(values))
        reason = None
        timestamp = None
        use_diary = value == "use_manual_diary_awakening_time"
        if not in_results:
            reason = "the results contain no such participant or day"
        elif len(values) > 1:
            reason = "the submitted decisions give different awakening times"
        else:
            if not use_diary:
                timestamp = _parse_manual_awakening_time(
                    value, timezone=timezone, participant=participant, day=day
                )
            if pd.notna(current):
                reason = f"the day already has the awakening time {current!s}"
            elif use_diary and (participant, day) in report.moved_days:
                reason = (
                    "another submitted decision moves data into or out of this day's "
                    "registration, so the diary row of this day may not belong to it"
                )
            else:
                if use_diary:
                    timestamp = _diary_patch_timestamp(
                        manual_diary,
                        participant=participant,
                        day=day,
                        column="awakening_time",
                        timezone=timezone,
                    )
                reason = _awakening_date_conflict(
                    [summary, patched],
                    events,
                    participant=participant,
                    day=day,
                    timestamp=timestamp,
                )
        if reason is not None:
            _reject_awakening_time(
                value,
                participant,
                day,
                reason,
                errors=errors,
                issue_ids=[issue_id for ids in values.values() for issue_id in ids],
            )
            continue
        _set_awakening_time(
            result,
            participant=participant,
            day=day,
            timestamp=timestamp,
            use_diary=use_diary,
        )
        for issue in issues:
            issue["resolution_status"] = "resolved"
            issue["user_decision"] = "change"
            issue["user_decision_value"] = value


def _diary_has_awakening(
    diary: pd.DataFrame | None, participant: str, day: str
) -> bool:
    return bool(
        diary is not None
        and "awakening_time" in diary
        and (participant, day) in diary.index
        and pd.notna(diary.at[(participant, day), "awakening_time"])
    )


def _awakening_date_conflict(
    summaries: list[pd.DataFrame],
    events: pd.DataFrame,
    *,
    participant: str,
    day: str,
    timestamp: pd.Timestamp,
) -> str | None:
    """Explain why an awakening date does not fit the day it was entered for.

    ``summaries`` are the results before drops, and ``events`` hold every scan,
    also those of days without a collection date.
    """
    collection_date = summaries[0].at[participant, (day, _DAY_SAMPLE, "date")]
    if pd.notna(collection_date):
        if timestamp.normalize() == collection_date.normalize():
            return None
        return f"its date does not match the collection date {collection_date!s}"
    entered_date = timestamp.strftime("%Y-%m-%d")
    scans = events.loc[
        events["participant"].astype(str).eq(participant)
        & events["action"].eq("barcode_scanned")
        & events["_day"].notna()
    ]
    other_days = set(
        scans.loc[scans["timestamp"].dt.strftime("%Y-%m-%d").eq(entered_date), "_day"]
    )
    for summary in summaries:
        for other in _days(summary):
            other_date = summary.at[participant, (other, _DAY_SAMPLE, "date")]
            if pd.notna(other_date) and other_date.strftime("%Y-%m-%d") == entered_date:
                other_days.add(other)
    other_days.discard(day)
    if other_days:
        return (
            "the day has no collection date, and the date of the time belongs to "
            f"day {min(other_days)!r}"
        )
    return None


def _reject_awakening_time(
    value: str,
    participant: str,
    day: str,
    reason: str,
    *,
    errors: str,
    issue_ids: list[str],
) -> None:
    """Raise or warn about a submitted awakening time that is not applied."""
    message = (
        f"Submitted awakening time {value!r} was not applied: "
        f"participant={participant!r}, day={day!r}: {reason}. Set the time on an "
        "issue of the current report or clear the decision. If no suitable issue "
        "is left, set the time in the results after conversion."
    )
    if errors == "raise":
        raise SchemaError(message)
    warnings.warn(_RejectedDecisionWarning(message, issue_ids, reason), stacklevel=5)


def _parse_manual_awakening_time(
    value: str,
    *,
    timezone,
    participant: str,
    day: str,
) -> pd.Timestamp:
    try:
        parsed = datetime.strptime(value.strip(), "%Y-%m-%d %H:%M")
    except ValueError as error:
        raise ValueError(
            "Manual awakening times must use the format YYYY-MM-DD HH:MM: "
            f"participant={participant!r}, day={day!r}, value={value!r}."
        ) from error
    timestamp = pd.Timestamp(parsed)
    if timezone is None:
        return timestamp
    try:
        return timestamp.tz_localize(
            timezone,
            ambiguous="raise",
            nonexistent="raise",
        )
    except (
        AmbiguousTimeError,
        NonExistentTimeError,
        TypeError,
        ValueError,
    ) as error:
        raise ValueError(
            "Manual awakening time is ambiguous or nonexistent in the raw logs' "
            f"timezone: participant={participant!r}, day={day!r}, "
            f"value={value!r}, timezone={str(timezone)!r}."
        ) from error


def _missing_summary_value(column: tuple[str, str, str]):
    if column[-1] in {"date", "awakening_time", "sampling_time"}:
        return pd.NaT
    return pd.NA


def _patch_sampling_time(
    summary: pd.DataFrame,
    *,
    participant: str,
    day: str,
    sample_id: str,
    schedule: pd.DataFrame,
    fallback_schedule,
    manual_diary: pd.DataFrame | None,
    use_manual_diary: bool,
    timezone,
) -> None:
    expected = schedule.loc[
        schedule["participant"].eq(participant)
        & schedule["day"].eq(day)
        & schedule["sample_id"].eq(sample_id)
    ]
    if len(expected) != 1:
        raise ValueError(
            "Cannot patch sampling_time because the issue cannot be resolved to "
            f"one schedule row: participant={participant!r}, day={day!r}, "
            f"sample_id={sample_id!r}."
        )
    expected_row = expected.iloc[0]
    if use_manual_diary:
        timestamp = _diary_patch_timestamp(
            manual_diary,
            participant=participant,
            day=day,
            column=f"sampling_time_{int(expected_row['sample_position'])}",
            timezone=timezone,
        )
        collection_date = summary.at[participant, (day, _DAY_SAMPLE, "date")]
        if (
            pd.notna(collection_date)
            and timestamp.normalize() != collection_date.normalize()
        ):
            raise ValueError(
                "Manual diary sampling date does not match the canonical "
                f"collection date: participant={participant!r}, day={day!r}, "
                f"sample_id={sample_id!r}, sampling_time={timestamp!s}, "
                f"collection_date={collection_date!s}."
            )
        column = (day, sample_id, "sampling_time")
        summary[column] = summary[column].astype(object)
        summary.at[participant, column] = timestamp
        source_column = (day, sample_id, "sampling_time_source")
        summary[source_column] = summary[source_column].astype(object)
        summary.at[participant, source_column] = "manual_diary"
        return

    scheduled_value, source = _scheduled_patch_value(
        expected_row,
        fallback_schedule=fallback_schedule,
    )
    if isinstance(scheduled_value, float):
        awakening_time = summary.at[participant, (day, _DAY_SAMPLE, "awakening_time")]
        if pd.isna(awakening_time):
            raise ValueError(
                "Cannot patch a relative sampling time without an awakening time: "
                f"participant={participant!r}, day={day!r}, sample_id={sample_id!r}."
            )
        timestamp = awakening_time + pd.to_timedelta(scheduled_value, unit="m")
    else:
        collection_date = summary.at[participant, (day, _DAY_SAMPLE, "date")]
        if pd.isna(collection_date):
            raise ValueError(
                "Cannot patch an absolute sampling time without a collection date: "
                f"participant={participant!r}, day={day!r}, sample_id={sample_id!r}."
            )
        timestamp = pd.Timestamp(
            datetime.combine(collection_date.date(), scheduled_value)
        )
        if collection_date.tz is not None:
            timestamp = timestamp.tz_localize(
                collection_date.tz,
                ambiguous="raise",
                nonexistent="raise",
            )
    column = (day, sample_id, "sampling_time")
    summary[column] = summary[column].astype(object)
    summary.at[participant, column] = timestamp
    source_column = (day, sample_id, "sampling_time_source")
    summary[source_column] = summary[source_column].astype(object)
    summary.at[participant, source_column] = source


def _diary_patch_timestamp(
    diary: pd.DataFrame | None,
    *,
    participant: str,
    day: str,
    column: str,
    timezone,
) -> pd.Timestamp:
    if diary is None:
        raise ValueError(
            f"Cannot apply the diary-based patch {column!r} because no "
            "'manual_diary' was supplied."
        )
    key = (participant, day)
    if key not in diary.index:
        raise ValueError(
            f"Manual diary has no matching participant/day row for {column!r}: "
            f"participant={participant!r}, day={day!r}."
        )
    if column not in diary:
        raise ValueError(
            f"Manual diary does not define {column!r} for "
            f"participant={participant!r}, day={day!r}."
        )
    value = diary.at[key, column]
    if pd.isna(value):
        raise ValueError(
            f"Manual diary contains no {column!r} value for "
            f"participant={participant!r}, day={day!r}."
        )
    timestamp = pd.Timestamp(value)
    if timezone is None or timestamp.tz is not None:
        return timestamp
    try:
        return timestamp.tz_localize(
            timezone,
            ambiguous="raise",
            nonexistent="raise",
        )
    except (
        AmbiguousTimeError,
        NonExistentTimeError,
        TypeError,
        ValueError,
    ) as error:
        raise ValueError(
            "Manual diary time is ambiguous or nonexistent in the raw logs' "
            f"timezone: participant={participant!r}, day={day!r}, "
            f"column={column!r}, value={value!s}, timezone={str(timezone)!r}."
        ) from error


def _add_sampling_compliance(
    summary: pd.DataFrame,
    *,
    schedule: pd.DataFrame,
    sampling_schedule,
    checker: SamplingComplianceChecker,
) -> pd.DataFrame:
    resolved_schedule = _resolve_sampling_schedule(
        schedule,
        fallback_schedule=sampling_schedule,
    )
    records = []
    for expected in resolved_schedule.itertuples(index=False):
        participant = str(expected.participant)
        day = str(expected.day)
        sample = str(expected.sample_id)
        if participant not in summary.index:
            continue
        registration = summary.at[participant, (day, _DAY_SAMPLE, "registration")]
        if pd.isna(registration):
            continue
        sampling_time = summary.at[participant, (day, sample, "sampling_time")]
        awakening_time = summary.at[participant, (day, _DAY_SAMPLE, "awakening_time")]
        collection_date = summary.at[participant, (day, _DAY_SAMPLE, "date")]
        scheduled_sampling_time = pd.NaT
        if expected.schedule_type == "absolute":
            reference_date = collection_date
            if pd.isna(reference_date) and pd.notna(sampling_time):
                reference_date = pd.Timestamp(sampling_time).normalize()
            if pd.notna(reference_date):
                scheduled_sampling_time = _combine_schedule_date_and_clock(
                    reference_date,
                    expected.scheduled_clock,
                    participant=participant,
                    day=day,
                    sample=sample,
                )
        records.append(
            {
                "participant": participant,
                "day": day,
                "scheduled_sample": sample,
                "sample_position": int(expected.sample_position),
                "sampling_time": sampling_time,
                "awakening_time": awakening_time,
                "schedule_type": expected.schedule_type,
                "expected_interval_min": expected.expected_interval_min,
                "scheduled_sampling_time": scheduled_sampling_time,
                "assign_sample_compliance": pd.notna(
                    summary.at[
                        participant,
                        (day, sample, "sample_position"),
                    ]
                ),
            }
        )
    if not records:
        return summary
    evaluated = checker.evaluate_samples(pd.DataFrame(records))
    result = summary.copy()
    sample_variables = [
        "schedule_type",
        "expected_interval_min",
        "actual_interval_min",
        "scheduled_sampling_time",
        "time_deviation_min",
        "sample_compliant",
    ]
    for row in evaluated.itertuples(index=False):
        if not row.assign_sample_compliance:
            continue
        for variable in sample_variables:
            column = (row.day, row.scheduled_sample, variable)
            result[column] = result[column].astype(object)
            result.at[row.participant, column] = getattr(row, variable)

    for (participant, day), group in evaluated.groupby(
        ["participant", "day"], sort=False
    ):
        recorded = group["sampling_time"].notna()
        compliant = group["sample_compliant"]
        assessed = compliant.notna()
        non_compliant = compliant.eq(False).fillna(False)
        failures = group.loc[~recorded | non_compliant, "scheduled_sample"].astype(str)
        if not recorded.all() or non_compliant.any():
            day_compliant = False
        elif assessed.all():
            day_compliant = True
        else:
            day_compliant = pd.NA
        day_values = {
            "day_compliant": day_compliant,
            "expected_sample_count": len(group),
            "recorded_sample_count": int(recorded.sum()),
            "assessed_sample_count": int(assessed.sum()),
            "compliant_sample_count": int(compliant.eq(True).fillna(False).sum()),
            "non_compliant_samples": (
                ";".join(failures.tolist()) if not failures.empty else pd.NA
            ),
        }
        for variable, value in day_values.items():
            column = (day, _DAY_SAMPLE, variable)
            result[column] = result[column].astype(object)
            result.at[participant, column] = value
    return _set_summary_string_dtypes(result)


def _resolve_sampling_schedule(
    schedule: pd.DataFrame,
    *,
    fallback_schedule,
) -> pd.DataFrame:
    resolved_groups = []
    failures = []
    for (participant, day), day_schedule in schedule.groupby(
        ["participant", "day"], sort=False
    ):
        ordered = day_schedule.sort_values("sample_position", kind="stable").copy()
        expected_count = len(ordered)
        metadata_error = None
        try:
            entries = _metadata_schedule_entries(ordered)
        except ValueError as error:
            entries = None
            metadata_error = str(error)
        if entries is None:
            try:
                entries = _fallback_schedule_entries(
                    ordered,
                    fallback_schedule=fallback_schedule,
                )
            except ValueError as error:
                failures.append(
                    {
                        "participant": str(participant),
                        "day": str(day),
                        "study_name": ordered.iloc[0]["study_name"],
                        "expected_sample_count": expected_count,
                        "saliva_times": list(ordered.iloc[0]["saliva_times"]),
                        "saliva_absolute_times": list(
                            ordered.iloc[0]["saliva_absolute_times"]
                        ),
                        "metadata_error": metadata_error,
                        "fallback_error": str(error),
                    }
                )
                continue
        ordered["schedule_type"] = [entry["schedule_type"] for entry in entries]
        ordered["expected_interval_min"] = [
            entry["expected_interval_min"] for entry in entries
        ]
        ordered["scheduled_clock"] = [entry["scheduled_clock"] for entry in entries]
        resolved_groups.append(ordered)
    if failures:
        raise ValueError(
            "Sampling compliance requires a complete usable schedule for every "
            f"participant/day. Failing recordings: {failures!r}. Supply "
            "'sampling_schedule', correct the registration metadata, or set "
            "'check_compliance=False'."
        )
    return pd.concat(resolved_groups, ignore_index=True)


def _metadata_schedule_entries(
    day_schedule: pd.DataFrame,
) -> list[dict] | None:
    first = day_schedule.iloc[0]
    relative_values = list(first["saliva_times"])
    absolute_values = list(first["saliva_absolute_times"])
    if not relative_values and not absolute_values:
        return None
    relative = _numeric_schedule(relative_values)
    if relative_values and relative is None:
        raise ValueError("'saliva_times' is not a valid non-negative schedule")
    try:
        absolute = [_parse_schedule_clock(value) for value in absolute_values]
    except ValueError as error:
        raise ValueError(
            "'saliva_absolute_times' contains an invalid clock time"
        ) from error
    relative = relative or []
    if len(relative) + len(absolute) != len(day_schedule):
        raise ValueError(
            "registration schedule length does not match the number of saliva IDs"
        )
    return [
        {
            "schedule_type": "relative",
            "expected_interval_min": float(value),
            "scheduled_clock": None,
        }
        for value in relative
    ] + [
        {
            "schedule_type": "absolute",
            "expected_interval_min": float("nan"),
            "scheduled_clock": value,
        }
        for value in absolute
    ]


def _fallback_schedule_entries(
    day_schedule: pd.DataFrame,
    *,
    fallback_schedule,
) -> list[dict]:
    if fallback_schedule is None:
        raise ValueError("no fallback sampling_schedule was supplied")
    day = str(day_schedule.iloc[0]["day"])
    values = fallback_schedule
    if isinstance(values, Mapping) and day in values:
        values = values[day]
    if isinstance(values, Mapping):
        sample_ids = day_schedule["sample_id"].astype(str).tolist()
        missing = [sample for sample in sample_ids if sample not in values]
        if missing:
            raise ValueError(f"fallback schedule does not define samples {missing!r}")
        values = [values[sample] for sample in sample_ids]
    if isinstance(values, (str, bytes)) or not isinstance(values, Sequence):
        raise ValueError("fallback schedule must be a sequence or sample mapping")
    if len(values) < len(day_schedule):
        raise ValueError(
            "fallback schedule does not provide one value per sample position"
        )

    entries = []
    previous_offset = 0.0
    absolute_started = False
    for position, value in enumerate(values[: len(day_schedule)], start=1):
        try:
            offset = float(value)
        except (TypeError, ValueError):
            absolute_started = True
            entries.append(
                {
                    "schedule_type": "absolute",
                    "expected_interval_min": float("nan"),
                    "scheduled_clock": _parse_schedule_clock(value),
                }
            )
            continue
        if absolute_started:
            raise ValueError(
                "relative fallback values must precede absolute clock times"
            )
        if not math.isfinite(offset) or offset < 0:
            raise ValueError(
                f"invalid relative fallback value at position {position}: {value!r}"
            )
        interval = offset if position == 1 else offset - previous_offset
        if interval < 0:
            raise ValueError(
                "numeric fallback values must be cumulative and non-decreasing"
            )
        entries.append(
            {
                "schedule_type": "relative",
                "expected_interval_min": interval,
                "scheduled_clock": None,
            }
        )
        previous_offset = offset
    return entries


def _combine_schedule_date_and_clock(
    collection_date,
    clock: time,
    *,
    participant: str,
    day: str,
    sample: str,
) -> pd.Timestamp:
    date_value = pd.Timestamp(collection_date)
    timestamp = pd.Timestamp.combine(date_value.date(), clock)
    if date_value.tz is None:
        return timestamp
    try:
        return timestamp.tz_localize(
            date_value.tz,
            ambiguous="raise",
            nonexistent="raise",
        )
    except (AmbiguousTimeError, NonExistentTimeError, ValueError) as error:
        raise ValueError(
            "Registered absolute sampling time is ambiguous or nonexistent: "
            f"participant={participant!r}, day={day!r}, sample={sample!r}, "
            f"value={timestamp!s}, timezone={str(date_value.tz)!r}."
        ) from error


def _scheduled_patch_value(
    expected: pd.Series,
    *,
    fallback_schedule,
) -> tuple[float | time, str]:
    position = int(expected["sample_position"])
    relative = _numeric_schedule(expected["saliva_times"])
    if relative is not None and len(relative) >= position:
        return float(sum(relative[:position])), "schedule"

    absolute = list(expected["saliva_absolute_times"])
    relative_count = len(relative) if relative is not None else 0
    absolute_position = position - relative_count
    if 1 <= absolute_position <= len(absolute):
        return _parse_schedule_clock(absolute[absolute_position - 1]), "schedule"

    if fallback_schedule is None:
        raise ValueError(
            "Cannot patch sampling_time because registration metadata contains no "
            "usable saliva_times and no fallback sampling_schedule was supplied."
        )
    values = fallback_schedule
    if isinstance(values, Mapping) and expected["day"] in values:
        values = values[expected["day"]]
    if isinstance(values, Mapping):
        if expected["sample_id"] not in values:
            raise ValueError(
                "Fallback sampling_schedule does not define "
                f"{expected['day']!r}/{expected['sample_id']!r}."
            )
        value = values[expected["sample_id"]]
    else:
        if (
            isinstance(values, (str, bytes))
            or not isinstance(values, Sequence)
            or len(values) < position
        ):
            raise ValueError(
                "Fallback sampling_schedule must provide one value per sample "
                f"position for {expected['day']!r}."
            )
        value = values[position - 1]
    try:
        return float(value), "schedule"
    except (TypeError, ValueError):
        return _parse_schedule_clock(value), "schedule"


def _numeric_schedule(values) -> list[float] | None:
    try:
        numeric = [float(value) for value in values]
    except (TypeError, ValueError):
        return None
    if not numeric or any(not math.isfinite(value) or value < 0 for value in numeric):
        return None
    return numeric


def _parse_schedule_clock(value) -> time:
    if isinstance(value, time):
        return value
    if not isinstance(value, str):
        raise ValueError(f"Invalid absolute sampling time: {value!r}.")
    try:
        return time.fromisoformat(value)
    except ValueError as error:
        raise ValueError(
            f"Invalid absolute sampling time {value!r}; expected HH:MM[:SS]."
        ) from error


def _set_summary_string_dtypes(data: pd.DataFrame) -> pd.DataFrame:
    for column in data.columns:
        if column[-1] in {
            "awakening_type",
            "mismatch_summary",
            "study_name",
            "barcode",
            "recorded_sample",
            "sampling_time_source",
            "schedule_type",
            "non_compliant_samples",
        }:
            data[column] = pd.array(data[column], dtype="string")
        elif column[-1] in {
            "day_compliant",
            "sample_compliant",
        }:
            data[column] = pd.array(data[column], dtype="boolean")
        elif column[-1] in {
            "expected_sample_count",
            "recorded_sample_count",
            "assessed_sample_count",
            "compliant_sample_count",
        }:
            data[column] = pd.array(data[column], dtype="Int64")
        elif column[-1] in {
            "expected_interval_min",
            "actual_interval_min",
            "time_deviation_min",
        }:
            data[column] = pd.array(data[column], dtype="Float64")
    return data


def _normalize_raw_logs(raw_logs: pd.DataFrame) -> pd.DataFrame:
    if not isinstance(raw_logs, pd.DataFrame):
        raise TypeError("'raw_logs' must be a pandas DataFrame.")
    if not isinstance(raw_logs.index, pd.MultiIndex):
        raise SchemaError(
            f"Raw logs require a MultiIndex with levels {_RAW_LOG_INDEX}."
        )
    if list(raw_logs.index.names) != _RAW_LOG_INDEX:
        raise SchemaError(f"Raw log index levels must be named {_RAW_LOG_INDEX}.")
    missing = _REQUIRED_RAW_LOG_COLUMNS.difference(raw_logs.columns)
    if missing:
        raise SchemaError(
            f"Log dataframe is missing required columns: {sorted(missing)}"
        )
    return raw_logs.reset_index()


def _validate_summary(summary: pd.DataFrame) -> None:
    if not isinstance(summary, pd.DataFrame):
        raise TypeError("'summary' must be a pandas DataFrame.")
    if summary.index.name != "participant":
        raise SchemaError("Study summary requires a 'participant' index.")
    if summary.index.has_duplicates:
        raise SchemaError("Study summary contains duplicate participants.")
    if not isinstance(summary.columns, pd.MultiIndex):
        raise SchemaError("Study summary requires MultiIndex columns.")
    if list(summary.columns.names) != _SUMMARY_COLUMN_LEVELS:
        raise SchemaError(
            f"Study summary column levels must be named {_SUMMARY_COLUMN_LEVELS}."
        )
    if summary.columns.has_duplicates:
        raise SchemaError("Study summary contains duplicate columns.")


def _ensure_complete_study_results(summary: pd.DataFrame) -> None:
    if summary.attrs.get("carwatch_display_only", False):
        raise SchemaError(
            "This dataframe was loaded with simple=True and is display-only. "
            "Reload it with carwatch.io.load_study_results(..., simple=False) "
            "before merging, quality control, plotting, or feature calculation."
        )


def _summary_day_variables(summary: pd.DataFrame) -> list[str]:
    return list(
        dict.fromkeys(
            str(variable)
            for _, sample, variable in summary.columns
            if str(sample) == _DAY_SAMPLE
        )
    )


def _summary_sample_variables(summary: pd.DataFrame) -> list[str]:
    return list(
        dict.fromkeys(
            str(variable)
            for _, sample, variable in summary.columns
            if str(sample) != _DAY_SAMPLE
        )
    )


def _days(summary: pd.DataFrame) -> list[str]:
    return list(dict.fromkeys(summary.columns.get_level_values("day")))


def _samples(summary: pd.DataFrame, day: str) -> list[str]:
    day_columns = summary.xs(day, axis=1, level="day").columns
    return [
        sample
        for sample in dict.fromkeys(day_columns.get_level_values("sample"))
        if sample != _DAY_SAMPLE
    ]


def _summary_value(summary: pd.DataFrame, participant, column: tuple):
    if column not in summary.columns:
        raise SchemaError(f"Study summary is missing required column: {column}")
    return summary.at[participant, column]


def _summary_value_or_na(summary: pd.DataFrame, participant, column: tuple):
    if column not in summary.columns:
        return pd.NA
    return summary.at[participant, column]


def _minutes_between(later: pd.Timestamp, earlier: pd.Timestamp) -> float:
    if pd.isna(later) or pd.isna(earlier):
        return float("nan")
    return (later - earlier).total_seconds() / 60


def _sample_mismatch(scheduled_sample: str, recorded_sample) -> object:
    if _is_missing(recorded_sample):
        return pd.NA
    return str(scheduled_sample) != str(recorded_sample)


def _is_missing(value) -> bool:
    return value is None or pd.isna(value) or str(value).strip() == ""
