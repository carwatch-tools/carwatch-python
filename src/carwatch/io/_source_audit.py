"""Summaries of participant-folder raw-log source audits."""

from __future__ import annotations

import pandas as pd

__all__ = ["summarize_source_audit"]


def summarize_source_audit(source_audit: pd.DataFrame) -> pd.DataFrame:
    """Create a compact overview of a participant-folder import.

    Use this function with the ``source_audit`` dataframe returned by
    :func:`carwatch.io.load_raw_logs_from_participant_folders` with
    ``create_report=True``. It counts selected source files, raw events loaded
    from those files, and represented participants. The result is suitable for
    direct display in a notebook or export alongside the full source audit.

    Parameters
    ----------
    source_audit
        Source-selection audit returned by
        :func:`load_raw_logs_from_participant_folders`. It must contain
        ``participant``, ``status``, and ``raw_event_count``. Selected sources
        must have a non-negative integer event count; excluded sources must
        have no event count.

    Returns
    -------
    pandas.DataFrame
        A one-column overview named ``raw_log_import``, indexed by
        ``selected_source_files``, ``raw_events``, and ``participants``.
        ``raw_events`` is the number of events before the raw-log conversion
        removes exact duplicate events.

    Raises
    ------
    TypeError
        If ``source_audit`` is not a dataframe.
    ValueError
        If required columns, allowed statuses, or valid event counts are
        missing.

    Examples
    --------
    >>> raw_logs, source_audit = cw.io.load_raw_logs_from_participant_folders(
    ...     {"vp01": "logs/vp01"}, create_report=True
    ... )
    >>> cw.io.summarize_source_audit(source_audit)
                           raw_log_import
    selected_source_files               1
    raw_events                           42
    participants                          1

    """
    if not isinstance(source_audit, pd.DataFrame):
        raise TypeError("'source_audit' must be a pandas DataFrame.")
    if isinstance(source_audit.columns, pd.MultiIndex):
        raise ValueError("'source_audit' must have one-level columns.")
    required = {"participant", "status", "raw_event_count"}
    missing = sorted(required.difference(source_audit.columns))
    if missing:
        raise ValueError(f"Source audit is missing required columns: {missing}.")
    if source_audit.columns.duplicated().any():
        duplicates = source_audit.columns[source_audit.columns.duplicated()].unique()
        raise ValueError(
            f"Source audit contains duplicate columns: {duplicates.tolist()}."
        )

    status = source_audit["status"].astype("string")
    invalid_status = status.isna() | ~status.isin(["selected", "excluded"])
    if invalid_status.any():
        values = status.loc[invalid_status].drop_duplicates().tolist()[:5]
        raise ValueError(
            "Source audit 'status' values must be 'selected' or 'excluded'; "
            f"found {values!r}."
        )

    raw_counts = pd.to_numeric(source_audit["raw_event_count"], errors="coerce")
    invalid_count = (
        (status.eq("selected") & raw_counts.isna())
        | (status.eq("excluded") & source_audit["raw_event_count"].notna())
        | raw_counts.lt(0).fillna(False)
        | raw_counts.mod(1).ne(0).fillna(False)
    )
    if invalid_count.any():
        records = source_audit.loc[
            invalid_count,
            ["participant", "status", "raw_event_count"],
        ].head(5)
        raise ValueError(
            "Selected source-audit rows require non-negative integer "
            "'raw_event_count' values and excluded rows require missing counts; "
            f"invalid rows: {records.to_dict(orient='records')!r}."
        )

    selected = status.eq("selected")
    values = pd.Series(
        {
            "selected_source_files": int(selected.sum()),
            "raw_events": int(raw_counts.loc[selected].sum()),
            "participants": int(source_audit["participant"].nunique()),
        },
        name="raw_log_import",
        dtype="Int64",
    )
    return values.to_frame()
