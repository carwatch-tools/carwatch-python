"""Load wide-format manual measurement diaries."""

from __future__ import annotations

import re
from pathlib import Path

import pandas as pd

from carwatch.exceptions import SchemaError

_IDENTIFIER_COLUMNS = ["participant", "day"]
_BASE_COLUMNS = [*_IDENTIFIER_COLUMNS, "date", "awakening_time"]
_DATE_VALUE = re.compile(r"\d{4}-\d{2}-\d{2}")
_TIME_VALUE = re.compile(r"\d{2}:\d{2}")
_SAMPLING_COLUMN = re.compile(r"sampling_time_([1-9]\d*)")


def load_manual_diary(path: str | Path) -> pd.DataFrame:
    """Load manual awakening and sampling times from a wide CSV diary.

    Manual diaries are patch sources for missing CARWatch events during the
    second pass of :func:`carwatch.logs.convert_raw_logs_to_study_manager_summary`.
    They never overwrite an existing app timestamp.

    Each row represents one participant and canonical study day. Required
    columns are ``participant``, ``day``, ``date``, and ``awakening_time``.
    Sampling columns are optional and use the names ``sampling_time_1``,
    ``sampling_time_2``, and so on. Their number refers only to the one-based
    ``sample_position`` in registration metadata. Sample identifier text is not
    interpreted.

    Parameters
    ----------
    path
        CSV file using strict ``YYYY-MM-DD`` dates and ``HH:MM`` clock times.
        Individual awakening or sampling cells may be empty, but an accepted
        diary patch requiring an empty cell fails during conversion.

    Returns
    -------
    pandas.DataFrame
        Diary indexed by ``participant`` and canonical ``day``. ``date`` and
        non-empty clock values are combined into timezone-naive timestamps.
        Conversion later localizes the required value in the raw-log timezone
        and rejects nonexistent or ambiguous daylight-saving times.

    Raises
    ------
    FileNotFoundError
        If ``path`` does not exist.
    ValueError
        If ``path`` is not a CSV file.
    carwatch.exceptions.SchemaError
        If required columns are missing, unexpected columns are present,
        sampling positions are non-contiguous, participant/day rows are
        duplicated, or dates and times are invalid.

    Examples
    --------
    A diary with four sampling positions has this structure:

    .. code-block:: text

        participant,day,date,awakening_time,sampling_time_1,sampling_time_2,sampling_time_3,sampling_time_4
        vp06,D2,2025-06-02,06:15,06:18,06:32,06:47,07:02
        vp06,D3,2025-06-03,06:10,06:12,06:27,06:42,06:57

    Notes
    -----
    Accepted ``use_manual_diary_awakening_time`` issues look up
    ``participant`` and ``day``. Accepted
    ``use_manual_diary_sampling_time`` issues additionally use the registered
    ``sample_position``. For sampling issues, ``change`` with
    ``user_decision_value="use_default"`` explicitly bypasses the diary and
    uses registration timing metadata or the supplied fallback schedule.

    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Manual diary file does not exist: {path}")
    if path.suffix.lower() != ".csv":
        raise ValueError("Manual diaries must be supplied as CSV files.")

    data = pd.read_csv(path, dtype="string", keep_default_na=False)
    if data.empty:
        raise SchemaError("Manual diary does not contain any study days.")
    return normalize_manual_diary(data)


def normalize_manual_diary(diary: pd.DataFrame) -> pd.DataFrame:
    """Validate and normalize a wide-format manual diary dataframe."""
    if not isinstance(diary, pd.DataFrame):
        raise TypeError("'manual_diary' must be a pandas DataFrame.")
    data = diary.copy()
    if set(_IDENTIFIER_COLUMNS).issubset(data.index.names):
        data = data.reset_index()

    missing = [column for column in _BASE_COLUMNS if column not in data]
    sampling_columns = _sampling_columns(data.columns)
    unexpected = [
        column
        for column in data.columns
        if column not in _BASE_COLUMNS and not _SAMPLING_COLUMN.fullmatch(str(column))
    ]
    if missing or unexpected:
        details = []
        if missing:
            details.append(f"missing columns: {missing}")
        if unexpected:
            details.append(f"unexpected columns: {unexpected}")
        raise SchemaError(
            "Manual diary must use the wide format "
            "['participant', 'day', 'date', 'awakening_time', "
            "'sampling_time_1', ...]; " + "; ".join(details) + "."
        )

    positions = [
        int(_SAMPLING_COLUMN.fullmatch(column).group(1)) for column in sampling_columns
    ]
    expected_positions = list(range(1, max(positions) + 1)) if positions else []
    if positions != expected_positions:
        raise SchemaError(
            "Manual diary sampling-time columns must be contiguous and start at "
            f"1; found positions {positions}."
        )

    data = data[[*_BASE_COLUMNS, *sampling_columns]].copy()
    for column in _IDENTIFIER_COLUMNS:
        data[column] = data[column].astype("string").str.strip().replace("", pd.NA)
        if data[column].isna().any():
            raise SchemaError(
                f"Manual diary identifier column {column!r} contains missing values."
            )

    date_values = data["date"].astype("string").str.strip()
    valid_date_format = date_values.str.fullmatch(_DATE_VALUE, na=False)
    dates = pd.to_datetime(
        date_values.where(valid_date_format),
        format="%Y-%m-%d",
        errors="coerce",
    )
    invalid_dates = dates.isna()
    if invalid_dates.any():
        values = data.loc[invalid_dates, "date"].astype(str).unique().tolist()
        raise SchemaError(
            "Manual diary dates must use YYYY-MM-DD and may not be missing; "
            f"invalid values: {values}."
        )
    data["date"] = dates

    for column in ["awakening_time", *sampling_columns]:
        data[column] = _combine_diary_times(data[column], dates, column=column)

    result = data.set_index(_IDENTIFIER_COLUMNS)
    if result.index.has_duplicates:
        duplicates = result.index[result.index.duplicated()].unique().tolist()
        raise SchemaError(
            f"Manual diary contains duplicate participant/day rows: {duplicates}."
        )
    return result.sort_index(key=lambda index: index.astype("string").str.casefold())


def _sampling_columns(columns) -> list[str]:
    found = [
        (int(match.group(1)), str(column))
        for column in columns
        if (match := _SAMPLING_COLUMN.fullmatch(str(column)))
    ]
    return [column for _, column in sorted(found)]


def _combine_diary_times(
    values: pd.Series,
    dates: pd.Series,
    *,
    column: str,
) -> pd.Series:
    if pd.api.types.is_datetime64_any_dtype(values.dtype):
        normalized = pd.to_datetime(values)
        conflicting_dates = normalized.notna() & (
            normalized.dt.normalize() != dates.dt.normalize()
        )
        if conflicting_dates.any():
            invalid_values = normalized.loc[conflicting_dates].astype(str).tolist()
            raise SchemaError(
                f"Manual diary column {column!r} contains timestamps that do not "
                f"match the row date: {invalid_values}."
            )
        return normalized

    stripped = values.astype("string").str.strip()
    missing = stripped.eq("") | stripped.isna()
    valid_time_format = stripped.str.fullmatch(_TIME_VALUE, na=False)
    parsed = pd.to_datetime(
        stripped.where(missing | valid_time_format).mask(missing),
        format="%H:%M",
        errors="coerce",
    )
    invalid = ~missing & parsed.isna()
    if invalid.any():
        invalid_values = stripped.loc[invalid].unique().tolist()
        raise SchemaError(
            f"Manual diary column {column!r} must use HH:MM; "
            f"invalid values: {invalid_values}."
        )
    combined = dates.dt.normalize() + (parsed - parsed.dt.normalize())
    return combined.mask(missing)
