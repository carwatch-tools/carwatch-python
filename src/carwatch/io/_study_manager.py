"""Load study results exported by the CARWatch Study Manager."""

from __future__ import annotations

import re
from pathlib import Path

import pandas as pd
from pytz.exceptions import (
    AmbiguousTimeError,
    NonExistentTimeError,
    UnknownTimeZoneError,
)

from carwatch.exceptions import SchemaError

_DATE_COLUMN = re.compile(r"^date_d(?P<day>\d+)$", re.IGNORECASE)
_SAMPLE_COLUMN = re.compile(
    r"^(?P<field>sampling_time|sample_barcode|sample_scanned)_d(?P<day>\d+)_(?P<sample>.+)$",
    re.IGNORECASE,
)
_DAY_SAMPLE = "day"
_DAY_VARIABLES = (
    "date",
    "awakening_time",
    "awakening_type",
    "mismatch_summary",
)
_SAMPLE_VARIABLES = ("sampling_time", "barcode", "recorded_sample")
_COMPLIANCE_DAY_VARIABLES = {
    "day_compliant",
    "expected_sample_count",
    "recorded_sample_count",
    "assessed_sample_count",
    "compliant_sample_count",
    "non_compliant_samples",
}
_COMPLIANCE_SAMPLE_VARIABLES = {
    "schedule_type",
    "expected_interval_min",
    "actual_interval_min",
    "scheduled_sampling_time",
    "time_deviation_min",
    "sample_compliant",
}
_COLUMN_LEVELS = ["day", "sample", "variable"]
_TIMESTAMP_VARIABLES = {
    "date",
    "awakening_time",
    "sampling_time",
    "scheduled_sampling_time",
}
_INTEGER_VARIABLES = {
    "registration",
    "registration_day",
    "sample_position",
    "day_expected",
    "day_scanned",
    "expected_sample_count",
    "recorded_sample_count",
    "assessed_sample_count",
    "compliant_sample_count",
}
_FLOAT_VARIABLES = {
    "expected_interval_min",
    "actual_interval_min",
    "time_deviation_min",
}
_BOOLEAN_VARIABLES = {
    "possible_reregistration",
    "day_compliant",
    "sample_compliant",
}
_STRING_VARIABLES = {
    *_DAY_VARIABLES,
    *_SAMPLE_VARIABLES,
    "sampling_time_source",
    "non_compliant_samples",
    "schedule_type",
    "study_name",
    "registration_sources",
}
_SUPPORTED_RESULT_VARIABLES = (
    _TIMESTAMP_VARIABLES
    | _INTEGER_VARIABLES
    | _FLOAT_VARIABLES
    | _BOOLEAN_VARIABLES
    | _STRING_VARIABLES
)
_REMOVED_COMPLIANCE_VARIABLES = {
    "checked_sample_count",
    "compliance_checked",
    "compliance_reason",
}
_CANONICAL_DAY = re.compile(r"^D[1-9]\d*$")
_SAVED_TIMESTAMP = re.compile(r"^\d{4}-\d{2}-\d{2}(?:$|[ T])")
_SIMPLE_DAY_VARIABLES = {
    "date",
    "awakening_time",
    "awakening_type",
    "mismatch_summary",
    "day_compliant",
}
_SIMPLE_SAMPLE_VARIABLES = {
    "sampling_time",
    "recorded_sample",
    "sample_position",
    "sample_compliant",
}


def load_study_results(
    path: str | Path,
    *,
    tz: str = "Europe/Berlin",
    simple: bool = False,
) -> pd.DataFrame:
    """Load a saved canonical CARWatch study-results dataframe.

    Use this function to restore the dataframe returned by
    :func:`carwatch.logs.convert_raw_logs_to_study_manager_summary` or
    :func:`carwatch.merge.merge_saliva` after it was saved with
    :func:`save_study_results`. The CSV contains three header
    rows for the column levels ``day``, ``sample``, and ``variable``, followed
    by the participant index. This format differs from the flat CSV produced by
    the CARWatch Study Manager, which is loaded with
    :func:`load_study_manager_export`.

    The loader reconstructs the participant index and column
    :class:`pandas.MultiIndex`. It also restores timezone-aware dates and
    timestamps, nullable integers and booleans, and nullable strings. Empty
    cells remain missing values. Participant and sample identifiers remain
    opaque strings.

    Parameters
    ----------
    path
        CSV created with :func:`save_study_results`.
    tz
        Study timezone. Timestamp values containing an offset are converted to
        this timezone. Timestamp values without an offset are interpreted in
        this timezone. Ambiguous or nonexistent local times are rejected.
    simple
        Return a display-only subset. Day-level fields are ``date``,
        ``awakening_time``, ``awakening_type``, ``mismatch_summary``,
        and ``day_compliant``.
        Sample-level fields are ``sampling_time``, ``recorded_sample``, and
        ``sample_position`` together with ``sample_compliant``. The scheduled
        sample remains available from the ``sample`` column level.
        Unknown laboratory or researcher-defined variables are retained. This
        view cannot be merged, quality-checked, plotted, or used for feature
        calculation because it intentionally omits required provenance and
        timing fields. Reload with ``simple=False`` for those operations.

    Returns
    -------
    pandas.DataFrame
        One row per participant, indexed by ``participant``, with the original
        three column levels ``day``, ``sample``, and ``variable``.

    Raises
    ------
    FileNotFoundError
        If ``path`` does not exist.
    ValueError
        If ``path`` is not a CSV file or ``tz`` is invalid.
    TypeError
        If ``simple`` is not boolean.
    carwatch.exceptions.SchemaError
        If the saved dataframe has malformed headers, participant IDs,
        canonical days, variables, or values.

    Notes
    -----
    This function is the CSV round-trip counterpart of the raw-log converter:

    >>> save_study_results(study_results, "study_results.csv")
    >>> restored = load_study_results("study_results.csv")

    CSV does not store arbitrary pandas extension dtypes. Known CARWatch
    variables are restored from their canonical schema, so barcodes such as
    ``"0010101"`` remain strings with leading zeros. Unknown laboratory and
    researcher-defined variables are inferred as numeric, boolean, or nullable
    strings from their non-missing values. Legacy ``compliance_checked``,
    ``compliance_reason``, and ``checked_sample_count`` columns are discarded
    on loading; their meaning is represented by the nullable
    ``sample_compliant`` column.

    """
    path = Path(path)
    if not isinstance(simple, bool):
        raise TypeError("'simple' must be a boolean.")
    if not path.exists():
        raise FileNotFoundError(f"Study results file does not exist: {path}")
    if path.suffix.lower() != ".csv":
        raise ValueError("Study results must be supplied as a CSV file.")
    try:
        pd.Timestamp("2000-01-01").tz_localize(tz)
    except UnknownTimeZoneError as error:
        raise ValueError(f"Invalid study timezone: {tz!r}.") from error

    try:
        data = pd.read_csv(
            path,
            header=[0, 1, 2],
            index_col=0,
            dtype="string",
            keep_default_na=False,
        )
    except (pd.errors.EmptyDataError, pd.errors.ParserError) as error:
        raise SchemaError(
            "Saved study results require three CSV header rows named "
            "'day', 'sample', and 'variable'."
        ) from error
    removed_columns = [
        column
        for column in data.columns
        if str(column[-1]) in _REMOVED_COMPLIANCE_VARIABLES
    ]
    if removed_columns:
        data = data.drop(columns=removed_columns)
    _validate_saved_study_results(data)

    participant_values = data.index.astype("string").str.strip()
    if participant_values.isna().any() or (participant_values == "").any():
        raise SchemaError("Participant IDs must not be empty.")
    participant_index = pd.Index(
        participant_values,
        name="participant",
        dtype="string",
    )
    if participant_index.has_duplicates:
        duplicates = participant_index[participant_index.duplicated()].unique().tolist()
        raise SchemaError(
            f"Saved study results contain duplicate participant IDs: {duplicates}"
        )
    data.index = participant_index

    for column in data.columns:
        variable = str(column[-1])
        if variable in _TIMESTAMP_VARIABLES:
            data[column] = _parse_saved_timestamps(
                data[column],
                column=column,
                tz=tz,
                require_midnight=variable == "date",
            )
        elif variable in _INTEGER_VARIABLES:
            data[column] = _parse_saved_integers(data[column], column=column)
        elif variable in _FLOAT_VARIABLES:
            data[column] = _parse_saved_floats(data[column], column=column)
        elif variable in _BOOLEAN_VARIABLES:
            data[column] = _parse_saved_booleans(data[column], column=column)
        elif variable in _SUPPORTED_RESULT_VARIABLES:
            data[column] = pd.array(
                data[column].replace("", pd.NA),
                dtype="string",
            )
            if variable == "awakening_type":
                data[column] = _normalize_awakening_type(data[column])
        else:
            data[column] = _infer_saved_variable(data[column])
    data.attrs["carwatch_display_only"] = False
    if simple:
        simple_data = _select_simple_study_results(data)
        simple_data.attrs["carwatch_display_only"] = True
        return simple_data
    return data


def save_study_results(data: pd.DataFrame, path: str | Path) -> None:
    """Save complete canonical Study Results as a three-header CSV.

    This is the counterpart of :func:`load_study_results` and preserves both
    converted CARWatch fields and laboratory variables added by
    :func:`carwatch.merge.merge_saliva`. Results are indexed by ``participant``
    and use the column levels ``day``, ``sample``, and ``variable``. Day-level
    values use the reserved sample label ``"day"``; measurements such as
    cortisol are stored at their sampled position.

    ``simple=True`` loader views are deliberately display-only and cannot be
    saved as canonical results. Reload the complete file with ``simple=False``
    before analysis or export.

    Parameters
    ----------
    data
        Complete canonical wide Study Results.
    path
        Target CSV path.

    Raises
    ------
    carwatch.exceptions.SchemaError
        If ``data`` is malformed or is a display-only ``simple=True`` view.
    ValueError
        If the target does not use the ``.csv`` suffix.
    """
    if not isinstance(data, pd.DataFrame):
        raise TypeError("'data' must be a pandas DataFrame.")
    if data.attrs.get("carwatch_display_only", False):
        raise SchemaError(
            "Results loaded with simple=True are display-only and cannot be saved. "
            "Reload them with simple=False."
        )
    path = Path(path)
    if path.suffix.lower() != ".csv":
        raise ValueError("Study results must be saved as a CSV file.")
    _validate_saved_study_results(data)
    data.to_csv(path)


def load_study_manager_export(
    path: str | Path, *, tz: str = "Europe/Berlin"
) -> pd.DataFrame:
    """Load a CARWatch Study Manager CSV export in canonical wide format.

    The returned dataframe contains one row per participant. Its columns use
    the levels ``day``, ``sample``, and ``variable``. Day-level information
    uses the reserved sample label ``"day"``. Sample-level information uses
    the expected sample label from the protocol.

    Parameters
    ----------
    path
        Path to the Study Manager CSV export.
    tz
        Timezone used to combine the exported dates and local times.

    Returns
    -------
    pandas.DataFrame
        Wide results indexed by participant with a three-level column index.

    Examples
    --------
    Load a flat CSV exported by the CARWatch Study Manager:

    >>> study_results = cw.io.load_study_manager_export(
    ...     "study_manager_export.csv",
    ...     tz="Europe/Berlin",
    ... )

    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Study results file does not exist: {path}")
    if path.suffix.lower() != ".csv":
        raise ValueError("Study results must be supplied as a CSV file.")

    data = pd.read_csv(path, dtype="string", keep_default_na=False)
    if data.empty:
        raise SchemaError("Study results file does not contain any participants.")

    columns = _case_insensitive_columns(data)
    participant_col = _required_column(columns, "participant id")
    days, samples = _discover_layout(data.columns)
    if not days:
        raise SchemaError("Study results do not contain any 'date_D*' columns.")
    if not any(samples.values()):
        raise SchemaError("Study results do not contain any sample columns.")
    missing_dates = sorted(set(samples).difference(days))
    if missing_dates:
        raise SchemaError(
            f"Study results contain samples without matching date columns for days: {missing_dates}"
        )

    participants = [_clean_string(value) for value in data[participant_col]]
    if any(participant is None for participant in participants):
        raise SchemaError("Participant ID must not be empty.")
    participant_index = pd.Index(participants, name="participant", dtype="string")
    if participant_index.has_duplicates:
        duplicates = participant_index[participant_index.duplicated()].unique().tolist()
        raise SchemaError(
            f"Study results contain duplicate participant IDs: {duplicates}"
        )

    rows = [
        _normalize_participant(
            source_row,
            columns=columns,
            days=days,
            samples=samples,
            tz=tz,
        )
        for source_row in data.to_dict(orient="records")
    ]
    column_order = _column_order(days, samples)
    result = pd.DataFrame(rows, index=participant_index).reindex(columns=column_order)
    result.columns = pd.MultiIndex.from_tuples(column_order, names=_COLUMN_LEVELS)
    return _set_string_dtypes(result)


def _validate_saved_study_results(data: pd.DataFrame) -> None:
    if data.empty:
        raise SchemaError("Saved study results do not contain any participants.")
    if not isinstance(data.columns, pd.MultiIndex) or data.columns.nlevels != 3:
        raise SchemaError(
            "Saved study results require three column levels: "
            "'day', 'sample', and 'variable'."
        )
    if list(data.columns.names) != _COLUMN_LEVELS:
        raise SchemaError(
            "Saved study-result column levels must be named "
            f"{_COLUMN_LEVELS}; found {list(data.columns.names)}."
        )
    if data.index.name != "participant":
        raise SchemaError(
            "Saved study results require an index named 'participant'; "
            f"found {data.index.name!r}."
        )
    if data.columns.has_duplicates:
        duplicates = data.columns[data.columns.duplicated()].unique().tolist()
        raise SchemaError(
            f"Saved study results contain duplicate columns: {duplicates}"
        )

    invalid_days = sorted(
        {
            str(day)
            for day in data.columns.get_level_values("day")
            if _CANONICAL_DAY.fullmatch(str(day)) is None
        }
    )
    if invalid_days:
        raise SchemaError(
            "Saved study results contain invalid canonical day identifiers: "
            f"{invalid_days}. Expected values such as 'D1' or 'D2'."
        )
    invalid_placements = []
    for day, sample, variable in data.columns:
        if str(variable) not in _SUPPORTED_RESULT_VARIABLES:
            continue
        day_level = str(sample) == _DAY_SAMPLE
        sample_variable = str(variable) in {
            *_SAMPLE_VARIABLES,
            *_COMPLIANCE_SAMPLE_VARIABLES,
            "sampling_time_source",
            "sample_position",
            "day_expected",
            "day_scanned",
        }
        if day_level == sample_variable:
            invalid_placements.append((str(day), str(sample), str(variable)))
    if invalid_placements:
        raise SchemaError(
            "Saved study results place variables at the wrong day/sample level: "
            f"{invalid_placements}."
        )


def _select_simple_study_results(data: pd.DataFrame) -> pd.DataFrame:
    columns = [
        column
        for column in data.columns
        if (column[1] == _DAY_SAMPLE and column[2] in _SIMPLE_DAY_VARIABLES)
        or (column[1] != _DAY_SAMPLE and column[2] in _SIMPLE_SAMPLE_VARIABLES)
        or column[2] not in _SUPPORTED_RESULT_VARIABLES
    ]
    return data.loc[:, columns].copy()


def _infer_saved_variable(values: pd.Series) -> pd.Series:
    """Infer a laboratory or researcher-defined result variable from CSV text."""
    cleaned = values.astype("string").str.strip().replace("", pd.NA)
    non_missing = cleaned.dropna()
    if non_missing.empty:
        return pd.Series(pd.array(cleaned, dtype="string"), index=values.index)
    normalized = non_missing.str.casefold()
    if normalized.isin(["true", "false"]).all():
        parsed = cleaned.str.casefold().map({"true": True, "false": False})
        return pd.Series(pd.array(parsed, dtype="boolean"), index=values.index)
    numeric = pd.to_numeric(cleaned, errors="coerce")
    if numeric[cleaned.notna()].notna().all():
        return pd.Series(pd.array(numeric, dtype="Float64"), index=values.index)
    return pd.Series(pd.array(cleaned, dtype="string"), index=values.index)


def _parse_saved_timestamps(
    values: pd.Series,
    *,
    column: tuple[str, str, str],
    tz: str,
    require_midnight: bool,
) -> pd.Series:
    parsed = []
    for participant, value in values.items():
        if pd.isna(value) or not str(value).strip():
            parsed.append(pd.NaT)
            continue
        if _SAVED_TIMESTAMP.match(str(value).strip()) is None:
            raise SchemaError(
                "Invalid saved study-result timestamp: "
                f"participant={participant!r}, column={column!r}, value={value!r}."
            )
        try:
            timestamp = pd.Timestamp(str(value).strip())
            if timestamp.tzinfo is None:
                timestamp = timestamp.tz_localize(
                    tz,
                    ambiguous="raise",
                    nonexistent="raise",
                )
            else:
                timestamp = timestamp.tz_convert(tz)
        except (
            AmbiguousTimeError,
            NonExistentTimeError,
            TypeError,
            ValueError,
        ) as error:
            raise SchemaError(
                "Invalid saved study-result timestamp: "
                f"participant={participant!r}, column={column!r}, value={value!r}."
            ) from error
        if require_midnight and timestamp != timestamp.normalize():
            raise SchemaError(
                "Saved study-result dates must represent local midnight: "
                f"participant={participant!r}, column={column!r}, value={value!r}."
            )
        parsed.append(timestamp)
    try:
        array = pd.array(parsed, dtype=f"datetime64[ns, {tz}]")
    except (TypeError, ValueError) as error:
        raise ValueError(f"Invalid study timezone: {tz!r}.") from error
    return pd.Series(array, index=values.index, name=values.name)


def _parse_saved_integers(
    values: pd.Series, *, column: tuple[str, str, str]
) -> pd.Series:
    cleaned = values.replace("", pd.NA)
    numeric = pd.to_numeric(cleaned, errors="coerce")
    invalid = cleaned.notna() & (numeric.isna() | numeric.mod(1).fillna(0).ne(0))
    if invalid.any():
        participant = invalid.index[invalid][0]
        raise SchemaError(
            "Invalid saved study-result integer: "
            f"participant={participant!r}, column={column!r}, "
            f"value={values.loc[participant]!r}."
        )
    return pd.Series(
        pd.array(numeric, dtype="Int64"),
        index=values.index,
        name=values.name,
    )


def _parse_saved_floats(
    values: pd.Series, *, column: tuple[str, str, str]
) -> pd.Series:
    cleaned = values.replace("", pd.NA)
    numeric = pd.to_numeric(cleaned, errors="coerce")
    invalid = cleaned.notna() & numeric.isna()
    if invalid.any():
        participant = invalid.index[invalid][0]
        raise SchemaError(
            "Invalid saved study-result number: "
            f"participant={participant!r}, column={column!r}, "
            f"value={values.loc[participant]!r}."
        )
    return pd.Series(
        pd.array(numeric, dtype="Float64"),
        index=values.index,
        name=values.name,
    )


def _parse_saved_booleans(
    values: pd.Series, *, column: tuple[str, str, str]
) -> pd.Series:
    cleaned = values.astype("string").str.strip().str.casefold()
    parsed = cleaned.map({"true": True, "false": False, "": pd.NA})
    invalid = parsed.isna() & cleaned.ne("")
    if invalid.any():
        participant = invalid.index[invalid][0]
        raise SchemaError(
            "Invalid saved study-result boolean: "
            f"participant={participant!r}, column={column!r}, "
            f"value={values.loc[participant]!r}. Expected True or False."
        )
    return pd.Series(
        pd.array(parsed, dtype="boolean"),
        index=values.index,
        name=values.name,
    )


def _normalize_participant(
    source_row: dict,
    *,
    columns: dict[str, str],
    days: list[int],
    samples: dict[int, list[str]],
    tz: str,
) -> dict[tuple[str, str, str], object]:
    normalized: dict[tuple[str, str, str], object] = {}
    for day_number in days:
        day = f"D{day_number}"
        date = _parse_date(
            _get_value(source_row, columns, f"date_d{day_number}"),
            tz=tz,
        )
        normalized[(day, _DAY_SAMPLE, "date")] = date
        normalized[(day, _DAY_SAMPLE, "awakening_time")] = _combine_date_time(
            date,
            _get_value(source_row, columns, f"awakening_time_d{day_number}_app"),
            tz=tz,
        )
        normalized[(day, _DAY_SAMPLE, "awakening_type")] = _normalize_awakening_type(
            _get_value(source_row, columns, f"awakening_type_d{day_number}")
        )
        normalized[(day, _DAY_SAMPLE, "mismatch_summary")] = _get_value(
            source_row, columns, f"sample_mismatches_d{day_number}"
        )

        for sample in samples.get(day_number, []):
            normalized[(day, sample, "sampling_time")] = _combine_date_time(
                date,
                _get_value(
                    source_row,
                    columns,
                    f"sampling_time_d{day_number}_{sample}",
                ),
                tz=tz,
            )
            normalized[(day, sample, "barcode")] = _get_value(
                source_row, columns, f"sample_barcode_d{day_number}_{sample}"
            )
            normalized[(day, sample, "recorded_sample")] = _get_value(
                source_row, columns, f"sample_scanned_d{day_number}_{sample}"
            )
    return normalized


def _column_order(
    days: list[int], samples: dict[int, list[str]]
) -> list[tuple[str, str, str]]:
    columns: list[tuple[str, str, str]] = []
    for day_number in days:
        day = f"D{day_number}"
        columns.extend((day, _DAY_SAMPLE, variable) for variable in _DAY_VARIABLES)
        for sample in samples.get(day_number, []):
            columns.extend((day, sample, variable) for variable in _SAMPLE_VARIABLES)
    return columns


def _discover_layout(columns) -> tuple[list[int], dict[int, list[str]]]:
    days: list[int] = []
    samples: dict[int, list[str]] = {}
    for column in columns:
        if match := _DATE_COLUMN.fullmatch(str(column)):
            day = int(match.group("day"))
            if day not in days:
                days.append(day)
        if match := _SAMPLE_COLUMN.fullmatch(str(column)):
            day = int(match.group("day"))
            sample = match.group("sample")
            if sample.lower() == _DAY_SAMPLE:
                raise SchemaError(f"Sample label {_DAY_SAMPLE!r} is reserved.")
            samples.setdefault(day, [])
            if sample not in samples[day]:
                samples[day].append(sample)
    return sorted(days), {
        day: sorted(day_samples, key=_natural_key)
        for day, day_samples in samples.items()
    }


def _natural_key(value: str) -> list[tuple[int, object]]:
    parts = re.split(r"(\d+)", value)
    return [
        (0, int(part)) if part.isdigit() else (1, part.casefold()) for part in parts
    ]


def _set_string_dtypes(data: pd.DataFrame) -> pd.DataFrame:
    for column in data.columns:
        if column[-1] in {
            "awakening_type",
            "mismatch_summary",
            "barcode",
            "recorded_sample",
        }:
            data[column] = pd.array(data[column], dtype="string")
    return data


def _normalize_awakening_type(values):
    """Normalize former awakening-type labels to their provenance values."""
    if isinstance(values, pd.Series):
        normalized = values.astype("string").replace(
            {
                "self-report": "spontaneous_awakening",
                "manual": "manual_diary",
            }
        )
        return pd.array(normalized, dtype="string")
    if pd.isna(values):
        return pd.NA
    return {
        "self-report": "spontaneous_awakening",
        "manual": "manual_diary",
    }.get(values, values)


def _case_insensitive_columns(data: pd.DataFrame) -> dict[str, str]:
    lowered = [str(column).lower() for column in data.columns]
    if len(lowered) != len(set(lowered)):
        raise SchemaError("Study results contain columns that differ only by case.")
    return dict(zip(lowered, data.columns, strict=True))


def _required_column(columns: dict[str, str], name: str) -> str:
    try:
        return columns[name.lower()]
    except KeyError as exc:
        raise SchemaError(
            f"Study results are missing required column: {name!r}"
        ) from exc


def _get_value(source_row: dict, columns: dict[str, str], name: str) -> str | None:
    column = columns.get(name.lower())
    if column is None:
        return None
    return _clean_string(source_row[column])


def _clean_string(value) -> str | None:
    if value is None or pd.isna(value):
        return None
    value = str(value).strip()
    return value or None


def _parse_date(value: str | None, *, tz: str) -> pd.Timestamp:
    if value is None:
        return pd.NaT
    try:
        return pd.Timestamp(value).tz_localize(
            tz, ambiguous="raise", nonexistent="raise"
        )
    except (TypeError, ValueError) as exc:
        raise SchemaError(f"Invalid study date: {value!r}") from exc


def _combine_date_time(
    date: pd.Timestamp, value: str | None, *, tz: str
) -> pd.Timestamp:
    if pd.isna(date) or value is None:
        return pd.NaT
    try:
        midnight = pd.Timestamp(date.date())
        local = midnight + pd.to_timedelta(value)
        return local.tz_localize(tz, ambiguous="raise", nonexistent="raise")
    except (TypeError, ValueError) as exc:
        raise SchemaError(f"Invalid local time for timezone {tz!r}: {value!r}") from exc
