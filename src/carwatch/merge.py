"""Merge saliva measurements with CARWatch study results."""

from __future__ import annotations

import warnings
from typing import Literal

import pandas as pd
from pandas.api.types import is_numeric_dtype

import carwatch.exceptions as exceptions
import carwatch.logs as logs

_SUMMARY_INDEX = ["participant", "day", "scheduled_sample"]
_SALIVA_INDEX = ["participant", "sample"]
_POSITIONAL_SALIVA_INDEX = ["participant", "day", "sample_position"]
_MISSING_CARWATCH_DATA_OPTIONS = {"ignore", "raise"}
_MATCH_OPTIONS = {"sample", "position"}
_PROVENANCE_COLUMNS = {
    "lab_value_available",
    "mismatch_corrected",
    "recorded_sample_in_schedule",
    "sampling_event_recorded",
}
_MERGE_HELPER_COLUMNS = {
    "_event_row",
    "_match_position",
    "_match_sample",
    "_matched_position",
    "_matched_sample",
    "_merge_source",
    "_recorded_position",
}


def merge_saliva(
    study_results: pd.DataFrame,
    saliva: pd.DataFrame,
    *,
    correct_swaps: bool = True,
    match_on: Literal["sample", "position"] = "sample",
    missing_carwatch_data: Literal["ignore", "raise"] = "ignore",
) -> pd.DataFrame:
    """Add laboratory measurements to canonical wide CARWatch Study Results.

    By default, laboratory samples are matched to ``recorded_sample`` from the
    app. This assigns accidentally swapped tubes to the sampling position at
    which they were actually collected. If no app record exists,
    ``scheduled_sample`` is used as a fallback.

    Parameters
    ----------
    study_results
        Complete canonical wide Study Results returned by the raw-log converter
        or :func:`carwatch.io.load_study_results` with ``simple=False``.
        Results already containing laboratory variables may be supplied to add
        another measurement. Existing variable names are never overwritten.
    saliva
        Measurements indexed by ``participant`` and physical ``sample`` IDs,
        or by ``participant``, ``day``, and ``sample_position`` when
        ``match_on="position"``. These required levels may appear in any index
        order. Additional index levels are retained as ordinary columns in the
        merged result, but do not widen the merge key; the required levels must
        therefore remain unique. Numeric measurement columns are stored at the
        matching sample position. Additional index levels that are constant
        within every participant-day become day-level variables; otherwise
        they become sample-level variables.
    correct_swaps
        Match laboratory tubes using ``recorded_sample``. Set to ``False`` to
        merge measurements by ``scheduled_sample`` instead.
    match_on
        Match laboratory values by physical sample ID or by the sample's
        one-based position in the active registration metadata.
    missing_carwatch_data
        How to handle laboratory values without a recorded CARWatch sampling
        event: ``"ignore"`` or ``"raise"``. Missing sampling times must be
        resolved during raw-log conversion before laboratory data are merged.

    Returns
    -------
    pandas.DataFrame
        Canonical wide Study Results, indexed by ``participant`` with column
        levels ``day``, ``sample``, and ``variable``. This is the same format
        as the conversion output and can be passed directly to plotting,
        quality-control, feature, save, and a subsequent saliva merge.

    """
    _validate_options(correct_swaps, match_on, missing_carwatch_data)
    # Validate the complete canonical representation before inspecting
    # laboratory columns, so malformed or display-only results fail clearly.
    logs.extract_sample_events_from_summary(study_results)
    laboratory, measurement_columns, metadata_columns = _normalize_saliva(
        saliva, match_on=match_on
    )
    _validate_new_variable_names(study_results, measurement_columns, metadata_columns)
    merged = _merge_saliva_events(
        study_results,
        laboratory,
        measurement_columns=measurement_columns,
        metadata_columns=metadata_columns,
        correct_swaps=correct_swaps,
        match_on=match_on,
        missing_carwatch_data=missing_carwatch_data,
    )
    return _merge_events_into_summary(
        study_results,
        merged,
        added_variables=[
            *measurement_columns,
            *metadata_columns,
            "lab_value_available",
            "mismatch_corrected",
            "recorded_sample_in_schedule",
        ],
    )


def _merge_saliva_events(
    study_results: pd.DataFrame,
    laboratory: pd.DataFrame,
    *,
    measurement_columns: list[str],
    metadata_columns: list[str],
    correct_swaps: bool,
    match_on: str,
    missing_carwatch_data: str,
) -> pd.DataFrame:

    sample_events = logs.extract_sample_events_from_summary(study_results)
    events = _normalize_sample_events(sample_events)
    _validate_output_columns(events, measurement_columns, metadata_columns)

    events["_event_row"] = range(len(events))
    if match_on == "sample":
        recorded = _clean_identifier(events["recorded_sample"])
        if correct_swaps:
            events["_match_sample"] = recorded.fillna(events["scheduled_sample"])
        else:
            events["_match_sample"] = events["scheduled_sample"]

        _validate_event_matches(events, match_on=match_on)
        laboratory = laboratory.rename(columns={"sample": "_matched_sample"})
        merged = events.merge(
            laboratory,
            how="outer",
            left_on=["participant", "_match_sample"],
            right_on=["participant", "_matched_sample"],
            sort=False,
            validate="one_to_one",
            indicator="_merge_source",
        ).sort_values("_event_row", kind="stable", na_position="last")
        matched_value = merged["_matched_sample"]
        matched_helper = "_matched_sample"
    else:
        events = _add_recorded_positions(events)
        if correct_swaps:
            events["_match_position"] = events["_recorded_position"].fillna(
                events["sample_position"]
            )
        else:
            events["_match_position"] = events["sample_position"]
        _validate_event_matches(events, match_on=match_on)
        laboratory = laboratory.rename(columns={"sample_position": "_matched_position"})
        merged = events.merge(
            laboratory,
            how="outer",
            left_on=["participant", "day", "_match_position"],
            right_on=["participant", "day", "_matched_position"],
            sort=False,
            validate="one_to_one",
            indicator="_merge_source",
        ).sort_values("_event_row", kind="stable", na_position="last")
        matched_value = merged["_matched_position"]
        matched_helper = "_matched_position"

    merged["scheduled_sample"] = _clean_identifier(merged["scheduled_sample"])
    if match_on == "sample":
        merged["scheduled_sample"] = merged["scheduled_sample"].fillna(matched_value)
    merged["sampling_event_recorded"] = (
        merged["sampling_event_recorded"].astype("boolean").fillna(False).astype(bool)
    )
    merged["lab_value_available"] = merged[measurement_columns].notna().all(axis=1)

    matched = merged["_merge_source"].eq("both")
    if correct_swaps:
        if match_on == "sample":
            corrected = matched & merged["scheduled_sample"].ne(matched_value)
        else:
            corrected = matched & merged["sample_position"].ne(matched_value)
        merged["mismatch_corrected"] = corrected.fillna(False).astype(bool)
    else:
        merged["mismatch_corrected"] = False

    merged = _handle_missing_carwatch_data(
        merged,
        mode=missing_carwatch_data,
    )

    helper_columns = [
        "_event_row",
        "_merge_source",
        matched_helper,
    ]
    helper_columns.extend(
        ["_match_sample"]
        if match_on == "sample"
        else ["_match_position", "_recorded_position"]
    )
    return merged.drop(columns=helper_columns).set_index(_SUMMARY_INDEX)


def _validate_new_variable_names(
    study_results: pd.DataFrame,
    measurements: list[str],
    metadata: list[str],
) -> None:
    existing = set(map(str, study_results.columns.get_level_values("variable")))
    conflicts = sorted(existing.intersection([*measurements, *metadata]))
    if conflicts:
        raise exceptions.MergeError(
            "Study Results already contain laboratory or metadata variables: "
            f"{conflicts}. Use distinct variable names rather than overwriting results."
        )


def _merge_events_into_summary(
    study_results: pd.DataFrame,
    merged: pd.DataFrame,
    *,
    added_variables: list[str],
) -> pd.DataFrame:
    """Place merged long fields back into the canonical wide result schema."""
    events = merged.reset_index()
    missing_context = (
        events[["participant", "day", "scheduled_sample"]].isna().any(axis=1)
    )
    if missing_context.any():
        values = events.loc[
            missing_context, ["participant", "day", "scheduled_sample"]
        ].to_dict(orient="records")
        raise exceptions.MergeError(
            "Laboratory data cannot be represented in Study Results because no "
            f"CARWatch protocol position exists: {values}."
        )

    result = study_results.copy()
    result.attrs["carwatch_display_only"] = False
    available = [
        variable for variable in dict.fromkeys(added_variables) if variable in events
    ]
    for variable in available:
        if (
            variable in {"recorded_sample_in_schedule"}
            and events[variable].isna().all()
        ):
            continue
        if _is_day_metadata(events, variable):
            _add_day_variable(result, events, variable)
        else:
            _add_sample_variable(result, events, variable)
    result.columns = pd.MultiIndex.from_tuples(
        result.columns, names=study_results.columns.names
    )
    return result


def _is_day_metadata(events: pd.DataFrame, variable: str) -> bool:
    """Classify a merge field globally, so a variable has one stable level."""
    if variable in {
        "lab_value_available",
        "mismatch_corrected",
        "recorded_sample_in_schedule",
    }:
        return False
    values = events[["participant", "day", variable]].dropna(subset=[variable])
    if values.empty:
        return False
    counts = values.groupby(["participant", "day"], sort=False)[variable].nunique(
        dropna=True
    )
    return bool(counts.le(1).all())


def _add_day_variable(
    result: pd.DataFrame, events: pd.DataFrame, variable: str
) -> None:
    values = (
        events[["participant", "day", variable]]
        .groupby(["participant", "day"], as_index=False, sort=False)[variable]
        .first()
    )
    for day in values["day"].drop_duplicates():
        result[(day, "day", variable)] = pd.NA
    for row in values.to_dict(orient="records"):
        result.at[row["participant"], (row["day"], "day", variable)] = row[variable]


def _add_sample_variable(
    result: pd.DataFrame, events: pd.DataFrame, variable: str
) -> None:
    for day, sample in (
        events[["day", "scheduled_sample"]].drop_duplicates().itertuples(index=False)
    ):
        result[(day, sample, variable)] = pd.NA
    for row in events.to_dict(orient="records"):
        result.at[
            row["participant"],
            (row["day"], row["scheduled_sample"], variable),
        ] = row[variable]


def _validate_options(
    correct_swaps: bool,
    match_on: str,
    missing_carwatch_data: str,
) -> None:
    if not isinstance(correct_swaps, bool):
        raise TypeError("'correct_swaps' must be a boolean.")
    if not isinstance(match_on, str) or match_on not in _MATCH_OPTIONS:
        raise ValueError(
            f"'match_on' must be one of {sorted(_MATCH_OPTIONS)}, got {match_on!r}."
        )
    if (
        not isinstance(missing_carwatch_data, str)
        or missing_carwatch_data not in _MISSING_CARWATCH_DATA_OPTIONS
    ):
        raise ValueError(
            "'missing_carwatch_data' must be one of "
            f"{sorted(_MISSING_CARWATCH_DATA_OPTIONS)}, got {missing_carwatch_data!r}."
        )


def _handle_missing_carwatch_data(
    merged: pd.DataFrame,
    *,
    mode: str,
) -> pd.DataFrame:
    missing_event_with_value = (
        ~merged["sampling_event_recorded"] & merged["lab_value_available"]
    )
    if mode == "ignore":
        return merged
    if missing_event_with_value.any():
        positions = _sampling_positions(merged.loc[missing_event_with_value])
        raise exceptions.MergeError(
            f"CARWatch sampling events are missing for laboratory samples: {positions}"
        )
    return merged


def _sampling_positions(data: pd.DataFrame) -> list[dict]:
    return data[_SUMMARY_INDEX].to_dict(orient="records")


def _normalize_sample_events(sample_events: pd.DataFrame) -> pd.DataFrame:
    if not isinstance(sample_events, pd.DataFrame):
        raise TypeError("'sample_events' must be a pandas DataFrame.")
    if sample_events.empty:
        raise exceptions.SchemaError("Sample events must not be empty.")
    if list(sample_events.index.names) != _SUMMARY_INDEX:
        raise exceptions.SchemaError(
            "Sample events must come from a Study Manager summary extractor."
        )

    events = sample_events.reset_index().copy()
    missing = {"recorded_sample", "sampling_event_recorded"}.difference(events.columns)
    if missing:
        raise exceptions.SchemaError(
            f"Sample events are missing required columns: {sorted(missing)}"
        )
    try:
        events["sampling_event_recorded"] = events["sampling_event_recorded"].astype(
            "boolean"
        )
    except (TypeError, ValueError) as error:
        raise exceptions.SchemaError(
            "Column 'sampling_event_recorded' must contain boolean values."
        ) from error
    if events["sampling_event_recorded"].isna().any():
        raise exceptions.SchemaError(
            "Column 'sampling_event_recorded' contains missing values."
        )
    for column in ["participant", "day", "scheduled_sample"]:
        events[column] = _clean_identifier(events[column])
        if events[column].isna().any():
            raise exceptions.SchemaError(
                f"Sample event index column {column!r} contains missing values."
            )
    if events.duplicated(_SUMMARY_INDEX).any():
        duplicates = events.loc[
            events.duplicated(_SUMMARY_INDEX, keep=False), _SUMMARY_INDEX
        ]
        raise exceptions.SchemaError(
            "Sample events contain duplicate sampling positions: "
            f"{duplicates.drop_duplicates().to_dict(orient='records')}"
        )
    return events


def _add_recorded_positions(events: pd.DataFrame) -> pd.DataFrame:
    if "sample_position" not in events:
        raise exceptions.SchemaError(
            "Positional saliva matching requires 'sample_position' in the "
            "Study Manager sample events."
        )
    positions = events[
        ["participant", "day", "scheduled_sample", "sample_position"]
    ].rename(
        columns={
            "scheduled_sample": "_recorded_sample",
            "sample_position": "_recorded_position",
        }
    )
    recorded = events.copy()
    recorded["_recorded_sample"] = _clean_identifier(recorded["recorded_sample"])
    recorded = recorded.merge(
        positions,
        how="left",
        on=["participant", "day", "_recorded_sample"],
        validate="many_to_one",
    )
    unknown = (
        recorded["_recorded_sample"].notna() & recorded["_recorded_position"].isna()
    )
    recorded["recorded_sample_in_schedule"] = ~unknown
    if unknown.any():
        values = recorded.loc[
            unknown, ["participant", "day", "_recorded_sample"]
        ].to_dict(orient="records")
        warnings.warn(
            "Recorded saliva samples are absent from their registration schedule: "
            f"{values}. Positional matching falls back to the scheduled position.",
            UserWarning,
            stacklevel=3,
        )
    return recorded.drop(columns="_recorded_sample")


def _normalize_saliva(
    saliva: pd.DataFrame,
    *,
    match_on: str,
) -> tuple[pd.DataFrame, list[str], list[str]]:
    if not isinstance(saliva, pd.DataFrame):
        raise TypeError("'saliva' must be a pandas DataFrame.")
    expected_index = _SALIVA_INDEX if match_on == "sample" else _POSITIONAL_SALIVA_INDEX
    index_names = list(saliva.index.names)
    if any(name is None for name in index_names) or len(index_names) != len(
        set(index_names)
    ):
        raise exceptions.SchemaError(
            f"Saliva data require unique, named index levels; got {index_names}."
        )
    missing_index = [level for level in expected_index if level not in set(index_names)]
    if missing_index:
        raise exceptions.SchemaError(
            f"Saliva data require at least index levels {expected_index}; "
            f"missing {missing_index} from {index_names}."
        )
    if saliva.empty:
        raise exceptions.SchemaError("Saliva data must not be empty.")
    measurement_columns = saliva.columns.tolist()
    if not measurement_columns:
        raise exceptions.SchemaError("Saliva data do not contain a measurement column.")
    non_numeric = [
        column for column in measurement_columns if not is_numeric_dtype(saliva[column])
    ]
    if non_numeric:
        raise exceptions.SchemaError(
            f"Saliva measurement columns must be numeric: {non_numeric}"
        )
    metadata_columns = [level for level in index_names if level not in expected_index]
    duplicate_names = sorted(set(metadata_columns).intersection(measurement_columns))
    if duplicate_names:
        raise exceptions.SchemaError(
            "Additional saliva index levels conflict with measurement columns: "
            f"{duplicate_names}."
        )

    laboratory = saliva.reset_index().copy()
    for column in expected_index:
        if column == "sample_position":
            continue
        laboratory[column] = _clean_identifier(laboratory[column])
        if laboratory[column].isna().any():
            raise exceptions.SchemaError(
                f"Saliva index level {column!r} contains missing values."
            )
    if match_on == "position":
        numeric_position = pd.to_numeric(laboratory["sample_position"], errors="coerce")
        invalid_position = (
            numeric_position.isna()
            | numeric_position.lt(1)
            | numeric_position.mod(1).ne(0)
        )
        if invalid_position.any():
            values = laboratory.loc[invalid_position, "sample_position"].tolist()
            raise exceptions.SchemaError(
                f"Saliva sample positions must be positive integers: {values}"
            )
        laboratory["sample_position"] = numeric_position.astype(int)
    if laboratory.duplicated(expected_index).any():
        duplicates = (
            laboratory.loc[
                laboratory.duplicated(expected_index, keep=False),
                [*expected_index, *metadata_columns],
            ]
            .sort_values(expected_index, kind="stable")
            .to_dict(orient="records")
        )
        raise exceptions.SchemaError(
            "Saliva data contain duplicate required merge keys "
            f"{expected_index}; additional index levels do not disambiguate "
            f"the merge: {duplicates}."
        )
    return laboratory, measurement_columns, metadata_columns


def _validate_output_columns(
    events: pd.DataFrame,
    measurements: list[str],
    metadata: list[str],
) -> None:
    output_columns = (
        set(events.columns).union(_PROVENANCE_COLUMNS).union(_MERGE_HELPER_COLUMNS)
    )
    conflicts = set(measurements).intersection(output_columns)
    if conflicts:
        raise exceptions.SchemaError(
            f"Saliva measurement columns conflict with merge output: {sorted(conflicts)}"
        )
    metadata_conflicts = set(metadata).intersection(output_columns)
    if metadata_conflicts:
        raise exceptions.SchemaError(
            "Additional saliva index levels conflict with merge output: "
            f"{sorted(metadata_conflicts)}"
        )


def _validate_event_matches(events: pd.DataFrame, *, match_on: str) -> None:
    match_columns = (
        ["participant", "_match_sample"]
        if match_on == "sample"
        else ["participant", "day", "_match_position"]
    )
    duplicates = events.duplicated(match_columns, keep=False)
    if duplicates.any():
        values = events.loc[duplicates, match_columns].drop_duplicates()
        raise exceptions.MergeError(
            "Multiple sample events refer to the same physical saliva tube: "
            f"{values.to_dict(orient='records')}"
        )


def _clean_identifier(data: pd.Series) -> pd.Series:
    return data.astype("string").str.strip().replace("", pd.NA)
