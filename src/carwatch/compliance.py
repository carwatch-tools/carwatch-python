"""Sampling-compliance rules for CARWatch study data."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from numbers import Real

import pandas as pd

__all__ = [
    "SamplingComplianceChecker",
    "drop_non_compliant_samples",
    "find_non_compliant_samples",
    "find_sampling_anomalies",
    "summarize_compliance",
]


@dataclass(frozen=True)
class SamplingComplianceChecker:
    """Configure and evaluate sampling-time compliance.

    CARWatch distinguishes awakening-relative samples from samples scheduled at
    fixed clock times. For the first relative sample, the observed interval is
    measured from awakening. Later relative samples are measured from the
    preceding relative sample. Fixed-time samples are compared directly with
    their scheduled local clock time.

    Parameters
    ----------
    awakening_delay_tolerance_min
        Maximum absolute deviation, in minutes, allowed for the first relative
        sample compared with awakening.
    sampling_delay_tolerance_min
        Maximum absolute deviation, in minutes, allowed for each later relative
        sample compared with its registered interval from the preceding sample.
    absolute_time_tolerance_min
        Maximum absolute deviation, in minutes, allowed for samples registered
        at a fixed clock time.
    check_absolute_times
        Whether fixed-time samples are checked against their registered clock
        times. When disabled, their presence is still required for day-level
        compliance, but their timing is not assessed.

    Notes
    -----
    Pass the checker to
    :func:`carwatch.logs.convert_raw_logs_to_study_manager_summary`. The
    converter supplies the reconstructed registration schedule and stores the
    resulting flags in the canonical summary. The sample and day extractors
    only reshape these stored results.

    A deviation exactly equal to its tolerance is compliant. Tolerances are
    symmetric: both early and late sampling can be non-compliant.

    """

    awakening_delay_tolerance_min: float = 5.0
    sampling_delay_tolerance_min: float = 5.0
    absolute_time_tolerance_min: float = 15.0
    check_absolute_times: bool = True

    def __post_init__(self) -> None:
        for name in (
            "awakening_delay_tolerance_min",
            "sampling_delay_tolerance_min",
            "absolute_time_tolerance_min",
        ):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, Real):
                raise TypeError(f"{name!r} must be a non-negative number.")
            if not math.isfinite(float(value)) or float(value) < 0:
                raise ValueError(f"{name!r} must be a finite, non-negative number.")
        if not isinstance(self.check_absolute_times, bool):
            raise TypeError("'check_absolute_times' must be a boolean.")

    def evaluate_samples(self, samples: pd.DataFrame) -> pd.DataFrame:
        """Evaluate a normalized table of expected sampling positions.

        This method is primarily used by the raw-log converter. Researchers
        normally configure a checker and pass it to the converter instead of
        constructing this intermediate table manually.

        Parameters
        ----------
        samples
            One row per expected sample. Required columns are ``participant``,
            ``day``, ``scheduled_sample``, ``sample_position``,
            ``sampling_time``, ``awakening_time``, ``schedule_type``,
            ``expected_interval_min``, and ``scheduled_sampling_time``.

        Returns
        -------
        pandas.DataFrame
            A copy containing the additional columns
        ``actual_interval_min``, ``time_deviation_min``, and
        ``sample_compliant``. ``sample_compliant`` is ``True`` for a compliant
        sample and ``False`` when the timing check fails or cannot determine
        compliance because required timing information is missing. It is
        missing only when timing was not checked by configuration.

        """
        required = {
            "participant",
            "day",
            "scheduled_sample",
            "sample_position",
            "sampling_time",
            "awakening_time",
            "schedule_type",
            "expected_interval_min",
            "scheduled_sampling_time",
        }
        missing = sorted(required.difference(samples.columns))
        if missing:
            raise ValueError(
                f"Sampling compliance input is missing required columns: {missing}."
            )
        result = samples.copy()
        result["actual_interval_min"] = pd.NA
        result["time_deviation_min"] = pd.NA
        result["sample_compliant"] = pd.array([pd.NA] * len(result), dtype="boolean")

        for _, group in result.groupby(["participant", "day"], sort=False):
            ordered = group.sort_values("sample_position", kind="stable")
            previous_relative_time = pd.NaT
            relative_number = 0
            for index, row in ordered.iterrows():
                sampling_time = row["sampling_time"]
                schedule_type = row["schedule_type"]
                is_first_relative = False
                if schedule_type == "relative":
                    relative_number += 1
                    is_first_relative = relative_number == 1
                if pd.isna(sampling_time):
                    if schedule_type == "relative":
                        previous_relative_time = pd.NaT
                    if schedule_type != "absolute" or self.check_absolute_times:
                        result.at[index, "sample_compliant"] = False
                    continue

                if schedule_type == "relative":
                    if is_first_relative:
                        reference_time = row["awakening_time"]
                        tolerance = float(self.awakening_delay_tolerance_min)
                    else:
                        reference_time = previous_relative_time
                        tolerance = float(self.sampling_delay_tolerance_min)
                    previous_relative_time = sampling_time
                    if pd.isna(reference_time):
                        result.at[index, "sample_compliant"] = False
                        continue
                    actual_interval = _minutes_between(sampling_time, reference_time)
                    deviation = actual_interval - float(row["expected_interval_min"])
                    compliant = abs(deviation) <= tolerance
                    result.at[index, "actual_interval_min"] = actual_interval
                    result.at[index, "time_deviation_min"] = deviation
                    result.at[index, "sample_compliant"] = compliant
                    continue

                if schedule_type != "absolute":
                    raise ValueError(
                        "Unsupported sampling schedule type: "
                        f"{schedule_type!r} for participant="
                        f"{row['participant']!r}, day={row['day']!r}, "
                        f"sample={row['scheduled_sample']!r}."
                    )
                if not self.check_absolute_times:
                    continue
                scheduled_time = row["scheduled_sampling_time"]
                if pd.isna(scheduled_time):
                    result.at[index, "sample_compliant"] = False
                    continue
                deviation = _minutes_between(sampling_time, scheduled_time)
                compliant = abs(deviation) <= float(self.absolute_time_tolerance_min)
                result.at[index, "time_deviation_min"] = deviation
                result.at[index, "sample_compliant"] = compliant

        result["actual_interval_min"] = pd.to_numeric(
            result["actual_interval_min"], errors="coerce"
        )
        result["time_deviation_min"] = pd.to_numeric(
            result["time_deviation_min"], errors="coerce"
        )
        result["sample_compliant"] = pd.array(
            result["sample_compliant"], dtype="boolean"
        )
        return result


def drop_non_compliant_samples(
    data: pd.DataFrame,
    *,
    drop_entire_day: bool = True,
    drop_unassessed: bool = False,
) -> pd.DataFrame:
    """Remove non-compliant samples or affected study days.

    Use this convenience function with canonical Study Results or the explicit
    long sample view from :func:`carwatch.logs.extract_sample_events_from_summary`.
    Wide inputs remain wide: dropped observations are represented by missing
    values, retaining their protocol positions and result schema. Long inputs
    retain the historical row-filtering behavior.

    Parameters
    ----------
    data
        Complete canonical wide Study Results or a long dataframe containing a
        ``sample_compliant`` column. ``simple=True`` display-only results are
        rejected; reload complete results before quality control.
    drop_entire_day
        Remove every sample from the same participant and study day when at
        least one sample is non-compliant. This is the default because a
        non-compliant sample can invalidate features calculated from the full
        daily response curve. Set to ``False`` to remove only the affected
        sample rows. Participant and day may be index levels or columns.
    drop_unassessed
        Also remove samples whose timing compliance was not checked. By
        default, only samples explicitly marked ``sample_compliant=False`` are
        removed. This retains fixed-time samples when their check was
        intentionally disabled.

    Returns
    -------
    pandas.DataFrame
        A copy in the same representation as ``data``. For wide results,
        sample-only removal clears observed and laboratory fields but keeps
        registered schedule fields; day removal clears all fields for the day.

    Raises
    ------
    TypeError
        If ``data`` is not a dataframe or an option is not boolean.
    ValueError
        If ``sample_compliant`` is missing, duplicated, or contains values that
        cannot be interpreted as boolean compliance flags. Day-level removal
        additionally requires non-missing ``participant`` and ``day`` fields.

    Examples
    --------
    Filter extracted CARWatch samples:

    >>> analysis_results = cw.compliance.drop_non_compliant_samples(study_results)

    Remove only individual non-compliant samples:

    >>> analysis_results = cw.compliance.drop_non_compliant_samples(
    ...     study_results,
    ...     drop_entire_day=False,
    ... )

    Remove affected curves from merged laboratory data before feature
    calculation:

    >>> merged = cw.merge.merge_saliva(study_results, cortisol, match_on="position")
    >>> merged = cw.compliance.drop_non_compliant_samples(merged)

    """
    if not isinstance(data, pd.DataFrame):
        raise TypeError("'data' must be a pandas DataFrame.")
    if not isinstance(drop_entire_day, bool):
        raise TypeError("'drop_entire_day' must be a boolean.")
    if not isinstance(drop_unassessed, bool):
        raise TypeError("'drop_unassessed' must be a boolean.")
    wide_input = isinstance(data.columns, pd.MultiIndex)
    original = data
    data = _as_sample_dataframe(data)
    if "sample_compliant" not in data:
        raise ValueError(
            "Sample dataframe requires a 'sample_compliant' column. Run raw-log "
            "conversion with 'check_compliance=True' first."
        )
    if data.columns.duplicated().any():
        duplicates = data.columns[data.columns.duplicated()].unique().tolist()
        raise ValueError(f"Sample dataframe contains duplicate columns: {duplicates}.")
    flags = _as_boolean_flags(data["sample_compliant"], "sample_compliant")
    remove = flags.eq(False).fillna(drop_unassessed)
    if drop_entire_day:
        participant = _get_field_values(data, "participant")
        day = _get_field_values(data, "day")
        groups = pd.DataFrame(
            {
                "participant": participant,
                "day": day,
            }
        )
        if groups.isna().any(axis=None):
            raise ValueError(
                "Day-level removal requires non-missing 'participant' and 'day' values."
            )
        if remove.any():
            group_index = pd.MultiIndex.from_frame(groups)
            affected_groups = group_index[remove.to_numpy()]
            remove = pd.Series(
                group_index.isin(affected_groups),
                index=data.index,
                dtype=bool,
            )
    if not wide_input:
        return data.loc[~remove].copy()
    return _clear_removed_wide_samples(
        original,
        data.loc[remove],
        drop_entire_day=drop_entire_day,
    )


def find_sampling_anomalies(data: pd.DataFrame) -> pd.DataFrame:
    """Return scans whose sample or expected protocol day does not match.

    This is an inspection helper for canonical Study Results or the long
    sample table returned by :func:`carwatch.logs.extract_sample_events_from_summary`.
    It identifies scheduled/recorded tube mismatches and inconsistencies between
    ``day_expected`` and ``day_scanned``. It does not change sample assignments
    or timing data.

    Parameters
    ----------
    data
        Canonical Study Results or a long CARWatch sample dataframe containing
        ``sample_mismatch``, ``day_expected``, and ``day_scanned``. These
        fields are retained in the full study-results representation; load it
        with ``simple=False`` when they are needed for this audit.

    Returns
    -------
    pandas.DataFrame
        A copy containing only anomalous sample rows. The additional boolean
        ``day_mismatch`` column marks rows where both reported day values are
        present but differ. Existing ``sample_mismatch`` marks tube mismatches.

    Raises
    ------
    TypeError
        If ``data`` is not a dataframe.
    ValueError
        If required fields are missing or ``sample_mismatch`` is not boolean.

    Examples
    --------
    >>> samples = cw.logs.extract_sample_events_from_summary(study_results)
    >>> anomalies = cw.compliance.find_sampling_anomalies(samples)

    """
    data = _as_sample_dataframe(data)
    _validate_long_sample_dataframe(data, "find_sampling_anomalies")
    required = {"sample_mismatch", "day_expected", "day_scanned"}
    missing = sorted(required.difference(data.columns))
    if missing:
        raise ValueError(
            "Sample dataframe is missing fields required to identify sampling "
            f"anomalies: {missing}. Load full study results with simple=False."
        )

    sample_mismatch = _as_boolean_flags(data["sample_mismatch"], "sample_mismatch")
    expected_day = data["day_expected"].astype("string")
    scanned_day = data["day_scanned"].astype("string")
    day_mismatch = (
        expected_day.notna()
        & scanned_day.notna()
        & expected_day.ne(scanned_day).fillna(False)
    ).astype("boolean")
    anomalous = sample_mismatch.fillna(False) | day_mismatch.fillna(False)
    result = data.loc[anomalous].copy()
    result["day_mismatch"] = day_mismatch.loc[anomalous].to_numpy()
    return result


def find_non_compliant_samples(data: pd.DataFrame) -> pd.DataFrame:
    """Return samples marked non-compliant by the timing check.

    This inspection helper complements :func:`drop_non_compliant_samples`.
    It retains the full long sample table schema and does not remove any data.
    Samples whose timing was not checked are not included; use
    :func:`summarize_compliance` to count them separately.

    Parameters
    ----------
    data
        Canonical Study Results or a long CARWatch sample dataframe containing
        ``sample_compliant``.

    Returns
    -------
    pandas.DataFrame
        A copy containing only rows with ``sample_compliant=False``.

    Raises
    ------
    TypeError
        If ``data`` is not a dataframe.
    ValueError
        If ``sample_compliant`` is missing or its values are not boolean.

    Examples
    --------
    >>> samples = cw.logs.extract_sample_events_from_summary(study_results)
    >>> non_compliant = cw.compliance.find_non_compliant_samples(samples)

    """
    data = _as_sample_dataframe(data)
    _validate_long_sample_dataframe(data, "find_non_compliant_samples")
    if "sample_compliant" not in data:
        raise ValueError("Sample dataframe requires a 'sample_compliant' column.")
    compliant = _as_boolean_flags(data["sample_compliant"], "sample_compliant")
    return data.loc[compliant.eq(False).fillna(False)].copy()


def summarize_compliance(
    data: pd.DataFrame,
    *,
    group_by: str | Sequence[str] | None = ("sample_position",),
) -> pd.DataFrame:
    """Summarize sampling compliance for quality control and reporting.

    Use this function with canonical Study Results, the long sample table
    returned by :func:`carwatch.logs.extract_sample_events_from_summary`, or
    :func:`carwatch.merge_saliva`. It counts checked compliant and
    non-compliant samples separately from samples whose timing was not
    checked. The resulting table is also the basis of
    :func:`carwatch.plotting.plot_compliance_overview`.

    Parameters
    ----------
    data
        Canonical Study Results or a long CARWatch sample dataframe containing
        ``sample_compliant``. Missing compliance values represent samples whose
        timing was not checked.
    group_by
        Column or index-level name(s) used to group the summary. The default
        creates one row per registered ``sample_position``. Set to ``"day"``
        for a day-level overview, provide multiple names such as
        ``["day", "sample_position"]``, or set to ``None`` for one cohort
        total. Fields may be normal columns or named index levels.

    Returns
    -------
    pandas.DataFrame
        One row per requested group, with ``total_samples``,
        ``assessed_samples``, ``compliant_samples``,
        ``non_compliant_samples``, ``unassessed_samples``,
        ``missing_sampling_time``, and ``compliance_rate``. The rate is the
        proportion compliant among checked samples and is missing when no
        sample in a group was checked.

    Raises
    ------
    TypeError
        If ``data`` is not a dataframe or ``group_by`` is invalid.
    ValueError
        If compliance columns or requested grouping fields are missing or
        contain invalid boolean values.

    """
    if not isinstance(data, pd.DataFrame):
        raise TypeError("'data' must be a pandas DataFrame.")
    data = _as_sample_dataframe(data)
    if "sample_compliant" not in data:
        raise ValueError("Sample dataframe requires a 'sample_compliant' column.")
    groups = _normalize_group_by(group_by)
    frame = pd.DataFrame(index=range(len(data)))
    for field in groups:
        frame[field] = _get_field_values(data, field).to_numpy()

    compliant = _as_boolean_flags(data["sample_compliant"], "sample_compliant")
    assessed = compliant.notna().to_numpy(dtype=bool)
    compliant_values = compliant.eq(True).fillna(False).to_numpy(dtype=bool)
    non_compliant_values = compliant.eq(False).fillna(False).to_numpy(dtype=bool)
    frame["assessed_samples"] = assessed
    frame["unassessed_samples"] = ~frame["assessed_samples"]
    frame["compliant_samples"] = assessed & compliant_values
    frame["non_compliant_samples"] = assessed & non_compliant_values
    if "sampling_time" in data:
        frame["missing_sampling_time"] = pd.isna(data["sampling_time"]).to_numpy()
    else:
        frame["missing_sampling_time"] = False

    metric_columns = [
        "assessed_samples",
        "compliant_samples",
        "non_compliant_samples",
        "unassessed_samples",
        "missing_sampling_time",
    ]
    if groups:
        grouped = frame.groupby(groups, sort=True, dropna=False)
        result = grouped[metric_columns].sum().astype(int)
        result.insert(0, "total_samples", grouped.size().astype(int))
    else:
        result = pd.DataFrame(
            {
                "total_samples": [len(frame)],
                **{column: [int(frame[column].sum())] for column in metric_columns},
            },
            index=pd.Index(["all_samples"], name="group"),
        )
    result["compliance_rate"] = result["compliant_samples"].div(
        result["assessed_samples"].replace(0, pd.NA)
    )
    return result


def _normalize_group_by(group_by: str | Sequence[str] | None) -> list[str]:
    if group_by is None:
        return []
    if isinstance(group_by, str):
        groups = [group_by]
    elif isinstance(group_by, Sequence):
        groups = list(group_by)
    else:
        raise TypeError("'group_by' must be a string, sequence of strings, or None.")
    if not groups or any(not isinstance(field, str) or not field for field in groups):
        raise ValueError("'group_by' must contain one or more non-empty strings.")
    if len(set(groups)) != len(groups):
        raise ValueError("'group_by' must not contain duplicate fields.")
    return groups


def _get_field_values(data: pd.DataFrame, field: str) -> pd.Series:
    in_columns = field in data.columns
    in_index = field in data.index.names
    if in_columns and in_index:
        column_values = pd.Series(data[field].array)
        index_values = pd.Series(data.index.get_level_values(field))
        if not column_values.equals(index_values):
            raise ValueError(
                f"Ambiguous {field!r}: column and index level contain different values."
            )
        return column_values
    if in_columns:
        return pd.Series(data[field].array)
    if in_index:
        return pd.Series(data.index.get_level_values(field))
    raise ValueError(
        "Day-level removal requires 'participant' and 'day' as columns or "
        f"named index levels; {field!r} is missing. Set "
        "'drop_entire_day=False' to remove individual sample rows."
    )


def _validate_long_sample_dataframe(data: pd.DataFrame, function_name: str) -> None:
    if not isinstance(data, pd.DataFrame):
        raise TypeError("'data' must be a pandas DataFrame.")
    if isinstance(data.columns, pd.MultiIndex):
        raise ValueError(
            f"'{function_name}' expects a long sample dataframe. First use "
            "'extract_sample_events_from_summary' or 'merge_saliva'."
        )
    if data.columns.duplicated().any():
        duplicates = data.columns[data.columns.duplicated()].unique().tolist()
        raise ValueError(f"Sample dataframe contains duplicate columns: {duplicates}.")


def _as_sample_dataframe(data: pd.DataFrame) -> pd.DataFrame:
    """Return canonical Study Results as the standard long sample view."""
    if not isinstance(data, pd.DataFrame):
        raise TypeError("'data' must be a pandas DataFrame.")
    if not isinstance(data.columns, pd.MultiIndex):
        return data
    from carwatch.logs import extract_sample_events_from_summary

    return extract_sample_events_from_summary(data)


def _clear_removed_wide_samples(
    results: pd.DataFrame,
    removed: pd.DataFrame,
    *,
    drop_entire_day: bool,
) -> pd.DataFrame:
    """Represent compliance filtering as missing observations in wide results."""
    result = results.copy()
    if removed.empty:
        return result
    removed_index = removed.reset_index()[["participant", "day", "scheduled_sample"]]
    if drop_entire_day:
        for participant, day in (
            removed_index[["participant", "day"]]
            .drop_duplicates()
            .itertuples(index=False)
        ):
            columns = [column for column in result.columns if column[0] == day]
            _clear_wide_values(result, participant, columns)
        return result

    schedule_variables = {
        "sample_position",
        "schedule_type",
        "expected_interval_min",
        "scheduled_sampling_time",
    }
    for participant, day, sample in removed_index.itertuples(index=False):
        columns = [
            column
            for column in result.columns
            if column[0] == day
            and column[1] == sample
            and column[2] not in schedule_variables
        ]
        _clear_wide_values(result, participant, columns)
    return result


def _clear_wide_values(
    result: pd.DataFrame,
    participant: object,
    columns: list[tuple],
) -> None:
    for column in columns:
        if pd.api.types.is_bool_dtype(result[column]):
            result[column] = result[column].astype("boolean")
        result.at[participant, column] = pd.NA


def _as_boolean_flags(values: pd.Series, column: str) -> pd.Series:
    try:
        return values.astype("boolean")
    except (TypeError, ValueError) as error:
        invalid = values.loc[
            ~values.map(lambda value: value is True or value is False or pd.isna(value))
        ]
        examples = invalid.astype(str).drop_duplicates().tolist()[:5]
        raise ValueError(
            f"{column!r} must contain only True, False, or missing values; "
            f"found {examples!r}."
        ) from error


def _minutes_between(later, earlier) -> float:
    return float((pd.Timestamp(later) - pd.Timestamp(earlier)).total_seconds() / 60)
