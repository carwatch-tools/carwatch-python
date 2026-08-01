"""Compute established features from longitudinal saliva measurements."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import integrate, stats

from carwatch.exceptions import SchemaError


@dataclass(frozen=True)
class _PreparedData:
    values: pd.DataFrame
    times: pd.DataFrame | None
    absolute_times: pd.DataFrame | None
    sample_labels: list
    all_sample_labels: list


def max_value(
    data: pd.DataFrame,
    saliva_type: str | Sequence[str] = "cortisol",
    remove_s0: bool = False,
) -> pd.DataFrame | dict[str, pd.DataFrame]:
    """Compute the maximum measured value for each sampling series."""
    if not isinstance(saliva_type, str):
        return {
            current: max_value(data, saliva_type=current, remove_s0=remove_s0)
            for current in saliva_type
        }
    prepared = _prepare_data(data, saliva_type=saliva_type, remove_s0=remove_s0)
    return _max_value_prepared(prepared, saliva_type=saliva_type)


def initial_value(
    data: pd.DataFrame,
    saliva_type: str | Sequence[str] = "cortisol",
    remove_s0: bool = False,
) -> pd.DataFrame | dict[str, pd.DataFrame]:
    """Return the first measured value for each sampling series."""
    if not isinstance(saliva_type, str):
        return {
            current: initial_value(data, saliva_type=current, remove_s0=remove_s0)
            for current in saliva_type
        }
    prepared = _prepare_data(data, saliva_type=saliva_type, remove_s0=remove_s0)
    return _initial_value_prepared(prepared, saliva_type=saliva_type)


def max_increase(
    data: pd.DataFrame,
    saliva_type: str | Sequence[str] = "cortisol",
    remove_s0: bool = False,
    percent: bool = False,
) -> pd.DataFrame | dict[str, pd.DataFrame]:
    """Compute the maximum increase from the first measured sample."""
    if not isinstance(saliva_type, str):
        return {
            current: max_increase(
                data,
                saliva_type=current,
                remove_s0=remove_s0,
                percent=percent,
            )
            for current in saliva_type
        }
    prepared = _prepare_data(data, saliva_type=saliva_type, remove_s0=remove_s0)
    return _max_increase_prepared(
        prepared,
        saliva_type=saliva_type,
        percent=percent,
    )


def auc(
    data: pd.DataFrame,
    saliva_type: str | Sequence[str] = "cortisol",
    remove_s0: bool = False,
    compute_auc_post: bool = False,
    sample_times: np.ndarray | Sequence[float] | str | None = None,
) -> pd.DataFrame | dict[str, pd.DataFrame]:
    r"""Compute area under the curve with respect to ground and increase.

    The trapezoidal formulas follow Pruessner et al. (2003). Sampling times
    can be supplied explicitly, named by a dataframe column, or read from
    ``time_min``. The legacy name ``time`` remains supported. Individual time
    vectors are supported for each participant and day.
    """
    if not isinstance(saliva_type, str):
        return {
            current: auc(
                data,
                saliva_type=current,
                remove_s0=remove_s0,
                compute_auc_post=compute_auc_post,
                sample_times=sample_times,
            )
            for current in saliva_type
        }
    prepared = _prepare_data(
        data,
        saliva_type=saliva_type,
        remove_s0=remove_s0,
        time_column=sample_times if isinstance(sample_times, str) else None,
    )
    times = _resolve_sample_times(
        prepared, None if isinstance(sample_times, str) else sample_times
    )
    _validate_sample_times(
        times,
        series_index=prepared.values.index,
        sample_labels=prepared.sample_labels,
        absolute_times=prepared.absolute_times,
    )

    return _auc_prepared(
        prepared,
        times=times,
        saliva_type=saliva_type,
        compute_auc_post=compute_auc_post,
    )


def slope(
    data: pd.DataFrame,
    sample_labels: tuple | Sequence | None = None,
    sample_idx: tuple[int, int] | Sequence[int] | None = None,
    saliva_type: str | Sequence[str] = "cortisol",
    sample_times: np.ndarray | Sequence[float] | str | None = None,
) -> pd.DataFrame | dict[str, pd.DataFrame]:
    """Compute the slope between two saliva samples."""
    if sample_idx is None and sample_labels is None:
        raise IndexError("Either 'sample_labels' or 'sample_idx' must be supplied.")
    if sample_idx is not None and sample_labels is not None:
        raise IndexError("Specify either 'sample_labels' or 'sample_idx', not both.")
    if not isinstance(saliva_type, str):
        return {
            current: slope(
                data,
                sample_labels=sample_labels,
                sample_idx=sample_idx,
                saliva_type=current,
                sample_times=sample_times,
            )
            for current in saliva_type
        }

    prepared = _prepare_data(
        data,
        saliva_type=saliva_type,
        time_column=sample_times if isinstance(sample_times, str) else None,
    )
    times = _resolve_sample_times(
        prepared, None if isinstance(sample_times, str) else sample_times
    )
    _validate_sample_times(
        times,
        series_index=prepared.values.index,
        sample_labels=prepared.sample_labels,
        absolute_times=prepared.absolute_times,
    )
    return _slope_prepared(
        prepared,
        times=times,
        sample_labels=sample_labels,
        sample_idx=sample_idx,
        saliva_type=saliva_type,
    )


def _max_value_prepared(
    prepared: _PreparedData,
    *,
    saliva_type: str,
) -> pd.DataFrame:
    output = prepared.values.max(axis=1).to_frame(f"{saliva_type}_max_val")
    return _finalize(output)


def _initial_value_prepared(
    prepared: _PreparedData,
    *,
    saliva_type: str,
) -> pd.DataFrame:
    output = prepared.values.iloc[:, 0].to_frame(f"{saliva_type}_ini_val")
    return _finalize(output)


def _max_increase_prepared(
    prepared: _PreparedData,
    *,
    saliva_type: str,
    percent: bool = False,
) -> pd.DataFrame:
    increase = prepared.values.iloc[:, 1:].max(axis=1) - prepared.values.iloc[:, 0]
    suffix = "max_inc"
    if percent:
        with np.errstate(divide="ignore", invalid="ignore"):
            increase = 100 * increase / prepared.values.iloc[:, 0].abs()
        suffix = "max_inc_percent"
    return _finalize(increase.to_frame(f"{saliva_type}_{suffix}"))


def _auc_prepared(
    prepared: _PreparedData,
    *,
    times: np.ndarray,
    saliva_type: str,
    compute_auc_post: bool,
) -> pd.DataFrame:
    rows: list[dict[str, float]] = []
    for values, current_times in zip(prepared.values.to_numpy(), times, strict=True):
        current = {
            "auc_g": _trapezoid_complete(values, current_times),
            "auc_i": _trapezoid_complete(values - values[0], current_times),
        }
        if compute_auc_post:
            mask = current_times >= 0
            if mask.sum() < 2:
                current["auc_i_post"] = float("nan")
            else:
                post_values = values[mask]
                current["auc_i_post"] = _trapezoid_complete(
                    post_values - post_values[0],
                    current_times[mask],
                )
        rows.append(current)
    output = pd.DataFrame(rows, index=prepared.values.index).add_prefix(
        f"{saliva_type}_"
    )
    return _finalize(output)


def _slope_prepared(
    prepared: _PreparedData,
    *,
    times: np.ndarray,
    sample_labels: tuple | Sequence | None,
    sample_idx: tuple[int, int] | Sequence[int] | None,
    saliva_type: str,
) -> pd.DataFrame:
    indices, labels = _resolve_sample_pair(
        prepared.sample_labels,
        sample_labels,
        sample_idx,
    )
    values = prepared.values.to_numpy()[:, indices]
    selected_times = times[:, indices]
    denominator = selected_times[:, 1] - selected_times[:, 0]
    with np.errstate(divide="ignore", invalid="ignore"):
        result = (values[:, 1] - values[:, 0]) / denominator
    result[np.isnan(values).any(axis=1) | np.isnan(selected_times).any(axis=1)] = np.nan
    name = f"{saliva_type}_slope{labels[0]}{labels[1]}"
    return _finalize(pd.DataFrame({name: result}, index=prepared.values.index))


def standard_features(
    data: pd.DataFrame,
    saliva_type: str | Sequence[str] = "cortisol",
    group_cols: str | Sequence[str] | None = None,
    keep_index: bool = True,
) -> pd.DataFrame | dict[str, pd.DataFrame]:
    """Compute descriptive statistics for each saliva sampling series.

    The output includes the sample at which the maximum occurred, arithmetic
    mean, sample standard deviation, skewness, and excess kurtosis. This is a
    convenience summary for generic saliva data; use
    :func:`compute_features_from_carwatch` for timing-aware CARWatch response
    features.

    Parameters
    ----------
    data
        Long saliva dataframe with a numeric biomarker column and one
        ``sample`` or ``scheduled_sample`` index level. All other index levels
        identify a sampling series.
    saliva_type
        Biomarker column name, or a sequence of column names to calculate
        independently.
    group_cols
        Optional dataframe columns or index levels to aggregate across before
        calculating the statistics. For example, use ``"condition"`` for
        condition-level summaries.
    keep_index
        Keep the series-identifying index in non-grouped output. Ignored for
        grouped output.

    Returns
    -------
    pandas.DataFrame or dict[str, pandas.DataFrame]
        One row per series or requested group. Column names use the biomarker
        prefix, for example ``cortisol_mean``. A biomarker sequence returns a
        dictionary keyed by biomarker name.

    """
    if not isinstance(saliva_type, str):
        return {
            current: standard_features(
                data,
                saliva_type=current,
                group_cols=group_cols,
                keep_index=keep_index,
            )
            for current in saliva_type
        }
    _validate_data(data, saliva_type)
    if group_cols is not None:
        return _standard_features_grouped(
            data,
            saliva_type=saliva_type,
            group_cols=group_cols,
        )

    prepared = _prepare_data(data, saliva_type=saliva_type)
    values = prepared.values.to_numpy(dtype=float)
    output = pd.DataFrame(
        {
            f"{saliva_type}_argmax": [_nanargmax(row) for row in values],
            f"{saliva_type}_mean": np.nanmean(values, axis=1),
            f"{saliva_type}_std": np.nanstd(values, axis=1, ddof=1),
            f"{saliva_type}_skew": stats.skew(values, axis=1, nan_policy="omit"),
            f"{saliva_type}_kurt": stats.kurtosis(values, axis=1, nan_policy="omit"),
        },
        index=prepared.values.index if keep_index else None,
    )
    return _finalize(output)


def mean_se(
    data: pd.DataFrame,
    saliva_type: str | Sequence[str] = "cortisol",
    group_cols: str | Sequence[str] | None = None,
    remove_s0: bool = False,
) -> pd.DataFrame | dict[str, pd.DataFrame]:
    """Compute mean and standard error for every scheduled sample position.

    This describes a cohort or subgroup at each collection point. It is not a
    within-person response-feature calculation; use :func:`compute_features`
    or :func:`compute_features_from_carwatch` for that purpose.

    Parameters
    ----------
    data
        Long saliva dataframe with a numeric biomarker column and a ``sample``
        or ``scheduled_sample`` index level.
    saliva_type
        Biomarker column name, or a sequence of columns to summarize
        independently.
    group_cols
        Optional dataframe columns or index levels defining separate summaries,
        such as ``"condition"``.
    remove_s0
        Exclude a baseline sample labelled ``0``, ``"0"``, or ``"S0"`` before
        aggregation.

    Returns
    -------
    pandas.DataFrame or dict[str, pandas.DataFrame]
        Mean and standard error columns indexed by grouping fields and sample
        position. A biomarker sequence returns a dictionary keyed by biomarker
        name.

    """
    if not isinstance(saliva_type, str):
        return {
            current: mean_se(
                data,
                saliva_type=current,
                group_cols=group_cols,
                remove_s0=remove_s0,
            )
            for current in saliva_type
        }
    sample_index = _validate_data(data, saliva_type)
    frame = data.reset_index()
    if remove_s0:
        frame = frame.loc[~frame[sample_index].isin([0, "0", "S0"])]
    groups = _as_list(group_cols)
    groups.append(sample_index)
    time_column = _default_time_column(frame)
    if time_column is not None and time_column not in groups:
        unique_times = frame.groupby(sample_index, dropna=False)[time_column].nunique(
            dropna=False
        )
        if unique_times.le(1).all():
            groups.append(time_column)
    grouped = frame.groupby(groups, sort=False, dropna=False)[saliva_type]
    output = pd.concat(
        [grouped.mean().rename("mean"), grouped.sem().rename("se")], axis=1
    )
    output.columns.name = "saliva_feature"
    return output


def compute_features(
    data: pd.DataFrame,
    saliva_type: str | Sequence[str] = "cortisol",
    *,
    group_levels: str | Sequence[str] | None = None,
    sample_level: str | None = None,
    sample_times: np.ndarray | Sequence[float] | str | None = None,
    slope_pairs: Sequence[tuple] | None = None,
    remove_s0: bool = False,
) -> pd.DataFrame | dict[str, pd.DataFrame]:
    """Compute the common saliva response feature set in one call.

    The default output contains AUCg, AUCi, initial value, maximum value,
    maximum increase, and the slope from the first to the last sample. By
    default, a ``sample`` or ``scheduled_sample`` index level identifies the
    repeated samples and all remaining index levels identify one sampling
    series.

    ``group_levels`` and ``sample_level`` can explicitly adapt a generic
    long-format dataframe without changing it beforehand. Their names may
    refer to dataframe columns or index levels. For example,
    ``group_levels=["participant", "day", "condition"]`` and
    ``sample_level="sample_position"`` computes one curve per participant,
    day, and condition, ordered by the supplied sample positions.

    Parameters
    ----------
    data
        Long-format saliva measurements.
    saliva_type
        Measurement column or columns for which features are computed.
    group_levels
        Column or index-level names identifying one sampling series. If
        omitted, all existing index levels except the sample level are used.
    sample_level
        Column or index-level name identifying the repeated samples. If
        omitted, the existing ``sample`` or ``scheduled_sample`` index level
        is used.
    sample_times
        Sampling times supplied as an array or sequence, or the name of a
        dataframe column. If omitted, ``time_min`` and then ``time`` are
        detected.
    slope_pairs
        Sample-label pairs for which slopes are computed. The first and last
        sample are used by default.
    remove_s0
        Whether to exclude a sample labelled ``S0`` or ``0``.
    """
    if not isinstance(saliva_type, str):
        return {
            current: compute_features(
                data,
                saliva_type=current,
                group_levels=group_levels,
                sample_level=sample_level,
                sample_times=sample_times,
                slope_pairs=slope_pairs,
                remove_s0=remove_s0,
            )
            for current in saliva_type
        }
    data = _normalize_feature_data(
        data,
        group_levels=group_levels,
        sample_level=sample_level,
    )
    prepared = _prepare_data(
        data,
        saliva_type=saliva_type,
        remove_s0=remove_s0,
        time_column=sample_times if isinstance(sample_times, str) else None,
    )
    times = _resolve_sample_times(
        prepared, None if isinstance(sample_times, str) else sample_times
    )
    _validate_sample_times(
        times,
        series_index=prepared.values.index,
        sample_labels=prepared.sample_labels,
        absolute_times=prepared.absolute_times,
    )
    pairs = (
        list(slope_pairs)
        if slope_pairs is not None
        else [(prepared.sample_labels[0], prepared.sample_labels[-1])]
    )
    features = [
        _auc_prepared(
            prepared,
            times=times,
            saliva_type=saliva_type,
            compute_auc_post=False,
        ),
        _initial_value_prepared(prepared, saliva_type=saliva_type),
        _max_value_prepared(prepared, saliva_type=saliva_type),
        _max_increase_prepared(prepared, saliva_type=saliva_type),
    ]
    features.extend(
        _slope_prepared(
            prepared,
            times=times,
            sample_labels=pair,
            sample_idx=None,
            saliva_type=saliva_type,
        )
        for pair in pairs
    )
    return pd.concat(features, axis=1)


def compute_features_from_carwatch(
    data: pd.DataFrame,
    saliva_type: str | Sequence[str] = "cortisol",
    *,
    slope_pairs: Sequence[tuple] | None = None,
) -> pd.DataFrame | dict[str, pd.DataFrame]:
    """Compute saliva response features from :func:`carwatch.merge_saliva` output.

    CARWatch assigns every scheduled sample a one-based ``sample_position``.
    This function uses that position, rather than physical identifiers such as
    ``A1`` or ``tube-x``, to construct each sampling curve. Actual
    ``time_min`` values are used for AUC and slope calculations.

    ``participant``, ``day``, and any additional non-sample index levels
    identify one sampling series. ``scheduled_sample`` and ``recorded_sample``
    remain provenance and are never interpreted as structural identifiers.

    Parameters
    ----------
    data
        Complete canonical wide Study Results returned by
        :func:`carwatch.merge.merge_saliva`, or the explicit long sample view
        from :func:`carwatch.logs.extract_sample_events_from_summary`.
    saliva_type
        Measurement column or columns for which features are computed.
    slope_pairs
        One-based sample-position pairs for which slopes are computed. The
        first and last sample positions are used by default.

    Returns
    -------
    pandas.DataFrame or dict of pandas.DataFrame
        One feature row per CARWatch sampling series.

    Raises
    ------
    carwatch.exceptions.SchemaError
        If the CARWatch grouping, sample positions, measurement columns, or
        sampling-time column are missing or invalid.
    ValueError
        If a complete sampling-time vector is not strictly increasing.
    """
    if not isinstance(data, pd.DataFrame):
        raise TypeError("CARWatch saliva data must be a pandas DataFrame.")
    if isinstance(data.columns, pd.MultiIndex):
        from carwatch.logs import extract_sample_events_from_summary

        data = extract_sample_events_from_summary(data)

    sample_index_names = {"sample", "scheduled_sample", "sample_position"}
    group_levels = [
        name
        for name in data.index.names
        if name is not None and name not in sample_index_names
    ]
    missing_groups = [
        name for name in ("participant", "day") if name not in group_levels
    ]
    if missing_groups:
        raise SchemaError(
            "CARWatch saliva data require 'participant' and 'day' index levels."
        )
    if not _has_field(data, "sample_position"):
        raise SchemaError(
            "CARWatch saliva data require a 'sample_position' column or index level."
        )
    if "time_min" not in data.columns:
        raise SchemaError("CARWatch saliva data require a 'time_min' column.")

    measurements = [saliva_type] if isinstance(saliva_type, str) else list(saliva_type)
    missing_measurements = [
        measurement for measurement in measurements if measurement not in data.columns
    ]
    if missing_measurements:
        raise SchemaError(
            "CARWatch saliva data are missing measurement columns: "
            f"{missing_measurements!r}."
        )

    position_values = pd.Series(
        _field_values(data, "sample_position"),
        index=data.index,
        dtype="object",
    )
    numeric_positions = pd.to_numeric(position_values, errors="coerce")
    invalid_positions = (
        numeric_positions.isna()
        | ~np.isfinite(numeric_positions)
        | numeric_positions.le(0)
        | numeric_positions.mod(1).ne(0)
    )
    if invalid_positions.any():
        invalid = position_values.loc[invalid_positions].drop_duplicates().tolist()
        raise SchemaError(
            f"CARWatch 'sample_position' values must be positive integers: {invalid!r}."
        )

    working = data.copy()
    position_field = _unique_temporary_column(working, "_carwatch_sample_position")
    working[position_field] = numeric_positions.to_numpy(dtype=int)
    normalized = _normalize_feature_data(
        working,
        group_levels=group_levels,
        sample_level=position_field,
    ).sort_index(level="sample", sort_remaining=False)
    return compute_features(
        normalized,
        saliva_type=saliva_type,
        sample_times="time_min",
        slope_pairs=slope_pairs,
    )


def _normalize_feature_data(
    data: pd.DataFrame,
    *,
    group_levels: str | Sequence[str] | None,
    sample_level: str | None,
) -> pd.DataFrame:
    if group_levels is None and sample_level is None:
        return data
    if not isinstance(data, pd.DataFrame):
        raise TypeError("Saliva data must be a pandas DataFrame.")

    resolved_sample = sample_level or _sample_index_name(data)
    if not isinstance(resolved_sample, str) or not resolved_sample:
        raise ValueError("'sample_level' must be a non-empty string.")

    if group_levels is None:
        resolved_groups = [
            name
            for name in data.index.names
            if name is not None and name != resolved_sample
        ]
    else:
        resolved_groups = _as_list(group_levels)
    if not resolved_groups:
        raise SchemaError(
            "Saliva data require at least one grouping level in addition to "
            "the sample level."
        )
    if any(not isinstance(name, str) or not name for name in resolved_groups):
        raise ValueError("'group_levels' must contain non-empty strings.")
    if len(set(resolved_groups)) != len(resolved_groups):
        raise ValueError("'group_levels' must not contain duplicate names.")
    if resolved_sample in resolved_groups:
        raise ValueError("'sample_level' must not also occur in 'group_levels'.")

    selected_fields = [*resolved_groups, resolved_sample]
    missing = [name for name in selected_fields if not _has_field(data, name)]
    if missing:
        raise SchemaError(
            f"Saliva data are missing grouping or sample fields: {missing!r}."
        )

    normalized = data.reset_index(drop=True).copy()
    for name in resolved_groups:
        values = _field_values(data, name)
        if pd.isna(values).any():
            raise SchemaError(f"Grouping field {name!r} contains missing values.")
        normalized[name] = values
    sample_values = _field_values(data, resolved_sample)
    if pd.isna(sample_values).any():
        raise SchemaError(f"Sample field {resolved_sample!r} contains missing values.")
    normalized["sample"] = sample_values
    return normalized.set_index([*resolved_groups, "sample"])


def _has_field(data: pd.DataFrame, name: str) -> bool:
    return name in data.columns or name in data.index.names


def _field_values(data: pd.DataFrame, name: str):
    in_columns = name in data.columns
    matching_levels = [
        position
        for position, level_name in enumerate(data.index.names)
        if level_name == name
    ]
    if in_columns and matching_levels:
        raise SchemaError(
            f"Field {name!r} is ambiguous because it is both a column and an "
            "index level."
        )
    if len(matching_levels) > 1:
        raise SchemaError(f"Index level name {name!r} occurs more than once.")
    if in_columns:
        return data[name].to_numpy()
    if matching_levels:
        return data.index.get_level_values(matching_levels[0]).to_numpy()
    raise SchemaError(f"Saliva data are missing field {name!r}.")


def _unique_temporary_column(data: pd.DataFrame, base: str) -> str:
    name = base
    suffix = 1
    while _has_field(data, name):
        name = f"{base}_{suffix}"
        suffix += 1
    return name


def _prepare_data(
    data: pd.DataFrame,
    *,
    saliva_type: str,
    remove_s0: bool = False,
    time_column: str | None = None,
) -> _PreparedData:
    sample_index = _validate_data(data, saliva_type)
    frame = data.reset_index()
    group_cols = [name for name in data.index.names if name != sample_index]
    all_labels = list(pd.unique(frame[sample_index]))
    labels = [
        label for label in all_labels if not (remove_s0 and label in {0, "0", "S0"})
    ]
    if len(labels) < 1:
        raise SchemaError("No saliva samples remain after filtering.")
    frame = frame.loc[frame[sample_index].isin(labels)]
    values = frame.pivot(
        index=group_cols, columns=sample_index, values=saliva_type
    ).reindex(columns=labels)
    values = values.apply(pd.to_numeric, errors="raise").astype(float)
    values.columns.name = sample_index
    times = None
    if time_column is None:
        time_column = _default_time_column(frame)
    if time_column in frame:
        times = frame.pivot(
            index=group_cols, columns=sample_index, values=time_column
        ).reindex(columns=labels)
        times = times.apply(pd.to_numeric, errors="coerce")
    absolute_times = None
    if "sampling_time" in frame:
        absolute_times = frame.pivot(
            index=group_cols, columns=sample_index, values="sampling_time"
        ).reindex(columns=labels)
    return _PreparedData(
        values=values,
        times=times,
        absolute_times=absolute_times,
        sample_labels=labels,
        all_sample_labels=all_labels,
    )


def _resolve_sample_times(
    prepared: _PreparedData,
    sample_times: np.ndarray | Sequence[float] | None,
) -> np.ndarray:
    if sample_times is None:
        if prepared.times is None:
            raise ValueError(
                "No sample times specified and neither 'time_min' nor 'time' "
                "is available."
            )
        return prepared.times.to_numpy(dtype=float)

    times = np.asarray(sample_times, dtype=float).squeeze()
    selected_positions = [
        prepared.all_sample_labels.index(label) for label in prepared.sample_labels
    ]
    if times.ndim == 1:
        if times.shape[0] == len(prepared.all_sample_labels):
            times = times[selected_positions]
        elif times.shape[0] != len(prepared.sample_labels):
            raise ValueError(
                "One-dimensional sample times must match the number of samples."
            )
        return np.tile(times, (len(prepared.values), 1))
    if times.ndim == 2:
        if times.shape[0] != len(prepared.values):
            raise ValueError(
                "Individual sample times must have one row per sampling series."
            )
        if times.shape[1] == len(prepared.all_sample_labels):
            times = times[:, selected_positions]
        elif times.shape[1] != len(prepared.sample_labels):
            raise ValueError(
                "Individual sample times must match the number of samples."
            )
        return times
    raise ValueError("Sample times must be one- or two-dimensional.")


def _validate_sample_times(
    times: np.ndarray,
    *,
    series_index: pd.Index | None = None,
    sample_labels: Sequence | None = None,
    absolute_times: pd.DataFrame | None = None,
) -> None:
    failures: list[dict] = []
    labels = list(sample_labels) if sample_labels is not None else None
    for row_position, row in enumerate(times):
        if np.isnan(row).any():
            continue
        invalid_transitions = np.flatnonzero(np.diff(row) <= 0)
        if not invalid_transitions.size:
            continue

        failure = _sampling_series_context(series_index, row_position)
        current_labels = labels or list(range(len(row)))
        failure["sample_times"] = [
            _sample_time_entry(
                label,
                time,
                absolute_times.iloc[row_position, sample_position]
                if absolute_times is not None
                else None,
            )
            for sample_position, (label, time) in enumerate(
                zip(current_labels, row, strict=True)
            )
        ]
        failure["non_increasing_transitions"] = [
            {
                "from_sample": _python_scalar(current_labels[position]),
                "from_time": float(row[position]),
                "from_absolute_time": (
                    absolute_times.iloc[row_position, position]
                    if absolute_times is not None
                    else None
                ),
                "to_sample": _python_scalar(current_labels[position + 1]),
                "to_time": float(row[position + 1]),
                "to_absolute_time": (
                    absolute_times.iloc[row_position, position + 1]
                    if absolute_times is not None
                    else None
                ),
            }
            for position in invalid_transitions
        ]
        failures.append(failure)

    if failures:
        raise ValueError(
            "'sample_times' must be strictly increasing within each sampling "
            "series.\n\n"
            f"Failing sampling series ({len(failures)}):\n"
            f"{_format_sample_time_failures(failures)}"
        )


def _sampling_series_context(
    series_index: pd.Index | None,
    row_position: int,
) -> dict:
    if series_index is None:
        return {"series_position": row_position}
    key = series_index[row_position]
    if isinstance(series_index, pd.MultiIndex):
        values = key if isinstance(key, tuple) else (key,)
        return {
            name or f"level_{position}": _python_scalar(value)
            for position, (name, value) in enumerate(
                zip(series_index.names, values, strict=True)
            )
        }
    return {
        series_index.name or "series": _python_scalar(key),
    }


def _python_scalar(value):
    return value.item() if isinstance(value, np.generic) else value


def _sample_time_entry(sample, time, absolute_time) -> dict:
    entry = {
        "sample": _python_scalar(sample),
        "time": float(time),
    }
    if absolute_time is not None and not pd.isna(absolute_time):
        entry["absolute_time"] = absolute_time
    return entry


def _format_sample_time_failures(failures: Sequence[dict]) -> str:
    sections = []
    for number, failure in enumerate(failures, start=1):
        context = ", ".join(
            f"{name}={value!r}"
            for name, value in failure.items()
            if name not in {"sample_times", "non_increasing_transitions"}
        )
        sample_times = [
            f"      sample {entry['sample']!r}: {_format_sample_time(entry)}"
            for entry in failure["sample_times"]
        ]
        transitions = [
            _format_invalid_time_transition(transition)
            for transition in failure["non_increasing_transitions"]
        ]
        sections.append(
            "\n".join(
                [
                    f"{number}. {context}",
                    "   Sample times:",
                    *sample_times,
                    *transitions,
                ]
            )
        )
    return "\n".join(sections)


def _format_invalid_time_transition(transition: dict) -> str:
    difference = transition["to_time"] - transition["from_time"]
    if difference < 0:
        difference_text = f"{_format_duration(abs(difference))} earlier"
    else:
        difference_text = "same time"
    return (
        f"   Invalid transition: sample {transition['from_sample']!r} "
        f"({_format_transition_time(transition, 'from')}) -> sample "
        f"{transition['to_sample']!r} "
        f"({_format_transition_time(transition, 'to')}; {difference_text})"
    )


def _format_sample_time(entry: dict) -> str:
    absolute_time = entry.get("absolute_time")
    if absolute_time is None:
        return _format_minutes(entry["time"])
    return f"{_format_absolute_time(absolute_time)} ({_format_minutes(entry['time'])})"


def _format_transition_time(transition: dict, side: str) -> str:
    absolute_time = transition.get(f"{side}_absolute_time")
    if absolute_time is None or pd.isna(absolute_time):
        return _format_minutes(transition[f"{side}_time"])
    return _format_absolute_time(absolute_time)


def _format_absolute_time(value) -> str:
    if isinstance(value, pd.Timestamp):
        return value.isoformat(sep=" ", timespec="seconds")
    try:
        return pd.Timestamp(value).isoformat(sep=" ", timespec="seconds")
    except (TypeError, ValueError):
        return str(value)


def _format_duration(minutes: float) -> str:
    total_seconds = round(minutes * 60)
    whole_minutes, seconds = divmod(total_seconds, 60)
    if whole_minutes and seconds:
        return f"{whole_minutes} min {seconds} s"
    if whole_minutes:
        return f"{whole_minutes} min"
    return f"{seconds} s"


def _format_minutes(value: float) -> str:
    return f"{value:.3f} min"


def _trapezoid_complete(values: np.ndarray, times: np.ndarray) -> float:
    if np.isnan(values).any() or np.isnan(times).any():
        return float("nan")
    return float(integrate.trapezoid(values, times))


def _resolve_sample_pair(
    columns: Sequence,
    sample_labels: tuple | Sequence | None,
    sample_idx: tuple[int, int] | Sequence[int] | None,
) -> tuple[list[int], list]:
    if sample_labels is not None:
        labels = list(sample_labels)
        if len(labels) != 2:
            raise IndexError("Exactly two sample labels must be supplied.")
        missing = [label for label in labels if label not in columns]
        if missing:
            raise IndexError(f"Unknown sample labels: {missing}")
        return [columns.index(label) for label in labels], labels
    indices = list(sample_idx or [])
    if len(indices) != 2:
        raise IndexError("Exactly two sample indices must be supplied.")
    try:
        labels = [columns[index] for index in indices]
    except IndexError as exc:
        raise IndexError("Sample index is outside the available sample range.") from exc
    return indices, labels


def _standard_features_grouped(
    data: pd.DataFrame,
    *,
    saliva_type: str,
    group_cols: str | Sequence[str],
) -> pd.DataFrame:
    frame = data.reset_index()
    groups = _as_list(group_cols)
    missing = [column for column in groups if column not in frame]
    if missing:
        raise SchemaError(f"Unknown grouping columns: {missing}")
    grouped = frame.groupby(groups, sort=False, dropna=False)[saliva_type]
    output = grouped.agg([_nanargmax, "mean", "std", _skew, _kurtosis])
    output.columns = [
        f"{saliva_type}_argmax",
        f"{saliva_type}_mean",
        f"{saliva_type}_std",
        f"{saliva_type}_skew",
        f"{saliva_type}_kurt",
    ]
    return _finalize(output)


def _nanargmax(values) -> float:
    values = np.asarray(values, dtype=float)
    if np.isnan(values).all():
        return float("nan")
    return float(np.nanargmax(values))


def _skew(values) -> float:
    return float(stats.skew(values, nan_policy="omit"))


def _kurtosis(values) -> float:
    return float(stats.kurtosis(values, nan_policy="omit"))


def _as_list(value: str | Sequence[str] | None) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        return [value]
    return list(value)


def _default_time_column(data: pd.DataFrame) -> str | None:
    for column in ("time_min", "time"):
        if column in data:
            return column
    return None


def _sample_index_name(data: pd.DataFrame) -> str:
    candidates = [
        name for name in ("scheduled_sample", "sample") if name in data.index.names
    ]
    if len(candidates) != 1:
        raise SchemaError(
            "Saliva data require exactly one 'scheduled_sample' or 'sample' "
            "index level."
        )
    return candidates[0]


def _validate_data(data: pd.DataFrame, saliva_type: str) -> str:
    if not isinstance(data, pd.DataFrame):
        raise TypeError("Saliva data must be a pandas DataFrame.")
    sample_index = _sample_index_name(data)
    if saliva_type not in data:
        raise SchemaError(
            f"Saliva data are missing measurement column: {saliva_type!r}"
        )
    if data.index.has_duplicates:
        raise SchemaError("Saliva data contain duplicate sample rows.")
    if len(data.index.names) < 2:
        raise SchemaError(
            "Saliva data require at least one grouping index in addition to the "
            "sample index."
        )
    return sample_index


def _finalize(data: pd.DataFrame) -> pd.DataFrame:
    data.columns.name = "saliva_feature"
    return data
