"""Utilities for CARWatch saliva dataframes."""

from __future__ import annotations

from datetime import datetime, time

import numpy as np
import pandas as pd

from carwatch.exceptions import SchemaError

__all__ = ["saliva_feature_wide_to_long", "sample_times_datetime_to_minute"]


def saliva_feature_wide_to_long(data: pd.DataFrame, saliva_type: str) -> pd.DataFrame:
    """Convert one biomarker's wide feature table to a long representation.

    Feature functions return one row per sampling series and names such as
    ``cortisol_auc_g`` or ``cortisol_max_val``. This helper selects all columns
    beginning with ``"<saliva_type>_"``, removes that prefix, and makes the
    remaining feature name a ``saliva_feature`` index level. It is useful for
    plotting, joining feature sets, or exporting a tidy table.

    Parameters
    ----------
    data
        Wide dataframe returned by :func:`carwatch.saliva.compute_features` or
        by the individual saliva-feature functions. Its index is retained.
    saliva_type
        Biomarker prefix to select, for example ``"cortisol"``.

    Returns
    -------
    pandas.DataFrame
        One value column named after ``saliva_type`` and an additional
        ``saliva_feature`` index level.

    Raises
    ------
    carwatch.exceptions.SchemaError
        If no columns use the requested biomarker prefix.

    """
    prefix = f"{saliva_type}_"
    columns = [column for column in data.columns if str(column).startswith(prefix)]
    if not columns:
        raise SchemaError(f"No feature columns found for saliva type {saliva_type!r}.")
    selected = data[columns].rename(
        columns=lambda column: str(column).removeprefix(prefix)
    )
    selected.columns.name = "saliva_feature"
    return selected.stack().to_frame(saliva_type)


def sample_times_datetime_to_minute(
    sample_times: pd.Series | pd.DataFrame,
) -> pd.Series | pd.DataFrame:
    """Express sampling timestamps as minutes since the first sample.

    This generic helper prepares external saliva tables for feature functions
    that require actual sampling times. For converted CARWatch Study Results,
    use the existing ``time_min`` field instead: it already incorporates
    recorded app timing, accepted diary patches, and canonical day assignment.

    Parameters
    ----------
    sample_times
        Either a wide dataframe with one sampling position per column, or a
        long series indexed by exactly one ``sample`` or ``scheduled_sample``
        level. Values must be datetime-like, ``datetime.time`` values, strings
        parseable as times/durations, or timedeltas.

    Returns
    -------
    pandas.Series or pandas.DataFrame
        Values in minutes relative to the first wide column. The input shape is
        retained; a long input is returned with its original index levels.

    Raises
    ------
    carwatch.exceptions.SchemaError
        If a long series does not identify exactly one sample level.
    TypeError
        If the input type or its timestamp values are unsupported.

    """
    if not isinstance(sample_times, pd.Series | pd.DataFrame):
        raise TypeError("Sample times must be a pandas Series or DataFrame.")
    is_series = isinstance(sample_times, pd.Series)
    if is_series:
        sample_indices = [
            name
            for name in ("scheduled_sample", "sample")
            if name in sample_times.index.names
        ]
        if len(sample_indices) != 1:
            raise SchemaError(
                "Long-format sample times require exactly one 'scheduled_sample' "
                "or 'sample' index level."
            )
        wide = sample_times.unstack(sample_indices[0])
    else:
        wide = sample_times.copy()
    if wide.empty:
        return sample_times.copy()

    first = wide.to_numpy().ravel()[0]
    if isinstance(first, str | time):
        converted = wide.apply(lambda column: pd.to_timedelta(column.astype(str)))
    elif isinstance(first, datetime | pd.Timestamp | np.datetime64):
        converted = wide.apply(pd.to_datetime)
    elif isinstance(first, pd.Timedelta | np.timedelta64):
        converted = wide.apply(pd.to_timedelta)
    else:
        raise TypeError(
            "Sample times must contain datetime-, time-, or timedelta-like values."
        )

    relative = converted.sub(converted.iloc[:, 0], axis=0)
    relative = relative.apply(lambda column: column.dt.total_seconds() / 60)
    if is_series:
        return relative.stack(dropna=False)
    return relative
