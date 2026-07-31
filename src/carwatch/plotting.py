"""Visual quality control and saliva-response plots for CARWatch data."""

from __future__ import annotations

from collections.abc import Sequence
from numbers import Real
import re
from typing import Any, Literal

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pingouin as pg
import seaborn as sns
from matplotlib.axes import Axes
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.figure import Figure

from carwatch.compliance import summarize_compliance

__all__ = [
    "plot_compliance_overview",
    "plot_saliva_curve",
    "plot_sampling_timeline",
    "plot_timing_deviation",
]

_STATUS_ORDER = ["Compliant", "Non-compliant", "Unassessed"]
_STATUS_COLORS = {
    "Compliant": "#2a9d8f",
    "Non-compliant": "#d1495b",
    "Unassessed": "#6c757d",
}


def plot_sampling_timeline(
    data: pd.DataFrame,
    participant: object,
    day: object,
    *,
    ax: Axes | None = None,
    show_expected: bool = True,
) -> tuple[Figure, Axes]:
    """Plot one participant-day's awakening and sample collection timeline.

    Actual scans are coloured by their recorded compliance status. Cross
    markers identify scheduled/recorded sample mismatches. When registration
    schedule information is present, planned relative and fixed-clock sample
    times are shown as vertical grey tick markers. Missing scans remain
    visible at their planned position.

    Parameters
    ----------
    data
        Long sample table returned by
        :func:`carwatch.logs.extract_sample_events_from_summary` or
        :func:`carwatch.merge_saliva`.
    participant, day
        Exact participant and canonical-day identifiers to display.
    ax
        Existing axis to draw on. A new figure and axis are created when
        omitted.
    show_expected
        Whether to show planned sample times reconstructed from the stored
        registration schedule. If a plan cannot be reconstructed for a sample,
        its actual scan remains displayed.

    Returns
    -------
    (matplotlib.figure.Figure, matplotlib.axes.Axes)
        The owning figure and configured timeline axis.

    Raises
    ------
    ValueError
        If the requested participant-day is absent or the dataframe lacks the
        required CARWatch sample fields.

    """
    if not isinstance(show_expected, bool):
        raise TypeError("'show_expected' must be a boolean.")
    frame = _plot_frame(
        data,
        required=[
            "participant",
            "day",
            "scheduled_sample",
            "sample_position",
            "sampling_time",
        ],
        optional=[
            "awakening_time",
            "schedule_type",
            "expected_interval_min",
            "scheduled_sampling_time",
            "sample_compliant",
            "compliance_checked",
            "sample_mismatch",
            "recorded_sample",
        ],
    )
    selected = frame.loc[
        frame["participant"].eq(participant) & frame["day"].eq(day)
    ].copy()
    if selected.empty:
        raise ValueError(
            f"No CARWatch samples found for participant={participant!r}, day={day!r}."
        )
    selected["sample_position"] = _positive_positions(selected["sample_position"])
    selected = selected.sort_values("sample_position", kind="stable")
    selected["_status"] = _compliance_status(selected)
    selected["_expected_time"] = _expected_timeline_times(selected)

    fig, ax = _get_figure_axis(ax, figsize=(9, 0.9 * len(selected) + 2.6))
    if show_expected:
        expected = selected.dropna(subset=["_expected_time"])
        if not expected.empty:
            ax.scatter(
                expected["_expected_time"],
                expected["sample_position"],
                marker="|",
                s=220,
                linewidths=2.0,
                color="0.35",
                label="Planned sampling time",
                zorder=2,
            )

    actual = selected.dropna(subset=["sampling_time"])
    if not actual.empty:
        sns.scatterplot(
            data=actual,
            x="sampling_time",
            y="sample_position",
            hue="_status",
            hue_order=_STATUS_ORDER,
            palette=_STATUS_COLORS,
            s=95,
            edgecolor="black",
            linewidth=0.55,
            ax=ax,
            zorder=3,
        )
        if "sample_mismatch" in actual:
            mismatched = actual.loc[actual["sample_mismatch"].fillna(False)]
            if not mismatched.empty:
                ax.scatter(
                    mismatched["sampling_time"],
                    mismatched["sample_position"],
                    marker="X",
                    s=120,
                    color="none",
                    edgecolor="black",
                    linewidths=1.2,
                    label="Recorded sample differs",
                    zorder=4,
                )

    missing = selected.loc[
        selected["sampling_time"].isna() & selected["_expected_time"].notna()
    ]
    if not missing.empty:
        ax.scatter(
            missing["_expected_time"],
            missing["sample_position"],
            marker="x",
            s=85,
            linewidths=1.6,
            color=_STATUS_COLORS["Non-compliant"],
            label="Missing sampling event",
            zorder=4,
        )

    awakening = selected.get("awakening_time", pd.Series(dtype="datetime64[ns]"))
    awakening = awakening.dropna()
    if not awakening.empty:
        ax.axvline(
            awakening.iloc[0],
            color="#264653",
            linestyle="--",
            linewidth=1.5,
            label="Awakening",
            zorder=1,
        )

    labels = selected.apply(
        lambda row: _sample_label(row["sample_position"], row["scheduled_sample"], row),
        axis=1,
    )
    ax.set_yticks(selected["sample_position"])
    ax.set_yticklabels(labels)
    ax.invert_yaxis()
    ax.set_xlabel("Local collection time")
    ax.set_ylabel("Scheduled sample")
    ax.set_title(f"Sampling timeline: {participant} / {day}")
    ax.grid(axis="x", color="0.9")
    sns.despine(ax=ax, left=True)
    fig.autofmt_xdate(rotation=0, ha="center")
    _deduplicate_legend(ax)
    return fig, ax


def plot_compliance_overview(
    data: pd.DataFrame,
    *,
    by: str = "sample_position",
    view: Literal["proportion", "heatmap"] = "proportion",
    ax: Axes | None = None,
) -> tuple[Figure, Axes]:
    """Plot the proportion of compliant, non-compliant, and unassessed samples.

    Parameters
    ----------
    data
        Long sample table returned by
        :func:`carwatch.logs.extract_sample_events_from_summary` or
        :func:`carwatch.merge_saliva`.
    by
        Column or index-level field defining the displayed groups. The default
        is the metadata-derived ``sample_position``. Common alternatives are
        ``"day"`` and ``"study_name"``.
    view
        ``"proportion"`` (default) draws the sample-status composition within
        each ``by`` group. ``"heatmap"`` draws one participant-by-day tile:
        a day is non-compliant when any assessed sample failed, unassessed when
        no sample failed but at least one was not assessed, and compliant
        otherwise. The ``by`` argument is ignored for the heatmap.
    ax
        Existing axis to draw on. A new figure and axis are created when
        omitted.

    Returns
    -------
    (matplotlib.figure.Figure, matplotlib.axes.Axes)
        The owning figure and compliance-overview axis.

    """
    if not isinstance(by, str) or not by:
        raise TypeError("'by' must be a non-empty string.")
    if view not in {"proportion", "heatmap"}:
        raise ValueError("'view' must be either 'proportion' or 'heatmap'.")
    if view == "heatmap":
        return _plot_compliance_heatmap(data, ax=ax)
    frame = _plot_frame(
        data,
        required=[by, "sample_compliant"],
        optional=["compliance_checked"],
    )
    frame["_status"] = _compliance_status(frame)
    summary = summarize_compliance(data, group_by=by)
    fig, ax = _get_figure_axis(ax, figsize=(7, 4.5))
    sns.histplot(
        data=frame,
        x=by,
        hue="_status",
        hue_order=_STATUS_ORDER,
        palette=_STATUS_COLORS,
        multiple="fill",
        discrete=True,
        shrink=0.82,
        stat="proportion",
        common_norm=False,
        ax=ax,
    )
    ax.set_xlabel(by.replace("_", " ").title())
    ax.set_ylabel("Proportion of samples")
    ax.set_ylim(0, 1)
    ax.set_title(f"Sampling compliance (N = {int(summary['total_samples'].sum())})")
    legend = ax.get_legend()
    if legend is not None:
        legend.set_title("Compliance status")
    sns.despine(ax=ax)
    return fig, ax


def _plot_compliance_heatmap(
    data: pd.DataFrame,
    *,
    ax: Axes | None,
) -> tuple[Figure, Axes]:
    frame = _plot_frame(
        data,
        required=["participant", "day", "sample_compliant"],
        optional=["compliance_checked"],
    )
    frame["_status"] = _compliance_status(frame)
    status_code = (
        frame["_status"]
        .map({"Non-compliant": -1, "Unassessed": 0, "Compliant": 1})
        .astype(int)
    )
    daily = (
        frame.assign(_status_code=status_code)
        .groupby(["participant", "day"], sort=True, dropna=False)["_status_code"]
        .min()
        .unstack("day")
    )
    daily = daily.reindex(sorted(daily.index, key=lambda value: str(value).casefold()))
    daily = daily.reindex(columns=sorted(daily.columns, key=_natural_sort_key))
    fig, ax = _get_figure_axis(
        ax,
        figsize=(
            max(6, 1.15 * len(daily.columns) + 2),
            max(3.5, 0.35 * len(daily) + 2),
        ),
    )
    cmap = ListedColormap(
        [
            _STATUS_COLORS["Non-compliant"],
            _STATUS_COLORS["Unassessed"],
            _STATUS_COLORS["Compliant"],
        ]
    )
    norm = BoundaryNorm([-1.5, -0.5, 0.5, 1.5], ncolors=cmap.N)
    heatmap = sns.heatmap(
        daily,
        cmap=cmap,
        norm=norm,
        linewidths=0.35,
        linecolor="white",
        cbar_kws={"ticks": [-1, 0, 1]},
        ax=ax,
    )
    colorbar = heatmap.collections[0].colorbar
    colorbar.set_ticklabels(["Non-compliant", "Unassessed", "Compliant"])
    ax.set_xlabel("Canonical study day")
    ax.set_ylabel("Participant")
    ax.set_title("Day-level sampling compliance")
    return fig, ax


def plot_timing_deviation(
    data: pd.DataFrame,
    *,
    by: str = "sample_position",
    ax: Axes | None = None,
) -> tuple[Figure, Axes]:
    """Plot signed deviations from the registered sampling schedule.

    Negative values indicate earlier collection and positive values later
    collection. Each point is a recorded sample; the boxplot provides a compact
    distribution summary without hiding individual recordings.

    Parameters
    ----------
    data
        Long sample table containing ``time_deviation_min``. It is provided by
        registration-aware conversion with compliance checking enabled.
    by
        Column or index-level field defining the displayed groups. The default
        is ``sample_position``.
    ax
        Existing axis to draw on. A new figure and axis are created when
        omitted.

    Returns
    -------
    (matplotlib.figure.Figure, matplotlib.axes.Axes)
        The owning figure and timing-deviation axis.

    """
    if not isinstance(by, str) or not by:
        raise TypeError("'by' must be a non-empty string.")
    frame = _plot_frame(data, required=[by, "time_deviation_min"])
    frame["time_deviation_min"] = pd.to_numeric(
        frame["time_deviation_min"], errors="coerce"
    )
    frame = frame.dropna(subset=["time_deviation_min"])
    if frame.empty:
        raise ValueError(
            "No recorded timing deviations are available. Convert raw logs with "
            "'check_compliance=True' and resolve missing sampling times first."
        )
    fig, ax = _get_figure_axis(ax, figsize=(7, 4.5))
    sns.boxplot(
        data=frame,
        x=by,
        y="time_deviation_min",
        color="#b8d8d8",
        width=0.5,
        fliersize=0,
        ax=ax,
    )
    sns.stripplot(
        data=frame,
        x=by,
        y="time_deviation_min",
        color="#264653",
        alpha=0.68,
        jitter=0.16,
        size=4,
        ax=ax,
    )
    ax.axhline(0, color="0.25", linewidth=1, linestyle="--", zorder=0)
    ax.set_xlabel(by.replace("_", " ").title())
    ax.set_ylabel("Deviation from registered time [min]")
    ax.set_title("Sampling-time deviation")
    sns.despine(ax=ax)
    return fig, ax


def plot_saliva_curve(
    data: pd.DataFrame,
    *,
    value: str = "cortisol",
    participant: object | None = None,
    day: object | None = None,
    group_by: str | Sequence[str] | None = None,
    ax: Axes | None = None,
    ci: float | None = 95,
    n_boot: int = 1_000,
    seed: int | None = 0,
    show_individual: bool = True,
) -> tuple[Figure, Axes]:
    """Plot CARWatch-aligned saliva curves using actual sampling times.

    The plot always uses ``time_min`` rather than nominal protocol times.
    Faint lines show individual participant-day curves. Thick lines show the
    mean curve for each requested group, with Pingouin bootstrap confidence
    bands when at least two values contribute to a sample position.

    Parameters
    ----------
    data
        Long dataframe returned by :func:`carwatch.merge_saliva`, usually after
        quality-control filtering.
    value
        Name of the laboratory measurement column to plot.
    participant, day
        Optional exact filters for an individual participant and/or canonical
        day.
    group_by
        Optional column or index-level field(s) defining separate aggregate
        curves, for example ``"condition"``. If omitted, one cohort curve is
        drawn.
    ax
        Existing axis to draw on. A new figure and axis are created when
        omitted.
    ci
        Bootstrap confidence level from 0 to 100, or ``None`` to omit bands.
    n_boot
        Number of Pingouin bootstrap resamples used for each confidence band.
    seed
        Random seed for reproducible bootstrap confidence intervals. Set to
        ``None`` for a different interval on each run.
    show_individual
        Whether to draw faint participant-day curves behind group means.

    Returns
    -------
    (matplotlib.figure.Figure, matplotlib.axes.Axes)
        The owning figure and saliva-curve axis.

    Raises
    ------
    ValueError
        If required CARWatch alignment fields are missing, no data remain after
        filtering, or a participant-day contains duplicate sample positions.

    """
    if not isinstance(value, str) or not value:
        raise TypeError("'value' must be a non-empty string.")
    if not isinstance(show_individual, bool):
        raise TypeError("'show_individual' must be a boolean.")
    _validate_bootstrap_options(ci=ci, n_boot=n_boot, seed=seed)
    groups = _normalize_group_fields(group_by)
    frame = _plot_frame(
        data,
        required=["participant", "day", "sample_position", "time_min", value],
        optional=groups,
    )
    if participant is not None:
        frame = frame.loc[frame["participant"].eq(participant)]
    if day is not None:
        frame = frame.loc[frame["day"].eq(day)]
    frame["sample_position"] = _positive_positions(frame["sample_position"])
    frame["time_min"] = pd.to_numeric(frame["time_min"], errors="coerce")
    frame[value] = pd.to_numeric(frame[value], errors="coerce")
    frame = frame.dropna(subset=["time_min", value])
    if frame.empty:
        raise ValueError("No saliva measurements with an actual sampling time remain.")

    curve_fields = ["participant", "day", *groups]
    frame["_curve"] = frame[curve_fields].astype(str).agg(" / ".join, axis=1)
    duplicate_mask = frame.duplicated(["_curve", "sample_position"], keep=False)
    if duplicate_mask.any():
        duplicates = frame.loc[duplicate_mask, curve_fields + ["sample_position"]]
        raise ValueError(
            "Each curve requires one row per sample position. Duplicate rows: "
            f"{duplicates.drop_duplicates().to_dict(orient='records')!r}."
        )
    frame = frame.sort_values(["_curve", "sample_position"], kind="stable")
    summary = _summarize_saliva_curve(
        frame,
        value=value,
        groups=groups,
        ci=ci,
        n_boot=n_boot,
        seed=seed,
    )

    fig, ax = _get_figure_axis(ax, figsize=(7.5, 4.8))
    if show_individual:
        sns.lineplot(
            data=frame,
            x="time_min",
            y=value,
            units="_curve",
            estimator=None,
            color="0.65",
            alpha=0.38,
            linewidth=1,
            marker="o",
            markersize=3,
            legend=False,
            ax=ax,
            sort=True,
        )

    labels = summary["_group"].drop_duplicates().tolist()
    palette_values = sns.color_palette("colorblind", n_colors=len(labels))
    palette = dict(zip(labels, palette_values, strict=True))
    sns.lineplot(
        data=summary,
        x="time_min",
        y="mean",
        hue="_group",
        palette=palette,
        marker="o",
        linewidth=2.3,
        errorbar=None,
        ax=ax,
        sort=True,
    )
    if ci is not None:
        for label, group in summary.groupby("_group", sort=False):
            interval = group.dropna(subset=["ci_low", "ci_high"])
            if interval.empty:
                continue
            ax.fill_between(
                interval["time_min"],
                interval["ci_low"],
                interval["ci_high"],
                color=palette[label],
                alpha=0.18,
                linewidth=0,
            )

    ax.set_xlabel("Minutes since awakening")
    ax.set_ylabel(value.replace("_", " ").title())
    ax.set_title("Saliva response curve")
    legend = ax.get_legend()
    if legend is not None:
        legend.set_title("Group")
    sns.despine(ax=ax)
    return fig, ax


def _plot_frame(
    data: pd.DataFrame,
    *,
    required: Sequence[str],
    optional: Sequence[str] = (),
) -> pd.DataFrame:
    if not isinstance(data, pd.DataFrame):
        raise TypeError("'data' must be a pandas DataFrame.")
    if isinstance(data.columns, pd.MultiIndex):
        raise ValueError(
            "Plot functions require a long dataframe. Use "
            "'extract_sample_events_from_summary' or 'merge_saliva' first."
        )
    fields = [*required, *[field for field in optional if field not in required]]
    frame = pd.DataFrame(index=range(len(data)))
    for field in fields:
        if _has_field(data, field):
            frame[field] = _field_values(data, field).to_numpy()
        elif field in required:
            raise ValueError(f"CARWatch plotting data require {field!r}.")
    return frame


def _has_field(data: pd.DataFrame, field: str) -> bool:
    return field in data.columns or field in data.index.names


def _field_values(data: pd.DataFrame, field: str) -> pd.Series:
    in_columns = field in data.columns
    in_index = field in data.index.names
    if not in_columns and not in_index:
        raise ValueError(f"CARWatch plotting data require {field!r}.")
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
    return pd.Series(data.index.get_level_values(field))


def _positive_positions(values: pd.Series) -> pd.Series:
    numeric = pd.to_numeric(values, errors="coerce")
    invalid = (
        numeric.isna() | ~np.isfinite(numeric) | numeric.le(0) | numeric.mod(1).ne(0)
    )
    if invalid.any():
        examples = values.loc[invalid].drop_duplicates().tolist()[:5]
        raise ValueError(
            "'sample_position' must contain positive integers; "
            f"invalid values: {examples!r}."
        )
    return numeric.astype(int)


def _compliance_status(frame: pd.DataFrame) -> pd.Categorical:
    if "sample_compliant" not in frame:
        return pd.Categorical(
            ["Unassessed"] * len(frame), categories=_STATUS_ORDER, ordered=True
        )
    compliant = frame["sample_compliant"].astype("boolean")
    if "compliance_checked" in frame:
        checked = frame["compliance_checked"].astype("boolean").fillna(False)
    else:
        checked = compliant.notna()
    status = np.where(
        ~checked,
        "Unassessed",
        np.where(compliant.eq(True).fillna(False), "Compliant", "Non-compliant"),
    )
    return pd.Categorical(status, categories=_STATUS_ORDER, ordered=True)


def _expected_timeline_times(frame: pd.DataFrame) -> pd.Series:
    expected: list[object] = []
    awakening = frame.get("awakening_time", pd.Series(index=frame.index, dtype=object))
    current_relative = (
        awakening.dropna().iloc[0] if not awakening.dropna().empty else pd.NaT
    )
    for _, row in frame.iterrows():
        schedule_type = row.get("schedule_type", pd.NA)
        absolute = row.get("scheduled_sampling_time", pd.NaT)
        interval = pd.to_numeric(
            row.get("expected_interval_min", pd.NA), errors="coerce"
        )
        if schedule_type == "absolute" and pd.notna(absolute):
            expected.append(absolute)
        elif (
            schedule_type == "relative"
            and pd.notna(current_relative)
            and pd.notna(interval)
        ):
            current_relative = current_relative + pd.to_timedelta(interval, unit="min")
            expected.append(current_relative)
        else:
            expected.append(pd.NaT)
    return pd.Series(expected, index=frame.index)


def _sample_label(position: int, scheduled_sample: object, row: pd.Series) -> str:
    label = f"{position}: {scheduled_sample}"
    recorded = row.get("recorded_sample", pd.NA)
    if pd.notna(recorded) and str(recorded) != str(scheduled_sample):
        label += f" (scanned: {recorded})"
    return label


def _get_figure_axis(
    ax: Axes | None,
    *,
    figsize: tuple[float, float],
) -> tuple[Figure, Axes]:
    if ax is None:
        return plt.subplots(figsize=figsize)
    return ax.get_figure(), ax


def _deduplicate_legend(ax: Axes) -> None:
    handles, labels = ax.get_legend_handles_labels()
    if not handles:
        return
    unique: dict[str, Any] = {}
    for handle, label in zip(handles, labels, strict=True):
        if label not in unique:
            unique[label] = handle
    ax.legend(unique.values(), unique.keys(), frameon=False, loc="best")


def _normalize_group_fields(group_by: str | Sequence[str] | None) -> list[str]:
    if group_by is None:
        return []
    if isinstance(group_by, str):
        groups = [group_by]
    elif isinstance(group_by, Sequence):
        groups = list(group_by)
    else:
        raise TypeError("'group_by' must be a string, sequence of strings, or None.")
    if not groups or any(not isinstance(group, str) or not group for group in groups):
        raise ValueError("'group_by' must contain one or more non-empty strings.")
    if len(set(groups)) != len(groups):
        raise ValueError("'group_by' must not contain duplicate fields.")
    return groups


def _validate_bootstrap_options(
    *,
    ci: float | None,
    n_boot: int,
    seed: int | None,
) -> None:
    if ci is not None:
        if isinstance(ci, bool) or not isinstance(ci, Real) or not 0 < ci < 100:
            raise ValueError(
                "'ci' must be a number strictly between 0 and 100, or None."
            )
    if isinstance(n_boot, bool) or not isinstance(n_boot, int) or n_boot < 1:
        raise ValueError("'n_boot' must be a positive integer.")
    if seed is not None and (isinstance(seed, bool) or not isinstance(seed, int)):
        raise TypeError("'seed' must be an integer or None.")


def _summarize_saliva_curve(
    frame: pd.DataFrame,
    *,
    value: str,
    groups: list[str],
    ci: float | None,
    n_boot: int,
    seed: int | None,
) -> pd.DataFrame:
    group_fields = [*groups, "sample_position"]
    records: list[dict[str, object]] = []
    iterator = (
        frame.groupby(group_fields, sort=False, dropna=False)
        if groups
        else frame.groupby("sample_position", sort=False)
    )
    for key, values in iterator:
        key_values = key if isinstance(key, tuple) else (key,)
        position = key_values[-1]
        group_values = key_values[:-1] if groups else ()
        measurements = values[value].to_numpy(dtype=float)
        record: dict[str, object] = {
            "sample_position": position,
            "time_min": values["time_min"].mean(),
            "mean": measurements.mean(),
            "ci_low": np.nan,
            "ci_high": np.nan,
            "_group": _group_label(groups, group_values),
        }
        if ci is not None and len(measurements) >= 2:
            interval = pg.compute_bootci(
                measurements,
                func="mean",
                confidence=ci / 100,
                n_boot=n_boot,
                decimals=6,
                seed=seed,
            )
            record["ci_low"], record["ci_high"] = interval
        records.append(record)
    return pd.DataFrame(records).sort_values(
        ["_group", "sample_position"], kind="stable"
    )


def _group_label(groups: Sequence[str], values: Sequence[object]) -> str:
    if not groups:
        return "All recordings"
    return " | ".join(
        f"{field}={value}" for field, value in zip(groups, values, strict=True)
    )


def _natural_sort_key(value: object) -> list[tuple[int, object]]:
    return [
        (1, int(part)) if part.isdigit() else (0, part.casefold())
        for part in re.split(r"(\d+)", str(value))
    ]
