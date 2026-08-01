"""Visual quality control and saliva-response plots for CARWatch data."""

from __future__ import annotations

from collections.abc import Sequence
from numbers import Real
import re
from typing import Any, Literal

import matplotlib.pyplot as plt
from matplotlib import dates as mdates
import numpy as np
import pandas as pd
import pingouin as pg
import seaborn as sns
from matplotlib.axes import Axes
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.figure import Figure
from matplotlib.lines import Line2D

from carwatch.compliance import summarize_compliance

__all__ = [
    "interactive_sampling_timeline",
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
_TIMELINE_APP_TARGET_COLOR = "#5DADE2"
_TIMELINE_SOURCE_MARKERS = {
    "app": "o",
    "manual_diary": "s",
    "schedule": "^",
}
_TIMELINE_SOURCE_LABELS = {
    "app": "App",
    "manual_diary": "Manual diary",
    "schedule": "Schedule",
}
_TIMELINE_AWAKENING_LABELS = {
    "alarm": "Alarm",
    "spontaneous_awakening": "Spontaneous awakening",
    "manual_diary": "Manual diary",
    "manual_override": "Manual override",
}


def plot_sampling_timeline(
    data: pd.DataFrame,
    participant: object,
    day: object,
    *,
    show_expected: bool = True,
    **kwargs: Any,
) -> tuple[Figure, Axes]:
    """Plot one participant-day's awakening and sample collection timeline.

    Actual scans are coloured by their recorded compliance status and shaped
    by timestamp provenance: app scans are circles, manual-diary values are
    squares, and schedule-derived values are upward triangles. A hollow grey
    marker shows the protocol target time calculated from the registered
    schedule. For relative schedules, a light-blue hollow diamond additionally
    shows the app-updated target time: after every successful scan, CARWatch
    schedules the next alarm relative to that recorded scan. Arrows and signed
    deviation labels use this app-updated target, matching the stored
    compliance result.
    Cross markers identify scheduled/recorded sample mismatches. Missing scans
    remain visible as a red cross at their protocol target time.

    Parameters
    ----------
    data
        Canonical Study Results, a long sample table returned by
        :func:`carwatch.logs.extract_sample_events_from_summary`, or
        :func:`carwatch.merge_saliva`.
    participant, day
        Exact participant and canonical-day identifiers to display.
    show_expected
        Whether to show protocol and app-updated target times reconstructed
        from the stored registration schedule. If a target cannot be
        reconstructed for a sample, its actual scan remains displayed.
    **kwargs
        Basic figure and axis customization. Supported keys are ``ax``
        (an existing :class:`matplotlib.axes.Axes`), ``figsize`` (width,
        height in inches), ``title``, ``xlabel``, ``ylabel``, ``xlim``, and
        ``ylim``. ``figsize`` also resizes the figure when ``ax`` is supplied.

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
            "sample_mismatch",
            "recorded_sample",
            "sampling_time_source",
            "awakening_type",
            "date",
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
    selected["_protocol_target_time"] = _protocol_target_times(selected)
    selected["_app_target_time"] = _app_target_times(selected)
    selected["_sampling_time_source"] = _timeline_sampling_sources(selected)

    fig, ax, created_axis, axis_options = _get_figure_axis(
        kwargs, figsize=(9, 0.9 * len(selected) + 3.7)
    )
    protocol_targets = selected.dropna(subset=["_protocol_target_time"])
    if show_expected and not protocol_targets.empty:
        ax.scatter(
            protocol_targets["_protocol_target_time"],
            protocol_targets["sample_position"],
            marker="o",
            s=80,
            facecolors="white",
            edgecolors="0.35",
            linewidths=1.4,
            label="Protocol target time",
            zorder=3,
        )

    updated_targets = selected.loc[
        selected["_app_target_time"].notna()
        & (
            selected["_protocol_target_time"].isna()
            | selected["_app_target_time"].ne(selected["_protocol_target_time"])
        )
    ]
    if show_expected and not updated_targets.empty:
        ax.scatter(
            updated_targets["_app_target_time"],
            updated_targets["sample_position"],
            marker="D",
            s=64,
            facecolors="white",
            edgecolors=_TIMELINE_APP_TARGET_COLOR,
            linewidths=1.2,
            label="App-updated target time",
            zorder=3.5,
        )

    actual = selected.dropna(subset=["sampling_time"])
    if not actual.empty:
        if show_expected:
            _add_timing_connectors(ax, actual)
        for source, marker in _TIMELINE_SOURCE_MARKERS.items():
            source_data = actual.loc[actual["_sampling_time_source"].eq(source)]
            if source_data.empty:
                continue
            sns.scatterplot(
                data=source_data,
                x="sampling_time",
                y="sample_position",
                hue="_status",
                hue_order=_STATUS_ORDER,
                palette=_STATUS_COLORS,
                marker=marker,
                legend=False,
                s=95,
                edgecolor="black",
                linewidth=0.55,
                ax=ax,
                zorder=4,
            )
        if "sample_mismatch" in actual:
            mismatched = actual.loc[
                actual["sample_mismatch"].astype("boolean").fillna(False)
            ]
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
                    zorder=5,
                )

    missing = selected.loc[
        selected["sampling_time"].isna() & selected["_protocol_target_time"].notna()
    ]
    if show_expected and not missing.empty:
        ax.scatter(
            missing["_protocol_target_time"],
            missing["sample_position"],
            marker="x",
            s=85,
            linewidths=1.6,
            color=_STATUS_COLORS["Non-compliant"],
            label="Missing sampling event",
            zorder=5,
        )

    awakening = selected.get("awakening_time", pd.Series(dtype="datetime64[ns]"))
    awakening = awakening.dropna()
    if not awakening.empty:
        awakening_type = _format_awakening_type(_timeline_awakening_type(selected))
        awakening_label = f"Awakening: {awakening_type}"
        ax.axvline(
            awakening.iloc[0],
            color="#264653",
            linestyle="--",
            linewidth=1.5,
            label=awakening_label,
            zorder=1,
        )
        ax.annotate(
            awakening_label,
            xy=(awakening.iloc[0], 1),
            xycoords=("data", "axes fraction"),
            xytext=(5, -5),
            textcoords="offset points",
            ha="left",
            va="top",
            color="#264653",
            fontsize="small",
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.8},
            zorder=6,
        )

    labels = selected.apply(
        lambda row: _sample_label(row["sample_position"], row["scheduled_sample"], row),
        axis=1,
    )
    ax.set_yticks(selected["sample_position"])
    ax.set_yticklabels(labels)
    ax.set_ylim(len(selected) + 0.35, 0.45)
    collection_date = _timeline_collection_date(selected)
    title = f"Sampling timeline: {participant} / {day}"
    if collection_date is not None:
        title += f" ({collection_date:%Y-%m-%d})"
        ax.xaxis.set_major_formatter(
            mdates.DateFormatter("%H:%M", tz=collection_date.tz)
        )
    _apply_axis_options(
        ax,
        axis_options,
        title=title,
        xlabel="Local collection time",
        ylabel="Scheduled sample",
    )
    ax.grid(axis="x", color="0.9")
    sns.despine(ax=ax, left=True)
    _add_timeline_legends(ax)
    if created_axis:
        fig.subplots_adjust(bottom=0.23)
    return fig, ax


def interactive_sampling_timeline(
    data: pd.DataFrame,
    *,
    show_expected: bool = True,
    **kwargs: Any,
) -> Any:
    """Display an interactive participant-day sampling timeline in Jupyter.

    The widget exposes participant and canonical-day dropdowns. Day choices
    update to the days available for the selected participant. Each selection
    redraws :func:`plot_sampling_timeline` in the widget output area.

    Parameters
    ----------
    data
        Canonical Study Results or the long sample table accepted by
        :func:`plot_sampling_timeline`.
    show_expected
        Whether to show protocol and app-updated target times.
    **kwargs
        Styling options forwarded to :func:`plot_sampling_timeline`, including
        ``figsize``, ``title``, ``xlabel``, ``ylabel``, ``xlim``, and ``ylim``.
        ``ax`` is not supported because the widget owns the display axis.

    Returns
    -------
    ipywidgets.VBox
        The widget containing the selectors and timeline output.

    Raises
    ------
    ImportError
        If the optional interactive dependency is unavailable. Install it with
        ``pip install \"carwatch[interactive]\"`` or
        ``uv add \"carwatch[interactive]\"``.
    ValueError
        If no participant-day combinations are available in ``data``.

    Notes
    -----
    This function is for IPython/Jupyter environments. Display the returned
    widget with :func:`IPython.display.display`, or leave the function call as
    the final expression in a notebook cell.

    """
    if "ax" in kwargs:
        raise TypeError(
            "'ax' is not supported by 'interactive_sampling_timeline'; "
            "the widget owns the timeline axis."
        )
    if not isinstance(show_expected, bool):
        raise TypeError("'show_expected' must be a boolean.")
    widgets, clear_output, display = _interactive_widget_dependencies()
    frame = _plot_frame(
        data,
        required=[
            "participant",
            "day",
            "scheduled_sample",
            "sample_position",
            "sampling_time",
        ],
    )
    pairs = frame.loc[:, ["participant", "day"]].dropna().drop_duplicates()
    if pairs.empty:
        raise ValueError(
            "Interactive sampling timelines require at least one participant-day "
            "combination."
        )
    participants = sorted(pairs["participant"].tolist(), key=_natural_sort_key)
    participant_options = _widget_options(participants)
    participant_dropdown = widgets.Dropdown(
        options=participant_options,
        value=participant_options[0][1],
        description="Participant:",
    )
    day_dropdown = widgets.Dropdown(description="Day:")
    output = widgets.Output()
    current_figure: Figure | None = None
    updating_days = False

    def _days_for(participant: object) -> list[object]:
        values = pairs.loc[pairs["participant"].eq(participant), "day"].tolist()
        return sorted(values, key=_natural_sort_key)

    def _redraw() -> None:
        nonlocal current_figure
        with output:
            clear_output(wait=True)
            if current_figure is not None:
                plt.close(current_figure)
            # IPyMPL automatically displays newly created figures while
            # Matplotlib is interactive. The widget owns this output area, so
            # suppress that implicit display and add its canvas exactly once.
            with plt.ioff():
                current_figure, _ = plot_sampling_timeline(
                    data,
                    participant_dropdown.value,
                    day_dropdown.value,
                    show_expected=show_expected,
                    **kwargs,
                )
            _display_interactive_figure(current_figure, widgets, display)

    def _update_days(*_: Any) -> None:
        nonlocal updating_days
        updating_days = True
        options = _widget_options(_days_for(participant_dropdown.value))
        day_dropdown.options = options
        day_dropdown.value = options[0][1]
        updating_days = False
        _redraw()

    def _on_day_change(*_: Any) -> None:
        if not updating_days:
            _redraw()

    participant_dropdown.observe(_update_days, names="value")
    day_dropdown.observe(_on_day_change, names="value")
    _update_days()
    widget = widgets.VBox([widgets.HBox([participant_dropdown, day_dropdown]), output])
    return widget


def plot_compliance_overview(
    data: pd.DataFrame,
    *,
    by: str = "sample_position",
    view: Literal["proportion", "heatmap"] = "proportion",
    **kwargs: Any,
) -> tuple[Figure, Axes]:
    """Plot the proportion of compliant, non-compliant, and unassessed samples.

    Parameters
    ----------
    data
        Canonical Study Results, a long sample table returned by
        :func:`carwatch.logs.extract_sample_events_from_summary`, or
        :func:`carwatch.merge_saliva`.
    by
        Column or index-level field defining the displayed groups. The default
        is the metadata-derived ``sample_position``. Common alternatives are
        ``"day"`` and ``"study_name"``.
    view
        ``"proportion"`` (default) draws the sample-status composition within
        each ``by`` group. ``"heatmap"`` draws one participant-by-day tile:
        a day is non-compliant when any checked sample failed, unassessed when
        no sample failed but at least one was not checked, and compliant
        otherwise. The ``by`` argument is ignored for the heatmap.
    **kwargs
        Basic figure and axis customization. Supported keys are ``ax``,
        ``figsize``, ``title``, ``xlabel``, ``ylabel``, ``xlim``, and ``ylim``.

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
        return _plot_compliance_heatmap(data, **kwargs)
    summary = summarize_compliance(data, group_by=by)
    fig, ax, _, axis_options = _get_figure_axis(kwargs, figsize=(7, 4.5))
    proportions = pd.DataFrame(
        {
            "Compliant": summary["compliant_samples"],
            "Non-compliant": summary["non_compliant_samples"],
            "Unassessed": summary["unassessed_samples"],
        }
    ).div(summary["total_samples"], axis="index")
    positions = np.arange(len(proportions))
    bottom = np.zeros(len(proportions), dtype=float)
    for status in _STATUS_ORDER:
        values = proportions[status].to_numpy(dtype=float)
        ax.bar(
            positions,
            values,
            bottom=bottom,
            width=0.82,
            color=_STATUS_COLORS[status],
            label=status,
        )
        bottom += values
    ax.set_xticks(positions)
    ax.set_xticklabels([str(value) for value in proportions.index])
    ax.set_ylim(0, 1)
    _apply_axis_options(
        ax,
        axis_options,
        title=f"Sampling compliance (N = {int(summary['total_samples'].sum())})",
        xlabel=by.replace("_", " ").title(),
        ylabel="Proportion of samples",
    )
    legend = ax.get_legend()
    if legend is not None:
        legend.set_title("Compliance status")
    sns.despine(ax=ax)
    return fig, ax


def _plot_compliance_heatmap(
    data: pd.DataFrame,
    **kwargs: Any,
) -> tuple[Figure, Axes]:
    frame = _plot_frame(
        data,
        required=["participant", "day", "sample_compliant"],
        optional=[],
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
    fig, ax, _, axis_options = _get_figure_axis(
        kwargs,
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
        # The heatmap can be tall when many participants are shown. Keep this
        # categorical key compact instead of matching the heatmap height.
        cbar_kws={"ticks": [-1, 0, 1], "shrink": 0.35, "aspect": 12, "pad": 0.02},
        ax=ax,
    )
    colorbar = heatmap.collections[0].colorbar
    colorbar.set_ticklabels(["Non-compliant", "Unassessed", "Compliant"])
    colorbar.ax.tick_params(labelsize="small", length=2, pad=2)
    _apply_axis_options(
        ax,
        axis_options,
        title="Day-level sampling compliance",
        xlabel="Canonical study day",
        ylabel="Participant",
    )
    return fig, ax


def plot_timing_deviation(
    data: pd.DataFrame,
    *,
    by: str = "sample_position",
    **kwargs: Any,
) -> tuple[Figure, Axes]:
    """Plot signed deviations from the registered sampling schedule.

    Negative values indicate earlier collection and positive values later
    collection. Each point is a recorded sample; the boxplot provides a compact
    distribution summary without hiding individual recordings.

    Parameters
    ----------
    data
        Canonical Study Results or a long sample table containing
        ``time_deviation_min``. It is provided by registration-aware conversion
        with compliance checking enabled.
    by
        Column or index-level field defining the displayed groups. The default
        is ``sample_position``.
    **kwargs
        Basic figure and axis customization. Supported keys are ``ax``,
        ``figsize``, ``title``, ``xlabel``, ``ylabel``, ``xlim``, and ``ylim``.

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
    fig, ax, _, axis_options = _get_figure_axis(kwargs, figsize=(7, 4.5))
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
    _apply_axis_options(
        ax,
        axis_options,
        title="Sampling-time deviation",
        xlabel=by.replace("_", " ").title(),
        ylabel="Deviation from registered time [min]",
    )
    sns.despine(ax=ax)
    return fig, ax


def plot_saliva_curve(
    data: pd.DataFrame,
    *,
    value: str = "cortisol",
    participant: object | None = None,
    day: object | None = None,
    group_by: str | Sequence[str] | None = None,
    ci: float | None = 95,
    n_boot: int = 1_000,
    seed: int | None = 0,
    show_individual: bool = True,
    **kwargs: Any,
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
    ci
        Bootstrap confidence level from 0 to 100, or ``None`` to omit bands.
    n_boot
        Number of Pingouin bootstrap resamples used for each confidence band.
    seed
        Random seed for reproducible bootstrap confidence intervals. Set to
        ``None`` for a different interval on each run.
    show_individual
        Whether to draw faint participant-day curves behind group means.
    **kwargs
        Basic figure and axis customization. Supported keys are ``ax``,
        ``figsize``, ``title``, ``xlabel``, ``ylabel``, ``xlim``, and ``ylim``.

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

    fig, ax, _, axis_options = _get_figure_axis(kwargs, figsize=(7.5, 4.8))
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

    _apply_axis_options(
        ax,
        axis_options,
        title="Saliva response curve",
        xlabel="Minutes since awakening",
        ylabel=value.replace("_", " ").title(),
    )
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
    data = _as_sample_dataframe(data)
    fields = [*required, *[field for field in optional if field not in required]]
    frame = pd.DataFrame(index=range(len(data)))
    for field in fields:
        if _has_field(data, field):
            frame[field] = _field_values(data, field).to_numpy()
        elif field in required:
            raise ValueError(f"CARWatch plotting data require {field!r}.")
    return frame


def _as_sample_dataframe(data: pd.DataFrame) -> pd.DataFrame:
    """Return canonical Study Results as the standard long sample view."""
    if not isinstance(data, pd.DataFrame):
        raise TypeError("'data' must be a pandas DataFrame.")
    if not isinstance(data.columns, pd.MultiIndex):
        return data
    from carwatch.logs import extract_sample_events_from_summary

    return extract_sample_events_from_summary(data)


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
    status = np.where(
        compliant.isna(),
        "Unassessed",
        np.where(compliant.eq(True).fillna(False), "Compliant", "Non-compliant"),
    )
    return pd.Categorical(status, categories=_STATUS_ORDER, ordered=True)


def _timeline_sampling_sources(frame: pd.DataFrame) -> pd.Series:
    """Validate and return timestamp provenance for displayed sample events."""
    recorded = frame["sampling_time"].notna()
    if not recorded.any():
        return pd.Series(pd.NA, index=frame.index, dtype="string")
    if "sampling_time_source" not in frame:
        raise ValueError(
            "Timeline plots require 'sampling_time_source' for every recorded "
            "sampling time. Recreate complete Study Results from the raw logs."
        )
    sources = frame["sampling_time_source"].astype("string")
    missing = recorded & sources.isna()
    if missing.any():
        samples = frame.loc[missing, "scheduled_sample"].astype(str).tolist()
        raise ValueError(
            "Timeline plots require 'sampling_time_source' for every recorded "
            f"sampling time; missing for scheduled samples {samples!r}."
        )
    invalid = recorded & ~sources.isin(_TIMELINE_SOURCE_MARKERS)
    if invalid.any():
        values = sources.loc[invalid].drop_duplicates().tolist()
        raise ValueError(
            "Timeline plots received unsupported sampling-time sources "
            f"{values!r}. Expected {list(_TIMELINE_SOURCE_MARKERS)!r}."
        )
    return sources


def _timeline_awakening_type(frame: pd.DataFrame) -> str:
    """Return the required provenance label for the displayed awakening time."""
    if "awakening_type" not in frame:
        raise ValueError(
            "Timeline plots require 'awakening_type' when an awakening time is "
            "displayed. Recreate complete Study Results from the raw logs."
        )
    values = frame["awakening_type"].astype("string").dropna().drop_duplicates()
    if len(values) != 1:
        raise ValueError(
            "Timeline plots require exactly one non-missing 'awakening_type' for "
            "a displayed awakening time."
        )
    return str(values.iloc[0])


def _format_awakening_type(value: str) -> str:
    """Return a participant-facing label for an awakening-time source."""
    return _TIMELINE_AWAKENING_LABELS.get(value, value.replace("_", " ").capitalize())


def _timeline_collection_date(frame: pd.DataFrame) -> pd.Timestamp | None:
    """Return the local collection date used in a timeline title and tick labels."""
    for field in (
        "date",
        "awakening_time",
        "sampling_time",
        "_protocol_target_time",
        "_app_target_time",
    ):
        if field not in frame:
            continue
        values = pd.to_datetime(frame[field], errors="coerce").dropna()
        if not values.empty:
            return pd.Timestamp(values.iloc[0]).normalize()
    return None


def _protocol_target_times(frame: pd.DataFrame) -> pd.Series:
    """Return static targets calculated directly from the registration schedule."""
    targets: list[object] = []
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
        if (
            schedule_type is not pd.NA
            and schedule_type == "absolute"
            and pd.notna(absolute)
        ):
            targets.append(absolute)
        elif (
            schedule_type is not pd.NA
            and schedule_type == "relative"
            and pd.notna(current_relative)
            and pd.notna(interval)
        ):
            current_relative = current_relative + pd.to_timedelta(interval, unit="min")
            targets.append(current_relative)
        else:
            targets.append(pd.NaT)
    return pd.Series(targets, index=frame.index)


def _app_target_times(frame: pd.DataFrame) -> pd.Series:
    """Return targets used by CARWatch after each successful relative scan.

    The first relative target is anchored to awakening. Each later target is
    anchored to the preceding recorded relative sample, exactly as the app
    schedules its next alarm. A missing relative scan breaks that chain, so no
    later adaptive target is inferred until a new supported schedule begins.
    """
    targets: list[object] = []
    awakening = frame.get("awakening_time", pd.Series(index=frame.index, dtype=object))
    previous_relative_time = (
        awakening.dropna().iloc[0] if not awakening.dropna().empty else pd.NaT
    )
    for _, row in frame.iterrows():
        schedule_type = row.get("schedule_type", pd.NA)
        absolute = row.get("scheduled_sampling_time", pd.NaT)
        interval = pd.to_numeric(
            row.get("expected_interval_min", pd.NA), errors="coerce"
        )
        if (
            schedule_type is not pd.NA
            and schedule_type == "absolute"
            and pd.notna(absolute)
        ):
            targets.append(absolute)
            continue
        if schedule_type is pd.NA or schedule_type != "relative":
            targets.append(pd.NaT)
            continue

        if pd.notna(previous_relative_time) and pd.notna(interval):
            targets.append(
                previous_relative_time + pd.to_timedelta(interval, unit="min")
            )
        else:
            targets.append(pd.NaT)

        sampling_time = row.get("sampling_time", pd.NaT)
        previous_relative_time = sampling_time if pd.notna(sampling_time) else pd.NaT
    return pd.Series(targets, index=frame.index)


def _add_timing_connectors(ax: Axes, actual: pd.DataFrame) -> None:
    """Draw app-target-to-recorded arrows and their signed time deviations."""
    paired = actual.dropna(subset=["_app_target_time"])
    for _, row in paired.iterrows():
        planned = row["_app_target_time"]
        recorded = row["sampling_time"]
        position = row["sample_position"]
        status = str(row["_status"])
        color = _STATUS_COLORS.get(status, "0.45")
        deviation_min = float(
            (pd.Timestamp(recorded) - pd.Timestamp(planned)).total_seconds() / 60
        )
        if not np.isclose(deviation_min, 0.0):
            ax.annotate(
                "",
                xy=(recorded, position),
                xytext=(planned, position),
                arrowprops={
                    "arrowstyle": "->",
                    "color": color,
                    "linewidth": 1.25,
                    "shrinkA": 7,
                    "shrinkB": 7,
                },
                zorder=2,
            )
            midpoint = (
                pd.Timestamp(planned)
                + (pd.Timestamp(recorded) - pd.Timestamp(planned)) / 2
            )
            ax.annotate(
                _format_timing_deviation(deviation_min),
                xy=(midpoint, position),
                xytext=(0, -11),
                textcoords="offset points",
                ha="center",
                va="top",
                color=color,
                fontsize="small",
                bbox={
                    "facecolor": "white",
                    "edgecolor": "none",
                    "alpha": 0.78,
                    "boxstyle": "round,pad=0.12",
                },
                zorder=5,
            )


def _format_timing_deviation(deviation_min: float) -> str:
    if abs(deviation_min) < 1:
        return f"{deviation_min * 60:+.0f} s"
    return f"{deviation_min:+.1f} min"


def _sample_label(position: int, scheduled_sample: object, row: pd.Series) -> str:
    label = f"{position}: {scheduled_sample}"
    recorded = row.get("recorded_sample", pd.NA)
    if pd.notna(recorded) and str(recorded) != str(scheduled_sample):
        label += f" (scanned: {recorded})"
    return label


def _get_figure_axis(
    kwargs: dict[str, Any],
    *,
    figsize: tuple[float, float],
) -> tuple[Figure, Axes, bool, dict[str, Any]]:
    """Create or reuse an axis and extract common plotting keyword arguments."""
    ax = kwargs.pop("ax", None)
    requested_figsize = kwargs.pop("figsize", figsize)
    axis_options = {
        key: kwargs.pop(key)
        for key in ("title", "xlabel", "ylabel", "xlim", "ylim")
        if key in kwargs
    }
    if kwargs:
        unexpected = ", ".join(repr(key) for key in sorted(kwargs))
        raise TypeError(f"Unexpected plotting keyword argument(s): {unexpected}.")
    if not isinstance(requested_figsize, Sequence) or len(requested_figsize) != 2:
        raise TypeError("'figsize' must be a two-element (width, height) sequence.")
    if any(not isinstance(value, Real) or value <= 0 for value in requested_figsize):
        raise ValueError("'figsize' values must be positive numbers.")
    figure_size = (float(requested_figsize[0]), float(requested_figsize[1]))
    if ax is None:
        fig, ax = plt.subplots(figsize=figure_size)
        return fig, ax, True, axis_options
    if not isinstance(ax, Axes):
        raise TypeError("'ax' must be a matplotlib.axes.Axes instance.")
    fig = ax.get_figure()
    fig.set_size_inches(figure_size, forward=True)
    return fig, ax, False, axis_options


def _apply_axis_options(
    ax: Axes,
    options: dict[str, Any],
    *,
    title: str,
    xlabel: str,
    ylabel: str,
) -> None:
    """Apply default or explicitly supplied text and limits to a plotting axis."""
    ax.set_title(options.get("title", title))
    ax.set_xlabel(options.get("xlabel", xlabel))
    ax.set_ylabel(options.get("ylabel", ylabel))
    if "xlim" in options:
        ax.set_xlim(options["xlim"])
    if "ylim" in options:
        ax.set_ylim(options["ylim"])


def _deduplicate_legend(ax: Axes) -> None:
    handles, labels = ax.get_legend_handles_labels()
    if not handles:
        return
    unique: dict[str, Any] = {}
    for handle, label in zip(handles, labels, strict=True):
        if label not in unique:
            unique[label] = handle
    ax.legend(unique.values(), unique.keys(), frameon=False, loc="best")


def _add_timeline_legends(ax: Axes) -> None:
    """Add independent legends for timing/compliance and timestamp provenance."""
    handles, labels = ax.get_legend_handles_labels()
    unique: dict[str, Any] = {}
    for handle, label in zip(handles, labels, strict=True):
        if label.startswith("Awakening: "):
            continue
        if label not in unique:
            unique[label] = handle
    for status in _STATUS_ORDER:
        unique[status] = Line2D(
            [],
            [],
            marker="o",
            linestyle="",
            markerfacecolor=_STATUS_COLORS[status],
            markeredgecolor="black",
            markersize=7,
            label=status,
        )
    timing_legend = ax.legend(
        unique.values(),
        unique.keys(),
        frameon=True,
        facecolor="white",
        edgecolor="0.8",
        framealpha=0.95,
        loc="upper right",
    )
    ax.add_artist(timing_legend)
    source_handles = [
        Line2D(
            [],
            [],
            marker=marker,
            linestyle="",
            markerfacecolor="0.75",
            markeredgecolor="0.2",
            markersize=7,
            label=_TIMELINE_SOURCE_LABELS[source],
        )
        for source, marker in _TIMELINE_SOURCE_MARKERS.items()
    ]
    ax.legend(
        handles=source_handles,
        title="Sampling-time source",
        frameon=True,
        facecolor="white",
        edgecolor="0.8",
        framealpha=0.95,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.15),
        ncol=3,
        columnspacing=1.4,
        handletextpad=0.6,
        borderaxespad=0.3,
    )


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


def _widget_options(values: Sequence[object]) -> list[tuple[str, object]]:
    """Create uniquely labelled dropdown options while preserving their values."""
    return [(str(value), value) for value in dict.fromkeys(values)]


def _interactive_widget_dependencies() -> tuple[Any, Any, Any]:
    """Lazily import the optional IPython widget dependencies."""
    try:
        import ipywidgets as widgets
        from IPython.display import clear_output, display
    except ImportError as exc:
        raise ImportError(
            "Interactive CARWatch plots require the optional 'interactive' extra. "
            'Install it with `pip install "carwatch[interactive]"` or '
            '`uv add "carwatch[interactive]"`. '
        ) from exc
    return widgets, clear_output, display


def _display_interactive_figure(figure: Figure, widgets: Any, display: Any) -> None:
    """Display an IPyMPL canvas directly and retain a static-backend fallback."""
    canvas = figure.canvas
    if isinstance(canvas, widgets.Widget):
        display(canvas)
    else:
        display(figure)
