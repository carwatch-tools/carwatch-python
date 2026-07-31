from types import SimpleNamespace

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

import carwatch as cw


def _samples() -> pd.DataFrame:
    index = pd.MultiIndex.from_tuples(
        [
            ("vp01", "D1", "tube-a"),
            ("vp01", "D1", "tube-b"),
            ("vp01", "D1", "tube-c"),
            ("vp02", "D1", "tube-x"),
            ("vp02", "D1", "tube-y"),
            ("vp02", "D1", "tube-z"),
        ],
        names=["participant", "day", "scheduled_sample"],
    )
    awakening = pd.Timestamp("2025-01-01 06:00", tz="Europe/Berlin")
    return pd.DataFrame(
        {
            "sample_position": [1, 2, 3, 1, 2, 3],
            "sampling_time": [
                awakening + pd.Timedelta(minutes=1),
                awakening + pd.Timedelta(minutes=17),
                pd.NaT,
                awakening + pd.Timedelta(minutes=0),
                awakening + pd.Timedelta(minutes=14),
                awakening + pd.Timedelta(minutes=31),
            ],
            "awakening_time": [awakening] * 6,
            "schedule_type": ["relative"] * 6,
            "expected_interval_min": [0, 15, 15, 0, 15, 15],
            "scheduled_sampling_time": [pd.NaT] * 6,
            "time_min": [1.0, 17.0, np.nan, 0.0, 14.0, 31.0],
            "time_deviation_min": [1.0, 1.0, np.nan, 0.0, -1.0, 2.0],
            "sample_compliant": pd.array(
                [True, True, False, True, True, True], dtype="boolean"
            ),
            "sample_mismatch": pd.array(
                [False, False, False, False, True, False], dtype="boolean"
            ),
            "recorded_sample": [
                "tube-a",
                "tube-b",
                pd.NA,
                "tube-x",
                "tube-z",
                "tube-z",
            ],
            "sampling_time_source": [
                "app",
                "manual_diary",
                pd.NA,
                "schedule",
                "app",
                "manual_diary",
            ],
            "awakening_type": ["spontaneous_awakening"] * 6,
            "condition": [
                "control",
                "control",
                "control",
                "stress",
                "stress",
                "stress",
            ],
            "cortisol": [3.0, 8.0, np.nan, 4.0, 10.0, 7.0],
        },
        index=index,
    )


def _study_results() -> pd.DataFrame:
    samples = _samples().loc[pd.IndexSlice[["vp01"], :, :], :]
    values: dict[tuple[str, str, str], dict[str, object]] = {}
    sample_variables = [
        "sampling_time",
        "sampling_time_source",
        "recorded_sample",
        "sample_position",
        "schedule_type",
        "expected_interval_min",
        "scheduled_sampling_time",
        "time_deviation_min",
        "sample_compliant",
    ]
    for (participant, day, sample), row in samples.iterrows():
        values.setdefault((day, "day", "awakening_time"), {})[participant] = row[
            "awakening_time"
        ]
        values.setdefault((day, "day", "awakening_type"), {})[participant] = row[
            "awakening_type"
        ]
        for variable in sample_variables:
            values.setdefault((day, sample, variable), {})[participant] = row[variable]
    result = pd.DataFrame(values)
    result.index.name = "participant"
    result.columns = pd.MultiIndex.from_tuples(
        result.columns,
        names=["day", "sample", "variable"],
    )
    return result


def test_summarize_compliance_uses_requested_index_field():
    result = cw.compliance.summarize_compliance(_samples())

    assert result.index.name == "sample_position"
    assert result.loc[1, "compliant_samples"] == 2
    assert result.loc[3, "non_compliant_samples"] == 1
    assert result.loc[3, "missing_sampling_time"] == 1
    assert result.loc[3, "compliance_rate"] == pytest.approx(0.5)


def test_summarize_compliance_counts_unassessed_samples():
    data = _samples()
    data.loc[("vp02", "D1", "tube-z"), "sample_compliant"] = pd.NA

    result = cw.compliance.summarize_compliance(data, group_by="day")

    assert result.loc["D1", "unassessed_samples"] == 1
    assert result.loc["D1", "assessed_samples"] == 5


def test_plot_sampling_timeline_returns_configured_axis():
    fig, ax = cw.plotting.plot_sampling_timeline(_samples(), "vp01", "D1")

    assert ax.get_title() == "Sampling timeline: vp01 / D1 (2025-01-01)"
    assert ax.get_ylabel() == "Scheduled sample"
    assert len(ax.collections) >= 2
    assert [text.get_text() for text in ax.texts].count("+1.0 min") == 2
    deviation_labels = [text for text in ax.texts if text.get_text() == "+1.0 min"]
    assert all(label.get_bbox_patch().get_alpha() == pytest.approx(0.78) for label in deviation_labels)
    assert "Awakening: Spontaneous awakening" in {
        text.get_text() for text in ax.texts
    }
    legends = [artist for artist in ax.get_children() if isinstance(artist, matplotlib.legend.Legend)]
    assert any(
        legend.get_title().get_text() == "Sampling-time source" for legend in legends
    )
    source_legend = next(
        legend
        for legend in legends
        if legend.get_title().get_text() == "Sampling-time source"
    )
    assert source_legend.get_frame().get_visible()
    assert all(handle.get_markerfacecolor() != "none" for handle in source_legend.legend_handles)
    assert all(legend.get_title().get_text() != "Awakening source" for legend in legends)
    plt.close(fig)


def test_plotting_kwargs_customize_or_reuse_the_axis():
    fig, supplied_axis = plt.subplots()

    returned_figure, returned_axis = cw.plotting.plot_timing_deviation(
        _samples(),
        ax=supplied_axis,
        figsize=(5, 3),
        title="Custom timing",
        xlabel="Custom samples",
        ylabel="Custom deviation",
        ylim=(-5, 5),
    )

    assert returned_figure is fig
    assert returned_axis is supplied_axis
    assert fig.get_size_inches() == pytest.approx([5, 3])
    assert returned_axis.get_title() == "Custom timing"
    assert returned_axis.get_xlabel() == "Custom samples"
    assert returned_axis.get_ylabel() == "Custom deviation"
    assert returned_axis.get_ylim() == pytest.approx((-5, 5))
    plt.close(fig)


def test_interactive_sampling_timeline_updates_participant_and_day(monkeypatch):
    widgets = pytest.importorskip("ipywidgets")
    displayed: list[object] = []
    calls: list[tuple[object, object, dict[str, object]]] = []
    figures = []
    frame = _samples().reset_index()
    second_day = frame.loc[frame["participant"].eq("vp01")].copy()
    second_day["day"] = "D2"
    data = pd.concat([frame, second_day], ignore_index=True).set_index(
        ["participant", "day", "scheduled_sample"]
    )

    def _dependencies():
        return widgets, lambda **_: None, displayed.append

    def _timeline(_data, participant, day, **kwargs):
        calls.append((participant, day, kwargs))
        figure, axis = plt.subplots()
        figures.append(figure)
        return figure, axis

    monkeypatch.setattr(cw.plotting, "_interactive_widget_dependencies", _dependencies)
    monkeypatch.setattr(cw.plotting, "plot_sampling_timeline", _timeline)

    widget = cw.plotting.interactive_sampling_timeline(
        data,
        show_expected=False,
        title="Interactive timeline",
    )

    assert isinstance(widget, widgets.VBox)
    selectors, output = widget.children
    assert isinstance(output, widgets.Output)
    participant_selector, day_selector = selectors.children
    assert participant_selector.options == (("vp01", "vp01"), ("vp02", "vp02"))
    assert day_selector.options == (("D1", "D1"), ("D2", "D2"))
    assert calls[-1] == (
        "vp01",
        "D1",
        {"show_expected": False, "title": "Interactive timeline"},
    )

    participant_selector.value = "vp02"

    assert day_selector.options == (("D1", "D1"),)
    assert calls[-1][0:2] == ("vp02", "D1")
    assert widget not in displayed
    for figure in figures:
        plt.close(figure)


def test_interactive_sampling_timeline_rejects_external_axes():
    with pytest.raises(TypeError, match="widget owns the timeline axis"):
        cw.plotting.interactive_sampling_timeline(_samples(), ax=plt.subplots()[1])


def test_interactive_sampling_timeline_reports_missing_optional_dependency(monkeypatch):
    def _missing_dependencies():
        raise ImportError("Install it with `pip install \"carwatch[interactive]\"`")

    monkeypatch.setattr(
        cw.plotting,
        "_interactive_widget_dependencies",
        _missing_dependencies,
    )

    with pytest.raises(ImportError, match=r"carwatch\[interactive\]"):
        cw.plotting.interactive_sampling_timeline(_samples())


def test_interactive_timeline_prefers_the_ipympl_canvas():
    widgets = pytest.importorskip("ipywidgets")
    canvas = widgets.Label("canvas")
    displayed: list[object] = []

    cw.plotting._display_interactive_figure(
        SimpleNamespace(canvas=canvas),
        widgets,
        displayed.append,
    )

    assert displayed == [canvas]


def test_sampling_timeline_shows_app_updated_relative_targets():
    frame = _samples().loc[pd.IndexSlice[["vp01"], :, :], :].copy()

    protocol_targets = cw.plotting._protocol_target_times(frame)
    app_targets = cw.plotting._app_target_times(frame)

    assert protocol_targets.iloc[1] == pd.Timestamp(
        "2025-01-01 06:15", tz="Europe/Berlin"
    )
    assert app_targets.iloc[1] == pd.Timestamp(
        "2025-01-01 06:16", tz="Europe/Berlin"
    )


def test_sampling_timeline_handles_a_cleared_day_without_schedule_values():
    results = _study_results()
    results[("D1", "tube-b", "sample_compliant")] = pd.array(
        [False], dtype="boolean"
    )
    cleared = cw.compliance.drop_non_compliant_samples(
        results
    )

    fig, ax = cw.plotting.plot_sampling_timeline(cleared, "vp01", "D1")

    assert ax.get_title() == "Sampling timeline: vp01 / D1"
    plt.close(fig)


@pytest.mark.parametrize("source", [pd.NA, "unsupported"])
def test_sampling_timeline_requires_known_recorded_sampling_sources(source):
    data = _samples()
    data.loc[("vp01", "D1", "tube-a"), "sampling_time_source"] = source

    with pytest.raises(ValueError, match="sampling_time_source|unsupported"):
        cw.plotting.plot_sampling_timeline(data, "vp01", "D1")


def test_sampling_timeline_requires_awakening_type_when_awakening_is_displayed():
    data = _samples().drop(columns="awakening_type")

    with pytest.raises(ValueError, match="awakening_type"):
        cw.plotting.plot_sampling_timeline(data, "vp01", "D1")


def test_plot_compliance_overview_and_timing_deviation_return_axes():
    data = _samples()
    fig_compliance, ax_compliance = cw.plotting.plot_compliance_overview(data)
    fig_heatmap, ax_heatmap = cw.plotting.plot_compliance_overview(
        data,
        view="heatmap",
    )
    fig_deviation, ax_deviation = cw.plotting.plot_timing_deviation(data)

    assert ax_compliance.get_ylim() == (0.0, 1.0)
    assert ax_heatmap.get_title() == "Day-level sampling compliance"
    assert ax_deviation.get_ylabel() == "Deviation from registered time [min]"
    assert any(np.allclose(line.get_ydata(), [0, 0]) for line in ax_deviation.lines)
    plt.close(fig_compliance)
    plt.close(fig_heatmap)
    plt.close(fig_deviation)


def test_compliance_overview_uses_within_group_status_proportions():
    fig, ax = cw.plotting.plot_compliance_overview(_samples())

    bars = ax.patches
    # Bars are drawn status-by-status. Position 1 has two compliant samples,
    # position 2 has two compliant samples, and position 3 is split equally.
    assert [bar.get_height() for bar in bars[:3]] == [1.0, 1.0, 0.5]
    assert [bar.get_height() for bar in bars[3:6]] == [0.0, 0.0, 0.5]
    assert [bar.get_height() for bar in bars[6:9]] == [0.0, 0.0, 0.0]
    plt.close(fig)


def test_quality_control_functions_accept_canonical_study_results():
    study_results = _study_results()
    expected_summary = cw.compliance.summarize_compliance(
        _samples().loc[pd.IndexSlice[["vp01"], :, :], :]
    )

    result = cw.compliance.summarize_compliance(study_results)
    fig_timeline, ax_timeline = cw.plotting.plot_sampling_timeline(
        study_results, "vp01", "D1"
    )
    fig_compliance, ax_compliance = cw.plotting.plot_compliance_overview(study_results)
    fig_deviation, ax_deviation = cw.plotting.plot_timing_deviation(study_results)

    pd.testing.assert_frame_equal(result, expected_summary)
    assert ax_timeline.get_title() == "Sampling timeline: vp01 / D1 (2025-01-01)"
    assert ax_compliance.get_ylim() == (0.0, 1.0)
    assert ax_deviation.get_ylabel() == "Deviation from registered time [min]"
    plt.close(fig_timeline)
    plt.close(fig_compliance)
    plt.close(fig_deviation)


def test_plot_saliva_curve_uses_actual_times_and_grouping():
    fig, ax = cw.plotting.plot_saliva_curve(
        _samples(),
        group_by="condition",
        n_boot=20,
    )

    assert ax.get_xlabel() == "Minutes since awakening"
    assert ax.get_ylabel() == "Cortisol"
    assert {text.get_text() for text in ax.get_legend().get_texts()} == {
        "condition=control",
        "condition=stress",
    }
    plt.close(fig)


def test_plotting_validates_absent_participant_and_empty_deviations():
    with pytest.raises(ValueError, match="No CARWatch samples"):
        cw.plotting.plot_sampling_timeline(_samples(), "vp99", "D1")
    with pytest.raises(ValueError, match="No recorded timing deviations"):
        cw.plotting.plot_timing_deviation(_samples().assign(time_deviation_min=np.nan))
