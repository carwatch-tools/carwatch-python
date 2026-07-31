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
            "time_deviation_min": [1.0, 2.0, np.nan, 0.0, -1.0, 1.0],
            "sample_compliant": pd.array(
                [True, True, False, True, True, True], dtype="boolean"
            ),
            "compliance_checked": pd.array(
                [True, True, True, True, True, True], dtype="boolean"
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


def test_summarize_compliance_uses_requested_index_field():
    result = cw.summarize_compliance(_samples())

    assert result.index.name == "sample_position"
    assert result.loc[1, "compliant_samples"] == 2
    assert result.loc[3, "non_compliant_samples"] == 1
    assert result.loc[3, "missing_sampling_time"] == 1
    assert result.loc[3, "compliance_rate"] == pytest.approx(0.5)


def test_summarize_compliance_counts_unassessed_samples():
    data = _samples()
    data.loc[("vp02", "D1", "tube-z"), "compliance_checked"] = False

    result = cw.summarize_compliance(data, group_by="day")

    assert result.loc["D1", "unassessed_samples"] == 1
    assert result.loc["D1", "assessed_samples"] == 5


def test_plot_sampling_timeline_returns_configured_axis():
    fig, ax = cw.plotting.plot_sampling_timeline(_samples(), "vp01", "D1")

    assert ax.get_title() == "Sampling timeline: vp01 / D1"
    assert ax.get_ylabel() == "Scheduled sample"
    assert len(ax.collections) >= 2
    plt.close(fig)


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
