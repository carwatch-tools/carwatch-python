from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from pandas.testing import assert_frame_equal

import carwatch as cw
import carwatch.saliva.metrics as saliva_metrics
from carwatch.exceptions import SchemaError


def saliva_data(include_s0=False):
    samples = ["S0", "S1", "S2", "S3", "S4"] if include_s0 else ["S1", "S2", "S3", "S4"]
    times = [-10, 0, 10, 20, 30] if include_s0 else [0, 10, 20, 30]
    index = pd.MultiIndex.from_product(
        [["VP01", "VP02"], ["D1"], samples],
        names=["participant", "day", "scheduled_sample"],
    )
    values = (
        [5, 1, 3, 2, 4, 10, 12, 8, 6, 4] if include_s0 else [1, 3, 2, 4, 10, 12, 8, 6]
    )
    return pd.DataFrame(
        {
            "cortisol": values,
            "amylase": np.asarray(values) * 10,
            "time_min": times * 2,
        },
        index=index,
    )


def carwatch_saliva_data():
    index = pd.MultiIndex.from_tuples(
        [
            ("VP01", "D1", "tube-x"),
            ("VP01", "D1", "baseline"),
            ("VP01", "D1", "17"),
            ("VP01", "D1", "tube-q"),
            ("VP01", "D2", "other-4"),
            ("VP01", "D2", "other-3"),
            ("VP01", "D2", "other-2"),
            ("VP01", "D2", "other-1"),
        ],
        names=["participant", "day", "scheduled_sample"],
    )
    return pd.DataFrame(
        {
            "sample_position": [1, 2, 3, 4, 4, 3, 2, 1],
            "recorded_sample": [
                "tube-x",
                "baseline",
                "17",
                "tube-q",
                "other-4",
                "other-3",
                "other-2",
                "other-1",
            ],
            "time_min": [0, 10, 20, 30, 30, 20, 10, 0],
            "sampling_time": pd.to_datetime(
                [
                    "2025-01-01 06:00:00+01:00",
                    "2025-01-01 06:10:00+01:00",
                    "2025-01-01 06:20:00+01:00",
                    "2025-01-01 06:30:00+01:00",
                    "2025-01-02 06:30:00+01:00",
                    "2025-01-02 06:20:00+01:00",
                    "2025-01-02 06:10:00+01:00",
                    "2025-01-02 06:00:00+01:00",
                ]
            ),
            "cortisol": [1, 3, 2, 4, 8, 6, 12, 10],
        },
        index=index,
    )


def test_auc_matches_pruessner_examples():
    index = pd.MultiIndex.from_product(
        [["P1", "P2"], ["S1", "S2", "S3", "S4", "S5"]],
        names=["participant", "scheduled_sample"],
    )
    data = pd.DataFrame(
        {
            "cortisol": [3.5, 7, 14, 7, 10] * 2,
            "time_min": [1, 2, 3, 4, 5, 0, 10, 15, 30, 45],
        },
        index=index,
    )

    result = cw.saliva.auc(data)

    assert result.loc["P1", "cortisol_auc_g"] == pytest.approx(34.75)
    assert result.loc["P1", "cortisol_auc_i"] == pytest.approx(20.75)
    assert result.loc["P2", "cortisol_auc_g"] == pytest.approx(390)
    assert result.loc["P2", "cortisol_auc_i"] == pytest.approx(232.5)


def test_auc_supports_individual_times_and_multiday_index():
    result = cw.saliva.auc(saliva_data())

    assert result.index.names == ["participant", "day"]
    assert result.loc[("VP01", "D1"), "cortisol_auc_g"] == pytest.approx(75)
    assert result.loc[("VP02", "D1"), "cortisol_auc_i"] == pytest.approx(-20)


def test_auc_uses_explicit_times_and_computes_post_auc():
    result = cw.saliva.auc(
        saliva_data(),
        sample_times=[-10, 0, 10, 20],
        compute_auc_post=True,
    )

    assert "cortisol_auc_i_post" in result
    assert result.loc[("VP01", "D1"), "cortisol_auc_i_post"] == pytest.approx(-5)


def test_auc_returns_nan_for_incomplete_curve():
    data = saliva_data()
    data.loc[("VP01", "D1", "S2"), "cortisol"] = np.nan

    result = cw.saliva.auc(data)

    assert pd.isna(result.loc[("VP01", "D1"), "cortisol_auc_g"])
    assert not pd.isna(result.loc[("VP02", "D1"), "cortisol_auc_g"])


def test_auc_rejects_non_increasing_time():
    data = saliva_data()
    data.loc[("VP01", "D1"), "time_min"] = [0, 10, 10, 30]

    with pytest.raises(ValueError, match="strictly increasing"):
        cw.saliva.auc(data)


def test_slope_by_label_and_index():
    by_label = cw.saliva.slope(saliva_data(), sample_labels=("S1", "S4"))
    by_index = cw.saliva.slope(saliva_data(), sample_idx=(0, -1))

    assert_frame_equal(by_label, by_index)
    assert by_label.loc[("VP01", "D1"), "cortisol_slopeS1S4"] == pytest.approx(0.1)


def test_basic_response_features():
    data = saliva_data()

    assert cw.saliva.initial_value(data)["cortisol_ini_val"].tolist() == [1, 10]
    assert cw.saliva.max_value(data)["cortisol_max_val"].tolist() == [4, 12]
    assert cw.saliva.max_increase(data)["cortisol_max_inc"].tolist() == [3, 2]
    assert cw.saliva.max_increase(data, percent=True)[
        "cortisol_max_inc_percent"
    ].tolist() == [300, 20]


def test_remove_s0_changes_feature_baseline():
    data = saliva_data(include_s0=True)

    assert cw.saliva.initial_value(data)["cortisol_ini_val"].tolist() == [5, 10]
    assert cw.saliva.initial_value(data, remove_s0=True)[
        "cortisol_ini_val"
    ].tolist() == [1, 12]


def test_compute_features_returns_common_feature_set():
    result = cw.saliva.compute_features(saliva_data())

    assert result.columns.tolist() == [
        "cortisol_auc_g",
        "cortisol_auc_i",
        "cortisol_ini_val",
        "cortisol_max_val",
        "cortisol_max_inc",
        "cortisol_slopeS1S4",
    ]


def test_compute_features_prepares_each_curve_once(monkeypatch):
    prepare_data = saliva_metrics._prepare_data
    call_count = 0

    def counted_prepare_data(*args, **kwargs):
        nonlocal call_count
        call_count += 1
        return prepare_data(*args, **kwargs)

    monkeypatch.setattr(saliva_metrics, "_prepare_data", counted_prepare_data)

    cw.saliva.compute_features(
        saliva_data(),
        slope_pairs=[("S1", "S2"), ("S2", "S4")],
    )

    assert call_count == 1


def test_compute_features_supports_explicit_column_fields():
    data = saliva_data().reset_index()

    result = cw.saliva.compute_features(
        data,
        group_levels=["participant", "day"],
        sample_level="scheduled_sample",
    )

    assert result.index.names == ["participant", "day"]
    assert result.loc[("VP01", "D1"), "cortisol_auc_g"] == pytest.approx(75)


def test_compute_features_supports_mixed_fields_and_extra_group():
    data = saliva_data().reset_index("scheduled_sample")
    data["condition"] = ["control"] * 4 + ["intervention"] * 4

    result = cw.saliva.compute_features(
        data,
        group_levels=["participant", "day", "condition"],
        sample_level="scheduled_sample",
    )

    assert result.index.names == ["participant", "day", "condition"]
    assert result.loc[("VP01", "D1", "control"), "cortisol_auc_g"] == pytest.approx(75)
    assert result.loc[
        ("VP02", "D1", "intervention"), "cortisol_auc_g"
    ] == pytest.approx(280)


def test_compute_features_from_carwatch_uses_sample_positions():
    result = cw.saliva.compute_features_from_carwatch(carwatch_saliva_data())

    assert result.index.names == ["participant", "day"]
    assert result.loc[("VP01", "D1"), "cortisol_auc_g"] == pytest.approx(75)
    assert result.loc[("VP01", "D2"), "cortisol_auc_g"] == pytest.approx(270)
    assert "cortisol_slope14" in result


def test_compute_features_from_carwatch_supports_position_index_and_extra_groups():
    data = carwatch_saliva_data().reset_index("scheduled_sample", drop=True)
    data["condition"] = ["control"] * 4 + ["intervention"] * 4
    data = data.set_index(["condition", "sample_position"], append=True)

    result = cw.saliva.compute_features_from_carwatch(data)

    assert result.index.names == ["participant", "day", "condition"]
    assert result.loc[("VP01", "D1", "control"), "cortisol_auc_g"] == pytest.approx(75)
    assert result.loc[
        ("VP01", "D2", "intervention"), "cortisol_auc_g"
    ] == pytest.approx(270)


def test_compute_features_from_carwatch_validates_schema():
    data = carwatch_saliva_data()

    with pytest.raises(SchemaError, match="positive integers"):
        cw.saliva.compute_features_from_carwatch(
            data.assign(sample_position=[1, 2, 3, 0, 4, 3, 2, 1])
        )
    with pytest.raises(SchemaError, match="duplicate sample rows"):
        cw.saliva.compute_features_from_carwatch(
            data.assign(sample_position=[1, 1, 3, 4, 4, 3, 2, 1])
        )
    with pytest.raises(SchemaError, match="time_min"):
        cw.saliva.compute_features_from_carwatch(data.drop(columns="time_min"))


def test_compute_features_from_carwatch_keeps_time_validation():
    data = carwatch_saliva_data()
    data.loc[("VP01", "D1"), "time_min"] = [0, 10, 10, 30]
    data.loc[("VP01", "D2"), "time_min"] = [30, 20, 20, 0]
    data.loc[("VP01", "D1"), "sampling_time"] = pd.to_datetime(
        [
            "2025-01-01 06:00:00+01:00",
            "2025-01-01 06:10:00+01:00",
            "2025-01-01 06:10:00+01:00",
            "2025-01-01 06:30:00+01:00",
        ]
    )
    data.loc[("VP01", "D2"), "sampling_time"] = pd.to_datetime(
        [
            "2025-01-02 06:30:00+01:00",
            "2025-01-02 06:20:00+01:00",
            "2025-01-02 06:20:00+01:00",
            "2025-01-02 06:00:00+01:00",
        ]
    )

    with pytest.raises(ValueError, match="strictly increasing") as error:
        cw.saliva.compute_features_from_carwatch(data)

    message = str(error.value)
    assert "Failing sampling series (2):" in message
    assert "1. participant='VP01', day='D1'" in message
    assert "2. participant='VP01', day='D2'" in message
    assert "sample 1: 2025-01-01 06:00:00+01:00 (0.000 min)" in message
    assert (
        "Invalid transition: sample 2 (2025-01-01 06:10:00+01:00) -> "
        "sample 3 (2025-01-01 06:10:00+01:00; same time)"
    ) in message


def test_compute_features_from_carwatch_returns_nan_for_incomplete_curves():
    data = carwatch_saliva_data()
    data.loc[("VP01", "D1", "baseline"), "cortisol"] = np.nan
    data.loc[("VP01", "D2", "other-2"), "time_min"] = np.nan

    result = cw.saliva.compute_features_from_carwatch(data)

    assert pd.isna(result.loc[("VP01", "D1"), "cortisol_auc_g"])
    assert pd.isna(result.loc[("VP01", "D2"), "cortisol_auc_g"])


def test_metrics_accept_numeric_values_stored_with_object_dtype():
    data = saliva_data().astype(object)

    result = cw.saliva.compute_features(data)

    assert result.loc[("VP01", "D1"), "cortisol_auc_g"] == pytest.approx(75)


def test_metrics_support_multiple_analytes():
    result = cw.saliva.auc(saliva_data(), saliva_type=["cortisol", "amylase"])

    assert set(result) == {"cortisol", "amylase"}
    assert result["amylase"].iloc[0, 0] == pytest.approx(
        result["cortisol"].iloc[0, 0] * 10
    )


def test_standard_features_and_mean_se():
    standard = cw.saliva.standard_features(saliva_data())
    summary = cw.saliva.mean_se(saliva_data())

    assert standard.loc[("VP01", "D1"), "cortisol_argmax"] == 3
    assert standard.loc[("VP01", "D1"), "cortisol_mean"] == pytest.approx(2.5)
    assert summary.index.names == ["scheduled_sample", "time_min"]
    assert summary.loc[("S1", 0), "mean"] == pytest.approx(5.5)


def test_saliva_feature_wide_to_long():
    features = cw.saliva.compute_features(saliva_data())
    result = cw.saliva.utils.saliva_feature_wide_to_long(features, "cortisol")

    assert result.index.names == ["participant", "day", "saliva_feature"]
    assert result.columns.tolist() == ["cortisol"]


def test_datetime_sample_times_to_minutes():
    times = pd.DataFrame(
        [["06:00:00", "06:15:00", "06:45:00"]],
        index=pd.Index(["VP01"], name="participant"),
        columns=pd.Index(["S1", "S2", "S3"], name="scheduled_sample"),
    )

    result = cw.saliva.utils.sample_times_datetime_to_minute(times)

    assert result.loc["VP01"].tolist() == [0, 15, 45]


def test_metrics_accept_current_merge_output():
    data_dir = Path(__file__).parents[1] / "examples" / "data"
    summary = cw.io.load_study_manager_export(data_dir / "study_results.csv")
    saliva = cw.io.load_saliva(data_dir / "saliva_samples.csv")
    merged = cw.merge.merge_saliva(summary, saliva)

    result = cw.saliva.compute_features_from_carwatch(merged)

    assert result.index.names == ["participant", "day"]
    assert result.columns.tolist() == [
        "cortisol_auc_g",
        "cortisol_auc_i",
        "cortisol_ini_val",
        "cortisol_max_val",
        "cortisol_max_inc",
        "cortisol_slope14",
    ]


def test_metrics_keep_legacy_sample_and_time_names():
    data = (
        saliva_data()
        .rename_axis(index={"scheduled_sample": "sample"})
        .rename(columns={"time_min": "time"})
    )

    result = cw.saliva.auc(data)

    assert result.loc[("VP01", "D1"), "cortisol_auc_g"] == pytest.approx(75)


def test_metrics_validate_schema_and_parameters():
    with pytest.raises(SchemaError):
        cw.saliva.auc(pd.DataFrame({"cortisol": [1]}))
    with pytest.raises(SchemaError):
        cw.saliva.auc(saliva_data(), saliva_type="missing")
    with pytest.raises(IndexError):
        cw.saliva.slope(saliva_data())
    with pytest.raises(IndexError):
        cw.saliva.slope(saliva_data(), sample_labels=("missing", "S2"))
