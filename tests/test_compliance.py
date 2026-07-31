import pandas as pd
import pytest
from pandas.testing import assert_frame_equal

import carwatch as cw


def _sample_data():
    return pd.DataFrame(
        {
            "sampling_time": pd.to_datetime(
                [
                    "2025-01-01 06:00",
                    "2025-01-01 06:30",
                    "2025-01-01 12:00",
                    "2025-01-01 15:00",
                    "2025-01-02 06:00",
                    "2025-01-02 06:30",
                    "2025-01-02 12:00",
                ]
            ),
            "sample_compliant": pd.array(
                [True, False, pd.NA, True, True, pd.NA, True],
                dtype="boolean",
            ),
            "cortisol": [4.1, 7.3, 5.2, 3.8, 4.0, 7.0, 4.5],
        },
        index=pd.MultiIndex.from_tuples(
            [
                ("vp01", "D1", "S1"),
                ("vp01", "D1", "S2"),
                ("vp01", "D1", "S3"),
                ("vp01", "D1", "S4"),
                ("vp01", "D2", "S1"),
                ("vp01", "D2", "S2"),
                ("vp01", "D2", "S3"),
            ],
            names=["participant", "day", "scheduled_sample"],
        ),
    )


def test_compliance_checker_reserves_missing_for_unchecked_timing():
    samples = pd.DataFrame(
        {
            "participant": ["vp01", "vp01", "vp01"],
            "day": ["D1", "D1", "D1"],
            "scheduled_sample": ["first", "second", "fixed"],
            "sample_position": [1, 2, 3],
            "sampling_time": pd.to_datetime(
                ["2025-01-01 06:05", None, "2025-01-01 12:00"]
            ),
            "awakening_time": pd.to_datetime([None, "2025-01-01 06:00", None]),
            "schedule_type": ["relative", "relative", "absolute"],
            "expected_interval_min": [0.0, 30.0, pd.NA],
            "scheduled_sampling_time": pd.to_datetime([None, None, "2025-01-01 12:00"]),
        }
    )

    checked = cw.compliance.SamplingComplianceChecker().evaluate_samples(samples)
    unchecked_fixed = cw.compliance.SamplingComplianceChecker(
        check_absolute_times=False
    ).evaluate_samples(samples)

    assert checked["sample_compliant"].tolist() == [False, False, True]
    assert unchecked_fixed["sample_compliant"].iloc[:2].tolist() == [False, False]
    assert pd.isna(unchecked_fixed["sample_compliant"].iloc[2])


def test_drop_non_compliant_samples_removes_affected_days_by_default():
    data = _sample_data()
    original = data.copy()

    result = cw.compliance.drop_non_compliant_samples(data)

    assert result.index.get_level_values("day").unique().tolist() == ["D2"]
    assert result.index.get_level_values("scheduled_sample").tolist() == [
        "S1",
        "S2",
        "S3",
    ]
    assert result.columns.equals(data.columns)
    assert_frame_equal(data, original)


def test_drop_non_compliant_samples_can_remove_only_failed_samples():
    result = cw.compliance.drop_non_compliant_samples(
        _sample_data(),
        drop_entire_day=False,
    )

    assert ("vp01", "D1", "S2") not in result.index
    assert len(result) == 6


def test_drop_non_compliant_samples_preserves_wide_study_results():
    columns = pd.MultiIndex.from_tuples(
        [
            ("D1", "day", "awakening_time"),
            ("D1", "S1", "sampling_time"),
            ("D1", "S1", "recorded_sample"),
            ("D1", "S1", "sample_position"),
            ("D1", "S1", "sample_compliant"),
            ("D1", "S1", "cortisol"),
            ("D1", "S2", "sampling_time"),
            ("D1", "S2", "recorded_sample"),
            ("D1", "S2", "sample_position"),
            ("D1", "S2", "sample_compliant"),
            ("D1", "S2", "cortisol"),
        ],
        names=["day", "sample", "variable"],
    )
    data = pd.DataFrame(
        [[
            pd.Timestamp("2025-01-01 06:00"),
            pd.Timestamp("2025-01-01 06:05"),
            "S1",
            1,
            True,
            1.0,
            pd.Timestamp("2025-01-01 06:35"),
            "S2",
            2,
            False,
            2.0,
        ]],
        index=pd.Index(["vp01"], name="participant"),
        columns=columns,
    )

    sample_only = cw.compliance.drop_non_compliant_samples(
        data, drop_entire_day=False
    )
    whole_day = cw.compliance.drop_non_compliant_samples(data)

    assert sample_only.columns.equals(data.columns)
    assert pd.isna(sample_only.loc["vp01", ("D1", "S2", "sampling_time")])
    assert pd.isna(sample_only.loc["vp01", ("D1", "S2", "cortisol")])
    assert sample_only.loc["vp01", ("D1", "S2", "sample_position")] == 2
    assert whole_day.loc["vp01"].isna().all()


def test_drop_non_compliant_samples_can_remove_days_with_unassessed_samples():
    result = cw.compliance.drop_non_compliant_samples(
        _sample_data(), drop_unassessed=True
    )

    assert result.empty


def test_drop_non_compliant_samples_uses_missing_compliance_as_unassessed():
    data = _sample_data()

    result = cw.compliance.drop_non_compliant_samples(
        data,
        drop_entire_day=False,
        drop_unassessed=True,
    )

    assert result.index.get_level_values("scheduled_sample").tolist() == [
        "S1",
        "S4",
        "S1",
        "S3",
    ]


def test_drop_non_compliant_samples_accepts_participant_and_day_columns():
    data = _sample_data().reset_index()

    result = cw.compliance.drop_non_compliant_samples(data)

    assert result["day"].unique().tolist() == ["D2"]
    assert result.index.tolist() == [4, 5, 6]


def test_drop_non_compliant_samples_scopes_day_removal_to_participant():
    data = _sample_data()
    other = data.loc[pd.IndexSlice[:, ["D1"], :], :].copy()
    other.index = pd.MultiIndex.from_arrays(
        [
            ["vp02"] * len(other),
            other.index.get_level_values("day"),
            other.index.get_level_values("scheduled_sample"),
        ],
        names=other.index.names,
    )
    other["sample_compliant"] = True

    result = cw.compliance.drop_non_compliant_samples(pd.concat([data, other]))

    assert ("vp01", "D1", "S1") not in result.index
    assert ("vp02", "D1", "S1") in result.index


def test_drop_non_compliant_samples_validates_input():
    with pytest.raises(TypeError, match="pandas DataFrame"):
        cw.compliance.drop_non_compliant_samples([])
    with pytest.raises(TypeError, match="drop_entire_day"):
        cw.compliance.drop_non_compliant_samples(_sample_data(), drop_entire_day=1)
    with pytest.raises(TypeError, match="drop_unassessed"):
        cw.compliance.drop_non_compliant_samples(_sample_data(), drop_unassessed=1)
    with pytest.raises(ValueError, match="sample_compliant"):
        cw.compliance.drop_non_compliant_samples(pd.DataFrame({"value": [1]}))
    with pytest.raises(ValueError, match="Study summary"):
        cw.compliance.drop_non_compliant_samples(
            pd.DataFrame(
                [[True]],
                columns=pd.MultiIndex.from_tuples([("D1", "S1", "sample_compliant")]),
            )
        )
    invalid = _sample_data()
    invalid["sample_compliant"] = ["yes", "no", None, "yes", "yes", "no", None]
    with pytest.raises(ValueError, match="True, False, or missing"):
        cw.compliance.drop_non_compliant_samples(invalid)
    without_groups = _sample_data().reset_index(drop=True)
    with pytest.raises(ValueError, match="participant.*missing"):
        cw.compliance.drop_non_compliant_samples(without_groups)
    result = cw.compliance.drop_non_compliant_samples(
        without_groups,
        drop_entire_day=False,
    )
    assert len(result) == 6
