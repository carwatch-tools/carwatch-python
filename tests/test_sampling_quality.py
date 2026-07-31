import pandas as pd
import pytest
from pandas.testing import assert_frame_equal

import carwatch as cw


def _samples():
    return pd.DataFrame(
        {
            "sample_mismatch": pd.array([False, True, False, pd.NA], dtype="boolean"),
            "day_expected": ["1", "1", "2", "3"],
            "day_scanned": ["1", "1", "3", pd.NA],
            "sample_compliant": pd.array([True, False, True, pd.NA], dtype="boolean"),
        },
        index=pd.MultiIndex.from_tuples(
            [
                ("vp01", "D1", "tube-a"),
                ("vp01", "D1", "tube-b"),
                ("vp01", "D2", "tube-c"),
                ("vp01", "D3", "tube-d"),
            ],
            names=["participant", "day", "scheduled_sample"],
        ),
    )


def test_find_sampling_anomalies_identifies_sample_and_day_mismatches():
    samples = _samples()
    original = samples.copy(deep=True)

    result = cw.compliance.find_sampling_anomalies(samples)

    assert result.index.tolist() == [
        ("vp01", "D1", "tube-b"),
        ("vp01", "D2", "tube-c"),
    ]
    assert result["day_mismatch"].tolist() == [False, True]
    assert_frame_equal(samples, original)


def test_find_non_compliant_samples_ignores_unassessed_samples():
    result = cw.compliance.find_non_compliant_samples(_samples())

    assert result.index.tolist() == [("vp01", "D1", "tube-b")]


def test_sampling_quality_helpers_validate_required_fields():
    with pytest.raises(ValueError, match="required to identify sampling anomalies"):
        cw.compliance.find_sampling_anomalies(
            _samples().drop(columns="day_scanned")
        )
    with pytest.raises(ValueError, match="sample_compliant"):
        cw.compliance.find_non_compliant_samples(
            _samples().drop(columns="sample_compliant")
        )
