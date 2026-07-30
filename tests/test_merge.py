from io import StringIO

import pandas as pd
import pytest
from pandas.testing import assert_frame_equal

import carwatch as cw
from carwatch.exceptions import MergeError, SchemaError


SUMMARY = """Participant ID,date_D1,awakening_time_D1_app,awakening_type_D1,sampling_time_D1_B1,sample_barcode_D1_B1,sample_scanned_D1_B1,sampling_time_D1_B2,sample_barcode_D1_B2,sample_scanned_D1_B2,sampling_time_D1_B3,sample_barcode_D1_B3,sample_scanned_D1_B3,sampling_time_D1_B4,sample_barcode_D1_B4,sample_scanned_D1_B4
02,2025-05-15,06:00:00,self-report,06:00:00,0010101,B1,06:30:00,0010103,B3,06:45:00,0010102,B2,07:00:00,0010104,B4
"""

AVAILABILITY_SUMMARY = """Participant ID,date_D1,awakening_time_D1_app,awakening_type_D1,sampling_time_D1_B1,sample_barcode_D1_B1,sample_scanned_D1_B1,sampling_time_D1_B2,sample_barcode_D1_B2,sample_scanned_D1_B2,sampling_time_D1_B3,sample_barcode_D1_B3,sample_scanned_D1_B3,sampling_time_D1_B4,sample_barcode_D1_B4,sample_scanned_D1_B4
02,2025-05-15,06:00:00,self-report,06:15:00,0010101,B1,06:30:00,0010102,B2,,,,,,
"""

SALIVA = """participant,sample,cortisol
02,B1,1.0
02,B2,2.0
02,B3,3.0
02,B4,4.0
"""

AVAILABILITY_SALIVA = """participant,sample,cortisol
02,B1,1.0
02,B2,
02,B3,3.0
02,B4,
"""


def _study_results(tmp_path, content=SUMMARY):
    path = tmp_path / "summary.csv"
    path.write_text(content)
    return cw.io.load_study_manager_export(path)


def _saliva(tmp_path, content=SALIVA):
    path = tmp_path / "saliva.csv"
    path.write_text(content)
    return cw.io.load_saliva(path)


def _availability_data(tmp_path):
    return (
        _study_results(tmp_path, AVAILABILITY_SUMMARY),
        _saliva(tmp_path, AVAILABILITY_SALIVA),
    )


def test_merge_saliva_corrects_swaps_from_summary(tmp_path):
    result = cw.merge_saliva(_study_results(tmp_path), _saliva(tmp_path))

    assert result.index.names == ["participant", "day", "scheduled_sample"]
    assert result["cortisol"].tolist() == [1.0, 3.0, 2.0, 4.0]
    assert result["mismatch_corrected"].tolist() == [False, True, True, False]
    assert result["sampling_event_recorded"].all()
    assert result["lab_value_available"].all()
    assert "saliva_sample" not in result
    assert "barcode" not in result
    assert "sample_id_source" not in result
    assert "time_min" in result


def test_merge_saliva_can_skip_swap_correction(tmp_path):
    result = cw.merge_saliva(
        _study_results(tmp_path),
        _saliva(tmp_path),
        correct_swaps=False,
    )

    assert result["cortisol"].tolist() == [1.0, 2.0, 3.0, 4.0]
    assert not result["mismatch_corrected"].any()


def test_merge_saliva_matches_by_day_and_sample_position(tmp_path):
    saliva = pd.DataFrame(
        {"cortisol": [1.0, 2.0, 3.0, 4.0]},
        index=pd.MultiIndex.from_tuples(
            [
                ("02", "D1", 1),
                ("02", "D1", 2),
                ("02", "D1", 3),
                ("02", "D1", 4),
            ],
            names=["participant", "day", "sample_position"],
        ),
    )

    result = cw.merge_saliva(
        _study_results(tmp_path),
        saliva,
        match_on="position",
    )

    assert result["cortisol"].tolist() == [1.0, 3.0, 2.0, 4.0]
    assert result["sample_position"].tolist() == [1, 2, 3, 4]
    assert result["mismatch_corrected"].tolist() == [False, True, True, False]


def test_positional_merge_preserves_additional_index_levels(tmp_path):
    saliva = pd.DataFrame(
        {"cortisol": [1.0, 2.0, 3.0, 4.0]},
        index=pd.MultiIndex.from_tuples(
            [
                ("glucose", 1, "D1", "02"),
                ("glucose", 2, "D1", "02"),
                ("glucose", 3, "D1", "02"),
                ("glucose", 4, "D1", "02"),
            ],
            names=["condition", "sample_position", "day", "participant"],
        ),
    )

    result = cw.merge_saliva(
        _study_results(tmp_path),
        saliva,
        match_on="position",
    )

    assert result["cortisol"].tolist() == [1.0, 3.0, 2.0, 4.0]
    assert result["condition"].tolist() == ["glucose"] * 4
    assert result.index.names == ["participant", "day", "scheduled_sample"]


def test_physical_merge_preserves_additional_index_levels(tmp_path):
    saliva = pd.DataFrame(
        {
            "cortisol": [1.0, 2.0, 3.0, 4.0],
        },
        index=pd.MultiIndex.from_tuples(
            [
                ("glucose", "B1", "02"),
                ("glucose", "B2", "02"),
                ("glucose", "B3", "02"),
                ("glucose", "B4", "02"),
            ],
            names=["condition", "sample", "participant"],
        ),
    )

    result = cw.merge_saliva(_study_results(tmp_path), saliva)

    assert result["cortisol"].tolist() == [1.0, 3.0, 2.0, 4.0]
    assert result["condition"].tolist() == ["glucose"] * 4


def test_additional_index_levels_do_not_disambiguate_required_merge_key(tmp_path):
    saliva = pd.DataFrame(
        {"cortisol": [1.0, 2.0]},
        index=pd.MultiIndex.from_tuples(
            [
                ("02", "D1", 1, "glucose"),
                ("02", "D1", 1, "stevia"),
            ],
            names=["participant", "day", "sample_position", "condition"],
        ),
    )

    with pytest.raises(SchemaError, match="duplicate required merge keys"):
        cw.merge_saliva(
            _study_results(tmp_path),
            saliva,
            match_on="position",
        )


def test_positional_merge_supports_reused_sample_ids_across_days(tmp_path):
    content = """Participant ID,date_D1,awakening_time_D1_app,sampling_time_D1_S1,sample_barcode_D1_S1,sample_scanned_D1_S1,sampling_time_D1_S2,sample_barcode_D1_S2,sample_scanned_D1_S2,date_D2,awakening_time_D2_app,sampling_time_D2_S1,sample_barcode_D2_S1,sample_scanned_D2_S1,sampling_time_D2_S2,sample_barcode_D2_S2,sample_scanned_D2_S2
02,2025-05-15,06:00:00,06:00:00,001,S1,06:30:00,002,S2,2025-05-16,07:00:00,07:00:00,003,S1,07:30:00,004,S2
"""
    saliva = pd.DataFrame(
        {"cortisol": [1.0, 2.0, 3.0, 4.0]},
        index=pd.MultiIndex.from_tuples(
            [
                ("02", "D1", 1),
                ("02", "D1", 2),
                ("02", "D2", 1),
                ("02", "D2", 2),
            ],
            names=["participant", "day", "sample_position"],
        ),
    )

    result = cw.merge_saliva(
        _study_results(tmp_path, content),
        saliva,
        match_on="position",
    )

    assert result["cortisol"].tolist() == [1.0, 2.0, 3.0, 4.0]
    assert result.index.get_level_values("scheduled_sample").tolist() == [
        "S1",
        "S2",
        "S1",
        "S2",
    ]


def test_positional_merge_reports_unknown_recorded_sample_and_falls_back(tmp_path):
    study_results = _study_results(tmp_path)
    study_results.loc["02", ("D1", "B2", "recorded_sample")] = "unknown"
    study_results.loc["02", ("D1", "B3", "recorded_sample")] = "B3"
    saliva = pd.DataFrame(
        {"cortisol": [1.0, 2.0, 3.0, 4.0]},
        index=pd.MultiIndex.from_tuples(
            [
                ("02", "D1", 1),
                ("02", "D1", 2),
                ("02", "D1", 3),
                ("02", "D1", 4),
            ],
            names=["participant", "day", "sample_position"],
        ),
    )

    with pytest.warns(UserWarning, match="absent from their registration"):
        result = cw.merge_saliva(
            study_results,
            saliva,
            match_on="position",
        )

    assert result.loc[("02", "D1", "B2"), "cortisol"] == 2.0
    assert not result.loc[("02", "D1", "B2"), "recorded_sample_in_schedule"]


def test_missing_carwatch_data_ignore_is_default(tmp_path):
    study_results, saliva = _availability_data(tmp_path)

    result = cw.merge_saliva(study_results, saliva)

    missing = result.loc[("02", "D1", "B3")]
    assert not missing["sampling_event_recorded"]
    assert missing["lab_value_available"]
    assert pd.isna(missing["sampling_time"])


def test_missing_carwatch_data_raise_reports_positions(tmp_path):
    study_results, saliva = _availability_data(tmp_path)

    with pytest.raises(
        MergeError,
        match="participant.*02.*day.*D1.*scheduled_sample.*B3",
    ):
        cw.merge_saliva(
            study_results,
            saliva,
            missing_carwatch_data="raise",
        )


def test_missing_carwatch_data_raise_ignores_other_availability_cases(tmp_path):
    study_results, saliva = _availability_data(tmp_path)
    saliva.loc[("02", "B3"), "cortisol"] = pd.NA

    result = cw.merge_saliva(
        study_results,
        saliva,
        missing_carwatch_data="raise",
    )

    assert not result.loc[("02", "D1", "B3"), "sampling_event_recorded"]
    assert not result.loc[("02", "D1", "B3"), "lab_value_available"]


@pytest.mark.parametrize("mode", ["impute", "unknown", None, 1])
def test_merge_rejects_invalid_missing_carwatch_data(mode, tmp_path):
    with pytest.raises(ValueError, match="missing_carwatch_data"):
        cw.merge_saliva(
            _study_results(tmp_path),
            _saliva(tmp_path),
            missing_carwatch_data=mode,
        )


def test_merge_rejects_invalid_match_mode(tmp_path):
    with pytest.raises(ValueError, match="match_on"):
        cw.merge_saliva(
            _study_results(tmp_path),
            _saliva(tmp_path),
            match_on="unknown",
        )


def test_merge_saliva_rejects_non_bijective_swaps(tmp_path):
    study_results = _study_results(tmp_path)
    study_results.loc["02", ("D1", "B2", "recorded_sample")] = "B1"

    with pytest.raises(MergeError, match="same physical saliva tube"):
        cw.merge_saliva(study_results, _saliva(tmp_path))


def test_merge_saliva_rejects_incompatible_schemas(tmp_path):
    with pytest.raises(SchemaError, match="participant"):
        cw.merge_saliva(pd.DataFrame({"scheduled_sample": ["B1"]}), _saliva(tmp_path))
    with pytest.raises(SchemaError, match="index levels"):
        cw.merge_saliva(_study_results(tmp_path), pd.DataFrame({"cortisol": [1.0]}))


def test_merge_saliva_does_not_mutate_inputs(tmp_path):
    study_results = _study_results(tmp_path)
    saliva = _saliva(tmp_path)
    expected_results = study_results.copy(deep=True)
    expected_saliva = saliva.copy(deep=True)

    cw.merge_saliva(study_results, saliva)

    assert_frame_equal(study_results, expected_results)
    assert_frame_equal(saliva, expected_saliva)


def test_merge_saliva_rejects_non_numeric_measurements(tmp_path):
    saliva = pd.read_csv(StringIO(SALIVA), dtype="string").set_index(
        ["participant", "sample"]
    )

    with pytest.raises(SchemaError, match="numeric"):
        cw.merge_saliva(_study_results(tmp_path), saliva)
