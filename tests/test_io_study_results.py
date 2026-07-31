from io import StringIO

import pandas as pd
import pytest

import carwatch as cw
from carwatch.exceptions import SchemaError


STUDY_RESULTS = """Study Name,Participant ID,date_D1,awakening_time_D1_app,awakening_type_D1,sample_mismatches_d1,sampling_time_D1_B1,sample_barcode_D1_B1,sample_scanned_D1_B1,sampling_time_D1_B2,sample_barcode_D1_B2,sample_scanned_D1_B2,sampling_time_D1_B3,sample_barcode_D1_B3,sample_scanned_D1_B3,sampling_time_D1_B4,sample_barcode_D1_B4,sample_scanned_D1_B4
logs,02,2025-05-15,06:13:30,self-report,B2->B3;B3->B2,06:13:55,0010101,B1,06:43:51,0010103,B3,06:58:52,0010102,B2,07:13:47,0010104,B4
"""


def _write_csv(tmp_path, content=STUDY_RESULTS):
    path = tmp_path / "study_results.csv"
    path.write_text(content)
    return path


def _canonical_study_results():
    columns = pd.MultiIndex.from_tuples(
        [
            ("D1", "day", "date"),
            ("D1", "day", "awakening_time"),
            ("D1", "day", "awakening_type"),
            ("D1", "day", "mismatch_summary"),
            ("D1", "day", "registration"),
            ("D1", "day", "study_name"),
            ("D1", "day", "registration_day"),
            ("D1", "day", "registration_sources"),
            ("D1", "day", "possible_reregistration"),
            ("D1", "tube-x", "sampling_time"),
            ("D1", "tube-x", "sampling_time_source"),
            ("D1", "tube-x", "barcode"),
            ("D1", "tube-x", "recorded_sample"),
            ("D1", "tube-x", "sample_position"),
            ("D1", "tube-x", "day_expected"),
            ("D1", "tube-x", "day_scanned"),
        ],
        names=["day", "sample", "variable"],
    )
    index = pd.Index(["01", "02"], name="participant", dtype="string")
    data = pd.DataFrame(index=index, columns=columns)
    for participant, date, awakening, sampling in [
        ("01", "2025-05-15", "2025-05-15 06:00", "2025-05-15 06:05"),
        ("02", "2025-05-16", "2025-05-16 07:00", None),
    ]:
        data.loc[participant, ("D1", "day", "date")] = pd.Timestamp(
            date, tz="Europe/Berlin"
        )
        data.loc[participant, ("D1", "day", "awakening_time")] = pd.Timestamp(
            awakening, tz="Europe/Berlin"
        )
        data.loc[participant, ("D1", "tube-x", "sampling_time")] = (
            pd.Timestamp(sampling, tz="Europe/Berlin") if sampling else pd.NaT
        )
    for column in [
        ("D1", "day", "date"),
        ("D1", "day", "awakening_time"),
        ("D1", "tube-x", "sampling_time"),
    ]:
        data[column] = pd.array(
            data[column],
            dtype="datetime64[ns, Europe/Berlin]",
        )
    string_columns = [
        ("D1", "day", "awakening_type"),
        ("D1", "day", "mismatch_summary"),
        ("D1", "day", "study_name"),
        ("D1", "day", "registration_sources"),
        ("D1", "tube-x", "barcode"),
        ("D1", "tube-x", "recorded_sample"),
        ("D1", "tube-x", "sampling_time_source"),
    ]
    for column in string_columns:
        data[column] = pd.array([pd.NA, pd.NA], dtype="string")
    data[("D1", "day", "awakening_type")] = pd.array(
        ["spontaneous_awakening", "alarm"], dtype="string"
    )
    data[("D1", "day", "study_name")] = pd.array(
        ["study-one", "study-one"], dtype="string"
    )
    data[("D1", "day", "registration_sources")] = pd.array(
        ["log-01.csv", "log-02.csv"], dtype="string"
    )
    data[("D1", "tube-x", "barcode")] = pd.array(["0010101", pd.NA], dtype="string")
    data[("D1", "tube-x", "recorded_sample")] = pd.array(
        ["tube-x", pd.NA], dtype="string"
    )
    data[("D1", "tube-x", "sampling_time_source")] = pd.array(
        ["app", "manual_diary"], dtype="string"
    )
    for column in [
        ("D1", "day", "registration"),
        ("D1", "day", "registration_day"),
        ("D1", "tube-x", "sample_position"),
        ("D1", "tube-x", "day_expected"),
        ("D1", "tube-x", "day_scanned"),
    ]:
        data[column] = pd.array([1, 1], dtype="Int64")
    data[("D1", "day", "possible_reregistration")] = pd.array(
        [False, True], dtype="boolean"
    )
    return data


def test_load_study_results_round_trips_canonical_dataframe(tmp_path):
    expected = _canonical_study_results()
    path = tmp_path / "canonical_study_results.csv"
    expected.to_csv(path)

    result = cw.io.load_study_results(path)

    pd.testing.assert_frame_equal(result, expected)
    assert result.loc["01", ("D1", "tube-x", "barcode")] == "0010101"
    assert result.loc["02", ("D1", "tube-x", "sampling_time_source")] == "manual_diary"


def test_save_study_results_round_trips_laboratory_and_metadata_variables(tmp_path):
    results = _canonical_study_results()
    results[("D1", "tube-x", "cortisol")] = pd.array([1.5, 2.5], dtype="Float64")
    results[("D1", "tube-x", "lab_available")] = pd.array(
        [True, False], dtype="boolean"
    )
    results[("D1", "day", "condition")] = pd.array(
        ["control", "stress"], dtype="string"
    )
    path = tmp_path / "merged_results.csv"

    cw.io.save_study_results(results, path)
    restored = cw.io.load_study_results(path)

    assert restored[("D1", "tube-x", "cortisol")].dtype == "Float64"
    assert restored[("D1", "tube-x", "lab_available")].dtype == "boolean"
    assert restored[("D1", "day", "condition")].dtype == "string"
    simple = cw.io.load_study_results(path, simple=True)
    assert ("D1", "tube-x", "cortisol") in simple
    assert simple.attrs["carwatch_display_only"]


def test_load_study_results_simple_is_display_only(tmp_path):
    path = tmp_path / "canonical_study_results.csv"
    _canonical_study_results().to_csv(path)

    result = cw.io.load_study_results(path, simple=True)

    assert result.columns.tolist() == [
        ("D1", "day", "date"),
        ("D1", "day", "awakening_time"),
        ("D1", "day", "awakening_type"),
        ("D1", "day", "mismatch_summary"),
        ("D1", "tube-x", "sampling_time"),
        ("D1", "tube-x", "recorded_sample"),
        ("D1", "tube-x", "sample_position"),
    ]
    assert result.columns.names == ["day", "sample", "variable"]
    assert result.index.name == "participant"

    saliva = pd.DataFrame(
        {"cortisol": [1.5, 2.5]},
        index=pd.MultiIndex.from_tuples(
            [("01", "D1", 1), ("02", "D1", 1)],
            names=["participant", "day", "sample_position"],
        ),
    )
    with pytest.raises(SchemaError, match="display-only"):
        cw.merge.merge_saliva(result, saliva, match_on="position")


def test_load_study_results_rejects_non_boolean_simple(tmp_path):
    path = tmp_path / "canonical_study_results.csv"
    _canonical_study_results().to_csv(path)

    with pytest.raises(TypeError, match="simple"):
        cw.io.load_study_results(path, simple="yes")


def test_load_study_results_rejects_flat_study_manager_export(tmp_path):
    with pytest.raises(SchemaError, match="header|column levels"):
        cw.io.load_study_results(_write_csv(tmp_path))


@pytest.mark.parametrize(
    ("column", "value", "match"),
    [
        (("D1", "day", "registration"), "one", "integer"),
        (("D1", "day", "possible_reregistration"), "maybe", "boolean"),
        (("D1", "tube-x", "sampling_time"), "06:00", "timestamp"),
    ],
)
def test_load_study_results_rejects_invalid_typed_values(
    tmp_path, column, value, match
):
    data = _canonical_study_results()
    data[column] = data[column].astype("object")
    data.loc["01", column] = value
    path = tmp_path / "invalid_study_results.csv"
    data.to_csv(path)

    with pytest.raises(SchemaError, match=match):
        cw.io.load_study_results(path)


def test_load_study_results_rejects_duplicate_participants(tmp_path):
    data = _canonical_study_results()
    data.index = pd.Index(["01", "01"], name="participant")
    path = tmp_path / "duplicate_participants.csv"
    data.to_csv(path)

    with pytest.raises(SchemaError, match="duplicate"):
        cw.io.load_study_results(path)


def test_load_study_results_is_public():
    assert callable(cw.io.load_study_results)


def test_load_study_manager_export_returns_wide_multiindex_columns(tmp_path):
    result = cw.io.load_study_manager_export(_write_csv(tmp_path))

    assert result.index.name == "participant"
    assert result.index.tolist() == ["02"]
    assert result.columns.names == ["day", "sample", "variable"]
    assert result.columns.tolist() == [
        ("D1", "day", "date"),
        ("D1", "day", "awakening_time"),
        ("D1", "day", "awakening_type"),
        ("D1", "day", "mismatch_summary"),
        ("D1", "B1", "sampling_time"),
        ("D1", "B1", "barcode"),
        ("D1", "B1", "recorded_sample"),
        ("D1", "B2", "sampling_time"),
        ("D1", "B2", "barcode"),
        ("D1", "B2", "recorded_sample"),
        ("D1", "B3", "sampling_time"),
        ("D1", "B3", "barcode"),
        ("D1", "B3", "recorded_sample"),
        ("D1", "B4", "sampling_time"),
        ("D1", "B4", "barcode"),
        ("D1", "B4", "recorded_sample"),
    ]
    assert result[("D1", "B1", "barcode")].tolist() == ["0010101"]


def test_load_study_manager_export_preserves_day_level_mismatch_summary(tmp_path):
    result = cw.io.load_study_manager_export(_write_csv(tmp_path))

    assert result.loc["02", ("D1", "B2", "recorded_sample")] == "B3"
    assert result.loc["02", ("D1", "B3", "recorded_sample")] == "B2"
    assert result.loc["02", ("D1", "day", "mismatch_summary")] == "B2->B3;B3->B2"


def test_load_study_manager_export_combines_date_and_times(tmp_path):
    result = cw.io.load_study_manager_export(_write_csv(tmp_path))

    assert result.loc["02", ("D1", "day", "date")] == pd.Timestamp(
        "2025-05-15", tz="Europe/Berlin"
    )
    assert result.loc["02", ("D1", "day", "awakening_time")] == pd.Timestamp(
        "2025-05-15 06:13:30", tz="Europe/Berlin"
    )
    assert result.loc["02", ("D1", "B1", "sampling_time")] == pd.Timestamp(
        "2025-05-15 06:13:55", tz="Europe/Berlin"
    )


def test_extract_day_summary_from_summary_returns_one_row_per_day(tmp_path):
    result = cw.io.load_study_manager_export(_write_csv(tmp_path))

    day_summary = cw.logs.extract_day_summary_from_summary(result)

    assert day_summary.index.names == ["participant", "day"]
    assert day_summary.index.tolist() == [("02", "D1")]
    assert day_summary.columns.tolist() == [
        "date",
        "awakening_time",
        "awakening_type",
        "mismatch_summary",
    ]
    assert (
        day_summary.loc[("02", "D1"), "awakening_type"]
        == "spontaneous_awakening"
    )
    assert day_summary.loc[("02", "D1"), "mismatch_summary"] == "B2->B3;B3->B2"


def test_extract_awakening_events_from_summary_returns_awakening_fields(tmp_path):
    result = cw.io.load_study_manager_export(_write_csv(tmp_path))

    awakening = cw.logs.extract_awakening_events_from_summary(result)

    assert awakening.index.names == ["participant", "day"]
    assert awakening.columns.tolist() == [
        "date",
        "awakening_time",
        "awakening_type",
    ]
    assert (
        awakening.loc[("02", "D1"), "awakening_type"]
        == "spontaneous_awakening"
    )


def test_extract_sample_events_from_summary_derives_sample_fields(tmp_path):
    result = cw.io.load_study_manager_export(_write_csv(tmp_path))

    samples = cw.logs.extract_sample_events_from_summary(result)

    assert samples.index.names == ["participant", "day", "scheduled_sample"]
    assert samples.index.get_level_values("scheduled_sample").tolist() == [
        "B1",
        "B2",
        "B3",
        "B4",
    ]
    assert samples["sample_mismatch"].tolist() == [False, True, True, False]
    assert samples["sampling_event_recorded"].tolist() == [True, True, True, True]
    assert samples.loc[("02", "D1", "B1"), "time_min"] == pytest.approx(25 / 60)
    assert "barcode" not in samples
    assert samples.loc[("02", "D1", "B1"), "awakening_time"] == pd.Timestamp(
        "2025-05-15 06:13:30", tz="Europe/Berlin"
    )
    assert samples.loc[("02", "D1", "B1"), "awakening_type"] == "spontaneous_awakening"
    assert "mismatch_summary" not in samples


def test_empty_sample_values_remain_unknown(tmp_path):
    data = pd.read_csv(StringIO(STUDY_RESULTS), dtype="string", keep_default_na=False)
    data.loc[
        0,
        ["sampling_time_D1_B4", "sample_barcode_D1_B4", "sample_scanned_D1_B4"],
    ] = ""
    path = tmp_path / "study_results.csv"
    data.to_csv(path, index=False)

    result = cw.io.load_study_manager_export(path)
    samples = cw.logs.extract_sample_events_from_summary(result)
    empty = samples.loc[("02", "D1", "B4")]

    assert pd.isna(result.loc["02", ("D1", "B4", "recorded_sample")])
    assert pd.isna(empty["sampling_time"])
    assert pd.isna(empty["sample_mismatch"])
    assert not empty["sampling_event_recorded"]
    assert "observed" not in samples


def test_load_study_manager_export_supports_multiple_days_and_ignores_google_fit(
    tmp_path,
):
    content = """Study Name,Participant ID,date_D1,awakening_time_D1_app,awakening_time_D1_google_fit,awakening_type_D1,sampling_time_D1_S1,sample_barcode_D1_S1,sample_scanned_D1_S1,date_D2,awakening_time_D2_app,awakening_type_D2,sampling_time_D2_S1,sample_barcode_D2_S1,sample_scanned_D2_S1
study,VP_01,2025-05-15,06:00:00,05:59:00,self-report,06:00:30,0001,S1,2025-05-16,07:00:00,alarm,07:01:00,0002,S1
"""
    result = cw.io.load_study_manager_export(_write_csv(tmp_path, content))
    awakening = cw.logs.extract_awakening_events_from_summary(result)

    assert result.columns.get_level_values("day").unique().tolist() == ["D1", "D2"]
    assert "awakening_time_google_fit" not in result.columns.get_level_values(
        "variable"
    )
    assert awakening.index.tolist() == [("VP_01", "D1"), ("VP_01", "D2")]
    assert awakening.loc[("VP_01", "D2"), "awakening_time"] == pd.Timestamp(
        "2025-05-16 07:00:00", tz="Europe/Berlin"
    )


def test_load_study_manager_export_does_not_require_study_name(tmp_path):
    content = """Participant ID,date_D1,sampling_time_D1_S1
01,2025-01-01,06:00:00
"""

    result = cw.io.load_study_manager_export(_write_csv(tmp_path, content))

    assert result.index.tolist() == ["01"]
    assert result.loc["01", ("D1", "S1", "sampling_time")] == pd.Timestamp(
        "2025-01-01 06:00:00", tz="Europe/Berlin"
    )


def test_load_study_manager_export_sorts_samples_naturally(tmp_path):
    content = """Participant ID,date_D1,sampling_time_D1_B10,sampling_time_D1_B2
01,2025-01-01,06:10:00,06:02:00
"""

    result = cw.io.load_study_manager_export(_write_csv(tmp_path, content))

    samples = result.columns.get_level_values("sample").unique().tolist()
    assert samples == ["day", "B2", "B10"]


@pytest.mark.parametrize(
    "content",
    [
        "Study Name,Participant ID\nstudy,01\n",
        "Study Name,Participant ID,date_D1\nstudy,01,2025-01-01\n",
        "date_D1,sampling_time_D1_S1\n2025-01-01,06:00:00\n",
    ],
)
def test_load_study_manager_export_rejects_invalid_schema(tmp_path, content):
    with pytest.raises(SchemaError):
        cw.io.load_study_manager_export(_write_csv(tmp_path, content))


def test_load_study_manager_export_rejects_duplicate_participants(tmp_path):
    content = STUDY_RESULTS + STUDY_RESULTS.splitlines()[1] + "\n"

    with pytest.raises(SchemaError, match="duplicate"):
        cw.io.load_study_manager_export(_write_csv(tmp_path, content))


def test_summary_extractors_validate_schema():
    with pytest.raises(SchemaError, match="MultiIndex"):
        cw.logs.extract_sample_events_from_summary(
            pd.DataFrame(index=pd.Index(["01"], name="participant"))
        )


def test_study_manager_submodule_is_not_public():
    assert "study_manager" not in cw.__all__
    with pytest.raises(AttributeError):
        _ = cw.study_manager
