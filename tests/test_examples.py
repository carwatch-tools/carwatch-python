from pathlib import Path
from runpy import run_path

from pandas.testing import assert_frame_equal

import carwatch as cw


def test_import_example_runs_with_synthetic_data():
    example = Path(__file__).parents[1] / "examples" / "CARWatch_Import_Example.py"

    namespace = run_path(str(example))

    assert len(namespace["logs"]) == 6
    assert namespace["study_results"].index.name == "participant"
    assert namespace["study_results"].columns.names == ["day", "sample", "variable"]
    assert_frame_equal(
        namespace["converted_summary"].reindex(
            columns=namespace["study_results"].columns
        ),
        namespace["study_results"],
    )
    assert namespace["study_days"].columns.tolist() == [
        "date",
        "awakening_time",
        "awakening_type",
        "mismatch_summary",
    ]
    assert namespace["study_samples"].index.names == [
        "participant",
        "day",
        "scheduled_sample",
    ]
    assert namespace["mismatches"].index.get_level_values(
        "scheduled_sample"
    ).tolist() == ["B2", "B3"]
    assert namespace["merged_samples"].index.name == "participant"
    assert namespace["merged_sample_events"]["cortisol"].tolist() == [
        1.0,
        3.0,
        2.0,
        4.0,
    ]
    assert namespace["merged_sample_events"]["mismatch_corrected"].tolist() == [
        False,
        True,
        True,
        False,
    ]
    assert namespace["merged_sample_events"]["sampling_event_recorded"].all()
    assert namespace["merged_sample_events"]["lab_value_available"].all()
    assert cw.logs.extract_sample_events_from_summary(
        namespace["merged_from_raw_logs"]
    )["cortisol"].tolist() == [
        1.0,
        3.0,
        2.0,
        4.0,
    ]
