import pandas as pd
import pytest

import carwatch as cw
from carwatch.exceptions import SchemaError


def _write_diary(tmp_path, content):
    path = tmp_path / "manual_diary.csv"
    path.write_text(content)
    return path


def test_load_manual_diary_wide_format(tmp_path):
    path = _write_diary(
        tmp_path,
        """participant,day,date,awakening_time,sampling_time_1,sampling_time_2
vp01,D1,2025-06-03,06:15,06:20,06:45
vp01,D2,2025-06-05,,07:10,
""",
    )

    result = cw.io.load_manual_diary(path)

    assert result.index.names == ["participant", "day"]
    assert result.columns.tolist() == [
        "date",
        "awakening_time",
        "sampling_time_1",
        "sampling_time_2",
    ]
    assert result.loc[("vp01", "D1"), "date"] == pd.Timestamp("2025-06-03")
    assert result.loc[("vp01", "D1"), "awakening_time"] == pd.Timestamp(
        "2025-06-03 06:15"
    )
    assert result.loc[("vp01", "D1"), "sampling_time_2"] == pd.Timestamp(
        "2025-06-03 06:45"
    )
    assert pd.isna(result.loc[("vp01", "D2"), "awakening_time"])


@pytest.mark.parametrize(
    ("content", "match"),
    [
        (
            "participant,day,date,sampling_time_1\nvp01,D1,2025-06-03,06:20\n",
            "missing columns",
        ),
        (
            "participant,day,date,awakening_time,sampling_time_2\n"
            "vp01,D1,2025-06-03,06:15,06:20\n",
            "contiguous",
        ),
        (
            "participant,day,date,awakening_time,sampling_time_1,note\n"
            "vp01,D1,2025-06-03,06:15,06:20,x\n",
            "unexpected columns",
        ),
        (
            "participant,day,date,awakening_time,sampling_time_1\n"
            "vp01,D1,2025-6-3,06:15,06:20\n",
            "YYYY-MM-DD",
        ),
        (
            "participant,day,date,awakening_time,sampling_time_1\n"
            "vp01,D1,2025-06-03,6:15,06:20\n",
            "HH:MM",
        ),
    ],
)
def test_load_manual_diary_rejects_invalid_wide_schema(tmp_path, content, match):
    with pytest.raises(SchemaError, match=match):
        cw.io.load_manual_diary(_write_diary(tmp_path, content))


def test_load_manual_diary_rejects_duplicate_participant_days(tmp_path):
    path = _write_diary(
        tmp_path,
        """participant,day,date,awakening_time,sampling_time_1
vp01,D1,2025-06-03,06:15,06:20
vp01,D1,2025-06-03,06:16,06:21
""",
    )

    with pytest.raises(SchemaError, match="duplicate participant/day"):
        cw.io.load_manual_diary(path)


def test_load_manual_diary_allows_no_sampling_columns(tmp_path):
    path = _write_diary(
        tmp_path,
        """participant,day,date,awakening_time
vp01,D1,2025-06-03,06:15
""",
    )

    result = cw.io.load_manual_diary(path)

    assert result.columns.tolist() == ["date", "awakening_time"]
