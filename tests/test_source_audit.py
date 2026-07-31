import pandas as pd
import pytest
from pandas.testing import assert_frame_equal

import carwatch as cw


def _source_audit():
    return pd.DataFrame(
        {
            "participant": ["vp01", "vp01", "vp02"],
            "status": ["selected", "excluded", "selected"],
            "raw_event_count": pd.array([12, pd.NA, 8], dtype="Int64"),
        }
    )


def test_summarize_source_audit_returns_import_overview():
    source_audit = _source_audit()
    original = source_audit.copy(deep=True)

    result = cw.io.summarize_source_audit(source_audit)

    expected = pd.DataFrame(
        {"raw_log_import": pd.array([2, 20, 2], dtype="Int64")},
        index=pd.Index(
            ["selected_source_files", "raw_events", "participants"],
        ),
    )
    assert_frame_equal(result, expected)
    assert_frame_equal(source_audit, original)


@pytest.mark.parametrize(
    "source_audit, match",
    [
        (pd.DataFrame(), "missing required columns"),
        (
            pd.DataFrame(
                {
                    "participant": ["vp01"],
                    "status": ["unknown"],
                    "raw_event_count": [1],
                }
            ),
            "status",
        ),
        (
            pd.DataFrame(
                {
                    "participant": ["vp01"],
                    "status": ["selected"],
                    "raw_event_count": [pd.NA],
                }
            ),
            "raw_event_count",
        ),
    ],
)
def test_summarize_source_audit_validates_audit(source_audit, match):
    with pytest.raises(ValueError, match=match):
        cw.io.summarize_source_audit(source_audit)
