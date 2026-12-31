import json
import pickle
import re
import warnings
import zipfile

import pandas as pd
import pytest
from pandas.testing import assert_frame_equal

import carwatch as cw
from carwatch._conversion_report import ConversionReport, _RejectedDecisionWarning
from carwatch.exceptions import LogParseError, SchemaError


CURRENT_LOG = """1747282410799;Thu May 15 2025 06:13:30 GMT+02:00;spontaneous_awakening;{"id":0}
1747282435999;Thu May 15 2025 06:13:55 GMT+02:00;barcode_scanned;{"id":0,"saliva_id":100,"barcode_value":"0010101","day_scanned":1,"day_expected":1,"sample_scanned":"B1","sample_expected":"B1"}
1747284231091;Thu May 15 2025 06:43:51 GMT+02:00;barcode_scanned;{"id":1,"saliva_id":101,"barcode_value":"0010103","day_scanned":1,"day_expected":1,"sample_scanned":"B3","sample_expected":"B2"}
"""

MULTILINE_LOG = """1776429093567;Fri Apr 17 2026 2:31:33 pm GMT+02:00;spontaneous_awakening;{
  "id" : -1
}
1776429099447;Fri Apr 17 2026 2:31:39 pm GMT+02:00;barcode_scanned;{
  "saliva_id" : 101,
  "barcode_value" : "0010101",
  "sample_scanned" : "S1",
  "sample_expected" : "S1"
}
"""


def _log_line(timestamp, action, payload):
    return f"{timestamp};local;{action};{json.dumps(payload)}\n"


def _study_metadata(sample_ids, *, study_days=1, study_name=None):
    metadata = {
        "saliva_ids": list(sample_ids),
        "saliva_times": list(range(len(sample_ids))),
        "study_days": study_days,
        "check_duplicates": True,
        "has_evening_salivette": False,
    }
    if study_name is not None:
        metadata["study_name"] = study_name
    return metadata


def _with_registration_metadata(content, sample_ids=("B1", "B2")):
    return (
        _log_line(
            1747282000000,
            "study_metadata",
            _study_metadata(sample_ids, study_name="test-study"),
        )
        + content
    )


def _raw_logs_for_decision_validation(tmp_path):
    path = tmp_path / "carwatch_demo_01_20250515.csv"
    path.write_text(_with_registration_metadata(CURRENT_LOG))
    return cw.io.load_raw_logs(path)


def _epoch_ms(value):
    return int(pd.Timestamp(value, tz="Europe/Berlin").timestamp() * 1000)


def _issue_codes(issues):
    return issues.index.get_level_values("code")


def _issue_mask(issues, code):
    return _issue_codes(issues) == code


def test_issue_report_uses_resolution_priority_and_prefilled_decisions():
    report = ConversionReport(
        input_event_count=0,
        input_participant_count=0,
        input_source_file_count=0,
    )
    for participant, code, registration, day, sample_position in [
        ("vp10", "unknown-z", 1, "D1", 1),
        ("vp02", "missing_scheduled_sample_event", 2, "D2", 2),
        ("vp02", "multiple_collection_dates", 2, "D2", None),
        ("vp02", "missing_awakening_time", 2, "D2", None),
        ("vp02", "non_increasing_sampling_times", 2, "D2", None),
        ("vp02", "unknown-a", 1, "D1", 1),
        ("vp02", "unknown-z", 1, "D1", 1),
        (None, "cyclic_protocol_order", None, None, None),
    ]:
        report.add_issue(
            participant=participant,
            code=code,
            registration=registration,
            day=day,
            sample_position=sample_position,
            message=code,
            proposed_action="resolve",
            proposed_action_description="Resolve the issue.",
            default_user_decision=(
                "change" if code == "missing_awakening_time" else "accept"
            ),
        )

    issues = report.issue_frame()

    assert issues.index.names == ["participant", "day", "sample_id", "code"]
    assert issues.reset_index()[["participant", "day", "sample_id", "code"]].astype(
        object
    ).where(lambda frame: frame.notna(), None).values.tolist() == [
        ["__cohort__", None, None, "cyclic_protocol_order"],
        ["vp02", "D1", None, "unknown-a"],
        ["vp02", "D1", None, "unknown-z"],
        ["vp02", "D2", None, "multiple_collection_dates"],
        ["vp02", "D2", None, "missing_awakening_time"],
        ["vp02", "D2", None, "non_increasing_sampling_times"],
        ["vp02", "D2", None, "missing_scheduled_sample_event"],
        ["vp10", "D1", None, "unknown-z"],
    ]
    assert issues.columns.tolist() == [
        "registration",
        "registration_day",
        "sample_position",
        "issue_id",
        "message",
        "details",
        "proposed_action",
        "proposed_action_description",
        "resolution_status",
        "user_decision",
        "user_decision_value",
    ]
    assert (
        issues.loc[_issue_mask(issues, "missing_awakening_time"), "user_decision"]
        .eq("change")
        .all()
    )
    assert (
        issues.loc[~_issue_mask(issues, "missing_awakening_time"), "user_decision"]
        .eq("accept")
        .all()
    )
    assert report.decision_frame()["user_decision"].eq("").all()


def test_conversion_checks_relative_and_absolute_sampling_compliance(tmp_path):
    metadata = _study_metadata(["morning-1", "morning-2", "noon", "afternoon"])
    metadata["saliva_times"] = [0, 30]
    metadata["saliva_absolute_times"] = ["12:00", "15:00"]
    path = tmp_path / "carwatch_demo_01_20250515.csv"
    path.write_text(
        _log_line(
            _epoch_ms("2025-05-15 05:50"),
            "study_metadata",
            metadata,
        )
        + _log_line(
            _epoch_ms("2025-05-15 06:00"),
            "spontaneous_awakening",
            {"id": 0},
        )
        + "".join(
            _log_line(
                _epoch_ms(timestamp),
                "barcode_scanned",
                {
                    "sample_expected": sample,
                    "sample_scanned": sample,
                    "barcode_value": barcode,
                },
            )
            for sample, timestamp, barcode in [
                ("morning-1", "2025-05-15 06:04", "001"),
                ("morning-2", "2025-05-15 06:36", "002"),
                ("noon", "2025-05-15 12:16", "003"),
                ("afternoon", "2025-05-15 14:50", "004"),
            ]
        )
    )

    summary = cw.logs.convert_raw_logs_to_study_manager_summary(
        cw.io.load_raw_logs(path)
    )
    samples = cw.logs.extract_sample_events_from_summary(summary)
    days = cw.logs.extract_day_summary_from_summary(summary)

    first = samples.loc[("01", "D1", "morning-1")]
    second = samples.loc[("01", "D1", "morning-2")]
    noon = samples.loc[("01", "D1", "noon")]
    afternoon = samples.loc[("01", "D1", "afternoon")]
    assert first["schedule_type"] == "relative"
    assert first["actual_interval_min"] == pytest.approx(4)
    assert first["time_deviation_min"] == pytest.approx(4)
    assert first["sample_compliant"]
    assert second["expected_interval_min"] == pytest.approx(30)
    assert second["actual_interval_min"] == pytest.approx(32)
    assert second["sample_compliant"]
    assert noon["schedule_type"] == "absolute"
    assert noon["scheduled_sampling_time"] == pd.Timestamp(
        "2025-05-15 12:00", tz="Europe/Berlin"
    )
    assert noon["time_deviation_min"] == pytest.approx(16)
    assert not noon["sample_compliant"]
    assert afternoon["time_deviation_min"] == pytest.approx(-10)
    assert afternoon["sample_compliant"]
    assert not days.loc[("01", "D1"), "day_compliant"]
    assert days.loc[("01", "D1"), "non_compliant_samples"] == "noon"

    saved_path = tmp_path / "study_results.csv"
    summary.to_csv(saved_path)
    restored = cw.io.load_study_results(saved_path)
    restored_samples = cw.logs.extract_sample_events_from_summary(restored)
    restored_days = cw.logs.extract_day_summary_from_summary(restored)
    assert not restored_samples.loc[("01", "D1", "noon"), "sample_compliant"]
    assert restored_samples.loc[
        ("01", "D1", "noon"), "time_deviation_min"
    ] == pytest.approx(16)
    assert not restored_days.loc[("01", "D1"), "day_compliant"]
    simple = cw.io.load_study_results(saved_path, simple=True)
    assert ("D1", "day", "day_compliant") in simple
    assert ("D1", "noon", "sample_compliant") in simple
    assert ("D1", "noon", "time_deviation_min") not in simple
    with pytest.raises(SchemaError, match="display-only"):
        cw.logs.extract_sample_events_from_summary(simple)
    with pytest.raises(SchemaError, match="display-only"):
        cw.merge.merge_saliva(
            simple,
            pd.DataFrame(
                {"cortisol": [1.0, 2.0, 3.0, 4.0]},
                index=pd.MultiIndex.from_tuples(
                    [("01", "D1", position) for position in range(1, 5)],
                    names=["participant", "day", "sample_position"],
                ),
            ),
            match_on="position",
        )

    permissive = cw.logs.convert_raw_logs_to_study_manager_summary(
        cw.io.load_raw_logs(path),
        compliance_checker=cw.compliance.SamplingComplianceChecker(
            absolute_time_tolerance_min=16
        ),
    )
    assert cw.logs.extract_day_summary_from_summary(permissive).loc[
        ("01", "D1"), "day_compliant"
    ]

    absolute_unchecked = cw.logs.convert_raw_logs_to_study_manager_summary(
        cw.io.load_raw_logs(path),
        compliance_checker=cw.compliance.SamplingComplianceChecker(
            check_absolute_times=False
        ),
    )
    unchecked_samples = cw.logs.extract_sample_events_from_summary(absolute_unchecked)
    assert pd.isna(unchecked_samples.loc[("01", "D1", "noon"), "sample_compliant"])
    assert pd.isna(
        cw.logs.extract_day_summary_from_summary(absolute_unchecked).loc[
            ("01", "D1"), "day_compliant"
        ]
    )

    strict_intervals = cw.logs.convert_raw_logs_to_study_manager_summary(
        cw.io.load_raw_logs(path),
        compliance_checker=cw.compliance.SamplingComplianceChecker(
            sampling_delay_tolerance_min=1,
            absolute_time_tolerance_min=16,
        ),
    )
    strict_samples = cw.logs.extract_sample_events_from_summary(strict_intervals)
    assert not strict_samples.loc[("01", "D1", "morning-2"), "sample_compliant"]


def test_conversion_uses_external_schedule_for_compliance(tmp_path):
    metadata = _study_metadata(["first", "second"])
    metadata["saliva_times"] = []
    path = tmp_path / "carwatch_demo_01_20250515.csv"
    path.write_text(
        _log_line(
            _epoch_ms("2025-05-15 05:50"),
            "study_metadata",
            metadata,
        )
        + _log_line(
            _epoch_ms("2025-05-15 06:00"),
            "spontaneous_awakening",
            {"id": 0},
        )
        + _log_line(
            _epoch_ms("2025-05-15 06:03"),
            "barcode_scanned",
            {"sample_expected": "first", "sample_scanned": "first"},
        )
        + _log_line(
            _epoch_ms("2025-05-15 06:35"),
            "barcode_scanned",
            {"sample_expected": "second", "sample_scanned": "second"},
        )
    )
    raw_logs = cw.io.load_raw_logs(path)

    with pytest.raises(ValueError, match="Failing recordings.*'01'.*'D1'"):
        cw.logs.convert_raw_logs_to_study_manager_summary(raw_logs)

    unchecked = cw.logs.convert_raw_logs_to_study_manager_summary(
        raw_logs,
        check_compliance=False,
    )
    assert pd.isna(
        cw.logs.extract_day_summary_from_summary(unchecked).loc[
            ("01", "D1"), "day_compliant"
        ]
    )

    checked = cw.logs.convert_raw_logs_to_study_manager_summary(
        raw_logs,
        sampling_schedule=[0, 30],
    )
    samples = cw.logs.extract_sample_events_from_summary(checked)
    assert samples["sample_compliant"].all()
    assert cw.logs.extract_day_summary_from_summary(checked).loc[
        ("01", "D1"), "day_compliant"
    ]


def test_sampling_compliance_checker_validates_configuration():
    assert cw.compliance.SamplingComplianceChecker().absolute_time_tolerance_min == 15
    with pytest.raises(ValueError, match="finite, non-negative"):
        cw.compliance.SamplingComplianceChecker(sampling_delay_tolerance_min=-1)
    with pytest.raises(TypeError, match="check_absolute_times"):
        cw.compliance.SamplingComplianceChecker(check_absolute_times=1)


def test_issue_id_does_not_depend_on_proposed_action_text():
    reports = [
        ConversionReport(
            input_event_count=0,
            input_participant_count=0,
            input_source_file_count=0,
        )
        for _ in range(2)
    ]
    reports[0].add_issue(
        code="missing_scheduled_sample_event",
        participant="01",
        registration=1,
        day="D1",
        sample_position=1,
        sample_id="tube-x",
        message="First message.",
        details={"source": "same"},
        proposed_action="first_action",
        proposed_action_description="First description.",
    )
    reports[1].add_issue(
        code="missing_scheduled_sample_event",
        participant="01",
        registration=1,
        day="D1",
        sample_position=1,
        sample_id="tube-x",
        message="Second message.",
        details={"source": "same"},
        proposed_action="second_action",
        proposed_action_description="Second description.",
    )

    assert (
        reports[0].issue_frame()["issue_id"].iloc[0]
        == reports[1].issue_frame()["issue_id"].iloc[0]
    )


def test_conversion_report_messages_are_single_line():
    report = ConversionReport(
        input_event_count=0,
        input_participant_count=0,
        input_source_file_count=0,
    )
    report.add_issue(
        code="example",
        message="First line.\nSecond line.",
        proposed_action="keep",
        proposed_action_description="Keep the data.",
    )

    assert report.issues[0]["message"] == "First line. Second line."


def test_issue_report_distinguishes_resolved_and_superseded_decisions():
    initial = ConversionReport(
        input_event_count=0,
        input_participant_count=0,
        input_source_file_count=0,
    )
    for sample_id in ["first", "second"]:
        initial.add_issue(
            code="missing_scheduled_sample_event",
            participant="01",
            day="D1",
            sample_id=sample_id,
            message=f"Missing {sample_id}.",
            proposed_action="drop_sample",
            proposed_action_description="Drop the sample.",
        )
    decisions = initial.issue_frame()
    decisions["user_decision"] = ""
    decisions.iloc[0, decisions.columns.get_loc("user_decision")] = "drop_day"

    repeated = ConversionReport.from_raw_logs(
        pd.DataFrame(columns=["participant", "source_file"]),
        issue_decisions=decisions,
    )
    for sample_id in ["first", "second"]:
        repeated.add_issue(
            code="missing_scheduled_sample_event",
            participant="01",
            day="D1",
            sample_id=sample_id,
            message=f"Missing {sample_id}.",
            proposed_action="drop_sample",
            proposed_action_description="Drop the sample.",
        )

    issues = repeated.issue_frame()
    assert issues["resolution_status"].tolist() == ["resolved", "superseded"]


def test_load_current_log_and_preserve_identifiers(tmp_path):
    path = tmp_path / "carwatch_logs_02.csv"
    path.write_text(CURRENT_LOG)

    data = cw.io.load_raw_logs(path)

    assert len(data) == 3
    assert data.columns.tolist() == [
        "action",
        "payload",
        "timestamp_ms",
        "source_file",
    ]
    assert data.index.names == ["participant", "date", "timestamp"]
    assert data.index.get_level_values("participant").unique().tolist() == ["02"]
    assert str(data.index.get_level_values("timestamp").dtype.tz) == "Europe/Berlin"
    assert data.iloc[1]["payload"]["barcode_value"] == "0010101"
    assert data.index.get_level_values("date")[0] == pd.Timestamp(
        "2025-05-15", tz="Europe/Berlin"
    )


def test_load_multiline_json(tmp_path):
    path = tmp_path / "carwatch_test_VP_01_20260417.csv"
    path.write_text(MULTILINE_LOG)

    data = cw.io.load_raw_logs(path)

    assert len(data) == 2
    assert data.iloc[1]["payload"]["sample_expected"] == "S1"
    assert data.index.get_level_values("participant").unique().tolist() == ["VP_01"]
    assert data.index.get_level_values("date")[0] == pd.Timestamp(
        "2026-04-17", tz="Europe/Berlin"
    )


def test_load_legacy_three_column_log(tmp_path):
    path = tmp_path / "carwatch_study_VP01_20250515.csv"
    path.write_text('1747282410799;spontaneous_awakening;{"id":0}\n')

    data = cw.io.load_raw_logs(path)

    assert data.iloc[0]["action"] == "spontaneous_awakening"


def test_load_zip_ignores_hidden_files(tmp_path):
    path = tmp_path / "logs.zip"
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("carwatch_logs_02.csv", CURRENT_LOG)
        archive.writestr("__MACOSX/._carwatch_logs_02.csv", CURRENT_LOG)

    data = cw.io.load_raw_logs(path)

    assert len(data) == 3
    assert data["source_file"].str.contains("!carwatch_logs_02.csv", regex=False).all()


@pytest.mark.parametrize("errors", ["warn", "ignore"])
def test_invalid_json_can_be_retained(tmp_path, errors):
    path = tmp_path / "carwatch_logs_02.csv"
    path.write_text("1747282410799;local;spontaneous_awakening;{invalid}\n")

    with warnings.catch_warnings(record=True) as caught:
        data = cw.io.load_raw_logs(path, errors=errors)

    assert data.iloc[0]["payload"] is None
    assert bool(caught) is (errors == "warn")


def test_invalid_json_raises_by_default(tmp_path):
    path = tmp_path / "carwatch_logs_02.csv"
    path.write_text("1747282410799;local;spontaneous_awakening;{invalid}\n")

    with pytest.raises(LogParseError):
        cw.io.load_raw_logs(path)


def test_non_monotonic_source_order_is_warning_only(tmp_path):
    path = tmp_path / "carwatch_logs_02.csv"
    path.write_text(
        '1747282435999;local;timer_set;{"id":1}\n'
        '1747282410799;local;timer_set;{"id":0}\n'
    )

    with pytest.warns(UserWarning, match="will be sorted during conversion"):
        data = cw.io.load_raw_logs(path, errors="raise")

    assert data["timestamp_ms"].tolist() == [1747282410799, 1747282435999]


def test_convert_raw_logs_to_summary_preserves_swaps(tmp_path):
    path = tmp_path / "carwatch_logs_02.csv"
    path.write_text(_with_registration_metadata(CURRENT_LOG))

    result = cw.logs.convert_raw_logs_to_study_manager_summary(
        cw.io.load_raw_logs(path)
    )

    assert result.columns.names == ["day", "sample", "variable"]
    assert result.index.tolist() == ["02"]
    assert result.loc["02", ("D1", "day", "awakening_type")] == "spontaneous_awakening"
    assert result.loc["02", ("D1", "B1", "barcode")] == "0010101"
    assert result.loc["02", ("D1", "B2", "recorded_sample")] == "B3"
    assert result.loc["02", ("D1", "day", "mismatch_summary")] == "B2->B3"


def test_metadata_free_files_do_not_define_chronological_days(tmp_path):
    first = tmp_path / "carwatch_demo_01_20250515.csv"
    first.write_text(
        '1747282410799;local;spontaneous_awakening;{"id":0}\n'
        '1747282435999;local;barcode_scanned;{"barcode_value":"001","sample_expected":"B1","sample_scanned":"B1"}\n'
    )
    second = tmp_path / "carwatch_demo_01_20250516.csv"
    second.write_text(
        '1747368810799;local;alarm_stop;{"id":0}\n'
        '1747368835999;local;barcode_scanned;{"barcode_value":"002","sample_expected":"B1","sample_scanned":"B1"}\n'
    )

    with pytest.raises(SchemaError, match="Metadata-free legacy conversion"):
        cw.logs.convert_raw_logs_to_study_manager_summary(
            cw.io.load_raw_logs([second, first])
        )


def test_metadata_free_legacy_samples_are_not_normalized(tmp_path):
    path = tmp_path / "carwatch_logs_01.csv"
    path.write_text(
        '1747282435999;local;barcode_scanned;{"id":0,"saliva_id":1,"barcode_value":"001"}\n'
        '1747284231091;local;barcode_scanned;{"id":1,"saliva_id":1,"barcode_value":"002"}\n'
        '1747285132626;local;barcode_scanned;{"id":815,"saliva_id":2,"barcode_value":"003"}\n'
    )

    with pytest.raises(SchemaError, match="Metadata-free legacy conversion"):
        cw.logs.convert_raw_logs_to_study_manager_summary(cw.io.load_raw_logs(path))


def test_convert_raw_logs_to_summary_rejects_irrelevant_logs(tmp_path):
    path = tmp_path / "carwatch_logs_01.csv"
    path.write_text('1747282435999;local;timer_set;{"id":0}\n')

    with pytest.raises(SchemaError, match="Metadata-free legacy conversion"):
        cw.logs.convert_raw_logs_to_study_manager_summary(cw.io.load_raw_logs(path))


def test_registration_schedule_treats_sample_ids_as_opaque(tmp_path):
    path = tmp_path / "carwatch_demo_01_20250515.csv"
    path.write_text(
        _log_line(
            1747282000000,
            "study_metadata",
            _study_metadata(
                ["tube-x", "17", "baseline"],
                study_name="opaque-study",
            ),
        )
        + _log_line(
            1747282435999,
            "barcode_scanned",
            {
                "sample_expected": "17",
                "sample_scanned": "17",
                "day_expected": 1,
                "day_scanned": 1,
            },
        )
    )

    raw_logs = cw.io.load_raw_logs(path)
    schedule = cw.logs.extract_registration_schedule_from_raw_logs(raw_logs)
    summary = cw.logs.convert_raw_logs_to_study_manager_summary(raw_logs)

    assert schedule["sample_id"].tolist() == ["tube-x", "17", "baseline"]
    assert schedule["sample_position"].tolist() == [1, 2, 3]
    assert schedule["study_name"].unique().tolist() == ["opaque-study"]
    assert schedule["day"].unique().tolist() == ["D1"]
    samples = cw.logs.extract_sample_events_from_summary(summary)
    assert samples.loc[("01", "D1", "17"), "sample_position"] == 2
    assert samples.loc[("01", "D1", "17"), "study_name"] == "opaque-study"
    days = cw.logs.extract_day_summary_from_summary(summary)
    assert days.loc[("01", "D1"), "study_name"] == "opaque-study"


def test_study_name_distinguishes_otherwise_identical_registrations(tmp_path):
    path = tmp_path / "carwatch_demo_01_20250515.csv"
    path.write_text(
        _log_line(
            1747282000000,
            "study_metadata",
            _study_metadata(["tube-x", "tube-y"], study_name="Morning"),
        )
        + _log_line(
            1747282435999,
            "barcode_scanned",
            {"sample_expected": "tube-x", "sample_scanned": "tube-x"},
        )
        + _log_line(
            1747368000000,
            "study_metadata",
            _study_metadata(["tube-x", "tube-y"], study_name="Evening"),
        )
        + _log_line(
            1747368835999,
            "barcode_scanned",
            {"sample_expected": "tube-x", "sample_scanned": "tube-x"},
        )
    )

    schedule = cw.logs.extract_registration_schedule_from_raw_logs(
        cw.io.load_raw_logs(path)
    )

    assert schedule[["registration", "study_name", "day"]].drop_duplicates().to_dict(
        "records"
    ) == [
        {"registration": 1, "study_name": "Morning", "day": "D1"},
        {"registration": 2, "study_name": "Evening", "day": "D2"},
    ]


def test_registration_change_combines_files_into_protocol_days(tmp_path):
    setup = tmp_path / "carwatch_demo_01_20250514.csv"
    first = tmp_path / "carwatch_demo_01_20250515.csv"
    second = tmp_path / "carwatch_demo_01_20250516.csv"
    setup.write_text(
        _log_line(
            1747196000000,
            "study_metadata",
            _study_metadata(["alpha", "omega"]),
        )
    )
    first.write_text(
        _log_line(
            1747282435999,
            "barcode_scanned",
            {
                "sample_expected": "alpha",
                "sample_scanned": "alpha",
                "day_expected": 1,
            },
        )
        + _log_line(
            1747282500000,
            "study_metadata",
            _study_metadata(["next-1", "next-2"]),
        )
    )
    second.write_text(
        _log_line(
            1747368835999,
            "barcode_scanned",
            {
                "sample_expected": "next-1",
                "sample_scanned": "next-1",
                "day_expected": 1,
            },
        )
    )

    summary = cw.logs.convert_raw_logs_to_study_manager_summary(
        cw.io.load_raw_logs([second, setup, first])
    )
    samples = cw.logs.extract_sample_events_from_summary(summary)

    assert summary.columns.get_level_values("day").unique().tolist() == ["D1", "D2"]
    assert samples.loc[("01", "D1", "alpha"), "sampling_event_recorded"]
    assert samples.loc[("01", "D2", "next-1"), "sampling_event_recorded"]


def test_one_registration_can_define_multiple_days(tmp_path):
    path = tmp_path / "carwatch_demo_01_20250515.csv"
    path.write_text(
        _log_line(
            1747282000000,
            "study_metadata",
            _study_metadata(["opaque-1", "opaque-2"], study_days=2),
        )
        + _log_line(
            1747282435999,
            "barcode_scanned",
            {
                "sample_expected": "opaque-1",
                "sample_scanned": "opaque-1",
                "day_expected": 1,
            },
        )
        + _log_line(
            1747368835999,
            "barcode_scanned",
            {
                "sample_expected": "opaque-1",
                "sample_scanned": "opaque-1",
                "day_expected": 2,
            },
        )
    )

    summary = cw.logs.convert_raw_logs_to_study_manager_summary(
        cw.io.load_raw_logs(path)
    )
    days = cw.logs.extract_day_summary_from_summary(summary)
    samples = cw.logs.extract_sample_events_from_summary(summary)

    assert days["registration"].tolist() == [1, 1]
    assert days["registration_day"].tolist() == [1, 2]
    assert samples.loc[("01", "D2", "opaque-1"), "sampling_event_recorded"]


def test_repeated_metadata_before_collection_remains_one_registration(tmp_path):
    metadata = _study_metadata(["one", "two"])
    path = tmp_path / "carwatch_demo_01_20250515.csv"
    path.write_text(
        _log_line(1747282000000, "study_metadata", metadata)
        + _log_line(1747282100000, "study_metadata", metadata)
        + _log_line(
            1747282435999,
            "barcode_scanned",
            {"sample_expected": "one", "sample_scanned": "one"},
        )
    )

    schedule = cw.logs.extract_registration_schedule_from_raw_logs(
        cw.io.load_raw_logs(path)
    )

    assert schedule["registration"].unique().tolist() == [1]
    assert not schedule["possible_reregistration"].any()


def test_repeated_metadata_after_collection_is_flagged(tmp_path):
    metadata = _study_metadata(["one", "two"])
    path = tmp_path / "carwatch_demo_01_20250515.csv"
    path.write_text(
        _log_line(1747282000000, "study_metadata", metadata)
        + _log_line(
            1747282435999,
            "barcode_scanned",
            {"sample_expected": "one", "sample_scanned": "one"},
        )
        + _log_line(1747282500000, "study_metadata", metadata)
    )

    schedule = cw.logs.extract_registration_schedule_from_raw_logs(
        cw.io.load_raw_logs(path)
    )

    assert schedule["registration"].unique().tolist() == [1]
    assert schedule["possible_reregistration"].all()

    with pytest.warns(UserWarning):
        _, report = cw.logs.convert_raw_logs_to_study_manager_summary(
            cw.io.load_raw_logs(path),
            errors="warn",
            create_report=True,
        )
    issue = (
        report["issues"]
        .loc[_issue_mask(report["issues"], "possible_reregistration")]
        .iloc[0]
    )
    assert json.loads(issue["details"])["source_files"] == [path.name]
    assert (
        "does not create another canonical day" in issue["proposed_action_description"]
    )
    assert '{"registration": 2}' in issue["proposed_action_description"]


def _registration_override_case(tmp_path, *, target_ids=("next-x", "next-y")):
    def timestamp(value):
        return int(pd.Timestamp(value, tz="Europe/Berlin").timestamp() * 1000)

    source_metadata = _study_metadata(
        ["tube-a", "tube-b"],
        study_name="source-study",
    )
    target_metadata = _study_metadata(target_ids, study_name="target-study")
    path = tmp_path / "carwatch_demo_01_20250615.csv"
    path.write_text(
        _log_line(
            timestamp("2025-06-15 05:55"),
            "study_metadata",
            source_metadata,
        )
        + _log_line(
            timestamp("2025-06-15 06:00"),
            "spontaneous_awakening",
            {"id": 0},
        )
        + _log_line(
            timestamp("2025-06-15 06:01"),
            "barcode_scanned",
            {
                "sample_expected": "tube-a",
                "sample_scanned": "tube-a",
                "barcode_value": "101",
            },
        )
        + _log_line(
            timestamp("2025-06-15 06:31"),
            "barcode_scanned",
            {
                "sample_expected": "tube-b",
                "sample_scanned": "tube-b",
                "barcode_value": "102",
            },
        )
        + _log_line(
            timestamp("2025-06-16 05:55"),
            "study_metadata",
            source_metadata,
        )
        + _log_line(
            timestamp("2025-06-16 06:00"),
            "spontaneous_awakening",
            {"id": 0},
        )
        + _log_line(
            timestamp("2025-06-16 06:01"),
            "barcode_scanned",
            {
                "sample_expected": "tube-a",
                "sample_scanned": "tube-a",
                "barcode_value": "201",
            },
        )
        + _log_line(
            timestamp("2025-06-16 06:31"),
            "barcode_scanned",
            {
                "sample_expected": "tube-b",
                "sample_scanned": "tube-b",
                "barcode_value": "202",
            },
        )
        + _log_line(
            timestamp("2025-06-17 05:55"),
            "study_metadata",
            target_metadata,
        )
    )
    return cw.io.load_raw_logs(path)


@pytest.mark.parametrize(
    "override_value",
    ['{"registration": 2}', '{"registration": "target-study"}'],
)
def test_possible_reregistration_can_override_canonical_registration(
    tmp_path,
    override_value,
):
    raw_logs = _registration_override_case(tmp_path)
    original_payloads = raw_logs["payload"].map(dict)
    with pytest.warns(UserWarning):
        unresolved, report = cw.logs.convert_raw_logs_to_study_manager_summary(
            raw_logs,
            errors="warn",
            create_report=True,
        )

    assert pd.isna(unresolved.loc["01", ("D2", "next-x", "sampling_time")])
    decisions = report["issues"].copy()
    override = _issue_mask(decisions, "possible_reregistration")
    assert override.sum() == 1
    decisions.loc[override, "user_decision"] = "change"
    decisions.loc[override, "user_decision_value"] = override_value

    resolved, resolved_report = cw.logs.convert_raw_logs_to_study_manager_summary(
        raw_logs,
        errors="raise",
        create_report=True,
        issue_decisions=decisions,
    )

    assert resolved.loc["01", ("D1", "tube-a", "barcode")] == "101"
    assert resolved.loc["01", ("D1", "tube-b", "barcode")] == "102"
    assert resolved.loc["01", ("D2", "next-x", "barcode")] == "201"
    assert resolved.loc["01", ("D2", "next-y", "barcode")] == "202"
    assert resolved.loc["01", ("D2", "next-x", "recorded_sample")] == "next-x"
    assert resolved.loc["01", ("D2", "next-y", "recorded_sample")] == "next-y"
    assert resolved.loc["01", ("D2", "day", "study_name")] == "target-study"
    assert resolved.loc["01", ("D2", "day", "awakening_time")] == pd.Timestamp(
        "2025-06-16 06:00", tz="Europe/Berlin"
    )
    resolved_codes = set(_issue_codes(resolved_report["issues"]))
    assert "possible_reregistration" in resolved_codes
    assert "multiple_collection_dates" not in resolved_codes
    assert "duplicate_scheduled_sample_events" not in resolved_codes
    assert "missing_awakening_time" not in resolved_codes
    assert "missing_scheduled_sample_event" not in resolved_codes
    assert raw_logs["payload"].tolist() == original_payloads.tolist()


@pytest.mark.parametrize(
    ("value", "match"),
    [
        ("registration=2", "JSON objects"),
        ('{"registration": 2, "other": true}', "exactly one"),
        ('{"registration": 0}', "positive integer"),
        ('{"registration": 3}', "unknown canonical registration"),
        ('{"registration": 1}', "already active"),
    ],
)
def test_possible_reregistration_override_validates_target(tmp_path, value, match):
    raw_logs = _registration_override_case(tmp_path)
    with pytest.warns(UserWarning):
        _, report = cw.logs.convert_raw_logs_to_study_manager_summary(
            raw_logs,
            errors="warn",
            create_report=True,
        )
    decisions = report["issues"].copy()
    override = _issue_mask(decisions, "possible_reregistration")
    decisions.loc[override, "user_decision"] = "change"
    decisions.loc[override, "user_decision_value"] = value

    with pytest.raises(ValueError, match=match):
        cw.logs.convert_raw_logs_to_study_manager_summary(
            raw_logs,
            errors="raise",
            issue_decisions=decisions,
        )


def test_possible_reregistration_override_requires_compatible_schedule(tmp_path):
    raw_logs = _registration_override_case(
        tmp_path,
        target_ids=("next-x", "next-y", "next-z"),
    )
    with pytest.warns(UserWarning):
        _, report = cw.logs.convert_raw_logs_to_study_manager_summary(
            raw_logs,
            errors="warn",
            create_report=True,
        )
    decisions = report["issues"].copy()
    override = _issue_mask(decisions, "possible_reregistration")
    decisions.loc[override, "user_decision"] = "change"
    decisions.loc[override, "user_decision_value"] = '{"registration": 2}'

    with pytest.raises(ValueError, match="compatible source and target schedules"):
        cw.logs.convert_raw_logs_to_study_manager_summary(
            raw_logs,
            errors="raise",
            issue_decisions=decisions,
        )


def test_protocol_manifest_retains_missing_registration(tmp_path):
    second_config = _study_metadata(["later-1", "later-2"])
    path = tmp_path / "carwatch_demo_01_20250515.csv"
    path.write_text(
        _log_line(1747282000000, "study_metadata", second_config)
        + _log_line(
            1747282435999,
            "barcode_scanned",
            {"sample_expected": "later-1", "sample_scanned": "later-1"},
        )
    )
    manifest = [
        _study_metadata(["missing-1", "missing-2"]),
        second_config,
    ]

    summary = cw.logs.convert_raw_logs_to_study_manager_summary(
        cw.io.load_raw_logs(path),
        protocol_manifest=manifest,
    )
    samples = cw.logs.extract_sample_events_from_summary(summary)

    assert not samples.loc[("01", "D1", "missing-1"), "sampling_event_recorded"]
    assert samples.loc[("01", "D2", "later-1"), "sampling_event_recorded"]


def test_ambiguous_cohort_registration_order_requires_manifest(tmp_path):
    paths = []
    for participant, configs in [
        ("01", [["x"], ["y"]]),
        ("02", [["y"], ["x"]]),
    ]:
        path = tmp_path / f"carwatch_demo_{participant}_20250515.csv"
        path.write_text(
            "".join(
                _log_line(
                    1747282000000 + position * 1000,
                    "study_metadata",
                    _study_metadata(config),
                )
                for position, config in enumerate(configs)
            )
        )
        paths.append(path)

    with pytest.raises(SchemaError, match="ambiguous"):
        cw.logs.extract_registration_schedule_from_raw_logs(cw.io.load_raw_logs(paths))


def test_cyclic_cohort_registration_order_is_rejected(tmp_path):
    paths = []
    for participant, configs in [
        ("01", [["x"], ["y"]]),
        ("02", [["y"], ["z"]]),
        ("03", [["z"], ["x"]]),
    ]:
        path = tmp_path / f"carwatch_demo_{participant}_20250515.csv"
        path.write_text(
            "".join(
                _log_line(
                    1747282000000 + position * 1000,
                    "study_metadata",
                    _study_metadata(config),
                )
                for position, config in enumerate(configs)
            )
        )
        paths.append(path)

    with pytest.raises(SchemaError, match="cycle"):
        cw.logs.extract_registration_schedule_from_raw_logs(cw.io.load_raw_logs(paths))

    with pytest.warns(UserWarning):
        _, report = cw.logs.convert_raw_logs_to_study_manager_summary(
            cw.io.load_raw_logs(paths),
            errors="warn",
            create_report=True,
        )
    assert "cyclic_protocol_order" in set(_issue_codes(report["issues"]))


def test_registration_order_error_reports_transition_and_metadata_sources(tmp_path):
    first = tmp_path / "carwatch_demo_01_20250515.csv"
    second = tmp_path / "carwatch_demo_01_20250516.csv"
    third = tmp_path / "carwatch_demo_01_20250517.csv"
    first.write_text(
        _log_line(
            1747282000000,
            "study_metadata",
            _study_metadata(["first-1", "first-2"]),
        )
    )
    second.write_text(
        _log_line(
            1747368400000,
            "study_metadata",
            _study_metadata(["second-1", "second-2"]),
        )
    )
    third.write_text(
        _log_line(
            1747454800000,
            "study_metadata",
            _study_metadata(["first-1", "first-2"]),
        )
    )

    raw_logs = cw.io.load_raw_logs([first, second, third])
    with pytest.raises(SchemaError) as error:
        cw.logs.extract_registration_schedule_from_raw_logs(raw_logs)

    message = str(error.value)
    assert "observed_registrations=[1, 2, 1]" in message
    assert (
        "Registration 1 [study_name=None; saliva_ids=('first-1', 'first-2'); "
        "timestamp='2025-05-17T"
    ) in message
    assert (
        "metadata_sources=['carwatch_demo_01_20250517.csv']] was recorded again "
        "after registration 2 [study_name=None; "
        "saliva_ids=('second-1', 'second-2'); timestamp='2025-05-16T"
    ) in message
    assert "metadata_sources=['carwatch_demo_01_20250516.csv']]" in message
    assert (
        "Proposed action: retain the cohort-derived canonical order, map this "
        "metadata event to the existing registration 1, and do not create an "
        "additional canonical study day."
    ) in message

    with pytest.warns(UserWarning, match="do not create an additional"):
        schedule = cw.logs.extract_registration_schedule_from_raw_logs(
            raw_logs, errors="warn"
        )

    assert schedule["registration"].unique().tolist() == [1, 2]
    assert schedule["day"].unique().tolist() == ["D1", "D2"]

    with pytest.warns(UserWarning):
        _, report = cw.logs.convert_raw_logs_to_study_manager_summary(
            raw_logs,
            errors="warn",
            create_report=True,
        )
    issue = (
        report["issues"]
        .loc[_issue_mask(report["issues"], "registration_order_violation")]
        .iloc[0]
    )
    details = json.loads(issue["details"])
    assert details["current"]["metadata_source_files"] == [third.name]
    assert details["previous"]["metadata_source_files"] == [second.name]


def test_scan_absent_from_active_metadata_is_reported(tmp_path):
    path = tmp_path / "carwatch_demo_01_20250515.csv"
    path.write_text(
        _log_line(
            1747282000000,
            "study_metadata",
            _study_metadata(["known"]),
        )
        + _log_line(
            1747282435999,
            "barcode_scanned",
            {"sample_expected": "unknown", "sample_scanned": "unknown"},
        )
    )

    with pytest.raises(SchemaError, match="absent from active"):
        cw.logs.convert_raw_logs_to_study_manager_summary(cw.io.load_raw_logs(path))

    with pytest.warns(UserWarning):
        summary, report = cw.logs.convert_raw_logs_to_study_manager_summary(
            cw.io.load_raw_logs(path),
            errors="warn",
            create_report=True,
        )
    assert "expected_sample_not_in_active_metadata" in set(
        _issue_codes(report["issues"])
    )
    assert report["summary"]["recorded_sample_event_count"] == 0
    assert not cw.logs.extract_sample_events_from_summary(summary)[
        "sampling_event_recorded"
    ].any()


def test_scan_before_registration_metadata_is_reported(tmp_path):
    path = tmp_path / "carwatch_demo_01_20250515.csv"
    path.write_text(
        _log_line(
            1747282000000,
            "barcode_scanned",
            {"sample_expected": "unknown", "sample_scanned": "unknown"},
        )
        + _log_line(
            1747282435999,
            "study_metadata",
            _study_metadata(["known"]),
        )
    )

    with pytest.raises(SchemaError, match="before usable registration"):
        cw.logs.extract_registration_schedule_from_raw_logs(cw.io.load_raw_logs(path))

    with pytest.warns(UserWarning):
        _, report = cw.logs.convert_raw_logs_to_study_manager_summary(
            cw.io.load_raw_logs(path),
            errors="warn",
            create_report=True,
        )
    assert "scan_before_registration_metadata" in set(_issue_codes(report["issues"]))


def test_conversion_report_records_invalid_metadata_and_expected_day(tmp_path):
    path = tmp_path / "carwatch_demo_01_20250515.csv"
    path.write_text(
        _log_line(1747281900000, "study_metadata", {"study_days": 1})
        + _log_line(
            1747282000000,
            "study_metadata",
            _study_metadata(["known"]),
        )
        + _log_line(
            1747282435999,
            "barcode_scanned",
            {
                "sample_expected": "known",
                "sample_scanned": "known",
                "day_expected": 2,
            },
        )
    )

    with pytest.warns(UserWarning) as caught:
        summary, report = cw.logs.convert_raw_logs_to_study_manager_summary(
            cw.io.load_raw_logs(path),
            errors="warn",
            create_report=True,
        )

    assert len(caught) == 4
    assert set(_issue_codes(report["issues"])) == {
        "invalid_study_metadata",
        "invalid_day_expected",
        "missing_awakening_time",
        "missing_scheduled_sample_event",
    }
    assert report["summary"]["recorded_sample_event_count"] == 0
    assert not cw.logs.extract_sample_events_from_summary(summary)[
        "sampling_event_recorded"
    ].any()


def test_scans_on_multiple_dates_in_one_registration_are_reported(tmp_path):
    first_path = tmp_path / "carwatch_demo_01_20250515.csv"
    second_path = tmp_path / "carwatch_other_01_20250516.csv"
    first_path.write_text(
        _log_line(
            1747282000000,
            "study_metadata",
            _study_metadata(["first", "second"]),
        )
        + _log_line(
            1747282435999,
            "barcode_scanned",
            {"sample_expected": "first", "sample_scanned": "first"},
        )
    )
    second_path.write_text(
        _log_line(
            1747368835999,
            "barcode_scanned",
            {"sample_expected": "second", "sample_scanned": "second"},
        )
    )

    with pytest.raises(SchemaError, match="multiple collection dates") as error:
        cw.logs.convert_raw_logs_to_study_manager_summary(
            cw.io.load_raw_logs([first_path, second_path])
        )

    message = str(error.value)
    assert "participant='01', day='D1'" in message
    assert first_path.name in message
    assert second_path.name in message

    with pytest.warns(UserWarning):
        summary, report = cw.logs.convert_raw_logs_to_study_manager_summary(
            cw.io.load_raw_logs([first_path, second_path]),
            errors="warn",
            create_report=True,
        )
    issue = report["issues"].iloc[0]
    assert json.loads(issue["details"])["classification"] == (
        "unique_samples_spread_across_dates"
    )
    assert issue["proposed_action"] == "use_earliest_collection_date"
    assert report["summary"]["recorded_sample_event_count"] == 2
    assert pd.isna(summary.loc["01", ("D1", "day", "date")])

    decisions = report["issues"].copy()
    decisions["user_decision"] = "accept"
    resolved = cw.logs.convert_raw_logs_to_study_manager_summary(
        cw.io.load_raw_logs([first_path, second_path]),
        errors="raise",
        issue_decisions=decisions,
    )
    assert resolved.loc["01", ("D1", "day", "date")] == pd.Timestamp(
        "2025-05-15", tz="Europe/Berlin"
    )

    decisions = report["issues"].copy()
    decisions["user_decision"] = "change"
    decisions["user_decision_value"] = "use_latest_collection_date"
    latest = cw.logs.convert_raw_logs_to_study_manager_summary(
        cw.io.load_raw_logs([first_path, second_path]),
        errors="raise",
        issue_decisions=decisions,
    )
    assert latest.loc["01", ("D1", "day", "date")] == pd.Timestamp(
        "2025-05-16", tz="Europe/Berlin"
    )
    assert (
        latest.loc["01", ("D1", "first", "sampling_time")]
        == (summary.loc["01", ("D1", "first", "sampling_time")])
    )
    assert (
        latest.loc["01", ("D1", "second", "sampling_time")]
        == (summary.loc["01", ("D1", "second", "sampling_time")])
    )

    decisions["user_decision_value"] = "use_earliest_collection_date"
    explicit_earliest = cw.logs.convert_raw_logs_to_study_manager_summary(
        cw.io.load_raw_logs([first_path, second_path]),
        errors="raise",
        issue_decisions=decisions,
    )
    assert (
        explicit_earliest.loc["01", ("D1", "day", "date")]
        == resolved.loc["01", ("D1", "day", "date")]
    )


def test_collection_dates_can_be_reassigned_to_canonical_days(tmp_path):
    source_metadata = _study_metadata(["source-a", "source-b"])
    target_metadata = _study_metadata(["target-x", "target-y"])

    def timestamp(value):
        return int(pd.Timestamp(value, tz="Europe/Berlin").timestamp() * 1000)

    first_path = tmp_path / "carwatch_first_01_20250515.csv"
    first_path.write_text(
        _log_line(
            timestamp("2025-05-14 12:00:00"),
            "study_metadata",
            source_metadata,
        )
        + _log_line(
            timestamp("2025-05-15 06:00:00"),
            "spontaneous_awakening",
            {"id": 0},
        )
        + _log_line(
            timestamp("2025-05-15 06:01:00"),
            "barcode_scanned",
            {
                "sample_expected": "source-a",
                "sample_scanned": "source-a",
                "barcode_value": "101",
            },
        )
        + _log_line(
            timestamp("2025-05-15 06:31:00"),
            "barcode_scanned",
            {
                "sample_expected": "source-b",
                "sample_scanned": "source-b",
                "barcode_value": "102",
            },
        )
    )
    second_path = tmp_path / "carwatch_second_01_20250516.csv"
    second_path.write_text(
        _log_line(
            timestamp("2025-05-16 05:50:00"),
            "study_metadata",
            source_metadata,
        )
        + _log_line(
            timestamp("2025-05-16 06:00:00"),
            "spontaneous_awakening",
            {"id": 0},
        )
        + _log_line(
            timestamp("2025-05-16 06:01:00"),
            "barcode_scanned",
            {
                "sample_expected": "source-a",
                "sample_scanned": "source-a",
                "barcode_value": "201",
            },
        )
        + _log_line(
            timestamp("2025-05-16 06:31:00"),
            "barcode_scanned",
            {
                "sample_expected": "source-b",
                "sample_scanned": "source-b",
                "barcode_value": "202",
            },
        )
    )
    target_path = tmp_path / "carwatch_target_01_20250517.csv"
    target_path.write_text(
        _log_line(
            timestamp("2025-05-17 12:00:00"),
            "study_metadata",
            target_metadata,
        )
    )
    raw_logs = cw.io.load_raw_logs([first_path, second_path, target_path])

    with pytest.warns(UserWarning):
        _, report = cw.logs.convert_raw_logs_to_study_manager_summary(
            raw_logs,
            errors="warn",
            create_report=True,
        )
    decisions = report["issues"].copy()
    missing_awakening = _issue_mask(decisions, "missing_awakening_time")
    assert decisions.loc[missing_awakening, "user_decision"].eq("accept").all()
    assert decisions.loc[~missing_awakening, "user_decision"].eq("accept").all()
    decisions.loc[missing_awakening, "user_decision"] = ""
    multi_date = _issue_mask(decisions, "multiple_collection_dates")
    decisions.loc[multi_date, "user_decision"] = "change"
    valid_mapping = json.dumps(
        {"2025-05-15": "D1", "2025-05-16": "D2"},
        separators=(",", ":"),
    )
    for invalid_value, match in [
        ("{", "JSON objects"),
        ('{"2025-05-15":"D1"}', "every reported date"),
        (
            '{"2025-05-15":"D1","2025-05-16":"D1"}',
            "distinct canonical target days",
        ),
        (
            '{"2025-05-15":"D1","2025-05-16":"D9"}',
            "unknown canonical days",
        ),
    ]:
        invalid_decisions = decisions.copy()
        invalid_decisions.loc[multi_date, "user_decision_value"] = invalid_value
        with pytest.raises(ValueError, match=match):
            cw.logs.convert_raw_logs_to_study_manager_summary(
                raw_logs,
                errors="raise",
                issue_decisions=invalid_decisions,
            )
    decisions.loc[multi_date, "user_decision_value"] = valid_mapping

    resolved, resolved_report = cw.logs.convert_raw_logs_to_study_manager_summary(
        raw_logs,
        errors="raise",
        create_report=True,
        issue_decisions=decisions,
    )

    assert resolved.loc["01", ("D1", "day", "date")] == pd.Timestamp(
        "2025-05-15", tz="Europe/Berlin"
    )
    assert resolved.loc["01", ("D2", "day", "date")] == pd.Timestamp(
        "2025-05-16", tz="Europe/Berlin"
    )
    assert resolved.loc["01", ("D1", "day", "awakening_time")] == pd.Timestamp(
        "2025-05-15 06:00:00", tz="Europe/Berlin"
    )
    assert resolved.loc["01", ("D2", "day", "awakening_time")] == pd.Timestamp(
        "2025-05-16 06:00:00", tz="Europe/Berlin"
    )
    assert resolved.loc["01", ("D1", "source-a", "barcode")] == "101"
    assert resolved.loc["01", ("D2", "target-x", "barcode")] == "201"
    assert resolved.loc["01", ("D2", "target-y", "barcode")] == "202"
    assert resolved.loc["01", ("D2", "target-x", "recorded_sample")] == "target-x"
    resolved_codes = set(_issue_codes(resolved_report["issues"]))
    assert "multiple_collection_dates" in resolved_codes
    assert "possible_reregistration" in resolved_codes
    assert "duplicate_scheduled_sample_events" not in resolved_codes
    assert "missing_scheduled_sample_event" not in resolved_codes

    target_path.write_text(
        _log_line(
            timestamp("2025-05-17 12:00:00"),
            "study_metadata",
            _study_metadata(["target-x", "target-y", "target-z"]),
        )
    )
    incompatible_logs = cw.io.load_raw_logs([first_path, second_path, target_path])
    with pytest.warns(UserWarning):
        _, incompatible_report = cw.logs.convert_raw_logs_to_study_manager_summary(
            incompatible_logs,
            errors="warn",
            create_report=True,
        )
    incompatible_decisions = incompatible_report["issues"].copy()
    incompatible_decisions.loc[
        _issue_mask(incompatible_decisions, "missing_awakening_time"),
        "user_decision",
    ] = ""
    incompatible_multi = _issue_mask(
        incompatible_decisions, "multiple_collection_dates"
    )
    incompatible_decisions.loc[incompatible_multi, "user_decision"] = "change"
    incompatible_decisions.loc[incompatible_multi, "user_decision_value"] = (
        valid_mapping
    )
    with pytest.raises(ValueError, match="compatible source and target"):
        cw.logs.convert_raw_logs_to_study_manager_summary(
            incompatible_logs,
            errors="raise",
            issue_decisions=incompatible_decisions,
        )

    target_path.write_text(
        _log_line(
            timestamp("2025-05-17 12:00:00"),
            "study_metadata",
            target_metadata,
        )
        + _log_line(
            timestamp("2025-05-18 06:00:00"),
            "spontaneous_awakening",
            {"id": 0},
        )
        + _log_line(
            timestamp("2025-05-18 06:01:00"),
            "barcode_scanned",
            {
                "sample_expected": "target-x",
                "sample_scanned": "target-x",
                "barcode_value": "301",
            },
        )
        + _log_line(
            timestamp("2025-05-18 06:31:00"),
            "barcode_scanned",
            {
                "sample_expected": "target-y",
                "sample_scanned": "target-y",
                "barcode_value": "302",
            },
        )
    )
    occupied_logs = cw.io.load_raw_logs([first_path, second_path, target_path])
    with pytest.warns(UserWarning):
        _, occupied_report = cw.logs.convert_raw_logs_to_study_manager_summary(
            occupied_logs,
            errors="warn",
            create_report=True,
        )
    occupied_decisions = occupied_report["issues"].copy()
    occupied_decisions.loc[
        _issue_mask(occupied_decisions, "missing_awakening_time"),
        "user_decision",
    ] = ""
    original_multi = _issue_mask(occupied_decisions, "multiple_collection_dates") & (
        occupied_decisions.index.get_level_values("day") == "D1"
    )
    occupied_decisions.loc[original_multi, "user_decision"] = "change"
    occupied_decisions.loc[original_multi, "user_decision_value"] = valid_mapping
    with pytest.warns(UserWarning):
        _, conflict_report = cw.logs.convert_raw_logs_to_study_manager_summary(
            occupied_logs,
            errors="warn",
            create_report=True,
            issue_decisions=occupied_decisions,
        )
    conflict_issues = conflict_report["issues"]
    assert (
        _issue_mask(conflict_issues, "multiple_collection_dates")
        & (conflict_issues.index.get_level_values("day") == "D2")
    ).any()
    assert _issue_mask(conflict_issues, "duplicate_scheduled_sample_events").any()


def test_duplicate_registration_scans_are_grouped_and_left_unresolved(tmp_path):
    first_path = tmp_path / "carwatch_demo_01_20250515.csv"
    second_path = tmp_path / "carwatch_other_01_20250515.csv"
    first_path.write_text(
        _log_line(
            1747282000000,
            "study_metadata",
            _study_metadata(["first", "second"]),
        )
        + _log_line(
            1747282435999,
            "barcode_scanned",
            {"sample_expected": "first", "sample_scanned": "first"},
        )
    )
    second_path.write_text(
        _log_line(
            1747282499999,
            "barcode_scanned",
            {"sample_expected": "first", "sample_scanned": "replacement"},
        )
    )

    with pytest.warns(UserWarning) as caught:
        summary = cw.logs.convert_raw_logs_to_study_manager_summary(
            cw.io.load_raw_logs([first_path, second_path]),
            errors="warn",
        )

    messages = [str(item.message) for item in caught]
    duplicate_message = next(
        message for message in messages if "duplicate events" in message
    )
    assert "participant='01'" in duplicate_message
    assert first_path.name in duplicate_message
    assert second_path.name in duplicate_message
    samples = cw.logs.extract_sample_events_from_summary(summary)
    assert not samples.loc[("01", "D1", "first"), "sampling_event_recorded"]


def test_registration_conversion_deduplicates_csv_and_zip_copies(tmp_path):
    content = _log_line(
        1747282000000,
        "study_metadata",
        _study_metadata(["only"]),
    ) + _log_line(
        1747282435999,
        "barcode_scanned",
        {"sample_expected": "only", "sample_scanned": "only"},
    )
    csv_path = tmp_path / "carwatch_demo_01_20250515.csv"
    csv_path.write_text(content)
    zip_path = tmp_path / "copy.zip"
    with zipfile.ZipFile(zip_path, "w") as archive:
        archive.writestr(csv_path.name, content)

    raw_logs = cw.io.load_raw_logs([csv_path, zip_path])
    summary = cw.logs.convert_raw_logs_to_study_manager_summary(raw_logs)
    samples = cw.logs.extract_sample_events_from_summary(summary)

    assert samples["sampling_event_recorded"].sum() == 1


def test_conversion_report_is_optional_tabular_and_deterministic(tmp_path):
    path = tmp_path / "carwatch_demo_01_20250515.csv"
    path.write_text(
        _log_line(
            1747282000000,
            "study_metadata",
            _study_metadata(["tube-x", "baseline"]),
        )
        + _log_line(
            1747282435999,
            "barcode_scanned",
            {"sample_expected": "tube-x", "sample_scanned": "tube-x"},
        )
        + _log_line(
            1747282499999,
            "barcode_scanned",
            {"sample_expected": "baseline", "sample_scanned": "baseline"},
        )
    )
    raw_logs = cw.io.load_raw_logs(path)

    default_result = cw.logs.convert_raw_logs_to_study_manager_summary(raw_logs)
    result, report = cw.logs.convert_raw_logs_to_study_manager_summary(
        raw_logs,
        create_report=True,
    )
    _, repeated_report = cw.logs.convert_raw_logs_to_study_manager_summary(
        raw_logs,
        create_report=True,
    )
    _, reversed_report = cw.logs.convert_raw_logs_to_study_manager_summary(
        raw_logs.iloc[::-1],
        create_report=True,
    )

    assert isinstance(default_result, pd.DataFrame)
    assert_frame_equal(result, default_result)
    assert set(report) == {"summary", "issues"}
    assert {key: value for key, value in report.items() if key != "issues"} == {
        key: value for key, value in repeated_report.items() if key != "issues"
    }
    assert_frame_equal(report["issues"], repeated_report["issues"])
    assert_frame_equal(report["issues"], reversed_report["issues"])
    assert report["summary"] == {
        "input_event_count": 3,
        "input_participant_count": 1,
        "input_source_file_count": 1,
        "output_participant_count": 1,
        "canonical_day_count": 1,
        "expected_sample_position_count": 2,
        "recorded_sample_event_count": 2,
        "issue_count": 0,
    }
    assert report["issues"].index.names == [
        "participant",
        "day",
        "sample_id",
        "code",
    ]
    assert report["issues"].columns.tolist() == [
        "registration",
        "registration_day",
        "sample_position",
        "issue_id",
        "message",
        "details",
        "proposed_action",
        "proposed_action_description",
        "resolution_status",
        "user_decision",
        "user_decision_value",
    ]
    protocol = cw.logs.summarize_protocol(raw_logs)
    assert protocol.to_dict(orient="records") == [
        {
            "registration": 1,
            "study_name": None,
            "canonical_days": [{"registration_day": 1, "day": "D1"}],
            "study_days": 1,
            "saliva_ids": ["tube-x", "baseline"],
            "saliva_times": ["0", "1"],
            "saliva_absolute_times": [],
            "check_duplicates": True,
            "has_evening_salivette": False,
            "order_source": "cohort_inference",
        }
    ]


def test_conversion_report_keeps_warnings_and_groups_scan_decisions(tmp_path):
    first_path = tmp_path / "carwatch_demo_01_20250515.csv"
    second_path = tmp_path / "carwatch_other_01_20250516.csv"
    first_path.write_text(
        _log_line(
            1747282000000,
            "study_metadata",
            _study_metadata(["first"]),
        )
        + _log_line(
            1747282435999,
            "barcode_scanned",
            {"sample_expected": "first", "sample_scanned": "first"},
        )
    )
    second_path.write_text(
        _log_line(
            1747368835999,
            "barcode_scanned",
            {"sample_expected": "first", "sample_scanned": "replacement"},
        )
    )

    with pytest.warns(UserWarning) as caught:
        summary, report = cw.logs.convert_raw_logs_to_study_manager_summary(
            cw.io.load_raw_logs([first_path, second_path]),
            errors="warn",
            create_report=True,
        )

    assert len(caught) == 2
    assert set(_issue_codes(report["issues"])) == {
        "multiple_collection_dates",
        "duplicate_scheduled_sample_events",
    }
    multi_date = (
        report["issues"]
        .loc[_issue_mask(report["issues"], "multiple_collection_dates")]
        .iloc[0]
    )
    assert multi_date.name[0] == "01"
    assert multi_date.name[1] == "D1"
    multi_date_details = json.loads(multi_date["details"])
    assert multi_date_details["classification"] == "repeated_samples_across_dates"
    assert [entry["date"] for entry in multi_date_details["dates"]] == [
        "2025-05-15",
        "2025-05-16",
    ]
    duplicate = (
        report["issues"]
        .loc[_issue_mask(report["issues"], "duplicate_scheduled_sample_events")]
        .iloc[0]
    )
    duplicate_details = json.loads(duplicate["details"])
    assert duplicate_details["retained_occurrence"]["source_file"] == (first_path.name)
    assert duplicate_details["other_occurrences"][0]["source_file"] == (
        second_path.name
    )
    assert "actions" not in report
    assert report["summary"]["recorded_sample_event_count"] == 0
    assert pd.isna(summary.loc["01", ("D1", "first", "recorded_sample")])
    assert pd.isna(summary.loc["01", ("D1", "day", "date")])


def test_conversion_reports_non_increasing_sampling_times(tmp_path):
    metadata = _study_metadata(["tube-1", "tube-2", "tube-3", "tube-4"])
    path = tmp_path / "carwatch_demo_01_20250515.csv"
    path.write_text(
        _log_line(1747282000000, "study_metadata", metadata)
        + _log_line(1747282100000, "spontaneous_awakening", {"id": 0})
        + _log_line(
            1747282435999,
            "barcode_scanned",
            {
                "sample_expected": "tube-2",
                "sample_scanned": "tube-2",
                "barcode_value": "002",
            },
        )
        + _log_line(
            1747282535999,
            "barcode_scanned",
            {
                "sample_expected": "tube-3",
                "sample_scanned": "tube-3",
                "barcode_value": "003",
            },
        )
        + _log_line(
            1747282635999,
            "barcode_scanned",
            {
                "sample_expected": "tube-4",
                "sample_scanned": "tube-4",
                "barcode_value": "004",
            },
        )
        + _log_line(
            1747282735999,
            "barcode_scanned",
            {
                "sample_expected": "tube-1",
                "sample_scanned": "tube-1",
                "barcode_value": "001",
            },
        )
    )
    raw_logs = cw.io.load_raw_logs(path)

    with pytest.warns(UserWarning, match="sample-position order"):
        unresolved, report = cw.logs.convert_raw_logs_to_study_manager_summary(
            raw_logs,
            errors="warn",
            create_report=True,
        )

    issue = (
        report["issues"]
        .loc[_issue_mask(report["issues"], "non_increasing_sampling_times")]
        .iloc[0]
    )
    details = json.loads(issue["details"])
    assert issue["proposed_action"] == "drop_day"
    assert issue["user_decision"] == "accept"
    assert issue["resolution_status"] == "unresolved"
    assert "\n" not in issue["message"]
    assert [row["sample_position"] for row in details["recordings"]] == [1, 2, 3, 4]
    assert details["non_increasing_transitions"][0]["from_sample_position"] == 1
    assert details["sort_samples_by_time_available"] is True
    assert pd.notna(unresolved.loc["01", ("D1", "tube-1", "sampling_time")])

    dropped = cw.logs.convert_raw_logs_to_study_manager_summary(
        raw_logs,
        errors="raise",
        issue_decisions=report["issues"],
    )
    assert pd.isna(dropped.loc["01", ("D1", "day", "date")])
    assert pd.isna(dropped.loc["01", ("D1", "tube-1", "sampling_time")])


def test_conversion_can_sort_complete_scan_events_by_time(tmp_path):
    metadata = _study_metadata(["tube-1", "tube-2", "tube-3", "tube-4"])
    path = tmp_path / "carwatch_demo_01_20250515.csv"
    path.write_text(
        _log_line(1747282000000, "study_metadata", metadata)
        + _log_line(
            1747282435999,
            "barcode_scanned",
            {
                "sample_expected": "tube-2",
                "sample_scanned": "tube-2",
                "barcode_value": "002",
            },
        )
        + _log_line(
            1747282535999,
            "barcode_scanned",
            {
                "sample_expected": "tube-3",
                "sample_scanned": "tube-3",
                "barcode_value": "003",
            },
        )
        + _log_line(
            1747282635999,
            "barcode_scanned",
            {
                "sample_expected": "tube-4",
                "sample_scanned": "tube-4",
                "barcode_value": "004",
            },
        )
        + _log_line(
            1747282735999,
            "barcode_scanned",
            {
                "sample_expected": "tube-1",
                "sample_scanned": "tube-1",
                "barcode_value": "001",
            },
        )
    )
    raw_logs = cw.io.load_raw_logs(path)
    with pytest.warns(UserWarning):
        _, report = cw.logs.convert_raw_logs_to_study_manager_summary(
            raw_logs,
            errors="warn",
            create_report=True,
        )
    decisions = report["issues"].copy()
    issue = _issue_mask(decisions, "non_increasing_sampling_times")
    decisions.loc[issue, "user_decision"] = "change"
    decisions.loc[issue, "user_decision_value"] = "sort_samples_by_time"

    resolved, resolved_report = cw.logs.convert_raw_logs_to_study_manager_summary(
        raw_logs,
        errors="raise",
        create_report=True,
        issue_decisions=decisions,
    )

    times = [
        resolved.loc["01", ("D1", sample, "sampling_time")]
        for sample in ["tube-1", "tube-2", "tube-3", "tube-4"]
    ]
    assert times == sorted(times)
    assert resolved.loc["01", ("D1", "tube-1", "barcode")] == "002"
    assert resolved.loc["01", ("D1", "tube-1", "recorded_sample")] == "tube-2"
    assert resolved.loc["01", ("D1", "tube-4", "barcode")] == "001"
    resolved_issue = (
        resolved_report["issues"]
        .loc[
            _issue_mask(
                resolved_report["issues"],
                "non_increasing_sampling_times",
            )
        ]
        .iloc[0]
    )
    assert resolved_issue["resolution_status"] == "resolved"


def test_conversion_report_keeps_exact_copy_deduplication_structural(tmp_path):
    content = _log_line(
        1747282000000,
        "study_metadata",
        _study_metadata(["only"]),
    ) + _log_line(
        1747282435999,
        "barcode_scanned",
        {"sample_expected": "only", "sample_scanned": "only"},
    )
    csv_path = tmp_path / "carwatch_demo_01_20250515.csv"
    csv_path.write_text(content)
    zip_path = tmp_path / "copy.zip"
    with zipfile.ZipFile(zip_path, "w") as archive:
        archive.writestr(csv_path.name, content)

    _, report = cw.logs.convert_raw_logs_to_study_manager_summary(
        cw.io.load_raw_logs([csv_path, zip_path]),
        create_report=True,
    )
    raw_logs = cw.io.load_raw_logs([zip_path, csv_path]).iloc[::-1]
    _, reversed_report = cw.logs.convert_raw_logs_to_study_manager_summary(
        raw_logs,
        create_report=True,
    )

    assert "actions" not in report
    assert report["issues"].empty
    assert report["summary"]["recorded_sample_event_count"] == 1
    assert_frame_equal(report["issues"], reversed_report["issues"])


def test_conversion_report_records_missing_manifest_registration(tmp_path):
    first_config = _study_metadata(["first"])
    second_config = _study_metadata(["second"], study_days=2)
    path = tmp_path / "carwatch_demo_01_20250515.csv"
    path.write_text(
        _log_line(1747282000000, "study_metadata", first_config)
        + _log_line(
            1747282435999,
            "barcode_scanned",
            {"sample_expected": "first", "sample_scanned": "first"},
        )
    )

    with pytest.warns(UserWarning):
        summary, report = cw.logs.convert_raw_logs_to_study_manager_summary(
            cw.io.load_raw_logs(path),
            protocol_manifest=[first_config, second_config],
            errors="warn",
            create_report=True,
        )

    protocol = cw.logs.summarize_protocol(
        cw.io.load_raw_logs(path),
        protocol_manifest=[first_config, second_config],
        errors="warn",
    )
    assert protocol.loc[1, "order_source"] == "manifest"
    issue = (
        report["issues"]
        .loc[_issue_mask(report["issues"], "manifest_registration_missing")]
        .iloc[0]
    )
    assert issue.name[0] == "01"
    assert pd.isna(issue.name[1])
    assert pd.isna(issue.name[2])
    assert issue.name[3] == "manifest_registration_missing"
    assert issue["registration"] == 2
    assert json.loads(issue["details"])["canonical_days"] == ["D2", "D3"]
    assert report["summary"]["canonical_day_count"] == 3
    assert report["summary"]["expected_sample_position_count"] == 3
    assert summary.loc["01", ("D2", "day", "registration")] == 2


def test_issue_report_csv_roundtrip_and_accept_proposed_action(tmp_path):
    metadata = _study_metadata(["first", "second"])
    metadata["saliva_times"] = [0, 30]
    path = tmp_path / "carwatch_demo_01_20250515.csv"
    path.write_text(
        _log_line(1747282000000, "study_metadata", metadata)
        + _log_line(
            1747282435999,
            "barcode_scanned",
            {"sample_expected": "first", "sample_scanned": "first"},
        )
        + _log_line(
            1747282499999,
            "barcode_scanned",
            {"sample_expected": "first", "sample_scanned": "replacement"},
        )
        + _log_line(
            1747282599999,
            "barcode_scanned",
            {"sample_expected": "second", "sample_scanned": "second"},
        )
    )
    raw_logs = cw.io.load_raw_logs(path)
    with pytest.warns(UserWarning):
        unresolved, report = cw.logs.convert_raw_logs_to_study_manager_summary(
            raw_logs,
            errors="warn",
            create_report=True,
        )
    assert pd.isna(unresolved.loc["01", ("D1", "first", "sampling_time")])

    issues = report["issues"].copy()
    issues.loc[
        _issue_mask(issues, "duplicate_scheduled_sample_events"),
        "user_decision",
    ] = "accept"
    issue_path = tmp_path / "conversion_issues.csv"
    issues.drop(columns="user_decision_value").to_csv(issue_path)
    loaded = cw.logs.load_conversion_issue_report(issue_path)

    resolved, resolved_report = cw.logs.convert_raw_logs_to_study_manager_summary(
        raw_logs,
        errors="raise",
        create_report=True,
        issue_decisions=loaded,
    )

    assert loaded.index.names == ["participant", "day", "sample_id", "code"]
    assert loaded["user_decision_value"].eq("").all()
    assert resolved.loc["01", ("D1", "first", "recorded_sample")] == "first"
    assert resolved_report["issues"].iloc[0]["user_decision"] == "accept"
    assert resolved_report["issues"].iloc[0]["proposed_action"] == (
        "keep_earliest_scan"
    )


def test_prefilled_decisions_are_applied_only_when_report_is_submitted(tmp_path):
    metadata = _study_metadata(["first", "second"])
    metadata["saliva_times"] = [0, 30]
    path = tmp_path / "carwatch_demo_01_20250515.csv"
    path.write_text(
        _log_line(1747282000000, "study_metadata", metadata)
        + _log_line(1747282410799, "spontaneous_awakening", {"id": 0})
        + _log_line(
            1747282435999,
            "barcode_scanned",
            {"sample_expected": "first", "sample_scanned": "first"},
        )
    )
    raw_logs = cw.io.load_raw_logs(path)

    with pytest.warns(UserWarning):
        unresolved, report = cw.logs.convert_raw_logs_to_study_manager_summary(
            raw_logs,
            errors="warn",
            create_report=True,
        )

    issues = report["issues"]
    assert issues["user_decision"].eq("accept").all()
    assert issues["resolution_status"].eq("unresolved").all()
    assert pd.isna(unresolved.loc["01", ("D1", "second", "sampling_time")])

    diary_path = tmp_path / "manual_diary.csv"
    diary_path.write_text(
        "participant,day,date,awakening_time,sampling_time_1,sampling_time_2\n"
        "01,D1,2025-05-15,06:13,06:13,06:43\n"
    )
    resolved, resolved_report = cw.logs.convert_raw_logs_to_study_manager_summary(
        raw_logs,
        errors="raise",
        create_report=True,
        issue_decisions=issues,
        manual_diary=cw.io.load_manual_diary(diary_path),
    )
    assert resolved.loc["01", ("D1", "second", "sampling_time")] == pd.Timestamp(
        "2025-05-15 06:43", tz="Europe/Berlin"
    )
    assert resolved.loc["01", ("D1", "first", "sampling_time_source")] == "app"
    assert (
        resolved.loc["01", ("D1", "second", "sampling_time_source")] == "manual_diary"
    )
    merged = cw.merge.merge_saliva(
        resolved,
        pd.DataFrame(
            {"cortisol": [1.0, 2.0]},
            index=pd.MultiIndex.from_tuples(
                [("01", "D1", 1), ("01", "D1", 2)],
                names=["participant", "day", "sample_position"],
            ),
        ),
        match_on="position",
    )
    merged_events = cw.logs.extract_sample_events_from_summary(merged)
    assert merged_events["sampling_time_source"].tolist() == [
        "app",
        "manual_diary",
    ]
    assert resolved_report["issues"]["resolution_status"].eq("resolved").all()

    cleared = issues.copy()
    cleared["user_decision"] = ""
    with pytest.warns(UserWarning):
        still_unresolved = cw.logs.convert_raw_logs_to_study_manager_summary(
            raw_logs,
            errors="warn",
            issue_decisions=cleared,
        )
    assert pd.isna(still_unresolved.loc["01", ("D1", "second", "sampling_time")])


def test_manual_awakening_time_enables_relative_sampling_time_patch(tmp_path):
    metadata = _study_metadata(["first", "second"])
    metadata["saliva_times"] = [0, 30]
    path = tmp_path / "carwatch_demo_01_20250515.csv"
    path.write_text(
        _log_line(1747282000000, "study_metadata", metadata)
        + _log_line(
            1747282435999,
            "barcode_scanned",
            {"sample_expected": "first", "sample_scanned": "first"},
        )
    )
    raw_logs = cw.io.load_raw_logs(path)

    with pytest.warns(UserWarning):
        unresolved, report = cw.logs.convert_raw_logs_to_study_manager_summary(
            raw_logs,
            errors="warn",
            create_report=True,
        )

    issues = report["issues"].copy()
    missing_awakening = _issue_mask(issues, "missing_awakening_time")
    assert missing_awakening.sum() == 1
    awakening_issue = issues.loc[missing_awakening].iloc[0]
    assert awakening_issue["proposed_action"] == "use_manual_diary_awakening_time"
    assert (
        awakening_issue["proposed_action_description"]
        == "Use the awakening time from the manual diary."
    )
    assert awakening_issue["user_decision"] == "accept"
    assert awakening_issue["user_decision_value"] == ""
    assert pd.isna(unresolved.loc["01", ("D1", "day", "awakening_time")])

    invalid_default = issues.copy()
    invalid_default.loc[missing_awakening, "user_decision"] = "change"
    invalid_default.loc[missing_awakening, "user_decision_value"] = "use_default"
    with pytest.raises(ValueError, match="only supported"):
        cw.logs.convert_raw_logs_to_study_manager_summary(
            raw_logs,
            errors="raise",
            issue_decisions=invalid_default,
        )

    without_anchor = issues.copy()
    without_anchor.loc[missing_awakening, "user_decision"] = ""
    missing_samples = _issue_mask(without_anchor, "missing_scheduled_sample_event")
    without_anchor.loc[missing_samples, "user_decision"] = "change"
    without_anchor.loc[missing_samples, "user_decision_value"] = "use_default"
    with pytest.warns(UserWarning) as caught:
        still_unresolved = cw.logs.convert_raw_logs_to_study_manager_summary(
            raw_logs,
            errors="warn",
            issue_decisions=without_anchor,
        )
    assert any("patch was not applied" in str(item.message) for item in caught)
    assert pd.isna(still_unresolved.loc["01", ("D1", "second", "sampling_time")])

    diary_path = tmp_path / "manual_diary.csv"
    diary_path.write_text(
        "participant,day,date,awakening_time,sampling_time_1,sampling_time_2\n"
        "01,D1,2025-05-15,06:00,06:00,06:30\n"
    )
    diary = cw.io.load_manual_diary(diary_path)
    resolved = cw.logs.convert_raw_logs_to_study_manager_summary(
        raw_logs,
        errors="raise",
        issue_decisions=issues,
        manual_diary=diary,
    )

    assert resolved.loc["01", ("D1", "day", "awakening_time")] == pd.Timestamp(
        "2025-05-15 06:00", tz="Europe/Berlin"
    )
    assert resolved.loc["01", ("D1", "day", "awakening_type")] == "manual_diary"
    assert resolved.loc["01", ("D1", "second", "sampling_time")] == pd.Timestamp(
        "2025-05-15 06:30", tz="Europe/Berlin"
    )


@pytest.mark.parametrize(
    ("value", "match"),
    [
        ("2025/05/15 06:00", "YYYY-MM-DD HH:MM"),
        ("2025-05-16 06:00", "does not match"),
        ("2025-03-30 02:30", "ambiguous or nonexistent"),
    ],
)
def test_manual_awakening_time_validates_local_timestamp(tmp_path, value, match):
    metadata = _study_metadata(["first", "second"])
    path = tmp_path / "carwatch_demo_01_20250515.csv"
    path.write_text(
        _log_line(1747282000000, "study_metadata", metadata)
        + _log_line(
            1747282435999,
            "barcode_scanned",
            {"sample_expected": "first", "sample_scanned": "first"},
        )
    )
    raw_logs = cw.io.load_raw_logs(path)
    with pytest.warns(UserWarning):
        _, report = cw.logs.convert_raw_logs_to_study_manager_summary(
            raw_logs,
            errors="warn",
            create_report=True,
        )
    decisions = report["issues"].copy()
    decisions.loc[
        _issue_mask(decisions, "missing_awakening_time"),
        "user_decision",
    ] = "change"
    decisions.loc[
        _issue_mask(decisions, "missing_awakening_time"),
        "user_decision_value",
    ] = value

    with pytest.raises(ValueError, match=match):
        cw.logs.convert_raw_logs_to_study_manager_summary(
            raw_logs,
            errors="raise",
            issue_decisions=decisions,
        )


def test_explicit_awakening_time_change_records_manual_override(tmp_path):
    metadata = _study_metadata(["first", "second"])
    metadata["saliva_times"] = [0, 30]
    path = tmp_path / "carwatch_demo_01_20250515.csv"
    path.write_text(
        _log_line(1747282000000, "study_metadata", metadata)
        + _log_line(
            1747282435999,
            "barcode_scanned",
            {"sample_expected": "first", "sample_scanned": "first"},
        )
    )
    raw_logs = cw.io.load_raw_logs(path)
    with pytest.warns(UserWarning):
        _, report = cw.logs.convert_raw_logs_to_study_manager_summary(
            raw_logs,
            errors="warn",
            create_report=True,
        )
    decisions = report["issues"].copy()
    missing_awakening = _issue_mask(decisions, "missing_awakening_time")
    decisions.loc[missing_awakening, "user_decision"] = "change"
    decisions.loc[missing_awakening, "user_decision_value"] = "2025-05-15 06:00"
    missing_sample = _issue_mask(decisions, "missing_scheduled_sample_event")
    decisions.loc[missing_sample, "user_decision"] = "drop_sample"

    result = cw.logs.convert_raw_logs_to_study_manager_summary(
        raw_logs,
        errors="raise",
        issue_decisions=decisions,
    )

    assert result.loc["01", ("D1", "day", "awakening_type")] == "manual_override"


def test_manual_diary_sampling_time_takes_precedence_for_patch(tmp_path):
    metadata = _study_metadata(["first", "second"])
    metadata["saliva_times"] = [0, 30]
    path = tmp_path / "carwatch_demo_01_20250515.csv"
    path.write_text(
        _log_line(1747282000000, "study_metadata", metadata)
        + _log_line(1747282410799, "spontaneous_awakening", {"id": 0})
        + _log_line(
            1747282435999,
            "barcode_scanned",
            {"sample_expected": "first", "sample_scanned": "first"},
        )
    )
    diary_path = tmp_path / "manual_diary.csv"
    diary_path.write_text(
        "participant,day,date,awakening_time,sampling_time_1,sampling_time_2\n"
        "01,D1,2025-05-15,06:00,06:13,07:45\n"
    )
    raw_logs = cw.io.load_raw_logs(path)
    diary = cw.io.load_manual_diary(diary_path)
    with pytest.warns(UserWarning):
        unresolved, report = cw.logs.convert_raw_logs_to_study_manager_summary(
            raw_logs,
            errors="warn",
            create_report=True,
            manual_diary=diary,
        )

    assert pd.isna(unresolved.loc["01", ("D1", "second", "sampling_time")])
    resolved = cw.logs.convert_raw_logs_to_study_manager_summary(
        raw_logs,
        errors="raise",
        issue_decisions=report["issues"],
        sampling_schedule=[0, 90],
        manual_diary=diary,
    )

    assert resolved.loc["01", ("D1", "first", "sampling_time")] == pd.Timestamp(
        "2025-05-15 06:13:55", tz="Europe/Berlin"
    )
    assert resolved.loc["01", ("D1", "second", "sampling_time")] == pd.Timestamp(
        "2025-05-15 07:45", tz="Europe/Berlin"
    )


def test_manual_diary_requires_matching_value_for_accepted_patch(tmp_path):
    metadata = _study_metadata(["first", "second"])
    path = tmp_path / "carwatch_demo_01_20250515.csv"
    path.write_text(
        _log_line(1747282000000, "study_metadata", metadata)
        + _log_line(1747282410799, "spontaneous_awakening", {"id": 0})
        + _log_line(
            1747282435999,
            "barcode_scanned",
            {"sample_expected": "first", "sample_scanned": "first"},
        )
    )
    diary_path = tmp_path / "manual_diary.csv"
    diary_path.write_text(
        "participant,day,date,awakening_time,sampling_time_1,sampling_time_2\n"
        "01,D1,2025-05-15,06:00,06:13,\n"
    )
    raw_logs = cw.io.load_raw_logs(path)
    diary = cw.io.load_manual_diary(diary_path)
    with pytest.warns(UserWarning):
        _, report = cw.logs.convert_raw_logs_to_study_manager_summary(
            raw_logs,
            errors="warn",
            create_report=True,
            manual_diary=diary,
        )

    with pytest.raises(ValueError, match="contains no 'sampling_time_2'"):
        cw.logs.convert_raw_logs_to_study_manager_summary(
            raw_logs,
            errors="warn",
            issue_decisions=report["issues"],
            manual_diary=diary,
        )


def test_manual_diary_sampling_date_must_match_canonical_day(tmp_path):
    metadata = _study_metadata(["first", "second"])
    path = tmp_path / "carwatch_demo_01_20250515.csv"
    path.write_text(
        _log_line(1747282000000, "study_metadata", metadata)
        + _log_line(1747282410799, "spontaneous_awakening", {"id": 0})
        + _log_line(
            1747282435999,
            "barcode_scanned",
            {"sample_expected": "first", "sample_scanned": "first"},
        )
    )
    diary_path = tmp_path / "manual_diary.csv"
    diary_path.write_text(
        "participant,day,date,awakening_time,sampling_time_1,sampling_time_2\n"
        "01,D1,2025-05-16,06:00,06:13,06:45\n"
    )
    raw_logs = cw.io.load_raw_logs(path)
    diary = cw.io.load_manual_diary(diary_path)
    with pytest.warns(UserWarning):
        _, report = cw.logs.convert_raw_logs_to_study_manager_summary(
            raw_logs,
            errors="warn",
            create_report=True,
            manual_diary=diary,
        )

    with pytest.raises(
        ValueError, match="does not match the canonical collection date"
    ):
        cw.logs.convert_raw_logs_to_study_manager_summary(
            raw_logs,
            errors="raise",
            issue_decisions=report["issues"],
            manual_diary=diary,
        )


def test_manual_diary_rejects_nonexistent_local_time_when_patching(tmp_path):
    metadata = _study_metadata(["first", "second"])
    metadata_timestamp = int(
        pd.Timestamp("2025-03-30 01:00", tz="Europe/Berlin").timestamp() * 1000
    )
    scan_timestamp = int(
        pd.Timestamp("2025-03-30 01:30", tz="Europe/Berlin").timestamp() * 1000
    )
    path = tmp_path / "carwatch_demo_01_20250330.csv"
    path.write_text(
        _log_line(metadata_timestamp, "study_metadata", metadata)
        + _log_line(
            scan_timestamp,
            "barcode_scanned",
            {"sample_expected": "first", "sample_scanned": "first"},
        )
    )
    diary_path = tmp_path / "manual_diary.csv"
    diary_path.write_text(
        "participant,day,date,awakening_time,sampling_time_1,sampling_time_2\n"
        "01,D1,2025-03-30,02:30,02:30,03:30\n"
    )
    raw_logs = cw.io.load_raw_logs(path)
    diary = cw.io.load_manual_diary(diary_path)
    with pytest.warns(UserWarning):
        _, report = cw.logs.convert_raw_logs_to_study_manager_summary(
            raw_logs,
            errors="warn",
            create_report=True,
            manual_diary=diary,
        )

    with pytest.raises(ValueError, match="ambiguous or nonexistent"):
        cw.logs.convert_raw_logs_to_study_manager_summary(
            raw_logs,
            errors="raise",
            issue_decisions=report["issues"],
            manual_diary=diary,
        )


def test_issue_report_loader_accepts_participant_only_index(tmp_path):
    issues = pd.DataFrame(
        {
            "code": ["missing_scheduled_sample_event"],
            "issue_id": ["issue-1"],
            "user_decision": ["accept"],
        },
        index=pd.Index(["01"], name="participant"),
    )
    path = tmp_path / "issues.csv"
    issues.to_csv(path)

    loaded = cw.logs.load_conversion_issue_report(path)

    assert loaded.index.names == ["participant", "day", "sample_id", "code"]
    assert loaded.index.get_level_values("participant").tolist() == ["01"]
    assert loaded.index.get_level_values("day").isna().all()
    assert loaded.index.get_level_values("sample_id").isna().all()
    assert loaded.index.get_level_values("code").tolist() == [
        "missing_scheduled_sample_event"
    ]


def test_accept_overrides_invalid_expected_sample_with_recorded_sample(tmp_path):
    metadata = _study_metadata(["tube-x", "baseline"])
    path = tmp_path / "carwatch_demo_01_20250515.csv"
    path.write_text(
        _log_line(1747282000000, "study_metadata", metadata)
        + _log_line(
            1747282435999,
            "barcode_scanned",
            {
                "sample_expected": "invalid",
                "sample_scanned": "tube-x",
                "barcode_value": "001",
            },
        )
        + _log_line(
            1747283335999,
            "barcode_scanned",
            {
                "sample_expected": "baseline",
                "sample_scanned": "baseline",
                "barcode_value": "002",
            },
        )
    )
    raw_logs = cw.io.load_raw_logs(path)
    with pytest.warns(UserWarning, match="absent from active"):
        unresolved, report = cw.logs.convert_raw_logs_to_study_manager_summary(
            raw_logs,
            errors="warn",
            create_report=True,
        )

    assert _issue_codes(report["issues"]).tolist() == [
        "expected_sample_not_in_active_metadata"
    ]
    issue = report["issues"].iloc[0]
    assert issue["proposed_action"] == "override_expected_sample"
    assert "'invalid'" in issue["proposed_action_description"]
    assert "'tube-x'" in issue["proposed_action_description"]
    assert pd.isna(unresolved.loc["01", ("D1", "tube-x", "sampling_time")])

    decisions = report["issues"].copy()
    decisions["user_decision"] = "accept"
    resolved, resolved_report = cw.logs.convert_raw_logs_to_study_manager_summary(
        raw_logs,
        errors="raise",
        create_report=True,
        issue_decisions=decisions,
    )

    assert resolved.loc["01", ("D1", "tube-x", "barcode")] == "001"
    assert resolved.loc["01", ("D1", "tube-x", "recorded_sample")] == "tube-x"
    assert resolved_report["issues"]["user_decision"].tolist() == ["accept"]


def test_manual_override_uses_exact_registered_sample_id(tmp_path):
    metadata = _study_metadata(["tube-q", "baseline"])
    path = tmp_path / "carwatch_demo_01_20250515.csv"
    path.write_text(
        _log_line(1747282000000, "study_metadata", metadata)
        + _log_line(
            1747282435999,
            "barcode_scanned",
            {
                "sample_expected": "invalid",
                "sample_scanned": "also-invalid",
                "barcode_value": "001",
            },
        )
        + _log_line(
            1747283335999,
            "barcode_scanned",
            {
                "sample_expected": "baseline",
                "sample_scanned": "baseline",
                "barcode_value": "002",
            },
        )
    )
    raw_logs = cw.io.load_raw_logs(path)
    with pytest.warns(UserWarning):
        _, report = cw.logs.convert_raw_logs_to_study_manager_summary(
            raw_logs,
            errors="warn",
            create_report=True,
        )
    decisions = report["issues"].copy()
    decisions.loc[
        _issue_mask(decisions, "missing_awakening_time"),
        "user_decision",
    ] = ""
    invalid = _issue_mask(decisions, "expected_sample_not_in_active_metadata")
    decisions.loc[invalid, "user_decision"] = "override_expected_sample"
    decisions.loc[invalid, "user_decision_value"] = "tube-q"

    resolved = cw.logs.convert_raw_logs_to_study_manager_summary(
        raw_logs,
        errors="raise",
        issue_decisions=decisions,
    )

    assert resolved.loc["01", ("D1", "tube-q", "barcode")] == "001"
    assert resolved.loc["01", ("D1", "tube-q", "recorded_sample")] == "also-invalid"


@pytest.mark.parametrize("target", ["", "unknown"])
def test_manual_override_rejects_empty_or_unknown_target(tmp_path, target):
    metadata = _study_metadata(["known"])
    path = tmp_path / "carwatch_demo_01_20250515.csv"
    path.write_text(
        _log_line(1747282000000, "study_metadata", metadata)
        + _log_line(
            1747282435999,
            "barcode_scanned",
            {"sample_expected": "invalid", "sample_scanned": "invalid"},
        )
    )
    raw_logs = cw.io.load_raw_logs(path)
    with pytest.warns(UserWarning):
        _, report = cw.logs.convert_raw_logs_to_study_manager_summary(
            raw_logs,
            errors="warn",
            create_report=True,
        )
    decisions = report["issues"].copy()
    decisions.loc[
        _issue_mask(decisions, "missing_awakening_time"),
        "user_decision",
    ] = ""
    invalid = _issue_mask(decisions, "expected_sample_not_in_active_metadata")
    decisions.loc[invalid, "user_decision"] = "override_expected_sample"
    decisions.loc[invalid, "user_decision_value"] = target

    match = "non-empty" if not target else "outside the active registration"
    with pytest.raises(ValueError, match=match):
        cw.logs.convert_raw_logs_to_study_manager_summary(
            raw_logs,
            errors="raise",
            issue_decisions=decisions,
        )


def test_manual_override_to_occupied_target_reports_duplicate(tmp_path):
    metadata = _study_metadata(["known"])
    path = tmp_path / "carwatch_demo_01_20250515.csv"
    path.write_text(
        _log_line(1747282000000, "study_metadata", metadata)
        + _log_line(
            1747282435999,
            "barcode_scanned",
            {"sample_expected": "invalid", "sample_scanned": "known"},
        )
        + _log_line(
            1747283335999,
            "barcode_scanned",
            {"sample_expected": "known", "sample_scanned": "known"},
        )
    )
    raw_logs = cw.io.load_raw_logs(path)
    with pytest.warns(UserWarning):
        _, report = cw.logs.convert_raw_logs_to_study_manager_summary(
            raw_logs,
            errors="warn",
            create_report=True,
        )
    invalid_issue = (
        report["issues"]
        .loc[_issue_mask(report["issues"], "expected_sample_not_in_active_metadata")]
        .iloc[0]
    )
    assert invalid_issue["proposed_action"] == "drop_sample"
    decisions = report["issues"].copy()
    invalid = _issue_mask(decisions, "expected_sample_not_in_active_metadata")
    decisions.loc[invalid, "user_decision"] = "override_expected_sample"
    decisions.loc[invalid, "user_decision_value"] = "known"

    with pytest.warns(UserWarning, match="duplicate events"):
        unresolved, resolved_report = cw.logs.convert_raw_logs_to_study_manager_summary(
            raw_logs,
            errors="warn",
            create_report=True,
            issue_decisions=decisions,
        )

    assert "duplicate_scheduled_sample_events" in set(
        _issue_codes(resolved_report["issues"])
    )
    assert pd.isna(unresolved.loc["01", ("D1", "known", "sampling_time")])


def test_accept_reassigns_duplicate_scan_to_missing_recorded_sample(tmp_path):
    metadata = _study_metadata(["tube-3", "tube-4"])
    path = tmp_path / "carwatch_demo_01_20250515.csv"
    path.write_text(
        _log_line(1747282000000, "study_metadata", metadata)
        + _log_line(
            1747282435999,
            "barcode_scanned",
            {
                "sample_expected": "tube-3",
                "sample_scanned": "tube-3",
                "barcode_value": "003",
            },
        )
        + _log_line(
            1747283335999,
            "barcode_scanned",
            {
                "sample_expected": "tube-3",
                "sample_scanned": "tube-4",
                "barcode_value": "004",
            },
        )
    )
    raw_logs = cw.io.load_raw_logs(path)
    with pytest.warns(UserWarning, match="duplicate events"):
        unresolved, report = cw.logs.convert_raw_logs_to_study_manager_summary(
            raw_logs,
            errors="warn",
            create_report=True,
        )

    assert _issue_codes(report["issues"]).tolist() == [
        "duplicate_scheduled_sample_events"
    ]
    issue = report["issues"].iloc[0]
    assert issue["proposed_action"] == "reassign_to_recorded_sample"
    assert json.loads(issue["details"])["proposed_reassignment"]["to_sample"] == (
        "tube-4"
    )
    assert pd.isna(unresolved.loc["01", ("D1", "tube-3", "sampling_time")])
    assert pd.isna(unresolved.loc["01", ("D1", "tube-4", "sampling_time")])

    decisions = report["issues"].copy()
    decisions["user_decision"] = "accept"
    resolved, resolved_report = cw.logs.convert_raw_logs_to_study_manager_summary(
        raw_logs,
        errors="raise",
        create_report=True,
        issue_decisions=decisions,
    )

    assert resolved.loc["01", ("D1", "tube-3", "barcode")] == "003"
    assert resolved.loc["01", ("D1", "tube-4", "barcode")] == "004"
    assert resolved.loc["01", ("D1", "tube-4", "recorded_sample")] == "tube-4"
    assert resolved_report["summary"]["recorded_sample_event_count"] == 2
    assert resolved_report["issues"]["user_decision"].tolist() == ["accept"]


def test_duplicate_scan_does_not_propose_reassignment_to_recorded_target(tmp_path):
    metadata = _study_metadata(["tube-3", "tube-4"])
    path = tmp_path / "carwatch_demo_01_20250515.csv"
    path.write_text(
        _log_line(1747282000000, "study_metadata", metadata)
        + _log_line(
            1747282435999,
            "barcode_scanned",
            {"sample_expected": "tube-3", "sample_scanned": "tube-3"},
        )
        + _log_line(
            1747283335999,
            "barcode_scanned",
            {"sample_expected": "tube-3", "sample_scanned": "tube-4"},
        )
        + _log_line(
            1747284235999,
            "barcode_scanned",
            {"sample_expected": "tube-4", "sample_scanned": "tube-4"},
        )
    )

    with pytest.warns(UserWarning, match="duplicate events"):
        _, report = cw.logs.convert_raw_logs_to_study_manager_summary(
            cw.io.load_raw_logs(path),
            errors="warn",
            create_report=True,
        )

    assert report["issues"].iloc[0]["proposed_action"] == "keep_earliest_scan"


def test_keep_decision_preserves_raw_conflict_and_leaves_summary_empty(tmp_path):
    metadata = _study_metadata(["first"])
    path = tmp_path / "carwatch_demo_01_20250515.csv"
    path.write_text(
        _log_line(1747282000000, "study_metadata", metadata)
        + _log_line(
            1747282435999,
            "barcode_scanned",
            {"sample_expected": "first", "sample_scanned": "first"},
        )
        + _log_line(
            1747282499999,
            "barcode_scanned",
            {"sample_expected": "first", "sample_scanned": "replacement"},
        )
    )
    raw_logs = cw.io.load_raw_logs(path)
    with pytest.warns(UserWarning):
        _, report = cw.logs.convert_raw_logs_to_study_manager_summary(
            raw_logs,
            errors="warn",
            create_report=True,
        )
    decisions = report["issues"].copy()
    decisions["user_decision"] = "keep"

    result = cw.logs.convert_raw_logs_to_study_manager_summary(
        raw_logs,
        errors="raise",
        issue_decisions=decisions,
    )

    assert pd.isna(result.loc["01", ("D1", "first", "sampling_time")])
    details = json.loads(report["issues"].iloc[0]["details"])
    assert len(details["occurrences"]) == 2


def test_drop_sample_decision_clears_only_the_affected_sample(tmp_path):
    metadata = _study_metadata(["first", "second"])
    path = tmp_path / "carwatch_demo_01_20250515.csv"
    path.write_text(
        _log_line(1747282000000, "study_metadata", metadata)
        + _log_line(
            1747282435999,
            "barcode_scanned",
            {"sample_expected": "first", "sample_scanned": "first"},
        )
        + _log_line(
            1747282499999,
            "barcode_scanned",
            {"sample_expected": "first", "sample_scanned": "replacement"},
        )
        + _log_line(
            1747282599999,
            "barcode_scanned",
            {"sample_expected": "second", "sample_scanned": "second"},
        )
    )
    raw_logs = cw.io.load_raw_logs(path)
    with pytest.warns(UserWarning):
        _, report = cw.logs.convert_raw_logs_to_study_manager_summary(
            raw_logs,
            errors="warn",
            create_report=True,
        )
    decisions = report["issues"].copy()
    decisions["user_decision"] = "drop_sample"

    result, resolved_report = cw.logs.convert_raw_logs_to_study_manager_summary(
        raw_logs,
        errors="raise",
        create_report=True,
        issue_decisions=decisions,
    )

    assert result.loc["01", ("D1", "first")].isna().all()
    assert pd.notna(result.loc["01", ("D1", "second", "sampling_time")])
    assert resolved_report["summary"]["recorded_sample_event_count"] == 1


@pytest.mark.parametrize(
    ("metadata_times", "fallback", "expected_minutes"),
    [
        ([0, 30], [0, 90], 30),
        ([], [0, 45], 45),
    ],
)
def test_sampling_time_use_default_uses_metadata_schedule_then_fallback(
    tmp_path,
    metadata_times,
    fallback,
    expected_minutes,
):
    metadata = _study_metadata(["first", "second"])
    metadata["saliva_times"] = metadata_times
    path = tmp_path / "carwatch_demo_01_20250515.csv"
    path.write_text(
        _log_line(1747282000000, "study_metadata", metadata)
        + _log_line(1747282410799, "spontaneous_awakening", {"id": 0})
        + _log_line(
            1747282435999,
            "barcode_scanned",
            {"sample_expected": "first", "sample_scanned": "first"},
        )
    )
    raw_logs = cw.io.load_raw_logs(path)
    with pytest.warns(UserWarning):
        _, report = cw.logs.convert_raw_logs_to_study_manager_summary(
            raw_logs,
            errors="warn",
            create_report=True,
            sampling_schedule=fallback,
        )
    decisions = report["issues"].copy()
    decisions.loc[
        _issue_mask(decisions, "missing_scheduled_sample_event"),
        "user_decision",
    ] = "change"
    decisions.loc[
        _issue_mask(decisions, "missing_scheduled_sample_event"),
        "user_decision_value",
    ] = "use_default"
    diary_path = tmp_path / "manual_diary.csv"
    diary_path.write_text(
        "participant,day,date,awakening_time,sampling_time_1,sampling_time_2\n"
        "01,D1,2025-05-15,,,\n"
    )
    diary = cw.io.load_manual_diary(diary_path)
    missing_issue = (
        report["issues"]
        .loc[_issue_mask(report["issues"], "missing_scheduled_sample_event")]
        .iloc[0]
    )
    assert missing_issue["proposed_action"] == "use_manual_diary_sampling_time"
    assert (
        missing_issue["proposed_action_description"]
        == "Use the sampling time from the manual diary."
    )

    result = cw.logs.convert_raw_logs_to_study_manager_summary(
        raw_logs,
        errors="raise",
        issue_decisions=decisions,
        sampling_schedule=fallback,
        manual_diary=diary,
    )

    awakening = result.loc["01", ("D1", "day", "awakening_time")]
    assert result.loc["01", ("D1", "second", "sampling_time")] == (
        awakening + pd.Timedelta(minutes=expected_minutes)
    )
    assert result.loc["01", ("D1", "second", "sampling_time_source")] == "schedule"


def test_sampling_time_use_default_uses_registered_absolute_time(tmp_path):
    metadata = _study_metadata(["first", "second"])
    metadata["saliva_times"] = []
    metadata["saliva_absolute_times"] = ["06:15", "07:05"]
    path = tmp_path / "carwatch_demo_01_20250515.csv"
    path.write_text(
        _log_line(1747282000000, "study_metadata", metadata)
        + _log_line(
            1747282435999,
            "barcode_scanned",
            {"sample_expected": "first", "sample_scanned": "first"},
        )
    )
    raw_logs = cw.io.load_raw_logs(path)
    with pytest.warns(UserWarning):
        _, report = cw.logs.convert_raw_logs_to_study_manager_summary(
            raw_logs,
            errors="warn",
            create_report=True,
        )
    decisions = report["issues"].copy()
    missing = _issue_mask(decisions, "missing_scheduled_sample_event")
    decisions.loc[missing, "user_decision"] = "change"
    decisions.loc[missing, "user_decision_value"] = "use_default"

    result = cw.logs.convert_raw_logs_to_study_manager_summary(
        raw_logs,
        errors="raise",
        issue_decisions=decisions,
    )

    assert result.loc["01", ("D1", "second", "sampling_time")] == pd.Timestamp(
        "2025-05-15 07:05", tz="Europe/Berlin"
    )


def test_sampling_time_use_default_maps_absolute_times_after_relative_samples(
    tmp_path,
):
    metadata = _study_metadata(["morning-1", "morning-2", "noon", "afternoon"])
    metadata["saliva_times"] = [0, 30]
    metadata["saliva_absolute_times"] = ["12:00", "15:00"]
    path = tmp_path / "carwatch_demo_01_20250515.csv"
    path.write_text(
        _log_line(
            _epoch_ms("2025-05-15 05:50"),
            "study_metadata",
            metadata,
        )
        + _log_line(
            _epoch_ms("2025-05-15 06:00"),
            "spontaneous_awakening",
            {"id": 0},
        )
        + "".join(
            _log_line(
                _epoch_ms(timestamp),
                "barcode_scanned",
                {"sample_expected": sample, "sample_scanned": sample},
            )
            for sample, timestamp in [
                ("morning-1", "2025-05-15 06:00"),
                ("morning-2", "2025-05-15 06:30"),
                ("noon", "2025-05-15 12:00"),
            ]
        )
    )
    raw_logs = cw.io.load_raw_logs(path)
    with pytest.warns(UserWarning):
        _, report = cw.logs.convert_raw_logs_to_study_manager_summary(
            raw_logs,
            errors="warn",
            create_report=True,
        )
    decisions = report["issues"].copy()
    missing = _issue_mask(decisions, "missing_scheduled_sample_event")
    decisions.loc[missing, "user_decision"] = "change"
    decisions.loc[missing, "user_decision_value"] = "use_default"

    result = cw.logs.convert_raw_logs_to_study_manager_summary(
        raw_logs,
        errors="raise",
        issue_decisions=decisions,
    )

    assert result.loc["01", ("D1", "afternoon", "sampling_time")] == pd.Timestamp(
        "2025-05-15 15:00", tz="Europe/Berlin"
    )


@pytest.mark.parametrize(
    ("column", "legacy_value"),
    [
        ("proposed_action", "patch_sampling_time"),
        ("proposed_action", "patch_awakening_time"),
        ("user_decision_value", "patch_sampling_time"),
        ("user_decision_value", "patch_awakening_time"),
    ],
)
def test_legacy_diary_actions_are_rejected(tmp_path, column, legacy_value):
    issues = pd.DataFrame(
        {
            "participant": ["01"],
            "code": ["missing_scheduled_sample_event"],
            "issue_id": ["issue-1"],
            "proposed_action": ["use_manual_diary_sampling_time"],
            "user_decision": ["change"],
            "user_decision_value": ["use_default"],
        }
    )
    issues[column] = legacy_value
    path = tmp_path / "issues.csv"
    issues.to_csv(path, index=False)

    with pytest.raises(ValueError, match="obsolete"):
        cw.logs.load_conversion_issue_report(path)


def test_patch_user_decision_is_rejected(tmp_path):
    issues = pd.DataFrame(
        {
            "participant": ["01"],
            "code": ["missing_scheduled_sample_event"],
            "issue_id": ["issue-1"],
            "user_decision": ["patch"],
            "user_decision_value": [""],
        }
    )

    with pytest.raises(ValueError, match="unsupported"):
        cw.logs.convert_raw_logs_to_study_manager_summary(
            _raw_logs_for_decision_validation(tmp_path),
            issue_decisions=issues,
        )


def test_drop_day_decision_clears_participant_day(tmp_path):
    first_path = tmp_path / "carwatch_demo_01_20250515.csv"
    second_path = tmp_path / "carwatch_other_01_20250516.csv"
    first_path.write_text(
        _log_line(
            1747282000000,
            "study_metadata",
            _study_metadata(["first", "second"]),
        )
        + _log_line(
            1747282435999,
            "barcode_scanned",
            {"sample_expected": "first", "sample_scanned": "first"},
        )
    )
    second_path.write_text(
        _log_line(
            1747368835999,
            "barcode_scanned",
            {"sample_expected": "second", "sample_scanned": "second"},
        )
    )
    raw_logs = cw.io.load_raw_logs([first_path, second_path])
    with pytest.warns(UserWarning):
        _, report = cw.logs.convert_raw_logs_to_study_manager_summary(
            raw_logs,
            errors="warn",
            create_report=True,
        )
    decisions = report["issues"].copy()
    decisions["user_decision"] = "drop_day"

    result = cw.logs.convert_raw_logs_to_study_manager_summary(
        raw_logs,
        errors="raise",
        issue_decisions=decisions,
    )

    assert result.loc["01", "D1"].isna().all()


def test_drop_participant_decision_removes_summary_row(tmp_path):
    metadata = _study_metadata(["first", "second"])
    path = tmp_path / "carwatch_demo_01_20250515.csv"
    path.write_text(
        _log_line(1747282000000, "study_metadata", metadata)
        + _log_line(
            1747282435999,
            "barcode_scanned",
            {"sample_expected": "first", "sample_scanned": "first"},
        )
        + _log_line(
            1747282499999,
            "barcode_scanned",
            {"sample_expected": "first", "sample_scanned": "replacement"},
        )
    )
    raw_logs = cw.io.load_raw_logs(path)
    with pytest.warns(UserWarning):
        _, report = cw.logs.convert_raw_logs_to_study_manager_summary(
            raw_logs,
            errors="warn",
            create_report=True,
        )
    decisions = report["issues"].copy()
    decisions["user_decision"] = ""
    decisions.iloc[0, decisions.columns.get_loc("user_decision")] = "drop_participant"

    result = cw.logs.convert_raw_logs_to_study_manager_summary(
        raw_logs,
        errors="raise",
        issue_decisions=decisions,
    )

    assert result.empty


def test_issue_decisions_reject_invalid_value_and_stale_id(tmp_path):
    issues = pd.DataFrame(
        {
            "participant": ["01"],
            "issue_id": ["stale-1"],
            "user_decision": ["invent"],
        }
    )
    with pytest.raises(ValueError, match="unsupported"):
        cw.logs.convert_raw_logs_to_study_manager_summary(
            _raw_logs_for_decision_validation(tmp_path),
            issue_decisions=issues,
        )

    issues["user_decision"] = "accept"
    with pytest.raises(ValueError, match="not reproduced"):
        cw.logs.convert_raw_logs_to_study_manager_summary(
            _raw_logs_for_decision_validation(tmp_path),
            issue_decisions=issues,
        )


def test_conversion_report_preserves_strict_failure(tmp_path):
    path = tmp_path / "carwatch_demo_01_20250515.csv"
    path.write_text(
        _log_line(
            1747282000000,
            "study_metadata",
            _study_metadata(["expected"]),
        )
        + _log_line(
            1747282435999,
            "barcode_scanned",
            {"sample_expected": "unknown", "sample_scanned": "unknown"},
        )
    )

    with pytest.raises(
        SchemaError,
        match="absent from active registration metadata",
    ):
        cw.logs.convert_raw_logs_to_study_manager_summary(
            cw.io.load_raw_logs(path),
            create_report=True,
        )


def test_metadata_free_conversion_report_is_not_supported(tmp_path):
    path = tmp_path / "carwatch_logs_01.csv"
    path.write_text(
        '1747282435999;local;barcode_scanned;{"id":0,"saliva_id":1,"barcode_value":"001"}\n'
        '1747284231091;local;barcode_scanned;{"id":1,"saliva_id":1,"barcode_value":"002"}\n'
    )

    with pytest.raises(SchemaError, match="Metadata-free legacy conversion"):
        cw.logs.convert_raw_logs_to_study_manager_summary(
            cw.io.load_raw_logs(path),
            create_report=True,
        )


def _changing_duplicate_case(tmp_path):
    """Accepting the sample override changes the ID of the duplicate issue."""
    path = tmp_path / "carwatch_demo_01_20250615.csv"
    content = _log_line(
        _epoch_ms("2025-06-15 05:55"), "study_metadata", _study_metadata(["a", "b"])
    )
    for time, expected, recorded, barcode in [
        ("06:00", "a", "a", "101"),
        ("06:10", "a", "b", "102"),
        ("06:30", "bad", "b", "103"),
    ]:
        content += _log_line(
            _epoch_ms(f"2025-06-15 {time}"),
            "barcode_scanned",
            {
                "sample_expected": expected,
                "sample_scanned": recorded,
                "barcode_value": barcode,
            },
        )
    path.write_text(content)
    return cw.io.load_raw_logs(path)


def _first_pass_issues(raw_logs):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        _, report = cw.logs.convert_raw_logs_to_study_manager_summary(
            raw_logs, errors="warn", create_report=True
        )
    return report["issues"].copy()


def _csv_roundtrip(decisions, tmp_path):
    path = tmp_path / "decisions.csv"
    decisions.to_csv(path)
    return cw.logs.load_conversion_issue_report(path)


@pytest.mark.parametrize("errors", ["raise", "warn"])
@pytest.mark.parametrize(
    "drop", ["drop_participant", "drop_day", "drop_sample", "accept"]
)
def test_drop_applies_when_another_decision_changes_its_issue_id(
    tmp_path, drop, errors
):
    raw_logs = _changing_duplicate_case(tmp_path)
    decisions = _first_pass_issues(raw_logs)
    duplicate = _issue_mask(decisions, "duplicate_scheduled_sample_events")
    decisions.loc[duplicate, "user_decision"] = drop

    with warnings.catch_warnings():
        warnings.simplefilter("ignore" if drop == "accept" else "error")
        result, report = cw.logs.convert_raw_logs_to_study_manager_summary(
            raw_logs,
            errors="warn" if drop == "accept" else errors,
            create_report=True,
            issue_decisions=_csv_roundtrip(decisions, tmp_path),
        )

    first_time = pd.Timestamp("2025-06-15 06:00", tz="Europe/Berlin")
    second_time = pd.Timestamp("2025-06-15 06:30", tz="Europe/Berlin")
    summary = report["summary"]
    if drop == "drop_participant":
        assert result.empty
        assert summary["output_participant_count"] == 0
        assert summary["recorded_sample_event_count"] == 0
    elif drop == "drop_day":
        assert result.index.tolist() == ["01"]
        assert result.loc["01", "D1"].isna().all()
        assert summary["recorded_sample_event_count"] == 0
    elif drop == "drop_sample":
        assert result.loc["01", ("D1", "a")].isna().all()
        assert result.loc["01", ("D1", "b", "sampling_time")] == second_time
        assert result.loc["01", ("D1", "b", "barcode")] == "103"
        assert summary["recorded_sample_event_count"] == 1
    else:
        # No drop: the changed duplicate issue stays unresolved as before.
        assert pd.isna(result.loc["01", ("D1", "a", "sampling_time")])
        assert result.loc["01", ("D1", "a", "sample_position")] == 1
        assert result.loc["01", ("D1", "b", "sampling_time")] == second_time
        assert result.loc["01", ("D1", "day", "date")] == first_time.normalize()
        assert summary["recorded_sample_event_count"] == 1
    statuses = report["issues"]["resolution_status"]
    changed = _issue_mask(report["issues"], "duplicate_scheduled_sample_events")
    assert statuses[changed].tolist() == [
        "unresolved" if drop == "accept" else "superseded"
    ]
    assert statuses[~changed].tolist() == ["resolved"]


def test_accepted_drop_day_proposal_is_not_lost_silently(tmp_path):
    path = tmp_path / "carwatch_demo_01_20250615.csv"
    content = _log_line(
        _epoch_ms("2025-06-15 05:55"), "study_metadata", _study_metadata(["a", "b"])
    )
    for time, expected in [("06:30", "bad"), ("06:40", "a")]:
        content += _log_line(
            _epoch_ms(f"2025-06-15 {time}"),
            "barcode_scanned",
            {
                "sample_expected": expected,
                "sample_scanned": "b" if expected == "bad" else "a",
            },
        )
    path.write_text(content)
    raw_logs = cw.io.load_raw_logs(path)
    decisions = _first_pass_issues(raw_logs)
    override = _issue_mask(decisions, "expected_sample_not_in_active_metadata")
    decisions.loc[~override, "user_decision"] = ""
    with pytest.warns(UserWarning):
        _, report = cw.logs.convert_raw_logs_to_study_manager_summary(
            raw_logs, errors="warn", create_report=True, issue_decisions=decisions
        )
    proposal = report["issues"].loc[
        _issue_mask(report["issues"], "non_increasing_sampling_times")
    ]
    assert proposal["proposed_action"].tolist() == ["drop_day"]
    assert proposal["resolution_status"].tolist() == ["unresolved"]


def _override_moves_data_into_dropped_day(tmp_path):
    raw_logs = _registration_override_case(tmp_path)
    decisions = _first_pass_issues(raw_logs)
    decisions["user_decision"] = ""
    override = _issue_mask(decisions, "possible_reregistration")
    decisions.loc[override, "user_decision"] = "change"
    decisions.loc[override, "user_decision_value"] = '{"registration": 2}'
    empty_day = _issue_mask(decisions, "missing_scheduled_sample_event") & (
        decisions.index.get_level_values("day") == "D2"
    )
    first = list(empty_day).index(True)
    decisions.iloc[first, decisions.columns.get_loc("user_decision")] = "drop_day"
    return raw_logs, decisions


def test_lost_drop_day_does_not_remove_data_moved_by_another_decision(tmp_path):
    raw_logs, decisions = _override_moves_data_into_dropped_day(tmp_path)

    with pytest.raises(SchemaError, match="'drop_day' was not applied.*day='D2'"):
        cw.logs.convert_raw_logs_to_study_manager_summary(
            raw_logs, errors="raise", issue_decisions=decisions
        )
    with pytest.warns(UserWarning, match="into or out of this day's registration"):
        result, report = cw.logs.convert_raw_logs_to_study_manager_summary(
            raw_logs, errors="warn", create_report=True, issue_decisions=decisions
        )

    assert result.loc["01", ("D2", "next-x", "barcode")] == "201"
    statuses = report["issues"]["resolution_status"]
    assert "superseded" not in statuses.tolist()


def test_lost_drop_day_does_not_remove_data_moved_by_date_mapping(tmp_path):
    path = tmp_path / "carwatch_demo_01_20250615.csv"
    content = _log_line(
        _epoch_ms("2025-06-15 05:55"),
        "study_metadata",
        _study_metadata(["a"], study_days=2),
    )
    for date, barcode in [("2025-06-15", "101"), ("2025-06-16", "201")]:
        content += _log_line(
            _epoch_ms(f"{date} 06:00"),
            "barcode_scanned",
            {
                "sample_expected": "a",
                "sample_scanned": "a",
                "barcode_value": barcode,
            },
        )
    path.write_text(content)
    raw_logs = cw.io.load_raw_logs(path)
    decisions = _first_pass_issues(raw_logs)
    decisions["user_decision"] = ""
    dates = _issue_mask(decisions, "multiple_collection_dates")
    decisions.loc[dates, "user_decision"] = "change"
    decisions.loc[dates, "user_decision_value"] = (
        '{"2025-06-15":"D1","2025-06-16":"D2"}'
    )
    empty_day = _issue_mask(decisions, "missing_scheduled_sample_event")
    decisions.loc[empty_day, "user_decision"] = "drop_day"

    with pytest.raises(SchemaError, match="'drop_day' was not applied"):
        cw.logs.convert_raw_logs_to_study_manager_summary(
            raw_logs, errors="raise", issue_decisions=decisions
        )
    with pytest.warns(UserWarning, match="'drop_day' was not applied"):
        result = cw.logs.convert_raw_logs_to_study_manager_summary(
            raw_logs, errors="warn", issue_decisions=decisions
        )
    assert result.loc["01", ("D2", "a", "barcode")] == "201"


def test_lost_drop_without_a_target_is_reported(tmp_path):
    column, value, drop = "sample_id", "zz", "drop_sample"
    raw_logs = _changing_duplicate_case(tmp_path)
    decisions = _first_pass_issues(raw_logs).reset_index()
    stale = decisions["code"].eq("duplicate_scheduled_sample_events")
    decisions.loc[stale, "user_decision"] = drop
    decisions.loc[stale, column] = value

    with pytest.warns(UserWarning, match=f"'{drop}' was not applied"):
        result = cw.logs.convert_raw_logs_to_study_manager_summary(
            raw_logs, errors="warn", issue_decisions=decisions
        )

    assert result.loc["01", ("D1", "b", "barcode")] == "103"


def test_drop_participant_on_a_cohort_issue_is_reported(tmp_path):
    paths = []
    for participant, order in [("01", ["a", "b"]), ("02", ["b", "a"])]:
        path = tmp_path / f"carwatch_demo_{participant}_20250615.csv"
        content = ""
        for hour, sample in enumerate(order, start=6):
            content += _log_line(
                _epoch_ms(f"2025-06-{10 + hour} 05:55"),
                "study_metadata",
                _study_metadata([sample]),
            )
            content += _log_line(
                _epoch_ms(f"2025-06-{10 + hour} 06:00"),
                "barcode_scanned",
                {"sample_expected": sample, "sample_scanned": sample},
            )
        path.write_text(content)
        paths.append(path)
    raw_logs = cw.io.load_raw_logs(paths)
    decisions = _first_pass_issues(raw_logs)
    cohort = _issue_mask(decisions, "ambiguous_protocol_order")
    assert cohort.any()
    decisions.loc[cohort, "user_decision"] = "drop_participant"

    with pytest.raises(SchemaError, match="whole cohort"):
        cw.logs.convert_raw_logs_to_study_manager_summary(
            raw_logs, errors="raise", issue_decisions=decisions
        )
    with pytest.warns(UserWarning, match="whole cohort"):
        _, report = cw.logs.convert_raw_logs_to_study_manager_summary(
            raw_logs, errors="warn", create_report=True, issue_decisions=decisions
        )
    cohort_status = report["issues"].loc[
        _issue_mask(report["issues"], "ambiguous_protocol_order"), "resolution_status"
    ]
    assert cohort_status.eq("unresolved").all()


def _raw_logs(tmp_path, *files):
    """Load files given as lists of ``(local time, action, payload)`` events."""
    paths = []
    for number, events in enumerate(files):
        path = tmp_path / f"carwatch_f{number}_01_20250615.csv"
        path.write_text(
            "".join(
                _log_line(_epoch_ms(time), action, payload)
                for time, action, payload in events
            )
        )
        paths.append(path)
    return cw.io.load_raw_logs(paths)


def _metadata_event(time, sample_ids, **kwargs):
    return time, "study_metadata", _study_metadata(sample_ids, **kwargs)


def _scan_event(time, expected, recorded=None, barcode="0", **payload):
    payload |= {
        "sample_expected": expected,
        "sample_scanned": recorded or expected,
        "barcode_value": barcode,
    }
    return time, "barcode_scanned", payload


def _awakening_event(time):
    return time, "spontaneous_awakening", {"id": 0}


def _decide(decisions, code, action, value="", *, day=None, sample_id=None):
    mask = decisions["code"].eq(code)
    if day is not None:
        mask &= decisions["day"].eq(day)
    if sample_id is not None:
        mask &= decisions["sample_id"].eq(sample_id)
    mask = mask.fillna(False)
    assert mask.any(), (code, day, sample_id)
    decisions.loc[mask, "user_decision"] = action
    decisions.loc[mask, "user_decision_value"] = value


def _undecided(raw_logs):
    decisions = _first_pass_issues(raw_logs).reset_index()
    decisions["user_decision"] = ""
    return decisions


def _with_row(decisions, **values):
    """Append a row as it would come from an earlier report."""
    row = decisions.iloc[[0]].copy()
    row["user_decision_value"] = ""
    for column, value in values.items():
        row[column] = value
    return pd.concat([decisions, row], ignore_index=True)


def _convert(raw_logs, decisions, errors="warn"):
    """Return the result and the warnings about drops that were not applied."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = cw.logs.convert_raw_logs_to_study_manager_summary(
            raw_logs, errors=errors, issue_decisions=decisions
        )
    return result, [str(w.message) for w in caught if "not applied" in str(w.message)]


def _barcodes(result):
    if result.empty:
        return {}
    return {
        f"{day}/{sample}": value
        for (day, sample, variable), value in result.iloc[0].items()
        if variable == "barcode" and pd.notna(value)
    }


_DATE_MAPPING = '{"2025-06-15":"D1","2025-06-16":"D2"}'


def test_drop_day_after_a_date_mapping_follows_the_issue(tmp_path):
    raw_logs = _raw_logs(
        tmp_path,
        [
            _metadata_event("2025-06-15 05:55", ["a", "b"], study_days=2),
            _scan_event("2025-06-15 06:00", "a", barcode="101"),
            _scan_event("2025-06-15 06:30", "b", barcode="102"),
            _scan_event("2025-06-16 06:00", "a", barcode="201"),
        ],
    )
    decisions = _undecided(raw_logs)
    _decide(decisions, "multiple_collection_dates", "change", _DATE_MAPPING)
    missing = "missing_scheduled_sample_event"

    # The missing D2/b issue is still part of the report: the drop applies to
    # D2 as it is after the mapping.
    reproduced = decisions.copy()
    _decide(reproduced, missing, "drop_day", day="D2", sample_id="b")
    result, rejected = _convert(raw_logs, reproduced)
    assert _barcodes(result) == {"D1/a": "101", "D1/b": "102"}
    assert rejected == []

    # The missing D2/a issue disappears with the mapping: the drop is rejected.
    lost = decisions.copy()
    _decide(lost, missing, "drop_day", day="D2", sample_id="a")
    result, rejected = _convert(raw_logs, lost)
    assert _barcodes(result) == {"D1/a": "101", "D1/b": "102", "D2/a": "201"}
    assert len(rejected) == 1
    assert "remove the data from the results after conversion" in rejected[0]


@pytest.mark.parametrize("errors", ["raise", "warn"])
@pytest.mark.parametrize("drop", ["drop_day", "drop_participant"])
def test_drop_on_awakening_issue_survives_collection_date_choice(
    tmp_path, drop, errors
):
    raw_logs = _raw_logs(
        tmp_path,
        [
            _metadata_event("2025-06-15 05:55", ["a", "b"]),
            _scan_event("2025-06-15 06:00", "a"),
            _scan_event("2025-06-16 06:00", "a"),
        ],
    )
    decisions = _undecided(raw_logs)
    _decide(decisions, "multiple_collection_dates", "accept")
    _decide(decisions, "missing_awakening_time", drop)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = cw.logs.convert_raw_logs_to_study_manager_summary(
            raw_logs,
            errors="warn" if drop == "drop_day" else errors,
            issue_decisions=decisions,
        )

    if drop == "drop_participant":
        assert result.empty
    else:
        assert result.loc["01", "D1"].isna().all()


@pytest.mark.parametrize(
    ("scans", "correction", "value", "code"),
    [
        (
            [("06:40", "a", "a"), ("06:20", "b", "b"), ("07:00", "bad", "c")],
            "accept",
            "",
            "non_increasing_sampling_times",
        ),
        (
            [("06:00", "a", "a"), ("06:30", "bad", "b")],
            "override_expected_sample",
            "c",
            "missing_awakening_time",
        ),
    ],
)
def test_drop_day_survives_an_override_that_changes_its_issue(
    tmp_path, scans, correction, value, code
):
    raw_logs = _raw_logs(
        tmp_path,
        [_metadata_event("2025-06-15 05:55", ["a", "b", "c"])]
        + [
            _scan_event(f"2025-06-15 {time}", expected, recorded)
            for time, expected, recorded in scans
        ],
    )
    decisions = _undecided(raw_logs)
    _decide(decisions, "expected_sample_not_in_active_metadata", correction, value)
    _decide(decisions, code, "drop_day")

    result, rejected = _convert(raw_logs, decisions)

    assert result.loc["01", "D1"].isna().all()
    assert rejected == []


def test_invented_drop_on_another_day_is_rejected(tmp_path):
    raw_logs = _raw_logs(
        tmp_path,
        [
            _metadata_event("2025-06-15 05:55", ["a", "b"], study_days=2),
            _scan_event("2025-06-15 06:30", "bad", "b"),
            _scan_event("2025-06-16 06:00", "a", day_expected=2),
        ],
    )
    decisions = _undecided(raw_logs)
    _decide(decisions, "expected_sample_not_in_active_metadata", "accept")
    decisions = _with_row(
        decisions,
        issue_id="invented-1",
        day="D2",
        code="duplicate_scheduled_sample_events",
        user_decision="drop_day",
    )

    with pytest.raises(ValueError, match="not reproduced"):
        _convert(raw_logs, decisions)


@pytest.mark.parametrize(
    ("scans", "corrections", "dropped"),
    [
        # The override assigns the scan to "b".
        (
            [("06:00", "a", "a"), ("06:30", "bad", "zz")],
            [("expected_sample_not_in_active_metadata", "override_expected_sample", "b")],
            "b",
        ),
        # The accepted proposal expects "b".
        (
            [("06:00", "a", "a"), ("06:30", "bad", "b")],
            [("expected_sample_not_in_active_metadata", "accept", "")],
            "b",
        ),
        # The accepted duplicate reassignment moves a scan to "b".
        (
            [("06:00", "a", "a"), ("06:30", "a", "b")],
            [("duplicate_scheduled_sample_events", "accept", "")],
            "b",
        ),
        # Sorting by time moves another scan to "a".
        (
            [("06:40", "a", "a"), ("06:20", "bad", "b")],
            [
                ("expected_sample_not_in_active_metadata", "accept", ""),
                ("non_increasing_sampling_times", "change", "sort_samples_by_time"),
            ],
            "a",
        ),
    ],
)
def test_lost_drop_sample_does_not_remove_a_newly_assigned_scan(
    tmp_path, scans, corrections, dropped
):
    raw_logs = _raw_logs(
        tmp_path,
        [_metadata_event("2025-06-15 05:55", ["a", "b"])]
        + [
            _scan_event(f"2025-06-15 {time}", expected, recorded, barcode=time)
            for time, expected, recorded in scans
        ],
    )
    decisions = _undecided(raw_logs)
    for code, action, value in corrections:
        if code == "non_increasing_sampling_times":
            decisions = pd.concat(
                [decisions, _second_report_row(raw_logs, decisions, code)],
                ignore_index=True,
            )
        _decide(decisions, code, action, value)
    decisions = _with_row(
        decisions,
        issue_id="earlier-report-1",
        day="D1",
        sample_id=dropped,
        code="missing_scheduled_sample_event",
        user_decision="drop_sample",
    )

    with pytest.raises(SchemaError, match="assigns a scan to this sample"):
        _convert(raw_logs, decisions, errors="raise")
    result, rejected = _convert(raw_logs, decisions)

    assert f"D1/{dropped}" in _barcodes(result)
    assert len(rejected) == 1


def _second_report_row(raw_logs, decisions, code):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        _, report = cw.logs.convert_raw_logs_to_study_manager_summary(
            raw_logs, errors="warn", create_report=True, issue_decisions=decisions
        )
    rows = report["issues"].reset_index()
    return rows.loc[rows["code"].eq(code)]


def _with_lost_drop_day(decisions, day):
    """Add a drop_day whose issue is no longer reproduced."""
    return _with_row(
        decisions,
        issue_id="earlier-report-1",
        day=day,
        sample_id=pd.NA,
        code="missing_awakening_time",
        user_decision="drop_day",
    )


@pytest.mark.parametrize("day", ["D1", "D2", "D3", "D4"])
def test_reregistration_move_protects_all_days_of_both_registrations(tmp_path, day):
    first = ["a", "b"]
    raw_logs = _raw_logs(
        tmp_path,
        [
            _metadata_event("2025-06-15 05:55", first, study_days=2, study_name="s1"),
            _scan_event("2025-06-15 06:00", "a", barcode="101", day_expected=1),
            _scan_event("2025-06-16 06:00", "a", barcode="201", day_expected=2),
            _metadata_event("2025-06-16 07:00", first, study_days=2, study_name="s1"),
            _scan_event("2025-06-16 07:05", "b", barcode="202", day_expected=2),
            _metadata_event(
                "2025-06-20 05:55", ["x", "y"], study_days=2, study_name="s2"
            ),
        ],
    )
    decisions = _undecided(raw_logs)
    _decide(decisions, "possible_reregistration", "change", '{"registration": 2}')

    # Also D1, which the move leaves unchanged, is treated as affected.
    result, rejected = _convert(raw_logs, _with_lost_drop_day(decisions, day))

    assert _barcodes(result) == {"D1/a": "101", "D2/a": "201", "D4/y": "202"}
    assert len(rejected) == 1
    assert f"day='{day}'" in rejected[0]


def _awakening_on_d4(result):
    return result.loc["01", ("D4", "day", "awakening_time")]


def test_lost_drop_day_keeps_an_awakening_gained_through_a_reregistration(tmp_path):
    first = ["a", "b"]
    second = ["x", "y"]
    raw_logs = _raw_logs(
        tmp_path,
        [
            _metadata_event("2025-06-15 05:55", first, study_days=2, study_name="A"),
            _awakening_event("2025-06-15 05:56"),
            _scan_event("2025-06-15 06:00", "a"),
            _metadata_event("2025-06-16 05:50", first, study_days=2, study_name="A"),
            _awakening_event("2025-06-16 05:56"),
            _scan_event("2025-06-16 06:00", "a"),
            _metadata_event("2025-06-20 05:50", second, study_days=2, study_name="B"),
            _awakening_event("2025-06-20 05:55"),
            _scan_event("2025-06-20 06:00", "bad", day_expected=2),
        ],
    )
    decisions = _undecided(raw_logs)
    _decide(decisions, "possible_reregistration", "change", '{"registration": 2}')
    _decide(decisions, "missing_awakening_time", "drop_day", day="D4")

    result, rejected = _convert(raw_logs, decisions)

    assert _awakening_on_d4(result) == pd.Timestamp(
        "2025-06-20 05:55", tz="Europe/Berlin"
    )
    assert len(rejected) == 1


def test_lost_drop_day_keeps_an_awakening_gained_through_a_date_mapping(tmp_path):
    raw_logs = _raw_logs(
        tmp_path,
        [
            _metadata_event(
                "2025-06-15 05:55", ["a", "b"], study_days=2, study_name="A"
            ),
            _awakening_event("2025-06-15 05:56"),
            _scan_event("2025-06-15 06:00", "a"),
            _awakening_event("2025-06-16 05:56"),
            _scan_event("2025-06-16 06:00", "a"),
            _metadata_event(
                "2025-06-20 05:50", ["x", "y"], study_days=2, study_name="B"
            ),
            _awakening_event("2025-06-20 05:55"),
        ],
    )
    decisions = _undecided(raw_logs)
    _decide(
        decisions,
        "multiple_collection_dates",
        "change",
        '{"2025-06-15":"D1","2025-06-16":"D3"}',
    )
    _decide(decisions, "missing_awakening_time", "drop_day", day="D4")

    result, rejected = _convert(raw_logs, decisions)

    assert _awakening_on_d4(result) == pd.Timestamp(
        "2025-06-20 05:55", tz="Europe/Berlin"
    )
    assert len(rejected) == 1


def test_accepted_drop_day_proposal_ends_with_its_anomaly(tmp_path):
    raw_logs = _raw_logs(
        tmp_path,
        [
            _metadata_event("2025-06-15 05:55", ["a", "b"], study_days=2),
            _awakening_event("2025-06-15 06:00"),
            _scan_event("2025-06-15 06:30", "b", barcode="102"),
            _awakening_event("2025-06-16 06:00"),
            _scan_event("2025-06-16 07:00", "a", barcode="201"),
        ],
    )
    decisions = _undecided(raw_logs)
    _decide(decisions, "non_increasing_sampling_times", "accept")
    _decide(decisions, "multiple_collection_dates", "change", _DATE_MAPPING)

    result, rejected = _convert(raw_logs, decisions)

    assert _barcodes(result) == {"D1/b": "102", "D2/a": "201"}
    assert rejected == []


def test_drop_day_removes_scans_that_an_accepted_correction_brings_back(tmp_path):
    raw_logs = _raw_logs(
        tmp_path,
        [
            _metadata_event("2025-06-15 05:55", ["a", "b"], study_days=2),
            _awakening_event("2025-06-15 05:58"),
            _scan_event("2025-06-15 06:00", "a", barcode="101"),
            _metadata_event("2025-06-16 05:55", ["a", "b"], study_days=2),
            _scan_event("2025-06-16 06:00", "a", barcode="201", day_expected=2),
        ],
    )
    decisions = _undecided(raw_logs)
    _decide(decisions, "possible_reregistration", "accept")
    accepted, _ = _convert(raw_logs, decisions)
    assert _barcodes(accepted) == {"D1/a": "101", "D2/a": "201"}

    _decide(decisions, "missing_awakening_time", "drop_day", day="D2")
    result, caught = _convert(raw_logs, decisions)

    assert not caught
    assert _barcodes(result) == {"D1/a": "101"}
    assert result.filter(like="D2").iloc[0].isna().all()


_DIARY_AWAKENING = "use_manual_diary_awakening_time"


def _reregistration_case(tmp_path, *, app_awakening=False, second_day=("a", "b")):
    """Return raw logs and a re-registration that fills the day of an awakening issue.

    The first report asks for the awakening time of the empty D2. Changing the
    re-registration to registration 2 moves the scans of 06-16 into D2.
    """
    events = [
        _metadata_event("2025-06-15 05:50", ["a", "b"], study_name="A"),
        _awakening_event("2025-06-15 05:55"),
        _scan_event("2025-06-15 06:00", "a", barcode="101"),
        _scan_event("2025-06-15 06:30", "b", barcode="102"),
        _metadata_event("2025-06-16 05:55", ["a", "b"], study_name="A"),
    ]
    if app_awakening:
        events.append(_awakening_event("2025-06-16 06:00"))
    for time, sample, barcode in [("06:01", "a", "201"), ("06:31", "b", "202")]:
        if sample in second_day:
            events.append(_scan_event(f"2025-06-16 {time}", sample, barcode=barcode))
    events.append(_metadata_event("2025-06-17 05:55", ["x", "y"], study_name="B"))
    return _raw_logs(tmp_path, events)


def _awakening_decisions(raw_logs, action, value=""):
    decisions = _undecided(raw_logs)
    _decide(decisions, "possible_reregistration", "change", '{"registration": 2}')
    _decide(decisions, "missing_awakening_time", action, value, day="D2")
    return decisions


def _awakening_diary(time, day="D2"):
    return pd.DataFrame(
        [
            {
                "participant": "01",
                "day": day,
                "date": time[:10],
                "awakening_time": pd.Timestamp(time),
                "sampling_time_1": pd.NaT,
            }
        ]
    ).set_index(["participant", "day"])


def _awakening(result, day):
    date, time, kind = (
        result.loc["01", (day, "day", variable)]
        for variable in ("date", "awakening_time", "awakening_type")
    )
    return (
        None if pd.isna(date) else date.strftime("%Y-%m-%d"),
        None if pd.isna(time) else time.strftime("%Y-%m-%d %H:%M"),
        None if pd.isna(kind) else kind,
    )


def _convert_awakening(raw_logs, decisions, errors="raise", diary=None):
    """Return result, report, and warnings; fail on an unexpected warning."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result, report = cw.logs.convert_raw_logs_to_study_manager_summary(
            raw_logs,
            errors=errors,
            issue_decisions=decisions,
            manual_diary=diary,
            create_report=True,
        )
    messages = [str(w.message) for w in caught if issubclass(w.category, UserWarning)]
    return result, report["issues"].reset_index(), messages


def _assert_not_applied(raw_logs, decisions, match, *, diary=None):
    """Check raise and warn mode and return the result of the latter."""
    with pytest.raises(SchemaError, match=match):
        _convert_awakening(raw_logs, decisions, "raise", diary)
    result, _, messages = _convert_awakening(raw_logs, decisions, "warn", diary)
    rejected = [message for message in messages if "not applied" in message]
    assert len(rejected) == 1
    assert re.search(match, rejected[0])
    return result


@pytest.mark.parametrize("from_csv", [False, True])
@pytest.mark.parametrize("errors", ["raise", "warn"])
def test_typed_awakening_time_is_applied_when_its_issue_disappears(
    tmp_path, errors, from_csv
):
    raw_logs = _reregistration_case(tmp_path)
    decisions = _awakening_decisions(raw_logs, "change", "2025-06-16 05:50")
    if from_csv:
        decisions = _csv_roundtrip(decisions, tmp_path)

    result, issues, messages = _convert_awakening(raw_logs, decisions, errors)

    assert _awakening(result, "D2") == (
        "2025-06-16",
        "2025-06-16 05:50",
        "manual_override",
    )
    assert _awakening(result, "D1")[1:] == (
        "2025-06-15 05:55",
        "spontaneous_awakening",
    )
    assert "missing_awakening_time" not in set(issues["code"])
    assert messages == []


@pytest.mark.parametrize("value", ["2025-06-16 05:50", _DIARY_AWAKENING])
def test_lost_awakening_time_never_overwrites_an_app_awakening(tmp_path, value):
    raw_logs = _reregistration_case(tmp_path, app_awakening=True)
    decisions = _awakening_decisions(raw_logs, "change", value)

    result = _assert_not_applied(
        raw_logs,
        decisions,
        "already has the awakening time 2025-06-16 06:00",
        diary=_awakening_diary("2025-06-16 05:45"),
    )

    assert _awakening(result, "D2") == (
        "2025-06-16",
        "2025-06-16 06:00",
        "spontaneous_awakening",
    )


def test_lost_awakening_time_of_another_date_is_not_applied(tmp_path):
    raw_logs = _reregistration_case(tmp_path)
    decisions = _awakening_decisions(raw_logs, "change", "2025-06-17 05:50")

    result = _assert_not_applied(
        raw_logs, decisions, "does not match the collection date"
    )

    assert _awakening(result, "D2") == ("2025-06-16", None, None)


def test_lost_diary_awakening_time_is_not_applied_to_a_moved_day(tmp_path):
    raw_logs = _reregistration_case(tmp_path)
    decisions = _awakening_decisions(raw_logs, "change", _DIARY_AWAKENING)

    result = _assert_not_applied(
        raw_logs,
        decisions,
        "moves data into or out of",
        diary=_awakening_diary("2025-06-16 05:45"),
    )

    assert _awakening(result, "D2") == ("2025-06-16", None, None)


def _without_override_proposal(tmp_path):
    """Return raw logs and an override that fills the day of an awakening issue."""
    raw_logs = _raw_logs(
        tmp_path,
        [
            _metadata_event("2025-06-16 05:45", ["a", "b"]),
            _scan_event("2025-06-16 06:00", "a", barcode="101"),
            _scan_event("2025-06-16 06:30", "bad", barcode="102"),
        ],
    )
    decisions = _undecided(raw_logs)
    _decide(
        decisions,
        "expected_sample_not_in_active_metadata",
        "override_expected_sample",
        "b",
    )
    return raw_logs, decisions


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("2025-06-16 05:50", ("2025-06-16 05:50", "manual_override")),
        (_DIARY_AWAKENING, ("2025-06-16 05:45", "manual_diary")),
    ],
)
def test_lost_awakening_time_is_applied_after_an_override(tmp_path, value, expected):
    raw_logs, decisions = _without_override_proposal(tmp_path)
    _decide(decisions, "missing_awakening_time", "change", value)

    result, issues, messages = _convert_awakening(
        raw_logs,
        decisions,
        diary=_awakening_diary("2025-06-16 05:45", day="D1"),
    )

    assert _awakening(result, "D1") == ("2025-06-16", *expected)
    assert "missing_awakening_time" not in set(issues["code"])
    assert messages == []


@pytest.mark.parametrize("errors", ["raise", "warn"])
@pytest.mark.parametrize("value", ["2025-06-16 05:50", _DIARY_AWAKENING])
@pytest.mark.parametrize("drop", ["drop_day", "drop_participant"])
def test_drop_wins_over_a_lost_awakening_time(tmp_path, drop, value, errors):
    raw_logs, decisions = _without_override_proposal(tmp_path)
    _decide(decisions, "missing_awakening_time", "change", value)
    # The override fills sample b, so this drop is lost as well.
    _decide(decisions, "missing_scheduled_sample_event", drop, sample_id="b")

    result, _, messages = _convert_awakening(raw_logs, decisions, errors)

    if drop == "drop_participant":
        assert result.empty
    else:
        assert result.loc["01", "D1"].isna().all()
    assert messages == []


def test_applied_awakening_time_resolves_the_changed_issue(tmp_path):
    raw_logs = _reregistration_case(tmp_path, second_day=("a",))
    decisions = _awakening_decisions(raw_logs, "change", "2025-06-16 05:50")
    missing = "missing_scheduled_sample_event"
    _decide(decisions, missing, "keep", day="D2", sample_id="y")

    result, issues, _ = _convert_awakening(raw_logs, decisions, "warn")

    issue = issues.loc[issues["code"].eq("missing_awakening_time")]
    issue = issue.loc[issue["day"].eq("D2")].iloc[0]
    assert issue["issue_id"] not in set(decisions["issue_id"])
    assert issue["resolution_status"] == "resolved"
    assert (issue["user_decision"], issue["user_decision_value"]) == (
        "change",
        "2025-06-16 05:50",
    )
    assert _awakening(result, "D2")[1] == "2025-06-16 05:50"

    # An editor keeps the old row next to the new one; both give the same time.
    both = pd.concat([decisions, issues.loc[[issue.name]]], ignore_index=True)
    again, _, messages = _convert_awakening(raw_logs, both, "warn")
    assert _awakening(again, "D2") == _awakening(result, "D2")
    assert not [message for message in messages if "not applied" in message]


def test_differing_lost_awakening_times_are_not_applied(tmp_path):
    raw_logs = _reregistration_case(tmp_path)
    decisions = _awakening_decisions(raw_logs, "change", "2025-06-16 05:50")
    row = decisions.loc[decisions["day"].eq("D2")].query(
        "code == 'missing_awakening_time'"
    )
    decisions = _with_row(
        decisions,
        issue_id="0000000000000000-1",
        code="missing_awakening_time",
        day="D2",
        sample_id=pd.NA,
        participant=row["participant"].iloc[0],
        user_decision="change",
        user_decision_value="2025-06-16 05:40",
    )

    result = _assert_not_applied(raw_logs, decisions, "different awakening times")

    assert _awakening(result, "D2") == ("2025-06-16", None, None)


def test_lost_awakening_time_is_not_put_on_an_emptied_day(tmp_path):
    # D2 loses its scan to D4, so the date 06-16 now belongs to D4.
    raw_logs = _raw_logs(
        tmp_path,
        [
            _metadata_event(
                "2025-06-15 05:55", ["a", "b"], study_days=2, study_name="A"
            ),
            _scan_event("2025-06-15 06:00", "a", day_expected=1),
            _metadata_event(
                "2025-06-16 05:55", ["a", "b"], study_days=2, study_name="A"
            ),
            _scan_event("2025-06-16 06:00", "a", day_expected=2),
            _metadata_event(
                "2025-06-18 05:55", ["x", "y"], study_days=2, study_name="B"
            ),
        ],
    )
    decisions = _awakening_decisions(raw_logs, "change", "2025-06-16 05:50")

    result, _, messages = _convert_awakening(raw_logs, decisions, "warn")

    assert any("belongs to day 'D4'" in message for message in messages)
    assert _awakening(result, "D2") == (None, None, None)
    assert _awakening(result, "D4") == ("2025-06-16", None, None)


def test_lost_accepted_diary_proposal_keeps_the_app_awakening(tmp_path):
    raw_logs = _reregistration_case(tmp_path, app_awakening=True)
    decisions = _awakening_decisions(raw_logs, "accept")

    result, _, messages = _convert_awakening(
        raw_logs, decisions, diary=_awakening_diary("2025-06-16 05:45")
    )

    assert _awakening(result, "D2")[1:] == (
        "2025-06-16 06:00",
        "spontaneous_awakening",
    )
    assert messages == []


def test_lost_accepted_diary_proposal_is_not_lost_silently(tmp_path):
    raw_logs = _reregistration_case(tmp_path)
    decisions = _awakening_decisions(raw_logs, "accept")

    result = _assert_not_applied(
        raw_logs,
        decisions,
        "accepted proposal is not applied",
        diary=_awakening_diary("2025-06-16 05:45"),
    )

    assert _awakening(result, "D2") == ("2025-06-16", None, None)


@pytest.mark.parametrize("value", ["05:50", "2025-06-16"])
def test_lost_awakening_time_is_still_validated(tmp_path, value):
    raw_logs = _reregistration_case(tmp_path)
    decisions = _awakening_decisions(raw_logs, "change", value)

    with pytest.raises(ValueError, match="YYYY-MM-DD HH:MM"):
        _convert_awakening(raw_logs, decisions, "warn")


def _two_date_events(*extra):
    return [
        _metadata_event("2025-06-15 05:55", ["a", "b", "c"], study_name="A"),
        _scan_event("2025-06-15 06:00", "a"),
        _scan_event("2025-06-16 06:30", "b"),
        *extra,
    ]


_AWAKENING_ID_CHANGES = {
    "date-accept": (
        _two_date_events(),
        ("multiple_collection_dates", "accept", ""),
        "2025-06-15",
    ),
    "date-earliest": (
        _two_date_events(),
        ("multiple_collection_dates", "change", "use_earliest_collection_date"),
        "2025-06-15",
    ),
    "date-latest": (
        _two_date_events(),
        ("multiple_collection_dates", "change", "use_latest_collection_date"),
        "2025-06-16",
    ),
    "date-mapping": (
        [
            _metadata_event("2025-06-15 05:55", ["a", "b"], study_days=2),
            _scan_event("2025-06-15 06:00", "a"),
            _scan_event("2025-06-16 06:00", "a"),
        ],
        ("multiple_collection_dates", "change", _DATE_MAPPING),
        "2025-06-15",
    ),
    "override": (
        [
            _metadata_event("2025-06-15 05:55", ["a", "b"]),
            _scan_event("2025-06-15 06:00", "bad", "a"),
        ],
        ("expected_sample_not_in_active_metadata", "accept", ""),
        "2025-06-15",
    ),
    "duplicate": (
        [
            _metadata_event("2025-06-15 05:55", ["a", "b"]),
            _scan_event("2025-06-15 06:00", "a"),
            _scan_event("2025-06-15 06:10", "a"),
        ],
        ("duplicate_scheduled_sample_events", "accept", ""),
        "2025-06-15",
    ),
    "registration-order": (
        [
            _metadata_event("2025-06-15 05:55", ["a", "b"], study_name="A"),
            _metadata_event("2025-06-16 05:55", ["x", "y"], study_name="B"),
            _scan_event("2025-06-16 06:00", "x"),
            _scan_event("2025-06-16 06:30", "y"),
            _metadata_event("2025-06-17 05:55", ["a", "b"], study_name="A"),
            _scan_event("2025-06-17 06:00", "a"),
        ],
        ("registration_order_violation", "accept", ""),
        "2025-06-17",
    ),
    "reregistration-accept": (
        [
            _metadata_event("2025-06-15 05:55", ["a", "b"], study_days=2),
            _scan_event("2025-06-15 06:00", "a", day_expected=1),
            _metadata_event("2025-06-16 05:55", ["a", "b"], study_days=2),
            _scan_event("2025-06-16 06:00", "a", day_expected=2),
        ],
        ("possible_reregistration", "accept", ""),
        "2025-06-16",
    ),
}


@pytest.mark.parametrize("name", sorted(_AWAKENING_ID_CHANGES))
def test_awakening_time_survives_every_correction_that_changes_its_id(tmp_path, name):
    events, (code, action, value), date = _AWAKENING_ID_CHANGES[name]
    raw_logs = _raw_logs(tmp_path, events)
    decisions = _undecided(raw_logs)
    day = "D2" if name == "reregistration-accept" else "D1"
    _decide(decisions, code, action, value)
    _decide(
        decisions, "missing_awakening_time", "change", f"{date} 05:50", day=day
    )

    result, issues, _ = _convert_awakening(raw_logs, decisions, "warn")

    old_id = decisions.loc[
        decisions["code"].eq("missing_awakening_time") & decisions["day"].eq(day),
        "issue_id",
    ].iloc[0]
    assert old_id not in set(issues["issue_id"])
    assert _awakening(result, day) == (date, f"{date} 05:50", "manual_override")


def test_invented_awakening_decision_is_rejected(tmp_path):
    raw_logs = _reregistration_case(tmp_path)
    decisions = _with_row(
        _undecided(raw_logs),
        issue_id="0000000000000000-1",
        code="missing_awakening_time",
        day="D2",
        user_decision="change",
        user_decision_value="2025-06-16 05:50",
    )

    with pytest.raises(ValueError, match="not reproduced"):
        _convert_awakening(raw_logs, decisions, "warn")


def _with_current_issue(raw_logs, decisions, code, action, value="", *, day):
    """Add a decision on an issue as the report after the other decisions lists it."""
    base = decisions.loc[~decisions["code"].isin([code])]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        _, report = cw.logs.convert_raw_logs_to_study_manager_summary(
            raw_logs, errors="warn", issue_decisions=base, create_report=True
        )
    issues = report["issues"].reset_index()
    row = issues.loc[issues["code"].eq(code) & issues["day"].eq(day)].copy()
    assert len(row) > 0
    assert not set(row["issue_id"]) & set(decisions["issue_id"])
    row["user_decision"] = action
    row["user_decision_value"] = value
    return pd.concat([decisions, row[decisions.columns]], ignore_index=True)


@pytest.mark.parametrize(
    ("old", "new", "new_value", "expected"),
    [
        ("2025-06-16 05:50", "keep", "", None),
        ("2025-06-17 05:50", "change", "2025-06-16 05:50", "2025-06-16 05:50"),
        ("2025-06-17 05:50", "keep", "", None),
        (_DIARY_AWAKENING, "change", "2025-06-16 05:50", "2025-06-16 05:50"),
    ],
)
def test_decision_on_the_current_awakening_issue_replaces_a_lost_one(
    tmp_path, old, new, new_value, expected
):
    raw_logs = _reregistration_case(tmp_path, second_day=("a",))
    decisions = _awakening_decisions(raw_logs, "change", old)
    code = "missing_awakening_time"
    decisions = _with_current_issue(
        raw_logs, decisions, code, new, new_value, day="D2"
    )

    result, issues, messages = _convert_awakening(
        raw_logs, decisions, "warn", _awakening_diary("2025-06-16 05:45")
    )

    assert _awakening(result, "D2")[1] == expected
    assert not [message for message in messages if "not applied" in message]
    issue = issues.loc[issues["code"].eq(code) & issues["day"].eq("D2")].iloc[0]
    assert (issue["user_decision"], issue["user_decision_value"]) == (new, new_value)


def _emptied_day_case(tmp_path, *second_day_scans):
    """Return raw logs whose D2 scans a re-registration moves to D4."""
    samples = ["a", "b", "c"]
    raw_logs = _raw_logs(
        tmp_path,
        [
            _metadata_event(
                "2025-06-15 05:55", samples, study_days=2, study_name="A"
            ),
            _scan_event("2025-06-15 06:00", "a", barcode="1", day_expected=1),
            _metadata_event(
                "2025-06-16 05:55", samples, study_days=2, study_name="A"
            ),
            *second_day_scans,
            _metadata_event(
                "2025-06-18 05:55", ["x", "y", "z"], study_days=2, study_name="B"
            ),
        ],
    )
    return raw_logs, _awakening_decisions(raw_logs, "change", "2025-06-16 05:50")


def test_lost_awakening_time_is_not_put_on_the_date_of_a_dropped_day(tmp_path):
    raw_logs, decisions = _emptied_day_case(
        tmp_path, _scan_event("2025-06-16 06:00", "a", day_expected=2)
    )
    decisions = _with_current_issue(
        raw_logs, decisions, "missing_awakening_time", "drop_day", day="D4"
    )
    decisions = _with_current_issue(
        raw_logs,
        decisions.loc[
            ~(
                decisions["day"].eq("D2")
                & decisions["code"].eq("missing_scheduled_sample_event")
            ).fillna(False)
        ],
        "missing_scheduled_sample_event",
        "change",
        "use_default",
        day="D2",
    )

    result, _, messages = _convert_awakening(raw_logs, decisions, "warn")

    assert any("belongs to day 'D4'" in message for message in messages)
    assert _awakening(result, "D2") == (None, None, None)
    assert result.loc["01", "D2"].xs("sampling_time", level="variable").isna().all()


def test_lost_awakening_time_sees_scans_of_days_without_a_date(tmp_path):
    raw_logs, decisions = _emptied_day_case(
        tmp_path,
        _scan_event("2025-06-16 06:00", "a", day_expected=2),
        _scan_event("2025-06-17 06:30", "b", day_expected=2),
    )

    result, _, messages = _convert_awakening(raw_logs, decisions, "warn")

    assert any("belongs to day 'D4'" in message for message in messages)
    assert _awakening(result, "D2") == (None, None, None)
    assert _awakening(result, "D4") == (None, None, None)


def test_same_lost_time_is_applied_to_two_empty_days(tmp_path):
    # Both were entered explicitly, and neither day has a date to contradict.
    # Each registration has a third day without any data: D3 and D6.
    metadata = {"study_days": 3, "study_name": "A"}
    raw_logs = _raw_logs(
        tmp_path,
        [
            _metadata_event("2025-06-15 05:55", ["a"], **metadata),
            _scan_event("2025-06-15 06:00", "a", day_expected=1),
            _metadata_event("2025-06-16 05:55", ["a"], **metadata),
            _metadata_event(
                "2025-06-18 05:55", ["x"], study_days=3, study_name="B"
            ),
        ],
    )
    decisions = _undecided(raw_logs)
    _decide(decisions, "possible_reregistration", "change", '{"registration": 2}')
    # Rows of an earlier report, whose issue IDs have changed since.
    for number, day in enumerate(["D3", "D6"]):
        decisions = _with_row(
            decisions,
            issue_id=f"000000000000000{number}-1",
            participant="01",
            code="missing_awakening_time",
            day=day,
            sample_id=pd.NA,
            user_decision="change",
            user_decision_value="2025-06-20 05:50",
        )

    result, _, messages = _convert_awakening(raw_logs, decisions, "warn")

    assert not [message for message in messages if "not applied" in message]
    for day in ["D3", "D6"]:
        assert _awakening(result, day)[1] == "2025-06-20 05:50"


@pytest.mark.parametrize(
    "diary", [None, _awakening_diary("2025-06-16 05:45", day="D1")]
)
def test_lost_accepted_proposal_without_a_diary_time_is_quiet(tmp_path, diary):
    raw_logs = _reregistration_case(tmp_path)
    decisions = _awakening_decisions(raw_logs, "accept")

    result, _, messages = _convert_awakening(raw_logs, decisions, diary=diary)

    assert _awakening(result, "D2") == ("2025-06-16", None, None)
    assert messages == []


def test_pending_awakening_time_of_a_dropped_day_is_superseded(tmp_path):
    raw_logs = _raw_logs(
        tmp_path,
        [
            _metadata_event("2025-06-16 05:45", ["a", "b", "c", "d"]),
            _scan_event("2025-06-16 06:30", "a"),
            _scan_event("2025-06-16 06:10", "b"),
            _scan_event("2025-06-16 06:50", "bad"),
        ],
    )
    decisions = _undecided(raw_logs)
    _decide(
        decisions,
        "expected_sample_not_in_active_metadata",
        "override_expected_sample",
        "c",
    )
    _decide(decisions, "missing_scheduled_sample_event", "keep", sample_id="d")
    _decide(decisions, "missing_awakening_time", "change", "2025-06-16 05:40")
    decisions = _with_current_issue(
        raw_logs, decisions, "non_increasing_sampling_times", "accept", day="D1"
    )

    result, issues, _ = _convert_awakening(raw_logs, decisions)

    assert result.loc["01", "D1"].isna().all()
    issue = issues.loc[issues["code"].eq("missing_awakening_time")].iloc[0]
    assert issue["resolution_status"] == "superseded"


def test_rejected_decision_warning_survives_pickling():
    warning = _RejectedDecisionWarning("not applied", ["id-1"], "reason")

    copy = pickle.loads(pickle.dumps(warning))

    assert (str(copy), copy.issue_ids, copy.reason) == (
        "not applied",
        ["id-1"],
        "reason",
    )


_SECOND_REGISTRATION = ("possible_reregistration", "change", '{"registration": 2}')


def _moved_scans_case(tmp_path, *scans, day="2025-06-16"):
    """Return raw logs whose D2 scans a changed re-registration moves to ``x, y``.

    Each scan is ``(time, expected, recorded)`` on ``day``. In the first report
    they belong to registration ``a, b``.
    """
    before, after = ((pd.Timestamp(day) + pd.Timedelta(days=n)).date() for n in (-1, 1))
    return _raw_logs(
        tmp_path,
        [
            _metadata_event(f"{before} 05:50", ["a", "b"], study_name="A"),
            _awakening_event(f"{before} 05:55"),
            _scan_event(f"{before} 06:00", "a", barcode="101"),
            _scan_event(f"{before} 06:30", "b", barcode="102"),
            _metadata_event(f"{day} 05:55", ["a", "b"], study_name="A"),
            _awakening_event(f"{day} 05:58"),
            *(
                _scan_event(f"{day} {time}", expected, recorded, barcode=time)
                for time, expected, recorded in scans
            ),
            _metadata_event(f"{after} 05:55", ["x", "y"], study_name="B"),
        ],
    )


def _lost_row(decisions, code, action, value="", *, day="D2", sample_id=None):
    """Append a decision of an earlier report whose issue is gone."""
    return _with_row(
        decisions,
        participant="01",
        code=code,
        issue_id=f"earlier-{code}-{sample_id}",
        day=day,
        sample_id=sample_id,
        sample_position=pd.NA if sample_id is None else 2,
        details="{}",
        user_decision=action,
        user_decision_value=value,
    )


def _sampling_diary(*times, day="D2"):
    row = {"participant": "01", "day": day, "date": "2025-06-16"}
    row["awakening_time"] = pd.Timestamp("2025-06-16 05:58")
    for position, time in enumerate(times, start=1):
        row[f"sampling_time_{position}"] = (
            pd.NaT if time is None else pd.Timestamp(f"2025-06-16 {time}")
        )
    return pd.DataFrame([row]).set_index(["participant", "day"])


def _assert_quiet(raw_logs, decisions, diary=None):
    result, _, messages = _convert_awakening(raw_logs, decisions, "raise", diary)
    assert not [message for message in messages if "not applied" in message]
    return result


def _issue_id_of(decisions, code, day=None, sample_id=None):
    mask = decisions["code"].eq(code)
    if day is not None:
        mask &= decisions["day"].eq(day)
    if sample_id is not None:
        mask &= decisions["sample_id"].eq(sample_id)
    return decisions.loc[mask.fillna(False), "issue_id"].iloc[0]


def _lost_sampling_case(tmp_path, value, sample_id="y", **kwargs):
    """Lose a sampling-time decision next to an override proposal set to keep.

    D2/y is empty, and the current report does not ask for it, because the kept
    override proposal would fill it.
    """
    raw_logs = _moved_scans_case(
        tmp_path, ("06:01", "a", None), ("06:31", "bad", "y"), **kwargs
    )
    first = _undecided(raw_logs)
    decisions = first.copy()
    _decide(decisions, *_SECOND_REGISTRATION)
    current = _undecided_issues(raw_logs, decisions)
    _decide(current, *_SECOND_REGISTRATION)
    _decide(current, "expected_sample_not_in_active_metadata", "keep")
    return raw_logs, _lost_row(
        current,
        "missing_scheduled_sample_event",
        "accept" if value == "accept" else "change",
        "" if value == "accept" else value,
        sample_id=sample_id,
    )


def _undecided_issues(raw_logs, decisions):
    """Return the report created with ``decisions``, without any decision."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        _, report = cw.logs.convert_raw_logs_to_study_manager_summary(
            raw_logs, errors="warn", create_report=True, issue_decisions=decisions
        )
    issues = report["issues"].reset_index()
    issues["user_decision"] = ""
    return issues


@pytest.mark.parametrize("value", ["use_default", "use_manual_diary_sampling_time"])
def test_lost_sampling_time_is_reported(tmp_path, value):
    raw_logs, decisions = _lost_sampling_case(tmp_path, value)
    diary = _sampling_diary("06:01", "06:30")

    result = _assert_not_applied(
        raw_logs,
        decisions,
        rf"Submitted 'change' \('{value}'\).*sample_id='y'.*not part of the current",
        diary=diary,
    )

    assert pd.isna(result.at["01", ("D2", "y", "sampling_time")])
    _, issues, _ = _convert_awakening(raw_logs, decisions, "warn", diary)
    assert "earlier" not in set(issues["issue_id"])


@pytest.mark.parametrize("time", ["06:01", "06:05"])
def test_lost_sampling_time_of_a_filled_sample(tmp_path, time):
    raw_logs, decisions = _lost_sampling_case(
        tmp_path, "use_manual_diary_sampling_time", sample_id="x"
    )
    decisions.loc[decisions["code"].eq("missing_scheduled_sample_event"), [
        "sample_position"
    ]] = 1
    diary = _sampling_diary(time)

    if time == "06:01":  # The sample already holds the requested time.
        _assert_quiet(raw_logs, decisions, diary)
    else:
        _assert_not_applied(
            raw_logs,
            decisions,
            "already has the sampling time 2025-06-16 06:01",
            diary=diary,
        )


@pytest.mark.parametrize("current", ["keep", "drop_sample"])
def test_lost_sampling_time_replaced_on_the_current_issue_is_quiet(tmp_path, current):
    raw_logs = _moved_scans_case(tmp_path, ("06:01", "a", None))
    decisions = _undecided(raw_logs)
    _decide(decisions, *_SECOND_REGISTRATION)
    decisions = _undecided_issues(raw_logs, decisions)
    _decide(decisions, *_SECOND_REGISTRATION)
    _decide(decisions, "missing_scheduled_sample_event", current, sample_id="y")
    decisions = _lost_row(
        decisions,
        "missing_scheduled_sample_event",
        "change",
        "use_default",
        sample_id="y",
    )

    _assert_quiet(raw_logs, decisions)


@pytest.mark.parametrize("drop", ["drop_day", "drop_participant"])
def test_lost_decision_covered_by_a_drop_is_quiet(tmp_path, drop):
    raw_logs, decisions = _lost_sampling_case(tmp_path, "use_default")
    _decide(decisions, "expected_sample_not_in_active_metadata", drop)

    _assert_quiet(raw_logs, decisions)


@pytest.mark.parametrize("diary_time", ["06:30", None])
def test_lost_accepted_diary_sampling_time(tmp_path, diary_time):
    raw_logs, decisions = _lost_sampling_case(tmp_path, "accept")
    diary = _sampling_diary("06:01", diary_time)

    if diary_time is None:  # There is no diary value to lose.
        _assert_quiet(raw_logs, decisions, diary)
    else:
        _assert_not_applied(
            raw_logs, decisions, "accepted proposal is not applied", diary=diary
        )


def test_lost_accepted_diary_sampling_time_of_a_filled_sample_is_quiet(tmp_path):
    raw_logs, decisions = _lost_sampling_case(tmp_path, "accept", sample_id="x")

    _assert_quiet(raw_logs, decisions, _sampling_diary("06:05", "06:30"))


def _date_mapping_case(tmp_path, mapping, second_day=("a", "b")):
    raw_logs = _reregistration_case(tmp_path, second_day=second_day)
    first = _undecided(raw_logs)
    _decide(first, "multiple_collection_dates", "change", mapping)
    decisions = _undecided(raw_logs)
    _decide(decisions, *_SECOND_REGISTRATION)
    decisions = _undecided_issues(raw_logs, decisions)
    _decide(decisions, *_SECOND_REGISTRATION)
    lost = first.loc[first["code"].eq("multiple_collection_dates")]
    return raw_logs, pd.concat([decisions, lost], ignore_index=True)


@pytest.mark.parametrize(
    "value", [_DATE_MAPPING, "use_earliest_collection_date"], ids=["map", "earliest"]
)
def test_lost_date_decision_that_is_in_place_is_quiet(tmp_path, value):
    # The re-registration moves 06-16 to D2 and leaves 06-15 on D1.
    _assert_quiet(*_date_mapping_case(tmp_path, value))


@pytest.mark.parametrize(
    "value",
    ['{"2025-06-15":"D2","2025-06-16":"D1"}', "use_latest_collection_date"],
    ids=["map", "latest"],
)
def test_lost_date_decision_is_reported(tmp_path, value):
    raw_logs, decisions = _date_mapping_case(tmp_path, value)

    result = _assert_not_applied(
        raw_logs, decisions, "code='multiple_collection_dates'.*not part"
    )

    assert result.at["01", ("D1", "day", "date")].day == 15


def _lost_override_case(tmp_path, target):
    # "x" is unknown in registration A and valid in registration B.
    raw_logs = _moved_scans_case(tmp_path, ("06:01", "x", None), ("06:31", "b", None))
    first = _undecided(raw_logs)
    _decide(
        first,
        "expected_sample_not_in_active_metadata",
        "override_expected_sample",
        target,
    )
    decisions = _undecided(raw_logs)
    _decide(decisions, *_SECOND_REGISTRATION)
    decisions = _undecided_issues(raw_logs, decisions)
    _decide(decisions, *_SECOND_REGISTRATION)
    lost = first.loc[first["user_decision"].ne("")]
    return raw_logs, pd.concat([decisions, lost], ignore_index=True)


def test_lost_sample_override_is_reported(tmp_path):
    raw_logs, decisions = _lost_override_case(tmp_path, "a")

    _assert_not_applied(
        raw_logs, decisions, r"Submitted 'override_expected_sample' \('a'\)"
    )


def test_lost_sample_override_that_is_in_place_is_quiet(tmp_path):
    _assert_quiet(*_lost_override_case(tmp_path, "x"))


def test_lost_sample_override_replaced_on_the_current_issue_is_quiet(tmp_path):
    raw_logs = _moved_scans_case(tmp_path, ("06:01", "bad", None))
    first = _undecided(raw_logs)
    _decide(
        first,
        "expected_sample_not_in_active_metadata",
        "override_expected_sample",
        "a",
    )
    decisions = _undecided(raw_logs)
    _decide(decisions, *_SECOND_REGISTRATION)
    decisions = _undecided_issues(raw_logs, decisions)
    _decide(decisions, *_SECOND_REGISTRATION)
    _decide(decisions, "expected_sample_not_in_active_metadata", "keep")
    for sample_id in ["x", "y"]:
        _decide(
            decisions, "missing_scheduled_sample_event", "keep", sample_id=sample_id
        )
    lost = first.loc[first["user_decision"].ne("")]

    _assert_quiet(raw_logs, pd.concat([decisions, lost], ignore_index=True))


@pytest.mark.parametrize("day", ["D1", "D2"])
def test_lost_sorting_of_scans_is_reported_unless_they_are_in_order(tmp_path, day):
    raw_logs, decisions = _lost_sampling_case(tmp_path, "use_default")
    decisions = decisions.loc[~decisions["issue_id"].str.startswith("earlier")]
    decisions = _lost_row(
        decisions,
        "non_increasing_sampling_times",
        "change",
        "sort_samples_by_time",
        day=day,
    )
    recordings = [
        {
            "source_file": "carwatch_f0_01_20250615.csv",
            "sampling_time": f"2025-06-15T{time}:00+02:00",
            "barcode": barcode,
        }
        for time, barcode in [("06:00", "101"), ("06:30", "102")]
    ]
    decisions.loc[decisions["issue_id"].str.startswith("earlier"), "details"] = (
        json.dumps({"recordings": recordings})
    )

    if day == "D1":  # Both samples of D1 are in order.
        _assert_quiet(raw_logs, decisions)
    else:
        _assert_not_applied(raw_logs, decisions, "non_increasing_sampling_times")


@pytest.mark.parametrize(
    "code", ["duplicate_scheduled_sample_events", "multiple_collection_dates"]
)
def test_decision_without_an_effect_on_its_issue_is_reported(tmp_path, code):
    # The fallback for codes that no conversion step applies a decision to.
    raw_logs = _raw_logs(
        tmp_path,
        [
            _metadata_event("2025-06-15 05:55", ["a", "b"]),
            _scan_event("2025-06-15 06:00", "a"),
            _scan_event("2025-06-15 06:10", "a"),
            _scan_event("2025-06-16 06:30", "b"),
        ],
    )
    decisions = _undecided(raw_logs)
    _decide(decisions, "duplicate_scheduled_sample_events", "keep")
    _decide(decisions, "multiple_collection_dates", "keep")
    _decide(decisions, code, "override_expected_sample", "b")

    _assert_not_applied(raw_logs, decisions, "has no effect on this issue")

    _, issues, _ = _convert_awakening(raw_logs, decisions, "warn")
    status = issues.set_index("code").at[code, "resolution_status"]
    assert status == "unresolved"


def _reported(raw_logs, decisions, match, **kwargs):
    """Check warn and raise mode and return the warn-mode result."""
    convert = cw.logs.convert_raw_logs_to_study_manager_summary
    with pytest.raises(SchemaError, match=match):
        convert(raw_logs, errors="raise", issue_decisions=decisions, **kwargs)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = convert(raw_logs, errors="warn", issue_decisions=decisions, **kwargs)
    rejected = [str(w.message) for w in caught if "not applied" in str(w.message)]
    assert len(rejected) == 1
    assert re.search(match, rejected[0])
    return result


def _not_reported(raw_logs, decisions, **kwargs):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = cw.logs.convert_raw_logs_to_study_manager_summary(
            raw_logs, errors="raise", issue_decisions=decisions, **kwargs
        )
    assert not [w for w in caught if "not applied" in str(w.message)]
    return result


@pytest.mark.parametrize("reregistration", ["keep", "accept"])
def test_override_of_an_excluded_scan_is_reported(tmp_path, reregistration):
    raw_logs = _raw_logs(
        tmp_path,
        [
            _metadata_event("2025-06-15 05:45", ["a", "b"]),
            _scan_event("2025-06-15 06:00", "a"),
            _metadata_event("2025-06-15 06:10", ["a", "b"]),
            _scan_event("2025-06-15 06:30", "bad", "b", barcode="new"),
        ],
    )
    decisions = _undecided(raw_logs)
    _decide(decisions, "possible_reregistration", reregistration)
    _decide(
        decisions,
        "expected_sample_not_in_active_metadata",
        "override_expected_sample",
        "b",
    )

    if reregistration == "accept":
        result = _not_reported(raw_logs, decisions)
        assert result.at["01", ("D1", "b", "barcode")] == "new"
    else:
        result = _reported(raw_logs, decisions, "is not part of the results")
        assert pd.isna(result.at["01", ("D1", "b", "barcode")])


@pytest.mark.parametrize("duplicate", ["keep", "accept"])
def test_override_of_a_discarded_duplicate_is_reported(tmp_path, duplicate):
    raw_logs = _raw_logs(
        tmp_path,
        [
            _metadata_event("2025-06-15 05:45", ["a", "b"]),
            _awakening_event("2025-06-15 05:50"),
            _scan_event("2025-06-15 06:00", "a"),
            _scan_event("2025-06-15 06:30", "bad", "a", barcode="new"),
        ],
    )
    decisions = _undecided(raw_logs)
    _decide(
        decisions,
        "expected_sample_not_in_active_metadata",
        "override_expected_sample",
        "a",
    )
    current = _undecided_issues(raw_logs, decisions)
    _decide(current, "duplicate_scheduled_sample_events", duplicate)
    _decide(
        current,
        "expected_sample_not_in_active_metadata",
        "override_expected_sample",
        "a",
    )
    if current["code"].eq("missing_scheduled_sample_event").any():
        _decide(current, "missing_scheduled_sample_event", "keep")

    _reported(raw_logs, current, "is not part of the results")


@pytest.mark.parametrize("mode", ["keep", "accept"])
def test_date_choice_on_a_day_that_stays_open_is_reported(tmp_path, mode):
    raw_logs = _raw_logs(
        tmp_path,
        [
            _metadata_event("2025-06-15 05:55", ["a", "b", "c"], study_days=2),
            _awakening_event("2025-06-15 05:50"),
            _scan_event("2025-06-15 06:00", "a", day_expected=1),
            _scan_event("2025-06-16 06:00", "b", day_expected=1),
            _awakening_event("2025-06-17 05:50"),
            _scan_event("2025-06-17 06:00", "a", day_expected=2),
            _scan_event("2025-06-18 06:00", "c", day_expected=2),
        ],
    )
    decisions = _undecided(raw_logs)
    _decide(
        decisions,
        "multiple_collection_dates",
        "change",
        "use_latest_collection_date",
        day="D1",
    )
    # The mapping moves a scan of D2 into D1, so D1 is asked again.
    mapping = '{"2025-06-17":"D1","2025-06-18":"D2"}'
    _decide(decisions, "multiple_collection_dates", "change", mapping, day="D2")
    decisions.loc[decisions["user_decision"].eq(""), "user_decision"] = "keep"
    # Decide every issue that the decisions so far bring up.
    for _ in range(2):
        current = _undecided_issues(raw_logs, decisions)
        new = current.loc[~current["issue_id"].isin(decisions["issue_id"])].copy()
        dates = new["code"].eq("multiple_collection_dates")
        new.loc[dates, "user_decision"] = mode
        new.loc[~dates, "user_decision"] = "keep"
        decisions = pd.concat([decisions, new], ignore_index=True)
    current = decisions.loc[decisions["user_decision"].ne("")]

    if mode == "keep":  # No date is set for D1.
        convert = cw.logs.convert_raw_logs_to_study_manager_summary
        with pytest.raises(SchemaError, match="stays open"):
            convert(raw_logs, errors="raise", issue_decisions=current)
    else:
        _not_reported(raw_logs, current)


def _ordering_case(tmp_path, other_time, *, other_expected="y", other_file=True):
    """Return an old override of the scan ``x`` whose issue a change removes."""
    day_one = [
        _metadata_event("2025-06-15 05:45", ["a", "y"], study_name="A"),
        _scan_event("2025-06-15 06:00", "a"),
        _scan_event("2025-06-15 06:30", "y"),
        _metadata_event("2025-06-16 05:45", ["a", "y"], study_name="A"),
        _scan_event("2025-06-16 06:00:00.123", "x", barcode="X"),
    ]
    other = _scan_event(f"2025-06-16 {other_time}", other_expected, barcode="Y")
    registration = _metadata_event("2025-06-17 05:45", ["x", "y"], study_name="B")
    if other_file:
        raw_logs = _raw_logs(tmp_path, [*day_one, registration], [other])
    else:
        raw_logs = _raw_logs(tmp_path, [*day_one, other, registration])
    first = _undecided(raw_logs)
    old = first.loc[first["details"].str.contains('"scheduled_sample":"x"')].copy()
    old = old.loc[old["code"].eq("expected_sample_not_in_active_metadata")]
    old["user_decision"] = "override_expected_sample"
    old["user_decision_value"] = "y"
    decisions = first.copy()
    _decide(decisions, *_SECOND_REGISTRATION)
    current = _undecided_issues(raw_logs, decisions)
    current["user_decision"] = "keep"
    _decide(current, *_SECOND_REGISTRATION)
    return raw_logs, pd.concat([current, old], ignore_index=True)


@pytest.mark.parametrize(
    "other",
    [
        {"other_time": "06:00:00.987"},
        {"other_time": "06:00:00.123"},
        {"other_time": "06:00:00.123", "other_file": False},
        {"other_time": "06:00:00.987", "other_file": False},
        {"other_time": "06:01:00.123"},
    ],
    ids=["sub-second", "equal", "equal-one-file", "sub-second-one-file", "control"],
)
def test_another_scan_does_not_hide_a_lost_override(tmp_path, other):
    raw_logs, decisions = _ordering_case(tmp_path, **other)

    _reported(raw_logs, decisions, r"Submitted 'override_expected_sample' \('y'\)")


@pytest.mark.parametrize("other_file", [False, True], ids=["one-file", "two-files"])
def test_decision_on_another_scan_does_not_replace_an_override(tmp_path, other_file):
    raw_logs, decisions = _ordering_case(
        tmp_path, "06:00:00.123", other_expected="bad", other_file=other_file
    )

    _reported(raw_logs, decisions, r"Submitted 'override_expected_sample' \('y'\)")


@pytest.mark.parametrize("date", ["2025-03-30", "2025-10-26"])
def test_unusable_schedule_time_does_not_fail_the_check(tmp_path, date):
    # 02:30 does not exist on the first date and exists twice on the second.
    day = pd.Timestamp(date)
    before, after = ((day + pd.Timedelta(days=n)).date() for n in (-1, 1))
    absolute = _metadata_event(f"{after} 05:45", ["x", "y"], study_name="B")
    absolute[2].update(saliva_times=[], saliva_absolute_times=["02:30", "06:00"])
    raw_logs = _raw_logs(
        tmp_path,
        [
            _metadata_event(f"{before} 05:45", ["a", "b"], study_name="A"),
            _scan_event(f"{before} 06:00", "a"),
            _scan_event(f"{before} 06:30", "b"),
            _metadata_event(f"{date} 05:45", ["a", "b"], study_name="A"),
            _scan_event(f"{date} 06:00", "a", barcode="X"),
            _scan_event(f"{date} 06:30", "b", barcode="Y"),
            absolute,
        ],
    )
    convert = cw.logs.convert_raw_logs_to_study_manager_summary
    options = {"check_compliance": False}

    def issues(decisions):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            report = convert(
                raw_logs,
                errors="warn",
                create_report=True,
                issue_decisions=decisions,
                **options,
            )[1]
        table = report["issues"].reset_index()
        table["user_decision"] = ""
        return table

    first = issues(None)
    _decide(first, *_SECOND_REGISTRATION)
    current = issues(first)
    current["user_decision"] = "keep"
    _decide(current, *_SECOND_REGISTRATION)
    old = first.loc[
        first["code"].eq("missing_scheduled_sample_event") & first["sample_id"].eq("x")
    ].copy()
    old["user_decision"], old["user_decision_value"] = "change", "use_default"

    result = _reported(
        raw_logs,
        pd.concat([current, old], ignore_index=True),
        "use_default",
        **options,
    )

    assert result.at["01", ("D2", "x", "barcode")] == "X"


@pytest.mark.parametrize(
    "extra",
    [
        _scan_event("2025-06-15 05:40", "a"),
        _scan_event("2025-06-15 05:51", "a", day_expected=9),
    ],
    ids=["before-registration", "invalid-day"],
)
def test_excluded_scans_do_not_reject_a_date_mapping_in_place(tmp_path, extra):
    events = [
        _metadata_event("2025-06-15 05:50", ["a", "b"], study_name="A"),
        _scan_event("2025-06-15 06:00", "a"),
        _scan_event("2025-06-15 06:30", "b"),
        _metadata_event("2025-06-16 05:50", ["a", "b"], study_name="A"),
        _scan_event("2025-06-16 06:00", "a"),
        _scan_event("2025-06-16 06:30", "b"),
        _metadata_event("2025-06-17 05:50", ["x", "y"], study_name="B"),
    ]
    raw_logs = _raw_logs(tmp_path, sorted([*events, extra], key=lambda e: e[0]))
    first = _undecided(raw_logs)
    _decide(first, "multiple_collection_dates", "change", _DATE_MAPPING)
    decisions = first.copy()
    decisions["user_decision"] = ""
    _decide(decisions, *_SECOND_REGISTRATION)
    current = _undecided_issues(raw_logs, decisions)
    current["user_decision"] = "accept"
    _decide(current, *_SECOND_REGISTRATION)
    old = first.loc[first["code"].eq("multiple_collection_dates")]

    _not_reported(raw_logs, pd.concat([current, old], ignore_index=True))


@pytest.mark.parametrize(
    ("log_date", "value"),
    [
        ("2025-06-16", "2025-06-17 06:30"),
        ("2025-03-30", "2025-03-30 02:30"),
        ("2025-10-26", "2025-10-26 02:30"),
    ],
    ids=["other-date", "nonexistent", "ambiguous"],
)
def test_lost_accepted_proposal_with_an_unusable_diary_value_is_quiet(
    tmp_path, log_date, value
):
    raw_logs, decisions = _lost_sampling_case(tmp_path, "accept", day=log_date)
    date = value[:10]
    diary = pd.DataFrame(
        [
            {
                "participant": "01",
                "day": "D2",
                "date": date,
                "awakening_time": pd.Timestamp(f"{date} 01:45"),
                "sampling_time_1": pd.Timestamp(f"{date} 01:50"),
                "sampling_time_2": pd.Timestamp(value),
            }
        ]
    ).set_index(["participant", "day"])

    _assert_quiet(raw_logs, decisions, diary)


def test_each_rejected_decision_has_its_own_warning(tmp_path):
    raw_logs = _moved_scans_case(tmp_path, ("06:01", "x", None), ("06:02", "y", None))
    first = _undecided(raw_logs)
    old = first.loc[first["code"].eq("expected_sample_not_in_active_metadata")].copy()
    old["user_decision"], old["user_decision_value"] = "override_expected_sample", "a"
    decisions = first.copy()
    _decide(decisions, *_SECOND_REGISTRATION)
    current = _undecided_issues(raw_logs, decisions)
    current["user_decision"] = "keep"
    _decide(current, *_SECOND_REGISTRATION)
    decisions = pd.concat([current, old], ignore_index=True)
    convert = cw.logs.convert_raw_logs_to_study_manager_summary

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("default")
        convert(raw_logs, errors="warn", issue_decisions=decisions)

    messages = [str(w.message) for w in caught if "not applied" in str(w.message)]
    assert len(messages) == len(old) == 2
    with pytest.raises(SchemaError) as error:
        convert(raw_logs, errors="raise", issue_decisions=decisions)
    for issue_id in old["issue_id"]:
        assert f"issue_id={issue_id!r}" in str(error.value)


_OVERRIDE = "expected_sample_not_in_active_metadata"


def _moved_override_case(tmp_path):
    """Return raw logs and an old override whose scan a re-registration moves.

    The scan expects ``x``, which is unknown in ``a, b``. Changing the repeated
    registration puts it on D2, where ``x`` is valid. D1 and D2 lack ``b``.
    """
    raw_logs = _raw_logs(
        tmp_path,
        [
            _metadata_event("2025-06-15 05:40", ["a", "b"], study_name="A"),
            _awakening_event("2025-06-15 05:55"),
            _scan_event("2025-06-15 06:00", "a"),
            _metadata_event("2025-06-16 05:40", ["a", "b"], study_name="A"),
            _awakening_event("2025-06-16 05:55"),
            _scan_event("2025-06-16 06:00", "x", barcode="X"),
            _metadata_event("2025-06-17 05:40", ["x", "b"], study_name="B"),
        ],
    )
    first = _undecided(raw_logs)
    old = first.loc[first["code"].eq(_OVERRIDE)].copy()
    old["user_decision"], old["user_decision_value"] = "override_expected_sample", "b"
    decisions = first.copy()
    _decide(decisions, *_SECOND_REGISTRATION)
    current = _undecided_issues(raw_logs, decisions)
    current["user_decision"] = "keep"
    _decide(current, *_SECOND_REGISTRATION)
    return raw_logs, current, old


@pytest.mark.parametrize("drop", ["drop_sample", "drop_day"])
@pytest.mark.parametrize("day", ["D1", "D2"])
def test_drop_covers_an_override_on_the_day_of_its_scan(tmp_path, day, drop):
    raw_logs, current, old = _moved_override_case(tmp_path)
    _decide(
        current,
        "missing_scheduled_sample_event",
        drop,
        day=day,
        sample_id="b",
    )
    decisions = pd.concat([current, old], ignore_index=True)

    if day == "D2":  # The scan is there now.
        _not_reported(raw_logs, decisions)
    else:
        _reported(raw_logs, decisions, r"Submitted 'override_expected_sample'")


def test_override_of_a_scan_that_cannot_be_found_is_not_covered(tmp_path):
    raw_logs, current, old = _moved_override_case(tmp_path)
    _decide(
        current, "missing_scheduled_sample_event", "drop_day", day="D2", sample_id="b"
    )
    old["details"] = "{}"

    _reported(
        raw_logs,
        pd.concat([current, old], ignore_index=True),
        r"Submitted 'override_expected_sample'",
    )


@pytest.mark.parametrize("drop", ["drop_sample", "drop_day"])
def test_drop_covers_a_current_override_that_a_mapping_moves(tmp_path, drop):
    raw_logs = _raw_logs(
        tmp_path,
        [
            _metadata_event("2025-06-15 05:45", ["a", "b"], study_days=2),
            _awakening_event("2025-06-15 05:50"),
            _scan_event("2025-06-15 06:00", "a"),
            _scan_event("2025-06-16 06:05", "bad", "a", barcode="X"),
            _awakening_event("2025-06-17 05:50"),
            _scan_event("2025-06-17 06:00", "a", day_expected=2),
        ],
    )
    decisions = _undecided(raw_logs)
    _decide(decisions, _OVERRIDE, "override_expected_sample", "a")
    current = _undecided_issues(raw_logs, decisions)
    mapping = '{"2025-06-15":"D1","2025-06-16":"D2"}'
    _decide(current, "multiple_collection_dates", "change", mapping)
    _decide(current, _OVERRIDE, "override_expected_sample", "a")
    moved = _undecided_issues(raw_logs, current)
    new = moved.loc[~moved["issue_id"].isin(current["issue_id"])].copy()
    new["user_decision"] = "keep"
    # D2 now holds two scans for "a"; the duplicate conflict excludes both.
    _decide(new, "duplicate_scheduled_sample_events", drop)
    current.loc[current["user_decision"].eq(""), "user_decision"] = "keep"

    _not_reported(raw_logs, pd.concat([current, new], ignore_index=True))


def _moved_day_case(tmp_path, samples, first_scan, *scans, later=()):
    """Return raw logs whose scans of 06-16 move from D1 to D2 with the change."""
    raw_logs = _raw_logs(
        tmp_path,
        [
            _metadata_event("2025-06-15 05:40", samples, study_name="A"),
            _awakening_event("2025-06-15 05:45"),
            first_scan,
            _metadata_event("2025-06-16 05:40", samples, study_name="A"),
            _awakening_event("2025-06-16 05:45"),
            *scans,
            _metadata_event(
                "2025-06-17 05:40",
                [f"new{position}" for position in range(len(samples))],
                study_name="B",
            ),
            *later,
        ],
    )
    first = _undecided(raw_logs)
    decisions = first.copy()
    _decide(decisions, *_SECOND_REGISTRATION)
    current = _undecided_issues(raw_logs, decisions)
    current["user_decision"] = "keep"
    _decide(current, *_SECOND_REGISTRATION)
    return raw_logs, first, current


def _drop_days(current, days):
    for day in days:
        rows = current["code"].eq("missing_scheduled_sample_event")
        rows &= current["day"].eq(day)
        current.loc[rows, "user_decision"] = "drop_day"


@pytest.mark.parametrize(
    ("dropped", "quiet"),
    [(["D1"], False), (["D2"], False), (["D1", "D2"], True)],
    ids=["old-day", "new-day", "both"],
)
def test_drops_cover_a_lost_date_mapping_where_its_dates_are(tmp_path, dropped, quiet):
    raw_logs = _raw_logs(
        tmp_path,
        [
            _metadata_event("2025-06-15 05:40", ["a", "b"], study_name="A"),
            _awakening_event("2025-06-15 05:45"),
            _scan_event("2025-06-15 06:00", "a"),
            _metadata_event("2025-06-16 05:40", ["a", "b"], study_name="A"),
            _awakening_event("2025-06-16 05:45"),
            _scan_event("2025-06-16 06:00", "a"),
            _metadata_event("2025-06-17 05:40", ["x", "y"], study_name="B"),
        ],
    )
    first = _undecided(raw_logs)
    decisions = first.copy()
    _decide(decisions, *_SECOND_REGISTRATION)
    current = _undecided_issues(raw_logs, decisions)
    current["user_decision"] = "keep"
    _decide(current, *_SECOND_REGISTRATION)
    old = first.loc[first["code"].eq("multiple_collection_dates")].copy()
    old["user_decision"] = "change"
    old["user_decision_value"] = '{"2025-06-15":"D2","2025-06-16":"D1"}'
    _drop_days(current, dropped)
    decisions = pd.concat([current, old], ignore_index=True)

    if quiet:
        _not_reported(raw_logs, decisions)
    else:
        _reported(raw_logs, decisions, r"Submitted 'change'")


@pytest.mark.parametrize(
    "repeated_hour",
    [None, "2025-10-26 02:30+02:00", "2025-10-26 02:30+01:00"],
    ids=["no-other-scan", "summer-time", "winter-time"],
)
@pytest.mark.parametrize("day", ["D1", "D2"])
def test_drop_covers_a_lost_sorting_on_the_day_of_its_scans(
    tmp_path, day, repeated_hour
):
    # An excluded scan in the repeated autumn hour of the same file is unrelated.
    later = [_scan_event(repeated_hour, "bad")] if repeated_hour else []
    raw_logs, first, current = _moved_day_case(
        tmp_path,
        ["a", "b", "c"],
        # One scan stays on D1, without it no re-registration is detected.
        _scan_event("2025-06-15 05:50", "c", barcode="C"),
        _scan_event("2025-06-16 06:00", "b", barcode="B"),
        _scan_event("2025-06-16 06:30", "a", barcode="A"),
        later=later,
    )
    # The report asks for the sorting once the dates of D1 are split up.
    chosen = first.copy()
    mapping = '{"2025-06-15":"D2","2025-06-16":"D1"}'
    _decide(chosen, "multiple_collection_dates", "change", mapping)
    later = _undecided_issues(raw_logs, chosen)
    old = later.loc[later["code"].eq("non_increasing_sampling_times")].copy()
    assert old["day"].tolist() == ["D1"]
    old["user_decision"] = "change"
    old["user_decision_value"] = "sort_samples_by_time"
    _drop_days(current, [day])
    decisions = pd.concat([current, old], ignore_index=True)

    if day == "D2":  # The unsorted scans are there now.
        _not_reported(raw_logs, decisions)
    else:
        _reported(raw_logs, decisions, r"Submitted 'change'")


@pytest.mark.parametrize(
    ("first", "second", "quiet"),
    [
        ("drop_day", "drop_day", True),
        ("drop_sample", "drop_sample", True),
        ("drop_sample", "accept", False),
        ("accept", "drop_sample", False),
        ("keep", "keep", False),
    ],
)
def test_drops_of_samples_cover_a_lost_sorting(tmp_path, first, second, quiet):
    raw_logs, _, current = _moved_day_case(
        tmp_path,
        ["a", "b"],
        _scan_event("2025-06-15 06:00", "b", barcode="B1"),
        _scan_event("2025-06-15 06:10", "b", barcode="B2"),
        _scan_event("2025-06-15 06:30", "a", barcode="A1"),
        _scan_event("2025-06-15 06:40", "a", barcode="A2"),
    )
    duplicates = "duplicate_scheduled_sample_events"
    chosen = _undecided(raw_logs)
    _decide(chosen, duplicates, "accept")
    _decide(chosen, *_SECOND_REGISTRATION)
    previous = _undecided_issues(raw_logs, chosen)
    old = previous.loc[previous["code"].eq("non_increasing_sampling_times")].copy()
    assert old["day"].tolist() == ["D1"]
    old["user_decision"] = "change"
    old["user_decision_value"] = "sort_samples_by_time"
    for sample_id, action in [("a", first), ("b", second)]:
        _decide(current, duplicates, action, day="D1", sample_id=sample_id)
    decisions = pd.concat([current, old], ignore_index=True)

    if quiet:
        _not_reported(raw_logs, decisions)
    else:
        _reported(raw_logs, decisions, r"Submitted 'change'")


@pytest.mark.parametrize("target", ['["D2"]', '{"day":"D2"}'], ids=["list", "object"])
@pytest.mark.parametrize("dropped", [[], ["D1", "D2"]], ids=["kept", "dropped"])
def test_lost_date_mapping_with_a_target_that_is_no_day(tmp_path, target, dropped):
    raw_logs, first, current = _moved_day_case(
        tmp_path,
        ["a", "b"],
        _scan_event("2025-06-15 06:00", "a"),
        _scan_event("2025-06-16 06:00", "a"),
    )
    old = first.loc[first["code"].eq("multiple_collection_dates")].copy()
    old["user_decision"] = "change"
    old["user_decision_value"] = f'{{"2025-06-15":"D1","2025-06-16":{target}}}'
    _drop_days(current, dropped)

    _reported(
        raw_logs,
        pd.concat([current, old], ignore_index=True),
        r"Submitted 'change'",
    )


@pytest.mark.parametrize("overrides", [1, 2])
def test_sorting_replaces_the_assignment_of_an_override(tmp_path, overrides):
    first_expected = "b" if overrides == 1 else "bad"
    raw_logs = _raw_logs(
        tmp_path,
        [
            _metadata_event("2025-06-15 05:45", ["a", "b"]),
            _awakening_event("2025-06-15 05:50"),
            _scan_event("2025-06-15 06:00", first_expected, "b", barcode="B"),
            _scan_event("2025-06-15 06:30", "worse", "a", barcode="X"),
        ],
    )
    decisions = _undecided(raw_logs)
    late = decisions["details"].str.contains('"scheduled_sample":"worse"')
    early = decisions["code"].eq(_OVERRIDE) & ~late
    for rows, sample in [(late, "a"), (early, "b")]:
        decisions.loc[rows, "user_decision"] = "override_expected_sample"
        decisions.loc[rows, "user_decision_value"] = sample
    current = _undecided_issues(raw_logs, decisions)
    _decide(
        current, "non_increasing_sampling_times", "change", "sort_samples_by_time"
    )
    chosen = decisions.set_index("issue_id")
    for column in ["user_decision", "user_decision_value"]:
        known = current["issue_id"].isin(chosen.index[chosen["user_decision"].ne("")])
        current.loc[known, column] = current.loc[known, "issue_id"].map(chosen[column])

    result = _not_reported(raw_logs, current)

    assert result.at["01", ("D1", "a", "barcode")] == "B"
    assert result.at["01", ("D1", "b", "barcode")] == "X"


def _without_expected_sample(tmp_path):
    scan = ("2025-06-16 06:00", "barcode_scanned", {"sample_scanned": "b"})
    raw_logs = _raw_logs(
        tmp_path,
        [
            _metadata_event("2025-06-15 05:40", ["a", "b"], study_name="A"),
            _awakening_event("2025-06-15 05:55"),
            _scan_event("2025-06-15 06:00", "a"),
            _metadata_event("2025-06-16 05:40", ["a", "b"], study_name="A"),
            _awakening_event("2025-06-16 05:55"),
            scan,
            _metadata_event("2025-06-17 05:40", ["x", "y"], study_name="B"),
        ],
    )
    first = _undecided(raw_logs)
    old = first.loc[first["code"].eq(_OVERRIDE)].copy()
    old["user_decision"], old["user_decision_value"] = "override_expected_sample", "a"
    decisions = first.copy()
    _decide(decisions, *_SECOND_REGISTRATION)
    current = _undecided_issues(raw_logs, decisions)
    current["user_decision"] = "keep"
    _decide(current, *_SECOND_REGISTRATION)
    return raw_logs, current, old


def test_current_scan_without_an_expected_sample_replaces_the_old_row(tmp_path):
    raw_logs, current, old = _without_expected_sample(tmp_path)

    _not_reported(raw_logs, pd.concat([current, old], ignore_index=True))


def test_scan_without_an_expected_sample_keeps_its_override(tmp_path):
    raw_logs, current, old = _without_expected_sample(tmp_path)
    _decide(current, _OVERRIDE, "override_expected_sample", "x")
    old["user_decision_value"] = "x"

    _not_reported(raw_logs, pd.concat([current, old], ignore_index=True))


def _excluded_scans_case(tmp_path):
    """Return raw logs and a date choice for scans that all stay excluded."""
    events = []
    for day in ["15", "16"]:
        events.append(_metadata_event(f"2025-06-{day} 05:45", ["a", "b"]))
        for time in ["06:00", "06:05"]:
            events.append(_scan_event(f"2025-06-{day} {time}", "a"))
    events.insert(1, _awakening_event("2025-06-15 05:55"))
    events.append(_metadata_event("2025-06-17 05:45", ["x", "y"]))
    raw_logs = _raw_logs(tmp_path, events)
    first = _undecided(raw_logs)
    decisions = first.copy()
    _decide(decisions, "possible_reregistration", "change", '{"registration": 2}')
    current = _undecided_issues(raw_logs, decisions)
    current["user_decision"] = "keep"
    _decide(current, *_SECOND_REGISTRATION)
    old = first.loc[first["code"].eq("multiple_collection_dates")].copy()
    old["user_decision"] = "change"
    old["user_decision_value"] = "use_earliest_collection_date"
    return raw_logs, pd.concat([current, old], ignore_index=True)


@pytest.mark.parametrize("other_participant", [False, True])
def test_outcome_does_not_depend_on_another_participant(tmp_path, other_participant):
    raw_logs, decisions = _excluded_scans_case(tmp_path)
    if other_participant:
        other = tmp_path / "other"
        other.mkdir()
        scans = _raw_logs(
            other,
            [
                _metadata_event("2025-06-15 05:45", ["a", "b"]),
                _scan_event("2025-06-15 06:00", "a"),
                _metadata_event("2025-06-17 05:45", ["x", "y"]),
                _scan_event("2025-06-17 06:00", "x"),
            ],
        ).rename(index={"01": "02"}, level=0)
        raw_logs = pd.concat([raw_logs, scans])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            issues = _undecided_issues(raw_logs, decisions)
        new = issues.loc[issues["participant"].eq("02")].copy()
        new["user_decision"] = "keep"
        decisions = pd.concat([decisions, new], ignore_index=True)

    result = _not_reported(raw_logs, decisions)

    assert result.at["01", ("D1", "day", "date")].day == 15


def _utc_ms(value):
    return int(pd.Timestamp(value, tz="UTC").timestamp() * 1000)


def _clock_change_logs(tmp_path, scans, *, awakening=None, tz="Europe/Berlin"):
    """Build logs of samples ``a`` and ``b`` from UTC ``(sample, time)`` scans."""
    first = pd.Timestamp(awakening or min(time for _, time in scans))
    content = _log_line(
        _utc_ms(first - pd.Timedelta(hours=1)),
        "study_metadata",
        _study_metadata(["a", "b"], study_name="clock-change")
        | {"saliva_times": [0, 60], "check_duplicates": True},
    )
    if awakening is not None:
        content += _log_line(_utc_ms(awakening), "spontaneous_awakening", {"id": 0})
    for index, (sample, time) in enumerate(scans):
        content += _log_line(
            _utc_ms(time),
            "barcode_scanned",
            {
                "sample_expected": sample,
                "sample_scanned": sample,
                "barcode_value": f"{sample}-{index if tz is None else 1}",
            },
        )
    local_date = first.tz_localize("UTC").tz_convert(tz or "UTC")
    path = tmp_path / f"carwatch_demo_01_{local_date:%Y%m%d}.csv"
    path.write_text(content)
    return cw.io.load_raw_logs(path, tz=tz)


@pytest.mark.parametrize("errors", ["warn", "raise"])
@pytest.mark.parametrize(
    ("tz", "instant", "expected"),
    [
        ("Europe/Berlin", "2025-10-26 00:30:00.700", "2025-10-26T02:30:00+02:00"),
        ("Europe/Berlin", "2025-10-26 01:30:00.700", "2025-10-26T02:30:00+01:00"),
        # The clock goes back by half an hour.
        ("Australia/Lord_Howe", "2025-04-05 14:45:00.700", "2025-04-06T01:45:00+11:00"),
        ("Australia/Lord_Howe", "2025-04-05 15:15:00.700", "2025-04-06T01:45:00+10:30"),
        ("Asia/Kathmandu", "2025-10-26 00:30:00.700", "2025-10-26T06:15:00+05:45"),
        ("Europe/Berlin", "2025-03-30 01:30:00.700", "2025-03-30T03:30:00+02:00"),
        ("UTC", "2025-10-26 01:30:00.700", "2025-10-26T01:30:00+00:00"),
    ],
)
def test_scan_and_awakening_times_around_a_clock_change(
    tmp_path, tz, instant, expected, errors
):
    later = str(pd.Timestamp(instant) + pd.Timedelta(hours=1))
    raw_logs = _clock_change_logs(
        tmp_path, [("a", instant), ("b", later)], awakening=instant, tz=tz
    )

    result = cw.logs.convert_raw_logs_to_study_manager_summary(raw_logs, errors=errors)

    for column in [("D1", "day", "awakening_time"), ("D1", "a", "sampling_time")]:
        assert result.loc["01", column].isoformat() == expected
        assert str(result[column].dtype) == f"datetime64[ns, {tz}]"
    events = cw.logs.extract_sample_events_from_summary(result)
    assert events["time_min"].tolist() == [0.0, 60.0]


def test_order_and_elapsed_time_across_the_repeated_hour(tmp_path):
    raw_logs = _clock_change_logs(
        tmp_path,
        [("a", "2025-10-26 00:30"), ("b", "2025-10-26 01:30")],
        awakening="2025-10-26 00:30",
    )

    result = cw.logs.convert_raw_logs_to_study_manager_summary(
        raw_logs, errors="raise"
    )

    events = cw.logs.extract_sample_events_from_summary(result)
    assert events["time_min"].tolist() == [0.0, 60.0]
    assert result.loc["01", ("D1", "b", "time_deviation_min")] == 0.0
    assert cw.compliance.find_sampling_anomalies(result).empty
    assert cw.compliance.find_non_compliant_samples(result).empty
    relative = cw.saliva.utils.sample_times_datetime_to_minute(
        events["sampling_time"].unstack("scheduled_sample")
    )
    assert relative.iloc[0].tolist() == [0.0, 60.0]

    cw.io.save_study_results(result, tmp_path / "results.csv")
    reloaded = cw.io.load_study_results(tmp_path / "results.csv")
    assert_frame_equal(
        cw.logs.extract_sample_events_from_summary(reloaded)[
            ["sampling_time", "awakening_time", "time_min"]
        ],
        events[["sampling_time", "awakening_time", "time_min"]],
    )


def test_scans_in_the_wrong_occurrence_order_can_be_sorted(tmp_path):
    raw_logs = _clock_change_logs(
        tmp_path, [("a", "2025-10-26 01:30"), ("b", "2025-10-26 00:30")]
    )
    with pytest.warns(UserWarning, match="sample-position order"):
        _, report = cw.logs.convert_raw_logs_to_study_manager_summary(
            raw_logs, errors="warn", create_report=True
        )
    report["issues"].to_csv(tmp_path / "issues.csv")
    decisions = cw.logs.load_conversion_issue_report(tmp_path / "issues.csv")
    issue = _issue_mask(decisions, "non_increasing_sampling_times")
    decisions.loc[issue, "user_decision"] = "change"
    decisions.loc[issue, "user_decision_value"] = "sort_samples_by_time"

    result = cw.logs.convert_raw_logs_to_study_manager_summary(
        raw_logs, errors="raise", issue_decisions=decisions
    )

    assert [
        result.loc["01", ("D1", sample, "sampling_time")].isoformat()
        for sample in ["a", "b"]
    ] == ["2025-10-26T02:30:00+02:00", "2025-10-26T02:30:00+01:00"]


def test_duplicate_scans_in_both_occurrences_stay_distinct(tmp_path):
    raw_logs = _clock_change_logs(
        tmp_path,
        [
            ("a", "2025-10-26 00:30"),
            ("a", "2025-10-26 01:30"),
            ("b", "2025-10-26 02:30"),
        ],
    )
    with pytest.warns(UserWarning):
        _, report = cw.logs.convert_raw_logs_to_study_manager_summary(
            raw_logs, errors="warn", create_report=True
        )
    details = json.loads(report["issues"].iloc[0]["details"])
    assert [row["timestamp"] for row in details["occurrences"]] == [
        "2025-10-26T02:30:00+02:00",
        "2025-10-26T02:30:00+01:00",
    ]

    result = cw.logs.convert_raw_logs_to_study_manager_summary(
        raw_logs, errors="raise", issue_decisions=report["issues"]
    )

    assert result.loc["01", ("D1", "a", "sampling_time")].isoformat() == (
        "2025-10-26T02:30:00+02:00"
    )


@pytest.mark.parametrize("mixed", [False, True], ids=["same", "mixed"])
@pytest.mark.parametrize("tz", [None, "Europe/Berlin"], ids=["naive", "aware"])
def test_drop_day_after_a_sorting_covers_only_times_of_the_same_kind(
    tmp_path, tz, mixed
):
    raw_logs = _clock_change_logs(
        tmp_path,
        [
            ("b", "2025-05-15 06:00"),
            ("b", "2025-05-15 06:10"),
            ("a", "2025-05-15 06:30"),
        ],
        tz=tz,
    )

    def convert(decisions):
        return cw.logs.convert_raw_logs_to_study_manager_summary(
            raw_logs, errors="warn", create_report=True, issue_decisions=decisions
        )

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        decisions = convert(None)[1]["issues"]
        duplicate = _issue_mask(decisions, "duplicate_scheduled_sample_events")
        decisions.loc[duplicate, "user_decision"] = "accept"
        decisions = convert(decisions)[1]["issues"]
    ordering = _issue_mask(decisions, "non_increasing_sampling_times")
    decisions.loc[ordering, "user_decision"] = "change"
    decisions.loc[ordering, "user_decision_value"] = "sort_samples_by_time"
    duplicate = _issue_mask(decisions, "duplicate_scheduled_sample_events")
    decisions.loc[duplicate, "user_decision"] = "drop_day"

    if mixed:
        # Offsets for naive logs, and none for timezone-aware logs.
        details = json.loads(decisions.loc[ordering, "details"].iloc[0])
        for recording in details["recordings"]:
            time = pd.Timestamp(recording["sampling_time"])
            time = time.tz_localize("UTC" if tz is None else None)
            recording["sampling_time"] = time.isoformat()
        decisions.loc[ordering, "details"] = json.dumps(details)

    if mixed:  # The scans are not identified, so the drop does not cover them.
        result = _reported(raw_logs, decisions, r"Submitted 'change'")
    else:
        result = _not_reported(raw_logs, decisions)

    assert pd.isna(result.loc["01", ("D1", "a", "sampling_time")])
    assert pd.isna(result.loc["01", ("D1", "day", "date")])
