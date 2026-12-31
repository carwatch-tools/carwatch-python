import builtins
import warnings

import pandas as pd
import pytest
from pandas.testing import assert_frame_equal

import carwatch as cw
from carwatch import _issue_editor
from carwatch._conversion_report import ConversionReport
from carwatch.exceptions import SchemaError
from tests.test_io_logs import (
    _awakening_diary,
    _epoch_ms,
    _log_line,
    _metadata_event,
    _ordering_case,
    _raw_logs,
    _reregistration_case,
    _scan_event,
    _study_metadata,
    _undecided,
)


def _editor_data(tmp_path):
    root = cw.example_data.generate_synthetic_study_data(
        tmp_path / "study",
        n_participants=1,
        missing_awakening_time_ratio=0.25,
        missing_sampling_time_ratio=0.25,
        validate=False,
    )
    folders = {path.name: path for path in (root / "logs").iterdir()}
    raw_logs = cw.io.load_raw_logs_from_participant_folders(folders)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        _, report = cw.logs.convert_raw_logs_to_study_manager_summary(
            raw_logs, errors="warn", create_report=True
        )
    diary = cw.io.load_manual_diary(root / "manual_diary.csv")
    return raw_logs, report["issues"], diary


def test_interactive_issue_editor_preserves_report_and_exposes_grid(tmp_path):
    raw_logs, issues, diary = _editor_data(tmp_path)
    original = issues.copy(deep=True)

    editor = cw.logs.interactive_conversion_issue_report(
        raw_logs, issues, manual_diary=diary
    )

    assert type(editor.widget).__name__ == "VBox"
    assert type(editor.grid).__name__ == "DataGrid"
    assert editor.grid.data.columns[:8].tolist() == [
        "participant",
        "day",
        "sample_id",
        "code",
        "registration",
        "registration_day",
        "sample_position",
        "issue_id",
    ]
    assert editor.grid.data["issue_id"].tolist() == issues["issue_id"].tolist()
    assert_frame_equal(issues, original)
    assert_frame_equal(editor.decisions, issues)


def test_interactive_issue_editor_uses_issue_specific_controls(tmp_path):
    raw_logs, issues, diary = _editor_data(tmp_path)
    editor = cw.logs.interactive_conversion_issue_report(
        raw_logs, issues, manual_diary=diary
    )
    sample_issue = issues.loc[
        issues.index.get_level_values("code") == "missing_scheduled_sample_event"
    ].iloc[0]

    editor._select_issue(str(sample_issue["issue_id"]))
    decision_values = [value for _, value in editor._decision.options]
    assert "change" in decision_values
    assert "override_expected_sample" not in decision_values
    panel = editor.widget.children[1].children[1]
    assert "Proposed action" in panel.children[0].value
    assert type(panel.children[1]).__name__ == "Dropdown"
    assert "Details" in panel.children[4].value

    editor._decision.value = "change"
    assert editor._value.value == "use_manual_diary_sampling_time"
    editor._value.value = "use_default"

    changed = editor.decisions.loc[
        editor.decisions["issue_id"].eq(sample_issue["issue_id"])
    ].iloc[0]
    assert changed["user_decision"] == "change"
    assert changed["user_decision_value"] == "use_default"


def test_interactive_issue_editor_keeps_selected_row_when_decision_changes(tmp_path):
    raw_logs, issues, diary = _editor_data(tmp_path)
    editor = cw.logs.interactive_conversion_issue_report(
        raw_logs, issues, manual_diary=diary
    )
    issue_id = str(issues.iloc[0]["issue_id"])
    editor._select_issue(issue_id)
    editor.grid.select(0, 0, clear_mode="all")

    editor._decision.value = "drop_day"

    assert editor._selected_issue_id == issue_id
    assert editor.grid.selections == [{"r1": 0, "c1": 0, "r2": 0, "c2": 0}]


def test_interactive_issue_editor_updates_details_for_keyboard_selection(tmp_path):
    raw_logs, issues, diary = _editor_data(tmp_path)
    editor = cw.logs.interactive_conversion_issue_report(
        raw_logs, issues, manual_diary=diary
    )
    visible = editor.grid.get_visible_data().reset_index(drop=True)
    expected_issue_id = str(visible.iloc[1]["issue_id"])

    editor.grid.selections = [{"r1": 1, "c1": 0, "r2": 1, "c2": 0}]

    assert editor._selected_issue_id == expected_issue_id
    assert expected_issue_id in editor._detail.value


def test_interactive_issue_editor_refreshes_remaining_issues_and_keeps_history(
    tmp_path,
):
    raw_logs, issues, diary = _editor_data(tmp_path)
    editor = cw.logs.interactive_conversion_issue_report(
        raw_logs, issues, manual_diary=diary
    )

    editor._refresh_button.click()

    assert editor.grid.data.empty
    assert len(editor.decisions) == len(issues)
    final = cw.logs.convert_raw_logs_to_study_manager_summary(
        raw_logs,
        errors="raise",
        issue_decisions=editor.decisions,
        manual_diary=diary,
    )
    samples = cw.logs.extract_sample_events_from_summary(final)
    assert samples["sampling_time"].notna().all()


def test_interactive_issue_editor_refresh_replaces_resolved_rows_with_new_issues():
    initial = _issue_frame(
        ["missing_scheduled_sample_event", "duplicate_scheduled_sample_events"]
    )
    refreshed = _issue_frame(["non_increasing_sampling_times"])

    def _convert(*args, **kwargs):
        assert set(kwargs["issue_decisions"]["issue_id"]) == set(initial["issue_id"])
        return pd.DataFrame(), {"issues": refreshed}

    editor = _issue_editor.ConversionIssueEditor(
        raw_logs=pd.DataFrame(),
        issues=initial,
        convert=_convert,
    )
    editor.refresh()

    assert editor.grid.data["issue_id"].tolist() == refreshed["issue_id"].tolist()
    assert editor._selected_issue_id == refreshed.iloc[0]["issue_id"]
    assert editor.grid.selections == [{"r1": 0, "c1": 0, "r2": 0, "c2": 0}]
    assert set(editor.decisions["issue_id"]) == set(initial["issue_id"]).union(
        refreshed["issue_id"]
    )


def test_interactive_issue_editor_keeps_grid_when_refresh_validation_fails(tmp_path):
    raw_logs, issues, diary = _editor_data(tmp_path)
    editor = cw.logs.interactive_conversion_issue_report(
        raw_logs, issues, manual_diary=diary
    )
    issue_id = str(issues.iloc[0]["issue_id"])
    editor._set_decision(issue_id, "change", "")
    before = editor.grid.data.copy()

    editor.refresh()

    assert "Refresh failed" in editor._status.value
    assert_frame_equal(editor.grid.data, before)


def test_interactive_issue_editor_selects_contextual_issue_when_refresh_fails():
    report = ConversionReport(
        input_event_count=0,
        input_participant_count=0,
        input_source_file_count=0,
    )
    report.add_issue(
        participant="vp15",
        code="missing_scheduled_sample_event",
        day="D4",
        sample_position=2,
        sample_id="tube-2",
        message="Sample is missing.",
        proposed_action="use_manual_diary_sampling_time",
        proposed_action_description="Use the sampling time from the manual diary.",
    )
    report.add_issue(
        participant="vp15",
        code="missing_awakening_time",
        day="D4",
        message="Awakening is missing.",
        proposed_action="use_manual_diary_awakening_time",
        proposed_action_description="Use the awakening time from the manual diary.",
    )
    issues = report.issue_frame()

    def _convert(*args, **kwargs):
        raise ValueError(
            "Manual diary has no matching participant/day row for 'sampling_time_2': "
            "participant='vp15', day='D4'."
        )

    editor = _issue_editor.ConversionIssueEditor(
        raw_logs=pd.DataFrame(),
        issues=issues,
        convert=_convert,
    )
    expected_issue_id = issues.loc[
        issues.index.get_level_values("code") == "missing_scheduled_sample_event"
    ].iloc[0]["issue_id"]

    editor.refresh()

    assert editor._selected_issue_id == expected_issue_id
    assert editor.grid.selections == [{"r1": 0, "c1": 0, "r2": 0, "c2": 0}]
    assert "matching issue has been selected" in editor._status.value


def test_interactive_issue_editor_hides_resolved_rows_when_diary_decision_fails():
    report = ConversionReport(
        input_event_count=0,
        input_participant_count=0,
        input_source_file_count=0,
    )
    report.add_issue(
        participant="vp11",
        code="missing_awakening_time",
        day="D3",
        message="Awakening is missing.",
        proposed_action="use_manual_diary_awakening_time",
        proposed_action_description="Use the awakening time from the manual diary.",
    )
    report.add_issue(
        participant="vp12",
        code="duplicate_scheduled_sample_events",
        day="D1",
        sample_position=1,
        sample_id="tube-1",
        message="Sample was scanned twice.",
        proposed_action="keep_earliest_scan",
        proposed_action_description="Keep the earliest scan.",
    )
    issues = report.issue_frame()
    awakening_id = issues.loc[
        issues.index.get_level_values("code") == "missing_awakening_time"
    ].iloc[0]["issue_id"]
    duplicate_id = issues.loc[
        issues.index.get_level_values("code") == "duplicate_scheduled_sample_events"
    ].iloc[0]["issue_id"]
    refreshed = issues.copy()
    refreshed.loc[refreshed["issue_id"].eq(duplicate_id), "resolution_status"] = (
        "resolved"
    )
    calls = 0

    def _convert(*args, **kwargs):
        nonlocal calls
        calls += 1
        decisions = kwargs["issue_decisions"]
        awakening_decision = decisions.loc[
            decisions["issue_id"].eq(awakening_id), "user_decision"
        ].iloc[0]
        duplicate_decision = decisions.loc[
            decisions["issue_id"].eq(duplicate_id), "user_decision"
        ].iloc[0]
        assert duplicate_decision == "accept"
        if awakening_decision:
            raise ValueError(
                "Manual diary has no matching participant/day row for "
                "'awakening_time': participant='vp11', day='D3'."
            )
        return pd.DataFrame(), {"issues": refreshed}

    editor = _issue_editor.ConversionIssueEditor(
        raw_logs=pd.DataFrame(),
        issues=issues,
        convert=_convert,
        manual_diary=pd.DataFrame(
            {"awakening_time": [pd.Timestamp("2025-01-01 06:00")]},
            index=pd.MultiIndex.from_tuples(
                [("vp99", "D1")], names=["participant", "day"]
            ),
        ),
    )
    editor.refresh()

    assert calls == 1
    assert editor.grid.data["issue_id"].tolist() == [awakening_id]
    assert editor._selected_issue_id == awakening_id
    assert (
        editor.decisions.loc[
            editor.decisions["issue_id"].eq(awakening_id), "user_decision"
        ].iloc[0]
        == ""
    )
    assert (
        editor.decisions.loc[
            editor.decisions["issue_id"].eq(duplicate_id), "user_decision"
        ].iloc[0]
        == "accept"
    )
    assert "Refresh failed" not in editor._status.value
    assert editor._status.value == "<b>1</b> unresolved issue"
    assert not editor._refresh_button.disabled


def test_interactive_issue_editor_preserves_leave_unresolved_after_refresh():
    issues = _issue_frame(["missing_scheduled_sample_event"])

    def _convert(*args, **kwargs):
        decisions = kwargs["issue_decisions"]
        assert decisions["user_decision"].iloc[0] == ""
        return pd.DataFrame(), {"issues": issues}

    editor = _issue_editor.ConversionIssueEditor(
        raw_logs=pd.DataFrame(),
        issues=issues,
        convert=_convert,
    )
    issue_id = str(issues.iloc[0]["issue_id"])
    editor._set_decision(issue_id, "", "")
    editor.refresh()

    assert editor.grid.data["user_decision"].iloc[0] == ""
    assert editor.decisions["user_decision"].iloc[0] == ""


def test_interactive_issue_editor_displays_unexpected_callback_error():
    issues = _issue_frame(["duplicate_scheduled_sample_events"])

    def _convert(*args, **kwargs):
        return pd.DataFrame(), {}

    editor = _issue_editor.ConversionIssueEditor(
        raw_logs=pd.DataFrame(),
        issues=issues,
        convert=_convert,
    )
    editor.refresh()

    assert "Refresh failed" in editor._status.value
    assert "issues" in editor._status.value
    assert not editor._refresh_button.disabled


def test_interactive_issue_editor_reports_missing_optional_dependency(monkeypatch):
    original_import = builtins.__import__

    def _missing_grid(name, *args, **kwargs):
        if name == "ipydatagrid":
            raise ImportError("missing grid")
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", _missing_grid)
    with pytest.raises(ImportError, match="carwatch\\[interactive\\]"):
        _issue_editor._widget_dependencies()


@pytest.mark.parametrize(
    ("code", "decision", "value"),
    [
        ("missing_scheduled_sample_event", "", ""),
        ("missing_scheduled_sample_event", "accept", ""),
        ("missing_scheduled_sample_event", "keep", ""),
        ("missing_scheduled_sample_event", "drop_participant", ""),
        ("missing_scheduled_sample_event", "drop_day", ""),
        ("missing_scheduled_sample_event", "drop_sample", ""),
        ("missing_scheduled_sample_event", "change", "use_default"),
        ("missing_awakening_time", "change", "2025-06-03 06:30"),
        ("multiple_collection_dates", "change", "use_latest_collection_date"),
        ("possible_reregistration", "change", '{"registration": 2}'),
        ("non_increasing_sampling_times", "change", "sort_samples_by_time"),
        (
            "expected_sample_not_in_active_metadata",
            "override_expected_sample",
            "tube-7",
        ),
    ],
)
def test_interactive_issue_editor_displays_stored_decision(code, decision, value):
    issues = _issue_frame([code])
    issues["user_decision"] = decision
    issues["user_decision_value"] = value
    editor = _issue_editor.ConversionIssueEditor(
        raw_logs=pd.DataFrame(),
        issues=issues,
        convert=lambda *args, **kwargs: None,
    )
    before = editor.decisions

    _select_row(editor, 0)

    dropdown, value_control = _controls(editor)
    assert dropdown.value == decision
    assert value_control.value == value
    assert_frame_equal(editor.decisions, before)


@pytest.mark.parametrize(
    ("decision", "value"),
    [("drop_sample", ""), ("override_expected_sample", "tube-7")],
)
def test_interactive_issue_editor_displays_decision_it_does_not_offer(decision, value):
    report = ConversionReport(
        input_event_count=0,
        input_participant_count=0,
        input_source_file_count=0,
    )
    report.add_issue(
        participant="vp01",
        code="missing_awakening_time",
        day="D1",
        message="Awakening is missing.",
        proposed_action="use_manual_diary_awakening_time",
        proposed_action_description="Use the awakening time from the manual diary.",
    )
    issues = report.issue_frame()
    issues["user_decision"] = decision
    issues["user_decision_value"] = value
    editor = _issue_editor.ConversionIssueEditor(
        raw_logs=pd.DataFrame(),
        issues=issues,
        convert=lambda *args, **kwargs: None,
    )
    before = editor.decisions

    _select_row(editor, 0)

    dropdown, value_control = _controls(editor)
    assert dropdown.value == decision
    assert dropdown.label == f"{decision} (not offered for this issue)"
    assert value_control.value == value
    assert_frame_equal(editor.decisions, before)

    dropdown.label = "Leave unresolved"

    assert editor.decisions["user_decision"].iloc[0] == ""
    assert editor.decisions["user_decision_value"].iloc[0] == ""


def test_interactive_issue_editor_browsing_keeps_decisions(tmp_path):
    raw_logs, issues, diary = _editor_data(tmp_path)
    editor = cw.logs.interactive_conversion_issue_report(
        raw_logs, issues, manual_diary=diary
    )

    for row in [*range(len(issues)), 0]:
        _select_row(editor, row)
        assert _controls(editor)[0].value == "accept"

    assert_frame_equal(editor.decisions, issues)


@pytest.mark.parametrize("refresh", [False, True])
def test_interactive_issue_editor_clears_default_decision(tmp_path, refresh):
    raw_logs, issues, diary = _editor_data(tmp_path)
    editor = cw.logs.interactive_conversion_issue_report(
        raw_logs, issues, manual_diary=diary
    )
    row = list(issues.index.get_level_values("code")).index(
        "missing_scheduled_sample_event"
    )
    issue = issues.iloc[row]
    _select_row(editor, row)

    _controls(editor)[0].label = "Leave unresolved"
    if refresh:
        editor._refresh_button.click()

    decisions = editor.decisions
    cleared = decisions.loc[decisions["issue_id"].eq(issue["issue_id"])].iloc[0]
    assert cleared["user_decision"] == ""
    if refresh:
        assert editor.grid.data["issue_id"].tolist() == [issue["issue_id"]]
        assert _controls(editor)[0].label == "Leave unresolved"
    convert = cw.logs.convert_raw_logs_to_study_manager_summary
    with pytest.raises(SchemaError):
        convert(raw_logs, errors="raise", issue_decisions=decisions, manual_diary=diary)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        final = convert(
            raw_logs, errors="warn", issue_decisions=decisions, manual_diary=diary
        )
    samples = cw.logs.extract_sample_events_from_summary(final)
    assert samples["sampling_time"].isna().sum() == 1


def test_interactive_issue_editor_controls_follow_browsed_issue():
    issues = _issue_frame(["missing_scheduled_sample_event"] * 3)
    issues["user_decision"] = ["change", "", "accept"]
    issues["user_decision_value"] = ["use_default", "", ""]
    editor = _issue_editor.ConversionIssueEditor(
        raw_logs=pd.DataFrame(),
        issues=issues,
        convert=lambda *args, **kwargs: None,
    )
    before = editor.decisions
    expected = [("change", "use_default"), ("", ""), ("accept", "")]

    for row in [0, 1, 2, 0, 2, 1, 0]:
        _select_row(editor, row)

        dropdown, value_control = _controls(editor)
        assert (dropdown.value, value_control.value) == expected[row]
        assert value_control.disabled == (expected[row][0] != "change")
        assert_frame_equal(editor.decisions, before)


def test_interactive_issue_editor_resets_controls_when_refresh_resolves_all():
    issues = _issue_frame(["missing_scheduled_sample_event"])
    issues["user_decision"] = "change"
    issues["user_decision_value"] = "use_default"
    resolved = issues.assign(resolution_status="resolved")
    editor = _issue_editor.ConversionIssueEditor(
        raw_logs=pd.DataFrame(),
        issues=issues,
        convert=lambda *args, **kwargs: (pd.DataFrame(), {"issues": resolved}),
    )
    before = editor.decisions[["user_decision", "user_decision_value"]]
    _select_row(editor, 0)

    editor._refresh_button.click()

    dropdown, value_control = _controls(editor)
    assert editor.grid.data.empty
    assert dropdown.options == (("Select an issue", ""),)
    assert dropdown.value == ""
    assert value_control.value == ""
    assert value_control.disabled
    assert_frame_equal(
        editor.decisions[["user_decision", "user_decision_value"]], before
    )


def _select_row(editor, row):
    """Select one grid row the way a keyboard selection does."""
    editor.grid.selections = [{"r1": row, "c1": 0, "r2": row, "c2": 0}]


def _controls(editor):
    """Return the displayed decision and value controls."""
    panel = editor.widget.children[1].children[1]
    return panel.children[1], panel.children[2]


def _issue_frame(codes):
    report = ConversionReport(
        input_event_count=0,
        input_participant_count=0,
        input_source_file_count=0,
    )
    for position, code in enumerate(codes, start=1):
        report.add_issue(
            participant="vp01",
            code=code,
            day="D1",
            sample_position=position,
            sample_id=f"sample-{position}",
            message=code,
            proposed_action="use_manual_diary_sampling_time",
            proposed_action_description="Use the sampling time from the manual diary.",
        )
    return report.issue_frame()


@pytest.mark.parametrize("superseding_decision", ["Drop participant", "Drop day"])
def test_interactive_issue_editor_keeps_cleared_decision_of_superseded_issue(
    tmp_path, superseding_decision
):
    raw_logs, issues, diary = _editor_data(tmp_path)
    editor = cw.logs.interactive_conversion_issue_report(
        raw_logs, issues, manual_diary=diary
    )
    cleared_id = _issue_id(issues, "D2", "S1")
    superseding_id = _issue_id(issues, "D2", "S3")

    _select_issue_row(editor, cleared_id)
    _controls(editor)[0].label = "Leave unresolved"
    _select_issue_row(editor, superseding_id)
    _controls(editor)[0].label = superseding_decision
    editor._refresh_button.click()

    assert "Refresh failed" not in editor._status.value
    decisions = editor.decisions
    _assert_superseded_and_cleared(decisions, cleared_id)
    cw.logs.convert_raw_logs_to_study_manager_summary(
        raw_logs, errors="raise", issue_decisions=decisions, manual_diary=diary
    )


def test_interactive_issue_editor_keeps_cleared_decision_of_dropped_sample():
    def _report(decisions=None):
        report = ConversionReport.from_raw_logs(
            pd.DataFrame(), issue_decisions=decisions
        )
        for code in [
            "duplicate_scheduled_sample_events",
            "missing_scheduled_sample_event",
        ]:
            report.add_issue(
                participant="vp01",
                code=code,
                day="D1",
                sample_position=1,
                sample_id="sample-1",
                message=code,
                proposed_action="use_manual_diary_sampling_time",
                proposed_action_description="Use the diary sampling time.",
            )
        report.validate_decisions_encountered()
        return report.issue_frame()

    def _convert(*args, **kwargs):
        return pd.DataFrame(), {"issues": _report(kwargs["issue_decisions"])}

    issues = _report()
    editor = _issue_editor.ConversionIssueEditor(
        raw_logs=pd.DataFrame(),
        issues=issues,
        convert=_convert,
    )
    superseding_id, cleared_id = issues["issue_id"]

    _select_issue_row(editor, cleared_id)
    _controls(editor)[0].label = "Leave unresolved"
    _select_issue_row(editor, superseding_id)
    _controls(editor)[0].label = "Drop sample"
    editor._refresh_button.click()

    assert "Refresh failed" not in editor._status.value
    _assert_superseded_and_cleared(editor.decisions, cleared_id)
    _report(editor.decisions)


@pytest.mark.parametrize("refreshes", [1, 2])
@pytest.mark.parametrize(
    ("superseding_decision", "expected"),
    [
        ("Drop participant", {}),
        ("Drop day", {("01", "D1", "a"): None, ("01", "D1", "b"): None}),
    ],
)
def test_interactive_issue_editor_keeps_drop_that_supersedes_cleared_decision(
    tmp_path, superseding_decision, expected, refreshes
):
    raw_logs = _scan_logs(
        tmp_path,
        [("06:00", "a", "a"), ("06:10", "a", "b"), ("06:30", "bad", "b")],
    )
    editor = cw.logs.interactive_conversion_issue_report(
        raw_logs, _advisory_issues(raw_logs), check_compliance=False
    )
    _select_code_row(editor, "expected_sample_not_in_active_metadata")
    _controls(editor)[0].label = "Leave unresolved"
    _select_code_row(editor, "duplicate_scheduled_sample_events")
    _controls(editor)[0].label = superseding_decision

    for _ in range(refreshes):
        editor._refresh_button.click()
        assert "Refresh failed" not in editor._status.value

    final = cw.logs.convert_raw_logs_to_study_manager_summary(
        raw_logs,
        errors="raise",
        issue_decisions=editor.decisions,
        check_compliance=False,
    )
    times = {}
    if not final.empty:
        samples = cw.logs.extract_sample_events_from_summary(final)
        times = {
            key: None if pd.isna(value) else value
            for key, value in samples["sampling_time"].items()
        }
    assert times == expected
    assert final.index.tolist() == sorted({key[0] for key in expected})


def test_interactive_issue_editor_keeps_cleared_decision_under_sample_drop(tmp_path):
    raw_logs = _scan_logs(
        tmp_path,
        [("06:00", "bad1", "a"), ("06:10", "bad2", "a"), ("06:30", "b", "b")],
    )
    convert = cw.logs.convert_raw_logs_to_study_manager_summary
    issues = _advisory_issues(raw_logs)
    editor = cw.logs.interactive_conversion_issue_report(
        raw_logs, issues, check_compliance=False
    )
    for issue_id in issues["issue_id"]:
        _select_issue_row(editor, issue_id)
        _controls(editor)[0].label = "Override expected sample"
        _controls(editor)[1].value = "a"
    editor._refresh_button.click()
    _select_code_row(editor, "duplicate_scheduled_sample_events")
    duplicate_id = editor._selected_issue_id
    _controls(editor)[0].label = "Leave unresolved"
    # An older report, made from an export without the two scans, lists sample a
    # as missing. Its row is added by hand with a sample drop.
    earlier = tmp_path / "earlier"
    earlier.mkdir()
    older = _advisory_issues(_scan_logs(earlier, [("06:30", "b", "b")]))
    missing = older.loc[
        older.index.get_level_values("code") == "missing_scheduled_sample_event"
    ].assign(user_decision="drop_sample")
    path = tmp_path / "issues.csv"
    pd.concat([editor.decisions, missing]).to_csv(path)
    editor = cw.logs.interactive_conversion_issue_report(
        raw_logs,
        cw.logs.load_conversion_issue_report(path),
        check_compliance=False,
    )

    for _ in range(2):
        editor._refresh_button.click()

        assert "Refresh failed" not in editor._status.value
        _assert_superseded_and_cleared(editor.decisions, duplicate_id)
        final = convert(
            raw_logs,
            errors="raise",
            issue_decisions=editor.decisions,
            check_compliance=False,
        )
        samples = cw.logs.extract_sample_events_from_summary(final)
        times = samples["sampling_time"].droplevel(["participant", "day"])
        assert pd.isna(times["a"])
        assert times["b"] == pd.Timestamp("2025-05-15 06:30", tz="Europe/Berlin")


def _scan_logs(tmp_path, scans):
    """Load one day of a registration with samples a and b."""
    lines = [
        _log_line(
            _epoch_ms("2025-05-15 05:50"),
            "study_metadata",
            _study_metadata(["a", "b"], study_name="test-study"),
        ),
        _log_line(_epoch_ms("2025-05-15 05:55"), "spontaneous_awakening", {"id": 0}),
    ]
    for time, expected, recorded in scans:
        lines.append(
            _log_line(
                _epoch_ms(f"2025-05-15 {time}"),
                "barcode_scanned",
                {"sample_expected": expected, "sample_scanned": recorded},
            )
        )
    path = tmp_path / "carwatch_demo_01_20250515.csv"
    path.write_text("".join(lines))
    return cw.io.load_raw_logs(path)


def _advisory_issues(raw_logs, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        _, report = cw.logs.convert_raw_logs_to_study_manager_summary(
            raw_logs,
            errors="warn",
            create_report=True,
            check_compliance=False,
            **kwargs,
        )
    return report["issues"]


def _select_code_row(editor, code):
    _select_row(editor, editor.grid.data["code"].tolist().index(code))


def _assert_superseded_and_cleared(decisions, issue_id):
    row = decisions.loc[decisions["issue_id"].eq(issue_id)].iloc[0]
    assert row["resolution_status"] == "superseded"
    assert row["user_decision"] == ""
    assert row["user_decision_value"] == ""


def _issue_id(issues, day, sample_id):
    frame = issues.reset_index()
    matches = frame["day"].eq(day) & frame["sample_id"].eq(sample_id)
    return frame.loc[matches.fillna(False), "issue_id"].item()


def _select_issue_row(editor, issue_id):
    """Select the grid row of one issue the way a keyboard selection does."""
    _select_row(editor, editor.grid.data["issue_id"].tolist().index(issue_id))


def test_interactive_issue_editor_offers_same_decisions_after_csv_round_trip(tmp_path):
    report = ConversionReport(
        input_event_count=0,
        input_participant_count=0,
        input_source_file_count=0,
    )
    for participant, day, sample_id in [
        (None, None, None),
        ("vp01", None, None),
        ("vp01", "D1", None),
        ("vp01", "D1", "sample-1"),
    ]:
        report.add_issue(
            participant=participant,
            code="invalid_study_metadata",
            day=day,
            sample_id=sample_id,
            message="Metadata is invalid.",
            proposed_action="ignore_metadata_event",
            proposed_action_description="Ignore the metadata event.",
        )
    issues = report.issue_frame()
    path = tmp_path / "issues.csv"
    issues.to_csv(path)

    offered = []
    for frame in [issues, cw.logs.load_conversion_issue_report(path)]:
        editor = _issue_editor.ConversionIssueEditor(
            raw_logs=pd.DataFrame(),
            issues=frame,
            convert=lambda *args, **kwargs: None,
        )
        options = {}
        for issue_id in issues["issue_id"]:
            _select_issue_row(editor, issue_id)
            options[issue_id] = _controls(editor)[0].options
        offered.append(options)

    assert offered[1] == offered[0]


@pytest.mark.parametrize(
    ("code", "decision_label", "decision", "value"),
    [
        ("missing_awakening_time", "Change handling", "change", "2025-06-03 06:30"),
        (
            "multiple_collection_dates",
            "Change handling",
            "change",
            "use_latest_collection_date",
        ),
        ("possible_reregistration", "Change handling", "change", '{"registration": 2}'),
        (
            "expected_sample_not_in_active_metadata",
            "Override expected sample",
            "override_expected_sample",
            "tube-7",
        ),
    ],
)
def test_interactive_issue_editor_requires_value_before_refresh(
    code, decision_label, decision, value
):
    issues = _issue_frame(["duplicate_scheduled_sample_events", code])
    incomplete_id = issues.loc[
        issues.index.get_level_values("code") == code, "issue_id"
    ].item()
    other_id = issues.loc[issues["issue_id"].ne(incomplete_id), "issue_id"].item()
    submitted = []

    def _convert(*args, **kwargs):
        submitted.append(kwargs["issue_decisions"])
        return pd.DataFrame(), {"issues": issues}

    editor = _issue_editor.ConversionIssueEditor(
        raw_logs=pd.DataFrame(),
        issues=issues,
        convert=_convert,
    )
    _select_issue_row(editor, other_id)
    _controls(editor)[0].label = "Keep unchanged"
    _select_issue_row(editor, incomplete_id)
    assert _value_hint(editor) == ""
    _controls(editor)[0].label = decision_label
    assert "A value is required" in _value_hint(editor)
    _select_issue_row(editor, other_id)
    assert _value_hint(editor) == ""

    editor._refresh_button.click()

    assert submitted == []
    assert "Refresh failed" in editor._status.value
    assert f"code='{code}'" in editor._status.value.replace("&#x27;", "'")
    assert editor._selected_issue_id == incomplete_id
    assert _controls(editor)[0].value == decision
    assert "A value is required" in _value_hint(editor)
    assert not editor._refresh_button.disabled
    stored = editor.grid.data.set_index("issue_id")["user_decision"]
    assert stored[incomplete_id] == decision
    assert stored[other_id] == "keep"
    with pytest.raises(ValueError, match=f"non-empty.*day='D1'.*code='{code}'"):
        _ = editor.decisions

    _controls(editor)[1].value = value
    assert _value_hint(editor) == ""
    editor._refresh_button.click()

    assert "Refresh failed" not in editor._status.value
    assert len(submitted) == 1
    stored = submitted[0].set_index("issue_id")
    assert stored.at[incomplete_id, "user_decision"] == decision
    assert stored.at[incomplete_id, "user_decision_value"] == value
    assert stored.at[other_id, "user_decision"] == "keep"


def test_interactive_issue_editor_names_every_issue_without_value():
    issues = _issue_frame(["expected_sample_not_in_active_metadata"] * 2)
    editor = _issue_editor.ConversionIssueEditor(
        raw_logs=pd.DataFrame(),
        issues=issues,
        convert=lambda *args, **kwargs: None,
    )
    for issue_id in issues["issue_id"]:
        _select_issue_row(editor, issue_id)
        _controls(editor)[0].label = "Override expected sample"
    _controls(editor)[1].value = "  "

    editor._refresh_button.click()

    for issue_id in issues["issue_id"]:
        assert issue_id in editor._status.value
    assert editor._selected_issue_id == issues["issue_id"].iloc[0]


def _value_hint(editor):
    """Return the note displayed below the value control."""
    return editor.widget.children[1].children[1].children[3].value


def test_interactive_issue_editor_clears_missing_value_status_once_complete():
    issues = _issue_frame(["expected_sample_not_in_active_metadata"] * 2)
    editor = _issue_editor.ConversionIssueEditor(
        raw_logs=pd.DataFrame(),
        issues=issues,
        convert=lambda *args, **kwargs: None,
    )
    for issue_id in issues["issue_id"]:
        _select_issue_row(editor, issue_id)
        _controls(editor)[0].label = "Override expected sample"
    editor._refresh_button.click()
    message = editor._status.value

    _controls(editor)[1].value = "tube-7"
    assert editor._status.value == message
    _select_issue_row(editor, issues["issue_id"].iloc[1])
    _controls(editor)[1].value = "  "
    assert editor._status.value == message
    _controls(editor)[1].value = "tube-8"

    assert editor._status.value == "<b>2</b> unresolved issues"


_DIARY_COLUMNS = [
    "awakening_time",
    "sampling_time_1",
    "sampling_time_2",
    "sampling_time_3",
]
_VALID_TIMES = dict(zip(_DIARY_COLUMNS, ["06:00", "06:05", "06:15", "06:25"]))


@pytest.mark.parametrize("loaded", [False, True], ids=["memory", "csv"])
@pytest.mark.parametrize(
    ("previous", "date"),
    [("2025-03-29", "2025-03-30"), ("2025-10-25", "2025-10-26")],
    ids=["nonexistent", "ambiguous"],
)
@pytest.mark.parametrize(
    "invalid",
    [
        ("awakening_time",),
        ("sampling_time_1",),
        ("sampling_time_3",),
        ("sampling_time_1", "sampling_time_3"),
        ("awakening_time", "sampling_time_2"),
        tuple(_DIARY_COLUMNS),
    ],
    ids="+".join,
)
def test_interactive_issue_editor_resets_only_invalid_diary_times(
    tmp_path, loaded, previous, date, invalid
):
    # On the second day the awakening issue does not have the lowest issue ID.
    raw_logs = _diary_logs(tmp_path, [previous, date])
    # 02:30 is skipped in spring and repeated in autumn.
    times = {**_VALID_TIMES, **dict.fromkeys(invalid, "02:30")}
    diary = _diary(tmp_path, [("D1", previous, _VALID_TIMES), ("D2", date, times)])
    issues = _advisory_issues(raw_logs, manual_diary=diary)
    editor = _diary_editor(tmp_path, raw_logs, issues, diary, loaded)

    editor._refresh_button.click()

    assert "Refresh failed" not in editor._status.value
    rejected = {_diary_issue_id(issues, "D2", column) for column in invalid}
    decisions = editor.decisions.set_index("issue_id")["user_decision"]
    assert set(decisions.index[decisions.ne("accept")]) == rejected
    assert set(decisions[list(rejected)]) == {""}
    assert set(editor.grid.data["issue_id"]) == rejected
    assert editor._selected_issue_id in rejected
    selected_row = editor.grid.selections[0]["r1"]
    assert editor.grid.data["issue_id"].iloc[selected_row] == editor._selected_issue_id
    assert _final_times(raw_logs, editor, diary, "D2") == {
        column: None if column in invalid else _local(date, time)
        for column, time in times.items()
    }
    assert _final_times(raw_logs, editor, diary, "D1") == {
        column: _local(previous, time) for column, time in _VALID_TIMES.items()
    }


@pytest.mark.parametrize("loaded", [False, True], ids=["memory", "csv"])
@pytest.mark.parametrize("awakening_recorded", [False, True])
def test_interactive_issue_editor_resets_only_diary_decisions_of_misdated_row(
    tmp_path, loaded, awakening_recorded
):
    dates = ["2025-05-15", "2025-05-16"]
    raw_logs = _diary_logs(tmp_path, dates, awakening_recorded=awakening_recorded)
    diary = _diary(
        tmp_path,
        [("D1", "2025-05-20", _VALID_TIMES), ("D2", dates[1], _VALID_TIMES)],
    )
    issues = _advisory_issues(raw_logs, manual_diary=diary)
    editor = _diary_editor(tmp_path, raw_logs, issues, diary, loaded)
    default_id = _diary_issue_id(issues, "D1", "sampling_time_3")
    _select_issue_row(editor, default_id)
    _controls(editor)[0].label = "Change handling"
    _controls(editor)[1].value = "use_default"

    editor._refresh_button.click()

    assert "Refresh failed" not in editor._status.value
    columns = _DIARY_COLUMNS[1:] if awakening_recorded else _DIARY_COLUMNS
    rejected = {
        _diary_issue_id(issues, "D1", column)
        for column in columns
        if column != "sampling_time_3"
    }
    decisions = editor.decisions.set_index("issue_id")["user_decision"]
    assert decisions[default_id] == "change"
    assert set(decisions.index[decisions.eq("")]) == rejected
    assert editor._selected_issue_id in rejected
    final = _final_times(raw_logs, editor, diary, "D2")
    assert {column: final[column] for column in columns} == {
        column: _local(dates[1], _VALID_TIMES[column]) for column in columns
    }


@pytest.mark.parametrize("loaded", [False, True], ids=["memory", "csv"])
def test_interactive_issue_editor_keeps_diary_decisions_for_misdated_typed_time(
    tmp_path, loaded
):
    date = "2025-05-15"
    raw_logs = _diary_logs(tmp_path, [date])
    diary = _diary(tmp_path, [("D1", date, _VALID_TIMES)])
    issues = _advisory_issues(raw_logs, manual_diary=diary)
    editor = _diary_editor(tmp_path, raw_logs, issues, diary, loaded)
    awakening_id = _diary_issue_id(issues, "D1", "awakening_time")
    _select_issue_row(editor, awakening_id)
    _controls(editor)[0].label = "Change handling"
    _controls(editor)[1].value = "2025-05-16 06:00"
    before = editor.decisions

    editor._refresh_button.click()

    assert "Refresh failed" in editor._status.value
    assert "Manual awakening date does not match" in editor._status.value
    assert editor._selected_issue_id == awakening_id
    assert_frame_equal(editor.decisions, before)


@pytest.mark.parametrize(
    ("kwargs", "start", "position"),
    [
        ({"key": ("02", "D1")}, "has no matching", 1),
        ({"column": "sampling_time_9"}, "does not define", 9),
        ({"value": pd.NaT}, "contains no", 1),
        ({"value": "2025-03-30 02:30"}, "time is ambiguous", 1),
        (
            {"column": "awakening_time", "value": "2025-10-26 02:30"},
            "time is ambiguous",
            None,
        ),
    ],
)
def test_diary_value_errors_are_recognized(kwargs, start, position):
    requested = kwargs.get("column", "sampling_time_1")
    stored = "sampling_time_1" if requested == "sampling_time_9" else requested
    diary = pd.DataFrame(
        {stored: [pd.Timestamp(kwargs.get("value", "2025-05-15 06:00"))]},
        index=pd.MultiIndex.from_tuples([("01", "D1")]),
    )
    participant, day = kwargs.get("key", ("01", "D1"))
    report = ConversionReport(
        input_event_count=0,
        input_participant_count=0,
        input_source_file_count=0,
    )
    for sample_position in [1, 9, None]:
        action = "sampling" if sample_position else "awakening"
        report.add_issue(
            participant=participant,
            code="missing_scheduled_sample_event"
            if sample_position
            else "missing_awakening_time",
            day=day,
            sample_position=sample_position,
            sample_id=f"sample-{sample_position}" if sample_position else None,
            message="Value is missing.",
            proposed_action=f"use_manual_diary_{action}_time",
            proposed_action_description="Use the diary time.",
        )
    issues = report.issue_frame()

    with pytest.raises(ValueError, match=start) as error:
        cw.logs._diary_patch_timestamp(
            diary,
            participant=participant,
            day=day,
            column=requested,
            timezone="Europe/Berlin",
        )

    rows = issues.reset_index()
    expected = rows.loc[
        rows["code"].eq("missing_awakening_time")
        if position is None
        else rows["sample_position"].eq(position).fillna(False)
    ]
    assert _issue_editor._deferrable_refresh_issue_id(issues, error.value) == (
        expected["issue_id"].item()
    )


@pytest.mark.parametrize(
    ("awakening_recorded", "column"),
    [(False, "awakening_time"), (True, "sampling_time_1")],
)
def test_diary_date_errors_are_recognized(tmp_path, awakening_recorded, column):
    raw_logs = _diary_logs(
        tmp_path, ["2025-05-15"], awakening_recorded=awakening_recorded
    )
    diary = _diary(tmp_path, [("D1", "2025-05-20", _VALID_TIMES)])
    issues = _advisory_issues(raw_logs, manual_diary=diary)

    with pytest.raises(ValueError, match="date does not match") as error:
        cw.logs.convert_raw_logs_to_study_manager_summary(
            raw_logs,
            errors="raise",
            issue_decisions=issues,
            manual_diary=diary,
            check_compliance=False,
        )

    assert _issue_editor._deferrable_refresh_issue_id(issues, error.value) == (
        _diary_issue_id(issues, "D1", column)
    )


@pytest.mark.parametrize("loaded", [False, True], ids=["memory", "csv"])
@pytest.mark.parametrize("field", ["participant", "sample_id"])
@pytest.mark.parametrize(
    "special",
    ["x\\y", "x\ty", "x\xa0y", "x'y\"z"],
    ids=["backslash", "tab", "non-breaking-space", "both-quotes"],
)
def test_interactive_issue_editor_matches_escaped_ids(tmp_path, loaded, field, special):
    participant = special if field == "participant" else "01"
    sample_ids = ["a", special if field == "sample_id" else "b", "c", "d"]
    raw_logs = _diary_logs(
        tmp_path,
        ["2025-05-16"],
        awakening_recorded=True,
        participant=participant,
        sample_ids=sample_ids,
    )
    diary = _diary(
        tmp_path, [("D1", "2025-05-20", _VALID_TIMES)], participant=participant
    )
    issues = _advisory_issues(raw_logs, manual_diary=diary)
    editor = _diary_editor(tmp_path, raw_logs, issues, diary, loaded)

    editor._refresh_button.click()

    assert "Refresh failed" not in editor._status.value
    missing = issues.index.get_level_values("code") == "missing_scheduled_sample_event"
    rejected = set(issues.loc[missing, "issue_id"])
    assert len(rejected) == 3
    decisions = editor.decisions.set_index("issue_id")["user_decision"]
    assert set(decisions.index[decisions.eq("")]) == rejected
    assert editor._selected_issue_id in rejected


@pytest.mark.parametrize("loaded", [False, True], ids=["memory", "csv"])
@pytest.mark.parametrize(
    ("value", "message"),
    [
        ("6 o'clock", "Manual awakening times must use the format"),
        ("2025-03-30 02:30", "Manual awakening time is ambiguous or nonexistent"),
    ],
    ids=["format", "nonexistent"],
)
def test_interactive_issue_editor_selects_awakening_issue_of_invalid_typed_time(
    tmp_path, loaded, value, message
):
    date = "2025-03-30"
    raw_logs = _diary_logs(tmp_path, [date])
    diary = _diary(tmp_path, [("D1", date, _VALID_TIMES)])
    issues = _advisory_issues(raw_logs, manual_diary=diary)
    editor = _diary_editor(tmp_path, raw_logs, issues, diary, loaded)
    awakening_id = _diary_issue_id(issues, "D1", "awakening_time")
    _select_issue_row(editor, awakening_id)
    _controls(editor)[0].label = "Change handling"
    _controls(editor)[1].value = value
    before = editor.decisions
    _select_issue_row(editor, _diary_issue_id(issues, "D1", "sampling_time_1"))

    editor._refresh_button.click()

    assert message in editor._status.value
    assert editor._selected_issue_id == awakening_id
    assert_frame_equal(editor.decisions, before)


def _diary_logs(
    tmp_path,
    dates,
    *,
    awakening_recorded=False,
    participant="01",
    sample_ids=("a", "b", "c", "d"),
):
    """Load days on which only the last of four samples was scanned."""
    lines = [
        _log_line(
            _epoch_ms(f"{dates[0]} 05:50"),
            "study_metadata",
            _study_metadata(
                list(sample_ids), study_days=len(dates), study_name="test-study"
            ),
        )
    ]
    for index, date in enumerate(dates):
        if awakening_recorded:
            lines.append(
                _log_line(
                    _epoch_ms(f"{date} 05:55"), "spontaneous_awakening", {"id": index}
                )
            )
        lines.append(
            _log_line(
                _epoch_ms(f"{date} 06:40"),
                "barcode_scanned",
                {
                    "sample_expected": sample_ids[-1],
                    "sample_scanned": sample_ids[-1],
                    "day_expected": index + 1,
                },
            )
        )
    path = tmp_path / f"carwatch_demo_01_{dates[0].replace('-', '')}.csv"
    path.write_text("".join(lines))
    # Set afterwards: not every participant ID is valid in a file name.
    raw_logs = cw.io.load_raw_logs(path)
    return raw_logs.rename(index={"01": participant}, level="participant")


def _diary(tmp_path, rows, *, participant="01"):
    path = tmp_path / "diary.csv"
    pd.DataFrame(
        [
            {"participant": participant, "day": day, "date": date, **times}
            for day, date, times in rows
        ]
    ).to_csv(path, index=False)
    return cw.io.load_manual_diary(path)


def _diary_editor(tmp_path, raw_logs, issues, diary, loaded):
    if loaded:
        path = tmp_path / "issues.csv"
        issues.to_csv(path)
        issues = cw.logs.load_conversion_issue_report(path)
    return cw.logs.interactive_conversion_issue_report(
        raw_logs, issues, manual_diary=diary, check_compliance=False
    )


def _diary_issue_id(issues, day, column):
    """Return the issue that the diary column fills on one day."""
    frame = issues.reset_index()
    matches = frame["day"].eq(day)
    if column == "awakening_time":
        matches &= frame["code"].eq("missing_awakening_time")
    else:
        sample_id = "abc"[int(column[-1]) - 1]
        matches &= frame["sample_id"].eq(sample_id).fillna(False)
    return frame.loc[matches, "issue_id"].item()


def _final_times(raw_logs, editor, diary, day):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        final = cw.logs.convert_raw_logs_to_study_manager_summary(
            raw_logs,
            errors="warn",
            issue_decisions=editor.decisions,
            manual_diary=diary,
            check_compliance=False,
        )
    values = {"awakening_time": final.at["01", (day, "day", "awakening_time")]}
    for position, sample_id in enumerate("abc", start=1):
        column = (day, sample_id, "sampling_time")
        values[f"sampling_time_{position}"] = (
            final.at["01", column] if column in final else pd.NaT
        )
    return {key: None if pd.isna(value) else value for key, value in values.items()}


def _local(date, time):
    return pd.Timestamp(f"{date} {time}", tz="Europe/Berlin")


_REREGISTRATION = (
    "possible_reregistration",
    None,
    None,
    "change",
    '{"registration": 2}',
)
_DIARY_AWAKENING = "use_manual_diary_awakening_time"
_REJECTED_CASES = {
    "typed-time": (
        {"app_awakening": True},
        ("missing_awakening_time", "D2", None, "change", "2025-06-16 05:50"),
        None,
    ),
    "diary-change": (
        {},
        ("missing_awakening_time", "D2", None, "change", _DIARY_AWAKENING),
        "2025-06-16 05:45",
    ),
    "diary-accept": ({}, None, "2025-06-16 05:45"),
    "drop-day": (
        {},
        ("missing_awakening_time", "D2", None, "drop_day", ""),
        None,
    ),
    "drop-sample": (
        {},
        ("missing_scheduled_sample_event", "D2", "x", "drop_sample", ""),
        None,
    ),
}


def _find_issue_id(issues, code, day=None, sample_id=None):
    frame = issues.reset_index()
    mask = frame["code"].eq(code)
    if day is not None:
        mask &= frame["day"].eq(day)
    if sample_id is not None:
        mask &= frame["sample_id"].eq(sample_id)
    return str(frame.loc[mask.fillna(False), "issue_id"].iloc[0])


def _decide_in_widget(editor, issue_id, decision, value=""):
    editor._select_issue(issue_id)
    editor._decision.value = decision
    if value:
        editor._value.value = value


def _editor_with_decisions(tmp_path, raw_logs, decisions, diary, *, from_csv):
    """Return an editor holding decisions made in the grid or in a CSV file."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        _, report = cw.logs.convert_raw_logs_to_study_manager_summary(
            raw_logs, errors="warn", create_report=True
        )
    issues = report["issues"]
    ids = [_find_issue_id(issues, *target[:3]) for target in decisions]
    if from_csv:
        flat = issues.reset_index()
        for issue_id, (*_, decision, value) in zip(ids, decisions):
            row = flat["issue_id"].eq(issue_id)
            flat.loc[row, "user_decision"] = decision
            flat.loc[row, "user_decision_value"] = value
        flat.to_csv(tmp_path / "issues.csv", index=False)
        issues = cw.logs.load_conversion_issue_report(tmp_path / "issues.csv")
    editor = cw.logs.interactive_conversion_issue_report(
        raw_logs, issues, manual_diary=diary
    )
    if not from_csv:
        for issue_id, (*_, decision, value) in zip(ids, decisions):
            _decide_in_widget(editor, issue_id, decision, value)
    return editor, ids


def _strict(raw_logs, editor, diary):
    return cw.logs.convert_raw_logs_to_study_manager_summary(
        raw_logs, errors="raise", issue_decisions=editor.decisions, manual_diary=diary
    )


@pytest.mark.parametrize("from_csv", [False, True])
@pytest.mark.parametrize("name", sorted(_REJECTED_CASES))
def test_editor_keeps_a_decision_that_was_not_applied(tmp_path, name, from_csv):
    case, target, diary_time = _REJECTED_CASES[name]
    raw_logs = _reregistration_case(tmp_path, **case)
    diary = None if diary_time is None else _awakening_diary(diary_time)
    decisions = [_REREGISTRATION, *([target] if target else [])]
    editor, ids = _editor_with_decisions(
        tmp_path, raw_logs, decisions, diary, from_csv=from_csv
    )
    # The prefilled accept of the D2 awakening issue needs no edit.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        first = cw.logs.convert_raw_logs_to_study_manager_summary(
            raw_logs, errors="warn", create_report=True
        )[1]["issues"]
    rejected = ids[1] if target else _find_issue_id(first, "missing_awakening_time", "D2")

    editor._refresh_button.click()

    # Refreshing again must not hide or clear the row.
    for _ in range(2):
        assert editor.grid.data["issue_id"].tolist() == [rejected]
        row = editor.grid.data.iloc[0]
        assert row["resolution_status"] == "unresolved"
        assert row["user_decision"] == (target[3] if target else "accept")
        assert "<b>1</b> unresolved issue<br>" in editor._status.value
        assert "Not applied: " in editor._status.value
        assert editor._selected_issue_id == rejected
        editor._refresh_button.click()
    with pytest.raises(SchemaError, match="not applied"):
        _strict(raw_logs, editor, diary)

    _decide_in_widget(editor, rejected, "")
    editor._refresh_button.click()

    assert editor.grid.data.empty
    assert editor._status.value == "<b>0</b> unresolved issues"
    _strict(raw_logs, editor, diary)


def test_editor_takes_a_time_on_the_current_issue_instead(tmp_path):
    raw_logs = _reregistration_case(tmp_path, second_day=("a",))
    old = ("missing_awakening_time", "D2", None, "change", "2025-06-17 05:50")
    missing = ("missing_scheduled_sample_event", "D2", "y", "keep", "")
    editor, ids = _editor_with_decisions(
        tmp_path, raw_logs, [_REREGISTRATION, old], None, from_csv=False
    )
    editor._refresh_button.click()
    rows = editor.grid.data.set_index("issue_id")
    current = rows.loc[rows["code"].eq(missing[0]) & rows["day"].eq("D2")].index[0]
    _decide_in_widget(editor, current, "keep")
    new = rows.loc[
        rows["code"].eq(old[0]) & rows["day"].eq("D2") & (rows.index != ids[1])
    ].index[0]
    assert ids[1] in rows.index

    _decide_in_widget(editor, new, "change", "2025-06-16 05:50")
    editor._refresh_button.click()

    assert ids[1] not in set(editor.grid.data["issue_id"])
    assert "No longer reported as not applied" in editor._status.value
    result = _strict(raw_logs, editor, None)
    time = result.loc["01", ("D2", "day", "awakening_time")]
    assert time.strftime("%H:%M") == "05:50"


@pytest.mark.parametrize("loaded", [False, True], ids=["memory", "csv"])
@pytest.mark.parametrize(
    "choice",
    [("accept", "", "05:45"), ("change", "2025-06-16 05:50", "05:50")],
    ids=["accept", "typed-time"],
)
def test_editor_does_not_prefill_the_issue_replacing_a_rejected_time(
    tmp_path, choice, loaded
):
    decision, value, expected = choice
    raw_logs = _reregistration_case(tmp_path, second_day=("a",))
    diary = _awakening_diary("2025-06-16 05:45")
    # The date does not fit D2, so the time cannot be applied there.
    old = ("missing_awakening_time", "D2", None, "change", "2025-06-18 05:50")
    editor, ids = _editor_with_decisions(
        tmp_path, raw_logs, [_REREGISTRATION, old], diary, from_csv=loaded
    )
    editor._refresh_button.click()
    frame = editor.grid.data
    awakening = frame["code"].eq("missing_awakening_time") & frame["day"].eq("D2")
    current = frame.loc[awakening & frame["issue_id"].ne(ids[1]), "issue_id"].item()

    def state():
        columns = ["issue_id", "user_decision", "user_decision_value"]
        return [
            frame[columns].set_index("issue_id").loc[[current, ids[1]]].values.tolist()
            for frame in (editor.grid.data, editor.decisions.reset_index())
        ] + [editor._status.value]

    before = state()
    rows = editor.grid.data.set_index("issue_id")
    assert rows.at[current, "user_decision"] == ""
    assert rows.at[ids[1], "user_decision"] == "change"
    assert "Not applied: " in editor._status.value
    editor._refresh_button.click()
    assert state() == before
    result = cw.logs.convert_raw_logs_to_study_manager_summary(
        raw_logs,
        errors="warn",
        issue_decisions=editor.decisions.loc[
            lambda frame: frame["issue_id"] != ids[1]
        ],
        manual_diary=diary,
    )
    assert pd.isna(result.at["01", ("D2", "day", "awakening_time")])

    missing = frame.loc[
        frame["code"].eq("missing_scheduled_sample_event")
        & frame["day"].eq("D2")
        & frame["sample_id"].eq("y"),
        "issue_id",
    ].item()
    _decide_in_widget(editor, missing, "keep")
    _decide_in_widget(editor, current, decision, value)
    editor._refresh_button.click()

    assert ids[1] not in set(editor.grid.data["issue_id"])
    assert current not in set(editor.grid.data["issue_id"])
    result = _strict(raw_logs, editor, diary)
    time = result.at["01", ("D2", "day", "awakening_time")]
    assert time.strftime("%H:%M") == expected


def _one_missing_sample(tmp_path, *, awakening=False):
    path = tmp_path / "carwatch_demo_01_20250616.csv"
    path.write_text(
        _log_line(
            _epoch_ms("2025-06-16 05:45"),
            "study_metadata",
            _study_metadata(["a", "b"]),
        )
        + _log_line(
            _epoch_ms("2025-06-16 06:00"),
            "barcode_scanned",
            {"sample_expected": "a", "sample_scanned": "a"},
        )
    )
    if awakening:
        with path.open("a") as file:
            file.write(
                _log_line(
                    _epoch_ms("2025-06-16 05:50"), "spontaneous_awakening", {}
                )
            )
    return cw.io.load_raw_logs([path])


def test_editor_keeps_a_sampling_time_patch_that_was_not_applied(tmp_path):
    raw_logs = _one_missing_sample(tmp_path)
    patch = ("missing_scheduled_sample_event", "D1", "b", "change", "use_default")
    editor, ids = _editor_with_decisions(
        tmp_path, raw_logs, [patch], None, from_csv=False
    )

    editor._refresh_button.click()

    rows = editor.grid.data.set_index("issue_id")
    assert rows.loc[ids[0], "resolution_status"] == "unresolved"
    assert rows.loc[ids[0], "user_decision_value"] == "use_default"
    assert "without an awakening time" in editor._status.value


def _unusable_diaries():
    diary = _awakening_diary("2025-06-16 05:45")
    return {
        "no-diary": None,
        "no-row": _awakening_diary("2025-06-15 05:45", day="D1"),
        "empty-cell": diary.assign(awakening_time=pd.NaT),
    }


@pytest.mark.parametrize("from_csv", [False, True], ids=["memory", "csv"])
@pytest.mark.parametrize(
    "choice",
    [("change", _DIARY_AWAKENING), ("accept", "")],
    ids=["change", "accept"],
)
@pytest.mark.parametrize("diary_name", sorted(_unusable_diaries()))
def test_editor_keeps_a_rejected_row_switched_to_an_unusable_diary_time(
    tmp_path, diary_name, choice, from_csv
):
    diary = _unusable_diaries()[diary_name]
    raw_logs = _reregistration_case(tmp_path)
    old = ("missing_awakening_time", "D2", None, "change", "2025-06-17 05:50")
    editor, ids = _editor_with_decisions(
        tmp_path, raw_logs, [_REREGISTRATION, old], diary, from_csv=from_csv
    )
    editor._refresh_button.click()
    assert "does not match" in editor._status.value

    _decide_in_widget(editor, ids[1], *choice)
    assert "does not match" not in editor._status.value

    for _ in range(2):
        editor._refresh_button.click()
        rows = editor.grid.data.set_index("issue_id")
        assert rows.at[ids[1], "resolution_status"] == "unresolved"
        assert tuple(rows.loc[ids[1], ["user_decision", "user_decision_value"]]) == (
            choice
        )
        assert "Not applied: " in editor._status.value
        assert "awakening_time" in editor._status.value

    _decide_in_widget(editor, ids[1], "")
    editor._refresh_button.click()

    assert editor.grid.data.empty
    result = _strict(raw_logs, editor, diary)
    assert pd.isna(result.at["01", ("D2", "day", "awakening_time")])


@pytest.mark.parametrize("from_csv", [False, True], ids=["memory", "csv"])
@pytest.mark.parametrize("diary_name", sorted(_unusable_diaries()))
def test_editor_keeps_an_entered_diary_sampling_time_without_a_value(
    tmp_path, diary_name, from_csv
):
    diary = _unusable_diaries()[diary_name]
    raw_logs = _one_missing_sample(tmp_path, awakening=True)
    patch = (
        "missing_scheduled_sample_event",
        "D1",
        "b",
        "change",
        "use_manual_diary_sampling_time",
    )
    editor, ids = _editor_with_decisions(
        tmp_path, raw_logs, [patch], diary, from_csv=from_csv
    )

    for _ in range(2):
        editor._refresh_button.click()
        rows = editor.grid.data.set_index("issue_id")
        assert rows.at[ids[0], "user_decision_value"] == patch[4]
        assert "Not applied: " in editor._status.value
        assert "sampling_time_2" in editor._status.value

    _decide_in_widget(editor, ids[0], "keep")
    editor._refresh_button.click()

    assert "Not applied" not in editor._status.value
    _strict(raw_logs, editor, diary)


@pytest.mark.parametrize("from_csv", [False, True], ids=["memory", "csv"])
@pytest.mark.parametrize(
    "value", ["use_default", "use_manual_diary_sampling_time"]
)
def test_editor_keeps_a_lost_sampling_time(tmp_path, value, from_csv):
    raw_logs = _reregistration_case(tmp_path, second_day=("a",))
    diary = _awakening_diary("2025-06-16 05:45")
    diary["sampling_time_2"] = pd.Timestamp("2025-06-16 06:30")
    # The old D2/y issue gets a new ID with the re-registration.
    old = ("missing_scheduled_sample_event", "D2", "y", "change", value)
    editor, ids = _editor_with_decisions(
        tmp_path, raw_logs, [_REREGISTRATION, old], diary, from_csv=from_csv
    )

    for _ in range(2):
        editor._refresh_button.click()
        rows = editor.grid.data.set_index("issue_id")
        assert rows.at[ids[1], "user_decision_value"] == value
        assert rows.at[ids[1], "resolution_status"] == "unresolved"
        assert "Not applied: " in editor._status.value
        current = rows.loc[
            rows["code"].eq(old[0]) & rows["sample_id"].eq("y") & (rows.index != ids[1])
        ]
        # A prefilled accept would replace the entered decision unnoticed.
        assert current["user_decision"].tolist() == [""]

    _decide_in_widget(editor, ids[1], "")
    editor._refresh_button.click()

    assert ids[1] not in set(editor.grid.data["issue_id"])
    assert "Not applied" not in editor._status.value


def _awakening_rows(editor, old_id):
    rows = editor.grid.data.set_index("issue_id")
    current = rows.loc[
        rows["code"].eq("missing_awakening_time")
        & rows["day"].eq("D2")
        & (rows.index != old_id)
    ].index.item()
    return rows, current


def _editor_with_rejected_time(tmp_path, diary, *, from_csv):
    raw_logs = _reregistration_case(tmp_path, second_day=("a",))
    # The date does not fit D2, so the time cannot be applied there.
    old = ("missing_awakening_time", "D2", None, "change", "2025-06-17 05:50")
    editor, ids = _editor_with_decisions(
        tmp_path, raw_logs, [_REREGISTRATION, old], diary, from_csv=from_csv
    )
    editor._refresh_button.click()
    return raw_logs, editor, ids[1]


@pytest.mark.parametrize("from_csv", [False, True], ids=["memory", "csv"])
def test_editor_keeps_a_diary_decision_when_the_old_time_is_corrected(
    tmp_path, from_csv
):
    _, editor, old_id = _editor_with_rejected_time(tmp_path, None, from_csv=from_csv)
    _, current = _awakening_rows(editor, old_id)
    _decide_in_widget(editor, current, "change", _DIARY_AWAKENING)
    _decide_in_widget(editor, old_id, "change", "2025-06-16 05:50")

    for _ in range(2):
        editor._refresh_button.click()
        rows = editor.grid.data.set_index("issue_id")
        assert rows.at[current, "user_decision_value"] == _DIARY_AWAKENING
        decisions = editor.decisions.set_index("issue_id")
        assert decisions.at[current, "user_decision_value"] == _DIARY_AWAKENING
        # The decision on the current issue of the day wins over the old row.
        assert old_id not in rows.index
        assert decisions.at[old_id, "user_decision_value"] == "2025-06-16 05:50"
        assert "Not applied: " in editor._status.value


@pytest.mark.parametrize("from_csv", [False, True], ids=["memory", "csv"])
@pytest.mark.parametrize("current_decision", ["keep", "typed"])
def test_editor_settles_an_old_diary_row_replaced_on_the_current_issue(
    tmp_path, current_decision, from_csv
):
    raw_logs, editor, old_id = _editor_with_rejected_time(
        tmp_path, None, from_csv=from_csv
    )
    rows, current = _awakening_rows(editor, old_id)
    missing = rows.loc[
        rows["code"].eq("missing_scheduled_sample_event") & rows["sample_id"].eq("y")
    ].index.item()
    _decide_in_widget(editor, missing, "keep")
    _decide_in_widget(editor, old_id, "change", _DIARY_AWAKENING)
    if current_decision == "keep":
        _decide_in_widget(editor, current, "keep")
    else:
        _decide_in_widget(editor, current, "change", "2025-06-16 05:50")

    editor._refresh_button.click()

    assert editor.grid.data.empty
    assert "Not applied" not in editor._status.value
    assert "No longer reported as not applied" in editor._status.value
    _strict(raw_logs, editor, None)


def test_editor_does_not_settle_an_override_with_a_decision_on_another_scan(tmp_path):
    raw_logs, decisions = _ordering_case(
        tmp_path, "06:00:00.123", other_expected="bad", other_file=False
    )
    path = tmp_path / "issues.csv"
    decisions.to_csv(path, index=False)
    editor = cw.logs.interactive_conversion_issue_report(
        raw_logs, cw.logs.load_conversion_issue_report(path)
    )

    for _ in range(2):
        editor._refresh_button.click()

        rows = editor.grid.data
        rejected = rows.loc[rows["user_decision"].eq("override_expected_sample")]
        assert len(rejected) == 1
        assert "Not applied: " in editor._status.value


def test_editor_keeps_the_proposal_of_ambiguous_replacement_candidates(tmp_path):
    day_one = [
        _metadata_event("2025-06-15 05:45", ["a", "b"], study_name="A"),
        _scan_event("2025-06-15 06:00", "a"),
        _metadata_event("2025-06-16 05:40", ["a", "b"], study_name="A"),
        _scan_event("2025-06-16 06:00", "bad", "x", "one"),
        _scan_event("2025-06-16 06:00", "bad", "y", "two"),
        _metadata_event("2025-06-17 05:40", ["x", "y"], study_name="B"),
    ]
    raw_logs = _raw_logs(tmp_path, day_one)
    first = _undecided(raw_logs)
    old = first.loc[first["code"].eq("expected_sample_not_in_active_metadata")].copy()
    old["user_decision"], old["user_decision_value"] = "override_expected_sample", "a"
    reregistration = first.loc[first["code"].eq("possible_reregistration")].copy()
    reregistration["user_decision"] = "change"
    reregistration["user_decision_value"] = '{"registration": 2}'
    decisions = pd.concat([reregistration, old.iloc[:1]], ignore_index=True)
    editor = cw.logs.interactive_conversion_issue_report(raw_logs, decisions)

    editor.refresh()

    rows = editor.grid.data
    current = rows.loc[
        rows["code"].eq("expected_sample_not_in_active_metadata")
        & ~rows["issue_id"].isin(old["issue_id"])
    ]
    assert len(current) == 2
    assert current["user_decision"].tolist() == ["accept", "accept"]
