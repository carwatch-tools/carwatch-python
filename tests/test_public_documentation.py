import carwatch as cw


def test_converter_docstring_lists_issue_codes_and_actions():
    documentation = cw.logs.convert_raw_logs_to_study_manager_summary.__doc__ or ""
    issue_codes = {
        "invalid_study_metadata",
        "scan_before_registration_metadata",
        "ambiguous_protocol_order",
        "cyclic_protocol_order",
        "registration_order_violation",
        "manifest_registration_missing",
        "invalid_day_expected",
        "multiple_collection_dates",
        "possible_reregistration",
        "missing_awakening_time",
        "expected_sample_not_in_active_metadata",
        "duplicate_scheduled_sample_events",
        "non_increasing_sampling_times",
        "missing_scheduled_sample_event",
    }
    proposed_actions = {
        "ignore_metadata_event",
        "drop_sample",
        "use_deterministic_protocol_order",
        "reuse_registration",
        "keep_missing_registration",
        "use_earliest_collection_date",
        "use_manual_diary_awakening_time",
        "use_manual_diary_sampling_time",
        "override_expected_sample",
        "keep_earliest_scan",
        "reassign_to_recorded_sample",
        "drop_day",
    }

    assert all(value in documentation for value in issue_codes)
    assert all(value in documentation for value in proposed_actions)


def test_converter_docstring_lists_user_decisions_and_change_values():
    documentation = cw.logs.convert_raw_logs_to_study_manager_summary.__doc__ or ""
    user_decisions = {
        "accept",
        "keep",
        "change",
        "override_expected_sample",
        "drop_sample",
        "drop_day",
        "drop_participant",
    }
    change_values = {
        "use_earliest_collection_date",
        "use_latest_collection_date",
        "use_manual_diary_sampling_time",
        "use_manual_diary_awakening_time",
        "use_default",
        "sort_samples_by_time",
        "YYYY-MM-DD HH:MM",
    }

    assert all(value in documentation for value in user_decisions)
    assert all(value in documentation for value in change_values)


def test_participant_folder_loader_is_public():
    assert callable(cw.io.load_raw_logs_from_participant_folders)


def test_interactive_issue_editor_is_public_and_documented():
    assert callable(cw.logs.interactive_conversion_issue_report)
    documentation = cw.logs.interactive_conversion_issue_report.__doc__ or ""
    assert "Refresh applies the current decisions" in documentation
    assert "editor.decisions" in documentation


def test_sampling_compliance_checker_is_public_and_documented():
    documentation = cw.logs.convert_raw_logs_to_study_manager_summary.__doc__ or ""
    assert "check_compliance" in documentation
    assert "compliance_checker" in documentation
    assert "15-minute" in documentation
