import warnings
from pathlib import Path

import carwatch as cw
import pandas as pd
import pytest


_DIURNAL_CONFIG = {
    "study_name": "Diurnal four-day example",
    "saliva_distances": [0, 15, 15, 15],
    "saliva_alarm_times": ["12:00", "17:00"],
    "has_evening_sample": True,
    "registrations": [
        {
            "study_name": "Study1",
            "study_days": 4,
            "registration_date": "2026-02-01",
        }
    ],
}


def test_generate_synthetic_study_is_loadable_and_patchable(tmp_path):
    root = cw.example_data.generate_synthetic_study_data(
        tmp_path / "diurnal_4day_mixed",
        n_participants=2,
        study_config=_DIURNAL_CONFIG,
        missing_awakening_time_ratio=0.25,
        missing_sampling_time_ratio=0.25,
        create_cortisol_data=True,
    )

    participant_folders = {
        path.name: path for path in sorted((root / "logs").iterdir())
    }
    raw_logs, source_audit = cw.io.load_raw_logs_from_participant_folders(
        participant_folders,
        create_report=True,
    )
    assert source_audit["status"].eq("selected").sum() == 10

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        _, initial_report = cw.logs.convert_raw_logs_to_study_manager_summary(
            raw_logs,
            errors="warn",
            create_report=True,
        )
    assert set(initial_report["issues"].index.get_level_values("code")) == {
        "missing_awakening_time",
        "missing_scheduled_sample_event",
    }

    final = cw.logs.convert_raw_logs_to_study_manager_summary(
        raw_logs,
        errors="raise",
        issue_decisions=cw.logs.load_conversion_issue_report(
            root / "issue_decisions.csv"
        ),
        manual_diary=cw.io.load_manual_diary(root / "manual_diary.csv"),
    )
    samples = cw.logs.extract_sample_events_from_summary(final)
    assert len(samples) == 2 * 4 * 6
    assert samples["sampling_time"].notna().all()
    assert samples["sampling_time_source"].isin(["app", "manual_diary"]).all()
    cortisol = pd.read_csv(root / "cortisol.csv").set_index(
        ["participant", "day", "sample_position", "condition"]
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", pd.errors.PerformanceWarning)
        merged = cw.merge.merge_saliva(final, cortisol, match_on="position")
    merged_samples = cw.logs.extract_sample_events_from_summary(merged)
    assert merged_samples["cortisol"].notna().all()
    assert merged_samples.groupby(level=["participant", "day"])["cortisol"].apply(
        lambda values: values.iloc[2] > values.iloc[0] > values.iloc[-1]
    ).all()


def test_generated_car_cortisol_has_a_morning_rise(tmp_path):
    root = cw.example_data.generate_synthetic_study_data(
        tmp_path / "car_4day_relative",
        n_participants=1,
        create_cortisol_data=True,
        validate=False,
    )

    cortisol = pd.read_csv(root / "cortisol.csv")
    mean_profile = cortisol.groupby("sample_position", sort=True)["cortisol"].mean()
    assert mean_profile.loc[3] > mean_profile.loc[2] > mean_profile.loc[1]
    assert mean_profile.loc[4] < mean_profile.loc[3]


def test_generate_synthetic_study_requires_explicit_overwrite(tmp_path):
    root = tmp_path / "study"
    cw.example_data.generate_synthetic_study_data(
        root,
        n_participants=1,
    )

    try:
        cw.example_data.generate_synthetic_study_data(
            root,
            n_participants=1,
        )
    except FileExistsError:
        pass
    else:
        raise AssertionError("Existing generated data must require overwrite=True.")


def test_defaults_match_study_manager_conventions(tmp_path):
    root = cw.example_data.generate_synthetic_study_data(
        tmp_path / "defaults", n_participants=1, validate=False
    )
    folders = {path.name: path for path in (root / "logs").iterdir()}
    raw_logs = cw.io.load_raw_logs_from_participant_folders(folders)
    schedule = cw.logs.extract_registration_schedule_from_raw_logs(raw_logs)

    assert schedule["participant"].unique().tolist() == ["VP_01"]
    assert schedule["study_name"].unique().tolist() == ["Study1"]
    assert schedule["sample_id"].unique().tolist() == ["S1", "S2", "S3", "S4"]
    assert schedule["day"].unique().tolist() == ["D1", "D2", "D3", "D4"]


def test_synthetic_issue_and_compliance_ratios_are_configurable(tmp_path):
    root = cw.example_data.generate_synthetic_study_data(
        tmp_path / "configured_counts",
        n_participants=2,
        non_compliant_sample_ratio=5 / 32,
        missing_awakening_time_ratio=2 / 8,
        missing_sampling_time_ratio=3 / 32,
    )
    folders = {path.name: path for path in (root / "logs").iterdir()}
    raw_logs = cw.io.load_raw_logs_from_participant_folders(folders)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        _, report = cw.logs.convert_raw_logs_to_study_manager_summary(
            raw_logs, errors="warn", create_report=True
        )

    issue_counts = report["issues"].groupby(level="code").size().to_dict()
    assert issue_counts == {
        "missing_awakening_time": 2,
        "missing_scheduled_sample_event": 3,
    }
    final = cw.logs.convert_raw_logs_to_study_manager_summary(
        raw_logs,
        errors="raise",
        issue_decisions=cw.logs.load_conversion_issue_report(
            root / "issue_decisions.csv"
        ),
        manual_diary=cw.io.load_manual_diary(root / "manual_diary.csv"),
    )
    samples = cw.logs.extract_sample_events_from_summary(final)
    assert samples["sample_compliant"].eq(False).sum() == 5
    assert samples["sampling_time_source"].eq("manual_diary").sum() == 3


def test_synthetic_anomaly_controls_are_not_study_configuration(tmp_path):
    with pytest.raises(ValueError, match="function parameters"):
        cw.example_data.generate_synthetic_study_data(
            tmp_path / "invalid",
            study_config={"non_compliant_sample_count": 1},
        )


def test_synthetic_data_is_reproducible_with_random_state(tmp_path):
    first_root = cw.example_data.generate_synthetic_study_data(
        tmp_path / "first",
        n_participants=2,
        random_state=42,
        create_cortisol_data=True,
    )
    second_root = cw.example_data.generate_synthetic_study_data(
        tmp_path / "second",
        n_participants=2,
        random_state=42,
        create_cortisol_data=True,
    )
    relative_paths = [
        *sorted(path.relative_to(first_root) for path in (first_root / "logs").rglob("*.csv")),
        Path("manual_diary.csv"),
        Path("issue_decisions.csv"),
        Path("cortisol.csv"),
    ]
    for relative_path in relative_paths:
        assert (first_root / relative_path).read_text() == (
            second_root / relative_path
        ).read_text()


def test_synthetic_issue_counts_can_be_disabled(tmp_path):
    root = cw.example_data.generate_synthetic_study_data(
        tmp_path / "complete",
        n_participants=1,
        non_compliant_sample_ratio=0,
        missing_awakening_time_ratio=0,
        missing_sampling_time_ratio=0,
    )
    folders = {path.name: path for path in (root / "logs").iterdir()}
    raw_logs = cw.io.load_raw_logs_from_participant_folders(folders)
    final, report = cw.logs.convert_raw_logs_to_study_manager_summary(
        raw_logs, errors="raise", create_report=True
    )
    assert report["issues"].empty
    assert cw.logs.extract_sample_events_from_summary(final)["sample_compliant"].eq(True).all()


def test_qr_style_configuration_aliases_and_registration_ids(tmp_path):
    root = cw.example_data.generate_synthetic_study_data(
        tmp_path / "qr",
        n_participants=1,
        validate=False,
        study_config={
            "N": "QR example",
            "SS": "T0",
            "T": [0, 30],
            "A": [1200],
            "E": 1,
            "FD": 0,
            "FM": 1,
            "registrations": [
                {
                    "N": "Study1",
                    "D": 1,
                    "registration_date": "2026-05-01",
                    "saliva_ids": ["baseline", "rise", "noon"],
                },
                {
                    "N": "Study2",
                    "D": 1,
                    "registration_date": "2026-05-08",
                    "saliva_ids": ["tube-x", "tube-y", "tube-z"],
                },
            ],
        },
    )
    folders = {path.name: path for path in (root / "logs").iterdir()}
    schedule = cw.logs.extract_registration_schedule_from_raw_logs(
        cw.io.load_raw_logs_from_participant_folders(folders)
    )
    assert schedule["study_name"].unique().tolist() == ["Study1", "Study2"]
    assert schedule.groupby("registration")["sample_id"].apply(list).tolist() == [
        ["baseline", "rise", "noon"],
        ["tube-x", "tube-y", "tube-z"],
    ]


def test_decoded_study_manager_qr_configuration_is_accepted(tmp_path):
    root = cw.example_data.generate_synthetic_study_data(
        tmp_path / "qr_payload",
        validate=False,
        study_config=(
            "CARWATCH;N:QRExample;D:2;NP:1;SS:S1;T:0,30,15,15;A:;"
            "E:0;FD:1;FM:0;V:1.0.0"
        ),
    )
    folders = {path.name: path for path in (root / "logs").iterdir()}
    schedule = cw.logs.extract_registration_schedule_from_raw_logs(
        cw.io.load_raw_logs_from_participant_folders(folders)
    )
    assert schedule["participant"].unique().tolist() == ["VP_01"]
    assert schedule["study_name"].unique().tolist() == ["Study1"]
    assert schedule["day"].unique().tolist() == ["D1", "D2"]
