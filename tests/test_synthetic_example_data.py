import warnings

import carwatch as cw
import pandas as pd


def test_generate_synthetic_study_is_loadable_and_patchable(tmp_path):
    paths = cw.example_data.generate_synthetic_studies(
        tmp_path,
        n_participants=2,
        studies=["diurnal_4day_mixed"],
        create_cortisol_data=True,
    )

    root = paths["diurnal_4day_mixed"]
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
    paths = cw.example_data.generate_synthetic_studies(
        tmp_path,
        n_participants=1,
        studies=["car_4day_relative"],
        create_cortisol_data=True,
        validate=False,
    )

    cortisol = pd.read_csv(paths["car_4day_relative"] / "cortisol.csv")
    mean_profile = cortisol.groupby("sample_position", sort=True)["cortisol"].mean()
    assert mean_profile.loc[3] > mean_profile.loc[2] > mean_profile.loc[1]
    assert mean_profile.loc[4] < mean_profile.loc[3]


def test_generate_synthetic_studies_requires_explicit_overwrite(tmp_path):
    cw.example_data.generate_synthetic_studies(
        tmp_path,
        n_participants=1,
        studies=["car_4day_relative"],
    )

    try:
        cw.example_data.generate_synthetic_studies(
            tmp_path,
            n_participants=1,
            studies=["car_4day_relative"],
        )
    except FileExistsError:
        pass
    else:
        raise AssertionError("Existing generated data must require overwrite=True.")
