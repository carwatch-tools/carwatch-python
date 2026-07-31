import zipfile

import pandas as pd
import pytest

import carwatch as cw


LOG_A = '1747282410799;local;spontaneous_awakening;{"id":0}\n'
LOG_B = '1747282435999;local;alarm_stop;{"id":1}\n'


def test_load_raw_logs_from_participant_folders_selects_verified_csvs(tmp_path):
    participant_folder = tmp_path / "01_WE31"
    first_copy = participant_folder / "a" / "carwatch_study_vp01_20250515.csv"
    second_copy = participant_folder / "b" / "carwatch_study_vp01_20250515.csv"
    matching = participant_folder / "b" / "carwatch_study_vp01_20250516.csv"
    daily = participant_folder / "carwatch_20250515.csv"
    foreign = participant_folder / "carwatch_study_vp02_20250515.csv"
    first_copy.parent.mkdir(parents=True)
    second_copy.parent.mkdir(parents=True)
    first_copy.write_text(LOG_A)
    second_copy.write_text(LOG_B)
    matching.write_text(LOG_B)
    daily.write_text(LOG_A)
    foreign.write_text(LOG_A)
    archive = participant_folder / "export.zip"
    with zipfile.ZipFile(archive, "w") as zipped:
        zipped.writestr("carwatch_study_vp01_20250517.csv", LOG_A)

    result, audit = cw.io.load_raw_logs_from_participant_folders(
        {"vp01": participant_folder},
        create_report=True,
    )

    assert len(result) == 2
    assert result.index.get_level_values("participant").unique().tolist() == ["vp01"]
    assert result["source_file"].tolist() == [
        "carwatch_study_vp01_20250515.csv",
        "carwatch_study_vp01_20250516.csv",
    ]
    assert audit.columns.tolist() == [
        "participant",
        "participant_folder",
        "source",
        "archive_member",
        "logical_source_file",
        "raw_event_count",
        "status",
        "reason",
    ]
    assert set(audit["reason"]) == {
        "selected_extracted_csv",
        "duplicate_logical_source",
        "missing_participant_identifier",
        "participant_mismatch",
        "zip_not_needed",
    }
    duplicate = audit.loc[audit["reason"].eq("duplicate_logical_source")].iloc[0]
    assert duplicate["source"].endswith("b/carwatch_study_vp01_20250515.csv")
    selected = audit.loc[audit["status"].eq("selected")]
    assert selected["raw_event_count"].tolist() == [1, 1]
    assert audit.loc[audit["status"].eq("excluded"), "raw_event_count"].isna().all()
    assert selected["raw_event_count"].sum() == len(result)
    assert audit["raw_event_count"].dtype == "Int64"


def test_load_raw_logs_from_participant_folders_uses_matching_zip_members(tmp_path):
    participant_folder = tmp_path / "participant"
    participant_folder.mkdir()
    archive = participant_folder / "combined.zip"
    with zipfile.ZipFile(archive, "w") as zipped:
        zipped.writestr("carwatch_study_vp01_20250515.csv", LOG_A)
        zipped.writestr("nested/carwatch_study_vp01_20250516.csv", LOG_B)
        zipped.writestr("carwatch_20250515.csv", LOG_A)
        zipped.writestr("carwatch_study_vp02_20250515.csv", LOG_A)
        zipped.writestr("__MACOSX/._carwatch_study_vp01_20250515.csv", LOG_A)

    result, audit = cw.io.load_raw_logs_from_participant_folders(
        {"vp01": participant_folder},
        create_report=True,
    )

    assert len(result) == 2
    assert result["source_file"].str.startswith("combined.zip!").all()
    selected = audit.loc[audit["status"].eq("selected")]
    assert selected["reason"].eq("selected_zip_fallback").all()
    assert selected["archive_member"].tolist() == [
        "carwatch_study_vp01_20250515.csv",
        "nested/carwatch_study_vp01_20250516.csv",
    ]
    assert set(audit.loc[audit["status"].eq("excluded"), "reason"]) == {
        "missing_participant_identifier",
        "participant_mismatch",
    }


def test_load_raw_logs_from_participant_folders_deduplicates_zip_members(tmp_path):
    participant_folder = tmp_path / "participant"
    participant_folder.mkdir()
    for archive_name in ["a.zip", "b.zip"]:
        with zipfile.ZipFile(participant_folder / archive_name, "w") as zipped:
            zipped.writestr("carwatch_study_vp01_20250515.csv", LOG_A)

    result, audit = cw.io.load_raw_logs_from_participant_folders(
        {"vp01": participant_folder},
        create_report=True,
    )

    assert len(result) == 1
    assert result["source_file"].iloc[0].startswith("a.zip!")
    assert audit["reason"].tolist().count("duplicate_logical_source") == 1


def test_load_raw_logs_from_participant_folders_preserves_dataframe_return(tmp_path):
    participant_folder = tmp_path / "participant"
    participant_folder.mkdir()
    (participant_folder / "carwatch_study_vp01_20250515.csv").write_text(LOG_A)

    result = cw.io.load_raw_logs_from_participant_folders({"vp01": participant_folder})

    assert isinstance(result, pd.DataFrame)


def test_load_raw_logs_from_participant_folders_audits_events_per_source(tmp_path):
    participant_folder = tmp_path / "participant"
    participant_folder.mkdir()
    (participant_folder / "carwatch_study_vp01_20250515.csv").write_text(
        LOG_A + LOG_B
    )
    (participant_folder / "carwatch_20250515.csv").write_text(LOG_A)

    result, audit = cw.io.load_raw_logs_from_participant_folders(
        {"vp01": participant_folder},
        create_report=True,
    )

    selected = audit.loc[audit["status"].eq("selected")].iloc[0]
    assert selected["raw_event_count"] == 2
    assert audit.loc[audit["status"].eq("excluded"), "raw_event_count"].isna().all()
    assert audit.loc[audit["status"].eq("selected"), "raw_event_count"].sum() == len(
        result
    )


def test_load_raw_logs_from_participant_folders_requires_matching_export(tmp_path):
    participant_folder = tmp_path / "participant"
    participant_folder.mkdir()
    (participant_folder / "carwatch_20250515.csv").write_text(LOG_A)

    with pytest.raises(FileNotFoundError, match="vp01"):
        cw.io.load_raw_logs_from_participant_folders({"vp01": participant_folder})


@pytest.mark.parametrize(
    "folders",
    [
        [],
        {"": "unused"},
        {"vp01": "missing"},
    ],
)
def test_load_raw_logs_from_participant_folders_validates_mapping(tmp_path, folders):
    if folders == []:
        value = folders
        error = TypeError
    elif "" in folders:
        value = {"": tmp_path}
        error = ValueError
    else:
        value = {"vp01": tmp_path / "missing"}
        error = FileNotFoundError

    with pytest.raises(error):
        cw.io.load_raw_logs_from_participant_folders(value)


def test_load_raw_logs_from_participant_folders_rejects_casefold_duplicates(
    tmp_path,
):
    with pytest.raises(ValueError, match="unique case-insensitively"):
        cw.io.load_raw_logs_from_participant_folders(
            {"vp01": tmp_path, "VP01": tmp_path}
        )
