"""Regenerate the README figures from deterministic synthetic data."""

from pathlib import Path
import tempfile

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd

import carwatch as cw


PACKAGE_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = PACKAGE_ROOT / "docs" / "images"

STUDY_CONFIG = {
    "study_name": "README example",
    "study_days": 4,
    "saliva_distances": [0, 30, 15, 15],
    "saliva_alarm_times": ["12:00", "17:00"],
}


def main() -> None:
    """Generate the four plots embedded in the README."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="carwatch-readme-") as tmp_dir:
        study_root = Path(tmp_dir) / "study"
        cw.example_data.generate_synthetic_study_data(
            study_root,
            study_config=STUDY_CONFIG,
            n_participants=40,
            non_compliant_sample_ratio=0.15,
            missing_awakening_time_ratio=0.01,
            missing_sampling_time_ratio=0.03,
            random_state=42,
            create_cortisol_data=True,
            overwrite=True,
            validate=False,
        )

        participant_folders = {
            path.name: path for path in sorted((study_root / "logs").iterdir())
        }
        raw_logs = cw.io.load_raw_logs_from_participant_folders(participant_folders)
        decisions = cw.logs.load_conversion_issue_report(
            study_root / "issue_decisions.csv"
        )
        manual_diary = cw.io.load_manual_diary(study_root / "manual_diary.csv")
        study_results = cw.logs.convert_raw_logs_to_study_manager_summary(
            raw_logs,
            errors="raise",
            issue_decisions=decisions,
            manual_diary=manual_diary,
        )

        cortisol = pd.read_csv(study_root / "cortisol.csv").set_index(
            ["participant", "day", "sample_position", "condition"]
        )
        merged_results = cw.merge.merge_saliva(
            study_results,
            cortisol,
            match_on="position",
        )

        timeline_participant, timeline_day = _select_timeline(study_results)
        figures = {
            "sampling_timeline": (
                cw.plotting.plot_sampling_timeline(
                    study_results,
                    participant=timeline_participant,
                    day=timeline_day,
                    figsize=(11, 6.5),
                )[0],
                (11, 6.5),
            ),
            "compliance_overview": (
                cw.plotting.plot_compliance_overview(
                    study_results,
                    figsize=(8, 5),
                )[0],
                (8, 5),
            ),
            "timing_deviation": (
                cw.plotting.plot_timing_deviation(
                    study_results,
                    figsize=(8, 5),
                )[0],
                (8, 5),
            ),
            "saliva_curve": (
                cw.plotting.plot_saliva_curve(
                    merged_results,
                    value="cortisol",
                    group_by="condition",
                    n_boot=1_000,
                    seed=42,
                    figsize=(9, 5.5),
                )[0],
                (9, 5.5),
            ),
        }

        for name, (fig, size) in figures.items():
            fig.set_size_inches(*size)
            path = OUTPUT_DIR / f"{name}.png"
            fig.savefig(path, dpi=160, facecolor="white")
            plt.close(fig)
            print(f"Wrote {path}")


def _select_timeline(study_results: pd.DataFrame) -> tuple[object, object]:
    """Select the same kind of informative participant-day as the R script."""
    samples = cw.logs.extract_sample_events_from_summary(study_results)
    candidates = (
        samples.assign(
            _non_compliant=samples["sample_compliant"].eq(False),  # noqa: E712
            _manual_time=samples["sampling_time_source"].eq("manual_diary"),
        )
        .groupby(["participant", "day"], sort=True)[["_non_compliant", "_manual_time"]]
        .any()
        .reset_index()
    )
    candidates["_score"] = 2 * candidates["_manual_time"].astype(int) + candidates[
        "_non_compliant"
    ].astype(int)
    selected = candidates.sort_values(
        ["_score", "participant", "day"],
        ascending=[False, True, True],
        kind="stable",
    ).iloc[0]
    return selected["participant"], selected["day"]


if __name__ == "__main__":
    main()
