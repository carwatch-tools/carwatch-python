"""Resolve diary-backed conversion issues through a CSV report.
===============================================================

The first pass only proposes decisions. Reloading the issue report and
submitting it with the manual diary applies the accepted corrections while
preserving raw-log provenance.
"""

# %%
# The first pass creates an advisory issue report. Write it to CSV, reload the
# decisions, and submit them with the manual diary in a separate strict pass.
from pathlib import Path
import tempfile
import warnings

import carwatch as cw


study_root = Path(tempfile.gettempdir()) / "carwatch-gallery" / "csv-resolution"
cw.example_data.generate_synthetic_study_data(
    study_root,
    n_participants=3,
    non_compliant_sample_ratio=0.10,
    missing_awakening_time_ratio=0.05,
    missing_sampling_time_ratio=0.10,
    random_state=42,
    overwrite=True,
    validate=False,
)
participant_folders = {
    path.name: path for path in sorted((study_root / "logs").iterdir())
}
raw_logs = cw.io.load_raw_logs_from_participant_folders(participant_folders)

with warnings.catch_warnings():
    warnings.simplefilter("ignore", UserWarning)
    _, report = cw.logs.convert_raw_logs_to_study_manager_summary(
        raw_logs,
        errors="warn",
        create_report=True,
    )

issue_path = study_root / "conversion_issues.csv"
report["issues"].to_csv(issue_path)
decisions = cw.logs.load_conversion_issue_report(issue_path)
manual_diary = cw.io.load_manual_diary(study_root / "manual_diary.csv")
study_results = cw.logs.convert_raw_logs_to_study_manager_summary(
    raw_logs,
    issue_decisions=decisions,
    manual_diary=manual_diary,
    errors="raise",
)

print(report["summary"])
cw.logs.extract_day_summary_from_summary(study_results).head()
