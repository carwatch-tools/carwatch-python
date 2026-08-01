"""Resolve conversion issues interactively in Jupyter.
=======================================================

The optional editor is an alternative to CSV export. Select an issue, choose a
valid decision, then use **Refresh remaining issues** to apply current
upstream decisions and reveal only remaining work.
"""

# %%
# Build the same first-pass issue queue and create its optional Jupyter editor.
# Display the returned widget in a notebook to edit and refresh decisions.
from pathlib import Path
import tempfile
import warnings

import carwatch as cw


study_root = Path(tempfile.gettempdir()) / "carwatch-gallery" / "interactive-resolution"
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

editor = cw.logs.interactive_conversion_issue_report(
    raw_logs,
    report["issues"],
    manual_diary=cw.io.load_manual_diary(study_root / "manual_diary.csv"),
)
print("In Jupyter, display(editor.widget) to edit and refresh the issue queue.")
editor.widget
