"""Load participant folders and inspect their source audit.
==========================================================

The participant-folder loader selects compatible CSV and ZIP sources and
records every selection or exclusion. The source audit is the first check
before reconstructing the study.
"""

# %%
# Create a small local example study, then load its participant folders. The
# source audit reports which files were selected and why.
from pathlib import Path
import tempfile

import carwatch as cw


study_root = Path(tempfile.gettempdir()) / "carwatch-gallery" / "raw-log-audit"
cw.example_data.generate_synthetic_study_data(
    study_root,
    n_participants=3,
    non_compliant_sample_ratio=0,
    missing_awakening_time_ratio=0,
    missing_sampling_time_ratio=0,
    random_state=42,
    overwrite=True,
    validate=False,
)
participant_folders = {
    path.name: path for path in sorted((study_root / "logs").iterdir())
}
raw_logs, source_audit = cw.io.load_raw_logs_from_participant_folders(
    participant_folders,
    create_report=True,
)

print(cw.io.summarize_source_audit(source_audit))
source_audit.head()
