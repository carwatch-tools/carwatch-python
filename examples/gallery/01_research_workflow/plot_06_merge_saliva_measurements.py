"""Merge positional cortisol measurements with Study Results.
=============================================================

Laboratory data often identify a canonical day and sampling position rather
than the physical tube. Positional matching resolves each position through the
registration schedule and remains valid when tube IDs are reused.
"""

# %%
# Load position-indexed laboratory values and resolve each position through the
# registration-aware Study Results before inspecting the merged sample fields.
from pathlib import Path
import tempfile

import pandas as pd

import carwatch as cw


study_root = Path(tempfile.gettempdir()) / "carwatch-gallery" / "cortisol-merge"
cw.example_data.generate_synthetic_study_data(
    study_root,
    n_participants=3,
    non_compliant_sample_ratio=0.10,
    missing_awakening_time_ratio=0,
    missing_sampling_time_ratio=0,
    create_cortisol_data=True,
    random_state=42,
    overwrite=True,
    validate=False,
)
participant_folders = {
    path.name: path for path in sorted((study_root / "logs").iterdir())
}
raw_logs = cw.io.load_raw_logs_from_participant_folders(participant_folders)
study_results = cw.logs.convert_raw_logs_to_study_manager_summary(raw_logs)
saliva = pd.read_csv(study_root / "cortisol.csv").set_index(
    ["participant", "day", "sample_position", "condition"]
)
merged_results = cw.merge.merge_saliva(
    study_results,
    saliva,
    match_on="position",
    correct_swaps=True,
)

cw.logs.extract_sample_events_from_summary(merged_results)[
    ["cortisol", "lab_value_available", "mismatch_corrected"]
].head()
