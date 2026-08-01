"""Calculate cortisol features using actual CARWatch sampling times.
=====================================================================

The CARWatch feature adapter uses registered sample positions and recorded
``time_min`` values. AUC and slopes remain missing for incomplete or
non-increasing time series instead of using nominal sample times.
"""

# %%
# Merge cortisol measurements, then calculate response features from actual
# collection times rather than nominal protocol positions.
from pathlib import Path
import tempfile

import pandas as pd

import carwatch as cw


study_root = Path(tempfile.gettempdir()) / "carwatch-gallery" / "cortisol-features"
cw.example_data.generate_synthetic_study_data(
    study_root,
    n_participants=4,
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
study_results = cw.logs.convert_raw_logs_to_study_manager_summary(
    cw.io.load_raw_logs_from_participant_folders(participant_folders)
)
saliva = pd.read_csv(study_root / "cortisol.csv").set_index(
    ["participant", "day", "sample_position", "condition"]
)
merged_results = cw.merge.merge_saliva(study_results, saliva, match_on="position")
features = cw.saliva.compute_features_from_carwatch(
    merged_results,
    saliva_type="cortisol",
)

features.head()
