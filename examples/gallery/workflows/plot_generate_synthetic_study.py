"""Generate a reproducible CARWatch training study.
====================================================

Create local raw logs, a wide manual diary, an editable issue report, and
positional cortisol measurements. This is useful for training, notebook
prototyping, and reproducible tests without sharing participant data.
"""

# %%
from pathlib import Path
import tempfile

import carwatch as cw


study_root = Path(tempfile.gettempdir()) / "carwatch-gallery" / "generated-study"
study_root = cw.example_data.generate_synthetic_study_data(
    study_root,
    n_participants=3,
    non_compliant_sample_ratio=0.10,
    missing_awakening_time_ratio=0.05,
    missing_sampling_time_ratio=0.10,
    create_cortisol_data=True,
    random_state=42,
    overwrite=True,
    validate=False,
)

print(study_root)
print(sorted(path.name for path in study_root.iterdir()))
