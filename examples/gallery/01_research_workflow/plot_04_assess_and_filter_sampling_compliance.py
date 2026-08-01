"""Summarize compliance and create analysis-ready Study Results.
=================================================================

Compliance is evaluated during conversion. Filtering creates a separate wide
results dataframe and preserves the original audit-ready Study Results.
"""

# %%
# Convert the study with compliance assessment, inspect the cohort summary, and
# create a separate analysis-ready copy that excludes non-compliant days.
from pathlib import Path
import tempfile

import matplotlib.pyplot as plt

import carwatch as cw


study_root = Path(tempfile.gettempdir()) / "carwatch-gallery" / "compliance"
cw.example_data.generate_synthetic_study_data(
    study_root,
    n_participants=4,
    non_compliant_sample_ratio=0.20,
    missing_awakening_time_ratio=0,
    missing_sampling_time_ratio=0,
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

print(cw.compliance.summarize_compliance(study_results))
analysis_results = cw.compliance.drop_non_compliant_samples(study_results)
fig, _ = cw.plotting.plot_compliance_overview(study_results)
plt.show()
