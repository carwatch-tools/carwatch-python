"""Inspect expected, app-updated, and observed sampling times.
===============================================================

The timeline explains a participant-day at a glance. Colours encode timing
compliance; marker shapes show whether a time came from the app, manual diary,
or schedule fallback.
"""

# %%
# Select a participant-day with a non-compliant sample and inspect its observed
# timing against the protocol and app-updated targets.
from pathlib import Path
import tempfile

import matplotlib.pyplot as plt

import carwatch as cw


study_root = Path(tempfile.gettempdir()) / "carwatch-gallery" / "timeline"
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
samples = cw.logs.extract_sample_events_from_summary(study_results).reset_index()
selected = samples.loc[samples["sample_compliant"].eq(False)].iloc[0]

fig, _ = cw.plotting.plot_sampling_timeline(
    study_results,
    participant=selected["participant"],
    day=selected["day"],
    figsize=(10, 6),
)
plt.show()
