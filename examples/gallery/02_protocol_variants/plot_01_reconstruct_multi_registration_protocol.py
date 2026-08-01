"""Specify a manifest for a multi-registration protocol.
=======================================================

One registration can contribute several study days. Here, two two-day
registrations represent conditions separated by one week. The ordered manifest
fixes their canonical order explicitly and would retain its position if one
registration were missing from a participant's logs.
"""

# %%
# Define two registration configurations and an explicit protocol manifest so
# their canonical order remains known even if one registration is absent.
from pathlib import Path
import tempfile

import carwatch as cw


control_ids = ["control-1", "control-2", "control-3", "control-4"]
challenge_ids = ["challenge-1", "challenge-2", "challenge-3", "challenge-4"]
study_config = {
    "saliva_distances": [0, 30, 15, 15],
    "registrations": [
        {
            "study_name": "Control",
            "study_days": 2,
            "registration_date": "2026-03-01",
            "saliva_ids": control_ids,
            "condition": "control",
        },
        {
            "study_name": "Challenge",
            "study_days": 2,
            "registration_date": "2026-03-08",
            "saliva_ids": challenge_ids,
            "condition": "challenge",
        },
    ],
}
study_root = Path(tempfile.gettempdir()) / "carwatch-gallery" / "multi-registration"
cw.example_data.generate_synthetic_study_data(
    study_root,
    study_config=study_config,
    n_participants=3,
    non_compliant_sample_ratio=0.10,
    missing_awakening_time_ratio=0,
    missing_sampling_time_ratio=0,
    random_state=42,
    overwrite=True,
    validate=False,
)
participant_folders = {
    path.name: path for path in sorted((study_root / "logs").iterdir())
}
raw_logs = cw.io.load_raw_logs_from_participant_folders(participant_folders)
protocol_manifest = [
    {
        "study_name": "Control",
        "study_days": 2,
        "saliva_ids": control_ids,
        "saliva_times": [0, 30, 15, 15],
        "saliva_absolute_times": [],
        "check_duplicates": False,
        "has_evening_salivette": False,
    },
    {
        "study_name": "Challenge",
        "study_days": 2,
        "saliva_ids": challenge_ids,
        "saliva_times": [0, 30, 15, 15],
        "saliva_absolute_times": [],
        "check_duplicates": False,
        "has_evening_salivette": False,
    },
]
study_results = cw.logs.convert_raw_logs_to_study_manager_summary(
    raw_logs,
    protocol_manifest=protocol_manifest,
)

print(cw.logs.summarize_protocol(raw_logs, protocol_manifest=protocol_manifest))
cw.logs.extract_day_summary_from_summary(study_results).head()
