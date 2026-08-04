# Sampling and laboratory availability cases

The two CSV files contain all four combinations of recorded CARWatch sampling
events and available laboratory values:

| Sample | Sampling event recorded | Laboratory value available |
|---|---:|---:|
| B1 | yes | yes |
| B2 | yes | no |
| B3 | no | yes |
| B4 | no | no |

Load and merge the files from a notebook started in the repository root:

```python
from pathlib import Path

import carwatch as cw

data_dir = Path("example_data")

summary = cw.io.load_study_manager_export(data_dir / "study_manager_summary.csv")
saliva = cw.io.load_saliva(data_dir / "saliva_samples.csv")
merged = cw.merge.merge_saliva(summary, saliva)
sample_events = cw.logs.extract_sample_events_from_summary(merged)
sample_events[
    [
        "sampling_time",
        "cortisol",
        "sampling_event_recorded",
        "lab_value_available",
    ]
]
```

The default `missing_carwatch_data="ignore"` policy retains B3's laboratory
value without inventing a sampling timestamp. Use the extracted sample view to
inspect that distinction:

```python
sample_events.loc[
    (slice(None), slice(None), "B3"),
    ["sampling_time", "cortisol", "sampling_event_recorded"],
]
```

Set `missing_carwatch_data="raise"` when a laboratory value without a recorded
CARWatch event should stop the merge instead. With these fixtures, that setting
raises a `MergeError` for B3.

`merge_saliva()` does not impute missing sampling times. Resolve them while
converting raw logs, using registration metadata, a manual diary, or the
converter's `sampling_schedule` fallback and an explicit conversion decision.
These example files contain an already-converted Study Manager export rather
than the raw events required for that workflow.
