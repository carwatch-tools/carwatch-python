"""Generate deterministic CARWatch example studies for notebooks and tests.

The generated files are ordinary CARWatch exports: one participant-identifying
CSV per app day, a wide manual diary, and a ready-to-submit issue report. They
are created only at the caller-selected output path and are never packaged with
CARWatch.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
import shutil
from typing import Sequence
import warnings

import numpy as np
import pandas as pd

from carwatch import io, logs, merge, saliva

__all__ = ["generate_synthetic_studies"]

_TIMEZONE = "Europe/Berlin"


@dataclass(frozen=True)
class _Registration:
    """One registration configuration and its collection dates."""

    study_name: str
    study_days: int
    registration_date: str
    collection_dates: tuple[str, ...]


@dataclass(frozen=True)
class _SyntheticStudy:
    """Configuration for one generated example study."""

    directory_name: str
    filename_token: str
    description: str
    relative_intervals: tuple[int, ...]
    absolute_times: tuple[str, ...]
    registrations: tuple[_Registration, ...]
    seed: int

    @property
    def sample_count(self) -> int:
        return len(self.relative_intervals) + len(self.absolute_times)

    @property
    def canonical_day_count(self) -> int:
        return sum(registration.study_days for registration in self.registrations)


_STUDIES = (
    _SyntheticStudy(
        directory_name="car_4day_relative",
        filename_token="synthetic-car-4day",
        description="Four consecutive awakening-relative CAR days in one registration.",
        relative_intervals=(0, 30, 15, 15),
        absolute_times=(),
        registrations=(
            _Registration(
                study_name="Synthetic CAR four-day protocol",
                study_days=4,
                registration_date="2026-01-04",
                collection_dates=(
                    "2026-01-05",
                    "2026-01-06",
                    "2026-01-07",
                    "2026-01-08",
                ),
            ),
        ),
        seed=20260101,
    ),
    _SyntheticStudy(
        directory_name="diurnal_4day_mixed",
        filename_token="synthetic-diurnal-4day",
        description=(
            "Four consecutive diurnal-profile days with morning-relative and "
            "fixed-time samples."
        ),
        relative_intervals=(0, 15, 15, 15),
        absolute_times=("12:00", "17:00"),
        registrations=(
            _Registration(
                study_name="Synthetic diurnal four-day protocol",
                study_days=4,
                registration_date="2026-02-01",
                collection_dates=(
                    "2026-02-02",
                    "2026-02-03",
                    "2026-02-04",
                    "2026-02-05",
                ),
            ),
        ),
        seed=20260201,
    ),
    _SyntheticStudy(
        directory_name="car_2week_conditions",
        filename_token="synthetic-car-2week",
        description=(
            "Two two-day CAR registrations in separate weeks with "
            "cohort-consistent condition order."
        ),
        relative_intervals=(0, 30, 15, 15),
        absolute_times=(),
        registrations=(
            _Registration(
                study_name="Synthetic CAR condition: control",
                study_days=2,
                registration_date="2026-03-01",
                collection_dates=("2026-03-02", "2026-03-03"),
            ),
            _Registration(
                study_name="Synthetic CAR condition: challenge",
                study_days=2,
                registration_date="2026-03-08",
                collection_dates=("2026-03-09", "2026-03-10"),
            ),
        ),
        seed=20260301,
    ),
    _SyntheticStudy(
        directory_name="diurnal_4week_mixed",
        filename_token="synthetic-diurnal-4week",
        description="Four one-day diurnal registrations over four weeks.",
        relative_intervals=(0, 15, 15, 15),
        absolute_times=("12:00", "17:00"),
        registrations=(
            _Registration("Synthetic diurnal week 1", 1, "2026-04-05", ("2026-04-06",)),
            _Registration("Synthetic diurnal week 2", 1, "2026-04-12", ("2026-04-13",)),
            _Registration("Synthetic diurnal week 3", 1, "2026-04-19", ("2026-04-20",)),
            _Registration("Synthetic diurnal week 4", 1, "2026-04-26", ("2026-04-27",)),
        ),
        seed=20260401,
    ),
)


def generate_synthetic_studies(
    output_dir: str | Path,
    *,
    n_participants: int = 80,
    studies: Sequence[str] | None = None,
    create_cortisol_data: bool = False,
    overwrite: bool = False,
    validate: bool = True,
) -> dict[str, Path]:
    """Generate realistic CARWatch raw-log studies in a local directory.

    Four deterministic study designs are available: one four-day relative CAR
    registration, one four-day mixed relative/absolute diurnal registration,
    two two-day CAR registrations in separate weeks, and four one-day mixed
    diurnal registrations in separate weeks. By default each study contains
    80 participants named ``vp01`` through ``vp80``.

    Every study directory contains ``logs/<participant>`` folders with one
    valid CARWatch CSV per app day, including registration-only days,
    ``manual_diary.csv``, ``issue_decisions.csv``, and a local README. The
    data include exactly 90% compliant expected samples after second-pass
    diary patches. A small deterministic subset of missing scans and awakening
    events demonstrates the conversion report and manual-diary workflow.

    Parameters
    ----------
    output_dir
        Parent directory in which named study directories are created. Use an
        ignored local path such as ``"playground/data/synthetic_studies"``.
    n_participants
        Number of participants per generated study. The default is 80. Smaller
        values are useful in unit tests and continuous integration.
    studies
        Optional names selecting a subset of ``"car_4day_relative"``,
        ``"diurnal_4day_mixed"``, ``"car_2week_conditions"``, and
        ``"diurnal_4week_mixed"``. The default generates all four.
    create_cortisol_data
        Also create ``cortisol.csv`` with one positional cortisol measurement
        per participant, canonical day, and sample position. CAR studies have
        a realistic morning rise; mixed diurnal studies additionally decline
        from the morning peak through noon and 17:00. The file includes a
        day-level ``condition`` field and is ready for
        :func:`carwatch.merge.merge_saliva` with ``match_on="position"``.
    overwrite
        Replace an existing selected study directory. Existing unselected
        directories are never changed.
    validate
        Run the complete first- and second-pass conversion checks after
        generation. Disable only when data generation speed matters more than
        immediate integrity verification.

    Returns
    -------
    dict[str, pathlib.Path]
        Mapping from each generated study name to its directory.

    Raises
    ------
    ValueError
        If no participants or no valid study names are supplied.
    FileExistsError
        If a selected output directory exists and ``overwrite=False``.
    RuntimeError
        If generated files cannot be reconstructed, patched, or validated by
        the current CARWatch conversion workflow.

    Examples
    --------
    Create all default notebook datasets locally:

    >>> import carwatch as cw
    >>> paths = cw.example_data.generate_synthetic_studies(
    ...     "playground/data/synthetic_studies",
    ...     create_cortisol_data=True,
    ...     overwrite=True,
    ... )

    Generate a compact CI fixture:

    >>> paths = cw.example_data.generate_synthetic_studies(
    ...     tmp_path, n_participants=2, studies=["car_4day_relative"]
    ... )

    Notes
    -----
    Registered sample identifiers are opaque and shared within each
    registration across the cohort, allowing the converter to infer protocol
    order. Barcodes remain participant-specific. Identifiers are never parsed
    to determine day or sample position.

    """
    participants = _participants(n_participants)
    selected = _select_studies(studies)
    if not isinstance(create_cortisol_data, bool):
        raise TypeError("'create_cortisol_data' must be a boolean.")
    if not isinstance(overwrite, bool):
        raise TypeError("'overwrite' must be a boolean.")
    if not isinstance(validate, bool):
        raise TypeError("'validate' must be a boolean.")
    root = Path(output_dir)
    paths: dict[str, Path] = {}
    for study in selected:
        study_root = root / study.directory_name
        if study_root.exists():
            if not overwrite:
                raise FileExistsError(
                    "Synthetic study directory already exists; pass "
                    f"overwrite=True to replace it: {study_root}"
                )
            shutil.rmtree(study_root)
        _write_study(
            study,
            study_root,
            participants,
            create_cortisol_data=create_cortisol_data,
            validate=validate,
        )
        paths[study.directory_name] = study_root
    return paths


def _participants(n_participants: int) -> tuple[str, ...]:
    if isinstance(n_participants, bool) or not isinstance(n_participants, int):
        raise TypeError("'n_participants' must be an integer.")
    if n_participants < 1:
        raise ValueError("'n_participants' must be at least 1.")
    width = max(2, len(str(n_participants)))
    return tuple(f"vp{number:0{width}d}" for number in range(1, n_participants + 1))


def _select_studies(studies: Sequence[str] | None) -> tuple[_SyntheticStudy, ...]:
    available = {study.directory_name: study for study in _STUDIES}
    if studies is None:
        return _STUDIES
    if isinstance(studies, str):
        raise TypeError("'studies' must be a sequence of study names, not a string.")
    selected_names = list(studies)
    if not selected_names:
        raise ValueError("'studies' must contain at least one study name.")
    unknown = sorted(set(selected_names).difference(available))
    if unknown:
        raise ValueError(
            f"Unknown synthetic study names: {unknown}; available names are "
            f"{sorted(available)}."
        )
    if len(set(selected_names)) != len(selected_names):
        raise ValueError("'studies' must not contain duplicate names.")
    return tuple(available[name] for name in selected_names)


def _timestamp(value: str) -> pd.Timestamp:
    return pd.Timestamp(value, tz=_TIMEZONE)


def _event(value: pd.Timestamp, action: str, payload: dict[str, object]) -> str:
    milliseconds = int(value.timestamp() * 1_000)
    return f"{milliseconds};local;{action};{json.dumps(payload, separators=(',', ':'))}\n"


def _opaque_sample_id(study: _SyntheticStudy, registration: int, position: int) -> str:
    digest = hashlib.sha256(
        f"{study.directory_name}|{registration}|{position}".encode()
    ).hexdigest()[:10]
    return f"tube-{digest}"


def _barcode(participant: str, registration: int, position: int) -> str:
    return f"9{int(participant[2:]):02d}{registration:02d}{position:02d}"


def _metadata(
    study: _SyntheticStudy,
    registration: _Registration,
    registration_number: int,
) -> dict[str, object]:
    return {
        "study_name": registration.study_name,
        "study_days": registration.study_days,
        "saliva_ids": [
            _opaque_sample_id(study, registration_number, position)
            for position in range(1, study.sample_count + 1)
        ],
        "saliva_times": list(study.relative_intervals),
        "saliva_absolute_times": list(study.absolute_times),
        "check_duplicates": True,
        "has_evening_salivette": bool(study.absolute_times),
    }


def _non_compliant_keys(
    study: _SyntheticStudy, participants: Sequence[str]
) -> set[tuple[str, int, int, int]]:
    keys = [
        (participant, registration, registration_day, position)
        for participant in participants
        for registration, configuration in enumerate(study.registrations, start=1)
        for registration_day in range(1, configuration.study_days + 1)
        for position in range(1, study.sample_count + 1)
    ]
    rng = np.random.default_rng(study.seed + 10)
    selected = rng.choice(len(keys), size=round(len(keys) * 0.10), replace=False)
    return {keys[index] for index in selected}


def _missing_sample_keys(
    study: _SyntheticStudy, participants: Sequence[str]
) -> tuple[set[tuple[str, int, int, int]], set[tuple[str, int, int]]]:
    day_keys = [
        (participant, registration, registration_day)
        for participant in participants
        for registration, configuration in enumerate(study.registrations, start=1)
        for registration_day in range(1, configuration.study_days + 1)
    ]
    rng = np.random.default_rng(study.seed + 20)
    awakening_count = min(max(1, round(len(day_keys) * 0.01)), len(day_keys) - 1)
    awakening_days = {
        day_keys[index]
        for index in rng.choice(len(day_keys), size=awakening_count, replace=False)
    }
    remaining_days = [key for key in day_keys if key not in awakening_days]
    sample_day_count = min(
        max(1, round(len(day_keys) * 0.02)), len(remaining_days)
    )
    sample_days = {
        remaining_days[index]
        for index in rng.choice(len(remaining_days), size=sample_day_count, replace=False)
    }
    missing_samples = {(*key, 1) for key in awakening_days} | {
        (*key, int(rng.integers(1, study.sample_count + 1))) for key in sample_days
    }
    return missing_samples, awakening_days


def _deviation_minutes(
    *,
    rng: np.random.Generator,
    non_compliant: bool,
    absolute: bool,
    relative_interval: int | None = None,
    first_relative: bool = False,
) -> float:
    tolerance = 15.0 if absolute else 5.0
    if absolute:
        lower, upper = (
            (tolerance + 2, tolerance + 20)
            if non_compliant
            else (0, tolerance - 1.0)
        )
        magnitude = rng.uniform(lower, upper)
        return magnitude if rng.random() >= 0.5 else -magnitude
    if first_relative:
        return rng.uniform(tolerance + 2, tolerance + 20) if non_compliant else rng.uniform(0, tolerance - 1.0)
    if relative_interval is None:
        raise RuntimeError("Relative sample deviations require their interval.")
    lower, upper = (
        (tolerance + 2, min(tolerance + 20, relative_interval - 1.0))
        if non_compliant
        else (0, tolerance - 1.0)
    )
    magnitude = rng.uniform(lower, upper)
    return magnitude if rng.random() >= 0.5 else -magnitude


def _daily_times(
    study: _SyntheticStudy,
    *,
    date: str,
    participant: str,
    registration: int,
    registration_day: int,
    non_compliant: set[tuple[str, int, int, int]],
    rng: np.random.Generator,
) -> tuple[pd.Timestamp, list[pd.Timestamp]]:
    awakening = _timestamp(date) + pd.Timedelta(
        minutes=int(rng.integers(330, 510)), seconds=int(rng.integers(0, 60))
    )
    sample_times: list[pd.Timestamp] = []
    previous = awakening
    for position, interval in enumerate(study.relative_intervals, start=1):
        target = previous + pd.Timedelta(minutes=interval)
        actual = target + pd.Timedelta(
            minutes=_deviation_minutes(
                rng=rng,
                non_compliant=(participant, registration, registration_day, position)
                in non_compliant,
                absolute=False,
                relative_interval=interval,
                first_relative=position == 1,
            )
        )
        sample_times.append(actual)
        previous = actual
    for absolute_index, clock_time in enumerate(study.absolute_times, start=1):
        position = len(study.relative_intervals) + absolute_index
        target = _timestamp(f"{date} {clock_time}")
        actual = target + pd.Timedelta(
            minutes=_deviation_minutes(
                rng=rng,
                non_compliant=(participant, registration, registration_day, position)
                in non_compliant,
                absolute=True,
            )
        )
        sample_times.append(actual)
    return awakening, sample_times


def _write_study(
    study: _SyntheticStudy,
    study_root: Path,
    participants: Sequence[str],
    *,
    create_cortisol_data: bool,
    validate: bool,
) -> None:
    logs_root = study_root / "logs"
    logs_root.mkdir(parents=True)
    rng = np.random.default_rng(study.seed)
    non_compliant = _non_compliant_keys(study, participants)
    missing_samples, missing_awakenings = _missing_sample_keys(study, participants)
    diary_rows: list[dict[str, str]] = []

    for participant in participants:
        participant_root = logs_root / participant
        participant_root.mkdir()
        canonical_day = 0
        for registration_number, configuration in enumerate(study.registrations, start=1):
            metadata_timestamp = _timestamp(f"{configuration.registration_date} 18:00")
            metadata_file = participant_root / _source_filename(
                study, participant, metadata_timestamp
            )
            metadata_file.write_text(
                _event(
                    metadata_timestamp,
                    "study_metadata",
                    _metadata(study, configuration, registration_number),
                ),
                encoding="utf-8",
            )
            sample_ids = _metadata(study, configuration, registration_number)["saliva_ids"]
            assert isinstance(sample_ids, list)
            for registration_day, collection_date in enumerate(
                configuration.collection_dates, start=1
            ):
                canonical_day += 1
                awakening, sample_times = _daily_times(
                    study,
                    date=collection_date,
                    participant=participant,
                    registration=registration_number,
                    registration_day=registration_day,
                    non_compliant=non_compliant,
                    rng=rng,
                )
                events: list[tuple[pd.Timestamp, str, dict[str, object]]] = []
                day_key = (participant, registration_number, registration_day)
                if day_key not in missing_awakenings:
                    action = "alarm_stop" if rng.random() < 0.35 else "spontaneous_awakening"
                    events.append((awakening, action, {"id": -1}))
                for position, (sample_id, sampling_time) in enumerate(
                    zip(sample_ids, sample_times, strict=True), start=1
                ):
                    if (*day_key, position) in missing_samples:
                        continue
                    events.append(
                        (
                            sampling_time,
                            "barcode_scanned",
                            {
                                "id": position - 1,
                                "saliva_id": position,
                                "barcode_value": _barcode(
                                    participant, registration_number, position
                                ),
                                "day_scanned": registration_day,
                                "day_expected": registration_day,
                                "sample_scanned": sample_id,
                                "sample_expected": sample_id,
                            },
                        )
                    )
                source_file = participant_root / _source_filename(
                    study, participant, _timestamp(collection_date)
                )
                source_file.write_text(
                    "".join(
                        _event(timestamp, action, payload)
                        for timestamp, action, payload in sorted(
                            events, key=lambda row: row[0]
                        )
                    ),
                    encoding="utf-8",
                )
                diary_rows.append(
                    {
                        "participant": participant,
                        "day": f"D{canonical_day}",
                        "date": collection_date,
                        "awakening_time": awakening.strftime("%H:%M"),
                        **{
                            f"sampling_time_{position}": sampling_time.strftime(
                                "%H:%M"
                            )
                            for position, sampling_time in enumerate(
                                sample_times, start=1
                            )
                        },
                    }
                )

    pd.DataFrame(diary_rows).sort_values(["participant", "day"]).to_csv(
        study_root / "manual_diary.csv", index=False
    )
    if create_cortisol_data:
        _write_cortisol_data(study, study_root, participants)
    _write_readme(study, study_root, create_cortisol_data=create_cortisol_data)
    _write_issue_decisions(
        study,
        study_root,
        participants,
        non_compliant,
        missing_samples,
        create_cortisol_data=create_cortisol_data,
        validate=validate,
    )


def _source_filename(
    study: _SyntheticStudy, participant: str, timestamp: pd.Timestamp
) -> str:
    return f"carwatch_{study.filename_token}_{participant}_{timestamp:%Y%m%d}.csv"


def _write_cortisol_data(
    study: _SyntheticStudy,
    study_root: Path,
    participants: Sequence[str],
) -> None:
    """Write positional cortisol values with CAR or diurnal rhythms."""
    rng = np.random.default_rng(study.seed + 30)
    rows: list[dict[str, object]] = []
    participant_baselines = {
        participant: float(rng.lognormal(mean=np.log(12.0), sigma=0.28))
        for participant in participants
    }
    canonical_day = 0
    for registration_number, registration in enumerate(study.registrations, start=1):
        condition = _condition(study, registration_number)
        for _ in registration.collection_dates:
            canonical_day += 1
            daily_multiplier = float(rng.lognormal(mean=0, sigma=0.14))
            profile = _cortisol_profile(study)
            for participant in participants:
                for position, multiplier in enumerate(profile, start=1):
                    condition_multiplier = (
                        1.12
                        if study.directory_name == "car_2week_conditions"
                        and condition == "challenge"
                        else 1.0
                    )
                    value = (
                        participant_baselines[participant]
                        * daily_multiplier
                        * multiplier
                        * condition_multiplier
                        * float(rng.lognormal(mean=0, sigma=0.11))
                    )
                    rows.append(
                        {
                            "participant": participant,
                            "day": f"D{canonical_day}",
                            "sample_position": position,
                            "cortisol": round(max(value, 0.2), 3),
                            "condition": condition,
                        }
                    )
    pd.DataFrame(rows).to_csv(study_root / "cortisol.csv", index=False)


def _cortisol_profile(study: _SyntheticStudy) -> tuple[float, ...]:
    if study.absolute_times:
        return (1.0, 1.40, 1.72, 1.55, 0.72, 0.38)
    return (1.0, 1.62, 1.78, 1.42)


def _condition(study: _SyntheticStudy, registration: int) -> str:
    if study.directory_name == "car_2week_conditions":
        return ("control", "challenge")[registration - 1]
    if study.directory_name == "diurnal_4week_mixed":
        return f"week_{registration}"
    return "diurnal" if study.absolute_times else "car"


def _write_readme(
    study: _SyntheticStudy,
    study_root: Path,
    *,
    create_cortisol_data: bool,
) -> None:
    schedule = [*study.relative_intervals, *study.absolute_times]
    readme = f"""# {study.directory_name}

{study.description}

- Participants: `vp01` to `vp80` by default
- Canonical collection days: `{study.canonical_day_count}` per participant
- Schedule: `{schedule}` (`int` values are relative intervals in minutes; strings are fixed local clock times)
- Compliance: exactly 90% of expected samples are compliant after diary patches
- Intentional first-pass issues: a small deterministic subset of missing barcode scans, including some days with a missing awakening event

Each `logs/<participant>` folder contains one participant-identifying CARWatch CSV per app day. Registration-only files contain `study_metadata` and no samples.

```python
from pathlib import Path
import pandas as pd
import carwatch as cw

root = Path("{study_root}")
folders = {{path.name: path for path in (root / "logs").iterdir()}}
raw_logs, source_audit = cw.io.load_raw_logs_from_participant_folders(
    folders, create_report=True
)
initial, report = cw.logs.convert_raw_logs_to_study_manager_summary(
    raw_logs, errors="warn", create_report=True
)
decisions = cw.logs.load_conversion_issue_report(root / "issue_decisions.csv")
diary = cw.io.load_manual_diary(root / "manual_diary.csv")
study_results = cw.logs.convert_raw_logs_to_study_manager_summary(
    raw_logs,
    errors="raise",
    issue_decisions=decisions,
    manual_diary=diary,
)
```

`issue_decisions.csv` is the generated first-pass issue report. Its `accept` decisions intentionally apply the documented manual-diary patches when submitted in the second conversion pass.
"""
    if create_cortisol_data:
        readme += """

`cortisol.csv` uses the positional laboratory format `participant`, `day`,
`sample_position`, `cortisol`, and `condition`:

```python
cortisol = pd.read_csv(root / "cortisol.csv").set_index(
    ["participant", "day", "sample_position", "condition"]
)
merged_results = cw.merge.merge_saliva(
    study_results, cortisol, match_on="position"
)
```
"""
    (study_root / "README.md").write_text(readme, encoding="utf-8")


def _write_issue_decisions(
    study: _SyntheticStudy,
    study_root: Path,
    participants: Sequence[str],
    non_compliant: set[tuple[str, int, int, int]],
    missing_samples: set[tuple[str, int, int, int]],
    *,
    create_cortisol_data: bool,
    validate: bool,
) -> None:
    folders = {participant: study_root / "logs" / participant for participant in participants}
    raw_logs, source_audit = io.load_raw_logs_from_participant_folders(
        folders, create_report=True
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        _, report = logs.convert_raw_logs_to_study_manager_summary(
            raw_logs, errors="warn", create_report=True
        )
    report["issues"].to_csv(study_root / "issue_decisions.csv")
    if not validate:
        return

    selected = source_audit.loc[source_audit["status"].eq("selected")]
    expected_source_count = len(participants) * (
        study.canonical_day_count + len(study.registrations)
    )
    if len(selected) != expected_source_count:
        raise RuntimeError(
            f"Expected {expected_source_count} selected daily files, found {len(selected)}."
        )
    issues = report["issues"]
    allowed_codes = {"missing_awakening_time", "missing_scheduled_sample_event"}
    found_codes = set(issues.index.get_level_values("code"))
    if not found_codes.issubset(allowed_codes):
        raise RuntimeError(f"Unexpected first-pass issue codes: {found_codes}.")
    if "missing_scheduled_sample_event" not in found_codes:
        raise RuntimeError("Synthetic study contains no patchable missing samples.")
    final, final_report = logs.convert_raw_logs_to_study_manager_summary(
        raw_logs,
        errors="raise",
        create_report=True,
        issue_decisions=logs.load_conversion_issue_report(
            study_root / "issue_decisions.csv"
        ),
        manual_diary=io.load_manual_diary(study_root / "manual_diary.csv"),
    )
    if final_report["issues"]["resolution_status"].eq("unresolved").any():
        raise RuntimeError("Final conversion still contains unresolved issues.")
    samples = logs.extract_sample_events_from_summary(final)
    expected_samples = len(participants) * study.canonical_day_count * study.sample_count
    if len(samples) != expected_samples or samples["sampling_time"].isna().any():
        raise RuntimeError("Final conversion does not contain every expected sample.")
    actual_non_compliant = samples["sample_compliant"].eq(False).sum()
    if actual_non_compliant != len(non_compliant):
        raise RuntimeError(
            "Final non-compliance count differs from the deterministic target: "
            f"expected {len(non_compliant)}, found {actual_non_compliant}."
        )
    source_values = set(samples["sampling_time_source"].dropna())
    if not source_values.issubset({"app", "manual_diary"}):
        raise RuntimeError(f"Unexpected sampling-time sources: {source_values}.")
    if samples["sampling_time_source"].eq("manual_diary").sum() != len(
        missing_samples
    ):
        raise RuntimeError("Manual diary patch count does not match missing raw samples.")
    if create_cortisol_data:
        cortisol = pd.read_csv(study_root / "cortisol.csv").set_index(
            ["participant", "day", "sample_position", "condition"]
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", pd.errors.PerformanceWarning)
            merged = merge.merge_saliva(final, cortisol, match_on="position")
        merged_samples = logs.extract_sample_events_from_summary(merged)
        if merged_samples["cortisol"].isna().any():
            raise RuntimeError("Generated cortisol values did not merge completely.")
        features = saliva.compute_features_from_carwatch(merged, saliva_type="cortisol")
        if features.empty:
            raise RuntimeError("Generated cortisol data did not produce features.")
