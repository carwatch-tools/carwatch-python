"""Generate deterministic CARWatch example studies for notebooks and tests.

The generated files are ordinary CARWatch exports: one participant-identifying
CSV per app day, a wide manual diary, and a ready-to-submit issue report. They
are created only at the caller-selected output path and are never packaged with
CARWatch.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, replace
from pathlib import Path
import shutil
from typing import Any, Mapping, Sequence
import warnings

import numpy as np
import pandas as pd

from carwatch import io, logs, merge, saliva

__all__ = ["generate_synthetic_study_data"]

_TIMEZONE = "Europe/Berlin"


@dataclass(frozen=True)
class _Registration:
    """One registration configuration and its collection dates."""

    study_name: str
    study_days: int
    registration_date: str
    collection_dates: tuple[str, ...]
    saliva_ids: tuple[str, ...] | None = None
    condition: str | None = None


@dataclass(frozen=True)
class _SyntheticStudy:
    """Configuration for one generated example study."""

    study_name: str
    filename_token: str
    description: str
    participant_prefix: str
    sample_prefix: str
    start_sample_from_zero: bool
    relative_intervals: tuple[int, ...]
    absolute_times: tuple[str, ...]
    has_evening_sample: bool
    check_duplicates: bool
    enable_manual_scan: bool
    registrations: tuple[_Registration, ...]
    non_compliant_sample_count: int
    missing_awakening_time_count: int
    missing_sampling_time_count: int
    random_state: int

    @property
    def sample_count(self) -> int:
        return len(self.relative_intervals) + len(self.absolute_times)

    @property
    def canonical_day_count(self) -> int:
        return sum(registration.study_days for registration in self.registrations)


def generate_synthetic_study_data(
    output_dir: str | Path,
    *,
    study_config: Mapping[str, Any] | str | None = None,
    n_participants: int | None = None,
    non_compliant_sample_ratio: float = 0.10,
    missing_awakening_time_ratio: float = 0.01,
    missing_sampling_time_ratio: float = 0.02,
    random_state: int | None = 42,
    create_cortisol_data: bool = False,
    overwrite: bool = False,
    validate: bool = True,
) -> Path:
    """Generate one deterministic CARWatch study in a local directory.

    ``study_config`` mirrors the configuration encoded by Study Manager QR
    codes. It describes one protocol, which can contain one or more
    registrations. A registration is the configuration recorded when the app
    is set up; it is not itself a study day. Generated participants are named
    ``VP_01`` through ``VP_80`` by default, tubes ``S1``, ``S2``, and so on,
    canonical conversion days ``D1``, ``D2``, and so on, and registrations
    ``Study1``, ``Study2``, and so on.

    The output directory contains ``logs/<participant>`` folders with one
    valid CARWatch CSV per app day, including registration-only days,
    ``manual_diary.csv``, ``issue_decisions.csv``, and a local README. The
    data include configurable non-compliant samples and missing scans or
    awakening events, demonstrating the conversion report and manual-diary
    workflow.

    Parameters
    ----------
    output_dir
        Directory for this generated study. Use an ignored local path such as
        ``"playground/data/example_studies/car_4day_relative"``.
    study_config
        Optional Study Manager-style configuration dictionary, or a decoded QR
        payload beginning with ``"CARWATCH;"``. Snake-case keys and the
        corresponding Study Manager camelCase/QR aliases are accepted:

        ``study_name`` (``studyName``/``N``), ``study_days`` (``numDays``/``D``),
        ``num_participants`` (``numParticipants``/``NP``),
        ``participant_prefix`` (``participantPrefix``), ``sample_prefix``,
        ``start_sample_from_zero`` (``startSampleFromZero``/``SS``),
        ``saliva_distances`` (``salivaDistances``/``saliva_times``/``T``),
        ``saliva_alarm_times`` (``salivaAlarmTimes``/``saliva_absolute_times``/``A``),
        ``has_evening_sample`` (``hasEveningSample``/``E``),
        ``check_duplicates`` (``checkDuplicates``/``FD``), and
        ``enable_manual_scan`` (``enableManualScan``/``FM``).

        ``registrations`` optionally supplies a list of dictionaries with
        ``study_name``, ``study_days``, ``registration_date``, optional
        ``collection_dates``, optional ordered ``saliva_ids``, and optional
        ``condition``. Missing dates are generated as consecutive dates after
        ``registration_date``. When registrations are omitted, one ``Study1``
        registration is generated. Explicit ``saliva_ids`` remain opaque;
        their text is never interpreted structurally.

        The default is a four-day CAR study with ``[0, 30, 15, 15]`` minute
        intervals. The values correspond to QR-code configuration fields, not
        to raw event field names.
    n_participants
        Number of participants. Overrides ``num_participants`` in
        ``study_config``. If neither is supplied, the default is 80. Smaller
        values are useful in unit tests and continuous integration.
    non_compliant_sample_ratio
        Proportion of all expected samples with deliberately non-compliant
        timing. ``0.10`` produces approximately 10% non-compliant samples.
    missing_awakening_time_ratio
        Proportion of all participant-days with no raw awakening event. Each
        selected day also has its first relative scan omitted, so the
        conversion report contains a patchable awakening-time issue.
    missing_sampling_time_ratio
        Proportion of all expected samples with no raw barcode scan. This is
        the total missing-scan proportion, including scans omitted for missing
        awakening-time issues. It must therefore be large enough to cover
        ``missing_awakening_time_ratio`` for the configured sample schedule.
        Set any ratio to ``0`` to exclude that synthetic anomaly type. Counts
        are deterministically rounded to the nearest whole event.
    random_state
        Seed for all generated timings, event omissions, barcodes, and cortisol
        values. The default keeps generated data fully reproducible. Pass
        ``None`` to draw a new random seed for each generation.
    create_cortisol_data
        Also create ``cortisol.csv`` with one positional cortisol measurement
        per participant, canonical day, and sample position. CAR studies have
        a realistic morning rise; mixed diurnal studies additionally decline
        from the morning peak through noon and 17:00. The file includes a
        day-level ``condition`` field and is ready for
        :func:`carwatch.merge.merge_saliva` with ``match_on="position"``.
    overwrite
        Replace ``output_dir`` when it already exists.
    validate
        Run the complete first- and second-pass conversion checks after
        generation. Disable only when data generation speed matters more than
        immediate integrity verification.

    Returns
    -------
    pathlib.Path
        The generated study directory.

    Raises
    ------
    ValueError
        If the participant count or study configuration is invalid.
    FileExistsError
        If a selected output directory exists and ``overwrite=False``.
    RuntimeError
        If generated files cannot be reconstructed, patched, or validated by
        the current CARWatch conversion workflow.

    Examples
    --------
    Create a four-day CAR study:

    >>> import carwatch as cw
    >>> root = cw.example_data.generate_synthetic_study_data(
    ...     "playground/data/example_studies/car_4day_relative",
    ...     create_cortisol_data=True,
    ...     overwrite=True,
    ... )

    Create two two-day registrations with a condition label:

    >>> root = cw.example_data.generate_synthetic_study_data(
    ...     "playground/data/example_studies/two_weeks",
    ...     n_participants=2,
    ...     study_config={
    ...         "saliva_distances": [0, 30, 15, 15],
    ...         "registrations": [
    ...             {"study_name": "Study1", "study_days": 2,
    ...              "registration_date": "2026-03-01", "condition": "control"},
    ...             {"study_name": "Study2", "study_days": 2,
    ...              "registration_date": "2026-03-08", "condition": "challenge"},
    ...         ],
    ...     },
    ... )

    Notes
    -----
    Registered sample identifiers are opaque and shared within each
    registration across the cohort, allowing the converter to infer protocol
    order. Barcodes remain participant-specific. Identifiers are never parsed
    to determine day or sample position.

    """
    study, participant_count = _parse_study_config(study_config, n_participants)
    study = _with_synthetic_event_counts(
        study,
        participant_count=participant_count,
        non_compliant_sample_ratio=non_compliant_sample_ratio,
        missing_awakening_time_ratio=missing_awakening_time_ratio,
        missing_sampling_time_ratio=missing_sampling_time_ratio,
    )
    study = replace(study, random_state=_resolve_random_state(random_state))
    participants = _participants(participant_count, prefix=study.participant_prefix)
    if not isinstance(create_cortisol_data, bool):
        raise TypeError("'create_cortisol_data' must be a boolean.")
    if not isinstance(overwrite, bool):
        raise TypeError("'overwrite' must be a boolean.")
    if not isinstance(validate, bool):
        raise TypeError("'validate' must be a boolean.")
    study_root = Path(output_dir)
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
    return study_root


def _participants(n_participants: int, *, prefix: str) -> tuple[str, ...]:
    if isinstance(n_participants, bool) or not isinstance(n_participants, int):
        raise TypeError("'n_participants' must be an integer.")
    if n_participants < 1:
        raise ValueError("'n_participants' must be at least 1.")
    if not isinstance(prefix, str) or not prefix:
        raise ValueError("'participant_prefix' must be a non-empty string.")
    width = max(2, len(str(n_participants)))
    return tuple(
        f"{prefix}{number:0{width}d}" for number in range(1, n_participants + 1)
    )


def _config_value(
    config: Mapping[str, Any],
    *names: str,
    default: Any = None,
) -> Any:
    """Return one configuration value while rejecting ambiguous aliases."""
    supplied = [(name, config[name]) for name in names if name in config]
    if not supplied:
        return default
    values = {repr(value) for _, value in supplied}
    if len(values) != 1:
        raise ValueError(
            "Conflicting study configuration aliases: "
            + ", ".join(f"{name}={value!r}" for name, value in supplied)
            + "."
        )
    return supplied[0][1]


def _parse_study_config(
    study_config: Mapping[str, Any] | str | None,
    n_participants: int | None,
) -> tuple[_SyntheticStudy, int]:
    """Normalize the public Study Manager-style configuration."""
    if study_config is None:
        config: Mapping[str, Any] = {}
    elif isinstance(study_config, Mapping):
        config = study_config
    elif isinstance(study_config, str):
        config = _decode_qr_config(study_config)
    else:
        raise TypeError("'study_config' must be a mapping or None.")
    misplaced_generation_controls = {
        "non_compliant_sample_count",
        "nonCompliantSampleCount",
        "missing_awakening_time_count",
        "missingAwakeningTimeCount",
        "missing_sampling_time_count",
        "missingSamplingTimeCount",
        "seed",
    }.intersection(config)
    if misplaced_generation_controls:
        raise ValueError(
            "Synthetic generation controls are function parameters, not study_config: "
            f"{sorted(misplaced_generation_controls)}."
        )

    study_name = _as_non_empty_string(
        _config_value(config, "study_name", "studyName", "N", default="SyntheticStudy"),
        "study_name",
    )
    participant_prefix = _as_non_empty_string(
        _config_value(config, "participant_prefix", "participantPrefix", default="VP_"),
        "participant_prefix",
    )
    sample_prefix = _as_non_empty_string(
        _config_value(config, "sample_prefix", "samplePrefix", default="S"),
        "sample_prefix",
    )
    start_sample = _config_value(
        config, "start_sample_from_zero", "startSampleFromZero"
    )
    qr_start_sample = _config_value(config, "SS")
    if qr_start_sample is not None:
        qr_prefix, qr_zero = _parse_qr_start_sample(qr_start_sample)
        if "sample_prefix" not in config and "samplePrefix" not in config:
            sample_prefix = qr_prefix
        if start_sample is None:
            start_sample = qr_zero
        elif bool(start_sample) != qr_zero:
            raise ValueError(
                "'SS' conflicts with 'start_sample_from_zero' in study_config."
            )
    start_sample_from_zero = _as_bool(
        False if start_sample is None else start_sample,
        "start_sample_from_zero",
    )
    relative_intervals = _as_relative_schedule(
        _config_value(
            config,
            "saliva_distances",
            "salivaDistances",
            "saliva_times",
            "T",
            default=[0, 30, 15, 15],
        )
    )
    absolute_times = _as_absolute_schedule(
        _config_value(
            config,
            "saliva_alarm_times",
            "salivaAlarmTimes",
            "saliva_absolute_times",
            "A",
            default=[],
        )
    )
    if not relative_intervals and not absolute_times:
        raise ValueError(
            "A study configuration needs at least one relative or fixed sampling time."
        )
    has_evening_sample = _as_bool(
        _config_value(
            config,
            "has_evening_sample",
            "hasEveningSample",
            "E",
            default=bool(absolute_times),
        ),
        "has_evening_sample",
    )
    check_duplicates = _as_bool(
        _config_value(
            config, "check_duplicates", "checkDuplicates", "FD", default=False
        ),
        "check_duplicates",
    )
    enable_manual_scan = _as_bool(
        _config_value(
            config, "enable_manual_scan", "enableManualScan", "FM", default=False
        ),
        "enable_manual_scan",
    )
    configured_participants = _config_value(
        config, "num_participants", "numParticipants", "NP", default=None
    )
    participant_count = (
        n_participants if n_participants is not None else configured_participants
    )
    if participant_count is None:
        participant_count = 80
    participant_count = _as_int(participant_count, "n_participants", minimum=1)
    registrations = _parse_registrations(
        _config_value(config, "registrations", default=None),
        default_study_days=_as_int(
            _config_value(config, "study_days", "numDays", "D", default=4),
            "study_days",
            minimum=1,
        ),
        sample_count=len(relative_intervals) + len(absolute_times),
    )
    filename_token = _filename_token(
        _config_value(config, "filename_token", default=study_name)
    )
    description = _as_non_empty_string(
        _config_value(
            config,
            "description",
            default="Synthetic CARWatch study generated from a Study Manager-style configuration.",
        ),
        "description",
    )
    return (
        _SyntheticStudy(
            study_name=study_name,
            filename_token=filename_token,
            description=description,
            participant_prefix=participant_prefix,
            sample_prefix=sample_prefix,
            start_sample_from_zero=start_sample_from_zero,
            relative_intervals=relative_intervals,
            absolute_times=absolute_times,
            has_evening_sample=has_evening_sample,
            check_duplicates=check_duplicates,
            enable_manual_scan=enable_manual_scan,
            registrations=registrations,
            non_compliant_sample_count=0,
            missing_awakening_time_count=0,
            missing_sampling_time_count=0,
            random_state=0,
        ),
        participant_count,
    )


def _decode_qr_config(payload: str) -> dict[str, Any]:
    """Decode the compact Study Manager QR payload into configuration fields."""
    fields = payload.split(";")
    if not fields or fields[0] != "CARWATCH":
        raise ValueError("Study Manager QR payloads must begin with 'CARWATCH;'.")
    decoded: dict[str, Any] = {}
    for field in fields[1:]:
        if not field:
            continue
        if ":" not in field:
            raise ValueError(f"Invalid Study Manager QR field: {field!r}.")
        name, value = field.split(":", maxsplit=1)
        if name in decoded:
            raise ValueError(f"Duplicate Study Manager QR field: {name!r}.")
        decoded[name] = value
    for key in ("D", "NP"):
        if key in decoded:
            try:
                decoded[key] = int(decoded[key])
            except ValueError as error:
                raise ValueError(f"QR field {key!r} must be an integer.") from error
    for key in ("E", "FD", "FM"):
        if key in decoded:
            try:
                decoded[key] = int(decoded[key])
            except ValueError as error:
                raise ValueError(f"QR field {key!r} must be 0 or 1.") from error
    if "T" in decoded:
        decoded["T"] = (
            []
            if not decoded["T"]
            else [int(value) for value in decoded["T"].split(",")]
        )
    if "A" in decoded:
        decoded["A"] = [] if not decoded["A"] else decoded["A"].split(",")
    return decoded


def _parse_registrations(
    registrations: Any,
    *,
    default_study_days: int,
    sample_count: int,
) -> tuple[_Registration, ...]:
    if registrations is None:
        registrations = [
            {
                "study_name": "Study1",
                "study_days": default_study_days,
                "registration_date": "2026-01-04",
            }
        ]
    if isinstance(registrations, (str, bytes)) or not isinstance(
        registrations, Sequence
    ):
        raise TypeError("'registrations' must be a sequence of mappings.")
    if not registrations:
        raise ValueError("'registrations' must contain at least one registration.")

    parsed: list[_Registration] = []
    for number, raw_registration in enumerate(registrations, start=1):
        if not isinstance(raw_registration, Mapping):
            raise TypeError(f"registrations[{number - 1}] must be a mapping.")
        name = _as_non_empty_string(
            _config_value(
                raw_registration,
                "study_name",
                "studyName",
                "N",
                default=f"Study{number}",
            ),
            f"registrations[{number - 1}].study_name",
        )
        study_days = _as_int(
            _config_value(
                raw_registration,
                "study_days",
                "numDays",
                "D",
                default=default_study_days,
            ),
            f"registrations[{number - 1}].study_days",
            minimum=1,
        )
        date = _as_date(
            _config_value(
                raw_registration,
                "registration_date",
                default=(
                    pd.Timestamp("2026-01-04") + pd.Timedelta(days=7 * (number - 1))
                )
                .date()
                .isoformat(),
            ),
            f"registrations[{number - 1}].registration_date",
        )
        raw_dates = _config_value(raw_registration, "collection_dates", default=None)
        if raw_dates is None:
            start = pd.Timestamp(date) + pd.Timedelta(days=1)
            dates = tuple(
                (start + pd.Timedelta(days=day)).date().isoformat()
                for day in range(study_days)
            )
        else:
            if isinstance(raw_dates, (str, bytes)) or not isinstance(
                raw_dates, Sequence
            ):
                raise TypeError(
                    f"registrations[{number - 1}].collection_dates must be a sequence."
                )
            dates = tuple(
                _as_date(value, f"registrations[{number - 1}].collection_dates")
                for value in raw_dates
            )
            if len(dates) != study_days:
                raise ValueError(
                    f"registrations[{number - 1}].collection_dates has {len(dates)} dates, "
                    f"but study_days is {study_days}."
                )
        raw_ids = _config_value(raw_registration, "saliva_ids", default=None)
        if raw_ids is None:
            saliva_ids = None
        else:
            if isinstance(raw_ids, (str, bytes)) or not isinstance(raw_ids, Sequence):
                raise TypeError(
                    f"registrations[{number - 1}].saliva_ids must be a sequence."
                )
            saliva_ids = tuple(
                _as_non_empty_string(value, "saliva_ids") for value in raw_ids
            )
            if len(saliva_ids) != sample_count or len(set(saliva_ids)) != len(
                saliva_ids
            ):
                raise ValueError(
                    f"registrations[{number - 1}].saliva_ids must contain {sample_count} unique identifiers."
                )
        condition = _config_value(raw_registration, "condition", default=None)
        if condition is not None:
            condition = _as_non_empty_string(condition, "condition")
        parsed.append(
            _Registration(name, study_days, date, dates, saliva_ids, condition)
        )
    if len({registration.study_name for registration in parsed}) != len(parsed):
        raise ValueError(
            "Registration study_name values must be unique within a synthetic study."
        )
    return tuple(parsed)


def _as_non_empty_string(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"'{name}' must be a non-empty string.")
    return value.strip()


def _as_int(value: Any, name: str, *, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise TypeError(f"'{name}' must be an integer.")
    value = int(value)
    if value < minimum:
        raise ValueError(f"'{name}' must be at least {minimum}.")
    return value


def _with_synthetic_event_counts(
    study: _SyntheticStudy,
    *,
    participant_count: int,
    non_compliant_sample_ratio: float,
    missing_awakening_time_ratio: float,
    missing_sampling_time_ratio: float,
) -> _SyntheticStudy:
    """Derive deterministic event counts from public anomaly ratios."""
    expected_day_count = participant_count * study.canonical_day_count
    expected_sample_count = expected_day_count * study.sample_count
    non_compliant_sample_count = _ratio_to_count(
        non_compliant_sample_ratio,
        name="non_compliant_sample_ratio",
        total=expected_sample_count,
    )
    missing_awakening_time_count = _ratio_to_count(
        missing_awakening_time_ratio,
        name="missing_awakening_time_ratio",
        total=expected_day_count,
    )
    missing_sampling_time_count = _ratio_to_count(
        missing_sampling_time_ratio,
        name="missing_sampling_time_ratio",
        total=expected_sample_count,
    )
    if missing_awakening_time_count and not study.relative_intervals:
        raise ValueError(
            "'missing_awakening_time_ratio' requires at least one relative saliva distance."
        )
    if missing_sampling_time_count < missing_awakening_time_count:
        raise ValueError(
            "'missing_sampling_time_ratio' produces fewer missing scans than "
            "'missing_awakening_time_ratio' produces missing awakening events. "
            "Each missing awakening event requires one missing relative scan."
        )
    return replace(
        study,
        non_compliant_sample_count=non_compliant_sample_count,
        missing_awakening_time_count=missing_awakening_time_count,
        missing_sampling_time_count=missing_sampling_time_count,
    )


def _ratio_to_count(value: Any, *, name: str, total: int) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, float, np.number)):
        raise TypeError(f"'{name}' must be a number from 0.0 through 1.0.")
    ratio = float(value)
    if not np.isfinite(ratio) or not 0.0 <= ratio <= 1.0:
        raise ValueError(f"'{name}' must be a finite number from 0.0 through 1.0.")
    return round(total * ratio)


def _resolve_random_state(value: int | None) -> int:
    """Return a validated seed, drawing one when non-determinism is requested."""
    if value is None:
        return int(np.random.SeedSequence().generate_state(1)[0])
    return _as_int(value, "random_state", minimum=0)


def _as_bool(value: Any, name: str) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, np.integer)) and value in {0, 1}:
        return bool(value)
    raise TypeError(f"'{name}' must be a boolean.")


def _as_relative_schedule(value: Any) -> tuple[int, ...]:
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise TypeError("'saliva_distances' must be a sequence of minutes.")
    values = tuple(_as_int(item, "saliva_distances", minimum=0) for item in value)
    return values


def _as_absolute_schedule(value: Any) -> tuple[str, ...]:
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise TypeError("'saliva_alarm_times' must be a sequence of local clock times.")
    parsed: list[str] = []
    for item in value:
        if isinstance(item, (int, np.integer)):
            item = f"{int(item):04d}"
        if not isinstance(item, str):
            raise TypeError(
                "'saliva_alarm_times' entries must be strings or HHMM integers."
            )
        compact = item.replace(":", "")
        if len(compact) != 4 or not compact.isdigit():
            raise ValueError(f"Invalid fixed saliva alarm time: {item!r}.")
        formatted = f"{compact[:2]}:{compact[2:]}"
        try:
            pd.Timestamp(f"2000-01-01 {formatted}")
        except ValueError as error:
            raise ValueError(f"Invalid fixed saliva alarm time: {item!r}.") from error
        parsed.append(formatted)
    return tuple(parsed)


def _as_date(value: Any, name: str) -> str:
    if not isinstance(value, str):
        raise TypeError(f"'{name}' must be an ISO date string.")
    try:
        parsed = pd.Timestamp(value)
    except ValueError as error:
        raise ValueError(f"'{name}' must be an ISO date string.") from error
    if value != parsed.date().isoformat():
        raise ValueError(f"'{name}' must use YYYY-MM-DD format.")
    return value


def _parse_qr_start_sample(value: Any) -> tuple[str, bool]:
    sample = _as_non_empty_string(value, "SS")
    if not sample[-1].isdigit():
        raise ValueError("'SS' must end with the starting sample number, such as 'S1'.")
    position = int(sample[-1])
    if position not in {0, 1}:
        raise ValueError("'SS' must identify S0 or S1-style first samples.")
    return sample[:-1], position == 0


def _filename_token(value: Any) -> str:
    text = _as_non_empty_string(value, "filename_token")
    return (
        "".join(character if character.isalnum() else "-" for character in text).strip(
            "-"
        )
        or "study"
    )


def _timestamp(value: str) -> pd.Timestamp:
    return pd.Timestamp(value, tz=_TIMEZONE)


def _event(value: pd.Timestamp, action: str, payload: dict[str, object]) -> str:
    milliseconds = int(value.timestamp() * 1_000)
    return (
        f"{milliseconds};local;{action};{json.dumps(payload, separators=(',', ':'))}\n"
    )


def _sample_ids(study: _SyntheticStudy, registration: _Registration) -> tuple[str, ...]:
    """Return opaque registered tube identifiers without interpreting their text."""
    if registration.saliva_ids is not None:
        return registration.saliva_ids
    first_position = 0 if study.start_sample_from_zero else 1
    return tuple(
        f"{study.sample_prefix}{position}"
        for position in range(first_position, first_position + study.sample_count)
    )


def _barcode(participant: str, registration: int, position: int) -> str:
    digest = hashlib.sha256(
        f"{participant}|{registration}|{position}".encode()
    ).hexdigest()[:8]
    return str(int(digest, 16)).zfill(10)[-10:]


def _metadata(
    study: _SyntheticStudy,
    registration: _Registration,
    registration_number: int,
) -> dict[str, object]:
    return {
        "study_name": registration.study_name,
        "study_days": registration.study_days,
        "saliva_ids": list(_sample_ids(study, registration)),
        "saliva_times": list(study.relative_intervals),
        "saliva_absolute_times": list(study.absolute_times),
        "check_duplicates": study.check_duplicates,
        "has_evening_salivette": study.has_evening_sample,
        "enable_manual_scan": study.enable_manual_scan,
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
    rng = np.random.default_rng(study.random_state + 10)
    selected = rng.choice(
        len(keys), size=study.non_compliant_sample_count, replace=False
    )
    return {keys[index] for index in selected}


def _missing_event_keys(
    study: _SyntheticStudy, participants: Sequence[str]
) -> tuple[set[tuple[str, int, int, int]], set[tuple[str, int, int]]]:
    day_keys = [
        (participant, registration, registration_day)
        for participant in participants
        for registration, configuration in enumerate(study.registrations, start=1)
        for registration_day in range(1, configuration.study_days + 1)
    ]
    sample_keys = [
        (*day_key, position)
        for day_key in day_keys
        for position in range(1, study.sample_count + 1)
    ]
    awakening_rng = np.random.default_rng(study.random_state + 20)
    awakening_days = {
        day_keys[index]
        for index in awakening_rng.choice(
            len(day_keys), size=study.missing_awakening_time_count, replace=False
        )
    }
    missing_samples = {(*day_key, 1) for day_key in awakening_days}
    sample_rng = np.random.default_rng(study.random_state + 21)
    additional_sample_keys = [key for key in sample_keys if key not in missing_samples]
    additional_count = study.missing_sampling_time_count - len(missing_samples)
    if additional_count:
        missing_samples.update(
            additional_sample_keys[index]
            for index in sample_rng.choice(
                len(additional_sample_keys),
                size=additional_count,
                replace=False,
            )
        )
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
            (tolerance + 2, tolerance + 20) if non_compliant else (0, tolerance - 1.0)
        )
        magnitude = rng.uniform(lower, upper)
        return magnitude if rng.random() >= 0.5 else -magnitude
    if first_relative:
        return (
            rng.uniform(tolerance + 2, tolerance + 20)
            if non_compliant
            else rng.uniform(0, tolerance - 1.0)
        )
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
    rng = np.random.default_rng(study.random_state)
    non_compliant = _non_compliant_keys(study, participants)
    missing_samples, missing_awakenings = _missing_event_keys(study, participants)
    diary_rows: list[dict[str, str]] = []

    for participant in participants:
        participant_root = logs_root / participant
        participant_root.mkdir()
        canonical_day = 0
        for registration_number, configuration in enumerate(
            study.registrations, start=1
        ):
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
            sample_ids = _sample_ids(study, configuration)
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
                    action = (
                        "alarm_stop" if rng.random() < 0.35 else "spontaneous_awakening"
                    )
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
                            f"sampling_time_{position}": sampling_time.strftime("%H:%M")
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
    rng = np.random.default_rng(study.random_state + 30)
    rows: list[dict[str, object]] = []
    participant_baselines = {
        participant: float(rng.lognormal(mean=np.log(12.0), sigma=0.28))
        for participant in participants
    }
    canonical_day = 0
    for registration_number, registration in enumerate(study.registrations, start=1):
        condition = _condition(study, registration)
        for _ in registration.collection_dates:
            canonical_day += 1
            daily_multiplier = float(rng.lognormal(mean=0, sigma=0.14))
            profile = _cortisol_profile(study)
            for participant in participants:
                for position, multiplier in enumerate(profile, start=1):
                    condition_multiplier = (
                        1.12 if condition.casefold() == "challenge" else 1.0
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
    """Return a plausible CAR or mixed diurnal profile for any sample count."""
    relative_count = len(study.relative_intervals)
    if relative_count == 1:
        morning = [1.0]
    elif relative_count == 4:
        morning = [1.0, 1.62, 1.78, 1.42]
    else:
        peak_position = min(relative_count - 1, max(1, relative_count // 2))
        rise = np.linspace(1.0, 1.75, peak_position + 1)
        fall = np.linspace(1.60, 1.40, relative_count - len(rise))
        morning = [*rise, *fall]
    if study.absolute_times:
        afternoon = np.linspace(0.72, 0.38, len(study.absolute_times))
        return tuple(float(value) for value in [*morning, *afternoon])
    return tuple(float(value) for value in morning)


def _condition(study: _SyntheticStudy, registration: _Registration) -> str:
    if registration.condition is not None:
        return registration.condition
    if len(study.registrations) > 1:
        return registration.study_name
    return "diurnal" if study.absolute_times else "car"


def _write_readme(
    study: _SyntheticStudy,
    study_root: Path,
    *,
    create_cortisol_data: bool,
) -> None:
    schedule = [*study.relative_intervals, *study.absolute_times]
    readme = f"""# {study.study_name}

{study.description}

- Participants: `{study.participant_prefix}01` to `{study.participant_prefix}80` by default
- Canonical collection days: `{study.canonical_day_count}` per participant
- Registrations: `{", ".join(registration.study_name for registration in study.registrations)}`
- Registered tubes: `{", ".join(_sample_ids(study, study.registrations[0]))}`
- Schedule: `{schedule}` (`int` values are relative intervals in minutes; strings are fixed local clock times)
- Non-compliant samples: `{study.non_compliant_sample_count}`
- Missing awakening events: `{study.missing_awakening_time_count}`
- Missing barcode-scan events: `{study.missing_sampling_time_count}`
- Random state: `{study.random_state}`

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
    folders = {
        participant: study_root / "logs" / participant for participant in participants
    }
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
    issue_counts = issues.groupby(level="code", sort=False).size().to_dict()
    expected_issue_counts = {
        "missing_awakening_time": study.missing_awakening_time_count,
        "missing_scheduled_sample_event": study.missing_sampling_time_count,
    }
    for code, expected_count in expected_issue_counts.items():
        if issue_counts.get(code, 0) != expected_count:
            raise RuntimeError(
                f"Expected {expected_count} {code!r} issues, found "
                f"{issue_counts.get(code, 0)}."
            )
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
    expected_samples = (
        len(participants) * study.canonical_day_count * study.sample_count
    )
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
    if samples["sampling_time_source"].eq("manual_diary").sum() != len(missing_samples):
        raise RuntimeError(
            "Manual diary patch count does not match missing raw samples."
        )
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
