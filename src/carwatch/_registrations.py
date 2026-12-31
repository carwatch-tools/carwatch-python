"""Reconstruct CARWatch registrations and their expected sampling positions."""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Literal

import pandas as pd

from carwatch._conversion_report import ConversionReport, handle_conversion_issue
from carwatch.exceptions import SchemaError

RegistrationErrors = Literal["raise", "warn"]


@dataclass(frozen=True)
class RegistrationConfig:
    """Normalized schedule-relevant fields from a ``study_metadata`` payload."""

    study_name: str | None
    saliva_ids: tuple[str, ...]
    saliva_times: tuple[str, ...]
    study_days: int
    saliva_absolute_times: tuple[str, ...]
    check_duplicates: object
    has_evening_salivette: object


@dataclass
class RegistrationRecord:
    participant: str
    observed_registration: int
    config: RegistrationConfig
    registered_at: pd.Timestamp
    metadata_source_files: set[str]
    source_files: set[str]
    possible_reregistration: bool = False


@dataclass
class RegistrationModel:
    events: pd.DataFrame
    schedule: pd.DataFrame
    protocol: tuple[RegistrationConfig, ...]


def has_registration_metadata(frame: pd.DataFrame) -> bool:
    """Return whether a raw event frame contains usable registration metadata."""
    metadata = frame.loc[frame["action"].eq("study_metadata"), "payload"]
    for payload in metadata:
        try:
            if _config_from_payload(payload, strict=False) is not None:
                return True
        except SchemaError:
            continue
    return False


def build_registration_model(
    frame: pd.DataFrame,
    *,
    protocol_manifest: Sequence[Mapping] | None = None,
    errors: RegistrationErrors = "raise",
    report: ConversionReport | None = None,
) -> RegistrationModel:
    """Build a registration schedule and attach registration state to raw events."""
    _validate_errors(errors)
    events = _deduplicate_events(frame, report=report)
    events = events.sort_values(
        ["participant", "timestamp", "source_file"],
        kind="stable",
        na_position="last",
    ).reset_index(drop=True)
    events["_observed_registration"] = pd.NA
    events["_config"] = None
    events["_registration_unresolved"] = False
    events["_registration_override"] = pd.NA
    events["_registration_override_start"] = False
    events["_scheduled_sample_override"] = pd.NA
    events["_recorded_sample_override"] = pd.NA

    registrations = _assign_registration_state(
        events,
        errors=errors,
        report=report,
    )
    if not registrations:
        raise SchemaError("Raw logs do not contain usable 'study_metadata' events.")

    protocol, protocol_order_unresolved = _resolve_protocol(
        registrations,
        protocol_manifest=protocol_manifest,
        errors=errors,
        report=report,
    )
    slot_by_config = {config: slot for slot, config in enumerate(protocol, start=1)}
    unresolved_observed_registrations = _validate_registration_order(
        registrations,
        slot_by_config=slot_by_config,
        errors=errors,
        report=report,
    )
    for participant, observed_registration in unresolved_observed_registrations:
        mask = events["participant"].astype(str).eq(participant) & events[
            "_observed_registration"
        ].eq(observed_registration)
        events.loc[mask, "_registration_unresolved"] = True
    if protocol_order_unresolved:
        events.loc[
            events["action"].eq("barcode_scanned"),
            "_registration_unresolved",
        ] = True
    _apply_registration_overrides(
        events,
        registrations=registrations,
        protocol=protocol,
        report=report,
    )

    events["_registration"] = events["_config"].map(slot_by_config)
    events["_registration_day"] = pd.NA
    events["_day"] = pd.NA
    day_by_registration = _canonical_days(protocol)
    scan_mask = events["action"].eq("barcode_scanned") & events["_config"].notna()
    for row_index, row in events.loc[scan_mask].iterrows():
        config = row["_config"]
        try:
            registration_day = _payload_day(row["payload"], "day_expected", default=1)
        except SchemaError as error:
            handle_conversion_issue(
                str(error),
                errors=errors,
                report=report,
                code="invalid_day_expected",
                participant=str(row["participant"]),
                registration=int(row["_registration"]),
                details={
                    "source_file": row["source_file"],
                    "payload": row["payload"],
                },
                proposed_action="drop_sample",
                proposed_action_description=(
                    "The scan is excluded because it cannot be assigned to a "
                    "within-registration day."
                ),
            )
            continue
        if not 1 <= registration_day <= config.study_days:
            handle_conversion_issue(
                "Barcode scan defines an invalid expected study day: "
                f"participant={row['participant']!r}, "
                f"registration={row['_registration']!r}, "
                f"day_expected={registration_day!r}, "
                f"study_days={config.study_days}.",
                errors=errors,
                report=report,
                code="invalid_day_expected",
                participant=str(row["participant"]),
                registration=int(row["_registration"]),
                registration_day=registration_day,
                details={
                    "day_expected": registration_day,
                    "study_days": config.study_days,
                    "source_file": row["source_file"],
                },
                proposed_action="drop_sample",
                proposed_action_description=(
                    "The scan is excluded because its expected day is outside "
                    "the active registration."
                ),
            )
            continue
        events.at[row_index, "_registration_day"] = registration_day
        events.at[row_index, "_day"] = day_by_registration[
            (int(row["_registration"]), registration_day)
        ]

    schedule = _build_schedule(
        events,
        registrations=registrations,
        protocol=protocol,
        report=report,
        manifest_supplied=protocol_manifest is not None,
    )
    return RegistrationModel(events=events, schedule=schedule, protocol=protocol)


def _deduplicate_events(
    frame: pd.DataFrame,
    *,
    report: ConversionReport | None,
) -> pd.DataFrame:
    events = frame.copy()
    events["_payload_key"] = events["payload"].map(_canonical_payload)
    event_key = ["participant", "timestamp", "action", "_payload_key"]
    if "timestamp_ms" in events:
        event_key[1] = "timestamp_ms"
    events = events.sort_values(
        [*event_key, "source_file"],
        kind="stable",
        na_position="last",
    )
    source_files = (
        events.groupby(event_key, dropna=False, sort=False)["source_file"]
        .agg(lambda values: tuple(sorted(values.astype(str).unique())))
        .rename("_source_files")
        .reset_index()
    )
    events = events.drop_duplicates(event_key, keep="first").merge(
        source_files,
        on=event_key,
        how="left",
        validate="one_to_one",
    )
    return events.drop(columns="_payload_key")


def _assign_registration_state(
    events: pd.DataFrame,
    *,
    errors: RegistrationErrors,
    report: ConversionReport | None,
) -> list[RegistrationRecord]:
    registrations: list[RegistrationRecord] = []
    for participant, participant_events in events.groupby(
        "participant", sort=False, dropna=False
    ):
        active: RegistrationRecord | None = None
        collection_started = False
        active_registration_unresolved = False
        active_registration_override: int | None = None
        observed_registration = 0
        for row_index in participant_events.index:
            row = events.loc[row_index]
            if row["action"] == "study_metadata":
                try:
                    config = _config_from_payload(row["payload"], strict=True)
                except SchemaError as error:
                    handle_conversion_issue(
                        str(error),
                        errors=errors,
                        report=report,
                        code="invalid_study_metadata",
                        participant=str(participant),
                        details={
                            "source_file": row["source_file"],
                            "payload": row["payload"],
                        },
                        proposed_action="ignore_metadata_event",
                        proposed_action_description=(
                            "The invalid metadata event is ignored; the preceding "
                            "usable registration remains active."
                        ),
                    )
                    continue
                if config is None:
                    handle_conversion_issue(
                        "Invalid 'study_metadata' payload without usable "
                        f"'saliva_ids': participant={participant!r}, "
                        f"source_file={row['source_file']!r}.",
                        errors=errors,
                        report=report,
                        code="invalid_study_metadata",
                        participant=str(participant),
                        details={
                            "source_file": row["source_file"],
                            "payload": row["payload"],
                        },
                        proposed_action="ignore_metadata_event",
                        proposed_action_description=(
                            "The invalid metadata event is ignored; the preceding "
                            "usable registration remains active."
                        ),
                    )
                    continue
                if active is None or config != active.config:
                    observed_registration += 1
                    active = RegistrationRecord(
                        participant=str(participant),
                        observed_registration=observed_registration,
                        config=config,
                        registered_at=row["timestamp"],
                        metadata_source_files=set(row["_source_files"]),
                        source_files=set(row["_source_files"]),
                    )
                    registrations.append(active)
                    collection_started = False
                    active_registration_unresolved = False
                    active_registration_override = None
                else:
                    previous_metadata_source_files = sorted(
                        active.metadata_source_files
                    )
                    active.metadata_source_files.update(row["_source_files"])
                    active.source_files.update(row["_source_files"])
                    if collection_started:
                        active.possible_reregistration = True
                        if report is not None:
                            collection_date_reassigned = (
                                report.collection_date_target(
                                    str(participant), row["timestamp"]
                                )
                                is not None
                            )
                            decision = report.add_issue(
                                code="possible_reregistration",
                                message=(
                                    "Identical study metadata was written after "
                                    "collection started: "
                                    f"study_name={config.study_name!r}."
                                ),
                                participant=str(participant),
                                details={
                                    "saliva_ids": config.saliva_ids,
                                    "timestamp": row["timestamp"],
                                    "source_files": row["_source_files"],
                                    "previous_registration_timestamp": (
                                        active.registered_at
                                    ),
                                    "previous_metadata_source_files": (
                                        previous_metadata_source_files
                                    ),
                                },
                                proposed_action="reuse_registration",
                                proposed_action_description=(
                                    "The event is treated as the existing "
                                    "registration and does not create another "
                                    "canonical day. To use another canonical "
                                    "registration from this metadata event onward, "
                                    "set user_decision='change' and provide "
                                    '{"registration": 2} with the canonical '
                                    "number or "
                                    '{"registration": "study-name"} with the '
                                    "exact study_name."
                                ),
                            )
                            if decision == "change":
                                active_registration_override = (
                                    _parse_registration_override(
                                        decision.value,
                                        participant=str(participant),
                                        timestamp=row["timestamp"],
                                    )
                                )
                                events.at[row_index, "_registration_override_start"] = (
                                    True
                                )
                            active_registration_unresolved = (
                                decision not in {"accept", "change"}
                                and not collection_date_reassigned
                            )

            if active is None:
                if row["action"] == "barcode_scanned":
                    handle_conversion_issue(
                        "Barcode scan occurs before usable registration metadata: "
                        f"participant={participant!r}, "
                        f"source_file={row['source_file']!r}.",
                        errors=errors,
                        report=report,
                        code="scan_before_registration_metadata",
                        participant=str(participant),
                        details={
                            "timestamp": row["timestamp"],
                            "source_file": row["source_file"],
                            "payload": row["payload"],
                        },
                        proposed_action="drop_sample",
                        proposed_action_description=(
                            "The scan is excluded because no active sampling "
                            "configuration can resolve it."
                        ),
                    )
                continue

            events.at[row_index, "_observed_registration"] = (
                active.observed_registration
            )
            events.at[row_index, "_config"] = active.config
            events.at[row_index, "_registration_unresolved"] = (
                active_registration_unresolved
            )
            if active_registration_override is not None:
                events.at[row_index, "_registration_override"] = (
                    active_registration_override
                )
            active.source_files.update(row["_source_files"])
            if row["action"] == "barcode_scanned":
                collection_started = True
    return registrations


def _parse_registration_override(
    value: str,
    *,
    participant: str,
    timestamp: pd.Timestamp,
) -> int | str:
    try:
        directive = json.loads(value)
    except json.JSONDecodeError as error:
        raise ValueError(
            "Registration overrides must be JSON objects such as "
            '{"registration": 2}: '
            f"participant={participant!r}, timestamp={timestamp.isoformat()!r}, "
            f"error={error.msg!r}."
        ) from error
    if not isinstance(directive, Mapping) or set(directive) != {"registration"}:
        raise ValueError(
            "Registration overrides must contain exactly one 'registration' "
            "field: "
            f"participant={participant!r}, timestamp={timestamp.isoformat()!r}, "
            f"value={value!r}."
        )
    target = directive["registration"]
    if isinstance(target, str):
        target = target.strip()
        if target:
            return target
    if isinstance(target, bool) or not isinstance(target, int) or target < 1:
        raise ValueError(
            "Registration override targets must be positive integer canonical "
            "registration numbers or non-empty exact study names: "
            f"participant={participant!r}, timestamp={timestamp.isoformat()!r}, "
            f"target={target!r}."
        )
    return target


def _apply_registration_overrides(
    events: pd.DataFrame,
    *,
    registrations: list[RegistrationRecord],
    protocol: tuple[RegistrationConfig, ...],
    report: ConversionReport | None,
) -> None:
    starts = events.index[events["_registration_override_start"].astype(bool)]
    if starts.empty:
        return
    original_configs = events["_config"].copy()
    next_observed_registration = max(
        record.observed_registration for record in registrations
    )
    for start_index in starts:
        start = events.loc[start_index]
        participant = str(start["participant"])
        requested_registration = start["_registration_override"]
        target_registration = _resolve_registration_override_target(
            requested_registration,
            protocol=protocol,
            participant=participant,
            timestamp=start["timestamp"],
        )
        source_config = start["_config"]
        target_config = protocol[target_registration - 1]
        if target_config == source_config:
            raise ValueError(
                "Registration override target is already active; use 'accept' "
                "to retain it: "
                f"participant={participant!r}, "
                f"timestamp={start['timestamp'].isoformat()!r}, "
                f"registration={target_registration!r}."
            )
        if (
            len(source_config.saliva_ids) != len(target_config.saliva_ids)
            or source_config.study_days != target_config.study_days
        ):
            raise ValueError(
                "Registration override requires compatible source and target "
                "schedules: "
                f"participant={participant!r}, "
                f"timestamp={start['timestamp'].isoformat()!r}, "
                f"source_saliva_ids={list(source_config.saliva_ids)!r}, "
                f"source_study_days={source_config.study_days!r}, "
                f"target_registration={target_registration!r}, "
                f"target_saliva_ids={list(target_config.saliva_ids)!r}, "
                f"target_study_days={target_config.study_days!r}."
            )

        segment_mask = (
            events["participant"].astype(str).eq(participant)
            & events["_registration_override"].eq(requested_registration)
            & events.index.to_series().ge(start_index)
        )
        later_starts = starts[
            (starts > start_index)
            & events.loc[starts, "participant"].astype(str).eq(participant).to_numpy()
        ]
        if len(later_starts):
            segment_mask &= events.index.to_series().lt(int(later_starts[0]))
        segment_indices = events.index[segment_mask]
        if segment_indices.empty:
            continue

        source_files = set(
            source
            for values in events.loc[segment_indices, "_source_files"]
            for source in values
        )
        for event_index in segment_indices:
            event = events.loc[event_index]
            event_source_config = event["_config"]
            if event_source_config != source_config:
                raise ValueError(
                    "Registration override crossed an incompatible metadata "
                    "configuration boundary: "
                    f"participant={participant!r}, "
                    f"timestamp={event['timestamp'].isoformat()!r}."
                )
            if event["action"] == "barcode_scanned":
                payload = event["payload"] or {}
                scheduled_sample = _payload_sample(payload, "sample_expected")
                recorded_sample = _payload_sample(payload, "sample_scanned")
                if scheduled_sample in source_config.saliva_ids:
                    position = source_config.saliva_ids.index(scheduled_sample)
                    events.at[event_index, "_scheduled_sample_override"] = (
                        target_config.saliva_ids[position]
                    )
                if recorded_sample in source_config.saliva_ids:
                    position = source_config.saliva_ids.index(recorded_sample)
                    events.at[event_index, "_recorded_sample_override"] = (
                        target_config.saliva_ids[position]
                    )
            events.at[event_index, "_config"] = target_config
            events.at[event_index, "_registration_unresolved"] = False

        next_observed_registration += 1
        events.loc[segment_indices, "_observed_registration"] = (
            next_observed_registration
        )
        registrations.append(
            RegistrationRecord(
                participant=participant,
                observed_registration=next_observed_registration,
                config=target_config,
                registered_at=start["timestamp"],
                metadata_source_files=set(start["_source_files"]),
                source_files=source_files,
                possible_reregistration=True,
            )
        )
    if report is not None:
        report.moved_days |= _days_with_moved_data(events, original_configs, protocol)


def _days_with_moved_data(
    events: pd.DataFrame,
    original_configs: pd.Series,
    protocol: tuple[RegistrationConfig, ...],
) -> set[tuple[str, str]]:
    """Return participant days that lost or received data through overrides.

    A day holds its scans and the first awakening of its collection date. A day
    without scans takes the awakening of the n-th awakening date of its
    registration.
    """
    slot_by_config = {config: slot for slot, config in enumerate(protocol, start=1)}
    days = _canonical_days(protocol)
    before = original_configs.map(slot_by_config)
    after = events["_config"].map(slot_by_config)
    moved = events["_config"].ne(original_configs) & original_configs.notna()
    moved_days = set()
    for participant in events.loc[moved, "participant"].astype(str).unique():
        own = events["participant"].astype(str).eq(participant)
        scan_dates: dict[tuple[int, int], set] = defaultdict(set)
        for index, event in events.loc[
            own & events["action"].eq("barcode_scanned")
        ].iterrows():
            try:
                registration_day = _payload_day(
                    event["payload"], "day_expected", default=1
                )
            except SchemaError:
                continue
            for slots in (before, after):
                key = (slots[index], registration_day)
                if key not in days:
                    continue
                scan_dates[key].add(event["timestamp"].normalize())
                if moved[index]:
                    moved_days.add((participant, days[key]))

        awakenings = events.loc[
            own & events["action"].isin(["spontaneous_awakening", "alarm_stop"])
        ].sort_values("timestamp", kind="stable")
        dates = awakenings["timestamp"].dt.normalize()
        touched = set(before[own & moved]) | set(after[own & moved])
        for (registration, registration_day), day in days.items():
            if registration not in touched:
                continue
            held = []
            for slots in (before, after):
                of_registration = dates[slots[dates.index].eq(registration)]
                wanted = scan_dates.get((registration, registration_day))
                if not wanted:
                    ordered = of_registration.unique()
                    wanted = set(ordered[registration_day - 1 : registration_day])
                held.append(
                    {
                        date: of_registration.index[of_registration.eq(date)][0]
                        for date in wanted
                        if of_registration.eq(date).any()
                    }
                )
            if held[0] != held[1]:
                moved_days.add((participant, day))
    return moved_days


def _payload_sample(payload: Mapping, key: str) -> str | None:
    value = payload.get(key)
    return str(value) if value is not None else None


def _resolve_registration_override_target(
    requested: int | str,
    *,
    protocol: tuple[RegistrationConfig, ...],
    participant: str,
    timestamp: pd.Timestamp,
) -> int:
    if isinstance(requested, int):
        if requested <= len(protocol):
            return requested
    else:
        matches = [
            registration
            for registration, config in enumerate(protocol, start=1)
            if config.study_name == requested
        ]
        if len(matches) == 1:
            return matches[0]
        if len(matches) > 1:
            raise ValueError(
                "Registration override study_name is ambiguous in the canonical "
                "protocol: "
                f"participant={participant!r}, timestamp={timestamp.isoformat()!r}, "
                f"study_name={requested!r}, matching_registrations={matches!r}."
            )
    available = [
        {
            "registration": registration,
            "study_name": config.study_name,
        }
        for registration, config in enumerate(protocol, start=1)
    ]
    raise ValueError(
        "Registration override references an unknown canonical registration: "
        f"participant={participant!r}, timestamp={timestamp.isoformat()!r}, "
        f"requested_registration={requested!r}, "
        f"available_registrations={available!r}."
    )


def _resolve_protocol(
    registrations: list[RegistrationRecord],
    *,
    protocol_manifest: Sequence[Mapping] | None,
    errors: RegistrationErrors,
    report: ConversionReport | None,
) -> tuple[tuple[RegistrationConfig, ...], bool]:
    observed_configs = tuple(dict.fromkeys(record.config for record in registrations))
    if protocol_manifest is not None:
        protocol = tuple(
            _config_from_manifest(entry, position=position)
            for position, entry in enumerate(protocol_manifest, start=1)
        )
        if len(set(protocol)) != len(protocol):
            raise SchemaError("Protocol manifest contains duplicate configurations.")
        unknown = [config for config in observed_configs if config not in protocol]
        if unknown:
            raise SchemaError(
                "Raw logs contain registration configurations not present in the "
                f"protocol manifest: {[config.saliva_ids for config in unknown]}"
            )
        return protocol, False

    sequences: dict[str, list[RegistrationConfig]] = defaultdict(list)
    first_seen: dict[RegistrationConfig, pd.Timestamp] = {}
    positions: dict[RegistrationConfig, list[int]] = defaultdict(list)
    for record in registrations:
        first_seen.setdefault(record.config, record.registered_at)
        sequence = sequences[record.participant]
        if record.config not in sequence:
            sequence.append(record.config)
            positions[record.config].append(len(sequence))

    precedence: Counter[tuple[RegistrationConfig, RegistrationConfig]] = Counter()
    for sequence in sequences.values():
        for left_index, left in enumerate(sequence):
            for right in sequence[left_index + 1 :]:
                precedence[(left, right)] += 1

    edges: dict[RegistrationConfig, set[RegistrationConfig]] = {
        config: set() for config in observed_configs
    }
    protocol_order_unresolved = False
    for left_index, left in enumerate(observed_configs):
        for right in observed_configs[left_index + 1 :]:
            left_before = precedence[(left, right)]
            right_before = precedence[(right, left)]
            if left_before == right_before and left_before:
                decision = handle_conversion_issue(
                    "Protocol registration order is ambiguous between sample sets "
                    f"{left.saliva_ids} and {right.saliva_ids}. Supply an ordered "
                    "protocol manifest.",
                    errors=errors,
                    report=report,
                    code="ambiguous_protocol_order",
                    details={
                        "left_saliva_ids": left.saliva_ids,
                        "right_saliva_ids": right.saliva_ids,
                        "left_before_count": left_before,
                        "right_before_count": right_before,
                    },
                    proposed_action="use_deterministic_protocol_order",
                    proposed_action_description=(
                        "The tied transition is omitted from cohort precedence; "
                        "remaining evidence and deterministic first-observed order "
                        "are used. Supply a manifest to fix the order explicitly."
                    ),
                )
                if decision != "accept":
                    protocol_order_unresolved = True
                continue
            if left_before > right_before:
                edges[left].add(right)
            elif right_before > left_before:
                edges[right].add(left)

    def sort_key(config: RegistrationConfig) -> tuple[float, pd.Timestamp, str]:
        observed_positions = positions.get(config, [])
        median = (
            float(pd.Series(observed_positions).median())
            if observed_positions
            else float("inf")
        )
        return median, first_seen[config], repr(config.saliva_ids)

    ordered: list[RegistrationConfig] = []
    remaining = set(observed_configs)
    while remaining:
        available = [
            config
            for config in remaining
            if not any(
                config in targets
                for source, targets in edges.items()
                if source in remaining
            )
        ]
        if not available:
            message = (
                "Protocol registration transitions contain a cycle. Supply an "
                "ordered protocol manifest and inspect conflicting participants."
            )
            decision = handle_conversion_issue(
                message,
                errors=errors,
                report=report,
                code="cyclic_protocol_order",
                details={
                    "participant_sequences": {
                        participant: [list(config.saliva_ids) for config in sequence]
                        for participant, sequence in sequences.items()
                    }
                },
                proposed_action="use_deterministic_protocol_order",
                proposed_action_description=(
                    "A deterministic median-position and first-observed fallback "
                    "order is used. Participant-specific violations remain "
                    "reported. Supply a manifest to resolve the conflict."
                ),
            )
            if decision != "accept":
                protocol_order_unresolved = True
            current = min(remaining, key=sort_key)
            ordered.append(current)
            remaining.remove(current)
            continue
        current = min(available, key=sort_key)
        ordered.append(current)
        remaining.remove(current)
    return tuple(ordered), protocol_order_unresolved


def _validate_registration_order(
    registrations: list[RegistrationRecord],
    *,
    slot_by_config: dict[RegistrationConfig, int],
    errors: RegistrationErrors,
    report: ConversionReport | None,
) -> set[tuple[str, int]]:
    unresolved: set[tuple[str, int]] = set()
    by_participant: dict[str, list[RegistrationRecord]] = defaultdict(list)
    for record in registrations:
        by_participant[record.participant].append(record)
    for participant, records in by_participant.items():
        slots = [slot_by_config[record.config] for record in records]
        transitions = zip(records, records[1:], slots, slots[1:])
        for previous_record, current_record, previous_slot, current_slot in transitions:
            if current_slot > previous_slot:
                continue
            decision = handle_conversion_issue(
                "Participant registration sequence violates the canonical protocol "
                f"order: participant={participant!r}, observed_registrations={slots}. "
                f"Registration {current_slot} "
                f"[study_name={current_record.config.study_name!r}; "
                f"saliva_ids={current_record.config.saliva_ids!r}; "
                f"timestamp={current_record.registered_at.isoformat()!r}; "
                f"metadata_sources="
                f"{sorted(current_record.metadata_source_files)!r}] was recorded "
                f"again after registration {previous_slot} "
                f"[study_name={previous_record.config.study_name!r}; "
                f"saliva_ids={previous_record.config.saliva_ids!r}; "
                f"timestamp={previous_record.registered_at.isoformat()!r}; "
                f"metadata_sources="
                f"{sorted(previous_record.metadata_source_files)!r}]. "
                "Expected canonical registration numbers to increase "
                "chronologically. Proposed action: retain the cohort-derived "
                "canonical order, map this metadata event to the existing "
                f"registration {current_slot}, and do not create an additional "
                "canonical study day.",
                errors=errors,
                report=report,
                code="registration_order_violation",
                participant=participant,
                registration=current_slot,
                details={
                    "observed_registrations": slots,
                    "current": {
                        "registration": current_slot,
                        "saliva_ids": current_record.config.saliva_ids,
                        "timestamp": current_record.registered_at,
                        "metadata_source_files": sorted(
                            current_record.metadata_source_files
                        ),
                    },
                    "previous": {
                        "registration": previous_slot,
                        "saliva_ids": previous_record.config.saliva_ids,
                        "timestamp": previous_record.registered_at,
                        "metadata_source_files": sorted(
                            previous_record.metadata_source_files
                        ),
                    },
                },
                proposed_action="reuse_registration",
                proposed_action_description=(
                    "The cohort-derived canonical order is retained. The metadata "
                    "event is mapped to the existing canonical registration and "
                    "does not create an additional canonical day."
                ),
            )
            if decision != "accept":
                unresolved.add((participant, current_record.observed_registration))
    return unresolved


def _canonical_days(
    protocol: Sequence[RegistrationConfig],
) -> dict[tuple[int, int], str]:
    days: dict[tuple[int, int], str] = {}
    day_number = 0
    for registration, config in enumerate(protocol, start=1):
        for registration_day in range(1, config.study_days + 1):
            day_number += 1
            days[(registration, registration_day)] = f"D{day_number}"
    return days


def _build_schedule(
    events: pd.DataFrame,
    *,
    registrations: list[RegistrationRecord],
    protocol: tuple[RegistrationConfig, ...],
    report: ConversionReport | None,
    manifest_supplied: bool,
) -> pd.DataFrame:
    day_by_registration = _canonical_days(protocol)
    participants = sorted(
        events["participant"].dropna().astype(str).unique(),
        key=str.casefold,
    )
    observed: dict[tuple[str, RegistrationConfig], list[RegistrationRecord]] = (
        defaultdict(list)
    )
    for record in registrations:
        observed[(record.participant, record.config)].append(record)

    rows = []
    for participant in participants:
        for registration, config in enumerate(protocol, start=1):
            records = observed[(participant, config)]
            if report is not None and manifest_supplied and not records:
                day_by_registration_values = [
                    day_by_registration[(registration, registration_day)]
                    for registration_day in range(1, config.study_days + 1)
                ]
                report.add_issue(
                    code="manifest_registration_missing",
                    message=(
                        "A manifest-defined registration is absent from participant "
                        f"logs: registration={registration!r}, "
                        f"study_name={config.study_name!r}."
                    ),
                    participant=participant,
                    registration=registration,
                    details={
                        "saliva_ids": config.saliva_ids,
                        "canonical_days": day_by_registration_values,
                    },
                    proposed_action="keep_missing_registration",
                    proposed_action_description=(
                        "Expected schedule rows are created with missing "
                        "registration timestamp and source provenance."
                    ),
                )
            registered_at = (
                min(record.registered_at for record in records) if records else pd.NaT
            )
            sources = tuple(
                dict.fromkeys(
                    source
                    for record in records
                    for source in sorted(record.source_files)
                )
            )
            possible_reregistration = any(
                record.possible_reregistration for record in records
            )
            for registration_day in range(1, config.study_days + 1):
                day = day_by_registration[(registration, registration_day)]
                for sample_position, sample_id in enumerate(config.saliva_ids, start=1):
                    rows.append(
                        {
                            "participant": participant,
                            "registration": registration,
                            "study_name": config.study_name,
                            "registration_day": registration_day,
                            "day": day,
                            "sample_position": sample_position,
                            "sample_id": sample_id,
                            "registered_at": registered_at,
                            "source_files": sources,
                            "study_days": config.study_days,
                            "saliva_times": config.saliva_times,
                            "saliva_absolute_times": config.saliva_absolute_times,
                            "possible_reregistration": possible_reregistration,
                        }
                    )
    return pd.DataFrame(rows)


def _protocol_report_entries(
    protocol: Sequence[RegistrationConfig],
    *,
    order_source: str,
) -> list[dict]:
    day_by_registration = _canonical_days(protocol)
    entries = []
    for registration, config in enumerate(protocol, start=1):
        entries.append(
            {
                "registration": registration,
                "study_name": config.study_name,
                "canonical_days": [
                    {
                        "registration_day": registration_day,
                        "day": day_by_registration[(registration, registration_day)],
                    }
                    for registration_day in range(1, config.study_days + 1)
                ],
                "study_days": config.study_days,
                "saliva_ids": list(config.saliva_ids),
                "saliva_times": list(config.saliva_times),
                "saliva_absolute_times": list(config.saliva_absolute_times),
                "check_duplicates": config.check_duplicates,
                "has_evening_salivette": config.has_evening_salivette,
                "order_source": order_source,
            }
        )
    return entries


def _config_from_payload(payload, *, strict: bool) -> RegistrationConfig | None:
    if not isinstance(payload, Mapping):
        return None
    saliva_ids = _parse_sequence(payload.get("saliva_ids"))
    if not saliva_ids:
        return None
    try:
        study_days = int(payload.get("study_days", 1))
    except (TypeError, ValueError):
        if strict:
            raise SchemaError(
                f"Invalid 'study_days' in study metadata: {payload.get('study_days')!r}"
            )
        return None
    if study_days < 1:
        raise SchemaError("'study_days' in study metadata must be at least 1.")
    raw_study_name = payload.get("study_name")
    study_name = (
        str(raw_study_name).strip()
        if raw_study_name is not None and str(raw_study_name).strip()
        else None
    )
    return RegistrationConfig(
        study_name=study_name,
        saliva_ids=saliva_ids,
        saliva_times=_parse_sequence(payload.get("saliva_times")),
        study_days=study_days,
        saliva_absolute_times=_parse_sequence(payload.get("saliva_absolute_times")),
        check_duplicates=_hashable_value(payload.get("check_duplicates")),
        has_evening_salivette=_hashable_value(payload.get("has_evening_salivette")),
    )


def _config_from_manifest(entry: Mapping, *, position: int) -> RegistrationConfig:
    if not isinstance(entry, Mapping):
        raise SchemaError(
            f"Protocol manifest entry {position} must be a mapping, got {type(entry).__name__}."
        )
    config = _config_from_payload(entry, strict=True)
    if config is None:
        raise SchemaError(
            f"Protocol manifest entry {position} requires non-empty 'saliva_ids'."
        )
    return config


def _parse_sequence(value) -> tuple[str, ...]:
    if value is None:
        return ()
    if isinstance(value, str):
        text = value.strip().strip("'\"")
        if text.startswith("[") and text.endswith("]"):
            text = text[1:-1]
        if not text:
            return ()
        values = text.split(",")
    elif isinstance(value, Sequence) and not isinstance(value, (bytes, bytearray)):
        values = value
    else:
        values = [value]
    return tuple(str(item).strip().strip("'\"") for item in values if str(item).strip())


def _payload_day(payload, key: str, *, default: int) -> int:
    if not isinstance(payload, Mapping):
        return default
    value = payload.get(key, default)
    if value in (None, ""):
        return default
    try:
        return int(value)
    except (TypeError, ValueError) as error:
        raise SchemaError(f"Invalid {key!r} in barcode payload: {value!r}.") from error


def _canonical_payload(payload) -> str:
    try:
        return json.dumps(payload, sort_keys=True, separators=(",", ":"))
    except TypeError:
        return repr(payload)


def _hashable_value(value):
    if isinstance(value, list):
        return tuple(_hashable_value(item) for item in value)
    if isinstance(value, Mapping):
        return tuple(
            (key, _hashable_value(item)) for key, item in sorted(value.items())
        )
    return value


def _validate_errors(errors: str) -> None:
    if errors not in {"raise", "warn"}:
        raise ValueError("'errors' must be one of {'raise', 'warn'}.")
