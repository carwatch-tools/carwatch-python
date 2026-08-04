"""Load raw log files exported by the CARWatch app."""

from __future__ import annotations

import json
import re
import warnings
import zipfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from io import TextIOWrapper
from pathlib import Path
from typing import Literal, TypeAlias, overload

import pandas as pd

from carwatch.exceptions import LogParseError

PathLike: TypeAlias = str | Path
ErrorHandling: TypeAlias = Literal["raise", "warn", "ignore"]

_ENTRY_START = re.compile(r"^\d+;")
_ACTION = re.compile(r"^[a-z][a-z0-9_]*$")
_DATE_TOKEN = re.compile(r"^\d{8}$")
_COLUMNS = [
    "participant",
    "date",
    "timestamp",
    "timestamp_ms",
    "action",
    "payload",
    "source_file",
]
_SOURCE_AUDIT_COLUMNS = [
    "participant",
    "participant_folder",
    "source",
    "archive_member",
    "logical_source_file",
    "raw_event_count",
    "status",
    "reason",
]


@dataclass(frozen=True)
class _SelectedSource:
    participant: str
    path: Path
    archive_member: str | None = None

    @property
    def logical_source_file(self) -> str:
        if self.archive_member is not None:
            return Path(self.archive_member).name
        return self.path.name


def load_raw_logs(
    path: PathLike | Sequence[PathLike],
    *,
    tz: str = "Europe/Berlin",
    errors: ErrorHandling = "raise",
) -> pd.DataFrame:
    """Load explicitly supplied CARWatch log files.

    Use this function when the relevant files or archives are already known.
    Directories are inspected one level deep. For study directories containing
    one nested folder per participant, use
    :func:`load_raw_logs_from_participant_folders` instead.

    Parameters
    ----------
    path
        CSV file, ZIP archive, directory, or sequence of such paths. ZIP
        archives are read in memory and are not extracted. All visible CSV
        members of an explicitly supplied ZIP archive are loaded.
    tz
        Timezone used to represent the Unix timestamps in the log.
    errors
        How invalid JSON payloads are handled: ``"raise"`` stops loading,
        ``"warn"`` retains the affected event and emits a warning, and
        ``"ignore"`` retains it silently. Non-monotonic source order is
        retained and reported as a warning unless errors are ignored because
        downstream conversion sorts events by timestamp.

    Returns
    -------
    pandas.DataFrame
        One row per raw log event, indexed by ``participant``, ``date``, and
        timezone-aware ``timestamp``. The ``payload`` column contains parsed
        dictionaries. ``participant`` and the file-level ``date`` are parsed
        from CARWatch filenames; timestamps always come from the log content.

    Notes
    -----
    This function does not remove copies of the same event. Registration-aware
    conversion removes exact CSV/ZIP event copies while retaining their source
    provenance.

    Examples
    --------
    Known log files and archives can be supplied directly:

    >>> paths = ["logs/vp01.csv", "logs/vp02.zip"]
    >>> raw_logs = cw.io.load_raw_logs(paths)

    """
    _validate_errors(errors)
    paths = _normalize_paths(path)
    frames: list[pd.DataFrame] = []
    for current_path in paths:
        frames.extend(_load_path(current_path, tz=tz, errors=errors))

    return _finalize_raw_logs(frames)


@overload
def load_raw_logs_from_participant_folders(
    participant_folders: Mapping[str, PathLike],
    *,
    tz: str = "Europe/Berlin",
    errors: ErrorHandling = "raise",
    create_report: Literal[False] = False,
) -> pd.DataFrame: ...


@overload
def load_raw_logs_from_participant_folders(
    participant_folders: Mapping[str, PathLike],
    *,
    tz: str = "Europe/Berlin",
    errors: ErrorHandling = "raise",
    create_report: Literal[True],
) -> tuple[pd.DataFrame, pd.DataFrame]: ...


def load_raw_logs_from_participant_folders(
    participant_folders: Mapping[str, PathLike],
    *,
    tz: str = "Europe/Berlin",
    errors: ErrorHandling = "raise",
    create_report: bool = False,
) -> pd.DataFrame | tuple[pd.DataFrame, pd.DataFrame]:
    """Load mixed CARWatch exports from one folder per participant.

    The caller supplies the participant identifiers explicitly. This keeps
    study-specific folder conventions outside the package while making the
    common nested CSV/ZIP layout reproducible. Each participant folder is
    searched recursively.

    Extracted combined CSV exports whose filename identifies the expected
    participant are preferred. When none exist, matching combined CSV members
    are read directly from ZIP archives. Generic daily files such as
    ``carwatch_20250515.csv`` are excluded because they do not independently
    identify a participant. Files naming another participant are also excluded.
    Repeated logical filenames are selected once using deterministic path order.

    Parameters
    ----------
    participant_folders
        Mapping from the exact participant identifier used in CARWatch
        filenames to that participant's folder. For example,
        ``{"vp01": Path("logs/01_WE31")}``. Mapping keys are compared to
        filename identifiers case-insensitively but are preserved in the audit.
    tz
        Timezone used to represent Unix timestamps from the logs.
    errors
        How invalid JSON payloads are handled: ``"raise"``, ``"warn"``, or
        ``"ignore"``. Non-monotonic source order is warning-only.
    create_report
        Return a source-selection audit together with the events.

    Returns
    -------
    pandas.DataFrame or tuple[pandas.DataFrame, pandas.DataFrame]
        Raw events in the same format as :func:`load_raw_logs`. With
        ``create_report=True``, the second element contains one row per selected
        or excluded source with ``participant``, ``participant_folder``,
        ``source``, ``archive_member``, ``logical_source_file``, ``status``,
        ``reason``, and ``raw_event_count``. ``raw_event_count`` is the number
        of raw events read from each selected source; it is missing for excluded
        sources. Reasons distinguish selected extracted CSVs, ZIP fallbacks,
        duplicates, participant mismatches, unidentifiable daily files, and
        archives not needed because extracted CSVs were available.

    Raises
    ------
    TypeError
        If ``participant_folders`` is not a mapping.
    ValueError
        If participant identifiers are empty or duplicated
        case-insensitively.
    FileNotFoundError
        If a participant folder is missing or contains no matching combined
        CARWatch export.

    Examples
    --------
    Study-specific folder names are converted to participant identifiers before
    calling the loader:

    >>> folders = {"vp01": "logs/01_WE31", "vp02": "logs/02_MU02"}
    >>> raw_logs, source_audit = cw.io.load_raw_logs_from_participant_folders(
    ...     folders, create_report=True
    ... )

    """
    _validate_errors(errors)
    folders = _normalize_participant_folders(participant_folders)
    selected: list[_SelectedSource] = []
    audit_rows: list[dict[str, object]] = []
    missing: list[str] = []
    for participant, folder in folders:
        participant_sources, participant_audit = _select_participant_sources(
            participant,
            folder,
        )
        selected.extend(participant_sources)
        audit_rows.extend(participant_audit)
        if not participant_sources:
            missing.append(participant)

    if missing:
        raise FileNotFoundError(
            f"No matching combined CARWatch export found for participants: {missing}."
        )

    loaded_sources = [
        (source, _load_selected_source(source, tz=tz, errors=errors))
        for source in selected
    ]
    frames = [frame for _, frame in loaded_sources]
    result = _finalize_raw_logs(frames)
    if not create_report:
        return result
    event_counts = {
        (source.participant, str(source.path), source.archive_member): len(frame)
        for source, frame in loaded_sources
    }
    for row in audit_rows:
        key = (row["participant"], row["source"], row["archive_member"])
        row["raw_event_count"] = event_counts.get(key, pd.NA)
    audit = pd.DataFrame(audit_rows, columns=_SOURCE_AUDIT_COLUMNS)
    audit = audit.sort_values(
        ["participant", "status", "source", "archive_member"],
        key=lambda values: values.astype("string").str.casefold(),
        kind="stable",
        na_position="last",
    ).reset_index(drop=True)
    audit["raw_event_count"] = pd.array(audit["raw_event_count"], dtype="Int64")
    # for column in _SOURCE_AUDIT_COLUMNS[:-1]:
    #    audit[column] = pd.array(audit[column], dtype="string")
    audit = audit[_SOURCE_AUDIT_COLUMNS]
    return result, audit


def _normalize_participant_folders(
    participant_folders: Mapping[str, PathLike],
) -> list[tuple[str, Path]]:
    if not isinstance(participant_folders, Mapping):
        raise TypeError("'participant_folders' must be a mapping.")
    if not participant_folders:
        raise ValueError("At least one participant folder must be supplied.")

    normalized: list[tuple[str, Path]] = []
    identifiers: dict[str, str] = {}
    for participant, folder in participant_folders.items():
        identifier = str(participant).strip()
        if not identifier:
            raise ValueError("Participant identifiers must not be empty.")
        normalized_identifier = identifier.casefold()
        previous = identifiers.get(normalized_identifier)
        if previous is not None:
            raise ValueError(
                "Participant identifiers must be unique case-insensitively; "
                f"found {previous!r} and {identifier!r}."
            )
        path = Path(folder)
        if not path.exists():
            raise FileNotFoundError(
                f"Participant folder does not exist: participant={identifier!r}, "
                f"folder={path}."
            )
        if not path.is_dir():
            raise FileNotFoundError(
                f"Participant folder is not a directory: participant={identifier!r}, "
                f"folder={path}."
            )
        identifiers[normalized_identifier] = identifier
        normalized.append((identifier, path))
    return sorted(normalized, key=lambda item: item[0].casefold())


def _select_participant_sources(
    participant: str,
    folder: Path,
) -> tuple[list[_SelectedSource], list[dict[str, object]]]:
    files = sorted(
        (
            path
            for path in folder.rglob("*")
            if path.is_file()
            and path.suffix.lower() in {".csv", ".zip"}
            and not _is_hidden(str(path.relative_to(folder)))
        ),
        key=lambda path: str(path).casefold(),
    )
    audit: list[dict[str, object]] = []
    extracted: list[_SelectedSource] = []
    archives: list[Path] = []
    for path in files:
        if path.suffix.lower() == ".zip":
            archives.append(path)
            continue
        source_participant, _ = _metadata_from_filename(path.name)
        if source_participant is None:
            audit.append(
                _source_audit_row(
                    participant,
                    folder,
                    path,
                    reason="missing_participant_identifier",
                )
            )
        elif source_participant.casefold() != participant.casefold():
            audit.append(
                _source_audit_row(
                    participant,
                    folder,
                    path,
                    logical_source_file=path.name,
                    reason="participant_mismatch",
                )
            )
        else:
            extracted.append(_SelectedSource(participant, path))

    if extracted:
        selected, selection_audit = _deduplicate_sources(
            extracted,
            folder=folder,
            selected_reason="selected_extracted_csv",
        )
        audit.extend(selection_audit)
        audit.extend(
            _source_audit_row(
                participant,
                folder,
                archive,
                reason="zip_not_needed",
            )
            for archive in archives
        )
        return selected, audit

    archive_sources, archive_audit = _zip_participant_sources(
        participant,
        folder,
        archives,
    )
    audit.extend(archive_audit)
    selected, selection_audit = _deduplicate_sources(
        archive_sources,
        folder=folder,
        selected_reason="selected_zip_fallback",
    )
    audit.extend(selection_audit)
    return selected, audit


def _zip_participant_sources(
    participant: str,
    folder: Path,
    archives: Sequence[Path],
) -> tuple[list[_SelectedSource], list[dict[str, object]]]:
    sources: list[_SelectedSource] = []
    audit: list[dict[str, object]] = []
    for path in archives:
        with zipfile.ZipFile(path) as archive:
            entries = sorted(
                (
                    entry
                    for entry in archive.infolist()
                    if not entry.is_dir()
                    and entry.filename.lower().endswith(".csv")
                    and not _is_hidden(entry.filename)
                ),
                key=lambda entry: entry.filename.casefold(),
            )
        for entry in entries:
            source_participant, _ = _metadata_from_filename(entry.filename)
            if source_participant is None:
                audit.append(
                    _source_audit_row(
                        participant,
                        folder,
                        path,
                        archive_member=entry.filename,
                        reason="missing_participant_identifier",
                    )
                )
            elif source_participant.casefold() != participant.casefold():
                audit.append(
                    _source_audit_row(
                        participant,
                        folder,
                        path,
                        archive_member=entry.filename,
                        logical_source_file=Path(entry.filename).name,
                        reason="participant_mismatch",
                    )
                )
            else:
                sources.append(
                    _SelectedSource(
                        participant=participant,
                        path=path,
                        archive_member=entry.filename,
                    )
                )
    return sources, audit


def _deduplicate_sources(
    sources: Sequence[_SelectedSource],
    *,
    folder: Path,
    selected_reason: str,
) -> tuple[list[_SelectedSource], list[dict[str, object]]]:
    selected: list[_SelectedSource] = []
    audit: list[dict[str, object]] = []
    seen: set[str] = set()
    for source in sorted(
        sources,
        key=lambda item: (
            item.logical_source_file.casefold(),
            str(item.path).casefold(),
            (item.archive_member or "").casefold(),
        ),
    ):
        logical_key = source.logical_source_file.casefold()
        is_duplicate = logical_key in seen
        if not is_duplicate:
            seen.add(logical_key)
            selected.append(source)
        audit.append(
            _source_audit_row(
                source.participant,
                folder,
                source.path,
                archive_member=source.archive_member,
                logical_source_file=source.logical_source_file,
                status="excluded" if is_duplicate else "selected",
                reason="duplicate_logical_source" if is_duplicate else selected_reason,
            )
        )
    return selected, audit


def _source_audit_row(
    participant: str,
    folder: Path,
    source: Path,
    *,
    archive_member: str | None = None,
    logical_source_file: str | None = None,
    status: str = "excluded",
    reason: str,
) -> dict[str, object]:
    return {
        "participant": participant,
        "participant_folder": str(folder),
        "source": str(source),
        "archive_member": archive_member,
        "logical_source_file": logical_source_file,
        "status": status,
        "reason": reason,
        "raw_event_count": pd.NA,
    }


def _load_selected_source(
    source: _SelectedSource,
    *,
    tz: str,
    errors: ErrorHandling,
) -> pd.DataFrame:
    if source.archive_member is None:
        return _load_text(
            source.path.read_text(encoding="utf-8-sig"),
            source.path.name,
            tz=tz,
            errors=errors,
        )
    with zipfile.ZipFile(source.path) as archive:
        with archive.open(source.archive_member) as raw_file:
            with TextIOWrapper(raw_file, encoding="utf-8-sig") as text_file:
                text = text_file.read()
    return _load_text(
        text,
        f"{source.path.name}!{source.archive_member}",
        tz=tz,
        errors=errors,
    )


def _finalize_raw_logs(frames: Sequence[pd.DataFrame]) -> pd.DataFrame:
    if not frames:
        return _empty_raw_logs()
    result = pd.concat(frames, ignore_index=True)
    result = result.sort_values(
        ["participant", "timestamp", "source_file"],
        kind="stable",
        na_position="last",
    )
    result = result.set_index(["participant", "date", "timestamp"])
    return result[["action", "payload", "timestamp_ms", "source_file"]]


def _empty_raw_logs() -> pd.DataFrame:
    result = pd.DataFrame(columns=_COLUMNS)
    result = result.set_index(["participant", "date", "timestamp"])
    return result[["action", "payload", "timestamp_ms", "source_file"]]


def _normalize_paths(path: PathLike | Sequence[PathLike]) -> list[Path]:
    if isinstance(path, (str, Path)):
        paths = [Path(path)]
    else:
        paths = [Path(item) for item in path]
    if not paths:
        raise ValueError("At least one log path must be supplied.")
    return paths


def _load_path(path: Path, *, tz: str, errors: ErrorHandling) -> list[pd.DataFrame]:
    if not path.exists():
        raise FileNotFoundError(f"Log path does not exist: {path}")
    if path.is_dir():
        files = [
            item
            for item in sorted(path.iterdir())
            if item.is_file()
            and item.suffix.lower() in {".csv", ".zip"}
            and not _is_hidden(item.name)
        ]
        if not files:
            raise FileNotFoundError(f"No CSV or ZIP log files found in: {path}")
        frames: list[pd.DataFrame] = []
        for file_path in files:
            frames.extend(_load_path(file_path, tz=tz, errors=errors))
        return frames
    if path.suffix.lower() == ".csv":
        return [
            _load_text(
                path.read_text(encoding="utf-8-sig"), path.name, tz=tz, errors=errors
            )
        ]
    if path.suffix.lower() == ".zip":
        return _load_zip(path, tz=tz, errors=errors)
    raise ValueError(f"Unsupported log file extension: {path.suffix}")


def _load_zip(path: Path, *, tz: str, errors: ErrorHandling) -> list[pd.DataFrame]:
    frames: list[pd.DataFrame] = []
    with zipfile.ZipFile(path) as archive:
        entries = [
            entry
            for entry in archive.infolist()
            if not entry.is_dir()
            and entry.filename.lower().endswith(".csv")
            and not _is_hidden(entry.filename)
        ]
        for entry in sorted(entries, key=lambda item: item.filename):
            with archive.open(entry) as raw_file:
                with TextIOWrapper(raw_file, encoding="utf-8-sig") as text_file:
                    text = text_file.read()
            frames.append(
                _load_text(text, f"{path.name}!{entry.filename}", tz=tz, errors=errors)
            )
    if not frames:
        raise FileNotFoundError(f"No CSV log files found in ZIP archive: {path}")
    return frames


def _load_text(
    text: str, source_file: str, *, tz: str, errors: ErrorHandling
) -> pd.DataFrame:
    raw_entries = _split_entries(text)
    rows = [
        _parse_entry(
            entry, source_file=source_file, event_index=index, tz=tz, errors=errors
        )
        for index, entry in enumerate(raw_entries)
    ]
    result = pd.DataFrame(rows)
    if result.empty:
        return pd.DataFrame(columns=_COLUMNS)

    if not result["timestamp_ms"].is_monotonic_increasing and errors != "ignore":
        warnings.warn(
            f"Timestamps are not monotonically increasing in {source_file}; "
            "events are retained and will be sorted during conversion.",
            UserWarning,
            stacklevel=3,
        )

    participant, file_date = _metadata_from_filename(source_file)
    result.insert(0, "participant", participant)
    if file_date is None:
        file_date = result["timestamp"].iloc[0].normalize()
    else:
        file_date = pd.Timestamp(file_date, tz=tz)
    result.insert(1, "date", file_date)
    return result[_COLUMNS]


def _split_entries(text: str) -> list[str]:
    entries: list[str] = []
    current: list[str] = []
    for line in text.splitlines():
        if _ENTRY_START.match(line):
            if current:
                entries.append("\n".join(current))
            current = [line]
        elif current:
            current.append(line)
    if current:
        entries.append("\n".join(current))
    return entries


def _parse_entry(
    entry: str,
    *,
    source_file: str,
    event_index: int,
    tz: str,
    errors: ErrorHandling,
) -> dict:
    parts = entry.split(";", maxsplit=3)
    if len(parts) < 3:
        raise LogParseError(f"Invalid log entry in {source_file}: {entry!r}")

    timestamp_raw = parts[0]
    if len(parts) == 4:
        _, action, payload_raw = parts[1:]
    elif _ACTION.fullmatch(parts[1]):
        action, payload_raw = parts[1:]
    else:
        _, action = parts[1:]
        payload_raw = "{}"

    try:
        timestamp_ms = int(timestamp_raw)
    except ValueError as exc:
        raise LogParseError(
            f"Invalid Unix timestamp in {source_file}: {timestamp_raw!r}"
        ) from exc

    payload = _parse_payload(
        payload_raw, source_file=source_file, event_index=event_index, errors=errors
    )
    timestamp = pd.to_datetime(timestamp_ms, unit="ms", utc=True).tz_convert(tz)
    return {
        "timestamp": timestamp,
        "timestamp_ms": timestamp_ms,
        "action": action,
        "payload": payload,
        "source_file": source_file,
    }


def _parse_payload(
    payload_raw: str,
    *,
    source_file: str,
    event_index: int,
    errors: ErrorHandling,
) -> dict | None:
    try:
        payload = json.loads(payload_raw)
    except json.JSONDecodeError as exc:
        _handle_error(
            f"Invalid JSON payload in {source_file}, event {event_index}: {exc.msg}",
            errors=errors,
            exception=exc,
        )
        return None
    if not isinstance(payload, dict):
        _handle_error(
            f"JSON payload in {source_file}, event {event_index} is not an object.",
            errors=errors,
        )
        return None
    return payload


def _metadata_from_filename(
    source_file: str,
) -> tuple[str | None, str | None]:
    file_name = Path(source_file.split("!", maxsplit=1)[-1]).name
    stem = re.sub(r"\.csv$", "", file_name, flags=re.IGNORECASE)
    stem = re.sub(r"^carwatch_", "", stem, flags=re.IGNORECASE)
    parts = stem.split("_")
    has_date = bool(parts and _DATE_TOKEN.fullmatch(parts[-1]))
    date = _date_token_to_iso(parts[-1]) if has_date else None
    content = parts[:-1] if has_date else parts
    if len(content) >= 2:
        return "_".join(content[1:]), date
    if content:
        return content[0], date
    return None, date


def _date_token_to_iso(value: str) -> str:
    return f"{value[:4]}-{value[4:6]}-{value[6:]}"


def _is_hidden(file_name: str) -> bool:
    parts = Path(file_name.replace("\\", "/")).parts
    return any(part.startswith(".") or part == "__MACOSX" for part in parts)


def _validate_errors(errors: str) -> None:
    if errors not in {"raise", "warn", "ignore"}:
        raise ValueError("'errors' must be one of {'raise', 'warn', 'ignore'}.")


def _handle_error(
    message: str,
    *,
    errors: ErrorHandling,
    exception: Exception | None = None,
) -> None:
    if errors == "raise":
        raise LogParseError(message) from exception
    if errors == "warn":
        warnings.warn(message, UserWarning, stacklevel=3)
