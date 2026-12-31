"""Structured issue reporting for raw-log conversion."""

from __future__ import annotations

import hashlib
import json
import warnings
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import date, datetime
from typing import Any

import pandas as pd

from carwatch.exceptions import SchemaError

_COHORT_PARTICIPANT = "__cohort__"
_ISSUE_CODE_PRIORITY = {
    code: priority
    for priority, code in enumerate(
        [
            "invalid_study_metadata",
            "scan_before_registration_metadata",
            "ambiguous_protocol_order",
            "cyclic_protocol_order",
            "registration_order_violation",
            "manifest_registration_missing",
            "invalid_day_expected",
            "multiple_collection_dates",
            "possible_reregistration",
            "missing_awakening_time",
            "expected_sample_not_in_active_metadata",
            "duplicate_scheduled_sample_events",
            "non_increasing_sampling_times",
            "missing_scheduled_sample_event",
        ]
    )
}
_ISSUE_COLUMNS = [
    "registration",
    "registration_day",
    "sample_position",
    "issue_id",
    "message",
    "details",
    "proposed_action",
    "proposed_action_description",
    "resolution_status",
    "user_decision",
    "user_decision_value",
]
_ISSUE_INDEX = ["participant", "day", "sample_id", "code"]
_ALLOWED_USER_DECISIONS = {
    "accept",
    "keep",
    "drop_sample",
    "drop_day",
    "drop_participant",
    "override_expected_sample",
    "change",
}
_COLLECTION_DATE_MODES = {
    "use_earliest_collection_date",
    "use_latest_collection_date",
}
_LEGACY_DIARY_ACTIONS = {
    "patch_sampling_time",
    "patch_awakening_time",
}
_DROP_DECISIONS = {"drop_participant", "drop_day", "drop_sample"}
# Issue codes whose ID a correction of one day's scans can change on that day.
_DAY_SCAN_ISSUE_CODES = {
    "duplicate_scheduled_sample_events",
    "missing_awakening_time",
    "missing_scheduled_sample_event",
    "non_increasing_sampling_times",
}


class _RejectedDecisionWarning(UserWarning):
    """Warning about a submitted decision that was not applied.

    It carries the issue IDs, so that the issue editor can show these rows.
    """

    # The defaults let pickle rebuild the warning from its message.
    def __init__(self, message: str, issue_ids: Sequence[str] = (), reason: str = ""):
        super().__init__(message)
        self.issue_ids = [str(issue_id) for issue_id in issue_ids]
        self.reason = reason


class IssueDecision(str):
    """A decision action carrying an optional parameter value."""

    value: str

    issue_id: str

    def __new__(cls, action: str = "", value: str = "", issue_id: str = ""):
        instance = super().__new__(cls, action)
        instance.value = value
        instance.issue_id = issue_id
        return instance


def handle_conversion_issue(
    message: str,
    *,
    errors: str,
    report: ConversionReport | None = None,
    code: str | None = None,
    participant: str | None = None,
    registration: int | None = None,
    registration_day: int | None = None,
    day: str | None = None,
    sample_position: int | None = None,
    sample_id: str | None = None,
    details: Mapping | None = None,
    proposed_action: str = "",
    proposed_action_description: str = "",
    default_user_decision: str = "accept",
) -> IssueDecision:
    """Record, raise, or warn about one conversion issue."""
    decision = IssueDecision()
    if report is not None and code is not None:
        decision = report.add_issue(
            code=code,
            message=message,
            participant=participant,
            registration=registration,
            registration_day=registration_day,
            day=day,
            sample_position=sample_position,
            sample_id=sample_id,
            details=details,
            proposed_action=proposed_action,
            proposed_action_description=proposed_action_description,
            default_user_decision=default_user_decision,
        )
    if decision:
        return decision
    if errors == "raise":
        raise SchemaError(message)
    warnings.warn(message, UserWarning, stacklevel=3)
    return decision


@dataclass
class ConversionReport:
    """Collect deterministic conversion issues and match user decisions."""

    input_event_count: int
    input_participant_count: int
    input_source_file_count: int
    decisions: dict[str, IssueDecision] = field(default_factory=dict)
    decision_contexts: dict[str, dict[str, Any]] = field(default_factory=dict)
    drop_participants: set[str] = field(default_factory=set)
    drop_days: set[tuple[str, str]] = field(default_factory=set)
    drop_samples: set[tuple[str, str, str]] = field(default_factory=set)
    collection_date_changes: dict[tuple[str, str], str] = field(default_factory=dict)
    issues: list[dict[str, Any]] = field(default_factory=list)
    moved_days: set[tuple[str, str]] = field(default_factory=set)
    assigned_samples: set[tuple[str, str, str]] = field(default_factory=set)
    _issue_occurrences: Counter[str] = field(default_factory=Counter)
    _encountered_decisions: set[str] = field(default_factory=set)
    # Submitted decisions that were applied or reported as not applied.
    _handled_decisions: set[str] = field(default_factory=set)
    # The scans that conversion kept, with the index of their raw event.
    kept_scans: pd.DataFrame = field(default_factory=pd.DataFrame)
    # Per submitted override: the event of its scan and the sample that the scan
    # had before unresolved scans were left out.
    override_scans: dict[str, tuple[object, str]] = field(default_factory=dict)
    # Per scan event, including those left out: the sample that it has now.
    scan_samples: dict[object, str] = field(default_factory=dict)

    @classmethod
    def from_raw_logs(
        cls,
        frame: pd.DataFrame,
        *,
        issue_decisions: pd.DataFrame | None = None,
    ) -> ConversionReport:
        """Initialize input counts and optional decisions."""
        participant_count = (
            frame["participant"].dropna().astype(str).nunique()
            if "participant" in frame
            else 0
        )
        source_count = (
            frame["source_file"].dropna().astype(str).nunique()
            if "source_file" in frame
            else 0
        )
        (
            decisions,
            decision_contexts,
            drop_participants,
            drop_days,
            drop_samples,
            collection_date_changes,
        ) = _decision_state(issue_decisions)
        return cls(
            input_event_count=len(frame),
            input_participant_count=int(participant_count),
            input_source_file_count=int(source_count),
            decisions=decisions,
            decision_contexts=decision_contexts,
            drop_participants=drop_participants,
            drop_days=drop_days,
            drop_samples=drop_samples,
            collection_date_changes=collection_date_changes,
        )

    def collection_date_target(
        self,
        participant: str,
        timestamp: pd.Timestamp,
    ) -> str | None:
        """Return a manually assigned canonical day for a collection date."""
        return self.collection_date_changes.get(
            (str(participant), timestamp.strftime("%Y-%m-%d"))
        )

    def add_issue(
        self,
        *,
        code: str,
        message: str,
        proposed_action: str,
        proposed_action_description: str,
        participant: str | None = None,
        registration: int | None = None,
        registration_day: int | None = None,
        day: str | None = None,
        sample_position: int | None = None,
        sample_id: str | None = None,
        details: Mapping[str, Any] | None = None,
        default_user_decision: str = "accept",
    ) -> IssueDecision:
        """Add one issue and return its user decision, if supplied."""
        participant = participant or _COHORT_PARTICIPANT
        json_details = json.dumps(
            _json_safe(dict(details or {})),
            sort_keys=True,
            separators=(",", ":"),
        )
        identity = {
            "participant": participant,
            "registration": registration,
            "registration_day": registration_day,
            "day": day,
            "sample_position": sample_position,
            "sample_id": sample_id,
            "code": code,
            "details": json_details,
        }
        base_id = hashlib.sha256(
            json.dumps(identity, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest()[:16]
        self._issue_occurrences[base_id] += 1
        issue_id = f"{base_id}-{self._issue_occurrences[base_id]}"
        explicit_decision = self.decisions.get(issue_id, IssueDecision())
        if explicit_decision:
            self._encountered_decisions.add(issue_id)
        decision = explicit_decision or self._covering_drop(participant, day, sample_id)
        # A submitted awakening time of this day whose issue ID changed. It is
        # applied or rejected later, so the issue must not fail the conversion.
        pending = IssueDecision()
        if not decision and code == "missing_awakening_time":
            pending = self._pending_awakening_time(participant, day)
        if explicit_decision:
            resolution_status = "resolved"
        elif decision:
            resolution_status = "superseded"
        else:
            resolution_status = "unresolved"
        self.issues.append(
            {
                "participant": participant,
                "registration": registration,
                "registration_day": registration_day,
                "day": day,
                "sample_position": sample_position,
                "sample_id": sample_id,
                "code": code,
                "issue_id": issue_id,
                "message": " ".join(str(message).split()),
                "details": json_details,
                "proposed_action": proposed_action,
                "proposed_action_description": proposed_action_description,
                "resolution_status": resolution_status,
                "user_decision": str(explicit_decision or default_user_decision),
                "user_decision_value": explicit_decision.value,
            }
        )
        return decision or pending

    def _pending_awakening_time(
        self, participant: str, day: str | None
    ) -> IssueDecision:
        """Return a submitted awakening time of another issue ID for this day."""
        for issue_id, context in self.decision_contexts.items():
            if (
                self.decisions[issue_id] == "change"
                and context.get("code") == "missing_awakening_time"
                and context.get("participant") == participant
                and context.get("day") == day
            ):
                return self.decisions[issue_id]
        return IssueDecision()

    def unreproduced_awakening_decisions(
        self,
    ) -> list[tuple[IssueDecision, dict[str, Any]]]:
        """Return awakening-time decisions whose issue was not reproduced."""
        self.validate_decisions_encountered()
        return [
            (decision, {**self.decision_contexts[issue_id], "issue_id": issue_id})
            for issue_id, decision in sorted(self.decisions.items())
            if decision in {"accept", "change"}
            and self.decision_contexts[issue_id].get("code") == "missing_awakening_time"
            and issue_id not in self._encountered_decisions
        ]

    def mark_handled(self, *issue_ids: str) -> None:
        """Record decisions that were applied or reported as not applied.

        Every code that applies a decision has to call this. An entered decision
        that is not marked is reported by :meth:`unhandled_decisions`.
        """
        self._handled_decisions.update(str(issue_id) for issue_id in issue_ids)

    def unhandled_decisions(
        self,
    ) -> list[tuple[str, IssueDecision, dict[str, Any]]]:
        """Return the submitted decisions that nothing has handled.

        ``keep`` asks for nothing and is not returned.
        """
        return [
            (issue_id, decision, self.decision_contexts[issue_id])
            for issue_id, decision in sorted(self.decisions.items())
            if decision != "keep" and issue_id not in self._handled_decisions
        ]

    def was_reproduced(self, issue_id: str) -> bool:
        """Whether the issue of a submitted decision is part of this pass."""
        return issue_id in self._encountered_decisions

    def is_replaced(self, context: Mapping[str, Any], decision: IssueDecision) -> bool:
        """Whether a decision on a current issue replaces a lost one."""
        return any(
            issue["resolution_status"] == "resolved"
            for issue in _replacements(self.issues, context, decision)
        )

    def mark_unresolved(self, issue_id: str) -> None:
        """Show the issue of a decision that was not applied as open."""
        for issue in self.issues:
            if issue["issue_id"] == issue_id:
                issue["resolution_status"] = "unresolved"

    def awakening_issues(self, participant: str, day: str) -> list[dict[str, Any]]:
        """Return the reported missing-awakening issues of one participant day."""
        return [
            issue
            for issue in self.issues
            if issue["code"] == "missing_awakening_time"
            and issue["participant"] == participant
            and issue["day"] == day
        ]

    def _covering_drop(
        self, participant: str, day: str | None, sample_id: str | None
    ) -> IssueDecision:
        """Return the submitted drop covering an issue with this context, if any."""
        if participant in self.drop_participants:
            return IssueDecision("drop_participant")
        if (participant, day) in self.drop_days:
            return IssueDecision("drop_day")
        if (participant, day, sample_id) in self.drop_samples:
            return IssueDecision("drop_sample")
        return IssueDecision()

    def unreproduced_drops(self) -> list[tuple[str, dict[str, Any]]]:
        """Return submitted drops whose issue was not reproduced in this pass.

        A submitted correction can change the details, and thus the ID, of an
        issue that carries a drop. The drop then has to be applied from the
        context of the submitted row.
        """
        self.validate_decisions_encountered()
        return [
            (str(decision), {**self.decision_contexts[issue_id], "issue_id": issue_id})
            for issue_id, decision in sorted(self.decisions.items())
            if decision in _DROP_DECISIONS
            and issue_id not in self._encountered_decisions
        ]

    def reject_drop(self, target: tuple, *, issue_id: str | None = None) -> None:
        """Stop reporting issues as covered by a drop that was not applied.

        ``target`` is ``(participant,)``, ``(participant, day)``, or
        ``(participant, day, sample_id)``.
        """
        if len(target) == 1:
            self.drop_participants.discard(target[0])
        elif len(target) == 2:
            self.drop_days.discard(target)
        else:
            self.drop_samples.discard(target)
        for issue in self.issues:
            if issue["issue_id"] == issue_id or (
                issue["resolution_status"] == "superseded"
                and not self._covering_drop(
                    issue["participant"], issue["day"], issue["sample_id"]
                )
            ):
                issue["resolution_status"] = "unresolved"

    def validate_decisions_encountered(self) -> None:
        """Reject decisions that do not belong to the current raw logs."""
        stale = sorted(
            issue_id
            for issue_id in set(self.decisions).difference(self._encountered_decisions)
            if not self._decision_was_superseded(issue_id)
        )
        if stale:
            raise ValueError(
                "Issue decisions contain IDs that were not reproduced from the "
                f"current raw logs: {stale}."
            )

    def _decision_was_superseded(self, issue_id: str) -> bool:
        stale = self.decision_contexts.get(issue_id, {})
        stale_code = str(stale.get("code", ""))
        for encountered_id in self._encountered_decisions:
            upstream = self.decision_contexts.get(encountered_id, {})
            decision = self.decisions[encountered_id]
            if _can_supersede(
                upstream=upstream,
                decision=decision,
                stale=stale,
                stale_code=stale_code,
                stale_is_drop=self.decisions[issue_id] in _DROP_DECISIONS,
            ):
                return True
        return False

    def finalize(
        self,
        *,
        output_participant_count: int,
        canonical_day_count: int,
        expected_sample_position_count: int,
        recorded_sample_event_count: int,
    ) -> dict[str, Any]:
        """Return the public report dictionary."""
        self.validate_decisions_encountered()
        return {
            "summary": {
                "input_event_count": int(self.input_event_count),
                "input_participant_count": int(self.input_participant_count),
                "input_source_file_count": int(self.input_source_file_count),
                "output_participant_count": int(output_participant_count),
                "canonical_day_count": int(canonical_day_count),
                "expected_sample_position_count": int(expected_sample_position_count),
                "recorded_sample_event_count": int(recorded_sample_event_count),
                "issue_count": len(self.issues),
            },
            "issues": self.issue_frame(),
        }

    def issue_frame(self) -> pd.DataFrame:
        """Return issues in their editable tabular representation."""
        if not self.issues:
            frame = pd.DataFrame(columns=[*_ISSUE_INDEX, *_ISSUE_COLUMNS])
        else:
            frame = pd.DataFrame(self.issues)
        frame = _sort_issue_frame(frame)
        frame = frame.set_index(_ISSUE_INDEX).reindex(columns=_ISSUE_COLUMNS)
        frame.index = pd.MultiIndex.from_arrays(
            [
                pd.array(frame.index.get_level_values("participant"), dtype="string"),
                pd.array(frame.index.get_level_values("day"), dtype="string"),
                pd.array(frame.index.get_level_values("sample_id"), dtype="string"),
                pd.array(frame.index.get_level_values("code"), dtype="string"),
            ],
            names=_ISSUE_INDEX,
        )
        for column in [
            "issue_id",
            "message",
            "details",
            "proposed_action",
            "proposed_action_description",
            "resolution_status",
            "user_decision",
            "user_decision_value",
        ]:
            frame[column] = pd.array(frame[column], dtype="string")
        for column in ["registration", "registration_day", "sample_position"]:
            frame[column] = pd.array(frame[column], dtype="Int64")
        return frame

    def decision_frame(self) -> pd.DataFrame:
        """Return the issue table with only explicitly supplied decisions."""
        frame = self.issue_frame()
        explicit = frame["issue_id"].isin(self.decisions)
        frame.loc[~explicit, ["user_decision", "user_decision_value"]] = ""
        return frame


def normalize_issue_decisions(issues: pd.DataFrame) -> pd.DataFrame:
    """Validate and normalize an edited issue report."""
    if not isinstance(issues, pd.DataFrame):
        raise TypeError("'issue_decisions' must be a pandas DataFrame.")
    frame = issues.copy()
    if "participant" in frame.index.names:
        frame = frame.reset_index()
    elif "participant" not in frame:
        raise ValueError("Issue decisions require a 'participant' index or column.")
    if "code" not in frame:
        frame["code"] = ""
    missing = {"issue_id", "user_decision"}.difference(frame.columns)
    if missing:
        raise ValueError(
            f"Issue decisions are missing required columns: {sorted(missing)}."
        )
    frame["participant"] = pd.array(frame["participant"], dtype="string")
    frame["code"] = pd.array(frame["code"], dtype="string")
    frame["issue_id"] = frame["issue_id"].astype("string")
    frame["user_decision"] = (
        frame["user_decision"].astype("string").fillna("").str.strip().str.lower()
    )
    if "user_decision_value" not in frame:
        frame["user_decision_value"] = ""
    frame["user_decision_value"] = (
        frame["user_decision_value"].astype("string").fillna("").str.strip()
    )
    if "proposed_action" in frame:
        legacy_actions = (
            frame["proposed_action"].astype("string").isin(_LEGACY_DIARY_ACTIONS)
        )
        if legacy_actions.any():
            issue_ids = frame.loc[legacy_actions, "issue_id"].astype(str).tolist()
            raise ValueError(
                "Issue decisions use obsolete proposed actions "
                f"{sorted(_LEGACY_DIARY_ACTIONS)} for issue IDs {issue_ids}. "
                "Regenerate the conversion report."
            )
    legacy_values = frame["user_decision_value"].isin(_LEGACY_DIARY_ACTIONS)
    if legacy_values.any():
        issue_ids = frame.loc[legacy_values, "issue_id"].astype(str).tolist()
        raise ValueError(
            "Issue decisions use obsolete user_decision_value entries "
            f"{sorted(_LEGACY_DIARY_ACTIONS)} for issue IDs {issue_ids}. "
            "Regenerate the conversion report."
        )
    if frame["issue_id"].isna().any() or frame["issue_id"].duplicated().any():
        raise ValueError(
            "Issue decisions require unique, non-missing 'issue_id' values."
        )
    invalid = sorted(
        set(frame["user_decision"].dropna()).difference({"", *_ALLOWED_USER_DECISIONS})
    )
    if invalid:
        raise ValueError(
            "Issue decisions contain unsupported values: "
            f"{invalid}. Allowed values are {sorted(_ALLOWED_USER_DECISIONS)}."
        )
    missing_values = frame["user_decision"].isin(
        ["override_expected_sample", "change"]
    ) & frame["user_decision_value"].eq("")
    if missing_values.any():
        issue_ids = frame.loc[missing_values, "issue_id"].astype(str).tolist()
        raise ValueError(
            "Parameterized decisions require a non-empty 'user_decision_value'; "
            f"missing for issue IDs {issue_ids}."
        )
    change_rows = frame["user_decision"].eq("change")
    if change_rows.any():
        collection_date_change = (
            frame["code"].astype("string").eq("multiple_collection_dates")
        )
        sampling_time_change = frame["code"].astype("string").eq(
            "missing_scheduled_sample_event"
        ) & frame["user_decision_value"].astype("string").isin(
            ["use_default", "use_manual_diary_sampling_time"]
        )
        awakening_time_change = (
            frame["code"].astype("string").eq("missing_awakening_time")
        )
        invalid_awakening_default = (
            change_rows
            & awakening_time_change
            & frame["user_decision_value"].astype("string").eq("use_default")
        )
        if invalid_awakening_default.any():
            issue_ids = (
                frame.loc[invalid_awakening_default, "issue_id"].astype(str).tolist()
            )
            raise ValueError(
                "'use_default' is only supported for "
                "'missing_scheduled_sample_event'; invalid issue IDs "
                f"{issue_ids}."
            )
        registration_change = (
            frame["code"].astype("string").eq("possible_reregistration")
        )
        sampling_order_change = frame["code"].astype("string").eq(
            "non_increasing_sampling_times"
        ) & frame["user_decision_value"].astype("string").eq("sort_samples_by_time")
        invalid_codes = frame.loc[
            change_rows
            & ~(
                collection_date_change
                | sampling_time_change
                | awakening_time_change
                | registration_change
                | sampling_order_change
            ),
            "issue_id",
        ].astype(str)
        if not invalid_codes.empty:
            raise ValueError(
                "'change' requires a supported value for the issue code; "
                f"invalid issue IDs {invalid_codes.tolist()}."
            )
    for column in ["day", "sample_id"]:
        if column not in frame:
            frame[column] = pd.NA
    return _sort_issue_frame(frame).set_index(_ISSUE_INDEX)


def _decision_state(
    issues: pd.DataFrame | None,
) -> tuple[
    dict[str, IssueDecision],
    dict[str, dict[str, Any]],
    set[str],
    set[tuple[str, str]],
    set[tuple[str, str, str]],
    dict[tuple[str, str], str],
]:
    if issues is None:
        return {}, {}, set(), set(), set(), {}
    frame = normalize_issue_decisions(issues)
    rows = frame.reset_index()
    selected = rows.loc[
        rows["user_decision"].ne(""),
        ["issue_id", "user_decision", "user_decision_value"],
    ]
    decisions = {
        str(row["issue_id"]): IssueDecision(
            str(row["user_decision"]),
            str(row["user_decision_value"]),
            str(row["issue_id"]),
        )
        for _, row in selected.iterrows()
    }
    decision_contexts = {
        str(row["issue_id"]): {
            column: _json_safe(row.get(column))
            for column in [
                "participant",
                "code",
                "registration",
                "registration_day",
                "day",
                "sample_id",
                "details",
            ]
        }
        for _, row in rows.loc[rows["user_decision"].ne("")].iterrows()
    }
    drop_participants = {
        str(row["participant"])
        for _, row in rows.iterrows()
        if row["user_decision"] == "drop_participant"
        and row["participant"] != _COHORT_PARTICIPANT
    }
    drop_days = {
        (str(row["participant"]), str(row["day"]))
        for _, row in rows.iterrows()
        if row["user_decision"] == "drop_day"
        and row["participant"] != _COHORT_PARTICIPANT
        and "day" in rows
        and pd.notna(row["day"])
        and str(row["day"]).strip()
    }
    drop_samples = {
        (str(row["participant"]), str(row["day"]), str(row["sample_id"]))
        for _, row in rows.iterrows()
        if row["user_decision"] == "drop_sample"
        and row["participant"] != _COHORT_PARTICIPANT
        and {"day", "sample_id"}.issubset(rows.columns)
        and pd.notna(row["day"])
        and pd.notna(row["sample_id"])
        and str(row["day"]).strip()
        and str(row["sample_id"]).strip()
    }
    collection_date_changes = _collection_date_change_directives(frame)
    return (
        decisions,
        decision_contexts,
        drop_participants,
        drop_days,
        drop_samples,
        collection_date_changes,
    )


def _collection_date_change_directives(
    frame: pd.DataFrame,
) -> dict[tuple[str, str], str]:
    frame = frame.reset_index()
    directives: dict[tuple[str, str], str] = {}
    selected = frame.loc[
        frame["user_decision"].eq("change")
        & frame["code"].eq("multiple_collection_dates")
        & ~frame["user_decision_value"].isin(_COLLECTION_DATE_MODES)
    ]
    for _, row in selected.iterrows():
        participant = row["participant"]
        try:
            mapping = json.loads(row["user_decision_value"])
        except json.JSONDecodeError as error:
            raise ValueError(
                "Collection-date mappings must be JSON objects for issue "
                f"{row['issue_id']!r}: {error.msg}."
            ) from error
        if not isinstance(mapping, Mapping):
            raise ValueError(
                "Collection-date mappings must be JSON objects for issue "
                f"{row['issue_id']!r}."
            )
        for collection_date, target_day in mapping.items():
            key = (str(participant), str(collection_date))
            target_day = str(target_day)
            previous = directives.get(key)
            if previous is not None and previous != target_day:
                raise ValueError(
                    "Conflicting collection-date mappings for "
                    f"participant={participant!r}, date={collection_date!r}: "
                    f"{previous!r} and {target_day!r}."
                )
            directives[key] = target_day
    return directives


def _replaces(
    current: Mapping[str, Any],
    stale: Mapping[str, Any],
    decision: IssueDecision,
) -> bool:
    """Whether a decision on ``current`` is one of the same kind and target.

    ``current`` is an issue of this pass, ``stale`` the submitted row of an issue
    that may no longer exist, and ``decision`` the decision entered on it.
    """
    code = _text(stale.get("code"))
    if _text(current.get("code")) != code or _text(current.get("participant")) != _text(
        stale.get("participant")
    ):
        return False
    same_day = _text(current.get("day")) == _text(stale.get("day"))
    new, old = _details(current), _details(stale)
    if code == "expected_sample_not_in_active_metadata":
        # One issue per scan.
        # A scan without an expected sample records a null one.
        keys = ["timestamp", "source_file", "scheduled_sample"]
        return (
            all(key in old and key in new for key in keys)
            and old["timestamp"] is not None
            and old["source_file"] is not None
            and all(new[key] == old[key] for key in keys)
        )
    if code == "possible_reregistration":
        return (
            old.get("timestamp") is not None
            and new.get("timestamp") == old["timestamp"]
        )
    if code == "multiple_collection_dates":
        if decision == "change" and decision.value not in _COLLECTION_DATE_MODES:
            dates = set(_json_object(decision.value))
            return bool(dates) and dates <= {
                entry["date"] for entry in new.get("dates", [])
            }
        return same_day
    return same_day and _text(current.get("sample_id")) == _text(stale.get("sample_id"))


def _replacements(
    issues: Sequence[Mapping[str, Any]],
    stale: Mapping[str, Any],
    decision: IssueDecision,
) -> list[Mapping[str, Any]]:
    """Return the current issues whose decision can replace a lost one.

    Two scans that an old row cannot tell apart are not replaced by either.
    """
    matches = [issue for issue in issues if _replaces(issue, stale, decision)]
    if stale.get("code") == "expected_sample_not_in_active_metadata":
        return matches if len(matches) == 1 else []
    return matches


def _text(value: Any) -> str:
    return "" if value is None or pd.isna(value) else str(value)


def _json_object(value: Any) -> dict:
    try:
        parsed = json.loads(value)
    except (TypeError, ValueError):
        return {}
    return parsed if isinstance(parsed, dict) else {}


def _details(row: Mapping[str, Any]) -> dict:
    """Return the structured details of a report row, if it still has them."""
    return _json_object(row.get("details"))


def _sort_issue_frame(frame: pd.DataFrame) -> pd.DataFrame:
    frame = frame.copy()
    for column in [
        "registration",
        "registration_day",
        "day",
        "sample_position",
        "sample_id",
        "issue_id",
    ]:
        if column not in frame:
            frame[column] = pd.NA
    if frame.empty:
        return frame
    frame["_participant_group"] = (
        frame["participant"].astype("string").ne(_COHORT_PARTICIPANT).astype(int)
    )
    frame["_participant_sort"] = frame["participant"].astype("string").str.casefold()
    frame["_code_priority"] = (
        frame["code"]
        .astype("string")
        .map(_ISSUE_CODE_PRIORITY)
        .fillna(len(_ISSUE_CODE_PRIORITY))
    )
    frame["_code_sort"] = frame["code"].astype("string").str.casefold()
    frame = frame.sort_values(
        [
            "_participant_group",
            "_participant_sort",
            "day",
            "sample_id",
            "_code_priority",
            "_code_sort",
            "registration",
            "registration_day",
            "sample_position",
            "issue_id",
        ],
        kind="stable",
        na_position="last",
    )
    return frame.drop(
        columns=[
            "_participant_group",
            "_participant_sort",
            "_code_priority",
            "_code_sort",
        ]
    )


def _can_supersede(
    *,
    upstream: Mapping[str, Any],
    decision: IssueDecision,
    stale: Mapping[str, Any],
    stale_code: str,
    stale_is_drop: bool,
) -> bool:
    if decision == "keep":
        return False
    upstream_participant = str(upstream.get("participant", ""))
    stale_participant = str(stale.get("participant", ""))
    if (
        upstream_participant != _COHORT_PARTICIPANT
        and upstream_participant != stale_participant
    ):
        return False
    if decision == "drop_participant":
        return True
    if decision == "drop_day":
        return upstream.get("day") == stale.get("day")
    if decision == "drop_sample":
        return upstream.get("day") == stale.get("day") and upstream.get(
            "sample_id"
        ) == stale.get("sample_id")

    upstream_code = str(upstream.get("code", ""))
    if upstream_code in {"ambiguous_protocol_order", "cyclic_protocol_order"}:
        return decision == "accept"
    # Drops and awakening times are applied or rejected from the submitted row,
    # so every correction that can change their issue ID has to be accepted.
    if stale_is_drop or stale_code == "missing_awakening_time":
        return _can_change_issue_id(
            upstream_code,
            decision,
            same_day=upstream.get("day") == stale.get("day"),
            stale_code=stale_code,
        )
    if upstream_code == "multiple_collection_dates":
        return (
            decision == "change"
            and decision.value not in _COLLECTION_DATE_MODES
            and stale_code
            in {
                "possible_reregistration",
                "duplicate_scheduled_sample_events",
                "non_increasing_sampling_times",
                "missing_scheduled_sample_event",
            }
        )
    if upstream_code == "expected_sample_not_in_active_metadata":
        return decision in {"accept", "override_expected_sample"} and stale_code in {
            "duplicate_scheduled_sample_events",
            "missing_scheduled_sample_event",
        }
    if upstream_code == "possible_reregistration":
        return decision == "change" and stale_code in {
            "multiple_collection_dates",
            "expected_sample_not_in_active_metadata",
            "duplicate_scheduled_sample_events",
            "non_increasing_sampling_times",
            "missing_scheduled_sample_event",
        }
    return (
        upstream_code == "duplicate_scheduled_sample_events"
        and decision == "accept"
        and stale_code
        in {
            "non_increasing_sampling_times",
            "missing_scheduled_sample_event",
        }
    )


def _can_change_issue_id(
    upstream_code: str,
    decision: IssueDecision,
    *,
    same_day: bool,
    stale_code: str,
) -> bool:
    """Whether a correction can change the ID of a drop or awakening-time issue."""
    if upstream_code == "expected_sample_not_in_active_metadata":
        return (
            same_day
            and decision in {"accept", "override_expected_sample"}
            and stale_code in {*_DAY_SCAN_ISSUE_CODES, "multiple_collection_dates"}
        )
    if upstream_code == "duplicate_scheduled_sample_events":
        return same_day and decision == "accept" and stale_code in _DAY_SCAN_ISSUE_CODES
    if upstream_code == "multiple_collection_dates":
        if decision == "change" and decision.value not in _COLLECTION_DATE_MODES:
            # A date mapping moves scans to other days.
            return stale_code in {*_DAY_SCAN_ISSUE_CODES, "multiple_collection_dates"}
        return (
            same_day
            and decision in {"accept", "change"}
            and stale_code == "missing_awakening_time"
        )
    # The remaining corrections concern whole registrations, not one day.
    if upstream_code == "possible_reregistration" and decision == "change":
        return stale_code in {
            *_DAY_SCAN_ISSUE_CODES,
            "expected_sample_not_in_active_metadata",
            "invalid_day_expected",
            "manifest_registration_missing",
            "multiple_collection_dates",
        }
    return (
        upstream_code in {"possible_reregistration", "registration_order_violation"}
        and decision == "accept"
        and stale_code in {"missing_awakening_time", "non_increasing_sampling_times"}
    )


def _json_safe(value):
    if value is None or value is pd.NA or value is pd.NaT:
        return None
    if isinstance(value, (pd.Timestamp, datetime, date)):
        return value.isoformat()
    if isinstance(value, Mapping):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, set):
        return [_json_safe(item) for item in sorted(value, key=str)]
    if hasattr(value, "item"):
        try:
            return _json_safe(value.item())
        except (TypeError, ValueError):
            pass
    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass
    if isinstance(value, (str, int, float, bool)):
        return value
    return str(value)
