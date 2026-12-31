"""Interactive Jupyter editor for raw-log conversion issues."""

from __future__ import annotations

import ast
import html
import json
import re
import warnings
from collections.abc import Callable, Collection, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any

import pandas as pd

from carwatch._conversion_report import (
    IssueDecision,
    _RejectedDecisionWarning,
    _replacements,
    normalize_issue_decisions,
)

_CHANGE_CODES = {
    "multiple_collection_dates",
    "possible_reregistration",
    "missing_scheduled_sample_event",
    "missing_awakening_time",
    "non_increasing_sampling_times",
}
_VALUE_DECISIONS = {"change", "override_expected_sample"}
# Starts of the converter errors that name an unusable manual-diary value. The
# date errors name no diary column.
_AWAKENING_DATE_ERROR = "Manual awakening date does not match"
# Start of the errors for a typed awakening time, which reads no diary value.
_TYPED_AWAKENING_ERROR = "Manual awakening time"
_SAMPLING_DATE_ERROR = "Manual diary sampling date does not match"
_DIARY_ERROR_PREFIXES = (
    "Manual diary has no matching participant/day row",
    "Manual diary does not define",
    "Manual diary contains no",
    "Manual diary time is ambiguous or nonexistent",
    _AWAKENING_DATE_ERROR,
    _SAMPLING_DATE_ERROR,
)


@dataclass
class ConversionIssueEditor:
    """Stateful notebook editor for conversion decisions.

    Instances are created by
    :func:`carwatch.logs.interactive_conversion_issue_report`. The visible
    grid contains unresolved issues only. :attr:`decisions` retains the full
    decision history, including accepted upstream corrections that disappeared
    after a refresh and are still required for a final strict conversion. A
    submitted decision that a refresh did not apply stays in the grid as
    unresolved, with the reason in the status, until it is changed, cleared or
    replaced. If it was entered with a value, the current issue of the same kind
    and target is shown without the prefilled ``accept``.
    """

    raw_logs: pd.DataFrame
    issues: pd.DataFrame
    convert: Callable[..., tuple[pd.DataFrame, dict[str, object]]]
    protocol_manifest: Sequence[Mapping] | None = None
    sampling_schedule: Any = None
    manual_diary: pd.DataFrame | None = None
    check_compliance: bool = True
    compliance_checker: Any = None
    _history: pd.DataFrame = field(init=False, repr=False)
    _visible_issues: pd.DataFrame = field(init=False, repr=False)
    _selected_issue_id: str | None = field(default=None, init=False, repr=False)
    _widgets: Any = field(init=False, repr=False)
    _grid: Any = field(init=False, repr=False)
    _widget: Any = field(init=False, repr=False)
    _detail: Any = field(init=False, repr=False)
    _details: Any = field(init=False, repr=False)
    _decision: Any = field(init=False, repr=False)
    _value: Any = field(init=False, repr=False)
    _value_hint: Any = field(init=False, repr=False)
    _status: Any = field(init=False, repr=False)
    _refresh_button: Any = field(init=False, repr=False)
    _updating_controls: bool = field(default=False, init=False, repr=False)
    _awaiting_values: bool = field(default=False, init=False, repr=False)
    # Reasons of the decisions that the last refresh did not apply, by issue ID,
    # and those reported before that it no longer reports.
    _rejected: dict[str, str] = field(default_factory=dict, init=False, repr=False)
    _settled: list[str] = field(default_factory=list, init=False, repr=False)
    # Rows edited since the last refresh; their note there is outdated.
    _edited: set[str] = field(default_factory=set, init=False, repr=False)

    def __post_init__(self) -> None:
        self._widgets = _widget_dependencies()
        self._history = normalize_issue_decisions(self.issues)
        self._visible_issues = _unresolved_issues(self._history)
        self._build_widget()

    @property
    def widget(self) -> Any:
        """The complete Jupyter widget layout."""
        return self._widget

    @property
    def grid(self) -> Any:
        """The read-only :class:`ipydatagrid.DataGrid` containing open issues."""
        return self._grid

    @property
    def decisions(self) -> pd.DataFrame:
        """Return the cumulative, validated decisions for final conversion."""
        incomplete = _rows_missing_value(self._history)
        if not incomplete.empty:
            raise ValueError(_missing_value_message(incomplete))
        return normalize_issue_decisions(self._history)

    def refresh(self, *_: Any) -> None:
        """Apply current decisions and replace the grid with remaining issues."""
        incomplete = _rows_missing_value(self._history)
        if not incomplete.empty:
            self._show_missing_values(incomplete)
            return
        self._awaiting_values = False
        self._refresh_button.disabled = True
        self._status.value = "<b>Refreshing remaining issues...</b>"
        try:
            self._refresh()
        except Exception as error:
            self._show_refresh_failure(error)
        finally:
            self._refresh_button.disabled = False

    def _refresh(self) -> None:
        """Run one protected refresh operation from the button callback."""
        decisions, deferred_errors = _defer_unavailable_diary_decisions(
            self.decisions,
            self.manual_diary,
        )
        while True:
            with _recorded_rejections() as rejected:
                try:
                    _, report = self.convert(
                        self.raw_logs,
                        protocol_manifest=self.protocol_manifest,
                        errors="warn",
                        create_report=True,
                        issue_decisions=decisions,
                        sampling_schedule=self.sampling_schedule,
                        manual_diary=self.manual_diary,
                        check_compliance=self.check_compliance,
                        compliance_checker=self.compliance_checker,
                    )
                except Exception as error:
                    deferred_issue_id = _deferrable_refresh_issue_id(decisions, error)
                    if (
                        deferred_issue_id is not None
                        and deferred_issue_id not in deferred_errors
                    ):
                        decisions = _replace_decision(
                            decisions,
                            deferred_issue_id,
                            decision="",
                            value="",
                        )
                        deferred_errors[deferred_issue_id] = error
                        continue
                    raise
            refreshed = report["issues"]
            break

        # A diary decision that was entered, or already reported, is not reset
        # without notice: it was only left out of this conversion.
        entered = self._history.loc[
            self._history["user_decision"].eq("change")
            | self._history["issue_id"].isin(self._rejected),
            "issue_id",
        ]
        kept = {
            key: str(error)
            for key, error in deferred_errors.items()
            if key in set(entered)
        }
        rejected.update(kept)
        for issue_id in _replaced_rows(
            self._history, refreshed, decisions, rejected, kept
        ):
            del rejected[issue_id]
        updated_history = _clear_decisions(
            self._history, deferred_errors.keys() - kept.keys()
        )
        refreshed = _preserve_unresolved_decisions(updated_history, refreshed, kept)
        refreshed = _withdraw_prefilled_accepts(updated_history, refreshed, rejected)
        self._history = _merge_history(updated_history, refreshed)
        self._settled = [key for key in self._rejected if key not in rejected]
        self._rejected = rejected
        self._edited = set()
        self._visible_issues = _unresolved_issues(refreshed)
        if rejected:
            rows = self._history["issue_id"].isin(rejected)
            self._history.loc[rows, "resolution_status"] = "unresolved"
            self._visible_issues = normalize_issue_decisions(
                pd.concat(
                    [
                        self._visible_issues.loc[
                            ~self._visible_issues["issue_id"].isin(rejected)
                        ],
                        self._history.loc[rows],
                    ]
                ).reset_index()
            )
        self._selected_issue_id = None
        self._grid.data = _grid_frame(self._visible_issues)
        self._clear_detail()
        self._update_status()
        visible_issue_ids = set(self._visible_issues["issue_id"])
        target_issue_id = next(
            (
                issue_id
                for issue_id in [*deferred_errors, *rejected]
                if issue_id in visible_issue_ids
            ),
            None,
        )
        if target_issue_id is None and not self._visible_issues.empty:
            target_issue_id = str(self._visible_issues.iloc[0]["issue_id"])
        if target_issue_id is not None:
            self._jump_to_issue(target_issue_id)

    def _show_refresh_failure(self, error: Exception) -> None:
        """Display a non-recoverable refresh error without losing edits."""
        selected_issue_id = _issue_id_for_refresh_error(
            self._visible_issues,
            error,
        )
        if selected_issue_id is not None:
            self._jump_to_issue(selected_issue_id)
        selection_note = (
            " The matching issue has been selected."
            if selected_issue_id is not None
            else ""
        )
        self._status.value = (
            "<span style='color:#b42318'><b>Refresh failed:</b> "
            f"{html.escape(str(error))}{selection_note}</span>"
        )

    def _show_missing_values(self, incomplete: pd.DataFrame) -> None:
        """Select the first incomplete decision and name all of them."""
        issue_id = str(incomplete.iloc[0]["issue_id"])
        # A filtered grid may hide the row, so fill the detail panel first.
        self._select_issue(issue_id)
        self._jump_to_issue(issue_id)
        self._awaiting_values = True
        self._status.value = (
            "<span style='color:#b42318'><b>Refresh failed:</b> "
            f"{html.escape(_missing_value_message(incomplete))} "
            "The first of these issues has been selected.</span>"
        )

    def _build_widget(self) -> None:
        widgets = self._widgets.widgets
        self._grid = _new_grid(self._visible_issues, self._widgets)
        self._grid.on_cell_click(self._select_grid_row)
        self._grid.observe(self._select_grid_selection, names="selections")
        self._detail = widgets.HTML(
            "<i>Select an issue to review its context and choose a decision.</i>"
        )
        self._details = widgets.HTML()
        self._decision = widgets.Dropdown(description="Decision:")
        self._value = widgets.Text(description="Value:")
        self._value_hint = widgets.HTML()
        self._decision.observe(self._update_decision, names="value")
        self._value.observe(self._update_value, names="value")
        self._status = widgets.HTML()
        self._refresh_button = widgets.Button(
            description="Refresh remaining issues",
            button_style="primary",
            icon="refresh",
        )
        self._refresh_button.on_click(self.refresh)
        panel = widgets.VBox(
            [
                self._detail,
                self._decision,
                self._value,
                self._value_hint,
                self._details,
            ],
            layout=widgets.Layout(width="34%", min_width="330px"),
        )
        self._widget = widgets.VBox(
            [
                widgets.HBox([self._refresh_button, self._status]),
                widgets.HBox(
                    [self._grid, panel],
                    layout=widgets.Layout(width="100%", align_items="flex-start"),
                ),
            ],
            layout=widgets.Layout(width="100%"),
        )
        self._update_status()
        self._clear_detail()

    def _select_grid_row(self, cell: Mapping[str, Any]) -> None:
        if cell.get("region") != "body":
            return
        row = int(cell["row"])
        self._select_visible_row(row)

    def _select_grid_selection(self, change: Mapping[str, Any]) -> None:
        """Synchronize keyboard-driven grid selection with the detail panel."""
        selections = change.get("new", [])
        if not selections:
            return
        self._select_visible_row(int(selections[-1]["r1"]))

    def _select_visible_row(self, row: int) -> None:
        """Select one row using the grid's current sorted and filtered view."""
        visible = self._grid.get_visible_data().reset_index(drop=True)
        if row < 0 or row >= len(visible):
            return
        issue_id = str(visible.iloc[row]["issue_id"])
        self._select_issue(issue_id)

    def _select_issue(self, issue_id: str) -> None:
        row = _issue_row(self._visible_issues, issue_id)
        self._selected_issue_id = issue_id
        self._updating_controls = True
        self._detail.value = _detail_html(row)
        self._details.value = _details_html(row)
        self._decision.options = _decision_options(row)
        decision = str(row["user_decision"])
        self._decision.value = decision
        self._replace_value_control(row, decision)
        self._updating_controls = False
        self._update_value_hint()

    def _jump_to_issue(self, issue_id: str) -> None:
        """Select an issue in both the grid and its detail panel."""
        visible = self._grid.get_visible_data().reset_index(drop=True)
        matches = visible.index[visible["issue_id"].eq(issue_id)]
        if len(matches) != 1:
            return
        row = int(matches[0])
        self._grid.select(row, 0, clear_mode="all")
        self._select_issue(issue_id)

    def _replace_value_control(self, row: pd.Series, decision: str) -> None:
        widgets = self._widgets.widgets
        value = _text(row.get("user_decision_value", ""))
        control = _value_control(widgets, row, decision, value)
        control.observe(self._update_value, names="value")
        self._value = control
        self._show_value_control()

    def _show_value_control(self) -> None:
        panel = self._widget.children[1].children[1]
        panel.children = (
            self._detail,
            self._decision,
            self._value,
            self._value_hint,
            self._details,
        )

    def _update_value_hint(self) -> None:
        """Say next to the value control that the selected decision needs one."""
        row = _issue_row(self._visible_issues, self._selected_issue_id)
        missing = row["user_decision"] in _VALUE_DECISIONS and not (
            _text(row["user_decision_value"]).strip()
        )
        self._value_hint.value = (
            "<span style='color:#b42318'>A value is required for this decision.</span>"
            if missing
            else ""
        )

    def _update_decision(self, change: Mapping[str, Any]) -> None:
        if self._updating_controls or self._selected_issue_id is None:
            return
        row = _issue_row(self._visible_issues, self._selected_issue_id)
        decision = str(change["new"])
        value = (
            ""
            if decision not in _VALUE_DECISIONS
            else _text(row.get("user_decision_value", ""))
        )
        self._set_decision(self._selected_issue_id, decision, value)
        row = _issue_row(self._visible_issues, self._selected_issue_id)
        self._updating_controls = True
        self._replace_value_control(row, decision)
        self._updating_controls = False
        if decision in _VALUE_DECISIONS:
            self._set_decision(
                self._selected_issue_id,
                decision,
                _text(getattr(self._value, "value", "")),
            )

    def _update_value(self, change: Mapping[str, Any]) -> None:
        if self._updating_controls or self._selected_issue_id is None:
            return
        decision = str(self._decision.value)
        self._set_decision(self._selected_issue_id, decision, str(change["new"]))

    def _set_decision(self, issue_id: str, decision: str, value: str) -> None:
        if decision not in _VALUE_DECISIONS:
            value = ""
        row = _issue_row(self._history, issue_id)
        changed = (_text(row["user_decision"]), _text(row["user_decision_value"])) != (
            decision,
            value,
        )
        for frame in (self._history, self._visible_issues):
            mask = frame["issue_id"].eq(issue_id)
            if mask.any():
                frame.loc[mask, "user_decision"] = decision
                frame.loc[mask, "user_decision_value"] = value
        grid_data = self._grid.data
        grid_row = grid_data.index[grid_data["issue_id"].eq(issue_id)]
        if len(grid_row) == 1:
            row_index = int(grid_row[0])
            self._grid.set_cell_value_by_index("user_decision", row_index, decision)
            self._grid.set_cell_value_by_index("user_decision_value", row_index, value)
        if issue_id == self._selected_issue_id:
            self._update_value_hint()
        if changed and issue_id in {*self._rejected, *self._settled}:
            self._edited.add(issue_id)
            if not self._awaiting_values:
                self._update_status()
        if self._awaiting_values and _rows_missing_value(self._history).empty:
            self._awaiting_values = False
            self._update_status()

    def _clear_detail(self) -> None:
        self._updating_controls = True
        self._detail.value = (
            "<i>Select an issue to review its context and choose a decision.</i>"
        )
        self._details.value = ""
        self._decision.options = [("Select an issue", "")]
        self._decision.value = ""
        self._value = self._widgets.widgets.Text(description="Value:", disabled=True)
        self._value_hint.value = ""
        self._show_value_control()
        self._updating_controls = False

    def _update_status(self) -> None:
        count = len(self._visible_issues)
        noun = "issue" if count == 1 else "issues"
        notes = [f"<b>{count}</b> unresolved {noun}"]
        rows = self._history.reset_index()
        rows = rows.loc[rows["user_decision"].fillna("").ne("")]
        for _, row in rows.iterrows():
            issue_id = str(row["issue_id"])
            if issue_id in self._edited:
                continue
            if issue_id in self._rejected:
                note = f"Not applied: {self._rejected[issue_id]}"
            elif issue_id in self._settled:
                note = (
                    "No longer reported as not applied: it was applied now, or "
                    "another decision replaced or dropped it. Check this day in "
                    "the result"
                )
            else:
                continue
            notes.append(
                f"<span style='color:#b42318'>{html.escape(note)} "
                f"({html.escape(_issue_label(row))})</span>"
            )
        self._status.value = "<br>".join(notes)


@contextmanager
def _recorded_rejections() -> Iterator[dict[str, str]]:
    """Silence user warnings, but record the decisions that were not applied."""
    rejected: dict[str, str] = {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        warnings.simplefilter("always", _RejectedDecisionWarning)
        show = warnings.showwarning

        def record(message, *args, **kwargs):
            if isinstance(message, _RejectedDecisionWarning):
                rejected.update(dict.fromkeys(message.issue_ids, message.reason))
            else:
                show(message, *args, **kwargs)

        warnings.showwarning = record
        yield rejected


def _widget_dependencies() -> Any:
    """Import optional notebook dependencies only when the editor is used."""
    try:
        import ipywidgets as widgets
        from ipydatagrid import DataGrid
    except ImportError as error:
        raise ImportError(
            "Interactive conversion-issue editing requires the optional "
            "'interactive' extra. Install it with `pip install \"carwatch[interactive]\"` "
            'or `uv add "carwatch[interactive]"`.'
        ) from error
    return _WidgetDependencies(widgets=widgets, data_grid=DataGrid)


@dataclass(frozen=True)
class _WidgetDependencies:
    widgets: Any
    data_grid: Any


def _new_grid(issues: pd.DataFrame, dependencies: _WidgetDependencies) -> Any:
    return dependencies.data_grid(
        _grid_frame(issues),
        editable=False,
        selection_mode="row",
        auto_fit_columns=False,
        base_row_size=26,
        layout=dependencies.widgets.Layout(width="66%", height="540px"),
    )


def _grid_frame(issues: pd.DataFrame) -> pd.DataFrame:
    """Prepare a readable, flat grid view without changing the report."""
    if issues.empty:
        return issues.reset_index()
    return issues.reset_index()


def _rows_missing_value(issues: pd.DataFrame) -> pd.DataFrame:
    """Return the rows whose decision needs a value that is still empty."""
    rows = issues.reset_index()
    empty = rows["user_decision_value"].fillna("").astype(str).str.strip().eq("")
    return rows.loc[rows["user_decision"].isin(_VALUE_DECISIONS) & empty]


def _missing_value_message(incomplete: pd.DataFrame) -> str:
    """Name every issue whose decision lacks its value."""
    issues = "; ".join(_issue_label(row) for _, row in incomplete.iterrows())
    return (
        "Parameterized decisions require a non-empty 'user_decision_value'; "
        f"missing for {issues}."
    )


def _issue_label(row: pd.Series) -> str:
    """Describe one issue by the context a user can find in the grid."""
    parts = [
        f"{column}={str(row[column])!r}"
        for column in ["participant", "day", "sample_id", "code", "issue_id"]
        if _text(row.get(column)).strip()
    ]
    return ", ".join(parts)


def _unresolved_issues(issues: pd.DataFrame) -> pd.DataFrame:
    frame = normalize_issue_decisions(issues)
    if "resolution_status" not in frame:
        return frame
    return frame.loc[frame["resolution_status"].eq("unresolved")].copy()


def _merge_history(history: pd.DataFrame, refreshed: pd.DataFrame) -> pd.DataFrame:
    """Keep decisions needed for final conversion while updating current rows."""
    previous = normalize_issue_decisions(history).reset_index()
    current = normalize_issue_decisions(refreshed).reset_index()
    merged = pd.concat([previous, current], ignore_index=True)
    merged = merged.drop_duplicates("issue_id", keep="last")
    return normalize_issue_decisions(merged)


def _replaced_rows(
    history: pd.DataFrame,
    refreshed: pd.DataFrame,
    submitted: pd.DataFrame,
    rejected: Collection[str],
    kept: Collection[str],
) -> list[str]:
    """Return old rejected rows that a decision on a current issue replaces.

    The conversion cannot see a diary decision that was left out because the
    diary has no usable value for it, on the current issue or on the old row.
    """
    current = normalize_issue_decisions(refreshed).reset_index()
    submitted = normalize_issue_decisions(submitted)
    decided = set(submitted.loc[submitted["user_decision"].ne(""), "issue_id"])
    decided = {*decided, *kept}
    issues = current.to_dict("records")
    old = normalize_issue_decisions(history).reset_index()
    old = old.loc[
        old["issue_id"].isin(rejected)
        & ~old["issue_id"].isin(current["issue_id"])
        & old["user_decision"].isin([*_VALUE_DECISIONS, "accept"])
    ]
    return [
        row["issue_id"]
        for _, row in old.iterrows()
        if any(
            issue["issue_id"] in decided
            for issue in _replacements(issues, row, _row_decision(row))
        )
    ]


def _row_decision(row: pd.Series) -> IssueDecision:
    return IssueDecision(_text(row["user_decision"]), _text(row["user_decision_value"]))


def _preserve_unresolved_decisions(
    history: pd.DataFrame,
    refreshed: pd.DataFrame,
    kept: Collection[str] = (),
) -> pd.DataFrame:
    """Retain explicit editor state instead of restoring advisory defaults."""
    previous = normalize_issue_decisions(history).reset_index().set_index("issue_id")
    current = normalize_issue_decisions(refreshed).reset_index()
    if "resolution_status" not in current:
        return normalize_issue_decisions(current)
    # A superseded issue has no submitted decision either, so the report holds
    # the advisory default for it as well.
    # A decision that was left out of the conversion can hold an older time there.
    undecided = current["resolution_status"].isin(
        ["unresolved", "superseded"]
    ) | current["issue_id"].isin(kept)
    known = current["issue_id"].isin(previous.index)
    for row_index in current.index[undecided & known]:
        issue_id = str(current.at[row_index, "issue_id"])
        current.at[row_index, "user_decision"] = previous.at[issue_id, "user_decision"]
        current.at[row_index, "user_decision_value"] = previous.at[
            issue_id, "user_decision_value"
        ]
    return normalize_issue_decisions(current)


def _withdraw_prefilled_accepts(
    history: pd.DataFrame,
    refreshed: pd.DataFrame,
    rejected: Collection[str],
) -> pd.DataFrame:
    """Leave the issue that could replace a rejected entered decision unresolved.

    Its prefilled ``accept`` would otherwise replace the entered decision at the
    next refresh. Issues in ``history`` keep their decision.
    """
    previous = normalize_issue_decisions(history).reset_index()
    entered = previous.loc[
        previous["issue_id"].isin(rejected)
        & previous["user_decision"].isin(_VALUE_DECISIONS)
    ]
    current = normalize_issue_decisions(refreshed).reset_index()
    issues = current.to_dict("records")
    replacing = {
        issue["issue_id"]
        for _, old in entered.iterrows()
        for issue in _replacements(issues, old, _row_decision(old))
    }
    replacing -= set(previous["issue_id"])
    rows = current["issue_id"].isin(replacing)
    current.loc[rows, ["user_decision", "user_decision_value"]] = ""
    return normalize_issue_decisions(current)


def _replace_decision(
    issues: pd.DataFrame,
    issue_id: str,
    *,
    decision: str,
    value: str,
) -> pd.DataFrame:
    """Return a report copy with one decision replaced."""
    frame = normalize_issue_decisions(issues)
    mask = frame["issue_id"].eq(issue_id)
    frame.loc[mask, "user_decision"] = decision
    frame.loc[mask, "user_decision_value"] = value
    return frame


def _clear_decisions(
    issues: pd.DataFrame,
    issue_ids: Collection[str],
) -> pd.DataFrame:
    """Return a report copy with selected decisions left unresolved."""
    frame = normalize_issue_decisions(issues)
    mask = frame["issue_id"].isin(issue_ids)
    frame.loc[mask, ["user_decision", "user_decision_value"]] = ""
    return frame


def _defer_unavailable_diary_decisions(
    issues: pd.DataFrame,
    diary: pd.DataFrame | None,
) -> tuple[pd.DataFrame, dict[str, Exception]]:
    """Clear all diary actions whose required cells are unavailable."""
    frame = normalize_issue_decisions(issues)
    rows = frame.reset_index()
    selected = rows["user_decision"].fillna("").ne("")
    dropped_participants = set(
        rows.loc[selected & rows["user_decision"].eq("drop_participant"), "participant"]
    )
    dropped_days = {
        (str(row["participant"]), str(row["day"]))
        for _, row in rows.loc[
            selected
            & (
                rows["user_decision"].eq("drop_day")
                | (
                    rows["user_decision"].eq("accept")
                    & rows["proposed_action"].eq("drop_day")
                )
            )
        ].iterrows()
    }
    dropped_samples = {
        (str(row["participant"]), str(row["day"]), str(row["sample_id"]))
        for _, row in rows.loc[
            selected & rows["user_decision"].eq("drop_sample")
        ].iterrows()
    }
    deferred: dict[str, Exception] = {}
    for _, row in rows.loc[selected].iterrows():
        action = _effective_action(row)
        if action not in {
            "use_manual_diary_sampling_time",
            "use_manual_diary_awakening_time",
        }:
            continue
        participant = str(row["participant"])
        day = str(row["day"])
        sample_id = str(row["sample_id"])
        if (
            participant in dropped_participants
            or (participant, day) in dropped_days
            or (participant, day, sample_id) in dropped_samples
        ):
            continue
        error = _unavailable_diary_error(row, diary)
        if error is None:
            continue
        issue_id = str(row["issue_id"])
        deferred[issue_id] = error
    return _clear_decisions(frame, deferred), deferred


def _unavailable_diary_error(
    row: pd.Series,
    diary: pd.DataFrame | None,
) -> ValueError | None:
    """Return the missing diary-cell error for one selected action."""
    participant = str(row["participant"])
    day = str(row["day"])
    action = _effective_action(row)
    if action == "use_manual_diary_awakening_time":
        column = "awakening_time"
    else:
        position = row.get("sample_position")
        if pd.isna(position):
            return None
        column = f"sampling_time_{int(position)}"
    context = f"participant={participant!r}, day={day!r}."
    if diary is None:
        return ValueError(
            f"Cannot apply the diary-based patch {column!r} because no "
            f"'manual_diary' was supplied: {context}"
        )
    key = (participant, day)
    if key not in diary.index:
        return ValueError(
            f"Manual diary has no matching participant/day row for {column!r}: "
            f"{context}"
        )
    if column not in diary:
        return ValueError(f"Manual diary does not define {column!r} for {context}")
    if pd.isna(diary.at[key, column]):
        return ValueError(f"Manual diary contains no {column!r} value for {context}")
    return None


def _issue_row(issues: pd.DataFrame, issue_id: str) -> pd.Series:
    rows = issues.reset_index().loc[lambda frame: frame["issue_id"].eq(issue_id)]
    if len(rows) != 1:
        raise ValueError(f"The selected issue ID is unavailable: {issue_id!r}.")
    return rows.iloc[0]


def _issue_id_for_refresh_error(
    issues: pd.DataFrame,
    error: Exception,
) -> str | None:
    """Return the actionable issue matching a contextual conversion error."""
    candidates = _issues_on_error_day(issues, str(error))
    if candidates.empty:
        return None

    sample_id = _error_context(str(error)).get("sample_id")
    if sample_id is not None:
        exact_sample = candidates.loc[candidates["sample_id"].eq(sample_id)]
        if not exact_sample.empty:
            candidates = exact_sample

    position = _sampling_position_from_error(str(error))
    if position is not None:
        exact_position = candidates.loc[_at_sample_position(candidates, position)]
        if not exact_position.empty:
            candidates = exact_position

    if str(error).startswith(_TYPED_AWAKENING_ERROR):
        typed_issue = candidates.loc[candidates["code"].eq("missing_awakening_time")]
        if not typed_issue.empty:
            candidates = typed_issue

    if _diary_column_from_error(str(error)) == "awakening_time":
        awakening_issue = candidates.loc[
            candidates["code"].eq("missing_awakening_time")
            | candidates.apply(_effective_action, axis=1).eq(
                "use_manual_diary_awakening_time"
            )
        ]
        if not awakening_issue.empty:
            candidates = awakening_issue

    candidates["_priority"] = candidates.apply(_refresh_error_priority, axis=1)
    candidates = candidates.sort_values(["_priority", "issue_id"], kind="stable")
    return str(candidates.iloc[0]["issue_id"])


def _deferrable_refresh_issue_id(
    issues: pd.DataFrame,
    error: Exception,
) -> str | None:
    """Identify an invalid diary decision that can remain for manual review.

    Only a decision that reads the rejected diary value is returned. Without
    such a decision the error is reported instead of resetting another one.
    """
    message = str(error)
    if not isinstance(error, ValueError) or not message.startswith(
        _DIARY_ERROR_PREFIXES
    ):
        return None
    candidates = _issues_on_error_day(issues, message)
    column = _diary_column_from_error(message)
    if candidates.empty or column is None:
        return None

    actions = candidates.apply(_effective_action, axis=1)
    if column == "awakening_time":
        # A typed awakening time raises the same date error as the diary, but
        # its decision does not read the diary and is therefore not matched.
        matches = candidates.loc[actions.eq("use_manual_diary_awakening_time")]
    else:
        matches = candidates.loc[actions.eq("use_manual_diary_sampling_time")]
        position = _sampling_position_from_error(column)
        if position is None:  # The date error names the sample instead.
            sample_id = _error_context(message).get("sample_id")
            matches = matches.loc[matches["sample_id"].eq(sample_id)]
        else:
            matches = matches.loc[_at_sample_position(matches, position)]
    if matches.empty:
        return None
    return str(matches["issue_id"].min())


def _issues_on_error_day(issues: pd.DataFrame, message: str) -> pd.DataFrame:
    """Return the issues of the participant and day named by an error."""
    rows = issues.reset_index()
    context = _error_context(message)
    if "participant" not in context or "day" not in context:
        return rows.iloc[:0]
    return rows.loc[
        rows["participant"].eq(context["participant"]) & rows["day"].eq(context["day"])
    ].copy()


def _at_sample_position(issues: pd.DataFrame, position: int) -> pd.Series:
    """Mark the issues at one sample position."""
    # Reports loaded from CSV hold the position as text.
    return pd.to_numeric(issues["sample_position"], errors="coerce").eq(position)


def _error_context(message: str) -> dict[str, str]:
    """Extract quoted participant/day/sample context from converter errors."""
    context: dict[str, str] = {}
    for context_field in ("participant", "day", "sample_id"):
        # The converter writes these values with repr(), including escapes.
        match = re.search(
            rf"""{context_field}=(?P<literal>'(?:[^'\\]|\\.)*'|"(?:[^"\\]|\\.)*")""",
            message,
        )
        if match is None:
            continue
        try:
            context[context_field] = ast.literal_eval(match.group("literal"))
        except (SyntaxError, ValueError):
            continue
    return context


def _sampling_position_from_error(message: str) -> int | None:
    """Extract a diary sampling position when a diary column caused the error."""
    match = re.search(r"sampling_time_(?P<position>\d+)", message)
    return int(match.group("position")) if match is not None else None


def _diary_column_from_error(message: str) -> str | None:
    """Extract the required diary column from a conversion error.

    The sampling date error names no position, so ``"sampling_time"`` is
    returned for it.
    """
    if message.startswith(_AWAKENING_DATE_ERROR):
        return "awakening_time"
    if message.startswith(_SAMPLING_DATE_ERROR):
        return "sampling_time"
    match = re.search(
        r"(?:for |define |contains no |column=)"
        r"'(?P<column>awakening_time|sampling_time_\d+)'",
        message,
    )
    return match.group("column") if match is not None else None


def _refresh_error_priority(row: pd.Series) -> int:
    """Rank likely diary-patch causes before other same-day issues."""
    action = _effective_action(row)
    if action in {
        "use_manual_diary_sampling_time",
        "use_manual_diary_awakening_time",
    }:
        return 0
    return 1


def _effective_action(row: pd.Series) -> str:
    """Return the conversion action currently selected for a report row."""
    decision = _text(row.get("user_decision", ""))
    if decision == "accept":
        return _text(row.get("proposed_action", ""))
    if decision == "change":
        return _text(row.get("user_decision_value", ""))
    return ""


def _decision_options(row: pd.Series) -> list[tuple[str, str]]:
    options = [
        ("Leave unresolved", ""),
        ("Accept proposed action", "accept"),
        ("Keep unchanged", "keep"),
    ]
    participant = str(row["participant"])
    if participant != "__cohort__":
        options.append(("Drop participant", "drop_participant"))
        # Reports loaded from CSV hold blank cells as empty strings.
        has_day = bool(_text(row.get("day")).strip())
        if has_day:
            options.append(("Drop day", "drop_day"))
        if has_day and _text(row.get("sample_id")).strip():
            options.append(("Drop sample", "drop_sample"))
    code = str(row["code"])
    if code == "expected_sample_not_in_active_metadata":
        options.append(("Override expected sample", "override_expected_sample"))
    if code in _CHANGE_CODES:
        options.append(("Change handling", "change"))
    stored = _text(row.get("user_decision", ""))
    if stored not in {value for _, value in options}:
        # A loaded report may hold a decision that does not fit this issue. Show
        # it as it is, because it is submitted unless the user changes it.
        options.append((f"{stored} (not offered for this issue)", stored))
    return options


def _value_control(widgets: Any, row: pd.Series, decision: str, value: str) -> Any:
    if decision == "change":
        code = str(row["code"])
        if code == "missing_scheduled_sample_event":
            return widgets.Dropdown(
                description="Value:",
                options=[
                    ("Manual diary", "use_manual_diary_sampling_time"),
                    ("Registration/default schedule", "use_default"),
                ],
                value=value or "use_manual_diary_sampling_time",
            )
        if code == "non_increasing_sampling_times":
            return widgets.Dropdown(
                description="Value:",
                options=[("Sort samples by time", "sort_samples_by_time")],
                value="sort_samples_by_time",
            )
        if code == "missing_awakening_time":
            return widgets.Combobox(
                description="Value:",
                options=["use_manual_diary_awakening_time"],
                value=value,
                placeholder="YYYY-MM-DD HH:MM",
                ensure_option=False,
            )
        if code == "multiple_collection_dates":
            return widgets.Combobox(
                description="Value:",
                options=["use_earliest_collection_date", "use_latest_collection_date"],
                value=value,
                placeholder='or JSON, e.g. {"2025-06-03":"D1"}',
                ensure_option=False,
            )
        return widgets.Textarea(
            description="Value:",
            value=value,
            placeholder='JSON, e.g. {"registration": 2}',
            layout=widgets.Layout(width="100%", height="90px"),
        )
    if decision == "override_expected_sample":
        return widgets.Text(
            description="Value:",
            value=value,
            placeholder="Exact registered sample ID",
        )
    return widgets.Text(description="Value:", value="", disabled=True)


def _detail_html(row: pd.Series) -> str:
    return "".join(
        [
            f"<b>{html.escape(str(row['issue_id']))}</b><br>",
            f"<b>{html.escape(str(row['message']))}</b><br><br>",
            f"<b>Proposed action:</b> {html.escape(str(row['proposed_action']))}<br>",
            f"{html.escape(str(row['proposed_action_description']))}<br><br>",
        ]
    )


def _details_html(row: pd.Series) -> str:
    """Render structured issue details below the decision controls."""
    details = str(row.get("details", ""))
    try:
        details = json.dumps(json.loads(details), indent=2, ensure_ascii=False)
    except (json.JSONDecodeError, TypeError):
        pass
    return f"<b>Details</b><pre>{html.escape(details)}</pre>"


def _text(value: Any) -> str:
    """Return a dataframe value as text while treating missing values as empty."""
    return "" if pd.isna(value) else str(value)
