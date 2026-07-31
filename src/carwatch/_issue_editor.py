"""Interactive Jupyter editor for raw-log conversion issues."""

from __future__ import annotations

import html
import json
import re
import warnings
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import pandas as pd

from carwatch._conversion_report import normalize_issue_decisions

_CHANGE_CODES = {
    "multiple_collection_dates",
    "possible_reregistration",
    "missing_scheduled_sample_event",
    "missing_awakening_time",
    "non_increasing_sampling_times",
}


@dataclass
class ConversionIssueEditor:
    """Stateful notebook editor for conversion decisions.

    Instances are created by
    :func:`carwatch.logs.interactive_conversion_issue_report`. The visible
    grid contains unresolved issues only. :attr:`decisions` retains the full
    decision history, including accepted upstream corrections that disappeared
    after a refresh and are still required for a final strict conversion.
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
    _status: Any = field(init=False, repr=False)
    _refresh_button: Any = field(init=False, repr=False)
    _updating_controls: bool = field(default=False, init=False, repr=False)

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
        return normalize_issue_decisions(self._history)

    def refresh(self, *_: Any) -> None:
        """Apply current decisions and replace the grid with remaining issues."""
        try:
            decisions = self.decisions
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", UserWarning)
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
            refreshed = report["issues"]
        except Exception as error:  # display conversion errors without losing edits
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
            return

        self._history = _merge_history(self._history, refreshed)
        self._visible_issues = _unresolved_issues(refreshed)
        self._selected_issue_id = None
        self._grid.data = _grid_frame(self._visible_issues)
        self._clear_detail()
        self._update_status()
        if not self._visible_issues.empty:
            self._jump_to_issue(str(self._visible_issues.iloc[0]["issue_id"]))

    def _build_widget(self) -> None:
        widgets = self._widgets.widgets
        self._grid = _new_grid(self._visible_issues, self._widgets)
        self._grid.on_cell_click(self._select_grid_row)
        self._detail = widgets.HTML(
            "<i>Select an issue to review its context and choose a decision.</i>"
        )
        self._details = widgets.HTML()
        self._decision = widgets.Dropdown(description="Decision:")
        self._value = widgets.Text(description="Value:")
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
            [self._detail, self._decision, self._value, self._details],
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
        self._decision.value = decision if decision in self._decision.options else ""
        self._replace_value_control(row, decision)
        self._updating_controls = False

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
        panel = self._widget.children[1].children[1]
        panel.children = (self._detail, self._decision, self._value, self._details)

    def _update_decision(self, change: Mapping[str, Any]) -> None:
        if self._updating_controls or self._selected_issue_id is None:
            return
        row = _issue_row(self._visible_issues, self._selected_issue_id)
        decision = str(change["new"])
        value = (
            ""
            if decision not in {"change", "override_expected_sample"}
            else _text(row.get("user_decision_value", ""))
        )
        self._set_decision(self._selected_issue_id, decision, value)
        row = _issue_row(self._visible_issues, self._selected_issue_id)
        self._updating_controls = True
        self._replace_value_control(row, decision)
        self._updating_controls = False
        if decision in {"change", "override_expected_sample"}:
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
        if decision not in {"change", "override_expected_sample"}:
            value = ""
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

    def _clear_detail(self) -> None:
        self._updating_controls = True
        self._detail.value = (
            "<i>Select an issue to review its context and choose a decision.</i>"
        )
        self._details.value = ""
        self._decision.options = [("Select an issue", "")]
        self._decision.value = ""
        self._value = self._widgets.widgets.Text(description="Value:", disabled=True)
        panel = self._widget.children[1].children[1]
        panel.children = (self._detail, self._decision, self._value, self._details)
        self._updating_controls = False

    def _update_status(self) -> None:
        count = len(self._visible_issues)
        noun = "issue" if count == 1 else "issues"
        self._status.value = f"<b>{count}</b> unresolved {noun}"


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
    context = _error_context(str(error))
    participant = context.get("participant")
    day = context.get("day")
    if participant is None or day is None:
        return None

    candidates = (
        issues.reset_index()
        .loc[lambda frame: frame["participant"].eq(participant) & frame["day"].eq(day)]
        .copy()
    )
    if candidates.empty:
        return None

    sample_id = context.get("sample_id")
    if sample_id is not None:
        exact_sample = candidates.loc[candidates["sample_id"].eq(sample_id)]
        if not exact_sample.empty:
            candidates = exact_sample

    position = _sampling_position_from_error(str(error))
    if position is not None:
        exact_position = candidates.loc[candidates["sample_position"].eq(position)]
        if not exact_position.empty:
            candidates = exact_position

    diary_column = _diary_column_from_error(str(error))
    if diary_column == "awakening_time":
        awakening_issue = candidates.loc[
            candidates.apply(_refresh_error_priority, axis=1).eq(0)
            & candidates["code"].eq("missing_awakening_time")
        ]
        if not awakening_issue.empty:
            candidates = awakening_issue

    candidates["_priority"] = candidates.apply(_refresh_error_priority, axis=1)
    candidates = candidates.sort_values(["_priority", "issue_id"], kind="stable")
    return str(candidates.iloc[0]["issue_id"])


def _error_context(message: str) -> dict[str, str]:
    """Extract quoted participant/day/sample context from converter errors."""
    context: dict[str, str] = {}
    for context_field in ("participant", "day", "sample_id"):
        match = re.search(
            rf"{context_field}=(?:'(?P<single>[^']*)'|\"(?P<double>[^\"]*)\")",
            message,
        )
        if match is not None:
            context[context_field] = match.group("single") or match.group("double")
    return context


def _sampling_position_from_error(message: str) -> int | None:
    """Extract a diary sampling position when a diary column caused the error."""
    match = re.search(r"sampling_time_(?P<position>\d+)", message)
    return int(match.group("position")) if match is not None else None


def _diary_column_from_error(message: str) -> str | None:
    """Extract the required diary column from a conversion error."""
    match = re.search(r"(?:for|define) '(?P<column>[^']+)'", message)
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
        if pd.notna(row.get("day")):
            options.append(("Drop day", "drop_day"))
        if pd.notna(row.get("day")) and pd.notna(row.get("sample_id")):
            options.append(("Drop sample", "drop_sample"))
    code = str(row["code"])
    if code == "expected_sample_not_in_active_metadata":
        options.append(("Override expected sample", "override_expected_sample"))
    if code in _CHANGE_CODES:
        options.append(("Change handling", "change"))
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
