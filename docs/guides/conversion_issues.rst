Resolving conversion issues
===========================

Conversion issues form a resolution queue, not a list of silently applied
corrections. First run the converter with ``errors="warn"`` and
``create_report=True``. The returned results remain advisory; prefilled
``user_decision="accept"`` values are proposals until the report is supplied
again as ``issue_decisions``.

.. code-block:: python

    _, report = cw.logs.convert_raw_logs_to_study_manager_summary(
        raw_logs, errors="warn", create_report=True
    )
    issues = report["issues"]

Issue order
-----------

The report is indexed by ``participant`` and ``code`` and sorted so that broad
protocol and day-assignment decisions appear before their sample-level
consequences. Apply registrations, protocol ordering, and collection-date
decisions first; these can supersede duplicate or missing-sample issues later
in the same participant.

Decision fields
---------------

``user_decision="accept"``
    Apply the row's proposed action.

``user_decision="keep"``
    Keep the observed information unchanged when that is valid for the study.

``user_decision="change"``
    Select an allowed alternative in ``user_decision_value``. Examples include
    ``use_default`` for a missing sample timestamp, ``use_latest_collection_date``,
    ``sort_samples_by_time``, or a valid date-to-canonical-day JSON mapping.

``user_decision="override_expected_sample"``
    Reassign only the normalized expected-sample assignment for an invalid raw
    expectation. The raw event, recorded sample, barcode, and timestamp remain
    untouched. Supply an exact registered sample ID when no safe automatic
    target exists.

``drop_sample``, ``drop_day``, ``drop_participant``
    Remove the affected analysis scope while retaining the raw event history
    and decision provenance.

    A drop on an issue that is still part of the report applies to the day or
    sample as it is after all corrections, including data that a
    re-registration or collection-date decision moved there.

    A drop also takes effect when another submitted correction changes or
    removes the issue that carries it. This includes scans of that day that
    were left out until the correction was accepted. For example, if accepting
    a re-registration brings back scans of day 2, an older ``drop_day`` on day
    2 removes them too. Such a drop is not applied if its
    participant, day, or sample is not part of the results, if the day belongs
    to a registration that a re-registration or collection-date decision moved
    data into or out of (this covers all days of that registration), or, for
    ``drop_sample``, if the sample holds a scan that another decision assigned
    to it. ``drop_participant`` on a cohort-wide issue is never applied. In
    these cases ``errors="raise"`` stops conversion, and ``errors="warn"``
    warns and keeps the data. Set the drop on an issue of the report created
    with your current decisions, or clear it. If no suitable issue is left,
    remove the data from the results after conversion.

    Accepting a proposed ``drop_day`` is different from deciding ``drop_day``:
    if another correction removes the anomaly, the day is kept.

Decisions that were not applied
-------------------------------

No decision that you entered is left out without a message. If a ``change``,
``override_expected_sample``, or drop decision is not applied,
``errors="raise"`` stops conversion and ``errors="warn"`` warns and returns the
data without it. This happens, for example, if another correction such as a
changed re-registration removes the issue that carries a sampling time, a
collection-date mapping, or a sample override, if a decision has no effect on
the issue it is set on, or if its effect is discarded, for example an override
of a scan that stays excluded because its re-registration is kept. Some strict
conversions that ran with version 1.0.1 therefore stop now: they left out an
entered decision. Set the decision on an issue of the report created with your
current decisions, or clear it. The converter does not guess a new target.

It stays quiet if nothing that you entered is lost:

* the decision is ``keep`` or empty,
* an applied drop covers its participant, day, or sample. For a sample
  override, a date mapping, or a sorting, what counts is where its scans are
  now, which need not be the day or sample of the old row. A date mapping needs
  dropped days. A sorting needs a day or sample drop for each of its scans,
* you sort the samples of a day by time and the sorting moves a scan that your
  override assigned: the sorting replaces that assignment. The override has to
  be in effect before the sorting, and the scan stays in the results on that
  day,
* its issue is gone and you decided the current issue of the same kind and
  target instead, or
* the results already hold what it asks for, for example a sample already has
  exactly the diary time, or the mapped dates are already on their days.

``accept`` is prefilled, so an accepted proposal ends with its anomaly. The one
exception is times from the manual diary: an accepted diary sampling time is
reported if its issue is gone, the diary has a usable value (a local time that
exists, on the collection date), the sample has no time, and no issue asks for
one. Awakening times are described below.

Awakening times and changed issues
----------------------------------

Another submitted correction can change or remove a
``missing_awakening_time`` issue, so that its ``issue_id`` is no longer part of
the report. If you also decide the issue of that day in the current report
(``accept``, ``keep``, or ``change``), that decision counts and the earlier one
is ignored. Otherwise a time that you entered with ``change``, typed or
``use_manual_diary_awakening_time``, still takes effect on the ``participant``
and ``day`` of the submitted row, so keep these columns unchanged. It is not
applied if

* the participant or day is not part of the results,
* the day already has an awakening time, for example one recorded by the app,
* the date of the time differs from the collection date of the day,
* the day has no collection date and another day has data of the date of the
  time, including a day that you dropped or whose date is still open,
* the submitted rows give different times for the day, or
* for the diary time, a re-registration or collection-date decision moved data
  into or out of the registration of the day.

In these cases ``errors="raise"`` stops conversion, and ``errors="warn"`` warns
and keeps the data. Set the time on the issue of the report created with your
current decisions, or clear the earlier decision. If no suitable issue is left,
clear it and set the time in the results after conversion. A drop of the day or
participant takes precedence over the time.

Accepting the proposed diary time is different from entering it: it is not
applied to a changed issue. A recorded awakening is kept. If the diary has an
awakening time for the day, the day has none, and no issue asks for one,
conversion raises or warns, so clear the decision.

An empty decision is unresolved. ``errors="raise"`` then stops conversion;
``errors="warn"`` returns advisory results and issues.

Spreadsheet and interactive workflows
-------------------------------------

For spreadsheet review, write and reload the issue table:

.. code-block:: python

    issues.to_csv("conversion_issues.csv")
    decisions = cw.logs.load_conversion_issue_report("conversion_issues.csv")

For notebook review, use the optional editor. **Refresh remaining issues**
applies current decisions in warning mode, hides resolved or superseded rows,
and exposes any remaining downstream issue. A diary-backed ``accept`` that
cannot be applied is reset to **Leave unresolved** and remains visible for
manual correction; other successfully applied decisions are still hidden. An
entered decision that was not applied stays in the grid as unresolved, and the
status names the reason. So does a diary decision that you entered with
``change`` if the diary has no usable value for it. Choose **Leave unresolved**
to clear such a row, or change the decision, and refresh again. After a
rejected entered decision, the current issue of the same kind and target is
shown as **Leave unresolved** instead of with a prefilled ``accept``, so that
only a decision you make there replaces yours. The final conversion is always a
separate strict call using ``editor.decisions``.

.. figure:: ../images/conversion_issue_editor.png
    :alt: Interactive conversion-issue editor with an issue grid and decision panel
    :width: 100%

    The Jupyter editor displays the prioritized issue queue beside the selected
    issue's proposal, valid decision controls, and complete provenance.

.. code-block:: python

    from IPython.display import display

    editor = cw.logs.interactive_conversion_issue_report(raw_logs, issues)
    display(editor.widget)

Select grid rows with the mouse or arrow keys. Both navigation methods keep the
adjacent issue details and decision controls synchronized with the active row.
