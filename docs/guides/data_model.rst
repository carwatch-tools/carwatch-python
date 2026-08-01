CARWatch data model and glossary
================================

CARWatch separates the app's raw event history from the reconstructed study
data used for analysis. This distinction makes corrections auditable: raw logs
are never edited, while accepted decisions determine how their events are
represented in final Study Results.

Workflow layers
---------------

``raw_logs``
    One row per app event. It includes ``study_metadata``, awakening events,
    and barcode scans, together with timestamps and source-file provenance.

``conversion_report``
    The first conversion pass produces a structured issue queue. It documents
    anomalies and proposed actions, but does not alter the raw events.

``study_results``
    The final, canonical wide dataframe returned by
    :func:`carwatch.logs.convert_raw_logs_to_study_manager_summary`. It is
    indexed by ``participant`` and uses three column levels: ``day``,
    ``sample``, and ``variable``.

``study_days`` and ``study_samples``
    Explicit day- and sample-level views returned by
    :func:`carwatch.logs.extract_day_summary_from_summary` and
    :func:`carwatch.logs.extract_sample_events_from_summary`. Use these for
    tabular inspection. Package merge, quality-control, plotting, and feature
    functions accept complete wide Study Results directly.

Glossary and conventions
------------------------

Participant
    The stable participant identifier used in raw logs, manual diaries,
    laboratory tables, and final results. CARWatch does not derive it from a
    filename.

Registration
    A chronological app configuration epoch created by a ``study_metadata``
    event. It contains the study name, ordered sample IDs, schedule, and one
    or more expected study days. A registration is not necessarily one day.

Study name
    The human-readable identifier stored in a registration. It identifies a
    registration configuration across participants more clearly than its
    reconstruction number.

Registration day
    The scheduled day within one registration, obtained from ``day_expected``.
    A registration with ``study_days=2`` therefore has registration days 1 and
    2.

Canonical day
    The analysis day identifier ``D1``, ``D2``, and so on. CARWatch flattens
    chronological ``(registration, registration_day)`` pairs into this shared
    protocol order while retaining both components as provenance. Canonical
    days are never inferred from tube-ID prefixes or source filenames.

Scheduled sample
    The physical sample ID expected at a registered sample position. It is an
    opaque identifier: names such as ``A1`` or ``tube-x`` have no structural
    meaning to the package.

Recorded sample
    The sample ID recorded by the app during a barcode scan. It can differ from
    the scheduled sample after a tube swap or app error.

Sample position
    The one-based position in the ordered ``saliva_ids`` list of the active
    registration. Positional laboratory matching uses this field rather than
    physical tube text.

Protocol target time
    The planned time from the registered schedule. For relative samples it is
    calculated from awakening and the nominal intervals; absolute samples use
    their registered local clock time.

App-updated target time
    For later relative samples, the CARWatch app sets the next alarm relative
    to the preceding successful scan. This updated target is therefore used
    for observed timing deviations and compliance checks.

Sampling-time source
    ``app`` denotes a raw barcode scan, ``manual_diary`` an accepted diary
    patch, and ``schedule`` a permitted schedule fallback. It describes the
    timestamp source independently of compliance.

Complete and display-only results
---------------------------------

Use complete results for all analysis operations:

.. code-block:: python

    study_results = cw.io.load_study_results("study_results.csv")

``simple=True`` creates a compact display table. It intentionally omits
provenance and schedule fields and is rejected by merge, quality-control,
plotting, and feature functions. Reload the complete result before analysis.

.. code-block:: python

    display_results = cw.io.load_study_results("study_results.csv", simple=True)
