Manual measurement diaries
==========================

A manual diary is the primary patch source for missing awakening and sampling
timestamps. It does not overwrite an existing CARWatch timestamp. It is used
only when an accepted issue action explicitly requests a diary value.

Wide CSV schema
---------------

Each row represents one participant and canonical day. Required columns are
``participant``, ``day``, ``date``, and ``awakening_time``. Dynamic columns
``sampling_time_1``, ``sampling_time_2``, and so on refer exclusively to
registered sample positions.

.. code-block:: text

    participant,day,date,awakening_time,sampling_time_1,sampling_time_2,sampling_time_3,sampling_time_4
    vp01,D1,2026-03-02,06:15,06:18,06:48,07:03,07:18

Dates are strict ``YYYY-MM-DD`` values and times are local 24-hour ``HH:MM``
values. Empty timestamp cells are permitted until a submitted decision needs
that field. Sampling positions must be consecutive: positions 1, 2, and 4
without position 3 are invalid.

Load once and reuse in conversion
---------------------------------

.. code-block:: python

    manual_diary = cw.io.load_manual_diary("manual_diary.csv")
    study_results = cw.logs.convert_raw_logs_to_study_manager_summary(
        raw_logs,
        issue_decisions=decisions,
        manual_diary=manual_diary,
        errors="raise",
    )

An accepted ``use_manual_diary_sampling_time`` uses the diary entry matching
``participant``, canonical ``day``, and ``sample_position``. An accepted
``use_manual_diary_awakening_time`` uses the matching awakening cell. The
timestamp is localized in the raw-log timezone and its provenance becomes
``manual_diary``.

Schedule fallback
-----------------

For a missing sampling event, ``change`` plus ``user_decision_value="use_default"``
deliberately bypasses the diary. CARWatch uses registered relative times,
registered absolute times, and then an explicitly supplied
``sampling_schedule``. Relative fallback still requires a usable awakening
time. There is no analogous automatic fallback for a missing awakening event.
