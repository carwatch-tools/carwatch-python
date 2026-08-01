Study configuration and registrations
=====================================

CARWatch reconstructs the protocol from the chronological ``study_metadata``
events recorded by the app. A configuration contains the ordered ``saliva_ids``,
relative ``saliva_times``, optional ``saliva_absolute_times``, ``study_days``,
and the human-readable ``study_name``.

Relative and absolute schedules
-------------------------------

``saliva_times`` contains intervals in minutes. The first relative interval is
measured from awakening; every later relative interval is measured from the
previous successful scan. A four-sample CAR schedule is commonly
``[0, 30, 15, 15]``.

``saliva_absolute_times`` adds fixed local-clock samples after the relative
positions, for example ``["12:00", "17:00"]`` in a diurnal profile. These are
checked against their registered clock times rather than against the prior
sample.

Registrations and protocol order
--------------------------------

A participant can re-register the app during a study. CARWatch treats changed
metadata as a new registration, even when a participant's physical tube labels
are arbitrary or reused in another registration. The package infers a shared
canonical order from cohort-wide registration transitions when that order is
consistent and acyclic.

Supply ``protocol_manifest`` to the converter when cohort inference is not
sufficient: participant-specific configurations, an entirely missing
registration, ambiguous ordering, or a single incomplete participant are
typical cases. A manifest specifies ordered registration configurations and
their ``study_days``; it never depends on tube-ID prefixes. Each entry must
match the complete recorded configuration signature, including ordered sample
IDs, relative/absolute timing, and duplicate or evening-sample settings.

.. code-block:: python

    protocol_manifest = [
        {
            "study_name": "Control",
            "study_days": 2,
            "saliva_ids": ["control-1", "control-2", "control-3", "control-4"],
            "saliva_times": [0, 30, 15, 15],
            "saliva_absolute_times": [],
            "check_duplicates": False,
            "has_evening_salivette": False,
        },
        {
            "study_name": "Challenge",
            "study_days": 2,
            "saliva_ids": ["challenge-1", "challenge-2", "challenge-3", "challenge-4"],
            "saliva_times": [0, 30, 15, 15],
            "saliva_absolute_times": [],
            "check_duplicates": False,
            "has_evening_salivette": False,
        },
    ]
    study_results = cw.logs.convert_raw_logs_to_study_manager_summary(
        raw_logs,
        protocol_manifest=protocol_manifest,
    )

Inspect reconstructed protocol information
------------------------------------------

Use the compact protocol summary for routine review:

.. code-block:: python

    protocol = cw.logs.summarize_protocol(raw_logs)

Use the detailed schedule only when auditing metadata timestamps, source files,
or expected sample positions:

.. code-block:: python

    schedule = cw.logs.extract_registration_schedule_from_raw_logs(raw_logs)

The normal converter reconstructs this same schedule internally. It is not a
required preprocessing step.
