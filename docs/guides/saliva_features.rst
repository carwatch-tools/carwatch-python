Saliva response features
========================

Use actual CARWatch sampling times for cortisol and other saliva-response
features. Nominal 0/30/45/60-minute labels are not substituted for recorded,
diary-patched, or schedule-derived times.

CARWatch Study Results
----------------------

After merging a numeric laboratory variable, calculate the standard feature
set directly from canonical wide results:

.. code-block:: python

    features = cw.saliva.compute_features_from_carwatch(
        merged_results,
        saliva_type="cortisol",
    )

The adapter groups by participant, canonical day, and any additional
non-sample grouping levels; it orders samples using ``sample_position`` and
uses ``time_min``. The output includes AUCg, AUCi, initial value, maximum,
maximum increase, and slope features.

Feature availability
--------------------

Timing-dependent features require a complete biomarker curve and a complete,
strictly increasing sampling-time series. If either requirement is not met,
the time-dependent values are missing for that curve. This protects analyses
from invalid AUC or slope estimates rather than applying nominal timing.

Generic saliva tables
---------------------

For external long-format saliva data, use
:func:`carwatch.saliva.compute_features`. Explicit ``group_levels`` and
``sample_level`` can refer to dataframe columns or index levels. The generic
helper :func:`carwatch.saliva.utils.sample_times_datetime_to_minute` prepares
external datetime-like times when needed.

``standard_features`` and ``mean_se`` provide descriptive summaries for users
who prefer package-level helpers over manual pandas aggregation.
