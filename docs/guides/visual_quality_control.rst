Visual quality control
======================

CARWatch plotting functions accept complete wide Study Results and results
enriched with laboratory values. They return normal Matplotlib figures and
axes, so titles, labels, limits, and export settings can be adapted in a
notebook.

Participant-day timeline
------------------------

:func:`carwatch.plotting.plot_sampling_timeline` is the primary record-level
audit. Colour encodes compliance; marker shape encodes timestamp provenance.
Hollow grey circles show protocol targets and light-blue diamonds show the
app-updated target used for later relative samples. Arrows and labels show the
signed timing deviation.

.. code-block:: python

    fig, ax = cw.plotting.plot_sampling_timeline(
        study_results, participant="vp01", day="D1", figsize=(10, 6)
    )

Use the optional notebook selector for routine inspection:

.. code-block:: python

    widget = cw.plotting.interactive_sampling_timeline(study_results)
    display(widget)

Install it with ``uv add "carwatch[interactive]"`` when necessary.

Cohort-level checks
-------------------

.. code-block:: python

    cw.plotting.plot_compliance_overview(study_results)
    cw.plotting.plot_timing_deviation(study_results)
    cw.plotting.plot_saliva_curve(merged_results, value="cortisol")

Use the compliance overview to locate protocol positions with systematic
problems, timing deviations to assess direction and magnitude of delay, and
saliva curves to inspect aligned biomarker trajectories.
