CARWatch visualizations
=======================

.. currentmodule:: carwatch.plotting

These functions visualize final long CARWatch tables. They never modify raw
logs, conversion decisions, or laboratory measurements. Static plotting
functions return a ``(fig, ax)`` tuple so figures can be adapted or saved in a
notebook. ``interactive_sampling_timeline`` displays and returns an IPython
widget for participant-day inspection.

Sampling timeline
-----------------

.. autofunction:: plot_sampling_timeline

.. autofunction:: interactive_sampling_timeline

Compliance overview
-------------------

.. autofunction:: plot_compliance_overview

Timing deviation
----------------

.. autofunction:: plot_timing_deviation

Saliva response curves
----------------------

.. autofunction:: plot_saliva_curve
