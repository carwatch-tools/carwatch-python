CARWatch visualizations
=======================

.. currentmodule:: carwatch.plotting

These functions visualize final long CARWatch tables. They never modify raw
logs, conversion decisions, or laboratory measurements. All return a
``(fig, ax)`` tuple so figures can be adapted or saved in a notebook.

Sampling timeline
-----------------

.. autofunction:: plot_sampling_timeline

Compliance overview
-------------------

.. autofunction:: plot_compliance_overview

Timing deviation
----------------

.. autofunction:: plot_timing_deviation

Saliva response curves
----------------------

.. autofunction:: plot_saliva_curve
