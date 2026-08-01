End-to-end notebooks
====================

The repository includes complete synthetic teaching workflows in the
``examples`` directory. Unlike the task-focused example gallery, these
notebooks retain intermediate tables and explain the sequence of an entire
analysis. They generate their own ignored local data below
``playground/data/example_studies``.

Conventional or interactive log processing
------------------------------------------

``CARWatch_Log_Processing.ipynb``
    Generates a synthetic study, imports participant folders, creates the
    first conversion report, exports and reloads CSV decisions, applies the
    manual diary, and saves final Study Results.

``Synthetic_Study_Interactive_Log_Processing.ipynb``
    Covers the same workflow through the optional notebook issue editor. Run
    this instead of the conventional log-processing notebook when decisions
    are reviewed in Jupyter.

Cortisol merge and plotting
---------------------------

``CARWatch_Log_Cortisol_Merge.ipynb``
    Loads final Study Results, merges generated positional cortisol data, and
    computes actual-time cortisol features.

``CARWatch_Plotting.ipynb``
    Produces compliance, timing, cortisol, and interactive timeline plots from
    the merged results.

Install the interactive extra before running either interactive notebook:

.. code-block:: bash

    uv add "carwatch[interactive]"

Use the shorter :doc:`../auto_examples/index` pages for one focused operation,
such as positional merging or compliance filtering.
