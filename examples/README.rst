Synthetic CARWatch workflows
============================

These notebooks reproduce the CARWatch workflow with deterministic
synthetic data generated locally by ``carwatch.example_data``. They do not
contain or download study data.

Run them in order:

1. ``Synthetic_Study_Log_Processing.ipynb`` generates the data and resolves
   registration and manual-diary issues through the conventional CSV workflow.
2. ``Synthetic_Study_Interactive_Log_Processing.ipynb`` is the equivalent
   notebook-only workflow using the interactive issue editor. Run this instead
   of the conventional log-processing notebook.
3. ``Synthetic_Study_Cortisol_Merge.ipynb`` adds realistic positional cortisol
   measurements and computes cortisol features.
4. ``Synthetic_Study_Plotting.ipynb`` creates timing, compliance, and cortisol
   plots from the final merged Study Results.

All generated files are written below ``playground/data/example_studies``,
which is ignored by Git.
