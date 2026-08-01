Laboratory saliva integration
=============================

Convert and resolve raw logs before merging laboratory values. The merge adds
measurements to complete canonical wide Study Results and preserves all timing,
registration, compliance, and provenance fields.

Physical-ID matching
--------------------

Use physical-ID matching when the laboratory export contains the actual
registered tube IDs. The minimal CSV has ``participant``, ``sample``, and one
numeric biomarker column:

.. code-block:: text

    participant,sample,cortisol
    vp01,tube-x,14.2

.. code-block:: python

    saliva = cw.io.load_saliva("cortisol.csv")
    merged_results = cw.merge.merge_saliva(
        study_results, saliva, match_on="sample", correct_swaps=True
    )

With ``correct_swaps=True``, the recorded tube determines the laboratory match.
This assigns a swapped tube to the position at which it was actually collected.
When no recorded sample exists, the scheduled sample is the documented
fallback.

Positional matching
-------------------

Use positional matching when laboratory data identify a participant, canonical
day, and sample number but not the physical tube. Positions are resolved by the
active registration schedule and remain valid for arbitrary or reused tube IDs.

.. code-block:: python

    cortisol = pd.read_csv("cortisol_by_position.csv")
    saliva = cortisol.set_index(["participant", "day", "sample_position"])
    merged_results = cw.merge.merge_saliva(
        study_results, saliva, match_on="position", correct_swaps=True
    )

The required merge levels may appear in any index order. Additional index
levels are retained as metadata if they remain unique for each required merge
key. Values constant within participant-day become day-level variables, such
as ``condition``; varying values remain sample-level variables.

Save the merged result with :func:`carwatch.io.save_study_results` rather than
flattening its participant index or three-level columns.
