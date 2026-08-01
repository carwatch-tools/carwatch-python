Saliva merging
==============

.. currentmodule:: carwatch.merge

Merge laboratory measurements into canonical wide Study Results. Physical-ID
matching is appropriate when the laboratory export contains the registered tube
identifiers. Positional matching uses canonical day and ``sample_position`` and
therefore remains valid when registrations use opaque or changing tube IDs.

.. autofunction:: merge_saliva
