Synthetic studies
=================

:func:`carwatch.example_data.generate_synthetic_study_data` creates deterministic
local data for training, examples, tests, and continuous integration. Generated
files are ordinary CARWatch inputs: participant folders with raw logs, a wide
manual diary, an editable issue report, and optional positional cortisol data.

.. code-block:: python

    root = cw.example_data.generate_synthetic_study_data(
        "playground/data/example_studies/car_training",
        n_participants=80,
        non_compliant_sample_ratio=0.10,
        missing_awakening_time_ratio=0.01,
        missing_sampling_time_ratio=0.02,
        create_cortisol_data=True,
        random_state=42,
    )

``study_config`` accepts Study Manager-style configuration dictionaries or a
decoded QR payload. It can define one or more registrations, ordered opaque
tube IDs, relative and absolute schedules, study names, and conditions.
``random_state`` controls timings, barcodes, omissions, and cortisol values;
pass ``None`` only when a new random study is intended.

The generator validates its own output through the current first- and
second-pass converter unless ``validate=False`` is explicitly selected for
speed-sensitive teaching or test workflows.
