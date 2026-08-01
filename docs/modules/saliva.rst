Saliva features
===============

.. currentmodule:: carwatch.saliva

``compute_features_from_carwatch`` calculates response features directly from
canonical wide Study Results, including laboratory values merged with
``merge_saliva``. The other functions also support generic saliva data for
researchers who work with established long-format tables.

Response metrics
----------------

.. autofunction:: compute_features

.. autofunction:: compute_features_from_carwatch

.. autofunction:: auc

.. autofunction:: slope

.. autofunction:: initial_value

.. autofunction:: max_value

.. autofunction:: max_increase

Descriptive summaries
---------------------

.. autofunction:: standard_features

.. autofunction:: mean_se

Utilities
---------

.. currentmodule:: carwatch.saliva.utils

.. autofunction:: saliva_feature_wide_to_long

.. autofunction:: sample_times_datetime_to_minute
