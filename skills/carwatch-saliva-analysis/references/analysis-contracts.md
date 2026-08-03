# Analysis contracts

## Canonical Study Results

Use complete wide results for package operations. The dataframe is indexed by
`participant` and has column levels `day`, `sample`, and `variable`. Day-level
fields use `sample="day"`; laboratory values and timing fields are sample-level.

Use `extract_day_summary_from_summary()` or `extract_sample_events_from_summary()`
only when a custom long table is needed. The package's own merge, compliance,
plotting, and CARWatch feature functions accept wide results directly.

## Match laboratory values correctly

Use `match_on="sample"` only when the laboratory export contains registered
physical sample IDs. Use `match_on="position"` when it contains participant,
canonical day, and registered sample position. Extra laboratory index levels
are allowed only if the required match keys remain unique.

With swap correction, `recorded_sample` is the physical tube collected at a
position. It can therefore differ from `scheduled_sample`. Treat both as
provenance; never parse identifiers for structure.

## Interpret meaningful missing values

- `scheduled_sampling_time` can be missing for awakening-relative schedules.
- Timing fields can be missing for dropped, missing, or unassessed samples.
- `sample_compliant` is `True` or `False` when assessed; missing means timing
  was not assessed.
- Laboratory values are missing when the laboratory result is absent, not
  because the result was converted to a display-only table.

## Curve features

`compute_features_from_carwatch()` uses `sample_position` order and observed
`time_min`. Complete AUC and slope metrics require all required measurements
and strictly increasing times within the participant/day series. Maintain
additional index-level grouping, such as condition, if it identifies separate
curves.
