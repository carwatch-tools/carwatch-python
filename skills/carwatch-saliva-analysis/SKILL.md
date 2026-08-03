---
name: carwatch-saliva-analysis
description: Merge laboratory saliva measurements with CARWatch Study Results and perform compliance, feature, and visual quality-control analysis. Use when working with cortisol or other saliva exports, tube swaps, positional matching, actual sampling times, response features, or CARWatch plots.
---

# CARWatch Saliva Analysis

Use this skill after raw-log conversion has been resolved. Read
`references/analysis-contracts.md` before choosing a laboratory merge key or
calculating curve features.

## Start with complete Study Results

```python
import carwatch as cw

study_results = cw.io.load_study_results("study_results.csv")
```

Do not use `simple=True` as analytical input. It omits schedule and provenance
fields required for merge, compliance, feature, and plotting functions.

## Merge laboratory values

Choose one matching mode deliberately:

```python
# Laboratory file contains the physical registered tube ID.
saliva = cw.io.load_saliva("cortisol_by_tube.csv", saliva_type="cortisol")
merged_results = cw.merge.merge_saliva(
    study_results, saliva, match_on="sample", correct_swaps=True
)
```

```python
# Laboratory data identify canonical day and registered position.
saliva_by_position = cortisol.set_index(["participant", "day", "sample_position"])
merged_results = cw.merge.merge_saliva(
    study_results, saliva_by_position, match_on="position", correct_swaps=True
)
```

With `correct_swaps=True`, a recorded tube is assigned to the position at which
it was collected. If no recorded sample exists, the scheduled sample is the
fallback. Never manufacture laboratory sample IDs from day labels or tube-name
prefixes.

`merge_saliva()` returns the same canonical wide representation it receives.
Use `cw.io.save_study_results()` and `cw.io.load_study_results()` for both
unmerged and saliva-enriched results.

## Use compliance before curve features

```python
summary = cw.compliance.summarize_compliance(merged_results)
non_compliant = cw.compliance.find_non_compliant_samples(merged_results)
analysis_results = cw.compliance.drop_non_compliant_samples(merged_results)
```

By default, `drop_non_compliant_samples()` clears the whole canonical day when
one assessed sample fails. Set `drop_entire_day=False` only when sample-level
analysis remains valid. Missing compliance means it was not assessed; an
assessed but indeterminate timing value is non-compliant.

## Calculate response features from actual times

```python
features = cw.saliva.compute_features_from_carwatch(
    analysis_results,
    saliva_type="cortisol",
)
```

The CARWatch adapter groups by `participant`, `day`, and any additional
non-sample grouping levels; it orders samples by `sample_position` and uses
actual `time_min` values. AUC and slope therefore require complete, strictly
increasing sampling times. Do not substitute nominal 0/30/45/60-minute values
for observed CARWatch timing.

For generic non-CARWatch saliva tables, use `cw.saliva.compute_features()` and
provide `group_levels`, `sample_level`, and, where necessary, `sample_times`.

## Visual quality control

```python
fig, ax = cw.plotting.plot_compliance_overview(merged_results, view="heatmap")
fig, ax = cw.plotting.plot_timing_deviation(merged_results)
fig, ax = cw.plotting.plot_saliva_curve(merged_results, saliva_type="cortisol")
fig, ax = cw.plotting.plot_sampling_timeline(
    merged_results, participant="vp01", day="D1"
)
```

All plotting functions accept canonical wide results or explicit long
day/sample tables. Timeline colours encode compliance; marker shape encodes
the timestamp source (`app`, `manual_diary`, or `schedule`).

Use `cw.plotting.interactive_sampling_timeline(merged_results)` in Jupyter for
participant/day selection. Install `carwatch[interactive]` first.
