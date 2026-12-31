# Changelog
All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/) (+ the Migration Guide),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Fixed

- A scan or awakening in the repeated hour of the autumn clock change no longer
  stops the conversion with `AmbiguousTimeError`. The time keeps its UTC offset,
  so both occurrences of the hour stay different instants. Such a recording now
  returns values; other results do not change.
- Timezone-naive logs (`tz=None`) no longer raise `TypeError` when an entered
  sorting is checked after the day or sample was dropped.
- Every entered decision (`change`, `override_expected_sample`, or a drop) that
  is not applied now raises with `errors="raise"` and warns with
  `errors="warn"`. Before, some were ignored without notice: for example a
  sampling time, a collection-date mapping, or a sample override whose issue a
  changed re-registration removed, a decision set on an issue it has no effect
  on, or an override of a scan that stays excluded. An accepted diary sampling
  time is reported if its issue is gone, the diary has a usable value, the
  sample has no time, and no issue asks for one.
  Results do not change, but **some strict conversions that ran before now
  stop**, because they left out an entered decision. This affects 1.0.0 and
  1.0.1. Recheck results made with such decisions: convert again with
  `errors="warn"` and read the warnings. The conversion guide lists the cases
  that stay quiet.

- A submitted `drop_participant`, `drop_day`, or `drop_sample` could be silently
  ignored when another submitted decision changed the issue that carried it, for
  example by accepting an expected-sample override next to a duplicate scan. The
  dropped participant, day, or sample then remained in the converted results,
  also with `errors="raise"`. This affects 1.0.0 and 1.0.1. Recheck results made
  with drop decisions: convert again and compare, or check that everything you
  dropped is missing from the results. A drop now also removes scans of its day
  that were left out until another correction, such as accepting a
  re-registration, was accepted.
- Such a drop on a changed or removed issue is not applied, and now raises with
  `errors="raise"` and warns with `errors="warn"`, if its participant, day, or
  sample is not part of the results, if the day belongs to a registration that a
  re-registration or collection-date decision moved data into or out of (this
  covers all days of that registration), or, for `drop_sample`, if the sample
  holds a scan that another decision assigned to it. A drop on an issue that is
  still part of the report applies to the day or sample as it is after all
  corrections, as before.
- `drop_participant` on a cohort-wide issue, which was ignored without notice,
  now raises or warns.
- A drop whose issue was changed by accepting a collection date or a sample
  override no longer fails with "Issue decisions contain IDs that were not
  reproduced".
- A manual awakening time entered with `change` (a typed time or
  `use_manual_diary_awakening_time`) could be silently lost when another
  submitted decision changed or removed its `missing_awakening_time` issue, for
  example by changing a re-registration. The day then had no awakening time, or
  the app's time, without notice, also with `errors="raise"`. This affects
  1.0.0 and 1.0.1. Recheck results made with manual awakening times: convert
  again and compare, or check that every entered time is in the results. Such a
  time is now applied if its day has no awakening time and its date matches the
  day's collection date. Otherwise it raises with `errors="raise"` and warns
  with `errors="warn"`; the conversion guide lists the cases. A decision on the
  current issue of the day replaces the earlier time. An accepted diary proposal
  is not applied to a changed issue, and now raises or warns if the diary has a
  time for the day, the day has none, and no issue asks for one.
- A manual awakening time whose issue was changed by accepting a collection
  date, sample override, duplicate scan, registration order, or
  re-registration no longer fails with "Issue decisions contain IDs that were
  not reproduced".
- The interactive conversion-issue editor no longer hides a drop, awakening
  time, or sampling-time patch that a refresh did not apply. Before, the grid
  showed no open issue and no message, and the strict conversion with
  `editor.decisions` then failed on a decision that could not be cleared. Such a
  decision now stays in the grid as unresolved with its reason, until it is
  changed, cleared, or replaced. After a rejected awakening time, the current
  awakening issue of the day has no prefilled `accept`. A diary decision entered
  with `change` that the diary has no usable value for is no longer reset; it
  stays in the same way.
- The interactive conversion-issue editor no longer always shows **Leave
  unresolved** in the decision dropdown, which resolves the known limitation
  listed under 1.0.1. It now shows the stored decision, and choosing **Leave
  unresolved** clears a prefilled `accept` directly. Before, this had no effect
  and the proposed action was still applied. If you meant to leave issues
  unresolved in the editor, check your saved decisions, as converted results may
  include those actions.
- A stored decision that is not offered for an issue is shown as such in the
  dropdown.
- A decision cleared to **Leave unresolved** in the editor stays cleared when
  another decision, such as **Drop participant** on another issue, supersedes
  the issue. Before, a refresh stored it as `accept` again. Applying it in the
  next conversion could change the issue that carried the drop, so the drop was
  silently lost and the dropped participant or day appeared in the converted
  results. Check that dropped participants and days are absent from results
  prepared with the editor.
- The editor no longer offers **Drop day** or **Drop sample** for issues without
  a day or sample in reports loaded from CSV. Choosing one made the refresh
  fail.
- When **Change handling** or **Override expected sample** still needs a value,
  the editor now says so below the value field. A refresh then converts nothing,
  keeps all decisions, names the affected issues and selects the first one. The
  error raised by `editor.decisions` names them as well.
- After a refresh with an invalid manual-diary value, the editor could also
  reset valid diary decisions of the same participant and day (with reports
  loaded from CSV, or with an invalid awakening time), so their diary times were
  missing from the converted results. Now only the decisions with the invalid
  value are reset. This affects 1.0.1 only, as 1.0.0 did not reset decisions
  automatically. Check diary decisions that you prepared with the editor.
  Participant and sample IDs with special characters such as backslashes are now
  matched, and an invalid typed awakening time selects its own issue.

## [1.0.1] - 2026-08-24

No numerical or scientific computations changed. After a refresh, the
interactive conversion-issue editor can return an empty decision where 1.0.0
returned `accept`. The final conversion with `errors="raise"` then stops at that
issue instead of applying the proposed action.

### Changed

- When a diary-backed decision cannot be applied during **Refresh remaining
  issues**, the interactive conversion-issue editor resets that issue to
  **Leave unresolved**, applies the remaining decisions, and selects the issue
  for manual correction instead of failing the whole refresh.
- The editor shows a progress message and disables the refresh button while a
  refresh is running.
- Reworked the README and shortened the package description.

### Fixed

- Decisions cleared to **Leave unresolved** (empty `user_decision`) are kept for
  issues that are still unresolved after a refresh. Previously, the refresh
  restored the default `accept`, so the final conversion could apply a proposed
  action that the user had cleared. Known limitation: the decision control shows
  **Leave unresolved** also for issues whose stored decision is still the default
  `accept`. Check `user_decision` in the grid; to clear it, select another option
  first and then **Leave unresolved**.
- Selecting grid rows with the arrow keys updates the issue details and
  decision controls.
- Errors raised while the editor updates its table after a refresh are shown in
  the editor status.
- Corrected an author's given name in the preferred citation in `CITATION.cff`.

## [1.0.0] - 2026-08-01

### Added

- Registration-aware raw-log conversion based on ordered `study_metadata`
  configurations, with optional protocol manifests and explicit provenance.
- Optional tabular raw-log issue reports with stable issue IDs, proposed
  resolutions, prioritized participant/code indexing, executable default
  decisions, and CSV round-tripping.
- Safe reassignment proposals for scans logged against a duplicate scheduled
  sample that identify an otherwise missing registered sample.
- Schedule-based sampling-time patching as the proposed resolution for expected
  samples without a barcode scan.
- Wide-format manual diary loading with one participant/day per row and
  position-based `sampling_time_1`, `sampling_time_2`, ... columns.
- Diary-based awakening- and sampling-time patches, with explicit
  `YYYY-MM-DD HH:MM` awakening decisions retained as a manual override.
- Concise `use_manual_diary_*` report actions and an explicit
  `change`/`use_default` sampling decision for registered schedule fallbacks.
- Automatic and manually parameterized expected-sample overrides for scans whose
  logged expected ID is absent from the active registration.
- Configurable earliest/latest collection-date selection and position-based
  reassignment of complete collection dates to canonical study days.
- Manual canonical-registration overrides for possible re-registrations, with
  numeric or `study_name` targets and opaque sample identifiers remapped by
  their registered positions.
- Study names retained in registration schedules, protocol reports, and
  extracted day/sample views.
- Positional saliva merging by participant, canonical day, and metadata-defined
  sample position.
- Saliva merging with required index levels in any order and additional
  laboratory index levels retained as merged metadata columns.
- Recursive participant-folder raw-log loading with deterministic combined
  CSV/ZIP selection and an optional source audit.
- Researcher-oriented raw-log API documentation covering the two-pass issue
  workflow, proposed actions, user decisions, diaries, and registration audits.
- Canonical study-result CSV loading that reconstructs the participant index,
  three-level columns, timezone-aware timestamps, and nullable value types,
  with an optional analysis-focused representation for saliva merging.
- Configurable sample- and day-level compliance checks for awakening-relative,
  consecutive, and fixed-clock sampling times, persisted in canonical study
  results and exposed through the existing sample/day extractors.
- A descriptive ``drop_non_compliant_samples`` helper for removing affected
  participant-days by default, or individual failed samples when requested,
  from extracted or saliva-merged long data.
- Compliance summaries and visual quality-control plots for timelines,
  compliance proportions, and sampling-time deviations, plus CARWatch-aligned
  saliva-response curves with bootstrap confidence bands.

### Changed

- Saliva feature batches prepare and validate each sampling curve once instead
  of repeating the same pivot for every metric.
- Non-monotonic event order inside a source file is warning-only because
  registration-aware conversion sorts events by their recorded timestamps.
- Conversion issues use one shared report/warn/raise handler and edited issue
  reports are normalized once per conversion.
- Raw-event extractors, the awakening-only summary extractor, and generic
  saliva reshaping/descriptive-statistics helpers now emit deprecation
  warnings in favor of canonical summary views and focused analysis packages.
- Mixed registration schedules now map relative samples first and subsequent
  fixed-clock samples by their ordered positions.

### Removed

- Metadata-free raw-log conversion and its file-based day assignment,
  sample-name advancement, and hard-coded legacy sample mapping.
- Sampling-time imputation from `merge_saliva()`. Missing times must be
  resolved during raw-log conversion through registration metadata, a manual
  diary, or the converter's explicit fallback schedule.
