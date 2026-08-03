# Conversion decisions

Use the issue report as an ordered resolution queue. It is indexed and sorted
by participant, day, sample ID, and code so that protocol- and day-level
corrections precede sample-level effects.

| Issue code | Typical proposed action | Scope |
| --- | --- | --- |
| `invalid_study_metadata` | `ignore_metadata_event` | registration |
| `scan_before_registration_metadata` | `drop_sample` | sample |
| `ambiguous_protocol_order`, `cyclic_protocol_order` | `use_deterministic_protocol_order` | cohort |
| `registration_order_violation`, `possible_reregistration` | `reuse_registration` | registration/day |
| `manifest_registration_missing` | `keep_missing_registration` | registration |
| `invalid_day_expected` | `drop_sample` | sample |
| `multiple_collection_dates` | `use_earliest_collection_date` | day |
| `missing_awakening_time` | `use_manual_diary_awakening_time` | day |
| `expected_sample_not_in_active_metadata` | `override_expected_sample` or `drop_sample` | sample |
| `duplicate_scheduled_sample_events` | `keep_earliest_scan` or `reassign_to_recorded_sample` | sample |
| `non_increasing_sampling_times` | `drop_day` | day |
| `missing_scheduled_sample_event` | `use_manual_diary_sampling_time` | sample |

Use `accept` to execute the proposed action. Use an empty decision to leave an
issue unresolved. `keep` retains the conservative result without making a
correction. `drop_sample`, `drop_day`, and `drop_participant` clear only the
specified analysis scope and preserve raw-log provenance.

Use `change` with a valid value only for the affected code:

- multiple collection dates: `use_earliest_collection_date`,
  `use_latest_collection_date`, or a complete JSON date-to-canonical-day map;
- possible re-registration: `{"registration": 2}` or
  `{"registration": "study-name"}`;
- missing sample: `use_manual_diary_sampling_time` or `use_default`;
- missing awakening: `use_manual_diary_awakening_time` or local
  `YYYY-MM-DD HH:MM` timestamp;
- non-increasing times: `sort_samples_by_time`.

Use `override_expected_sample` with an exact case-sensitive registered sample
ID in `user_decision_value` when a safe automatic target is unavailable.

Accepted diary actions require an exact diary participant/day/position cell.
`use_default` for a missing sample uses registered relative times, then
registered absolute times, then `sampling_schedule`; a relative fallback needs
a usable awakening time. No automatic fallback exists for a missing awakening.
