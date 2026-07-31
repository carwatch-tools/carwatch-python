"""Sampling-compliance rules for CARWatch study data."""

from __future__ import annotations

import math
from dataclasses import dataclass
from numbers import Real

import pandas as pd

__all__ = ["SamplingComplianceChecker"]


@dataclass(frozen=True)
class SamplingComplianceChecker:
    """Configure and evaluate sampling-time compliance.

    CARWatch distinguishes awakening-relative samples from samples scheduled at
    fixed clock times. For the first relative sample, the observed interval is
    measured from awakening. Later relative samples are measured from the
    preceding relative sample. Fixed-time samples are compared directly with
    their scheduled local clock time.

    Parameters
    ----------
    awakening_delay_tolerance_min
        Maximum absolute deviation, in minutes, allowed for the first relative
        sample compared with awakening.
    sampling_delay_tolerance_min
        Maximum absolute deviation, in minutes, allowed for each later relative
        sample compared with its registered interval from the preceding sample.
    absolute_time_tolerance_min
        Maximum absolute deviation, in minutes, allowed for samples registered
        at a fixed clock time.
    check_absolute_times
        Whether fixed-time samples are checked against their registered clock
        times. When disabled, their presence is still required for day-level
        compliance, but their timing is not assessed.

    Notes
    -----
    Pass the checker to
    :func:`carwatch.logs.convert_raw_logs_to_study_manager_summary`. The
    converter supplies the reconstructed registration schedule and stores the
    resulting flags in the canonical summary. The sample and day extractors
    only reshape these stored results.

    A deviation exactly equal to its tolerance is compliant. Tolerances are
    symmetric: both early and late sampling can be non-compliant.

    """

    awakening_delay_tolerance_min: float = 5.0
    sampling_delay_tolerance_min: float = 5.0
    absolute_time_tolerance_min: float = 15.0
    check_absolute_times: bool = True

    def __post_init__(self) -> None:
        for name in (
            "awakening_delay_tolerance_min",
            "sampling_delay_tolerance_min",
            "absolute_time_tolerance_min",
        ):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, Real):
                raise TypeError(f"{name!r} must be a non-negative number.")
            if not math.isfinite(float(value)) or float(value) < 0:
                raise ValueError(f"{name!r} must be a finite, non-negative number.")
        if not isinstance(self.check_absolute_times, bool):
            raise TypeError("'check_absolute_times' must be a boolean.")

    def evaluate_samples(self, samples: pd.DataFrame) -> pd.DataFrame:
        """Evaluate a normalized table of expected sampling positions.

        This method is primarily used by the raw-log converter. Researchers
        normally configure a checker and pass it to the converter instead of
        constructing this intermediate table manually.

        Parameters
        ----------
        samples
            One row per expected sample. Required columns are ``participant``,
            ``day``, ``scheduled_sample``, ``sample_position``,
            ``sampling_time``, ``awakening_time``, ``schedule_type``,
            ``expected_interval_min``, and ``scheduled_sampling_time``.

        Returns
        -------
        pandas.DataFrame
            A copy containing the additional columns
            ``actual_interval_min``, ``time_deviation_min``,
            ``compliance_checked``, ``sample_compliant``, and
            ``compliance_reason``.

        """
        required = {
            "participant",
            "day",
            "scheduled_sample",
            "sample_position",
            "sampling_time",
            "awakening_time",
            "schedule_type",
            "expected_interval_min",
            "scheduled_sampling_time",
        }
        missing = sorted(required.difference(samples.columns))
        if missing:
            raise ValueError(
                f"Sampling compliance input is missing required columns: {missing}."
            )
        result = samples.copy()
        result["actual_interval_min"] = pd.NA
        result["time_deviation_min"] = pd.NA
        result["compliance_checked"] = False
        result["sample_compliant"] = False
        result["compliance_reason"] = pd.NA

        for _, group in result.groupby(["participant", "day"], sort=False):
            ordered = group.sort_values("sample_position", kind="stable")
            previous_relative_time = pd.NaT
            relative_number = 0
            for index, row in ordered.iterrows():
                sampling_time = row["sampling_time"]
                schedule_type = row["schedule_type"]
                is_first_relative = False
                if schedule_type == "relative":
                    relative_number += 1
                    is_first_relative = relative_number == 1
                if pd.isna(sampling_time):
                    result.at[index, "compliance_reason"] = "missing_sampling_time"
                    if schedule_type == "relative":
                        previous_relative_time = pd.NaT
                    if schedule_type == "absolute" and not self.check_absolute_times:
                        result.at[index, "compliance_checked"] = False
                    else:
                        result.at[index, "compliance_checked"] = True
                    continue

                if schedule_type == "relative":
                    if is_first_relative:
                        reference_time = row["awakening_time"]
                        tolerance = float(self.awakening_delay_tolerance_min)
                        missing_reason = "missing_awakening_time"
                        failure_reason = "awakening_delay_outside_tolerance"
                    else:
                        reference_time = previous_relative_time
                        tolerance = float(self.sampling_delay_tolerance_min)
                        missing_reason = "missing_previous_sampling_time"
                        failure_reason = "sampling_delay_outside_tolerance"
                    previous_relative_time = sampling_time
                    result.at[index, "compliance_checked"] = True
                    if pd.isna(reference_time):
                        result.at[index, "compliance_reason"] = missing_reason
                        continue
                    actual_interval = _minutes_between(sampling_time, reference_time)
                    deviation = actual_interval - float(row["expected_interval_min"])
                    compliant = abs(deviation) <= tolerance
                    result.at[index, "actual_interval_min"] = actual_interval
                    result.at[index, "time_deviation_min"] = deviation
                    result.at[index, "sample_compliant"] = compliant
                    result.at[index, "compliance_reason"] = (
                        "within_tolerance" if compliant else failure_reason
                    )
                    continue

                if schedule_type != "absolute":
                    raise ValueError(
                        "Unsupported sampling schedule type: "
                        f"{schedule_type!r} for participant="
                        f"{row['participant']!r}, day={row['day']!r}, "
                        f"sample={row['scheduled_sample']!r}."
                    )
                if not self.check_absolute_times:
                    result.at[index, "sample_compliant"] = True
                    result.at[index, "compliance_reason"] = (
                        "absolute_time_check_disabled"
                    )
                    continue
                result.at[index, "compliance_checked"] = True
                scheduled_time = row["scheduled_sampling_time"]
                if pd.isna(scheduled_time):
                    result.at[index, "compliance_reason"] = (
                        "missing_scheduled_sampling_time"
                    )
                    continue
                deviation = _minutes_between(sampling_time, scheduled_time)
                compliant = abs(deviation) <= float(self.absolute_time_tolerance_min)
                result.at[index, "time_deviation_min"] = deviation
                result.at[index, "sample_compliant"] = compliant
                result.at[index, "compliance_reason"] = (
                    "within_tolerance"
                    if compliant
                    else "absolute_time_outside_tolerance"
                )

        result["actual_interval_min"] = pd.to_numeric(
            result["actual_interval_min"], errors="coerce"
        )
        result["time_deviation_min"] = pd.to_numeric(
            result["time_deviation_min"], errors="coerce"
        )
        result["compliance_checked"] = result["compliance_checked"].astype(bool)
        result["sample_compliant"] = result["sample_compliant"].astype(bool)
        result["compliance_reason"] = pd.array(
            result["compliance_reason"], dtype="string"
        )
        return result


def _minutes_between(later, earlier) -> float:
    return float((pd.Timestamp(later) - pd.Timestamp(earlier)).total_seconds() / 60)
