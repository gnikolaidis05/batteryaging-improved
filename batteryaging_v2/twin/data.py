"""Data loading and cleaning for the NASA Li-ion battery aging dataset.

Only `metadata.csv` is used (one row per charge / discharge / impedance test).
The module has no Streamlit dependency so it can be tested and reused.

Cleaning rules (all counted and reported, nothing is silently dropped):

* Cycle numbers are the index of the discharge test *before* any row is
  removed, so a failed measurement leaves a gap instead of shifting the
  numbering of every later cycle.
* A discharge row is invalid if its capacity is missing, below
  MIN_VALID_CAPACITY_AH (aborted run), or deviates from the local rolling
  median by more than OUTLIER_DEVIATION_AH (sensor glitch).
* A battery is usable for modelling if it keeps at least MIN_CYCLES valid
  cycles and its initial capacity lies in INITIAL_CAPACITY_RANGE_AH. Cells
  outside that window were run under different test protocols, so their
  capacity is not comparable with the rest of the fleet.
* Impedance values outside physical bounds (the raw file contains values
  around 1e12) are discarded.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

NOMINAL_CAPACITY_AH = 2.0
MIN_VALID_CAPACITY_AH = 0.3
OUTLIER_DEVIATION_AH = 0.35
OUTLIER_WINDOW = 7
MIN_CYCLES = 30
INITIAL_CAPACITY_RANGE_AH = (1.5, 2.1)
INITIAL_CAPACITY_CYCLES = 3
RE_BOUNDS_OHM = (0.0, 0.5)
RCT_BOUNDS_OHM = (0.0, 1.0)


@dataclass(frozen=True)
class FleetData:
    cycles: pd.DataFrame      # clean discharge cycles of every battery
    impedance: pd.DataFrame   # clean Re / Rct measurements mapped to cycles
    report: pd.DataFrame      # one row per battery: counts, usable flag, reason

    @property
    def usable(self) -> list[str]:
        return self.report.index[self.report["usable"]].tolist()


def soh_percent(capacity, reference_capacity: float):
    """State of health in percent relative to a reference capacity."""
    return np.asarray(capacity, dtype=float) / float(reference_capacity) * 100.0


def _rolling_outlier_mask(values: pd.Series) -> pd.Series:
    median = values.rolling(OUTLIER_WINDOW, center=True, min_periods=3).median()
    return (values - median).abs() > OUTLIER_DEVIATION_AH


def _clean_battery(group: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    group = group.sort_values("test_id").copy()
    group["Cycle"] = np.arange(1, len(group) + 1)
    n_raw = len(group)

    missing = group["Capacity"].isna()
    too_low = group["Capacity"] < MIN_VALID_CAPACITY_AH
    group = group[~(missing | too_low)]
    outlier = _rolling_outlier_mask(group["Capacity"])
    group = group[~outlier].reset_index(drop=True)

    info = {
        "raw_discharges": n_raw,
        "removed_missing": int(missing.sum()),
        "removed_aborted": int((too_low & ~missing).sum()),
        "removed_outliers": int(outlier.sum()),
        "valid_cycles": len(group),
    }
    return group, info


def _initial_capacity(capacities: pd.Series) -> float:
    return float(capacities.head(INITIAL_CAPACITY_CYCLES).median())


def load_fleet(path: str) -> FleetData:
    raw = pd.read_csv(path)
    raw["type"] = raw["type"].astype(str).str.lower()
    for col in ("Capacity", "Re", "Rct"):
        raw[col] = pd.to_numeric(raw[col], errors="coerce")

    discharge = raw[raw["type"] == "discharge"]
    impedance_raw = raw[raw["type"] == "impedance"]

    cycle_frames, impedance_frames, rows = [], [], []
    for battery, group in discharge.groupby("battery_id"):
        clean, info = _clean_battery(group)
        info["battery_id"] = battery

        reason = ""
        initial = np.nan
        if len(clean) < MIN_CYCLES:
            reason = f"only {len(clean)} valid cycles (< {MIN_CYCLES})"
        else:
            initial = _initial_capacity(clean["Capacity"])
            lo, hi = INITIAL_CAPACITY_RANGE_AH
            if not lo <= initial <= hi:
                reason = (f"initial capacity {initial:.2f} Ah outside "
                          f"{lo}-{hi} Ah (different test protocol)")
        info["initial_capacity"] = initial
        info["usable"] = reason == ""
        info["reason"] = reason
        info["temperature_c"] = (
            int(clean["ambient_temperature"].mode().iloc[0]) if len(clean) else np.nan
        )
        rows.append(info)

        if len(clean):
            clean = clean.assign(battery_id=battery)
            cycle_frames.append(clean)

        # Map each impedance test to the discharge cycle that precedes it.
        imp = impedance_raw[impedance_raw["battery_id"] == battery]
        imp = imp.dropna(subset=["Re", "Rct"])
        imp = imp[imp["Re"].between(*RE_BOUNDS_OHM, inclusive="neither")
                  & imp["Rct"].between(*RCT_BOUNDS_OHM, inclusive="neither")]
        if len(imp):
            discharge_ids = np.sort(group["test_id"].to_numpy())
            cycle = np.searchsorted(discharge_ids, imp["test_id"].to_numpy())
            impedance_frames.append(pd.DataFrame({
                "battery_id": battery,
                "Cycle": np.maximum(cycle, 1),
                "Re": imp["Re"].to_numpy(),
                "Rct": imp["Rct"].to_numpy(),
            }))

    cycles = pd.concat(cycle_frames, ignore_index=True)
    cycles = cycles[["battery_id", "Cycle", "Capacity", "ambient_temperature",
                     "test_id", "start_time"]]
    impedance = (pd.concat(impedance_frames, ignore_index=True)
                 if impedance_frames else pd.DataFrame(columns=["battery_id", "Cycle", "Re", "Rct"]))
    report = pd.DataFrame(rows).set_index("battery_id").sort_index()
    return FleetData(cycles=cycles, impedance=impedance, report=report)
