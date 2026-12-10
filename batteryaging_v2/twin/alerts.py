"""Health status levels, robust anomaly detection and an event log."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

# Status levels in increasing severity.
NOMINAL, WATCH, WARNING, CRITICAL = "Nominal", "Watch", "Warning", "Critical"
LEVELS = (NOMINAL, WATCH, WARNING, CRITICAL)

RUL_CRITICAL_CYCLES = 15
RUL_WARNING_CYCLES = 35
SOH_WATCH_MARGIN = 5.0          # percent above the EOL threshold
ANOMALY_Z = 4.0
ANOMALY_MIN_DROP_AH = 0.05
ANOMALY_WINDOW = 15


@dataclass(frozen=True)
class Status:
    level: str
    title: str
    detail: str


def detect_anomaly(capacity) -> tuple[bool, float]:
    """Flag the latest cycle if its drop is far outside the recent fade pattern.

    Uses a robust z-score (median / MAD) of cycle-to-cycle changes so that normal
    noise and capacity-regeneration jumps do not trigger it. Returns
    (is_anomaly, latest change in Ah).
    """
    cap = np.asarray(capacity, dtype=float)
    if len(cap) < 8:
        return False, 0.0
    diffs = np.diff(cap)
    latest = float(diffs[-1])
    ref = diffs[-ANOMALY_WINDOW - 1:-1]
    median = np.median(ref)
    mad = np.median(np.abs(ref - median)) * 1.4826
    mad = max(mad, 0.01)
    z = (latest - median) / mad
    return bool(z < -ANOMALY_Z and latest < -ANOMALY_MIN_DROP_AH), latest


def classify(soh: float, eol_soh: float, rul: int | None, rul_beyond_horizon: bool,
             anomaly: bool, anomaly_drop: float) -> Status:
    if soh <= eol_soh:
        return Status(CRITICAL, "End of life reached",
                      f"State of health {soh:.1f}% is at or below the {eol_soh:.0f}% limit. "
                      "Replace the battery.")
    if rul is not None and rul <= RUL_CRITICAL_CYCLES:
        return Status(CRITICAL, "End of life imminent",
                      f"The model expects the {eol_soh:.0f}% limit within {rul} cycles.")
    if rul is not None and rul <= RUL_WARNING_CYCLES:
        return Status(WARNING, "Accelerated degradation",
                      f"About {rul} cycles remain before the {eol_soh:.0f}% limit. Plan maintenance.")
    if anomaly:
        return Status(WARNING, "Sudden capacity drop",
                      f"Capacity fell by {abs(anomaly_drop) * 1000:.0f} mAh in one cycle, "
                      "well outside the recent trend. Check the measurement and the cell.")
    if soh <= eol_soh + SOH_WATCH_MARGIN:
        return Status(WATCH, "Approaching end of life",
                      f"State of health is within {SOH_WATCH_MARGIN:.0f} points of the {eol_soh:.0f}% limit.")
    where = "the forecast horizon" if rul_beyond_horizon else f"the next {RUL_WARNING_CYCLES} cycles"
    return Status(NOMINAL, "Operating normally",
                  f"No degradation alert. End of life is not expected within {where}.")


def build_event_log(cycles: pd.DataFrame, initial_capacity: float, eol_soh: float,
                    up_to_cycle: int) -> pd.DataFrame:
    """Events detected so far in the replay: SoH milestones, anomalies and EOL."""
    data = cycles[cycles["Cycle"] <= up_to_cycle].sort_values("Cycle")
    events: list[dict] = []
    soh = data["Capacity"].to_numpy() / initial_capacity * 100
    cyc = data["Cycle"].to_numpy()

    for milestone in (95, 90, 85, 80, 75, 70):
        hit = np.flatnonzero(soh <= milestone)
        if len(hit):
            level = CRITICAL if milestone <= eol_soh else (WARNING if milestone <= eol_soh + 5 else WATCH)
            events.append({"Cycle": int(cyc[hit[0]]), "Level": level,
                           "Event": f"State of health fell to {milestone}%"})
    for i in range(8, len(data)):
        flag, drop = detect_anomaly(data["Capacity"].to_numpy()[: i + 1])
        if flag:
            events.append({"Cycle": int(cyc[i]), "Level": WARNING,
                           "Event": f"Sudden drop of {abs(drop) * 1000:.0f} mAh"})
    log = pd.DataFrame(events, columns=["Cycle", "Level", "Event"])
    return log.sort_values("Cycle", ascending=False).reset_index(drop=True)
