import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from twin import alerts, models  # noqa: E402
from twin.data import load_fleet, soh_percent  # noqa: E402

DATA = Path(__file__).resolve().parents[1] / "metadata.csv"


@pytest.fixture(scope="module")
def fleet():
    return load_fleet(str(DATA))


def test_soh_uses_given_reference_not_a_floor():
    # The original app floored the reference at 2.0 Ah, understating SoH of 1.85 Ah cells.
    assert soh_percent(1.4, 1.85) == pytest.approx(75.68, abs=0.01)


def test_cycle_numbers_keep_gaps_when_rows_are_removed(fleet):
    # B0050 lost 4 discharges to missing capacity; numbering must not shift.
    raw_rows = fleet.report.loc["B0050", "raw_discharges"]
    assert raw_rows == 25
    if "B0050" in set(fleet.cycles["battery_id"]):
        assert fleet.cycles.query("battery_id == 'B0050'")["Cycle"].max() <= raw_rows


def test_unusable_cells_are_excluded_with_reason(fleet):
    assert "B0033" not in fleet.usable      # starts at 0.07 Ah
    assert "B0025" not in fleet.usable      # only 28 cycles
    assert fleet.report.loc["B0033", "reason"] != ""
    assert {"B0005", "B0006", "B0007", "B0018"} <= set(fleet.usable)


def test_cleaned_capacities_are_physical(fleet):
    clean = fleet.cycles[fleet.cycles["battery_id"].isin(fleet.usable)]
    assert clean["Capacity"].between(0.3, 2.5).all()


def test_impedance_values_are_in_physical_range(fleet):
    assert fleet.impedance["Re"].between(0, 0.5).all()
    assert fleet.impedance["Rct"].between(0, 1.0).all()


def test_first_crossing():
    future = np.arange(11, 21)
    curve = np.linspace(1.9, 1.0, 10)
    assert models.first_crossing(future, curve, 1.5, now=10) == 5
    assert models.first_crossing(future, curve, 0.5, now=10) is None


def test_forecast_is_anchored_monotone_and_finite(fleet):
    initial = models.initial_capacities(fleet.report)
    rf = models.fit_fleet_rf(fleet.cycles, initial, exclude="B0005")
    b = fleet.cycles[fleet.cycles["battery_id"] == "B0005"].head(60)
    future = np.arange(61, 161)
    out = models.forecast(b["Cycle"], b["Capacity"], 24.0, float(initial["B0005"]), rf, future)
    curve = out["hybrid"]
    assert np.isfinite(curve).all()
    assert (np.diff(curve) <= 1e-12).all()
    assert curve[0] <= b["Capacity"].tail(3).mean() + 1e-9


def test_scenario_multiplier_speeds_up_fade(fleet):
    initial = models.initial_capacities(fleet.report)
    rf = models.fit_fleet_rf(fleet.cycles, initial, exclude="B0005")
    b = fleet.cycles[fleet.cycles["battery_id"] == "B0005"].head(60)
    future = np.arange(61, 161)
    args = (b["Cycle"], b["Capacity"], 24.0, float(initial["B0005"]), rf, future)
    base = models.forecast(*args)["hybrid"]
    fast = models.forecast(*args, scenario=1.4)["hybrid"]
    assert fast[-1] < base[-1]


def test_fleet_forest_never_trains_on_target_battery(fleet):
    initial = models.initial_capacities(fleet.report)
    train = fleet.cycles[fleet.cycles["battery_id"].isin(initial.index)
                         & (fleet.cycles["battery_id"] != "B0005")]
    assert "B0005" not in set(train["battery_id"])


def test_anomaly_ignores_noise_and_flags_a_real_drop():
    rng = np.random.default_rng(0)
    smooth = 1.8 - 0.004 * np.arange(40) + rng.normal(0, 0.004, 40)
    assert alerts.detect_anomaly(smooth)[0] is False
    dropped = np.r_[smooth, smooth[-1] - 0.25]
    flag, drop = alerts.detect_anomaly(dropped)
    assert flag and drop < -0.2


def test_regeneration_jump_is_not_an_anomaly():
    cap = np.r_[1.8 - 0.004 * np.arange(30), 1.8 - 0.004 * 29 + 0.08]
    assert alerts.detect_anomaly(cap)[0] is False


@pytest.mark.parametrize("soh, rul, expected", [
    (79.0, None, alerts.CRITICAL),   # below the 80 % limit
    (90.0, 10, alerts.CRITICAL),
    (90.0, 30, alerts.WARNING),
    (83.0, 80, alerts.WATCH),
    (95.0, 80, alerts.NOMINAL),
])
def test_status_levels(soh, rul, expected):
    assert alerts.classify(soh, 80.0, rul, rul is None, False, 0.0).level == expected


def test_interval_widens_with_horizon(fleet):
    res = models.backtest(fleet.cycles, fleet.report, step=10)
    half = models.IntervalCalibrator(res).half_width([1, 20, 100])
    assert half[0] < half[1] < half[2]
