"""Capacity forecasting, RUL estimation and leave-one-battery-out backtesting.

Forecast = blend of two views of the same battery:

* an *online* Ridge line fitted on the recent cycles of the battery itself
  (captures its own current fade rate), and
* a *fleet* Random Forest trained on the other batteries (captures the typical
  shape of the aging curve, e.g. the knee near end of life). It is trained on
  capacity normalised by each cell's initial capacity, so cells with different
  starting capacity are comparable, and it never sees the battery being
  forecast.

The blend is anchored to the current capacity level and made monotonically
non-increasing (capacity regeneration spikes are measurement effects, not
recovery). Prediction intervals are calibrated empirically from backtest
residuals of the *other* batteries.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge

FORECAST_HORIZON = 120
COVERAGE = 0.8
HORIZON_BUCKETS = (0, 5, 10, 20, 40, 80, 10_000)


@dataclass(frozen=True)
class ModelParams:
    ridge_window: int | None = 40     # recent cycles used by the online fit
    online_weight: float = 0.1        # chosen by leave-one-battery-out grid search
    level_window: int = 3             # cycles averaged to estimate current level
    anchor: bool = True               # shift blend so it starts at current level
    rf_estimators: int = 100
    rf_max_depth: int = 6
    seed: int = 42


# --------------------------------------------------------------------------- #
# Fleet model
# --------------------------------------------------------------------------- #
def initial_capacities(report: pd.DataFrame) -> pd.Series:
    return report.loc[report["usable"], "initial_capacity"]


def fit_fleet_rf(cycles: pd.DataFrame, initial: pd.Series, exclude: str | None,
                 params: ModelParams = ModelParams()) -> RandomForestRegressor:
    train = cycles[cycles["battery_id"].isin(initial.index)
                   & (cycles["battery_id"] != exclude)]
    frac = train["Capacity"].to_numpy() / initial.loc[train["battery_id"]].to_numpy()
    features = train[["Cycle", "ambient_temperature"]].to_numpy(dtype=float)
    rf = RandomForestRegressor(
        n_estimators=params.rf_estimators, max_depth=params.rf_max_depth,
        min_samples_leaf=3, random_state=params.seed, n_jobs=1)
    rf.fit(features, frac)
    return rf


# --------------------------------------------------------------------------- #
# Forecast
# --------------------------------------------------------------------------- #
def _smooth(values: np.ndarray, window: int = 9) -> np.ndarray:
    """Centered moving average with edge padding (removes the forest's staircase)."""
    values = np.asarray(values, dtype=float)
    if len(values) < 3:
        return values
    half = window // 2
    padded = np.r_[np.full(half, values[0]), values, np.full(half, values[-1])]
    return np.convolve(padded, np.ones(2 * half + 1) / (2 * half + 1), mode="valid")


def _finish(curve: np.ndarray, level: float) -> np.ndarray:
    return np.minimum.accumulate(np.minimum(curve, level))


def forecast(cycle, capacity, temperature: float, initial_capacity: float,
             rf: RandomForestRegressor, future_cycles,
             params: ModelParams = ModelParams(), scenario: float = 1.0) -> dict:
    """Forecast capacity at `future_cycles` given the history up to now.

    `scenario` multiplies the predicted fade (1.0 = as observed, 1.3 = fade
    30 % faster). It is a what-if lever, not a calibrated physical model.
    """
    cycle = np.asarray(cycle, dtype=float)
    capacity = np.asarray(capacity, dtype=float)
    future = np.asarray(future_cycles, dtype=float)
    now = cycle[-1]
    level = float(capacity[-params.level_window:].mean())

    k = len(cycle) if params.ridge_window is None else min(params.ridge_window, len(cycle))
    ridge = Ridge(alpha=1.0).fit(cycle[-k:].reshape(-1, 1), capacity[-k:])
    online = ridge.predict(future.reshape(-1, 1))
    online_now = float(ridge.predict([[now]])[0])
    if params.anchor:
        online = online + (level - online_now)

    grid = pd.DataFrame({"Cycle": np.r_[now, future], "ambient_temperature": temperature})
    frac = _smooth(rf.predict(grid.to_numpy(dtype=float)), window=15)
    fleet = level + initial_capacity * (frac[1:] - frac[0])

    blend = params.online_weight * online + (1 - params.online_weight) * fleet
    out = {
        "hybrid": _finish(blend, level),
        "online": _finish(online, level),
        "fleet": _finish(fleet, level),
        "persistence": np.full(len(future), level),
    }
    if scenario != 1.0:
        out = {name: level - (level - curve) * scenario for name, curve in out.items()}
    out["level"] = level
    return out


def eol_capacity(eol_soh_percent: float, reference_capacity: float) -> float:
    return eol_soh_percent / 100.0 * reference_capacity


def first_crossing(future_cycles, curve, threshold: float, now: int) -> int | None:
    """Cycles from `now` until `curve` first reaches `threshold`; None if never."""
    idx = np.flatnonzero(np.asarray(curve) <= threshold)
    if len(idx) == 0:
        return None
    return int(np.asarray(future_cycles)[idx[0]] - now)


# --------------------------------------------------------------------------- #
# Backtest (leave-one-battery-out) and interval calibration
# --------------------------------------------------------------------------- #
def backtest(cycles: pd.DataFrame, report: pd.DataFrame,
             params: ModelParams = ModelParams(), step: int = 5,
             min_history: int = 15, max_horizon: int = FORECAST_HORIZON,
             min_future: int = 5, batteries: list[str] | None = None) -> pd.DataFrame:
    """One row per (battery, cutoff, forecast cycle) with every model's prediction."""
    initial = initial_capacities(report)
    rows = []
    for battery in (batteries or initial.index.tolist()):
        rf = fit_fleet_rf(cycles, initial, exclude=battery, params=params)
        b = cycles[cycles["battery_id"] == battery].sort_values("Cycle")
        cyc, cap = b["Cycle"].to_numpy(), b["Capacity"].to_numpy()
        temp = b["ambient_temperature"].to_numpy()
        for end in range(min_history, len(b) - min_future + 1, step):
            now = cyc[end - 1]
            fut_mask = (cyc > now) & (cyc <= now + max_horizon)
            if fut_mask.sum() < min_future:
                continue
            pred = forecast(cyc[:end], cap[:end], float(temp[end - 1]),
                            float(initial.loc[battery]), rf, cyc[fut_mask], params)
            rows.append(pd.DataFrame({
                "battery_id": battery, "cutoff": int(now),
                "horizon": (cyc[fut_mask] - now).astype(int),
                "actual": cap[fut_mask], "hybrid": pred["hybrid"],
                "online": pred["online"], "fleet": pred["fleet"],
                "persistence": pred["persistence"],
            }))
    return pd.concat(rows, ignore_index=True)


def error_summary(residuals: pd.DataFrame) -> pd.DataFrame:
    """MAE (Ah) per model: every forecast is weighted equally, then batteries are averaged."""
    models = ["hybrid", "online", "fleet", "persistence"]
    err = residuals[models].sub(residuals["actual"], axis=0).abs()
    err[["battery_id", "cutoff"]] = residuals[["battery_id", "cutoff"]]
    per_forecast = err.groupby(["battery_id", "cutoff"])[models].mean()
    return per_forecast.groupby("battery_id").mean()


class IntervalCalibrator:
    """Horizon-dependent prediction interval from backtest residuals."""

    def __init__(self, residuals: pd.DataFrame, coverage: float = COVERAGE):
        self.coverage = coverage
        self.table = pd.DataFrame({
            "battery_id": residuals["battery_id"],
            "horizon": residuals["horizon"],
            "abs_err": (residuals["hybrid"] - residuals["actual"]).abs(),
        })

    def _curve(self, exclude: str | None) -> tuple[np.ndarray, np.ndarray]:
        t = self.table if exclude is None else self.table[self.table["battery_id"] != exclude]
        xs, ys = [], []
        for lo, hi in zip(HORIZON_BUCKETS[:-1], HORIZON_BUCKETS[1:]):
            part = t[(t["horizon"] > lo) & (t["horizon"] <= hi)]["abs_err"]
            if len(part) >= 20:
                xs.append(float(t[(t["horizon"] > lo) & (t["horizon"] <= hi)]["horizon"].median()))
                ys.append(float(part.quantile(self.coverage)))
        return np.array(xs), np.maximum.accumulate(np.array(ys))

    def half_width(self, horizon, exclude: str | None = None) -> np.ndarray:
        xs, ys = self._curve(exclude)
        return np.interp(np.asarray(horizon, dtype=float), xs, ys)

    def coverage_report(self) -> pd.DataFrame:
        """Empirical coverage per battery when its own residuals are left out of calibration."""
        rows = []
        for battery, part in self.table.groupby("battery_id"):
            hw = self.half_width(part["horizon"].to_numpy(), exclude=battery)
            rows.append({"battery_id": battery,
                         "coverage": float((part["abs_err"].to_numpy() <= hw).mean())})
        return pd.DataFrame(rows).set_index("battery_id")


def rul_backtest(cycles: pd.DataFrame, report: pd.DataFrame, eol_soh_percent: float,
                 params: ModelParams = ModelParams(), step: int = 5,
                 min_history: int = 15, batteries: list[str] | None = None) -> pd.DataFrame:
    """Predicted vs true RUL for batteries whose data actually reach the EOL threshold."""
    initial = initial_capacities(report)
    rows = []
    for battery in (batteries or initial.index.tolist()):
        b = cycles[cycles["battery_id"] == battery].sort_values("Cycle")
        cyc, cap = b["Cycle"].to_numpy(), b["Capacity"].to_numpy()
        threshold = eol_capacity(eol_soh_percent, float(initial.loc[battery]))
        reached = np.flatnonzero(cap <= threshold)
        if len(reached) == 0:
            continue
        eol_cycle = int(cyc[reached[0]])
        rf = fit_fleet_rf(cycles, initial, exclude=battery, params=params)
        temp = b["ambient_temperature"].to_numpy()
        for end in range(min_history, len(b), step):
            now = int(cyc[end - 1])
            if now >= eol_cycle:
                break
            future = np.arange(now + 1, now + 301)
            pred = forecast(cyc[:end], cap[:end], float(temp[end - 1]),
                            float(initial.loc[battery]), rf, future, params)
            rows.append({
                "battery_id": battery, "cutoff": now, "true_rul": eol_cycle - now,
                "pred_rul": first_crossing(future, pred["hybrid"], threshold, now),
                "pred_rul_persistence": first_crossing(future, pred["persistence"], threshold, now),
                "pred_rul_online": first_crossing(future, pred["online"], threshold, now),
            })
    return pd.DataFrame(rows)
