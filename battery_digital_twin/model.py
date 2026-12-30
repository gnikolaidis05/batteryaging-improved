"""Πρόβλεψη χωρητικότητας με Random Forest, RUL και έλεγχος ακρίβειας."""

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor

from config import HORIZON, DROP_LIMIT, FOREST_TREES, FOREST_DEPTH, SMOOTH_WINDOW


def fit_forest(cycles, initial, exclude=None):
    """Μαθαίνει το ποσοστό της αρχικής χωρητικότητας από τον κύκλο και τη θερμοκρασία."""
    train = cycles[cycles["battery_id"] != exclude]
    X = train[["Cycle", "ambient_temperature"]].values
    y = train["Capacity"].values / initial[train["battery_id"]].values
    return RandomForestRegressor(n_estimators=FOREST_TREES, max_depth=FOREST_DEPTH, min_samples_leaf=3,
                                 random_state=42).fit(X, y)


def smooth(values):
    """Κινητός μέσος όρος, γιατί το δάσος βγάζει σκαλοπάτια."""
    half = SMOOTH_WINDOW // 2
    padded = np.r_[np.full(half, values[0]), values, np.full(half, values[-1])]
    return np.convolve(padded, np.ones(SMOOTH_WINDOW) / SMOOTH_WINDOW, mode="valid")


def current_level(capacity):
    return capacity[-3:].mean()


def forecast(cycle, capacity, temp, initial_cap, forest, future):
    """Προβλέπει τη χωρητικότητα στους κύκλους future."""
    level = current_level(capacity)
    grid = np.c_[np.r_[cycle[-1], future], np.full(len(future) + 1, temp)]
    frac = smooth(forest.predict(grid))
    # από το δάσος κρατάμε μόνο την πτώση και την ξεκινάμε από το τωρινό επίπεδο της μπαταρίας
    curve = level + initial_cap * (frac[1:] - frac[0])
    return np.minimum.accumulate(np.minimum(curve, level))


def first_crossing(curve, threshold):
    """Σε πόσους κύκλους η καμπύλη πέφτει στο όριο (None αν δεν πέφτει)."""
    below = np.flatnonzero(curve <= threshold)
    return int(below[0]) + 1 if len(below) else None


def sudden_drop(capacity):
    """Συγκρίνει τον τελευταίο κύκλο με τη διάμεσο των 5 προηγούμενων. Επιστρέφει (βλάβη, πτώση σε Ah)."""
    if len(capacity) < 8:
        return False, 0.0
    drop = np.median(capacity[-6:-1]) - capacity[-1]
    return bool(drop > DROP_LIMIT), float(drop)


def battery_arrays(cycles, name):
    b = cycles[cycles["battery_id"] == name].sort_values("Cycle")
    return b["Cycle"].values, b["Capacity"].values, b["ambient_temperature"].values


def backtest(cycles, initial, step=5):
    """Προβλέπει κάθε μπαταρία με μοντέλο που εκπαιδεύτηκε στις υπόλοιπες."""
    rows = []
    for name in initial.index:
        forest = fit_forest(cycles, initial, exclude=name)
        cyc, cap, temp = battery_arrays(cycles, name)
        for end in range(15, len(cyc) - 5, step):
            now = cyc[end - 1]
            mask = (cyc > now) & (cyc <= now + HORIZON)
            rows.append(pd.DataFrame({
                "battery_id": name, "cutoff": now, "horizon": cyc[mask] - now, "actual": cap[mask],
                "forest": forecast(cyc[:end], cap[:end], temp[end - 1], initial[name], forest, cyc[mask]),
                "const": current_level(cap[:end])}))    # σύγκριση με σταθερή χωρητικότητα
    return pd.concat(rows, ignore_index=True)


def error_table(res):
    """Μέσο απόλυτο σφάλμα (Ah) ανά μπαταρία."""
    err = res[["forest", "const"]].sub(res["actual"], axis=0).abs()
    err[["battery_id", "cutoff"]] = res[["battery_id", "cutoff"]]
    return err.groupby(["battery_id", "cutoff"]).mean().groupby("battery_id").mean()


def interval_width(res, coverage=0.8):
    """Για κάθε απόσταση πρόβλεψης, το σφάλμα που δεν ξεπερνά το 80% των περιπτώσεων του backtest."""
    err = (res["forest"] - res["actual"]).abs()
    edges = [0, 5, 10, 20, 40, 80, HORIZON]
    xs, ys = [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        part = res["horizon"].between(lo + 1, hi)
        xs.append(res.loc[part, "horizon"].median())
        ys.append(err[part].quantile(coverage))
    return np.interp(np.arange(1, HORIZON + 1), xs, np.maximum.accumulate(ys))


def rul_backtest(cycles, initial, eol_pct, width, step=5):
    """Πραγματικό και προβλεπόμενο RUL για όσες μπαταρίες φτάνουν στο EOL.

    Το pred είναι κενό όταν η πρόβλεψη δεν φτάνει στο όριο μέσα στον ορίζοντα.
    """
    rows = []
    for name in initial.index:
        cyc, cap, temp = battery_arrays(cycles, name)
        threshold = initial[name] * eol_pct / 100
        reached = np.flatnonzero(cap <= threshold)
        if len(reached) == 0:
            continue
        eol_cycle = cyc[reached[0]]
        forest = fit_forest(cycles, initial, exclude=name)
        for end in range(15, len(cyc), step):
            now = cyc[end - 1]
            if now >= eol_cycle:
                break
            future = np.arange(now + 1, now + 1 + HORIZON)
            curve = forecast(cyc[:end], cap[:end], temp[end - 1], initial[name], forest, future)
            rows.append({"battery_id": name, "true": eol_cycle - now, "pred": first_crossing(curve, threshold),
                         "early": first_crossing(curve - width, threshold),
                         "late": first_crossing(curve + width, threshold) or HORIZON + 1})
    return pd.DataFrame(rows)
