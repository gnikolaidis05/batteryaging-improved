"""Μοντέλο πρόβλεψης χωρητικότητας, υπολογισμός RUL και έλεγχος ακρίβειας.

Η πρόβλεψη είναι συνδυασμός δύο μοντέλων:
  - Random Forest που μαθαίνει την τυπική καμπύλη γήρανσης από τις ΑΛΛΕΣ μπαταρίες
  - Ridge (γραμμική τάση) πάνω στους τελευταίους κύκλους της ίδιας της μπαταρίας
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge

HORIZON = 120        # πόσους κύκλους μπροστά προβλέπουμε
W_RIDGE = 0.1        # βάρος του Ridge στον συνδυασμό (βρέθηκε με δοκιμές)


def fit_forest(cycles, initial, exclude=None):
    """Εκπαιδεύει το Random Forest σε όλες τις χρήσιμες μπαταρίες εκτός από την exclude.

    Η χωρητικότητα διαιρείται με την αρχική, ώστε οι μπαταρίες να συγκρίνονται μεταξύ τους.
    """
    train = cycles[cycles["battery_id"].isin(initial.index) & (cycles["battery_id"] != exclude)]
    y = train["Capacity"].values / initial[train["battery_id"]].values
    X = train[["Cycle", "ambient_temperature"]].values
    return RandomForestRegressor(n_estimators=100, max_depth=6, min_samples_leaf=3,
                                 random_state=42).fit(X, y)


def smooth(values, window=15):
    """Κινητός μέσος όρος, για να μην φαίνονται σκαλοπάτια στην καμπύλη του δάσους."""
    half = window // 2
    padded = np.r_[np.full(half, values[0]), values, np.full(half, values[-1])]
    return np.convolve(padded, np.ones(window) / window, mode="valid")


def forecast(cycle, capacity, temp, initial_cap, forest, future):
    """Προβλέπει τη χωρητικότητα στους κύκλους future. Επιστρέφει λεξικό με 3 καμπύλες."""
    cycle, capacity, future = np.asarray(cycle), np.asarray(capacity), np.asarray(future)
    level = capacity[-3:].mean()                    # τρέχον επίπεδο χωρητικότητας

    # Ridge στους τελευταίους 40 κύκλους, μετατοπισμένο ώστε να ξεκινά από το τρέχον επίπεδο
    k = min(40, len(cycle))
    ridge = Ridge(alpha=1.0).fit(cycle[-k:].reshape(-1, 1), capacity[-k:])
    line = ridge.predict(future.reshape(-1, 1)) - ridge.predict([[cycle[-1]]])[0] + level

    # Random Forest: προβλέπει ποσοστό της αρχικής χωρητικότητας, το μετατρέπουμε σε πτώση
    grid = np.c_[np.r_[cycle[-1], future], np.full(len(future) + 1, temp)]
    frac = smooth(forest.predict(grid))
    rf_curve = level + initial_cap * (frac[1:] - frac[0])

    mix = W_RIDGE * line + (1 - W_RIDGE) * rf_curve

    def finish(curve):  # η χωρητικότητα δεν αυξάνεται και δεν ξεπερνά το τρέχον επίπεδο
        return np.minimum.accumulate(np.minimum(curve, level))

    return {"hybrid": finish(mix), "forest": finish(rf_curve),
            "const": np.full(len(future), level)}


def first_crossing(curve, threshold):
    """Σε πόσους κύκλους η καμπύλη πέφτει κάτω από το όριο. None αν δεν πέφτει."""
    below = np.flatnonzero(curve <= threshold)
    return int(below[0]) + 1 if len(below) else None


def backtest(cycles, report, step=5):
    """Δοκιμάζει το μοντέλο: για κάθε μπαταρία το εκπαιδεύουμε στις υπόλοιπες και
    προβλέπουμε από πολλά σημεία της ζωής της. Συγκρίνουμε με τις πραγματικές τιμές."""
    initial = report.loc[report["usable"], "αρχική_χωρητικότητα"]
    rows = []
    for name in initial.index:
        forest = fit_forest(cycles, initial, exclude=name)
        b = cycles[cycles["battery_id"] == name].sort_values("Cycle")
        cyc, cap, temp = b["Cycle"].values, b["Capacity"].values, b["ambient_temperature"].values
        for end in range(15, len(b) - 5, step):
            now = cyc[end - 1]
            mask = (cyc > now) & (cyc <= now + HORIZON)
            pred = forecast(cyc[:end], cap[:end], temp[end - 1], initial[name], forest, cyc[mask])
            rows.append(pd.DataFrame({
                "battery_id": name, "cutoff": now, "horizon": cyc[mask] - now, "actual": cap[mask],
                "hybrid": pred["hybrid"], "forest": pred["forest"], "const": pred["const"]}))
    return pd.concat(rows, ignore_index=True)


def error_table(res):
    """Μέσο απόλυτο σφάλμα (Ah) ανά μπαταρία και μοντέλο."""
    err = res[["hybrid", "forest", "const"]].sub(res["actual"], axis=0).abs()
    err["battery_id"] = res["battery_id"]
    err["cutoff"] = res["cutoff"]
    return err.groupby(["battery_id", "cutoff"]).mean().groupby("battery_id").mean()


def interval_width(res, coverage=0.8):
    """Πλάτος διαστήματος εμπιστοσύνης για κάθε απόσταση πρόβλεψης (1..HORIZON κύκλοι).

    Είναι το 80% των σφαλμάτων του backtest, άρα μεγαλώνει όσο προβλέπουμε πιο μακριά.
    """
    err = (res["hybrid"] - res["actual"]).abs()
    edges = [0, 5, 10, 20, 40, 80, HORIZON]
    xs, ys = [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        part = res["horizon"].between(lo + 1, hi)
        xs.append(res.loc[part, "horizon"].median())
        ys.append(err[part].quantile(coverage))
    return np.interp(np.arange(1, HORIZON + 1), xs, np.maximum.accumulate(ys))
