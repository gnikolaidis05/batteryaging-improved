"""Μοντέλο πρόβλεψης χωρητικότητας, υπολογισμός RUL και έλεγχος ακρίβειας.

Το μοντέλο είναι ένα Random Forest που μαθαίνει την τυπική καμπύλη γήρανσης από τις ΑΛΛΕΣ μπαταρίες
και την «κολλάει» στο τρέχον επίπεδο χωρητικότητας της μπαταρίας που παρακολουθούμε.
Οι παράμετροι βρίσκονται στο config.py.
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor

from config import HORIZON, DROP_LIMIT, FOREST_TREES, FOREST_DEPTH, SMOOTH_WINDOW


def fit_forest(cycles, initial, exclude=None):
    """Εκπαιδεύει το Random Forest στις χρήσιμες μπαταρίες (initial) εκτός από την exclude.

    Η χωρητικότητα διαιρείται με την αρχική, ώστε οι μπαταρίες να συγκρίνονται μεταξύ τους.
    Μπαταρίες που αποκλείστηκαν από τον καθαρισμό δεν υπάρχουν στο initial, άρα δεν μπαίνουν ποτέ στην εκπαίδευση.
    """
    train = cycles[cycles["battery_id"].isin(initial.index) & (cycles["battery_id"] != exclude)]
    y = train["Capacity"].values / initial[train["battery_id"]].values
    X = train[["Cycle", "ambient_temperature"]].values
    return RandomForestRegressor(n_estimators=FOREST_TREES, max_depth=FOREST_DEPTH, min_samples_leaf=3,
                                 random_state=42).fit(X, y)


def smooth(values, window=SMOOTH_WINDOW):
    """Κινητός μέσος όρος, για να μην φαίνονται σκαλοπάτια στην καμπύλη του δάσους."""
    half = window // 2
    padded = np.r_[np.full(half, values[0]), values, np.full(half, values[-1])]
    return np.convolve(padded, np.ones(window) / window, mode="valid")


def forecast(cycle, capacity, temp, initial_cap, forest, future):
    """Προβλέπει τη χωρητικότητα στους κύκλους future. Επιστρέφει λεξικό με 2 καμπύλες:
    «forest» (το μοντέλο μας) και «const» (αν η χωρητικότητα έμενε σταθερή, για σύγκριση)."""
    cycle, capacity, future = np.asarray(cycle), np.asarray(capacity), np.asarray(future)
    level = capacity[-3:].mean()                    # τρέχον επίπεδο χωρητικότητας

    # το δάσος προβλέπει ποσοστό της αρχικής χωρητικότητας· κρατάμε μόνο την πτώση από τον τρέχοντα κύκλο
    grid = np.c_[np.r_[cycle[-1], future], np.full(len(future) + 1, temp)]
    frac = smooth(forest.predict(grid))
    curve = level + initial_cap * (frac[1:] - frac[0])
    curve = np.minimum.accumulate(np.minimum(curve, level))   # δεν αυξάνεται και δεν ξεπερνά το τρέχον επίπεδο
    return {"forest": curve, "const": np.full(len(future), level)}


def first_crossing(curve, threshold):
    """Σε πόσους κύκλους η καμπύλη πέφτει κάτω από το όριο. None αν δεν πέφτει."""
    below = np.flatnonzero(curve <= threshold)
    return int(below[0]) + 1 if len(below) else None


def backtest(cycles, report, step=5):
    """Δοκιμάζει το μοντέλο: για κάθε χρήσιμη μπαταρία το εκπαιδεύουμε στις υπόλοιπες και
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
                "forest": pred["forest"], "const": pred["const"]}))
    return pd.concat(rows, ignore_index=True)


def error_table(res):
    """Μέσο απόλυτο σφάλμα (Ah) ανά μπαταρία και μοντέλο."""
    err = res[["forest", "const"]].sub(res["actual"], axis=0).abs()
    err["battery_id"] = res["battery_id"]
    err["cutoff"] = res["cutoff"]
    return err.groupby(["battery_id", "cutoff"]).mean().groupby("battery_id").mean()


def interval_width(res, coverage=0.8):
    """Πλάτος διαστήματος εμπιστοσύνης για κάθε απόσταση πρόβλεψης (1..HORIZON κύκλοι).

    Είναι το 80% των σφαλμάτων του backtest, άρα μεγαλώνει όσο προβλέπουμε πιο μακριά.
    """
    err = (res["forest"] - res["actual"]).abs()
    edges = [0, 5, 10, 20, 40, 80, HORIZON]
    xs, ys = [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        part = res["horizon"].between(lo + 1, hi)
        xs.append(res.loc[part, "horizon"].median())
        ys.append(err[part].quantile(coverage))
    return np.interp(np.arange(1, HORIZON + 1), xs, np.maximum.accumulate(ys))


def sudden_drop(capacity):
    """Ελέγχει αν ο ΤΕΛΕΥΤΑΙΟΣ κύκλος έχει απότομη πτώση χωρητικότητας (πιθανή βλάβη κυψέλης).

    Συγκρίνουμε με τη διάμεσο των 5 προηγούμενων κύκλων (όχι με τον αμέσως προηγούμενο), ώστε οι
    μικρές αναπηδήσεις της χωρητικότητας (capacity regeneration) να μην θεωρούνται βλάβη.
    Επιστρέφει (True/False, πτώση σε Ah).
    """
    capacity = np.asarray(capacity)
    if len(capacity) < 8:
        return False, 0.0
    drop = np.median(capacity[-6:-1]) - capacity[-1]
    return bool(drop > DROP_LIMIT), float(drop)


def rul_backtest(cycles, report, eol_pct, width, step=5):
    """Συγκρίνει την πρόβλεψη RUL με το πραγματικό RUL, για μπαταρίες που φτάνουν στο όριο EOL."""
    initial = report.loc[report["usable"], "αρχική_χωρητικότητα"]
    rows = []
    for name in initial.index:
        b = cycles[cycles["battery_id"] == name].sort_values("Cycle")
        cyc, cap, temp = b["Cycle"].values, b["Capacity"].values, b["ambient_temperature"].values
        threshold = initial[name] * eol_pct / 100
        reached = np.flatnonzero(cap <= threshold)
        if len(reached) == 0:
            continue
        eol_cycle = cyc[reached[0]]
        forest = fit_forest(cycles, initial, exclude=name)
        for end in range(15, len(b), step):
            now = cyc[end - 1]
            if now >= eol_cycle:
                break
            future = np.arange(now + 1, now + 1 + HORIZON)
            curve = forecast(cyc[:end], cap[:end], temp[end - 1], initial[name], forest, future)["forest"]
            rul = first_crossing(curve, threshold)
            if rul is None:
                continue
            rows.append({"battery_id": name, "cutoff": now, "true": eol_cycle - now, "pred": rul,
                         "early": first_crossing(curve - width, threshold),
                         "late": first_crossing(curve + width, threshold) or HORIZON + 1})
    return pd.DataFrame(rows)
