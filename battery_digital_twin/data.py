"""Φόρτωση και καθαρισμός του NASA Battery Aging Dataset."""

import numpy as np
import pandas as pd

from config import MIN_CAPACITY, OUTLIER_LIMIT, CLEAN_WINDOW, MIN_CYCLES, INITIAL_RANGE


def valid_measurements(capacity):
    """True για όσες μετρήσεις είναι κοντά στη διάμεσο των προηγούμενων κύκλων."""
    capacity = pd.Series(capacity, dtype=float)
    median = capacity.shift(1).rolling(CLEAN_WINDOW, min_periods=3).median()
    # οι 3 πρώτες δεν έχουν αρκετές προηγούμενες, τις συγκρίνουμε μεταξύ τους
    median.iloc[:3] = capacity.iloc[:3].median()
    return ((capacity - median).abs() <= OUTLIER_LIMIT).values


def load_data(path):
    """Επιστρέφει τους έγκυρους κύκλους εκφόρτισης και την αρχική χωρητικότητα κάθε μπαταρίας."""
    df = pd.read_csv(path)
    df = df[df["type"] == "discharge"].copy()
    df["Capacity"] = pd.to_numeric(df["Capacity"], errors="coerce")

    frames, initial = [], {}
    for name, g in df.groupby("battery_id"):
        g = g.sort_values("test_id")
        g["Cycle"] = np.arange(1, len(g) + 1)
        g = g[g["Capacity"] >= MIN_CAPACITY]
        g = g[valid_measurements(g["Capacity"])]
        first = g["Capacity"].head(3).median()
        if len(g) >= MIN_CYCLES and INITIAL_RANGE[0] <= first <= INITIAL_RANGE[1]:
            frames.append(g)
            initial[name] = first

    cycles = pd.concat(frames, ignore_index=True)
    return cycles[["battery_id", "Cycle", "Capacity", "ambient_temperature"]], pd.Series(initial)
