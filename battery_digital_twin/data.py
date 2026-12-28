"""Φόρτωση και καθαρισμός των δεδομένων του NASA Battery Aging Dataset."""

import numpy as np
import pandas as pd

from config import MIN_CAPACITY, OUTLIER_LIMIT, CLEAN_WINDOW, MIN_CYCLES, INITIAL_RANGE


def valid_measurements(capacity):
    """Ποιες μετρήσεις χωρητικότητας κρατάμε (True/False ανά μέτρηση), χωρίς να κοιτάμε το μέλλον.

    Κάθε μέτρηση συγκρίνεται με τη διάμεσο των ΠΡΟΗΓΟΥΜΕΝΩΝ (το shift(1) αφήνει έξω την ίδια), άρα ο ίδιος έλεγχος
    δουλεύει και σε πραγματικό χρόνο. Οι 3 πρώτες δεν έχουν αρκετές προηγούμενες, γι' αυτό συγκρίνονται μεταξύ τους:
    το twin ξεκινά έτσι κι αλλιώς μετά τον 3ο κύκλο, γιατί από αυτούς βγαίνει και η αρχική χωρητικότητα.
    """
    capacity = pd.Series(capacity, dtype=float)
    median = capacity.shift(1).rolling(CLEAN_WINDOW, min_periods=3).median()
    median.iloc[:3] = capacity.iloc[:3].median()
    return ((capacity - median).abs() <= OUTLIER_LIMIT).values


def load_data(path):
    """Επιστρέφει (cycles, initial) για τις μπαταρίες που είναι κατάλληλες για εκπαίδευση.

    cycles:  ένας έγκυρος κύκλος εκφόρτισης ανά γραμμή (battery_id, Cycle, Capacity, ambient_temperature)
    initial: αρχική χωρητικότητα (Ah) ανά μπαταρία
    """
    df = pd.read_csv(path)
    df = df[df["type"] == "discharge"].copy()
    df["Capacity"] = pd.to_numeric(df["Capacity"], errors="coerce")

    frames, initial = [], {}
    for name, g in df.groupby("battery_id"):
        g = g.sort_values("test_id").copy()
        g["Cycle"] = np.arange(1, len(g) + 1)      # αριθμός κύκλου πριν αφαιρεθεί οτιδήποτε
        g = g[g["Capacity"] >= MIN_CAPACITY]       # κενές και διακοπτόμενες δοκιμές
        g = g[valid_measurements(g["Capacity"])]   # απότομες τιμές
        first = g["Capacity"].head(3).median()
        if len(g) >= MIN_CYCLES and INITIAL_RANGE[0] <= first <= INITIAL_RANGE[1]:
            frames.append(g)
            initial[name] = first

    cycles = pd.concat(frames, ignore_index=True)
    return cycles[["battery_id", "Cycle", "Capacity", "ambient_temperature"]], pd.Series(initial)
