"""Φόρτωση και καθαρισμός των δεδομένων του NASA Battery Aging Dataset."""

import numpy as np
import pandas as pd

from config import (MIN_CAPACITY, OUTLIER_LIMIT, CLEAN_WINDOW, MIN_CYCLES, INITIAL_RANGE, NOMINAL_CAPACITY,
                    RE_MAX, RCT_MAX)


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
    """Επιστρέφει (cycles, report, impedance).

    cycles:    ένας έγκυρος κύκλος εκφόρτισης ανά γραμμή
    report:    μία γραμμή ανά μπαταρία (αν χρησιμοποιείται και γιατί). Η στήλη «αναφορά» είναι η χωρητικότητα
               με την οποία υπολογίζεται το SoH: η αρχική για τις χρήσιμες, η ονομαστική για τις υπόλοιπες
    impedance: μετρήσεις εσωτερικής αντίστασης Re και Rct (σε mΩ) αντιστοιχισμένες σε κύκλο
    """
    df = pd.read_csv(path)
    df["type"] = df["type"].astype(str).str.lower()
    for col in ("Capacity", "Re", "Rct"):
        df[col] = pd.to_numeric(df[col], errors="coerce")
    discharge = df[df["type"] == "discharge"]
    imp_all = df[df["type"] == "impedance"].dropna(subset=["Re", "Rct"])
    imp_all = imp_all[(imp_all["Re"] > 0) & (imp_all["Re"] < RE_MAX) & (imp_all["Rct"] > 0) & (imp_all["Rct"] < RCT_MAX)]

    frames, imp_frames, rows = [], [], []
    for name, g in discharge.groupby("battery_id"):
        g = g.sort_values("test_id").copy()
        g["Cycle"] = np.arange(1, len(g) + 1)      # αριθμός κύκλου πριν αφαιρεθεί οτιδήποτε
        n_raw = len(g)
        discharge_ids = g["test_id"].values

        # 1) αφαίρεση κενών και διακοπτόμενων δοκιμών
        g = g[g["Capacity"] >= MIN_CAPACITY]
        # 2) αφαίρεση απότομων τιμών που ξεφεύγουν από τη διάμεσο των προηγούμενων κύκλων
        g = g[valid_measurements(g["Capacity"])].reset_index(drop=True)
        g["battery_id"] = name

        initial = g["Capacity"].head(3).median() if len(g) else np.nan
        reason = ""
        if len(g) < MIN_CYCLES:
            reason = f"μόνο {len(g)} έγκυροι κύκλοι"
        elif not INITIAL_RANGE[0] <= initial <= INITIAL_RANGE[1]:
            reason = f"αρχική χωρητικότητα {initial:.2f} Ah (εκτός ορίων)"

        rows.append({"battery_id": name,
                     "θερμοκρασία": int(g["ambient_temperature"].mode().iloc[0]) if len(g) else None,
                     "κύκλοι_αρχικά": n_raw, "κύκλοι_έγκυροι": len(g),
                     "αρχική_χωρητικότητα": initial, "usable": reason == "", "λόγος": reason,
                     "αναφορά": initial if reason == "" else NOMINAL_CAPACITY})
        frames.append(g)

        # κάθε μέτρηση αντίστασης αντιστοιχίζεται στον κύκλο εκφόρτισης που προηγήθηκε
        imp = imp_all[imp_all["battery_id"] == name]
        if len(imp):
            cycle = np.maximum(np.searchsorted(discharge_ids, imp["test_id"].values), 1)
            imp_frames.append(pd.DataFrame({"battery_id": name, "Cycle": cycle,
                                            "Re": imp["Re"].values * 1000, "Rct": imp["Rct"].values * 1000}))

    cycles = pd.concat(frames, ignore_index=True)
    report = pd.DataFrame(rows).set_index("battery_id")
    impedance = pd.concat(imp_frames, ignore_index=True)
    return cycles[["battery_id", "Cycle", "Capacity", "ambient_temperature"]], report, impedance
