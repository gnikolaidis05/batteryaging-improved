"""Έλεγχος του κλειστού βρόχου χωρίς δίκτυο:  python evaluate_live.py

1) Χωρίς εντολές: προβλέπει σωστά το twin το RUL προσομοιωμένων μπαταριών που δεν έχει ξαναδεί;
2) Με εντολές: σε ποιον κύκλο φτάνει η ίδια μπαταρία στο EOL, με και χωρίς το twin;
"""

from pathlib import Path

import numpy as np
import pandas as pd

import model
from config import EOL_DEFAULT, SIM_INITIAL, SIM_RATE_EXPONENT
from data import load_data
from physical_battery import Battery
from twin import Twin

# ρυθμοί γήρανσης (απώλεια ανά 100 κύκλους) των B0007, B0042, B0005, B0018 και B0006
FADES = [0.155, 0.174, 0.184, 0.228, 0.272]
SEEDS = range(3)


def true_soh(battery):
    """Η πραγματική κατάσταση χωρίς θόρυβο. Το twin δεν τη βλέπει ποτέ."""
    return 100 * (1 - battery.fade * battery.wear / 100 - battery.lost / SIM_INITIAL)


def run(fade, seed, twin, obey):
    battery, predictions = Battery(fade, seed), []
    while true_soh(battery) > EOL_DEFAULT:
        rate = twin.update([battery.step()])
        if obey:
            battery.set_rate(rate)
        if twin.state and battery.cycle >= 15 and battery.cycle % 5 == 0:
            predictions.append((battery.cycle, twin.state["rul"], twin.state["rul_min"], twin.state["rul_max"]))
    return battery.cycle, predictions


if __name__ == "__main__":
    cycles, report, _ = load_data(Path(__file__).parent / "metadata.csv")
    initial = report.loc[report["usable"], "αρχική_χωρητικότητα"]
    forest = model.fit_forest(cycles, initial)
    width = model.interval_width(model.backtest(cycles, report))

    rows, errors = [], []
    for fade in FADES:
        for seed in SEEDS:
            free, predictions = run(fade, seed, Twin(forest, width), obey=False)
            guided, _ = run(fade, seed, Twin(forest, width), obey=True)
            rows.append({"απώλεια/100 κύκλους": fade, "EOL χωρίς twin": free, "EOL με twin": guided})
            for cycle, rul, low, high in predictions:
                if rul is not None and cycle < free:
                    errors.append((abs(rul - (free - cycle)),
                                   (low or model.HORIZON + 1) <= free - cycle <= (high or model.HORIZON + 1)))
    errors = np.array(errors, dtype=float)
    print(f"RUL σε προσομοιωμένες μπαταρίες: μέσο σφάλμα {errors[:, 0].mean():.0f} κύκλοι, "
          f"μέσα στο εύρος 80%: {errors[:, 1].mean() * 100:.0f}% ({len(errors)} προβλέψεις)")
    table = pd.DataFrame(rows).groupby("απώλεια/100 κύκλους").mean().round(0).astype(int)
    print(f"\nΚύκλοι μέχρι SoH {EOL_DEFAULT}% (εκθέτης C-rate = {SIM_RATE_EXPONENT}, υπόθεση):")
    print(table.to_string())
