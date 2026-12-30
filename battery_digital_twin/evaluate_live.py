"""Δοκιμή του twin σε προσομοιωμένες μπαταρίες, με και χωρίς τις εντολές του:  python evaluate_live.py"""

from pathlib import Path

import numpy as np
import pandas as pd

import model
from config import EOL_DEFAULT, SIM_RATE_EXPONENT
from data import load_data
from physical_battery import Battery
from twin import Twin

BATTERIES = 15


def true_soh(battery):
    """SoH χωρίς τον θόρυβο της μέτρησης."""
    return 100 * (1 - battery.fade * battery.wear / 100 - battery.lost / battery.initial)


def run(seed, twin, obey):
    battery, predictions = Battery(seed), []
    while true_soh(battery) > EOL_DEFAULT:
        rate = twin.update([battery.step()])
        if obey:
            battery.set_rate(rate)
        if twin.state and battery.cycle >= 15 and battery.cycle % 5 == 0:
            predictions.append((battery.cycle, twin.state["rul"], twin.state["rul_min"], twin.state["rul_max"]))
    return battery, predictions


if __name__ == "__main__":
    cycles, initial = load_data(Path(__file__).parent / "metadata.csv")
    forest = model.fit_forest(cycles, initial)
    width = model.interval_width(model.backtest(cycles, initial))

    rows, errors = [], []
    for seed in range(BATTERIES):
        free, predictions = run(seed, Twin(forest, width), obey=False)
        guided, _ = run(seed, Twin(forest, width), obey=True)
        rows.append({"αρχική (Ah)": round(free.initial, 2), "απώλεια/100 κύκλους": round(free.fade, 3),
                     "EOL χωρίς twin": free.cycle, "EOL με twin": guided.cycle})
        for cycle, rul, low, high in predictions:
            true_rul = free.cycle - cycle
            if rul is not None and true_rul > 0:
                errors.append((abs(rul - true_rul),
                               (low or model.HORIZON + 1) <= true_rul <= (high or model.HORIZON + 1)))
    errors = np.array(errors, dtype=float)
    print(f"RUL σε προσομοιωμένες μπαταρίες: μέσο σφάλμα {errors[:, 0].mean():.0f} κύκλοι, "
          f"μέσα στο εύρος 80%: {errors[:, 1].mean() * 100:.0f}% ({len(errors)} προβλέψεις)")
    table = pd.DataFrame(rows).sort_values("απώλεια/100 κύκλους")
    print(f"\nΚύκλοι μέχρι SoH {EOL_DEFAULT}% (εκθέτης C-rate = {SIM_RATE_EXPONENT}, υπόθεση):")
    print(table.to_string(index=False))
