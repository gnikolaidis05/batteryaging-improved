"""Προϋπολογισμός του ελέγχου ακρίβειας (backtest), ώστε η εφαρμογή να φορτώνει αμέσως.

Ο έλεγχος εκπαιδεύει δεκάδες μοντέλα (Random Forest και particle filter για κάθε μπαταρία) και σε έναν
αργό server, όπως το δωρεάν Streamlit Cloud, θα καθυστερούσε πολύ την εκκίνηση. Τα αποτελέσματα
αποθηκεύονται στον φάκελο results/ μαζί με ένα αποτύπωμα (hash) του metadata.csv. Αν αλλάξουν τα
δεδομένα, η εφαρμογή το καταλαβαίνει και ξαναϋπολογίζει.

Εκτέλεση (μία φορά, μετά από κάθε αλλαγή στο μοντέλο):  python precompute.py
"""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

import model
from data import load_data

ROOT = Path(__file__).parent
DATA_FILE = ROOT / "metadata.csv"
RESULTS = ROOT / "results"
EOL_OPTIONS = [90, 85, 80, 75, 70]
# στήλες του backtest που χρειάζεται η εφαρμογή (οι w_0.00 ... w_0.50 χρειάζονται μόνο για τη βαθμονόμηση)
KEEP = ["battery_id", "temperature", "cutoff", "horizon", "actual", "hybrid", "width", "pf", "pf_lo", "pf_hi",
        "pf_lo_cal", "pf_hi_cal", "forest", "forest_imp", "const"]


def data_hash(path=DATA_FILE):
    """Αποτύπωμα του αρχείου δεδομένων (χωρίς \r, ώστε να μην αλλάζει από Windows σε Linux)."""
    return hashlib.md5(Path(path).read_bytes().replace(b"\r", b"")).hexdigest()


def compute(path=DATA_FILE):
    """Τρέχει όλους τους ελέγχους. Επιστρέφει (res, calib, {όριο EOL: rul_backtest})."""
    cycles, report, impedance = load_data(path)
    res, calib = model.finalize(model.backtest(cycles, report, impedance))
    res = res[[c for c in KEEP if c in res]]
    ruls = {eol: model.rul_backtest(cycles, report, eol, calib) for eol in EOL_OPTIONS}
    return res, calib, ruls


def save(res, calib, ruls, path=DATA_FILE, folder=RESULTS):
    folder.mkdir(exist_ok=True)
    res.to_csv(folder / "backtest.csv.gz", index=False, float_format="%.5f")
    for eol, table in ruls.items():
        table.to_csv(folder / f"rul_{eol}.csv", index=False)
    meta = {"data_hash": data_hash(path), "model_version": model.MODEL_VERSION,
            "calib": {name: {"w_ridge": w, "width": np.round(width, 5).tolist(), "pf_scale": scale}
                      for name, (w, width, scale) in calib.items()}}
    (folder / "calib.json").write_text(json.dumps(meta, indent=1))


def load(path=DATA_FILE, folder=RESULTS):
    """Διαβάζει τα αποθηκευμένα αποτελέσματα. None αν λείπουν ή αν άλλαξαν τα δεδομένα ή το μοντέλο."""
    try:
        meta = json.loads((folder / "calib.json").read_text())
        if meta["data_hash"] != data_hash(path) or meta["model_version"] != model.MODEL_VERSION:
            return None
        res = pd.read_csv(folder / "backtest.csv.gz")
        calib = {name: (c["w_ridge"], np.array(c["width"]), c["pf_scale"]) for name, c in meta["calib"].items()}
        ruls = {eol: pd.read_csv(folder / f"rul_{eol}.csv") for eol in EOL_OPTIONS}
        return res, calib, ruls
    except (OSError, KeyError, ValueError):
        return None


if __name__ == "__main__":
    import time
    start = time.time()
    save(*compute())
    print(f"Έτοιμο σε {time.time() - start:.0f} δευτερόλεπτα. Αποτελέσματα στο {RESULTS}")
