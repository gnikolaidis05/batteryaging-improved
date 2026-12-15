"""Μοντέλα πρόβλεψης χωρητικότητας, υπολογισμός RUL, σενάρια what-if και έλεγχος ακρίβειας.

Δύο ανεξάρτητα μοντέλα πρόβλεψης:
  1. Συνδυασμός (hybrid):
       - Random Forest που μαθαίνει την τυπική καμπύλη γήρανσης από τις ΑΛΛΕΣ μπαταρίες
       - Ridge (γραμμική τάση) πάνω στους τελευταίους κύκλους της ίδιας της μπαταρίας
  2. Particle filter πάνω σε εκθετικό μοντέλο γήρανσης  SoH(k) = a·e^(b·k) + c·e^(d·k).
     Οι παράμετροι διορθώνονται σε κάθε νέο κύκλο (online ενημέρωση), όπως στους Saha & Goebel.

Τα σενάρια what-if χρησιμοποιούν το μοντέλο συνδυασμού:
  - θερμοκρασία: από τα δεδομένα (το Random Forest έχει τη θερμοκρασία ως είσοδο)
  - ρυθμός φόρτισης (C-rate): από υπόθεση της βιβλιογραφίας, γιατί το dataset δεν έχει άλλα C-rate
"""

import warnings

import numpy as np
import pandas as pd
from scipy.optimize import curve_fit
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge

HORIZON = 120        # πόσους κύκλους μπροστά προβλέπουμε
DROP_LIMIT = 0.10    # Ah - πτώση μεγαλύτερη από αυτή θεωρείται απότομη
W_RIDGE = 0.1        # προεπιλεγμένο βάρος του Ridge (στην εφαρμογή χρησιμοποιείται αυτό που βγαίνει από calibrate)
WEIGHTS = np.round(np.arange(0, 0.55, 0.05), 2)   # βάρη Ridge που δοκιμάζονται στο backtest
COVERAGE = 0.8       # διάστημα εμπιστοσύνης 80%

# Ρυθμός φόρτισης. Στο dataset η φόρτιση γίνεται με σταθερό ρεύμα 1.5 A σε κυψέλες ~2 Ah, δηλαδή ~0.75C.
# ΥΠΟΘΕΣΗ (όχι από τα δεδομένα): ο ρυθμός φθοράς είναι ανάλογος του (C / C_REF)^C_ALPHA.
# Νόμος δύναμης όπως στα ημι-εμπειρικά μοντέλα γήρανσης της βιβλιογραφίας (π.χ. Wang et al. 2011).
C_REF = 0.75
C_ALPHA = 0.5


# ================================================================ μοντέλο συνδυασμού (hybrid)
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


def stress_factor(c_rate):
    """Πόσο πιο γρήγορα γερνά η μπαταρία με φόρτιση c_rate σε σχέση με το dataset (ΥΠΟΘΕΣΗ)."""
    return (c_rate / C_REF) ** C_ALPHA


def finish(curve, level):
    """Η χωρητικότητα δεν αυξάνεται και δεν ξεπερνά το τρέχον επίπεδο."""
    return np.minimum.accumulate(np.minimum(curve, level))


def combine(line, rf_curve, level, w_ridge):
    """Συνδυάζει τις δύο καμπύλες με βάρος w_ridge για το Ridge."""
    return finish(w_ridge * line + (1 - w_ridge) * rf_curve, level)


def forecast(cycle, capacity, temp, initial_cap, forest, future, w_ridge=W_RIDGE, c_rate=C_REF):
    """Προβλέπει τη χωρητικότητα στους κύκλους future.

    temp:   θερμοκρασία για τους μελλοντικούς κύκλους (αν διαφέρει από την πραγματική, είναι σενάριο what-if)
    c_rate: ρυθμός φόρτισης για τους μελλοντικούς κύκλους (C_REF = όπως στο dataset)
    Επιστρέφει λεξικό με τις καμπύλες hybrid, forest, const και τα συστατικά line, rf, level.
    """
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

    # σενάριο C-rate: η πτώση από το τρέχον επίπεδο πολλαπλασιάζεται με τον συντελεστή καταπόνησης
    s = stress_factor(c_rate)
    line, rf_curve = level - s * (level - line), level - s * (level - rf_curve)

    return {"hybrid": combine(line, rf_curve, level, w_ridge), "forest": finish(rf_curve, level),
            "const": np.full(len(future), level), "line": line, "rf": rf_curve, "level": level}


def first_crossing(curve, threshold):
    """Σε πόσους κύκλους η καμπύλη πέφτει κάτω από το όριο. None αν δεν πέφτει."""
    below = np.flatnonzero(curve <= threshold)
    return int(below[0]) + 1 if len(below) else None


def sudden_drop(capacity):
    """Ελέγχει αν ο ΤΕΛΕΥΤΑΙΟΣ κύκλος έχει απότομη πτώση χωρητικότητας (πιθανή βλάβη κυψέλης).

    Συγκρίνουμε με τη διάμεσο των 5 προηγούμενων κύκλων (όχι με τον αμέσως προηγούμενο), ώστε οι
    μικρές αναπήδησεις της χωρητικότητας (capacity regeneration) να μην θεωρούνται βλάβη.
    Επιστρέφει (True/False, πτώση σε Ah).
    """
    capacity = np.asarray(capacity)
    if len(capacity) < 8:
        return False, 0.0
    drop = np.median(capacity[-6:-1]) - capacity[-1]
    return bool(drop > DROP_LIMIT), float(drop)


# ================================================================ particle filter
def exp_model(k, a, b, c, d):
    """Εμπειρικό μοντέλο γήρανσης: SoH(k) = a·e^(b·k) + c·e^(d·k).

    Ο πρώτος όρος είναι η αργή φθορά, ο δεύτερος (c ≤ 0, d ≥ 0) η επιτάχυνση κοντά στο τέλος ζωής.
    Δουλεύει με ΠΙΝΑΚΕΣ παραμέτρων, ώστε να υπολογίζεται για όλα τα σωματίδια μαζί.
    """
    k = np.asarray(k, dtype=float)
    return a[:, None] * np.exp(b[:, None] * k) + c[:, None] * np.exp(d[:, None] * k)


# Όρια για τα a, b, c, d. Ο όρος επιτάχυνσης περιορίζεται (c ≥ -0.05, d ≤ 0.01): με πιο χαλαρά όρια
# λίγες μπαταρίες των 40 κύκλων δίνουν «εκρηκτικές» καμπύλες όταν προβλέπουμε 120 κύκλους μπροστά.
PARAM_LOW = np.array([0.5, -0.02, -0.05, 0.0])
PARAM_HIGH = np.array([1.5, 0.0, 0.0, 0.01])


def fit_prior(cycles, initial, exclude=None):
    """Αρχική γνώση (prior) για το particle filter: προσαρμόζουμε το εκθετικό μοντέλο σε κάθε μπαταρία
    εκπαίδευσης (όχι στην exclude) και κρατάμε το εύρος των παραμέτρων που βρέθηκαν."""
    params = []
    for name in initial.index:
        if name == exclude:
            continue
        g = cycles[cycles["battery_id"] == name]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            p, _ = curve_fit(lambda k, a, b, c, d: a * np.exp(b * k) + c * np.exp(d * k),
                             g["Cycle"].values, g["Capacity"].values / initial[name],
                             p0=[1, -1e-3, -0.01, 0.001], bounds=(PARAM_LOW, PARAM_HIGH), maxfev=20000)
        params.append(p)
    params = np.array(params)
    pad = 0.1 * (params.max(0) - params.min(0)) + 1e-4
    return np.maximum(params.min(0) - pad, PARAM_LOW), np.minimum(params.max(0) + pad, PARAM_HIGH)


class ParticleFilter:
    """Particle filter για τις παραμέτρους (a, b, c, d) του εκθετικού μοντέλου.

    Κάθε σωματίδιο είναι μια πιθανή καμπύλη γήρανσης. Σε κάθε νέα μέτρηση:
      1. οι παράμετροι μετακινούνται λίγο τυχαία (ώστε το μοντέλο να μπορεί να προσαρμοστεί)
      2. κάθε σωματίδιο παίρνει βάρος ανάλογα με το πόσο κοντά είναι στη μέτρηση
      3. αν λίγα σωματίδια έχουν όλο το βάρος, γίνεται επαναδειγματοληψία (resampling)
    """

    def __init__(self, prior, n=1000, noise=0.03, jitter=0.005, seed=0):
        low, high = prior
        self.low, self.high = low, high
        self.rng = np.random.default_rng(seed)
        self.p = self.rng.uniform(low, high, size=(n, 4))     # σωματίδια
        self.w = np.full(n, 1 / n)                             # βάρη
        self.noise = noise                                     # θόρυβος μέτρησης SoH
        self.step = jitter * (high - low)                      # μέγεθος τυχαίας μετακίνησης

    def update(self, k, soh):
        """Ενημέρωση με τη μέτρηση SoH στον κύκλο k."""
        self.p = np.clip(self.p + self.rng.normal(0, self.step, self.p.shape), self.low, self.high)
        pred = exp_model([k], *self.p.T)[:, 0]
        self.w *= np.exp(-0.5 * ((soh - pred) / self.noise) ** 2) + 1e-300
        self.w /= self.w.sum()
        if 1 / np.sum(self.w ** 2) < len(self.w) / 2:         # λίγα «ενεργά» σωματίδια
            pos = (self.rng.random() + np.arange(len(self.w))) / len(self.w)
            idx = np.minimum(np.searchsorted(np.cumsum(self.w), pos), len(self.w) - 1)
            self.p, self.w = self.p[idx], np.full(len(self.w), 1 / len(self.w))

    def predict(self, future, coverage=COVERAGE):
        """Πρόβλεψη SoH στους κύκλους future: σταθμισμένος μέσος και διάστημα coverage."""
        curves = np.clip(exp_model(future, *self.p.T), 0, None)
        mean = self.w @ curves
        order = np.argsort(curves, axis=0)
        cum = np.cumsum(self.w[order], axis=0)
        sorted_curves = np.take_along_axis(curves, order, axis=0)
        q = lambda x: np.take_along_axis(sorted_curves, np.argmax(cum >= x, axis=0)[None], axis=0)[0]
        return mean, q((1 - coverage) / 2), q((1 + coverage) / 2)


def run_filter(cycle, capacity, initial_cap, prior, seed=0):
    """Τρέχει το particle filter σε όλες τις μετρήσεις μέχρι τώρα."""
    pf = ParticleFilter(prior, seed=seed)
    for k, cap in zip(cycle, capacity):
        pf.update(k, cap / initial_cap)
    return pf


def pf_forecast(pf, now, future, initial_cap, level):
    """Πρόβλεψη χωρητικότητας (Ah) από το particle filter, μετατοπισμένη ώστε να ξεκινά από το τρέχον
    επίπεδο (όπως και το hybrid). Επιστρέφει (μέσος, κάτω όριο 80%, άνω όριο 80%)."""
    mean, lo, hi = (x * initial_cap for x in pf.predict(np.r_[now, future]))
    shift = level - mean[0]
    return finish(mean[1:] + shift, level), lo[1:] + shift, hi[1:] + shift


# ================================================================ έλεγχος ακρίβειας
def backtest(cycles, report, step=5):
    """Δοκιμάζει τα μοντέλα: για κάθε μπαταρία τα εκπαιδεύουμε στις υπόλοιπες και προβλέπουμε από πολλά
    σημεία της ζωής της. Κρατάμε την πρόβλεψη του συνδυασμού για ΚΑΘΕ βάρος Ridge (w_0.00, w_0.05, ...),
    ώστε το βάρος να επιλέγεται αργότερα μόνο από τις μπαταρίες εκπαίδευσης (calibrate)."""
    initial = report.loc[report["usable"], "αρχική_χωρητικότητα"]
    rows = []
    for name in initial.index:
        forest = fit_forest(cycles, initial, exclude=name)
        pf = ParticleFilter(fit_prior(cycles, initial, exclude=name))
        b = cycles[cycles["battery_id"] == name].sort_values("Cycle")
        cyc, cap, temp = b["Cycle"].values, b["Capacity"].values, b["ambient_temperature"].values
        for end in range(1, len(b) - 5):
            pf.update(cyc[end - 1], cap[end - 1] / initial[name])     # online: ένας κύκλος κάθε φορά
            if end < 15 or (end - 15) % step:
                continue
            now = cyc[end - 1]
            mask = (cyc > now) & (cyc <= now + HORIZON)
            pred = forecast(cyc[:end], cap[:end], temp[end - 1], initial[name], forest, cyc[mask])
            pf_mean, pf_lo, pf_hi = pf_forecast(pf, now, cyc[mask], initial[name], pred["level"])
            frame = pd.DataFrame({
                "battery_id": name, "temperature": int(report.loc[name, "θερμοκρασία"]), "cutoff": now,
                "horizon": cyc[mask] - now, "actual": cap[mask], "forest": pred["forest"],
                "const": pred["const"], "pf": pf_mean, "pf_lo": pf_lo, "pf_hi": pf_hi})
            for w in WEIGHTS:
                frame[f"w_{w:.2f}"] = combine(pred["line"], pred["rf"], pred["level"], w)
            rows.append(frame)
    return pd.concat(rows, ignore_index=True)


def mean_error(res, columns):
    """Μέσο απόλυτο σφάλμα: πρώτα ανά σημείο αποκοπής, μετά ανά μπαταρία."""
    err = res[columns].sub(res["actual"], axis=0).abs()
    err["battery_id"], err["cutoff"] = res["battery_id"], res["cutoff"]
    return err.groupby(["battery_id", "cutoff"]).mean().groupby("battery_id").mean()


def interval_width(res, column="hybrid", coverage=COVERAGE):
    """Πλάτος διαστήματος εμπιστοσύνης για κάθε απόσταση πρόβλεψης (1..HORIZON κύκλοι).

    Είναι το 80% των σφαλμάτων του backtest, άρα μεγαλώνει όσο προβλέπουμε πιο μακριά.
    """
    err = (res[column] - res["actual"]).abs()
    edges = [0, 5, 10, 20, 40, 80, HORIZON]
    xs, ys = [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        part = res["horizon"].between(lo + 1, hi)
        if part.any():
            xs.append(res.loc[part, "horizon"].median())
            ys.append(err[part].quantile(coverage))
    return np.interp(np.arange(1, HORIZON + 1), xs, np.maximum.accumulate(ys))


def calibrate(res, exclude=None):
    """Βάρος Ridge και πλάτος διαστήματος, μόνο από τις μπαταρίες εκτός της exclude.

    Έτσι η μπαταρία που ελέγχουμε δεν επηρεάζει ούτε το βάρος ούτε το εύρος της δικής της πρόβλεψης.
    """
    train = res[res["battery_id"] != exclude]
    cols = [f"w_{w:.2f}" for w in WEIGHTS]
    best = mean_error(train, cols).mean().idxmin()
    return float(best[2:]), interval_width(train, best)


def finalize(res):
    """Για κάθε μπαταρία: βάρος και πλάτος από τις ΑΛΛΕΣ μπαταρίες, και η τελική στήλη hybrid.

    Επιστρέφει (res με στήλες hybrid και width, λεξικό {μπαταρία: (βάρος, πλάτος)})."""
    res = res.copy()
    calib = {}
    res["hybrid"], res["width"] = np.nan, np.nan
    for name in res["battery_id"].unique():
        w, width = calibrate(res, exclude=name)
        calib[name] = (w, width)
        part = res["battery_id"] == name
        res.loc[part, "hybrid"] = res.loc[part, f"w_{w:.2f}"]
        res.loc[part, "width"] = width[res.loc[part, "horizon"].astype(int).clip(1, HORIZON).values - 1]
    return res, calib


def error_table(res):
    """Μέσο απόλυτο σφάλμα (Ah) ανά μπαταρία και μοντέλο."""
    return mean_error(res, ["hybrid", "pf", "forest", "const"])


def temperature_table(res):
    """Μέσο σφάλμα ανά θερμοκρασία, και πόσες μπαταρίες υπάρχουν σε κάθε μία."""
    errors = error_table(res)
    temps = res.groupby("battery_id")["temperature"].first()
    table = errors.groupby(temps).mean()
    table.insert(0, "batteries", temps.value_counts().sort_index())
    return table


def coverage_table(res):
    """Ποσοστό των πραγματικών τιμών μέσα στο διάστημα 80% κάθε μοντέλου."""
    hybrid = (res["actual"] - res["hybrid"]).abs() <= res["width"]
    pf = res["actual"].between(res["pf_lo"], res["pf_hi"])
    return {"hybrid": hybrid.mean() * 100, "pf": pf.mean() * 100}


def rul_backtest(cycles, report, eol_pct, calib, step=5):
    """Συγκρίνει την πρόβλεψη RUL με το πραγματικό RUL, για μπαταρίες που φτάνουν στο όριο EOL.

    calib: {μπαταρία: (βάρος, πλάτος)} από finalize, δηλαδή από τις υπόλοιπες μπαταρίες.
    """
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
        w, width = calib[name]
        forest = fit_forest(cycles, initial, exclude=name)
        pf = ParticleFilter(fit_prior(cycles, initial, exclude=name))
        for end in range(1, len(b) + 1):
            pf.update(cyc[end - 1], cap[end - 1] / initial[name])
            now = cyc[end - 1]
            if now >= eol_cycle:
                break
            if end < 15 or (end - 15) % step:
                continue
            future = np.arange(now + 1, now + 1 + HORIZON)
            pred = forecast(cyc[:end], cap[:end], temp[end - 1], initial[name], forest, future, w_ridge=w)
            curve = pred["hybrid"]
            pf_curve = pf_forecast(pf, now, future, initial[name], pred["level"])[0]
            rows.append({"battery_id": name, "cutoff": now, "true": eol_cycle - now,
                         "pred": first_crossing(curve, threshold),
                         "early": first_crossing(curve - width, threshold),
                         "late": first_crossing(curve + width, threshold) or HORIZON + 1,
                         "pf": first_crossing(pf_curve, threshold)})
    return pd.DataFrame(rows)
