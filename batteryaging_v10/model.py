"""Μοντέλα πρόβλεψης χωρητικότητας, υπολογισμός RUL, σενάριο φόρτισης (what-if) και έλεγχος ακρίβειας.

Περιεχόμενα του αρχείου (με αυτή τη σειρά):
  A. Μοντέλο συνδυασμού (Random Forest + Ridge) και σενάριο C-rate
  B. Πείραμα: Random Forest με την εσωτερική αντίσταση ως είσοδο
  C. Particle filter
  D. Έλεγχος ακρίβειας (backtest) και βαθμονόμηση

Δύο ανεξάρτητα μοντέλα πρόβλεψης:
  1. Συνδυασμός (hybrid):
       - Random Forest που μαθαίνει την τυπική καμπύλη γήρανσης από τις ΑΛΛΕΣ μπαταρίες
       - Ridge (γραμμική τάση) πάνω στους τελευταίους κύκλους της ίδιας της μπαταρίας
  2. Particle filter πάνω σε εκθετικό μοντέλο γήρανσης  SoH(k) = a·e^(b·k) + c·e^(d·k).
     Οι παράμετροι διορθώνονται σε κάθε νέο κύκλο (online ενημέρωση), όπως στους Saha & Goebel.

Το σενάριο what-if αλλάζει τον ρυθμό φόρτισης (C-rate) για τους μελλοντικούς κύκλους. Η επίδρασή του είναι
υπόθεση από τη βιβλιογραφία, γιατί στο dataset η φόρτιση γίνεται πάντα με τον ίδιο ρυθμό.
Η θερμοκρασία είναι μόνο είσοδος του Random Forest: δεν υπάρχει σενάριο θερμοκρασίας, γιατί το dataset έχει
μόνο 4 σταθερές θερμοκρασίες με λίγες μπαταρίες στην καθεμία.
"""

import warnings

import numpy as np
import pandas as pd
from scipy.optimize import curve_fit
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge

MODEL_VERSION = 6    # αλλάξτε το όταν αλλάζει το μοντέλο, ώστε να ξαναϋπολογιστούν τα results/ (precompute.py)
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


# ================================================================ A. μοντέλο συνδυασμού (hybrid)
def fit_forest(cycles, initial, exclude=None):
    """Εκπαιδεύει το Random Forest σε όλες τις χρήσιμες μπαταρίες εκτός από την exclude.

    Η χωρητικότητα διαιρείται με την αρχική, ώστε οι μπαταρίες να συγκρίνονται μεταξύ τους.
    """
    train = cycles[cycles["battery_id"].isin(initial.index) & (cycles["battery_id"] != exclude)]
    y = train["Capacity"].values / initial[train["battery_id"]].values
    X = train[["Cycle", "ambient_temperature"]].values
    return RandomForestRegressor(n_estimators=100, max_depth=6, min_samples_leaf=3,
                                 random_state=42).fit(X, y)


# ================================================================ B. πείραμα με την αντίσταση
def impedance_ratio(impedance, name, at_cycles, known_until=None):
    """Re και Rct ως λόγος προς την αρχική τους τιμή (οι απόλυτες τιμές διαφέρουν πολύ ανάμεσα στις μπαταρίες).

    Κινητή διάμεσος των 5 προηγούμενων μετρήσεων (μόνο παρελθόν). Μετά τον κύκλο known_until δεν ξέρουμε
    τη μελλοντική αντίσταση, οπότε κρατάμε σταθερή την τελευταία τιμή.
    """
    g = impedance[impedance["battery_id"] == name].sort_values("Cycle")
    if known_until is not None:
        g = g[g["Cycle"] <= known_until]
    at_cycles = np.asarray(at_cycles, dtype=float)
    if len(g) == 0:
        return np.ones((len(at_cycles), 2))
    cols = []
    for col in ("Re", "Rct"):
        v = g[col].rolling(5, min_periods=1).median().values
        cols.append(np.interp(at_cycles, g["Cycle"].values, v / v[0]))
    return np.c_[cols[0], cols[1]]


def fit_forest_impedance(cycles, initial, impedance, exclude=None):
    """Πείραμα: Random Forest με εισόδους κύκλο, θερμοκρασία, Re/Re₀ και Rct/Rct₀."""
    train = cycles[cycles["battery_id"].isin(initial.index) & (cycles["battery_id"] != exclude)]
    X = np.vstack([np.c_[g[["Cycle", "ambient_temperature"]].values, impedance_ratio(impedance, n, g["Cycle"])]
                   for n, g in train.groupby("battery_id")])
    y = np.concatenate([g["Capacity"].values / initial[n] for n, g in train.groupby("battery_id")])
    return RandomForestRegressor(n_estimators=100, max_depth=6, min_samples_leaf=3, random_state=42).fit(X, y)


def forecast_impedance(cycle, capacity, temp, initial_cap, forest_imp, future, imp_ratio):
    """Πρόβλεψη μόνο με το Random Forest που έχει και την αντίσταση ως είσοδο (για σύγκριση)."""
    level = np.asarray(capacity)[-3:].mean()
    grid = np.c_[np.r_[cycle[-1], future], np.full(len(future) + 1, temp), imp_ratio]
    frac = smooth(forest_imp.predict(grid))
    return finish(level + initial_cap * (frac[1:] - frac[0]), level)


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


# ================================================================ C. particle filter
def exp_model(k, a, b, c, d):
    """Εμπειρικό μοντέλο γήρανσης: SoH(k) = a·e^(b·k) + c·e^(d·k).

    Ο πρώτος όρος είναι η αργή φθορά, ο δεύτερος (c ≤ 0, d ≥ 0) η επιτάχυνση κοντά στο τέλος ζωής.
    Δουλεύει με ΠΙΝΑΚΕΣ παραμέτρων, ώστε να υπολογίζεται για όλα τα σωματίδια μαζί.
    """
    k = np.asarray(k, dtype=float)
    # a[:, None] κάνει το a στήλη: το αποτέλεσμα είναι πίνακας (σωματίδια × κύκλοι),
    # δηλαδή μία καμπύλη για κάθε σωματίδιο
    return a[:, None] * np.exp(b[:, None] * k) + c[:, None] * np.exp(d[:, None] * k)


def exp_curve(k, a, b, c, d):
    """Το ίδιο μοντέλο για ΜΙΑ τετράδα παραμέτρων (το χρειάζεται το curve_fit)."""
    return a * np.exp(b * k) + c * np.exp(d * k)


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
            p, _ = curve_fit(exp_curve,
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
        # 1. μικρή τυχαία μετακίνηση των παραμέτρων, μέσα στα επιτρεπτά όρια
        noise = self.rng.normal(0, self.step, self.p.shape)
        self.p = np.clip(self.p + noise, self.low, self.high)
        a, b, c, d = self.p[:, 0], self.p[:, 1], self.p[:, 2], self.p[:, 3]

        # 2. βάρος: κατανομή Gauss γύρω από τη μέτρηση (όσο πιο κοντά, τόσο μεγαλύτερο βάρος)
        predicted = a * np.exp(b * k) + c * np.exp(d * k)
        likelihood = np.exp(-0.5 * ((soh - predicted) / self.noise) ** 2)
        self.w = self.w * (likelihood + 1e-300)          # +1e-300: για να μη γίνουν όλα τα βάρη ακριβώς 0
        self.w = self.w / self.w.sum()

        # 3. επαναδειγματοληψία όταν τα «ενεργά» σωματίδια πέσουν κάτω από τα μισά
        effective = 1 / np.sum(self.w ** 2)
        if effective < len(self.w) / 2:
            self.resample()

    def resample(self):
        """Systematic resampling: τα σωματίδια με μεγάλο βάρος αντιγράφονται, αυτά με μικρό χάνονται.

        Χωρίζουμε το [0, 1) σε n ίσα κομμάτια και παίρνουμε ένα σημείο σε καθένα (με την ίδια τυχαία
        μετατόπιση). Κάθε σημείο διαλέγει το σωματίδιο στο οποίο πέφτει πάνω στο αθροιστικό βάρος.
        """
        n = len(self.w)
        points = (self.rng.random() + np.arange(n)) / n
        chosen = np.searchsorted(np.cumsum(self.w), points)
        chosen = np.minimum(chosen, n - 1)                 # προστασία από στρογγυλοποίηση στο τέλος
        self.p = self.p[chosen]
        self.w = np.full(n, 1 / n)

    def predict(self, future, coverage=COVERAGE):
        """Πρόβλεψη SoH στους κύκλους future: σταθμισμένος μέσος όρος και διάστημα coverage."""
        curves = np.clip(exp_model(future, *self.p.T), 0, None)    # (σωματίδια × κύκλοι)
        mean = self.w @ curves                                       # σταθμισμένος μέσος για κάθε κύκλο
        low = weighted_quantile(curves, self.w, (1 - coverage) / 2)
        high = weighted_quantile(curves, self.w, (1 + coverage) / 2)
        return mean, low, high


def weighted_quantile(curves, weights, q):
    """Ποσοστημόριο q για κάθε στήλη (κύκλο), όταν κάθε γραμμή (σωματίδιο) έχει διαφορετικό βάρος.

    Για κάθε κύκλο: ταξινομούμε τις τιμές, αθροίζουμε τα βάρη με τη σειρά, και κρατάμε την πρώτη τιμή
    όπου το άθροισμα φτάνει το q.
    """
    result = np.empty(curves.shape[1])
    for j in range(curves.shape[1]):
        order = np.argsort(curves[:, j])
        cumulative = np.cumsum(weights[order])
        first = np.argmax(cumulative >= q)
        result[j] = curves[order[first], j]
    return result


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
    curve = finish(mean[1:] + shift, level)
    return curve, np.minimum(lo[1:] + shift, curve), np.maximum(hi[1:] + shift, curve)


# ================================================================ D. έλεγχος ακρίβειας
def backtest(cycles, report, impedance=None, step=5):
    """Δοκιμάζει τα μοντέλα: για κάθε μπαταρία τα εκπαιδεύουμε στις υπόλοιπες και προβλέπουμε από πολλά
    σημεία της ζωής της. Κρατάμε την πρόβλεψη του συνδυασμού για ΚΑΘΕ βάρος Ridge (w_0.00, w_0.05, ...),
    ώστε το βάρος να επιλέγεται αργότερα μόνο από τις μπαταρίες εκπαίδευσης (calibrate)."""
    initial = report.loc[report["usable"], "αρχική_χωρητικότητα"]
    rows = []
    for name in initial.index:
        forest = fit_forest(cycles, initial, exclude=name)
        pf = ParticleFilter(fit_prior(cycles, initial, exclude=name))
        forest_imp = fit_forest_impedance(cycles, initial, impedance, exclude=name) if impedance is not None else None
        b = cycles[cycles["battery_id"] == name].sort_values("Cycle")
        cyc, cap, temp = b["Cycle"].values, b["Capacity"].values, b["ambient_temperature"].values
        for end in range(1, len(b) - 5):
            # end = πόσους κύκλους «βλέπουμε». Το particle filter ενημερώνεται σε ΚΑΘΕ κύκλο (online)
            pf.update(cyc[end - 1], cap[end - 1] / initial[name])
            # προβλέψεις κάνουμε από τον 15ο κύκλο και μετά, κάθε step κύκλους
            is_cutoff = end >= 15 and (end - 15) % step == 0
            if not is_cutoff:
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
            if forest_imp is not None:
                ratio = impedance_ratio(impedance, name, np.r_[now, cyc[mask]], known_until=now)
                frame["forest_imp"] = forecast_impedance(cyc[:end], cap[:end], temp[end - 1], initial[name],
                                                         forest_imp, cyc[mask], ratio)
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


def pf_scale(res, coverage=COVERAGE):
    """Πόσο πρέπει να μεγαλώσει το εύρος του particle filter ώστε να καλύπτει το coverage των τιμών.

    Για κάθε σημείο μετράμε την απόσταση της πραγματικής τιμής από τον μέσο σε «μονάδες εύρους» (1 = πάνω στο
    όριο του εύρους). Το ποσοστημόριο coverage αυτών των αποστάσεων είναι ο συντελεστής.
    """
    above = res["actual"] >= res["pf"]
    half = np.where(above, res["pf_hi"] - res["pf"], res["pf"] - res["pf_lo"])
    dist = (res["actual"] - res["pf"]).abs() / np.maximum(half, 1e-4)
    return float(np.quantile(dist, coverage))


def widen(mean, lo, hi, scale):
    """Μεγαλώνει το εύρος [lo, hi] γύρω από τον μέσο κατά scale."""
    return mean - scale * (mean - lo), mean + scale * (hi - mean)


def calibrate(res, exclude=None):
    """Βάρος Ridge, πλάτος διαστήματος του συνδυασμού και συντελεστής εύρους του particle filter, μόνο από τις
    μπαταρίες εκτός της exclude. Έτσι η μπαταρία που ελέγχουμε δεν επηρεάζει τίποτα από αυτά."""
    train = res[res["battery_id"] != exclude]
    cols = [f"w_{w:.2f}" for w in WEIGHTS]
    best = mean_error(train, cols).mean().idxmin()
    return float(best[2:]), interval_width(train, best), pf_scale(train)


def finalize(res):
    """Για κάθε μπαταρία: βάρος και πλάτος από τις ΑΛΛΕΣ μπαταρίες, και η τελική στήλη hybrid.

    Επιστρέφει (res με στήλες hybrid, width, pf_lo_cal, pf_hi_cal,
                λεξικό {μπαταρία: (βάρος, πλάτος, συντελεστής particle filter)})."""
    res = res.copy()
    calib = {}
    res["hybrid"], res["width"], res["pf_lo_cal"], res["pf_hi_cal"] = np.nan, np.nan, np.nan, np.nan
    for name in res["battery_id"].unique():
        w, width, scale = calibrate(res, exclude=name)
        calib[name] = (w, width, scale)
        part = res["battery_id"] == name
        res.loc[part, "hybrid"] = res.loc[part, f"w_{w:.2f}"]
        lo, hi = widen(res.loc[part, "pf"], res.loc[part, "pf_lo"], res.loc[part, "pf_hi"], scale)
        res.loc[part, "pf_lo_cal"], res.loc[part, "pf_hi_cal"] = lo, hi
        res.loc[part, "width"] = width[res.loc[part, "horizon"].astype(int).clip(1, HORIZON).values - 1]
    return res, calib


def error_table(res):
    """Μέσο απόλυτο σφάλμα (Ah) ανά μπαταρία και μοντέλο."""
    cols = ["hybrid", "pf", "forest"] + (["forest_imp"] if "forest_imp" in res else []) + ["const"]
    return mean_error(res, cols)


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
    pf_raw = res["actual"].between(res["pf_lo"], res["pf_hi"])
    pf = res["actual"].between(res["pf_lo_cal"], res["pf_hi_cal"])
    return {"hybrid": hybrid.mean() * 100, "pf": pf.mean() * 100, "pf_raw": pf_raw.mean() * 100}


def rul_backtest(cycles, report, eol_pct, calib, step=5):
    """Συγκρίνει την πρόβλεψη RUL με το πραγματικό RUL, για μπαταρίες που φτάνουν στο όριο EOL.

    calib: {μπαταρία: (βάρος, πλάτος, συντελεστής PF)} από finalize, δηλαδή από τις υπόλοιπες μπαταρίες.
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
        w, width, scale = calib[name]
        forest = fit_forest(cycles, initial, exclude=name)
        pf = ParticleFilter(fit_prior(cycles, initial, exclude=name))
        for end in range(1, len(b) + 1):
            pf.update(cyc[end - 1], cap[end - 1] / initial[name])
            now = cyc[end - 1]
            if now >= eol_cycle:
                break
            is_cutoff = end >= 15 and (end - 15) % step == 0
            if not is_cutoff:
                continue
            future = np.arange(now + 1, now + 1 + HORIZON)
            pred = forecast(cyc[:end], cap[:end], temp[end - 1], initial[name], forest, future, w_ridge=w)
            curve = pred["hybrid"]
            pf_curve, pf_lo, pf_hi = pf_forecast(pf, now, future, initial[name], pred["level"])
            pf_lo, pf_hi = widen(pf_curve, pf_lo, pf_hi, scale)
            rows.append({"battery_id": name, "cutoff": now, "true": eol_cycle - now,
                         "pred": first_crossing(curve, threshold),
                         "early": first_crossing(curve - width, threshold),
                         # αν το άνω όριο δεν πέφτει ποτέ κάτω από το EOL, το RUL είναι > HORIZON
                         "late": first_crossing(curve + width, threshold) or HORIZON + 1,
                         "pf": first_crossing(pf_curve, threshold),
                         "pf_early": first_crossing(pf_lo, threshold),
                         "pf_late": first_crossing(pf_hi, threshold) or HORIZON + 1})
    return pd.DataFrame(rows)
