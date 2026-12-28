"""Το digital twin: από τις μετρήσεις βγάζει κατάσταση, πρόβλεψη, ειδοποιήσεις και εντολή φόρτισης.

assess()  : η αξιολόγηση ενός κύκλου.
Twin      : το ψηφιακό αντίγραφο μιας ζωντανής μπαταρίας (χωρίς δίκτυο, ώστε να ελέγχεται εύκολα).
TwinLink  : η αμφίδρομη σύνδεση του Twin με το physical_battery.py.
"""

import json
import threading
import time
from urllib.error import HTTPError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

import numpy as np

import model
from config import (C_RATE, CRITICAL_RUL, EOL_DEFAULT, FAULT_MEMORY, NORMAL_RATE, POLL_SECONDS, SIM_CYCLE_SECONDS,
                    SIM_HOST, SIM_PORT, TEMP_HIGH, TEMP_LOW, WARNING_RUL)
from data import valid_measurements


def charging_rate(level, temp):
    """Ο ρυθμός φόρτισης (C-rate) που ταιριάζει στην κατάσταση της μπαταρίας.

    Απλοί κανόνες: όσο χειρότερη η κατάσταση, τόσο πιο αργή η φόρτιση, και η μισή σε πολύ χαμηλή ή υψηλή
    θερμοκρασία. Δεν προκύπτει από εκπαιδευμένο μοντέλο.
    """
    extreme = temp >= TEMP_HIGH or temp <= TEMP_LOW
    return C_RATE[level] / 2 if extreme else C_RATE[level]


def recent_drop(cycle_numbers, capacity):
    """Ψάχνει απότομη πτώση σε έναν από τους FAULT_MEMORY τελευταίους κύκλους. Ο ανιχνευτής βλέπει την πτώση
    μόνο στον κύκλο που συμβαίνει, οπότε κρατάμε τον συναγερμό ενεργό για λίγους κύκλους.
    Επιστρέφει (κύκλος, πτώση σε Ah) για την πρώτη πτώση που βρήκε, ή None."""
    for i in range(max(len(capacity) - FAULT_MEMORY, 0), len(capacity)):
        drop, drop_ah = model.sudden_drop(capacity[:i + 1])
        if drop:
            return int(cycle_numbers[i]), drop_ah
    return None


def assess(cycle_numbers, capacity, temp, initial, eol_pct, forest, width):
    """Αξιολογεί την μπαταρία στον τελευταίο κύκλο. Επιστρέφει λεξικό."""
    now = int(cycle_numbers[-1])
    threshold = initial * eol_pct / 100
    soh = capacity[-1] / initial * 100

    future = np.arange(now + 1, now + 1 + model.HORIZON)
    curve = model.forecast(cycle_numbers, capacity, temp, initial, forest, future)["forest"]
    lower, upper = curve - width, curve + width

    # RUL: στην καμπύλη πρόβλεψης, και το εύρος 80% από το διάστημα εμπιστοσύνης
    rul = model.first_crossing(curve, threshold)
    rul_min, rul_max = model.first_crossing(lower, threshold), model.first_crossing(upper, threshold)

    # ειδοποιήσεις (ακριβώς όπως στον πίνακα της εργασίας)
    found = recent_drop(cycle_numbers, capacity)
    alerts = []
    if soh <= eol_pct:
        alerts.append(("CRITICAL", "Τέλος ζωής – προγραμματισμός αντικατάστασης.",
                       f"Η χωρητικότητα ({capacity[-1]:.3f} Ah) είναι κάτω από το όριο EOL ({threshold:.3f} Ah)."))
    if found is not None:
        alerts.append(("CRITICAL", "Εντοπίστηκε πιθανή βλάβη κυψέλης.",
                       f"Απότομη πτώση χωρητικότητας κατά {found[1] * 1000:.0f} mAh στον κύκλο {found[0]}."))
    if soh > eol_pct and rul is not None and rul <= CRITICAL_RUL:
        alerts.append(("CRITICAL", "Επικείμενο τέλος ζωής της μπαταρίας.", f"RUL ≈ {rul} κύκλοι (όριο: {CRITICAL_RUL})."))
    elif soh > eol_pct and rul is not None and rul <= WARNING_RUL:
        alerts.append(("WARNING", "Αυξημένη φθορά – απαιτείται παρακολούθηση.", f"RUL ≈ {rul} κύκλοι (όριο: {WARNING_RUL})."))
    alerts.sort(key=lambda a: ["CRITICAL", "WARNING"].index(a[0]))

    return {"cycle": now, "capacity": float(capacity[-1]), "initial": initial, "threshold": threshold, "soh": soh,
            "temp": temp, "future": future, "curve": curve, "lower": lower, "upper": upper,
            "rul": rul, "rul_min": rul_min, "rul_max": rul_max, "alerts": alerts,
            "level": alerts[0][0] if alerts else "OK"}


class Twin:
    """Ψηφιακό αντίγραφο μιας ζωντανής μπαταρίας. Με κάθε νέα μέτρηση ξαναϋπολογίζει την κατάσταση."""

    def __init__(self, forest, width, eol_pct=EOL_DEFAULT):
        self.forest, self.width, self.eol_pct = forest, width, eol_pct
        self.reset()

    def reset(self):
        self.measurements, self.state = [], None
        self.rate = NORMAL_RATE     # ο ρυθμός που θέλει το twin
        self.events = []                # πότε άλλαξε και γιατί

    def valid(self):
        """Οι μετρήσεις που περνούν τον ίδιο καθαρισμό με το dataset."""
        keep = valid_measurements([m["capacity"] for m in self.measurements])
        return [m for m, ok in zip(self.measurements, keep) if ok]

    def update(self, new=()):
        """Προσθέτει μετρήσεις και επιστρέφει τον ρυθμό φόρτισης που πρέπει να έχει η μπαταρία."""
        self.measurements.extend(new)
        good = self.valid() if len(self.measurements) >= 3 else []
        if len(good) < 3:               # η αρχική χωρητικότητα βγαίνει από τους 3 πρώτους κύκλους
            return self.rate
        capacity = np.array([m["capacity"] for m in good])
        self.state = assess(np.array([m["cycle"] for m in good]), capacity, good[-1]["temperature"],
                            float(np.median(capacity[:3])), self.eol_pct, self.forest, self.width)

        # Ο ρυθμός μόνο μειώνεται. Αλλιώς, με RUL γύρω από το όριο, ο θόρυβος θα τον ανεβοκατέβαζε σε κάθε κύκλο.
        level = self.state["level"]
        wanted = min(charging_rate(level, self.state["temp"]), self.rate)
        if wanted < self.rate:
            why = self.state["alerts"][0] if self.state["alerts"] else (level, "Ακραία θερμοκρασία.", "")
            self.events.append({"cycle": self.state["cycle"], "from": self.rate, "to": wanted, "level": level,
                                "why": f"{why[1]} {why[2]}".strip()})
            self.rate = wanted
        return self.rate


class TwinLink:
    """Συνδέει το Twin με την μπαταρία. Τρέχει σε δικό του thread, άρα δουλεύει και με κλειστό browser."""

    def __init__(self, twin, url=f"http://{SIM_HOST}:{SIM_PORT}"):
        self.twin, self.url = twin, url
        self.lock = threading.Lock()
        self.run, self.running, self.connected = "", False, False
        self.initial = None                # αρχική χωρητικότητα που δηλώνει η μπαταρία, μόνο για την οθόνη
        self.confirmed = NORMAL_RATE   # ο τελευταίος ρυθμός που δέχτηκε η μπαταρία
        self.cycle_seconds = SIM_CYCLE_SECONDS   # πόσο θέλει ο χρήστης να διαρκεί ένας κύκλος

    def start(self):
        threading.Thread(target=self._loop, daemon=True).start()
        return self

    def _request(self, path, body=None):
        data = None if body is None else json.dumps(body).encode()
        with urlopen(Request(self.url + path, data=data, headers={"Content-Type": "application/json"}), timeout=2) as r:
            return json.load(r)

    def _loop(self):
        while True:
            try:
                self.sync()
                self.connected = True
            except HTTPError:
                self.connected = True      # η μπαταρία απάντησε αλλά απέρριψε την εντολή· ξαναδοκιμάζουμε στον επόμενο γύρο
            except (OSError, ValueError):
                self.connected = False     # η μπαταρία δεν απαντά· ξαναδοκιμάζουμε
            # τουλάχιστον δύο φορές ανά κύκλο, ώστε η εντολή να προλαβαίνει τον επόμενο
            time.sleep(min(POLL_SECONDS, self.cycle_seconds / 2))

    def sync(self):
        """Ένας γύρος: διάβασμα μετρήσεων, αξιολόγηση και, αν χρειάζεται, αποστολή εντολής."""
        last = self.twin.measurements[-1]["cycle"] if self.twin.measurements else 0
        reply = self._request("/measurements?" + urlencode({"run": self.run, "since": last}))
        with self.lock:
            if reply["run"] != self.run:   # καινούργια μπαταρία: ξεκινάμε από την αρχή
                self.twin.reset()
                self.run, self.confirmed = reply["run"], NORMAL_RATE
            self.running, self.initial = reply["running"], reply["initial"]
            if reply["measurements"]:
                self.twin.update(reply["measurements"])
            wanted = self.twin.rate
        if wanted != self.confirmed:       # αν χαθεί η εντολή, το confirmed δεν αλλάζει και ξαναστέλνεται
            self._request("/command", {"run": self.run, "c_rate": wanted})
            self.confirmed = wanted
        if reply["cycle_seconds"] != self.cycle_seconds:   # άλλαξε το slider ή ξεκίνησε νέο πρόγραμμα μπαταρίας
            self.control("speed", seconds=self.cycle_seconds)

    def set_eol(self, eol_pct):
        with self.lock:
            if eol_pct != self.twin.eol_pct:
                self.twin.eol_pct = eol_pct
                self.twin.update()

    def control(self, action, **values):
        self._request("/control", {"action": action, **values})

    def snapshot(self):
        """Αντίγραφο της κατάστασης για την οθόνη."""
        with self.lock:
            return {"connected": self.connected, "running": self.running, "initial": self.initial, "confirmed": self.confirmed,
                    "rate": self.twin.rate, "state": self.twin.state, "events": list(self.twin.events),
                    "measurements": list(self.twin.measurements)}
