"""Το digital twin: αξιολογεί τις μετρήσεις και στέλνει εντολές φόρτισης στην μπαταρία."""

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
    extreme = temp >= TEMP_HIGH or temp <= TEMP_LOW
    return C_RATE[level] / 2 if extreme else C_RATE[level]


def recent_drop(cycle_numbers, capacity):
    """Η πρώτη απότομη πτώση στους τελευταίους FAULT_MEMORY κύκλους, ως (κύκλος, Ah), ή None."""
    for i in range(max(len(capacity) - FAULT_MEMORY, 0), len(capacity)):
        drop, drop_ah = model.sudden_drop(capacity[:i + 1])
        if drop:
            return int(cycle_numbers[i]), drop_ah
    return None


def assess(cycle_numbers, capacity, temp, initial, eol_pct, forest, width):
    """Κατάσταση, πρόβλεψη και ειδοποιήσεις για τον τελευταίο κύκλο."""
    now = int(cycle_numbers[-1])
    threshold = initial * eol_pct / 100
    soh = capacity[-1] / initial * 100

    future = np.arange(now + 1, now + 1 + model.HORIZON)
    curve = model.forecast(cycle_numbers, capacity, temp, initial, forest, future)
    lower, upper = curve - width, curve + width
    rul = model.first_crossing(curve, threshold)

    # πρώτα οι CRITICAL, γιατί το επίπεδο το ορίζει η πρώτη ειδοποίηση
    alerts = []
    if soh <= eol_pct:
        alerts.append(("CRITICAL", "Τέλος ζωής – προγραμματισμός αντικατάστασης.",
                       f"Η χωρητικότητα ({capacity[-1]:.3f} Ah) είναι κάτω από το όριο EOL ({threshold:.3f} Ah)."))
    fault = recent_drop(cycle_numbers, capacity)
    if fault:
        alerts.append(("CRITICAL", "Εντοπίστηκε πιθανή βλάβη κυψέλης.",
                       f"Απότομη πτώση χωρητικότητας κατά {fault[1] * 1000:.0f} mAh στον κύκλο {fault[0]}."))
    if soh > eol_pct and rul is not None:
        if rul <= CRITICAL_RUL:
            alerts.append(("CRITICAL", "Επικείμενο τέλος ζωής της μπαταρίας.",
                           f"RUL ≈ {rul} κύκλοι (όριο: {CRITICAL_RUL})."))
        elif rul <= WARNING_RUL:
            alerts.append(("WARNING", "Αυξημένη φθορά – απαιτείται παρακολούθηση.",
                           f"RUL ≈ {rul} κύκλοι (όριο: {WARNING_RUL})."))

    return {"cycle": now, "capacity": float(capacity[-1]), "initial": initial, "threshold": threshold, "soh": soh,
            "future": future, "curve": curve, "lower": lower, "upper": upper, "rul": rul,
            "rul_min": model.first_crossing(lower, threshold), "rul_max": model.first_crossing(upper, threshold),
            "alerts": alerts, "level": alerts[0][0] if alerts else "OK"}


class Twin:
    """Το ψηφιακό αντίγραφο μιας μπαταρίας."""

    def __init__(self, forest, width):
        self.forest, self.width, self.eol_pct = forest, width, EOL_DEFAULT
        self.reset()

    def reset(self):
        self.measurements, self.state, self.events = [], None, []
        self.rate = NORMAL_RATE

    def update(self, new=()):
        """Προσθέτει μετρήσεις και επιστρέφει τον ρυθμό φόρτισης που θέλει το twin."""
        self.measurements.extend(new)
        if len(self.measurements) < 3:
            return self.rate
        keep = valid_measurements([m["capacity"] for m in self.measurements])
        good = [m for m, ok in zip(self.measurements, keep) if ok]
        if len(good) < 3:
            return self.rate

        capacity = np.array([m["capacity"] for m in good])
        temp = good[-1]["temperature"]
        self.state = assess(np.array([m["cycle"] for m in good]), capacity, temp, float(np.median(capacity[:3])),
                            self.eol_pct, self.forest, self.width)

        # ο ρυθμός μόνο μειώνεται, αλλιώς ο θόρυβος κοντά στα όρια θα τον άλλαζε συνέχεια
        level, alerts = self.state["level"], self.state["alerts"]
        wanted = charging_rate(level, temp)
        if wanted < self.rate:
            why = f"{alerts[0][1]} {alerts[0][2]}" if alerts else "Ακραία θερμοκρασία."
            self.events.append({"cycle": self.state["cycle"], "from": self.rate, "to": wanted, "level": level,
                                "why": why})
            self.rate = wanted
        return self.rate


class TwinLink:
    """Συνδέει το Twin με το physical_battery.py, σε δικό του thread."""

    def __init__(self, twin):
        self.twin = twin
        self.lock = threading.Lock()
        self.run, self.running, self.connected = "", False, False
        self.initial = None
        self.confirmed = NORMAL_RATE    # ο τελευταίος ρυθμός που δέχτηκε η μπαταρία
        self.cycle_seconds = SIM_CYCLE_SECONDS

    def start(self):
        threading.Thread(target=self._loop, daemon=True).start()
        return self

    def _request(self, path, body=None):
        data = None if body is None else json.dumps(body).encode()
        with urlopen(Request(f"http://{SIM_HOST}:{SIM_PORT}{path}", data=data), timeout=2) as r:
            return json.load(r)

    def _loop(self):
        while True:
            try:
                self.sync()
                self.connected = True
            except HTTPError:       # απάντησε, αλλά απέρριψε την εντολή
                self.connected = True
            except (OSError, ValueError):
                self.connected = False
            time.sleep(min(POLL_SECONDS, self.cycle_seconds / 2))

    def sync(self):
        """Διαβάζει νέες μετρήσεις και στέλνει εντολή αν άλλαξε ο ρυθμός."""
        last = self.twin.measurements[-1]["cycle"] if self.twin.measurements else 0
        reply = self._request("/measurements?" + urlencode({"run": self.run, "since": last}))
        with self.lock:
            if reply["run"] != self.run:    # νέα μπαταρία
                self.twin.reset()
                self.run, self.confirmed = reply["run"], NORMAL_RATE
            self.running, self.initial = reply["running"], reply["initial"]
            if reply["measurements"]:
                self.twin.update(reply["measurements"])
            wanted = self.twin.rate
        if wanted != self.confirmed:        # αν χαθεί η εντολή, θα ξανασταλεί στον επόμενο γύρο
            self._request("/command", {"run": self.run, "c_rate": wanted})
            self.confirmed = wanted
        if reply["cycle_seconds"] != self.cycle_seconds:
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
            return {"connected": self.connected, "running": self.running, "initial": self.initial,
                    "rate": self.twin.rate, "state": self.twin.state, "events": list(self.twin.events),
                    "measurements": list(self.twin.measurements)}
