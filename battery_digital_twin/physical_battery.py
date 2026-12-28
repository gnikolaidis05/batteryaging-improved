"""Προσομοιωμένη «φυσική» μπαταρία: ξεχωριστό πρόγραμμα που παίζει τον ρόλο του φυσικού συστήματος.

Εκτέλεση:  python physical_battery.py

Γερνά μόνη της με το δικό της ρολόι, δίνει μετρήσεις και δέχεται εντολές φόρτισης. Δεν ξέρει τίποτα για το
μοντέλο πρόβλεψης, όπως και το twin δεν ξέρει τον πραγματικό ρυθμό γήρανσής της.

    GET  /measurements?run=..&since=N   μετρήσεις μετά τον κύκλο N        (μπαταρία -> twin)
    POST /command  {"run", "c_rate"}    νέος ρυθμός φόρτισης              (twin -> μπαταρία)
    POST /control  {"action"}           start / pause / reset / fault     (χειριστής της επίδειξης)
         {"action": "speed", "seconds"}   δευτερόλεπτα ανά κύκλο
"""

import json
import os
import sys
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

import numpy as np

from config import (NORMAL_RATE, SIM_CYCLE_SECONDS, SIM_FADE, SIM_FAULT_DROP, SIM_HOST, SIM_INITIAL, SIM_MAX_CYCLES,
                    SIM_NOISE, SIM_PORT, SIM_RATE_EXPONENT, SIM_SECONDS_RANGE, SIM_TEMP)


class Battery:
    """Η «φυσική» της μπαταρίας. Κάθε κύκλος προσθέτει φθορά που εξαρτάται από τον ρυθμό φόρτισης."""

    def __init__(self, seed=None):
        self.rng = np.random.default_rng(seed)
        self.initial = self.rng.uniform(*SIM_INITIAL)   # κάθε μπαταρία είναι λίγο διαφορετική
        self.fade = self.rng.uniform(*SIM_FADE)
        self.cycle = 0
        self.wear = 0.0           # φθορά σε ισοδύναμους κύκλους των 0.75C
        self.lost = 0.0           # Ah που χάθηκαν από βλάβη
        self.c_rate = NORMAL_RATE

    def set_rate(self, c_rate):
        # η μπαταρία προστατεύει τον εαυτό της: δεν δέχεται ρυθμό έξω από τα όριά της
        if not 0 < c_rate <= NORMAL_RATE:
            raise ValueError(f"c_rate έξω από τα όρια (0, {NORMAL_RATE}]")
        self.c_rate = float(c_rate)

    def fault(self):
        self.lost += SIM_FAULT_DROP

    def step(self):
        """Ένας κύκλος φόρτισης/εκφόρτισης. Επιστρέφει τη μέτρηση."""
        self.cycle += 1
        self.wear += (self.c_rate / NORMAL_RATE) ** SIM_RATE_EXPONENT
        capacity = self.initial * (1 - self.fade * self.wear / 100 + self.rng.normal(0, SIM_NOISE)) - self.lost
        return {"cycle": self.cycle, "capacity": round(max(capacity, 0.0), 4), "temperature": SIM_TEMP,
                "c_rate": self.c_rate}


class Device:
    """Η μπαταρία μαζί με το ρολόι και το ιστορικό της. Το lock χρειάζεται γιατί απαντά σε αιτήματα ενώ γερνά."""

    def __init__(self):
        self.lock = threading.Lock()
        self.cycle_seconds = SIM_CYCLE_SECONDS     # μένει ίδιο και μετά από «Νέα μπαταρία»
        self.reset()

    def reset(self):
        self.battery, self.history, self.running = Battery(), [], False
        self.run = uuid.uuid4().hex     # νέα ταυτότητα, ώστε το twin να καταλάβει ότι είναι άλλη μπαταρία

    def clock(self):
        while True:
            time.sleep(self.cycle_seconds)
            with self.lock:
                if self.running:
                    self.history.append(self.battery.step())
                    if self.battery.cycle >= SIM_MAX_CYCLES:
                        self.running = False

    def measurements(self, run, since):
        with self.lock:
            new = [m for m in self.history if run != self.run or m["cycle"] > since]
            return {"run": self.run, "running": self.running, "cycle_seconds": self.cycle_seconds,
                    "initial": round(self.battery.initial, 3), "measurements": new}

    def command(self, run, c_rate):
        with self.lock:
            if run != self.run:
                raise ValueError("η εντολή αφορά προηγούμενη μπαταρία")
            self.battery.set_rate(c_rate)
            print(f"κύκλος {self.battery.cycle}: εντολή από το twin -> φόρτιση {c_rate:.2f}C", flush=True)

    def control(self, action, seconds=None):
        with self.lock:
            if action == "start":
                self.running = self.battery.cycle < SIM_MAX_CYCLES
            elif action == "pause":
                self.running = False
            elif action == "reset":
                self.reset()
            elif action == "fault":
                self.battery.fault()
            elif action == "speed":
                low, high = SIM_SECONDS_RANGE
                if not low <= float(seconds) <= high:
                    raise ValueError(f"seconds έξω από τα όρια [{low}, {high}]")
                self.cycle_seconds = float(seconds)
            else:
                raise ValueError(f"άγνωστη ενέργεια: {action}")


def make_handler(device):
    class Handler(BaseHTTPRequestHandler):
        def reply(self, status, body):
            data = json.dumps(body, ensure_ascii=False).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            url = urlparse(self.path)
            if url.path != "/measurements":
                return self.reply(404, {"error": "άγνωστη διεύθυνση"})
            query = parse_qs(url.query)
            try:
                since = int(query.get("since", ["0"])[0])
            except ValueError:
                return self.reply(400, {"error": "το since πρέπει να είναι ακέραιος"})
            self.reply(200, device.measurements(query.get("run", [""])[0], since))

        def do_POST(self):
            try:
                body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
                if self.path == "/command":
                    device.command(body["run"], float(body["c_rate"]))
                elif self.path == "/control":
                    device.control(body["action"], body.get("seconds"))
                else:
                    return self.reply(404, {"error": "άγνωστη διεύθυνση"})
            except (ValueError, KeyError, TypeError) as e:
                return self.reply(400, {"error": str(e)})
            self.reply(200, {"ok": True})

        def log_message(self, *args):
            pass      # χωρίς μία γραμμή στο τερματικό για κάθε αίτημα

    return Handler


def exit_with_parent():
    """Όταν μας ξεκινά η εφαρμογή (--child), το stdin κλείνει μόλις κλείσει κι εκείνη."""
    sys.stdin.buffer.read()
    os._exit(0)


if __name__ == "__main__":
    if "--child" in sys.argv:
        threading.Thread(target=exit_with_parent, daemon=True).start()
    device = Device()
    threading.Thread(target=device.clock, daemon=True).start()
    print(f"Η μπαταρία ακούει στο http://{SIM_HOST}:{SIM_PORT} (Ctrl+C για τερματισμό)", flush=True)
    try:
        ThreadingHTTPServer((SIM_HOST, SIM_PORT), make_handler(device)).serve_forever()
    except KeyboardInterrupt:
        pass
