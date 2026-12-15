"""Battery Aging Digital Twin - Streamlit εφαρμογή.

Εκτέλεση:  streamlit run batteryagingapp.py

Δομή του αρχείου:
  1. ρυθμίσεις και στυλ
  2. φόρτωση δεδομένων και αποτελεσμάτων (με cache)
  3. βοηθητικές συναρτήσεις (κάρτες, γραφήματα, κανόνες BMS)
  4. πλαϊνή μπάρα και έλεγχος της προσομοίωσης
  5. καρτέλες: Επισκόπηση, Σενάριο φόρτισης, Αντίσταση, Ακρίβεια, Όλες οι μπαταρίες
"""

import time
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import model
import precompute
from data import load_data

st.set_page_config(page_title="Battery Aging Digital Twin", page_icon="🔋", layout="wide")

BLUE, ORANGE, RED, GREEN, AMBER, TEAL = "#257de0", "#f47230", "#dc3c3d", "#0aac23", "#f5a623", "#00b894"
PURPLE = "#6a4ce2"                # χρώμα του particle filter
GRAY = "rgba(128,128,128,0.25)"   # ημιδιαφανές γκρι: φαίνεται σωστά και σε φωτεινό και σε σκούρο θέμα
DATA_FILE = Path(__file__).parent / "metadata.csv"
LEVEL_COLOR = {"OK": GREEN, "WARNING": AMBER, "CRITICAL": RED}

# Στυλ για τις κάρτες και το banner. Χρησιμοποιούμε ημιδιαφανή χρώματα και το χρώμα κειμένου
# του θέματος, ώστε να δουλεύει αυτόματα σε φωτεινό/σκούρο.
st.markdown("""
<style>
.banner { border-left: 6px solid var(--c); background: color-mix(in srgb, var(--c) 12%, transparent);
          border-radius: 10px; padding: 14px 18px; margin-bottom: 14px; }
.banner .lvl { font-size: 0.8rem; font-weight: 700; }
.banner .ttl { font-size: 1.2rem; font-weight: 700; }
.banner .det { opacity: 0.75; }
.card { display: flex; flex-direction: column; justify-content: center; height: var(--h, 200px); }
.card .lab { opacity: 0.7; font-size: 0.9rem; }
.card .val { font-size: 2.1rem; font-weight: 700; line-height: 1.2; }
.card .val small { font-size: 1rem; font-weight: 500; opacity: 0.7; }
.card .note { opacity: 0.7; font-size: 0.85rem; }
</style>
""", unsafe_allow_html=True)


# ---------------------------------------------------------------- 2. δεδομένα (με cache)
@st.cache_data(show_spinner="Φόρτωση δεδομένων...")
def get_data():
    return load_data(DATA_FILE)


@st.cache_data(show_spinner="Έλεγχος των μοντέλων σε όλες τις μπαταρίες (μόνο την πρώτη φορά)...")
def get_results():
    """Αποτελέσματα του ελέγχου ακρίβειας: διαβάζονται από τον φάκελο results/ (precompute.py), ώστε η εφαρμογή
    να φορτώνει αμέσως. Αν λείπουν ή αν άλλαξαν τα δεδομένα, υπολογίζονται από την αρχή (αργό)."""
    saved = precompute.load(DATA_FILE)
    if saved is None:
        saved = precompute.compute(DATA_FILE)
        try:
            precompute.save(*saved, path=DATA_FILE)
        except OSError:
            pass                          # π.χ. φάκελος μόνο για ανάγνωση: απλώς δεν τα αποθηκεύουμε
    return saved


def get_backtest():
    """Backtest και, για κάθε μπαταρία, βάρος Ridge, εύρος 80% και συντελεστής εύρους του particle filter
    από τις ΑΛΛΕΣ μπαταρίες."""
    res, calib, _ = get_results()
    return res, calib, model.error_table(res)


def get_rul_backtest(eol_pct):
    return get_results()[2][eol_pct]


@st.cache_resource
def get_forest(battery):
    cycles, report, _ = get_data()
    initial = report.loc[report["usable"], "αρχική_χωρητικότητα"]
    return model.fit_forest(cycles, initial, exclude=battery)


@st.cache_resource
def get_prior(battery):
    cycles, report, _ = get_data()
    initial = report.loc[report["usable"], "αρχική_χωρητικότητα"]
    return model.fit_prior(cycles, initial, exclude=battery)


if not DATA_FILE.exists():
    st.error(f"Δεν βρέθηκε το αρχείο δεδομένων: {DATA_FILE}. Βάλτε το metadata.csv στον ίδιο φάκελο με την εφαρμογή.")
    st.stop()

cycles, report, impedance = get_data()
usable = report.index[report["usable"]].tolist()
C_RATES = [0.25, 0.5, 0.75, 1.0, 1.5, 2.0]        # επιλογές για το σενάριο φόρτισης


# ---------------------------------------------------------------- 3. βοηθητικές συναρτήσεις
def banner(level, title, details):
    color = LEVEL_COLOR[level]
    more = "<br>".join(details)
    st.markdown(f'<div class="banner" style="--c:{color}"><div class="lvl" style="color:{color}">● {level}</div>'
                f'<div class="ttl">{title}</div><div class="det">{more}</div></div>', unsafe_allow_html=True)


def card(label, value, unit="", note="", height=200):
    st.markdown(f'<div class="card" style="--h:{height - 50}px"><div class="lab">{label}</div>'
                f'<div class="val">{value}<small> {unit}</small></div><div class="note">{note}</div></div>',
                unsafe_allow_html=True)


def donut(percent, color, label, center=None, key=None):
    """Κυκλικό γράφημα (donut) με το ποσοστό στο κέντρο."""
    percent = float(np.clip(percent, 0, 100))
    fig = go.Figure(go.Pie(values=[percent, 100 - percent], hole=0.75, sort=False, direction="clockwise",
                           marker=dict(colors=[color, GRAY]), textinfo="none", hoverinfo="skip", showlegend=False))
    fig.add_annotation(text=f"<b>{center or f'{percent:.0f}%'}</b>", showarrow=False, font=dict(size=28))
    fig.update_layout(height=170, margin=dict(l=0, r=0, t=5, b=5))
    st.markdown(f"**{label}**")
    st.plotly_chart(fig, width="stretch", key=key)


def charging_advice(level, temp, nominal_ah):
    """Προτεινόμενος ρυθμός φόρτισης (C-rate) για το BMS.

    Απλοί κανόνες: όσο χειρότερη η κατάσταση της μπαταρίας, τόσο πιο αργή η φόρτιση.
    Σε πολύ χαμηλή ή υψηλή θερμοκρασία μειώνουμε επιπλέον. Δεν προκύπτει από εκπαιδευμένο μοντέλο.
    """
    rate = {"OK": 1.0, "WARNING": 0.5, "CRITICAL": 0.25}[level]
    why = {"OK": "κανονική κατάσταση", "WARNING": "αυξημένη φθορά", "CRITICAL": "κρίσιμη κατάσταση"}[level]
    if temp >= 40:
        rate, why = rate / 2, why + ", υψηλή θερμοκρασία"
    elif temp <= 10:
        rate, why = rate / 2, why + ", χαμηλή θερμοκρασία"
    return rate, rate * nominal_ah, why


def predict_capacity(live, c_rate, future, w_ridge):
    """Πρόβλεψη του μοντέλου συνδυασμού αν από τον τρέχοντα κύκλο και μετά η μπαταρία φορτίζεται με c_rate.

    Με c_rate = model.C_REF (όπως στο dataset) είναι η κανονική πρόβλεψη. Με άλλο c_rate είναι σενάριο
    what-if: οι μετρήσεις δεν αλλάζουν, αλλάζει μόνο η είσοδος του μοντέλου.
    """
    temp = float(live["ambient_temperature"].iloc[-1])
    pred = model.forecast(live["Cycle"].values, live["Capacity"].values, temp, initial, get_forest(battery),
                          future, w_ridge=w_ridge, c_rate=c_rate)
    return pred["hybrid"]


def rul_text(rul):
    """Κείμενο για το RUL: None σημαίνει ότι δεν φτάνει στο όριο μέσα στον ορίζοντα πρόβλεψης."""
    if rul is None:
        return f">{model.HORIZON}"
    return f"~{rul}"


def range_text(rul_min, rul_max):
    """Κείμενο για το εύρος του RUL, π.χ. «12 έως 40»."""
    low = "<1" if rul_min is None else str(rul_min)
    high = f">{model.HORIZON}" if rul_max is None else str(rul_max)
    return f"{low} έως {high}"


def rul_difference(new_rul, old_rul):
    """Διαφορά σε κύκλους ζωής ανάμεσα σε δύο προβλέψεις RUL.

    Αν κάποιο RUL είναι None (πέρα από τον ορίζοντα), το μετράμε ως HORIZON + 1. Επιστρέφει None αν και τα
    δύο είναι πέρα από τον ορίζοντα, γιατί τότε δεν ξέρουμε τη διαφορά.
    """
    if new_rul is None and old_rul is None:
        return None
    beyond = model.HORIZON + 1
    new_value = beyond if new_rul is None else new_rul
    old_value = beyond if old_rul is None else old_rul
    return new_value - old_value


def trend_chart(x, y, color, label, unit):
    """Μετρήσεις ως τελείες και καμπύλη τάσης (κινητή διάμεσος)."""
    trend = pd.Series(y).rolling(31, center=True, min_periods=7).median().rolling(9, center=True, min_periods=1).mean()
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=x, y=y, mode="markers", name="Μετρήσεις", marker=dict(color=color, size=5, opacity=0.35)))
    fig.add_trace(go.Scatter(x=x, y=trend, mode="lines", name="Τάση", line=dict(color=color, width=2.5)))
    fig.update_layout(height=300, margin=dict(l=0, r=0, t=10, b=0), xaxis_title="Κύκλος",
                      yaxis_title=f"{label} ({unit})", legend=dict(orientation="h", y=1.1))
    return fig


def band(x, low, high, color, name):
    """Σκιασμένη περιοχή ανάμεσα σε δύο καμπύλες (για τα διαστήματα εμπιστοσύνης)."""
    return go.Scatter(x=np.r_[x, x[::-1]], y=np.r_[high, low[::-1]], fill="toself", fillcolor=color,
                      line=dict(width=0), name=name, hoverinfo="skip")


def capacity_layout(fig):
    """Κοινή εμφάνιση για τα γραφήματα χωρητικότητας: γραμμή EOL, άξονες, υπόμνημα."""
    fig.add_hline(y=threshold, line_color=RED, line_dash="dot",
                  annotation_text=f"Τέλος ζωής ({eol_pct}%)", annotation_position="bottom left")
    fig.update_layout(height=400, margin=dict(l=0, r=0, t=10, b=0), hovermode="x unified",
                      xaxis_title="Κύκλος", yaxis_title="Χωρητικότητα (Ah)", legend=dict(orientation="h", y=1.1))


# ---------------------------------------------------------------- 4. πλαϊνή μπάρα
# Αρχικές τιμές των ρυθμίσεων. Τις χρησιμοποιεί και το κουμπί «Επαναφορά».
# Κάθε ρύθμιση έχει key, άρα η τιμή της ζει στο st.session_state και μπορούμε να την αλλάξουμε από κώδικα.
DEFAULTS = {"eol_pct": 80, "speed": 1.0, "show_actual": False, "show_pf": True, "show_bms": True,
            "rate_wi": model.C_REF}
START_CYCLE = 40                  # κύκλος από τον οποίο ξεκινά η προβολή
FAULT_DROP = 0.20                 # Ah - μέγεθος της προσομοιωμένης βλάβης (ο ανιχνευτής την πιάνει στο 99% των κύκλων)
FAULT_MEMORY = 10                 # για πόσους κύκλους μένει ενεργός ο συναγερμός βλάβης μετά τον εντοπισμό

ss = st.session_state
for name, value in DEFAULTS.items():
    ss.setdefault(name, value)

st.sidebar.header("Ρυθμίσεις")
battery = st.sidebar.selectbox("Μπαταρία", usable)
eol_pct = st.sidebar.select_slider("Όριο τέλους ζωής (% της αρχικής χωρητικότητας)",
                                   options=[90, 85, 80, 75, 70], key="eol_pct")

raw = cycles[cycles["battery_id"] == battery].reset_index(drop=True)     # τα δεδομένα της NASA
imp_b = impedance[impedance["battery_id"] == battery].sort_values("Cycle")
first_cycle, last_cycle = int(raw["Cycle"].min()), int(raw["Cycle"].max())
initial = float(report.loc[battery, "αρχική_χωρητικότητα"])
threshold = initial * eol_pct / 100

# --- κατάσταση της προσομοίωσης (μένει ανάμεσα στα reruns του Streamlit) ---
ss.setdefault("playing", False)   # τρέχει η προσομοίωση;
ss.setdefault("pos", None)        # τελευταίος κύκλος που σχεδιάστηκε
ss.setdefault("fault_cycle", None)  # κύκλος της προσομοιωμένης βλάβης (None = χωρίς βλάβη)
if ss.get("battery_prev") != battery:          # άλλαξε μπαταρία: ξεκινάμε από την αρχή
    ss.battery_prev, ss.playing, ss.pos, ss.fault_cycle = battery, False, None, None
    ss.pop("cycle_slider", None)
if "cycle_slider" not in ss:
    ss.cycle_slider = int(np.clip(START_CYCLE, first_cycle, last_cycle))


def apply_fault(data, fault_cycle):
    """Προσομοιωμένη βλάβη κυψέλης: από τον κύκλο fault_cycle και μετά η μετρημένη χωρητικότητα είναι
    FAULT_DROP χαμηλότερη. Δουλεύουμε σε ΑΝΤΙΓΡΑΦΟ, τα δεδομένα της NASA δεν αλλάζουν.
    Η στήλη fault δείχνει ποιοι κύκλοι είναι επηρεασμένοι (για το γράφημα)."""
    data = data.copy()
    data["fault"] = False
    if fault_cycle is not None:
        affected = data["Cycle"] >= fault_cycle
        data.loc[affected, "Capacity"] = data.loc[affected, "Capacity"] - FAULT_DROP
        data.loc[affected, "fault"] = True
    return data


# df: ό,τι «μετρά» το digital twin, δηλαδή τα δεδομένα μαζί με την προσομοιωμένη βλάβη (αν υπάρχει)
df = apply_fault(raw, ss.fault_cycle)


# Τα κουμπιά καλούν αυτές τις συναρτήσεις ΠΡΙΝ ξανατρέξει η σελίδα (on_click του Streamlit)
def on_play():
    ss.pos = ss.cycle_slider      # ξεκινά από τον κύκλο που δείχνει ο slider
    ss.playing = True


def on_pause():
    ss.playing = False
    if ss.pos is not None:
        ss.cycle_slider = ss.pos  # ο slider μένει εκεί που σταμάτησε η προσομοίωση


def on_fault():
    """Προσθέτει προσομοιωμένη βλάβη στον τρέχοντα κύκλο, ή την αφαιρεί αν υπάρχει ήδη.
    Αν τρέχει η προσομοίωση, συνεχίζει κανονικά με τη βλάβη."""
    if ss.fault_cycle is not None:
        ss.fault_cycle = None
    elif ss.playing and ss.pos is not None:
        ss.fault_cycle = ss.pos
    else:
        ss.fault_cycle = ss.cycle_slider


def on_reset():
    """Σταματά την προσομοίωση, αφαιρεί τη βλάβη και επαναφέρει όλες τις ρυθμίσεις (εκτός από τη μπαταρία)."""
    ss.playing, ss.pos, ss.fault_cycle = False, None, None
    ss.cycle_slider = int(np.clip(START_CYCLE, first_cycle, last_cycle))
    for name, value in DEFAULTS.items():
        ss[name] = value


st.sidebar.subheader("Προσομοίωση")
sim_box = st.sidebar.empty()   # εδώ φαίνεται ο slider, ή ο τρέχων κύκλος όσο παίζει η προσομοίωση
if ss.playing:
    start = ss.pos or first_cycle
    sim_box.markdown(f"**Κύκλος {start} / {last_cycle}**")
else:
    start = sim_box.slider("Κύκλος", first_cycle, last_cycle, key="cycle_slider")
speed = st.sidebar.slider("Ταχύτητα", 0.25, 2.0, step=0.05, format="%.2fx", key="speed",
                          help="1.00x = 2 κύκλοι το δευτερόλεπτο")
col_play, col_pause = st.sidebar.columns(2)
col_play.button("▶ Έναρξη", on_click=on_play, disabled=ss.playing, type="primary", width="stretch")
col_pause.button("⏸ Παύση", on_click=on_pause, disabled=not ss.playing, width="stretch")
if ss.fault_cycle is None:
    st.sidebar.button("⚡ Προσομοίωση βλάβης", on_click=on_fault, width="stretch",
                      help=f"Απότομη πτώση χωρητικότητας {FAULT_DROP} Ah στον τρέχοντα κύκλο, σαν να χάλασε μια "
                           "κυψέλη. Τα δεδομένα δεν αλλάζουν: η βλάβη υπάρχει μόνο στην προσομοίωση.")
else:
    st.sidebar.button(f"✕ Αφαίρεση βλάβης (κύκλος {ss.fault_cycle})", on_click=on_fault, width="stretch")
st.sidebar.button("↺ Επαναφορά", on_click=on_reset, width="stretch",
                  help="Σταματά την προσομοίωση, αφαιρεί τη βλάβη και επαναφέρει όλες τις ρυθμίσεις στις "
                       "αρχικές τιμές (η επιλεγμένη μπαταρία μένει ίδια).")
show_actual = st.sidebar.toggle("Εμφάνιση των πραγματικών τιμών", key="show_actual",
                                help="Δείχνει τι έγινε τελικά, για να κρίνουμε την πρόβλεψη.")
show_pf = st.sidebar.toggle("Εμφάνιση του particle filter", key="show_pf",
                            help="Δεύτερο μοντέλο: εκθετική καμπύλη γήρανσης που διορθώνεται σε κάθε νέο κύκλο.")
show_bms = st.sidebar.toggle("Εμφάνιση πρόβλεψης με την πρόταση του BMS", key="show_bms",
                             help="Τι θα γινόταν αν από εδώ και πέρα η μπαταρία φορτιζόταν όπως προτείνει το BMS.")
st.sidebar.caption("Θέμα (φωτεινό/σκούρο): μενού ⋮ πάνω δεξιά → Settings.")


# ---------------------------------------------------------------- 5α. επισκόπηση
def recent_drop(cycle_numbers, capacity):
    """Ψάχνει απότομη πτώση (model.sudden_drop) σε έναν από τους FAULT_MEMORY τελευταίους κύκλους.

    Ο ανιχνευτής βλέπει την πτώση μόνο στον κύκλο που συμβαίνει. Για να μη χαθεί ο συναγερμός στον επόμενο
    κύκλο, τον κρατάμε ενεργό για FAULT_MEMORY κύκλους. Επιστρέφει τον ΠΡΩΤΟ κύκλο με πτώση μέσα σε αυτό
    το διάστημα (εκεί ξεκίνησε η βλάβη) ως (κύκλος, πτώση σε Ah), ή None.
    """
    window_start = max(len(capacity) - FAULT_MEMORY, 0)
    for i in range(window_start, len(capacity)):
        drop, drop_ah = model.sudden_drop(capacity[:i + 1])
        if drop:
            return int(cycle_numbers[i]), drop_ah
    return None


def find_alerts(cycle_numbers, capacity, soh, rul):
    """Ειδοποιήσεις, ακριβώς όπως στον πίνακα της εργασίας. Επιστρέφει λίστα (επίπεδο, τίτλος, λεπτομέρεια)."""
    alerts = []
    if soh <= eol_pct:
        alerts.append(("CRITICAL", "Τέλος ζωής – προγραμματισμός αντικατάστασης.",
                       f"Η χωρητικότητα ({capacity[-1]:.3f} Ah) είναι κάτω από το όριο EOL ({threshold:.3f} Ah)."))
    found = recent_drop(cycle_numbers, capacity)
    if found is not None:
        drop_cycle, drop_ah = found
        alerts.append(("CRITICAL", "Εντοπίστηκε πιθανή βλάβη κυψέλης.",
                       f"Απότομη πτώση χωρητικότητας κατά {drop_ah * 1000:.0f} mAh στον κύκλο {drop_cycle}."))
    if soh > eol_pct and rul is not None:
        if rul <= 15:
            alerts.append(("CRITICAL", "Επικείμενο τέλος ζωής της μπαταρίας.", f"RUL ≈ {rul} κύκλοι (όριο: 15)."))
        elif rul <= 35:
            alerts.append(("WARNING", "Αυξημένη φθορά – απαιτείται παρακολούθηση.", f"RUL ≈ {rul} κύκλοι (όριο: 35)."))
    # πρώτα οι CRITICAL, μετά οι WARNING
    critical = [a for a in alerts if a[0] == "CRITICAL"]
    warning = [a for a in alerts if a[0] == "WARNING"]
    return critical + warning


def particle_filter_forecast(live, cycle, future, scale):
    """Τρέχει το particle filter σε όλες τις μετρήσεις μέχρι τον κύκλο cycle και επιστρέφει
    (καμπύλη, κάτω όριο 80%, άνω όριο 80%). Το εύρος μεγαλώνει κατά scale (βαθμονόμηση)."""
    capacity = live["Capacity"].values
    pf = model.run_filter(live["Cycle"].values, capacity, initial, get_prior(battery))
    curve, low, high = model.pf_forecast(pf, cycle, future, initial, capacity[-3:].mean())
    low, high = model.widen(curve, low, high, scale)
    high = np.minimum(high, initial)     # δεν μπορεί να ξεπεράσει τη χωρητικότητα μιας καινούργιας μπαταρίας
    return curve, low, high


def draw(cycle):
    """Σχεδιάζει όλη την επισκόπηση για τον κύκλο `cycle`."""
    live = df[df["Cycle"] <= cycle]                  # ό,τι έχουμε «μετρήσει» μέχρι τώρα
    capacity = live["Capacity"].values
    temp = float(live["ambient_temperature"].iloc[-1])
    soh = capacity[-1] / initial * 100
    future = np.arange(cycle + 1, cycle + 1 + model.HORIZON)

    # βάρος Ridge, πλάτος εύρους και συντελεστής PF: βγαίνουν μόνο από τις ΑΛΛΕΣ μπαταρίες
    w_ridge, width, pf_scale = get_backtest()[1][battery]

    # --- μοντέλο συνδυασμού: πρόβλεψη, εύρος 80% και RUL
    curve = predict_capacity(live, model.C_REF, future, w_ridge)
    lower, upper = curve - width, curve + width
    rul = model.first_crossing(curve, threshold)
    rul_min, rul_max = model.first_crossing(lower, threshold), model.first_crossing(upper, threshold)

    # --- particle filter: online ενημέρωση με όλες τις μετρήσεις μέχρι τώρα
    pf_curve, pf_lo, pf_hi = particle_filter_forecast(live, cycle, future, pf_scale)
    pf_rul = model.first_crossing(pf_curve, threshold)
    pf_text = (f"Particle filter: {rul_text(pf_rul)} κύκλοι "
               f"({range_text(model.first_crossing(pf_lo, threshold), model.first_crossing(pf_hi, threshold))})")

    # --- ρυθμός πτώσης: κλίση της ευθείας στους 10 τελευταίους κύκλους
    tail = live.tail(10)
    fade = 0.0
    if len(tail) >= 2:
        slope = np.polyfit(tail["Cycle"], tail["Capacity"], 1)[0]
        fade = abs(slope * 1000)

    # --- ειδοποιήσεις
    alerts = find_alerts(live["Cycle"].values, capacity, soh, rul)
    if alerts:
        level = alerts[0][0]
        banner(level, alerts[0][1], [a[2] for a in alerts])
    else:
        level = "OK"
        banner("OK", "Η μπαταρία λειτουργεί φυσιολογικά.", ["Δεν υπάρχει ενεργή ειδοποίηση."])

    if live["fault"].any():
        st.info(f"⚡ Προσομοιωμένη βλάβη από τον κύκλο {ss.fault_cycle}: η μετρημένη χωρητικότητα είναι "
                f"{FAULT_DROP} Ah χαμηλότερη. Τα δεδομένα της NASA δεν αλλάζουν.")
    if len(live) < 15:
        st.caption("Στους πρώτους κύκλους υπάρχουν λίγα δεδομένα, άρα η πρόβλεψη είναι πολύ αβέβαιη.")

    # --- κλείσιμο του βρόχου: η πρόταση του BMS περνά ξανά στο μοντέλο
    rate, amps, why = charging_advice(level, temp, initial)
    bms_curve = predict_capacity(live, rate, future, w_ridge)
    bms_rul = model.first_crossing(bms_curve, threshold)
    gain = rul_difference(bms_rul, rul)
    if soh <= eol_pct:
        effect = "Το όριο EOL έχει ήδη επιτευχθεί"
    elif gain is None:
        effect = f"RUL > {model.HORIZON} κύκλοι και με τις δύο φορτίσεις"
    else:
        effect = (f"Σε σχέση με {model.C_REF}C: <b>{gain:+d} κύκλοι ζωής</b>, "
                  f"φόρτιση ≈ {60 / rate:.0f} αντί {60 / model.C_REF:.0f} λεπτά")

    # πρώτη σειρά: SoH, χωρητικότητα, RUL, στρατηγική φόρτισης
    c1, c2, c3, c4 = st.columns(4)
    with c1, st.container(border=True, height=250):
        donut(soh, LEVEL_COLOR[level], "Υγεία μπαταρίας (SoH)", f"{soh:.1f}%", key=f"soh_{cycle}")
    with c2, st.container(border=True, height=250):
        card("Χωρητικότητα", f"{capacity[-1]:.3f}", "Ah", f"Αρχικά {initial:.3f} Ah ({capacity[-1] - initial:+.3f} Ah)")
    with c3, st.container(border=True, height=250):
        if soh <= eol_pct:
            card("Υπολειπόμενη ζωή (RUL)", "0", "κύκλοι", "Το όριο EOL έχει ήδη επιτευχθεί")
        elif rul is None:
            card("Υπολειπόμενη ζωή (RUL)", f">{model.HORIZON}", "κύκλοι", f"Πέρα από την πρόβλεψή μας<br>{pf_text}")
        else:
            card("Υπολειπόμενη ζωή (RUL)", f"~{rul}", "κύκλοι",
                 f"Εύρος 80%: {range_text(rul_min, rul_max)} κύκλοι<br>{pf_text}")
    with c4, st.container(border=True, height=250):
        card("Προτεινόμενη φόρτιση (BMS)", f"{rate:.2f}C", "", f"≈ {amps:.1f} A · {why}<br>{effect}")

    # δεύτερη σειρά: αντίσταση, θερμοκρασία, ρυθμός πτώσης
    recent = imp_b[imp_b["Cycle"] <= cycle].tail(5)
    has_imp = len(recent) > 0
    re_txt = f"{recent['Re'].mean():.0f}" if has_imp else "-"
    rct_txt = f"{recent['Rct'].mean():.0f}" if has_imp else "-"
    ohm = "mΩ" if has_imp else ""
    c1, c2, c3, c4 = st.columns(4)
    with c1, st.container(border=True, height=150):
        card("Εσωτερική αντίσταση (Re)", re_txt, ohm, "Μέσος όρος 5 τελευταίων μετρήσεων", height=150)
    with c2, st.container(border=True, height=150):
        card("Εσωτερική αντίσταση (Rct)", rct_txt, ohm, "Μέσος όρος 5 τελευταίων μετρήσεων", height=150)
    with c3, st.container(border=True, height=150):
        card("Θερμοκρασία περιβάλλοντος", f"{temp:.0f}", "°C", "Στον τρέχοντα κύκλο", height=150)
    with c4, st.container(border=True, height=150):
        card("Ρυθμός πτώσης", f"{fade:.1f}", "mAh/κύκλο", f"Κύκλος {cycle} από {last_cycle}", height=150)

    # γράφημα: μετρήσεις, προβλέψεις και εύρη
    fig = go.Figure()
    fig.add_trace(band(future, lower, upper, "rgba(244,114,48,0.18)", "Διάστημα εμπιστοσύνης 80%"))
    normal = live[~live["fault"]]
    fig.add_trace(go.Scatter(x=normal["Cycle"], y=normal["Capacity"],
                             mode="lines+markers" if len(live) < 15 else "lines",
                             name="Μετρημένη χωρητικότητα", line=dict(color=BLUE, width=2)))
    if live["fault"].any():
        # κομμάτι με τη βλάβη: κόκκινο, ξεκινά από τον τελευταίο κανονικό κύκλο ώστε η γραμμή να είναι συνεχής
        faulty = live[live["Cycle"] >= ss.fault_cycle - 1]
        fig.add_trace(go.Scatter(x=faulty["Cycle"], y=faulty["Capacity"], mode="lines+markers",
                                 name=f"Με προσομοιωμένη βλάβη (−{FAULT_DROP} Ah)",
                                 line=dict(color=RED, width=2), marker=dict(size=5)))
        fig.add_vline(x=ss.fault_cycle, line_color=RED, line_dash="dot",
                      annotation_text="βλάβη (προσομοίωση)", annotation_position="top left")
    if show_actual:
        later = df[(df["Cycle"] > cycle) & (df["Cycle"] <= cycle + model.HORIZON)]
        fig.add_trace(go.Scatter(x=later["Cycle"], y=later["Capacity"], mode="lines", name="Πραγματικές τιμές",
                                 line=dict(color="gray", width=1.5, dash="dot")))
    if show_pf:
        fig.add_trace(band(future, pf_lo, pf_hi, "rgba(106,76,226,0.12)", "Particle filter 80%"))
        fig.add_trace(go.Scatter(x=future, y=pf_curve, mode="lines", name="Particle filter",
                                 line=dict(color=PURPLE, width=2, dash="dashdot")))
    fig.add_trace(go.Scatter(x=future, y=curve, mode="lines", name=f"Πρόβλεψη ({model.C_REF}C)",
                             line=dict(color=ORANGE, width=2, dash="dash")))
    if show_bms and rate != model.C_REF:
        fig.add_trace(go.Scatter(x=future, y=bms_curve, mode="lines", name=f"Με πρόταση BMS ({rate:.2f}C)",
                                 line=dict(color=GREEN, width=2, dash="dash")))
    capacity_layout(fig)
    with st.container(border=True):
        st.markdown("**Χωρητικότητα και πρόβλεψη φθοράς**")
        # key ανά κύκλο: στην προσομοίωση το γράφημα ξανασχεδιάζεται σε κάθε κύκλο
        st.plotly_chart(fig, width="stretch", key=f"chart_{cycle}")


tab_overview, tab_whatif, tab_resistance, tab_accuracy, tab_all = st.tabs(
    ["Επισκόπηση", "Σενάριο φόρτισης (what-if)", "Αντίσταση και θερμοκρασία", "Ακρίβεια μοντέλου",
     "Όλες οι μπαταρίες"])

with tab_overview:
    st.title("🔋 Battery Aging Digital Twin")
    st.caption(f"Μπαταρία {battery} · επανάληψη ιστορικών δεδομένων της NASA")
    place = st.empty()
    if ss.playing:
        # Προσομοίωση: σχεδιάζουμε έναν κύκλο τη φορά στο ίδιο σημείο της σελίδας (place).
        # Η «Παύση» διακόπτει αυτόν τον βρόχο, γιατί το Streamlit ξανατρέχει τη σελίδα από την αρχή.
        interval = 0.5 / speed                      # δευτερόλεπτα ανά κύκλο
        for c in range(ss.pos or first_cycle, last_cycle + 1):
            t0 = time.time()
            ss.pos = c
            sim_box.markdown(f"**Κύκλος {c} / {last_cycle}**")
            with place.container():
                draw(c)
            time.sleep(max(0.0, interval - (time.time() - t0)))
        ss.playing, ss.cycle_slider = False, last_cycle   # τελείωσε: ο slider πάει στο τέλος
        st.rerun()
    else:
        with place.container():
            draw(start)

# ---------------------------------------------------------------- 5β. σενάριο φόρτισης
with tab_whatif:
    st.write(f"Τι θα γινόταν αν **από τον κύκλο {start}** (πλαϊνή μπάρα) και μετά η μπαταρία {battery} "
             "φορτιζόταν με άλλο ρυθμό; Οι μετρήσεις δεν αλλάζουν: αλλάζουμε μόνο την είσοδο του μοντέλου.")
    rate_wi = st.select_slider("Ρυθμός φόρτισης (C-rate)", options=C_RATES, key="rate_wi",
                               help=f"Στο dataset η φόρτιση είναι πάντα ≈ {model.C_REF}C.")

    live = df[df["Cycle"] <= start]
    future = np.arange(start + 1, start + 1 + model.HORIZON)
    w_ridge = get_backtest()[1][battery][0]
    base = predict_capacity(live, model.C_REF, future, w_ridge)       # όπως στο dataset
    what_if = predict_capacity(live, rate_wi, future, w_ridge)        # σενάριο
    rul_base = model.first_crossing(base, threshold)
    rul_wi = model.first_crossing(what_if, threshold)
    gain = rul_difference(rul_wi, rul_base)

    c1, c2, c3, c4 = st.columns(4)
    with c1, st.container(border=True, height=170):
        card(f"RUL με {model.C_REF}C (dataset)", rul_text(rul_base), "κύκλοι", "Κανονική πρόβλεψη", height=170)
    with c2, st.container(border=True, height=170):
        card(f"RUL με {rate_wi}C", rul_text(rul_wi), "κύκλοι", "Σενάριο", height=170)
    with c3, st.container(border=True, height=170):
        if gain is None:
            card("Διαφορά", "-", "", f"Και τα δύο πέρα από {model.HORIZON} κύκλους", height=170)
        else:
            card("Διαφορά", f"{gain:+d}", "κύκλοι", "Θετικό = μεγαλύτερη ζωή", height=170)
    with c4, st.container(border=True, height=170):
        card("Χρόνος φόρτισης (περίπου)", f"{60 / rate_wi:.0f}", "λεπτά",
             f"Στο dataset ≈ {60 / model.C_REF:.0f} λεπτά", height=170)

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=live["Cycle"], y=live["Capacity"], mode="lines", name="Μετρημένη χωρητικότητα",
                             line=dict(color=BLUE, width=2)))
    fig.add_trace(go.Scatter(x=future, y=base, mode="lines", name=f"Όπως στο dataset ({model.C_REF}C)",
                             line=dict(color=ORANGE, width=2, dash="dash")))
    fig.add_trace(go.Scatter(x=future, y=what_if, mode="lines", name=f"Σενάριο ({rate_wi}C)",
                             line=dict(color=TEAL, width=2.5)))
    capacity_layout(fig)
    with st.container(border=True):
        st.markdown("**Πρόβλεψη: φόρτιση όπως στο dataset και σενάριο**")
        st.plotly_chart(fig, width="stretch", key="whatif_chart")

    st.caption(f"Το dataset έχει μόνο ≈ {model.C_REF}C, οπότε η επίδραση του C-rate είναι **υπόθεση** από τη "
               f"βιβλιογραφία: ο ρυθμός φθοράς πολλαπλασιάζεται με (C / {model.C_REF})^{model.C_ALPHA}. "
               "Σενάριο θερμοκρασίας δεν υπάρχει: το dataset έχει μόνο 4 σταθερές θερμοκρασίες με λίγες "
               "μπαταρίες στην καθεμία, άρα δεν στηρίζει αξιόπιστη πρόβλεψη για άλλη θερμοκρασία.")

# ---------------------------------------------------------------- 5γ. αντίσταση και θερμοκρασία
with tab_resistance:
    st.write(f"Μετρήσεις της μπαταρίας {battery} σε όλη τη διάρκεια της ζωής της.")
    if imp_b.empty:
        st.info("Αυτή η μπαταρία δεν έχει έγκυρες μετρήσεις αντίστασης.")
    else:
        c1, c2 = st.columns(2)
        with c1, st.container(border=True):
            st.markdown("**Αντίσταση ηλεκτρολύτη (Re)**")
            st.plotly_chart(trend_chart(imp_b["Cycle"], imp_b["Re"].values, BLUE, "Re", "mΩ"), width="stretch", key="trend_re")
        with c2, st.container(border=True):
            st.markdown("**Αντίσταση μεταφοράς φορτίου (Rct)**")
            st.plotly_chart(trend_chart(imp_b["Cycle"], imp_b["Rct"].values, PURPLE, "Rct", "mΩ"), width="stretch", key="trend_rct")
        st.caption("Η εσωτερική αντίσταση αυξάνεται όσο γερνά η μπαταρία. Δοκιμάσαμε να τη δώσουμε ως είσοδο στο "
                   "Random Forest (καρτέλα «Ακρίβεια μοντέλου»), αλλά η πρόβλεψη χειροτέρεψε, οπότε εδώ "
                   "χρησιμοποιείται μόνο για παρακολούθηση.")
    with st.container(border=True):
        st.markdown("**Θερμοκρασία περιβάλλοντος**")
        fig = go.Figure(go.Scatter(x=df["Cycle"], y=df["ambient_temperature"], mode="lines", line=dict(color=ORANGE, width=2)))
        fig.update_layout(height=220, margin=dict(l=0, r=0, t=10, b=0), xaxis_title="Κύκλος", yaxis_title="°C")
        fig.update_yaxes(range=[df["ambient_temperature"].min() - 10, df["ambient_temperature"].max() + 10])
        st.plotly_chart(fig, width="stretch", key="temp_chart")

# ---------------------------------------------------------------- 5δ. ακρίβεια
with tab_accuracy:
    res, calib, errors = get_backtest()
    mean = errors.mean()
    improvement = (1 - mean["hybrid"] / mean["const"]) * 100
    cover = model.coverage_table(res)
    rul_bt = get_rul_backtest(eol_pct)
    st.write("Για κάθε μπαταρία εκπαιδεύουμε τα μοντέλα **μόνο στις υπόλοιπες** και τους ζητάμε να προβλέψουν "
             "από πολλά σημεία της ζωής της. Έπειτα συγκρίνουμε με τις πραγματικές μετρήσεις. Και το βάρος του "
             "Ridge και το εύρος 80% βγαίνουν **μόνο από τις υπόλοιπες μπαταρίες**, όχι από αυτή που ελέγχουμε.")

    c1, c2, c3, c4 = st.columns(4)
    with c1, st.container(border=True, height=250):
        donut(improvement, GREEN, "Βελτίωση έναντι σταθερής", key="acc_improvement")
    with c2, st.container(border=True, height=250):
        card("Σφάλμα χωρητικότητας", f"{mean['hybrid']:.3f}", "Ah",
             f"Particle filter: {mean['pf']:.3f} Ah<br>Αν μένει σταθερή: {mean['const']:.3f} Ah")
    # RUL: κρατάμε μόνο τα σημεία όπου το μοντέλο έδωσε RUL μέσα στον ορίζοντα (όχι None)
    hit = rul_bt.dropna(subset=["pred"]) if len(rul_bt) else rul_bt
    pf_hit = rul_bt.dropna(subset=["pf"]) if len(rul_bt) else rul_bt
    if len(hit):
        rul_err = (hit["pred"] - hit["true"]).abs().mean()
        inside = (hit["true"] >= hit["early"]) & (hit["true"] <= hit["late"])
        coverage = inside.mean() * 100
        pf_err = (pf_hit["pf"] - pf_hit["true"]).abs().mean() if len(pf_hit) else np.nan
        # pf_early κενό = το κάτω όριο πέφτει κάτω από το EOL αμέσως, άρα το εύρος ξεκινά από 0
        pf_inside = (pf_hit["true"] >= pf_hit["pf_early"].fillna(0)) & (pf_hit["true"] <= pf_hit["pf_late"])
        pf_cov = pf_inside.mean() * 100
        with c3, st.container(border=True, height=250):
            card("Σφάλμα RUL", f"{rul_err:.0f}", "κύκλοι",
                 f"Particle filter: {pf_err:.0f} κύκλοι (εύρος 80% σωστό στο {pf_cov:.0f}%)<br>"
                 f"{hit['battery_id'].nunique()} μπαταρίες φτάνουν στο {eol_pct}%")
        with c4, st.container(border=True, height=250):
            donut(coverage, BLUE, "Το πραγματικό RUL μέσα στο εύρος 80%", key="acc_rul_coverage")
    else:
        with c3, st.container(border=True, height=250):
            card("Σφάλμα RUL", "-", "", f"Καμία μπαταρία δεν φτάνει στο {eol_pct}%")

    names = {"hybrid": "Συνδυασμός (το μοντέλο μας)", "pf": "Particle filter", "forest": "Μόνο Random Forest",
             "forest_imp": "Random Forest + Re/Rct (πείραμα)", "const": "Σταθερή χωρητικότητα"}
    left, right = st.columns(2)
    with left, st.container(border=True):
        st.markdown("**Μέσο σφάλμα χωρητικότητας ανά μοντέλο**")
        fig = go.Figure(go.Bar(y=[names[k] for k in names], x=[mean[k] for k in names], orientation="h",
                               marker_color=[ORANGE, PURPLE, TEAL, "#9aa5b1", "gray"], text=[f"{mean[k]:.3f} Ah" for k in names],
                               textposition="outside", cliponaxis=False))
        fig.update_layout(height=300, margin=dict(l=0, r=30, t=10, b=0), xaxis_title="Ah")
        fig.update_xaxes(range=[0, mean.max() * 1.3])
        fig.update_yaxes(autorange="reversed")
        st.plotly_chart(fig, width="stretch", key="acc_bar")
    with right, st.container(border=True):
        st.markdown("**RUL: πρόβλεψη σε σχέση με την πραγματικότητα**")
        if len(hit):
            top = max(rul_bt["true"].max(), hit["pred"].max()) * 1.05
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=[0, top], y=[0, top], mode="lines", name="Τέλεια πρόβλεψη",
                                     line=dict(color="gray", dash="dash")))
            fig.add_trace(go.Scatter(x=hit["true"], y=hit["pred"], mode="markers", name="Συνδυασμός",
                                     marker=dict(color=ORANGE, size=7, opacity=0.8),
                                     text=hit["battery_id"], hovertemplate="%{text}: πραγματικό %{x}, πρόβλεψη %{y}<extra></extra>"))
            if len(pf_hit):
                fig.add_trace(go.Scatter(x=pf_hit["true"], y=pf_hit["pf"], mode="markers", name="Particle filter",
                                         marker=dict(color=PURPLE, size=6, opacity=0.6, symbol="diamond"),
                                         text=pf_hit["battery_id"],
                                         hovertemplate="%{text}: πραγματικό %{x}, πρόβλεψη %{y}<extra></extra>"))
            fig.update_layout(height=300, margin=dict(l=0, r=0, t=10, b=0), xaxis_title="Πραγματικό RUL (κύκλοι)",
                              yaxis_title="Προβλεπόμενο RUL (κύκλοι)", legend=dict(orientation="h", y=1.15))
            st.plotly_chart(fig, width="stretch", key="acc_rul_scatter")
        else:
            st.info("Διαλέξτε υψηλότερο όριο EOL στην πλαϊνή μπάρα.")
    if len(hit) and hit["battery_id"].nunique() < 4:
        st.warning(f"Μόνο {hit['battery_id'].nunique()} μπαταρία(ες) φτάνουν στο όριο {eol_pct}%, "
                   "άρα η ακρίβεια του RUL εδώ δεν είναι αξιόπιστη. Δοκιμάστε όριο 80%.")

    left, right = st.columns(2)
    with left, st.container(border=True):
        st.markdown("**Σφάλμα ανά θερμοκρασία (Ah)**")
        by_temp = model.temperature_table(res).rename(columns={"batteries": "Μπαταρίες", **names}).round(3)
        by_temp.index = [f"{t} °C" for t in by_temp.index]
        st.dataframe(by_temp, width="stretch")
        st.caption("Λίγες μπαταρίες σε κάθε θερμοκρασία: οι διαφορές ανάμεσα στις γραμμές έχουν μεγάλη αβεβαιότητα. "
                   "Στους 43 °C οι μπαταρίες έχουν μόνο 40 κύκλους, άρα το σφάλμα εκεί είναι μικρό επειδή "
                   "προβλέπουμε λίγο μπροστά.")
    with right, st.container(border=True):
        st.markdown("**Πόσο συχνά η πραγματική τιμή είναι μέσα στο εύρος 80%**")
        c1, c2 = st.columns(2)
        with c1:
            donut(cover["hybrid"], ORANGE, "Συνδυασμός", key="acc_cover_hybrid")
        with c2:
            donut(cover["pf"], PURPLE, "Particle filter", key="acc_cover_pf")
        st.caption(f"Ο στόχος είναι 80%. Το εύρος του συνδυασμού είναι εμπειρικό (από τα σφάλματα των άλλων "
                   f"μπαταριών). Το εύρος του particle filter βγαίνει από την αβεβαιότητα των παραμέτρων του "
                   f"μοντέλου. Μόνο του κάλυπτε {cover['pf_raw']:.0f}%, οπότε το μεγαλώνουμε με έναν συντελεστή "
                   f"(≈ {calib[battery][2]:.1f}x) που βγαίνει από τις άλλες μπαταρίες.")

    w_used = calib[battery][0]
    st.caption(f"Βάρος Ridge για την {battery}: {w_used:.2f} (από τις άλλες {len(calib) - 1} μπαταρίες). "
               f"Όταν το βάρος επιλέγεται τίμια (χωρίς τη μπαταρία που ελέγχουμε), ο συνδυασμός "
               f"({mean['hybrid']:.3f} Ah) δεν είναι καλύτερος από το Random Forest μόνο του ({mean['forest']:.3f} Ah). "
               f"Τα σφάλματα είναι μέσος όρος πάνω σε {len(calib)} μπαταρίες, άρα με μικρό δείγμα.")
    table = errors.rename(columns=names).round(3)
    table.index.name = "Μπαταρία"
    st.dataframe(table, width="stretch")

# ---------------------------------------------------------------- 5ε. όλες οι μπαταρίες
with tab_all:
    c1, c2 = st.columns([1, 3])
    with c1, st.container(border=True, height=250):
        donut(len(usable) / len(report) * 100, BLUE, "Χρήσιμες μπαταρίες", f"{len(usable)}/{len(report)}", key="all_usable")
    with c2:
        st.write("Η επιλεγμένη μπαταρία (μπλε) σε σύγκριση με όλες τις υπόλοιπες που χρησιμοποιήθηκαν. "
                 "Οι υπόλοιπες έχουν πολύ λίγους κύκλους ή διαφορετικό πρωτόκολλο δοκιμής.")
        with st.expander("Ποιες μπαταρίες αφαιρέθηκαν και γιατί"):
            bad = report[~report["usable"]][["κύκλοι_αρχικά", "κύκλοι_έγκυροι", "λόγος"]]
            bad.index.name = "Μπαταρία"
            st.dataframe(bad, width="stretch")

    fig = go.Figure()
    for name in usable:
        g = cycles[cycles["battery_id"] == name]
        fig.add_trace(go.Scatter(
            x=g["Cycle"], y=g["Capacity"] / report.loc[name, "αρχική_χωρητικότητα"] * 100, name=name,
            mode="lines", line=dict(color=BLUE if name == battery else "rgba(150,150,150,0.5)",
                                    width=3 if name == battery else 1),
            showlegend=name == battery))
    fig.update_layout(height=380, margin=dict(l=0, r=0, t=10, b=0), hovermode="closest",
                      xaxis_title="Κύκλος", yaxis_title="SoH (%)")
    st.plotly_chart(fig, width="stretch", key="all_batteries")
