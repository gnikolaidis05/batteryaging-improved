"""Battery Aging Digital Twin - Streamlit εφαρμογή.

Εκτέλεση:  streamlit run batteryagingapp.py
"""

import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import model
from config import START_CYCLE, FAULT_DROP, EOL_OPTIONS, EOL_DEFAULT, SIM_MAX_CYCLES
from data import load_data
from twin import Twin, TwinLink, assess, charging_advice

st.set_page_config(page_title="Battery Aging Digital Twin", page_icon="🔋", layout="wide")

BLUE, ORANGE, RED, GREEN, AMBER, TEAL = "#257de0", "#f47230", "#dc3c3d", "#0aac23", "#f5a623", "#00b894"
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
/* Λογότυπο: λευκό φόντο, ώστε να διαβάζεται και στο σκούρο θέμα */
[data-testid="stSidebar"] [data-testid="stImage"] img { background: #fff; border-radius: 10px; padding: 6px 10px; }
.card { display: flex; flex-direction: column; justify-content: center; height: var(--h, 200px); }
.card .lab { opacity: 0.7; font-size: 0.9rem; }
.card .val { font-size: 2.1rem; font-weight: 700; line-height: 1.2; }
.card .val small { font-size: 1rem; font-weight: 500; opacity: 0.7; }
.card .note { opacity: 0.7; font-size: 0.85rem; }
</style>
""", unsafe_allow_html=True)


# ---------------------------------------------------------------- δεδομένα (με cache)
@st.cache_data(show_spinner="Φόρτωση δεδομένων...")
def get_data():
    return load_data(DATA_FILE)


@st.cache_data(show_spinner="Έλεγχος του μοντέλου σε όλες τις μπαταρίες...")
def get_backtest():
    cycles, report, _ = get_data()
    res = model.backtest(cycles, report)
    return res, model.error_table(res), model.interval_width(res)


@st.cache_data(show_spinner="Έλεγχος της πρόβλεψης RUL...")
def get_rul_backtest(eol_pct):
    cycles, report, _ = get_data()
    return model.rul_backtest(cycles, report, eol_pct, get_backtest()[2])


@st.cache_resource
def get_forest(battery):
    cycles, report, _ = get_data()
    initial = report.loc[report["usable"], "αρχική_χωρητικότητα"]
    return model.fit_forest(cycles, initial, exclude=battery)


if not DATA_FILE.exists():
    st.error(f"Δεν βρέθηκε το αρχείο δεδομένων: {DATA_FILE}. Βάλτε το metadata.csv στον ίδιο φάκελο με την εφαρμογή.")
    st.stop()

cycles, report, impedance = get_data()
usable = report.index[report["usable"]].tolist()
all_batteries = report.index.tolist()      # και οι μπαταρίες που αποκλείστηκαν, για να δούμε την προσομοίωσή τους


# ---------------------------------------------------------------- βοηθητικές συναρτήσεις
def banner(level, title, details):
    color = LEVEL_COLOR[level]
    more = "<br>".join(details)
    st.markdown(f'<div class="banner" style="--c:{color}"><div class="lvl" style="color:{color}">● {level}</div>'
                f'<div class="ttl">{title}</div><div class="det">{more}</div></div>', unsafe_allow_html=True)


def card(label, value, unit="", note="", height=200):
    st.markdown(f'<div class="card" style="--h:{height - 50}px"><div class="lab">{label}</div>'
                f'<div class="val">{value}<small> {unit}</small></div><div class="note">{note}</div></div>',
                unsafe_allow_html=True)


def donut(percent, color, label, center=None):
    """Κυκλικό γράφημα (donut) με το ποσοστό στο κέντρο."""
    percent = float(np.clip(percent, 0, 100))
    fig = go.Figure(go.Pie(values=[percent, 100 - percent], hole=0.75, sort=False, direction="clockwise",
                           marker=dict(colors=[color, GRAY]), textinfo="none", hoverinfo="skip", showlegend=False))
    fig.add_annotation(text=f"<b>{center or f'{percent:.0f}%'}</b>", showarrow=False, font=dict(size=28))
    fig.update_layout(height=170, margin=dict(l=0, r=0, t=5, b=5))
    st.markdown(f"**{label}**")
    st.plotly_chart(fig, width="stretch")


def trend_chart(x, y, color, label, unit):
    """Μετρήσεις ως τελείες και καμπύλη τάσης (κινητή διάμεσος)."""
    trend = pd.Series(y).rolling(31, center=True, min_periods=7).median().rolling(9, center=True, min_periods=1).mean()
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=x, y=y, mode="markers", name="Μετρήσεις", marker=dict(color=color, size=5, opacity=0.35)))
    fig.add_trace(go.Scatter(x=x, y=trend, mode="lines", name="Τάση", line=dict(color=color, width=2.5)))
    fig.update_layout(height=300, margin=dict(l=0, r=0, t=10, b=0), xaxis_title="Κύκλος",
                      yaxis_title=f"{label} ({unit})", legend=dict(orientation="h", y=1.1))
    return fig


def show_alerts(state):
    """Banner με τις ενεργές ειδοποιήσεις."""
    if state["alerts"]:
        banner(state["level"], state["alerts"][0][1], [a[2] for a in state["alerts"]])
    else:
        banner("OK", "Η μπαταρία λειτουργεί φυσιολογικά.", ["Δεν υπάρχει ενεργή ειδοποίηση."])


def rul_card(state):
    if state["soh"] <= eol_pct:
        card("Υπολειπόμενη ζωή (RUL)", "0", "κύκλοι", "Το όριο EOL έχει ήδη επιτευχθεί")
    elif state["rul"] is None:
        card("Υπολειπόμενη ζωή (RUL)", f">{model.HORIZON}", "κύκλοι", "Πέρα από την πρόβλεψή μας")
    else:
        card("Υπολειπόμενη ζωή (RUL)", f"~{state['rul']}", "κύκλοι",
             f"Εύρος 80%: {state['rul_min'] or '<1'} έως {state['rul_max'] or '>' + str(model.HORIZON)} κύκλοι")


def add_band(fig, state):
    """Το διάστημα εμπιστοσύνης. Μπαίνει πρώτο, ώστε να μένει πίσω από τις καμπύλες."""
    future = state["future"]
    fig.add_trace(go.Scatter(x=np.r_[future, future[::-1]], y=np.r_[state["upper"], state["lower"][::-1]], fill="toself",
                             fillcolor="rgba(244,114,48,0.18)", line=dict(width=0),
                             name="Διάστημα εμπιστοσύνης 80%", hoverinfo="skip"))


def finish_forecast(fig, state):
    """Η καμπύλη πρόβλεψης, το όριο EOL και η μορφή του γραφήματος."""
    fig.add_trace(go.Scatter(x=state["future"], y=state["curve"], mode="lines", name="Πρόβλεψη",
                             line=dict(color=ORANGE, width=2, dash="dash")))
    fig.add_hline(y=state["threshold"], line_color=RED, line_dash="dot",
                  annotation_text=f"Τέλος ζωής ({eol_pct}%)", annotation_position="bottom left")
    fig.update_layout(height=400, margin=dict(l=0, r=0, t=10, b=0), hovermode="x unified",
                      xaxis_title="Κύκλος", yaxis_title="Χωρητικότητα (Ah)", legend=dict(orientation="h", y=1.1))


# ---------------------------------------------------------------- ζωντανή σύνδεση με την προσομοιωμένη μπαταρία
@st.cache_resource(show_spinner="Σύνδεση του twin...")
def get_link():
    """Ένα twin για όλη την εφαρμογή. Εκπαιδεύεται σε όλες τις χρήσιμες μπαταρίες της NASA."""
    return TwinLink(Twin(get_forest(None), get_backtest()[2])).start()


@st.cache_resource
def battery_processes():
    """Οι διεργασίες που ξεκίνησε η εφαρμογή. Κρατιούνται εδώ ώστε να μην κλείσουν με το κλείσιμο της σελίδας."""
    return []


def start_battery():
    """Ξεκινά την μπαταρία ως ξεχωριστή διεργασία. Το stdin=PIPE μένει ανοιχτό όσο ζει η εφαρμογή: όταν αυτή
    κλείσει, με όποιον τρόπο κι αν κλείσει, η μπαταρία το βλέπει και τερματίζει κι αυτή."""
    battery_processes().append(subprocess.Popen(
        [sys.executable, str(Path(__file__).parent / "physical_battery.py"), "--child"], stdin=subprocess.PIPE))


def send_control(link, action):
    try:
        link.control(action)
    except OSError:
        st.toast("Η μπαταρία δεν απαντά.")


@st.fragment(run_every=1.0)
def live_view(link):
    """Ανανεώνεται κάθε δευτερόλεπτο. Μόνο δείχνει: μετρήσεις και εντολές τις χειρίζεται το TwinLink."""
    snap = link.snapshot()
    if not snap["connected"]:
        st.warning("Η προσομοιωμένη μπαταρία δεν είναι συνδεδεμένη.")
        st.button("🔌 Σύνδεση μπαταρίας", on_click=start_battery, type="primary")
        st.caption("Ξεκινά το physical_battery.py ως ξεχωριστό πρόγραμμα. Μπορείτε να το τρέξετε και μόνοι σας, σε "
                   "δεύτερο τερματικό, για να βλέπετε εκεί τις εντολές που λαμβάνει: `python physical_battery.py`")
        return

    c1, c2, c3, c4 = st.columns(4)
    c1.button("▶ Έναρξη", on_click=send_control, args=(link, "start"), disabled=snap["running"], type="primary", width="stretch")
    c2.button("⏸ Παύση", on_click=send_control, args=(link, "pause"), disabled=not snap["running"], width="stretch")
    c3.button("⚡ Βλάβη κυψέλης", on_click=send_control, args=(link, "fault"), width="stretch",
              help=f"Η μπαταρία χάνει μόνιμα {FAULT_DROP} Ah. Το twin δεν ειδοποιείται: πρέπει να το καταλάβει από τις μετρήσεις.")
    c4.button("↺ Νέα μπαταρία", on_click=send_control, args=(link, "reset"), width="stretch")

    state = snap["state"]
    if state is None:
        st.info("Συνδέθηκε. Πατήστε Έναρξη: το twin ξεκινά μετά τους 3 πρώτους κύκλους." if not snap["running"]
                else "Αναμονή για τους 3 πρώτους κύκλους...")
        return

    show_alerts(state)
    c1, c2, c3, c4 = st.columns(4)
    with c1, st.container(border=True, height=250):
        donut(state["soh"], LEVEL_COLOR[state["level"]], "Υγεία μπαταρίας (SoH)", f"{state['soh']:.1f}%")
    with c2, st.container(border=True, height=250):
        card("Χωρητικότητα", f"{state['capacity']:.3f}", "Ah", f"Αρχικά {state['initial']:.3f} Ah · κύκλος {state['cycle']}")
    with c3, st.container(border=True, height=250):
        rul_card(state)
    with c4, st.container(border=True, height=250):
        applied = snap["measurements"][-1]["c_rate"]
        card("Ρυθμός φόρτισης", f"{applied:.2f}C", "", "Όπως τον αναφέρει η μπαταρία" if applied == snap["rate"]
             else f"Εντολή {snap['rate']:.2f}C, αναμονή για τον επόμενο κύκλο")

    x = [m["cycle"] for m in snap["measurements"]]
    fig = go.Figure()
    add_band(fig, state)
    fig.add_trace(go.Scatter(x=x, y=[m["capacity"] for m in snap["measurements"]], mode="lines",
                             name="Μετρήσεις από την μπαταρία", line=dict(color=BLUE, width=2)))
    finish_forecast(fig, state)
    for e in snap["events"]:
        fig.add_vline(x=e["cycle"], line_color=LEVEL_COLOR[e["level"]], line_width=1.5,
                      annotation_text=f"{e['to']:.2f}C", annotation_position="top right")
    with st.container(border=True):
        st.markdown("**Χωρητικότητα, πρόβλεψη και εντολές του twin**")
        st.plotly_chart(fig, width="stretch", key="live_capacity")

    fig = go.Figure(go.Scatter(x=x, y=[m["c_rate"] for m in snap["measurements"]], mode="lines",
                               line=dict(color=TEAL, width=2.5, shape="hv")))
    fig.update_layout(height=200, margin=dict(l=0, r=0, t=10, b=0), xaxis_title="Κύκλος", yaxis_title="C-rate")
    fig.update_yaxes(range=[0, 0.85])
    with st.container(border=True):
        st.markdown("**Ρυθμός φόρτισης που εφάρμοσε η μπαταρία**")
        st.plotly_chart(fig, width="stretch", key="live_rate")

    st.markdown("**Εντολές που έστειλε το twin**")
    if snap["events"]:
        st.dataframe(pd.DataFrame([{"Κύκλος": e["cycle"], "Επίπεδο": e["level"], "Από": f"{e['from']:.2f}C",
                                    "Σε": f"{e['to']:.2f}C", "Αιτία": e["why"]} for e in snap["events"]]),
                     hide_index=True, width="stretch")
    else:
        st.caption("Καμία ακόμα. Το twin στέλνει εντολή όταν βγάλει WARNING ή CRITICAL.")
    st.caption("Η πρόβλεψη RUL υποθέτει φόρτιση όπως στο dataset (≈ 0.75C). Μετά από εντολή για πιο αργή φόρτιση "
               "είναι συντηρητική. Το πόσο ωφελεί η αργή φόρτιση είναι υπόθεση της προσομοίωσης, όχι εύρημα.")


# ---------------------------------------------------------------- πλαϊνή μπάρα
st.sidebar.image(str(Path(__file__).parent / "assets" / "logo.png"), width="stretch")
source = st.sidebar.radio("Πηγή δεδομένων", ["Ιστορικά δεδομένα NASA", "Ζωντανή μπαταρία (προσομοίωση)"])
if source.startswith("Ζωντανή"):
    eol_pct = st.sidebar.select_slider("Όριο τέλους ζωής (% της αρχικής χωρητικότητας)",
                                       options=EOL_OPTIONS, value=EOL_DEFAULT, key="live_eol")
    st.sidebar.caption("Η μπαταρία είναι ξεχωριστό πρόγραμμα (physical_battery.py). Στέλνει μετρήσεις στο twin και "
                       f"δέχεται εντολές φόρτισης. Σταματά στους {SIM_MAX_CYCLES} κύκλους.")
    st.title("🔋 Battery Aging Digital Twin")
    st.caption("Ζωντανή αμφίδρομη σύνδεση με προσομοιωμένη μπαταρία")
    link = get_link()
    link.set_eol(eol_pct)
    live_view(link)
    st.stop()

st.sidebar.subheader("Μπαταρία")
# Λίστα με κλικ (όχι selectbox, γιατί εκεί ο χρήστης μπορεί να πληκτρολογεί)
with st.sidebar.container(height=190, border=True):
    battery = st.radio("Μπαταρία", all_batteries, label_visibility="collapsed",
                       format_func=lambda b: b if report.loc[b, "usable"] else f"{b} (αποκλείστηκε)")
st.sidebar.caption("Οι μπαταρίες «αποκλείστηκε» έχουν πολύ λίγους κύκλους ή ασυνήθιστη αρχική χωρητικότητα. "
                   "Δεν χρησιμοποιούνται ποτέ στην εκπαίδευση του μοντέλου.")
eol_pct = st.sidebar.select_slider("Όριο τέλους ζωής (% της αρχικής χωρητικότητας)",
                                   options=EOL_OPTIONS, value=EOL_DEFAULT)

raw = cycles[cycles["battery_id"] == battery].reset_index(drop=True)   # τα δεδομένα της NASA
imp_b = impedance[impedance["battery_id"] == battery].sort_values("Cycle")
first_cycle, last_cycle = int(raw["Cycle"].min()), int(raw["Cycle"].max())
initial = float(report.loc[battery, "αναφορά"])   # αρχική χωρητικότητα (ονομαστική για όσες αποκλείστηκαν)
threshold = initial * eol_pct / 100

# --- κατάσταση της προσομοίωσης (μένει ανάμεσα στα reruns του Streamlit) ---
ss = st.session_state
ss.setdefault("playing", False)   # τρέχει η προσομοίωση;
ss.setdefault("pos", None)        # τελευταίος κύκλος που σχεδιάστηκε
ss.setdefault("fault_cycle", None)  # κύκλος της προσομοιωμένης βλάβης (None = χωρίς βλάβη)
if ss.get("battery_prev") != battery:          # άλλαξε μπαταρία: ξεκινάμε από την αρχή
    ss.battery_prev, ss.playing, ss.pos = battery, False, None
    ss.fault_cycle = None
    ss.pop("cycle_slider", None)
if "cycle_slider" not in ss:
    ss.cycle_slider = int(np.clip(START_CYCLE, first_cycle, last_cycle))


def apply_fault(data, fault_cycle):
    """Προσομοιωμένη βλάβη κυψέλης: από τον κύκλο fault_cycle και μετά η χωρητικότητα είναι FAULT_DROP
    χαμηλότερη. Δουλεύουμε σε ΑΝΤΙΓΡΑΦΟ, τα δεδομένα της NASA δεν αλλάζουν."""
    data = data.copy()
    data["fault"] = False
    if fault_cycle is not None:
        affected = data["Cycle"] >= fault_cycle
        data.loc[affected, "Capacity"] -= FAULT_DROP
        data.loc[affected, "fault"] = True
    return data


# df: ό,τι «μετρά» το digital twin, δηλαδή τα δεδομένα μαζί με την προσομοιωμένη βλάβη (αν υπάρχει)
df = apply_fault(raw, ss.fault_cycle)


def on_fault():
    """Βάζει βλάβη στον τρέχοντα κύκλο, ή την αφαιρεί αν υπάρχει ήδη."""
    if ss.fault_cycle is not None:
        ss.fault_cycle = None
    else:
        ss.fault_cycle = ss.pos if ss.playing and ss.pos is not None else ss.cycle_slider


def on_reset():
    """Σταματά την προσομοίωση, αφαιρεί τη βλάβη και γυρνά τον slider στον αρχικό κύκλο."""
    ss.playing, ss.pos, ss.fault_cycle = False, None, None
    ss.cycle_slider = int(np.clip(START_CYCLE, first_cycle, last_cycle))


def on_play():
    ss.pos = ss.cycle_slider      # ξεκινά από τον κύκλο που δείχνει ο slider
    ss.playing = True


def on_pause():
    ss.playing = False
    if ss.pos is not None:
        ss.cycle_slider = ss.pos  # ο slider μένει εκεί που σταμάτησε η προσομοίωση

st.sidebar.subheader("Προσομοίωση")
sim_box = st.sidebar.empty()   # εδώ φαίνεται ο slider, ή ο τρέχων κύκλος όσο παίζει η προσομοίωση
if ss.playing:
    sim_box.markdown(f"**Κύκλος {ss.pos or first_cycle} / {last_cycle}**")
else:
    start = sim_box.slider("Κύκλος", first_cycle, last_cycle, key="cycle_slider")
speed = st.sidebar.slider("Ταχύτητα", 0.25, 2.0, 1.0, 0.05, format="%.2fx",
                          help="1.00x = 2 κύκλοι το δευτερόλεπτο")
col_play, col_pause = st.sidebar.columns(2)
col_play.button("▶ Έναρξη", on_click=on_play, disabled=ss.playing, type="primary", width="stretch")
col_pause.button("⏸ Παύση", on_click=on_pause, disabled=not ss.playing, width="stretch")
st.sidebar.button("↺ Επαναφορά", on_click=on_reset, width="stretch",
                  help="Σταματά την προσομοίωση, αφαιρεί τη βλάβη και επαναφέρει τον slider στον αρχικό κύκλο.")
if ss.fault_cycle is None:
    st.sidebar.button("⚡ Προσομοίωση βλάβης", on_click=on_fault, width="stretch",
                      help=f"Απότομη πτώση χωρητικότητας {FAULT_DROP} Ah στον τρέχοντα κύκλο, σαν να χάλασε μια "
                           "κυψέλη. Τα δεδομένα δεν αλλάζουν: η βλάβη υπάρχει μόνο στην προσομοίωση.")
else:
    st.sidebar.button(f"✕ Αφαίρεση βλάβης (κύκλος {ss.fault_cycle})", on_click=on_fault, width="stretch")
show_actual = st.sidebar.toggle("Εμφάνιση των πραγματικών τιμών", value=False,
                                help="Δείχνει τι έγινε τελικά, για να κρίνουμε την πρόβλεψη.")
st.sidebar.caption("Θέμα (φωτεινό/σκούρο): μενού ⋮ πάνω δεξιά → Settings.")


# ---------------------------------------------------------------- επισκόπηση
def draw(cycle):
    """Σχεδιάζει όλη την επισκόπηση για τον κύκλο `cycle`."""
    live = df[df["Cycle"] <= cycle]
    capacity = live["Capacity"].values
    temp = float(live["ambient_temperature"].iloc[-1])
    state = assess(live["Cycle"].values, capacity, temp, initial, eol_pct, get_forest(battery), get_backtest()[2], now=cycle)
    soh, level = state["soh"], state["level"]
    tail = live.tail(10)
    fade = abs(np.polyfit(tail["Cycle"], tail["Capacity"], 1)[0] * 1000) if len(tail) >= 2 else 0.0

    show_alerts(state)

    if not report.loc[battery, "usable"]:
        st.warning(f"Η μπαταρία {battery} αποκλείστηκε από τον καθαρισμό ({report.loc[battery, 'λόγος']}). "
                   f"Το SoH υπολογίζεται με την ονομαστική χωρητικότητα ({initial:.1f} Ah) και οι προβλέψεις "
                   "δεν είναι αξιόπιστες: το μοντέλο δεν έχει εκπαιδευτεί σε τέτοιες μπαταρίες.")
    if live["fault"].any():
        st.info(f"⚡ Προσομοιωμένη βλάβη από τον κύκλο {ss.fault_cycle}: η χωρητικότητα είναι {FAULT_DROP} Ah "
                "χαμηλότερη. Τα δεδομένα της NASA δεν αλλάζουν.")
    if len(live) < 15:
        st.caption("Στους πρώτους κύκλους υπάρχουν λίγα δεδομένα, άρα η πρόβλεψη είναι πολύ αβέβαιη.")

    # πρώτη σειρά: SoH, χωρητικότητα, RUL, στρατηγική φόρτισης
    c1, c2, c3, c4 = st.columns(4)
    with c1, st.container(border=True, height=250):
        donut(soh, LEVEL_COLOR[level], "Υγεία μπαταρίας (SoH)", f"{soh:.1f}%")
    with c2, st.container(border=True, height=250):
        card("Χωρητικότητα", f"{capacity[-1]:.3f}", "Ah", f"Αρχικά {initial:.3f} Ah ({capacity[-1] - initial:+.3f} Ah)")
    with c3, st.container(border=True, height=250):
        rul_card(state)
    with c4, st.container(border=True, height=250):
        rate, amps, why = charging_advice(level, temp, initial)
        card("Προτεινόμενη φόρτιση (BMS)", f"{rate:.2f}C", "", f"≈ {amps:.1f} A · {why}")

    # δεύτερη σειρά: αντίσταση, θερμοκρασία, ρυθμός πτώσης
    recent = imp_b[imp_b["Cycle"] <= cycle].tail(5)
    re_txt = f"{recent['Re'].mean():.0f}" if len(recent) else "-"
    rct_txt = f"{recent['Rct'].mean():.0f}" if len(recent) else "-"
    c1, c2, c3, c4 = st.columns(4)
    with c1, st.container(border=True, height=150):
        card("Εσωτερική αντίσταση (Re)", re_txt, "mΩ" if len(recent) else "", "Μέσος όρος 5 τελευταίων μετρήσεων", height=150)
    with c2, st.container(border=True, height=150):
        card("Εσωτερική αντίσταση (Rct)", rct_txt, "mΩ" if len(recent) else "", "Μέσος όρος 5 τελευταίων μετρήσεων", height=150)
    with c3, st.container(border=True, height=150):
        card("Θερμοκρασία περιβάλλοντος", f"{temp:.0f}", "°C", "Στον τρέχοντα κύκλο", height=150)
    with c4, st.container(border=True, height=150):
        card("Ρυθμός πτώσης", f"{fade:.1f}", "mAh/κύκλο", f"Κύκλος {cycle} από {last_cycle}", height=150)

    fig = go.Figure()
    add_band(fig, state)
    normal = live[~live["fault"]]
    fig.add_trace(go.Scatter(x=normal["Cycle"], y=normal["Capacity"], mode="lines+markers" if len(live) < 15 else "lines",
                             name="Μετρημένη χωρητικότητα", line=dict(color=BLUE, width=2)))
    if live["fault"].any():   # το κομμάτι με τη βλάβη σε κόκκινο, ξεκινά από τον τελευταίο κανονικό κύκλο
        faulty = live[live["Cycle"] >= ss.fault_cycle - 1]
        fig.add_trace(go.Scatter(x=faulty["Cycle"], y=faulty["Capacity"], mode="lines",
                                 name=f"Με προσομοιωμένη βλάβη (−{FAULT_DROP} Ah)", line=dict(color=RED, width=2)))
    if show_actual:
        later = df[(df["Cycle"] > cycle) & (df["Cycle"] <= cycle + model.HORIZON)]
        fig.add_trace(go.Scatter(x=later["Cycle"], y=later["Capacity"], mode="lines", name="Πραγματικές τιμές",
                                 line=dict(color="gray", width=1.5, dash="dot")))
    finish_forecast(fig, state)
    with st.container(border=True):
        st.markdown("**Χωρητικότητα και πρόβλεψη φθοράς**")
        st.plotly_chart(fig, width="stretch", key=f"chart_{cycle}")


tab1, tab2, tab3, tab4 = st.tabs(["Επισκόπηση", "Αντίσταση και θερμοκρασία", "Ακρίβεια μοντέλου", "Όλες οι μπαταρίες"])

with tab1:
    st.title("🔋 Battery Aging Digital Twin")
    st.caption(f"Μπαταρία {battery} · επανάληψη ιστορικών δεδομένων της NASA")
    place = st.empty()
    if ss.playing:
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

with tab2:
    st.write(f"Μετρήσεις της μπαταρίας {battery} σε όλη τη διάρκεια της ζωής της.")
    if imp_b.empty:
        st.info("Αυτή η μπαταρία δεν έχει έγκυρες μετρήσεις αντίστασης.")
    else:
        c1, c2 = st.columns(2)
        with c1, st.container(border=True):
            st.markdown("**Αντίσταση ηλεκτρολύτη (Re)**")
            st.plotly_chart(trend_chart(imp_b["Cycle"], imp_b["Re"].values, BLUE, "Re", "mΩ"), width="stretch")
        with c2, st.container(border=True):
            st.markdown("**Αντίσταση μεταφοράς φορτίου (Rct)**")
            st.plotly_chart(trend_chart(imp_b["Cycle"], imp_b["Rct"].values, "#6a4ce2", "Rct", "mΩ"), width="stretch")
        st.caption("Η εσωτερική αντίσταση αυξάνεται όσο γερνά η μπαταρία. Εμφανίζεται για παρακολούθηση, "
                   "δεν χρησιμοποιείται από το μοντέλο πρόβλεψης.")
    with st.container(border=True):
        st.markdown("**Θερμοκρασία περιβάλλοντος**")
        fig = go.Figure(go.Scatter(x=df["Cycle"], y=df["ambient_temperature"], mode="lines", line=dict(color=ORANGE, width=2)))
        fig.update_layout(height=220, margin=dict(l=0, r=0, t=10, b=0), xaxis_title="Κύκλος", yaxis_title="°C")
        fig.update_yaxes(range=[df["ambient_temperature"].min() - 10, df["ambient_temperature"].max() + 10])
        st.plotly_chart(fig, width="stretch")

with tab3:
    res, errors, _ = get_backtest()
    mean = errors.mean()
    improvement = (1 - mean["forest"] / mean["const"]) * 100
    rul_bt = get_rul_backtest(eol_pct)
    st.write("Για κάθε χρήσιμη μπαταρία εκπαιδεύουμε το μοντέλο **μόνο στις υπόλοιπες** και του ζητάμε να προβλέψει "
             "από πολλά σημεία της ζωής της. Έπειτα συγκρίνουμε με τις πραγματικές μετρήσεις.")

    c1, c2, c3, c4 = st.columns(4)
    with c1, st.container(border=True, height=250):
        donut(improvement, GREEN, "Βελτίωση έναντι σταθερής")
    with c2, st.container(border=True, height=250):
        card("Σφάλμα χωρητικότητας", f"{mean['forest']:.3f}", "Ah", f"Αν μένει σταθερή: {mean['const']:.3f} Ah")
    if len(rul_bt):
        rul_err = (rul_bt["pred"] - rul_bt["true"]).abs().mean()
        coverage = ((rul_bt["true"] >= rul_bt["early"]) & (rul_bt["true"] <= rul_bt["late"])).mean() * 100
        with c3, st.container(border=True, height=250):
            card("Σφάλμα RUL", f"{rul_err:.0f}", "κύκλοι", f"{rul_bt['battery_id'].nunique()} μπαταρίες φτάνουν στο {eol_pct}%")
        with c4, st.container(border=True, height=250):
            donut(coverage, BLUE, "Το πραγματικό RUL μέσα στο εύρος 80%")
    else:
        with c3, st.container(border=True, height=250):
            card("Σφάλμα RUL", "-", "", f"Καμία μπαταρία δεν φτάνει στο {eol_pct}%")

    names = {"forest": "Random Forest (το μοντέλο μας)", "const": "Σταθερή χωρητικότητα"}
    left, right = st.columns(2)
    with left, st.container(border=True):
        st.markdown("**Μέσο σφάλμα χωρητικότητας ανά μοντέλο**")
        fig = go.Figure(go.Bar(y=[names[k] for k in names], x=[mean[k] for k in names], orientation="h",
                               marker_color=[ORANGE, "gray"], text=[f"{mean[k]:.3f} Ah" for k in names],
                               textposition="outside", cliponaxis=False))
        fig.update_layout(height=300, margin=dict(l=0, r=30, t=10, b=0), xaxis_title="Ah")
        fig.update_xaxes(range=[0, mean.max() * 1.3])
        fig.update_yaxes(autorange="reversed")
        st.plotly_chart(fig, width="stretch")
    with right, st.container(border=True):
        st.markdown("**RUL: πρόβλεψη σε σχέση με την πραγματικότητα**")
        if len(rul_bt):
            top = max(rul_bt["true"].max(), rul_bt["pred"].max()) * 1.05
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=[0, top], y=[0, top], mode="lines", name="Τέλεια πρόβλεψη",
                                     line=dict(color="gray", dash="dash")))
            fig.add_trace(go.Scatter(x=rul_bt["true"], y=rul_bt["pred"], mode="markers", name="Προβλέψεις",
                                     marker=dict(color=ORANGE, size=7, opacity=0.8),
                                     text=rul_bt["battery_id"], hovertemplate="%{text}: πραγματικό %{x}, πρόβλεψη %{y}<extra></extra>"))
            fig.update_layout(height=300, margin=dict(l=0, r=0, t=10, b=0), xaxis_title="Πραγματικό RUL (κύκλοι)",
                              yaxis_title="Προβλεπόμενο RUL (κύκλοι)", legend=dict(orientation="h", y=1.15))
            st.plotly_chart(fig, width="stretch")
        else:
            st.info("Διαλέξτε υψηλότερο όριο EOL στην πλαϊνή μπάρα.")
    if len(rul_bt) and rul_bt["battery_id"].nunique() < 4:
        st.warning(f"Μόνο {rul_bt['battery_id'].nunique()} μπαταρία(ες) φτάνουν στο όριο {eol_pct}%, "
                   "άρα η ακρίβεια του RUL εδώ δεν είναι αξιόπιστη. Δοκιμάστε όριο 80%.")
    st.caption("Τα σφάλματα είναι μέσος όρος πάνω σε 16 μπαταρίες, άρα με μικρό δείγμα.")
    table = errors.rename(columns=names).round(3)
    table.index.name = "Μπαταρία"
    st.dataframe(table, width="stretch")

with tab4:
    c1, c2 = st.columns([1, 3])
    with c1, st.container(border=True, height=250):
        donut(len(usable) / len(report) * 100, BLUE, "Χρήσιμες μπαταρίες", f"{len(usable)}/{len(report)}")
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
    st.plotly_chart(fig, width="stretch")
