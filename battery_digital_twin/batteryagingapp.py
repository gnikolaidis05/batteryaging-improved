"""Battery Aging Digital Twin - Streamlit εφαρμογή.

Εκτέλεση:  streamlit run batteryagingapp.py
"""

import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import model
from config import (DAYS_PER_CYCLE, EOL_DEFAULT, EOL_OPTIONS, SIM_CYCLE_SECONDS, SIM_FAULT_DROP, SIM_MAX_CYCLES,
                    SIM_SECONDS_RANGE)
from data import load_data
from twin import Twin, TwinLink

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
    res = model.backtest(*get_data())
    return model.error_table(res), model.interval_width(res)


@st.cache_data(show_spinner="Έλεγχος της πρόβλεψης RUL...")
def get_rul_backtest(eol_pct):
    return model.rul_backtest(*get_data(), eol_pct, get_backtest()[1])


if not DATA_FILE.exists():
    st.error(f"Δεν βρέθηκε το αρχείο δεδομένων: {DATA_FILE}. Βάλτε το metadata.csv στον ίδιο φάκελο με την εφαρμογή.")
    st.stop()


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
    return TwinLink(Twin(model.fit_forest(*get_data()), get_backtest()[1])).start()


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


def time_view(link):
    """Ο τρέχων κύκλος και η ημέρα χρήσης στην οποία αντιστοιχεί. Μόνο ένδειξη: δεν επηρεάζει την πρόβλεψη."""
    measurements = link.snapshot()["measurements"]
    cycle = measurements[-1]["cycle"] if measurements else 0
    with st.container(border=True):
        c1, c2 = st.columns(2)
        c1.metric("Κύκλος", cycle)
        c2.metric("Ημέρα", f"{cycle * DAYS_PER_CYCLE:.0f}")
        st.caption(f"Υπόθεση: 1 κύκλος = {DAYS_PER_CYCLE:g} ημέρα χρήσης")


def live_view(link):
    """Ανανεώνεται μόνη της (δες στο τέλος του αρχείου). Μόνο δείχνει: μετρήσεις και εντολές τις χειρίζεται το TwinLink."""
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
              help=f"Η μπαταρία χάνει μόνιμα {SIM_FAULT_DROP} Ah. Το twin δεν ειδοποιείται: πρέπει να το καταλάβει από τις μετρήσεις.")
    c4.button("↺ Νέα μπαταρία", on_click=send_control, args=(link, "reset"), width="stretch")

    state = snap["state"]
    if state is None:
        with st.container(border=True):
            card("Αρχική χωρητικότητα", f"{snap['initial']:.3f}", "Ah", "Όπως τη δηλώνει η μπαταρία", height=150)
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


# ---------------------------------------------------------------- ακρίβεια μοντέλου
def accuracy_view():
    """Έλεγχος του μοντέλου στις πραγματικές μπαταρίες της NASA."""
    errors = get_backtest()[0]
    mean = errors.mean()
    improvement = (1 - mean["forest"] / mean["const"]) * 100
    rul_all = get_rul_backtest(eol_pct)
    rul_bt = rul_all.dropna(subset=["pred"]) if len(rul_all) else rul_all   # όπου το μοντέλο έδωσε αριθμό
    st.write("Για κάθε μπαταρία της NASA εκπαιδεύουμε το μοντέλο **μόνο στις υπόλοιπες** και του ζητάμε να προβλέψει "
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
            card("Σφάλμα RUL", f"{rul_err:.0f}", "κύκλοι", f"Μετρήθηκε σε {rul_bt['battery_id'].nunique()} μπαταρίες, όριο {eol_pct}%")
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
        st.warning(f"Το σφάλμα RUL στο όριο {eol_pct}% μετρήθηκε μόνο σε {rul_bt['battery_id'].nunique()} μπαταρία(ες), "
                   "άρα η ακρίβεια του RUL εδώ δεν είναι αξιόπιστη. Δοκιμάστε όριο 80%.")
    if len(rul_bt) < len(rul_all):
        st.caption(f"Το σφάλμα RUL μετρά {len(rul_bt)} από τα {len(rul_all)} σημεία ελέγχου. Στα υπόλοιπα "
                   f"{len(rul_all) - len(rul_bt)} το μοντέλο απάντησε «>{model.HORIZON} κύκλοι», ενώ η μπαταρία έφτασε τελικά στο "
                   "όριο. Άρα είναι πιο αισιόδοξο από όσο δείχνει το σφάλμα.")
    st.caption(f"Τα σφάλματα είναι μέσος όρος πάνω σε {len(errors)} μπαταρίες, άρα με μικρό δείγμα.")
    table = errors.rename(columns=names).round(3)
    table.index.name = "Μπαταρία"
    st.dataframe(table, width="stretch")


# ---------------------------------------------------------------- σελίδα
st.sidebar.image(str(Path(__file__).parent / "assets" / "logo.png"), width="stretch")
eol_pct = st.sidebar.select_slider("Όριο τέλους ζωής (% της αρχικής χωρητικότητας)",
                                   options=EOL_OPTIONS, value=EOL_DEFAULT)
seconds = st.sidebar.slider("Χρόνος ανανέωσης (δευτερόλεπτα ανά κύκλο)", *SIM_SECONDS_RANGE, SIM_CYCLE_SECONDS, 0.1,
                            format="%.1f s", help="Κάθε πόσα δευτερόλεπτα η μπαταρία ολοκληρώνει έναν κύκλο και στέλνει "
                                                  "νέα μέτρηση. Αλλάζει μόνο την ταχύτητα της επίδειξης, όχι τη γήρανση.")
time_box = st.sidebar.container()   # κύκλος και ημέρα· γεμίζει πιο κάτω, αφού συνδεθεί το twin
st.sidebar.caption("Η μπαταρία είναι ξεχωριστό πρόγραμμα (physical_battery.py). Στέλνει μετρήσεις στο twin και "
                   f"δέχεται εντολές φόρτισης. Σταματά στους {SIM_MAX_CYCLES} κύκλους.")
st.sidebar.caption("Θέμα (φωτεινό/σκούρο): μενού ⋮ πάνω δεξιά → Settings.")

st.title("🔋 Battery Aging Digital Twin")
st.caption("Ζωντανή αμφίδρομη σύνδεση με προσομοιωμένη μπαταρία")
link = get_link()
link.set_eol(eol_pct)
link.cycle_seconds = seconds
# η οθόνη ακολουθεί τον ρυθμό των μετρήσεων, αλλά όχι πιο συχνά από 0.5 s (βαραίνει) ούτε πιο αργά από 1 s
refresh = min(max(seconds, 0.5), 1.0)
with time_box:
    st.fragment(time_view, run_every=refresh)(link)

tab_live, tab_accuracy = st.tabs(["Ζωντανό twin", "Ακρίβεια μοντέλου"])
with tab_live:
    st.fragment(live_view, run_every=refresh)(link)
with tab_accuracy:
    accuracy_view()
