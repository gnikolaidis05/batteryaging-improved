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

st.set_page_config(page_title="Battery Aging Digital Twin", page_icon=":material/battery_charging_full:", layout="wide")

BLUE, ORANGE, RED, GREEN, AMBER, TEAL = "#0a84ff", "#ff9500", "#ff3b30", "#34c759", "#ffb000", "#30b0c7"
ASSETS = Path(__file__).parent / "assets"
DATA_FILE = Path(__file__).parent / "metadata.csv"
LEVEL_COLOR = {"OK": GREEN, "WARNING": AMBER, "CRITICAL": RED}

st.markdown("""
<style>
.block-container { padding-top: 3.5rem; max-width: 1280px; }
.card, .banner, .rows { background: color-mix(in srgb, currentColor 6%, transparent); border-radius: 16px; }
.card { display: flex; align-items: center; justify-content: space-between; height: 132px; padding: 0 20px;
        margin-bottom: 1rem; }
.card .lab, .card .note { opacity: 0.6; font-size: 0.82rem; }
.card .val { font-size: 1.9rem; font-weight: 600; letter-spacing: -0.02em; line-height: 1.35; }
.card .val small { font-size: 0.95rem; font-weight: 400; opacity: 0.6; }
.ring { flex: none; width: 60px; height: 60px; border-radius: 50%;
        background: conic-gradient(var(--c) var(--p), color-mix(in srgb, currentColor 14%, transparent) 0);
        -webkit-mask: radial-gradient(circle, transparent 21px, #000 22px);
        mask: radial-gradient(circle, transparent 21px, #000 22px); }
.banner { display: flex; align-items: center; gap: 14px; padding: 14px 20px; margin-bottom: 1rem;
          background: color-mix(in srgb, var(--c) 14%, transparent); }
.banner .dot { flex: none; width: 10px; height: 10px; border-radius: 50%; background: var(--c); }
.banner .ttl { font-weight: 600; }
.banner .det { opacity: 0.7; font-size: 0.88rem; }
.rows div { display: flex; justify-content: space-between; padding: 10px 14px; font-size: 0.9rem; }
.rows div + div { border-top: 1px solid color-mix(in srgb, currentColor 10%, transparent); }
[data-testid="stSidebar"] hr { margin: 0.5rem 0; }
.rows b { font-weight: 500; opacity: 0.6; font-variant-numeric: tabular-nums; }
</style>
""", unsafe_allow_html=True)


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


def card(label, value, unit="", note="", ring=None, color=BLUE):
    """Κάρτα με μια τιμή. Το ring είναι ποσοστό και σχεδιάζεται ως δακτύλιος δίπλα της."""
    circle = "" if ring is None else f'<div class="ring" style="--c:{color};--p:{np.clip(ring, 0, 100):.1f}%"></div>'
    st.markdown(f'<div class="card"><div><div class="lab">{label}</div><div class="val">{value}<small> {unit}</small></div>'
                f'<div class="note">{note}</div></div>{circle}</div>', unsafe_allow_html=True)


def show_alerts(state):
    if state["alerts"]:
        title, details = state["alerts"][0][1], "<br>".join(a[2] for a in state["alerts"])
    else:
        title, details = "Κανονική λειτουργία", "Καμία ενεργή ειδοποίηση"
    st.markdown(f'<div class="banner" style="--c:{LEVEL_COLOR[state["level"]]}"><div class="dot"></div><div>'
                f'<div class="ttl">{title}</div><div class="det">{details}</div></div></div>', unsafe_allow_html=True)


def rul_card(state):
    if state["soh"] <= eol_pct:
        card("Υπολειπόμενη ζωή", "0", "κύκλοι", "Τέλος ζωής")
    elif state["rul"] is None:
        card("Υπολειπόμενη ζωή", f">{model.HORIZON}", "κύκλοι")
    else:
        card("Υπολειπόμενη ζωή", f"~{state['rul']}", "κύκλοι",
             f"Εύρος 80%: {state['rul_min'] or '<1'} – {state['rul_max'] or '>' + str(model.HORIZON)}")


def forecast_chart(state, measurements, events):
    future = state["future"]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=np.r_[future, future[::-1]], y=np.r_[state["upper"], state["lower"][::-1]], fill="toself",
                             fillcolor="rgba(255,149,0,0.15)", line=dict(width=0),
                             name="Εύρος 80%", hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=[m["cycle"] for m in measurements], y=[m["capacity"] for m in measurements], mode="lines",
                             name="Μετρήσεις", line=dict(color=BLUE, width=2)))
    fig.add_trace(go.Scatter(x=future, y=state["curve"], mode="lines", name="Πρόβλεψη",
                             line=dict(color=ORANGE, width=2, dash="dash")))
    fig.add_hline(y=state["threshold"], line_color=RED, line_dash="dot",
                  annotation_text=f"Τέλος ζωής ({eol_pct}%)", annotation_position="bottom left")
    for e in events:
        fig.add_vline(x=e["cycle"], line_color=LEVEL_COLOR[e["level"]], line_width=1.5,
                      annotation_text=f"{e['to']:.2f}C", annotation_position="top right")
    fig.update_layout(height=400, margin=dict(l=0, r=0, t=10, b=0), hovermode="x unified",
                      xaxis_title="Κύκλος", yaxis_title="Χωρητικότητα (Ah)", legend=dict(orientation="h", y=1.1))
    return fig


def rate_chart(measurements):
    fig = go.Figure(go.Scatter(x=[m["cycle"] for m in measurements], y=[m["c_rate"] for m in measurements], mode="lines",
                               line=dict(color=TEAL, width=2.5, shape="hv")))
    fig.update_layout(height=200, margin=dict(l=0, r=0, t=10, b=0), xaxis_title="Κύκλος", yaxis_title="C-rate")
    fig.update_yaxes(range=[0, 0.85])
    return fig


@st.cache_resource(show_spinner="Σύνδεση του twin...")
def get_link():
    return TwinLink(Twin(model.fit_forest(*get_data()), get_backtest()[1])).start()


@st.cache_resource
def battery_processes():
    """Κρατά τις διεργασίες ανοιχτές και μετά το κλείσιμο της σελίδας."""
    return []


def start_battery():
    # με το stdin=PIPE η μπαταρία τερματίζει μόλις κλείσει η εφαρμογή
    battery_processes().append(subprocess.Popen(
        [sys.executable, str(Path(__file__).parent / "physical_battery.py"), "--child"], stdin=subprocess.PIPE))


def send_control(link, action):
    try:
        link.control(action)
    except OSError:
        st.toast("Η μπαταρία δεν απαντά.")


@st.fragment(run_every=1)    # ώστε να αλλάζει μαζί με το θέμα
def logo():
    st.image(ASSETS / ("logo_dark.png" if st.context.theme.type == "dark" else "logo.png"), width="stretch")


def time_view(link):
    measurements = link.snapshot()["measurements"]
    cycle = measurements[-1]["cycle"] if measurements else 0
    st.markdown(":small[Προσομοιωμένη μπαταρία]", help=f"Υπόθεση: 1 κύκλος = {DAYS_PER_CYCLE:g} ημέρα χρήσης. "
                f"Η μπαταρία σταματά στους {SIM_MAX_CYCLES} κύκλους.")
    st.markdown(f'<div class="rows"><div>Κύκλος<b>{cycle}</b></div>'
                f'<div>Ημέρα χρήσης<b>{cycle * DAYS_PER_CYCLE:.0f}</b></div></div>', unsafe_allow_html=True)


def live_view(link):
    snap = link.snapshot()
    if not snap["connected"]:
        st.markdown("#### Καμία συνδεδεμένη μπαταρία")
        st.button("Σύνδεση μπαταρίας", icon=":material/power:", on_click=start_battery, type="primary",
                  help="Ξεκινά την προσομοιωμένη μπαταρία (physical_battery.py).")
        return

    c1, c2, c3, c4 = st.columns(4)
    c1.button("Έναρξη", icon=":material/play_arrow:", on_click=send_control, args=(link, "start"),
              disabled=snap["running"], type="primary", width="stretch")
    c2.button("Παύση", icon=":material/pause:", on_click=send_control, args=(link, "pause"),
              disabled=not snap["running"], width="stretch")
    c3.button("Βλάβη κυψέλης", icon=":material/bolt:", on_click=send_control, args=(link, "fault"), width="stretch",
              help=f"Η μπαταρία χάνει μόνιμα {SIM_FAULT_DROP} Ah. Το twin το καταλαβαίνει μόνο από τις μετρήσεις.")
    c4.button("Νέα μπαταρία", icon=":material/restart_alt:", on_click=send_control, args=(link, "reset"), width="stretch")

    state = snap["state"]
    if state is None:
        card("Αρχική χωρητικότητα", f"{snap['initial']:.3f}", "Ah",
             "Αναμονή για τους 3 πρώτους κύκλους" if snap["running"] else "Έτοιμη για έναρξη")
        return

    show_alerts(state)
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        card("Υγεία (SoH)", f"{state['soh']:.1f}", "%", f"Όριο {eol_pct}%", state["soh"], LEVEL_COLOR[state["level"]])
    with c2:
        card("Χωρητικότητα", f"{state['capacity']:.3f}", "Ah", f"Αρχική {state['initial']:.3f} Ah")
    with c3:
        rul_card(state)
    with c4:
        applied = snap["measurements"][-1]["c_rate"]
        card("Ρυθμός φόρτισης", f"{applied:.2f}", "C",
             "Επιβεβαιωμένος" if applied == snap["rate"] else f"Αναμονή για {snap['rate']:.2f}C")

    with st.container(border=True):
        st.markdown("**Χωρητικότητα και πρόβλεψη**", help="Η πρόβλεψη υποθέτει φόρτιση όπως στο dataset (≈ 0.75C). "
                    "Μετά από εντολή για πιο αργή φόρτιση είναι συντηρητική.")
        st.plotly_chart(forecast_chart(state, snap["measurements"], snap["events"]), width="stretch", key="live_capacity")
    with st.container(border=True):
        st.markdown("**Ρυθμός φόρτισης**")
        st.plotly_chart(rate_chart(snap["measurements"]), width="stretch", key="live_rate")

    if snap["events"]:
        st.markdown("**Εντολές του twin**", help="Το πόσο ωφελεί η αργή φόρτιση είναι υπόθεση της προσομοίωσης.")
        st.dataframe(pd.DataFrame([{"Κύκλος": e["cycle"], "Επίπεδο": e["level"], "Από": f"{e['from']:.2f}C",
                                    "Σε": f"{e['to']:.2f}C", "Αιτία": e["why"]} for e in snap["events"]]),
                     hide_index=True, width="stretch")


def accuracy_view():
    errors = get_backtest()[0]
    mean = errors.mean()
    improvement = (1 - mean["forest"] / mean["const"]) * 100
    rul_all = get_rul_backtest(eol_pct)
    rul_bt = rul_all.dropna(subset=["pred"])
    rul_batteries = rul_bt["battery_id"].nunique()
    rul_err = (rul_bt["pred"] - rul_bt["true"]).abs().mean()
    coverage = ((rul_bt["true"] >= rul_bt["early"]) & (rul_bt["true"] <= rul_bt["late"])).mean() * 100

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        card("Σφάλμα χωρητικότητας", f"{mean['forest']:.3f}", "Ah", f"{len(errors)} μπαταρίες της NASA")
    with c2:
        card("Βελτίωση", f"{improvement:.0f}", "%", "Έναντι σταθερής τιμής", improvement, GREEN)
    with c3:
        card("Σφάλμα RUL", f"{rul_err:.0f}", "κύκλοι", f"{len(rul_bt)} από {len(rul_all)} σημεία ελέγχου")
    with c4:
        card("RUL μέσα στο εύρος", f"{coverage:.0f}", "%", f"{rul_batteries} μπαταρίες", coverage, BLUE)

    names = {"forest": "Random Forest", "const": "Σταθερή χωρητικότητα"}
    rul_help = (f"Στα {len(rul_all) - len(rul_bt)} από τα {len(rul_all)} σημεία ελέγχου το μοντέλο απάντησε «>{model.HORIZON} κύκλοι», ενώ η "
                "μπαταρία έφτασε τελικά στο όριο. Δεν μετρούν στο σφάλμα, άρα το μοντέλο είναι πιο αισιόδοξο από όσο δείχνει.")
    left, right = st.columns(2)
    with left, st.container(border=True):
        st.markdown("**Σφάλμα χωρητικότητας**", help="Κάθε μπαταρία προβλέπεται από μοντέλο που εκπαιδεύτηκε μόνο στις υπόλοιπες.")
        fig = go.Figure(go.Bar(y=[names[k] for k in names], x=[mean[k] for k in names], orientation="h",
                               marker_color=[ORANGE, "gray"], text=[f"{mean[k]:.3f} Ah" for k in names],
                               textposition="outside", cliponaxis=False))
        fig.update_layout(height=300, margin=dict(l=0, r=30, t=10, b=0), xaxis_title="Ah")
        fig.update_xaxes(range=[0, mean.max() * 1.3])
        fig.update_yaxes(autorange="reversed")
        st.plotly_chart(fig, width="stretch")
    with right, st.container(border=True):
        st.markdown("**Πρόβλεψη RUL**", help=rul_help)
        top = max(rul_bt["true"].max(), rul_bt["pred"].max()) * 1.05
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=[0, top], y=[0, top], mode="lines", name="Τέλεια πρόβλεψη",
                                 line=dict(color="gray", dash="dash")))
        fig.add_trace(go.Scatter(x=rul_bt["true"], y=rul_bt["pred"], mode="markers", name="Προβλέψεις",
                                 marker=dict(color=ORANGE, size=7, opacity=0.8), text=rul_bt["battery_id"],
                                 hovertemplate="%{text}: πραγματικό %{x}, πρόβλεψη %{y}<extra></extra>"))
        fig.update_layout(height=300, margin=dict(l=0, r=0, t=10, b=0), xaxis_title="Πραγματικό RUL (κύκλοι)",
                          yaxis_title="Προβλεπόμενο RUL (κύκλοι)", legend=dict(orientation="h", y=1.15))
        st.plotly_chart(fig, width="stretch")
    if rul_batteries < 4:
        st.warning(f"Στο όριο {eol_pct}% το σφάλμα RUL μετρήθηκε σε πολύ λίγες μπαταρίες ({rul_batteries}).")
    table = errors.rename(columns=names).round(3)
    table.index.name = "Μπαταρία"
    st.dataframe(table, width="stretch")


link = get_link()
live_page = st.Page(lambda: st.fragment(live_view, run_every=refresh)(link), title="Ζωντανό twin",
                    icon=":material/battery_charging_full:", url_path="live", default=True)
accuracy_page = st.Page(accuracy_view, title="Ακρίβεια μοντέλου", icon=":material/monitoring:", url_path="accuracy")
page = st.navigation([live_page, accuracy_page], position="hidden")

with st.sidebar:
    logo()
    st.page_link(live_page)
    st.page_link(accuracy_page)
    st.divider()
    eol_pct = st.select_slider("Τέλος ζωής", options=EOL_OPTIONS, value=EOL_DEFAULT, format_func=lambda v: f"{v}%",
                               help="Ποσοστό της αρχικής χωρητικότητας.")
    seconds = st.slider("Χρόνος ανανέωσης", *SIM_SECONDS_RANGE, SIM_CYCLE_SECONDS, 0.1, format="%.1f s",
                        help="Δευτερόλεπτα ανά κύκλο. Αλλάζει την ταχύτητα της επίδειξης, όχι τη γήρανση.")
    refresh = min(max(seconds, 0.5), 1.0)    # πιο συχνά η σελίδα βαραίνει
    st.fragment(time_view, run_every=refresh)(link)

link.set_eol(eol_pct)
link.cycle_seconds = seconds
page.run()
