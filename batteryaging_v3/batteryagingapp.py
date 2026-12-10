"""Battery Aging Digital Twin - Streamlit εφαρμογή.

Εκτέλεση:  streamlit run batteryagingapp.py
"""

import time
from pathlib import Path

import numpy as np
import plotly.graph_objects as go
import streamlit as st

import model
from data import load_data

st.set_page_config(page_title="Battery Aging Digital Twin", page_icon="🔋", layout="wide")

BLUE, ORANGE, RED, GREEN, YELLOW, AMBER = "#257de0", "#f47230", "#dc3c3d", "#0aac23", "#fbb315", "#f18a59"
GRAY = "rgba(128,128,128,0.25)"   # ημιδιαφανές γκρι: φαίνεται σωστά και σε φωτεινό και σε σκούρο θέμα
DATA_FILE = Path(__file__).parent / "metadata.csv"

# Στυλ για τις κάρτες και το banner. Χρησιμοποιούμε ημιδιαφανή χρώματα και το χρώμα κειμένου
# του θέματος, ώστε να δουλεύει αυτόματα σε φωτεινό/σκούρο.
st.markdown("""
<style>
.banner { border-left: 6px solid var(--c); background: color-mix(in srgb, var(--c) 12%, transparent);
          border-radius: 10px; padding: 14px 18px; margin-bottom: 14px; }
.banner .lvl { font-size: 0.8rem; font-weight: 600; }
.banner .ttl { font-size: 1.2rem; font-weight: 700; }
.banner .det { opacity: 0.75; }
.card { display: flex; flex-direction: column; justify-content: center; height: 200px; }
.card .lab { opacity: 0.7; font-size: 0.9rem; }
.card .val { font-size: 2.2rem; font-weight: 700; line-height: 1.2; }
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
    cycles, report = get_data()
    res = model.backtest(cycles, report)
    return res, model.error_table(res), model.interval_width(res)


@st.cache_resource
def get_forest(battery):
    cycles, report = get_data()
    initial = report.loc[report["usable"], "αρχική_χωρητικότητα"]
    return model.fit_forest(cycles, initial, exclude=battery)


if not DATA_FILE.exists():
    st.error(f"Δεν βρέθηκε το αρχείο δεδομένων: {DATA_FILE}. Βάλτε το metadata.csv στον ίδιο φάκελο με την εφαρμογή.")
    st.stop()

cycles, report = get_data()
usable = report.index[report["usable"]].tolist()


# ---------------------------------------------------------------- βοηθητικές συναρτήσεις
def banner(color, level, title, detail):
    st.markdown(f'<div class="banner" style="--c:{color}"><div class="lvl" style="color:{color}">● {level}</div>'
                f'<div class="ttl">{title}</div><div class="det">{detail}</div></div>', unsafe_allow_html=True)


def card(label, value, unit="", note=""):
    st.markdown(f'<div class="card"><div class="lab">{label}</div><div class="val">{value}<small> {unit}</small></div>'
                f'<div class="note">{note}</div></div>', unsafe_allow_html=True)


def donut(percent, color, label, center=None):
    """Κυκλικό γράφημα (donut) με το ποσοστό στο κέντρο."""
    percent = float(np.clip(percent, 0, 100))
    fig = go.Figure(go.Pie(values=[percent, 100 - percent], hole=0.75, sort=False, direction="clockwise",
                           marker=dict(colors=[color, GRAY]), textinfo="none", hoverinfo="skip", showlegend=False))
    fig.add_annotation(text=f"<b>{center or f'{percent:.0f}%'}</b>", showarrow=False, font=dict(size=28))
    fig.update_layout(height=170, margin=dict(l=0, r=0, t=5, b=5))
    st.markdown(f"**{label}**")
    st.plotly_chart(fig, width="stretch")


# ---------------------------------------------------------------- πλαϊνή μπάρα
st.sidebar.header("Ρυθμίσεις")
battery = st.sidebar.selectbox("Μπαταρία", usable)
eol_pct = st.sidebar.select_slider("Όριο τέλους ζωής (% της αρχικής χωρητικότητας)",
                                   options=[90, 85, 80, 75, 70], value=80)

df = cycles[cycles["battery_id"] == battery].reset_index(drop=True)
last_cycle = int(df["Cycle"].max())
initial = float(report.loc[battery, "αρχική_χωρητικότητα"])
threshold = initial * eol_pct / 100

st.sidebar.subheader("Προσομοίωση")
start = st.sidebar.slider("Κύκλος", 15, last_cycle, 40)
speed = st.sidebar.select_slider("Ταχύτητα", options=["αργά", "κανονικά", "γρήγορα"], value="κανονικά")
delay = {"αργά": 0.5, "κανονικά": 0.2, "γρήγορα": 0.05}[speed]
play = st.sidebar.button("▶ Έναρξη προσομοίωσης", type="primary", width="stretch")
show_actual = st.sidebar.toggle("Εμφάνιση των πραγματικών τιμών", value=False,
                                help="Δείχνει τι έγινε τελικά, για να κρίνουμε την πρόβλεψη.")
st.sidebar.caption("Θέμα (φωτεινό/σκούρο): μενού ⋮ πάνω δεξιά → Settings.")


# ---------------------------------------------------------------- επισκόπηση
def draw(cycle):
    """Σχεδιάζει όλη την επισκόπηση για τον κύκλο `cycle`."""
    live = df[df["Cycle"] <= cycle]
    capacity = live["Capacity"].values
    soh = capacity[-1] / initial * 100

    future = np.arange(cycle + 1, cycle + 1 + model.HORIZON)
    pred = model.forecast(live["Cycle"].values, capacity, live["ambient_temperature"].iloc[-1],
                          initial, get_forest(battery), future)
    curve = pred["hybrid"]
    width = get_backtest()[2]
    lower, upper = curve - width, curve + width

    rul = model.first_crossing(curve, threshold)
    rul_min, rul_max = model.first_crossing(lower, threshold), model.first_crossing(upper, threshold)
    fade = abs(np.polyfit(live["Cycle"].tail(10), live["Capacity"].tail(10), 1)[0] * 1000)
    life_used = (100 - soh) / (100 - eol_pct) * 100

    # κατάσταση: χρώμα, επίπεδο, τίτλος, περιγραφή
    if soh <= eol_pct:
        color, level, title = RED, "Κρίσιμο", "Τέλος ζωής"
        detail = f"Η υγεία (SoH) είναι {soh:.1f}%, κάτω από το όριο του {eol_pct}%. Χρειάζεται αντικατάσταση."
    elif rul is not None and rul <= 15:
        color, level, title = RED, "Κρίσιμο", "Το τέλος ζωής πλησιάζει"
        detail = f"Το όριο του {eol_pct}% αναμένεται σε περίπου {rul} κύκλους."
    elif rul is not None and rul <= 40:
        color, level, title = AMBER, "Προειδοποίηση", "Επιταχυνόμενη φθορά"
        detail = f"Απομένουν περίπου {rul} κύκλοι μέχρι το όριο του {eol_pct}%. Προγραμματίστε συντήρηση."
    elif soh <= eol_pct + 5:
        color, level, title = YELLOW, "Παρακολούθηση", "Πλησιάζει το όριο τέλους ζωής"
        detail = f"Η υγεία είναι μέσα σε 5 μονάδες από το όριο του {eol_pct}%."
    else:
        color, level, title = GREEN, "Καλή κατάσταση", "Κανονική λειτουργία"
        detail = f"Δεν αναμένεται τέλος ζωής μέσα στους επόμενους {model.HORIZON} κύκλους." if rul is None \
            else "Δεν υπάρχει ειδοποίηση φθοράς."
    banner(color, level, title, detail)

    # δύο donut και δύο κάρτες
    c1, c2, c3, c4 = st.columns(4)
    with c1, st.container(border=True, height=250):
        donut(soh, color, "Υγεία μπαταρίας (SoH)", f"{soh:.1f}%")
    with c2, st.container(border=True, height=250):
        donut(life_used, color, "Ζωή που καταναλώθηκε")
    with c3, st.container(border=True, height=250):
        if soh <= eol_pct:
            card("Υπολειπόμενη ζωή (RUL)", "0", "κύκλοι", "Το όριο έχει ήδη επιτευχθεί")
        elif rul is None:
            card("Υπολειπόμενη ζωή (RUL)", f">{model.HORIZON}", "κύκλοι", "Πέρα από την πρόβλεψή μας")
        else:
            card("Υπολειπόμενη ζωή (RUL)", f"~{rul}", "κύκλοι",
                 f"Πιθανό εύρος: {rul_min or '?'} έως {rul_max or '>' + str(model.HORIZON)}")
    with c4, st.container(border=True, height=250):
        card("Ρυθμός πτώσης", f"{fade:.1f}", "mAh/κύκλο", f"Κύκλος {cycle} από {last_cycle}")

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=np.r_[future, future[::-1]], y=np.r_[upper, lower[::-1]], fill="toself",
                             fillcolor="rgba(244,114,48,0.18)", line=dict(width=0),
                             name="Διάστημα εμπιστοσύνης 80%", hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=live["Cycle"], y=capacity, mode="lines", name="Μετρημένη χωρητικότητα",
                             line=dict(color=BLUE, width=2)))
    if show_actual:
        later = df[(df["Cycle"] > cycle) & (df["Cycle"] <= cycle + model.HORIZON)]
        fig.add_trace(go.Scatter(x=later["Cycle"], y=later["Capacity"], mode="lines", name="Πραγματικές τιμές",
                                 line=dict(color="gray", width=1.5, dash="dot")))
    fig.add_trace(go.Scatter(x=future, y=curve, mode="lines", name="Πρόβλεψη",
                             line=dict(color=ORANGE, width=2, dash="dash")))
    fig.add_hline(y=threshold, line_color=RED, line_dash="dot",
                  annotation_text=f"Τέλος ζωής ({eol_pct}%)", annotation_position="bottom left")
    fig.update_layout(height=400, margin=dict(l=0, r=0, t=10, b=0), hovermode="x unified",
                      xaxis_title="Κύκλος", yaxis_title="Χωρητικότητα (Ah)", legend=dict(orientation="h", y=1.1))
    with st.container(border=True):
        st.markdown("**Χωρητικότητα και πρόβλεψη**")
        st.plotly_chart(fig, width="stretch", key=f"chart_{cycle}")


tab1, tab2, tab3 = st.tabs(["Επισκόπηση", "Ακρίβεια μοντέλου", "Όλες οι μπαταρίες"])

with tab1:
    st.title("🔋 Battery Aging Digital Twin")
    st.caption(f"Μπαταρία {battery} · θερμοκρασία περιβάλλοντος {int(report.loc[battery, 'θερμοκρασία'])} °C · "
               "επανάληψη ιστορικών δεδομένων της NASA")
    place = st.empty()
    if play:
        for c in range(start, last_cycle + 1):
            with place.container():
                draw(c)
            time.sleep(delay)
        st.toast("Η προσομοίωση ολοκληρώθηκε.")
    else:
        with place.container():
            draw(start)

with tab2:
    res, errors, _ = get_backtest()
    mean = errors.mean()
    improvement = (1 - mean["hybrid"] / mean["const"]) * 100
    st.write("Για κάθε μπαταρία εκπαιδεύουμε το μοντέλο **μόνο στις υπόλοιπες** και του ζητάμε να προβλέψει "
             "από πολλά σημεία της ζωής της. Έπειτα συγκρίνουμε με τις πραγματικές μετρήσεις.")

    c1, c2, c3 = st.columns(3)
    with c1, st.container(border=True, height=250):
        donut(improvement, GREEN, "Βελτίωση έναντι σταθερής")
    with c2, st.container(border=True, height=250):
        card("Σφάλμα του μοντέλου μας", f"{mean['hybrid']:.3f}", "Ah", "Μέσο απόλυτο σφάλμα, όλες οι μπαταρίες")
    with c3, st.container(border=True, height=250):
        card("Σφάλμα αν η χωρητικότητα μένει σταθερή", f"{mean['const']:.3f}", "Ah", "Η απλούστερη δυνατή πρόβλεψη")

    names = {"hybrid": "Συνδυασμός (το μοντέλο μας)", "forest": "Μόνο Random Forest",
             "const": "Σταθερή χωρητικότητα"}
    fig = go.Figure(go.Bar(y=[names[k] for k in names], x=[mean[k] for k in names], orientation="h",
                           marker_color=[ORANGE, "#00b894", "gray"],
                           text=[f"{mean[k]:.3f} Ah" for k in names], textposition="outside", cliponaxis=False))
    fig.update_layout(height=230, margin=dict(l=0, r=30, t=10, b=0), xaxis_title="Μέσο απόλυτο σφάλμα (Ah)")
    fig.update_xaxes(range=[0, mean.max() * 1.25])
    fig.update_yaxes(autorange="reversed")
    st.plotly_chart(fig, width="stretch")
    st.caption("Ο συνδυασμός είναι μόνο ελάχιστα καλύτερος από το Random Forest μόνο του. "
               "Το σφάλμα είναι μέσος όρος πάνω σε 16 μπαταρίες, άρα με μικρό δείγμα.")
    table = errors.rename(columns=names).round(3)
    table.index.name = "Μπαταρία"
    st.dataframe(table, width="stretch")

with tab3:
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
