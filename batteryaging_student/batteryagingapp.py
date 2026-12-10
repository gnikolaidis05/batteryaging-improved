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

BLUE, ORANGE, RED = "#257de0", "#f47230", "#dc3c3d"

# το αρχείο δεδομένων βρίσκεται δίπλα σε αυτό το αρχείο, όποιος κι αν είναι ο φάκελος εκτέλεσης
DATA_FILE = Path(__file__).parent / "metadata.csv"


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
    fade = np.polyfit(live["Cycle"].tail(10), live["Capacity"].tail(10), 1)[0] * 1000

    # κατάσταση
    if soh <= eol_pct:
        st.error(f"**Τέλος ζωής.** Η υγεία (SoH) είναι {soh:.1f}%, κάτω από το όριο του {eol_pct}%.")
    elif rul is not None and rul <= 15:
        st.error(f"**Κρίσιμη κατάσταση.** Το όριο του {eol_pct}% αναμένεται σε περίπου {rul} κύκλους.")
    elif (rul is not None and rul <= 40) or soh <= eol_pct + 5:
        st.warning("**Προσοχή.** Η μπαταρία πλησιάζει το τέλος ζωής της.")
    else:
        st.success("**Καλή κατάσταση.** Δεν αναμένεται τέλος ζωής σύντομα.")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Κύκλος", f"{cycle} / {last_cycle}")
    c2.metric("Υγεία μπαταρίας (SoH)", f"{soh:.1f}%", help="Χωρητικότητα / αρχική χωρητικότητα")
    if soh <= eol_pct:
        c3.metric("Υπολειπόμενη ζωή (RUL)", "0 κύκλοι")
    elif rul is None:
        c3.metric("Υπολειπόμενη ζωή (RUL)", f">{model.HORIZON} κύκλοι")
    else:
        c3.metric("Υπολειπόμενη ζωή (RUL)", f"~{rul} κύκλοι",
                  help=f"Πιθανό εύρος: {rul_min or '?'} έως {rul_max or '>' + str(model.HORIZON)} κύκλοι")
    c4.metric("Ρυθμός πτώσης (mAh/κύκλο)", f"{abs(fade):.1f}", help="Μέσος ρυθμός στους τελευταίους 10 κύκλους")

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
    fig.update_layout(height=420, margin=dict(l=0, r=0, t=10, b=0), hovermode="x unified",
                      xaxis_title="Κύκλος", yaxis_title="Χωρητικότητα (Ah)",
                      legend=dict(orientation="h", y=1.1))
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
    st.write("Για κάθε μπαταρία εκπαιδεύουμε το μοντέλο **μόνο στις υπόλοιπες** και του ζητάμε να προβλέψει "
             "από πολλά σημεία της ζωής της. Έπειτα συγκρίνουμε με τις πραγματικές μετρήσεις.")
    c1, c2, c3 = st.columns(3)
    c1.metric("Σφάλμα του μοντέλου μας", f"{mean['hybrid']:.3f} Ah")
    c2.metric("Σφάλμα αν η χωρητικότητα μένει σταθερή", f"{mean['const']:.3f} Ah")
    c3.metric("Βελτίωση", f"{(1 - mean['hybrid'] / mean['const']) * 100:.0f}%")

    names = {"hybrid": "Συνδυασμός (το μοντέλο μας)", "forest": "Μόνο Random Forest",
             "const": "Σταθερή χωρητικότητα"}
    fig = go.Figure(go.Bar(y=[names[k] for k in names], x=[mean[k] for k in names], orientation="h",
                           marker_color=[ORANGE, "#00b894", "gray"],
                           text=[f"{mean[k]:.3f} Ah" for k in names], textposition="outside"))
    fig.update_layout(height=230, margin=dict(l=0, r=100, t=10, b=0), xaxis_title="Μέσο απόλυτο σφάλμα (Ah)")
    fig.update_yaxes(autorange="reversed")
    st.plotly_chart(fig, width="stretch")
    st.caption("Ο συνδυασμός είναι μόνο ελάχιστα καλύτερος από το Random Forest μόνο του. "
               "Το σφάλμα είναι μέσος όρος πάνω σε 16 μπαταρίες, άρα με μικρό δείγμα.")
    table = errors.rename(columns=names).round(3)
    table.index.name = "Μπαταρία"
    st.dataframe(table, width="stretch")

with tab3:
    st.write("Η επιλεγμένη μπαταρία (μπλε) σε σύγκριση με όλες τις υπόλοιπες που χρησιμοποιήθηκαν.")
    fig = go.Figure()
    for name in usable:
        g = cycles[cycles["battery_id"] == name]
        fig.add_trace(go.Scatter(
            x=g["Cycle"], y=g["Capacity"] / report.loc[name, "αρχική_χωρητικότητα"] * 100, name=name,
            mode="lines", line=dict(color=BLUE if name == battery else "rgba(150,150,150,0.5)",
                                    width=3 if name == battery else 1),
            showlegend=name == battery))
    fig.update_layout(height=400, margin=dict(l=0, r=0, t=10, b=0), hovermode="closest",
                      xaxis_title="Κύκλος", yaxis_title="SoH (%)")
    st.plotly_chart(fig, width="stretch")

    with st.expander("Ποιες μπαταρίες αφαιρέθηκαν και γιατί"):
        bad = report[~report["usable"]][["κύκλοι_αρχικά", "κύκλοι_έγκυροι", "λόγος"]]
        bad.index.name = "Μπαταρία"
        st.write(f"Χρησιμοποιήθηκαν {len(usable)} από τις {len(report)} μπαταρίες. "
                 "Οι υπόλοιπες έχουν πολύ λίγους κύκλους ή διαφορετικό πρωτόκολλο δοκιμής.")
        st.dataframe(bad, width="stretch")
