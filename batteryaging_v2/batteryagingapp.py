"""Battery aging digital twin: Streamlit dashboard.

Run with:  streamlit run batteryagingapp.py
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

from twin import alerts, models, ui
from twin.data import load_fleet

DATA_PATH = Path(__file__).parent / "metadata.csv"
MIN_REPLAY_CYCLE = 15
HORIZON = models.FORECAST_HORIZON

st.set_page_config(page_title="Battery aging digital twin", page_icon="🔋", layout="wide")
st.markdown(ui.CSS, unsafe_allow_html=True)


# --------------------------------------------------------------------------- #
# Cached computation
# --------------------------------------------------------------------------- #
@st.cache_data(show_spinner="Loading and cleaning the dataset…")
def get_fleet():
    return load_fleet(str(DATA_PATH))


@st.cache_resource(show_spinner=False)
def get_forest(battery: str):
    fleet = get_fleet()
    return models.fit_fleet_rf(fleet.cycles, models.initial_capacities(fleet.report), exclude=battery)


@st.cache_data(show_spinner="Backtesting the model on every battery…")
def get_backtest():
    fleet = get_fleet()
    return models.backtest(fleet.cycles, fleet.report, step=5)


@st.cache_data(show_spinner=False)
def get_rul_backtest(eol_soh: float):
    fleet = get_fleet()
    return models.rul_backtest(fleet.cycles, fleet.report, eol_soh, step=5)


@st.cache_resource(show_spinner=False)
def get_calibrator():
    return models.IntervalCalibrator(get_backtest())


fleet = get_fleet()
usable = fleet.usable

# --------------------------------------------------------------------------- #
# Sidebar
# --------------------------------------------------------------------------- #
ss = st.session_state
ss.setdefault("streaming", False)
ss.setdefault("cycle", 40)
ss.setdefault("battery", "B0005" if "B0005" in usable else usable[0])

with st.sidebar:
    st.markdown("### Battery")
    battery = st.selectbox("Cell", usable, index=usable.index(ss.battery), label_visibility="collapsed",
                           help="Only cells with consistent, complete data are listed. "
                                "See the Fleet and data tab for the excluded ones.")
    if battery != ss.battery:
        ss.battery, ss.streaming, ss.cycle = battery, False, 40
        ss.pop("cycle_slider", None)

    st.markdown("### End-of-life limit")
    eol_soh = float(st.select_slider("Limit", options=[90, 85, 80, 75, 70], value=80,
                                     format_func=lambda v: f"{v}% of initial capacity",
                                     label_visibility="collapsed",
                                     help="Battery is considered at end of life when its capacity "
                                          "falls to this share of the initial capacity."))

    st.markdown("### Scenario")
    scenario = st.slider("Accelerated fade", 1.0, 1.5, 1.0, 0.05, format="×%.2f",
                         help="What-if: scales the forecast capacity loss. Illustrative only, "
                              "not calibrated against fast-charging data.")
    reveal = st.toggle("Show what actually happened", value=False,
                       help="Overlays the measured future so you can judge the forecast.")

    st.markdown("### Replay")
    df_b = fleet.cycles[fleet.cycles["battery_id"] == battery].reset_index(drop=True)
    last_cycle = int(df_b["Cycle"].max())
    ss.cycle = int(np.clip(ss.cycle, MIN_REPLAY_CYCLE, last_cycle))
    if ss.cycle >= last_cycle and ss.streaming:
        ss.streaming = False

    def toggle_play() -> None:
        if ss.cycle >= ss.last_cycle:
            ss.cycle = MIN_REPLAY_CYCLE
        ss.streaming = not ss.streaming

    def restart() -> None:
        ss.streaming, ss.cycle = False, MIN_REPLAY_CYCLE
        ss.pop("cycle_slider", None)

    ss.last_cycle = last_cycle
    play_col, reset_col = st.columns(2)
    play_col.button("Pause" if ss.streaming else "Play", on_click=toggle_play,
                    width="stretch", type="primary")
    reset_col.button("Restart", on_click=restart, width="stretch")
    if ss.streaming:
        ss.pop("cycle_slider", None)   # the slider re-syncs from ss.cycle once paused
        st.caption("Replay running. Pause to pick a cycle.")
    else:
        if "cycle_slider" not in ss:
            ss.cycle_slider = ss.cycle
        ss.cycle = st.slider("Cycle", MIN_REPLAY_CYCLE, last_cycle, key="cycle_slider")
    speed = st.select_slider("Speed", options=[0.1, 0.25, 0.5, 1.0], value=0.25,
                             format_func=lambda s: f"{1 / s:g} cycles/s" if s < 1 else "1 cycle/s")

# --------------------------------------------------------------------------- #
# Dashboard body (re-runs on its own while streaming)
# --------------------------------------------------------------------------- #
info = fleet.report.loc[battery]
initial = float(info["initial_capacity"])
temperature = int(info["temperature_c"])
rf = get_forest(battery)


def render_dashboard() -> None:
    if ss.streaming:
        if ss.cycle >= last_cycle:
            ss.streaming = False
            st.rerun()
        ss.cycle += 1

    cycle = ss.cycle
    live = df_b[df_b["Cycle"] <= cycle]
    capacity = live["Capacity"].to_numpy()
    current_cap = float(capacity[-1])
    soh = current_cap / initial * 100
    threshold = models.eol_capacity(eol_soh, initial)
    future = np.arange(cycle + 1, cycle + 1 + HORIZON)

    pred = models.forecast(live["Cycle"], capacity, float(live["ambient_temperature"].iloc[-1]),
                           initial, rf, future, scenario=scenario)
    curve = pred["hybrid"]
    half = get_calibrator().half_width(np.arange(1, HORIZON + 1), exclude=battery)
    lower, upper = curve - half, curve + half

    rul = models.first_crossing(future, curve, threshold, cycle)
    rul_soon = models.first_crossing(future, lower, threshold, cycle)
    rul_late = models.first_crossing(future, upper, threshold, cycle)
    beyond = rul is None
    if soh <= eol_soh:
        rul_value, rul_note = "0", "Limit already reached"
    elif rul is None:
        rul_value, rul_note = f">{HORIZON}", f"Beyond the {HORIZON}-cycle forecast horizon"
    else:
        late = f"{rul_late}" if rul_late is not None else f">{HORIZON}"
        rul_value = str(rul)
        rul_note = f"Likely between {rul_soon if rul_soon is not None else '?'} and {late} cycles"
    eol_cycle = cycle + rul if rul is not None and soh > eol_soh else None

    tail = live.tail(10)
    fade = (np.polyfit(tail["Cycle"], tail["Capacity"], 1)[0] * 1000) if len(tail) >= 5 else 0.0
    lifetime_fade = (current_cap - initial) / max(cycle, 1) * 1000
    anomaly, drop = alerts.detect_anomaly(capacity)
    status = alerts.classify(soh, eol_soh, rul, beyond, anomaly, drop)

    st.markdown(ui.header(battery, temperature, last_cycle, cycle, ss.streaming), unsafe_allow_html=True)
    st.markdown(ui.banner(status.level, status.title, status.detail), unsafe_allow_html=True)
    st.markdown(ui.cards(
        ui.card("State of health", f"{soh:.1f}", "%", f"{current_cap:.3f} Ah of {initial:.3f} Ah initial"),
        ui.card("Remaining useful life", rul_value, "cycles", rul_note),
        ui.card("Current fade rate", f"{abs(fade):.1f}", "mAh / cycle",
                f"Lifetime average {abs(lifetime_fade):.1f} mAh / cycle"),
        ui.card("Forecast error (typical)", f"±{half[min(9, HORIZON - 1)]:.2f}", "Ah",
                "80% interval, 10 cycles ahead"),
    ), unsafe_allow_html=True)
    eol_text = f"cycle {eol_cycle}" if eol_cycle is not None else ("reached" if soh <= eol_soh else "not in range")
    st.markdown(ui.life_bar(soh, eol_soh, status.level, eol_text), unsafe_allow_html=True)

    actual = None
    if reveal:
        actual = df_b[(df_b["Cycle"] > cycle) & (df_b["Cycle"] <= cycle + HORIZON)]
    with st.container(border=True):
        st.markdown('<div class="sect">Capacity and forecast</div>'
                    '<div class="cap">Measured capacity, the model forecast and the range it expects '
                    'actual values to fall in 80% of the time.</div>', unsafe_allow_html=True)
        st.plotly_chart(ui.forecast_figure(live, initial, future, curve, lower, upper, threshold,
                                           eol_soh, actual, eol_cycle),
                        width="stretch", config={"displaylogo": False})
        with st.expander("Show as table"):
            table = pd.DataFrame({"Cycle": future, "Forecast (Ah)": curve.round(3),
                                  "Lower (Ah)": lower.round(3), "Upper (Ah)": upper.round(3),
                                  "Forecast SoH (%)": (curve / initial * 100).round(1)})
            st.dataframe(table, hide_index=True, width="stretch", height=220)

    left, right = st.columns([1, 1])
    with left, st.container(border=True):
        st.markdown('<div class="sect">Event log</div>'
                    '<div class="cap">Detected so far in this replay.</div>', unsafe_allow_html=True)
        log = alerts.build_event_log(df_b, initial, eol_soh, cycle)
        if log.empty:
            st.info("No events yet. Milestones appear here as health declines.")
        else:
            log["Level"] = log["Level"].map(lambda l: f"{ui.STATUS[l]['icon']} {l}")
            st.dataframe(log, hide_index=True, width="stretch", height=240)
    with right, st.container(border=True):
        st.markdown('<div class="sect">Latest telemetry</div>'
                    '<div class="cap">The last eight discharge cycles.</div>', unsafe_allow_html=True)
        recent = live.tail(8).iloc[::-1]
        st.dataframe(pd.DataFrame({
            "Cycle": recent["Cycle"], "Capacity (Ah)": recent["Capacity"].round(3),
            "SoH (%)": (recent["Capacity"] / initial * 100).round(1),
            "Change (mAh)": (recent["Capacity"].diff(-1) * -1000).round(0)}),
            hide_index=True, width="stretch", height=240)


tab_live, tab_acc, tab_imp, tab_fleet, tab_about = st.tabs(
    ["Overview", "Model accuracy", "Impedance", "Fleet and data", "About"])

with tab_live:
    st.fragment(run_every=speed if ss.streaming else None)(render_dashboard)()

with tab_acc:
    res = get_backtest()
    summary = models.error_summary(res)
    names = {"hybrid": "Hybrid model", "fleet": "Fleet forest", "online": "Online trend", "persistence": "No change"}
    overall = summary.mean().rename(index=names)
    cov = get_calibrator().coverage_report()["coverage"]
    gain = (1 - overall["Hybrid model"] / overall["No change"]) * 100
    rul_bt = get_rul_backtest(eol_soh).dropna(subset=["pred_rul"])
    rul_mae = (rul_bt["pred_rul"] - rul_bt["true_rul"]).abs().mean() if len(rul_bt) else float("nan")

    st.markdown(ui.cards(
        ui.card("Capacity error", f"{overall['Hybrid model']:.3f}", "Ah", "Mean absolute error, all cells"),
        ui.card("Better than no change", f"{gain:.0f}", "%", "Error reduction vs holding capacity flat"),
        ui.card("Interval coverage", f"{cov.mean() * 100:.0f}", "%", "Target 80%, each cell left out"),
        ui.card("Life estimate error", "n/a" if np.isnan(rul_mae) else f"{rul_mae:.0f}", "cycles",
                f"{rul_bt['battery_id'].nunique()} cells reach the {eol_soh:.0f}% limit"),
    ), unsafe_allow_html=True)
    st.caption("Every number here comes from leave-one-battery-out testing: for each cell, the model is built "
               "from the other cells only, then asked to forecast from many points in that cell's life. "
               "Forecasts are scored against what was actually measured.")

    c1, c2 = st.columns(2)
    with c1, st.container(border=True):
        st.markdown('<div class="sect">Average error by model</div>', unsafe_allow_html=True)
        st.plotly_chart(ui.mae_by_model_figure(overall), width="stretch", config={"displaylogo": False})
    with c2, st.container(border=True):
        st.markdown('<div class="sect">Error grows with forecast distance</div>', unsafe_allow_html=True)
        err = res.copy()
        for key in names:
            err[key] = (err[key] - err["actual"]).abs()
        err["bucket"] = pd.cut(err["horizon"], [0, 5, 10, 20, 40, 80, 120], labels=["1–5", "6–10", "11–20", "21–40", "41–80", "81–120"])
        by_h = err.groupby("bucket", observed=True)[list(names)].mean().rename(columns=names)
        st.plotly_chart(ui.mae_by_horizon_figure(by_h), width="stretch", config={"displaylogo": False})

    c3, c4 = st.columns([3, 2])
    with c3, st.container(border=True):
        st.markdown('<div class="sect">Remaining life: predicted vs true</div>'
                    f'<div class="cap">Cells that reach the {eol_soh:.0f}% limit. Points near the dashed line are accurate.</div>',
                    unsafe_allow_html=True)
        if len(rul_bt):
            st.plotly_chart(ui.rul_scatter_figure(rul_bt), width="stretch", config={"displaylogo": False})
        else:
            st.info("No cell in the dataset reaches this limit. Choose a higher limit in the sidebar.")
    with c4, st.container(border=True):
        st.markdown('<div class="sect">Error by cell</div>', unsafe_allow_html=True)
        by_cell = summary.rename(columns=names).round(3)
        by_cell["Interval coverage (%)"] = (cov * 100).round(0)
        by_cell.index.name = "Cell"
        st.dataframe(by_cell, width="stretch", height=330)

with tab_imp:
    imp = fleet.impedance[fleet.impedance["battery_id"] == battery]
    st.markdown('<div class="sect">Internal resistance</div><div class="cap">Electrolyte resistance (Re) and '
                'charge-transfer resistance (Rct) rise as a cell ages. They are measured separately from '
                'capacity, so they are an independent health indicator.</div>', unsafe_allow_html=True)
    if imp.empty:
        st.info("This cell has no valid impedance measurements.")
    else:
        i1, i2 = st.columns(2)
        with i1, st.container(border=True):
            st.markdown('<div class="sect">Electrolyte resistance, Re</div>', unsafe_allow_html=True)
            st.plotly_chart(ui.impedance_figure(imp, "Re", "Re", ui.BLUE), width="stretch",
                            config={"displaylogo": False})
        with i2, st.container(border=True):
            st.markdown('<div class="sect">Charge-transfer resistance, Rct</div>', unsafe_allow_html=True)
            st.plotly_chart(ui.impedance_figure(imp, "Rct", "Rct", ui.VIOLET), width="stretch",
                            config={"displaylogo": False})
        corr = imp.merge(df_b[["Cycle", "Capacity"]], on="Cycle").drop_duplicates("Cycle")
        if len(corr) > 5:
            r = np.corrcoef(corr["Rct"], corr["Capacity"])[0, 1]
            st.caption(f"Correlation between Rct and capacity for {battery}: {r:.2f}. "
                       "The forecast model does not use impedance yet; it is shown here for context.")

with tab_fleet:
    st.markdown('<div class="sect">State of health across the fleet</div><div class="cap">The selected cell '
                'against every other cell used to train the fleet model.</div>', unsafe_allow_html=True)
    with st.container(border=True):
        fig = ui.fleet_figure(fleet.cycles, fleet.report, battery)
        fig.update_layout(hovermode="closest")
        st.plotly_chart(fig, width="stretch", config={"displaylogo": False})
    st.markdown('<div class="sect">Data quality</div><div class="cap">Cells are excluded when they have too few '
                'valid cycles or were tested under a different protocol, because their capacity is not '
                'comparable.</div>', unsafe_allow_html=True)
    rep = fleet.report.reset_index()[["battery_id", "temperature_c", "raw_discharges", "removed_missing",
                                      "removed_aborted", "removed_outliers", "valid_cycles", "initial_capacity",
                                      "usable", "reason"]]
    rep.columns = ["Cell", "Temp (°C)", "Discharges", "Missing", "Aborted", "Outliers", "Valid cycles",
                   "Initial (Ah)", "Used", "Reason excluded"]
    rep["Initial (Ah)"] = rep["Initial (Ah)"].round(3)
    rep["Reason excluded"] = rep["Reason excluded"].replace("", "-")
    st.dataframe(rep.fillna({"Initial (Ah)": 0}).style.format({"Initial (Ah)": lambda v: "-" if v == 0 else f"{v:.3f}"}),
                 hide_index=True, width="stretch", height=420)

with tab_about:
    st.markdown(f"""
#### How the twin works
The dashboard replays the recorded discharge cycles of one NASA Li-ion cell, one cycle at a time, as if the
cell were being monitored live. At every step the twin sees only the past, forecasts the capacity curve ahead
and reports state of health, remaining useful life and alerts.

**State of health** is the measured capacity divided by the cell's own initial capacity (median of its first
three cycles). **End of life** is the point where that falls to the limit you choose in the sidebar.

**Forecast.** A random forest learns the typical aging curve from the other cells, normalised by each cell's
initial capacity, and never sees the cell being forecast. It is blended with a straight-line trend fitted to the
recent cycles of the selected cell (weight 10%, chosen by leave-one-battery-out search), anchored to the current
capacity and forced to be non-increasing.

**Uncertainty.** The shaded band is the 80th percentile of the absolute errors the model made on the other cells
at the same forecast distance, so it widens with distance.

**Alerts.** Critical: limit reached, or fewer than {alerts.RUL_CRITICAL_CYCLES} cycles left. Warning: fewer than
{alerts.RUL_WARNING_CYCLES} cycles left, or a sudden drop far outside the recent trend. Watch: within
{alerts.SOH_WATCH_MARGIN:.0f} points of the limit.

#### Limits to keep in mind
- This is a software simulation on historical lab data. It is not connected to a real battery.
- Cells are 18650 cells under constant-current cycling, not electric-vehicle packs.
- Only {len(usable)} of {len(fleet.report)} cells have data clean enough to model. Few cells reach 70% health,
  so life estimates are most reliable for the 80% limit.
- The accelerated-fade scenario is a simple multiplier on predicted capacity loss, not a calibrated
  fast-charging model.
- Dataset: B. Saha and K. Goebel, *Battery Data Set*, NASA Prognostics Data Repository.
""")
