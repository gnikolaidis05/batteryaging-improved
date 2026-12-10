"""Presentation layer: CSS, HTML snippets and Plotly figures for the dashboard.

Colours follow a validated categorical order (blue, orange, aqua, violet) plus a
fixed status palette that is never reused for data series. Every status colour
is paired with an icon and a label.
"""

from __future__ import annotations

import html

import numpy as np
import pandas as pd
import plotly.graph_objects as go

INK = "#191919"
MUTED = "#666666"
GRID = "#e7e7e7"
AXIS = "#c2c2c2"
SURFACE = "#ffffff"
PAGE = "#f4f6f8"

BLUE = "#257de0"      # measured data
ORANGE = "#f47230"    # model forecast
AQUA = "#00b894"
VIOLET = "#6a4ce2"
NEUTRAL = "#9c9c9c"

STATUS = {
    "Nominal":  {"color": "#0aac23", "icon": "✔", "ink": "#006c10"},
    "Watch":    {"color": "#fbb315", "icon": "●", "ink": "#7a5600"},
    "Warning":  {"color": "#f18a59", "icon": "▲", "ink": "#9a4313"},
    "Critical": {"color": "#dc3c3d", "icon": "■", "ink": "#b02a2b"},
}
MODEL_COLORS = {"Hybrid model": ORANGE, "Fleet forest": AQUA,
                "Online trend": VIOLET, "No change": NEUTRAL}
FONT = 'system-ui, -apple-system, "Segoe UI", Roboto, sans-serif'

CSS = f"""
<style>
:root {{ --ink:{INK}; --muted:{MUTED}; --line:#dfe3e8; --surface:{SURFACE}; --page:{PAGE}; }}
html, body, [class*="css"] {{ font-family:{FONT}; }}
.block-container {{ padding-top:3.8rem; padding-bottom:3rem; max-width:1320px; }}
#MainMenu, footer {{ visibility:hidden; }}
[data-testid="stSidebar"] {{ background:var(--surface); border-right:1px solid var(--line); }}
[data-testid="stSidebar"] h3 {{ font-size:0.8rem; font-weight:600; color:var(--muted);
    margin:1.1rem 0 .2rem; letter-spacing:.02em; }}
h1, h2, h3 {{ color:var(--ink); letter-spacing:-0.01em; }}

.hdr {{ display:flex; justify-content:space-between; align-items:flex-end; gap:1rem;
    flex-wrap:wrap; margin-bottom:1rem; }}
.hdr h1 {{ font-size:1.55rem; font-weight:650; margin:0; padding:0; line-height:1.2; }}
.hdr .sub {{ color:var(--muted); font-size:.92rem; margin-top:.25rem; }}
.chips {{ display:flex; gap:.4rem; flex-wrap:wrap; }}
.chip {{ border:1px solid var(--line); background:var(--surface); border-radius:999px;
    padding:.22rem .7rem; font-size:.8rem; color:var(--ink); font-variant-numeric:tabular-nums; }}
.chip b {{ font-weight:650; }}

.banner {{ display:flex; gap:.9rem; align-items:flex-start; background:var(--surface);
    border:1px solid var(--line); border-left-width:6px; border-radius:10px;
    padding:.85rem 1.1rem; margin-bottom:1rem; }}
.banner .ico {{ font-size:1.1rem; line-height:1.5; }}
.banner .lvl {{ font-size:.78rem; font-weight:650; }}
.banner .ttl {{ font-size:1.05rem; font-weight:650; color:var(--ink); }}
.banner .det {{ color:var(--muted); font-size:.92rem; margin-top:.1rem; }}

.cards {{ display:grid; grid-template-columns:repeat(4, minmax(0,1fr)); gap:.8rem; margin-bottom:1rem; }}
@media (max-width:900px) {{ .cards {{ grid-template-columns:repeat(2, minmax(0,1fr)); }} }}
.card {{ background:var(--surface); border:1px solid var(--line); border-radius:10px; padding:.85rem 1rem; }}
.card .lab {{ color:var(--muted); font-size:.82rem; }}
.card .val {{ color:var(--ink); font-size:1.85rem; font-weight:650; line-height:1.2; margin:.15rem 0 .1rem; }}
.card .val small {{ font-size:.9rem; font-weight:500; color:var(--muted); margin-left:.25rem; }}
.card .note {{ color:var(--muted); font-size:.82rem; font-variant-numeric:tabular-nums; }}

.life {{ background:var(--surface); border:1px solid var(--line); border-radius:10px;
    padding:.9rem 1.1rem 1rem; margin-bottom:1rem; }}
.life .top {{ display:flex; justify-content:space-between; font-size:.82rem; color:var(--muted); margin-bottom:.55rem; }}
.life .track {{ position:relative; height:10px; border-radius:5px; background:#e9edf1; }}
.life .fill {{ position:absolute; left:0; top:0; bottom:0; border-radius:5px; }}
.life .tick {{ position:absolute; top:-5px; width:2px; height:20px; background:var(--ink); }}
.life .eol {{ position:absolute; right:0; top:-5px; width:2px; height:20px; background:#dc3c3d; }}
.life .scale {{ display:flex; justify-content:space-between; font-size:.78rem; color:var(--muted);
    margin-top:.45rem; font-variant-numeric:tabular-nums; }}

[data-testid="stVerticalBlockBorderWrapper"] {{ border-radius:10px; background:var(--surface); }}
.stTabs [data-baseweb="tab-list"] {{ gap:1.2rem; border-bottom:1px solid var(--line); }}
.stTabs [data-baseweb="tab"] {{ padding:.55rem .1rem; font-weight:600; }}
.sect {{ font-size:1rem; font-weight:650; margin:.2rem 0 .1rem; color:var(--ink); }}
.cap {{ color:var(--muted); font-size:.85rem; margin-bottom:.4rem; }}
</style>
"""


def esc(text: str) -> str:
    return html.escape(str(text))


def header(battery: str, temperature: int, n_cycles: int, cycle: int, streaming: bool) -> str:
    state = "Live replay" if streaming else "Paused"
    return f"""
<div class="hdr">
  <div>
    <h1>Battery aging digital twin</h1>
    <div class="sub">Capacity, state of health and remaining useful life, replayed from the NASA Li-ion aging dataset.</div>
  </div>
  <div class="chips">
    <span class="chip">Cell <b>{esc(battery)}</b></span>
    <span class="chip">Ambient <b>{temperature} °C</b></span>
    <span class="chip">Cycle <b>{cycle}</b> of {n_cycles}</span>
    <span class="chip"><b>{state}</b></span>
  </div>
</div>"""


def banner(level: str, title: str, detail: str) -> str:
    s = STATUS[level]
    return f"""
<div class="banner" style="border-left-color:{s['color']}">
  <div class="ico" style="color:{s['color']}">{s['icon']}</div>
  <div>
    <div class="lvl" style="color:{s['ink']}">{esc(level)}</div>
    <div class="ttl">{esc(title)}</div>
    <div class="det">{esc(detail)}</div>
  </div>
</div>"""


def card(label: str, value: str, unit: str = "", note: str = "") -> str:
    unit_html = f"<small>{esc(unit)}</small>" if unit else ""
    return (f'<div class="card"><div class="lab">{esc(label)}</div>'
            f'<div class="val">{esc(value)}{unit_html}</div>'
            f'<div class="note">{esc(note)}</div></div>')


def cards(*items: str) -> str:
    return '<div class="cards">' + "".join(items) + "</div>"


def life_bar(soh: float, eol_soh: float, level: str, predicted_eol_cycle: str) -> str:
    """Horizontal gauge from 100 % health (left) to the end-of-life limit (right)."""
    used = (100.0 - soh) / (100.0 - eol_soh) * 100.0
    used = float(np.clip(used, 0, 100))
    color = STATUS[level]["color"]
    return f"""
<div class="life">
  <div class="top"><span>Life used before the {eol_soh:.0f}% limit</span>
  <span>Estimated end of life: <b style="color:{INK}">{esc(predicted_eol_cycle)}</b></span></div>
  <div class="track">
    <div class="fill" style="width:{used:.1f}%; background:{color}"></div>
    <div class="tick" style="left:calc({used:.1f}% - 1px)"></div>
    <div class="eol"></div>
  </div>
  <div class="scale"><span>100% health</span><span><b style="color:{INK}">{used:.0f}%</b> of usable life used</span>
  <span>{eol_soh:.0f}% limit</span></div>
</div>"""


# --------------------------------------------------------------------------- #
# Plotly
# --------------------------------------------------------------------------- #
def _base(fig: go.Figure, height: int, xtitle: str, ytitle: str) -> go.Figure:
    fig.update_layout(
        height=height, margin=dict(l=10, r=10, t=10, b=10),
        paper_bgcolor=SURFACE, plot_bgcolor=SURFACE,
        font=dict(family=FONT, color=MUTED, size=12),
        hovermode="x unified", hoverlabel=dict(bgcolor="white", font=dict(color=INK, size=12)),
        legend=dict(orientation="h", yanchor="bottom", y=1.0, xanchor="left", x=0,
                    font=dict(color=MUTED, size=12), bgcolor="rgba(0,0,0,0)"),
        xaxis=dict(title=xtitle, gridcolor=GRID, linecolor=AXIS, zeroline=False, ticks="outside",
                   tickcolor=AXIS, title_font=dict(size=12)),
        yaxis=dict(title=ytitle, gridcolor=GRID, linecolor=AXIS, zeroline=False,
                   title_font=dict(size=12)),
    )
    return fig


def forecast_figure(measured: pd.DataFrame, initial: float, future: np.ndarray, pred: np.ndarray,
                    lower: np.ndarray, upper: np.ndarray, eol_capacity: float, eol_soh: float,
                    actual_future: pd.DataFrame | None, eol_cycle: int | None) -> go.Figure:
    fig = go.Figure()
    soh_m = measured["Capacity"] / initial * 100
    fig.add_trace(go.Scatter(
        x=np.r_[future, future[::-1]], y=np.r_[upper, lower[::-1]], fill="toself",
        fillcolor="rgba(244,114,48,0.16)", line=dict(width=0), hoverinfo="skip",
        name="80% prediction interval"))
    fig.add_trace(go.Scatter(
        x=measured["Cycle"], y=measured["Capacity"], mode="lines+markers", name="Measured capacity",
        line=dict(color=BLUE, width=2), marker=dict(size=4, color=BLUE, line=dict(color=SURFACE, width=1)),
        customdata=soh_m, hovertemplate="%{y:.3f} Ah · SoH %{customdata:.1f}%<extra>Measured</extra>"))
    if actual_future is not None and len(actual_future):
        fig.add_trace(go.Scatter(
            x=actual_future["Cycle"], y=actual_future["Capacity"], mode="lines", name="What actually happened",
            line=dict(color=NEUTRAL, width=1.5, dash="dot"),
            hovertemplate="%{y:.3f} Ah<extra>Actual</extra>"))
    fig.add_trace(go.Scatter(
        x=future, y=pred, mode="lines", name="Forecast", line=dict(color=ORANGE, width=2, dash="dash"),
        customdata=pred / initial * 100,
        hovertemplate="%{y:.3f} Ah · SoH %{customdata:.1f}%<extra>Forecast</extra>"))
    fig.add_hline(y=eol_capacity, line_color=STATUS["Critical"]["color"], line_width=1.5, line_dash="dot",
                  annotation_text=f"End-of-life limit · {eol_soh:.0f}% · {eol_capacity:.2f} Ah",
                  annotation_position="bottom left", annotation_font=dict(color=STATUS["Critical"]["ink"], size=12))
    if eol_cycle is not None:
        fig.add_vline(x=eol_cycle, line_color=ORANGE, line_width=1, line_dash="dot", opacity=0.7)
    x_hi = float(max(future[-1], measured["Cycle"].max()))
    lows = [measured["Capacity"].min(), float(lower.min()), eol_capacity]
    fig.update_yaxes(range=[min(lows) - 0.08, max(measured["Capacity"].max(), initial) + 0.08])
    fig.update_xaxes(range=[0, x_hi + 2])
    return _base(fig, 440, "Cycle", "Capacity (Ah)")


def mae_by_model_figure(summary: pd.Series) -> go.Figure:
    order = ["Hybrid model", "Fleet forest", "Online trend", "No change"]
    values = [summary[m] for m in order]
    fig = go.Figure(go.Bar(
        y=order, x=values, orientation="h", marker=dict(color=[MODEL_COLORS[m] for m in order]),
        text=[f"{v:.3f} Ah" for v in values], textposition="outside", cliponaxis=False,
        textfont=dict(color=INK, size=12), hovertemplate="%{y}: %{x:.3f} Ah<extra></extra>"))
    _base(fig, 250, "Mean absolute error (Ah), lower is better", "")
    fig.update_layout(hovermode="closest", showlegend=False, margin=dict(l=10, r=70, t=10, b=10))
    fig.update_yaxes(autorange="reversed", gridcolor="rgba(0,0,0,0)")
    fig.update_xaxes(rangemode="tozero")
    return fig


def mae_by_horizon_figure(table: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    for model, color in MODEL_COLORS.items():
        fig.add_trace(go.Scatter(
            x=table.index, y=table[model], mode="lines+markers", name=model,
            line=dict(color=color, width=2), marker=dict(size=6, line=dict(color=SURFACE, width=1.5)),
            hovertemplate="%{y:.3f} Ah<extra>" + model + "</extra>"))
    return _base(fig, 250, "Forecast distance (cycles ahead)", "Mean absolute error (Ah)")


def rul_scatter_figure(rul: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    top = float(max(rul["true_rul"].max(), rul["pred_rul"].max())) * 1.05
    fig.add_trace(go.Scatter(x=[0, top], y=[0, top], mode="lines", name="Perfect forecast",
                             line=dict(color=AXIS, width=1.5, dash="dash"), hoverinfo="skip"))
    fig.add_trace(go.Scatter(
        x=rul["true_rul"], y=rul["pred_rul"], mode="markers", name="Forecast at a given cycle",
        marker=dict(color=ORANGE, size=8, opacity=0.8, line=dict(color=SURFACE, width=1)),
        customdata=np.c_[rul["battery_id"], rul["cutoff"]],
        hovertemplate="%{customdata[0]} at cycle %{customdata[1]}<br>True %{x} · predicted %{y}<extra></extra>"))
    _base(fig, 330, "True remaining life (cycles)", "Predicted remaining life (cycles)")
    fig.update_layout(hovermode="closest")
    return fig


def impedance_figure(imp: pd.DataFrame, column: str, label: str, color: str) -> go.Figure:
    """Raw measurements as dots, with a rolling-median trend line on top."""
    data = imp.sort_values("Cycle")
    values = data[column] * 1000
    trend = (values.rolling(31, center=True, min_periods=7).median()
             .rolling(9, center=True, min_periods=1).mean())
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=data["Cycle"], y=values, mode="markers", name="Measurement",
        marker=dict(size=5, color=color, opacity=0.35),
        hovertemplate="%{y:.1f} mΩ<extra>Measurement</extra>"))
    fig.add_trace(go.Scatter(
        x=data["Cycle"], y=trend, mode="lines", name="Trend (rolling median)",
        line=dict(color=color, width=2.5), hovertemplate="%{y:.1f} mΩ<extra>Trend</extra>"))
    return _base(fig, 300, "Cycle", f"{label} (mΩ)")


def fleet_figure(cycles: pd.DataFrame, report: pd.DataFrame, selected: str) -> go.Figure:
    fig = go.Figure()
    shown_other = False
    for battery, g in cycles.groupby("battery_id"):
        if battery == selected or not report.loc[battery, "usable"]:
            continue
        fig.add_trace(go.Scatter(
            x=g["Cycle"], y=g["Capacity"] / report.loc[battery, "initial_capacity"] * 100, mode="lines",
            name="Other cells", legendgroup="others", showlegend=not shown_other,
            line=dict(color="#c9ced4", width=1),
            hovertemplate="%{y:.1f}%<extra>" + battery + "</extra>"))
        shown_other = True
    g = cycles[cycles["battery_id"] == selected]
    fig.add_trace(go.Scatter(
        x=g["Cycle"], y=g["Capacity"] / report.loc[selected, "initial_capacity"] * 100, mode="lines",
        name=f"{selected} (selected)", line=dict(color=BLUE, width=2.5),
        hovertemplate="%{y:.1f}%<extra>" + selected + "</extra>"))
    fig.update_layout(showlegend=True)
    return _base(fig, 380, "Cycle", "State of health (%)")
