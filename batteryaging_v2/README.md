# Battery Aging Digital Twin

A data-driven digital twin prototype that replays lithium-ion cell cycling data and, at every cycle, estimates
**state of health (SoH)**, forecasts capacity fade, and predicts **remaining useful life (RUL)** with an
uncertainty range. A Streamlit dashboard shows the live replay, alerts, and how accurate the model really is.

> This is a software simulation on historical laboratory data from the NASA Prognostics Center of Excellence
> Li-ion battery dataset. It is not connected to a physical battery.

## Run it

```bash
pip install -r requirements.txt
streamlit run batteryagingapp.py
```

Run the tests with `pip install pytest && pytest`.

## What the dashboard shows

| Tab | Content |
|---|---|
| Overview | Status banner, SoH, RUL with range, fade rate, life gauge, capacity forecast with 80% interval, event log, latest telemetry |
| Model accuracy | Leave-one-battery-out backtest: error by model and by forecast distance, RUL predicted vs true, interval coverage |
| Impedance | Electrolyte (Re) and charge-transfer (Rct) resistance trends |
| Fleet and data | All cells on one chart and a table of what was cleaned or excluded, and why |
| About | Method and limitations |

Sidebar controls: cell, end-of-life limit (70 to 90% of initial capacity), accelerated-fade what-if scenario,
reveal-the-future overlay, and replay play, pause, restart and speed.

## Method

```
metadata.csv ─► twin/data.py   clean cycles, SoH, impedance
                 twin/models.py forecast, RUL, backtest, intervals
                 twin/alerts.py status levels, anomaly detection, event log
                 twin/ui.py     CSS and Plotly figures
                 batteryagingapp.py  Streamlit app
```

* **Data cleaning.** Cycle numbers are assigned before any row is dropped, so a failed measurement does not shift
  later cycles. Missing, aborted (< 0.3 Ah) and outlier capacities are removed and counted. Cells with fewer than
  30 valid cycles, or an initial capacity outside 1.5 to 2.1 Ah (different test protocol), are excluded from
  modelling. 16 of 34 cells are usable. Impossible impedance values (some raw rows hold numbers near 1e12) are dropped.
* **State of health** is capacity divided by the cell's own initial capacity (median of its first three cycles).
* **Forecast.** A random forest learns the typical aging curve from the other cells (capacity normalised by
  initial capacity, features: cycle and ambient temperature). It is blended 90/10 with a linear trend fitted to
  the recent cycles of the selected cell, anchored to the current level and forced to be non-increasing.
  The 10% weight was chosen by leave-one-battery-out search.
* **Uncertainty.** The band is the 80th percentile of absolute backtest errors on the other cells at the same
  forecast distance. RUL is reported with the range implied by the band.
* **Alerts.** Critical: limit reached or fewer than 15 cycles left. Warning: fewer than 35 cycles left, or a
  sudden drop (robust z-score on cycle-to-cycle change). Watch: within 5 points of the limit.

## Measured accuracy (leave-one-battery-out, 16 cells)

| Model | Mean absolute capacity error |
|---|---|
| Hybrid (used) | 0.043 Ah |
| Fleet forest only | 0.044 Ah |
| Online linear trend only | 0.078 Ah |
| Capacity held constant | 0.087 Ah |

* The hybrid halves the error of holding capacity constant. Its gain over the fleet forest alone is small.
* The 80% interval covers 86% of actual values on average, but only about half for cell B0006.
* RUL error for the 80% limit is about 22 cycles on average (11 cells reach that limit). Only 2 cells reach 70%,
  so life estimates for that limit are not statistically reliable.

## Limitations

* 18650 laboratory cells at constant current, not electric-vehicle packs.
* Small fleet: results can change noticeably when a single cell is added or removed.
* The accelerated-fade scenario is a simple multiplier, not a calibrated fast-charging model.
* Impedance is displayed but not used by the model yet. Using it is the most promising next step.

## Data

B. Saha and K. Goebel (2007). *Battery Data Set*. NASA Prognostics Data Repository, NASA Ames Research Center.
