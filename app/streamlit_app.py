"""Interactive pharmacokinetics simulator.

Run with:  streamlit run app/streamlit_app.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

try:
    import pksim
except ModuleNotFoundError:  # running from a checkout without `pip install -e .`
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    import pksim

from pksim import OneCompartment, Regimen, Route, TwoCompartment

st.set_page_config(page_title="PK Simulator", page_icon="💊", layout="wide")

ROUTES = {
    "IV bolus": Route.IV_BOLUS,
    "IV infusion": Route.INFUSION,
    "Oral": Route.ORAL,
}
PALETTE = ["#2a6fdb", "#e07a1f", "#2a9d8f", "#c2417a", "#7b5cd6", "#6b7280"]

# --------------------------------------------------------------------------- sidebar
with st.sidebar:
    st.header("Model")
    model_kind = st.radio("Structure", ["One-compartment", "Two-compartment"], horizontal=True)
    CL = st.slider("Clearance CL (L/h)", 0.5, 30.0, 5.0, 0.5)
    if model_kind == "One-compartment":
        V1 = st.slider("Volume V (L)", 5.0, 300.0, 50.0, 5.0)
        Q, V2 = 0.0, 1.0
    else:
        V1 = st.slider("Central volume V1 (L)", 5.0, 200.0, 20.0, 5.0)
        Q = st.slider("Inter-compartmental clearance Q (L/h)", 0.5, 50.0, 10.0, 0.5)
        V2 = st.slider("Peripheral volume V2 (L)", 5.0, 500.0, 60.0, 5.0)

    st.header("Dosing")
    route_label = st.selectbox("Route", list(ROUTES))
    route = ROUTES[route_label]
    dose = st.number_input("Dose (mg)", 1.0, 5000.0, 100.0, 10.0)
    duration = None
    ka, F = 1.0, 1.0
    if route is Route.INFUSION:
        duration = st.slider("Infusion duration (h)", 0.25, 24.0, 1.0, 0.25)
    if route is Route.ORAL:
        ka = st.slider("Absorption rate ka (1/h)", 0.05, 5.0, 1.0, 0.05)
        F = st.slider("Bioavailability F", 0.05, 1.0, 0.8, 0.05)

    n_doses = st.slider("Number of doses", 1, 30, 5)
    tau = st.slider("Dosing interval τ (h)", 1.0, 48.0, 12.0, 1.0, disabled=n_doses == 1)
    if duration is not None and n_doses > 1 and duration > tau:
        st.warning("Infusion longer than the interval; shortened to τ.")
        duration = tau
    use_loading = st.checkbox("Loading dose", value=False, disabled=n_doses == 1)
    loading = (
        st.number_input("Loading dose (mg)", 1.0, 10000.0, 2 * dose, 10.0)
        if use_loading and n_doses > 1
        else None
    )

    st.header("Display")
    default_end = float((n_doses - 1) * tau + 36)
    t_end = st.slider("Simulate until (h)", 6.0, 720.0, min(default_end, 720.0), 6.0)
    log_y = st.toggle("Log concentration axis", value=False)
    show_window = st.toggle("Therapeutic window", value=True)
    mec, mtc = (
        st.slider("MEC / MTC (mg/L)", 0.0, 20.0, (1.0, 4.0), 0.1)
        if show_window
        else (None, None)
    )

# --------------------------------------------------------------------------- simulate
if model_kind == "One-compartment":
    model = OneCompartment(CL=CL, V=V1, ka=ka, F=F)
else:
    model = TwoCompartment(CL=CL, V1=V1, Q=Q, V2=V2, ka=ka, F=F)

regimen = Regimen.repeated(
    dose, tau, n_doses, route=route, duration=duration, loading_dose=loading
)
res = model.simulate(regimen, t_end=t_end, n_points=3001)
label = f"{model_kind[:3]}-cpt · {route_label} {dose:g} mg × {n_doses} q{tau:g}h"

if "pinned" not in st.session_state:
    st.session_state.pinned = []

# --------------------------------------------------------------------------- header
st.title("💊 Pharmacokinetics simulator")
st.caption(
    "Compartment models solved as ODEs. Move the sliders to see how clearance, volume, "
    "absorption and the dosing schedule shape the plasma concentration curve."
)

# --------------------------------------------------------------------------- metrics
whole = res.nca()
last_start = regimen.doses[-1].time
last = res.nca(start=last_start, end=min(last_start + tau, t_end)) if n_doses > 1 else whole
if model_kind == "One-compartment":
    t_half = model.half_life
else:
    t_half = model.beta_half_life
css_avg = pksim.analytical.css_average(dose, tau, CL, F if route is Route.ORAL else 1.0)

c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Cmax", f"{whole.cmax:.2f} mg/L", help="Highest concentration over the run")
c2.metric("Tmax", f"{whole.tmax:.1f} h")
c3.metric("AUC₀₋ₜ", f"{whole.auc:.1f} mg·h/L", help="Linear-up / log-down trapezoid")
c4.metric("Terminal t½", f"{t_half:.1f} h", help="ln 2 / k (one-cpt) or ln 2 / β (two-cpt)")
c5.metric(
    "Css,avg (theory)",
    f"{css_avg:.2f} mg/L" if n_doses > 1 else "–",
    help="F·Dose / (CL·τ): the average once steady state is reached",
)

if show_window:
    c = res.concentration
    dt = np.diff(res.time)
    inside = ((c[:-1] >= mec) & (c[:-1] <= mtc)).astype(float)
    above = (c[:-1] > mtc).astype(float)
    pct_in = 100 * np.sum(inside * dt) / (res.time[-1] - res.time[0])
    pct_above = 100 * np.sum(above * dt) / (res.time[-1] - res.time[0])
    d1, d2, d3 = st.columns(3)
    d1.metric("Time in therapeutic window", f"{pct_in:.0f}%")
    d2.metric("Time above MTC (toxic)", f"{pct_above:.0f}%")
    d3.metric("Last-interval trough", f"{last.cmin:.2f} mg/L")

# --------------------------------------------------------------------------- plot
fig = go.Figure()
if show_window and mtc > mec:
    fig.add_hrect(y0=mec, y1=mtc, fillcolor="#2a9d8f", opacity=0.12, line_width=0,
                  annotation_text="therapeutic window", annotation_position="top left")
    fig.add_hline(y=mtc, line_dash="dot", line_color="#c2417a",
                  annotation_text="MTC", annotation_position="bottom right")
    fig.add_hline(y=mec, line_dash="dot", line_color="#2a9d8f",
                  annotation_text="MEC", annotation_position="bottom right")
for i, p in enumerate(st.session_state.pinned):
    fig.add_trace(go.Scatter(x=p["t"], y=p["c"], name=p["label"], mode="lines",
                             line=dict(color=PALETTE[(i + 1) % len(PALETTE)], width=1.6,
                                       dash="dash")))
fig.add_trace(go.Scatter(x=res.time, y=res.concentration, name=label, mode="lines",
                         line=dict(color=PALETTE[0], width=2.6)))
for d in regimen:
    fig.add_vline(x=d.time, line_width=1, line_color="rgba(120,120,120,0.35)")
fig.update_layout(
    height=480,
    margin=dict(l=10, r=10, t=30, b=10),
    xaxis_title="Time (h)",
    yaxis_title="Plasma concentration (mg/L)",
    legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
    hovermode="x unified",
)
if log_y:
    ymin = max(res.concentration[res.concentration > 0].min(), whole.cmax * 1e-4)
    fig.update_yaxes(type="log", range=[np.log10(ymin), np.log10(whole.cmax * 2)])
st.plotly_chart(fig, width="stretch")

b1, b2, b3, _ = st.columns([1, 1, 1, 3])
if b1.button("📌 Pin this curve", help="Keep it on the plot to compare against new settings"):
    st.session_state.pinned.append(
        {"t": res.time, "c": res.concentration, "label": label}
    )
    st.rerun()
if b2.button("Clear pinned", disabled=not st.session_state.pinned):
    st.session_state.pinned = []
    st.rerun()
df = pd.DataFrame(res.to_dict())
b3.download_button("⬇️ CSV", df.to_csv(index=False), "pk_simulation.csv", "text/csv")

# --------------------------------------------------------------------------- compartments
with st.expander("Drug amount in each compartment"):
    fig2 = go.Figure()
    names = [
        ("gut", "Gut (absorption depot)"),
        ("central", "Central"),
        ("peripheral", "Peripheral"),
    ]
    for (attr, name), color in zip(names, PALETTE):
        y = getattr(res, attr)
        if np.any(y > 1e-9):
            fig2.add_trace(go.Scatter(x=res.time, y=y, name=name, line=dict(color=color)))
    fig2.add_trace(go.Scatter(x=res.time, y=res.eliminated(), name="Eliminated (cumulative)",
                              line=dict(color=PALETTE[5], dash="dot")))
    fig2.update_layout(height=360, xaxis_title="Time (h)", yaxis_title="Amount (mg)",
                       margin=dict(l=10, r=10, t=10, b=10), hovermode="x unified")
    st.plotly_chart(fig2, width="stretch")

# --------------------------------------------------------------------------- theory
with st.expander("The model equations"):
    st.markdown("Amounts $A_g$ (gut), $A_1$ (central), $A_2$ (peripheral), with "
                "$k_{10}=CL/V_1$, $k_{12}=Q/V_1$, $k_{21}=Q/V_2$:")
    st.latex(r"\frac{dA_g}{dt} = -k_a A_g")
    st.latex(r"\frac{dA_1}{dt} = k_a A_g - (k_{10}+k_{12})A_1 + k_{21}A_2 + R(t)")
    st.latex(r"\frac{dA_2}{dt} = k_{12}A_1 - k_{21}A_2, \qquad C(t)=\frac{A_1}{V_1}")
    st.markdown(
        "An IV bolus adds the dose to $A_1$ instantly; an oral dose adds $F\\cdot$dose to "
        "$A_g$; an infusion adds a constant rate $R = \\text{dose}/T$ while it runs. "
        "The one-compartment model is the special case $Q = 0$."
    )
    st.markdown(f"**Current model:** `{model!r}`")

st.caption("Educational tool, not for clinical decisions.")
