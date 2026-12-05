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
from plotly.subplots import make_subplots

try:
    import pksim
except ModuleNotFoundError:  # running from a checkout without `pip install -e .`
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    import pksim

from pksim import (
    EmaxModel,
    OneCompartment,
    Regimen,
    Route,
    ThreeCompartment,
    TwoCompartment,
    fit,
    simulate_population,
)

st.set_page_config(page_title="PK Simulator", page_icon="💊", layout="wide")

ROUTES = {"IV bolus": Route.IV_BOLUS, "IV infusion": Route.INFUSION, "Oral": Route.ORAL}
STRUCTURES = ["One-compartment", "Two-compartment", "Three-compartment"]
PALETTE = ["#2a6fdb", "#e07a1f", "#2a9d8f", "#c2417a", "#7b5cd6", "#6b7280"]
BAND = "rgba(42,111,219,{a})"


def base_layout(fig: go.Figure, y_title: str, height: int = 440) -> go.Figure:
    fig.update_layout(
        height=height,
        margin={"l": 10, "r": 10, "t": 30, "b": 10},
        xaxis_title="Time (h)",
        yaxis_title=y_title,
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "x": 0},
        hovermode="x unified",
    )
    return fig


def add_window(fig: go.Figure, mec: float, mtc: float) -> None:
    if mtc > mec:
        fig.add_hrect(y0=mec, y1=mtc, fillcolor="#2a9d8f", opacity=0.12, line_width=0,
                      annotation_text="therapeutic window", annotation_position="top left")
        fig.add_hline(y=mtc, line_dash="dot", line_color="#c2417a",
                      annotation_text="MTC", annotation_position="bottom right")
        fig.add_hline(y=mec, line_dash="dot", line_color="#2a9d8f",
                      annotation_text="MEC", annotation_position="bottom right")


# =========================================================================== sidebar
with st.sidebar:
    st.header("Model")
    structure = st.selectbox("Structure", STRUCTURES)
    CL = st.slider("Linear clearance CL (L/h)", 0.0, 30.0, 5.0, 0.5,
                   help="First-order elimination. Set to 0 for pure Michaelis-Menten.")
    if structure == "One-compartment":
        V1 = st.slider("Volume V (L)", 5.0, 300.0, 50.0, 5.0)
    else:
        V1 = st.slider("Central volume V1 (L)", 2.0, 200.0, 20.0, 1.0)
        Q = st.slider("Inter-compartmental clearance Q (L/h)", 0.5, 50.0, 10.0, 0.5)
        V2 = st.slider("Peripheral volume V2 (L)", 5.0, 500.0, 60.0, 5.0)
    if structure == "Three-compartment":
        Q3 = st.slider("Deep clearance Q3 (L/h)", 0.1, 20.0, 1.0, 0.1)
        V3 = st.slider("Deep volume V3 (L)", 10.0, 1000.0, 200.0, 10.0)

    saturable = st.toggle("Saturable (Michaelis-Menten) elimination", value=False,
                          help="Adds Vmax·C/(Km + C) to the elimination rate")
    Vmax, Km = 0.0, 1.0
    if saturable:
        Vmax = st.slider("Vmax (mg/h)", 1.0, 100.0, 20.0, 1.0)
        Km = st.slider("Km (mg/L)", 0.1, 20.0, 2.0, 0.1)
    if CL == 0 and Vmax == 0:
        st.error("The drug needs a way out: set CL > 0 or turn on saturable elimination.")
        st.stop()

    st.header("Dosing")
    route_label = st.selectbox("Route", list(ROUTES))
    route = ROUTES[route_label]
    dose = st.number_input("Dose (mg)", 1.0, 5000.0, 100.0, 10.0)
    duration = None
    ka, F, tlag = 1.0, 1.0, 0.0
    if route is Route.INFUSION:
        duration = st.slider("Infusion duration (h)", 0.25, 24.0, 1.0, 0.25)
    if route is Route.ORAL:
        ka = st.slider("Absorption rate ka (1/h)", 0.05, 5.0, 1.0, 0.05)
        F = st.slider("Bioavailability F", 0.05, 1.0, 0.8, 0.05)
        tlag = st.slider("Absorption lag time (h)", 0.0, 4.0, 0.0, 0.25,
                         help="Delay before absorption starts, e.g. tablet disintegration")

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
        else (0.0, 0.0)
    )

# =========================================================================== model
common = {"ka": ka, "F": F, "tlag": tlag, "Vmax": Vmax, "Km": Km}
if structure == "One-compartment":
    model = OneCompartment(CL=CL, V=V1, **common)
elif structure == "Two-compartment":
    model = TwoCompartment(CL=CL, V1=V1, Q=Q, V2=V2, **common)
else:
    model = ThreeCompartment(CL=CL, V1=V1, Q=Q, V2=V2, Q3=Q3, V3=V3, **common)

regimen = Regimen.repeated(dose, tau, n_doses, route=route, duration=duration,
                           loading_dose=loading)
res = model.simulate(regimen, t_end=t_end, n_points=3001)
label = f"{structure.split('-')[0]}-cpt · {route_label} {dose:g} mg × {n_doses} q{tau:g}h"
if saturable:
    label += " · MM"

if "pinned" not in st.session_state:
    st.session_state.pinned = []

# =========================================================================== header
st.title("💊 Pharmacokinetics simulator")
st.caption(
    "Compartment models solved as ODEs. Move the sliders to see how clearance, volume, "
    "absorption and the dosing schedule shape the plasma concentration curve, then explore "
    "drug effect, patient-to-patient variability, and fitting a model to data."
)

tab_sim, tab_pd, tab_pop, tab_fit, tab_theory = st.tabs(
    ["📈 Concentration", "🎯 Effect (PD)", "👥 Population", "🧪 Fit your data", "📐 Equations"]
)

# =========================================================================== concentration
with tab_sim:
    whole = res.nca()
    last_start = regimen.doses[-1].time
    last = res.nca(start=last_start, end=min(last_start + tau, t_end)) if n_doses > 1 else whole
    # Low-concentration limit: saturable elimination acts like CL + Vmax/Km.
    lin = model.replace(CL=CL + Vmax / Km, Vmax=0.0) if saturable else model
    if isinstance(lin, OneCompartment):
        t_half = lin.half_life
    elif isinstance(lin, TwoCompartment):
        t_half = lin.beta_half_life
    else:
        t_half = lin.terminal_half_life
    css_avg = pksim.analytical.css_average(dose, tau, CL, F) if CL > 0 else float("nan")

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Cmax", f"{whole.cmax:.2f} mg/L", help="Highest concentration over the run")
    c2.metric("Tmax", f"{whole.tmax:.1f} h")
    c3.metric("AUC₀₋ₜ", f"{whole.auc:.1f} mg·h/L", help="Linear-up / log-down trapezoid")
    c4.metric("Terminal t½", f"{t_half:.1f} h",
              help="Linear part of the model; with saturable elimination, the "
                   "low-concentration limit")
    c5.metric(
        "Css,avg (theory)",
        f"{css_avg:.2f} mg/L" if n_doses > 1 and model.is_linear else "–",
        help="F·Dose / (CL·τ): the average once steady state is reached (linear models only)",
    )

    if show_window:
        c = res.concentration
        dt = np.diff(res.time)
        span = res.time[-1] - res.time[0]
        pct_in = 100 * np.sum(((c[:-1] >= mec) & (c[:-1] <= mtc)) * dt) / span
        pct_above = 100 * np.sum((c[:-1] > mtc) * dt) / span
        d1, d2, d3 = st.columns(3)
        d1.metric("Time in therapeutic window", f"{pct_in:.0f}%")
        d2.metric("Time above MTC (toxic)", f"{pct_above:.0f}%")
        d3.metric("Last-interval trough", f"{last.cmin:.2f} mg/L")

    if saturable and CL == 0 and n_doses > 1:
        if (F if route is Route.ORAL else 1.0) * dose / tau >= Vmax:
            st.warning("Average dosing rate ≥ Vmax: elimination is saturated, so the drug "
                       "keeps accumulating and never reaches steady state.")

    fig = go.Figure()
    if show_window:
        add_window(fig, mec, mtc)
    for i, p in enumerate(st.session_state.pinned):
        fig.add_trace(go.Scatter(
            x=p["t"], y=p["c"], name=p["label"], mode="lines",
            line={"color": PALETTE[(i + 1) % len(PALETTE)], "width": 1.6, "dash": "dash"}))
    fig.add_trace(go.Scatter(x=res.time, y=res.concentration, name=label, mode="lines",
                             line={"color": PALETTE[0], "width": 2.6}))
    for d in regimen:
        fig.add_vline(x=d.time, line_width=1, line_color="rgba(120,120,120,0.35)")
    base_layout(fig, "Plasma concentration (mg/L)", 480)
    if log_y:
        ymin = max(res.concentration[res.concentration > 0].min(), whole.cmax * 1e-4)
        fig.update_yaxes(type="log", range=[np.log10(ymin), np.log10(whole.cmax * 2)])
    st.plotly_chart(fig, width="stretch")

    b1, b2, b3, _ = st.columns([1, 1, 1, 3])
    if b1.button("📌 Pin this curve", help="Keep it on the plot to compare against new settings"):
        st.session_state.pinned.append({"t": res.time, "c": res.concentration, "label": label})
        st.rerun()
    if b2.button("Clear pinned", disabled=not st.session_state.pinned):
        st.session_state.pinned = []
        st.rerun()
    b3.download_button("⬇️ CSV", pd.DataFrame(res.to_dict()).to_csv(index=False),
                       "pk_simulation.csv", "text/csv")

    with st.expander("Drug amount in each compartment"):
        fig2 = go.Figure()
        names = [
            ("gut", "Gut (absorption depot)"),
            ("central", "Central"),
            ("peripheral", "Peripheral"),
            ("peripheral2", "Deep peripheral"),
        ]
        for (attr, name), color in zip(names, PALETTE):
            y = getattr(res, attr)
            if np.any(y > 1e-9):
                fig2.add_trace(go.Scatter(x=res.time, y=y, name=name, line={"color": color}))
        fig2.add_trace(go.Scatter(x=res.time, y=res.eliminated(), name="Eliminated (cumulative)",
                                  line={"color": PALETTE[5], "dash": "dot"}))
        st.plotly_chart(base_layout(fig2, "Amount (mg)", 360), width="stretch")

# =========================================================================== PD
with tab_pd:
    st.markdown(
        "The **sigmoid Emax model** turns concentration into effect: "
        "$E = E_0 + E_{max}\\,C^n/(EC_{50}^n + C^n)$. With an **effect compartment**, "
        "the effect follows a delayed concentration $C_e$, where "
        "$dC_e/dt = k_{e0}(C - C_e)$, which produces hysteresis."
    )
    p1, p2, p3, p4, p5 = st.columns(5)
    E0 = p1.number_input("Baseline E0", -100.0, 100.0, 0.0, 1.0)
    Emax = p2.number_input("Emax", -200.0, 200.0, 100.0, 5.0,
                           help="Negative values model inhibition")
    EC50 = p3.number_input("EC50 (mg/L)", 0.01, 50.0, 1.5, 0.1)
    hill = p4.number_input("Hill coefficient n", 0.2, 6.0, 1.0, 0.1)
    use_ke0 = p5.toggle("Effect compartment", value=True)
    ke0 = st.slider("ke0 (1/h)", 0.02, 5.0, 0.3, 0.02) if use_ke0 else None

    pd_model = EmaxModel(Emax=Emax, EC50=EC50, E0=E0, hill=hill, ke0=ke0)
    ce = pd_model.effect_site(res.time, res.concentration)
    effect = pd_model.effect(ce)

    q1, q2, q3 = st.columns(3)
    q1.metric("Peak effect", f"{effect.max():.1f}")
    q2.metric("Time of peak effect", f"{res.time[np.argmax(effect)]:.1f} h",
              help=f"Plasma peak at {res.time[np.argmax(res.concentration)]:.1f} h")
    q3.metric("Effect at end of run", f"{effect[-1]:.1f}")

    g1, g2 = st.columns(2)
    figc = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.08,
                         row_heights=[0.5, 0.5])
    figc.add_trace(go.Scatter(x=res.time, y=res.concentration, name="Plasma C",
                              line={"color": PALETTE[0]}), row=1, col=1)
    if ke0 is not None:
        figc.add_trace(go.Scatter(x=res.time, y=ce, name="Effect site Ce",
                                  line={"color": PALETTE[1], "dash": "dash"}), row=1, col=1)
    figc.add_trace(go.Scatter(x=res.time, y=effect, name="Effect",
                              line={"color": PALETTE[3], "width": 2.4}), row=2, col=1)
    figc.update_layout(height=460, margin={"l": 10, "r": 10, "t": 30, "b": 10},
                       legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "x": 0},
                       hovermode="x unified")
    figc.update_yaxes(title_text="Conc. (mg/L)", row=1, col=1)
    figc.update_yaxes(title_text="Effect", row=2, col=1)
    figc.update_xaxes(title_text="Time (h)", row=2, col=1)
    g1.plotly_chart(figc, width="stretch")

    figh = go.Figure()
    figh.add_trace(go.Scatter(x=res.concentration, y=effect, mode="lines",
                              name="observed loop", line={"color": PALETTE[3]}))
    cgrid = np.linspace(0, max(res.concentration.max(), EC50 * 3), 200)
    figh.add_trace(go.Scatter(x=cgrid, y=pd_model.effect(cgrid), mode="lines",
                              name="steady-state Emax curve",
                              line={"color": PALETTE[5], "dash": "dot"}))
    figh.update_layout(height=460, margin={"l": 10, "r": 10, "t": 30, "b": 10},
                       xaxis_title="Plasma concentration (mg/L)", yaxis_title="Effect",
                       legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "x": 0})
    g2.plotly_chart(figh, width="stretch")
    st.caption("Right: plotting effect against plasma concentration traces a loop "
               "(counter-clockwise hysteresis) when the effect site lags behind plasma.")

# =========================================================================== population
with tab_pop:
    st.markdown(
        "Real patients differ. Each virtual patient gets parameters "
        "$P_i = P_{typ}\\,e^{\\eta_i}$ with $\\eta_i \\sim N(0, \\omega^2)$ (log-normal), "
        "and the shaded bands show the spread of concentrations across the population."
    )
    v_name = "V" if structure == "One-compartment" else "V1"
    r1, r2, r3, r4 = st.columns(4)
    cv_cl = r1.slider("CV of CL (%)", 0, 80, 30, 5)
    cv_v = r2.slider(f"CV of {v_name} (%)", 0, 80, 20, 5)
    cv_ka = r3.slider("CV of ka (%)", 0, 80, 40, 5, disabled=route is not Route.ORAL)
    n_sub = r4.select_slider("Virtual patients", [50, 100, 200, 500, 1000], 200)
    seed = st.number_input("Random seed", 0, 10_000, 42)

    cv = {}
    if cv_cl and CL > 0:
        cv["CL"] = cv_cl / 100
    if cv_cl and saturable:
        cv["Vmax"] = cv_cl / 100
    if cv_v:
        cv[v_name] = cv_v / 100
    if cv_ka and route is Route.ORAL:
        cv["ka"] = cv_ka / 100

    if not cv:
        st.info("Set at least one CV above 0 to simulate variability.")
    else:
        @st.cache_data(show_spinner="Simulating virtual patients…")
        def run_population(model_repr, regimen_repr, cv_items, n, t_end, seed):
            return simulate_population(model, regimen, dict(cv_items), n_subjects=n,
                                       t_end=t_end, n_points=481, seed=seed)

        pop = run_population(repr(model), repr(regimen), tuple(cv.items()), n_sub, t_end,
                             int(seed))
        p5, p25, p50, p75, p95 = pop.percentiles((5, 25, 50, 75, 95))

        figp = go.Figure()
        if show_window:
            add_window(figp, mec, mtc)
        for i in range(min(30, pop.n_subjects)):
            figp.add_trace(go.Scatter(x=pop.time, y=pop.concentrations[i], mode="lines",
                                      line={"color": "rgba(107,114,128,0.18)", "width": 1},
                                      hoverinfo="skip", showlegend=i == 0,
                                      name="individual patients"))
        figp.add_trace(go.Scatter(x=pop.time, y=p95, line={"width": 0}, showlegend=False,
                                  hoverinfo="skip"))
        figp.add_trace(go.Scatter(x=pop.time, y=p5, fill="tonexty", line={"width": 0},
                                  fillcolor=BAND.format(a=0.15), name="5th–95th percentile"))
        figp.add_trace(go.Scatter(x=pop.time, y=p75, line={"width": 0}, showlegend=False,
                                  hoverinfo="skip"))
        figp.add_trace(go.Scatter(x=pop.time, y=p25, fill="tonexty", line={"width": 0},
                                  fillcolor=BAND.format(a=0.3), name="25th–75th percentile"))
        figp.add_trace(go.Scatter(x=pop.time, y=p50, name="median",
                                  line={"color": PALETTE[0], "width": 2.4}))
        st.plotly_chart(base_layout(figp, "Plasma concentration (mg/L)", 460), width="stretch")

        if show_window:
            if n_doses > 1:  # last sample before the final dose
                i_trough = max(int(np.searchsorted(pop.time, regimen.doses[-1].time)) - 1, 0)
            else:
                i_trough = -1
            pta = float(np.mean(pop.concentrations[:, i_trough] >= mec))
            peak_tox = float(np.mean(pop.concentrations.max(axis=1) > mtc))
            in_win = pop.fraction_in_window(mec, mtc, 0, t_end)
            s1, s2, s3 = st.columns(3)
            s1.metric("Trough ≥ MEC before last dose", f"{100 * pta:.0f}% of patients",
                      help="Probability of target attainment")
            s2.metric("Ever above MTC", f"{100 * peak_tox:.0f}% of patients")
            s3.metric("Median time in window", f"{100 * np.median(in_win):.0f}%")

        with st.expander("Sampled parameters"):
            st.dataframe(pd.DataFrame(pop.params).describe(percentiles=[0.05, 0.5, 0.95])
                         .T.round(3))

# =========================================================================== fitting
EXAMPLE_DATA = pd.DataFrame({
    "time_h": [0.5, 1, 1.5, 2, 3, 4, 6, 8, 12, 16, 24],
    "conc_mg_per_L": [1.077, 1.02, 1.582, 1.501, 1.488, 1.414, 0.977, 0.958, 0.603, 0.614, 0.202],
})

with tab_fit:
    st.markdown(
        "Paste or type measured concentrations. The model, route and doses from the sidebar "
        "are used, with the current slider values as starting guesses. The fit minimises "
        "(weighted) squared residuals with `scipy.optimize.least_squares`."
    )
    f1, f2 = st.columns([1, 2])
    with f1:
        up = st.file_uploader("CSV with columns time_h, conc_mg_per_L", type="csv")
        start = pd.read_csv(up) if up is not None else EXAMPLE_DATA
        data = st.data_editor(start, num_rows="dynamic", width="stretch", key="fit_data")
        if up is None:
            st.caption("Example data: one 100 mg oral dose, simulated with CL = 4 L/h, "
                       "V = 40 L, ka = 1.2 /h, F = 0.8 plus 10% noise. Set the sidebar to a "
                       "single oral dose, fit, and see how close you get.")
    with f2:
        def relevant(p: str) -> bool:
            if p in ("ka", "F", "tlag"):
                return route is Route.ORAL
            if p in ("Vmax", "Km"):
                return saturable
            return p != "CL" or CL > 0

        candidates = [p for p in model.param_names if relevant(p)]
        default = [p for p in ("CL", "V", "V1", "ka") if p in candidates]
        to_fit = st.multiselect("Parameters to estimate", candidates, default=default)
        error = st.radio("Residual error model", ["proportional", "additive"], horizontal=True)
        go_fit = st.button("Fit model", type="primary", disabled=not to_fit)

    clean = data.dropna()
    clean = clean[(clean.iloc[:, 0] >= 0) & (clean.iloc[:, 1] > 0)] if len(clean) else clean
    if go_fit:
        try:
            st.session_state.fit = fit(model, regimen, clean.iloc[:, 0].to_numpy(float),
                                       clean.iloc[:, 1].to_numpy(float), to_fit, error=error)
        except ValueError as exc:
            st.session_state.fit = None
            st.error(str(exc))

    result = st.session_state.get("fit")
    if result is not None:
        fr = result.model.simulate(regimen, t_end=max(t_end, float(clean.iloc[:, 0].max())))
        figf = go.Figure()
        figf.add_trace(go.Scatter(x=fr.time, y=fr.concentration, name="fitted model",
                                  line={"color": PALETTE[0], "width": 2.4}))
        figf.add_trace(go.Scatter(x=clean.iloc[:, 0], y=clean.iloc[:, 1], mode="markers",
                                  name="observed", marker={"color": PALETTE[1], "size": 9}))
        if log_y:
            figf.update_yaxes(type="log")
        h1, h2 = st.columns([3, 2])
        h1.plotly_chart(base_layout(figf, "Concentration (mg/L)", 400), width="stretch")
        ci = result.ci95()
        table = pd.DataFrame({
            "estimate": result.estimates,
            "RSE %": {k: 100 * v for k, v in result.rse.items()},
            "95% CI low": {k: v[0] for k, v in ci.items()},
            "95% CI high": {k: v[1] for k, v in ci.items()},
        })
        h2.dataframe(table.style.format("{:.3g}"), width="stretch")
        h2.caption(f"σ = {result.sigma:.3g} ({error}), AIC = {result.aic:.1f}. "
                   "RSE above ~50% means the data cannot pin that parameter down.")
        if not result.success:
            h2.warning(result.message)
        figr = go.Figure()
        figr.add_trace(go.Scatter(x=result.predicted, y=result.residuals, mode="markers",
                                  marker={"color": PALETTE[3], "size": 8}, name="residual"))
        figr.add_hline(y=0, line_color="gray")
        figr.update_layout(height=260, margin={"l": 10, "r": 10, "t": 30, "b": 10},
                           xaxis_title="Predicted (mg/L)", yaxis_title="Observed − predicted",
                           title={"text": "Residuals: look for trends, not just size",
                                  "font": {"size": 13}})
        h2.plotly_chart(figr, width="stretch")

# =========================================================================== equations
with tab_theory:
    st.markdown("Amounts $A_g$ (gut), $A_1$ (central), $A_2$ and $A_3$ (peripheral), with "
                "$k_{10}=CL/V_1$, $k_{12}=Q/V_1$, $k_{21}=Q/V_2$, $k_{13}=Q_3/V_1$, "
                "$k_{31}=Q_3/V_3$ and $C = A_1/V_1$:")
    st.latex(r"\frac{dA_g}{dt} = -k_a A_g")
    st.latex(r"\frac{dA_1}{dt} = k_a A_g - (k_{10}+k_{12}+k_{13})A_1 + k_{21}A_2 + k_{31}A_3"
             r" - \frac{V_{max}\,C}{K_m + C} + R(t)")
    st.latex(r"\frac{dA_2}{dt} = k_{12}A_1 - k_{21}A_2, \qquad "
             r"\frac{dA_3}{dt} = k_{13}A_1 - k_{31}A_3")
    st.markdown(
        "An IV bolus adds the dose to $A_1$ instantly; an oral dose adds $F\\cdot$dose to "
        "$A_g$ after the lag time; an infusion adds a constant rate $R = \\text{dose}/T$ while "
        "it runs. Fewer compartments are the special cases $Q_3 = 0$ and $Q = 0$, and linear "
        "kinetics is $V_{max} = 0$."
    )
    st.markdown(f"**Current model:** `{model!r}`")

st.caption("Educational tool, not for clinical decisions.")
