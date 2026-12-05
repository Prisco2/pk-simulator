"""Regenerate the figures used in the README:  python scripts/make_figures.py"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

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

OUT = Path(__file__).resolve().parents[1] / "docs" / "images"
OUT.mkdir(parents=True, exist_ok=True)
COLORS = ["#2a6fdb", "#e07a1f", "#2a9d8f", "#c2417a"]

plt.rcParams.update({
    "figure.dpi": 150, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.alpha": 0.3, "font.size": 10,
})


def routes():
    m = OneCompartment(CL=5, V=50, ka=1.0, F=0.8)
    fig, ax = plt.subplots(figsize=(7, 4))
    cases = [
        ("IV bolus", Regimen.single(100, Route.IV_BOLUS)),
        ("IV infusion (4 h)", Regimen.single(100, Route.INFUSION, duration=4)),
        ("Oral (ka=1/h, F=0.8)", Regimen.single(100, Route.ORAL)),
    ]
    for (name, reg), c in zip(cases, COLORS):
        r = m.simulate(reg, t_end=36)
        ax.plot(r.time, r.concentration, color=c, lw=2, label=name)
    ax.set(xlabel="Time (h)", ylabel="Concentration (mg/L)",
           title="Single 100 mg dose, one-compartment model (CL=5 L/h, V=50 L)")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(OUT / "routes.png")


def multiple_dosing():
    m = OneCompartment(CL=5, V=50, ka=1.0, F=0.8)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.axhspan(1, 4, color=COLORS[2], alpha=0.12, label="therapeutic window")
    reg = Regimen.repeated(100, 12, 8, route="oral")
    r = m.simulate(reg, t_end=120)
    ax.plot(r.time, r.concentration, color=COLORS[0], lw=2, label="100 mg q12h")
    reg = Regimen.repeated(100, 12, 8, route="oral", loading_dose=200)
    r = m.simulate(reg, t_end=120)
    ax.plot(r.time, r.concentration, color=COLORS[1], lw=2, ls="--",
            label="with 200 mg loading dose")
    css = 0.8 * 100 / (5 * 12)
    ax.axhline(css, color="gray", lw=1, ls=":")
    ax.text(100, css + 0.08, r"$C_{ss,avg} = F\cdot D / (CL\cdot\tau)$", fontsize=9, color="gray")
    ax.set(xlabel="Time (h)", ylabel="Concentration (mg/L)",
           title="Oral multiple dosing: accumulation to steady state")
    ax.legend(frameon=False, loc="upper right")
    fig.tight_layout()
    fig.savefig(OUT / "multiple_dosing.png")


def two_compartment():
    one = OneCompartment(CL=4, V=80)
    two = TwoCompartment(CL=4, V1=20, Q=10, V2=60)
    t = np.linspace(0, 48, 1201)
    fig, ax = plt.subplots(figsize=(7, 4))
    for m, c, name in [(one, COLORS[0], "one-compartment (V=80 L)"),
                       (two, COLORS[3], "two-compartment (V1=20, V2=60 L)")]:
        r = m.simulate(Regimen.single(200), t_eval=t)
        ax.semilogy(r.time, r.concentration, color=c, lw=2, label=name)
    a, b = two.macro_constants
    ax.set(xlabel="Time (h)", ylabel="Concentration (mg/L, log scale)",
           title=f"IV bolus 200 mg: distribution (α={a:.2f}/h) then elimination (β={b:.3f}/h)")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(OUT / "two_compartment.png")


def michaelis_menten():
    lin = OneCompartment(CL=5, V=50)
    mm = OneCompartment(CL=0.5, V=50, Vmax=12, Km=2)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 4))
    for i, dose in enumerate([100, 200, 400]):
        r = mm.simulate(Regimen.single(dose), t_end=72)
        a1.plot(r.time, r.concentration, color=COLORS[i], lw=2, label=f"{dose} mg")
    a1.set(xlabel="Time (h)", ylabel="Concentration (mg/L)", yscale="log", ylim=(0.05, 12),
           title="Saturable elimination: decline is slow,\nthen speeds up as C falls below Km")
    a1.legend(frameon=False)
    doses = np.linspace(25, 500, 20)
    for m, c, name in [(lin, COLORS[0], "linear (CL=5 L/h)"),
                       (mm, COLORS[3], "Michaelis-Menten (Vmax=12 mg/h, Km=2 mg/L)")]:
        auc = [m.simulate(Regimen.single(d), t_end=400, n_points=4001).nca().auc for d in doses]
        a2.plot(doses, auc, "o-", color=c, ms=3, label=name)
    a2.set(xlabel="Dose (mg)", ylabel="AUC (mg·h/L)",
           title="Exposure rises faster than dose\nonce elimination saturates")
    a2.legend(frameon=False, loc="lower right", fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "michaelis_menten.png")


def population():
    model = OneCompartment(CL=5, V=50, ka=1.0, F=0.8)
    reg = Regimen.repeated(100, 12, 8, route="oral")
    pop = simulate_population(model, reg, {"CL": 0.3, "V": 0.2, "ka": 0.4}, n_subjects=500,
                              t_end=120, n_points=601, seed=1)
    p5, p25, p50, p75, p95 = pop.percentiles((5, 25, 50, 75, 95))
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.axhspan(1, 4, color=COLORS[2], alpha=0.12, label="therapeutic window")
    for i in range(25):
        ax.plot(pop.time, pop.concentrations[i], color="gray", lw=0.6, alpha=0.35)
    ax.fill_between(pop.time, p5, p95, color=COLORS[0], alpha=0.15, label="5th–95th percentile")
    ax.fill_between(pop.time, p25, p75, color=COLORS[0], alpha=0.3, label="25th–75th percentile")
    ax.plot(pop.time, p50, color=COLORS[0], lw=2, label="median")
    ax.set(xlabel="Time (h)", ylabel="Concentration (mg/L)",
           title="500 virtual patients, CV: CL 30%, V 20%, ka 40%")
    ax.legend(frameon=False, loc="upper right", fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "population.png")


def pharmacodynamics():
    r = OneCompartment(CL=5, V=50, ka=1.5).simulate(Regimen.single(200, "oral"), t_end=36,
                                                     n_points=1801)
    pd = EmaxModel(Emax=100, EC50=1.5, hill=2, ke0=0.25)
    ce = pd.effect_site(r.time, r.concentration)
    e = pd.effect(ce)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 4))
    a1.plot(r.time, r.concentration, color=COLORS[0], lw=2, label="plasma C")
    a1.plot(r.time, ce, color=COLORS[1], lw=2, ls="--", label="effect site Ce")
    a1.set(xlabel="Time (h)", ylabel="Concentration (mg/L)")
    ax2 = a1.twinx()
    ax2.plot(r.time, e, color=COLORS[3], lw=2, label="effect")
    ax2.set_ylabel("Effect (%)")
    ax2.spines["top"].set_visible(False)
    a1.legend(handles=a1.get_lines() + ax2.get_lines(), frameon=False, loc="center right")
    a1.set_title("Effect lags behind plasma concentration")
    a2.plot(r.concentration, e, color=COLORS[3], lw=2, label="effect vs plasma C")
    cg = np.linspace(0, r.concentration.max(), 100)
    a2.plot(cg, pd.effect(cg), color="gray", ls=":", label="Emax curve (equilibrium)")
    i = len(r.time) // 8
    a2.annotate("", xy=(r.concentration[i + 5], e[i + 5]), xytext=(r.concentration[i], e[i]),
                arrowprops={"arrowstyle": "->", "color": COLORS[3]})
    a2.set(xlabel="Plasma concentration (mg/L)", ylabel="Effect (%)",
           title="Hysteresis loop (sigmoid Emax, n=2)")
    a2.legend(frameon=False, loc="upper left")
    fig.tight_layout()
    fig.savefig(OUT / "pharmacodynamics.png")


def fitting():
    true = OneCompartment(CL=4, V=40, ka=1.2, F=0.8)
    reg = Regimen.single(100, "oral")
    t_obs = np.array([0.5, 1, 1.5, 2, 3, 4, 6, 8, 12, 16, 24])
    c_true = true.simulate(reg, t_eval=np.r_[0, t_obs]).concentration[1:]
    c_obs = c_true * np.exp(np.random.default_rng(3).normal(0, 0.1, t_obs.size))
    res = fit(OneCompartment(CL=10, V=100, ka=0.3, F=0.8), reg, t_obs, c_obs,
              params=["CL", "V", "ka"])
    r = res.model.simulate(reg, t_end=24)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(r.time, r.concentration, color=COLORS[0], lw=2, label="fitted model")
    ax.plot(t_obs, c_obs, "o", color=COLORS[1], label="observed (10% noise)")
    txt = "\n".join(f"{k} = {v:.3g}  (true {true.params[k]:g}, RSE {100 * res.rse[k]:.0f}%)"
                    for k, v in res.estimates.items())
    ax.text(0.98, 0.95, txt, transform=ax.transAxes, ha="right", va="top", fontsize=9,
            family="monospace")
    ax.set(xlabel="Time (h)", ylabel="Concentration (mg/L)",
           title="Least-squares fit of a one-compartment oral model")
    ax.legend(frameon=False, loc="center right")
    fig.tight_layout()
    fig.savefig(OUT / "fitting.png")


def three_compartment():
    m = ThreeCompartment(CL=1.6, V1=4.3, Q=1.6, V2=18.9, Q3=0.8, V3=238)
    r = m.simulate(Regimen.single(100, Route.INFUSION, duration=1), t_end=72, n_points=3001)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.semilogy(r.time, r.concentration, color=COLORS[3], lw=2)
    a, b, g = m.macro_constants
    ax.set(xlabel="Time (h)", ylabel="Concentration (mg/L, log)",
           title=f"Three-compartment model: three phases "
                 f"(t½ {np.log(2)/a:.1f} h, {np.log(2)/b:.1f} h, {np.log(2)/g:.0f} h)")
    fig.tight_layout()
    fig.savefig(OUT / "three_compartment.png")


if __name__ == "__main__":
    routes()
    multiple_dosing()
    two_compartment()
    three_compartment()
    michaelis_menten()
    population()
    pharmacodynamics()
    fitting()
    print("Figures written to", OUT)
