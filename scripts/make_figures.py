"""Regenerate the figures used in the README:  python scripts/make_figures.py"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from pksim import OneCompartment, Regimen, Route, TwoCompartment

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


if __name__ == "__main__":
    routes()
    multiple_dosing()
    two_compartment()
    print("Figures written to", OUT)
