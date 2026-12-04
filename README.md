# pksim: pharmacokinetics simulator

[![tests](https://github.com/Prisco2/pk-simulator/actions/workflows/tests.yml/badge.svg)](https://github.com/Prisco2/pk-simulator/actions/workflows/tests.yml)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

A small Python library and interactive app for simulating how a drug moves through the body.
It solves **one- and two-compartment pharmacokinetic (PK) models** as systems of ordinary
differential equations, supports **IV bolus, IV infusion and oral dosing** with any number of
doses, and computes the standard exposure metrics (Cmax, Tmax, AUC, half-life).

The numerical solver is validated against the closed-form textbook solutions in the test suite.

![Streamlit app](docs/images/app_screenshot.png)

## Features

- **Models:** one-compartment and two-compartment (central + peripheral) with first-order elimination
- **Routes:** IV bolus, zero-order IV infusion, oral with first-order absorption (`ka`) and bioavailability (`F`)
- **Regimens:** single doses, repeated dosing every τ hours, loading doses, or any custom list of mixed doses
- **Analysis:** non-compartmental analysis (Cmax, Tmax, AUC by linear-up/log-down trapezoid, terminal λz and t½), mass balance, steady-state formulas
- **Interactive app:** Streamlit + Plotly, with a therapeutic window, time-in-window metrics, log axis, curve pinning for side-by-side comparison, and CSV export
- **Walkthrough notebook** that builds the theory step by step
- **Tests** that check the ODE solver against analytical solutions, superposition, accumulation and mass balance

## Quick start

```bash
git clone https://github.com/Prisco2/pk-simulator.git
cd pk-simulator
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e ".[app,dev]"

streamlit run app/streamlit_app.py    # interactive simulator
pytest                                # run the tests
jupyter lab examples/pk_walkthrough.ipynb
```

## Using the library

```python
from pksim import OneCompartment, TwoCompartment, Regimen, Dose, Route

# 100 mg orally every 12 h for 5 days
model = OneCompartment(CL=5, V=50, ka=1.0, F=0.8)       # L/h, L, 1/h
regimen = Regimen.repeated(100, interval=12, n_doses=10, route="oral")
result = model.simulate(regimen, t_end=144)

result.time, result.concentration       # numpy arrays (h, mg/L)
print(result.nca(start=108, end=120))  # metrics over one steady-state interval

# Two-compartment model, mixed regimen
two = TwoCompartment(CL=4, V1=20, Q=10, V2=60)
mixed = Regimen([
    Dose(0, 200, Route.IV_BOLUS),
    Dose(12, 300, Route.INFUSION, duration=2),
])
res = two.simulate(mixed, t_end=72)
alpha, beta = two.macro_constants
```

Units are mg, L, h and mg/L throughout.

## The math

### Compartments

The model tracks the drug **amount** in up to three compartments: an absorption depot
$A_g$ (gut), the central compartment $A_1$ (plasma, where concentration is measured) and a
peripheral compartment $A_2$ (slowly equilibrating tissue). With micro-constants

$$k_{10} = \frac{CL}{V_1}, \qquad k_{12} = \frac{Q}{V_1}, \qquad k_{21} = \frac{Q}{V_2},$$

the system is

$$
\begin{aligned}
\frac{dA_g}{dt} &= -k_a A_g \\
\frac{dA_1}{dt} &= k_a A_g - (k_{10} + k_{12})\,A_1 + k_{21} A_2 + R(t) \\
\frac{dA_2}{dt} &= k_{12} A_1 - k_{21} A_2
\end{aligned}
\qquad\qquad C(t) = \frac{A_1(t)}{V_1}
$$

The one-compartment model is the special case $Q = 0$.

Dosing enters in three ways:

| Route | Effect on the state |
|---|---|
| IV bolus | $A_1 \leftarrow A_1 + D$ at the dose time |
| IV infusion over $T$ h | constant input $R(t) = D/T$ while it runs |
| Oral | $A_g \leftarrow A_g + F \cdot D$ at the dose time |

### How it is solved

The time axis is split at every instant the input changes (each dose, and the end of each
infusion). On each piece the input is constant, so the system is a smooth linear ODE, which
is integrated with `scipy.integrate.solve_ivp` (LSODA, `rtol=1e-8`). Bolus and oral doses are
added to the state between pieces. This keeps the solver from stepping over sharp dose events,
and it extends naturally to nonlinear models later.

### Closed-form checks

For a single dose the one-compartment model has textbook solutions, with $k = CL/V$:

$$
\begin{aligned}
\text{IV bolus:}\quad & C(t) = \frac{D}{V} e^{-kt} \\
\text{Infusion } (t \le T):\quad & C(t) = \frac{R}{CL}\left(1 - e^{-kt}\right) \\
\text{Oral (Bateman):}\quad & C(t) = \frac{F D k_a}{V (k_a - k)}\left(e^{-kt} - e^{-k_a t}\right)
\end{aligned}
$$

and after a two-compartment bolus the curve is bi-exponential,
$C(t) = A e^{-\alpha t} + B e^{-\beta t}$, where $\alpha, \beta$ are the roots of
$s^2 + (k_{10} + k_{12} + k_{21})s + k_{10}k_{21} = 0$.

For repeated dosing every $\tau$ hours:

$$
R_{acc} = \frac{1}{1 - e^{-k\tau}}, \qquad
C_{ss,avg} = \frac{F \cdot D}{CL \cdot \tau}, \qquad
D_{loading} = D \cdot R_{acc}
$$

The tests check the ODE solver against every one of these (agreement to about $10^{-5}$ relative).

## Figures

Regenerate with `python scripts/make_figures.py`.

| Routes of administration | Multiple dosing and loading dose |
|---|---|
| ![routes](docs/images/routes.png) | ![multiple dosing](docs/images/multiple_dosing.png) |

![two-compartment](docs/images/two_compartment.png)

On a log axis the two-compartment curve shows its two phases: fast distribution into tissue
(α), then slow elimination (β). The one-compartment model with the same total volume misses
the early peak entirely.

## Project layout

```
pk-simulator/
├── src/pksim/
│   ├── models.py        # OneCompartment, TwoCompartment, ODE solver
│   ├── dosing.py        # Dose, Regimen, Route
│   ├── nca.py           # Cmax, Tmax, AUC, terminal half-life
│   └── analytical.py    # closed-form solutions and steady-state formulas
├── app/streamlit_app.py # interactive simulator
├── examples/pk_walkthrough.ipynb
├── scripts/make_figures.py
├── tests/               # solver validation and app smoke tests
└── docs/images/
```

## Validation

| Test | What it checks |
|---|---|
| `test_one_cpt_*_matches_*` | ODE vs closed-form solutions for bolus, infusion and oral |
| `test_two_cpt_bolus_matches_biexponential` | ODE vs $Ae^{-\alpha t} + Be^{-\beta t}$ |
| `test_superposition_of_multiple_doses` | Linear PK: multiple doses equal the sum of shifted single doses |
| `test_steady_state_average_concentration` | $C_{ss,avg} = FD/(CL\,\tau)$ |
| `test_accumulation_ratio` | Peak accumulation equals $1/(1-e^{-k\tau})$ |
| `test_mass_balance` | Dose in = drug in body + eliminated, and eliminated = $CL \cdot AUC$ |

## Ideas for extending it

- Michaelis-Menten (saturable) elimination, e.g. for phenytoin-like kinetics
- Fitting model parameters to concentration data with `scipy.optimize.least_squares`
- Population variability: sample CL and V from log-normal distributions and plot prediction intervals
- A pharmacodynamic (Emax) model driven by the simulated concentration
- Three-compartment and lag-time absorption models

## Disclaimer

This is an educational project. It is not validated for clinical use and must not be used
to make dosing decisions for patients.

## License

[MIT](LICENSE)
