# pksim: pharmacokinetics simulator

[![tests](https://github.com/Prisco2/pk-simulator/actions/workflows/tests.yml/badge.svg)](https://github.com/Prisco2/pk-simulator/actions/workflows/tests.yml)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

A Python library and interactive app for simulating how a drug moves through the body and
what it does there. It solves **one-, two- and three-compartment pharmacokinetic (PK) models**
as systems of ordinary differential equations, with linear or **saturable (Michaelis-Menten)**
elimination, and supports **IV bolus, IV infusion and oral dosing** (with lag time) for any
number of doses. On top of that it links concentration to **drug effect (Emax PD model)**,
simulates **virtual patient populations**, and **fits models to measured data**.

The numerical solver is validated against closed-form textbook solutions and the matrix
exponential in the test suite.

![Streamlit app](docs/images/app_screenshot.png)

## Features

- **Models:** one-, two- and three-compartment, with first-order, Michaelis-Menten or mixed elimination
- **Routes:** IV bolus, zero-order IV infusion, oral with first-order absorption (`ka`), bioavailability (`F`) and lag time (`tlag`)
- **Regimens:** single doses, repeated dosing every τ hours, loading doses, or any custom list of mixed doses
- **Analysis:** non-compartmental analysis (Cmax, Tmax, AUC by linear-up/log-down trapezoid, terminal λz and t½), mass balance, steady-state formulas
- **Pharmacodynamics:** sigmoid Emax model with an optional effect compartment (`ke0`) for delayed effects and hysteresis
- **Population PK:** log-normal between-subject variability, prediction intervals, and probability of target attainment
- **Parameter estimation:** weighted least-squares fitting with standard errors and 95% confidence intervals
- **Interactive app** (Streamlit + Plotly) with tabs for concentration, effect, population and fitting, plus therapeutic window metrics, curve pinning and CSV export
- **Walkthrough notebook** that builds the theory step by step
- **71 tests** checking the solver against analytical solutions, superposition, accumulation and mass balance, plus fitting and population statistics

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
import numpy as np
from pksim import (OneCompartment, TwoCompartment, ThreeCompartment, Regimen, Dose, Route,
                   EmaxModel, simulate_population, fit)

# 100 mg orally every 12 h for 5 days, absorption starting 30 min after each dose
model = OneCompartment(CL=5, V=50, ka=1.0, F=0.8, tlag=0.5)   # L/h, L, 1/h, -, h
regimen = Regimen.repeated(100, interval=12, n_doses=10, route="oral")
result = model.simulate(regimen, t_end=144)
result.time, result.concentration       # numpy arrays (h, mg/L)
print(result.nca(start=108, end=120))  # metrics over one steady-state interval

# Two-compartment model, mixed regimen
two = TwoCompartment(CL=4, V1=20, Q=10, V2=60)
mixed = Regimen([Dose(0, 200, Route.IV_BOLUS), Dose(12, 300, Route.INFUSION, duration=2)])
res = two.simulate(mixed, t_end=72)

# Saturable elimination (phenytoin-like): exposure grows faster than dose
mm = OneCompartment(CL=0, V=50, Vmax=20, Km=2)

# Three compartments: central, shallow and deep tissue
three = ThreeCompartment(CL=1.6, V1=4.3, Q=1.6, V2=18.9, Q3=0.8, V3=238)

# Drug effect, delayed by an effect compartment
pd = EmaxModel(Emax=100, EC50=1.5, hill=2, ke0=0.3)
effect = pd.response(result.time, result.concentration)

# 500 virtual patients with 30% CV on clearance and 20% on volume
pop = simulate_population(model, regimen, cv={"CL": 0.3, "V": 0.2}, n_subjects=500, seed=1)
p5, p50, p95 = pop.percentiles()
print(pop.fraction_above(1.0, at_time=107.9))   # share with trough >= 1 mg/L

# Estimate CL, V and ka from measured concentrations
t_obs = np.array([0.5, 1, 2, 4, 6, 8, 12, 24])
c_obs = np.array([0.95, 1.31, 1.52, 1.30, 0.98, 0.78, 0.47, 0.12])
fitted = fit(OneCompartment(CL=10, V=100, ka=0.5, F=0.8), Regimen.single(100, "oral"),
             t_obs, c_obs, params=["CL", "V", "ka"])
print(fitted.summary())
```

Units are mg, L, h and mg/L throughout. Every model has `.replace(**changes)` to make a
copy with different parameters.

## The math

### Compartments

The model tracks the drug **amount** in up to four compartments: an absorption depot
$A_g$ (gut), the central compartment $A_1$ (plasma, where concentration is measured), and
peripheral compartments $A_2$ (shallow tissue) and $A_3$ (deep tissue). With micro-constants

$$k_{10} = \frac{CL}{V_1}, \quad k_{12} = \frac{Q}{V_1}, \quad k_{21} = \frac{Q}{V_2}, \quad k_{13} = \frac{Q_3}{V_1}, \quad k_{31} = \frac{Q_3}{V_3},$$

the system is

$$
\begin{aligned}
\frac{dA_g}{dt} &= -k_a A_g \\
\frac{dA_1}{dt} &= k_a A_g - (k_{10} + k_{12} + k_{13})\,A_1 + k_{21} A_2 + k_{31} A_3 - \frac{V_{max}\, C}{K_m + C} + R(t) \\
\frac{dA_2}{dt} &= k_{12} A_1 - k_{21} A_2 \\
\frac{dA_3}{dt} &= k_{13} A_1 - k_{31} A_3
\end{aligned}
\qquad\qquad C(t) = \frac{A_1(t)}{V_1}
$$

The two-compartment model is the case $Q_3 = 0$, the one-compartment model also has $Q = 0$,
and linear kinetics is $V_{max} = 0$.

Dosing enters in three ways:

| Route | Effect on the state |
|---|---|
| IV bolus | $A_1 \leftarrow A_1 + D$ at the dose time |
| IV infusion over $T$ h | constant input $R(t) = D/T$ while it runs |
| Oral | $A_g \leftarrow A_g + F \cdot D$ at the dose time plus $t_{lag}$ |

### How it is solved

The time axis is split at every instant the input changes (each dose, and the end of each
infusion). On each piece the input is constant, so the system is a smooth linear ODE, which
is integrated with `scipy.integrate.solve_ivp` (LSODA, `rtol=1e-8`). Bolus and oral doses are
added to the state between pieces. This keeps the solver from stepping over sharp dose events,
and it handles the nonlinear Michaelis-Menten term the same way as the linear models.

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
Every linear model is also checked against the exact matrix-exponential solution
$\mathbf{A}(t) = e^{\mathbf{K}t}\mathbf{A}_0$.

### Michaelis-Menten elimination

When the enzymes that clear a drug saturate, elimination stops growing with concentration:

$$V\frac{dC}{dt} = -\frac{V_{max}\,C}{K_m + C}.$$

For $C \ll K_m$ this is linear with $CL = V_{max}/K_m$; for $C \gg K_m$ the drug is removed at a
constant rate $V_{max}$. The bolus solution uses the Lambert W function,

$$C(t) = K_m\, W\!\left(\frac{C_0}{K_m}\exp\frac{C_0 - V_{max}t/V}{K_m}\right),$$

and an infusion at rate $R$ settles at $C_{ss} = K_m R/(V_{max} - R)$, with no steady state at
all once $R \ge V_{max}$.

### Pharmacodynamics

The sigmoid Emax model maps concentration to effect,

$$E(C) = E_0 + \frac{E_{max}\,C^n}{EC_{50}^n + C^n}.$$

When the effect lags behind plasma levels, a hypothetical effect compartment drives it instead:
$dC_e/dt = k_{e0}\,(C - C_e)$. `pksim` integrates this exactly between samples, treating $C$ as
piecewise linear. Plotting effect against plasma concentration then traces a counter-clockwise
hysteresis loop.

### Population variability

Each virtual patient $i$ gets parameters

$$P_i = P_{typ}\, e^{\eta_i}, \qquad \eta_i \sim N(0, \omega^2), \qquad \omega = \sqrt{\ln(1 + CV^2)},$$

so parameters are log-normal and always positive (optionally correlated). Percentiles across
patients give prediction intervals, and the fraction of patients meeting a target (such as a
trough above the MEC) is the *probability of target attainment*.

### Fitting

`fit` minimises weighted residuals with `scipy.optimize.least_squares` on $\log P$, which keeps
parameters positive and well scaled. With a proportional error model the residuals are
$(C_{obs} - C_{pred})/C_{pred}$. Standard errors come from the Jacobian at the optimum,
$\text{cov} = s^2 (J^\top J)^{-1}$; on log scale these are directly relative standard errors
(RSE), and the 95% confidence intervals are $P\,e^{\pm 1.96\,\text{RSE}}$.

## Figures

Regenerate with `python scripts/make_figures.py`.

| Routes of administration | Multiple dosing and loading dose |
|---|---|
| ![routes](docs/images/routes.png) | ![multiple dosing](docs/images/multiple_dosing.png) |

| Two-compartment kinetics | Three-compartment kinetics |
|---|---|
| ![two-compartment](docs/images/two_compartment.png) | ![three-compartment](docs/images/three_compartment.png) |

**Saturable elimination.** Above $K_m$ the decline is almost linear on a log plot (zero order),
then speeds up; exposure grows faster than dose.

![Michaelis-Menten](docs/images/michaelis_menten.png)

**Population variability.** 500 virtual patients on 100 mg every 12 h, with the median,
interquartile range and 90% prediction interval.

![population](docs/images/population.png)

**Pharmacodynamics.** With an effect compartment, the effect peaks hours after plasma
concentration, and effect against concentration traces a hysteresis loop.

![pharmacodynamics](docs/images/pharmacodynamics.png)

**Fitting.** Recovering CL, V and ka from 11 noisy samples, with relative standard errors.

![fitting](docs/images/fitting.png)

### The app

| Population tab | Effect (PD) tab |
|---|---|
| ![population tab](docs/images/app_population.png) | ![PD tab](docs/images/app_pd.png) |

## Project layout

```
pk-simulator/
├── src/pksim/
│   ├── models.py        # One-, Two-, ThreeCompartment and the ODE solver
│   ├── dosing.py        # Dose, Regimen, Route
│   ├── nca.py           # Cmax, Tmax, AUC, terminal half-life
│   ├── pd.py            # Emax model and effect compartment
│   ├── population.py    # virtual patient populations
│   ├── fitting.py       # least-squares parameter estimation
│   └── analytical.py    # closed-form solutions and steady-state formulas
├── app/streamlit_app.py # interactive simulator
├── examples/pk_walkthrough.ipynb
├── scripts/make_figures.py
├── tests/               # solver validation, feature tests and app smoke tests
└── docs/images/
```

## Validation

| Test | What it checks |
|---|---|
| `test_one_cpt_*_matches_*` | ODE vs closed-form solutions for bolus, infusion and oral |
| `test_two_cpt_bolus_matches_biexponential` | ODE vs $Ae^{-\alpha t} + Be^{-\beta t}$ |
| `test_linear_models_match_matrix_exponential` | One-, two- and three-compartment ODE vs $e^{\mathbf{K}t}\mathbf{A}_0$ |
| `test_superposition_of_multiple_doses` | Linear PK: multiple doses equal the sum of shifted single doses |
| `test_steady_state_average_concentration` | $C_{ss,avg} = FD/(CL\,\tau)$ |
| `test_accumulation_ratio` | Peak accumulation equals $1/(1-e^{-k\tau})$ |
| `test_mass_balance` | Dose in = drug in body + eliminated, and eliminated = $CL \cdot AUC$ |
| `test_mm_bolus_matches_lambert_w` | Michaelis-Menten ODE vs the Lambert W solution |
| `test_mm_infusion_reaches_analytical_steady_state` | Saturable steady state, with and without linear CL |
| `test_lag_time_shifts_oral_curve` | Lag time shifts the Bateman curve exactly |
| `test_effect_site_is_exact_for_constant_input` | Effect compartment vs $C(1 - e^{-k_{e0}t})$ |
| `test_population_sampling_statistics` | Sampled parameters have the requested median and CV |
| `test_fit_recovers_parameters` | True parameters fall inside the fitted 95% CIs |

## Ideas for extending it further

- Covariates: scale clearance and volume with body weight or kidney function (allometry)
- Bayesian dose individualisation (therapeutic drug monitoring) from one or two measured levels
- Population fitting with mixed effects, estimating the CVs from data
- Physiologically based PK (PBPK) with organ blood flows
- Turnover (indirect response) PD models

## Disclaimer

This is an educational project. It is not validated for clinical use and must not be used
to make dosing decisions for patients.

## License

[MIT](LICENSE)
