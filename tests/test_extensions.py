"""Tests for Michaelis-Menten elimination, lag time, the three-compartment
model, pharmacodynamics, population simulation and parameter fitting."""

import numpy as np
import pytest
from scipy.linalg import expm

from pksim import (
    Dose,
    EmaxModel,
    OneCompartment,
    Regimen,
    Route,
    ThreeCompartment,
    TwoCompartment,
    analytical,
    fit,
    omega_from_cv,
    simulate_population,
)

t = np.linspace(0, 48, 481)


# --------------------------------------------------------------- Michaelis-Menten
def test_mm_bolus_matches_lambert_w():
    m = OneCompartment(CL=0, V=50, Vmax=20, Km=2)
    res = m.simulate(Regimen.single(500), t_eval=t)
    expected = analytical.mm_bolus(t, 500, V=50, Vmax=20, Km=2)
    np.testing.assert_allclose(res.concentration, expected, rtol=1e-5, atol=1e-8)


@pytest.mark.parametrize("CL", [0.0, 2.0])
def test_mm_infusion_reaches_analytical_steady_state(CL):
    m = OneCompartment(CL=CL, V=50, Vmax=20, Km=2)
    rate = 10.0
    reg = Regimen.single(rate * 400, Route.INFUSION, duration=400)
    res = m.simulate(reg, t_end=400)
    assert res.concentration[-1] == pytest.approx(
        analytical.mm_css_infusion(rate, 20, 2, CL), rel=1e-4
    )


def test_mm_exposure_rises_more_than_dose():
    """Saturable elimination: doubling the dose more than doubles the AUC."""
    m = OneCompartment(CL=0.5, V=50, Vmax=20, Km=2)
    auc1 = m.simulate(Regimen.single(200), t_end=400, n_points=8001).nca().auc
    auc2 = m.simulate(Regimen.single(400), t_end=400, n_points=8001).nca().auc
    assert auc2 / auc1 > 2.2


def test_mm_becomes_linear_at_low_concentration():
    """For C << Km, Vmax*C/(Km+C) ~ (Vmax/Km)*C: a linear model with CL = Vmax/Km."""
    mm = OneCompartment(CL=0, V=50, Vmax=20, Km=50)
    lin = OneCompartment(CL=20 / 50, V=50)
    a = mm.simulate(Regimen.single(1), t_eval=t).concentration
    b = lin.simulate(Regimen.single(1), t_eval=t).concentration
    np.testing.assert_allclose(a, b, rtol=1e-3)


def test_mm_infusion_without_steady_state():
    assert analytical.mm_css_infusion(25, Vmax=20, Km=2) == float("inf")


# --------------------------------------------------------------- lag time
def test_lag_time_shifts_oral_curve():
    base = OneCompartment(CL=5, V=50, ka=1.2, F=0.8)
    lagged = base.replace(tlag=1.5)
    reg = Regimen.single(100, Route.ORAL)
    res = lagged.simulate(reg, t_eval=t)
    expected = analytical.one_cpt_oral(t - 1.5, 100, 5, 50, 1.2, 0.8)
    np.testing.assert_allclose(res.concentration, expected, rtol=1e-5, atol=1e-9)
    assert np.all(res.concentration[t < 1.5] == 0)


def test_lag_time_does_not_affect_iv():
    m = OneCompartment(CL=5, V=50, tlag=2)
    res = m.simulate(Regimen.single(100), t_eval=t)
    np.testing.assert_allclose(res.concentration, analytical.one_cpt_bolus(t, 100, 5, 50),
                               rtol=1e-5)


# --------------------------------------------------------------- linear models vs expm
@pytest.mark.parametrize(
    "model",
    [
        OneCompartment(CL=5, V=50, ka=1.2, F=0.8),
        TwoCompartment(CL=4, V1=20, Q=10, V2=60, ka=0.7),
        ThreeCompartment(CL=1.6, V1=4.3, Q=1.6, V2=18.9, Q3=0.8, V3=238, ka=2),
    ],
)
@pytest.mark.parametrize("route", [Route.IV_BOLUS, Route.ORAL])
def test_linear_models_match_matrix_exponential(model, route):
    """A linear ODE dA/dt = K A has the exact solution A(t) = expm(K t) A0."""
    res = model.simulate(Regimen.single(100, route), t_eval=t)
    A0 = np.zeros(4)
    if route is Route.ORAL:
        A0[0] = model.F * 100
    else:
        A0[1] = 100
    K = model.system_matrix()
    exact = np.array([expm(K * ti) @ A0 for ti in t])[:, 1] / model.V1
    np.testing.assert_allclose(res.concentration, exact, rtol=1e-5, atol=1e-9)


def test_three_compartment_properties_and_mass_balance():
    m = ThreeCompartment(CL=1.6, V1=4.3, Q=1.6, V2=18.9, Q3=0.8, V3=238)
    a, b, g = m.macro_constants
    assert a > b > g > 0
    # Product of the eigenvalues equals k10*k21*k31 for a mammillary model.
    assert a * b * g == pytest.approx(m.k10 * m.k21 * m.k31)
    res = m.simulate(Regimen.single(100, Route.INFUSION, duration=1), t_end=200, n_points=4001)
    np.testing.assert_allclose(res.eliminated()[-1] + res.amounts[:, -1].sum(), 100)
    assert res.peripheral2.max() > 0
    assert m.Vss == pytest.approx(4.3 + 18.9 + 238)


def test_replace_rejects_unknown_parameter():
    with pytest.raises(ValueError):
        OneCompartment(CL=5, V=50).replace(Q3=1)


def test_needs_some_elimination():
    with pytest.raises(ValueError):
        OneCompartment(CL=0, V=50)


# --------------------------------------------------------------- pharmacodynamics
def test_emax_shape():
    pd = EmaxModel(Emax=100, EC50=2, E0=5, hill=2)
    assert pd.effect(0) == 5
    assert pd.effect(2) == pytest.approx(55)
    assert pd.effect(1e6) == pytest.approx(105, rel=1e-6)
    c = np.linspace(0, 10, 50)
    assert np.all(np.diff(pd.effect(c)) > 0)


def test_effect_site_is_exact_for_constant_input():
    """For C = constant, Ce(t) = C (1 - e^{-ke0 t})."""
    pd = EmaxModel(Emax=1, EC50=1, ke0=0.5)
    tt = np.linspace(0, 10, 11)
    ce = pd.effect_site(tt, np.full_like(tt, 3.0))
    np.testing.assert_allclose(ce[1:], 3 * (1 - np.exp(-0.5 * tt[1:])), rtol=1e-12)


def test_effect_site_hysteresis():
    """The effect-site peak comes after, and is lower than, the plasma peak."""
    res = OneCompartment(CL=5, V=50, ka=1.5).simulate(Regimen.single(100, "oral"), t_end=48)
    pd = EmaxModel(Emax=1, EC50=1, ke0=0.3)
    ce = pd.effect_site(res.time, res.concentration)
    assert res.time[np.argmax(ce)] > res.time[np.argmax(res.concentration)]
    assert ce.max() < res.concentration.max()


# --------------------------------------------------------------- population
def test_population_sampling_statistics():
    model = OneCompartment(CL=5, V=50)
    pop = simulate_population(model, Regimen.single(100), {"CL": 0.3, "V": 0.2},
                              n_subjects=2000, t_end=24, n_points=25, seed=1)
    log_cl = np.log(pop.params["CL"])
    assert np.median(pop.params["CL"]) == pytest.approx(5, rel=0.05)
    assert log_cl.std() == pytest.approx(omega_from_cv(0.3), rel=0.05)
    p5, p50, p95 = pop.percentiles()
    assert np.all(p5 <= p50) and np.all(p50 <= p95)
    # Median subject is close to the typical subject.
    typical = model.simulate(Regimen.single(100), t_eval=pop.time).concentration
    np.testing.assert_allclose(p50[1:], typical[1:], rtol=0.1)


def test_population_is_reproducible_and_validates():
    model = OneCompartment(CL=5, V=50)
    a = simulate_population(model, Regimen.single(100), {"CL": 0.3}, 20, seed=7)
    b = simulate_population(model, Regimen.single(100), {"CL": 0.3}, 20, seed=7)
    np.testing.assert_array_equal(a.concentrations, b.concentrations)
    assert 0 <= a.fraction_above(1.0, at_time=12) <= 1
    with pytest.raises(ValueError):
        simulate_population(model, Regimen.single(100), {"Q": 0.3})


# --------------------------------------------------------------- fitting
def _synthetic_data(seed=0, noise=0.08):
    true = OneCompartment(CL=4.0, V=40.0, ka=1.3, F=1.0)
    reg = Regimen.single(200, Route.ORAL)
    t_obs = np.array([0.25, 0.5, 1, 1.5, 2, 3, 4, 6, 8, 12, 16, 24])
    c_true = true.simulate(reg, t_eval=np.r_[0, t_obs]).concentration[1:]
    rng = np.random.default_rng(seed)
    c_obs = c_true * np.exp(rng.normal(0, noise, t_obs.size))
    return true, reg, t_obs, c_obs


def test_fit_recovers_parameters():
    true, reg, t_obs, c_obs = _synthetic_data()
    guess = OneCompartment(CL=10, V=100, ka=0.3)
    result = fit(guess, reg, t_obs, c_obs, params=["CL", "V", "ka"])
    assert result.success
    for p in ["CL", "V", "ka"]:
        lo, hi = result.ci95()[p]
        assert lo < true.params[p] < hi, (p, result.summary())
        assert result.rse[p] < 0.25
    assert result.estimates["CL"] == pytest.approx(4.0, rel=0.1)
    assert result.sigma == pytest.approx(0.08, rel=0.5)


def test_fit_exact_data_is_exact():
    true = TwoCompartment(CL=4, V1=20, Q=10, V2=60)
    reg = Regimen.single(200)
    t_obs = np.array([0.1, 0.25, 0.5, 1, 2, 4, 6, 8, 12, 24, 36, 48])
    c_obs = analytical.two_cpt_bolus(t_obs, 200, 4, 20, 10, 60)
    result = fit(true.replace(CL=8, V1=10, Q=5, V2=100), reg, t_obs, c_obs,
                 params=["CL", "V1", "Q", "V2"], error="additive")
    for p, v in {"CL": 4, "V1": 20, "Q": 10, "V2": 60}.items():
        assert result.estimates[p] == pytest.approx(v, rel=1e-3)


def test_fit_validates_input():
    _, reg, t_obs, c_obs = _synthetic_data()
    m = OneCompartment(CL=5, V=50)
    with pytest.raises(ValueError):
        fit(m, reg, t_obs, c_obs, params=["Q"])
    with pytest.raises(ValueError):
        fit(m, reg, t_obs, c_obs, params=["CL"], error="weird")
    with pytest.raises(ValueError):
        fit(m, reg, t_obs[:2], c_obs[:2], params=["CL", "V", "ka"])


def test_mixed_regimen_with_mm_and_lag_conserves_mass():
    m = TwoCompartment(CL=1, V1=20, Q=10, V2=60, ka=1, F=0.7, tlag=0.5, Vmax=10, Km=3)
    reg = Regimen([Dose(0, 100, Route.ORAL), Dose(6, 50), Dose(10, 80, Route.INFUSION, 3)])
    res = m.simulate(reg, t_end=300, n_points=6001)
    total_in = 0.7 * 100 + 50 + 80
    np.testing.assert_allclose(res.eliminated()[-1] + res.amounts[:, -1].sum(), total_in)
    assert res.eliminated()[-1] == pytest.approx(total_in, rel=1e-3)
