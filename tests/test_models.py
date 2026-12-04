import numpy as np
import pytest

from pksim import Dose, OneCompartment, Regimen, Route, TwoCompartment, analytical

RTOL = 1e-5

CL, V, KA, F = 5.0, 50.0, 1.2, 0.8
t = np.linspace(0, 48, 481)


def test_one_cpt_bolus_matches_analytical():
    res = OneCompartment(CL, V).simulate(Regimen.single(100), t_eval=t)
    expected = analytical.one_cpt_bolus(t, 100, CL, V)
    np.testing.assert_allclose(res.concentration, expected, rtol=RTOL, atol=1e-9)


def test_one_cpt_infusion_matches_analytical():
    reg = Regimen.single(100, Route.INFUSION, duration=2.0)
    res = OneCompartment(CL, V).simulate(reg, t_eval=t)
    expected = analytical.one_cpt_infusion(t, 100, 2.0, CL, V)
    np.testing.assert_allclose(res.concentration, expected, rtol=RTOL, atol=1e-9)


def test_one_cpt_oral_matches_bateman():
    res = OneCompartment(CL, V, ka=KA, F=F).simulate(Regimen.single(100, "oral"), t_eval=t)
    expected = analytical.one_cpt_oral(t, 100, CL, V, KA, F)
    np.testing.assert_allclose(res.concentration, expected, rtol=RTOL, atol=1e-9)


def test_two_cpt_bolus_matches_biexponential():
    m = TwoCompartment(CL=4, V1=20, Q=10, V2=60)
    res = m.simulate(Regimen.single(200), t_eval=t)
    expected = analytical.two_cpt_bolus(t, 200, 4, 20, 10, 60)
    np.testing.assert_allclose(res.concentration, expected, rtol=RTOL, atol=1e-9)


def test_superposition_of_multiple_doses():
    """Linear PK: multiple doses = sum of shifted single-dose curves."""
    model = OneCompartment(CL, V, ka=KA, F=F)
    reg = Regimen.repeated(100, interval=8, n_doses=4, route="oral")
    res = model.simulate(reg, t_eval=t)
    expected = sum(analytical.one_cpt_oral(t - 8 * i, 100, CL, V, KA, F) for i in range(4))
    np.testing.assert_allclose(res.concentration, expected, rtol=RTOL, atol=1e-9)


def test_steady_state_average_concentration():
    model = OneCompartment(CL, V)
    tau = 12
    reg = Regimen.repeated(100, interval=tau, n_doses=30)
    res = model.simulate(reg, t_end=30 * tau, n_points=6001)
    last = res.nca(start=29 * tau, end=30 * tau)
    assert last.cavg == pytest.approx(analytical.css_average(100, tau, CL), rel=1e-3)


def test_accumulation_ratio():
    model = OneCompartment(CL, V)
    tau = 6
    res = model.simulate(Regimen.repeated(100, tau, 40), t_end=40 * tau)
    first_peak = res.concentration[res.time == 0][0]
    ss_peak = res.concentration[res.time == 39 * tau][0]
    assert ss_peak / first_peak == pytest.approx(
        analytical.accumulation_ratio(model.ke, tau), rel=1e-4
    )


def test_peak_is_sampled_at_bolus_time():
    res = OneCompartment(CL, V).simulate(Regimen.repeated(100, 12, 2), t_end=24)
    i = np.where(res.time == 12)[0][0]
    assert res.concentration[i] > res.concentration[i - 1]


@pytest.mark.parametrize(
    "model",
    [OneCompartment(CL, V, ka=KA, F=F), TwoCompartment(CL=4, V1=20, Q=10, V2=60, ka=KA, F=F)],
)
def test_mass_balance(model):
    reg = Regimen(
        [
            Dose(0, 100, Route.ORAL),
            Dose(5, 50, Route.IV_BOLUS),
            Dose(10, 80, Route.INFUSION, duration=3),
        ]
    )
    res = model.simulate(reg, t_end=200, n_points=40001)
    total_in = F * 100 + 50 + 80
    # Everything absorbed/given is either in the body or eliminated.
    np.testing.assert_allclose(res.eliminated()[-1] + res.amounts[:, -1].sum(), total_in)
    # Eliminated amount equals CL * AUC (fine grid: the bolus at t=5 is a jump).
    auc = np.trapezoid(res.concentration, res.time)
    assert res.eliminated()[-1] == pytest.approx(model.CL * auc, rel=1e-3)


def test_overlapping_infusions_add():
    m = OneCompartment(CL, V)
    reg = Regimen([Dose(0, 40, "infusion", 4), Dose(2, 40, "infusion", 4)])
    res = m.simulate(reg, t_eval=t)
    expected = analytical.one_cpt_infusion(t, 40, 4, CL, V) + analytical.one_cpt_infusion(
        t - 2, 40, 4, CL, V
    )
    np.testing.assert_allclose(res.concentration, expected, rtol=RTOL, atol=1e-9)


def test_two_cpt_properties():
    m = TwoCompartment(CL=4, V1=20, Q=10, V2=60)
    alpha, beta = m.macro_constants
    assert alpha > beta > 0
    assert alpha * beta == pytest.approx(m.k10 * m.k21)
    assert m.Vss == 80


@pytest.mark.parametrize(
    "kwargs",
    [dict(CL=-1, V=10), dict(CL=1, V=0), dict(CL=1, V=10, F=1.5), dict(CL=1, V=10, ka=-1)],
)
def test_invalid_parameters(kwargs):
    with pytest.raises(ValueError):
        OneCompartment(**kwargs)
