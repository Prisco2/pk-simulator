import numpy as np
import pytest

from pksim import Dose, Regimen, Route, nca


def test_regimen_repeated_and_loading_dose():
    reg = Regimen.repeated(100, 12, 3, loading_dose=300)
    assert [d.time for d in reg] == [0, 12, 24]
    assert [d.amount for d in reg] == [300, 100, 100]
    assert reg.total_amount == 500


def test_regimen_sorted_and_add():
    reg = Regimen([Dose(10, 1), Dose(0, 2)]) + Regimen.single(3, time=5)
    assert [d.time for d in reg] == [0, 5, 10]


def test_infusion_rate_and_validation():
    d = Dose(0, 100, Route.INFUSION, duration=4)
    assert d.rate == 25 and d.end_time == 4
    with pytest.raises(ValueError):
        Dose(0, 100, Route.INFUSION)
    with pytest.raises(ValueError):
        Dose(0, 100, Route.ORAL, duration=1)
    with pytest.raises(ValueError):
        Regimen.repeated(100, 2, 3, route="infusion", duration=4)


def test_nca_on_exponential_is_exact():
    k = 0.2
    t = np.linspace(0, 24, 25)
    c = 10 * np.exp(-k * t)
    r = nca(t, c)
    assert r.cmax == 10 and r.tmax == 0
    assert r.auc == pytest.approx(10 / k * (1 - np.exp(-k * 24)), rel=1e-12)
    assert r.lambda_z == pytest.approx(k)
    assert r.half_life == pytest.approx(np.log(2) / k)


def test_nca_window():
    t = np.linspace(0, 10, 11)
    c = np.ones_like(t)
    r = nca(t, c, start=2, end=6)
    assert r.auc == pytest.approx(4) and r.cavg == pytest.approx(1)
    assert np.isnan(r.lambda_z)
