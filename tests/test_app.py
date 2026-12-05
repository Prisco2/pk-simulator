"""Smoke tests: the Streamlit app runs for every model, route and feature."""

from pathlib import Path

import pytest

APP = str(Path(__file__).resolve().parents[1] / "app" / "streamlit_app.py")
AppTest = pytest.importorskip("streamlit.testing.v1").AppTest


def widget(collection, label):
    return next(w for w in collection if w.label == label)


@pytest.mark.parametrize("structure", ["One-compartment", "Two-compartment", "Three-compartment"])
@pytest.mark.parametrize("route", ["IV bolus", "IV infusion", "Oral"])
@pytest.mark.parametrize("saturable", [False, True])
def test_app_runs(structure, route, saturable):
    at = AppTest.from_file(APP, default_timeout=60).run()
    widget(at.selectbox, "Structure").set_value(structure).run()
    widget(at.selectbox, "Route").set_value(route).run()
    widget(at.toggle, "Saturable (Michaelis-Menten) elimination").set_value(saturable).run()
    assert not at.exception
    labels = [m.label for m in at.metric]
    assert "Cmax" in labels and "Peak effect" in labels
    assert any("patients" in m.value for m in at.metric)  # population tab ran


def test_app_fit_recovers_example():
    at = AppTest.from_file(APP, default_timeout=60).run()
    widget(at.selectbox, "Route").set_value("Oral").run()
    widget(at.slider, "Number of doses").set_value(1).run()
    widget(at.button, "Fit model").click().run()
    assert not at.exception
    result = at.session_state.fit
    assert result.success
    assert result.estimates["CL"] == pytest.approx(4, rel=0.15)
    assert result.estimates["V"] == pytest.approx(40, rel=0.2)


def test_app_pure_michaelis_menten():
    at = AppTest.from_file(APP, default_timeout=60).run()
    widget(at.toggle, "Saturable (Michaelis-Menten) elimination").set_value(True).run()
    widget(at.slider, "Linear clearance CL (L/h)").set_value(0.0).run()
    widget(at.selectbox, "Structure").set_value("Three-compartment").run()
    assert not at.exception
    t_half = widget(at.metric, "Terminal t½").value
    assert float(t_half.split()[0]) < 1000
