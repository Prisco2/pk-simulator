"""Smoke test: the Streamlit app runs for every model/route combination."""

from pathlib import Path

import pytest

APP = str(Path(__file__).resolve().parents[1] / "app" / "streamlit_app.py")
AppTest = pytest.importorskip("streamlit.testing.v1").AppTest


@pytest.mark.parametrize("structure", ["One-compartment", "Two-compartment"])
@pytest.mark.parametrize("route", ["IV bolus", "IV infusion", "Oral"])
def test_app_runs(structure, route):
    at = AppTest.from_file(APP, default_timeout=60).run()
    at.radio[0].set_value(structure).run()
    at.selectbox[0].set_value(route).run()
    assert not at.exception
    assert len(at.metric) >= 5
