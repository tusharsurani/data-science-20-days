"""Streamlit AppTest smoke tests; data loading is patched so they run offline."""
from pathlib import Path

from streamlit.testing.v1 import AppTest

import data

APP = str(Path(__file__).resolve().parents[1] / "src" / "app.py")


def _app(monkeypatch, raw) -> AppTest:
    monkeypatch.setattr(data, "load", lambda *a, **k: data.clean(raw))
    return AppTest.from_file(APP, default_timeout=60)


def test_app_renders_kpis_and_tabs(monkeypatch, raw):
    at = _app(monkeypatch, raw).run()
    assert not at.exception
    assert [m.label for m in at.metric] == ["Days selected", "Total rentals", "Average per day", "Registered share"]
    assert at.metric[0].value == "60"
    assert len(at.tabs) == 3


def test_filter_changes_kpis_and_empty_is_handled(monkeypatch, raw):
    at = _app(monkeypatch, raw).run()
    at.multiselect[0].set_value(["Spring"]).run()  # season filter
    assert not at.exception and at.metric[0].value == "29"
    at.multiselect[0].set_value([]).run()
    assert not at.exception and len(at.warning) == 1
