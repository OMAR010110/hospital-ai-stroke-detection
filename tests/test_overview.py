"""Overview checks: it is the landing view, its numbers come from config, its pointers match the tabs."""

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

import auth
import config
import model_status
import overview

APP_FILE = str(Path(__file__).resolve().parents[1] / "app.py")


@pytest.fixture
def logged_in_app(tmp_path, monkeypatch):
    """A fresh app run, logged in, against a temporary database."""
    monkeypatch.setattr(config, "DB_PATH", tmp_path / "test.db")
    auth.create_user("tester", "s3cret-pass")
    at = AppTest.from_file(APP_FILE, default_timeout=60)
    at.run()
    at.text_input[0].input("tester")
    at.text_input[1].input("s3cret-pass")
    at.button[0].click()
    at.run()
    return at


@pytest.fixture
def model_paths(tmp_path, monkeypatch):
    """Point the three model files at a temporary folder, all absent."""
    paths = {
        "vitals": tmp_path / "vital_signs_risk_model.pkl",
        "metadata": tmp_path / "model_metadata.pkl",
        "stroke": tmp_path / "best.pt",
    }
    monkeypatch.setattr(config, "VITALS_MODEL_PATH", paths["vitals"])
    monkeypatch.setattr(config, "VITALS_METADATA_PATH", paths["metadata"])
    monkeypatch.setattr(config, "STROKE_MODEL_PATH", paths["stroke"])
    return paths


# --- the screen itself -------------------------------------------------------
def test_overview_is_shown_after_login(logged_in_app):
    assert not logged_in_app.exception
    text = " ".join(block.value for block in logged_in_app.markdown)
    assert "Overview" in text
    assert "research prototype, not a clinical device" in text


def test_overview_is_not_shown_before_login():
    at = AppTest.from_file(APP_FILE, default_timeout=60)
    at.run()
    text = " ".join(block.value for block in at.markdown)
    assert "Overview" not in text
    assert len(at.tabs) == 0


def test_overview_keeps_the_tab_strip_at_three_tabs(logged_in_app):
    """The Overview sits above the tab strip, so the three working tabs stay exactly as they were."""
    assert [tab.label for tab in logged_in_app.tabs] == config.TAB_NAMES


def test_overview_shows_both_models_with_their_headline_metrics(logged_in_app):
    text = " ".join(block.value for block in logged_in_app.markdown)
    for name in ("Vital-signs risk", "Stroke detection"):
        assert name in text
    shown = {(metric.label, metric.value) for metric in logged_in_app.metric}
    assert ("Accuracy", f"{config.VITALS_HOLDOUT['Accuracy']:.4f}") in shown
    assert ("mAP@0.5", f"{config.STROKE_OVERALL_METRICS['mAP50']:.4f}") in shown


# --- the numbers come from config, not from the page -------------------------
def test_headline_metrics_are_read_from_config(monkeypatch):
    monkeypatch.setitem(config.VITALS_HOLDOUT, "Accuracy", 0.5)
    monkeypatch.setitem(config.STROKE_OVERALL_METRICS, "mAP50", 0.25)
    assert dict(overview.vitals_headline())["Accuracy"] == 0.5
    assert dict(overview.stroke_headline())["mAP@0.5"] == 0.25


def test_caveat_lines_use_the_config_numbers_and_stay_one_line():
    vitals = overview.vitals_caveat_line()
    assert f"{config.VITALS_ABLATION['TEMP only']['Accuracy']:.4f}" in vitals
    assert f"{config.VITALS_ABLATION['Without TEMP (HR, RESP, SpO2)']['Accuracy']:.4f}" in vitals
    assert "synthetic" in vitals.lower()

    stroke = overview.stroke_caveat_line()
    assert f"{config.STROKE_CLASS_METRICS_FULL['Ischemia']['Recall']:.3f}" in stroke
    assert "by image, not by patient" in stroke

    # Short: the full wording stays on the Model Evaluation tab.
    for line in (vitals, stroke):
        assert len(line) < len(config.VITALS_CAVEAT)
        assert len(line) < 320


def test_every_tab_gets_a_pointer():
    assert set(overview.TAB_POINTERS) == set(config.TAB_NAMES)
    pointers = overview.tab_pointers()
    assert len(pointers) == len(config.TAB_NAMES)
    # One-line card labels, short enough for a third of the page.
    assert all(len(label) <= 22 and body.strip() for label, _, body in pointers)
    # The pointer says which tab it opens, in tab-strip order.
    assert [hint for _, hint, _ in pointers] == [f"tab {i}" for i in range(1, len(pointers) + 1)]


# --- readiness: the sidebar and the Overview read the same signal ------------
def test_model_status_needs_both_vitals_files(model_paths):
    statuses = model_status.model_statuses()
    assert [status.key for status in statuses] == ["vitals", "stroke"]
    assert [status.ready for status in statuses] == [False, False]
    assert statuses[0].missing == ("vital_signs_risk_model.pkl", "model_metadata.pkl")

    model_paths["vitals"].write_bytes(b"x")
    assert model_status.model_statuses()[0].ready is False  # metadata still absent

    model_paths["metadata"].write_bytes(b"x")
    assert model_status.model_statuses()[0].ready is True


def test_readiness_line_covers_ready_one_missing_and_both_missing(model_paths):
    both_missing = model_status.model_statuses()
    tone, line = overview.readiness_line(both_missing)
    assert tone == "warn"
    assert "vital_signs_risk_model.pkl" in line and "best.pt" in line

    model_paths["vitals"].write_bytes(b"x")
    model_paths["metadata"].write_bytes(b"x")
    one_missing = model_status.model_statuses()
    assert [status.ready for status in one_missing] == [True, False]
    tone, line = overview.readiness_line(one_missing)
    assert tone == "warn"
    assert "Stroke detection" in line and "is missing" in line

    model_paths["stroke"].write_bytes(b"x")
    ready = model_status.model_statuses()
    assert all(status.ready for status in ready)
    tone, line = overview.readiness_line(ready)
    assert tone == "ok"
    assert "every tab below runs" in line
