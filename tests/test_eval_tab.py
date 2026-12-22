"""Tab 3 checks: the evaluation page shows the notebooks' numbers and their caveats."""

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

import auth
import config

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


def test_eval_tab_is_the_third_tab(logged_in_app):
    assert not logged_in_app.exception
    assert len(config.TAB_NAMES) == 3
    assert [tab.label for tab in logged_in_app.tabs] == config.TAB_NAMES


def test_headline_metrics_are_the_notebook_numbers(logged_in_app):
    shown = {(metric.label, metric.value) for metric in logged_in_app.metric}
    for expected in [
        ("Accuracy", "0.9924"),
        ("Macro F1", "0.9887"),
        ("ROC-AUC", "0.9988"),
        ("Precision", "0.7595"),
        ("Recall", "0.5866"),
        ("mAP@0.5", "0.6530"),
        ("mAP@0.5-0.95", "0.4078"),
    ]:
        assert expected in shown


def test_synthetic_temperature_caveat_is_on_the_page(logged_in_app):
    text = " ".join(block.value for block in logged_in_app.markdown)
    assert "not physiological" in text
    assert "TEMP only" in text or "temperature only" in text.lower()
    assert "synthetic" in text.lower()


def test_stroke_caveat_names_the_ischemia_weakness(logged_in_app):
    text = " ".join(block.value for block in logged_in_app.markdown)
    assert "ischemia recall" in text.lower()
    assert "by image, not by patient" in text


def test_ablation_and_baseline_numbers_hold_together():
    """The story the page tells must survive a typo: TEMP carries it, without TEMP collapses."""
    ablation = config.VITALS_ABLATION
    assert ablation["TEMP only"]["Accuracy"] > 0.98
    assert ablation["Without TEMP (HR, RESP, SpO2)"]["Accuracy"] < 0.85
    assert config.VITALS_BASELINES["Always Abnormal"]["Accuracy"] == pytest.approx(0.7919)
    # Every model variant still beats the always-Abnormal baseline.
    for row in ablation.values():
        assert row["Accuracy"] > config.VITALS_BASELINES["Always Abnormal"]["Accuracy"]


def test_metric_tables_cover_the_configured_classes():
    assert set(config.STROKE_CLASS_METRICS_FULL) == set(config.STROKE_CLASS_NAMES.values())
    assert set(config.VITALS_PER_CLASS) == {"Normal", "Abnormal"}
    for row in config.STROKE_CLASS_METRICS_FULL.values():
        for name in ("Precision", "Recall", "mAP50", "mAP50-95"):
            assert 0.0 <= row[name] <= 1.0
    assert sum(row["Support"] for row in config.VITALS_PER_CLASS.values()) == config.VITALS_TEST_SIZE
