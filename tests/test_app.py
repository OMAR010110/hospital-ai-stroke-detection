"""End-to-end UI checks with Streamlit's AppTest (no browser needed)."""

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

import auth
import config

APP_FILE = str(Path(__file__).resolve().parents[1] / "app.py")


@pytest.fixture
def app(tmp_path, monkeypatch):
    """A fresh app run against a temporary database with one user."""
    monkeypatch.setattr(config, "DB_PATH", tmp_path / "test.db")
    auth.create_user("tester", "s3cret-pass")
    at = AppTest.from_file(APP_FILE, default_timeout=60)
    at.run()
    return at


def login(at: AppTest, username: str, password: str) -> None:
    at.text_input[0].input(username)
    at.text_input[1].input(password)
    at.button[0].click()  # the form's "Sign in" button
    at.run()


def test_tabs_are_hidden_before_login(app):
    assert not app.exception
    assert len(app.tabs) == 0
    assert app.button[0].label == "Sign in"


def test_wrong_password_shows_generic_message(app):
    login(app, "tester", "wrong-pass")
    assert app.error[0].value == auth.LOGIN_FAILED_MESSAGE
    assert len(app.tabs) == 0


def test_login_shows_both_tabs_and_logout_works(app):
    login(app, "tester", "s3cret-pass")
    assert not app.exception
    assert [tab.label for tab in app.tabs] == config.TAB_NAMES

    app.sidebar.button[0].click()  # Logout
    app.run()
    assert len(app.tabs) == 0


def test_predict_is_disabled_until_inputs_are_valid(app):
    login(app, "tester", "s3cret-pass")
    predict = next(b for b in app.button if b.key == "vitals_predict")
    assert predict.disabled  # nothing entered yet

    for key, value in {"HR": 94, "RESP": 0, "SpO2": 97, "TEMP": 36.2}.items():
        app.number_input(key=f"vitals_{key}").set_value(value)
    app.run()
    assert next(b for b in app.button if b.key == "vitals_predict").disabled  # RESP = 0 is invalid
    assert any("RESP" in e.value for e in app.error)
