"""Tab 1 input validation (no model needed)."""

import math

import pytest

from services.vitals_service import validate_vitals

NORMAL = {"HR": 94.0, "RESP": 21.0, "SpO2": 97.0, "TEMP": 36.2}


def with_value(name: str, value: float | None) -> dict:
    values = dict(NORMAL)
    values[name] = value
    return values


def test_normal_values_are_valid():
    result = validate_vitals(NORMAL)
    assert result.is_valid
    assert result.errors == [] and result.warnings == [] and result.missing == []


def test_missing_value_blocks_prediction():
    result = validate_vitals(with_value("SpO2", None))
    assert result.missing == ["SpO2"]
    assert not result.is_valid


@pytest.mark.parametrize(
    "name, value",
    [
        ("HR", 29.9), ("HR", 221.0),      # HR valid only in 30-220
        ("RESP", 0.0), ("RESP", -3.0),    # RESP must be > 0
        ("SpO2", 100.5), ("SpO2", 0.0),   # SpO2 must be > 0 and <= 100
        ("TEMP", 10.0), ("TEMP", 60.0),   # outside the TEMP sanity limits
    ],
)
def test_invalid_values_are_rejected(name, value):
    result = validate_vitals(with_value(name, value))
    assert not result.is_valid
    assert len(result.errors) == 1 and result.errors[0].startswith(name)


@pytest.mark.parametrize("name, value", [("HR", 30.0), ("HR", 220.0), ("SpO2", 100.0), ("RESP", 0.5)])
def test_boundary_values_are_accepted(name, value):
    assert not validate_vitals(with_value(name, value)).errors


def test_nan_is_rejected():
    assert validate_vitals(with_value("HR", math.nan)).errors


def test_value_outside_training_range_gives_warning_not_error():
    result = validate_vitals(with_value("TEMP", 18.0))  # valid, but below the 21 °C training minimum
    assert result.is_valid
    assert len(result.warnings) == 1 and "TEMP" in result.warnings[0]
