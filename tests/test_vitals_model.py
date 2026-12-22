"""SHAP output handling, plus checks on the real model (skipped if the model file is absent)."""

import numpy as np
import pandas as pd
import pytest

import config
from services.vitals_service import explanation_sentence, positive_class_row


# --- SHAP output shapes (no model needed) ------------------------------------------
def test_shap_2d_array():
    assert positive_class_row(np.array([[0.1, -0.2, 0.3, 2.0]])).tolist() == [0.1, -0.2, 0.3, 2.0]


def test_shap_list_of_two_classes():
    raw = [np.array([[-1.0, -1.0, -1.0, -1.0]]), np.array([[1.0, 2.0, 3.0, 4.0]])]
    assert positive_class_row(raw).tolist() == [1.0, 2.0, 3.0, 4.0]


def test_shap_3d_array():
    raw = np.stack([np.zeros((1, 4)), np.ones((1, 4))], axis=-1)  # (rows, features, classes)
    assert positive_class_row(raw).tolist() == [1.0, 1.0, 1.0, 1.0]


def test_explanation_sentence():
    up = pd.Series({"HR": 0.2, "RESP": -0.1, "SpO2": 0.0, "TEMP": 3.0})
    down = pd.Series({"HR": 0.2, "RESP": -0.1, "SpO2": 0.0, "TEMP": -4.0})
    assert explanation_sentence(up).startswith("TEMP pushed the risk up the most")
    assert explanation_sentence(down).startswith("TEMP pulled the risk down the most")


# --- real model ---------------------------------------------------------------------
needs_model = pytest.mark.skipif(
    not (config.VITALS_MODEL_PATH.exists() and config.VITALS_METADATA_PATH.exists()),
    reason="vital-signs model files are not in models/",
)


@needs_model
def test_known_rows_from_the_dataset():
    from services.vitals_service import load_vitals_model, predict_risk

    model = load_vitals_model()
    normal = predict_risk(model, {"HR": 94, "RESP": 21, "SpO2": 97, "TEMP": 36.2})  # dataset row 0: Normal
    abnormal = predict_risk(model, {"HR": 101, "RESP": 25, "SpO2": 93, "TEMP": 38.0})  # dataset row 2: Abnormal
    assert normal.label == "Normal" and not normal.is_abnormal
    assert abnormal.label == "Abnormal" and abnormal.is_abnormal


@needs_model
def test_shap_values_add_up_to_model_output():
    from services.vitals_service import _get_explainer, explain_prediction, load_vitals_model, predict_risk

    values = {"HR": 101, "RESP": 25, "SpO2": 93, "TEMP": 38.0}
    model = load_vitals_model()
    contributions = explain_prediction(model, values)
    assert list(contributions.index) == model.features

    # base value + sum of SHAP values = log-odds of P(Abnormal)
    probability = predict_risk(model, values).probability
    base = float(np.ravel(_get_explainer().expected_value)[-1])
    assert base + contributions.sum() == pytest.approx(np.log(probability / (1 - probability)), abs=1e-3)


@needs_model
def test_invalid_input_never_reaches_the_model():
    from services.vitals_service import load_vitals_model, predict_risk

    with pytest.raises(ValueError):
        predict_risk(load_vitals_model(), {"HR": 94, "RESP": 0, "SpO2": 97, "TEMP": 36.2})
