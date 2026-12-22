"""Tab 1 service: load the vital-signs model, validate inputs, predict, explain with SHAP."""

import math
from dataclasses import dataclass, field
from typing import Any

import joblib
import numpy as np
import pandas as pd
import streamlit as st

import config
from services import ModelLoadError


@dataclass(frozen=True)
class VitalsModel:
    """The trained pipeline plus the settings saved next to it in model_metadata.pkl."""

    pipeline: Any  # sklearn Pipeline: SimpleImputer(median) -> XGBClassifier
    features: list[str]  # exact column order the model expects
    class_names: dict[int, str]  # {0: "Normal", 1: "Abnormal"}
    threshold: float  # decision threshold on P(Abnormal)


@dataclass
class ValidationResult:
    missing: list[str] = field(default_factory=list)  # features with no value yet
    errors: list[str] = field(default_factory=list)  # invalid values -> block Predict
    warnings: list[str] = field(default_factory=list)  # accepted, but outside training data

    @property
    def is_valid(self) -> bool:
        return not self.missing and not self.errors


@dataclass(frozen=True)
class VitalsPrediction:
    probability: float  # P(Abnormal)
    label: str  # "Normal" or "Abnormal"
    is_abnormal: bool


# ---------------------------------------------------------------------------
# Loading (cached once per server process)
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading vital-signs model...")
def load_vitals_model() -> VitalsModel:
    """Load the pipeline and its metadata. Raises ModelLoadError with a friendly message."""
    for path in (config.VITALS_MODEL_PATH, config.VITALS_METADATA_PATH):
        if not path.exists():
            raise ModelLoadError(f"Model file not found: models/{path.name}. See README > Setup.")
    try:
        pipeline = joblib.load(config.VITALS_MODEL_PATH)
        metadata = joblib.load(config.VITALS_METADATA_PATH)
        model = VitalsModel(
            pipeline=pipeline,
            features=list(metadata["features"]),
            class_names={int(k): str(v) for k, v in metadata["classes"].items()},
            threshold=float(metadata["threshold"]),
        )
    except Exception as exc:  # corrupt file, wrong format, version mismatch...
        raise ModelLoadError(f"The vital-signs model could not be loaded ({type(exc).__name__}: {exc}).") from exc

    if "clf" not in getattr(pipeline, "named_steps", {}):  # SHAP needs the XGBoost step
        raise ModelLoadError("Expected an sklearn Pipeline whose last step is named 'clf'.")
    if model.features != list(config.VITAL_SPECS):
        raise ModelLoadError(f"Model expects features {model.features}, but the app is configured for {list(config.VITAL_SPECS)}.")
    return model


@st.cache_resource(show_spinner="Preparing the SHAP explainer...")
def _get_explainer() -> Any:
    """Build the SHAP TreeExplainer once (importing shap is slow, so it is done lazily)."""
    import shap

    return shap.TreeExplainer(load_vitals_model().pipeline.named_steps["clf"])


# ---------------------------------------------------------------------------
# Validation (pure function - no model needed)
# ---------------------------------------------------------------------------
def validate_vitals(values: dict[str, float | None]) -> ValidationResult:
    """Check every vital against the hard limits and the training range in config.py."""
    result = ValidationResult()
    for name, spec in config.VITAL_SPECS.items():
        value = values.get(name)
        if value is None:
            result.missing.append(name)
            continue
        if not math.isfinite(value):
            result.errors.append(f"{name}: please enter a number.")
            continue

        too_low = value <= spec.valid_min if spec.min_exclusive else value < spec.valid_min
        if too_low or value > spec.valid_max:
            lower = f"greater than {spec.valid_min:g}" if spec.min_exclusive else f"at least {spec.valid_min:g}"
            result.errors.append(f"{name} must be {lower} and at most {spec.valid_max:g} {spec.unit}.")
        elif value < spec.train_min or value > spec.train_max:
            result.warnings.append(
                f"{name} = {value:g} {spec.unit} is outside the training range "
                f"({spec.train_min:g}-{spec.train_max:g}); the prediction is less reliable."
            )
    return result


# ---------------------------------------------------------------------------
# Prediction and explanation
# ---------------------------------------------------------------------------
def _to_frame(model: VitalsModel, values: dict[str, float]) -> pd.DataFrame:
    """One-row DataFrame in the exact feature order the model was trained on."""
    validation = validate_vitals(values)
    if not validation.is_valid:  # never pass NaN or invalid values to the model
        raise ValueError("Invalid vital signs: " + "; ".join(validation.errors or validation.missing))
    return pd.DataFrame([[float(values[f]) for f in model.features]], columns=model.features)


def predict_risk(model: VitalsModel, values: dict[str, float]) -> VitalsPrediction:
    """P(Abnormal) from predict_proba(...)[:, 1], compared with the metadata threshold."""
    probability = float(model.pipeline.predict_proba(_to_frame(model, values))[0, 1])
    is_abnormal = probability >= model.threshold
    return VitalsPrediction(probability, model.class_names[int(is_abnormal)], is_abnormal)


def positive_class_row(shap_values: Any) -> np.ndarray:
    """Return the SHAP values of the first row for the positive class (Abnormal).

    Depending on the shap/xgboost versions, a binary model can return:
      * an array of shape (n_rows, n_features)              -> already the positive class
      * a list [class_0_array, class_1_array]                -> take index 1
      * an array of shape (n_rows, n_features, n_classes)    -> take [..., 1]
    """
    if isinstance(shap_values, list):
        shap_values = shap_values[1]
    array = np.asarray(shap_values, dtype=float)
    if array.ndim == 3:
        array = array[..., 1]
    if array.ndim != 2:
        raise ValueError(f"Unexpected SHAP output shape: {array.shape}")
    return array[0]


def explain_prediction(model: VitalsModel, values: dict[str, float]) -> pd.Series:
    """SHAP contribution of each vital (log-odds of Abnormal), computed on the IMPUTED input."""
    imputed = model.pipeline[:-1].transform(_to_frame(model, values))
    raw = _get_explainer().shap_values(np.asarray(imputed, dtype=float))
    return pd.Series(positive_class_row(raw), index=model.features, name="SHAP value")


def explanation_sentence(contributions: pd.Series) -> str:
    """One plain-language sentence about the vital with the largest effect."""
    top = contributions.abs().idxmax()
    value = contributions[top]
    if value > 0:
        return f"{top} pushed the risk up the most (SHAP {value:+.2f})."
    if value < 0:
        return f"{top} pulled the risk down the most (SHAP {value:+.2f})."
    return "No vital sign changed the risk for this reading."
