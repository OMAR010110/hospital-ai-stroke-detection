"""Tab 1 UI: vital-signs risk screening (4-feature model: HR, RESP, SpO2, TEMP).

Structure: an input card on the left, a result card on the right. The logic is
untouched; only the layout and the presentation of the result changed.
"""

import pandas as pd
import streamlit as st

import config
import database
import ui
from services import ModelLoadError
from services.vitals_service import (
    explain_prediction,
    explanation_sentence,
    load_vitals_model,
    predict_risk,
    validate_vitals,
)

PREFIX = "vitals_"  # every session_state key of this tab starts with this prefix
RESULT_KEY = f"{PREFIX}result"


def render_vitals_tab(username: str) -> None:
    ui.section("Vital-signs risk screening", "HR · RESP · SpO2 · TEMP")
    st.caption("All four fields are required. Values are checked against the model's hard limits before Predict is enabled.")

    if not (config.VITALS_MODEL_PATH.exists() and config.VITALS_METADATA_PATH.exists()):
        st.warning("The vital-signs model files are missing from the `models/` folder. See README > Setup.")

    input_col, result_col = st.columns([1.05, 1], gap="large")

    with input_col:
        with st.container(border=True):
            ui.card_title("Patient reading", "one row of vitals")
            values = _render_inputs()
            validation = validate_vitals(values)
            _render_validation(validation)
            if st.button(
                "Predict", key=f"{PREFIX}predict", type="primary", disabled=not validation.is_valid,
                use_container_width=True,
            ):
                _run_prediction(values, username)

    with result_col:
        with st.container(border=True):
            ui.card_title("Result", "model output and reason")
            _render_result(values)

    _render_about()


def _render_inputs() -> dict[str, float | None]:
    """Four number inputs in a 2x2 grid. Empty inputs return None."""
    values: dict[str, float | None] = {}
    columns = st.columns(2)
    for index, (name, spec) in enumerate(config.VITAL_SPECS.items()):
        with columns[index % 2]:
            values[name] = st.number_input(
                f"{spec.label} [{spec.unit}]",
                value=None,
                step=spec.step,
                format="%.1f" if spec.step < 1 else "%.0f",
                placeholder=spec.placeholder,
                key=f"{PREFIX}{name}",
            )
    return values


def _render_validation(validation) -> None:
    """Keep the real Streamlit alerts (they are what the tests and the manual script check)."""
    for message in validation.errors:
        st.error(message)
    for message in validation.warnings:
        st.warning(message)
    if validation.missing:
        st.info("Fill in: " + ", ".join(validation.missing))


def _run_prediction(values: dict[str, float | None], username: str) -> None:
    """Predict + explain, then store the result in session_state for this tab only."""
    try:
        model = load_vitals_model()
        prediction = predict_risk(model, values)
        contributions = explain_prediction(model, values)
    except ModelLoadError as exc:
        st.error(str(exc))
        return

    st.session_state[RESULT_KEY] = {
        "inputs": dict(values),
        "label": prediction.label,
        "is_abnormal": prediction.is_abnormal,
        "probability": prediction.probability,
        "threshold": model.threshold,
        "contributions": contributions,
    }
    database.log_prediction(username, "vitals", f"{prediction.label} (p={prediction.probability:.3f})")


def _render_result(current_values: dict[str, float | None]) -> None:
    result = st.session_state.get(RESULT_KEY)
    if result is None:
        ui.empty_state(
            "&#128200;",
            "No reading yet",
            "Enter the four vital signs and press Predict. The verdict, its probability "
            "and the contribution of each vital sign will appear here.",
        )
        return

    if result["inputs"] != current_values:
        st.info("The inputs changed after this prediction. Press **Predict** again to update it.")

    is_abnormal = result["is_abnormal"]
    ui.verdict(
        label=result["label"].upper(),
        tone="critical" if is_abnormal else "ok",
        meta=f"Abnormal probability {result['probability']:.1%} · threshold {result['threshold']:.2f}",
        pill="Flagged" if is_abnormal else "Not flagged",
    )

    metric_col, threshold_col = st.columns(2)
    with metric_col:
        st.metric("Abnormal risk", f"{result['probability']:.1%}")
    with threshold_col:
        st.metric("Threshold", f"{result['threshold']:.2f}")
    st.caption("Flagged Abnormal when probability ≥ the threshold in `model_metadata.pkl`.")

    _render_shap_chart(result["contributions"])


def _render_shap_chart(contributions: pd.Series) -> None:
    st.markdown(
        '<div class="hai-card-title" style="margin-top:0.9rem">Why · contribution of each vital sign</div>',
        unsafe_allow_html=True,
    )
    chart_data = pd.DataFrame(
        {
            "Raises risk": contributions.clip(lower=0),
            "Lowers risk": contributions.clip(upper=0),
        }
    )
    st.bar_chart(chart_data, horizontal=True, color=[ui.CHART_UP, ui.CHART_DOWN], x_label="SHAP value (log-odds)")
    ui.driver_rows(contributions)
    st.markdown(f'<div class="hai-note">{explanation_sentence(contributions)}</div>', unsafe_allow_html=True)
    st.caption("Positive values raise the Abnormal risk, negative values lower it, relative to the model's average output.")


def _render_about() -> None:
    with st.expander("About this model"):
        st.markdown(
            """
- **Model:** scikit-learn Pipeline = median imputation → XGBoost classifier (100 trees, depth 4).
- **Inputs:** HR, RESP, SpO2, TEMP only. The dataset has no age, gender, blood pressure or BMI.
- **Evaluation:** recording-grouped train/test split and grouped 5-fold CV (53 recordings),
  so near-identical consecutive readings never appear in both train and test.
- **Hold-out results (XGBoost, from the training notebook):** accuracy 0.9924, ROC-AUC 0.9988.

**Known limitation - read before trusting a result**

- **TEMP dominates the prediction.** In the ablation study, TEMP alone reached accuracy 0.9915,
  while HR + RESP + SpO2 without TEMP dropped to ROC-AUC 0.59.
- **The dataset's temperature range (about 21-49 °C) is not physiologically realistic.**
- Therefore these results **must not be generalised to real clinical use**.
"""
        )
