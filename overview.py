"""Overview screen: the landing view between login and the three working tabs.

The screen answers three questions in one place: what this system is, whether
each model can actually run right now, and which tab to open for what.

Every number is read from `config.py`, so a corrected metric moves here too, and
the caveat lines are built from the same config values for the same reason. Each
caveat is one line: the full wording stays on the Model Evaluation tab.
"""

import streamlit as st

import config
import model_status
import ui

# One pointer per tab: (short card label, hint, what the visitor gets there).
# Keyed by the exact tab names in config.TAB_NAMES; tests/test_overview.py fails
# if a tab is renamed without updating this map. The card label is shorter than
# the tab name so all three cards keep a one-line title and their bodies line up.
TAB_POINTERS: dict[str, tuple[str, str, str]] = {
    "Vital-Signs Risk Screening": (
        "Vital-signs screening",
        "tab 1",
        "Four vitals in, a Normal or Abnormal verdict with its probability and the contribution of each sign.",
    ),
    "Brain Stroke Detection": (
        "Stroke detection",
        "tab 2",
        "One axial CT slice in, boxes for hemorrhage and ischemia, and a slice-level verdict.",
    ),
    "Model Evaluation": (
        "Model evaluation",
        "tab 3",
        "The notebooks' hold-out and validation scores, the ablation, and both caveats in full.",
    ),
}


# ---------------------------------------------------------------------------
# Data for the screen (pure functions, so they can be tested without a page)
# ---------------------------------------------------------------------------
def vitals_headline() -> list[tuple[str, float]]:
    """The vital-signs model's headline numbers, labelled the way the notebooks label them."""
    holdout = config.VITALS_HOLDOUT
    return [
        ("Accuracy", holdout["Accuracy"]),
        ("Macro F1", holdout["Macro F1"]),
        ("ROC-AUC", holdout["ROC-AUC"]),
    ]


def stroke_headline() -> list[tuple[str, float]]:
    """The stroke detector's headline numbers, from the validation run."""
    overall = config.STROKE_OVERALL_METRICS
    return [
        ("Precision", overall["Precision"]),
        ("Recall", overall["Recall"]),
        ("mAP@0.5", overall["mAP50"]),
    ]


def vitals_caveat_line() -> str:
    """One line of the Model Evaluation tab's caveat: the accuracy is a property of the data."""
    accuracy = config.VITALS_HOLDOUT["Accuracy"]
    temp_only = config.VITALS_ABLATION["TEMP only"]["Accuracy"]
    without_temp = config.VITALS_ABLATION["Without TEMP (HR, RESP, SpO2)"]["Accuracy"]
    baseline = config.VITALS_BASELINES["Always Abnormal"]["Accuracy"]
    return (
        f"<strong>{accuracy:.4f} measures the data, not a patient.</strong> TEMP alone scores {temp_only:.4f}; "
        f"without it the model falls to {without_temp:.4f}, barely above the {baseline:.4f} always-Abnormal "
        "baseline. The readings are synthetic."
    )


def stroke_caveat_line() -> str:
    """One line of the Model Evaluation tab's caveat: the weakest class and the split."""
    ischemia = config.STROKE_CLASS_METRICS_FULL["Ischemia"]["Recall"]
    hemorrhage = config.STROKE_CLASS_METRICS_FULL["Hemorrhage"]["Recall"]
    return (
        f"<strong>Ischemia recall {ischemia:.3f}, against {hemorrhage:.3f} for hemorrhage.</strong> The split "
        "was made by image, not by patient, so these scores may be optimistic."
    )


def readiness_line(statuses: list[model_status.ModelStatus]) -> tuple[str, str]:
    """One sentence about both models: (note tone, text). Says what is missing, and that the rest still works."""
    missing = [status for status in statuses if not status.ready]
    if not missing:
        return "ok", "Both model files are in place: every tab below runs."
    if len(missing) == 1:
        status = missing[0]
        files = ", ".join(f"<code>{name}</code>" for name in status.missing)
        verb = "is" if len(status.missing) == 1 else "are"
        return "warn", f"{status.name} cannot run yet: {files} {verb} missing from <code>models/</code>."
    files = ", ".join(f"<code>{name}</code>" for status in missing for name in status.missing)
    names = " and ".join(status.name.lower() for status in missing)
    return "warn", f"Neither model can run yet ({names}). Files missing from <code>models/</code>: {files}."


def tab_pointers() -> list[tuple[str, str, str]]:
    """(card label, hint, what you get) in the order of the tab strip."""
    pointers = []
    for name in config.TAB_NAMES:
        label, hint, body = TAB_POINTERS.get(name, (name, "", "Open this tab."))
        pointers.append((label, hint, body))
    return pointers


# ---------------------------------------------------------------------------
# The screen
# ---------------------------------------------------------------------------
def render_overview() -> None:
    ui.section("Overview", "what this system does, and what state it is in")
    statuses = model_status.model_statuses()
    by_key = {status.key: status for status in statuses}

    _render_system(statuses)

    left, right = st.columns(2, gap="large")
    with left:
        _render_model(by_key["vitals"], "XGBoost &middot; tab 1", vitals_headline(), vitals_caveat_line())
    with right:
        _render_model(by_key["stroke"], "YOLO11s &middot; tab 2", stroke_headline(), stroke_caveat_line())

    _render_pointers()


def _render_system(statuses: list[model_status.ModelStatus]) -> None:
    with st.container(border=True):
        ui.card_title("The system", "one login, two models")
        st.markdown(
            "Two trained models behind one login: an XGBoost classifier that screens four vital signs for an "
            "Abnormal reading, and a YOLO11s detector that marks hemorrhage and ischemia on one axial CT slice. "
            "Each has its own tab, and the notebooks' numbers behind both are on a third."
        )
        st.markdown(
            "A graduation-project **research prototype, not a clinical device**: no result here is a diagnosis, "
            "and both models were trained on small, partly synthetic data."
        )
        tone, sentence = readiness_line(statuses)
        ui.note(sentence, tone=tone)


def _render_model(
    status: model_status.ModelStatus,
    hint: str,
    headline: list[tuple[str, float]],
    caveat: str,
) -> None:
    with st.container(border=True):
        ui.card_title(status.name, hint)
        ui.status_row("Model files", status.ready, status.state_text)
        for column, (label, value) in zip(st.columns(len(headline)), headline):
            with column:
                st.metric(label, f"{value:.4f}")
        st.caption(f"Scored on data neither model trained on. Full results on tab 3.")
        ui.note(caveat, tone="warn")


def _render_pointers() -> None:
    pointers = tab_pointers()
    for column, (name, hint, body) in zip(st.columns(len(pointers), gap="large"), pointers):
        with column:
            with st.container(border=True):
                ui.card_title(name, hint)
                st.markdown(body)
