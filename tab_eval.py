"""Tab 3 UI: model evaluation.

Every number on this page is copied from the two training notebooks' printed
output - `Final_Project_Corrected.ipynb` sections 9-13 for the vital-signs
model, and the validation run in `brain-stroke-ct-1_finaaaal.ipynb` for the CT
detector. Nothing is re-estimated inside the app: the page exists so a visitor
can read the results without opening the notebooks.

The numbers live in `config.py`, each block annotated with the notebook section
it came from, so a correction is made in one place.
"""

import pandas as pd
import streamlit as st

import config
import ui

# Short row labels: the tables sit in half-width cards, and a clipped label
# would hide exactly the row that carries the story.
_ABLATION_LABELS = {
    "All vitals": "All four vitals",
    "TEMP only": "TEMP only",
    "Without TEMP (HR, RESP, SpO2)": "Without TEMP",
}


def render_eval_tab() -> None:
    ui.section("Model evaluation", "hold-out and validation results, from the training notebooks")
    st.caption(
        "Both models are scored on data they never trained on. Every figure below is the notebook's own "
        "printed output; the app does not re-compute them."
    )

    _render_vitals()
    st.write("")
    _render_stroke()
    st.write("")
    _render_provenance()


# ---------------------------------------------------------------------------
# Tab 1 model
# ---------------------------------------------------------------------------
def _render_vitals() -> None:
    holdout = config.VITALS_HOLDOUT
    with st.container(border=True):
        ui.card_title("Vital-signs risk model", "XGBoost · held-out test set")
        _metric_row(
            [
                ("Accuracy", holdout["Accuracy"]),
                ("Macro F1", holdout["Macro F1"]),
                ("ROC-AUC", holdout["ROC-AUC"]),
                ("Recall · Abnormal", holdout["Recall (Abnormal)"]),
            ]
        )
        st.caption(
            f"{config.VITALS_TEST_SIZE:,} readings from {config.VITALS_TEST_RECORDINGS} recordings held out of "
            f"training ({config.VITALS_TRAIN_SIZE:,} readings from the other "
            f"{config.VITALS_DATASET_RECORDINGS - config.VITALS_TEST_RECORDINGS} recordings were used to fit). "
            "The split is grouped by recording, so consecutive readings of one patient never sit on both sides."
        )

    with st.container(border=True):
        ui.card_title("Read this before the numbers", "why 99.2% is a property of the data")
        ui.note(config.VITALS_CAVEAT, tone="warn")

    left, right = st.columns([1, 1.25], gap="large")
    with left:
        with st.container(border=True):
            ui.card_title("Per class", "test set · 0.50 threshold")
            st.dataframe(_per_class_table(), width="stretch", height=132)
            st.caption(
                f"The dataset is {config.VITALS_ABNORMAL_SHARE:.1%} Abnormal, so a model that always answers "
                "Abnormal already scores 0.7919 accuracy. Precision and recall below are per class."
            )

    with right:
        with st.container(border=True):
            ui.card_title("Ablation", "how much does temperature carry?")
            st.dataframe(_ablation_table(), width="stretch", height=222, column_config=_ablation_columns())
            st.caption(
                "Same XGBoost, retrained on feature subsets, against two reference points. \"Without TEMP\" means "
                "HR + RESP + SpO2 only. Temperature alone matches the full model; without it the model lands on the "
                "baseline."
            )

    left, right = st.columns([1, 1.25], gap="large")
    with left:
        with st.container(border=True):
            ui.card_title("Permutation importance", "test set · ROC-AUC")
            st.dataframe(_importance_table(), width="stretch", height=192)
            st.caption("Mean drop in ROC-AUC when one vital sign is shuffled. Only TEMP matters.")

    with right:
        with st.container(border=True):
            ui.card_title("Grouped 5-fold cross-validation", "training set only")
            st.dataframe(_cv_table(), width="stretch", height=222)
            st.caption(
                "Mean ± standard deviation over five recording-grouped folds. Lower than the hold-out score, "
                "which is the honest reading of how stable the model is."
            )

    with st.expander("Threshold trade-off (test set)"):
        st.dataframe(_threshold_table(), width="stretch", height=340)
        st.caption(
            "Lowering the threshold buys recall at the cost of false alarms. The threshold is a clinical decision, "
            "not a model property: the app uses the value stored in `model_metadata.pkl`."
        )


def _per_class_table() -> pd.DataFrame:
    rows = {
        name: {
            "Precision": f"{m['Precision']:.4f}",
            "Recall": f"{m['Recall']:.4f}",
            "F1": f"{m['F1']:.4f}",
            "Readings": f"{m['Support']:,}",
        }
        for name, m in config.VITALS_PER_CLASS.items()
    }
    return pd.DataFrame(rows).T


def _ablation_table() -> pd.DataFrame:
    """Feature subsets first, then the two reference points, in the order they should be read."""
    rows = {
        _ABLATION_LABELS[name]: {
            "Accuracy": m["Accuracy"],
            "Macro F1": m["Macro F1"],
            "ROC-AUC": f"{m['ROC-AUC']:.4f}",
        }
        for name, m in config.VITALS_ABLATION.items()
    }
    for name, m in config.VITALS_BASELINES.items():
        rows[f"Reference · {name}"] = {
            "Accuracy": m["Accuracy"],
            "Macro F1": m["Macro F1"],
            "ROC-AUC": "—",  # a fixed rule outputs a label, not a probability: no AUC to report
        }
    return pd.DataFrame(rows).T


def _ablation_columns() -> dict:
    return {
        "Accuracy": st.column_config.ProgressColumn(
            "Accuracy", format="%.4f", min_value=0.0, max_value=1.0, help="Share of test readings labelled correctly."
        ),
        "Macro F1": st.column_config.NumberColumn("Macro F1", format="%.4f"),
    }


def _importance_table() -> pd.DataFrame:
    rows = {name: {"Drop in ROC-AUC": f"{value:+.4f}"} for name, value in config.VITALS_PERMUTATION.items()}
    return pd.DataFrame(rows).T


def _cv_table() -> pd.DataFrame:
    rows = {name: {"Mean ± SD": f"{mean:.3f} ± {sd:.3f}"} for name, (mean, sd) in config.VITALS_CV.items()}
    return pd.DataFrame(rows).T


def _threshold_table() -> pd.DataFrame:
    rows = {
        f"{row['threshold']:.1f}": {
            "Recall (Abnormal)": f"{row['recall']:.3f}",
            "Precision (Abnormal)": f"{row['precision']:.3f}",
            "Missed Abnormal (FN)": row["missed"],
            "False alarms (FP)": row["false_alarms"],
        }
        for row in config.VITALS_THRESHOLDS
    }
    return pd.DataFrame(rows).T


# ---------------------------------------------------------------------------
# Tab 2 model
# ---------------------------------------------------------------------------
def _render_stroke() -> None:
    overall = config.STROKE_OVERALL_METRICS
    facts = config.STROKE_DATASET
    with st.container(border=True):
        ui.card_title("Stroke detection model", "YOLO11s · validation split")
        _metric_row(
            [
                ("Precision", overall["Precision"]),
                ("Recall", overall["Recall"]),
                ("mAP@0.5", overall["mAP50"]),
                ("mAP@0.5-0.95", overall["mAP50-95"]),
            ]
        )
        st.caption(
            f"{facts['val_images']:,} validation images, {facts['val_instances']} labelled findings. "
            f"Training used {facts['train_images']:,} images from the same "
            f"{facts['images']:,}-image set; a further {facts['external_images']} images are held out as an "
            "external test set."
        )

    left, right = st.columns([1.15, 1], gap="large")
    with left:
        with st.container(border=True):
            ui.card_title("Per class", "box metrics")
            st.dataframe(_stroke_class_table(), width="stretch", height=132)
            st.caption(
                f"{config.STROKE_CLASS_METRICS_FULL['Hemorrhage']['Instances']} hemorrhage and "
                f"{config.STROKE_CLASS_METRICS_FULL['Ischemia']['Instances']} ischemia findings. "
                f"{facts['val_backgrounds']:,} of the {facts['val_images']:,} validation images contain no "
                "finding at all, so precision and recall here are about boxes, not about whole images."
            )

    with right:
        with st.container(border=True):
            ui.card_title("Recall", "the number that matters clinically")
            st.dataframe(_stroke_recall_table(), width="stretch", height=152, column_config=_recall_columns())
            st.caption(
                "More than half of ischemic findings are missed at the notebook's confidence. That is why the "
                "app says \"no stroke finding detected\" and never \"normal\"."
            )

    with st.container(border=True):
        ui.card_title("Read this before the numbers", "what these scores do not cover")
        ui.note(config.STROKE_CAVEAT, tone="warn")

    with st.expander("COCO evaluation and training setup"):
        left, right = st.columns(2, gap="large")
        with left:
            st.dataframe(_stroke_coco_table(), width="stretch", height=290)
            st.caption(
                "Averaged over both classes, IoU 0.50-0.95, maxDets 100. The COCO tool reports a few "
                "thousandths away from Ultralytics' own mAP (0.651 vs 0.653 at IoU 0.50)."
            )
        with right:
            st.dataframe(_stroke_facts_table(), width="stretch", height=290)
            st.caption("One training run on a single Tesla T4, seed 42.")


def _stroke_class_table() -> pd.DataFrame:
    rows = {
        name: {
            "Precision": f"{m['Precision']:.4f}",
            "Recall": f"{m['Recall']:.4f}",
            "mAP@0.5": f"{m['mAP50']:.4f}",
            "mAP@0.5-0.95": f"{m['mAP50-95']:.4f}",
        }
        for name, m in config.STROKE_CLASS_METRICS_FULL.items()
    }
    return pd.DataFrame(rows).T


def _stroke_recall_table() -> pd.DataFrame:
    overall = config.STROKE_OVERALL_METRICS
    rows = {"All classes": overall["Recall"]}
    rows.update({name: m["Recall"] for name, m in config.STROKE_CLASS_METRICS_FULL.items()})
    return pd.DataFrame({"Recall": rows})


def _recall_columns() -> dict:
    return {
        "Recall": st.column_config.ProgressColumn(
            "Recall", format="%.4f", min_value=0.0, max_value=1.0,
            help="Share of the labelled findings the detector recovers at the notebook's confidence.",
        )
    }


def _stroke_coco_table() -> pd.DataFrame:
    rows = {name: {"Value": f"{value:.3f}"} for name, value in config.STROKE_COCO.items()}
    return pd.DataFrame(rows).T


def _stroke_facts_table() -> pd.DataFrame:
    rows = {name: {"Value": value} for name, value in config.STROKE_TRAINING.items()}
    return pd.DataFrame(rows).T


# ---------------------------------------------------------------------------
# Provenance
# ---------------------------------------------------------------------------
def _render_provenance() -> None:
    with st.expander("Where these numbers come from"):
        st.markdown(
            f"""
- **Vital signs** - `Final_Project_Corrected.ipynb`: hold-out evaluation (section 9), detailed report and
  confusion matrix (section 10), threshold analysis (section 11), ablation (section 12), permutation
  importance (section 13). Dataset: {config.VITALS_DATASET_ROWS:,} readings in
  {config.VITALS_DATASET_RECORDINGS} recordings.
- **Stroke** - `brain-stroke-ct-1_finaaaal.ipynb`: the final validation run of `best.pt` on the validation
  split, plus the COCO evaluation printed by the same run.
- The app ships the same artifacts the notebooks produced (`models/vital_signs_risk_model.pkl`,
  `models/best.pt`). Where `best.pt` is absent, the CT tab says so in the sidebar; this page still reports the
  scores of the run that produced it.
- Nothing on this page is a clinical claim. Both models are research prototypes on small, partly synthetic
  data, and the caveats above are part of the result, not fine print.
"""
        )


def _metric_row(items) -> None:
    """A row of st.metric cards, four across."""
    for column, (label, value) in zip(st.columns(len(items)), items):
        with column:
            st.metric(label, f"{value:.4f}")
