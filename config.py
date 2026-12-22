"""Central configuration for the Hospital AI app.

Every path, threshold, bound, class name and colour lives here so that the rest
of the code never contains "magic numbers". Change values here, not in the code.
"""

import os
from dataclasses import dataclass
from pathlib import Path

# ---------------------------------------------------------------------------
# Paths (all relative to this file, so the project runs from any folder)
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"
DATA_DIR = BASE_DIR / "data"

# The SQLite file can be moved with an environment variable (useful for tests).
DB_PATH = Path(os.environ.get("HOSPITAL_AI_DB", DATA_DIR / "hospital_ai.db"))

# ---------------------------------------------------------------------------
# General UI text
# ---------------------------------------------------------------------------
APP_TITLE = "Hospital Multi-Model AI Risk Screening & Brain Stroke Detection System"
TAB_NAMES = ["Vital-Signs Risk Screening", "Brain Stroke Detection", "Model Evaluation"]
DISCLAIMER = (
    "**Clinical decision-support tool only.** Results are produced by machine-learning "
    "models trained for a graduation project. They are NOT a diagnosis and must never "
    "replace the judgement of a qualified doctor or radiologist."
)

# ---------------------------------------------------------------------------
# Authentication
# ---------------------------------------------------------------------------
MIN_USERNAME_LENGTH = 3
MIN_PASSWORD_LENGTH = 8
MAX_PASSWORD_BYTES = 72  # bcrypt only uses the first 72 bytes of a password

# Optional prediction log (timestamp, username, tab, result only - no patient data)
ENABLE_PREDICTION_LOG = True

# ---------------------------------------------------------------------------
# Tab 1 - vital-signs risk model
# ---------------------------------------------------------------------------
VITALS_MODEL_PATH = MODELS_DIR / "vital_signs_risk_model.pkl"
VITALS_METADATA_PATH = MODELS_DIR / "model_metadata.pkl"


@dataclass(frozen=True)
class VitalSpec:
    """Input rules for one vital sign.

    valid_min / valid_max  -> hard limits: values outside them are REJECTED.
    min_exclusive          -> True means the value must be strictly greater than valid_min.
    train_min / train_max  -> range seen in the training data: values outside it are
                              accepted but a WARNING is shown (the model never saw them).
    """

    label: str
    unit: str
    valid_min: float
    valid_max: float
    min_exclusive: bool
    train_min: float
    train_max: float
    step: float
    placeholder: str


# Hard limits come from the notebook's cleaning step (section 4.2):
#   HR valid 30-220, RESP must be > 0, SpO2 must be <= 100 (and > 0).
# Training ranges come from df.describe() in the notebook (section 3.1).
# TODO(Omar): replace train_min/train_max with x_train.describe() values (they were
#             read from the full dataset before the split, so they may differ slightly).
VITAL_SPECS: dict[str, VitalSpec] = {
    "HR": VitalSpec("Heart rate (HR)", "bpm", 30.0, 220.0, False, 44.0, 139.0, 1.0, "e.g. 80"),
    # RESP upper limit (80) is an assumption to block obvious typos; not from the notebook.
    "RESP": VitalSpec("Respiratory rate (RESP)", "breaths/min", 0.0, 80.0, True, 0.0, 34.0, 1.0, "e.g. 16"),
    "SpO2": VitalSpec("Oxygen saturation (SpO2)", "%", 0.0, 100.0, True, 83.0, 100.0, 1.0, "e.g. 97"),
    # TODO(Omar): TEMP bounds. The dataset's TEMP range (21-49 °C) is not physiologically
    #             plausible. 15-50 °C is only a sanity limit; 21-49 °C is the training range
    #             taken from df.describe() - confirm it with x_train["TEMP"].describe().
    "TEMP": VitalSpec("Body temperature (TEMP)", "°C", 15.0, 50.0, False, 21.0, 49.0, 0.1, "e.g. 36.6"),
}

# ---------------------------------------------------------------------------
# Tab 2 - brain-stroke detection model (Ultralytics YOLO11s)
# ---------------------------------------------------------------------------
STROKE_MODEL_PATH = MODELS_DIR / "best.pt"
STROKE_CLASS_NAMES: dict[int, str] = {0: "Hemorrhage", 1: "Ischemia"}
STROKE_IMGSZ = 512
STROKE_IOU = 0.45  # NMS IoU used for predictions in the training notebook

# Confidence threshold slider
# TODO(Omar): tune the default on the validation set for higher sensitivity.
CONF_DEFAULT = 0.25  # value used in the notebook
CONF_MIN = 0.05
CONF_MAX = 0.90
CONF_STEP = 0.05

# Upload rules
MAX_UPLOAD_MB = 10  # keep in sync with .streamlit/config.toml (server.maxUploadSize)
IMAGE_EXTENSIONS = ("png", "jpg", "jpeg")
DICOM_EXTENSIONS = ("dcm", "dicom")

# DICOM brain window (EXPERIMENTAL path)
# TODO(Omar): verify that windowed DICOM output visually matches the dataset PNGs.
DICOM_WINDOW_LEVEL = 40.0
DICOM_WINDOW_WIDTH = 80.0

# Box colours in BGR (OpenCV order): red = Hemorrhage, green = Ischemia
CLASS_COLORS_BGR: dict[str, tuple[int, int, int]] = {
    "Hemorrhage": (0, 0, 255),
    "Ischemia": (0, 200, 0),
}

# Slice-level result labels
SLICE_HEMORRHAGIC = "Hemorrhagic Stroke"
SLICE_ISCHEMIC = "Ischemic Stroke"
SLICE_BOTH = "Hemorrhagic + Ischemic findings"
SLICE_NONE = "No stroke finding detected"

# Real validation metrics from the training notebook (image-level split, 1,330 images).
STROKE_OVERALL_METRICS = {"Precision": 0.7595, "Recall": 0.5866, "mAP50": 0.6530, "mAP50-95": 0.4078}
STROKE_CLASS_METRICS = {
    "Hemorrhage": {"Precision": 0.8361, "Recall": 0.7306, "mAP50": 0.8118},
    "Ischemia": {"Precision": 0.6829, "Recall": 0.4427, "mAP50": 0.4941},
}

# ---------------------------------------------------------------------------
# Tab 3 - model evaluation
# Every figure below is copied from the printed output of the two training
# notebooks, not re-estimated in the app. Source noted next to each block:
#   ML  = Final_Project_Corrected.ipynb
#   CT  = brain-stroke-ct-1_finaaaal.ipynb
# ---------------------------------------------------------------------------
# ML section 6 (split) and section 3 (dataset shape)
VITALS_DATASET_ROWS = 25493
VITALS_DATASET_RECORDINGS = 53
VITALS_TRAIN_SIZE = 20202
VITALS_TEST_SIZE = 5291
VITALS_TEST_RECORDINGS = 11
VITALS_ABNORMAL_SHARE = 0.773  # ML section 3.3: 77.3 % Abnormal

# ML section 9: hold-out metrics of the XGBoost pipeline, 0.50 threshold
VITALS_HOLDOUT = {
    "Accuracy": 0.9924,
    "Macro F1": 0.9887,
    "ROC-AUC": 0.9988,
    "PR-AUC": 0.9997,
    "Recall (Abnormal)": 0.9912,
    "Precision (Abnormal)": 0.9993,
}

# ML section 10: classification report, support = readings in the test set
VITALS_PER_CLASS = {
    "Normal": {"Precision": 0.9674, "Recall": 0.9973, "F1": 0.9821, "Support": 1101},
    "Abnormal": {"Precision": 0.9993, "Recall": 0.9912, "F1": 0.9952, "Support": 4190},
}

# ML section 12: same model retrained on feature subsets
VITALS_ABLATION = {
    "All vitals": {"Accuracy": 0.9924, "Macro F1": 0.9887, "ROC-AUC": 0.9988},
    "TEMP only": {"Accuracy": 0.9915, "Macro F1": 0.9872, "ROC-AUC": 0.9985},
    "Without TEMP (HR, RESP, SpO2)": {"Accuracy": 0.8057, "Macro F1": 0.5663, "ROC-AUC": 0.5912},
}

# ML section 9: reference points every model should beat
VITALS_BASELINES = {
    "Always Abnormal": {"Accuracy": 0.7919, "Recall (Abnormal)": 1.0000,
                        "Precision (Abnormal)": 0.7919, "Macro F1": 0.4419},
    "Rule TEMP > 37": {"Accuracy": 0.7819, "Recall (Abnormal)": 0.7246,
                       "Precision (Abnormal)": 1.0000, "Macro F1": 0.7482},
}

# ML section 8: recording-grouped 5-fold CV on the training set, mean and SD
VITALS_CV = {
    "Accuracy": (0.969, 0.018),
    "Recall (Abnormal)": (0.978, 0.008),
    "Precision (Abnormal)": (0.982, 0.020),
    "Macro F1": (0.955, 0.029),
    "ROC-AUC": (0.995, 0.004),
}

# ML section 13.1: permutation importance on the test set, mean drop in ROC-AUC
VITALS_PERMUTATION = {"TEMP": 0.4384, "HR": 0.0017, "RESP": 0.0004, "SpO2": -0.0002}

# ML section 11: threshold analysis on the test set
VITALS_THRESHOLDS = [
    {"threshold": 0.1, "recall": 0.997, "precision": 0.968, "missed": 12, "false_alarms": 139},
    {"threshold": 0.2, "recall": 0.993, "precision": 0.988, "missed": 31, "false_alarms": 51},
    {"threshold": 0.3, "recall": 0.991, "precision": 0.998, "missed": 36, "false_alarms": 8},
    {"threshold": 0.4, "recall": 0.991, "precision": 0.999, "missed": 37, "false_alarms": 3},
    {"threshold": 0.5, "recall": 0.991, "precision": 0.999, "missed": 37, "false_alarms": 3},
    {"threshold": 0.6, "recall": 0.989, "precision": 0.999, "missed": 45, "false_alarms": 3},
    {"threshold": 0.7, "recall": 0.986, "precision": 1.000, "missed": 58, "false_alarms": 0},
    {"threshold": 0.8, "recall": 0.985, "precision": 1.000, "missed": 61, "false_alarms": 0},
    {"threshold": 0.9, "recall": 0.982, "precision": 1.000, "missed": 77, "false_alarms": 0},
]

# The honest reading of the 0.9924, in Omar's own words from ML section 15.
VITALS_CAVEAT = (
    "<strong>Temperature alone reproduces the model.</strong> Trained on TEMP only it scores 0.9915 accuracy; "
    "the same model without TEMP falls to 0.8057, barely above the 0.7919 &quot;always Abnormal&quot; baseline. "
    "In this dataset every Normal reading is at or below 37&nbsp;&deg;C and every reading above 37&nbsp;&deg;C is "
    "labelled Abnormal, and the temperature range (21-49&nbsp;&deg;C) is not physiological. "
    "So 0.9924 measures how this dataset was generated, not whether the model could screen a real patient. "
    "The data are synthetic; treat every score on this page as a pipeline check."
)

# CT: dataset and validation split, from the notebook's final summary
STROKE_DATASET = {
    "images": 6650,
    "train_images": 5320,
    "val_images": 1330,
    "val_instances": 506,
    "val_backgrounds": 885,
    "external_images": 200,
}

# CT: per-class box metrics of the final validation run (Ultralytics 8.4.216)
STROKE_CLASS_METRICS_FULL = {
    "Hemorrhage": {"Precision": 0.8361, "Recall": 0.7306, "mAP50": 0.8118,
                   "mAP50-95": 0.5431, "Instances": 219},
    "Ischemia": {"Precision": 0.6829, "Recall": 0.4427, "mAP50": 0.4941,
                 "mAP50-95": 0.2724, "Instances": 287},
}

# CT: the faster-coco-eval block printed by the same run. It reports a few
# thousandths differently from Ultralytics' own numbers (0.651 vs 0.653 mAP50).
STROKE_COCO = {
    "AP@0.5": 0.651,
    "AP@0.75": 0.421,
    "AP@0.5-0.95": 0.408,
    "AP small": 0.244,
    "AP medium": 0.420,
    "AP large": 0.489,
    "AR@100": 0.575,
}

# CT: training setup of the run that produced best.pt
STROKE_TRAINING = {
    "Architecture": "YOLO11s",
    "Parameters": "9,413,574",
    "GFLOPs": 21.4,
    "Epochs": 100,
    "Image size": 512,
    "Batch": 16,
    "Seed": 42,
}

STROKE_CAVEAT = (
    "<strong>The split was made by image, not by patient</strong>, so slices of one patient can sit in both "
    "training and validation and these scores may be optimistic. The 200-image external test set has not been "
    "quantitatively verified yet. And the number to read first is ischemia recall: 0.443, against 0.731 for "
    "hemorrhage."
)
