"""Tab 2 service: load YOLO11s, preprocess uploads, run inference, slice-level logic, drawing."""

from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd
import streamlit as st

import config
from services import ModelLoadError


class UploadError(ValueError):
    """Raised when an uploaded file is the wrong type, too large or cannot be decoded."""


@dataclass(frozen=True)
class Detection:
    class_name: str
    confidence: float
    x1: int
    y1: int
    x2: int
    y2: int


@dataclass(frozen=True)
class SliceResult:
    label: str  # one of the SLICE_* labels in config.py
    confidence: float | None  # max box confidence of the winning class (None = no finding)


# ---------------------------------------------------------------------------
# Loading (cached once per server process)
# ---------------------------------------------------------------------------
def check_class_names(names: dict[int, str]) -> None:
    """Make sure the model predicts exactly Hemorrhage (0) and Ischemia (1)."""
    if dict(names) != config.STROKE_CLASS_NAMES:
        shown = dict(list(dict(names).items())[:5])
        raise ModelLoadError(
            f"models/{config.STROKE_MODEL_PATH.name} is not the stroke model: expected classes "
            f"{config.STROKE_CLASS_NAMES}, found {len(names)} classes (first ones: {shown})."
        )


@st.cache_resource(show_spinner="Loading stroke-detection model...")
def load_stroke_model() -> Any:
    """Load best.pt with Ultralytics. Raises ModelLoadError with a friendly message."""
    path = config.STROKE_MODEL_PATH
    if not path.exists():
        raise ModelLoadError(f"Model file not found: models/{path.name}. See README > Setup.")
    try:
        from ultralytics import YOLO  # imported lazily: torch is slow to import

        model = YOLO(str(path))
    except Exception as exc:
        raise ModelLoadError(f"The stroke model could not be loaded ({type(exc).__name__}: {exc}).") from exc
    check_class_names(model.names)
    return model


# ===========================================================================
# TAB 2 PREPROCESSING - the ONLY place where an uploaded file becomes model input.
#
# PNG/JPG: decoded AS-IS to a 3-channel BGR uint8 image, exactly like cv2.imread did
#          during training. No windowing, no CLAHE, no normalisation: Ultralytics
#          does its own letterbox resize and scaling inside model.predict().
# DICOM (EXPERIMENTAL): HU = pixel * RescaleSlope + RescaleIntercept, brain window,
#          scaled to uint8 and stacked to 3 channels. Header data is never returned,
#          so no patient metadata can reach the UI.
# ===========================================================================
def preprocess_upload(file_bytes: bytes, filename: str) -> np.ndarray:
    """Validate an upload and turn it into a BGR uint8 image of shape (H, W, 3)."""
    extension = Path(filename).suffix.lower().lstrip(".")
    allowed = config.IMAGE_EXTENSIONS + config.DICOM_EXTENSIONS
    if extension not in allowed:
        raise UploadError(f"Unsupported file type '.{extension}'. Allowed: {', '.join(allowed)}.")
    if len(file_bytes) == 0:
        raise UploadError("The file is empty.")
    if len(file_bytes) > config.MAX_UPLOAD_MB * 1024 * 1024:
        raise UploadError(f"The file is larger than {config.MAX_UPLOAD_MB} MB.")

    if extension in config.DICOM_EXTENSIONS:
        return _dicom_to_bgr(file_bytes)

    image = cv2.imdecode(np.frombuffer(file_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise UploadError("The file could not be decoded as an image.")
    return image


def apply_brain_window(hu: np.ndarray, level: float, width: float) -> np.ndarray:
    """Map Hounsfield units to 0-255 using a CT window (values outside are clipped)."""
    low, high = level - width / 2, level + width / 2
    scaled = (np.clip(hu, low, high) - low) / (high - low) * 255.0
    return np.round(scaled).astype(np.uint8)


def _dicom_to_bgr(file_bytes: bytes) -> np.ndarray:
    """EXPERIMENTAL: one CT slice in DICOM format -> windowed BGR uint8 image."""
    import pydicom
    from pydicom.errors import InvalidDicomError

    try:
        dataset = pydicom.dcmread(BytesIO(file_bytes))
        pixels = dataset.pixel_array.astype(np.float32)
    except InvalidDicomError as exc:
        raise UploadError("The file is not a valid DICOM file.") from exc
    except Exception as exc:  # e.g. compressed pixel data without a decoder installed
        raise UploadError(f"The DICOM pixel data could not be read ({type(exc).__name__}).") from exc

    if pixels.ndim != 2:
        raise UploadError("Only single-slice grayscale DICOM files are supported.")

    slope = float(getattr(dataset, "RescaleSlope", 1.0))
    intercept = float(getattr(dataset, "RescaleIntercept", 0.0))
    gray = apply_brain_window(pixels * slope + intercept, config.DICOM_WINDOW_LEVEL, config.DICOM_WINDOW_WIDTH)
    if getattr(dataset, "PhotometricInterpretation", "MONOCHROME2") == "MONOCHROME1":
        gray = 255 - gray  # MONOCHROME1 stores bright as low values
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)


# ---------------------------------------------------------------------------
# Inference
# ---------------------------------------------------------------------------
def run_inference(model: Any, image_bgr: np.ndarray, conf: float) -> list[Detection]:
    """Run YOLO on one BGR image and return detections sorted by confidence (highest first)."""
    result = model.predict(
        image_bgr, imgsz=config.STROKE_IMGSZ, conf=conf, iou=config.STROKE_IOU, verbose=False
    )[0]
    boxes = result.boxes
    detections = [
        Detection(model.names[int(cls)], float(score), *(int(round(v)) for v in xyxy))
        for xyxy, score, cls in zip(
            boxes.xyxy.cpu().numpy(), boxes.conf.cpu().numpy(), boxes.cls.cpu().numpy()
        )
    ]
    return sorted(detections, key=lambda d: d.confidence, reverse=True)


# ---------------------------------------------------------------------------
# Slice-level decision (pure function - unit-tested)
# ---------------------------------------------------------------------------
def classify_slice(detections: list[Detection], threshold: float) -> SliceResult:
    """Turn box detections above the threshold into one slice-level result.

    Hemorrhage only -> Hemorrhagic Stroke; Ischemia only -> Ischemic Stroke;
    both -> Hemorrhagic + Ischemic findings; none -> No stroke finding detected.
    Confidence = highest box confidence of the winning class (for "both", the
    highest confidence over all boxes).
    """
    kept = [d for d in detections if d.confidence >= threshold]
    best: dict[str, float] = {}
    for d in kept:
        best[d.class_name] = max(best.get(d.class_name, 0.0), d.confidence)

    has_hemorrhage, has_ischemia = "Hemorrhage" in best, "Ischemia" in best
    if has_hemorrhage and has_ischemia:
        return SliceResult(config.SLICE_BOTH, max(best.values()))
    if has_hemorrhage:
        return SliceResult(config.SLICE_HEMORRHAGIC, best["Hemorrhage"])
    if has_ischemia:
        return SliceResult(config.SLICE_ISCHEMIC, best["Ischemia"])
    return SliceResult(config.SLICE_NONE, None)


# ---------------------------------------------------------------------------
# Presentation helpers
# ---------------------------------------------------------------------------
def draw_detections(image_bgr: np.ndarray, detections: list[Detection]) -> np.ndarray:
    """Return a copy of the image with labelled boxes (red = Hemorrhage, green = Ischemia)."""
    canvas = image_bgr.copy()
    thickness = max(1, round(max(canvas.shape[:2]) / 256))
    font_scale = 0.4 * thickness
    for d in detections:
        color = config.CLASS_COLORS_BGR.get(d.class_name, (255, 255, 0))
        cv2.rectangle(canvas, (d.x1, d.y1), (d.x2, d.y2), color, thickness)
        text = f"{d.class_name} {d.confidence:.2f}"
        (text_w, text_h), baseline = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 1)
        top = max(d.y1 - text_h - baseline - 2, 0)  # keep the label inside the image
        cv2.rectangle(canvas, (d.x1, top), (d.x1 + text_w + 2, top + text_h + baseline + 2), color, -1)
        cv2.putText(canvas, text, (d.x1 + 1, top + text_h + 1), cv2.FONT_HERSHEY_SIMPLEX,
                    font_scale, (255, 255, 255), 1, cv2.LINE_AA)
    return canvas


def detections_table(detections: list[Detection]) -> pd.DataFrame:
    """Detections as a table: class, confidence and box corners in pixels."""
    columns = ["Class", "Confidence", "x1", "y1", "x2", "y2"]
    rows = [[d.class_name, round(d.confidence, 3), d.x1, d.y1, d.x2, d.y2] for d in detections]
    return pd.DataFrame(rows, columns=columns)
