"""Tab 2 logic that does not need the YOLO model: slice decision, class check, preprocessing, drawing."""

import cv2
import numpy as np
import pytest

import config
from services import ModelLoadError
from services.stroke_service import (
    Detection,
    UploadError,
    apply_brain_window,
    check_class_names,
    classify_slice,
    detections_table,
    draw_detections,
    preprocess_upload,
)


def box(name: str, confidence: float) -> Detection:
    return Detection(name, confidence, 10, 20, 60, 80)


# --- slice-level logic -------------------------------------------------------
def test_no_detections():
    result = classify_slice([], 0.25)
    assert result.label == "No stroke finding detected"
    assert result.confidence is None


def test_hemorrhage_only():
    result = classify_slice([box("Hemorrhage", 0.6), box("Hemorrhage", 0.8)], 0.25)
    assert result.label == config.SLICE_HEMORRHAGIC
    assert result.confidence == pytest.approx(0.8)


def test_ischemia_only():
    result = classify_slice([box("Ischemia", 0.4)], 0.25)
    assert result.label == config.SLICE_ISCHEMIC
    assert result.confidence == pytest.approx(0.4)


def test_both_classes_uses_highest_confidence_overall():
    result = classify_slice([box("Hemorrhage", 0.5), box("Ischemia", 0.7)], 0.25)
    assert result.label == config.SLICE_BOTH
    assert result.confidence == pytest.approx(0.7)


def test_boxes_below_threshold_are_ignored():
    detections = [box("Hemorrhage", 0.3), box("Ischemia", 0.9)]
    assert classify_slice(detections, 0.5).label == config.SLICE_ISCHEMIC
    assert classify_slice(detections, 0.95).label == config.SLICE_NONE


# --- model class check ---------------------------------------------------------
def test_expected_class_names_pass():
    check_class_names({0: "Hemorrhage", 1: "Ischemia"})


def test_coco_model_is_rejected():
    with pytest.raises(ModelLoadError):
        check_class_names({0: "person", 1: "bicycle", 2: "car"})


# --- preprocessing --------------------------------------------------------------
def encode_png(image: np.ndarray) -> bytes:
    ok, buffer = cv2.imencode(".png", image)
    assert ok
    return buffer.tobytes()


def test_color_png_is_decoded_as_is():
    image = np.random.default_rng(0).integers(0, 256, (64, 48, 3), dtype=np.uint8)
    decoded = preprocess_upload(encode_png(image), "slice.png")
    assert decoded.shape == (64, 48, 3) and decoded.dtype == np.uint8
    assert np.array_equal(decoded, image)  # no extra preprocessing


def test_grayscale_png_becomes_three_channels():
    decoded = preprocess_upload(encode_png(np.full((32, 32), 128, dtype=np.uint8)), "SLICE.PNG")
    assert decoded.shape == (32, 32, 3)


@pytest.mark.parametrize(
    "data, filename",
    [
        (b"not an image", "slice.png"),  # cannot be decoded
        (b"", "slice.png"),              # empty
        (b"abc", "report.pdf"),          # wrong type
        (b"not a dicom", "slice.dcm"),   # invalid DICOM
    ],
)
def test_bad_uploads_are_rejected(data, filename):
    with pytest.raises(UploadError):
        preprocess_upload(data, filename)


def test_oversized_upload_is_rejected():
    with pytest.raises(UploadError):
        preprocess_upload(b"0" * (config.MAX_UPLOAD_MB * 1024 * 1024 + 1), "big.png")


def test_brain_window():
    hu = np.array([-1000.0, 0.0, 40.0, 80.0, 1000.0])
    assert apply_brain_window(hu, level=40, width=80).tolist() == [0, 0, 128, 255, 255]


def test_dicom_is_windowed_to_three_channels():
    pydicom = pytest.importorskip("pydicom")
    from io import BytesIO

    from pydicom.dataset import FileMetaDataset
    from pydicom.uid import CTImageStorage, ExplicitVRLittleEndian, generate_uid

    meta = FileMetaDataset()
    meta.MediaStorageSOPClassUID = CTImageStorage
    meta.MediaStorageSOPInstanceUID = generate_uid()
    meta.TransferSyntaxUID = ExplicitVRLittleEndian
    ds = pydicom.Dataset()
    ds.file_meta = meta
    ds.PatientName = "Test^Patient"  # must never reach the output
    ds.Rows, ds.Columns = 4, 4
    ds.SamplesPerPixel, ds.PhotometricInterpretation = 1, "MONOCHROME2"
    ds.BitsAllocated, ds.BitsStored, ds.HighBit, ds.PixelRepresentation = 16, 16, 15, 0
    ds.RescaleSlope, ds.RescaleIntercept = 1, -1024
    ds.PixelData = np.full((4, 4), 1024 + 40, dtype=np.uint16).tobytes()  # 40 HU everywhere
    buffer = BytesIO()
    ds.save_as(buffer, enforce_file_format=True)

    image = preprocess_upload(buffer.getvalue(), "slice.dcm")
    assert isinstance(image, np.ndarray) and image.shape == (4, 4, 3)
    assert np.all(image == 128)  # 40 HU is the centre of the 40/80 window


# --- drawing --------------------------------------------------------------------
def test_draw_detections_returns_new_image():
    image = np.zeros((100, 100, 3), dtype=np.uint8)
    annotated = draw_detections(image, [box("Hemorrhage", 0.9), box("Ischemia", 0.5)])
    assert annotated.shape == image.shape
    assert image.sum() == 0 and annotated.sum() > 0  # original untouched


def test_detections_table_columns():
    table = detections_table([box("Ischemia", 0.123456)])
    assert list(table.columns) == ["Class", "Confidence", "x1", "y1", "x2", "y2"]
    assert table.iloc[0]["Confidence"] == pytest.approx(0.123)
