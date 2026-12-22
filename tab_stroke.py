"""Tab 2 UI: brain-stroke detection on a single CT slice (YOLO11s).

Structure: an input card on the left, a result card on the right (verdict,
images, detections table). The logic is untouched; only the layout and the
presentation of the result changed.
"""

import streamlit as st

import config
import database
import ui
from services import ModelLoadError
from services.stroke_service import (
    UploadError,
    classify_slice,
    detections_table,
    draw_detections,
    load_stroke_model,
    preprocess_upload,
    run_inference,
)

PREFIX = "stroke_"  # every session_state key of this tab starts with this prefix
RESULT_KEY = f"{PREFIX}result"


def render_stroke_tab(username: str) -> None:
    ui.section("Brain stroke detection", "single axial CT slice")
    st.caption(
        "Upload one axial brain CT slice as PNG/JPG (same format as the training data). "
        "DICOM upload is **EXPERIMENTAL**: a brain window is applied and results are not yet validated."
    )

    if not config.STROKE_MODEL_PATH.exists():
        st.warning(f"The stroke model `models/{config.STROKE_MODEL_PATH.name}` is missing. See README > Setup.")

    input_col, result_col = st.columns([1, 1.15], gap="large")

    with input_col:
        with st.container(border=True):
            ui.card_title("Image and threshold", f"max {config.MAX_UPLOAD_MB} MB")
            uploaded = st.file_uploader(
                "CT slice",
                type=list(config.IMAGE_EXTENSIONS + config.DICOM_EXTENSIONS),
                key=f"{PREFIX}upload",
            )
            threshold = st.slider(
                "Confidence threshold",
                min_value=config.CONF_MIN,
                max_value=config.CONF_MAX,
                value=config.CONF_DEFAULT,
                step=config.CONF_STEP,
                key=f"{PREFIX}threshold",
                help="Boxes below this confidence are ignored. Lower = more sensitive, more false alarms.",
            )
            st.caption("Lower thresholds catch more findings and raise more false alarms.")

            file_key = _file_key(uploaded)
            _forget_result_if_file_changed(file_key)

            if st.button(
                "Analyze", key=f"{PREFIX}analyze", type="primary", disabled=uploaded is None,
                use_container_width=True,
            ):
                _run_analysis(uploaded.getvalue(), uploaded.name, file_key, threshold, username)

    with result_col:
        with st.container(border=True):
            ui.card_title("Result", "slice-level verdict")
            _render_result(threshold)

    _render_about()


def _file_key(uploaded) -> str | None:
    """A stable identifier of the current upload (None when nothing is uploaded)."""
    if uploaded is None:
        return None
    return f"{getattr(uploaded, 'file_id', '')}:{uploaded.name}:{uploaded.size}"


def _forget_result_if_file_changed(file_key: str | None) -> None:
    """A result always belongs to one file: drop it when the file is removed or replaced."""
    result = st.session_state.get(RESULT_KEY)
    if result is not None and result["file_key"] != file_key:
        del st.session_state[RESULT_KEY]


def _run_analysis(file_bytes: bytes, filename: str, file_key: str, threshold: float, username: str) -> None:
    """Preprocess -> detect -> slice-level decision -> draw, then store the result in session_state."""
    try:
        image = preprocess_upload(file_bytes, filename)
        model = load_stroke_model()
        detections = run_inference(model, image, threshold)
    except (UploadError, ModelLoadError) as exc:
        st.error(str(exc))
        return
    except Exception as exc:  # unexpected inference failure: friendly message, no stack trace
        st.error(f"Analysis failed ({type(exc).__name__}). Please try another image.")
        return

    slice_result = classify_slice(detections, threshold)
    st.session_state[RESULT_KEY] = {
        "file_key": file_key,
        "threshold": threshold,
        "image": image,  # kept in memory only, never written to disk
        "annotated": draw_detections(image, detections),
        "detections": detections,
        "slice_result": slice_result,
    }
    database.log_prediction(username, "stroke", slice_result.label)


def _render_result(current_threshold: float) -> None:
    result = st.session_state.get(RESULT_KEY)
    if result is None:
        ui.empty_state(
            "&#129504;",
            "No slice analysed yet",
            "Upload a CT slice, set the confidence threshold and press Analyze. "
            "The annotated slice, the slice-level verdict and every detection appear here.",
        )
        return

    if result["threshold"] != current_threshold:
        st.info("The threshold changed after this analysis. Press **Analyze** again to update it.")

    slice_result = result["slice_result"]
    found = slice_result.confidence is not None
    meta = (
        f"Highest confidence {slice_result.confidence:.0%} · threshold {result['threshold']:.2f}"
        if found
        else f"No box above the threshold ({result['threshold']:.2f})"
    )
    ui.verdict(
        label=slice_result.label,
        tone="critical" if found else "ok",
        meta=meta,
        pill="Finding" if found else "Clear",
    )

    detections = result["detections"]
    count_col, top_col = st.columns(2)
    with count_col:
        st.metric("Detections", len(detections))
    with top_col:
        top = f"{max(d.confidence for d in detections):.0%}" if detections else "n/a"
        st.metric("Top confidence", top)

    original_col, annotated_col = st.columns(2)
    with original_col:
        st.image(result["image"], channels="BGR", caption="Original", width="stretch")
    with annotated_col:
        st.image(
            result["annotated"], channels="BGR",
            caption="Detections (red = Hemorrhage, green = Ischemia)", width="stretch",
        )

    if detections:
        st.dataframe(detections_table(detections), hide_index=True, width="stretch")
    else:
        ui.note("No boxes above the threshold. This does not rule out a stroke; check the slice at a lower threshold.")


def _render_about() -> None:
    overall = config.STROKE_OVERALL_METRICS
    with st.expander("About this model"):
        st.markdown(
            f"""
- **Model:** Ultralytics YOLO11s object detector, input size {config.STROKE_IMGSZ}, classes Hemorrhage (0) and Ischemia (1).
- **Validation set:** 1,330 images (image-level split).
- **Overall:** Precision {overall['Precision']:.4f} · Recall {overall['Recall']:.4f} · mAP50 {overall['mAP50']:.4f} · mAP50-95 {overall['mAP50-95']:.4f}
"""
        )
        st.table(
            {name: {k: f"{v:.4f}" for k, v in metrics.items()} for name, metrics in config.STROKE_CLASS_METRICS.items()}
        )
        st.markdown(
            """
**Caveats**

- The split was made **by image, not by patient**: slices of one patient may be in both
  training and validation, so these numbers may be optimistic (possible leakage).
- The 200-image external test set has **not yet been quantitatively verified**.
- **Ischemia recall (0.44) is much lower than Hemorrhage recall (0.73)**: many ischemic
  findings can be missed. "No stroke finding detected" does not rule out a stroke.
- Research / educational use only. This is **not a validated diagnostic device**.
"""
        )
