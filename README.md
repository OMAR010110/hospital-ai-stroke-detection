# Hospital AI: Vital-Signs Screening & Brain-Stroke Detection

Two machine-learning models in one Streamlit app, built as my computer-science graduation project. An XGBoost pipeline flags abnormal vital signs and explains every prediction with SHAP; a YOLO11s detector finds hemorrhage and ischemia on a single CT slice. The app also carries a Model Evaluation screen, so the numbers below can be checked inside the product instead of in a notebook.

> **Clinical decision-support only.** Not a diagnosis, and not a replacement for a doctor or radiologist.

**Demo:** a 50-second walkthrough of the whole app - sign-in, Overview, vitals screening, CT detection and the evaluation tab. [Watch the demo (MP4, 50 s)](https://github.com/OMAR010110/hospital-ai-stroke-detection/releases/download/v1.0.0/hospital_ai_demo_en.mp4).

---

## The two models

### 1. Vital-signs risk screening

Input: HR, RESP, SpO2, TEMP. Output: Normal / Abnormal, a probability, and a SHAP contribution per vital sign.

Pipeline: median imputer -> XGBoost, trained on 25,493 readings from 53 recordings. Held-out test set: 5,291 readings from 11 recordings.

| Metric | Value |
|---|---|
| Accuracy | 0.9924 |
| Macro F1 | 0.9887 |
| ROC-AUC | 0.9988 |
| Recall (Abnormal) | 0.9912 |
| Precision (Abnormal) | 0.9993 |

Grouped 5-fold cross-validation on the training set: 0.969 +/- 0.018 accuracy.

**The caveat that matters: temperature alone reproduces this model.** Trained on TEMP only it scores 0.9915 accuracy; the same model without TEMP falls to 0.8057, barely above the 0.7919 "always Abnormal" baseline. In this dataset every reading at or below 37 C is labelled Normal and every reading above it Abnormal, and the temperature range (21-49 C) is not physiological. So 0.9924 measures how the synthetic dataset was generated, not whether the model could screen a real patient. Treat it as a pipeline check, which is exactly how the Model Evaluation tab labels it.

### 2. Brain-stroke detection

Input: one CT slice (PNG/JPG; DICOM experimental). Output: bounding boxes plus a slice-level result for Hemorrhage and Ischemia.

Model: YOLO11s, 9.4M parameters, 512 px, 100 epochs. Validation split: 1,330 images and 506 instances.

| Class | Precision | Recall | mAP@0.5 | mAP@0.5-0.95 |
|---|---|---|---|---|
| Hemorrhage | 0.836 | 0.731 | 0.812 | 0.543 |
| Ischemia | 0.683 | 0.443 | 0.494 | 0.272 |
| Overall | 0.760 | 0.587 | 0.653 | 0.408 |

**The caveats:** the split was made by image, not by patient, so slices from one patient can sit in both training and validation and these scores may be optimistic. A 200-image external test set has not been scored quantitatively yet. And the number to read first is ischemia recall: 0.443 against 0.731 for hemorrhage, so the model misses more than half of ischemic findings. Detection is not triage.

---

## Run it locally

Python 3.12 is recommended (the vital-signs model was trained on 3.12.10).

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate      macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

The stroke weights are 17 MB, so they are published as a release asset rather than committed. Download [best.pt](https://github.com/OMAR010110/hospital-ai-stroke-detection/releases/download/v1.0.0/best.pt) and drop it into `models/`; the two vital-signs model files are small and already in the repo. Everything else about the release is on the [v1.0.0 page](https://github.com/OMAR010110/hospital-ai-stroke-detection/releases/tag/v1.0.0).

Create a login, then start the app:

```bash
python create_user.py doctor1     # the password is typed at a hidden prompt
streamlit run app.py
```

Open http://localhost:8501 and sign in. Without `models/best.pt` the app still runs: the Overview shows the stroke model as missing, and the CT tab explains what to add.

---

## Project structure

```
.
├── app.py                  # entry point: header, login gate, tabs, logout
├── overview.py             # the Overview screen above the tabs
├── auth.py                 # bcrypt hashing, users in SQLite, session handling
├── create_user.py          # CLI to add a user
├── database.py             # SQLite connection + optional prediction log
├── config.py               # all paths, thresholds, bounds, class names, metrics
├── ui.py                   # theme tokens, stylesheet and small UI components
├── model_status.py         # which model files are present, for the Overview
├── tab_vitals.py           # Tab 1 UI
├── tab_stroke.py           # Tab 2 UI
├── tab_eval.py             # Tab 3 UI: model evaluation, read-only numbers
├── services/
│   ├── vitals_service.py   # cached load, validation, predict, SHAP
│   └── stroke_service.py   # cached load, preprocessing, inference, drawing
├── models/                 # vital-signs models (best.pt comes from Releases)
├── data/                   # hospital_ai.db is created here on first run
├── tests/                  # pytest suite
├── docs/                   # run checklist, manual test script, design notes
├── .streamlit/config.toml  # upload size limit, theme, no usage statistics
└── requirements.txt
```

## Tests

```bash
pytest
```

The suite covers input validation, the four slice-level outcomes, PNG / grayscale / DICOM preprocessing, SHAP output shapes, bcrypt hashing, the login gate and the evaluation tab. Tests that need a model file skip themselves when it is absent.

## Design decisions worth knowing

- **Login first.** Nothing renders before sign-in, and models load only when Predict or Analyze is pressed.
- **One preprocessing function for the CT tab.** `preprocess_upload()` in `services/stroke_service.py` decodes PNG/JPG to BGR exactly the way `cv2.imread` did during training, so the input distribution matches.
- **Tab isolation.** Every `session_state` key is namespaced per tab, so working in one tab never resets the other.
- **Validation before prediction.** Invalid vitals disable the button; NaN or out-of-range values never reach the model.
- **Privacy.** Uploaded images stay in memory, are never written to disk, and are cleared on logout. No DICOM header field is ever displayed. The optional prediction log stores only timestamp, username, tab and result.
- **Presentation is separate from logic.** Colours and components live in `ui.py`; the page modules only describe structure.
- **Every evaluation figure has one home.** The numbers in `config.py` are transcribed from the notebooks' printed output with the section they came from, so a correction is made in one place and the app never re-computes a score.

## Known limitations and next steps

- The vital-signs dataset is synthetic and its label is effectively a function of temperature, as described above. A real screening model needs real vitals.
- The stroke split is image-level, not patient-level. Re-splitting by patient and scoring the external test set is the next step.
- DICOM support is experimental: the brain window (level 40, width 80) has not been verified to match the training PNGs.
- Confidence threshold is the notebook's 0.25 and has not been tuned for sensitivity.
- Grad-CAM / EigenCAM heat maps are not included; SHAP covers the tabular model.

## Dataset credit

The stroke detector was trained on the **TEKNOFEST 2021 Stroke Dataset** (Koc et al., Eurasian Journal of Medicine, 2022). The vital-signs model was trained on the public synthetic `Human_vital_signs_R.csv` dataset. Thanks to both for making the work possible.

---

Built by **Omar Reefat** - [GitHub](https://github.com/OMAR010110) - [LinkedIn](https://www.linkedin.com/in/omar-reefat-9394a3249/)
