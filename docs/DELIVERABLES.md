# Deliverables: checklist, manual tests, requirement mapping, evaluator Q&A

## (a) Automated tests

Run `pytest` from the project folder. The suite has **53 tests, and they all pass** (verified with the versions in `requirements.txt`).

| File | What it proves |
|---|---|
| `tests/test_validation.py` | HR 30-220, RESP > 0, 0 < SpO2 ≤ 100, TEMP limits, NaN rejected, missing values block Predict, out-of-training-range → warning only |
| `tests/test_stroke_logic.py` | The 4 slice-level outcomes, threshold filtering, confidence rule, COCO model rejected, PNG decoded unchanged, grayscale → 3 channels, bad/empty/oversized/wrong-type files rejected, DICOM windowing, drawing |
| `tests/test_auth.py` | bcrypt hashes are salted and never plain text, verify right/wrong password, 72-byte limit, duplicate users, weak credentials |
| `tests/test_vitals_model.py` | SHAP binary-output shapes, plain-language sentence, real model: known Normal/Abnormal rows, SHAP values add up to the model's log-odds, invalid input never reaches the model |
| `tests/test_app.py` | UI: no tabs before login, generic failure message, both tabs after login, logout, Predict disabled while RESP = 0 |

## (b) Run checklist

- [ ] Python 3.12 virtual environment is active
- [ ] `pip install -r requirements.txt` finished without errors
- [ ] `models/vital_signs_risk_model.pkl` and `models/model_metadata.pkl` are present
- [ ] `models/best.pt` is the **trained stroke model** (not the COCO `yolo11s.pt`)
- [ ] `pytest` → all tests pass
- [ ] `python create_user.py <name>` → "User '<name>' created."
- [ ] `streamlit run app.py` → browser opens at http://localhost:8501
- [ ] Sign in works; both tabs are visible; Logout returns to the login screen
- [ ] Every `# TODO(Omar):` in `config.py` and `requirements.txt` has been checked

## (c) Manual test script

| # | Step | Expected result |
|---|---|---|
| 1 | Open the app | Title, disclaimer and **Sign in** form; no tabs |
| 2 | Sign in with a wrong password | "Invalid username or password." and still no tabs |
| 3 | Sign in with the right password | Two tabs appear; sidebar shows "Signed in as …" and **Logout** |
| **Tab 1** | | |
| 4 | Leave the inputs empty | "Fill in: HR, RESP, SpO2, TEMP" and **Predict is disabled** |
| 5 | Normal vitals: HR 94, RESP 21, SpO2 97, TEMP 36.2 → Predict | **NORMAL** (green), Abnormal probability ≈ 11 %, SHAP chart, "TEMP pulled the risk down the most" |
| 6 | Abnormal vitals: HR 101, RESP 25, SpO2 93, TEMP 38.0 → Predict | **ABNORMAL** (red), probability ≈ 99 %, "TEMP pushed the risk up the most" |
| 7 | Invalid input: set RESP = 0 | Red error "RESP must be greater than 0 …"; **Predict is disabled** |
| 8 | Invalid input: set SpO2 = 101 or HR = 250 | Error message; Predict disabled |
| 9 | Out-of-training value: TEMP = 18 | Yellow warning "outside the training range"; Predict still allowed |
| 10 | Change a value after predicting | Info "inputs changed … press Predict again" |
| 11 | Open "About this model" | TEMP-dominance limitation and "not for clinical use" |
| **Tab 2** | | |
| 12 | Switch to Tab 2 and back to Tab 1 | Tab 1 result is still shown (isolation) |
| 13 | Upload a **Normal** PNG slice from the dataset → Analyze | "No stroke finding detected", original + annotated images, no table |
| 14 | Upload a **Hemorrhage** PNG slice → Analyze | "Hemorrhagic Stroke (confidence …%)", red box(es) with label + confidence, detections table |
| 15 | Move the threshold slider | Info "threshold changed … press Analyze again" |
| 16 | Bad file: rename a text file to `test.png` and upload → Analyze | "The file could not be decoded as an image." No stack trace |
| 17 | Bad file: try a `.pdf` | The uploader refuses the type |
| 18 | Temporarily rename `models/best.pt` → Analyze | "Model file not found: models/best.pt …" (friendly message) |
| 19 | Logout | Login screen; signing in again shows empty inputs and no old results |

## (d) Requirement → implementation map

> **Note:** The PRD file was not attached, so I don't have the exact text of each FR or of Section 13.
> The rows below follow the requirements as written in the build prompt, grouped by the FR ranges it named.
> Check the FR numbers against the PRD before putting this table in the report.

| Requirement (from the prompt) | FR range | File → function | PRD deviation |
|---|---|---|---|
| Login screen first; nothing loads before login | FR-1.x | `app.py → main()`, `auth.py → render_login_form()` | - |
| bcrypt hashes in SQLite, no default credentials | FR-1.x | `auth.py → hash_password(), create_user()`, `database.py → connect()`, `create_user.py` | D7 (extra `database.py`) |
| Generic failure message | FR-1.x | `auth.py → LOGIN_FAILED_MESSAGE, authenticate()` (equal timing for unknown users) | - |
| Session + Logout | FR-1.x / FR-2.x | `auth.py → is_logged_in(), logout()`, `app.py → render_sidebar()` | - |
| Two tabs after login | FR-2.x | `app.py → main()` (`config.TAB_NAMES`) | - |
| Tab isolation in session_state | FR-2.x | `PREFIX = "vitals_"` / `"stroke_"` in `tab_vitals.py`, `tab_stroke.py` | - |
| Cached models, friendly errors | FR-2.x | `vitals_service.load_vitals_model()`, `stroke_service.load_stroke_model()`, `services.ModelLoadError` | - |
| Disclaimer | FR-2.x | `config.DISCLAIMER`, `app.py → render_header()` | - |
| Vital-sign inputs | FR-3.x | `tab_vitals._render_inputs()`, `config.VITAL_SPECS` | **D1** (4 inputs only) |
| Validation, Predict blocked while invalid | FR-3.x | `vitals_service.validate_vitals()`, `tab_vitals.render_vitals_tab()` | **D2** (TEMP limits) |
| Normal/Abnormal + probability | FR-3.x | `vitals_service.predict_risk()`, `tab_vitals._render_result()` | **D3** |
| SHAP chart + sentence | FR-3.x | `vitals_service.explain_prediction(), positive_class_row(), explanation_sentence()`, `tab_vitals._render_shap_chart()` | - |
| Upload PNG/JPG/DICOM, type/size/decode checks | FR-4.x | `stroke_service.preprocess_upload()`, `.streamlit/config.toml` | **D5** (DICOM experimental) |
| Threshold slider + Analyze | FR-4.x | `tab_stroke.render_stroke_tab()`, `config.CONF_*` | - |
| Original vs annotated image, coloured labelled boxes | FR-4.x | `stroke_service.draw_detections()`, `tab_stroke._render_result()` | - |
| Detections table | FR-4.x | `stroke_service.detections_table()` | - |
| Slice-level result + overall confidence | FR-4.x | `stroke_service.classify_slice()` | - |
| Model metrics with caveats | FR-4.x | `config.STROKE_*_METRICS`, `tab_stroke._render_about()` | **D4** |
| EigenCAM (optional) | FR-4.x | not implemented | **D6** |
| Privacy: no stored images, no DICOM metadata shown, minimal log | §5 | `tab_stroke._run_analysis()` (memory only), `stroke_service._dicom_to_bgr()` (returns pixels only), `database.log_prediction()` | - |
| **Definition-of-Done-type items** | §13 | | |
| Runs with `streamlit run app.py` | §13 | `app.py` | - |
| Tests pass | §13 | `tests/` (53 passed) | - |
| Load-time targets | §13 | Measured on a 2-core CPU: vitals model 0.02 s; first Predict 1.8 s (SHAP import, then cached, about 0.04 s); YOLO import + load 1.3 s, first inference 1.4 s, then 0.16 s. First Analyze through the UI ≈ 5 s in total | - |
| No stack traces for bad files / missing models | §13 | `UploadError`, `ModelLoadError`, catch-all in `tab_stroke._run_analysis()` | - |
| Deviations documented | §13 | `README.md` section 6 | - |

## (e) Five questions an evaluator is likely to ask

**1. "Your vital-signs model is 99 % accurate. Why should we not trust it?"**
Because it is mostly a temperature classifier. The ablation shows that TEMP alone gives 0.9915 accuracy, and without
TEMP the ROC-AUC falls to 0.59. The dataset's temperature range (21-49 °C) is not physiologically realistic, so the
high score reflects how this dataset was built, not real patients. The app says this in "About this model".

**2. "How did you avoid data leakage?"**
For the vital signs, the train/test split and the cross-validation are grouped by recording, so consecutive,
near-identical readings of one recording never appear on both sides. For the stroke model, the split was by image,
not by patient. That may leak, so the app states this caveat next to the metrics.

**3. "Why is Ischemia detected worse than Hemorrhage?"**
Ischemia has a recall of 0.44 against 0.73 for Hemorrhage. Early ischemic changes are subtle on CT, and many
ischemia masks are split into several small regions. Because of this, the app never presents
"No stroke finding detected" as ruling out a stroke. Lowering the threshold raises sensitivity at the cost of more
false alarms; this is the `TODO(Omar)` tuning item.

**4. "How do you protect users and patient data?"**
- Passwords are stored as salted bcrypt hashes in SQLite. There are no default accounts, and every failed login gets
  the same message.
- Images stay in memory only, and logout clears them.
- DICOM header fields are never returned or shown.
- The log keeps only timestamp, username, tab and result.

**5. "Why do PNGs get no preprocessing but DICOMs get a brain window?"**
The model was trained on the dataset's PNGs exactly as they are, and Ultralytics did its own resizing. So the app
feeds PNGs the same way, and any extra step would change the input distribution. A DICOM contains raw Hounsfield
units, so it has to be windowed (level 40 / width 80) to look like a brain-window PNG. That match is not verified
yet, which is why DICOM is marked EXPERIMENTAL.
