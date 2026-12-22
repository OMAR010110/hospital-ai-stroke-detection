# UI restyle: what changed and why

The logic is untouched: `database.py`, `services/`, the values in `config.py` are as they were, and the 53 original tests still pass
(59 in total, with the six new ones for Tab 3). `auth.py` changed in `render_login_form()` only. `pytest`: 59 passed.

## Files

| File | Change |
|---|---|
| `ui.py` | **New.** Design tokens, one stylesheet, and the components the pages use: brand header, disclaimer strip, section heading, card label, verdict banner, empty state, note, driver rows. No logic, no data. |
| `.streamlit/config.toml` | Added a `[theme]` block: teal primary, off-white canvas, white surfaces, ink text. |
| `app.py` | Header and sidebar are designed rather than default: brand bar with two status chips, the full app title as a subtitle, a disclaimer strip, and a sidebar with session, model readiness and logout. |
| `auth.py` | `render_login_form()` only: two columns, brand panel on the left, the form in a bordered card. Messages, `clear_on_submit` and the flow are unchanged. |
| `tab_vitals.py` | Input card on the left, result card on the right. Verdict banner, two metrics, SHAP chart, a signed row per vital sign, and an empty state before the first prediction. |
| `tab_stroke.py` | Input card on the left, result card on the right. Verdict banner, detections and top-confidence metrics, the two images side by side, the detections table, and designed empty and "no boxes" states. |
| `tab_eval.py` | **New: Tab 3.** Model Evaluation: headline metric cards, per-class tables, the ablation with in-table accuracy bars, permutation importance, grouped CV, threshold trade-off, the stroke per-class and recall views, and the COCO/training detail in an expander. Two warning-toned caveat cards. |
| `config.py` | Third tab name; a `Tab 3` block with every evaluation number, each annotated with the notebook section it came from, plus the two caveat texts. |
| `ui.py` | One addition: a `warn` tone for `note()`, so a caveat can be designed instead of being a bare Streamlit alert. |
| `README.md` | `tab_eval.py` in the structure, plus a section on what Tab 3 shows. |

## Why these choices

- **One accent colour (teal), red and green only for verdicts.** Colour carries meaning on a clinical
  screen, so the palette stays quiet everywhere except where a result is stated.
- **Cards, not columns of loose widgets.** Each card has an uppercase label and one job: input or
  result. The result card always holds the verdict, so the eye lands in the same place on both tabs.
- **The verdict is a banner, not `st.success`.** A tinted banner with a pill reads faster than a
  markdown heading inside an alert, and it keeps the probability and the threshold beside the label.
- **Empty and error states are designed.** Both result cards open with an empty state that says what
  will appear there. Validation errors stay real `st.error` elements, because the tests and the manual
  test script check them, restyled globally so they look like part of the design.
- **Streamlit's own widgets wherever they fit.** `st.columns`, `st.container(border=True)`,
  `st.metric`, `st.tabs`, `st.form`. CSS fills only the gaps: the shell, the cards, the banners.
- **No new dependency.** No component library, no custom frontend, no external font.

## Behaviour kept identical

Login gate before any model loads, bcrypt auth and the timing equaliser, session-key isolation
(`vitals_` / `stroke_`), `@st.cache_resource` model caching, validation messages and the disabled
Predict button, the confidence slider and its "threshold changed" notice, the DICOM experimental
path, the class-name guard, the prediction log, and logout clearing the session.

## Overview screen

The Overview sits above the tab strip, between the disclaimer and the tabs, so it is the first thing after
login without changing the three working tabs. It shows what the system is in two lines, both models as
cards with their live readiness (the same `model_status.model_statuses()` signal the sidebar reads) and their
headline metrics read from `config.py`, one short line of each model's caveat, and a pointer card into each
of the three tabs. A fourth tab was rejected: it would put a screen that does no work between the visitor and
the tools, and the tab strip stays exactly `config.TAB_NAMES` (the existing tests assert that).

Files: `overview.py` (new, the screen and its data functions), `model_status.py` (new, readiness in one place),
`ui.py` (`status_row()` so the sidebar and the Overview draw the same line), `app.py` (sidebar uses the shared
readiness, Overview rendered before the tabs), `tests/test_overview.py` (9 new tests). 68 tests pass.
