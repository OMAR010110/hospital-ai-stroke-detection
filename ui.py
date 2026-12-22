"""Visual layer: theme tokens, the global stylesheet and small reusable components.

Everything cosmetic lives here, so the page modules stay readable: they describe
what a screen contains, this module decides how it looks. No model, database or
session logic belongs in this file.

Streamlit's own widgets are used wherever they are good enough (columns,
containers, metrics, forms). The CSS below only fills the gaps those options do
not cover: the page shell, the card surface, the verdict badges and the empty
states. Every element a test or the manual test script looks for (alerts,
buttons, inputs) is still a real Streamlit widget.
"""

import re

import streamlit as st

import config

# ---------------------------------------------------------------------------
# Design tokens - the only place colours and radii are written down
# ---------------------------------------------------------------------------
INK = "#0F1B2D"          # headings
INK_SOFT = "#3C4C61"     # body text
MUTED = "#6B7C93"        # captions and labels
ACCENT = "#0E6F8E"       # clinical teal, the single accent colour
ACCENT_DEEP = "#0A5670"
ACCENT_WASH = "#E9F3F6"
SURFACE = "#FFFFFF"      # card background
CANVAS = "#F4F7FA"       # page background
BORDER = "#E1E8EF"
CRITICAL = "#B42318"
CRITICAL_WASH = "#FEF3F2"
OK = "#067647"
OK_WASH = "#ECFDF3"
WARN = "#B54708"
WARN_WASH = "#FFFAEB"
RADIUS = "14px"

# Chart colours: one for "pushes risk up", one for "pulls risk down".
CHART_UP = "#C0392B"
CHART_DOWN = "#12805C"

_STYLESHEET = """
<style>
:root {
  --hai-ink: __INK__;
  --hai-ink-soft: __INK_SOFT__;
  --hai-muted: __MUTED__;
  --hai-accent: __ACCENT__;
  --hai-border: __BORDER__;
  --hai-radius: __RADIUS__;
}

/* ---- page shell -------------------------------------------------------- */
.stApp { background: __CANVAS__; }
[data-testid="stHeader"] { background: transparent; }
.block-container { padding-top: 1.6rem; padding-bottom: 3rem; max-width: 1240px; }
html, body, [class*="css"], .stApp, [data-testid="stMarkdownContainer"] {
  font-family: "Inter", "Segoe UI", system-ui, -apple-system, "Helvetica Neue", Arial, sans-serif;
  color: __INK_SOFT__;
}
h1, h2, h3, h4, h5 { color: __INK__; letter-spacing: -0.01em; }

/* ---- brand header ------------------------------------------------------ */
.hai-header {
  display: flex; align-items: center; justify-content: space-between; gap: 1.25rem;
  background: linear-gradient(100deg, #0F1B2D 0%, #14304A 58%, #0E6F8E 100%);
  border-radius: var(--hai-radius); padding: 1.35rem 1.6rem; margin-bottom: 0.9rem;
  box-shadow: 0 10px 24px -18px rgba(15, 27, 45, 0.75);
}
.hai-header-left { display: flex; align-items: center; gap: 1rem; }
.hai-mark {
  width: 46px; height: 46px; border-radius: 12px; flex: 0 0 auto;
  background: rgba(255, 255, 255, 0.10); border: 1px solid rgba(255, 255, 255, 0.22);
  display: flex; align-items: center; justify-content: center;
  color: #FFFFFF; font-size: 1.35rem; line-height: 1;
}
.hai-brand { color: #FFFFFF; font-size: 1.32rem; font-weight: 700; letter-spacing: -0.02em; }
.hai-brand-sub { color: #C6D6E4; font-size: 0.80rem; margin-top: 0.18rem; max-width: 46ch; line-height: 1.35; }
.hai-chips { display: flex; gap: 0.45rem; flex-wrap: wrap; justify-content: flex-end; }
.hai-chip {
  font-size: 0.70rem; font-weight: 600; letter-spacing: 0.06em; text-transform: uppercase;
  padding: 0.32rem 0.6rem; border-radius: 999px; white-space: nowrap;
  background: rgba(255, 255, 255, 0.14); color: #FFFFFF; border: 1px solid rgba(255, 255, 255, 0.24);
}
.hai-chip--alert { background: rgba(255, 173, 92, 0.20); border-color: rgba(255, 200, 140, 0.55); color: #FFE2C2; }

/* ---- disclaimer strip -------------------------------------------------- */
.hai-disclaimer {
  display: flex; gap: 0.7rem; align-items: flex-start;
  background: __WARN_WASH__; border: 1px solid #F3D9B0; border-left: 4px solid __WARN__;
  border-radius: 10px; padding: 0.7rem 0.95rem; margin-bottom: 1.35rem;
  color: #6B4412; font-size: 0.86rem; line-height: 1.45;
}
.hai-disclaimer strong { color: #4A2E0B; }
.hai-disclaimer-icon { font-size: 0.95rem; line-height: 1.35; }

/* ---- section headings -------------------------------------------------- */
.hai-section { display: flex; align-items: baseline; gap: 0.7rem; margin: 0.1rem 0 0.15rem; }
.hai-section-title { color: __INK__; font-size: 1.18rem; font-weight: 700; letter-spacing: -0.015em; }
.hai-section-note { color: __MUTED__; font-size: 0.85rem; }

/* ---- cards (st.container(border=True)) --------------------------------- */
[data-testid="stVerticalBlockBorderWrapper"] {
  background: __SURFACE__; border: 1px solid var(--hai-border); border-radius: var(--hai-radius);
  box-shadow: 0 1px 2px rgba(16, 24, 40, 0.04); padding: 0.35rem 0.15rem;
}
.hai-card-title {
  display: flex; align-items: center; justify-content: space-between; gap: 0.75rem;
  font-size: 0.74rem; font-weight: 700; letter-spacing: 0.09em; text-transform: uppercase;
  color: __MUTED__; margin: 0 0 0.55rem; padding-bottom: 0.55rem;
  border-bottom: 1px solid #EEF2F6;
}
.hai-card-hint { text-transform: none; letter-spacing: 0; font-weight: 500; font-size: 0.78rem; color: __MUTED__; }

/* ---- verdict banner ---------------------------------------------------- */
.hai-verdict {
  display: flex; align-items: center; justify-content: space-between; gap: 1rem;
  border-radius: 12px; padding: 1rem 1.15rem; border: 1px solid transparent;
}
.hai-verdict--critical { background: __CRITICAL_WASH__; border-color: #FBD5D0; }
.hai-verdict--ok { background: __OK_WASH__; border-color: #C7EBD6; }
.hai-verdict--warn { background: __WARN_WASH__; border-color: #F3D9B0; }
.hai-verdict-label {
  font-size: 1.18rem; font-weight: 750; letter-spacing: -0.01em; line-height: 1.2;
}
.hai-verdict--critical .hai-verdict-label { color: __CRITICAL__; }
.hai-verdict--ok .hai-verdict-label { color: __OK__; }
.hai-verdict--warn .hai-verdict-label { color: __WARN__; }
.hai-verdict-meta { font-size: 0.80rem; color: __MUTED__; margin-top: 0.25rem; }
.hai-pill {
  font-size: 0.70rem; font-weight: 700; letter-spacing: 0.07em; text-transform: uppercase;
  padding: 0.3rem 0.6rem; border-radius: 999px; white-space: nowrap; border: 1px solid transparent;
}
.hai-pill--critical { background: #FFFFFF; color: __CRITICAL__; border-color: #F4BDB6; }
.hai-pill--ok { background: #FFFFFF; color: __OK__; border-color: #A9DFC0; }
.hai-pill--warn { background: #FFFFFF; color: __WARN__; border-color: #EFCFA2; }

/* ---- driver rows (Tab 1 explanation) ----------------------------------- */
.hai-drivers { margin-top: 0.35rem; border-top: 1px solid #EEF2F6; }
.hai-driver {
  display: flex; justify-content: space-between; gap: 1rem; padding: 0.42rem 0;
  border-bottom: 1px solid #F4F7FA; font-size: 0.86rem; color: __INK_SOFT__;
}
.hai-driver:last-child { border-bottom: none; }
.hai-driver-name { font-weight: 600; color: __INK__; }
.hai-driver-val { font-variant-numeric: tabular-nums; font-weight: 600; }
.hai-up { color: __CRITICAL__; }
.hai-down { color: __OK__; }

/* ---- empty state ------------------------------------------------------- */
.hai-empty {
  display: flex; flex-direction: column; align-items: center; text-align: center;
  gap: 0.35rem; padding: 2.1rem 1.2rem; border: 1px dashed #D3DDE7;
  border-radius: 12px; background: #FBFCFE;
}
.hai-empty-icon { font-size: 1.45rem; opacity: 0.75; }
.hai-empty-title { color: __INK__; font-weight: 650; font-size: 0.95rem; }
.hai-empty-body { color: __MUTED__; font-size: 0.84rem; max-width: 40ch; line-height: 1.45; }

/* ---- designed callouts (non-widget notes) ------------------------------ */
.hai-note {
  display: flex; gap: 0.6rem; align-items: flex-start; font-size: 0.85rem; line-height: 1.45;
  border-radius: 10px; padding: 0.6rem 0.8rem; border: 1px solid #E1E8EF; background: #F7FAFC;
  color: __INK_SOFT__;
}
.hai-note--info { background: __ACCENT_WASH__; border-color: #CBE3EB; color: #10475C; }
.hai-note--ok { background: __OK_WASH__; border-color: #C7EBD6; color: #05543A; }
.hai-note--warn { background: __WARN_WASH__; border-color: #F3D9B0; color: #6B4412; }
.hai-note--warn strong { color: #4A2E0B; }

/* ---- Streamlit widgets, tuned to the palette --------------------------- */
[data-testid="stAlert"] {
  border-radius: 10px; border: 1px solid #E1E8EF; font-size: 0.86rem; padding: 0.15rem 0.1rem;
}
[data-testid="stAlert"] p { font-size: 0.86rem; line-height: 1.45; }

.stButton > button, [data-testid="stFormSubmitButton"] button {
  border-radius: 9px; font-weight: 600; font-size: 0.88rem; border: 1px solid #D3DDE7;
  padding: 0.5rem 1.1rem; transition: background 120ms ease, border-color 120ms ease;
}
.stButton > button[kind="primary"], [data-testid="stFormSubmitButton"] button {
  background: __ACCENT__; border-color: __ACCENT__; color: #FFFFFF;
}
.stButton > button[kind="primary"]:hover, [data-testid="stFormSubmitButton"] button:hover {
  background: __ACCENT_DEEP__; border-color: __ACCENT_DEEP__; color: #FFFFFF;
}
.stButton > button[kind="primary"] *, [data-testid="stFormSubmitButton"] button *,
[data-testid="stFormSubmitButton"] button {
  color: #FFFFFF !important; -webkit-text-fill-color: #FFFFFF !important;
}
.stButton > button[kind="primary"]:disabled {
  background: #DCE5EE; border-color: #DCE5EE;
}
.stButton > button[kind="primary"]:disabled, .stButton > button[kind="primary"]:disabled * {
  color: #6B7C93 !important; -webkit-text-fill-color: #6B7C93 !important;
}
.stButton > button:not([kind="primary"]):hover { border-color: __ACCENT__; color: __ACCENT__; }

[data-testid="stNumberInput"] input, [data-testid="stTextInput"] input {
  border-radius: 9px; font-variant-numeric: tabular-nums;
}
[data-testid="stWidgetLabel"] p, [data-testid="stWidgetLabel"] label {
  font-size: 0.82rem; font-weight: 600; color: __INK__;
}
[data-testid="stFileUploaderDropzone"] {
  border-radius: 10px; border: 1px dashed #C6D4E0; background: #FBFCFE;
}
[data-testid="stSlider"] [data-testid="stThumbValue"] { font-weight: 700; color: __ACCENT__; }

[data-testid="stMetric"] {
  background: #FBFCFE; border: 1px solid #EEF2F6; border-radius: 10px; padding: 0.6rem 0.8rem;
}
[data-testid="stMetricLabel"] p {
  font-size: 0.72rem !important; font-weight: 700; letter-spacing: 0.07em;
  text-transform: uppercase; color: __MUTED__;
}
[data-testid="stMetricValue"] { color: __INK__; font-size: 1.42rem; font-variant-numeric: tabular-nums; }

/* ---- tabs -------------------------------------------------------------- */
[data-testid="stTabs"] [data-baseweb="tab-list"] {
  gap: 0.35rem; border-bottom: 1px solid var(--hai-border); padding-bottom: 0;
}
[data-testid="stTabs"] [data-baseweb="tab"] {
  height: 2.6rem; padding: 0 1rem; border-radius: 9px 9px 0 0; font-weight: 600; font-size: 0.9rem;
  color: __MUTED__;
}
[data-testid="stTabs"] [aria-selected="true"] { color: __ACCENT__; background: #FFFFFF; }
[data-testid="stTabs"] [data-baseweb="tab-highlight"] { background: __ACCENT__; height: 2px; }

[data-testid="stDataFrame"] { border-radius: 10px; overflow: hidden; border: 1px solid #EEF2F6; }

/* ---- sidebar ----------------------------------------------------------- */
[data-testid="stSidebar"] { background: #FFFFFF; border-right: 1px solid var(--hai-border); }
[data-testid="stSidebar"] .block-container { padding-top: 1.4rem; }
.hai-side-brand { display: flex; align-items: center; gap: 0.6rem; margin-bottom: 1.1rem; }
.hai-side-mark {
  width: 34px; height: 34px; border-radius: 9px; background: __INK__; color: #FFFFFF;
  display: flex; align-items: center; justify-content: center; font-size: 1rem;
}
.hai-side-name { font-weight: 700; color: __INK__; font-size: 0.98rem; letter-spacing: -0.01em; }
.hai-side-tag { font-size: 0.72rem; color: __MUTED__; }
.hai-side-label {
  font-size: 0.68rem; font-weight: 700; letter-spacing: 0.1em; text-transform: uppercase;
  color: __MUTED__; margin: 1.1rem 0 0.45rem;
}
.hai-session {
  background: #F7FAFC; border: 1px solid #E9EFF5; border-radius: 10px; padding: 0.6rem 0.75rem;
}
.hai-session-user { font-weight: 650; color: __INK__; font-size: 0.92rem; }
.hai-session-role { font-size: 0.76rem; color: __MUTED__; }
.hai-status { display: flex; align-items: center; gap: 0.55rem; font-size: 0.83rem; padding: 0.3rem 0; color: __INK_SOFT__; }
.hai-dot { width: 8px; height: 8px; border-radius: 50%; flex: 0 0 auto; }
.hai-dot--ok { background: #12B76A; box-shadow: 0 0 0 3px rgba(18, 183, 106, 0.14); }
.hai-dot--missing { background: #F79009; box-shadow: 0 0 0 3px rgba(247, 144, 9, 0.16); }
.hai-side-foot { font-size: 0.72rem; color: __MUTED__; line-height: 1.5; margin-top: 0.9rem; }

/* ---- small screens ----------------------------------------------------- */
@media (max-width: 700px) {
  .block-container { padding-left: 1rem; padding-right: 1rem; }
  .hai-header { flex-direction: column; align-items: flex-start; gap: 0.9rem; padding: 1.1rem 1.15rem; }
  .hai-chips { justify-content: flex-start; }
  .hai-brand { font-size: 1.15rem; }
  .hai-brand-sub { font-size: 0.74rem; }
  .hai-section { flex-wrap: wrap; }
  .hai-verdict { flex-direction: column; align-items: flex-start; gap: 0.55rem; }
  .hai-verdict-label { font-size: 1.05rem; }
  [data-testid="stTabs"] [data-baseweb="tab-list"] { overflow-x: auto; flex-wrap: nowrap; }
  [data-testid="stTabs"] [data-baseweb="tab"] { padding: 0 0.7rem; font-size: 0.82rem; }
}

/* ---- login ------------------------------------------------------------- */
.hai-login-hero {
  background: linear-gradient(160deg, #0F1B2D 0%, #17324C 62%, #0E6F8E 100%);
  border-radius: var(--hai-radius); padding: 2.2rem 1.9rem; color: #FFFFFF; min-height: 100%;
  box-shadow: 0 18px 40px -28px rgba(15, 27, 45, 0.8);
}
.hai-login-hero h2 { color: #FFFFFF; font-size: 1.5rem; margin: 0.9rem 0 0.5rem; letter-spacing: -0.02em; }
.hai-login-hero p { color: #C6D6E4; font-size: 0.88rem; line-height: 1.55; margin: 0; }
.hai-login-points { margin-top: 1.5rem; display: flex; flex-direction: column; gap: 0.75rem; }
.hai-login-point { display: flex; gap: 0.6rem; font-size: 0.85rem; color: #DCE7F1; line-height: 1.4; }
.hai-login-point span:first-child { color: #7FD3E8; }
.hai-login-title { color: __INK__; font-size: 1.15rem; font-weight: 700; letter-spacing: -0.01em; }
.hai-login-sub { color: __MUTED__; font-size: 0.85rem; margin-bottom: 0.6rem; }
</style>
"""


def _css() -> str:
    """Fill the tokens into the stylesheet (kept out of the f-string to stay readable)."""
    tokens = {
        "__INK__": INK,
        "__INK_SOFT__": INK_SOFT,
        "__MUTED__": MUTED,
        "__ACCENT__": ACCENT,
        "__ACCENT_DEEP__": ACCENT_DEEP,
        "__ACCENT_WASH__": ACCENT_WASH,
        "__SURFACE__": SURFACE,
        "__CANVAS__": CANVAS,
        "__BORDER__": BORDER,
        "__CRITICAL__": CRITICAL,
        "__CRITICAL_WASH__": CRITICAL_WASH,
        "__OK__": OK,
        "__OK_WASH__": OK_WASH,
        "__WARN__": WARN,
        "__WARN_WASH__": WARN_WASH,
        "__RADIUS__": RADIUS,
    }
    css = _STYLESHEET
    for token, value in tokens.items():
        css = css.replace(token, value)
    return css


def inject_theme() -> None:
    """Add the stylesheet once per page render."""
    st.markdown(_css(), unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------
def _bold(text: str) -> str:
    """Turn **markdown bold** into <strong>, since the text is placed inside HTML."""
    return re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", text)


def brand_header() -> None:
    """Product header: mark, product name, the full title from config, and status chips."""
    st.markdown(
        f"""
<div class="hai-header">
  <div class="hai-header-left">
    <div class="hai-mark">&#10010;</div>
    <div>
      <div class="hai-brand">Hospital AI</div>
      <div class="hai-brand-sub">{config.APP_TITLE}</div>
    </div>
  </div>
  <div class="hai-chips">
    <span class="hai-chip">Research prototype</span>
    <span class="hai-chip hai-chip--alert">Not for clinical use</span>
  </div>
</div>
""",
        unsafe_allow_html=True,
    )


def disclaimer() -> None:
    """The clinical disclaimer, as a designed strip instead of a bare warning box."""
    st.markdown(
        f'<div class="hai-disclaimer"><span class="hai-disclaimer-icon">&#9888;</span>'
        f'<div>{_bold(config.DISCLAIMER)}</div></div>',
        unsafe_allow_html=True,
    )


def section(title: str, note: str = "") -> None:
    """Heading for a tab body."""
    note_html = f'<span class="hai-section-note">{note}</span>' if note else ""
    st.markdown(f'<div class="hai-section"><span class="hai-section-title">{title}</span>{note_html}</div>',
                unsafe_allow_html=True)


def card_title(title: str, hint: str = "") -> None:
    """Uppercase label at the top of a bordered container."""
    hint_html = f'<span class="hai-card-hint">{hint}</span>' if hint else ""
    st.markdown(f'<div class="hai-card-title"><span>{title}</span>{hint_html}</div>', unsafe_allow_html=True)


def verdict(label: str, tone: str, meta: str = "", pill: str = "") -> None:
    """Big result banner. tone is one of: critical, ok, warn."""
    pill_html = f'<span class="hai-pill hai-pill--{tone}">{pill}</span>' if pill else ""
    meta_html = f'<div class="hai-verdict-meta">{meta}</div>' if meta else ""
    st.markdown(
        f'<div class="hai-verdict hai-verdict--{tone}">'
        f'<div><div class="hai-verdict-label">{label}</div>{meta_html}</div>{pill_html}</div>',
        unsafe_allow_html=True,
    )


def status_row(name: str, ready: bool, state: str = "") -> None:
    """One readiness line with the coloured dot the sidebar uses: name, dot, state."""
    state = state or ("Ready" if ready else "File missing")
    dot = "ok" if ready else "missing"
    st.markdown(
        f'<div class="hai-status"><span class="hai-dot hai-dot--{dot}"></span>'
        f'<span>{name} &middot; {state}</span></div>',
        unsafe_allow_html=True,
    )


def empty_state(icon: str, title: str, body: str) -> None:
    """Placeholder for a panel that has nothing to show yet."""
    st.markdown(
        f'<div class="hai-empty"><div class="hai-empty-icon">{icon}</div>'
        f'<div class="hai-empty-title">{title}</div><div class="hai-empty-body">{body}</div></div>',
        unsafe_allow_html=True,
    )


def note(text: str, tone: str = "info") -> None:
    """Small designed note (used where a full Streamlit alert would be too heavy).

    tone is one of: info, ok, warn.
    """
    icon = {"info": "&#8505;", "ok": "&#10003;", "warn": "&#9888;"}.get(tone, "&#8505;")
    st.markdown(f'<div class="hai-note hai-note--{tone}"><span>{icon}</span><div>{text}</div></div>',
                unsafe_allow_html=True)


def driver_rows(contributions) -> None:
    """One row per vital sign, strongest effect first, signed and colour-coded."""
    ordered = contributions.reindex(contributions.abs().sort_values(ascending=False).index)
    rows = "".join(
        f'<div class="hai-driver"><span class="hai-driver-name">{name}</span>'
        f'<span class="hai-driver-val {"hai-up" if value > 0 else "hai-down"}">{value:+.2f}</span></div>'
        for name, value in ordered.items()
    )
    st.markdown(f'<div class="hai-drivers">{rows}</div>', unsafe_allow_html=True)
