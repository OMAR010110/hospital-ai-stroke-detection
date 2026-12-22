"""Entry point: `streamlit run app.py`.

Flow: branded header + disclaimer -> login gate -> overview -> three isolated tabs.
Nothing model-related is loaded before the user is authenticated.
"""

import streamlit as st

import auth
import config
import model_status
import overview
import ui
from tab_eval import render_eval_tab
from tab_stroke import render_stroke_tab
from tab_vitals import render_vitals_tab

st.set_page_config(
    page_title="Hospital AI",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded",
)


def render_header() -> None:
    ui.brand_header()
    ui.disclaimer()


def render_sidebar(username: str) -> None:
    """Sidebar: identity, model readiness, and the only button on the page (Logout)."""
    with st.sidebar:
        st.markdown(
            """
<div class="hai-side-brand">
  <div class="hai-side-mark">&#10010;</div>
  <div>
    <div class="hai-side-name">Hospital AI</div>
    <div class="hai-side-tag">Decision support</div>
  </div>
</div>
""",
            unsafe_allow_html=True,
        )
        st.markdown('<div class="hai-side-label">Session</div>', unsafe_allow_html=True)
        st.markdown(
            f'<div class="hai-session"><div class="hai-session-user">{username}</div>'
            f'<div class="hai-session-role">Clinician session</div></div>',
            unsafe_allow_html=True,
        )

        st.markdown('<div class="hai-side-label">Models</div>', unsafe_allow_html=True)
        # Same readiness the Overview screen shows: one check, in model_status.py.
        for status in model_status.model_statuses():
            ui.status_row(status.name, status.ready)

        st.markdown('<div class="hai-side-label">Account</div>', unsafe_allow_html=True)
        # on_click runs before the next rerun, so the page redraws as logged out.
        st.button("Logout", key="logout", on_click=auth.logout, use_container_width=True)
        st.markdown(
            '<div class="hai-side-foot">Uploaded images stay in memory for this session only. '
            "Logging out clears the inputs and results of both tabs.</div>",
            unsafe_allow_html=True,
        )


def main() -> None:
    ui.inject_theme()
    render_header()
    if not auth.is_logged_in():
        auth.render_login_form()
        return  # stop here: no tabs, no models, no data before login

    username = auth.current_user()
    render_sidebar(username)
    overview.render_overview()  # the landing view: what this is, then the tools
    vitals_tab, stroke_tab, eval_tab = st.tabs(config.TAB_NAMES)
    with vitals_tab:
        render_vitals_tab(username)
    with stroke_tab:
        render_stroke_tab(username)
    with eval_tab:
        render_eval_tab()


main()
