"""Authentication: bcrypt password hashing, SQLite users, Streamlit session handling."""

import sqlite3
from functools import lru_cache
from pathlib import Path

import bcrypt
import streamlit as st

import config
import database

SESSION_USER_KEY = "auth_username"
LOGIN_FAILED_MESSAGE = "Invalid username or password."


# ---------------------------------------------------------------------------
# Password hashing (pure functions - easy to unit-test)
# ---------------------------------------------------------------------------
def validate_new_credentials(username: str, password: str) -> list[str]:
    """Return a list of problems with a new username/password (empty list = OK)."""
    problems = []
    if len(username.strip()) < config.MIN_USERNAME_LENGTH:
        problems.append(f"Username must have at least {config.MIN_USERNAME_LENGTH} characters.")
    if len(password) < config.MIN_PASSWORD_LENGTH:
        problems.append(f"Password must have at least {config.MIN_PASSWORD_LENGTH} characters.")
    if len(password.encode("utf-8")) > config.MAX_PASSWORD_BYTES:
        problems.append(f"Password must be at most {config.MAX_PASSWORD_BYTES} bytes (bcrypt limit).")
    return problems


def hash_password(password: str) -> bytes:
    """Hash a password with bcrypt (a random salt is generated for every call)."""
    password_bytes = password.encode("utf-8")
    if len(password_bytes) > config.MAX_PASSWORD_BYTES:
        raise ValueError(f"Password longer than {config.MAX_PASSWORD_BYTES} bytes.")
    return bcrypt.hashpw(password_bytes, bcrypt.gensalt())


def verify_password(password: str, password_hash: bytes) -> bool:
    """Check a password against a stored bcrypt hash."""
    try:
        return bcrypt.checkpw(password.encode("utf-8"), password_hash)
    except ValueError:  # e.g. password longer than 72 bytes or malformed hash
        return False


@lru_cache(maxsize=1)
def _dummy_hash() -> bytes:
    """A throw-away hash, so unknown usernames take as long to reject as wrong passwords."""
    return bcrypt.hashpw(b"timing-equaliser", bcrypt.gensalt())


# ---------------------------------------------------------------------------
# User storage
# ---------------------------------------------------------------------------
def create_user(username: str, password: str, db_path: Path | None = None) -> None:
    """Add a user. Raises ValueError if the input is invalid or the username exists."""
    problems = validate_new_credentials(username, password)
    if problems:
        raise ValueError(" ".join(problems))
    try:
        with database.connect(db_path) as conn:
            conn.execute(
                "INSERT INTO users (username, password_hash, created_at) VALUES (?, ?, ?)",
                (username.strip(), hash_password(password), database.utc_now()),
            )
    except sqlite3.IntegrityError as exc:
        raise ValueError(f"User '{username.strip()}' already exists.") from exc


def authenticate(username: str, password: str, db_path: Path | None = None) -> bool:
    """Return True only if the username exists and the password matches."""
    with database.connect(db_path) as conn:
        row = conn.execute(
            "SELECT password_hash FROM users WHERE username = ?", (username.strip(),)
        ).fetchone()
    if row is None:
        verify_password(password, _dummy_hash())  # same cost as a real check
        return False
    return verify_password(password, row[0])


def user_count(db_path: Path | None = None) -> int:
    """Number of registered users (used to guide the first-time setup)."""
    with database.connect(db_path) as conn:
        return conn.execute("SELECT COUNT(*) FROM users").fetchone()[0]


# ---------------------------------------------------------------------------
# Streamlit session helpers
# ---------------------------------------------------------------------------
def is_logged_in() -> bool:
    return SESSION_USER_KEY in st.session_state


def current_user() -> str | None:
    return st.session_state.get(SESSION_USER_KEY)


def logout() -> None:
    """Forget everything in this browser session: user, inputs, results and images."""
    st.session_state.clear()


def render_login_form() -> None:
    """Show the login screen. On success, store the user in session_state and rerun.

    Layout only: a brand panel on the left, the form card on the right. The
    authentication logic and every message are unchanged.
    """
    hero_col, form_col = st.columns([1.15, 1], gap="large")

    with hero_col:
        st.markdown(
            """
<div class="hai-login-hero">
  <div class="hai-mark">&#10010;</div>
  <h2>Clinical decision support,<br>behind a login.</h2>
  <p>Two independent models in one workspace: vital-signs risk screening and
  brain-stroke detection on a CT slice. Every result is an aid to a clinician,
  never a diagnosis.</p>
  <div class="hai-login-points">
    <div class="hai-login-point"><span>&#9679;</span><span>Nothing loads until you sign in: no models, no data, no tabs.</span></div>
    <div class="hai-login-point"><span>&#9679;</span><span>Each tab keeps its own inputs and results for the whole session.</span></div>
    <div class="hai-login-point"><span>&#9679;</span><span>Uploaded images stay in memory and are cleared on logout.</span></div>
  </div>
</div>
""",
            unsafe_allow_html=True,
        )

    with form_col:
        with st.container(border=True):
            st.markdown('<div class="hai-login-title">Sign in</div>', unsafe_allow_html=True)
            st.markdown(
                '<div class="hai-login-sub">Use the account created with <code>python create_user.py</code>.</div>',
                unsafe_allow_html=True,
            )
            if user_count() == 0:
                st.info(
                    "No user accounts exist yet. Create one in a terminal with:  `python create_user.py <username>`"
                )

            # clear_on_submit=True: the typed password is not kept in the browser session.
            with st.form("login_form", clear_on_submit=True):
                username = st.text_input("Username")
                password = st.text_input("Password", type="password")
                submitted = st.form_submit_button("Sign in", type="primary", use_container_width=True)

            if submitted:
                if authenticate(username, password):
                    st.session_state[SESSION_USER_KEY] = username.strip()
                    st.rerun()
                else:
                    st.error(LOGIN_FAILED_MESSAGE)
