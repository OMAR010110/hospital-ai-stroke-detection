"""Password hashing and user storage (uses a temporary SQLite file)."""

import sqlite3

import pytest

import auth


def test_hash_is_not_plain_text_and_is_salted():
    first, second = auth.hash_password("correct horse"), auth.hash_password("correct horse")
    assert b"correct horse" not in first
    assert first != second  # random salt


def test_verify_password():
    stored = auth.hash_password("correct horse")
    assert auth.verify_password("correct horse", stored)
    assert not auth.verify_password("wrong horse", stored)


def test_password_longer_than_72_bytes_is_refused():
    with pytest.raises(ValueError):
        auth.hash_password("x" * 73)
    assert not auth.verify_password("x" * 73, auth.hash_password("x" * 72))


def test_create_and_authenticate(tmp_path):
    db = tmp_path / "users.db"
    auth.create_user("doctor1", "s3cret-pass", db_path=db)
    assert auth.authenticate("doctor1", "s3cret-pass", db_path=db)
    assert not auth.authenticate("doctor1", "wrong-pass", db_path=db)
    assert not auth.authenticate("nobody", "s3cret-pass", db_path=db)
    assert auth.user_count(db_path=db) == 1


def test_database_never_stores_plain_password(tmp_path):
    db = tmp_path / "users.db"
    auth.create_user("doctor1", "s3cret-pass", db_path=db)
    with sqlite3.connect(db) as conn:
        stored = conn.execute("SELECT password_hash FROM users").fetchone()[0]
    assert b"s3cret-pass" not in stored and stored.startswith(b"$2")


def test_duplicate_user_is_rejected(tmp_path):
    db = tmp_path / "users.db"
    auth.create_user("doctor1", "s3cret-pass", db_path=db)
    with pytest.raises(ValueError, match="already exists"):
        auth.create_user("doctor1", "another-pass", db_path=db)


@pytest.mark.parametrize("username, password", [("ab", "longenough"), ("doctor1", "short")])
def test_weak_credentials_are_rejected(tmp_path, username, password):
    with pytest.raises(ValueError):
        auth.create_user(username, password, db_path=tmp_path / "users.db")
