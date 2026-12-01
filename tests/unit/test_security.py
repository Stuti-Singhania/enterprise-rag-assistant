"""Tests for password hashing and JWT security utilities."""

from datetime import datetime, timedelta, timezone

import jwt
import pytest
from pydantic import SecretStr

from backend.app.security.password import (
    hash_password,
    verify_password,
)
from backend.app.security import tokens


@pytest.fixture
def configured_jwt(monkeypatch):
    """Provide an isolated signing secret for token tests."""

    monkeypatch.setattr(
        tokens.settings,
        "secret_key",
        SecretStr("test-signing-secret-" * 4),
    )


# Password tests


def test_hash_password_uses_argon2():
    hashed = hash_password("StrongPassword123!")

    assert hashed.startswith("$argon2id$")
    assert hashed != "StrongPassword123!"


def test_hash_password_generates_unique_hashes():
    first = hash_password("StrongPassword123!")
    second = hash_password("StrongPassword123!")

    assert first != second


def test_verify_correct_password():
    hashed = hash_password("StrongPassword123!")

    assert verify_password("StrongPassword123!", hashed) is True


def test_verify_incorrect_password():
    hashed = hash_password("StrongPassword123!")

    assert verify_password("WrongPassword123!", hashed) is False


def test_hash_password_rejects_empty_password():
    with pytest.raises(ValueError, match="cannot be empty"):
        hash_password("")


def test_hash_password_rejects_non_string():
    with pytest.raises(TypeError, match="string"):
        hash_password(123)


def test_verify_password_handles_empty_values():
    assert verify_password("", "some-hash") is False
    assert verify_password("password", "") is False


def test_verify_password_handles_malformed_hash():
    assert verify_password("password", "not-a-valid-hash") is False


# JWT tests


def test_create_and_decode_access_token(configured_jwt):
    token = tokens.create_access_token(subject=123)
    claims = tokens.decode_access_token(token)

    assert claims["sub"] == "123"
    assert claims["iss"] == tokens.settings.jwt_issuer
    assert "iat" in claims
    assert "exp" in claims


def test_token_has_configured_expiration(configured_jwt):
    token = tokens.create_access_token(
        subject=123,
        expires_delta=timedelta(minutes=10),
    )

    claims = tokens.decode_access_token(token)

    assert claims["exp"] - claims["iat"] == 600


def test_token_rejects_empty_subject(configured_jwt):
    with pytest.raises(ValueError, match="cannot be empty"):
        tokens.create_access_token("")


def test_token_rejects_non_positive_user_id(configured_jwt):
    with pytest.raises(ValueError, match="positive"):
        tokens.create_access_token(0)


def test_token_rejects_boolean_subject(configured_jwt):
    with pytest.raises(TypeError, match="subject"):
        tokens.create_access_token(True)


def test_token_rejects_non_positive_expiration(configured_jwt):
    with pytest.raises(ValueError, match="in the future"):
        tokens.create_access_token(
            123,
            expires_delta=timedelta(seconds=0),
        )


def test_decode_rejects_invalid_token(configured_jwt):
    with pytest.raises(jwt.InvalidTokenError):
        tokens.decode_access_token("invalid.token.value")


def test_decode_rejects_tampered_signature(configured_jwt):
    payload = {
        "sub": "123",
        "iss": tokens.settings.jwt_issuer,
        "iat": datetime.now(timezone.utc),
        "exp": datetime.now(timezone.utc) + timedelta(minutes=5),
    }

    forged_token = jwt.encode(
        payload,
        "a-different-signing-secret-" * 3,
        algorithm="HS256",
    )

    with pytest.raises(jwt.InvalidSignatureError):
        tokens.decode_access_token(forged_token)


def test_decode_rejects_expired_token(configured_jwt):
    now = datetime.now(timezone.utc)

    payload = {
        "sub": "123",
        "iss": tokens.settings.jwt_issuer,
        "iat": now - timedelta(minutes=5),
        "exp": now - timedelta(seconds=1),
    }

    expired_token = jwt.encode(
        payload,
        tokens.settings.secret_key.get_secret_value(),
        algorithm="HS256",
    )

    with pytest.raises(jwt.ExpiredSignatureError):
        tokens.decode_access_token(expired_token)


def test_decode_rejects_wrong_issuer(configured_jwt):
    now = datetime.now(timezone.utc)

    payload = {
        "sub": "123",
        "iss": "unexpected-issuer",
        "iat": now,
        "exp": now + timedelta(minutes=5),
    }

    token = jwt.encode(
        payload,
        tokens.settings.secret_key.get_secret_value(),
        algorithm="HS256",
    )

    with pytest.raises(jwt.InvalidIssuerError):
        tokens.decode_access_token(token)


def test_token_creation_requires_strong_secret(monkeypatch):
    monkeypatch.setattr(
        tokens.settings,
        "secret_key",
        SecretStr("too-short"),
    )

    with pytest.raises(RuntimeError, match="32 bytes"):
        tokens.create_access_token(123)


def test_token_requires_string_input(configured_jwt):
    with pytest.raises(jwt.InvalidTokenError):
        tokens.decode_access_token(None)


