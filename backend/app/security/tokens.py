"""JWT access-token creation and verification."""

from datetime import datetime, timedelta, timezone
from typing import Any

import jwt

from backend.app.core.config import settings


def _get_signing_key() -> str:
    """Retrieve and validate the JWT signing secret."""

    secret = settings.secret_key.get_secret_value()

    if len(secret.encode("utf-8")) < 32:
        raise RuntimeError(
            "JWT signing secret must contain at least 32 bytes."
        )

    return secret


def create_access_token(
    subject: str | int,
    expires_delta: timedelta | None = None,
) -> str:
    """Create a signed JWT access token."""

    if isinstance(subject, bool):
        raise TypeError("Token subject must be a string or integer.")

    if isinstance(subject, int):
        if subject <= 0:
            raise ValueError("Token subject must be positive.")
        normalized_subject = str(subject)

    elif isinstance(subject, str):
        normalized_subject = subject.strip()

        if not normalized_subject:
            raise ValueError("Token subject cannot be empty.")

    else:
        raise TypeError("Token subject must be a string or integer.")

    if expires_delta is not None:
        if not isinstance(expires_delta, timedelta):
            raise TypeError("expires_delta must be a timedelta.")

        if expires_delta.total_seconds() <= 0:
            raise ValueError("Token expiration must be in the future.")

    now = datetime.now(timezone.utc)

    expiration = now + (
        expires_delta
        if expires_delta is not None
        else timedelta(minutes=settings.access_token_expire_minutes)
    )

    payload = {
        "sub": normalized_subject,
        "iss": settings.jwt_issuer,
        "iat": now,
        "exp": expiration,
    }

    return jwt.encode(
        payload,
        _get_signing_key(),
        algorithm=settings.jwt_algorithm,
    )


def decode_access_token(token: str) -> dict[str, Any]:
    """Verify a JWT and return its validated claims."""

    if not isinstance(token, str) or not token.strip():
        raise jwt.InvalidTokenError("A valid token string is required.")

    claims = jwt.decode(
        token,
        _get_signing_key(),
        algorithms=[settings.jwt_algorithm],
        issuer=settings.jwt_issuer,
        options={
            "require": ["exp", "iat", "iss", "sub"],
        },
    )

    subject = claims.get("sub")

    if not isinstance(subject, str) or not subject.strip():
        raise jwt.InvalidTokenError("Invalid token subject.")

    return claims
