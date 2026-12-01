"""Password hashing and verification using Argon2."""

from pwdlib import PasswordHash
from pwdlib.exceptions import HashVerificationError, UnknownHashError


password_hasher = PasswordHash.recommended()


def hash_password(password: str) -> str:
    """Return an Argon2 hash for a plain-text password."""

    if not isinstance(password, str):
        raise TypeError("Password must be a string.")

    if not password:
        raise ValueError("Password cannot be empty.")

    return password_hasher.hash(password)


def verify_password(
    plain_password: str,
    hashed_password: str,
) -> bool:
    """Verify a password against its stored hash."""

    if not isinstance(plain_password, str):
        raise TypeError("Password must be a string.")

    if not isinstance(hashed_password, str):
        raise TypeError("Password hash must be a string.")

    if not plain_password or not hashed_password:
        return False

    try:
        return password_hasher.verify(
            plain_password,
            hashed_password,
        )
    except (UnknownHashError, HashVerificationError):
        return False
