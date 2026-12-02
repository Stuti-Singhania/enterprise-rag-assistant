"""FastAPI authentication dependencies."""

from typing import Annotated

import jwt
from fastapi import Depends, HTTPException, status
from fastapi.security import OAuth2PasswordBearer
from sqlalchemy.orm import Session

from backend.app.core.database import get_db
from backend.app.models.user import User
from backend.app.services import user_service
from backend.app.security.tokens import decode_access_token


oauth2_scheme = OAuth2PasswordBearer(
    tokenUrl="/auth/login",
)


def credentials_exception() -> HTTPException:
    """Return a standard invalid-credentials response."""

    return HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="Could not validate credentials.",
        headers={"WWW-Authenticate": "Bearer"},
    )


def get_current_user(
    token: Annotated[str, Depends(oauth2_scheme)],
    db: Annotated[Session, Depends(get_db)],
) -> User:
    """
    Validate the JWT and load the current user from SQLite.

    The database remains the source of truth for the user's role
    and active status.
    """

    try:
        claims = decode_access_token(token)
        subject = claims["sub"]

        if not subject.isascii() or not subject.isdecimal():
            raise ValueError("Invalid user identifier.")

        user_id = int(subject)

        if user_id <= 0:
            raise ValueError("Invalid user identifier.")

    except (jwt.InvalidTokenError, KeyError, ValueError):
        raise credentials_exception() from None

    user = user_service.get_user_by_id(db, user_id)

    if user is None or not user.is_active:
        raise credentials_exception()

    return user
