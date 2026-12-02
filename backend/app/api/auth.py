"""Authentication API endpoints."""

from secrets import token_urlsafe
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, status
from fastapi.security import OAuth2PasswordRequestForm
from sqlalchemy.orm import Session

from backend.app.core.database import get_db
from backend.app.models.user import User
from backend.app.schemas.auth import TokenResponse, UserProfile
from backend.app.security.authentication import get_current_user
from backend.app.security.password import (
    hash_password,
    verify_password,
)
from backend.app.security.tokens import create_access_token
from backend.app.services import user_service


router = APIRouter(
    prefix="/auth",
    tags=["Authentication"],
)

# Used for password verification when an email does not exist.
# This helps reduce timing differences between login outcomes.
_DUMMY_PASSWORD_HASH = hash_password(token_urlsafe(32))


@router.post("/login", response_model=TokenResponse)
def login(
    form_data: Annotated[OAuth2PasswordRequestForm, Depends()],
    db: Annotated[Session, Depends(get_db)],
) -> TokenResponse:
    """Authenticate a user and issue a JWT access token."""

    try:
        user = user_service.get_user_by_email(
            db,
            form_data.username,
        )
    except (TypeError, ValueError):
        user = None

    if user is None:
        verify_password(
            form_data.password,
            _DUMMY_PASSWORD_HASH,
        )

        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Incorrect email or password.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    password_is_valid = verify_password(
        form_data.password,
        user.hashed_password,
    )

    if not password_is_valid or not user.is_active:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Incorrect email or password.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    access_token = create_access_token(
        subject=user.id,
    )

    return TokenResponse(
        access_token=access_token,
        token_type="bearer",
    )


@router.get("/me", response_model=UserProfile)
def read_current_user(
    current_user: Annotated[User, Depends(get_current_user)],
) -> User:
    """Return the currently authenticated user's profile."""

    return current_user
