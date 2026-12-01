"""User management operations."""

import re

from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from backend.app.models.user import User, UserRole


EMAIL_PATTERN = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")


def normalize_email(email: str) -> str:
    """Validate and normalize an email address."""

    if not isinstance(email, str):
        raise TypeError("Email must be a string.")

    normalized = email.strip().lower()

    if len(normalized) > 320 or not EMAIL_PATTERN.fullmatch(normalized):
        raise ValueError("A valid email address is required.")

    return normalized


def normalize_role(role: UserRole | str) -> UserRole:
    """Validate and normalize a user role."""

    if isinstance(role, UserRole):
        return role

    if not isinstance(role, str):
        raise TypeError("Role must be a string or UserRole.")

    normalized = role.strip().casefold()

    for supported_role in UserRole:
        if supported_role.value.casefold() == normalized:
            return supported_role

    allowed = ", ".join(role.value for role in UserRole)
    raise ValueError(f"Invalid role. Choose one of: {allowed}.")


def create_user(
    db: Session,
    *,
    email: str,
    hashed_password: str,
    role: UserRole | str,
) -> User:
    """Create a user using an already-hashed password."""

    normalized_email = normalize_email(email)
    normalized_role = normalize_role(role)

    if not isinstance(hashed_password, str) or not hashed_password.strip():
        raise ValueError("A non-empty password hash is required.")

    existing_user = db.scalar(
        select(User).where(User.email == normalized_email)
    )

    if existing_user is not None:
        raise ValueError("A user with this email already exists.")

    user = User(
        email=normalized_email,
        hashed_password=hashed_password,
        role=normalized_role,
    )

    try:
        db.add(user)
        db.commit()
        db.refresh(user)
    except IntegrityError as exc:
        db.rollback()
        raise ValueError(
            "Unable to create user. The email may already exist."
        ) from exc

    return user


def get_user_by_email(db: Session, email: str) -> User | None:
    """Retrieve a user by normalized email address."""

    normalized_email = normalize_email(email)

    return db.scalar(
        select(User).where(User.email == normalized_email)
    )


def get_user_by_id(db: Session, user_id: int) -> User | None:
    """Retrieve a user by primary key."""

    if not isinstance(user_id, int) or isinstance(user_id, bool) or user_id <= 0:
        raise ValueError("user_id must be a positive integer.")

    return db.get(User, user_id)


def list_users(
    db: Session,
    *,
    skip: int = 0,
    limit: int = 100,
) -> list[User]:
    """Return users with pagination."""

    if not isinstance(skip, int) or isinstance(skip, bool) or skip < 0:
        raise ValueError("skip must be a non-negative integer.")

    if (
        not isinstance(limit, int)
        or isinstance(limit, bool)
        or not 1 <= limit <= 1000
    ):
        raise ValueError("limit must be between 1 and 1000.")

    statement = (
        select(User)
        .order_by(User.id)
        .offset(skip)
        .limit(limit)
    )

    return list(db.scalars(statement).all())


def update_user_role(
    db: Session,
    *,
    user_id: int,
    role: UserRole | str,
) -> User | None:
    """Update a user's role through a trusted administrative operation."""

    user = get_user_by_id(db, user_id)

    if user is None:
        return None

    user.role = normalize_role(role)

    db.commit()
    db.refresh(user)

    return user


def set_user_active_status(
    db: Session,
    *,
    user_id: int,
    is_active: bool,
) -> User | None:
    """Activate or deactivate a user account."""

    if not isinstance(is_active, bool):
        raise TypeError("is_active must be a boolean.")

    user = get_user_by_id(db, user_id)

    if user is None:
        return None

    user.is_active = is_active

    db.commit()
    db.refresh(user)

    return user
