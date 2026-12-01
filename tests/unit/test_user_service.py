"""Tests for user management operations."""

import pytest

from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from backend.app.core.database import Base
from backend.app.models.user import User, UserRole
from backend.app.services import user_service


@pytest.fixture
def db_session(tmp_path):
    """Provide an isolated temporary SQLite database."""

    database_path = tmp_path / "test_users.db"

    engine = create_engine(
        f"sqlite:///{database_path}",
        connect_args={"check_same_thread": False},
    )

    Base.metadata.create_all(bind=engine)

    TestingSessionLocal = sessionmaker(
        bind=engine,
        autoflush=False,
        expire_on_commit=False,
    )

    with TestingSessionLocal() as session:
        yield session

    engine.dispose()


def create_test_user(db_session, email="test@example.com", role=UserRole.HR):
    return user_service.create_user(
        db_session,
        email=email,
        hashed_password="$argon2id$test-hash",
        role=role,
    )


def test_create_user(db_session):
    user = create_test_user(db_session, " TEST@EXAMPLE.COM ")

    assert user.id is not None
    assert user.email == "test@example.com"
    assert user.role == UserRole.HR
    assert user.is_active is True


def test_create_user_rejects_duplicate_email(db_session):
    create_test_user(db_session)

    with pytest.raises(ValueError, match="already exists"):
        create_test_user(db_session)


def test_get_user_by_email(db_session):
    created = create_test_user(db_session)

    result = user_service.get_user_by_email(
        db_session,
        "TEST@example.com",
    )

    assert result.id == created.id


def test_get_user_by_id(db_session):
    created = create_test_user(db_session)

    result = user_service.get_user_by_id(db_session, created.id)

    assert result.email == created.email


def test_get_nonexistent_user(db_session):
    assert user_service.get_user_by_id(db_session, 999) is None


def test_list_users_with_pagination(db_session):
    create_test_user(db_session, "one@example.com")
    create_test_user(db_session, "two@example.com", UserRole.FINANCE)
    create_test_user(db_session, "three@example.com", UserRole.MARKETING)

    first_page = user_service.list_users(
        db_session,
        skip=0,
        limit=2,
    )

    second_page = user_service.list_users(
        db_session,
        skip=2,
        limit=2,
    )

    assert len(first_page) == 2
    assert len(second_page) == 1


@pytest.mark.parametrize(
    "role, expected",
    [
        ("hr", UserRole.HR),
        ("FINANCE", UserRole.FINANCE),
        ("marketing", UserRole.MARKETING),
        ("executive", UserRole.EXECUTIVE),
    ],
)
def test_create_user_supports_all_roles(db_session, role, expected):
    user = create_test_user(
        db_session,
        email=f"{role.lower()}@example.com",
        role=role,
    )

    assert user.role == expected


def test_create_user_rejects_invalid_role(db_session):
    with pytest.raises(ValueError, match="Invalid role"):
        create_test_user(db_session, role="IT")


def test_create_user_rejects_invalid_email(db_session):
    with pytest.raises(ValueError, match="valid email"):
        create_test_user(db_session, email="invalid-email")


def test_create_user_rejects_empty_password_hash(db_session):
    with pytest.raises(ValueError, match="password hash"):
        user_service.create_user(
            db_session,
            email="test@example.com",
            hashed_password=" ",
            role=UserRole.HR,
        )


def test_update_user_role(db_session):
    user = create_test_user(db_session)

    updated = user_service.update_user_role(
        db_session,
        user_id=user.id,
        role=UserRole.EXECUTIVE,
    )

    assert updated.role == UserRole.EXECUTIVE


def test_update_nonexistent_user_role(db_session):
    result = user_service.update_user_role(
        db_session,
        user_id=999,
        role=UserRole.HR,
    )

    assert result is None


def test_deactivate_user(db_session):
    user = create_test_user(db_session)

    updated = user_service.set_user_active_status(
        db_session,
        user_id=user.id,
        is_active=False,
    )

    assert updated.is_active is False


def test_activate_user(db_session):
    user = create_test_user(db_session)

    user_service.set_user_active_status(
        db_session,
        user_id=user.id,
        is_active=False,
    )

    updated = user_service.set_user_active_status(
        db_session,
        user_id=user.id,
        is_active=True,
    )

    assert updated.is_active is True


def test_active_status_requires_boolean(db_session):
    user = create_test_user(db_session)

    with pytest.raises(TypeError, match="boolean"):
        user_service.set_user_active_status(
            db_session,
            user_id=user.id,
            is_active=1,
        )
