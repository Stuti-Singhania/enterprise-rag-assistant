"""Integration tests for authentication endpoints."""

import pytest

from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from backend.app.core.database import Base, get_db
from backend.app.main import app
from backend.app.models.user import UserRole
from backend.app.security.password import hash_password
from backend.app.services import user_service


TEST_EMAIL = "employee@example.com"
TEST_PASSWORD = "StrongPassword123!"


@pytest.fixture
def auth_environment(tmp_path):
    """Create an isolated database and authentication test client."""

    database_path = tmp_path / "test_auth.db"

    test_engine = create_engine(
        f"sqlite:///{database_path}",
        connect_args={"check_same_thread": False},
    )

    Base.metadata.create_all(bind=test_engine)

    TestSessionLocal = sessionmaker(
        bind=test_engine,
        autoflush=False,
        autocommit=False,
        expire_on_commit=False,
    )

    def override_get_db():
        db = TestSessionLocal()
        try:
            yield db
        finally:
            db.close()

    previous_overrides = app.dependency_overrides.copy()
    app.dependency_overrides[get_db] = override_get_db

    # Deliberately do not enter the TestClient context manager here:
    # this keeps application startup from initializing the real app.db.
    client = TestClient(app)

    try:
        yield client, TestSessionLocal
    finally:
        app.dependency_overrides.clear()
        app.dependency_overrides.update(previous_overrides)
        test_engine.dispose()


def create_test_user(
    session_factory,
    *,
    email=TEST_EMAIL,
    password=TEST_PASSWORD,
    role=UserRole.HR,
    is_active=True,
):
    """Create a test user in the isolated database."""

    with session_factory() as db:
        user = user_service.create_user(
            db,
            email=email,
            hashed_password=hash_password(password),
            role=role,
        )

        user_id = user.id

        if not is_active:
            user_service.set_user_active_status(
                db,
                user_id=user_id,
                is_active=False,
            )

        return user_id


def login(client, email=TEST_EMAIL, password=TEST_PASSWORD):
    """Submit OAuth2 form credentials."""

    return client.post(
        "/auth/login",
        data={
            "username": email,
            "password": password,
        },
    )


def test_login_returns_access_token(auth_environment):
    client, session_factory = auth_environment

    create_test_user(session_factory)

    response = login(client)

    assert response.status_code == 200

    body = response.json()

    assert body["access_token"]
    assert body["token_type"] == "bearer"


def test_login_rejects_incorrect_password(auth_environment):
    client, session_factory = auth_environment

    create_test_user(session_factory)

    response = login(client, password="WrongPassword123!")

    assert response.status_code == 401
    assert response.json()["detail"] == "Incorrect email or password."


def test_login_rejects_unknown_user(auth_environment):
    client, _ = auth_environment

    response = login(client, email="unknown@example.com")

    assert response.status_code == 401
    assert response.json()["detail"] == "Incorrect email or password."


def test_login_rejects_inactive_user(auth_environment):
    client, session_factory = auth_environment

    create_test_user(
        session_factory,
        is_active=False,
    )

    response = login(client)

    assert response.status_code == 401


def test_me_rejects_missing_token(auth_environment):
    client, _ = auth_environment

    response = client.get("/auth/me")

    assert response.status_code == 401


def test_me_rejects_invalid_token(auth_environment):
    client, _ = auth_environment

    response = client.get(
        "/auth/me",
        headers={"Authorization": "Bearer invalid-token"},
    )

    assert response.status_code == 401


def test_me_returns_authenticated_user_profile(auth_environment):
    client, session_factory = auth_environment

    create_test_user(session_factory)

    login_response = login(client)
    token = login_response.json()["access_token"]

    response = client.get(
        "/auth/me",
        headers={"Authorization": f"Bearer {token}"},
    )

    assert response.status_code == 200

    body = response.json()

    assert body["email"] == TEST_EMAIL
    assert body["role"] == UserRole.HR.value
    assert body["is_active"] is True
    assert "hashed_password" not in body


def test_me_uses_current_database_role(auth_environment):
    client, session_factory = auth_environment

    user_id = create_test_user(session_factory)

    login_response = login(client)
    token = login_response.json()["access_token"]

    with session_factory() as db:
        user_service.update_user_role(
            db,
            user_id=user_id,
            role=UserRole.FINANCE,
        )

    response = client.get(
        "/auth/me",
        headers={"Authorization": f"Bearer {token}"},
    )

    assert response.status_code == 200
    assert response.json()["role"] == UserRole.FINANCE.value


def test_me_rejects_user_deactivated_after_login(auth_environment):
    client, session_factory = auth_environment

    user_id = create_test_user(session_factory)

    login_response = login(client)
    token = login_response.json()["access_token"]

    with session_factory() as db:
        user_service.set_user_active_status(
            db,
            user_id=user_id,
            is_active=False,
        )

    response = client.get(
        "/auth/me",
        headers={"Authorization": f"Bearer {token}"},
    )

    assert response.status_code == 401


def test_me_rejects_deleted_user(auth_environment):
    client, session_factory = auth_environment

    user_id = create_test_user(session_factory)

    login_response = login(client)
    token = login_response.json()["access_token"]

    with session_factory() as db:
        user = user_service.get_user_by_id(db, user_id)
        db.delete(user)
        db.commit()

    response = client.get(
        "/auth/me",
        headers={"Authorization": f"Bearer {token}"},
    )

    assert response.status_code == 401


def test_openapi_includes_authentication_routes(auth_environment):
    client, _ = auth_environment

    response = client.get("/openapi.json")

    assert response.status_code == 200

    paths = response.json()["paths"]

    assert "/auth/login" in paths
    assert "/auth/me" in paths
