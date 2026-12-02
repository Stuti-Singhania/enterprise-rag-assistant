"""Tests for role-based authorization."""

import pytest

from fastapi import HTTPException

from backend.app.models.user import User, UserRole
from backend.app.security.authorization import (
    ROLE_DEPARTMENT_ACCESS,
    build_department_filter,
    get_allowed_departments,
    require_roles,
)


@pytest.mark.parametrize(
    "role, expected",
    [
        (UserRole.HR, ("HR",)),
        (UserRole.FINANCE, ("Finance",)),
        (UserRole.MARKETING, ("Marketing",)),
        (
            UserRole.EXECUTIVE,
            ("HR", "Finance", "Marketing"),
        ),
    ],
)
def test_get_allowed_departments(role, expected):
    assert get_allowed_departments(role) == expected


def test_all_roles_have_department_permissions():
    assert set(ROLE_DEPARTMENT_ACCESS) == set(UserRole)


@pytest.mark.parametrize(
    "role, expected",
    [
        (UserRole.HR, {"department": "HR"}),
        (UserRole.FINANCE, {"department": "Finance"}),
        (UserRole.MARKETING, {"department": "Marketing"}),
        (
            UserRole.EXECUTIVE,
            {
                "department": {
                    "$in": ["HR", "Finance", "Marketing"]
                }
            },
        ),
    ],
)
def test_build_department_filter(role, expected):
    assert build_department_filter(role) == expected


@pytest.mark.parametrize(
    "invalid_role",
    ["HR", "Executive", "IT", None],
)
def test_get_allowed_departments_rejects_invalid_role(invalid_role):
    with pytest.raises(TypeError):
        get_allowed_departments(invalid_role)


def test_require_roles_allows_authorized_user():
    user = User(
        email="executive@example.com",
        hashed_password="test-hash",
        role=UserRole.EXECUTIVE,
        is_active=True,
    )

    dependency = require_roles(UserRole.EXECUTIVE)

    assert dependency(user) is user


def test_require_roles_rejects_unauthorized_user():
    user = User(
        email="hr@example.com",
        hashed_password="test-hash",
        role=UserRole.HR,
        is_active=True,
    )

    dependency = require_roles(UserRole.EXECUTIVE)

    with pytest.raises(HTTPException) as exc_info:
        dependency(user)

    assert exc_info.value.status_code == 403


def test_require_roles_supports_multiple_roles():
    user = User(
        email="finance@example.com",
        hashed_password="test-hash",
        role=UserRole.FINANCE,
        is_active=True,
    )

    dependency = require_roles(
        UserRole.HR,
        UserRole.FINANCE,
    )

    assert dependency(user) is user


def test_require_roles_rejects_empty_role_list():
    with pytest.raises(ValueError, match="At least one"):
        require_roles()


def test_require_roles_rejects_invalid_role():
    with pytest.raises(TypeError, match="UserRole"):
        require_roles("HR")
