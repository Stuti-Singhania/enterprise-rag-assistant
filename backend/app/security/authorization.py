"""Role-based authorization and department permissions."""

from typing import Annotated

from fastapi import Depends, HTTPException, status

from backend.app.models.user import User, UserRole
from backend.app.security.authentication import get_current_user


ROLE_DEPARTMENT_ACCESS: dict[UserRole, tuple[str, ...]] = {
    UserRole.HR: ("HR",),
    UserRole.FINANCE: ("Finance",),
    UserRole.MARKETING: ("Marketing",),
    UserRole.EXECUTIVE: ("HR", "Finance", "Marketing"),
}


def get_allowed_departments(role: UserRole) -> tuple[str, ...]:
    """Return the departments accessible to a user role."""

    if not isinstance(role, UserRole):
        raise TypeError("role must be a UserRole.")

    return ROLE_DEPARTMENT_ACCESS[role]


def build_department_filter(role: UserRole) -> dict:
    """Build a trusted ChromaDB metadata filter from a user role."""

    departments = get_allowed_departments(role)

    if len(departments) == 1:
        return {"department": departments[0]}

    return {
        "department": {
            "$in": list(departments)
        }
    }


def require_roles(*allowed_roles: UserRole):
    """Create a dependency restricting access to specified roles."""

    if not allowed_roles:
        raise ValueError("At least one allowed role is required.")

    if any(not isinstance(role, UserRole) for role in allowed_roles):
        raise TypeError("All allowed roles must be UserRole values.")

    def role_dependency(
        current_user: Annotated[User, Depends(get_current_user)],
    ) -> User:
        if current_user.role not in allowed_roles:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="You do not have permission to access this resource.",
            )

        return current_user

    return role_dependency
