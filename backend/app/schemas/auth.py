"""Authentication request and response schemas."""

from datetime import datetime

from pydantic import BaseModel, ConfigDict

from backend.app.models.user import UserRole


class TokenResponse(BaseModel):
    """OAuth2 access-token response."""

    access_token: str
    token_type: str = "bearer"


class UserProfile(BaseModel):
    """Public authenticated-user profile."""

    model_config = ConfigDict(from_attributes=True)

    id: int
    email: str
    role: UserRole
    is_active: bool
    created_at: datetime
