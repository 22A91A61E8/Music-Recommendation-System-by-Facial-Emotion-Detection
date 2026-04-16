from datetime import UTC, datetime
from typing import Any

from pydantic import BaseModel, ConfigDict, EmailStr, Field


class UserCreate(BaseModel):
    email: EmailStr
    password: str = Field(min_length=8, max_length=72)
    display_name: str = Field(min_length=2, max_length=64)
    language: str = Field(default='en', pattern='^(en|hi|te|ja)$')


class UserLogin(BaseModel):
    email: EmailStr
    password: str


class RefreshTokenRequest(BaseModel):
    refresh_token: str


class UserPublic(BaseModel):
    model_config = ConfigDict(populate_by_name=True)

    id: str = Field(alias='_id')
    email: EmailStr
    display_name: str
    language: str
    created_at: datetime


class AuthTokens(BaseModel):
    access_token: str
    refresh_token: str
    token_type: str = 'bearer'


class EmotionPredictionResponse(BaseModel):
    emotion: str
    confidence: float
    probabilities: dict[str, float]
    detector: str
    bbox: list[float]
    timestamp: datetime


class RecommendationRequest(BaseModel):
    emotion: str | None = None
    confidence: float | None = None
    limit: int = Field(default=15, ge=5, le=50)


class RecommendationItem(BaseModel):
    track_id: str
    track_name: str
    artist_name: str
    album_name: str | None = None
    genre: str | None = None
    preview_url: str | None = None
    artwork_url: str | None = None
    track_url: str | None = None
    score: float
    reasons: list[str]


class FeedbackCreate(BaseModel):
    track_id: str
    rating: int = Field(ge=1, le=5)
    emotion: str | None = None
    comment: str | None = Field(default=None, max_length=1000)


class ListeningEvent(BaseModel):
    track_id: str
    track_name: str
    artist_name: str
    genre: str | None = None
    duration_sec: int | None = None
    completed: bool = False


class GenericMessage(BaseModel):
    message: str


class AnalyticsResponse(BaseModel):
    dominant_emotion: str | None
    emotion_trends: list[dict[str, Any]]
    weekly_mood_graph: list[dict[str, Any]]
    listening_stats: dict[str, Any]
    rating_distribution: list[dict[str, Any]]


class InsightResponse(BaseModel):
    generated_at: datetime
    model: str
    insight: str


def utc_now() -> datetime:
    return datetime.now(UTC)