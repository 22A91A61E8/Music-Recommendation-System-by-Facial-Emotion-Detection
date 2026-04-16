from __future__ import annotations

from fastapi import APIRouter, Depends
from motor.motor_asyncio import AsyncIOMotorDatabase

from app.api.deps import get_current_user
from app.db.mongo import get_db
from app.models.schemas import AnalyticsResponse
from app.services.analytics_service import build_analytics

router = APIRouter(prefix='/analytics', tags=['analytics'])


@router.get('/overview', response_model=AnalyticsResponse)
async def analytics_overview(
    days: int = 30,
    db: AsyncIOMotorDatabase = Depends(get_db),
    current_user: dict = Depends(get_current_user),
) -> AnalyticsResponse:
    analytics = await build_analytics(db, current_user['_id'], days=days)
    return AnalyticsResponse(**analytics)