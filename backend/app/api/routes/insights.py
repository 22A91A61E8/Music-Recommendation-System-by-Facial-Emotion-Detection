from __future__ import annotations

from fastapi import APIRouter, Depends
from motor.motor_asyncio import AsyncIOMotorDatabase

from app.api.deps import get_current_user
from app.db.mongo import get_db
from app.models.schemas import InsightResponse
from app.services.insight_service import insight_service

router = APIRouter(prefix='/insights', tags=['insights'])


@router.get('/emotional-intelligence', response_model=InsightResponse)
async def emotional_intelligence(
    db: AsyncIOMotorDatabase = Depends(get_db),
    current_user: dict = Depends(get_current_user),
) -> InsightResponse:
    insight = await insight_service.generate_user_insight(db, current_user['_id'])
    return InsightResponse(**insight)