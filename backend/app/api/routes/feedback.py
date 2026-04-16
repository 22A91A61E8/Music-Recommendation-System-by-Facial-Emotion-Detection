from __future__ import annotations

from datetime import UTC, datetime

from fastapi import APIRouter, Depends
from motor.motor_asyncio import AsyncIOMotorDatabase

from app.api.deps import get_current_user
from app.db.mongo import get_db
from app.models.schemas import FeedbackCreate, GenericMessage
from app.services.recommender import hybrid_recommender
from app.utils.mongo_utils import normalize_mongo_documents

router = APIRouter(prefix='/feedback', tags=['feedback'])


@router.post('/submit', response_model=GenericMessage)
async def submit_feedback(
    payload: FeedbackCreate,
    db: AsyncIOMotorDatabase = Depends(get_db),
    current_user: dict = Depends(get_current_user),
) -> GenericMessage:
    doc = {
        'user_id': current_user['_id'],
        'track_id': payload.track_id,
        'rating': payload.rating,
        'emotion': payload.emotion,
        'comment': payload.comment,
        'updated_at': datetime.now(UTC),
    }
    await hybrid_recommender.attach_feedback_metadata(db, current_user['_id'], doc)

    await db.feedback.update_one(
        {'user_id': current_user['_id'], 'track_id': payload.track_id},
        {'$set': doc, '$setOnInsert': {'created_at': datetime.now(UTC)}},
        upsert=True,
    )

    return GenericMessage(message='Feedback saved')


@router.get('/mine')
async def my_feedback(
    limit: int = 100,
    db: AsyncIOMotorDatabase = Depends(get_db),
    current_user: dict = Depends(get_current_user),
) -> list[dict]:
    rows = await db.feedback.find({'user_id': current_user['_id']}).sort('updated_at', -1).to_list(length=limit)
    return normalize_mongo_documents(rows)
