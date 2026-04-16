from __future__ import annotations

from datetime import UTC, datetime

from fastapi import APIRouter, Depends
from motor.motor_asyncio import AsyncIOMotorDatabase

from app.api.deps import get_current_user
from app.db.mongo import get_db
from app.models.schemas import ListeningEvent, RecommendationItem, RecommendationRequest
from app.services.recommender import hybrid_recommender
from app.utils.mongo_utils import normalize_mongo_documents

router = APIRouter(prefix='/recommendations', tags=['recommendations'])


@router.post('/generate', response_model=list[RecommendationItem])
async def generate_recommendations(
    payload: RecommendationRequest,
    db: AsyncIOMotorDatabase = Depends(get_db),
    current_user: dict = Depends(get_current_user),
) -> list[RecommendationItem]:
    emotion = payload.emotion
    confidence = payload.confidence
    if emotion is None or confidence is None:
        emotion, confidence = await hybrid_recommender.latest_user_emotion(db, current_user['_id'])

    tracks = await hybrid_recommender.generate_recommendations(
        db=db,
        user_id=current_user['_id'],
        emotion=emotion,
        confidence=float(confidence),
        limit=payload.limit,
    )
    return [RecommendationItem(**track) for track in tracks]


@router.post('/listen')
async def log_listening_event(
    payload: ListeningEvent,
    db: AsyncIOMotorDatabase = Depends(get_db),
    current_user: dict = Depends(get_current_user),
) -> dict:
    await db.listening_history.insert_one(
        {
            'user_id': current_user['_id'],
            'track_id': payload.track_id,
            'track_name': payload.track_name,
            'artist_name': payload.artist_name,
            'genre': payload.genre,
            'duration_sec': payload.duration_sec,
            'completed': payload.completed,
            'played_at': datetime.now(UTC),
        }
    )
    return {'message': 'Listening event recorded'}


@router.get('/history')
async def recommendation_history(
    limit: int = 15,
    db: AsyncIOMotorDatabase = Depends(get_db),
    current_user: dict = Depends(get_current_user),
) -> list[dict]:
    rows = (
        await db.recommendations.find({'user_id': current_user['_id']})
        .sort('generated_at', -1)
        .to_list(length=limit)
    )
    return normalize_mongo_documents(rows)
