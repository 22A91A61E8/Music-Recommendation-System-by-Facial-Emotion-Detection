from __future__ import annotations

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.routes import analytics, auth, emotion, feedback, insights, recommendations
from app.core.config import get_settings
from app.db.mongo import close_mongo_connection, connect_to_mongo, log_system_event
from app.services.emotion_model import emotion_model_service

logger = logging.getLogger(__name__)
settings = get_settings()


@asynccontextmanager
async def lifespan(app: FastAPI):
    db = await connect_to_mongo()
    await log_system_event(db, event='backend_start')

    try:
        emotion_model_service.load()
        logger.info('Emotion model loaded successfully')
    except Exception as exc:
        logger.warning('Emotion model load skipped: %s', exc)

    yield

    db = await connect_to_mongo()
    await log_system_event(db, event='backend_stop')
    await close_mongo_connection()


app = FastAPI(title=settings.app_name, version='1.0.0', lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_credentials=True,
    allow_methods=['*'],
    allow_headers=['*'],
)

app.include_router(auth.router, prefix=settings.api_prefix)
app.include_router(emotion.router, prefix=settings.api_prefix)
app.include_router(recommendations.router, prefix=settings.api_prefix)
app.include_router(feedback.router, prefix=settings.api_prefix)
app.include_router(analytics.router, prefix=settings.api_prefix)
app.include_router(insights.router, prefix=settings.api_prefix)


@app.get('/health')
async def health() -> dict:
    return {'status': 'ok'}