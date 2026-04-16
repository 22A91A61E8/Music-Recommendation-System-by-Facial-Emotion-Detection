from datetime import UTC, datetime

from motor.motor_asyncio import AsyncIOMotorClient, AsyncIOMotorDatabase

from app.core.config import get_settings

_client: AsyncIOMotorClient | None = None
_db: AsyncIOMotorDatabase | None = None


async def connect_to_mongo() -> AsyncIOMotorDatabase:
    global _client, _db
    settings = get_settings()
    if _db is not None:
        return _db

    _client = AsyncIOMotorClient(settings.mongo_uri)
    _db = _client[settings.mongo_db_name]
    await _db.command('ping')
    await ensure_indexes(_db)
    return _db


async def close_mongo_connection() -> None:
    global _client, _db
    if _client is not None:
        _client.close()
    _client = None
    _db = None


async def get_db() -> AsyncIOMotorDatabase:
    if _db is None:
        return await connect_to_mongo()
    return _db


async def ensure_indexes(db: AsyncIOMotorDatabase) -> None:
    await db.users.create_index('email', unique=True, background=True)
    await db.users.create_index('created_at', background=True)

    await db.emotion_history.create_index([('user_id', 1), ('timestamp', -1)], background=True)
    await db.emotion_history.create_index('emotion', background=True)

    await db.recommendations.create_index([('user_id', 1), ('generated_at', -1)], background=True)
    await db.recommendations.create_index('tracks.track_id', background=True)

    await db.feedback.create_index([('user_id', 1), ('track_id', 1)], unique=True, background=True)
    await db.feedback.create_index('rating', background=True)

    await db.listening_history.create_index([('user_id', 1), ('played_at', -1)], background=True)
    await db.listening_history.create_index('track_id', background=True)

    await db.refresh_tokens.create_index('token_hash', unique=True, background=True)
    await db.refresh_tokens.create_index('expires_at', expireAfterSeconds=0, background=True)


async def log_system_event(db: AsyncIOMotorDatabase, event: str, meta: dict | None = None) -> None:
    await db.system_events.insert_one(
        {
            'event': event,
            'meta': meta or {},
            'created_at': datetime.now(UTC),
        }
    )