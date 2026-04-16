from datetime import UTC, datetime
from typing import Annotated

from fastapi import Depends, HTTPException, status
from fastapi.security import OAuth2PasswordBearer
from motor.motor_asyncio import AsyncIOMotorDatabase

from app.core.security import decode_access_token
from app.db.mongo import get_db

oauth2_scheme = OAuth2PasswordBearer(tokenUrl='/api/v1/auth/login')


async def get_current_user(
    token: Annotated[str, Depends(oauth2_scheme)],
    db: Annotated[AsyncIOMotorDatabase, Depends(get_db)],
) -> dict:
    credentials_exception = HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail='Could not validate credentials',
        headers={'WWW-Authenticate': 'Bearer'},
    )

    try:
        payload = decode_access_token(token)
        user_id = payload.get('sub')
        if user_id is None:
            raise credentials_exception
    except ValueError as exc:
        raise credentials_exception from exc

    user = await db.users.find_one({'_id': user_id})
    if user is None:
        raise credentials_exception

    user['last_seen_at'] = datetime.now(UTC)
    await db.users.update_one({'_id': user['_id']}, {'$set': {'last_seen_at': user['last_seen_at']}})

    return user