from __future__ import annotations

import hashlib
import uuid
from datetime import UTC, datetime, timedelta

from fastapi import APIRouter, Depends, HTTPException, status
from motor.motor_asyncio import AsyncIOMotorDatabase

from app.api.deps import get_current_user
from app.core.config import get_settings
from app.core.security import (
    create_access_token,
    create_refresh_token,
    decode_refresh_token,
    hash_password,
    verify_password,
)
from app.db.mongo import get_db
from app.models.schemas import AuthTokens, GenericMessage, RefreshTokenRequest, UserCreate, UserLogin, UserPublic

router = APIRouter(prefix='/auth', tags=['auth'])


def _hash_refresh_token(token: str) -> str:
    return hashlib.sha256(token.encode('utf-8')).hexdigest()


async def _store_refresh_token(db: AsyncIOMotorDatabase, user_id: str, refresh_token: str) -> None:
    settings = get_settings()
    expires_at = datetime.now(UTC) + timedelta(days=settings.refresh_token_expire_days)
    await db.refresh_tokens.insert_one(
        {
            'token_hash': _hash_refresh_token(refresh_token),
            'user_id': user_id,
            'expires_at': expires_at,
            'created_at': datetime.now(UTC),
        }
    )


@router.post('/signup', response_model=UserPublic, status_code=status.HTTP_201_CREATED)
async def signup(payload: UserCreate, db: AsyncIOMotorDatabase = Depends(get_db)) -> UserPublic:
    existing = await db.users.find_one({'email': payload.email.lower()})
    if existing:
        raise HTTPException(status_code=409, detail='Email already registered')

    user = {
        '_id': str(uuid.uuid4()),
        'email': payload.email.lower(),
        'password_hash': hash_password(payload.password),
        'display_name': payload.display_name,
        'language': payload.language,
        'created_at': datetime.now(UTC),
        'last_seen_at': datetime.now(UTC),
    }
    await db.users.insert_one(user)

    return UserPublic(**{key: user[key] for key in ['_id', 'email', 'display_name', 'language', 'created_at']})


@router.post('/login', response_model=AuthTokens)
async def login(payload: UserLogin, db: AsyncIOMotorDatabase = Depends(get_db)) -> AuthTokens:
    user = await db.users.find_one({'email': payload.email.lower()})
    if not user or not verify_password(payload.password, user['password_hash']):
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail='Invalid credentials')

    user_id = user['_id']
    access_token = create_access_token(user_id)
    refresh_token = create_refresh_token(user_id)
    await _store_refresh_token(db, user_id, refresh_token)

    return AuthTokens(access_token=access_token, refresh_token=refresh_token)


@router.post('/refresh', response_model=AuthTokens)
async def refresh_tokens(payload: RefreshTokenRequest, db: AsyncIOMotorDatabase = Depends(get_db)) -> AuthTokens:
    try:
        decoded = decode_refresh_token(payload.refresh_token)
    except ValueError as exc:
        raise HTTPException(status_code=401, detail='Invalid refresh token') from exc

    token_hash = _hash_refresh_token(payload.refresh_token)
    token_doc = await db.refresh_tokens.find_one({'token_hash': token_hash})
    if not token_doc:
        raise HTTPException(status_code=401, detail='Refresh token not recognized')

    user_id = decoded.get('sub')
    if token_doc['user_id'] != user_id:
        raise HTTPException(status_code=401, detail='Refresh token user mismatch')

    await db.refresh_tokens.delete_one({'token_hash': token_hash})

    new_access_token = create_access_token(user_id)
    new_refresh_token = create_refresh_token(user_id)
    await _store_refresh_token(db, user_id, new_refresh_token)

    return AuthTokens(access_token=new_access_token, refresh_token=new_refresh_token)


@router.post('/logout', response_model=GenericMessage)
async def logout(payload: RefreshTokenRequest, db: AsyncIOMotorDatabase = Depends(get_db)) -> GenericMessage:
    token_hash = _hash_refresh_token(payload.refresh_token)
    await db.refresh_tokens.delete_one({'token_hash': token_hash})
    return GenericMessage(message='Logged out successfully')


@router.get('/me', response_model=UserPublic)
async def me(current_user: dict = Depends(get_current_user)) -> UserPublic:
    return UserPublic(
        **{
            '_id': current_user['_id'],
            'email': current_user['email'],
            'display_name': current_user['display_name'],
            'language': current_user.get('language', 'en'),
            'created_at': current_user['created_at'],
        }
    )