from datetime import UTC, datetime, timedelta
from uuid import uuid4

from jose import JWTError, jwt
from passlib.context import CryptContext

from app.core.config import get_settings

pwd_context = CryptContext(schemes=['bcrypt'], deprecated='auto')


def verify_password(plain_password: str, hashed_password: str) -> bool:
    return pwd_context.verify(plain_password, hashed_password)


def hash_password(password: str) -> str:
    return pwd_context.hash(password)


def create_access_token(subject: str) -> str:
    settings = get_settings()
    issued_at = datetime.now(UTC)
    expires_delta = timedelta(minutes=settings.access_token_expire_minutes)
    expire = issued_at + expires_delta
    payload = {'sub': subject, 'exp': expire, 'iat': issued_at, 'jti': str(uuid4())}
    return jwt.encode(payload, settings.jwt_secret_key, algorithm=settings.jwt_algorithm)


def create_refresh_token(subject: str) -> str:
    settings = get_settings()
    issued_at = datetime.now(UTC)
    expires_delta = timedelta(days=settings.refresh_token_expire_days)
    expire = issued_at + expires_delta
    payload = {
        'sub': subject,
        'exp': expire,
        'iat': issued_at,
        'jti': str(uuid4()),
        'token_type': 'refresh',
    }
    return jwt.encode(payload, settings.jwt_refresh_secret_key, algorithm=settings.jwt_algorithm)


def decode_access_token(token: str) -> dict:
    settings = get_settings()
    try:
        return jwt.decode(token, settings.jwt_secret_key, algorithms=[settings.jwt_algorithm])
    except JWTError as exc:
        raise ValueError('Invalid access token') from exc


def decode_refresh_token(token: str) -> dict:
    settings = get_settings()
    try:
        payload = jwt.decode(token, settings.jwt_refresh_secret_key, algorithms=[settings.jwt_algorithm])
        if payload.get('token_type') != 'refresh':
            raise ValueError('Invalid refresh token type')
        return payload
    except JWTError as exc:
        raise ValueError('Invalid refresh token') from exc
