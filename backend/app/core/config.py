from functools import lru_cache
from typing import List

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file='.env', env_file_encoding='utf-8', extra='ignore')

    app_name: str = 'Emotion AI Music Recommender'
    api_prefix: str = '/api/v1'
    mongo_uri: str = Field(..., alias='MONGODB_URI')
    mongo_db_name: str = 'emotion_music_ai'

    jwt_secret_key: str = 'change-me-access-secret'
    jwt_refresh_secret_key: str = 'change-me-refresh-secret'
    jwt_algorithm: str = 'HS256'
    access_token_expire_minutes: int = 30
    refresh_token_expire_days: int = 7

    model_checkpoint_path: str = '../ml/artifacts/best_model.pt'
    model_device: str = 'cuda'
    model_img_size: int = 224
    emotion_model_backend: str = 'auto'
    opencv_fer_model_path: str = 'models/facial_expression_recognition_mobilefacenet_2022july.onnx'
    opencv_fer_model_url: str = (
        'https://huggingface.co/opencv/opencv_zoo/resolve/main/models/'
        'facial_expression_recognition/facial_expression_recognition_mobilefacenet_2022july.onnx'
    )
    class_names: List[str] = [
        'angry',
        'disgust',
        'fear',
        'happy',
        'neutral',
        'sad',
        'surprise',
    ]

    openai_api_key: str | None = None
    openai_model: str = 'gpt-4o-mini'
    local_llm_model: str = 'google/flan-t5-base'

    cors_origins: List[str] = ['http://localhost:5173']

    @field_validator('class_names', mode='before')
    @classmethod
    def parse_class_names(cls, value: str | list[str]) -> list[str]:
        if isinstance(value, str):
            return [item.strip() for item in value.split(',') if item.strip()]
        return value

    @field_validator('cors_origins', mode='before')
    @classmethod
    def parse_cors_origins(cls, value: str | list[str]) -> list[str]:
        if isinstance(value, str):
            return [item.strip() for item in value.split(',') if item.strip()]
        return value


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
