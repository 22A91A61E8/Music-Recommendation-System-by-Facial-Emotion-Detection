from __future__ import annotations

from typing import Any

from bson import ObjectId
from fastapi.encoders import jsonable_encoder


def normalize_mongo_document(document: dict[str, Any]) -> dict[str, Any]:
    return jsonable_encoder(document, custom_encoder={ObjectId: str})


def normalize_mongo_documents(documents: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [normalize_mongo_document(document) for document in documents]
