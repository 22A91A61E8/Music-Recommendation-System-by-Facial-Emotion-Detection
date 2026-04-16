from __future__ import annotations

from datetime import UTC, datetime

from fastapi import APIRouter, Depends, File, HTTPException, UploadFile
from motor.motor_asyncio import AsyncIOMotorDatabase

from app.api.deps import get_current_user
from app.db.mongo import get_db
from app.models.schemas import EmotionPredictionResponse
from app.services.emotion_model import emotion_model_service
from app.services.face_detection import face_detection_engine
from app.utils.image_utils import crop_with_bbox, decode_image_bytes, expand_bbox
from app.utils.mongo_utils import normalize_mongo_documents

router = APIRouter(prefix='/emotion', tags=['emotion'])


@router.post('/predict', response_model=EmotionPredictionResponse)
async def predict_emotion(
    image: UploadFile = File(...),
    db: AsyncIOMotorDatabase = Depends(get_db),
    current_user: dict = Depends(get_current_user),
) -> EmotionPredictionResponse:
    if not image.content_type or 'image' not in image.content_type:
        raise HTTPException(status_code=400, detail='Uploaded file must be an image')

    frame_bytes = await image.read()
    if not frame_bytes:
        raise HTTPException(status_code=400, detail='Empty frame uploaded')

    try:
        decoded = decode_image_bytes(frame_bytes)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail='Invalid image payload') from exc

    try:
        detector_name, detections = face_detection_engine.detect_faces(decoded.rgb)
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    if not detections:
        raise HTTPException(status_code=422, detail='No face detected in the current frame')

    best_face = max(
        detections,
        key=lambda det: det.confidence * ((det.bbox[2] - det.bbox[0]) * (det.bbox[3] - det.bbox[1])),
    )
    expanded_bbox = expand_bbox(best_face.bbox, decoded.rgb.shape, scale=1.25)
    try:
        face_crop = crop_with_bbox(decoded.rgb, expanded_bbox)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail='Unable to crop detected face region') from exc
    if face_crop.shape[0] < 24 or face_crop.shape[1] < 24:
        raise HTTPException(status_code=422, detail='Detected face is too small. Move closer to the camera.')

    emotion, confidence, probabilities = emotion_model_service.predict(face_crop)
    timestamp = datetime.now(UTC)

    await db.emotion_history.insert_one(
        {
            'user_id': current_user['_id'],
            'emotion': emotion,
            'confidence': confidence,
            'probabilities': probabilities,
            'detector': detector_name,
            'bbox': expanded_bbox,
            'timestamp': timestamp,
        }
    )

    return EmotionPredictionResponse(
        emotion=emotion,
        confidence=confidence,
        probabilities=probabilities,
        detector=detector_name,
        bbox=expanded_bbox,
        timestamp=timestamp,
    )


@router.get('/history')
async def emotion_history(
    limit: int = 100,
    db: AsyncIOMotorDatabase = Depends(get_db),
    current_user: dict = Depends(get_current_user),
) -> list[dict]:
    rows = await db.emotion_history.find({'user_id': current_user['_id']}).sort('timestamp', -1).to_list(length=limit)
    return normalize_mongo_documents(rows)
