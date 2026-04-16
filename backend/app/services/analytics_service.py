from __future__ import annotations

from datetime import UTC, datetime, timedelta

from motor.motor_asyncio import AsyncIOMotorDatabase


async def build_analytics(db: AsyncIOMotorDatabase, user_id: str, days: int = 30) -> dict:
    since = datetime.now(UTC) - timedelta(days=days)

    emotion_pipeline = [
        {'$match': {'user_id': user_id, 'timestamp': {'$gte': since}}},
        {
            '$group': {
                '_id': '$emotion',
                'count': {'$sum': 1},
                'avg_confidence': {'$avg': '$confidence'},
            }
        },
        {'$sort': {'count': -1}},
    ]
    emotion_rows = await db.emotion_history.aggregate(emotion_pipeline).to_list(length=20)

    weekly_pipeline = [
        {'$match': {'user_id': user_id, 'timestamp': {'$gte': since}}},
        {
            '$project': {
                'week': {'$dateToString': {'format': '%Y-%U', 'date': '$timestamp'}},
                'emotion': '$emotion',
                'confidence': '$confidence',
            }
        },
        {
            '$group': {
                '_id': {'week': '$week', 'emotion': '$emotion'},
                'count': {'$sum': 1},
                'confidence': {'$avg': '$confidence'},
            }
        },
        {'$sort': {'_id.week': 1}},
    ]
    weekly_rows = await db.emotion_history.aggregate(weekly_pipeline).to_list(length=200)

    listening_pipeline = [
        {'$match': {'user_id': user_id, 'played_at': {'$gte': since}}},
        {
            '$group': {
                '_id': None,
                'total_tracks': {'$sum': 1},
                'completed_tracks': {'$sum': {'$cond': ['$completed', 1, 0]}},
                'avg_duration': {'$avg': '$duration_sec'},
            }
        },
    ]
    listening_rows = await db.listening_history.aggregate(listening_pipeline).to_list(length=1)
    listening_stats = listening_rows[0] if listening_rows else {'total_tracks': 0, 'completed_tracks': 0, 'avg_duration': 0}

    genre_pipeline = [
        {'$match': {'user_id': user_id, 'played_at': {'$gte': since}}},
        {'$group': {'_id': '$genre', 'count': {'$sum': 1}}},
        {'$sort': {'count': -1}},
        {'$limit': 8},
    ]
    top_genres = await db.listening_history.aggregate(genre_pipeline).to_list(length=8)

    rating_pipeline = [
        {'$match': {'user_id': user_id}},
        {'$group': {'_id': '$rating', 'count': {'$sum': 1}}},
        {'$sort': {'_id': 1}},
    ]
    rating_dist = await db.feedback.aggregate(rating_pipeline).to_list(length=5)

    dominant_emotion = emotion_rows[0]['_id'] if emotion_rows else None

    weekly_mood = [
        {
            'week': row['_id']['week'],
            'emotion': row['_id']['emotion'],
            'count': row['count'],
            'avg_confidence': row['confidence'],
        }
        for row in weekly_rows
    ]

    emotion_trends = [
        {
            'emotion': row['_id'],
            'count': row['count'],
            'avg_confidence': row.get('avg_confidence', 0),
        }
        for row in emotion_rows
    ]

    return {
        'dominant_emotion': dominant_emotion,
        'emotion_trends': emotion_trends,
        'weekly_mood_graph': weekly_mood,
        'listening_stats': {
            'total_tracks': int(listening_stats.get('total_tracks', 0)),
            'completed_tracks': int(listening_stats.get('completed_tracks', 0)),
            'avg_duration': float(listening_stats.get('avg_duration') or 0),
            'top_genres': [{'genre': row['_id'], 'count': row['count']} for row in top_genres if row.get('_id')],
        },
        'rating_distribution': [{'rating': int(row['_id']), 'count': row['count']} for row in rating_dist],
    }