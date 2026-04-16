from __future__ import annotations

import math
from collections import Counter, defaultdict
from datetime import UTC, datetime, timedelta
from typing import Any

import numpy as np
import pandas as pd
from motor.motor_asyncio import AsyncIOMotorDatabase
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from app.services.music_api import music_api_client


class HybridRecommender:
    def __init__(self) -> None:
        self.max_candidates = 200

    async def _get_user_context(self, db: AsyncIOMotorDatabase, user_id: str) -> dict[str, Any]:
        feedback = await db.feedback.find({'user_id': user_id}).to_list(length=500)
        listening = await db.listening_history.find({'user_id': user_id}).sort('played_at', -1).to_list(length=500)
        recent_emotions = await db.emotion_history.find({'user_id': user_id}).sort('timestamp', -1).to_list(length=300)
        return {
            'feedback': feedback,
            'listening': listening,
            'recent_emotions': recent_emotions,
        }

    async def _get_global_preference_signals(self, db: AsyncIOMotorDatabase, emotion: str) -> dict[str, float]:
        pipeline = [
            {'$match': {'emotion': emotion, 'rating': {'$gte': 4}}},
            {
                '$group': {
                    '_id': '$genre',
                    'avg_rating': {'$avg': '$rating'},
                    'count': {'$sum': 1},
                }
            },
            {'$sort': {'count': -1, 'avg_rating': -1}},
            {'$limit': 20},
        ]
        rows = await db.feedback.aggregate(pipeline).to_list(length=20)

        weights: dict[str, float] = {}
        for row in rows:
            genre = row.get('_id')
            if not genre:
                continue
            count = float(row.get('count', 1.0))
            avg_rating = float(row.get('avg_rating', 3.0))
            weights[str(genre)] = count * avg_rating
        return weights

    def _derive_search_terms(
        self,
        emotion: str,
        confidence: float,
        user_context: dict[str, Any],
        global_genre_weights: dict[str, float],
    ) -> list[str]:
        rated_feedback = user_context['feedback']
        listening = user_context['listening']

        genre_counter: Counter[str] = Counter()
        artist_counter: Counter[str] = Counter()

        for item in rated_feedback:
            weight = float(item.get('rating', 3))
            genre = item.get('genre')
            artist = item.get('artist_name')
            if genre:
                genre_counter[str(genre)] += weight
            if artist:
                artist_counter[str(artist)] += weight

        for item in listening:
            genre = item.get('genre')
            artist = item.get('artist_name')
            if genre:
                genre_counter[str(genre)] += 0.6
            if artist:
                artist_counter[str(artist)] += 0.6

        for genre, weight in global_genre_weights.items():
            genre_counter[genre] += min(weight / 5.0, 4.0)

        # Dynamic query composition using current profile and emotion confidence.
        top_genres = [genre for genre, _ in genre_counter.most_common(6)]
        top_artists = [artist for artist, _ in artist_counter.most_common(6)]

        terms: list[str] = []
        emotion_intensity = 'high energy' if confidence >= 0.7 else 'balanced'

        for genre in top_genres[:4]:
            terms.append(f'{emotion} {genre} {emotion_intensity}')
        for artist in top_artists[:4]:
            terms.append(f'{artist} {emotion} playlist')

        if not terms:
            terms = [f'{emotion} mood music', f'{emotion} playlist', f'{emotion} songs']

        deduped: list[str] = []
        seen: set[str] = set()
        for term in terms:
            key = term.lower().strip()
            if key and key not in seen:
                deduped.append(term)
                seen.add(key)

        for fallback in [f'{emotion} music', 'top songs', 'global hits', 'viral tracks']:
            key = fallback.lower()
            if key not in seen:
                deduped.append(fallback)
                seen.add(key)
        return deduped[:10]

    async def _fetch_candidates(self, terms: list[str], limit: int) -> list[dict[str, Any]]:
        per_term = max(20, math.ceil(self.max_candidates / max(1, len(terms))))
        candidates: dict[str, dict[str, Any]] = {}

        for term in terms:
            tracks = await music_api_client.search_tracks(term=term, limit=per_term)
            for track in tracks:
                candidates[track['track_id']] = track

        rows = list(candidates.values())
        np.random.shuffle(rows)
        return rows[: max(limit * 5, 60)]

    async def _collaborative_scores(
        self,
        db: AsyncIOMotorDatabase,
        user_id: str,
        candidate_track_ids: list[str],
    ) -> dict[str, float]:
        feedback_rows = await db.feedback.find({'track_id': {'$in': candidate_track_ids}}).to_list(length=3000)
        if not feedback_rows:
            return {track_id: 0.0 for track_id in candidate_track_ids}

        frame = pd.DataFrame(feedback_rows)
        if frame.empty or not {'user_id', 'track_id', 'rating'}.issubset(frame.columns):
            return {track_id: 0.0 for track_id in candidate_track_ids}

        matrix = frame.pivot_table(index='user_id', columns='track_id', values='rating', aggfunc='mean').fillna(0.0)
        if user_id not in matrix.index:
            return {track_id: 0.0 for track_id in candidate_track_ids}

        user_vec = matrix.loc[[user_id]].values
        similarities = cosine_similarity(user_vec, matrix.values)[0]

        weighted_track_scores: defaultdict[str, float] = defaultdict(float)
        weighted_sums: defaultdict[str, float] = defaultdict(float)

        for row_user_id, sim in zip(matrix.index, similarities):
            if row_user_id == user_id or sim <= 0:
                continue
            for track_id, rating in matrix.loc[row_user_id].items():
                if rating <= 0:
                    continue
                weighted_track_scores[track_id] += float(sim * rating)
                weighted_sums[track_id] += float(sim)

        scores: dict[str, float] = {}
        for track_id in candidate_track_ids:
            if weighted_sums[track_id] > 0:
                scores[track_id] = weighted_track_scores[track_id] / weighted_sums[track_id]
            else:
                scores[track_id] = 0.0
        return scores

    def _content_and_emotion_scores(
        self,
        emotion: str,
        confidence: float,
        candidates: list[dict[str, Any]],
        user_context: dict[str, Any],
    ) -> tuple[dict[str, float], dict[str, float]]:
        docs = [
            f"{item.get('track_name', '')} {item.get('artist_name', '')} {item.get('genre', '')}"
            for item in candidates
        ]
        vectorizer = TfidfVectorizer(ngram_range=(1, 2), stop_words='english', max_features=3500)
        matrix = vectorizer.fit_transform(docs)

        liked_docs: list[str] = []
        for row in user_context['feedback']:
            if int(row.get('rating', 0)) >= 4:
                liked_docs.append(
                    f"{row.get('track_name', '')} {row.get('artist_name', '')} {row.get('genre', '')}"
                )
        if not liked_docs:
            liked_docs = docs[: min(8, len(docs))]

        profile_doc = ' '.join(liked_docs)
        profile_vec = vectorizer.transform([profile_doc])
        content_sim = cosine_similarity(profile_vec, matrix)[0]

        emotion_query = f'{emotion} mood soundtrack'
        emotion_vec = vectorizer.transform([emotion_query])
        emotion_sim = cosine_similarity(emotion_vec, matrix)[0]

        # Confidence controls how strongly emotion drives ranking.
        emotion_weight_boost = 0.65 + 0.35 * confidence

        content_scores = {
            track['track_id']: float(score)
            for track, score in zip(candidates, content_sim)
        }
        emotion_scores = {
            track['track_id']: float(score * emotion_weight_boost)
            for track, score in zip(candidates, emotion_sim)
        }
        return content_scores, emotion_scores

    def _listening_pattern_score(self, user_context: dict[str, Any], track: dict[str, Any]) -> float:
        listening = user_context['listening']
        if not listening:
            return 0.0

        genre = (track.get('genre') or '').lower()
        artist = (track.get('artist_name') or '').lower()

        match_score = 0.0
        for row in listening[:120]:
            hist_genre = str(row.get('genre', '')).lower()
            hist_artist = str(row.get('artist_name', '')).lower()
            if genre and hist_genre and genre == hist_genre:
                match_score += 1.0
            if artist and hist_artist and artist == hist_artist:
                match_score += 1.2

        return min(match_score / 30.0, 1.0)

    async def generate_recommendations(
        self,
        db: AsyncIOMotorDatabase,
        user_id: str,
        emotion: str,
        confidence: float,
        limit: int,
    ) -> list[dict[str, Any]]:
        user_context = await self._get_user_context(db, user_id)
        global_genre_weights = await self._get_global_preference_signals(db, emotion)
        terms = self._derive_search_terms(emotion, confidence, user_context, global_genre_weights)

        candidates = await self._fetch_candidates(terms, limit=limit)
        if not candidates:
            fallback_tracks = await music_api_client.search_tracks(term='top songs', limit=limit)
            ranked_fallback = [
                {
                    **track,
                    'score': 0.1,
                    'reasons': ['Fallback live feed due to sparse profile, still adapting to your history'],
                }
                for track in fallback_tracks
            ]
            if ranked_fallback:
                await db.recommendations.insert_one(
                    {
                        'user_id': user_id,
                        'emotion': emotion,
                        'confidence': confidence,
                        'terms': terms + ['top songs'],
                        'tracks': ranked_fallback,
                        'generated_at': datetime.now(UTC),
                    }
                )
            return ranked_fallback

        candidate_ids = [item['track_id'] for item in candidates]
        collab_scores = await self._collaborative_scores(db, user_id, candidate_ids)
        content_scores, emotion_scores = self._content_and_emotion_scores(
            emotion=emotion,
            confidence=confidence,
            candidates=candidates,
            user_context=user_context,
        )

        ranked: list[dict[str, Any]] = []
        for track in candidates:
            track_id = track['track_id']
            content_score = content_scores.get(track_id, 0.0)
            emotion_score = emotion_scores.get(track_id, 0.0)
            collab_score = collab_scores.get(track_id, 0.0) / 5.0
            pattern_score = self._listening_pattern_score(user_context, track)
            novelty_score = 0.15 if track.get('preview_url') else 0.0

            final_score = (
                (0.38 * content_score)
                + (0.27 * emotion_score)
                + (0.20 * collab_score)
                + (0.10 * pattern_score)
                + (0.05 * novelty_score)
            )

            reasons = []
            if content_score > 0.2:
                reasons.append('Matches your highly rated listening profile')
            if emotion_score > 0.2:
                reasons.append(f'Aligned with current emotion: {emotion}')
            if collab_score > 0.3:
                reasons.append('Liked by users with similar taste')
            if pattern_score > 0.2:
                reasons.append('Fits your recent listening pattern')

            ranked.append(
                {
                    **track,
                    'score': float(final_score),
                    'reasons': reasons or ['Fresh track selected from current mood and behavior signals'],
                }
            )

        ranked.sort(key=lambda x: x['score'], reverse=True)
        top_ranked = ranked[:limit]

        await db.recommendations.insert_one(
            {
                'user_id': user_id,
                'emotion': emotion,
                'confidence': confidence,
                'terms': terms,
                'tracks': top_ranked,
                'generated_at': datetime.now(UTC),
            }
        )

        return top_ranked

    async def attach_feedback_metadata(self, db: AsyncIOMotorDatabase, user_id: str, payload: dict[str, Any]) -> None:
        track_id = payload['track_id']
        recommendation = await db.recommendations.find_one(
            {'user_id': user_id, 'tracks.track_id': track_id}, sort=[('generated_at', -1)]
        )
        if recommendation is None:
            return

        matched_track = next(
            (track for track in recommendation.get('tracks', []) if track.get('track_id') == track_id),
            None,
        )
        if matched_track:
            payload['genre'] = matched_track.get('genre')
            payload['artist_name'] = matched_track.get('artist_name')
            payload['track_name'] = matched_track.get('track_name')

    async def latest_user_emotion(self, db: AsyncIOMotorDatabase, user_id: str) -> tuple[str, float]:
        doc = await db.emotion_history.find_one({'user_id': user_id}, sort=[('timestamp', -1)])
        if not doc:
            return 'neutral', 0.5
        return str(doc.get('emotion', 'neutral')), float(doc.get('confidence', 0.5))


hybrid_recommender = HybridRecommender()
