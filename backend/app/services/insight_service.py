from __future__ import annotations

import asyncio
import json
import logging
import os
from collections import Counter
from datetime import UTC, datetime
from threading import Lock
from typing import Any

import requests
from motor.motor_asyncio import AsyncIOMotorDatabase

from app.core.config import get_settings

os.environ.setdefault('TRANSFORMERS_NO_TF', '1')
os.environ.setdefault('USE_TF', '0')
os.environ.setdefault('USE_FLAX', '0')
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '2')

logger = logging.getLogger(__name__)


class InsightService:
    def __init__(self) -> None:
        self.settings = get_settings()
        self._local_generator = None
        self._local_generator_error: str | None = None
        self._lock = Lock()

    def _emotion_summary(self, history: list[dict[str, Any]]) -> dict[str, Any]:
        counts: dict[str, int] = {}
        confidence_sum: dict[str, float] = {}
        for row in history:
            emotion = str(row.get('emotion', 'neutral'))
            counts[emotion] = counts.get(emotion, 0) + 1
            confidence_sum[emotion] = confidence_sum.get(emotion, 0.0) + float(row.get('confidence', 0.0))

        total = sum(counts.values())
        dominant = max(counts, key=counts.get) if counts else 'neutral'
        averaged = {
            emotion: (confidence_sum[emotion] / count if count else 0.0)
            for emotion, count in counts.items()
        }
        return {
            'total_samples': total,
            'dominant_emotion': dominant,
            'counts': counts,
            'avg_confidence': averaged,
        }

    async def _load_local_generator(self):
        with self._lock:
            if self._local_generator is not None:
                return self._local_generator

            if self._local_generator_error is not None:
                raise RuntimeError(self._local_generator_error)

            try:
                from transformers import pipeline

                self._local_generator = pipeline(
                    'text2text-generation',
                    model=self.settings.local_llm_model,
                    tokenizer=self.settings.local_llm_model,
                    framework='pt',
                    device=-1,
                )
            except Exception as exc:
                self._local_generator_error = f'Local model unavailable: {exc}'
                raise RuntimeError(self._local_generator_error) from exc
        return self._local_generator

    def _prompt(self, summary: dict[str, Any], recent_tracks: list[dict[str, Any]]) -> str:
        normalized_tracks: list[dict[str, Any]] = []
        for row in recent_tracks[:15]:
            normalized: dict[str, Any] = {}
            for key, value in row.items():
                if isinstance(value, (str, int, float, bool)) or value is None:
                    normalized[key] = value
                elif isinstance(value, datetime):
                    normalized[key] = value.isoformat()
                else:
                    normalized[key] = str(value)
            normalized_tracks.append(normalized)

        return (
            'You are an emotional intelligence assistant for music therapy. '
            'Generate a concise, practical analysis with 4 sections: '\
            '1) Emotional trend analysis, 2) Psychological insight, '\
            '3) Mental wellness suggestions, 4) Personalized music advice. '\
            f'Emotion summary: {json.dumps(summary)}. '\
            f'Recent listening sample: {json.dumps(normalized_tracks)}. '\
            'Focus on behavioral patterns and non-clinical supportive guidance.'
        )

    async def _generate_with_openai(self, prompt: str) -> str:
        headers = {
            'Authorization': f'Bearer {self.settings.openai_api_key}',
            'Content-Type': 'application/json',
        }
        payload = {
            'model': self.settings.openai_model,
            'input': prompt,
            'temperature': 0.7,
            'max_output_tokens': 550,
        }
        response = requests.post('https://api.openai.com/v1/responses', headers=headers, json=payload, timeout=45)
        response.raise_for_status()
        body = response.json()
        text = body.get('output_text')
        if text:
            return text.strip()

        # Fallback parser for response blocks.
        output = body.get('output', [])
        chunks: list[str] = []
        for block in output:
            for content in block.get('content', []):
                if content.get('type') == 'output_text':
                    chunks.append(content.get('text', ''))
        return '\n'.join(chunks).strip()

    async def _generate_with_local_model(self, prompt: str) -> str:
        generator = await self._load_local_generator()

        def run_generation() -> str:
            try:
                outputs = generator(
                    prompt,
                    max_new_tokens=240,
                    truncation=True,
                    do_sample=True,
                    top_p=0.92,
                    temperature=0.75,
                )
                return outputs[0]['generated_text'].strip()
            except Exception:
                short_prompt = prompt[:1200]
                outputs = generator(
                    short_prompt,
                    max_new_tokens=180,
                    truncation=True,
                    do_sample=False,
                )
                return outputs[0]['generated_text'].strip()

        return await asyncio.to_thread(run_generation)

    @staticmethod
    def _percentage(count: int, total: int) -> float:
        if total <= 0:
            return 0.0
        return (count / total) * 100.0

    def _generate_with_rules(self, summary: dict[str, Any], recent_tracks: list[dict[str, Any]]) -> str:
        counts = summary.get('counts', {})
        total_samples = int(summary.get('total_samples', 0) or 0)
        dominant_emotion = str(summary.get('dominant_emotion', 'neutral'))

        sorted_emotions = sorted(counts.items(), key=lambda item: item[1], reverse=True)
        top_emotion_lines = []
        for emotion, count in sorted_emotions[:3]:
            share = self._percentage(int(count), total_samples)
            top_emotion_lines.append(f'- {emotion}: {count} samples ({share:.1f}%)')
        if not top_emotion_lines:
            top_emotion_lines.append('- No emotion samples yet. Capture more camera frames for stronger insights.')

        genre_counter: Counter[str] = Counter()
        completed_count = 0
        for track in recent_tracks:
            genre = track.get('genre')
            if genre:
                genre_counter[str(genre)] += 1
            if bool(track.get('completed')):
                completed_count += 1

        top_genres = [f'- {genre}: {count} listens' for genre, count in genre_counter.most_common(3)]
        if not top_genres:
            top_genres = ['- No consistent genre pattern yet.']

        total_listens = len(recent_tracks)
        completion_rate = self._percentage(completed_count, total_listens)
        confidence_map = summary.get('avg_confidence', {})
        dominant_confidence = float(confidence_map.get(dominant_emotion, 0.0))

        return (
            '1) Emotional trend analysis\n'
            f"- Dominant emotion in recent history: {dominant_emotion}.\n"
            f"- Average confidence for dominant emotion: {dominant_confidence:.2f}.\n"
            + '\n'.join(top_emotion_lines)
            + '\n\n'
            + '2) Psychological insight\n'
            + '- Your recent emotional profile appears stable enough for pattern tracking.\n'
            + '- Use repeated check-ins at similar times each day to separate mood changes from noise.\n\n'
            + '3) Mental wellness suggestions\n'
            + '- Pair lower-energy moods with short walks, hydration, and lower-stimulus playlists.\n'
            + '- When high-energy emotions dominate, add short calming breaks to avoid emotional fatigue.\n'
            + '- This is supportive guidance, not a clinical diagnosis.\n\n'
            + '4) Personalized music advice\n'
            + f'- Recent completion rate: {completion_rate:.1f}% across {total_listens} listens.\n'
            + '\n'.join(top_genres)
            + '\n- Build one playlist per frequent emotion and rotate weekly based on skip/completion behavior.'
        )

    async def generate_user_insight(self, db: AsyncIOMotorDatabase, user_id: str) -> dict[str, Any]:
        history = await db.emotion_history.find({'user_id': user_id}).sort('timestamp', 1).to_list(length=5000)
        listening = await db.listening_history.find({'user_id': user_id}).sort('played_at', -1).to_list(length=120)

        summary = self._emotion_summary(history)
        prompt = self._prompt(summary, listening)

        model_name = 'rules-v1'
        insight_text = ''
        if self.settings.openai_api_key:
            try:
                insight_text = await self._generate_with_openai(prompt)
                model_name = self.settings.openai_model
            except Exception as exc:
                logger.warning('OpenAI insight generation failed; falling back to local model: %s', exc)

        if not insight_text:
            try:
                insight_text = await self._generate_with_local_model(prompt)
                model_name = self.settings.local_llm_model
            except Exception as exc:
                logger.warning('Local insight generation failed; using deterministic fallback: %s', exc)
                insight_text = self._generate_with_rules(summary, listening)
                model_name = 'rules-v1'

        if not insight_text.strip():
            insight_text = self._generate_with_rules(summary, listening)
            model_name = 'rules-v1'

        doc = {
            'user_id': user_id,
            'summary': summary,
            'insight': insight_text,
            'model': model_name,
            'generated_at': datetime.now(UTC),
        }
        await db.user_insights.insert_one(doc)

        return {
            'generated_at': doc['generated_at'],
            'model': doc['model'],
            'insight': doc['insight'],
        }


insight_service = InsightService()
