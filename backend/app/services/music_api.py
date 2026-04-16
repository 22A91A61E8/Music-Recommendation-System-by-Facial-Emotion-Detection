from __future__ import annotations

from typing import Any

import httpx


class MusicAPIClient:
    def __init__(self) -> None:
        self.base_url = 'https://itunes.apple.com'

    async def search_tracks(self, term: str, limit: int = 40) -> list[dict[str, Any]]:
        params = {
            'term': term,
            'media': 'music',
            'entity': 'song',
            'limit': limit,
            'country': 'US',
        }
        async with httpx.AsyncClient(timeout=20.0) as client:
            response = await client.get(f'{self.base_url}/search', params=params)
            response.raise_for_status()
            payload = response.json()

        tracks: list[dict[str, Any]] = []
        for item in payload.get('results', []):
            track_id = str(item.get('trackId') or item.get('collectionId') or '')
            if not track_id:
                continue
            tracks.append(
                {
                    'track_id': track_id,
                    'track_name': item.get('trackName', ''),
                    'artist_name': item.get('artistName', ''),
                    'album_name': item.get('collectionName'),
                    'genre': item.get('primaryGenreName'),
                    'preview_url': item.get('previewUrl'),
                    'artwork_url': item.get('artworkUrl100'),
                    'track_url': item.get('trackViewUrl'),
                    'release_date': item.get('releaseDate'),
                    'source': 'itunes',
                }
            )
        return tracks


music_api_client = MusicAPIClient()