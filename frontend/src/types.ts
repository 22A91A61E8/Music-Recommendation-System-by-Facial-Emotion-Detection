export type LanguageCode = 'en' | 'hi' | 'te' | 'ja'

export interface User {
  _id: string
  email: string
  display_name: string
  language: LanguageCode
  created_at: string
}

export interface AuthTokens {
  access_token: string
  refresh_token: string
  token_type: string
}

export interface EmotionPrediction {
  emotion: string
  confidence: number
  probabilities: Record<string, number>
  detector: string
  bbox: number[]
  timestamp: string
}

export interface Recommendation {
  track_id: string
  track_name: string
  artist_name: string
  album_name?: string
  genre?: string
  preview_url?: string
  artwork_url?: string
  track_url?: string
  score: number
  reasons: string[]
}

export interface AnalyticsResponse {
  dominant_emotion: string | null
  emotion_trends: Array<{ emotion: string; count: number; avg_confidence: number }>
  weekly_mood_graph: Array<{ week: string; emotion: string; count: number; avg_confidence: number }>
  listening_stats: {
    total_tracks: number
    completed_tracks: number
    avg_duration: number
    top_genres: Array<{ genre: string; count: number }>
  }
  rating_distribution: Array<{ rating: number; count: number }>
}

export interface InsightResponse {
  generated_at: string
  model: string
  insight: string
}