import { FormEvent, useEffect, useState } from 'react'
import { motion } from 'framer-motion'
import toast from 'react-hot-toast'

import { api } from '../services/api'

interface FeedbackItem {
  track_id: string
  track_name?: string
  artist_name?: string
  rating: number
  emotion?: string
  comment?: string
  updated_at: string
}

export function FeedbackPage() {
  const [items, setItems] = useState<FeedbackItem[]>([])
  const [loading, setLoading] = useState(true)

  const [trackId, setTrackId] = useState('')
  const [rating, setRating] = useState(4)
  const [emotion, setEmotion] = useState('')
  const [comment, setComment] = useState('')

  const fetchFeedback = async () => {
    setLoading(true)
    try {
      const response = await api.get<FeedbackItem[]>('/feedback/mine?limit=200')
      setItems(response.data)
    } catch {
      toast.error('Could not load feedback history')
    } finally {
      setLoading(false)
    }
  }

  useEffect(() => {
    fetchFeedback()
  }, [])

  const onSubmit = async (event: FormEvent) => {
    event.preventDefault()
    try {
      await api.post('/feedback/submit', {
        track_id: trackId,
        rating,
        emotion: emotion || undefined,
        comment: comment || undefined,
      })
      toast.success('Feedback submitted')
      setTrackId('')
      setEmotion('')
      setComment('')
      fetchFeedback()
    } catch {
      toast.error('Failed to submit feedback')
    }
  }

  return (
    <div className="space-y-6">
      <motion.div initial={{ opacity: 0, y: 12 }} animate={{ opacity: 1, y: 0 }} className="card">
        <h2 className="section-title">Feedback Loop</h2>
        <p className="section-subtitle mt-1">Rate recommendations to improve your future music ranking quality.</p>

        <form onSubmit={onSubmit} className="mt-4 grid gap-3 md:grid-cols-2">
          <input
            placeholder="Track ID"
            value={trackId}
            onChange={(e) => setTrackId(e.target.value)}
            required
            className="rounded-xl border border-slate-700 bg-slate-950/70 px-3 py-2 text-sm outline-none focus:border-cyan-300"
          />

          <select
            value={rating}
            onChange={(e) => setRating(Number(e.target.value))}
            className="rounded-xl border border-slate-700 bg-slate-950/70 px-3 py-2 text-sm outline-none focus:border-cyan-300"
          >
            {[1, 2, 3, 4, 5].map((value) => (
              <option key={value} value={value}>
                Rating {value}
              </option>
            ))}
          </select>

          <input
            placeholder="Emotion (optional)"
            value={emotion}
            onChange={(e) => setEmotion(e.target.value)}
            className="rounded-xl border border-slate-700 bg-slate-950/70 px-3 py-2 text-sm outline-none focus:border-cyan-300"
          />

          <input
            placeholder="Comment (optional)"
            value={comment}
            onChange={(e) => setComment(e.target.value)}
            className="rounded-xl border border-slate-700 bg-slate-950/70 px-3 py-2 text-sm outline-none focus:border-cyan-300"
          />

          <button className="md:col-span-2 rounded-xl bg-cyan-400 px-4 py-2 text-sm font-semibold text-slate-900 hover:bg-cyan-300">
            Submit Feedback
          </button>
        </form>
      </motion.div>

      <motion.div initial={{ opacity: 0, y: 14 }} animate={{ opacity: 1, y: 0 }} transition={{ delay: 0.08 }} className="card">
        <h3 className="font-heading text-lg text-cyan-100">Your Recent Ratings</h3>

        {loading ? <p className="mt-3 text-sm text-slate-300">Loading feedback history...</p> : null}
        {!loading && items.length === 0 ? <p className="mt-3 text-sm text-slate-400">No feedback submitted yet.</p> : null}

        {!loading && items.length > 0 ? (
          <div className="mt-4 overflow-x-auto">
            <table className="min-w-full text-sm">
              <thead>
                <tr className="text-left text-cyan-200">
                  <th className="pb-2 pr-3">Track</th>
                  <th className="pb-2 pr-3">Artist</th>
                  <th className="pb-2 pr-3">Rating</th>
                  <th className="pb-2 pr-3">Emotion</th>
                  <th className="pb-2 pr-3">Updated</th>
                </tr>
              </thead>
              <tbody>
                {items.map((item) => (
                  <tr key={`${item.track_id}-${item.updated_at}`} className="border-t border-slate-800 text-slate-200">
                    <td className="py-2 pr-3">{item.track_name ?? item.track_id}</td>
                    <td className="py-2 pr-3">{item.artist_name ?? 'N/A'}</td>
                    <td className="py-2 pr-3">{item.rating}</td>
                    <td className="py-2 pr-3">{item.emotion ?? '-'}</td>
                    <td className="py-2 pr-3">{new Date(item.updated_at).toLocaleString()}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        ) : null}
      </motion.div>
    </div>
  )
}