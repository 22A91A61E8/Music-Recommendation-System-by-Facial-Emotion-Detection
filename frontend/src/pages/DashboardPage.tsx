import { useEffect, useState } from 'react'
import type { ElementType } from 'react'
import { motion } from 'framer-motion'
import { Activity, Brain, Clock4, Sparkles } from 'lucide-react'
import { Bar, BarChart, CartesianGrid, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'

import { api } from '../services/api'
import type { AnalyticsResponse, InsightResponse } from '../types'

export function DashboardPage() {
  const [analytics, setAnalytics] = useState<AnalyticsResponse | null>(null)
  const [insight, setInsight] = useState<InsightResponse | null>(null)
  const [insightWarning, setInsightWarning] = useState<string | null>(null)
  const [loading, setLoading] = useState(true)

  useEffect(() => {
    const load = async () => {
      setLoading(true)
      setInsightWarning(null)

      const [analyticsResult, insightResult] = await Promise.allSettled([
        api.get<AnalyticsResponse>('/analytics/overview?days=30'),
        api.get<InsightResponse>('/insights/emotional-intelligence', { timeout: 120000 }),
      ])

      if (analyticsResult.status === 'fulfilled') {
        setAnalytics(analyticsResult.value.data)
      } else {
        setAnalytics(null)
      }

      if (insightResult.status === 'fulfilled') {
        setInsight(insightResult.value.data)
      } else {
        setInsight(null)
        setInsightWarning('AI insight generation is taking longer than expected. Analytics are still available.')
      }

      setLoading(false)
    }

    load()
  }, [])

  if (loading) {
    return <div className="card animate-pulse text-sm text-cyan-100">Loading dashboard intelligence...</div>
  }

  if (!analytics) {
    return <div className="card text-rose-200">Unable to load dashboard metrics. Please try again.</div>
  }

  const completedRate = analytics.listening_stats.total_tracks
    ? Math.round((analytics.listening_stats.completed_tracks / analytics.listening_stats.total_tracks) * 100)
    : 0

  return (
    <div className="space-y-6">
      <motion.div initial={{ opacity: 0, y: 12 }} animate={{ opacity: 1, y: 0 }} className="card">
        <h2 className="section-title">Mood Command Center</h2>
        <p className="section-subtitle mt-1">Live emotional summary and adaptive recommendation performance.</p>

        <div className="mt-5 grid gap-4 md:grid-cols-4">
          <StatCard icon={Brain} label="Dominant Emotion" value={analytics.dominant_emotion ?? 'N/A'} />
          <StatCard icon={Activity} label="Tracks Played" value={`${analytics.listening_stats.total_tracks}`} />
          <StatCard icon={Clock4} label="Completion Rate" value={`${completedRate}%`} />
          <StatCard
            icon={Sparkles}
            label="Avg Session Length"
            value={`${Math.round(analytics.listening_stats.avg_duration || 0)} sec`}
          />
        </div>
      </motion.div>

      <motion.div initial={{ opacity: 0, y: 16 }} animate={{ opacity: 1, y: 0 }} transition={{ delay: 0.07 }} className="card">
        <h3 className="font-heading text-lg text-cyan-100">Top Emotion Frequency</h3>
        <div className="mt-4 h-72">
          <ResponsiveContainer width="100%" height="100%">
            <BarChart data={analytics.emotion_trends}>
              <CartesianGrid strokeDasharray="3 3" stroke="rgba(148,163,184,.2)" />
              <XAxis dataKey="emotion" stroke="#cbd5e1" />
              <YAxis stroke="#cbd5e1" />
              <Tooltip
                contentStyle={{
                  background: '#020617',
                  border: '1px solid rgba(34,211,238,0.5)',
                  borderRadius: 12,
                }}
              />
              <Bar dataKey="count" fill="#22d3ee" radius={[10, 10, 0, 0]} />
            </BarChart>
          </ResponsiveContainer>
        </div>
      </motion.div>

      {insightWarning ? (
        <motion.div initial={{ opacity: 0, y: 12 }} animate={{ opacity: 1, y: 0 }} className="card border-amber-300/30">
          <p className="text-sm text-amber-200">{insightWarning}</p>
        </motion.div>
      ) : null}

      {insight ? (
        <motion.div initial={{ opacity: 0, y: 16 }} animate={{ opacity: 1, y: 0 }} transition={{ delay: 0.14 }} className="card">
          <h3 className="font-heading text-lg text-cyan-100">AI Emotion Intelligence Engine</h3>
          <p className="mt-2 text-xs text-cyan-300">Generated with model: {insight.model}</p>
          <pre className="mt-4 whitespace-pre-wrap text-sm leading-6 text-slate-200">{insight.insight}</pre>
        </motion.div>
      ) : null}
    </div>
  )
}

function StatCard({ icon: Icon, label, value }: { icon: ElementType; label: string; value: string }) {
  return (
    <div className="rounded-2xl border border-cyan-400/20 bg-slate-950/50 p-4">
      <div className="flex items-center gap-2 text-cyan-200">
        <Icon className="h-4 w-4" />
        <span className="text-xs uppercase tracking-wide text-cyan-300/80">{label}</span>
      </div>
      <div className="mt-3 font-heading text-2xl text-slate-50">{value}</div>
    </div>
  )
}
