import { useEffect, useMemo, useState } from 'react'
import { motion } from 'framer-motion'
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  Legend,
  Line,
  LineChart,
  Pie,
  PieChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts'

import { api } from '../services/api'
import type { AnalyticsResponse } from '../types'

const colors = ['#22d3ee', '#fb7185', '#a78bfa', '#facc15', '#34d399', '#60a5fa', '#f97316']

export function AnalyticsPage() {
  const [data, setData] = useState<AnalyticsResponse | null>(null)
  const [loading, setLoading] = useState(true)

  useEffect(() => {
    const load = async () => {
      setLoading(true)
      try {
        const response = await api.get<AnalyticsResponse>('/analytics/overview?days=60')
        setData(response.data)
      } catch {
        setData(null)
      } finally {
        setLoading(false)
      }
    }
    load()
  }, [])

  const weeklySeries = useMemo(() => {
    if (!data) return []
    const grouped: Record<string, number> = {}
    data.weekly_mood_graph.forEach((row) => {
      grouped[row.week] = (grouped[row.week] ?? 0) + row.count
    })
    return Object.entries(grouped).map(([week, count]) => ({ week, count }))
  }, [data])

  if (loading) {
    return <div className="card animate-pulse text-sm text-cyan-100">Loading analytics...</div>
  }

  if (!data) {
    return <div className="card text-rose-200">Analytics service unavailable right now.</div>
  }

  return (
    <div className="space-y-6">
      <motion.div initial={{ opacity: 0, y: 14 }} animate={{ opacity: 1, y: 0 }} className="card">
        <h2 className="section-title">Emotion Trends</h2>
        <p className="section-subtitle mt-1">Interactive sentiment and listening distribution over time.</p>

        <div className="mt-4 h-72">
          <ResponsiveContainer width="100%" height="100%">
            <LineChart data={weeklySeries}>
              <CartesianGrid strokeDasharray="3 3" stroke="rgba(148,163,184,.25)" />
              <XAxis dataKey="week" stroke="#cbd5e1" />
              <YAxis stroke="#cbd5e1" />
              <Tooltip />
              <Line type="monotone" dataKey="count" stroke="#22d3ee" strokeWidth={3} dot={{ r: 3 }} />
            </LineChart>
          </ResponsiveContainer>
        </div>
      </motion.div>

      <div className="grid gap-6 lg:grid-cols-2">
        <motion.div initial={{ opacity: 0, y: 14 }} animate={{ opacity: 1, y: 0 }} transition={{ delay: 0.08 }} className="card">
          <h3 className="font-heading text-lg text-cyan-100">Dominant Emotion Mix</h3>
          <div className="mt-3 h-72">
            <ResponsiveContainer width="100%" height="100%">
              <PieChart>
                <Pie data={data.emotion_trends} dataKey="count" nameKey="emotion" outerRadius={110} innerRadius={55}>
                  {data.emotion_trends.map((entry, index) => (
                    <Cell key={entry.emotion} fill={colors[index % colors.length]} />
                  ))}
                </Pie>
                <Tooltip />
                <Legend />
              </PieChart>
            </ResponsiveContainer>
          </div>
        </motion.div>

        <motion.div initial={{ opacity: 0, y: 14 }} animate={{ opacity: 1, y: 0 }} transition={{ delay: 0.14 }} className="card">
          <h3 className="font-heading text-lg text-cyan-100">Rating Distribution</h3>
          <div className="mt-3 h-72">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={data.rating_distribution}>
                <CartesianGrid strokeDasharray="3 3" stroke="rgba(148,163,184,.25)" />
                <XAxis dataKey="rating" stroke="#cbd5e1" />
                <YAxis stroke="#cbd5e1" />
                <Tooltip />
                <Bar dataKey="count" radius={[10, 10, 0, 0]} fill="#f472b6" />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </motion.div>
      </div>
    </div>
  )
}