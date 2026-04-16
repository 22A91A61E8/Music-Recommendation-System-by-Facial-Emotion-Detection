import { FormEvent, useState } from 'react'
import { motion } from 'framer-motion'
import { Link, useNavigate } from 'react-router-dom'
import toast from 'react-hot-toast'

import { useAuth } from '../context/AuthContext'
import { useLanguage } from '../context/LanguageContext'

export function LoginPage() {
  const navigate = useNavigate()
  const { login } = useAuth()
  const { t } = useLanguage()

  const [email, setEmail] = useState('')
  const [password, setPassword] = useState('')
  const [loading, setLoading] = useState(false)

  const onSubmit = async (event: FormEvent) => {
    event.preventDefault()
    setLoading(true)
    try {
      await login(email, password)
      toast.success('Login successful')
      navigate('/dashboard')
    } catch {
      toast.error('Invalid credentials. Please verify email/password.')
    } finally {
      setLoading(false)
    }
  }

  return (
    <div className="grid min-h-screen place-items-center bg-[radial-gradient(circle_at_top_right,_#14532d_0%,_#020617_40%,_#0f172a_100%)] px-4 py-10 text-white">
      <motion.form
        initial={{ opacity: 0, y: 20 }}
        animate={{ opacity: 1, y: 0 }}
        onSubmit={onSubmit}
        className="w-full max-w-md rounded-3xl border border-emerald-300/30 bg-slate-900/70 p-6 shadow-2xl"
      >
        <h1 className="font-heading text-3xl text-emerald-200">{t('login')}</h1>
        <p className="mt-1 text-sm text-slate-300">Access your emotion-aware music profile.</p>

        <label className="mt-6 block text-sm text-slate-200">Email</label>
        <input
          type="email"
          value={email}
          onChange={(e) => setEmail(e.target.value)}
          required
          className="mt-2 w-full rounded-xl border border-slate-700 bg-slate-950/80 px-3 py-2 outline-none focus:border-emerald-300"
        />

        <label className="mt-4 block text-sm text-slate-200">Password</label>
        <input
          type="password"
          value={password}
          onChange={(e) => setPassword(e.target.value)}
          required
          className="mt-2 w-full rounded-xl border border-slate-700 bg-slate-950/80 px-3 py-2 outline-none focus:border-emerald-300"
        />

        <button
          disabled={loading}
          className="mt-6 w-full rounded-xl bg-emerald-400 px-4 py-2 font-semibold text-slate-950 transition hover:bg-emerald-300 disabled:opacity-70"
        >
          {loading ? 'Signing in...' : t('login')}
        </button>

        <p className="mt-4 text-sm text-slate-300">
          New user?{' '}
          <Link to="/signup" className="text-emerald-200 underline">
            {t('signup')}
          </Link>
        </p>
      </motion.form>
    </div>
  )
}