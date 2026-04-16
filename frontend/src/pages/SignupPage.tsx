import { FormEvent, useState } from 'react'
import { motion } from 'framer-motion'
import { Link, useNavigate } from 'react-router-dom'
import toast from 'react-hot-toast'

import { useAuth } from '../context/AuthContext'
import { useLanguage } from '../context/LanguageContext'
import type { LanguageCode } from '../types'

export function SignupPage() {
  const navigate = useNavigate()
  const { signup } = useAuth()
  const { language, t } = useLanguage()

  const [email, setEmail] = useState('')
  const [displayName, setDisplayName] = useState('')
  const [password, setPassword] = useState('')
  const [loading, setLoading] = useState(false)

  const onSubmit = async (event: FormEvent) => {
    event.preventDefault()
    setLoading(true)
    try {
      await signup({
        email,
        password,
        display_name: displayName,
        language: language as LanguageCode,
      })
      toast.success('Account created')
      navigate('/dashboard')
    } catch {
      toast.error('Signup failed. Use a unique email and password length >= 8.')
    } finally {
      setLoading(false)
    }
  }

  return (
    <div className="grid min-h-screen place-items-center bg-[radial-gradient(circle_at_bottom_left,_#581c87_0%,_#020617_42%,_#111827_100%)] px-4 py-10 text-white">
      <motion.form
        initial={{ opacity: 0, y: 18 }}
        animate={{ opacity: 1, y: 0 }}
        onSubmit={onSubmit}
        className="w-full max-w-lg rounded-3xl border border-fuchsia-300/30 bg-slate-900/75 p-6 shadow-2xl"
      >
        <h1 className="font-heading text-3xl text-fuchsia-200">{t('signup')}</h1>
        <p className="mt-1 text-sm text-slate-300">Create your secure account for personalized emotion-based recommendations.</p>

        <label className="mt-6 block text-sm text-slate-200">Display Name</label>
        <input
          type="text"
          value={displayName}
          onChange={(e) => setDisplayName(e.target.value)}
          required
          minLength={2}
          className="mt-2 w-full rounded-xl border border-slate-700 bg-slate-950/80 px-3 py-2 outline-none focus:border-fuchsia-300"
        />

        <label className="mt-4 block text-sm text-slate-200">Email</label>
        <input
          type="email"
          value={email}
          onChange={(e) => setEmail(e.target.value)}
          required
          className="mt-2 w-full rounded-xl border border-slate-700 bg-slate-950/80 px-3 py-2 outline-none focus:border-fuchsia-300"
        />

        <label className="mt-4 block text-sm text-slate-200">Password</label>
        <input
          type="password"
          value={password}
          onChange={(e) => setPassword(e.target.value)}
          required
          minLength={8}
          className="mt-2 w-full rounded-xl border border-slate-700 bg-slate-950/80 px-3 py-2 outline-none focus:border-fuchsia-300"
        />

        <button
          disabled={loading}
          className="mt-6 w-full rounded-xl bg-fuchsia-400 px-4 py-2 font-semibold text-slate-950 transition hover:bg-fuchsia-300 disabled:opacity-70"
        >
          {loading ? 'Creating account...' : t('signup')}
        </button>

        <p className="mt-4 text-sm text-slate-300">
          Already have an account?{' '}
          <Link to="/login" className="text-fuchsia-200 underline">
            {t('login')}
          </Link>
        </p>
      </motion.form>
    </div>
  )
}