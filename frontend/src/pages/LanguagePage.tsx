import { motion } from 'framer-motion'
import { Link } from 'react-router-dom'

import { useLanguage } from '../context/LanguageContext'
import type { LanguageCode } from '../types'

const options: Array<{ code: LanguageCode; label: string; native: string }> = [
  { code: 'en', label: 'English', native: 'English' },
  { code: 'hi', label: 'Hindi', native: '??????' },
  { code: 'te', label: 'Telugu', native: '??????' },
  { code: 'ja', label: 'Japanese', native: '???' },
]

export function LanguagePage() {
  const { language, setLanguage, t } = useLanguage()

  return (
    <div className="grid min-h-screen place-items-center bg-[radial-gradient(circle_at_top_left,_#1e1b4b_0%,_#020617_40%,_#111827_100%)] px-4 py-8 text-white">
      <motion.div
        initial={{ opacity: 0, y: 24 }}
        animate={{ opacity: 1, y: 0 }}
        transition={{ duration: 0.45 }}
        className="w-full max-w-3xl rounded-3xl border border-cyan-300/25 bg-slate-900/70 p-6 shadow-2xl backdrop-blur"
      >
        <h1 className="font-heading text-3xl text-cyan-200">{t('language_select')}</h1>
        <p className="mt-2 text-sm text-slate-300">
          Choose interface language. Your preference will be saved and used after authentication.
        </p>

        <div className="mt-6 grid gap-3 sm:grid-cols-2">
          {options.map((option) => (
            <button
              key={option.code}
              onClick={() => setLanguage(option.code)}
              className={`rounded-2xl border px-4 py-4 text-left transition ${
                language === option.code
                  ? 'border-cyan-300 bg-cyan-500/20 text-cyan-50'
                  : 'border-slate-700 bg-slate-800/70 text-slate-200 hover:border-cyan-300/60'
              }`}
            >
              <div className="font-heading text-lg">{option.label}</div>
              <div className="text-xs opacity-80">{option.native}</div>
            </button>
          ))}
        </div>

        <div className="mt-8 flex flex-col gap-3 sm:flex-row">
          <Link
            to="/login"
            className="rounded-xl bg-cyan-500 px-4 py-3 text-center font-semibold text-slate-950 transition hover:bg-cyan-400"
          >
            {t('login')}
          </Link>
          <Link
            to="/signup"
            className="rounded-xl border border-cyan-300/50 px-4 py-3 text-center font-semibold text-cyan-100 transition hover:bg-cyan-500/15"
          >
            {t('signup')}
          </Link>
        </div>
      </motion.div>
    </div>
  )
}