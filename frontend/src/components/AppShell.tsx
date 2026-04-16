import { Link, NavLink } from 'react-router-dom'
import { Bell, Camera, ChartNoAxesCombined, Headphones, LayoutDashboard, MessageSquareQuote } from 'lucide-react'

import { useAuth } from '../context/AuthContext'
import { useLanguage } from '../context/LanguageContext'

const navItems = [
  { to: '/dashboard', icon: LayoutDashboard, key: 'dashboard' as const },
  { to: '/camera', icon: Camera, key: 'detect' as const },
  { to: '/analytics', icon: ChartNoAxesCombined, key: 'analytics' as const },
  { to: '/recommendations', icon: Headphones, key: 'recommendations' as const },
  { to: '/feedback', icon: MessageSquareQuote, key: 'feedback' as const },
]

export function AppShell({ children }: { children: React.ReactNode }) {
  const { user, logout } = useAuth()
  const { t } = useLanguage()

  return (
    <div className="min-h-screen bg-[radial-gradient(circle_at_top_right,_#0f172a_0%,_#020617_35%,_#0a0f25_100%)] text-slate-100">
      <header className="sticky top-0 z-20 border-b border-cyan-400/20 bg-slate-950/85 backdrop-blur-xl">
        <div className="mx-auto flex w-full max-w-7xl items-center justify-between px-4 py-3 sm:px-6">
          <Link to="/dashboard" className="font-heading text-lg tracking-wide text-cyan-300">
            {t('app_title')}
          </Link>
          <div className="flex items-center gap-3 text-sm">
            <Bell className="h-4 w-4 text-cyan-300" />
            <span className="rounded-full border border-cyan-400/30 px-3 py-1 text-xs text-cyan-100">
              {user?.display_name}
            </span>
            <button
              onClick={() => logout()}
              className="rounded-lg border border-rose-400/60 bg-rose-500/20 px-3 py-1 text-xs font-semibold text-rose-100 hover:bg-rose-500/30"
            >
              {t('logout')}
            </button>
          </div>
        </div>
      </header>
      <main className="mx-auto grid w-full max-w-7xl gap-6 px-4 py-6 md:grid-cols-[220px,1fr] sm:px-6">
        <nav className="rounded-2xl border border-cyan-400/20 bg-slate-900/55 p-3 md:sticky md:top-24 md:h-fit">
          <ul className="space-y-1">
            {navItems.map((item) => (
              <li key={item.to}>
                <NavLink
                  to={item.to}
                  className={({ isActive }) =>
                    `flex items-center gap-3 rounded-xl px-3 py-2 text-sm transition ${
                      isActive
                        ? 'bg-cyan-500/20 text-cyan-200 shadow-neon'
                        : 'text-slate-300 hover:bg-slate-800/80 hover:text-white'
                    }`
                  }
                >
                  <item.icon className="h-4 w-4" />
                  {t(item.key)}
                </NavLink>
              </li>
            ))}
          </ul>
        </nav>
        <section>{children}</section>
      </main>
    </div>
  )
}