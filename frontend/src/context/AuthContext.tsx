import { createContext, useContext, useEffect, useMemo, useState } from 'react'

import { api } from '../services/api'
import type { AuthTokens, LanguageCode, User } from '../types'

interface AuthContextValue {
  user: User | null
  loading: boolean
  login: (email: string, password: string) => Promise<void>
  signup: (payload: { email: string; password: string; display_name: string; language: LanguageCode }) => Promise<void>
  logout: () => Promise<void>
}

const AuthContext = createContext<AuthContextValue | null>(null)

export function AuthProvider({ children }: { children: React.ReactNode }) {
  const [user, setUser] = useState<User | null>(null)
  const [loading, setLoading] = useState(true)

  useEffect(() => {
    const storedUser = localStorage.getItem('user')
    if (storedUser) {
      try {
        setUser(JSON.parse(storedUser))
      } catch {
        localStorage.removeItem('user')
      }
    }

    const token = localStorage.getItem('access_token')
    if (!token) {
      setLoading(false)
      return
    }

    api
      .get<User>('/auth/me')
      .then((response) => {
        setUser(response.data)
        localStorage.setItem('user', JSON.stringify(response.data))
      })
      .finally(() => setLoading(false))
  }, [])

  const saveTokens = (tokens: AuthTokens) => {
    localStorage.setItem('access_token', tokens.access_token)
    localStorage.setItem('refresh_token', tokens.refresh_token)
  }

  const login = async (email: string, password: string) => {
    const tokenRes = await api.post<AuthTokens>('/auth/login', { email, password })
    saveTokens(tokenRes.data)
    const meRes = await api.get<User>('/auth/me')
    setUser(meRes.data)
    localStorage.setItem('user', JSON.stringify(meRes.data))
  }

  const signup = async (payload: {
    email: string
    password: string
    display_name: string
    language: LanguageCode
  }) => {
    await api.post('/auth/signup', payload)
    await login(payload.email, payload.password)
  }

  const logout = async () => {
    const refresh_token = localStorage.getItem('refresh_token')
    if (refresh_token) {
      try {
        await api.post('/auth/logout', { refresh_token })
      } catch {
        // ignore network/logout errors on client cleanup
      }
    }
    localStorage.removeItem('access_token')
    localStorage.removeItem('refresh_token')
    localStorage.removeItem('user')
    setUser(null)
  }

  const value = useMemo(
    () => ({
      user,
      loading,
      login,
      signup,
      logout,
    }),
    [user, loading],
  )

  return <AuthContext.Provider value={value}>{children}</AuthContext.Provider>
}

export function useAuth() {
  const context = useContext(AuthContext)
  if (!context) {
    throw new Error('useAuth must be used inside AuthProvider')
  }
  return context
}