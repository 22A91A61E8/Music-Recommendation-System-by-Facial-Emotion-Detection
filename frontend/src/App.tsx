import { Navigate, Route, Routes } from 'react-router-dom'

import { AppShell } from './components/AppShell'
import { ProtectedRoute } from './components/ProtectedRoute'
import { useAuth } from './context/AuthContext'
import { AnalyticsPage } from './pages/AnalyticsPage'
import { CameraPage } from './pages/CameraPage'
import { DashboardPage } from './pages/DashboardPage'
import { FeedbackPage } from './pages/FeedbackPage'
import { LanguagePage } from './pages/LanguagePage'
import { LoginPage } from './pages/LoginPage'
import { RecommendationsPage } from './pages/RecommendationsPage'
import { SignupPage } from './pages/SignupPage'

function GuardedLayout({ children }: { children: React.ReactNode }) {
  return (
    <ProtectedRoute>
      <AppShell>{children}</AppShell>
    </ProtectedRoute>
  )
}

export default function App() {
  const { user } = useAuth()

  return (
    <Routes>
      <Route path="/language" element={<LanguagePage />} />
      <Route path="/login" element={<LoginPage />} />
      <Route path="/signup" element={<SignupPage />} />

      <Route
        path="/dashboard"
        element={
          <GuardedLayout>
            <DashboardPage />
          </GuardedLayout>
        }
      />
      <Route
        path="/camera"
        element={
          <GuardedLayout>
            <CameraPage />
          </GuardedLayout>
        }
      />
      <Route
        path="/analytics"
        element={
          <GuardedLayout>
            <AnalyticsPage />
          </GuardedLayout>
        }
      />
      <Route
        path="/recommendations"
        element={
          <GuardedLayout>
            <RecommendationsPage />
          </GuardedLayout>
        }
      />
      <Route
        path="/feedback"
        element={
          <GuardedLayout>
            <FeedbackPage />
          </GuardedLayout>
        }
      />

      <Route path="/" element={<Navigate to={user ? '/dashboard' : '/language'} replace />} />
      <Route path="*" element={<Navigate to="/" replace />} />
    </Routes>
  )
}