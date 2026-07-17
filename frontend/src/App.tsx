import { Navigate, Route, Routes, useLocation } from 'react-router-dom'
import { AuthBootstrap } from './components/AuthBootstrap'
import { ClinicalShell } from './components/layout/ClinicalShell'
import AuthPage from './pages/AuthPage'
import DashboardPage from './pages/DashboardPage'
import HistoryPage from './pages/HistoryPage'
import ModelResultsPage from './pages/ModelResultsPage'
import ResetPasswordPage from './pages/ResetPasswordPage'
import ResultsPage from './pages/ResultsPage'
import SettingsPage from './pages/SettingsPage'
import UploadPage from './pages/UploadPage'
import CheckEmailPage from './pages/CheckEmailPage'

/** Sends `/` → `/login` while preserving auth callback query + hash (PKCE code, implicit tokens). */
function RootLoginRedirect() {
  const { search, hash } = useLocation()
  return <Navigate to={{ pathname: '/login', search, hash }} replace />
}

export default function App() {
  return (
    <AuthBootstrap>
      <Routes>
        <Route path="/" element={<RootLoginRedirect />} />
        <Route path="/login" element={<AuthPage />} />
        <Route path="/check-email" element={<CheckEmailPage />} />
        <Route path="/verify-email" element={<Navigate to="/check-email" replace />} />
        <Route path="/reset-password" element={<ResetPasswordPage />} />

        <Route element={<ClinicalShell />}>
          <Route path="/dashboard" element={<DashboardPage />} />
          <Route path="/upload" element={<UploadPage />} />
          <Route path="/results" element={<ResultsPage />} />
          <Route path="/model-results" element={<ModelResultsPage />} />
          <Route path="/history" element={<HistoryPage />} />
          <Route path="/settings" element={<SettingsPage />} />
        </Route>

        <Route path="*" element={<Navigate to="/login" replace />} />
      </Routes>
    </AuthBootstrap>
  )
}
