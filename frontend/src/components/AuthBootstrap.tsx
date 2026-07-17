import { type PropsWithChildren, useLayoutEffect, useState } from 'react'
import { useNavigate } from 'react-router-dom'
import {
  authDebug,
  authDebugSessionSummary,
  authDebugUserSnapshot,
  authSessionIsRecoveryContext,
} from '../lib/authDebug'
import { supabase } from '../lib/supabaseClient'

/**
 * Waits until Supabase has finished initializing (including PKCE / magic-link URL recovery)
 * before rendering the router tree. Prevents guards from redirecting to /login before
 * the callback URL has been exchanged and the session persisted.
 */
export function AuthBootstrap({ children }: PropsWithChildren) {
  const [ready, setReady] = useState(false)
  const navigate = useNavigate()

  useLayoutEffect(() => {
    const search = window.location.search
    const hash = window.location.hash
    const params = new URLSearchParams(search)
    const hasPkceCode = params.has('code')
    const hasImplicitHash =
      hash.includes('access_token') ||
      hash.includes('error_code') ||
      hash.includes('error_description')
    const hasOAuthQueryError = params.has('error') || params.has('error_description')

    if (hasPkceCode || hasImplicitHash || hasOAuthQueryError) {
      authDebug('callback.detected.URL', {
        pathname: window.location.pathname,
        hasPkceCode,
        hasImplicitHash,
        hasOAuthQueryError,
      })
    }

    const { data } = supabase.auth.onAuthStateChange((event, session) => {
      authDebug('AuthBootstrap.onAuthStateChange', {
        event,
        session: authDebugSessionSummary(session),
        user: authDebugUserSnapshot(session?.user ?? null),
      })
    })

    void supabase.auth
      .getSession()
      .then(({ data: sessionWrap, error }) => {
        authDebug('AuthBootstrap.init.getSession.result', {
          ok: error == null,
          error: error
            ? { name: error.name, message: error.message, status: error.status ?? undefined }
            : null,
          session: authDebugSessionSummary(sessionWrap.session ?? null),
          user: authDebugUserSnapshot(sessionWrap.session?.user ?? null),
        })
        authDebug('AuthBootstrap.redirectDecision', {
          gate: 'bootstrap_complete',
          hasSession: Boolean(sessionWrap.session),
          next: 'render_routes',
        })
      })
      .finally(() => {
        setReady(true)
      })

    return () => {
      data.subscription.unsubscribe()
    }
  }, [])

  useLayoutEffect(() => {
    if (!ready) return
    const params = new URLSearchParams(window.location.search)
    if (window.location.hash.includes('type=recovery') || params.get('type') === 'recovery') {
      return
    }
    void supabase.auth.getSession().then(({ data }) => {
      const s = data.session ?? null
      if (!authSessionIsRecoveryContext(s)) return
      if (window.location.pathname === '/reset-password') return
      authDebug('AuthBootstrap.redirectDecision', {
        destination: '/reset-password',
        reason: 'session_amr_recovery',
      })
      navigate('/reset-password', { replace: true })
    })
  }, [ready, navigate])

  if (!ready) {
    return <div className="min-h-svh bg-[#0d181c]" aria-busy="true" />
  }

  return <>{children}</>
}
