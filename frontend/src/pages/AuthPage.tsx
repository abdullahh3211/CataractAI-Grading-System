import { Eye, EyeOff, Lock, Mail, User } from 'lucide-react'
import type { AuthError } from '@supabase/supabase-js'
import type { FormEvent } from 'react'
import { useEffect, useState } from 'react'
import { Link, useNavigate } from 'react-router-dom'
import { ParallaxStars } from '../components/ParallaxStars'
import { Button } from '../components/ui/Button'
import { GlassCard } from '../components/ui/GlassCard'
import { Input } from '../components/ui/Input'
import { Divider } from '../components/PageHeading'
import { authDebug, authDebugSessionSummary, authDebugUserSnapshot, authSessionIsRecoveryContext } from '../lib/authDebug'
import { supabase } from '../lib/supabaseClient'
import { GENERIC_TRY_AGAIN } from '../lib/userFacingErrors'

type Tab = 'login' | 'register'

function isEmailConfirmed(user: { email_confirmed_at?: string | null } | null): boolean {
  return typeof user?.email_confirmed_at === 'string' && user.email_confirmed_at.length > 0
}

function friendlyLoginError(error: AuthError): string {
  const code = error.code ?? ''
  const msg = (error.message || '').toLowerCase()
  if (code === 'email_not_confirmed' || msg.includes('email not confirmed')) {
    return 'Account not verified. Please check your email for verification.'
  }
  return 'Invalid credentials.'
}

function friendlyRegisterError(error: AuthError): string {
  const msg = (error.message || '').toLowerCase()
  if (
    msg.includes('already registered') ||
    msg.includes('user already registered') ||
    msg.includes('already been registered')
  ) {
    return 'An account with this email already exists.'
  }
  if (msg.includes('password')) {
    return 'Could not create account. Please check your password and try again.'
  }
  return GENERIC_TRY_AGAIN
}

export default function AuthPage() {
  const navigate = useNavigate()
  const [tab, setTab] = useState<Tab>('login')
  const [showPw, setShowPw] = useState(false)
  const [showPw2, setShowPw2] = useState(false)

  const [loginEmail, setLoginEmail] = useState('')
  const [loginPw, setLoginPw] = useState('')

  const [totpCode, setTotpCode] = useState('')
  const [needsMfa, setNeedsMfa] = useState(false)
  const [factorId, setFactorId] = useState<string | null>(null)
  const [challengeId, setChallengeId] = useState<string | null>(null)

  const [fullName, setFullName] = useState('')
  const [registerEmail, setRegisterEmail] = useState('')
  const [registerPw, setRegisterPw] = useState('')
  const [registerPw2, setRegisterPw2] = useState('')

  const [authError, setAuthError] = useState<string | null>(null)
  const [busy, setBusy] = useState(false)

  function resetAuthHints() {
    setAuthError(null)
    setNeedsMfa(false)
    setTotpCode('')
    setFactorId(null)
    setChallengeId(null)
  }

  useEffect(() => {
    void supabase.auth.getSession().then(({ data }) => {
      const s = data.session
      const u = s?.user ?? null
      authDebug('AuthPage.mount.getSession', {
        ...authDebugSessionSummary(s ?? null),
        user_detail: authDebugUserSnapshot(u),
      })
      if (!s || !u) {
        authDebug('AuthPage.redirectDecision', {
          destination: '(stay_login)',
          reason: 'mount_getSession_missing_session',
        })
        return
      }
      if (authSessionIsRecoveryContext(s)) {
        authDebug('AuthPage.redirectDecision', {
          destination: '/reset-password',
          reason: 'mount_recovery_jwt_amr',
        })
        navigate('/reset-password', { replace: true })
        return
      }
      if (!isEmailConfirmed(u)) {
        authDebug('AuthPage.mount.signOutUnverified', {
          reason: 'email_confirmed_at empty',
          user: authDebugUserSnapshot(u),
        })
        void supabase.auth.signOut()
        authDebug('AuthPage.redirectDecision', {
          destination: '(stay_login_after_sign_out_unverified)',
          reason: 'unverified_session_cleared',
        })
        return
      }
      authDebug('AuthPage.redirectDecision', {
        destination: '/dashboard',
        reason: 'mount_session_confirmed',
      })
      navigate('/dashboard', { replace: true })
    })
  }, [navigate])

  useEffect(() => {
    const { data } = supabase.auth.onAuthStateChange((event, nextSession) => {
      authDebug('AuthPage.onAuthStateChange', {
        event,
        session: authDebugSessionSummary(nextSession),
        user: authDebugUserSnapshot(nextSession?.user ?? null),
      })

      const u = nextSession?.user ?? null
      if (!u) return

      const shouldRouteConfirmed =
        event === 'SIGNED_IN' ||
        event === 'INITIAL_SESSION' ||
        event === 'PASSWORD_RECOVERY'
      if (!shouldRouteConfirmed) return

      if (authSessionIsRecoveryContext(nextSession)) {
        authDebug('AuthPage.redirectDecision', {
          destination: '/reset-password',
          reason: `${event}_recovery_jwt_amr`,
        })
        navigate('/reset-password', { replace: true })
        return
      }

      if (!isEmailConfirmed(u)) {
        authDebug('AuthPage.redirectDecision', {
          destination: '(stay_login)',
          reason: `${event}_user_not_email_confirmed`,
        })
        return
      }

      authDebug('AuthPage.redirectDecision', {
        destination: '/dashboard',
        reason: `${event}_confirmed_session`,
      })
      navigate('/dashboard', { replace: true })
    })
    return () => data.subscription.unsubscribe()
  }, [navigate])

  async function ensureMfaOrDashboard(): Promise<boolean> {
    const { data, error } = await supabase.auth.mfa.getAuthenticatorAssuranceLevel()
    if (error) {
      navigate('/dashboard', { replace: true })
      return false
    }

    const next = data?.nextLevel
    const current = data?.currentLevel

    if (next === 'aal2' && current !== 'aal2') {
      const factors = await supabase.auth.mfa.listFactors()
      const totp = factors.data?.totp?.[0]
      if (!totp?.id) {
        setAuthError(GENERIC_TRY_AGAIN)
        navigate('/dashboard', { replace: true })
        return false
      }

      const ch = await supabase.auth.mfa.challenge({ factorId: totp.id })
      if (ch.error || !ch.data?.id) {
        setAuthError(GENERIC_TRY_AGAIN)
        navigate('/dashboard', { replace: true })
        return false
      }

      setFactorId(totp.id)
      setChallengeId(ch.data.id)
      setNeedsMfa(true)
      return true
    }

    navigate('/dashboard', { replace: true })
    return false
  }

  async function onLogin(ev: FormEvent) {
    ev.preventDefault()
    setBusy(true)
    setAuthError(null)

    try {
      if (needsMfa && factorId && challengeId) {
        const { error } = await supabase.auth.mfa.verify({
          factorId,
          challengeId,
          code: totpCode.replace(/\s/g, ''),
        })
        if (error) {
          setAuthError('Invalid credentials.')
          return
        }
        setNeedsMfa(false)
        setTotpCode('')
        setFactorId(null)
        setChallengeId(null)
        navigate('/dashboard', { replace: true })
        return
      }

      setNeedsMfa(false)
      setTotpCode('')
      setFactorId(null)
      setChallengeId(null)

      const email = loginEmail.trim()
      const { data, error } = await supabase.auth.signInWithPassword({
        email,
        password: loginPw,
      })

      if (error) {
        setAuthError(friendlyLoginError(error))
        return
      }

      const u = data.user
      const session = data.session

      if (session && authSessionIsRecoveryContext(session)) {
        navigate('/reset-password', { replace: true })
        return
      }

      if (!u || !isEmailConfirmed(u)) {
        await supabase.auth.signOut()
        setAuthError('Account not verified. Please check your email for verification.')
        return
      }

      await ensureMfaOrDashboard()
    } catch {
      setAuthError(GENERIC_TRY_AGAIN)
    } finally {
      setBusy(false)
    }
  }

  async function onRegister(ev: FormEvent) {
    ev.preventDefault()
    setBusy(true)
    setAuthError(null)

    try {
      if (registerPw !== registerPw2) {
        setAuthError('Passwords do not match.')
        return
      }

      const emailTrim = registerEmail.trim()

      authDebug('signup.signUp.request', {
        email: emailTrim,
        password_len: registerPw.length,
        metadata_keys: ['full_name'],
      })

      const { data: signUpData, error } = await supabase.auth.signUp({
        email: emailTrim,
        password: registerPw,
        options: {
          data: { full_name: fullName.trim() },
          emailRedirectTo: `${window.location.origin}/auth/callback`,
        },
      })

      authDebug('signup.signUp.response', {
        ok: error == null,
        error: error ? { message: error.message, code: error.code } : null,
        user: authDebugUserSnapshot(signUpData?.user ?? null),
        confirmation_sent_at: signUpData?.user?.confirmation_sent_at ?? null,
        session: authDebugSessionSummary(signUpData?.session ?? null),
      })

      if (error) {
        setAuthError(friendlyRegisterError(error))
        return
      }

      await supabase.auth.signOut()
      authDebug('signup.postSignOut.forceVerifyRoute', {
        navigates_to: '/check-email',
        email_hint: emailTrim,
      })

      navigate('/check-email', {
        replace: true,
        state: {
          email: emailTrim,
          banner: 'Please check your email for verification.',
        },
      })
    } catch {
      setAuthError(GENERIC_TRY_AGAIN)
    } finally {
      setBusy(false)
    }
  }

  return (
    <div className="relative flex min-h-svh flex-col items-center justify-center px-4 py-12 font-sans text-slate-100">
      <ParallaxStars />
      <div className="relative z-10 w-full max-w-md">
        <div className="mb-8 flex flex-col items-center text-center">
          <div className="mb-5 flex h-16 w-16 items-center justify-center rounded-2xl bg-gradient-to-br from-cataract-teal via-teal-700 to-teal-950 shadow-2xl ring-4 ring-teal-500/20">
            <Eye className="h-9 w-9 text-white drop-shadow-lg" strokeWidth={1.5} />
          </div>
          <h1 className="mb-2 text-3xl font-semibold tracking-tight text-white">CataractAI</h1>
          <p className="max-w-[320px] text-sm leading-relaxed text-slate-400">
            Clinical Severity Detection System
          </p>
          <div className="mt-8 flex w-full max-w-[280px] overflow-hidden rounded-full border border-white/10 bg-black/40 p-1 text-[11px] font-bold uppercase tracking-[0.2em] backdrop-blur">
            <button
              type="button"
              onClick={() => {
                setTab('login')
                resetAuthHints()
              }}
              className={`flex-1 rounded-full px-4 py-2 transition-colors ${tab === 'login' ? 'bg-cataract-teal text-white shadow-lg' : 'text-slate-400 hover:text-slate-200'}`}
            >
              Login
            </button>
            <button
              type="button"
              onClick={() => {
                setTab('register')
                resetAuthHints()
              }}
              className={`flex-1 rounded-full px-4 py-2 transition-colors ${tab === 'register' ? 'bg-cataract-teal text-white shadow-lg' : 'text-slate-400 hover:text-slate-200'}`}
            >
              Register
            </button>
          </div>
        </div>

        <GlassCard className="p-6 md:p-8">
          {authError ? (
            <p className="mb-4 rounded-xl border border-red-400/30 bg-red-950/35 px-3 py-2 text-xs text-red-100">
              {authError}
            </p>
          ) : null}
          {tab === 'login' ? (
            <form className="space-y-5" onSubmit={onLogin}>
              {needsMfa ? (
                <div>
                  <label className="mb-1.5 block text-[11px] font-semibold uppercase tracking-wider text-slate-400">
                    Authenticator code
                  </label>
                  <Input
                    placeholder="6-digit code"
                    className="font-mono tracking-widest"
                    inputMode="numeric"
                    autoComplete="one-time-code"
                    required
                    value={totpCode}
                    onChange={(e) => setTotpCode(e.target.value)}
                  />
                  <p className="mt-2 text-xs text-slate-400">
                    Enter the code from your authenticator app to finish signing in.
                  </p>
                </div>
              ) : (
                <>
                  <div>
                    <label className="mb-1.5 block text-[11px] font-semibold uppercase tracking-wider text-slate-400">
                      Email Address
                    </label>
                    <div className="relative">
                      <Mail className="pointer-events-none absolute left-3 top-1/2 h-4 w-4 -translate-y-1/2 text-teal-300/70" />
                      <Input
                        placeholder="clinical.id@institution.health"
                        className="pl-10"
                        type="email"
                        autoComplete="email"
                        required
                        value={loginEmail}
                        onChange={(e) => setLoginEmail(e.target.value)}
                      />
                    </div>
                  </div>
                  <div>
                    <label className="mb-1.5 block text-[11px] font-semibold uppercase tracking-wider text-slate-400">
                      Password
                    </label>
                    <div className="relative">
                      <Lock className="pointer-events-none absolute left-3 top-1/2 h-4 w-4 -translate-y-1/2 text-teal-300/70" />
                      <Input
                        placeholder="Enter your password"
                        className="pl-10 pr-11"
                        type={showPw ? 'text' : 'password'}
                        autoComplete="current-password"
                        required
                        value={loginPw}
                        onChange={(e) => setLoginPw(e.target.value)}
                      />
                      <button
                        type="button"
                        onClick={() => setShowPw((v) => !v)}
                        className="absolute right-2 top-1/2 -translate-y-1/2 rounded-lg p-1.5 text-slate-400 hover:bg-white/5 hover:text-slate-200"
                        aria-label={showPw ? 'Hide password' : 'Show password'}
                      >
                        {showPw ? <EyeOff className="h-4 w-4" /> : <Eye className="h-4 w-4" />}
                      </button>
                    </div>
                  </div>
                  <div className="flex items-center justify-end gap-4 text-xs">
                    <Link
                      to="/reset-password"
                      className="font-semibold text-teal-300/90 underline-offset-4 hover:underline"
                    >
                      Forgot Password?
                    </Link>
                  </div>
                </>
              )}
              <Button
                variant="primary"
                type="submit"
                disabled={busy}
                className="w-full py-3 text-[11px] font-bold uppercase tracking-[0.2em]"
              >
                {busy ? 'Please wait…' : needsMfa ? 'Verify & Sign In' : 'Sign In'}
              </Button>
              <Divider />
              <p className="text-center text-[11px] font-semibold uppercase tracking-[0.25em] text-slate-500">
                Institutional Access
              </p>
              <p className="text-center text-xs text-slate-400">
                No account yet?{' '}
                <button
                  type="button"
                  onClick={() => {
                    setTab('register')
                    resetAuthHints()
                  }}
                  className="font-semibold text-teal-300 hover:underline"
                >
                  Switch to Registration
                </button>
              </p>
            </form>
          ) : (
            <form className="space-y-5" onSubmit={onRegister}>
              <div>
                <label className="mb-1.5 block text-[11px] font-semibold uppercase tracking-wider text-slate-400">
                  Full Name
                </label>
                <div className="relative">
                  <User className="pointer-events-none absolute left-3 top-1/2 h-4 w-4 -translate-y-1/2 text-teal-300/70" />
                  <Input
                    placeholder="Dr. Jane Doe"
                    className="pl-10"
                    value={fullName}
                    onChange={(e) => setFullName(e.target.value)}
                  />
                </div>
              </div>
              <div>
                <label className="mb-1.5 block text-[11px] font-semibold uppercase tracking-wider text-slate-400">
                  Email Address
                </label>
                <div className="relative">
                  <Mail className="pointer-events-none absolute left-3 top-1/2 h-4 w-4 -translate-y-1/2 text-teal-300/70" />
                  <Input
                    placeholder="professional@hospital.com"
                    className="pl-10"
                    type="email"
                    autoComplete="email"
                    required
                    value={registerEmail}
                    onChange={(e) => setRegisterEmail(e.target.value)}
                  />
                </div>
              </div>
              <div>
                <label className="mb-1.5 block text-[11px] font-semibold uppercase tracking-wider text-slate-400">
                  Password
                </label>
                <div className="relative">
                  <Lock className="pointer-events-none absolute left-3 top-1/2 h-4 w-4 -translate-y-1/2 text-teal-300/70" />
                  <Input
                    placeholder="Create strong password"
                    className="pl-10 pr-11"
                    type={showPw ? 'text' : 'password'}
                    autoComplete="new-password"
                    required
                    value={registerPw}
                    onChange={(e) => setRegisterPw(e.target.value)}
                  />
                  <button
                    type="button"
                    onClick={() => setShowPw((v) => !v)}
                    className="absolute right-2 top-1/2 -translate-y-1/2 rounded-lg p-1.5 text-slate-400 hover:bg-white/5"
                    aria-label="Toggle password"
                  >
                    {showPw ? <EyeOff className="h-4 w-4" /> : <Eye className="h-4 w-4" />}
                  </button>
                </div>
              </div>
              <div>
                <label className="mb-1.5 block text-[11px] font-semibold uppercase tracking-wider text-slate-400">
                  Confirm Password
                </label>
                <div className="relative">
                  <Lock className="pointer-events-none absolute left-3 top-1/2 h-4 w-4 -translate-y-1/2 text-teal-300/70" />
                  <Input
                    placeholder="Repeat password"
                    className="pl-10 pr-11"
                    type={showPw2 ? 'text' : 'password'}
                    autoComplete="new-password"
                    required
                    value={registerPw2}
                    onChange={(e) => setRegisterPw2(e.target.value)}
                  />
                  <button
                    type="button"
                    onClick={() => setShowPw2((v) => !v)}
                    className="absolute right-2 top-1/2 -translate-y-1/2 rounded-lg p-1.5 text-slate-400 hover:bg-white/5"
                    aria-label="Toggle confirm password"
                  >
                    {showPw2 ? <EyeOff className="h-4 w-4" /> : <Eye className="h-4 w-4" />}
                  </button>
                </div>
              </div>
              <label className="flex cursor-pointer items-start gap-2 text-xs leading-relaxed text-slate-300">
                <input
                  type="checkbox"
                  className="mt-1 rounded border-white/20 bg-black/40 text-cataract-teal focus:ring-cataract-teal/40"
                  required
                  defaultChecked
                />
                I agree to the Clinical Terms and Patient Privacy Guidelines.
              </label>
              <Button
                variant="primary"
                type="submit"
                disabled={busy}
                className="w-full py-3 text-[11px] font-bold uppercase tracking-[0.2em]"
              >
                {busy ? 'Please wait…' : 'Create System Account'}
              </Button>
              <p className="text-center text-[11px] text-slate-500">
                Please check your email for verification after you register.
              </p>
            </form>
          )}
        </GlassCard>

        <p className="mt-10 text-center text-[11px] text-slate-500">
          © 2024 CataractAI Laboratory • HIPPA Compliant
        </p>
      </div>
    </div>
  )
}
