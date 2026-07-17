import { CheckCircle2, Lock, Mail } from 'lucide-react'
import { type FormEvent, useEffect, useState } from 'react'
import { Link, useNavigate } from 'react-router-dom'
import { ParallaxStars } from '../components/ParallaxStars'
import { Button } from '../components/ui/Button'
import { GlassCard } from '../components/ui/GlassCard'
import { Input } from '../components/ui/Input'
import { authSessionIsRecoveryContext } from '../lib/authDebug'
import { supabase } from '../lib/supabaseClient'
import { GENERIC_TRY_AGAIN } from '../lib/userFacingErrors'

type ResetStep = 'loading' | 'request_email' | 'email_sent' | 'set_password' | 'done'

function recoveryRedirectUrl(): string {
  if (typeof window === 'undefined') return ''
  return `${window.location.origin}/reset-password`
}

export default function ResetPasswordPage() {
  const navigate = useNavigate()
  const [recoverySessionEstablished, setRecoverySessionEstablished] = useState(false)
  const [phase, setPhase] = useState<ResetStep>('loading')
  const [email, setEmail] = useState('')
  const [pw, setPw] = useState('')
  const [pw2, setPw2] = useState('')
  const [msg, setMsg] = useState<string | null>(null)
  const [busy, setBusy] = useState(false)

  /** After PKCE / magic-link exchange, recovery sessions use this path + set new password. */
  useEffect(() => {
    let cancelled = false

    const hasRecovery = window.location.search.includes('code=') || window.location.hash.includes('type=recovery')

    const { data } = supabase.auth.onAuthStateChange((event, session) => {
      if (cancelled) return

      if (event === 'PASSWORD_RECOVERY' && session && authSessionIsRecoveryContext(session)) {
        setPhase('set_password')
        setMsg(null)
        setRecoverySessionEstablished(true)
      } else if (event === 'INITIAL_SESSION') {
        if (session && authSessionIsRecoveryContext(session)) {
          setPhase('set_password')
          setMsg(null)
          setRecoverySessionEstablished(true)
        } else if (!hasRecovery) {
          setPhase('request_email')
        }
      }
    })

    return () => {
      cancelled = true
      data.subscription.unsubscribe()
    }
  }, [])

  async function sendRecoveryLink(em: string): Promise<void> {
    const redirectTo = recoveryRedirectUrl()
    const { error } = await supabase.auth.resetPasswordForEmail(em.trim(), {
      redirectTo: redirectTo.length ? redirectTo : undefined,
    })
    if (error) throw error
  }

  async function onRequestEmail(ev: FormEvent) {
    ev.preventDefault()
    setBusy(true)
    setMsg(null)
    try {
      await sendRecoveryLink(email)
      setPhase('email_sent')
      setMsg('If an account exists for this email, you will receive a reset link shortly.')
    } catch {
      setMsg(GENERIC_TRY_AGAIN)
    } finally {
      setBusy(false)
    }
  }

  async function onSetPassword(ev: FormEvent) {
    ev.preventDefault()
    if (!recoverySessionEstablished) return
    setBusy(true)
    setMsg(null)
    try {
      if (pw !== pw2) {
        setMsg('Passwords do not match.')
        setBusy(false)
        return
      }
      if (pw.length < 8) {
        setMsg('Password must be at least 8 characters.')
        setBusy(false)
        return
      }
      const { error } = await supabase.auth.updateUser({ password: pw })
      if (error) throw error
      await supabase.auth.signOut()
      navigate('/login')
    } catch {
      setMsg(GENERIC_TRY_AGAIN)
    } finally {
      setBusy(false)
    }
  }

  const strength =
    pw.length === 0
      ? { label: 'Weak', pct: 0 }
      : pw.length < 8
        ? { label: 'Weak', pct: 35 }
        : { label: 'Strong', pct: 100 }

  return (
    <div className="relative flex min-h-svh flex-col items-center justify-center px-4 py-14 font-sans text-slate-100">
      <ParallaxStars />
      <div className="relative z-10 w-full max-w-xl">
        <div className="mb-10 text-center">
          <h1 className="mb-1 text-2xl font-semibold tracking-tight text-white">CataractAI</h1>
          <p className="text-sm text-slate-400">
            {phase === 'set_password' ? 'Choose a new password for your account.' : 'Reset your password using your email.'}
          </p>
        </div>

        <GlassCard className="p-8">
          {msg ? (
            <p className="mb-4 rounded-xl border border-white/10 bg-black/35 px-3 py-2 text-xs text-slate-200">
              {msg}
            </p>
          ) : null}

          {phase === 'loading' ? (
            <p className="text-center text-sm text-slate-400">Loading…</p>
          ) : phase === 'done' ? (
            <div className="text-center">
              <div className="mx-auto mb-5 flex h-16 w-16 items-center justify-center rounded-full border border-teal-400/40 bg-teal-500/15">
                <CheckCircle2 className="h-8 w-8 text-teal-200" />
              </div>
              <h2 className="mb-2 text-xl font-semibold text-white">Password updated</h2>
              <p className="mx-auto mb-8 max-w-md text-sm leading-relaxed text-slate-400">
                You can sign in with your email and new password.
              </p>
              <Link to="/login">
                <Button variant="primary" className="px-8 uppercase tracking-widest">
                  Back to sign in
                </Button>
              </Link>
            </div>
          ) : phase === 'set_password' ? (
            <form className="space-y-6" onSubmit={onSetPassword}>
              <p className="text-xs leading-relaxed text-slate-400">
                Your reset link was verified. Enter and confirm your new password below.
              </p>
              <div>
                <label className="mb-2 block text-xs font-semibold uppercase tracking-[0.2em] text-slate-400">
                  New password
                </label>
                <div className="relative">
                  <Lock className="pointer-events-none absolute left-3 top-1/2 h-4 w-4 -translate-y-1/2 text-teal-300/60" />
                  <Input
                    className="pl-10"
                    type="password"
                    value={pw}
                    onChange={(e) => setPw(e.target.value)}
                    placeholder="New password"
                    autoComplete="new-password"
                    required
                  />
                </div>
                <div className="mt-3">
                  <div className="mb-2 flex justify-between text-[11px] font-semibold text-slate-400">
                    <span>Password strength</span>
                    <span>{strength.label}</span>
                  </div>
                  <div className="h-1.5 overflow-hidden rounded-full bg-white/5">
                    <div
                      className={`h-full transition-all ${strength.label === 'Strong' ? 'bg-teal-400' : 'bg-red-500'}`}
                      style={{ width: `${strength.pct}%` }}
                    />
                  </div>
                </div>
              </div>
              <div>
                <label className="mb-2 block text-xs font-semibold uppercase tracking-[0.2em] text-slate-400">
                  Confirm password
                </label>
                <div className="relative">
                  <Lock className="pointer-events-none absolute left-3 top-1/2 h-4 w-4 -translate-y-1/2 text-teal-300/60" />
                  <Input
                    className="pl-10"
                    type="password"
                    placeholder="Repeat new password"
                    value={pw2}
                    onChange={(e) => setPw2(e.target.value)}
                    autoComplete="new-password"
                    required
                  />
                </div>
              </div>
              <Button type="submit" variant="primary" className="w-full py-3 uppercase tracking-[0.2em]" disabled={busy || !recoverySessionEstablished}>
                Save new password
              </Button>
            </form>
          ) : phase === 'email_sent' ? (
            <div className="space-y-6 text-center">
              <div className="mx-auto flex h-14 w-14 items-center justify-center rounded-full border border-teal-400/35 bg-teal-500/10">
                <Mail className="h-7 w-7 text-teal-200" />
              </div>
              <div>
                <h2 className="text-lg font-semibold text-white">Check your email</h2>
                <p className="mt-2 text-sm leading-relaxed text-slate-400">
                  Open the message we sent and follow the link to return here and set a new password.
                </p>
              </div>
              <Button
                type="button"
                variant="outline"
                className="w-full"
                onClick={() => {
                  setPhase('request_email')
                  setMsg(null)
                }}
              >
                Use a different email
              </Button>
            </div>
          ) : (
            <form className="space-y-6" onSubmit={onRequestEmail}>
              <div>
                <label className="mb-4 block text-xs font-semibold uppercase tracking-[0.2em] text-slate-400">
                  Account email
                </label>
                <Input
                  type="email"
                  value={email}
                  name="recovery-email"
                  onChange={(e) => setEmail(e.target.value)}
                  required
                  autoComplete="email"
                />
              </div>
              <Button type="submit" variant="primary" className="w-full py-3" disabled={busy}>
                Send reset link
              </Button>
              <p className="text-center text-[11px] text-slate-500">
                We will email you only if this address is registered.
              </p>
            </form>
          )}
        </GlassCard>

        <p className="mt-10 text-center text-sm">
          <Link to="/login" className="font-semibold text-teal-300/90 hover:underline">
            ← Back to sign in
          </Link>
        </p>
      </div>
    </div>
  )
}
