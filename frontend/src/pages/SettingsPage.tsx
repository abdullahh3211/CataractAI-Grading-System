import { Bell, Mail, Shield } from 'lucide-react'
import { useEffect, useState } from 'react'
import { PageHeading } from '../components/PageHeading'
import { Button } from '../components/ui/Button'
import { GlassCard } from '../components/ui/GlassCard'
import { supabase } from '../lib/supabaseClient'
import { GENERIC_TRY_AGAIN } from '../lib/userFacingErrors'

const NOTIFY_KEY = 'cataractai-email-notifications'

function recoveryRedirectUrl(): string {
  if (typeof window === 'undefined') return ''
  return `${window.location.origin}/reset-password`
}

export default function SettingsPage() {
  const [emailNotify, setEmailNotify] = useState(false)
  const [accountEmail, setAccountEmail] = useState<string | null>(null)
  const [emailVerified, setEmailVerified] = useState<boolean | null>(null)
  const [resetBusy, setResetBusy] = useState(false)
  const [resetMsg, setResetMsg] = useState<string | null>(null)
  const [securityMsg, setSecurityMsg] = useState<string | null>(null)

  /** From Supabase MFA APIs only; no guessing. */
  const [mfaStatusLabel, setMfaStatusLabel] = useState<string>('Not enabled')
  /** currentLevel from getAuthenticatorAssuranceLevel — only aal1 / aal2 shown when returned. */
  const [assuranceDisplay, setAssuranceDisplay] = useState<string>('—')

  useEffect(() => {
    try {
      setEmailNotify(window.localStorage.getItem(NOTIFY_KEY) === '1')
    } catch {
      setEmailNotify(false)
    }

    void supabase.auth.getSession().then(({ data: { session } }) => {
      const u = session?.user
      if (u?.email) setAccountEmail(u.email)
      setEmailVerified(
        typeof u?.email_confirmed_at === 'string' && u.email_confirmed_at.length > 0 ? true : false,
      )
    })

    void supabase.auth.mfa.getAuthenticatorAssuranceLevel().then(({ data, error }) => {
      if (error || data?.currentLevel == null) {
        setAssuranceDisplay('—')
        return
      }
      const level = data.currentLevel
      setAssuranceDisplay(level === 'aal1' || level === 'aal2' ? level : '—')
    })

    void supabase.auth.mfa.listFactors().then(({ data, error }) => {
      if (error || !data) {
        setMfaStatusLabel('Not enabled')
        return
      }
      const totpCount = data.totp?.filter((f) => f.status === 'verified').length ?? 0
      setMfaStatusLabel(totpCount > 0 ? 'Enabled' : 'Not enabled')
    })
  }, [])

  function onToggleNotify(checked: boolean) {
    setEmailNotify(checked)
    try {
      window.localStorage.setItem(NOTIFY_KEY, checked ? '1' : '0')
    } catch {
      /* ignore */
    }
  }

  async function sendSelfPasswordReset() {
    const email = accountEmail?.trim()
    if (!email) {
      setSecurityMsg('Sign in to use this option.')
      return
    }
    setResetBusy(true)
    setResetMsg(null)
    setSecurityMsg(null)
    try {
      const redirectTo = recoveryRedirectUrl()
      const { error } = await supabase.auth.resetPasswordForEmail(email, {
        redirectTo: redirectTo || undefined,
      })
      if (error) throw error
      setResetMsg('If your account matches this email, you will receive a password reset link.')
    } catch {
      setResetMsg(GENERIC_TRY_AGAIN)
    } finally {
      setResetBusy(false)
    }
  }

  return (
    <div className="mx-auto max-w-2xl space-y-8">
      <PageHeading kicker="Account" title="Settings" />
      <p className="-mt-6 mb-8 text-sm text-slate-400">Preferences and account security.</p>

      <GlassCard className="p-6 md:p-8">
        <div className="mb-4 flex items-center gap-3">
          <div className="flex h-10 w-10 items-center justify-center rounded-xl bg-teal-500/15 ring-1 ring-teal-400/25">
            <Mail className="h-5 w-5 text-teal-200" />
          </div>
          <div>
            <h2 className="text-lg font-semibold text-white">Account security</h2>
            <p className="text-xs text-slate-400">Email status and password recovery.</p>
          </div>
        </div>

        {securityMsg ? (
          <p className="mb-4 rounded-xl border border-white/10 bg-black/35 px-3 py-2 text-xs text-slate-200">
            {securityMsg}
          </p>
        ) : null}

        <div className="space-y-4 rounded-xl border border-white/10 bg-black/25 px-4 py-4">
          <div className="flex flex-wrap items-center justify-between gap-3">
            <div>
              <p className="text-[11px] font-bold uppercase tracking-wider text-slate-500">Email</p>
              <p className="mt-1 text-sm font-medium text-slate-100">{accountEmail ?? '—'}</p>
            </div>
            <span
              className={`rounded-full px-3 py-1 text-[10px] font-bold uppercase tracking-wider ${
                emailVerified
                  ? 'border border-teal-400/40 bg-teal-500/15 text-teal-100'
                  : 'border border-amber-400/35 bg-amber-950/40 text-amber-100'
              }`}
            >
              {emailVerified === null ? '…' : emailVerified ? 'Verified' : 'Pending'}
            </span>
          </div>
          <div className="border-t border-white/10 pt-4">
            <p className="text-[11px] font-bold uppercase tracking-wider text-slate-500">Password</p>
            <p className="mt-1 text-xs text-slate-400">Receive a secure link to choose a new password.</p>
            <Button
              type="button"
              variant="outline"
              className="mt-3 w-full sm:w-auto"
              disabled={resetBusy || !accountEmail}
              onClick={() => void sendSelfPasswordReset()}
            >
              {resetBusy ? 'Sending…' : 'Send password reset email'}
            </Button>
            {resetMsg ? (
              <p className="mt-3 text-xs text-slate-300">{resetMsg}</p>
            ) : null}
          </div>
        </div>
      </GlassCard>

      <GlassCard className="p-6 md:p-8">
        <div className="mb-4 flex items-center gap-3">
          <div className="flex h-10 w-10 items-center justify-center rounded-xl bg-teal-500/15 ring-1 ring-teal-400/25">
            <Bell className="h-5 w-5 text-teal-200" />
          </div>
          <div>
            <h2 className="text-lg font-semibold text-white">Email notifications</h2>
            <p className="text-xs text-slate-400">Stored on this device only.</p>
          </div>
        </div>
        <label className="flex cursor-pointer items-center gap-3 rounded-xl border border-white/10 bg-black/25 px-4 py-3">
          <input
            type="checkbox"
            className="rounded border-white/20 bg-black/40 text-cataract-teal focus:ring-cataract-teal/40"
            checked={emailNotify}
            onChange={(e) => onToggleNotify(e.target.checked)}
          />
          <span className="text-sm text-slate-200">Send me product and case-status email updates when available</span>
        </label>
      </GlassCard>

      <GlassCard className="p-6 md:p-8">
        <div className="mb-4 flex items-center gap-3">
          <div className="flex h-10 w-10 items-center justify-center rounded-xl bg-teal-500/15 ring-1 ring-teal-400/25">
            <Shield className="h-5 w-5 text-teal-200" />
          </div>
          <div>
            <h2 className="text-lg font-semibold text-white">Two-factor authentication</h2>
            <p className="text-xs text-slate-400">Current status for your signed-in account.</p>
          </div>
        </div>

        <div className="space-y-4 rounded-xl border border-white/10 bg-black/25 px-4 py-4">
          <div>
            <p className="text-[11px] font-bold uppercase tracking-wider text-slate-500">MFA status</p>
            <p className="mt-1 text-sm font-medium text-slate-100">{mfaStatusLabel}</p>
          </div>
          <div className="border-t border-white/10 pt-4">
            <p className="text-[11px] font-bold uppercase tracking-wider text-slate-500">
              Sign-in assurance level
            </p>
            <p className="mt-1 font-mono text-sm text-teal-200">{assuranceDisplay}</p>
          </div>
          <p className="border-t border-white/10 pt-4 text-xs leading-relaxed text-slate-500">
            Multi-factor authentication is managed at the account level. Full enrollment and configuration will be
            available in a future update.
          </p>
        </div>
      </GlassCard>
    </div>
  )
}
