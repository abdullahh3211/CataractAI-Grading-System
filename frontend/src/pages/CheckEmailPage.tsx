import { Mail } from 'lucide-react'
import { Link, useLocation } from 'react-router-dom'
import { ParallaxStars } from '../components/ParallaxStars'
import { GlassCard } from '../components/ui/GlassCard'

/**
 * Shown after registration: user confirms via the link in the email (no OTP entry in-app).
 */
export default function CheckEmailPage() {
  const location = useLocation()
  const email =
    typeof (location.state as { email?: unknown } | null)?.email === 'string'
      ? String((location.state as { email: string }).email).trim()
      : ''

  const banner =
    typeof (location.state as { banner?: unknown } | null)?.banner === 'string'
      ? String((location.state as { banner: string }).banner).trim()
      : 'Please check your email for verification.'

  return (
    <div className="relative flex min-h-svh flex-col items-center justify-center px-4 py-12 font-sans text-slate-100">
      <ParallaxStars />
      <div className="relative z-10 w-full max-w-md">
        <div className="mb-10 text-center">
          <div className="mx-auto mb-6 flex h-16 w-16 items-center justify-center rounded-full border border-teal-400/35 bg-teal-500/10 shadow-[0_0_48px_rgba(45,212,191,0.22)] ring-4 ring-teal-500/10">
            <Mail className="h-8 w-8 text-teal-200" strokeWidth={1.5} />
          </div>
          <h2 className="mb-3 text-xl font-semibold text-white md:text-2xl">Confirm your email</h2>
          <p className="text-sm leading-relaxed text-slate-400">{banner}</p>
          {email ? (
            <p className="mt-4 rounded-xl border border-white/10 bg-black/30 px-4 py-3 text-sm text-slate-300">
              We sent a message to{' '}
              <span className="font-medium text-teal-200">{email}</span>. Open that email and use the verification link to
              activate your account.
            </p>
          ) : (
            <p className="mt-4 text-sm text-slate-500">
              Use the verification link in the email from your registration. If you need a new message, try registering
              again with the same email.
            </p>
          )}
        </div>

        <GlassCard className="p-8">
          <ul className="space-y-3 text-sm leading-relaxed text-slate-400">
            <li className="flex gap-3">
              <span className="mt-0.5 flex h-6 w-6 shrink-0 items-center justify-center rounded-full bg-teal-500/20 text-xs font-bold text-teal-200">
                1
              </span>
              <span>Open the confirmation email (check spam if needed).</span>
            </li>
            <li className="flex gap-3">
              <span className="mt-0.5 flex h-6 w-6 shrink-0 items-center justify-center rounded-full bg-teal-500/20 text-xs font-bold text-teal-200">
                2
              </span>
              <span>Click the link in the email to verify your address.</span>
            </li>
            <li className="flex gap-3">
              <span className="mt-0.5 flex h-6 w-6 shrink-0 items-center justify-center rounded-full bg-teal-500/20 text-xs font-bold text-teal-200">
                3
              </span>
              <span>Come back and sign in with your email and password.</span>
            </li>
          </ul>
        </GlassCard>

        <div className="mt-10 text-center text-sm">
          <Link to="/login" className="font-semibold text-teal-300/90 hover:underline">
            ← Back to sign in
          </Link>
        </div>

        <p className="mt-12 text-center text-[11px] text-slate-500">© 2024 CataractAI Laboratory</p>
      </div>
    </div>
  )
}
