import {
  Activity,
  Eye,
  History,
  Layers,
  LayoutDashboard,
  LogOut,
  Menu,
  Settings,
  UploadCloud,
  X,
} from 'lucide-react'
import type { Session } from '@supabase/supabase-js'
import { type PropsWithChildren, useEffect, useRef, useState } from 'react'
import { NavLink, Outlet, useNavigate } from 'react-router-dom'
import { cn } from '../../lib/cn'
import {
  authDebug,
  authDebugSessionSummary,
  authDebugUserSnapshot,
} from '../../lib/authDebug'
import { supabase } from '../../lib/supabaseClient'
import { ParallaxStars } from '../ParallaxStars'

const navigation = [
  { to: '/dashboard', icon: LayoutDashboard, label: 'Dashboard' },
  { to: '/upload', icon: UploadCloud, label: 'Upload & Analysis' },
  { to: '/results', icon: Activity, label: 'Analysis Results' },
  { to: '/model-results', icon: Layers, label: 'Model Results' },
  { to: '/history', icon: History, label: 'Patient History' },
  { to: '/settings', icon: Settings, label: 'Settings' },
]

function SidebarLink({
  to,
  icon: Icon,
  label,
  onNavigate,
}: {
  to: string
  icon: typeof LayoutDashboard
  label: string
  onNavigate?: () => void
}) {
  return (
    <NavLink
      to={to}
      onClick={onNavigate}
      className={({ isActive }) =>
        cn(
          'flex items-center gap-3 rounded-xl px-3 py-2.5 text-sm font-medium transition-colors',
          isActive
            ? 'bg-teal-400/15 text-teal-100 ring-1 ring-teal-400/35'
            : 'text-slate-400 hover:bg-white/5 hover:text-slate-100',
        )
      }
    >
      <Icon className="h-4 w-4 shrink-0 opacity-90" />
      <span>{label}</span>
    </NavLink>
  )
}

export function ClinicalShell({ children }: PropsWithChildren) {
  const [open, setOpen] = useState(false)
  const navigate = useNavigate()
  const skipLoginOnSignedOutRef = useRef(false)
  const [booting, setBooting] = useState(true)
  const [session, setSession] = useState<Session | null>(null)

  useEffect(() => {
    let cancelled = false

    void supabase.auth.getSession().then(({ data }) => {
      if (cancelled) return
      const s = data.session ?? null
      const u = s?.user ?? null
      authDebug('ClinicalShell.init.getSession', {
        cancelled,
        raw_has_session: Boolean(s),
        session: authDebugSessionSummary(s),
        user_detail: authDebugUserSnapshot(u),
      })
      if (u && !(typeof u.email_confirmed_at === 'string' && u.email_confirmed_at.length > 0)) {
        const em = typeof u.email === 'string' ? u.email : ''
        authDebug('ClinicalShell.init.unverified→verify-email', {
          email_routing_hint: em,
          confirmation_sent_at: u.confirmation_sent_at,
          email_confirmed_at: u.email_confirmed_at,
        })
        skipLoginOnSignedOutRef.current = true
        setSession(null)
        setBooting(false)
        void supabase.auth.signOut().then(() => {
          navigate('/check-email', { replace: true, state: { email: em } })
        })
        return
      }
      setSession(s)
      setBooting(false)
      if (!s) {
        authDebug('ClinicalShell.redirectDecision', {
          destination: '/login',
          reason: 'init_guard_no_session',
        })
        navigate('/login', { replace: true })
      }
    })

    const { data } = supabase.auth.onAuthStateChange((evt, sess) => {
      const u = sess?.user ?? null
      authDebug('ClinicalShell.onAuthStateChange', {
        event: evt,
        session_summary: authDebugSessionSummary(sess),
        user_snapshot: authDebugUserSnapshot(u),
      })
      if (u && !(typeof u.email_confirmed_at === 'string' && u.email_confirmed_at.length > 0)) {
        const em = typeof u.email === 'string' ? u.email : ''
        authDebug('ClinicalShell.onAuth.unverified→signOut+verify-route', {
          event: evt,
          email_hint: em,
        })
        skipLoginOnSignedOutRef.current = true
        setSession(null)
        void supabase.auth.signOut().then(() => {
          navigate('/check-email', { replace: true, state: { email: em } })
        })
        return
      }
      setSession(sess ?? null)
      if (!sess) {
        if (skipLoginOnSignedOutRef.current) {
          authDebug('ClinicalShell.onAuth.skipLoginRedirect_signedOutIgnored', {})
          skipLoginOnSignedOutRef.current = false
          return
        }
        authDebug('ClinicalShell.redirectDecision', {
          destination: '/login',
          reason: 'onAuth_signed_out',
          event: evt,
        })
        navigate('/login', { replace: true })
      }
    })

    return () => {
      cancelled = true
      data.subscription.unsubscribe()
    }
  }, [navigate])

  const userEmail = session?.user?.email ?? null
  const meta = session?.user?.user_metadata as Record<string, string> | undefined
  const titleName =
    typeof meta?.full_name === 'string' && meta.full_name.trim().length > 0
      ? meta.full_name
      : (userEmail ?? 'Clinician')

  const avatarLetters = (() => {
    const n = titleName.trim()
    if (!n.length) return '••'
    const parts = n.split(/\s+/).filter(Boolean)
    if (parts.length >= 2) return `${parts[0]!.slice(0, 1)}${parts[1]!.slice(0, 1)}`.toUpperCase()
    const em = typeof userEmail === 'string' && userEmail.includes('@') ? userEmail.split('@')[0]! : n
    return em.slice(0, 2).toUpperCase() || '••'
  })()

  async function handleSignOut() {
    await supabase.auth.signOut()
    navigate('/login', { replace: true })
  }

  if (booting || !session) {
    return <div className="min-h-svh bg-[#0d181c]" />
  }

  return (
    <div className="relative min-h-svh bg-[#0d181c] font-sans text-slate-100">
      <ParallaxStars />

      {open ? (
        <button
          type="button"
          aria-label="Close menu"
          className="fixed inset-0 z-30 bg-black/60 lg:hidden"
          onClick={() => setOpen(false)}
        />
      ) : null}

      <aside
        className={cn(
          'fixed inset-y-0 left-0 z-40 flex w-64 flex-col border-r border-white/10 bg-[#0f1f24]/95 backdrop-blur-xl transition-transform lg:translate-x-0',
          open ? 'translate-x-0' : '-translate-x-full lg:translate-x-0',
        )}
      >
        <div className="flex items-center gap-3 border-b border-white/10 px-5 py-5">
          <div className="flex h-10 w-10 items-center justify-center rounded-xl bg-gradient-to-br from-cataract-teal to-teal-900 shadow-lg ring-1 ring-white/10">
            <Eye className="h-6 w-6 text-white" />
          </div>
          <div>
            <div className="text-sm font-semibold tracking-tight">CataractAI</div>
            <div className="text-[10px] font-semibold uppercase tracking-[0.2em] text-slate-400">
              Clinical System
            </div>
          </div>
        </div>

        <nav className="flex flex-1 flex-col gap-1 p-4">
          {navigation.map((item) => (
            <SidebarLink key={item.to} {...item} onNavigate={() => setOpen(false)} />
          ))}
        </nav>

        <div className="border-t border-white/10 p-4">
          <div className="flex items-center gap-3 rounded-xl bg-white/[0.04] px-3 py-2.5 ring-1 ring-white/10">
            <div
              aria-hidden="true"
              className="flex h-10 w-10 shrink-0 items-center justify-center rounded-lg bg-teal-500/20 text-[11px] font-bold uppercase tracking-tight text-teal-100 ring-1 ring-teal-400/35"
            >
              {avatarLetters}
            </div>
            <div className="min-w-0 flex-1">
              <div className="truncate text-sm font-semibold">{titleName}</div>
              <div className="truncate text-xs text-slate-400">{userEmail ?? 'Authenticated session'}</div>
            </div>
          </div>
          <button
            type="button"
            className="mt-3 flex w-full items-center justify-center gap-2 rounded-xl border border-white/10 px-3 py-2 text-xs font-semibold uppercase tracking-wider text-slate-400 transition-colors hover:bg-white/5 hover:text-slate-200"
            onClick={() => void handleSignOut()}
          >
            <LogOut className="h-3.5 w-3.5" /> Sign Out
          </button>
        </div>
      </aside>

      <div className="relative min-h-svh lg:pl-64">
        <header className="sticky top-0 z-20 flex items-center gap-3 border-b border-white/10 bg-[#0d181c]/80 px-4 py-3 backdrop-blur-lg lg:hidden">
          <button
            type="button"
            className="inline-flex rounded-lg border border-white/10 p-2 text-slate-200"
            aria-label="Open menu"
            onClick={() => setOpen(true)}
          >
            <Menu className="h-5 w-5" />
          </button>
          <span className="text-xs font-semibold uppercase tracking-[0.2em] text-slate-400">Clinical System</span>
          <button
            type="button"
            aria-label="Close"
            className="ml-auto inline-flex rounded-lg border border-white/10 p-2 lg:hidden"
            onClick={() => setOpen(false)}
          >
            <X className="h-5 w-5 opacity-70" />
          </button>
        </header>

        <main className="relative p-6 md:p-8">{children ?? <Outlet />}</main>
      </div>
    </div>
  )
}
