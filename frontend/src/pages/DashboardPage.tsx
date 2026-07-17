import { ArrowUpRight, Layers, Plus } from 'lucide-react'
import { Link } from 'react-router-dom'
import { useEffect, useState } from 'react'
import { GlassCard } from '../components/ui/GlassCard'
import { PageHeading } from '../components/PageHeading'
import { SeverityBadge } from '../components/ui/SeverityBadge'
import {
  getPredictionHistory,
  UnauthorizedError,
  type PredictionHistoryItem,
} from '../lib/backendApi'
import { severityFromLabel } from '../lib/predictionLabel'
import { supabase } from '../lib/supabaseClient'
import { historyClassId, historyClassLabel } from '../lib/clinicalHistory'

function str(it: PredictionHistoryItem, key: string): string | undefined {
  const v = it[key]
  return typeof v === 'string' && v.length > 0 ? v : undefined
}

function predictionDisplayId(it: PredictionHistoryItem): string {
  return str(it, 'id') ?? '—'
}

function predictionDisplayLabel(it: PredictionHistoryItem): string {
  return historyClassLabel(it) ?? '—'
}

function relativeOrAbsolute(isoRaw: unknown): string {
  if (typeof isoRaw !== 'string' || !isoRaw) return '—'


  const t = Date.parse(isoRaw)
  if (!Number.isFinite(t)) return '—'


  const diffSec = Math.round((t - Date.now()) / 1000)


  const rtf = new Intl.RelativeTimeFormat(undefined, { numeric: 'auto' })

  const absCut = Math.abs(diffSec)


  if (absCut < 60) return rtf.format(Math.round(diffSec), 'second')
  if (absCut < 3600) return rtf.format(Math.round(diffSec / 60), 'minute')


  if (absCut < 86400) return rtf.format(Math.round(diffSec / 3600), 'hour')
  if (absCut < 86400 * 7) return rtf.format(Math.round(diffSec / 86400), 'day')


  return new Date(t).toLocaleString()
}

export default function DashboardPage() {
  const [loading, setLoading] = useState(true)
  const [items, setItems] = useState<PredictionHistoryItem[]>([])

  useEffect(() => {
    let cancelled = false

    const fetchData = async () => {
      try {
        const { data } = await supabase.auth.getSession()
        const token = data.session?.access_token
        const userId = data.session?.user?.id
        if (!token || !userId) {
          setItems([])
          return
        }
        const { items: next } = await getPredictionHistory(token, userId)
        if (!cancelled) setItems(next)
      } catch (e) {
        if (e instanceof UnauthorizedError) await supabase.auth.signOut()
        if (!cancelled) setItems([])
      } finally {
        if (!cancelled) setLoading(false)
      }
    }

    void fetchData()

    const onVisibilityChange = () => {
      if (document.visibilityState === 'visible') {
        void fetchData()
      }
    }
    document.addEventListener('visibilitychange', onVisibilityChange)

    return () => {
      cancelled = true
      document.removeEventListener('visibilitychange', onVisibilityChange)
    }
  }, [])

  const total = loading ? null : items.length


  const criticalCount =
    loading
      ? null
      : items.filter((it) => {
          const lblStr = predictionDisplayLabel(it)
          const lbl = typeof lblStr === 'string' ? lblStr.toLowerCase() : ''
          const c = historyClassId(it)
          return lbl.includes('severe') || c === 3
        }).length



  const kpiSpecs = [
    {
      label: 'Total Cases',
      value: loading ? '…' : String(total ?? 0),
      hint: '',
      tone: 'text-teal-200' as const,
    },
    {
      label: 'Critical Findings',
      value: loading ? '…' : String(criticalCount ?? 0),
      hint: 'Severe classifications in your history',
      tone: 'text-red-200' as const,
    },
  ]

  const recent = items.slice(0, 4)


  const tableRows = recent.slice(0, 4)

  return (
    <div>


      <PageHeading kicker="Clinical overview" title="Clinical Dashboard" />

      <div className="mb-8 grid gap-4 sm:grid-cols-2">

        {kpiSpecs.map((s) => (

          <GlassCard key={s.label} className="p-5">
            <p className="text-[11px] font-bold uppercase tracking-[0.25em] text-slate-500">{s.label}</p>
            <p className={`mt-3 text-3xl font-semibold tracking-tight text-white ${s.tone}`}>{s.value}</p>
            {s.hint ? <p className="mt-2 text-xs text-slate-400">{s.hint}</p> : null}
          </GlassCard>


        ))}
      </div>



      <div className="grid gap-6 xl:grid-cols-3">

        <GlassCard className="p-6 xl:col-span-2">
          <div className="mb-6 flex items-center justify-between gap-4">

            <h3 className="text-lg font-semibold text-white">Recent Patient Cases</h3>


            <Link
              to="/upload"
              className="inline-flex items-center gap-1 text-xs font-semibold uppercase tracking-wider text-teal-300 hover:underline"
            >
              New case <ArrowUpRight className="h-3.5 w-3.5" />
            </Link>
          </div>
          <div className="space-y-3">
            {loading ? (
              <p className="text-sm text-slate-400">Loading recent cases…</p>
            ) : recent.length === 0 ? (
              <p className="text-sm text-slate-400">No predictions yet.</p>
            ) : (
              recent.map((c) => {
                const lbl = predictionDisplayLabel(c)
                const subTs = relativeOrAbsolute(c.created_at)
                const badgeTone = lbl === '—' ? 'text-slate-500' : 'text-teal-300'

                return (
                  <div
                    key={predictionDisplayId(c)}
                    className="flex flex-wrap items-center justify-between gap-4 rounded-2xl border border-white/10 bg-black/20 px-4 py-3 ring-1 ring-white/5"


                  >
                    <div className="flex items-center gap-3">
                      <div className="flex h-11 w-11 items-center justify-center rounded-xl bg-gradient-to-br from-teal-600/40 to-slate-900 text-sm font-bold text-teal-100">
                        {lbl !== '—' ? lbl.slice(0, 2).toUpperCase() : '—'}
                      </div>
                      <div>
                        <div className="font-semibold text-slate-100">—</div>
                        <div className="text-xs text-slate-500">ID: {predictionDisplayId(c)} • —</div>
                      </div>
                    </div>
                    <div className="text-right">

                      <div className={`text-xs font-bold uppercase tracking-wider ${badgeTone}`}>
                        Analyzed


                      </div>
                      <div className="text-[11px] text-slate-500">{subTs}</div>
                    </div>
                  </div>
                )
              })

            )}
          </div>



          <div className="mt-8 overflow-x-auto">
            <table className="w-full min-w-[520px] border-separate border-spacing-0 text-left text-sm">
              <thead>
                <tr className="text-[10px] font-bold uppercase tracking-[0.25em] text-slate-500">
                  <th className="pb-3 pr-4">Patient Details</th>


                  <th className="pb-3 pr-4">Status</th>
                  <th className="pb-3 pr-4">Severity</th>


                  <th className="pb-3">Actions</th>


                </tr>


              </thead>
              <tbody className="text-slate-200">
                {!loading && tableRows.length === 0 ? (
                  <tr className="border-t border-white/5">
                    <td className="py-3 pr-4 text-slate-400" colSpan={4}>


                      No cases to display.


                    </td>



                  </tr>


                ) : null}
                {(loading ? [0, 1, 2, 3]
                  : tableRows).map((row, i) => {
                  if (loading) {
                    return (
                      <tr key={`sk-${i}`} className="border-t border-white/5">

                        <td className="py-3 pr-4 text-slate-400">…</td>
                        <td className="py-3 pr-4 text-xs text-slate-400">…</td>
                        <td className="py-3 pr-4">

                          <SeverityBadge level="normal" label="—" />
                        </td>
                        <td className="py-3">


                          <span className="text-xs font-semibold text-slate-500">—</span>
                        </td>
                      </tr>
                    )


                  }



                  const it = row as PredictionHistoryItem



                  const lbl = predictionDisplayLabel(it)
                  const rowSev = lbl !== '—' ? severityFromLabel(lbl) : 'moderate'
                  const rowPid = predictionDisplayId(it)
                  const badgeLbl = lbl !== '—' ? lbl.toUpperCase() : '—'


                  return (
                    <tr key={rowPid} className="border-t border-white/5">

                      <td className="py-3 pr-4 text-slate-400">{rowPid}</td>
                      <td className="py-3 pr-4 text-xs text-slate-400">Analyzed</td>
                      <td className="py-3 pr-4">
                        <SeverityBadge level={rowSev} label={badgeLbl} />
                      </td>
                      <td className="py-3">

                        <div className="flex flex-wrap gap-3">
                          {rowPid !== '—' ? (
                            <Link
                              to={`/model-results?prediction=${encodeURIComponent(rowPid)}`}
                              className="inline-flex items-center gap-1 text-xs font-semibold text-teal-300 hover:underline"
                            >
                              <Layers className="h-3.5 w-3.5" />
                              Model dashboard
                            </Link>
                          ) : null}
                          <Link to="/history" className="text-xs font-semibold text-slate-300 hover:underline">

                            History

                          </Link>
                        </div>
                      </td>
                    </tr>
                  )


                })}
              </tbody>
            </table>
          </div>
        </GlassCard>



        <div className="space-y-6">
          <GlassCard className="p-6">

            <h3 className="mb-5 text-lg font-semibold text-white">Quick Actions</h3>



            <div className="grid gap-3">


              <Link
                to="/upload"


                className="flex items-center justify-between rounded-xl border border-white/10 bg-gradient-to-r from-teal-600/25 to-transparent px-4 py-3 text-sm font-semibold text-white ring-1 ring-teal-400/20 transition hover:from-teal-500/30"
              >
                <span className="flex items-center gap-2">


                  <Plus className="h-4 w-4" /> Create New Case
                </span>
                <ArrowUpRight className="h-4 w-4 text-teal-200" />
              </Link>
              <Link
                to="/history"
                className="flex items-center justify-between rounded-xl border border-white/10 bg-black/25 px-4 py-3 text-sm font-semibold text-slate-100 transition hover:border-teal-400/25"
              >
                <span>Patient History</span>
                <ArrowUpRight className="h-4 w-4 text-slate-400" />
              </Link>
            </div>
          </GlassCard>



          <GlassCard className="p-6">


            <h3 className="mb-5 text-lg font-semibold text-white">Recent Activity</h3>



            <ul className="space-y-5 text-sm">
              {loading ? (
                <li className="text-slate-400">Loading activity…</li>
              ) : recent.length === 0 ? (
                <li className="text-slate-400">No recent activity.</li>
              ) : (
                recent.map((c) => {
                  const lbl = predictionDisplayLabel(c)
                  return (
                    <li
                      key={predictionDisplayId(c)}
                      className="border-b border-white/5 pb-4 last:border-0 last:pb-0"
                    >
                      <div className="font-semibold text-slate-100">Prediction recorded</div>
                      <p className="mt-1 text-xs leading-relaxed text-slate-400">
                        {predictionDisplayId(c)}
                        {lbl !== '—' ? ` • ${lbl}` : ''}.
                      </p>
                      <p className="mt-2 text-[11px] font-medium uppercase tracking-wider text-slate-500">
                        {relativeOrAbsolute(c.created_at)}
                      </p>
                    </li>
                  )
                })
              )}
            </ul>



          </GlassCard>



        </div>



      </div>



    </div>



  )


}
