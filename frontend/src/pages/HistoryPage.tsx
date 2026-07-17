import { BarChart3, Download, Gauge, Layers, TrendingUp } from 'lucide-react'
import { useEffect, useMemo, useState } from 'react'
import { Link } from 'react-router-dom'
import { GlassCard } from '../components/ui/GlassCard'
import { PageHeading } from '../components/PageHeading'
import { SeverityBadge } from '../components/ui/SeverityBadge'
import { Button } from '../components/ui/Button'
import {
  getPredictionHistory,
  UnauthorizedError,
  type PredictionHistoryItem,
} from '../lib/backendApi'
import { historyClassId, historyClassLabel, historyClassName, historyExplanation } from '../lib/clinicalHistory'
import { severityFromLabel } from '../lib/predictionLabel'
import { supabase } from '../lib/supabaseClient'

type SeverityFilter = 'all' | 'normal' | 'mild' | 'moderate' | 'severe'

function predictionId(it: PredictionHistoryItem): string {
  const v = it.id
  return typeof v === 'string' && v.length ? v : '—'
}

function formatDate(raw: unknown): string {
  if (typeof raw !== 'string' || !raw.length) return '—'
  const t = Date.parse(raw)
  return Number.isFinite(t) ? new Date(t).toLocaleString() : '—'
}

function parseConfidence(raw: unknown): number | null {
  if (typeof raw === 'number' && Number.isFinite(raw)) return raw
  if (typeof raw === 'string' && raw.length > 0) {
    const n = Number(raw)
    return Number.isFinite(n) ? n : null
  }
  return null
}

function averageConfidencePct(items: PredictionHistoryItem[]): string {
  const vals = items.map((it) => parseConfidence(it.confidence)).filter((x): x is number => x !== null)
  if (!vals.length) return '—'
  const ratioScale = vals.every((c) => c >= 0 && c <= 1)
  const mean = vals.reduce((a, b) => a + b, 0) / vals.length
  const pct = ratioScale ? mean * 100 : mean
  return `${pct.toFixed(1)}%`
}

function labelMatchesSeverityFilter(it: PredictionHistoryItem, f: SeverityFilter): boolean {
  if (f === 'all') return true
  const lbl = historyClassName(it)
  const l = typeof lbl === 'string' ? lbl.toLowerCase() : ''
  const c = historyClassId(it)
  
  if (f === 'severe') return l.includes('severe') || c === 3
  if (f === 'moderate') return l.includes('moderate') || c === 2
  if (f === 'mild') return l.includes('mild') || c === 1
  if (f === 'normal') return l.includes('normal') || l.includes('none') || l.includes('no ') || c === 0
  
  return false
}

function truncatePlain(s: string, n: number): string {
  const t = s.trim()
  if (t.length <= n) return t
  return `${t.slice(0, n)}…`
}

function exportHistoryCsv(rows: PredictionHistoryItem[]) {
  const headers = ['Date', 'Record ID', 'Class label', 'Confidence', 'Explanation (short)']
  const lines = [
    headers.join(','),
    ...rows.map((r) => {
      const conf = parseConfidence(r.confidence)
      const confStr = conf === null ? '' : String(conf)
      const explain = truncatePlain(historyExplanation(r), 120)
      const cells = [
        formatDate(r.created_at),
        predictionId(r),
        historyClassLabel(r),
        confStr,
        explain,
      ].map((c) => {
        const s = String(c ?? '').replace(/"/g, '""')
        return `"${s}"`
      })
      return cells.join(',')
    }),
  ]
  const blob = new Blob([lines.join('\n')], { type: 'text/csv;charset=utf-8;' })
  const url = URL.createObjectURL(blob)
  const a = document.createElement('a')
  a.href = url
  a.download = `prediction-history-${new Date().toISOString().slice(0, 10)}.csv`
  a.rel = 'noopener'
  a.click()
  URL.revokeObjectURL(url)
}

export default function HistoryPage() {
  const [loading, setLoading] = useState(true)
  const [items, setItems] = useState<PredictionHistoryItem[]>([])
  const [severityFilter, setSeverityFilter] = useState<SeverityFilter>('all')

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
        const { items: rows } = await getPredictionHistory(token, userId)
        if (!cancelled) setItems(rows)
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

  const filtered = useMemo(() => {
    return items.filter((it) => labelMatchesSeverityFilter(it, severityFilter))
  }, [items, severityFilter])

  const total = loading ? null : items.length
  const severeCount =
    loading
      ? null
      : items.filter((it) => {
          const lbl = historyClassName(it)
          const l = typeof lbl === 'string' ? lbl.toLowerCase() : ''
          const c = historyClassId(it)
          return l.includes('severe') || c === 3
        }).length

  const scansLabel = loading ? '…' : total === null ? '—' : String(total)
  const severeLabel = loading || severeCount === null ? '…' : String(severeCount)
  const confLabel = loading ? '…' : averageConfidencePct(items)

  const footer =
    loading
      ? 'Loading…'
      : filtered.length === 0
        ? 'No matching entries'
        : `Showing ${filtered.length} of ${items.length}`

  const filterLabels: { id: SeverityFilter; label: string }[] = [
    { id: 'all', label: 'All' },
    { id: 'normal', label: 'Normal' },
    { id: 'mild', label: 'Mild' },
    { id: 'moderate', label: 'Moderate' },
    { id: 'severe', label: 'Severe' },
  ]

  return (
    <div>
      <PageHeading title="CataractAI | Patient History" />

      <div className="mb-8 grid gap-4 sm:grid-cols-3">
        {[
          { label: 'Total Scans', value: scansLabel, icon: TrendingUp },
          { label: 'Severe Cases', value: severeLabel, icon: Gauge },
          { label: 'Avg AI Confidence', value: confLabel, icon: BarChart3 },
        ].map((s) => (
          <GlassCard key={s.label} className="p-5">
            <div className="flex items-center justify-between">
              <p className="text-[11px] font-bold uppercase tracking-[0.25em] text-slate-500">{s.label}</p>
              <s.icon className="h-4 w-4 text-teal-400/40" />
            </div>
            <p className="mt-3 text-3xl font-semibold text-white">{s.value}</p>
          </GlassCard>
        ))}
      </div>

      <GlassCard className="p-6">
        <div className="mb-6 flex flex-col gap-4 lg:flex-row lg:items-center lg:justify-between">
          <div className="flex flex-wrap gap-2">
            {filterLabels.map(({ id, label }) => (
              <Button
                key={id}
                type="button"
                variant={severityFilter === id ? 'primary' : 'outline'}
                className="h-9 px-4 text-[10px] font-bold uppercase tracking-wider"
                onClick={() => setSeverityFilter(id)}
              >
                {label}
              </Button>
            ))}
          </div>
          <Button
            type="button"
            variant="outline"
            className="gap-2 text-[11px] font-bold uppercase"
            disabled={loading || filtered.length === 0}
            onClick={() => exportHistoryCsv(filtered)}
          >
            <Download className="h-4 w-4" /> Export CSV
          </Button>
        </div>

        <div className="overflow-x-auto">
          <table className="w-full min-w-[900px] border-separate border-spacing-0 text-left text-sm">
            <thead>
              <tr className="text-[10px] font-bold uppercase tracking-[0.3em] text-slate-500">
                <th className="border-b border-white/10 pb-4 pr-4">Date</th>
                <th className="border-b border-white/10 pb-4 pr-4">Record ID</th>
                <th className="border-b border-white/10 pb-4 pr-4">Preview</th>
                <th className="border-b border-white/10 pb-4 pr-4">Clinical class</th>
                <th className="border-b border-white/10 pb-4 pr-4">Confidence</th>
                <th className="border-b border-white/10 pb-4 pr-4">Visualization</th>
                <th className="border-b border-white/10 pb-4">Explanation</th>
              </tr>
            </thead>
            <tbody>
              {loading ? (
                <tr>
                  <td className="border-b border-white/5 py-4 pr-4 text-slate-400" colSpan={7}>
                    Loading history…
                  </td>
                </tr>
              ) : filtered.length === 0 ? (
                <tr>
                  <td className="border-b border-white/5 py-4 pr-4 text-slate-400" colSpan={7}>
                    {items.length === 0 ? 'No predictions in history yet.' : 'No rows match this filter.'}
                  </td>
                </tr>
              ) : (
                filtered.map((r) => {
                  const lbl = historyClassLabel(r)
                  const nm = historyClassName(r)
                  const sev = nm !== '—' ? severityFromLabel(nm) : 'moderate'
                  const badgeLbl = nm !== '—' ? nm.toUpperCase() : '—'
                  const img = typeof r.image_url === 'string' && r.image_url.startsWith('http') ? r.image_url : null
                  const expl = truncatePlain(historyExplanation(r), 140)
                  const pid = predictionId(r)
                  return (
                    <tr key={pid}>
                      <td className="border-b border-white/5 py-4 pr-4 font-mono text-slate-400">
                        {formatDate(r.created_at)}
                      </td>
                      <td className="border-b border-white/5 py-4 pr-4 font-mono text-teal-200">{pid}</td>
                      <td className="border-b border-white/5 py-4 pr-4">
                        {img ? (
                          <img src={img} alt="" className="h-14 w-20 rounded-lg border border-white/10 object-cover" />
                        ) : (
                          <div className="h-14 w-20 rounded-lg border border-white/10 bg-black/50" title="No image URL" />
                        )}
                      </td>
                      <td className="border-b border-white/5 py-4 pr-4">
                        <div className="max-w-[220px]">
                          <p className="text-xs font-medium text-slate-200">{lbl}</p>
                          <div className="mt-1">
                            <SeverityBadge level={sev} label={badgeLbl} />
                          </div>
                        </div>
                      </td>
                      <td className="border-b border-white/5 py-4 pr-4 font-mono text-slate-300">
                        {(() => {
                          const c = parseConfidence(r.confidence)
                          if (c === null) return '—'
                          return c >= 0 && c <= 1 ? `${(c * 100).toFixed(1)}%` : `${c.toFixed(1)}%`
                        })()}
                      </td>
                      <td className="border-b border-white/5 py-4 pr-4 align-middle">
                        {pid !== '—' ? (
                          <Link
                            to={`/model-results?prediction=${encodeURIComponent(pid)}`}
                            className="inline-flex items-center gap-1.5 text-[11px] font-semibold uppercase tracking-wider text-teal-300 hover:text-teal-200"
                          >
                            <Layers className="h-3.5 w-3.5" />
                            Dashboard
                          </Link>
                        ) : (
                          <span className="text-[11px] text-slate-600">—</span>
                        )}
                      </td>
                      <td className="border-b border-white/5 py-4 text-xs leading-relaxed text-slate-400">
                        {expl || '—'}
                      </td>
                    </tr>
                  )
                })
              )}
            </tbody>
          </table>
        </div>

        <p className="mt-6 text-center text-xs text-slate-500">{footer}</p>
      </GlassCard>
    </div>
  )
}
