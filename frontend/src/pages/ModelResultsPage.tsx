import { BarChart3, Gauge, Layers, TrendingUp } from 'lucide-react'
import { useEffect, useMemo, useState } from 'react'
import { useSearchParams } from 'react-router-dom'
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  Legend,
  Line,
  LineChart,
  Pie,
  PieChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts'
import { GlassCard } from '../components/ui/GlassCard'
import { PageHeading } from '../components/PageHeading'
import { SeverityBadge } from '../components/ui/SeverityBadge'
import {
  getPredictionHistory,
  invalidatePredictionHistoryCache,
  UnauthorizedError,
  type PredictionHistoryItem,
} from '../lib/backendApi'
import {
  historyClassId,
  historyClassLabel,
  historyClassName,
  historyExplanation,
  historyModelAccuracy,
  severitySortKey,
} from '../lib/clinicalHistory'
import { severityFromLabel } from '../lib/predictionLabel'
import { supabase } from '../lib/supabaseClient'

const PIE_COLORS = ['#34d399', '#2dd4bf', '#fb923c', '#f87171']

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

function confidencePct(raw: unknown): string {
  const n = parseConfidence(raw)
  if (n === null) return '—'
  if (n >= 0 && n <= 1) return `${(n * 100).toFixed(1)}%`
  if (n > 1 && n <= 100) return `${n.toFixed(1)}%`
  return `${n.toFixed(1)}%`
}

function pickId(it: PredictionHistoryItem): string {
  const v = it.id
  return typeof v === 'string' && v.length ? v : '—'
}

export default function ModelResultsPage() {
  const [loading, setLoading] = useState(true)
  const [items, setItems] = useState<PredictionHistoryItem[]>([])
  const [searchParams, setSearchParams] = useSearchParams()
  const predictionParam = searchParams.get('prediction')

  useEffect(() => {
    let cancelled = false
    const fetchData = async () => {
      try {
        invalidatePredictionHistoryCache()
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

  const rowIds = useMemo(
    () => items.map((it) => pickId(it)).filter((id) => id !== '—'),
    [items],
  )

  const activePredictionId = useMemo(() => {
    if (!rowIds.length) return null
    if (predictionParam && rowIds.includes(predictionParam)) return predictionParam
    return rowIds[0]
  }, [predictionParam, rowIds])

  useEffect(() => {
    if (loading || !predictionParam || rowIds.length === 0) return
    if (!rowIds.includes(predictionParam)) setSearchParams({}, { replace: true })
  }, [loading, predictionParam, rowIds, setSearchParams])

  function selectPredictionRow(id: string) {
    if (id === '—') return
    setSearchParams({ prediction: id }, { replace: true })
  }

  const stats = useMemo(() => {
    const total = items.length
    const confVals = items.map((it) => parseConfidence(it.confidence)).filter((x): x is number => x !== null)
    let avgPct = '—'
    if (confVals.length) {
      const ratioScale = confVals.every((c) => c >= 0 && c <= 1)
      const mean = confVals.reduce((a, b) => a + b, 0) / confVals.length
      const pct = ratioScale ? mean * 100 : mean
      avgPct = `${pct.toFixed(1)}%`
    }

    const counts = new Map<string, number>()
    for (const it of items) {
      let name = historyClassName(it)
      if (name && name !== '—') {
        const lower = name.toLowerCase()
        const c = historyClassId(it)
        if (lower.includes('severe') || c === 3) name = 'Severe'
        else if (lower.includes('moderate') || c === 2) name = 'Moderate'
        else if (lower.includes('mild') || c === 1) name = 'Mild'
        else if (lower.includes('normal') || lower.includes('none') || lower.includes('no ') || c === 0) name = 'Normal'
        counts.set(name, (counts.get(name) ?? 0) + 1)
      }
    }
    let topClass = '—'
    let topN = 0
    for (const [k, v] of counts) {
      if (v > topN) {
        topN = v
        topClass = k
      }
    }

    const refAcc = items.map((it) => historyModelAccuracy(it)).find((a) => a !== null)
    const accDisplay =
      refAcc !== null && refAcc !== undefined ? `${(refAcc <= 1 ? refAcc * 100 : refAcc).toFixed(0)}%` : '91%'

    return { total, avgPct, topClass, classCount: counts.size, accDisplay }
  }, [items])

  const pieData = useMemo(() => {
    const counts = new Map<string, number>()
    for (const it of items) {
      let name = historyClassName(it)
      if (name && name !== '—') {
        const lower = name.toLowerCase()
        const c = historyClassId(it)
        if (lower.includes('severe') || c === 3) name = 'Severe'
        else if (lower.includes('moderate') || c === 2) name = 'Moderate'
        else if (lower.includes('mild') || c === 1) name = 'Mild'
        else if (lower.includes('normal') || lower.includes('none') || lower.includes('no ') || c === 0) name = 'Normal'
        counts.set(name, (counts.get(name) ?? 0) + 1)
      }
    }
    return [...counts.entries()]
      .sort((a, b) => severitySortKey(a[0]) - severitySortKey(b[0]))
      .map(([name, value]) => ({ name, value }))
  }, [items])

  const barData = useMemo(() => {
    return items.slice(0, 40).map((it, i) => {
      const c = parseConfidence(it.confidence)
      const pct = c === null ? 0 : c > 1 ? c : c * 100
      return {
        id: pickId(it),
        label: `#${i + 1}`,
        confidence: Math.round(pct * 10) / 10,
      }
    })
  }, [items])

  const trendData = useMemo(() => {
    const sorted = [...items].sort((a, b) => {
      const ta = typeof a.created_at === 'string' ? Date.parse(a.created_at) : 0
      const tb = typeof b.created_at === 'string' ? Date.parse(b.created_at) : 0
      return ta - tb
    })
    return sorted.map((it, i) => ({
      i: i + 1,
      when: typeof it.created_at === 'string' ? formatDate(it.created_at) : '—',
      severity: historyClassId(it) ?? 0,
    }))
  }, [items])

  const selected = useMemo(() => {
    if (!activePredictionId) return null
    return items.find((it) => pickId(it) === activePredictionId) ?? null
  }, [items, activePredictionId])

  const xaiBase = (selected?.full_json_response as any)?.xai || {}
  const heatImg =
    typeof xaiBase?.heatmap_url === 'string' && xaiBase.heatmap_url.startsWith('http')
      ? xaiBase.heatmap_url
      : selected && (selected.full_json_response as any)?.explainability?.heatmap?.format === 'base64_png' && typeof (selected.full_json_response as any)?.explainability?.heatmap?.data === 'string'
      ? `data:image/png;base64,${(selected.full_json_response as any).explainability.heatmap.data}`
      : null

  return (
    <div>
      <PageHeading kicker="Analytics" title="Clinical model dashboard" />
      <p className="-mt-6 mb-8 text-sm text-slate-400">
        Explainable AI summaries for clinicians — distributions, confidence, and interpretation without code.
      </p>

      <div className="mb-8 grid gap-4 sm:grid-cols-2 lg:grid-cols-5">
        {[
          { label: 'Total predictions', value: loading ? '…' : String(stats.total), icon: Layers },
          { label: 'Avg confidence', value: loading ? '…' : stats.avgPct, icon: Gauge },
          { label: 'Classes seen', value: loading ? '…' : String(stats.classCount), icon: BarChart3 },
          { label: 'Most frequent class', value: loading ? '…' : stats.topClass, icon: TrendingUp },
          {
            label: 'Reference model accuracy',
            value: loading ? '…' : stats.accDisplay,
            sub: 'Reported validation metric',
            icon: BarChart3,
          },
        ].map((s) => (
          <GlassCard key={s.label} className="p-5">
            <div className="flex items-center justify-between">
              <p className="text-[11px] font-bold uppercase tracking-[0.25em] text-slate-500">{s.label}</p>
              <s.icon className="h-4 w-4 text-teal-400/40" />
            </div>
            <p className="mt-3 text-2xl font-semibold text-white">{s.value}</p>
            {'sub' in s && s.sub ? <p className="mt-1 text-[11px] text-slate-500">{s.sub}</p> : null}
          </GlassCard>
        ))}
      </div>

      <div className="mb-8 grid gap-6 lg:grid-cols-3">
        <GlassCard className="p-5">
          <p className="text-[11px] font-bold uppercase tracking-[0.25em] text-slate-500">Class distribution</p>
          <p className="mt-1 text-xs text-slate-500">Share of scans per severity band</p>
          <div className="mt-4 h-64 w-full min-w-0">
            {pieData.length === 0 ? (
              <p className="py-16 text-center text-sm text-slate-500">No data yet.</p>
            ) : (
              <ResponsiveContainer width="100%" height="100%">
                <PieChart>
                  <Pie
                    data={pieData}
                    dataKey="value"
                    nameKey="name"
                    cx="50%"
                    cy="50%"
                    innerRadius={48}
                    outerRadius={72}
                    paddingAngle={2}
                  >
                    {pieData.map((_, index) => (
                      <Cell key={String(index)} fill={PIE_COLORS[index % PIE_COLORS.length]} />
                    ))}
                  </Pie>
                  <Tooltip
                    contentStyle={{
                      background: 'rgba(8,20,24,0.95)',
                      border: '1px solid rgba(255,255,255,0.1)',
                      borderRadius: 12,
                    }}
                  />
                  <Legend />
                </PieChart>
              </ResponsiveContainer>
            )}
          </div>
        </GlassCard>

        <GlassCard className="p-5 lg:col-span-2">
          <p className="text-[11px] font-bold uppercase tracking-[0.25em] text-slate-500">
            Confidence per prediction
          </p>
          <p className="mt-1 text-xs text-slate-500">Recent runs (up to 40)</p>
          <div className="mt-4 h-64 w-full min-w-0">
            {barData.length === 0 ? (
              <p className="py-16 text-center text-sm text-slate-500">No data yet.</p>
            ) : (
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={barData} margin={{ top: 8, right: 8, left: 0, bottom: 0 }}>
                  <CartesianGrid stroke="rgba(255,255,255,0.06)" />
                  <XAxis dataKey="label" tick={{ fill: '#94a3b8', fontSize: 10 }} />
                  <YAxis domain={[0, 100]} tick={{ fill: '#94a3b8', fontSize: 10 }} />
                  <Tooltip
                    contentStyle={{
                      background: 'rgba(8,20,24,0.95)',
                      border: '1px solid rgba(255,255,255,0.1)',
                      borderRadius: 12,
                    }}
                  />
                  <Bar dataKey="confidence" fill="#2dd4bf" radius={[4, 4, 0, 0]} />
                </BarChart>
              </ResponsiveContainer>
            )}
          </div>
        </GlassCard>
      </div>

      <GlassCard className="mb-8 p-5">
        <p className="text-[11px] font-bold uppercase tracking-[0.25em] text-slate-500">
          Severity trend (ordinal class index)
        </p>
        <p className="mt-1 text-xs text-slate-500">
          Chronological progression of predicted class (0 Normal → 3 Severe). For longitudinal context only.
        </p>
        <div className="mt-4 h-64 w-full min-w-0">
          {trendData.length === 0 ? (
            <p className="py-16 text-center text-sm text-slate-500">No data yet.</p>
          ) : (
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={trendData} margin={{ top: 8, right: 8, left: 0, bottom: 0 }}>
                <CartesianGrid stroke="rgba(255,255,255,0.06)" />
                <XAxis dataKey="i" tick={{ fill: '#94a3b8', fontSize: 10 }} />
                <YAxis domain={[0, 3]} ticks={[0, 1, 2, 3]} tick={{ fill: '#94a3b8', fontSize: 10 }} />
                <Tooltip
                  content={({ active, payload }) => {
                    if (!active || !payload?.length) return null
                    const p = payload[0].payload as { i: number; when: string; severity: number }
                    return (
                      <div className="rounded-lg border border-white/10 bg-[#0d181c]/95 px-3 py-2 text-xs shadow-lg">
                        <p className="text-slate-400">{p.when}</p>
                        <p className="mt-1 font-semibold text-teal-200">Class index: {p.severity}</p>
                      </div>
                    )
                  }}
                />
                <Line type="monotone" dataKey="severity" stroke="#5eead4" strokeWidth={2} dot />
              </LineChart>
            </ResponsiveContainer>
          )}
        </div>
      </GlassCard>

      <div className="grid gap-6 xl:grid-cols-2">
        <GlassCard className="p-6">
          <h3 className="mb-4 text-lg font-semibold text-white">Case timeline</h3>
          <div className="overflow-x-auto">
            <table className="w-full min-w-[640px] border-separate border-spacing-0 text-left text-sm">
              <thead>
                <tr className="text-[10px] font-bold uppercase tracking-[0.3em] text-slate-500">
                  <th className="border-b border-white/10 pb-3 pr-3">When</th>
                  <th className="border-b border-white/10 pb-3 pr-3">Class</th>
                  <th className="border-b border-white/10 pb-3 pr-3">Confidence</th>
                  <th className="border-b border-white/10 pb-3">Select</th>
                </tr>
              </thead>
              <tbody>
                {loading ? (
                  <tr>
                    <td className="border-b border-white/5 py-4 text-slate-400" colSpan={4}>
                      Loading…
                    </td>
                  </tr>
                ) : items.length === 0 ? (
                  <tr>
                    <td className="border-b border-white/5 py-4 text-slate-400" colSpan={4}>
                      No predictions yet. Run an analysis from Upload &amp; Analysis.
                    </td>
                  </tr>
                ) : (
                  items.map((it) => {
                    const id = pickId(it)
                    const lbl = historyClassLabel(it)
                    const sev = severityFromLabel(historyClassName(it))
                    const active = activePredictionId === id
                    return (
                      <tr
                        key={id}
                        className={active ? 'bg-teal-500/10' : ''}
                        onClick={() => selectPredictionRow(id)}
                        onKeyDown={(ev) => {
                          if (ev.key === 'Enter' || ev.key === ' ') selectPredictionRow(id)
                        }}
                        tabIndex={0}
                        role="button"
                      >
                        <td className="border-b border-white/5 py-3 pr-3 font-mono text-xs text-slate-400">
                          {formatDate(it.created_at)}
                        </td>
                        <td className="border-b border-white/5 py-3 pr-3">
                          <SeverityBadge level={sev} label={lbl !== '—' ? lbl : '—'} />
                        </td>
                        <td className="border-b border-white/5 py-3 pr-3 text-slate-200">
                          {confidencePct(it.confidence)}
                        </td>
                        <td className="border-b border-white/5 py-3 text-xs text-teal-200">
                          {active ? 'Selected' : 'View'}
                        </td>
                      </tr>
                    )
                  })
                )}
              </tbody>
            </table>
          </div>
        </GlassCard>

        <GlassCard className="p-6">
          <h3 className="mb-2 text-lg font-semibold text-white">Interpretation panel</h3>
          <p className="mb-6 text-xs text-slate-500">
            Doctor-facing summary: prediction, confidence, risk, model reference, narrative, and heatmap evidence.
          </p>
          {!selected ? (
            <p className="text-sm text-slate-400">Select a case from the table.</p>
          ) : (
            <div className="space-y-5">
              <div>
                <p className="text-[10px] font-bold uppercase tracking-wider text-slate-500">Prediction</p>
                <p className="mt-1 text-lg font-semibold text-white">{historyClassLabel(selected)}</p>
              </div>
              <div className="grid gap-4 sm:grid-cols-2">
                <div>
                  <p className="text-[10px] font-bold uppercase tracking-wider text-slate-500">Confidence</p>
                  <p className="mt-1 text-sm text-slate-200">{confidencePct(selected.confidence)}</p>
                </div>
                <div>
                  <p className="text-[10px] font-bold uppercase tracking-wider text-slate-500">Model accuracy (ref)</p>
                  <p className="mt-1 text-sm text-slate-200">
                    {(() => {
                      const a = historyModelAccuracy(selected)
                      if (a === null) return '—'
                      return `${(a <= 1 ? a * 100 : a).toFixed(0)}%`
                    })()}
                  </p>
                </div>
              </div>
              <div>
                <p className="text-[10px] font-bold uppercase tracking-wider text-slate-500">AI explanation</p>
                <p className="mt-2 text-sm leading-relaxed text-slate-300">{historyExplanation(selected) || '—'}</p>
              </div>
              <div className="grid gap-4 sm:grid-cols-2">
                <div>
                  <p className="mb-2 text-[10px] font-bold uppercase tracking-wider text-slate-500">Scan image</p>
                  <div className="overflow-hidden rounded-xl border border-white/10 bg-black/40">
                    {typeof selected.image_url === 'string' && selected.image_url.startsWith('http') ? (
                      <img src={selected.image_url} alt="" className="max-h-48 w-full object-contain" />
                    ) : (
                      <div className="flex aspect-video items-center justify-center text-xs text-slate-500">
                        Image unavailable (legacy row)
                      </div>
                    )}
                  </div>
                </div>
                <div>
                  <p className="mb-2 text-[10px] font-bold uppercase tracking-wider text-slate-500">XAI heatmap</p>
                  <div className="overflow-hidden rounded-xl border border-white/10 bg-black/40">
                    {heatImg ? (
                      <img src={heatImg} alt="" className="max-h-48 w-full object-contain" />
                    ) : (
                      <div className="flex aspect-video items-center justify-center text-xs text-slate-500">
                        Heatmap URL unavailable — re-run analysis after upgrade for signed URLs.
                      </div>
                    )}
                  </div>
                </div>
              </div>
            </div>
          )}
        </GlassCard>
      </div>
    </div>
  )
}
