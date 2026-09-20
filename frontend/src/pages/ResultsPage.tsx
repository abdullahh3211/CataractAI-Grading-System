import { ChevronRight, Glasses, Layers } from 'lucide-react'
import { useEffect, useState } from 'react'
import { Link, useLocation } from 'react-router-dom'
import { supabase } from '../lib/supabaseClient'
import { postExplain, invalidatePredictionHistoryCache } from '../lib/backendApi'
import { GlassCard } from '../components/ui/GlassCard'
import { PageHeading } from '../components/PageHeading'
import { Button } from '../components/ui/Button'
import { SeverityBadge } from '../components/ui/SeverityBadge'
import type { PredictResponse } from '../lib/backendApi'
import { severityFromLabel } from '../lib/predictionLabel'
import type { UploadNavState } from './UploadPage'

/** Supabase prediction row UUID when /predict persisted the record successfully. */
function persistedPredictionRecordId(predict: PredictResponse | undefined): string | null {
  const rec = predict?.records as Record<string, unknown> | undefined
  const row = rec?.prediction as Record<string, unknown> | undefined
  const id = row?.id
  return typeof id === 'string' && id.length > 0 ? id : null
}

function confidence01(
  summary?: PredictResponse['inference_summary'],
  explain?: PredictResponse['explainability'],
  pred?: PredictResponse['prediction'],
): number {
  const raw = pred?.confidence ?? summary?.confidence ?? explain?.confidence
  if (raw === undefined || raw === null || Number.isNaN(Number(raw))) return 0
  const n = Number(raw)
  return n > 1 ? Math.min(Math.max(n / 100, 0), 1) : Math.min(Math.max(n, 0), 1)
}

function dash(s: string | undefined): string {
  const t = typeof s === 'string' ? s.trim() : ''
  return t.length ? t : '—'
}

function predictionCreatedAt(predict: PredictResponse | undefined): string {
  const rec = predict?.records
  if (!rec || typeof rec !== 'object') return '—'
  const pred = (rec as Record<string, unknown>).prediction
  if (!pred || typeof pred !== 'object') return '—'
  const ca = (pred as Record<string, unknown>).created_at
  if (typeof ca !== 'string' || !ca.length) return '—'
  const t = Date.parse(ca)
  return Number.isFinite(t) ? new Date(t).toLocaleString() : '—'
}

export default function ResultsPage() {
  const location = useLocation()
  const [showHeatOverlay, setShowHeatOverlay] = useState(true)
  const [heatmapUrl, setHeatmapUrl] = useState<string | null>(null)
  const [heatmapBase64, setHeatmapBase64] = useState<string | null>(null)
  const [heatmapLoading, setHeatmapLoading] = useState(false)
  const bundle = location.state as Partial<UploadNavState> | null
  const predict = bundle?.predictResult
  const summary = predict?.inference_summary
  const explain = predict?.explainability
  const predBlock = predict?.prediction
  const modelBlock = predict?.model
  const explainBlock = predict?.explanation
  const xaiBlock = predict?.xai
  const isLive = Boolean(predict)

  const labelFromApi = predBlock?.class_name ?? summary?.label ?? explain?.predicted_label
  const classLabelFull = predBlock?.class_label
  const severityLevel =
    typeof labelFromApi === 'string' && labelFromApi.length && labelFromApi !== '—'
      ? severityFromLabel(labelFromApi)
      : 'moderate'
  const badgeLabel =
    typeof labelFromApi === 'string' && labelFromApi.length && labelFromApi !== '—'
      ? labelFromApi.toUpperCase()
      : '—'

  const conf = confidence01(summary, explain, predBlock)
  const confPct = `${(conf * 100).toFixed(1)}%`
  const R = 74
  const C = 2 * Math.PI * R

  const explanation =
    (explainBlock?.text && explainBlock.text.trim()) ||
    (explain?.explanation_text && explain.explanation_text.trim()) ||
    ''
  const riskLevel = explainBlock?.risk_level

  const corrIdDash = dash(
    typeof predict?.correlation_id === 'string' && predict.correlation_id.length
      ? predict.correlation_id.slice(0, 24)
      : undefined,
  )
  const vizPredId = persistedPredictionRecordId(predict)

  useEffect(() => {
    if (!vizPredId) return
    let cancelled = false

    async function fetchHeatmap() {
      setHeatmapLoading(true)
      try {
        const { data } = await supabase.auth.getSession()
        const token = data.session?.access_token
        if (!token || !vizPredId) return
        
        const response = await postExplain(token, vizPredId) as any
        if (!cancelled) {
          if (response?.heatmap_url) {
            setHeatmapUrl(response.heatmap_url)
          } else if (response?.xai?.heatmap_url) {
            setHeatmapUrl(response.xai.heatmap_url)
          }
          if (response?.explainability?.heatmap?.format === 'base64_png' && typeof response.explainability.heatmap.data === 'string') {
            setHeatmapBase64(`data:image/png;base64,${response.explainability.heatmap.data}`)
          }
          // LIME heatmap
          const limeUrl = response?.lime_heatmap_url ?? response?.xai?.lime_heatmap_url
          if (limeUrl) {
            setLimeHeatmapUrl(limeUrl)
          } else if (response?.explainability?.lime_heatmap?.format === 'base64_png' && typeof response.explainability.lime_heatmap.data === 'string') {
            setLimeHeatmapUrl(`data:image/png;base64,${response.explainability.lime_heatmap.data}`)
          }

          // SHAP heatmap
          const shapUrl = response?.shap_heatmap_url ?? response?.xai?.shap_heatmap_url
          if (shapUrl) {
            setShapHeatmapUrl(shapUrl)
          } else if (response?.explainability?.shap_heatmap?.format === 'base64_png' && typeof response.explainability.shap_heatmap.data === 'string') {
            setShapHeatmapUrl(`data:image/png;base64,${response.explainability.shap_heatmap.data}`)
          }
          // Methods available
          const methods = response?.methods_available ?? response?.xai?.methods_available
          if (Array.isArray(methods) && methods.length > 0) setMethodsAvailable(methods)
          invalidatePredictionHistoryCache()
        }
      } catch (err) {
        console.error("Failed to fetch heatmap", err)
      } finally {
        if (!cancelled) setHeatmapLoading(false)
      }
    }

    void fetchHeatmap()

    return () => {
      cancelled = true
    }
  }, [vizPredId])

  const heatBlob = explain?.heatmap
  const heatFromUrl = heatmapUrl ?? xaiBlock?.heatmap_url
  const heatSrc = heatFromUrl
    ? heatFromUrl
    : heatmapBase64
      ? heatmapBase64
      : heatBlob && heatBlob.format === 'base64_png' && typeof heatBlob.data === 'string'
        ? `data:image/png;base64,${heatBlob.data}`
        : ''

  const forwardPathDash = dash(explain?.forward_path)
  const typeDetectedDash = dash(classLabelFull ?? (labelFromApi === undefined ? undefined : String(labelFromApi)))
  const scanQualityDash = forwardPathDash
  const scanDateDisplay = isLive ? predictionCreatedAt(predict) : '—'
  const previewSrc = bundle?.previewDataUrl ?? ''

  const sliderPct = Math.round(conf * 100)
  const modelAccuracyPct =
    typeof modelBlock?.accuracy === 'number' && Number.isFinite(modelBlock.accuracy)
      ? `${(modelBlock.accuracy <= 1 ? modelBlock.accuracy * 100 : modelBlock.accuracy).toFixed(0)}%`
      : '—'

  const rawConfPct =
    predBlock?.confidence_raw !== undefined && Number.isFinite(Number(predBlock.confidence_raw))
      ? `${(Math.min(1, Math.max(0, Number(predBlock.confidence_raw))) * 100).toFixed(1)}%`
      : null
  const reliabilityPct =
    predBlock?.reliability_score !== undefined && Number.isFinite(Number(predBlock.reliability_score))
      ? `${(Math.max(0, Math.min(1, Number(predBlock.reliability_score))) * 100).toFixed(0)}%`
      : null
  const entropyBand = dash(
    typeof predBlock?.entropy_band === 'string' ? predBlock.entropy_band : summary?.entropy_band,
  )
  const inferStatusDash = dash(summary?.inference_status)
  const tempCalib =
    typeof predict?.calibration?.model_temperature === 'number' &&
    Number.isFinite(predict.calibration.model_temperature)
      ? predict.calibration.model_temperature.toFixed(2)
      : null
  const summaryOneLiner = explainBlock?.explanation_summary?.trim() || ''

  return (
    <div>
      <nav className="mb-6 flex flex-wrap gap-2 text-[10px] font-bold uppercase tracking-[0.35em] text-slate-500">
        <span>Dashboard</span>
        <ChevronRight className="h-3 w-3" />
        <span>Upload</span>
        <ChevronRight className="h-3 w-3" />
        <span className="text-teal-300">Results</span>
      </nav>

      <PageHeading title="Analysis Results | CataractAI" />

      <div className="grid gap-6 xl:grid-cols-12">
        <GlassCard className="p-6 xl:col-span-5">
          <p className="text-[11px] font-bold uppercase tracking-[0.35em] text-slate-500">
            Primary Diagnosis
          </p>
          <p className="mt-4 text-xs text-slate-400">
            Automated severity detection for Patient ID:{' '}
            <span className="font-mono text-teal-200">{corrIdDash}</span>
          </p>
          <div className="mt-8 flex flex-col items-center text-center">
            <SeverityBadge level={severityLevel} label={badgeLabel} />
            {explanation ? (
              <p className="mt-5 max-w-sm text-xs leading-relaxed text-slate-300">{explanation}</p>
            ) : !isLive ? (
              <p className="mt-5 max-w-sm text-xs text-slate-500">
                Run an analysis from Upload to populate this view.
              </p>
            ) : null}
            <div className="relative mx-auto mt-10 flex h-44 w-44 items-center justify-center rounded-full border-4 border-teal-400/35 bg-black/35 shadow-[0_0_64px_rgba(45,212,191,0.18)]">
              <svg className="-rotate-90" width="172" height="172">
                <circle cx="86" cy="86" r={R} fill="none" stroke="rgba(255,255,255,0.07)" strokeWidth="14" />
                <circle
                  cx="86"
                  cy="86"
                  r={R}
                  fill="none"
                  stroke="url(#g)"
                  strokeWidth="14"
                  strokeDasharray={`${C * conf} ${C}`}
                  strokeDashoffset={0}
                  strokeLinecap="round"
                />
                <defs>
                  <linearGradient id="g" x1="0%" y1="0%" x2="100%" y2="0%">
                    <stop offset="0%" stopColor="#5eead4" />
                    <stop offset="100%" stopColor="#1a6b7c" />
                  </linearGradient>
                </defs>
              </svg>
              <div className="absolute inset-0 flex flex-col items-center justify-center">
                <p className="text-[10px] font-bold uppercase tracking-[0.3em] text-slate-500">Confidence</p>
                <div className="text-5xl font-bold tracking-tight text-white">{confPct}</div>
              </div>
            </div>
            {isLive && tempCalib ? (
              <p className="mt-3 max-w-xs text-center text-[10px] leading-relaxed text-slate-500">
                Based on temperature-calibrated probabilities (T = {tempCalib}). Uncertainty and raw scores below
                support clinical review — they do not replace examination.
              </p>
            ) : null}
            {isLive && rawConfPct ? (
              <p className="mt-2 text-center text-[10px] text-slate-500">Raw model confidence: {rawConfPct}</p>
            ) : null}
            {isLive && (reliabilityPct || entropyBand !== '—') ? (
              <p className="mt-1 text-center text-[10px] text-slate-400">
                {reliabilityPct ? <>Reliability {reliabilityPct}</> : null}
                {reliabilityPct && entropyBand !== '—' ? ' · ' : null}
                {entropyBand !== '—' ? <>Entropy band {entropyBand}</> : null}
                {inferStatusDash !== '—' ? (
                  <>
                    {' '}
                    · Status {inferStatusDash}
                  </>
                ) : null}
              </p>
            ) : null}
          </div>
          <dl className="mt-10 space-y-4 text-sm">
            <div className="flex justify-between rounded-xl border border-white/10 bg-black/25 px-4 py-3">
              <dt className="text-slate-400">Clinical class</dt>
              <dd className="max-w-[60%] text-right font-semibold text-white">{typeDetectedDash}</dd>
            </div>
            {riskLevel ? (
              <div className="flex justify-between rounded-xl border border-white/10 bg-black/25 px-4 py-3">
                <dt className="text-slate-400">Risk level</dt>
                <dd className="font-semibold text-teal-200">{riskLevel}</dd>
              </div>
            ) : null}
            <div className="flex justify-between rounded-xl border border-white/10 bg-black/25 px-4 py-3">
              <dt className="text-slate-400">Model reference accuracy</dt>
              <dd className="font-semibold text-white">{modelAccuracyPct}</dd>
            </div>
            <p className="px-4 text-[11px] text-slate-500">
              {modelBlock?.model_name ? `${modelBlock.model_name} ${modelBlock.version ?? ''}`.trim() : '—'}
            </p>
            <p className="px-4 text-[11px] text-slate-500">
              {explanation && isLive ? 'Clinical narrative combines rule-based guidance with model attention maps.' : '—'}
            </p>
            <div className="flex justify-between rounded-xl border border-white/10 bg-black/25 px-4 py-3">
              <dt className="text-slate-400">Scan Quality</dt>
              <dd className="font-semibold text-teal-200">{scanQualityDash}</dd>
            </div>
          </dl>
        </GlassCard>

        <GlassCard className="p-6 xl:col-span-7">
          <h3 className="mb-8 text-lg font-semibold text-white">Detailed Analysis Breakdown</h3>
          <div className="space-y-8">
            {isLive && summaryOneLiner ? (
              <div className="rounded-2xl border border-white/10 bg-black/30 p-5 ring-1 ring-white/5">
                <h4 className="text-xs font-bold uppercase tracking-wider text-teal-200">Clinical summary</h4>
                <p className="mt-2 text-sm leading-relaxed text-slate-300">{summaryOneLiner}</p>
              </div>
            ) : null}
            <p className="text-sm text-slate-400">
              {isLive
                ? 'Use summary and narrative below together with fundus imaging; automated scores are adjunctive only.'
                : 'Run an analysis from Upload to see results here.'}
            </p>
          </div>
        </GlassCard>
      </div>

      <div className="mt-8 grid gap-6 lg:grid-cols-2">
        <GlassCard className="p-6">
          <h3 className="mb-6 text-lg font-semibold text-white">Clinical Recommendations</h3>
          <div className="space-y-4">
            {isLive && explanation ? (
              <div className="rounded-2xl border border-white/10 bg-black/30 p-5 ring-1 ring-white/5">
                <h4 className="text-xs font-bold uppercase tracking-wider text-teal-200">Clinical interpretation</h4>
                <p className="mt-2 text-sm leading-relaxed text-slate-300">{explanation}</p>
                {explainBlock?.risk_interpretation ? (
                  <p className="mt-4 border-t border-white/10 pt-4 text-sm leading-relaxed text-slate-400">
                    {explainBlock.risk_interpretation}
                  </p>
                ) : null}
              </div>
            ) : (
              <p className="text-sm text-slate-400">No recommendations available.</p>
            )}
          </div>
        </GlassCard>

        <GlassCard className="p-6">
          <h3 className="mb-6 text-lg font-semibold text-white">Visual Evidence</h3>
          <div className="grid gap-4 sm:grid-cols-2">
            <div className="overflow-hidden rounded-xl border border-white/10 bg-[#081014] shadow-inner ring-2 ring-teal-500/10">
              <div className="border-b border-white/10 px-4 py-2 text-[10px] font-bold uppercase tracking-[0.2em] text-slate-400">
                Original Scan
              </div>
              <div className="flex aspect-video items-center justify-center bg-black/60">
                {previewSrc ? (
                  <img src={previewSrc} alt="" className="h-full w-full object-contain" />
                ) : (
                  <Glasses className="h-10 w-10 text-teal-500/40" />
                )}
              </div>
            </div>
            <div className="overflow-hidden rounded-xl border border-white/10 bg-[#081014] ring-2 ring-teal-500/10">
              <div className="border-b border-white/10 px-4 py-2 text-[10px] font-bold uppercase tracking-[0.2em] text-slate-400">
                AI Heatmap {xaiBlock?.method ? `(${xaiBlock.method})` : ''}
              </div>
              <div className="relative flex aspect-video items-center justify-center bg-black/70">
                {heatmapLoading ? (
                  <div className="flex flex-col items-center justify-center space-y-3">
                    <div className="h-6 w-6 animate-spin rounded-full border-2 border-teal-500 border-t-transparent"></div>
                    <span className="text-xs font-semibold uppercase tracking-[0.2em] text-teal-400">Loading Heatmap...</span>
                  </div>
                ) : heatSrc ? (
                  <>
                    <img
                      src={heatSrc}
                      alt=""
                      className={showHeatOverlay ? 'h-full w-full object-contain' : 'hidden'}
                    />
                    {!showHeatOverlay ? (
                      <div className="absolute inset-0 flex items-center justify-center bg-black/80 text-xs text-slate-400">
                        Heatmap view off
                      </div>
                    ) : null}
                  </>
                ) : (
                  <div className="flex h-full w-full items-center justify-center bg-[radial-gradient(circle,_#991b1b55_20%,transparent_65%)]">
                    <span className="text-xs font-semibold uppercase tracking-[0.2em] text-red-300/90">
                      No heatmap
                    </span>
                  </div>
                )}
              </div>
            </div>
          </div>
          {heatSrc ? (
            <div className="mt-5 flex flex-wrap gap-3">
              <Button
                type="button"
                variant="primary"
                className="text-[11px] font-bold uppercase"
                onClick={() => setShowHeatOverlay((v) => !v)}
              >
                {showHeatOverlay ? 'Hide heatmap' : 'Show heatmap'}
              </Button>
            </div>
          ) : null}
          <dl className="mt-8 grid gap-6 border-t border-white/10 pt-8 text-sm md:grid-cols-3">
            <div>
              <dt className="text-[10px] font-bold uppercase tracking-wider text-slate-500">Scan Date</dt>
              <dd className="mt-1 font-mono font-semibold text-slate-100">{scanDateDisplay}</dd>
            </div>
            <div>
              <dt className="text-[10px] font-bold uppercase tracking-wider text-slate-500">Eye Lateral</dt>
              <dd className="mt-1 font-semibold text-slate-100">—</dd>
            </div>
            <div>
              <dt className="text-[10px] font-bold uppercase tracking-wider text-slate-500">Capture Device</dt>
              <dd className="mt-1 font-semibold text-slate-100">—</dd>
            </div>
          </dl>
        </GlassCard>
      </div>

      <GlassCard className="mt-8 p-8">
        <div className="flex flex-wrap items-center justify-between gap-6">
          <div className="text-center lg:text-left">
            <p className="text-[11px] font-bold uppercase tracking-[0.35em] text-slate-500">Severity Spectrum</p>
            <p className="mt-4 text-5xl font-bold text-white">
              {sliderPct}%
              <span className="ml-2 text-lg font-semibold text-slate-400">Severity</span>
            </p>
          </div>
          <div className="flex min-w-[280px] flex-1 flex-col gap-3">
            <div className="relative h-3 overflow-hidden rounded-full bg-white/10">
              <div
                className="absolute inset-y-0 left-0 rounded-full"
                style={{
                  width: `${sliderPct}%`,
                  background: 'linear-gradient(to right,#34d399,#fcd34d,#fb923c,#ef4444)',
                }}
              />
            </div>
            <div className="flex justify-between text-[10px] font-bold uppercase tracking-[0.3em] text-slate-500">
              <span className="text-emerald-300">Normal</span>
              <span className="text-amber-200">Mild</span>
              <span className="text-orange-200">Moderate</span>
              <span className="text-red-300">Severe</span>
            </div>
          </div>
        </div>
        <div className="mt-8 flex flex-wrap justify-end gap-3">
          {vizPredId ? (
            <Link to={`/model-results?prediction=${encodeURIComponent(vizPredId)}`}>
              <Button variant="primary" className="gap-2 uppercase tracking-widest">
                <Layers className="h-4 w-4" /> Model dashboard
              </Button>
            </Link>
          ) : null}
          <Link to="/upload">
            <Button variant={vizPredId ? 'outline' : 'primary'} className="uppercase tracking-widest">
              New Analysis
            </Button>
          </Link>
          <Link to="/history">
            <Button variant="outline" className="uppercase tracking-widest">
              Patient History
            </Button>
          </Link>
        </div>
      </GlassCard>
    </div>
  )
}
