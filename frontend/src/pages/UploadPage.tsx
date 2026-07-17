import { CloudUpload, Maximize2, Scan, ShieldCheck, Trash2 } from 'lucide-react'
import type { ChangeEvent, DragEvent, MouseEvent } from 'react'
import { useRef, useState } from 'react'
import { useNavigate } from 'react-router-dom'
import { Badge } from '../components/ui/Badge'
import { Button } from '../components/ui/Button'
import { GlassCard } from '../components/ui/GlassCard'
import { Input } from '../components/ui/Input'
import { PageHeading } from '../components/PageHeading'
import { Textarea } from '../components/ui/Textarea'
import {
  invalidatePredictionHistoryCache,
  postPredict,
  UnauthorizedError,
  type PredictResponse,
} from '../lib/backendApi'
import { supabase } from '../lib/supabaseClient'
import { cn } from '../lib/cn'
import { GENERIC_TRY_AGAIN } from '../lib/userFacingErrors'

export type UploadNavState = {
  predictResult: PredictResponse
  previewDataUrl: string | null
  originalFileName: string | null
}

function formatMb(n?: number): string {
  if (typeof n !== 'number' || Number.isNaN(n)) return '—'
  return `${(n / (1024 * 1024)).toFixed(2)} MB`
}

export default function UploadPage() {
  const navigate = useNavigate()
  const fileInputRef = useRef<HTMLInputElement>(null)
  const [file, setFile] = useState<File | null>(null)
  const [previewUrl, setPreviewUrl] = useState<string | null>(null)
  const [imgDims, setImgDims] = useState<{ w: number; h: number } | null>(null)
  const [analysisBusy, setAnalysisBusy] = useState(false)
  const [apiError, setApiError] = useState<string | null>(null)

  const [patientId, setPatientId] = useState('')
  const [clinicalNotes, setClinicalNotes] = useState('')
  const [eye, setEye] = useState<'left' | 'right'>('left')

  function openFullscreen() {
    if (!previewUrl) return
    window.open(previewUrl, '_blank', 'noopener,noreferrer')
  }

  function applyFile(next: File) {
    setFile(next)
    setImgDims(null)
    setApiError(null)
    let nextUrl = ''
    setPreviewUrl((prev) => {
      if (prev) URL.revokeObjectURL(prev)
      nextUrl = URL.createObjectURL(next)
      return nextUrl
    })

    void new Promise<{ w: number; h: number }>((resolve) => {
      const img = new Image()
      img.onload = () => resolve({ w: img.naturalWidth, h: img.naturalHeight })
      img.onerror = () => resolve({ w: 0, h: 0 })
      img.src = nextUrl
    }).then(({ w, h }) => setImgDims(w && h ? { w, h } : null))
  }

  function clearFile(ev?: MouseEvent) {
    ev?.preventDefault()
    setFile(null)
    setImgDims(null)
    setApiError(null)
    setPreviewUrl((prev) => {
      if (prev) URL.revokeObjectURL(prev)
      return null
    })
    if (fileInputRef.current) fileInputRef.current.value = ''
  }

  function onPick(ev: ChangeEvent<HTMLInputElement>) {
    const f = ev.target.files?.[0]
    if (f) applyFile(f)
  }

  function onBrowseClick() {
    fileInputRef.current?.click()
  }

  function onDragOver(ev: DragEvent) {
    ev.preventDefault()
  }

  function onDrop(ev: DragEvent) {
    ev.preventDefault()
    const f = ev.dataTransfer.files?.[0]
    if (f) applyFile(f)
  }

  async function runPrediction() {
    setApiError(null)
    const f = file
    if (!f) return

    const { data } = await supabase.auth.getSession()
    const token = data.session?.access_token
    if (!token) {
      navigate('/login', { replace: true })
      return
    }

    setAnalysisBusy(true)
    try {
      let uploadFile: File = f
      try {
        const compressed = await new Promise<Blob>((resolve, reject) => {
          const img = new Image()
          img.onload = () => {
            let width = img.naturalWidth
            let height = img.naturalHeight
            const max = 1024
            if (width > max || height > max) {
              if (width > height) {
                height = Math.round((height * max) / width)
                width = max
              } else {
                width = Math.round((width * max) / height)
                height = max
              }
            }
            const cvs = document.createElement('canvas')
            cvs.width = width
            cvs.height = height
            const ctx = cvs.getContext('2d')
            if (!ctx) return reject(new Error('no_ctx'))
            ctx.drawImage(img, 0, 0, width, height)
            cvs.toBlob((b) => (b ? resolve(b) : reject(new Error('no_blob'))), 'image/jpeg', 0.85)
          }
          img.onerror = reject
          img.src = URL.createObjectURL(f)
        })
        uploadFile = new File([compressed], f.name.replace(/\.[^/.]+$/, '') + '.jpg', { type: 'image/jpeg' })
      } catch (e) {
        // fallback to original
      }

      const prediction: PredictResponse = await postPredict(token, uploadFile)

      const records = prediction.records as Record<string, unknown> | undefined
      const predRow = records?.prediction as Record<string, unknown> | undefined
      const pidRaw = predRow?.id
      const pid = typeof pidRaw === 'string' && pidRaw.length > 0 ? pidRaw : undefined

      if (prediction.persist_status === 'failed') {
        setApiError(
          (typeof prediction.persist_error === 'string' && prediction.persist_error.length > 0
            ? prediction.persist_error
            : null) ??
            'Analysis completed but saving to clinical history failed. Check backend logs and Supabase connectivity.',
        )
        return
      }
      if (prediction.persist_status === 'success' && !pid) {
        setApiError('Prediction could not be tied to a saved record. Check API and database configuration.')
        return
      }

      invalidatePredictionHistoryCache()
      let previewDataUrl: string | null = null
      try {
        previewDataUrl = await new Promise<string>((resolve, reject) => {
          const reader = new FileReader()
          reader.onload = () => resolve(String(reader.result))
          reader.onerror = () => reject(new Error('read_failed'))
          reader.readAsDataURL(f)
        })
      } catch {
        previewDataUrl = previewUrl
      }

      navigate('/results', {
        state: {
          predictResult: prediction,
          previewDataUrl,
          originalFileName: f.name,
        } satisfies UploadNavState,
      })
    } catch (e) {
      if (e instanceof UnauthorizedError) {
        await supabase.auth.signOut()
        navigate('/login', { replace: true })
        return
      }
      setApiError(GENERIC_TRY_AGAIN)
    } finally {
      setAnalysisBusy(false)
    }
  }

  return (
    <div>
      <input ref={fileInputRef} type="file" accept="image/*,.dicom" className="hidden" onChange={onPick} />
      <PageHeading
        kicker="Dashboard / Analysis"
        title="Image Upload & Analysis"
        right={
          <Badge className="border-emerald-400/50 bg-emerald-500/10 text-emerald-200">
            <span className="mr-2 inline-block h-2 w-2 animate-pulse rounded-full bg-emerald-400 shadow-[0_0_12px_#34d399]" />
            AI Engine Online
          </Badge>
        }
      />

      {apiError ? (
        <p className="mb-4 rounded-xl border border-red-400/30 bg-red-950/35 px-3 py-2 text-sm text-red-100">
          {apiError}{' '}
          <button
            type="button"
            className="ml-1 font-semibold text-teal-200 underline-offset-4 hover:underline"
            onClick={() => void runPrediction()}
          >
            Retry
          </button>
        </p>
      ) : null}

      <div className="grid gap-6 lg:grid-cols-2">
        <div className="space-y-6">
          <GlassCard className="p-6">
            <div className="mb-4 flex items-center justify-between gap-4">
              <h3 className="text-sm font-bold uppercase tracking-[0.2em] text-slate-300">Medical Imaging</h3>
              <div className="flex gap-2 text-[10px] font-bold uppercase tracking-wider text-slate-500">
                <span className="rounded-md border border-white/10 px-2 py-1">DICOM</span>
                <span className="rounded-md border border-white/10 px-2 py-1">PNG</span>
                <span className="rounded-md border border-white/10 px-2 py-1">JPG</span>
              </div>
            </div>
            <button
              type="button"
              className="flex w-full flex-col items-center justify-center rounded-2xl border-2 border-dashed border-teal-400/25 bg-gradient-to-b from-black/30 to-teal-950/20 px-6 py-16 text-center transition hover:border-teal-400/45 hover:bg-teal-950/30"
              onClick={onBrowseClick}
              onDragOver={onDragOver}
              onDrop={onDrop}
            >
              <CloudUpload className="mb-4 h-12 w-12 text-teal-300/80" />
              <p className="text-base font-semibold text-white">Drag &amp; drop image here</p>
              <p className="mt-2 max-w-sm text-sm text-slate-400">
                or click to browse from your clinical workstation
              </p>
              <p className="mt-6 text-[11px] font-semibold uppercase tracking-wider text-slate-500">Max 25MB</p>
            </button>
            <div className="mt-4 flex items-center justify-between text-xs text-slate-400">
              <span>Encrypted Upload</span>
              <ShieldCheck className="h-4 w-4 text-teal-300/80" />
            </div>
          </GlassCard>

          <GlassCard className="p-6">
            <div className="mb-4 flex items-start justify-between gap-4">
              <h3 className="text-sm font-bold uppercase tracking-[0.2em] text-slate-300">Image Preview</h3>
              <Button
                variant="ghost"
                type="button"
                className="h-8 gap-1 px-3 text-[11px] font-bold uppercase text-red-300"
                onClick={clearFile}
              >
                <Trash2 className="h-3.5 w-3.5" /> Remove
              </Button>
            </div>
            <div className="relative overflow-hidden rounded-2xl border border-white/10 bg-[#081418] ring-2 ring-teal-500/10">
              {analysisBusy ? (
                <div className="absolute right-4 top-4 z-10">
                  <span className="rounded-md border border-red-400/50 bg-red-950/70 px-2 py-1 text-[10px] font-bold uppercase tracking-[0.2em] text-red-200 shadow-lg">
                    Analyzing
                  </span>
                </div>
              ) : null}
              <div className="flex aspect-[4/3] items-center justify-center overflow-hidden bg-[radial-gradient(ellipse_at_center,_#1a3340_0%,_#05090b_65%)]">
                {previewUrl ? (
                  <img src={previewUrl} alt="" className="h-full w-full object-contain" />
                ) : (
                  <Scan className="h-16 w-16 text-teal-400/35" strokeWidth={1} />
                )}
              </div>
              <div className="border-t border-white/10 px-5 py-4">
                <p className="text-[10px] font-bold uppercase tracking-[0.3em] text-slate-500">Current Scan</p>
                <p className="mt-1 font-mono text-sm text-teal-100">{file?.name ?? '—'}</p>
                <dl className="mt-6 grid gap-4 text-xs sm:grid-cols-3">
                  <div>
                    <dt className="text-[10px] font-bold uppercase tracking-wider text-slate-500">
                      Resolution
                    </dt>
                    <dd className="mt-1 font-semibold text-slate-100">
                      {imgDims ? `${imgDims.w} x ${imgDims.h} px` : '—'}
                    </dd>
                  </div>
                  <div>
                    <dt className="text-[10px] font-bold uppercase tracking-wider text-slate-500">File Size</dt>
                    <dd className="mt-1 font-semibold text-slate-100">
                      {file ? formatMb(file.size) : '—'}
                    </dd>
                  </div>
                  <div>
                    <dt className="text-[10px] font-bold uppercase tracking-wider text-slate-500">Color Depth</dt>
                    <dd className="mt-1 font-semibold text-slate-100">—</dd>
                  </div>
                </dl>
                <div className="mt-6">
                  <Button
                    variant="outline"
                    type="button"
                    className="h-9 gap-2 text-[11px] font-bold uppercase"
                    disabled={!previewUrl}
                    onClick={openFullscreen}
                  >
                    <Maximize2 className="h-4 w-4" /> View full size
                  </Button>
                </div>
              </div>
            </div>
          </GlassCard>
        </div>

        <div className="space-y-6">
          <GlassCard className="p-6">
            <h3 className="mb-6 text-sm font-bold uppercase tracking-[0.2em] text-slate-300">
              Patient &amp; Clinical Metadata
            </h3>
            <div className="space-y-5">
              <div>
                <label className="mb-2 block text-[11px] font-semibold uppercase tracking-wider text-slate-400">
                  Patient Identification
                </label>
                <Input
                  className="font-mono tracking-tight"
                  placeholder="Patient ID if applicable"
                  value={patientId}
                  onChange={(e) => setPatientId(e.target.value)}
                />
              </div>
              <div>
                <label className="mb-3 block text-[11px] font-semibold uppercase tracking-wider text-slate-400">
                  Eye
                </label>
                <div className="grid grid-cols-2 gap-2 rounded-xl bg-black/30 p-1 ring-1 ring-white/10">
                  <button
                    type="button"
                    className={cn(
                      'rounded-lg py-2.5 text-center text-[11px] font-bold uppercase tracking-[0.2em] transition',
                      eye === 'left'
                        ? 'bg-teal-500/25 text-teal-50 ring-1 ring-teal-400/40'
                        : 'text-slate-400 hover:bg-white/[0.04]',
                    )}
                    onClick={() => setEye('left')}
                  >
                    Left Eye
                  </button>
                  <button
                    type="button"
                    className={cn(
                      'rounded-lg py-2.5 text-center text-[11px] font-bold uppercase tracking-[0.2em] transition',
                      eye === 'right'
                        ? 'bg-teal-500/25 text-teal-50 ring-1 ring-teal-400/40'
                        : 'text-slate-400 hover:bg-white/[0.04]',
                    )}
                    onClick={() => setEye('right')}
                  >
                    Right Eye
                  </button>
                </div>
              </div>
              <div>
                <label className="mb-2 block text-[11px] font-semibold uppercase tracking-wider text-slate-400">
                  Clinical Observations
                </label>
                <Textarea
                  placeholder="Initial observations or medical history..."
                  value={clinicalNotes}
                  onChange={(e) => setClinicalNotes(e.target.value)}
                />
              </div>
            </div>
          </GlassCard>

          <GlassCard className="p-6">
            <h3 className="mb-4 text-sm font-bold uppercase tracking-[0.2em] text-slate-300">Analysis</h3>
            <p className="text-sm leading-relaxed text-slate-400">
              The service runs the standard severity model on your upload. Optional fields above help your own records;
              they are not required to run analysis.
            </p>
            <div className="mt-8 flex flex-wrap justify-end gap-3">
              <Button
                variant="primary"
                type="button"
                className="min-w-[200px] gap-2 py-3 text-[11px] font-bold uppercase"
                disabled={analysisBusy || !file}
                onClick={() => void runPrediction()}
              >
                Run Analysis
              </Button>
            </div>
          </GlassCard>
        </div>
      </div>
    </div>
  )
}
