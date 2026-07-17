import { Activity, Cpu, Layers, Radar } from 'lucide-react'
import { Link } from 'react-router-dom'
import { GlassCard } from '../components/ui/GlassCard'
import { PageHeading } from '../components/PageHeading'
import { Badge } from '../components/ui/Badge'
import { Button } from '../components/ui/Button'
import { SeverityBadge } from '../components/ui/SeverityBadge'

const EMPTY = '—'

const CLASS_LABELS = [
  'Normal / No Cataract',
  'Mild / Early Stage',
  'Moderate Cataract',
  'Severe Cataract',
] as const

export default function ModelAnalyticsPage() {
  return (
    <div className="space-y-8">
      <PageHeading title="CataractAI | Advanced Model Analytics" kicker="Deep inference" />

      <GlassCard className="p-6 md:p-8">
        <div className="flex flex-wrap items-start justify-between gap-8 border-b border-white/10 pb-8">
          <div className="space-y-4">
            <p className="text-[11px] font-bold uppercase tracking-[0.35em] text-slate-500">Patient Name</p>
            <p className="text-4xl font-bold tracking-tight text-white">{EMPTY}</p>
            <div className="grid gap-6 sm:grid-cols-3">
              <div>
                <p className="text-[11px] font-bold uppercase tracking-[0.2em] text-slate-500">Scan ID</p>
                <p className="mt-2 font-mono text-lg font-semibold text-teal-100">{EMPTY}</p>
              </div>
              <div>
                <p className="text-[11px] font-bold uppercase tracking-[0.2em] text-slate-500">Modality</p>
                <p className="mt-2 font-semibold text-slate-200">{EMPTY}</p>
              </div>
              <div>
                <p className="text-[11px] font-bold uppercase tracking-[0.2em] text-slate-500">Capture Date</p>
                <p className="mt-2 font-semibold text-slate-200">{EMPTY}</p>
              </div>
            </div>
          </div>
          <div className="flex flex-col items-end gap-3">
            <Badge className="border-white/25 bg-black/35 text-[11px] text-slate-200 ring-4 ring-teal-500/5">
              {EMPTY}
            </Badge>
            <div className="text-right">
              <p className="text-[11px] font-bold uppercase tracking-[0.3em] text-slate-500">Classification</p>
              <SeverityBadge level="moderate" label={EMPTY} />
              <p className="mt-2 text-xs text-orange-300/90">{EMPTY}</p>
              <p className="mt-4 text-xs font-semibold uppercase tracking-wider text-teal-200">{EMPTY}</p>
            </div>
          </div>
        </div>

        <div className="mt-10 grid gap-6 xl:grid-cols-12">
          <GlassCard className="p-6 xl:col-span-7">
            <h3 className="mb-2 text-[11px] font-bold uppercase tracking-[0.4em] text-slate-500">
              Dual Heatmap Visualization Panel
            </h3>
            <div className="mt-6 grid gap-6 lg:grid-cols-2">
              <div className="rounded-2xl border border-teal-500/25 bg-black/35 ring-1 ring-teal-400/15">
                <div className="flex items-center justify-between border-b border-white/10 px-4 py-3">
                  <span className="flex items-center gap-2 text-xs font-semibold uppercase tracking-wider">
                    <Radar className="h-4 w-4 text-teal-300" /> Grad-CAM Attention Map
                  </span>
                  <Badge className="bg-black/35 text-[10px] text-slate-400">{EMPTY}</Badge>
                </div>
                <div className="relative flex aspect-video items-center justify-center overflow-hidden bg-black/60">
                  <span className="text-[11px] font-bold uppercase tracking-[0.3em] text-slate-500">
                    Grad-CAM Overlay
                  </span>
                </div>
              </div>

              <div className="rounded-2xl border border-teal-500/25 bg-black/35 ring-1 ring-teal-400/15">
                <div className="flex items-center justify-between border-b border-white/10 px-4 py-3">
                  <span className="flex items-center gap-2 text-xs font-semibold uppercase tracking-wider">
                    <Layers className="h-4 w-4 text-teal-300" /> Attention Weights Map
                  </span>
                  <Badge className="text-[11px] text-slate-400">{EMPTY}</Badge>
                </div>
                <div className="relative flex aspect-video items-center justify-center overflow-hidden bg-black/48">
                  <div className="absolute inset-0 bg-[linear-gradient(rgba(26,107,124,0.12)_2px,transparent_2px),linear-gradient(90deg,rgba(26,107,124,0.12)_2px,transparent_2px)] bg-[size:20px_20px]" />
                  <span className="relative text-[11px] font-bold uppercase tracking-[0.3em] text-slate-500">
                    Attention Heatmap
                  </span>
                </div>
              </div>
            </div>
            <div className="mt-6 grid gap-4 sm:grid-cols-3">
              <div className="rounded-xl border border-white/10 bg-black/35 px-3 py-4 text-[10px] font-bold uppercase tracking-wider">
                Layer 4 Feats <span className="mt-2 block font-mono text-xs text-teal-200 normal-case">{EMPTY}</span>
              </div>
              <div className="rounded-xl border border-white/10 bg-black/35 px-3 py-4 text-[10px] font-bold uppercase tracking-wider">
                Enc_dim_512{' '}
                <span className="mt-2 block font-mono text-xs font-normal lowercase text-teal-200">{EMPTY}</span>
              </div>
              <div className="rounded-xl border border-white/10 bg-black/35 px-3 py-4 text-[10px] font-bold uppercase tracking-wider">
                Softmax Dist <span className="mt-2 block font-mono text-xs text-teal-200 normal-case">{EMPTY}</span>
              </div>
            </div>
          </GlassCard>

          <GlassCard className="p-6 xl:col-span-5">
            <h3 className="mb-2 text-[11px] font-bold uppercase tracking-[0.35em] text-slate-500">
              Visualization Settings
            </h3>
            <div className="mt-8 space-y-4 text-sm">
              <label className="flex justify-between rounded-xl bg-black/30 px-4 py-3 ring-1 ring-white/10">
                <span>Grad-CAM</span>
                <input type="checkbox" defaultChecked className="rounded text-cataract-teal" />
              </label>
              <label className="flex justify-between rounded-xl bg-black/30 px-4 py-3 ring-1 ring-white/10">
                <span>Attention Map</span>
                <input type="checkbox" defaultChecked className="rounded text-cataract-teal" />
              </label>
              <label className="flex justify-between rounded-xl bg-black/30 px-4 py-3 ring-1 ring-white/10">
                <span>Layer Inspection</span>
                <input type="checkbox" defaultChecked className="rounded text-cataract-teal" />
              </label>
            </div>
          </GlassCard>
        </div>
      </GlassCard>

      <div className="grid gap-6 xl:grid-cols-2">
        <GlassCard className="p-6">
          <div className="mb-6 flex items-center justify-between">
            <h3 className="flex items-center gap-2 text-lg font-semibold text-white">
              <Cpu className="h-5 w-5 text-teal-400" /> CNN-LSTM Network Inference Results
            </h3>
            <Badge className="text-[11px] uppercase">{EMPTY}</Badge>
          </div>

          <div className="space-y-8">
            <div>
              <h4 className="text-xs font-bold uppercase tracking-[0.2em] text-slate-400">
                Temporal Prediction Sequence (LSTM)
              </h4>
              <div className="mt-4 h-32 rounded-2xl border border-white/10 bg-gradient-to-t from-teal-900/50 to-black/40 p-4">
                <div className="flex h-full items-end gap-1">
                  {Array.from({ length: 24 }).map((_, i) => (
                    <div key={i} className="flex-1 rounded-t bg-white/[0.08]" style={{ height: '12%' }} />
                  ))}
                </div>
                <p className="mt-2 text-center text-[11px] text-slate-500">No temporal sequence captured</p>
              </div>
            </div>

            <div>
              <h4 className="text-xs font-bold uppercase tracking-[0.2em] text-slate-400">
                CNN Feature Extraction (ResNet50 Backbone)
              </h4>
              <div className="mt-4 grid gap-4 md:grid-cols-3">
                {['Texture Entropy', 'Opacification Gradient', 'Feature Sparsity'].map((k) => (
                  <div key={k} className="rounded-2xl border border-white/10 bg-black/30 p-5">
                    <p className="text-[11px] font-bold uppercase tracking-wider text-slate-500">{k}</p>
                    <p className="mt-4 text-4xl font-bold text-teal-200">{EMPTY}</p>
                  </div>
                ))}
              </div>
              <blockquote className="mt-6 rounded-xl border border-teal-400/25 bg-teal-950/30 p-6 text-xs italic leading-relaxed text-slate-500">
                Detailed CNN narrative requires a persisted inference context.
              </blockquote>
            </div>
          </div>
        </GlassCard>

        <GlassCard className="p-6">
          <div className="mb-10 flex flex-wrap items-start justify-between gap-6 border-b border-white/10 pb-8">
            <h3 className="text-xl font-semibold text-white">Class Probabilities</h3>
            <Activity className="h-6 w-6 text-teal-400/60" />
          </div>
          <div className="space-y-6">
            {CLASS_LABELS.map((label) => (
              <div key={label}>
                <div className="flex justify-between text-[11px] font-bold uppercase tracking-wider text-slate-300">
                  <span>{label}</span>
                  <span>{EMPTY}</span>
                </div>
                <div className="mt-2 h-3 overflow-hidden rounded-full bg-black/40 ring-1 ring-white/10">
                  <div className="h-full w-0 rounded-full bg-teal-500/30" />
                </div>
              </div>
            ))}
            <p className="pt-6 text-[11px] font-semibold text-slate-400">CI: {EMPTY}</p>
          </div>
        </GlassCard>
      </div>

      <div className="grid gap-6 xl:grid-cols-12">
        <GlassCard className="p-6 xl:col-span-5">
          <h3 className="mb-8 text-xl font-semibold text-white">Performance Analytics</h3>
          <div className="grid grid-cols-2 gap-5">
            {['Accuracy', 'F1-Score', 'Precision', 'AUC-ROC'].map((k) => (
              <div
                key={k}
                className="rounded-2xl border border-white/10 bg-black/30 p-6 text-center shadow-inner ring-2 ring-teal-500/5"
              >
                <p className="text-[11px] font-bold uppercase tracking-wider text-slate-400">{k}</p>
                <p className="mt-6 text-3xl font-bold text-white">{EMPTY}</p>
              </div>
            ))}
          </div>
          <p className="mt-12 text-[11px] font-bold uppercase tracking-[0.3em] text-slate-500">
            Confusion Matrix (Test Set)
          </p>
          <div className="mt-6 overflow-hidden rounded-2xl border border-white/15 bg-black/40 p-10">
            <div className="grid grid-cols-2 gap-[2px] text-center font-mono text-sm font-semibold text-slate-400 [&>span]:rounded-lg [&>span]:border [&>span]:border-white/10 [&>span]:bg-white/10 [&>span]:py-10">
              <span>{EMPTY}</span>
              <span>{EMPTY}</span>
              <span>{EMPTY}</span>
              <span>{EMPTY}</span>
            </div>
          </div>
        </GlassCard>

        <GlassCard className="flex flex-col p-6 xl:col-span-7">
          <h3 className="mb-4 text-xl font-semibold text-white">Clinical Review</h3>
          <div className="mb-8 flex flex-wrap gap-4">
            <Button variant="primary" className="text-[11px] uppercase tracking-[0.2em]">
              Validate Model Result
            </Button>
            <Button variant="outline" className="text-[11px] uppercase tracking-[0.2em]">
              Flag Inconsistency
            </Button>
            <Button variant="ghost" className="text-[11px] uppercase tracking-[0.2em]">
              Compare With History
            </Button>
          </div>

          <h4 className="mt-4 mb-6 text-[11px] font-bold uppercase tracking-[0.35em] text-slate-500">
            Layer-wise Feature Extraction
          </h4>
          <div className="grow overflow-auto">
            <table className="w-full min-w-[520px] text-left text-xs">
              <thead className="text-[11px] font-bold uppercase tracking-wider text-slate-400">
                <tr>
                  <th className="pb-5 pr-4">Network Layer</th>
                  <th className="pb-5 pr-4">Resolution</th>
                  <th className="pb-5 pr-4">Filter Count</th>
                  <th className="pb-5">Activation</th>
                </tr>
              </thead>
              <tbody>
                {Array.from({ length: 4 }).map((_, i) => (
                  <tr key={i} className="border-t border-white/10">
                    <td className="py-6 pr-4 font-mono text-teal-200">{EMPTY}</td>
                    <td className="py-6 pr-4">{EMPTY}</td>
                    <td className="py-6 pr-4">{EMPTY}</td>
                    <td className="py-6 font-semibold text-white">{EMPTY}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>

          <div className="mt-10 grid gap-5 border-t border-white/10 pt-10 md:grid-cols-2">
            <div className="rounded-2xl border border-red-500/40 bg-gradient-to-br from-red-950/60 to-transparent p-6 ring-1 ring-red-500/35">
              <h5 className="text-[11px] font-black uppercase tracking-[0.35em] text-red-200">Surgery Indicated</h5>
              <p className="mt-4 text-sm leading-relaxed text-red-50/95">{EMPTY}</p>
            </div>
            <div className="rounded-2xl border border-amber-500/35 bg-gradient-to-br from-amber-950/40 to-transparent p-6">
              <h5 className="text-[11px] font-black uppercase tracking-[0.35em] text-amber-200">Follow-up Req.</h5>
              <p className="mt-4 text-sm leading-relaxed text-amber-50/95">{EMPTY}</p>
            </div>
          </div>

          <div className="mt-auto flex justify-end pt-14">
            <Link to="/results">
              <Button variant="outline" className="text-[11px] font-bold uppercase tracking-[0.2em]">
                Back to Summary Results
              </Button>
            </Link>
          </div>
        </GlassCard>
      </div>
    </div>
  )
}
