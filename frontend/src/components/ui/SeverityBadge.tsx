import { cn } from '../../lib/cn'

export type Severity = 'normal' | 'mild' | 'moderate' | 'severe'

const map: Record<Severity, string> = {
  normal:
    'border-emerald-400/35 bg-emerald-500/15 text-emerald-200',
  mild: 'border-amber-400/35 bg-amber-500/15 text-amber-100',
  moderate: 'border-orange-400/35 bg-orange-500/15 text-orange-100',
  severe: 'border-red-400/40 bg-red-500/15 text-red-100',
}

export function SeverityBadge({ level, label }: { level: Severity; label: string }) {
  return (
    <span
      className={cn(
        'inline-flex items-center rounded-lg border px-2.5 py-1 text-[11px] font-bold uppercase tracking-wide',
        map[level],
      )}
    >
      {label}
    </span>
  )
}
