import type { PropsWithChildren } from 'react'
import { cn } from '../../lib/cn'

export function Badge({
  className,
  children,
}: PropsWithChildren<{ className?: string }>) {
  return (
    <span
      className={cn(
        'inline-flex items-center rounded-full border border-white/10 bg-white/5 px-3 py-1 text-[11px] font-semibold uppercase tracking-wider text-slate-300',
        className,
      )}
    >
      {children}
    </span>
  )
}
