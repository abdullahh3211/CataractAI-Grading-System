import type { ReactNode } from 'react'
import { cn } from '../lib/cn'

export function PageHeading({
  kicker,
  title,
  right,
}: {
  kicker?: string
  title: string
  right?: ReactNode
}) {
  return (
    <header className="mb-8 flex flex-col gap-4 sm:flex-row sm:items-center sm:justify-between">
      <div>
        {kicker ? (
          <p className="mb-2 text-[10px] font-bold uppercase tracking-[0.35em] text-slate-500">
            {kicker}
          </p>
        ) : null}
        <h1 className="text-2xl font-semibold tracking-tight text-white md:text-3xl">{title}</h1>
      </div>
      {right ? <div className="shrink-0">{right}</div> : null}
    </header>
  )
}

export function Divider({ className }: { className?: string }) {
  return <div className={cn('h-px bg-gradient-to-r from-transparent via-white/15 to-transparent', className)} />
}
