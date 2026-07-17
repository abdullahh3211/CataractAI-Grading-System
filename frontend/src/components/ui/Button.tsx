import type { ButtonHTMLAttributes } from 'react'
import { cn } from '../../lib/cn'

type Variant = 'primary' | 'ghost' | 'danger' | 'outline'

export function Button({
  className,
  variant = 'primary',
  ...props
}: ButtonHTMLAttributes<HTMLButtonElement> & { variant?: Variant }) {
  const base =
    'btn-press inline-flex items-center justify-center gap-2 rounded-xl px-4 py-2.5 text-sm font-semibold tracking-wide disabled:opacity-40'
  const styles: Record<Variant, string> = {
    primary:
      'border border-teal-400/30 bg-gradient-to-b from-cataract-teal to-teal-900 text-white shadow-[0_4px_24px_rgba(26,107,124,0.45)] hover:brightness-105',
    ghost: 'border border-transparent bg-white/5 text-slate-100 hover:bg-white/10',
    danger: 'border border-red-400/40 bg-red-950/60 text-red-100 hover:bg-red-900/60',
    outline:
      'border border-white/15 bg-transparent text-slate-100 hover:border-teal-300/40 hover:bg-white/5',
  }
  return <button type="button" className={cn(base, styles[variant], className)} {...props} />
}
