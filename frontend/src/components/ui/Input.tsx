import type { InputHTMLAttributes } from 'react'
import { cn } from '../../lib/cn'

export function Input({ className, ...props }: InputHTMLAttributes<HTMLInputElement>) {
  return (
    <input
      className={cn(
        'w-full rounded-xl border border-white/10 bg-black/25 px-3.5 py-2.5 text-sm text-slate-100 outline-none ring-teal-400/30 placeholder:text-slate-500 focus:border-teal-400/40 focus:ring-2',
        className,
      )}
      {...props}
    />
  )
}
