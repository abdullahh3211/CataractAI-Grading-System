import { useMemo } from 'react'
import { starBoxShadow } from '../lib/stars'

/** Radial gradient #1A6B7C → #082F37 + three parallax star layers (design notes). */

export function ParallaxStars({ className = '' }: { className?: string }) {
  const layers = useMemo(() => {
    return {
      sm: starBoxShadow(700, 2200, 2200, 42),
      md: starBoxShadow(200, 2200, 2200, 99),
      lg: starBoxShadow(100, 2200, 2200, 7),
    }
  }, [])

  return (
    <div
      className={`pointer-events-none fixed inset-0 -z-10 overflow-hidden ${className}`}
      aria-hidden
    >
      <div
        className="absolute inset-0"
        style={{
          background: 'radial-gradient(ellipse at 50% 0%, #1a6b7c 0%, #082f37 55%, #050a0c 100%)',
        }}
      />
      <div
        className="star-layer star-layer--sm"
        style={{ boxShadow: layers.sm }}
      />
      <div
        className="star-layer star-layer--md"
        style={{ boxShadow: layers.md }}
      />
      <div
        className="star-layer star-layer--lg"
        style={{ boxShadow: layers.lg }}
      />
      <div
        className="star-layer star-layer--sm"
        style={{
          boxShadow: layers.sm,
          top: 2000,
        }}
      />
      <div
        className="star-layer star-layer--md"
        style={{
          boxShadow: layers.md,
          top: 2000,
        }}
      />
      <div
        className="star-layer star-layer--lg"
        style={{
          boxShadow: layers.lg,
          top: 2000,
        }}
      />
    </div>
  )
}
