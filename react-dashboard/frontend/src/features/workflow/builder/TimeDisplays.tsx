import { useState, useEffect, useRef } from 'react';


export function ElapsedTime({ startTime, endTime, running }: { startTime: Date; endTime?: Date; running: boolean }) {
  const [, forceUpdate] = useState(0);

  useEffect(() => {
    if (!running) return;
    const interval = setInterval(() => forceUpdate(n => n + 1), 1000);
    return () => clearInterval(interval);
  }, [running]);

  const elapsed = (endTime || new Date()).getTime() - startTime.getTime();
  const seconds = Math.floor(elapsed / 1000);
  const minutes = Math.floor(seconds / 60);
  const remainingSeconds = seconds % 60;

  return (
    <span className="text-xs text-[var(--text-muted)] font-mono">
      {minutes > 0 ? `${minutes}m ${remainingSeconds}s` : `${seconds}s`}
    </span>
  );
}

// ============================================
// Estimated Time Remaining (I8)
// ============================================

// Display descriptor for the ETA — computed entirely outside render (in the
// tick effect) so render stays pure: no Date.now(), no ref access.
export type EtaDisplay =
  | { kind: 'hidden' }
  | { kind: 'eta'; tone: 'primary' | 'fallback'; approx: boolean; m: number; s: number }
  | { kind: 'elapsed'; m: number; s: number }
  | { kind: 'finishing' }
  | { kind: 'estimating' };

export function EstimatedTimeRemaining({ startTime, progress }: { startTime: Date; progress: number }) {
  // All timing state (now + the anchor refs) lives in the tick effect; render
  // only reads the derived descriptor from state, keeping render pure.
  const [display, setDisplay] = useState<EtaDisplay>({ kind: 'hidden' });

  // Track the previous progress reading to compute interval duration
  const prevRef = useRef<{ progress: number; elapsed: number } | null>(null);
  // Countdown anchor: remaining seconds computed from a SLOW interval (≥5 s)
  // Counts down independently of progress; reset each time a slow interval is observed.
  const anchorRef = useRef<{ remaining: number; at: number } | null>(null);
  // Fallback anchor: set ONCE when the primary countdown expires during a stall.
  // Anchored at a fixed point so it counts down instead of growing.
  const fallbackRef = useRef<{ remaining: number; at: number } | null>(null);

  useEffect(() => {
    const compute = (): EtaDisplay => {
      if (progress <= 0 || progress >= 100) return { kind: 'hidden' };

      const now = Date.now();
      const elapsed = (now - startTime.getTime()) / 1000;

      // When progress ticks forward, measure the interval duration.
      // Only use intervals ≥ 5 s as the rate signal — this ignores the fast
      // setup phase (5 → 60 % in seconds) and only captures the slow fitting.
      if (progress > (prevRef.current?.progress ?? -1) + 0.5) {
        const prev = prevRef.current ?? { progress: 0, elapsed: 0 };
        const dp = progress - prev.progress;
        const dt = elapsed - prev.elapsed;
        prevRef.current = { progress, elapsed };

        // Progress moved — reset the fallback anchor
        fallbackRef.current = null;

        if (dt >= 5 && dp > 0) {
          // Rate from this slow interval → project how long the rest will take
          const rate = dp / dt; // % per second
          const remaining = (100 - progress) / rate;
          anchorRef.current = { remaining, at: now };
        }
      }

      if (anchorRef.current) {
        // Count down from the anchor
        const down = (now - anchorRef.current.at) / 1000;
        const remaining = anchorRef.current.remaining - down;

        if (remaining > 0) {
          return {
            kind: 'eta',
            tone: 'primary',
            approx: false,
            m: Math.floor(remaining / 60),
            s: Math.floor(remaining % 60),
          };
        }

        // Countdown expired but job isn't done.
        // During CV/tuning, progress stalls at ~78% for long periods.
        if (progress > 0 && progress < 95) {
          // Anchor a fallback ETA ONCE from overall rate, then count it down.
          // Don't recompute every frame (which makes ETA grow as elapsed grows).
          if (!fallbackRef.current) {
            const overallRate = progress / elapsed;
            const fallbackRemaining = (100 - progress) / overallRate;
            fallbackRef.current = { remaining: fallbackRemaining, at: now };
          }

          const fbDown = (now - fallbackRef.current.at) / 1000;
          const fbLeft = fallbackRef.current.remaining - fbDown;

          if (fbLeft > 0) {
            return {
              kind: 'eta',
              tone: 'fallback',
              approx: true,
              m: Math.floor(fbLeft / 60),
              s: Math.floor(fbLeft % 60),
            };
          }
          // Both countdowns expired — show elapsed time (no fake projection)
          return {
            kind: 'elapsed',
            m: Math.floor(elapsed / 60),
            s: Math.floor(elapsed % 60),
          };
        }
        return { kind: 'finishing' };
      }

      // No slow interval observed yet — too early to give a meaningful estimate
      if (elapsed < 10) return { kind: 'hidden' };
      return { kind: 'estimating' };
    };

    setDisplay(compute());
    const id = setInterval(() => setDisplay(compute()), 1000);
    return () => clearInterval(id);
  }, [progress, startTime]);

  // --- Render (pure: reads only `display`) ---
  switch (display.kind) {
    case 'eta':
      return (
        <span
          className={
            display.tone === 'primary'
              ? 'text-xs text-[var(--info-text)] font-mono'
              : 'text-xs text-[var(--warning-text)] font-mono'
          }
        >
          ETA: {display.approx ? '~' : ''}
          {display.m > 0 ? `${display.m}m ${display.s}s` : `${display.s}s`}
        </span>
      );
    case 'elapsed':
      return (
        <span className="text-xs text-[var(--warning-text)] font-mono">
          {display.m > 0 ? `${display.m}m ${display.s}s` : `${display.s}s`} elapsed
        </span>
      );
    case 'finishing':
      return <span className="text-xs text-[var(--warning-text)] font-mono">ETA: finishing…</span>;
    case 'estimating':
      return <span className="text-xs text-[var(--info-text)] font-mono">ETA: estimating…</span>;
    case 'hidden':
    default:
      return null;
  }
}

// ============================================
// Formula Validation Indicator (I8)
// ============================================

// FormulaValidationIndicator (I8) now lives in ./recipe/FormulaSurfaces, shared
// verbatim with the RecipeStudio formula panel. Imported at the top of this file.

// ============================================
// Model Compatibility Warnings (I8)
// ============================================

