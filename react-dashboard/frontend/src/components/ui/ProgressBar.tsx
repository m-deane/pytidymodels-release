import { clsx } from 'clsx';
import { useEffect, useRef } from 'react';

export interface ProgressBarProps {
  value: number;
  max?: number;
  size?: 'sm' | 'md' | 'lg';
  variant?: 'default' | 'success' | 'warning' | 'error';
  showLabel?: boolean;
  labelPosition?: 'inside' | 'outside';
  animated?: boolean;
  striped?: boolean;
  className?: string;
}

const sizeClasses = {
  sm: 'h-1',
  md: 'h-2',
  lg: 'h-4',
};

/**
 * Maps variant → semantic CSS custom-property token (never raw Tailwind hues).
 * Tokens are defined in index.css :root / [data-theme='light'].
 */
const variantTokens: Record<string, string> = {
  default: 'var(--primary)',
  success: 'var(--primary)',
  warning: 'var(--warning)',
  error: 'var(--destructive)',
};

/**
 * Animated shimmer: a single left-to-right sweep (~1.4 s) using the `shimmer`
 * keyframe declared in index.css (background-position -200%→200%).
 * Under prefers-reduced-motion the global `*` block in index.css sets
 * animation-duration: 0.01ms and animation-iteration-count: 1, so the sweep
 * becomes effectively invisible and the static filled bar shows instead.
 * `fill-mode: forwards` keeps the bar filled at the end of the sweep.
 */
function buildShimmerStyle(color: string): React.CSSProperties {
  return {
    backgroundImage: `linear-gradient(
      90deg,
      ${color} 0%,
      color-mix(in srgb, ${color} 70%, transparent) 40%,
      ${color} 60%,
      ${color} 100%
    )`,
    backgroundSize: '200% 100%',
    animation: 'shimmer 1.4s ease-in-out 1 forwards',
  };
}

/**
 * P1-8 — The Ignition.
 *
 * On transition from value < max to value >= max (and variant is not
 * error/warning), we imperatively trigger a one-shot ~400ms brightness/glow
 * flare via the `ignition-fill` keyframe defined in index.css, then settle
 * to a solid --success fill.
 *
 * Implementation: we drive the animation imperatively through a DOM ref so
 * that the flare does not need React state — no cascading renders, no
 * setState-in-effect.  After the animation, we restore a clean inline style.
 *
 * Under prefers-reduced-motion: the global `* { animation-duration: 0.01ms }` in
 * index.css collapses the keyframe to an instant 0.01ms no-op; the settled
 * --success colour is already applied as the static backgroundColor, so the
 * bar simply turns solid green with no visible flash.
 *
 * Public props are identical to before — no required prop added.  The
 * completion signal is derived from value >= max when variant is not
 * warning/error (same logic the caller already uses with `animated`).
 */
export function ProgressBar({
  value,
  max = 100,
  size = 'md',
  variant = 'default',
  showLabel = false,
  labelPosition = 'outside',
  animated = false,
  striped = false,
  className,
}: ProgressBarProps) {
  const percentage = Math.min(Math.max((value / max) * 100, 0), 100);

  // Detect completion: value has reached max and variant is not error/warning.
  const isCompletable = variant !== 'error' && variant !== 'warning';
  const isComplete = isCompletable && value >= max;

  // Choose fill colour: completed → --success; running → variant token.
  const fillColor =
    isComplete ? 'var(--success)' : (variantTokens[variant] ?? variantTokens.default);

  // Build the fill style for the non-flare path.
  const fillStyle: React.CSSProperties = animated
    ? buildShimmerStyle(fillColor)
    : { backgroundColor: fillColor };

  // Ref to the fill <div> so we can imperatively apply the ignition animation.
  const fillRef = useRef<HTMLDivElement>(null);
  // Track previous completion state to detect the leading edge only.
  const prevCompleteRef = useRef(false);
  // Track the cleanup timer so we can cancel it on unmount.
  const timerRef = useRef<ReturnType<typeof setTimeout> | null>(null);

  useEffect(() => {
    const el = fillRef.current;
    if (!el) return;

    // Leading edge: not-complete → complete
    if (isComplete && !prevCompleteRef.current) {
      // Apply ignition-fill animation imperatively on the DOM element.
      // The global prefers-reduced-motion rule in index.css will collapse
      // the duration to 0.01ms — no JS guard required.
      el.style.animation = 'ignition-fill 400ms var(--ease-exit) 1 forwards';

      // After the animation finishes, clear the animation property so future
      // renders don't replay it, and ensure the settled --success fill persists.
      timerRef.current = setTimeout(() => {
        if (fillRef.current) {
          fillRef.current.style.animation = '';
        }
      }, 450);
    }

    prevCompleteRef.current = isComplete;

    return () => {
      if (timerRef.current !== null) {
        clearTimeout(timerRef.current);
      }
    };
  }, [isComplete]);

  return (
    <div className={clsx('w-full', className)}>
      {showLabel && labelPosition === 'outside' && (
        <div className="flex justify-between mb-1">
          <span className="text-xs text-[var(--text-secondary)]">Progress</span>
          <span className="text-xs font-medium num text-[var(--text-primary)]">
            {percentage.toFixed(0)}%
          </span>
        </div>
      )}
      <div
        className={clsx(
          'w-full bg-[var(--bg-tertiary)] rounded-full overflow-hidden',
          sizeClasses[size]
        )}
      >
        <div
          ref={fillRef}
          className={clsx(
            'h-full rounded-full transition-[width] ease-out',
            striped && 'bg-stripes',
            showLabel && labelPosition === 'inside' && size === 'lg' && 'flex items-center justify-center'
          )}
          style={{
            ...fillStyle,
            width: `${percentage}%`,
            transitionDuration: 'var(--motion-slow)',
          }}
        >
          {showLabel && labelPosition === 'inside' && size === 'lg' && (
            <span className="text-xs font-medium num text-[var(--on-primary)]">
              {percentage.toFixed(0)}%
            </span>
          )}
        </div>
      </div>
    </div>
  );
}

export interface StepProgressProps {
  steps: string[];
  currentStep: number;
  className?: string;
}

export function StepProgress({ steps, currentStep, className }: StepProgressProps) {
  return (
    <div className={clsx('w-full', className)}>
      <div className="flex items-center justify-between">
        {steps.map((step, index) => (
          <div key={step} className="flex items-center flex-1 last:flex-none">
            <div className="flex flex-col items-center">
              <div
                className={clsx(
                  'w-8 h-8 rounded-full flex items-center justify-center font-medium text-sm transition-colors',
                  index < currentStep
                    ? 'text-[var(--on-primary)]'
                    : index === currentStep
                    ? 'border-2 text-[var(--accent-text)]'
                    : 'bg-[var(--bg-tertiary)] text-[var(--text-muted)]'
                )}
                style={
                  index < currentStep
                    ? { backgroundColor: 'var(--primary)' }
                    : index === currentStep
                    ? {
                        backgroundColor: 'color-mix(in srgb, var(--primary) 20%, transparent)',
                        borderColor: 'var(--primary)',
                      }
                    : undefined
                }
              >
                {index < currentStep ? (
                  <svg className="w-4 h-4" viewBox="0 0 20 20" fill="currentColor">
                    <path fillRule="evenodd" d="M16.707 5.293a1 1 0 010 1.414l-8 8a1 1 0 01-1.414 0l-4-4a1 1 0 011.414-1.414L8 12.586l7.293-7.293a1 1 0 011.414 0z" clipRule="evenodd" />
                  </svg>
                ) : (
                  index + 1
                )}
              </div>
              <span
                className={clsx(
                  'mt-2 text-xs font-medium',
                  index <= currentStep
                    ? 'text-[var(--text-primary)]'
                    : 'text-[var(--text-muted)]'
                )}
              >
                {step}
              </span>
            </div>
            {index < steps.length - 1 && (
              <div
                className="flex-1 h-0.5 mx-2"
                style={{
                  backgroundColor:
                    index < currentStep ? 'var(--primary)' : 'var(--bg-tertiary)',
                }}
              />
            )}
          </div>
        ))}
      </div>
    </div>
  );
}
