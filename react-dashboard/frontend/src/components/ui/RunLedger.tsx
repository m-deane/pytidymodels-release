/**
 * RunLedger — cost/complexity readout for the Execute panel.
 *
 * Prop contract (Phase A → Phase B shared interface):
 *   fits       – estimated number of model fits
 *   timeLabel  – human-readable time estimate, e.g. "~2 min"
 *   level      – "ok" | "warn" | "high"
 *   breakdown  – optional detail line, e.g. "5 models × 3 folds × 2 seeds"
 *   note       – optional qualifier shown beside the count, e.g. "1 per group"
 *   variant    – "compact" (default inline row) | "full" (slightly larger + breakdown)
 *
 * Colour-blind safety: dot COUNT is the primary signal (2 / 3 / 4 dots).
 * Colour is REDUNDANT — success / warning / destructive tokens are applied only
 * to reinforce the count, never as the sole indicator.
 *
 * Accessibility:
 *   • <span aria-hidden> wraps the decorative dot meter; an sr-only text
 *     label conveys level + count for screen readers.
 *   • font-variant-numeric: tabular-nums on all numeric text (.num).
 *   • prefers-reduced-motion: dots carry no animation (static only).
 *   • All colours are semantic tokens from index.css — zero raw Tailwind hues.
 */

import { clsx } from 'clsx';

/* -------------------------------------------------------------------------- */
/* Types                                                                       */
/* -------------------------------------------------------------------------- */

export type RunLedgerLevel = 'ok' | 'warn' | 'high';
export type RunLedgerVariant = 'compact' | 'full';

export interface RunLedgerProps {
  fits: number;
  timeLabel: string;
  level: RunLedgerLevel;
  breakdown?: string;
  note?: string;
  variant?: RunLedgerVariant;
}

/* -------------------------------------------------------------------------- */
/* Helpers                                                                     */
/* -------------------------------------------------------------------------- */

/** Number of filled dots per level (out of MAX_DOTS). Count is the signal. */
const FILLED_DOTS: Record<RunLedgerLevel, number> = {
  ok: 2,
  warn: 3,
  high: 4,
};
const MAX_DOTS = 4;

/** Token-based colour per level — purely redundant to the dot count. */
const LEVEL_COLOR: Record<RunLedgerLevel, string> = {
  ok: 'text-[var(--success-text)]',
  warn: 'text-[var(--warning-text)]',
  high: 'text-[var(--destructive-text)]',
};

/** Screen-reader label for each level. */
const LEVEL_LABEL: Record<RunLedgerLevel, string> = {
  ok: 'low cost',
  warn: 'moderate cost',
  high: 'high cost',
};

/* -------------------------------------------------------------------------- */
/* DotMeter                                                                    */
/* -------------------------------------------------------------------------- */

interface DotMeterProps {
  level: RunLedgerLevel;
  size?: 'sm' | 'md';
}

function DotMeter({ level, size = 'sm' }: DotMeterProps) {
  const filled = FILLED_DOTS[level];
  const colorClass = LEVEL_COLOR[level];
  const dotClass = clsx(
    'rounded-full inline-block',
    size === 'sm' ? 'w-[6px] h-[6px]' : 'w-2 h-2'
  );

  return (
    <>
      {/* Decorative meter — aria-hidden; sr-only below carries the label. */}
      <span className="inline-flex items-center gap-[3px]" aria-hidden="true">
        {Array.from({ length: MAX_DOTS }, (_, i) => (
          <span
            key={i}
            className={clsx(
              dotClass,
              i < filled
                ? colorClass.replace('text-', 'bg-')   /* filled dot in level colour */
                : 'bg-[var(--surface-2)]'               /* unfilled dot in neutral surface */
            )}
          />
        ))}
      </span>
      {/* Screen-reader text: "●●●○ high cost" */}
      <span className="sr-only">
        {`${filled} of ${MAX_DOTS} — ${LEVEL_LABEL[level]}`}
      </span>
    </>
  );
}

/* -------------------------------------------------------------------------- */
/* RunLedger                                                                   */
/* -------------------------------------------------------------------------- */

export function RunLedger({
  fits,
  timeLabel,
  level,
  breakdown,
  note,
  variant = 'compact',
}: RunLedgerProps) {
  const isCompact = variant === 'compact';

  /* Graceful fallback: if fits somehow is NaN/Infinity, show "—" */
  const fitsKnown = Number.isFinite(fits) && fits >= 0;
  const fitsDisplay = fitsKnown ? fits.toLocaleString() : '—';
  /* "1 fit", "10 fits (1 per group)" */
  const fitsText = `${fitsDisplay} ${fitsKnown && fits === 1 ? 'fit' : 'fits'}${note ? ` (${note})` : ''}`;

  if (isCompact) {
    return (
      <div
        className={clsx(
          'inline-flex items-center gap-2',
          'text-xs text-[var(--muted)]',
          'font-variant-numeric'
        )}
        /* tabular-nums applied via the .num CSS helper class below */
        role="status"
        aria-live="polite"
        aria-label={`Estimated ${fitsText} · ${timeLabel} · ${LEVEL_LABEL[level]}`}
      >
        {/* Fits count */}
        <span className="num text-[var(--on-surface-muted)] font-medium tabular-nums">
          ≈ {fitsText}
        </span>

        {/* Separator */}
        <span className="text-[var(--text-faint)]" aria-hidden="true">·</span>

        {/* Time estimate */}
        <span className="num tabular-nums">{timeLabel}</span>

        {/* Separator */}
        <span className="text-[var(--text-faint)]" aria-hidden="true">·</span>

        {/* Dot meter */}
        <DotMeter level={level} size="sm" />
      </div>
    );
  }

  /* Full variant — slightly larger, with optional breakdown line */
  return (
    <div
      className="flex flex-col gap-1"
      role="status"
      aria-live="polite"
      aria-label={`Estimated ${fitsText} · ${timeLabel} · ${LEVEL_LABEL[level]}`}
    >
      {/* Primary row */}
      <div className="inline-flex items-center gap-2 text-sm">
        {/* Fits count — on-surface-muted, medium weight, tabular */}
        <span className="num text-[var(--on-surface-muted)] font-medium tabular-nums">
          ≈ {fitsText}
        </span>

        {/* Separator */}
        <span className="text-[var(--text-faint)]" aria-hidden="true">·</span>

        {/* Time estimate */}
        <span className="num text-[var(--muted)] tabular-nums">{timeLabel}</span>

        {/* Separator */}
        <span className="text-[var(--text-faint)]" aria-hidden="true">·</span>

        {/* Dot meter (full variant uses slightly larger dots) */}
        <DotMeter level={level} size="md" />
      </div>

      {/* Optional breakdown line */}
      {breakdown && (
        <p className="text-xs text-[var(--muted)] leading-tight m-0">
          {breakdown}
        </p>
      )}
    </div>
  );
}

export default RunLedger;
