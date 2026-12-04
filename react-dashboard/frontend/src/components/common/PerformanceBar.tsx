/**
 * PerformanceBar - Horizontal bar showing relative performance (0-100% of best model).
 * Color gradient from red (worst) through yellow to emerald (best).
 * Shows numeric value on hover.
 */

import { useState } from 'react';

interface PerformanceBarProps {
  /** Performance value 0-100 (percentage of best model) */
  value: number;
  /** Width of the bar in pixels */
  width?: number;
  /** Height of the bar in pixels */
  height?: number;
  /** Label to show on hover (defaults to value%) */
  label?: string;
}

/** Interpolate color from red (0) -> yellow (50) -> emerald (100) */
function getBarColor(pct: number): string {
  const clamped = Math.max(0, Math.min(100, pct));
  if (clamped <= 50) {
    // Red (#ef4444) -> Yellow (#eab308)
    const t = clamped / 50;
    const r = Math.round(239 + (234 - 239) * t);
    const g = Math.round(68 + (179 - 68) * t);
    const b = Math.round(68 + (8 - 68) * t);
    return `rgb(${r}, ${g}, ${b})`;
  } else {
    // Yellow (#eab308) -> Emerald (#10b981)
    const t = (clamped - 50) / 50;
    const r = Math.round(234 + (16 - 234) * t);
    const g = Math.round(179 + (185 - 179) * t);
    const b = Math.round(8 + (129 - 8) * t);
    return `rgb(${r}, ${g}, ${b})`;
  }
}

export function PerformanceBar({
  value,
  width = 80,
  height = 8,
  label,
}: PerformanceBarProps) {
  const [hovered, setHovered] = useState(false);
  const clamped = Math.max(0, Math.min(100, value));
  const fillWidth = (clamped / 100) * width;
  const barColor = getBarColor(clamped);
  const displayLabel = label || `${clamped.toFixed(1)}%`;

  return (
    <div
      className="relative inline-flex items-center gap-1"
      onMouseEnter={() => setHovered(true)}
      onMouseLeave={() => setHovered(false)}
    >
      <div
        className="rounded-full overflow-hidden"
        style={{
          width,
          height,
          backgroundColor: 'var(--bg-tertiary, #1e293b)',
        }}
      >
        <div
          className="h-full rounded-full transition-[width] duration-300"
          style={{
            width: fillWidth,
            backgroundColor: barColor,
          }}
        />
      </div>
      {hovered && (
        <span
          className="absolute -top-6 left-1/2 -translate-x-1/2 px-1.5 py-0.5 rounded text-xs font-medium whitespace-nowrap z-10"
          style={{
            backgroundColor: 'var(--bg-secondary, #334155)',
            color: 'var(--text-primary, #f1f5f9)',
            border: '1px solid var(--border-primary, #475569)',
          }}
        >
          {displayLabel}
        </span>
      )}
    </div>
  );
}
