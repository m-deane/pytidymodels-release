/**
 * Sparkline - Pure SVG inline sparkline component.
 * Renders a compact line chart suitable for embedding in table cells.
 * Theme-aware default colors: emerald for positive trend, red for negative.
 */

import { useMemo } from 'react';

interface SparklineProps {
  data: number[];
  width?: number;
  height?: number;
  color?: string;
  showMinMax?: boolean;
}

export function Sparkline({
  data,
  width = 80,
  height = 24,
  color,
  showMinMax = false,
}: SparklineProps) {
  const { path, minPoint, maxPoint, resolvedColor } = useMemo(() => {
    if (data.length < 2) {
      return { path: '', minPoint: null, maxPoint: null, resolvedColor: color || '#10b981' };
    }

    const padding = showMinMax ? 4 : 2;
    const plotWidth = width - padding * 2;
    const plotHeight = height - padding * 2;

    const min = Math.min(...data);
    const max = Math.max(...data);
    const range = max - min || 1;

    // Determine trend color if not specified
    const trend = data[data.length - 1] - data[0];
    const autoColor = trend >= 0 ? '#10b981' : '#ef4444';
    const resolvedColor = color || autoColor;

    // Build SVG path
    const points = data.map((val, i) => {
      const x = padding + (i / (data.length - 1)) * plotWidth;
      const y = padding + plotHeight - ((val - min) / range) * plotHeight;
      return { x, y, val };
    });

    const pathD = points
      .map((p, i) => `${i === 0 ? 'M' : 'L'}${p.x.toFixed(1)},${p.y.toFixed(1)}`)
      .join(' ');

    // Find min/max positions
    let minIdx = 0;
    let maxIdx = 0;
    for (let i = 1; i < data.length; i++) {
      if (data[i] < data[minIdx]) minIdx = i;
      if (data[i] > data[maxIdx]) maxIdx = i;
    }

    return {
      path: pathD,
      minPoint: showMinMax ? points[minIdx] : null,
      maxPoint: showMinMax ? points[maxIdx] : null,
      resolvedColor,
    };
  }, [data, width, height, color, showMinMax]);

  if (data.length < 2) {
    return (
      <svg width={width} height={height} className="inline-block align-middle">
        <text
          x={width / 2}
          y={height / 2}
          textAnchor="middle"
          dominantBaseline="central"
          fill="var(--text-muted)"
          fontSize={10}
        >
          -
        </text>
      </svg>
    );
  }

  return (
    <svg width={width} height={height} className="inline-block align-middle">
      <path
        d={path}
        fill="none"
        stroke={resolvedColor}
        strokeWidth={1.5}
        strokeLinecap="round"
        strokeLinejoin="round"
      />
      {minPoint && (
        <circle cx={minPoint.x} cy={minPoint.y} r={2} fill="#ef4444" />
      )}
      {maxPoint && (
        <circle cx={maxPoint.x} cy={maxPoint.y} r={2} fill="#10b981" />
      )}
    </svg>
  );
}
