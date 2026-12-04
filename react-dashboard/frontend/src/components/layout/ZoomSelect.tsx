/**
 * Zoom setting for the top bar.
 *
 * The type scale and the Tailwind sizes are rem-based, so the root font size
 * scales text and controls on every page. The chosen level is kept in
 * localStorage (`ui-zoom`).
 *
 * The root font size is set from this component, not at module load: the
 * Spatial Hub shares the same entry module and has its own sizing.
 */
import { useLayoutEffect } from 'react';

import { DEFAULT_ZOOM, ZOOM_LEVELS, useZoomStore } from '../../store/zoomStore';

export function ZoomSelect() {
  const zoom = useZoomStore((state) => state.zoom);
  const setZoom = useZoomStore((state) => state.setZoom);

  useLayoutEffect(() => {
    const root = document.documentElement;
    root.style.fontSize = zoom === DEFAULT_ZOOM ? '' : `${zoom}%`;
    return () => {
      root.style.fontSize = '';
    };
  }, [zoom]);

  return (
    <select
      aria-label="Zoom"
      title="Zoom (text and controls)"
      value={String(zoom)}
      onChange={(event) => setZoom(event.target.value)}
      className="shell-hit flex-shrink-0 rounded-[var(--radius-md)] border border-[var(--border)] bg-[var(--surface-2)] px-1.5 py-1.5 text-[length:var(--text-xs)] font-medium tabular-nums text-[var(--on-surface-muted)] transition-colors hover:text-[var(--on-surface)] focus:outline-none focus-visible:ring-2 focus-visible:ring-[var(--ring)]"
    >
      {ZOOM_LEVELS.map((level) => (
        <option key={level} value={String(level)}>
          {level}%
        </option>
      ))}
    </select>
  );
}
