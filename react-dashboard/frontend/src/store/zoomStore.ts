import { create } from 'zustand';
import { persist } from 'zustand/middleware';

/** Zoom levels offered in the top bar, in percent of the default text size. */
export const ZOOM_LEVELS = [80, 90, 100, 110, 125] as const;
export type ZoomLevel = (typeof ZOOM_LEVELS)[number];
export const DEFAULT_ZOOM: ZoomLevel = 100;

/** Any value that is not one of the offered levels becomes the default. */
export function coerceZoom(value: unknown): ZoomLevel {
  const numeric = typeof value === 'string' && value.trim() !== '' ? Number(value) : value;
  return (ZOOM_LEVELS as readonly unknown[]).includes(numeric) ? (numeric as ZoomLevel) : DEFAULT_ZOOM;
}

interface ZoomState {
  zoom: ZoomLevel;
  setZoom: (zoom: unknown) => void;
}

export const useZoomStore = create<ZoomState>()(
  persist(
    (set) => ({
      zoom: DEFAULT_ZOOM,
      setZoom: (zoom) => set({ zoom: coerceZoom(zoom) }),
    }),
    {
      name: 'ui-zoom',
      partialize: (state) => ({ zoom: state.zoom }),
      merge: (persisted, current) => ({
        ...current,
        zoom: coerceZoom((persisted as { zoom?: unknown } | null | undefined)?.zoom),
      }),
    },
  ),
);
