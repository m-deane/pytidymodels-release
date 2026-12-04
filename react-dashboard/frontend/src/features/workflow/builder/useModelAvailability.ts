import { useEffect, useState } from 'react';

import { fetchApi } from '../../../api/client';

/** Per-model result of `GET /api/models/availability`. */
export interface ModelAvailability {
  available: boolean;
  missing_packages: string[];
}

export type ModelAvailabilityMap = Record<string, ModelAvailability>;

/**
 * Which models can actually run in this runtime, from the backend's
 * `importlib.util.find_spec` check. A failed request yields an empty map, so
 * the gallery lists every model with no note rather than hiding anything.
 */
export function useModelAvailability(enabled: boolean): ModelAvailabilityMap {
  const [availability, setAvailability] = useState<ModelAvailabilityMap>({});
  const [loaded, setLoaded] = useState(false);

  useEffect(() => {
    if (!enabled || loaded) return;
    let cancelled = false;
    fetchApi<ModelAvailabilityMap>('/models/availability')
      .then((data) => {
        if (cancelled) return;
        setAvailability(data ?? {});
        setLoaded(true);
      })
      .catch(() => {
        if (!cancelled) setLoaded(true);
      });
    return () => {
      cancelled = true;
    };
  }, [enabled, loaded]);

  return availability;
}

/** "needs prophet" / "needs pymc, arch", or null when the model can run. */
export function missingPackagesNote(entry: ModelAvailability | undefined): string | null {
  if (!entry || entry.available || entry.missing_packages.length === 0) return null;
  return `needs ${entry.missing_packages.join(', ')}`;
}
