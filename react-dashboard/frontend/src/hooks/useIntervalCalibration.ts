/**
 * useIntervalCalibration (R1)
 * ---------------------------
 * Fetches REAL interval-calibration records (yardstick coverage / interval_width
 * / winkler per model+alpha) for a server-backed run. The backend gates the data:
 * `available` is false when the run never computed prediction intervals, so the
 * consuming panel renders nothing rather than fabricating a reliability curve.
 *
 * Only fetches for a genuine server-backed jobId — imported/hydrated client-only
 * results never have a calibration block to fetch.
 */
import { useEffect, useState } from 'react';
import { getIntervalCalibration, type CalibrationRecordDTO } from '../api/conformal';

export interface UseIntervalCalibrationResult {
  records: CalibrationRecordDTO[];
  available: boolean;
  loading: boolean;
  error: string | null;
}

export function useIntervalCalibration(
  jobId: string | undefined | null,
  modelId?: string
): UseIntervalCalibrationResult {
  const requestKey = jobId ? `${jobId}|${modelId ?? ''}` : '';
  const [stored, setStored] = useState<{
    key: string;
    records: CalibrationRecordDTO[];
    available: boolean;
    error: string | null;
  } | null>(null);
  const matches = stored?.key === requestKey && requestKey !== '';
  const records = !requestKey || !matches ? [] : stored?.records ?? [];
  const available = Boolean(requestKey && matches && stored?.available);
  const error = requestKey && matches ? stored?.error ?? null : null;
  const loading = Boolean(requestKey) && !matches;

  useEffect(() => {
    if (!jobId) return undefined;
    const key = `${jobId}|${modelId ?? ''}`;
    let cancelled = false;
    getIntervalCalibration(jobId, modelId)
      .then((res) => {
        if (cancelled) return;
        setStored({
          key,
          records: res.records ?? [],
          available: !!res.available,
          error: null,
        });
      })
      .catch((e) => {
        if (cancelled) return;
        setStored({
          key,
          records: [],
          available: false,
          error: e instanceof Error ? e.message : 'Failed to load calibration',
        });
      });
    return () => {
      cancelled = true;
    };
  }, [jobId, modelId]);

  return { records, available, loading, error };
}
