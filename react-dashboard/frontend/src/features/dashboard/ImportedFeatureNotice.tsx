import { AlertCircle } from 'lucide-react';

/**
 * BR1: explicit notice shown in place of a server-dependent feature (SHAP, PDP/
 * relationships, prediction intervals) when the active result was loaded from a
 * JSON export and has no backend job. The feature genuinely cannot run — these
 * compute on the live fitted model server-side — so we tell the user instead of
 * firing a request that 404s.
 */
export function ImportedFeatureNotice({ feature }: { feature: string }) {
  return (
    <div className="flex flex-col items-center justify-center py-12 text-center text-[var(--text-muted)]">
      <AlertCircle className="w-10 h-10 mb-3 text-[var(--warning)]" />
      <p className="text-sm font-medium text-[var(--warning-text)] mb-1">
        {feature} is unavailable for imported results
      </p>
      <p className="text-xs max-w-md">
        This result was loaded from a JSON export, so there is no live model on
        the backend to compute {feature.toLowerCase()} from. Re-run the workflow
        (or open a result restored from history) to use this feature. Tables,
        charts, comparison and the leaderboard work from the imported data.
      </p>
    </div>
  );
}
