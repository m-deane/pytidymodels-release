/**
 * Compare-tab as-of labels (R9). Each stored run shows the snapshot it used.
 * A warning appears when those dates differ.
 */
import { mixedAsOfWarning } from '../../services/asOf';

export interface AsOfRun {
  id: string;
  name: string;
  asOf?: { asOfDate: string | null } | null;
}

export function AsOfRunNotice({ runs }: { runs: AsOfRun[] }) {
  if (runs.length === 0) return null;
  const warning = mixedAsOfWarning(runs.map((run) => run.asOf?.asOfDate));
  return (
    <div data-testid="as-of-compare" className="flex flex-wrap items-center gap-2 text-sm">
      {runs.map((run) => (
        <span
          key={run.id}
          data-testid="as-of-run"
          className="rounded-full border border-[var(--border)] bg-[var(--surface-2)] px-2 py-0.5"
        >
          {run.name}: {run.asOf?.asOfDate ? `As of ${run.asOf.asOfDate}` : 'No as-of date'}
        </span>
      ))}
      {warning && (
        <p role="alert" data-testid="as-of-mixed-warning" className="text-[var(--destructive-text)]">
          {warning}
        </p>
      )}
    </div>
  );
}
