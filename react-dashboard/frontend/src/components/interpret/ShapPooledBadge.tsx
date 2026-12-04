/**
 * "pooled · all groups" badge for a SHAP card whose rows come from the pooled
 * model (see ./shapPooled). Hovering it gives the one-sentence explanation.
 */
import { Badge } from '../ui/Badge';
import { POOLED_SHAP_LABEL, pooledShapNote, type PooledShapFlags } from './shapPooled';

export function ShapPooledBadge({
  flags,
  group,
}: {
  flags: PooledShapFlags | null | undefined;
  group?: string;
}) {
  if (!flags?.pooled) return null;
  return (
    <span title={pooledShapNote(flags, group) ?? undefined} className="inline-flex">
      <Badge variant="info" size="sm" className="whitespace-nowrap">
        {POOLED_SHAP_LABEL}
      </Badge>
    </span>
  );
}
