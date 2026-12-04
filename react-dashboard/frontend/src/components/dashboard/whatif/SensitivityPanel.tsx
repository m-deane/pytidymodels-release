/**
 * SensitivityPanel Component (E5, 2026-07-04 + FEAT-SENS)
 *
 * One-feature sensitivity for the What-If tab. Supports the legacy prediction
 * sweep plus py_sensitivity methods (pfi / pdp / oat / tornado / elasticity).
 */

import { useMemo, useState, useId } from 'react';
import { Activity, Loader2, AlertCircle, Play } from 'lucide-react';
import { Card, CardHeader, CardContent } from '../../ui/Card';
import { Button } from '../../ui/Button';
import { Select } from '../../ui/Select';
import { Sparkline } from '../../common/Sparkline';
import {
  whatIfImportanceStability,
  whatIfSensitivity,
  type FeatureInfo,
  type ImportanceStabilityResponse,
  type SensitivityResponse,
} from '../../../api/whatif';
import { useWorkflowStore } from '../../../store/workflowStore';
import { asOfBody } from '../../../services/asOf';

function groupsPayload(
  groups: { name: string; members: string[] }[],
): Record<string, string[]> | undefined {
  if (groups.length === 0) return undefined;
  return Object.fromEntries(groups.map((group) => [group.name, group.members]));
}

export interface SensitivityPanelProps {
  workflowId: string;
  modelId?: string;
  /** Group value for nested/grouped fits; omitted for standard/global fits. */
  groupVal?: string;
  /** Feature metadata (used to offer numeric features + seed defaults). */
  features: FeatureInfo[];
  /** Baseline feature values (held constant for every non-varied feature). */
  baselineFeatures: Record<string, unknown>;
  /** Outcome name for axis / table labelling. */
  outcome: string;
  /** When true (e.g. a time-series model), the sweep control is disabled. */
  disabled?: boolean;
}

type SensMethod = 'sweep' | 'pfi' | 'pdp' | 'oat' | 'tornado' | 'elasticity';

const METHOD_OPTIONS: { value: SensMethod; label: string }[] = [
  { value: 'sweep', label: 'Sweep (prediction curve)' },
  { value: 'pfi', label: 'PFI (permutation importance)' },
  { value: 'pdp', label: 'PDP (partial dependence)' },
  { value: 'oat', label: 'OAT (one-at-a-time)' },
  { value: 'tornado', label: 'Tornado' },
  { value: 'elasticity', label: 'Elasticity' },
];

function formatNumber(val: number | null | undefined): string {
  if (val === null || val === undefined || Number.isNaN(val)) return '--';
  if (Math.abs(val) >= 1000) return val.toLocaleString(undefined, { maximumFractionDigits: 2 });
  return val.toFixed(3);
}

export function SensitivityPanel({
  workflowId,
  modelId,
  groupVal,
  features,
  baselineFeatures,
  outcome,
  disabled = false,
}: SensitivityPanelProps) {
  const featureSelectId = useId();
  const methodSelectId = useId();

  const numericFeatures = useMemo(
    () => features.filter((f) => f.type === 'numeric'),
    [features],
  );

  const [method, setMethod] = useState<SensMethod>('sweep');
  const [varyFeature, setVaryFeature] = useState<string>('');
  const [result, setResult] = useState<SensitivityResponse | null>(null);
  const [isLoading, setIsLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [stability, setStability] = useState<ImportanceStabilityResponse | null>(null);
  const [stabilityLoading, setStabilityLoading] = useState(false);
  const [stabilityError, setStabilityError] = useState<string | null>(null);
  const importanceGroups = useWorkflowStore((state) => state.importanceGroups);
  const setImportanceGroups = useWorkflowStore((state) => state.setImportanceGroups);
  const [draftName, setDraftName] = useState('');
  const [draftMembers, setDraftMembers] = useState<string[]>([]);

  const effectiveFeature = varyFeature || numericFeatures[0]?.name || '';
  const needsFeature = method === 'sweep' || method === 'pdp' || method === 'oat';

  const runSensitivity = () => {
    if (!workflowId) return;
    if (needsFeature && !effectiveFeature) return;
    setIsLoading(true);
    setError(null);
    const stored = useWorkflowStore.getState().dataConfig;
    const snapshot = asOfBody(stored.asOf, stored.dateColumn, stored.groupColumn);
    whatIfSensitivity({
      workflow_id: workflowId,
      model_id: modelId || null,
      group_val: groupVal || null,
      method,
      vary_feature: needsFeature ? effectiveFeature : effectiveFeature || null,
      baseline_features: baselineFeatures,
      n_points: 15,
      include_intervals: method === 'sweep',
      alpha: 0.05,
      ...(method === 'pfi' ? { groups: groupsPayload(importanceGroups) } : {}),
      ...(snapshot ?? {}),
    })
      .then((resp) => {
        setResult(resp);
        setError(null);
      })
      .catch((err) => {
        setResult(null);
        setError(err instanceof Error ? err.message : 'Sensitivity analysis failed');
      })
      .finally(() => {
        setIsLoading(false);
      });
  };

  const runStability = () => {
    if (!workflowId) return;
    setStabilityLoading(true);
    setStabilityError(null);
    whatIfImportanceStability({
      workflow_id: workflowId,
      model_id: modelId || null,
      group_val: groupVal || null,
      method: 'pfi',
      n_repeats: 5,
      max_splits: 5,
      groups: groupsPayload(importanceGroups),
    })
      .then((resp) => {
        setStability(resp);
        setStabilityError(null);
      })
      .catch((err) => {
        setStability(null);
        setStabilityError(err instanceof Error ? err.message : 'Fold stability failed');
      })
      .finally(() => {
        setStabilityLoading(false);
      });
  };

  const hasCurve = !!result && (result.kind === 'curve' || !result.kind) && result.predictions.length >= 2;
  const hasScores = !!result && (result.kind === 'scores' || (result.scores && result.scores.length > 0));

  const toggleMember = (name: string) => {
    setDraftMembers((current) =>
      current.includes(name) ? current.filter((item) => item !== name) : [...current, name],
    );
  };

  const addGroup = () => {
    const name = draftName.trim();
    if (!name || draftMembers.length === 0) return;
    const next = importanceGroups.filter((group) => group.name !== name);
    next.push({ name, members: [...draftMembers] });
    setImportanceGroups(next);
    setDraftName('');
    setDraftMembers([]);
  };

  return (
    <Card>
      <CardHeader>
        <div className="flex items-center gap-2 flex-1">
          <Activity className="w-5 h-5" />
          <span className="text-sm font-medium">Feature Sensitivity</span>
        </div>
      </CardHeader>
      <CardContent className="space-y-3">
        <p className="text-xs text-[var(--text-muted)]">
          Run a one-feature prediction sweep or a library sensitivity method
          (PFI / PDP / OAT / tornado / elasticity) on predicted {outcome}.
        </p>

        <div className="ipad-portrait-stack flex items-end gap-3 flex-wrap">
          <div className="ipad-portrait-full flex-1 min-w-[180px]">
            <label
              htmlFor={methodSelectId}
              className="block text-xs font-medium text-[var(--text-secondary)] uppercase tracking-wider mb-1"
            >
              Method
            </label>
            <Select
              id={methodSelectId}
              aria-label="Select sensitivity method"
              value={method}
              onChange={(value) => setMethod(value as SensMethod)}
              options={METHOD_OPTIONS}
            />
          </div>
          <div className="ipad-portrait-full flex-1 min-w-[180px]">
            <label
              htmlFor={featureSelectId}
              className="block text-xs font-medium text-[var(--text-secondary)] uppercase tracking-wider mb-1"
            >
              {needsFeature ? 'Vary feature' : 'Focus feature (optional)'}
            </label>
            <Select
              id={featureSelectId}
              aria-label="Select feature for sensitivity analysis"
              value={effectiveFeature}
              onChange={(value) => setVaryFeature(value)}
              options={numericFeatures.map((f) => ({ value: f.name, label: f.name }))}
            />
          </div>
          <Button
            className="ipad-portrait-full"
            variant="outline"
            size="sm"
            onClick={runSensitivity}
            disabled={
              disabled ||
              isLoading ||
              numericFeatures.length === 0 ||
              (needsFeature && !effectiveFeature)
            }
          >
            {isLoading ? (
              <Loader2 className="w-4 h-4 mr-1 animate-spin" />
            ) : (
              <Play className="w-4 h-4 mr-1" />
            )}
            Run sensitivity
          </Button>
          <Button
            variant="outline"
            size="sm"
            onClick={runStability}
            disabled={stabilityLoading || !workflowId}
          >
            {stabilityLoading ? (
              <Loader2 className="w-4 h-4 mr-1 animate-spin" />
            ) : (
              <Activity className="w-4 h-4 mr-1" />
            )}
            Fold stability
          </Button>
        </div>

        {method === 'pfi' && (
          <div className="space-y-2" data-testid="importance-group-builder">
            <p className="text-xs text-[var(--text-muted)]">
              Group predictors that should be permuted together. Saved groups are reused by Fold stability.
            </p>
            <div className="flex items-end gap-3 flex-wrap">
              <div className="flex-1 min-w-[160px]">
                <label
                  htmlFor={`${methodSelectId}-group-name`}
                  className="block text-xs font-medium text-[var(--text-secondary)] uppercase tracking-wider mb-1"
                >
                  Group name
                </label>
                <input
                  id={`${methodSelectId}-group-name`}
                  aria-label="Importance group name"
                  value={draftName}
                  onChange={(event) => setDraftName(event.target.value)}
                  className="form-control form-hit w-full rounded-md border border-[var(--border-primary)] bg-[var(--bg-tertiary)] px-3 py-2 text-sm"
                />
              </div>
              <Button
                variant="outline"
                size="sm"
                onClick={addGroup}
                disabled={!draftName.trim() || draftMembers.length === 0}
              >
                Add importance group
              </Button>
            </div>
            <div role="group" aria-label="Group members" className="flex flex-wrap gap-3">
              {features.map((feature) => (
                <label key={feature.name} className="form-switch-hit flex items-center gap-1 text-xs">
                  <input
                    type="checkbox"
                    aria-label={`Include ${feature.name} in group`}
                    checked={draftMembers.includes(feature.name)}
                    onChange={() => toggleMember(feature.name)}
                  />
                  {feature.name}
                </label>
              ))}
            </div>
            {importanceGroups.length > 0 && (
              <ul className="space-y-1">
                {importanceGroups.map((group) => (
                  <li key={group.name} className="flex items-center gap-2 text-xs" data-group-name={group.name}>
                    <span className="font-medium">{group.name}</span>
                    <span className="text-[var(--text-muted)]">{group.members.join(', ')}</span>
                    <button
                      type="button"
                      className="text-[var(--text-muted)] underline"
                      aria-label={`Remove group ${group.name}`}
                      onClick={() =>
                        setImportanceGroups(importanceGroups.filter((item) => item.name !== group.name))
                      }
                    >
                      Remove
                    </button>
                  </li>
                ))}
              </ul>
            )}
          </div>
        )}

        {numericFeatures.length === 0 && (
          <p className="text-xs text-[var(--text-muted)]">
            No numeric features available to analyse.
          </p>
        )}

        {stabilityError && (
          <div className="flex items-center gap-2 px-3 py-1.5 rounded bg-[color-mix(in_srgb,var(--destructive)_10%,transparent)] border border-[color-mix(in_srgb,var(--destructive)_30%,transparent)]">
            <AlertCircle className="w-3.5 h-3.5 text-[var(--destructive)] shrink-0" />
            <span className="text-xs text-[var(--destructive-text)] flex-1">{stabilityError}</span>
          </div>
        )}

        {stability && stability.summary.length > 0 && (
          <div className="overflow-x-auto">
            <p className="text-xs text-[var(--text-muted)] mb-1">
              Importance stability across held-out windows ({stability.method})
            </p>
            <table className="w-full text-xs tabular-nums">
              <thead>
                <tr className="text-[var(--text-muted)] text-left">
                  <th className="py-1 pr-4 font-medium">Variable</th>
                  <th className="py-1 pr-4 font-medium">Mean</th>
                  <th className="py-1 pr-4 font-medium">SD</th>
                  <th className="py-1 pr-4 font-medium">Mean rank</th>
                </tr>
              </thead>
              <tbody>
                {stability.summary.map((row) => (
                  <tr
                    key={row.variable}
                    data-kind={row.is_group ? 'group' : 'feature'}
                    className="border-t border-[var(--border)]"
                  >
                    <td className="py-1 pr-4">
                      {row.variable}
                      {row.is_group && (
                        <span className="ml-2 uppercase tracking-wider text-[10px]">group</span>
                      )}
                    </td>
                    <td className="py-1 pr-4">{formatNumber(row.mean)}</td>
                    <td className="py-1 pr-4">{formatNumber(row.sd)}</td>
                    <td className="py-1 pr-4">{formatNumber(row.mean_rank)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}

        {error && (
          <div className="flex items-center gap-2 px-3 py-1.5 rounded bg-[color-mix(in_srgb,var(--destructive)_10%,transparent)] border border-[color-mix(in_srgb,var(--destructive)_30%,transparent)]">
            <AlertCircle className="w-3.5 h-3.5 text-[var(--destructive)] shrink-0" />
            <span className="text-xs text-[var(--destructive-text)] flex-1">{error}</span>
          </div>
        )}

        {hasScores && result?.scores && (
          <div className="overflow-x-auto">
            <table className="w-full text-xs tabular-nums">
              <thead>
                <tr className="text-[var(--text-muted)] text-left">
                  <th className="py-1 pr-4 font-medium">Feature</th>
                  <th className="py-1 pr-4 font-medium">Importance</th>
                  <th className="py-1 pr-4 font-medium">Rank</th>
                </tr>
              </thead>
              <tbody>
                {result.scores.map((row) => (
                  <tr
                    key={row.feature}
                    data-kind={row.is_group ? 'group' : 'feature'}
                    className="border-t border-[var(--border)]"
                  >
                    <td className="py-1 pr-4">
                      {row.feature}
                      {row.is_group && (
                        <span className="ml-2 uppercase tracking-wider text-[10px]">group</span>
                      )}
                    </td>
                    <td className="py-1 pr-4">{formatNumber(row.importance)}</td>
                    <td className="py-1 pr-4">{row.rank ?? '--'}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}

        {hasCurve && result && (
          <div className="space-y-3">
            <div className="flex items-center gap-3">
              <span className="text-xs text-[var(--text-muted)]">
                {result.feature} → predicted {outcome}
              </span>
              <Sparkline data={result.predictions} width={140} height={32} showMinMax />
            </div>

            <div className="overflow-x-auto">
              <table className="w-full text-xs tabular-nums">
                <thead>
                  <tr className="text-[var(--text-muted)] text-left">
                    <th className="py-1 pr-4 font-medium">{result.feature}</th>
                    <th className="py-1 pr-4 font-medium">Predicted {outcome}</th>
                    {result.pred_lower && result.pred_upper && (
                      <th className="py-1 pr-4 font-medium">Interval</th>
                    )}
                  </tr>
                </thead>
                <tbody>
                  {result.values.map((v, i) => (
                    <tr key={`${v}-${i}`} className="border-t border-[var(--border)]">
                      <td className="py-1 pr-4">{formatNumber(v)}</td>
                      <td className="py-1 pr-4">{formatNumber(result.predictions[i])}</td>
                      {result.pred_lower && result.pred_upper && (
                        <td className="py-1 pr-4 text-[var(--text-muted)]">
                          [{formatNumber(result.pred_lower[i])}, {formatNumber(result.pred_upper[i])}]
                        </td>
                      )}
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        )}
      </CardContent>
    </Card>
  );
}
