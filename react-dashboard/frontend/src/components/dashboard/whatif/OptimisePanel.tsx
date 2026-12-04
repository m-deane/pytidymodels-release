/**
 * OptimisePanel
 *
 * Prescriptive search, shown on the Optimise tab. The user picks predictors, bounds
 * or levels, and an objective. The panel posts to /api/optimize and shows the
 * best row against the current baseline plus a search-progress sparkline.
 * The setup and the last result are kept per run, model and group in the
 * scenario session store, so they survive a visit to another tab.
 */

import { useEffect, useId, useMemo, useState } from 'react';
import { Loader2, Play, Target } from 'lucide-react';
import { Card, CardHeader, CardContent } from '../../ui/Card';
import { Button } from '../../ui/Button';
import { Select } from '../../ui/Select';
import { Sparkline } from '../../common/Sparkline';
import {
  optimizeInputs,
  type FeatureInfo,
  type OptimizeDecisionBound,
  type OptimizeResponse,
} from '../../../api/whatif';
import { useWorkflowStore } from '../../../store/workflowStore';
import {
  scoringKey,
  useScenarioSessionStore,
  type OptimiseVarDraft,
} from '../../../store/scenarioSessionStore';
import {
  boundedVariableCount,
  changeFromBaseline,
  draftFromFeature,
  onBoundWarning,
  outsideRangeWarning,
  variablesOnBound,
  type OutcomeRange,
} from './optimiseHelpers';

export interface OptimisePanelProps {
  workflowId: string;
  modelId?: string;
  groupVal?: string;
  features: FeatureInfo[];
  baselineFeatures: Record<string, unknown>;
  outcome: string;
  /** Smallest and largest observed outcome of the model's rows, when known. */
  outcomeRange?: OutcomeRange | null;
  disabled?: boolean;
}

type Objective = 'maximize' | 'minimize' | 'target';

type VarDraft = OptimiseVarDraft;

const OBJECTIVE_OPTIONS: { value: Objective; label: string }[] = [
  { value: 'maximize', label: 'Maximise predicted outcome' },
  { value: 'minimize', label: 'Minimise predicted outcome' },
  { value: 'target', label: 'Hit target' },
];

function formatNumber(val: number | null | undefined): string {
  if (val === null || val === undefined || Number.isNaN(val)) return '--';
  if (Math.abs(val) >= 1000) return val.toLocaleString(undefined, { maximumFractionDigits: 2 });
  return val.toFixed(3);
}

/** A change with its sign; "--" when it is not a number. */
function formatSigned(val: number | null): string {
  if (val === null) return '--';
  if (val === 0) return formatNumber(0);
  return `${val > 0 ? '+' : '-'}${formatNumber(Math.abs(val))}`;
}

function formatValue(val: unknown): string {
  if (typeof val === 'number') return formatNumber(val);
  if (val === null || val === undefined) return '--';
  return String(val);
}

export function OptimisePanel({
  workflowId,
  modelId,
  groupVal,
  features,
  baselineFeatures,
  outcome,
  outcomeRange = null,
  disabled = false,
}: OptimisePanelProps) {
  const objectiveId = useId();
  const usable = useMemo(
    () => features.filter((feature) => feature.type !== 'datetime'),
    [features],
  );
  const usableKey = usable
    .map((feature) =>
      [
        feature.name,
        feature.type,
        feature.available === false ? '0' : '1',
        feature.min ?? '',
        feature.max ?? '',
        (feature.categories ?? []).join(','),
      ].join(':'),
    )
    .join('\0');

  // What was kept for this run, model and group, read once on mount. It is
  // used only while the predictors are the ones it was built for.
  const sessionKey = scoringKey(workflowId, modelId, groupVal);
  const saveOptimise = useScenarioSessionStore((s) => s.saveOptimise);
  const [kept] = useState(() => {
    const session = useScenarioSessionStore.getState().optimise[sessionKey];
    return session && session.usableKey === usableKey ? session : null;
  });
  const [drafts, setDrafts] = useState<Record<string, VarDraft>>(kept?.drafts ?? {});
  const [objective, setObjective] = useState<Objective>(kept?.objective ?? 'maximize');
  const [target, setTarget] = useState(kept?.target ?? '');
  const [constraintVar, setConstraintVar] = useState(kept?.constraintVar ?? '');
  const [constraintUb, setConstraintUb] = useState(kept?.constraintUb ?? '');
  const [integers, setIntegers] = useState<Record<string, boolean>>(kept?.integers ?? {});
  const expectedSigns = useWorkflowStore((s) => s.modelConfig.expectedSigns);
  const [result, setResult] = useState<OptimizeResponse | null>(kept?.result ?? null);
  const [resultVars, setResultVars] = useState<Record<string, OptimizeDecisionBound>>(
    kept?.resultVars ?? {},
  );
  const [isLoading, setIsLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const [prevUsableKey, setPrevUsableKey] = useState<string | null>(kept ? usableKey : null);
  if (usableKey !== prevUsableKey) {
    setPrevUsableKey(usableKey);
    const next: Record<string, VarDraft> = {};
    for (const feature of usable) {
      next[feature.name] = draftFromFeature(feature);
    }
    setDrafts(next);
    setResult(null);
    setResultVars({});
    setError(null);
  }

  useEffect(() => {
    saveOptimise(sessionKey, {
      usableKey,
      drafts,
      objective,
      target,
      constraintVar,
      constraintUb,
      integers,
      result,
      resultVars,
    });
  }, [
    saveOptimise,
    sessionKey,
    usableKey,
    drafts,
    objective,
    target,
    constraintVar,
    constraintUb,
    integers,
    result,
    resultVars,
  ]);

  const updateDraft = (name: string, patch: Partial<VarDraft>) => {
    setDrafts((current) => ({
      ...current,
      [name]: { ...current[name], ...patch },
    }));
  };

  const decisionVars = useMemo(() => {
    const spec: Record<string, OptimizeDecisionBound> = {};
    for (const feature of usable) {
      const draft = drafts[feature.name];
      if (!draft?.selected) continue;
      if (feature.type === 'categorical') {
        if (draft.levels.length === 0) continue;
        spec[feature.name] = { type: 'categorical', levels: draft.levels };
        continue;
      }
      const low = Number(draft.low);
      const high = Number(draft.high);
      if (!Number.isFinite(low) || !Number.isFinite(high) || low > high) continue;
      spec[feature.name] = integers[feature.name]
        ? { type: 'integer', low, high }
        : { low, high };
    }
    return spec;
  }, [usable, drafts, integers]);

  const canRun = !disabled && !!workflowId && Object.keys(decisionVars).length > 0 && !isLoading;

  const runOptimise = () => {
    if (!canRun) return;
    setIsLoading(true);
    setError(null);
    const searched = decisionVars;
    optimizeInputs({
      workflow_id: workflowId,
      model_id: modelId || null,
      group_val: groupVal || null,
      baseline: baselineFeatures,
      decision_vars: decisionVars,
      objective,
      target: objective === 'target' && target.trim() !== '' ? Number(target) : undefined,
      constraints: constraintVar && constraintUb.trim() !== '' && Number.isFinite(Number(constraintUb))
        ? [{ coef: { [constraintVar]: 1 }, ub: Number(constraintUb) }]
        : undefined,
      expected_signs: Object.keys(expectedSigns).length > 0 ? expectedSigns : undefined,
      seed: 1,
      max_evals: 80,
    })
      .then((response) => {
        setResult(response);
        setResultVars(searched);
        setError(null);
      })
      .catch((err: unknown) => {
        setResult(null);
        setResultVars({});
        setError(err instanceof Error ? err.message : 'Optimisation failed');
      })
      .finally(() => {
        setIsLoading(false);
      });
  };

  const history = (result?.history ?? [])
    .map((row) => (typeof row.predicted === 'number' ? row.predicted : Number.NaN))
    .filter((value) => Number.isFinite(value));

  const selectedCount = Object.values(drafts).filter((draft) => draft.selected).length;
  const rangeWarning = result
    ? outsideRangeWarning(result.predicted, outcomeRange, outcome, formatNumber)
    : null;
  const boundWarning = result
    ? onBoundWarning(
        variablesOnBound(result.best_inputs, resultVars),
        boundedVariableCount(resultVars),
      )
    : null;

  return (
    <div data-testid="optimise-panel">
      <Card>
        <CardHeader>
          <div className="flex items-center gap-2 flex-1">
            <Target className="w-5 h-5" />
            <span className="text-sm font-medium">Optimise</span>
          </div>
        </CardHeader>
        <CardContent className="space-y-3">
          <p className="text-xs text-[var(--text-muted)]">
            Search the inputs you can change for the best predicted {outcome}. The fitted model
            is not refit. Low and High start at the training range when that range is known.
          </p>

          <div className="ipad-portrait-stack flex items-end gap-3 flex-wrap">
            <div className="ipad-portrait-full flex-1 min-w-[220px]">
              <label
                htmlFor={objectiveId}
                className="block text-xs font-medium text-[var(--text-secondary)] uppercase tracking-wider mb-1"
              >
                Objective
              </label>
              <Select
                id={objectiveId}
                aria-label="Select optimisation objective"
                value={objective}
                onChange={(value) => setObjective(value as Objective)}
                options={OBJECTIVE_OPTIONS}
              />
            </div>
            <Button
              className="ipad-portrait-full"
              variant="outline"
              size="sm"
              data-testid="optimise-run"
              onClick={runOptimise}
              disabled={!canRun}
            >
              {isLoading ? (
                <Loader2 className="w-4 h-4 mr-1 animate-spin" />
              ) : (
                <Play className="w-4 h-4 mr-1" />
              )}
              Run optimisation
            </Button>
          </div>

          {usable.length === 0 && (
            <p className="text-xs text-[var(--text-muted)]">No predictors are available to optimise.</p>
          )}

          {usable.length > 0 && (
            <div data-testid="optimise-which-inputs">
              <h3 className="text-sm font-medium">Which inputs can you change?</h3>
              <p className="text-xs text-[var(--text-muted)]">
                Tick only the inputs you control. An input left unticked stays at its baseline
                value, which is right for anything you cannot set, such as a market price.
                {selectedCount === 0 ? ' Tick at least one input to run the search.' : ''}
              </p>
            </div>
          )}

          <div className="space-y-2">
            {usable.map((feature) => {
              const draft = drafts[feature.name];
              if (!draft) return null;
              const needsBounds =
                feature.type !== 'categorical' &&
                (feature.available === false || feature.min == null || feature.max == null);
              return (
                <div
                  key={feature.name}
                  className="flex flex-wrap items-center gap-3 text-xs border border-[var(--border)] rounded-[var(--radius-md)] px-3 py-2"
                >
                  <label className="form-switch-hit inline-flex items-center gap-2 min-w-[140px]">
                    <input
                      type="checkbox"
                      aria-label={`Include ${feature.name}`}
                      checked={draft.selected}
                      onChange={(event) => updateDraft(feature.name, { selected: event.target.checked })}
                    />
                    <span className="font-medium">{feature.name}</span>
                  </label>
                  {feature.type === 'categorical' ? (
                    <span className="text-[var(--text-muted)]">
                      Levels: {draft.levels.length > 0 ? draft.levels.join(', ') : 'none listed'}
                    </span>
                  ) : (
                    <>
                      <label className="inline-flex items-center gap-1">
                        Low
                        <input
                          aria-label={`${feature.name} low`}
                          className="form-control form-hit w-20 rounded border border-[var(--border)] bg-transparent px-2 py-1"
                          value={draft.low}
                          placeholder={needsBounds ? 'required' : ''}
                          onChange={(event) => updateDraft(feature.name, { low: event.target.value })}
                        />
                      </label>
                      <label className="inline-flex items-center gap-1">
                        High
                        <input
                          aria-label={`${feature.name} high`}
                          className="form-control form-hit w-20 rounded border border-[var(--border)] bg-transparent px-2 py-1"
                          value={draft.high}
                          placeholder={needsBounds ? 'required' : ''}
                          onChange={(event) => updateDraft(feature.name, { high: event.target.value })}
                        />
                      </label>
                      <label className="form-switch-hit inline-flex items-center gap-1">
                        <input
                          type="checkbox"
                          aria-label={`${feature.name} integer`}
                          checked={!!integers[feature.name]}
                          onChange={(event) => setIntegers((current) => ({ ...current, [feature.name]: event.target.checked }))}
                        />
                        Integer
                      </label>
                      {needsBounds && (
                        <span className="text-[var(--text-muted)]">
                          Training range unknown. Enter bounds before including this predictor.
                        </span>
                      )}
                    </>
                  )}
                </div>
              );
            })}
          </div>

          <div className="ipad-portrait-stack flex flex-wrap gap-3 text-xs">
            {objective === 'target' && (
              <label className="inline-flex items-center gap-1">
                Target
                <input
                  aria-label="Optimise target"
                  className="form-control form-hit w-24 rounded border border-[var(--border)] bg-transparent px-2 py-1"
                  value={target}
                  onChange={(event) => setTarget(event.target.value)}
                />
              </label>
            )}
            <label className="inline-flex items-center gap-1">
              Limit an input: keep
              <select
                aria-label="Constraint variable"
                className="form-control form-hit rounded border border-[var(--border)] bg-transparent px-2 py-1"
                value={constraintVar}
                onChange={(event) => setConstraintVar(event.target.value)}
              >
                <option value="">None</option>
                {usable.map((feature) => (
                  <option key={feature.name} value={feature.name}>{feature.name}</option>
                ))}
              </select>
              at or below
              <input
                aria-label="Constraint upper bound"
                className="form-control form-hit w-24 rounded border border-[var(--border)] bg-transparent px-2 py-1"
                value={constraintUb}
                onChange={(event) => setConstraintUb(event.target.value)}
              />
            </label>
          </div>

          {error && <p className="text-xs text-[var(--destructive-text)]">{error}</p>}

          {result && (
            <div className="space-y-2" data-testid="optimise-result">
              {result.converged === false && (
                <p className="text-sm text-[var(--warning-text)]" role="alert">
                  The search did not meet its goal: no feasible decision was found, the solver stopped early, or a target was missed. The row below is the best point evaluated, not a recommended decision.
                </p>
              )}
              <p className="text-sm">
                {result.converged === false ? 'Best evaluated prediction' : 'Predicted'} {outcome}:{' '}
                <span className="font-medium">{formatNumber(result.predicted)}</span>
                <span className="text-[var(--text-muted)]">
                  {' '}
                  (baseline {formatNumber(result.baseline_predicted)}, improvement{' '}
                  {formatNumber(result.improvement)})
                </span>
              </p>
              <p className="text-xs text-[var(--text-muted)]">
                Method {result.method}. {result.n_evals} evaluations.
              </p>
              {rangeWarning && (
                <p className="text-sm text-[var(--warning-text)]" role="alert" data-testid="optimise-range-warning">
                  {rangeWarning}
                </p>
              )}
              {boundWarning && (
                <p className="text-sm text-[var(--warning-text)]" role="alert" data-testid="optimise-bound-warning">
                  {boundWarning}
                </p>
              )}
              <table className="w-full text-xs">
                <thead>
                  <tr className="text-left text-[var(--text-secondary)]">
                    <th className="py-1 pr-3">Predictor</th>
                    <th className="py-1 pr-3">Baseline</th>
                    <th className="py-1 pr-3">Best</th>
                    <th className="py-1">Change</th>
                  </tr>
                </thead>
                <tbody>
                  {Object.keys(result.best_inputs).map((name) => (
                    <tr key={name}>
                      <td className="py-1 pr-3">{name}</td>
                      <td className="py-1 pr-3">{formatValue(baselineFeatures[name])}</td>
                      <td className="py-1 pr-3" data-testid={`optimise-best-${name}`}>
                        {formatValue(result.best_inputs[name])}
                      </td>
                      <td className="py-1" data-testid={`optimise-change-${name}`}>
                        {formatSigned(
                          changeFromBaseline(result.best_inputs[name], baselineFeatures[name]),
                        )}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
              {history.length >= 2 && (
                <figure className="m-0" data-testid="optimise-progress">
                  <Sparkline data={history} width={220} height={48} showMinMax />
                  <figcaption className="text-xs text-[var(--text-muted)]">
                    Search progress: predicted {outcome} at each of the {history.length} points
                    tried, first to last.
                  </figcaption>
                </figure>
              )}
              {result.sign_check?.some((row) => row.contradicts) && (
                <ul className="text-xs list-disc pl-4" data-testid="optimise-sign-check">
                  {result.sign_check.filter((row) => row.contradicts).map((row) => (
                    <li key={row.variable}>{row.variable} contradicts the expected sign</li>
                  ))}
                </ul>
              )}
              {result.warnings.length > 0 && (
                <ul className="text-xs text-[var(--text-muted)] list-disc pl-4">
                  {result.warnings.map((warning) => (
                    <li key={warning}>{warning}</li>
                  ))}
                </ul>
              )}
            </div>
          )}
        </CardContent>
      </Card>
    </div>
  );
}
