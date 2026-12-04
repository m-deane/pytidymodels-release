/**
 * Optimise tab: search a fitted model's predictors, within bounds, for the
 * inputs that give the best predicted outcome. The model is never refit.
 *
 * The panel moved here from What-If. It keeps its own model and group
 * selection (the same pickers and selection hook as What-If, called again
 * here), and its baseline is the model's default feature values: training
 * medians and most frequent levels, the values What-If starts from.
 */

import { useMemo } from 'react';
import { Target } from 'lucide-react';

import { OptimisePanel } from '../../components/dashboard/whatif/OptimisePanel';
import {
  ScoringContextPickers,
  TimeSeriesModelNotice,
} from '../../components/dashboard/whatif/ScoringContextPickers';
import { scoringGate, type ScoringFeatureCopy } from '../../components/dashboard/whatif/ScoringGate';
import { useScoringContext } from '../../components/dashboard/whatif/useScoringContext';
import { Card, CardContent, CardHeader } from '../../components/ui/Card';
import { useWhatIfPrediction } from '../../hooks/useWhatIfPrediction';
import { observedOutcomeRange } from '../../components/dashboard/whatif/optimiseHelpers';
import { scoringKey } from '../../store/scenarioSessionStore';

const OPTIMISE_COPY: ScoringFeatureCopy = {
  name: 'Optimise',
  noun: 'optimisation',
  enables: 'optimisation',
  icon: Target,
};

export function OptimiseTab() {
  // Which fitted model and group the search runs against (the tab's own).
  const scoring = useScoringContext('optimise');
  const { workflowId, selectedModelId, selectedGroup, isSelectedModelTS, activeResult } = scoring;
  // The outcomes the model has seen, to check a search result against.
  const outputs = activeResult?.outputs;
  const outcomeRange = useMemo(
    () => observedOutcomeRange(outputs ?? [], selectedModelId, selectedGroup || null),
    [outputs, selectedModelId, selectedGroup],
  );

  // Feature metadata and baseline (default) values only: nothing is scored here.
  const { features, defaults, outcome, modelId, isLoadingMeta, error, retryPrediction } =
    useWhatIfPrediction({
      workflowId,
      modelId: selectedModelId,
      groupVal: selectedGroup || undefined,
      predict: false,
    });

  const gate = scoringGate({
    context: scoring,
    feature: OPTIMISE_COPY,
    isLoadingMeta,
    error,
    featureCount: features.length,
    onRetry: retryPrediction,
  });
  if (gate) return gate;
  // Past the gate the run has a backend job.
  if (!workflowId) return null;

  return (
    <div className="ipad-portrait-stack space-y-6" data-testid="optimise-tab">
      <Card>
        <CardHeader>
          <div className="flex items-center gap-2 flex-1">
            <Target className="w-5 h-5" />
            Model and baseline
          </div>
        </CardHeader>
        <CardContent className="py-2 space-y-3">
          <ScoringContextPickers
            context={scoring}
            resolvedModelId={modelId}
            modelAriaLabel="Select model to optimise"
            groupAriaLabel="Select group context for optimisation"
          />
          <p className="text-xs text-[var(--text-muted)]">
            The search starts from the model&apos;s baseline: each predictor at its training median
            (or most frequent level). Predictors left out of the search stay at that value.
          </p>
          <TimeSeriesModelNotice context={scoring} feature="Optimise" />
          {error && features.length > 0 && !isSelectedModelTS && (
            <p className="text-xs text-[var(--destructive-text)]" role="alert">
              {error}
            </p>
          )}
        </CardContent>
      </Card>

      <OptimisePanel
        key={scoringKey(workflowId, selectedModelId, selectedGroup || undefined)}
        workflowId={workflowId}
        modelId={selectedModelId}
        groupVal={selectedGroup || undefined}
        features={features}
        baselineFeatures={defaults}
        outcome={outcome}
        outcomeRange={outcomeRange}
        disabled={isSelectedModelTS}
      />
    </div>
  );
}
