/**
 * WhatIfPanel Component
 * Interactive What-If scoring panel: adjust feature values via sliders
 * and see prediction changes in real-time with waterfall delta chart.
 */

import { motion } from 'framer-motion';
import {
  Sliders,
  RotateCcw,
  TrendingUp,
  TrendingDown,
  Minus,
  Loader2,
  AlertCircle,
  RefreshCw,
  Activity,
} from 'lucide-react';
import { Card, CardHeader, CardContent } from '../../ui/Card';
import { Button } from '../../ui/Button';
import { Badge } from '../../ui/Badge';
import { useWhatIfPrediction } from '../../../hooks/useWhatIfPrediction';
import { FeatureSlider } from './FeatureSlider';
import { WaterfallChart } from './WaterfallChart';
import { SensitivityPanel } from './SensitivityPanel';
import { ScoringContextPickers, TimeSeriesModelNotice } from './ScoringContextPickers';
import { scoringGate, type ScoringFeatureCopy } from './ScoringGate';
import { useScoringContext } from './useScoringContext';
import { deltaToShow } from './whatIfHelpers';
import { CollapsiblePanel } from '../../../features/dashboard/model-comparison/CollapsiblePanel';

const WHAT_IF_COPY: ScoringFeatureCopy = {
  name: 'What-If',
  noun: 'What-If analysis',
  enables: 'What-If scoring',
  icon: Sliders,
};

function formatNumber(val: number | null): string {
  if (val === null) return '--';
  if (Math.abs(val) >= 1000) return val.toLocaleString(undefined, { maximumFractionDigits: 2 });
  return val.toFixed(3);
}

function DeltaIndicator({ delta, baselineError }: { delta: number | null; baselineError?: string | null }) {
  // A failed baseline computation must never render identically to a
  // genuine zero-impact result (delta === 0) — that silently drops the
  // failure and reads as a real answer.
  if (baselineError) {
    return (
      <div
        className="flex items-center gap-1 text-[var(--destructive-text)]"
        title={baselineError}
      >
        <AlertCircle className="w-4 h-4" />
        <span className="text-sm">Baseline unavailable</span>
      </div>
    );
  }

  if (delta === null || delta === 0) {
    return (
      <div className="flex items-center gap-1 text-[var(--text-muted)]">
        <Minus className="w-4 h-4" />
        <span className="text-sm">No change</span>
      </div>
    );
  }

  const isPositive = delta > 0;
  return (
    <div className={`flex items-center gap-1 ${isPositive ? 'text-[var(--success-text)]' : 'text-[var(--destructive-text)]'}`}>
      {isPositive ? (
        <TrendingUp className="w-4 h-4" />
      ) : (
        <TrendingDown className="w-4 h-4" />
      )}
      <span className="text-sm font-medium">
        {isPositive ? '+' : ''}
        {formatNumber(delta)}
      </span>
    </div>
  );
}

function PredictionDisplay({
  prediction,
  predictionLower,
  predictionUpper,
  baseline,
  delta,
  baselineError,
  outcome,
  isLoading,
}: {
  prediction: number | null;
  predictionLower: number | null;
  predictionUpper: number | null;
  baseline: number | null;
  delta: number | null;
  baselineError?: string | null;
  outcome: string;
  isLoading: boolean;
}) {
  // WI-B: status accent for the executive-KPI border-left, tied to the delta.
  const kpiAccent = baselineError
    ? 'var(--warning)'
    : delta === null || delta === 0
      ? 'var(--border-strong)'
      : delta > 0
        ? 'var(--success)'
        : 'var(--destructive)';

  return (
    <div className="space-y-4">
      {/* WI-B: executive-KPI treatment — single dominant figure, status
          border-left, label + CI, with the delta surfaced inline below. */}
      <div
        className="rounded-lg border border-[var(--border)] bg-[var(--surface-2)]/40 px-4 py-3"
        style={{ borderLeft: `4px solid ${kpiAccent}` }}
      >
        <p className="text-xs text-[var(--muted)] uppercase tracking-wider mb-1">
          Predicted {outcome}
        </p>
        <div className="relative">
          {isLoading && (
            <div className="absolute inset-0 flex items-center justify-center bg-[var(--surface)]/80 rounded z-10">
              <Loader2 className="w-5 h-5 text-[var(--accent-text)] animate-spin" />
            </div>
          )}
          <motion.p
            key={prediction}
            initial={{ scale: 0.95, opacity: 0.5 }}
            animate={{ scale: 1, opacity: 1 }}
            className="text-4xl font-bold text-[var(--on-surface)] tabular-nums leading-none"
          >
            {formatNumber(prediction)}
          </motion.p>
        </div>
        {/* Confidence interval */}
        {predictionLower !== null && predictionUpper !== null && (
          <p className="text-xs text-[var(--muted)] mt-1.5 tabular-nums">
            95% CI: [{formatNumber(predictionLower)}, {formatNumber(predictionUpper)}]
          </p>
        )}
      </div>

      {/* Delta from baseline */}
      <div className="flex items-center justify-between p-3 rounded-lg bg-[var(--bg-tertiary)]">
        <div>
          <p className="text-xs text-[var(--text-muted)] uppercase tracking-wider">
            vs Baseline
          </p>
          <p className="text-sm text-[var(--text-secondary)] tabular-nums">
            {formatNumber(baseline)}
          </p>
        </div>
        <DeltaIndicator delta={delta} baselineError={baselineError} />
      </div>
    </div>
  );
}

export function WhatIfPanel() {
  // Touch-first devices start the expert panels closed (H-P1-64).
  const coarsePointer =
    typeof window !== 'undefined' &&
    typeof window.matchMedia === 'function' &&
    window.matchMedia('(pointer: coarse)').matches;

  // Which fitted model and group the tab scores against (shared with Optimise).
  const scoring = useScoringContext('whatif');
  const { workflowId, selectedModelId, selectedGroup, isSelectedModelTS } = scoring;

  const {
    features,
    featureValues,
    defaults,
    prediction,
    predictionLower,
    predictionUpper,
    baseline,
    delta,
    baselineError,
    outcome,
    modelId,
    isLoadingMeta,
    isLoadingPrediction,
    error,
    setFeature,
    resetFeatures,
    resetFeature,
    changedFeatures,
    retryPrediction,
  } = useWhatIfPrediction({
    workflowId,
    modelId: selectedModelId,
    groupVal: selectedGroup || undefined,
    retain: true,
  });

  const gate = scoringGate({
    context: scoring,
    feature: WHAT_IF_COPY,
    isLoadingMeta,
    error,
    featureCount: features.length,
    onRetry: retryPrediction,
  });
  if (gate) return gate;
  // Past the gate the run has a backend job.
  if (!workflowId) return null;

  return (
    <div className="ipad-portrait-stack space-y-6">
      {/* Header */}
      <Card>
        <CardHeader>
          <div className="flex items-center gap-2 flex-1">
            <Sliders className="w-5 h-5" />
            What-If Analysis
            {changedFeatures.size > 0 && (
              <Badge variant="info" size="sm">
                {changedFeatures.size} changed
              </Badge>
            )}
          </div>
          <div className="flex items-center gap-2">
            {changedFeatures.size > 0 && (
              <Button
                variant="ghost"
                size="sm"
                onClick={resetFeatures}
              >
                <RotateCcw className="w-4 h-4 mr-1" />
                Reset All
              </Button>
            )}
          </div>
        </CardHeader>
        <CardContent className="py-2 space-y-3">
          <ScoringContextPickers
            context={scoring}
            resolvedModelId={modelId}
            modelAriaLabel="Select model for What-If scoring"
            groupAriaLabel="Select group context for What-If scoring"
          />
          <p className="text-xs text-[var(--text-muted)]">
            Adjust feature values to see how the model prediction changes.
          </p>
          {/* Amber info banner for TS models — replaces the red error */}
          <TimeSeriesModelNotice context={scoring} feature="What-If" />
          {/* Baseline comparison failed even though the primary prediction
              succeeded — surface it explicitly so it is never mistaken for a
              genuine zero-impact ("No change") result. */}
          {baselineError && !error && (
            <div className="flex items-start gap-2 px-3 py-2 rounded-lg bg-[color-mix(in_srgb,var(--warning)_10%,transparent)] border border-[color-mix(in_srgb,var(--warning)_30%,transparent)]">
              <AlertCircle className="w-3.5 h-3.5 text-[var(--warning)] shrink-0 mt-0.5" />
              <div className="flex-1 min-w-0">
                <p className="text-xs text-[var(--warning-text)] font-medium">
                  Baseline comparison could not be computed
                </p>
                <p className="text-xs text-[var(--warning-text)] mt-0.5">
                  The prediction above is real, but the baseline (default feature values) failed to
                  score: {baselineError}. &quot;vs Baseline&quot; and the delta are unavailable, not zero.
                </p>
              </div>
            </div>
          )}
          {/* Red error only for non-TS failures */}
          {error && features.length > 0 && !isSelectedModelTS && (
            <div className="flex items-center gap-2 px-3 py-1.5 rounded bg-[color-mix(in_srgb,var(--destructive)_10%,transparent)] border border-[color-mix(in_srgb,var(--destructive)_30%,transparent)]">
              <AlertCircle className="w-3.5 h-3.5 text-[var(--destructive)] shrink-0" />
              <span className="text-xs text-[var(--destructive-text)] flex-1">{error}</span>
              <button
                onClick={retryPrediction}
                className="flex items-center gap-1 text-xs text-[var(--destructive-text)] hover:text-[var(--destructive-text)] transition-colors shrink-0"
              >
                <RefreshCw className="w-3 h-3" />
                Retry
              </button>
            </div>
          )}
        </CardContent>
      </Card>

      {/* Main content: Features + Prediction */}
      <div className="ipad-portrait-stack ipad-portrait-full grid grid-cols-1 lg:grid-cols-3 gap-6">
        {/* H-P1-62: in coarse portrait the Prediction card is lifted above the
            slider list and pinned, so the value being steered stays on screen. */}
        <style>{`
          @media (pointer: coarse) and (orientation: portrait) {
            .whatif-prediction-rail {
              order: -1;
              position: sticky;
              top: var(--chrome-header, 0px);
              z-index: 10;
            }
          }
        `}</style>
        {/* Left: Feature Sliders (scrollable). Portrait stays one column at lg. */}
        <div className="ipad-portrait-full lg:col-span-2">
          <Card>
            <CardHeader>
              <span className="text-sm font-medium">Features ({features.length})</span>
            </CardHeader>
            <CardContent className="p-2">
              <div className="max-h-[500px] overflow-y-auto overscroll-contain space-y-1 pr-1">
                {features.map((feature) => (
                  <FeatureSlider
                    key={feature.name}
                    feature={feature}
                    value={featureValues[feature.name]}
                    defaultValue={defaults[feature.name]}
                    isChanged={changedFeatures.has(feature.name)}
                    isLoading={isLoadingPrediction}
                    onChange={setFeature}
                    onReset={resetFeature}
                  />
                ))}
              </div>
            </CardContent>
          </Card>
        </div>

        {/* Right: Prediction Display */}
        <div className="whatif-prediction-rail ipad-portrait-full lg:col-span-1">
          <Card>
            <CardHeader>
              <span className="text-sm font-medium">Prediction</span>
            </CardHeader>
            <CardContent>
              <PredictionDisplay
                prediction={prediction}
                predictionLower={predictionLower}
                predictionUpper={predictionUpper}
                baseline={baseline}
                delta={deltaToShow(delta, changedFeatures.size)}
                baselineError={baselineError}
                outcome={outcome}
                isLoading={isLoadingPrediction}
              />
            </CardContent>
          </Card>
        </div>
      </div>

      {/* Bottom: Waterfall Chart */}
      <Card>
        <CardHeader>
          <span className="text-sm font-medium">Feature Contribution Breakdown</span>
          {changedFeatures.size > 0 && (
            <Badge variant="outline" size="sm">
              {changedFeatures.size} feature{changedFeatures.size !== 1 ? 's' : ''} changed
            </Badge>
          )}
        </CardHeader>
        <CardContent>
          <WaterfallChart
            workflowId={workflowId}
            modelId={modelId ?? undefined}
            groupVal={selectedGroup || undefined}
            featureValues={featureValues}
            defaults={defaults}
            changedFeatures={changedFeatures}
            baseline={baseline}
            prediction={prediction}
            baselineError={baselineError}
          />
        </CardContent>
      </Card>

      {/* E5: one-feature sensitivity sweep — wires the previously orphaned
          whatIfSensitivity API. Group context is forwarded so nested/grouped
          fits sweep against the selected group's sub-model. */}
      {/* H-P1-64: the expert panel starts closed on touch (one tap).
          Fine pointers keep it open so desktop is unchanged. Optimise is a
          dashboard tab of its own (features/dashboard/OptimiseTab). */}
      <CollapsiblePanel title="Sensitivity" icon={<Activity className="w-4 h-4" />} defaultOpen={!coarsePointer}>
        <SensitivityPanel
          workflowId={workflowId}
          modelId={selectedModelId}
          groupVal={selectedGroup || undefined}
          features={features}
          baselineFeatures={defaults}
          outcome={outcome}
          disabled={isSelectedModelTS}
        />
      </CollapsiblePanel>
    </div>
  );
}
