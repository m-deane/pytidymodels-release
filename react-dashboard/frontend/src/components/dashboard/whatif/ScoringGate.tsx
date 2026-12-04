/**
 * The states in which a scoring panel (What-If, Optimise) cannot show its
 * controls: no run, an imported run, feature metadata still loading, a run of
 * time-series models only, a fitted model that is gone from the server, or
 * metadata that failed to load. Returns null when the panel can render.
 */

import type { ReactNode } from 'react';
import { AlertCircle, Clock, Loader2, RefreshCw, type LucideIcon } from 'lucide-react';

import { EmptyState } from '../../common/EmptyState';
import { NoRunEmptyState } from '../../common/NoRunEmptyState';
import { GO_TO_BUILD_LABEL, OPEN_PAST_RUN_LABEL, goToBuild, goToExperiments } from '../../common/noRunActions';
import { Button } from '../../ui/Button';
import { Card, CardContent } from '../../ui/Card';
import type { ScoringContext } from './useScoringContext';

export interface ScoringFeatureCopy {
  /** Short name used in headings, e.g. "What-If". */
  name: string;
  /** What the panel does, lower case mid-sentence, e.g. "What-If analysis". */
  noun: string;
  /** What a non-time-series model enables, e.g. "What-If scoring". */
  enables: string;
  icon: LucideIcon;
}

export interface ScoringGateProps {
  context: ScoringContext;
  feature: ScoringFeatureCopy;
  isLoadingMeta: boolean;
  error: string | null;
  /** Number of features the metadata call returned. */
  featureCount: number;
  onRetry: () => void;
}

function capitalise(text: string): string {
  return text.charAt(0).toUpperCase() + text.slice(1);
}

export function scoringGate({
  context,
  feature,
  isLoadingMeta,
  error,
  featureCount,
  onRetry,
}: ScoringGateProps): ReactNode {
  const { workflowId, activeResult, allModelsAreTS, isSelectedModelTS } = context;

  // No run at all: the same empty state as every other results tab.
  if (!activeResult) {
    return (
      <NoRunEmptyState
        shows={`This tab offers ${feature.noun} on a fitted model.`}
        icon={feature.icon}
      />
    );
  }
  // BR1: an imported result has no fitted model on the server to score against.
  if (!workflowId) {
    return (
      <Card>
        <CardContent>
          <EmptyState
            title={`${feature.name} needs a live run`}
            description={
              activeResult.isImported
                ? `This result was imported from a file, so there is no fitted model on the server to score against. Run the workflow again, or reopen a past run, to use ${feature.noun}.`
                : `This run has no fitted model on the server to score against. Run the workflow again, or reopen a past run, to use ${feature.noun}.`
            }
            actionLabel={GO_TO_BUILD_LABEL}
            onAction={goToBuild}
            secondaryActionLabel={OPEN_PAST_RUN_LABEL}
            onSecondaryAction={goToExperiments}
            icon={feature.icon}
          />
        </CardContent>
      </Card>
    );
  }

  // Loading metadata
  if (isLoadingMeta) {
    return (
      <Card>
        <CardContent className="py-12">
          <div className="flex flex-col items-center justify-center gap-3">
            <Loader2 className="w-8 h-8 text-[var(--accent-text)] animate-spin" />
            <p className="text-sm text-[var(--text-muted)]">Loading feature metadata...</p>
          </div>
        </CardContent>
      </Card>
    );
  }

  // All available models are time series — the panel is not available at all
  if (allModelsAreTS) {
    return (
      <Card>
        <CardContent className="py-12">
          <div className="flex flex-col items-center justify-center gap-3">
            <Clock className="w-8 h-8 text-[var(--warning)]" />
            <p className="text-sm font-medium text-[var(--text-primary)]">
              {feature.name} Not Available for Time Series Models
            </p>
            <p className="text-xs text-[var(--text-muted)] max-w-md text-center">
              All fitted models use time series engines (ARIMA, Prophet, hybrid boosted, etc.) that
              require temporal context. {capitalise(feature.noun)} only works with standard regression models.
              Re-run the workflow including a non-time-series model (e.g. linear_reg, boost_tree)
              to enable {feature.enables}.
            </p>
          </div>
        </CardContent>
      </Card>
    );
  }

  // No-fitted-workflow gate: when the backend reports the fitted pkl is absent
  // (restored run whose artifact was cleaned up), show a designed empty state
  // rather than a red error banner. This fires when the error contains the
  // canonical backend phrase regardless of whether metadata loaded.
  const isNoFittedWorkflow = !!error && error.toLowerCase().includes('no fitted workflow');

  if (isNoFittedWorkflow && !isSelectedModelTS) {
    return (
      <Card>
        <CardContent>
          <EmptyState
            title={`Re-run Workflow to Enable ${feature.name}`}
            description={`The fitted model artefact for this run is no longer available on the server. Re-execute the workflow to restore the fitted model, then return here for ${feature.noun}.`}
            actionLabel={GO_TO_BUILD_LABEL}
            onAction={goToBuild}
            icon={feature.icon}
          />
        </CardContent>
      </Card>
    );
  }

  // Generic error state (metadata failed to load at all)
  if (error && featureCount === 0 && !isSelectedModelTS) {
    return (
      <Card>
        <CardContent className="py-12">
          <div className="flex flex-col items-center justify-center gap-3">
            <AlertCircle className="w-8 h-8 text-[var(--destructive)]" />
            <p className="text-sm text-[var(--destructive-text)]">{error}</p>
            <p className="text-xs text-[var(--text-muted)] max-w-md text-center">
              {capitalise(feature.noun)} requires a fitted workflow (standard or global mode).
              Nested (per-group) workflows are not supported. Make sure the workflow
              has been executed successfully.
            </p>
            <Button variant="outline" size="sm" onClick={onRetry}>
              <RefreshCw className="w-4 h-4 mr-1" />
              Retry
            </Button>
          </div>
        </CardContent>
      </Card>
    );
  }

  return null;
}
