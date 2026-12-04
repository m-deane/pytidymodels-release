/**
 * ForecastTab — dashboard mount for the h-step future-forecast UI (E1).
 *
 * `ForecastPanel` (components/workflow/ForecastPanel) drives the backend
 * `/api/forecast/*` routes but was never reachable from the app. This wrapper
 * mounts it on the Dashboard: it resolves the active run's backend job id from
 * the results store and hands it to the panel. Imported results (no live
 * backend job) and the no-results case fall through to a guided empty state,
 * mirroring the other dashboard tabs.
 */

import { TrendingUp } from 'lucide-react';
import ForecastPanel from '../../components/workflow/ForecastPanel';
import { useResultsStore } from '../../store/resultsStore';
import { NoRunEmptyState } from '../../components/common/NoRunEmptyState';
import { GO_TO_BUILD_LABEL, OPEN_PAST_RUN_LABEL, goToBuild, goToExperiments } from '../../components/common/noRunActions';
import { EmptyState } from '../../components/common/EmptyState';
import { Card, CardContent } from '../../components/ui/Card';
import { ScoringContextPickers } from '../../components/dashboard/whatif/ScoringContextPickers';
import { useScoringContext } from '../../components/dashboard/whatif/useScoringContext';

export function ForecastTab() {
  // A different run has different models and groups, so the tab starts again
  // on that run's own selection instead of carrying the last run's model id.
  const runKey = useResultsStore((s) => s.getActiveResult()?.id ?? 'none');
  return <ForecastTabBody key={runKey} />;
}

function ForecastTabBody() {
  // The same model and group pickers, names and best-model default as What-If
  // and Optimise (U35), with the Forecast tab's own selection kept per run. A
  // time-series model is as good a choice here as any other.
  const scoring = useScoringContext('forecast', { forecasting: true });
  const { activeResult, selectedModelId, selectedGroup } = scoring;
  // Only server-backed runs have a live job to forecast from; imported results
  // carry no `jobId`.
  const workflowId = scoring.workflowId;

  if (!activeResult) {
    return (
      <NoRunEmptyState
        shows="This tab projects a fitted model forward, h steps ahead, with prediction intervals."
        icon={TrendingUp}
      />
    );
  }

  if (!workflowId) {
    return (
      <Card>
        <CardContent>
          <EmptyState
            title="Forecasting needs a live run"
            description="This result was imported from a file and has no fitted model on the server, so forecasts cannot be generated from it. Run the workflow again, or reopen a past run."
            actionLabel={GO_TO_BUILD_LABEL}
            onAction={goToBuild}
            secondaryActionLabel={OPEN_PAST_RUN_LABEL}
            onSecondaryAction={goToExperiments}
            icon={TrendingUp}
          />
        </CardContent>
      </Card>
    );
  }

  return (
    <div className="ipad-forecast-route space-y-3">
      {(scoring.availableModels.length > 0 || scoring.availableGroups.length > 0) && (
        <Card>
          <CardContent className="py-2">
            <div className="space-y-3" data-testid="forecast-pickers">
              <ScoringContextPickers
                context={scoring}
                resolvedModelId={selectedModelId ?? null}
                modelAriaLabel="Model to forecast with"
                groupAriaLabel="Group to forecast"
              />
            </div>
          </CardContent>
        </Card>
      )}
      <ForecastPanel
        workflowId={workflowId}
        modelId={selectedModelId || undefined}
        group={selectedGroup || undefined}
      />
    </div>
  );
}
