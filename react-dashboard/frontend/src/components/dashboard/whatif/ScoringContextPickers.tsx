/**
 * Model and group pickers of a scoring panel (What-If, Optimise, Forecast), plus the
 * notice shown when the selected model is a time-series one. They render the
 * state of `useScoringContext`; the copy that names the panel is passed in.
 */

import { useId } from 'react';
import { ArrowRight, Clock, Trophy, Users } from 'lucide-react';

import { Badge } from '../../ui/Badge';
import { Select } from '../../ui/Select';
import { TS_MODEL_TYPES, type ScoringContext } from './useScoringContext';

export interface ScoringContextPickersProps {
  context: ScoringContext;
  /** Model id the backend resolved, shown when the run has a single model. */
  resolvedModelId: string | null;
  /** Accessible name of the model select. */
  modelAriaLabel: string;
  /** Accessible name of the group select. */
  groupAriaLabel: string;
}

export function ScoringContextPickers({
  context,
  resolvedModelId,
  modelAriaLabel,
  groupAriaLabel,
}: ScoringContextPickersProps) {
  // UX-6 (a11y): stable, unique ids so each control is programmatically associated
  // with its visible <label> via htmlFor/id.
  const modelSelectId = useId();
  const groupSelectId = useId();
  const {
    availableModels,
    wflowModelTypeMap,
    bestModelId,
    selectedModelId,
    setSelectedModelId,
    isSelectedModelTS,
    availableGroups,
    selectedGroup,
    setSelectedGroup,
    forecasting,
    perGroupFits,
  } = context;

  return (
    <>
      {/* MC8: Clear model selector */}
      {availableModels.length > 1 ? (
        <div className="flex items-center gap-3">
          <label
            htmlFor={modelSelectId}
            className="text-xs font-medium text-[var(--text-secondary)] uppercase tracking-wider whitespace-nowrap"
          >
            Model:
          </label>
          {/* WI-C: design-system Select replaces the native <select>. */}
          <div className="flex-1">
            <Select
              id={modelSelectId}
              aria-label={modelAriaLabel}
              value={selectedModelId || ''}
              onChange={(value) => setSelectedModelId(value || undefined)}
              options={availableModels.map((mid) => {
                const isTS = TS_MODEL_TYPES.has(wflowModelTypeMap[mid] ?? '');
                return {
                  value: mid,
                  label: `${mid}${mid === bestModelId ? ' (best)' : ''}${isTS ? ' [time series]' : ''}`,
                };
              })}
            />
          </div>
          {selectedModelId === bestModelId && (forecasting || !isSelectedModelTS) && (
            <Badge variant="success" size="sm">
              <Trophy className="w-3 h-3 mr-1" />
              Best
            </Badge>
          )}
        </div>
      ) : resolvedModelId ? (
        <div className="flex items-center gap-2">
          <span className="text-xs text-[var(--text-muted)]">Model:</span>
          <Badge variant="outline" size="sm">{resolvedModelId}</Badge>
        </div>
      ) : null}
      {/* Group context selector */}
      {availableGroups.length > 0 && (
        <div className="flex items-center gap-3">
          <label
            htmlFor={groupSelectId}
            className="text-xs font-medium text-[var(--text-secondary)] uppercase tracking-wider whitespace-nowrap flex items-center gap-1"
          >
            <Users className="w-3.5 h-3.5" />
            Group:
          </label>
          {/* WI-C: design-system Select replaces the native <select>. */}
          <div className="flex-1">
            <Select
              id={groupSelectId}
              aria-label={groupAriaLabel}
              value={selectedGroup}
              onChange={(value) => setSelectedGroup(value)}
              options={[
                // A forecast is always for one group, and a run fitted per group
                // has no pooled model; otherwise scoring can pool the groups.
                ...(forecasting || perGroupFits
                  ? []
                  : [{ value: '', label: 'All groups (pooled)' }]),
                ...availableGroups.map((g) => ({ value: g, label: g })),
              ]}
            />
          </div>
        </div>
      )}
      {selectedGroup && !forecasting && (
        <p className="text-xs text-[var(--text-muted)] flex items-center gap-1">
          <span className="inline-block w-1.5 h-1.5 rounded-full bg-[var(--accent-text)]" />
          Feature ranges and defaults reflect{' '}
          <span className="text-[var(--text-secondary)] font-medium">{selectedGroup}</span>{' '}
          training data.
        </p>
      )}
    </>
  );
}

/** Amber notice for a selected time-series model, with a one-click switch. */
export function TimeSeriesModelNotice({
  context,
  feature,
}: {
  context: ScoringContext;
  /** Panel name used in the heading, e.g. "What-If". */
  feature: string;
}) {
  const { isSelectedModelTS, bestNonTsModelId, setSelectedModelId } = context;
  if (!isSelectedModelTS) return null;
  return (
    <div className="flex items-start gap-2 px-3 py-2 rounded-lg bg-[color-mix(in_srgb,var(--warning)_10%,transparent)] border border-[color-mix(in_srgb,var(--warning)_30%,transparent)]">
      <Clock className="w-3.5 h-3.5 text-[var(--warning)] shrink-0 mt-0.5" />
      <div className="flex-1 min-w-0">
        <p className="text-xs text-[var(--warning-text)] font-medium">
          Time series model — {feature} not supported
        </p>
        <p className="text-xs text-[var(--warning-text)] mt-0.5">
          This model requires a date sequence to predict. Select a non-time-series model from the dropdown above.
        </p>
        {bestNonTsModelId && (
          <button
            onClick={() => setSelectedModelId(bestNonTsModelId)}
            className="flex items-center gap-1 mt-1.5 text-xs text-[var(--warning-text)] hover:text-[var(--warning-text)] transition-colors"
          >
            <ArrowRight className="w-3 h-3" />
            Switch to {bestNonTsModelId}
          </button>
        )}
      </div>
    </div>
  );
}
