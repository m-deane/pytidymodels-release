import { useState, useMemo } from 'react';
import {
  Play,
  ChevronDown,
  FileText,
  AlertCircle,
  } from 'lucide-react';
import { Badge } from '../../../components/ui/Badge';

import { useWorkflowStore } from '../../../store/workflowStore';


import { estimateExecutionTime, resolveEffectiveWorkers } from '../../../utils/formulaValidation';

import { validateWorkflowConfig } from './runExecution';

export function ExecutionSection() {
  // The run TRIGGER + live progress + result handoff (Start CTA, progress bar,
  // "Will do" line, RunLedger, Start→View crossfade) live in the persistent
  // <StickyRunBar /> at the bottom of the builder. This section keeps ONLY the
  // read-only Execute detail — the Execution Summary, validation cards, error
  // details, and logs — and re-derives the display values it shows (pure, no
  // side effects; the run handler + pendingRun effect have a single owner in
  // the bar's useRunExecution hook).
  const {
    executionStatus,
    getTotalWorkflows,
    getEstimatedGridSize,
    getCappedFitInfo,
    dataConfig,
    recipes,
    models,
    workflowSetConfig,
    timeSeriesSplitConfig,
    getSelectedFile,
  } = useWorkflowStore();

  // State for collapsible summary (P2 Item 6)
  const [showSummary, setShowSummary] = useState(true);

  const totalWorkflows = getTotalWorkflows();
  const selectedFile = getSelectedFile();
  const enabledModels = models.filter(m => m.enabled);
  const tunableParams = enabledModels.flatMap(m => m.params.filter(p => p.tune));
  const estimatedGridSize = getEstimatedGridSize();
  // The fits the run performs, plus the raw grid product when an enforced Max
  // Grid Size truncates it.
  const fitInfo = getCappedFitInfo();

  // Validate workflow configuration (read-only — feeds the issue badge + cards).
  const validation = useMemo(
    () =>
      validateWorkflowConfig(
        dataConfig,
        models,
        recipes,
        selectedFile,
        timeSeriesSplitConfig,
        workflowSetConfig.tuningMethod,
        workflowSetConfig.fitMode,
        dataConfig.groupColumn,
        workflowSetConfig.minGroupSize,
      ),
    [dataConfig, models, recipes, selectedFile, timeSeriesSplitConfig, workflowSetConfig.tuningMethod, workflowSetConfig.fitMode, workflowSetConfig.minGroupSize]
  );

  // I8: Estimate execution time
  const timeEstimate = useMemo(() => {
    const hasTuning = tunableParams.length > 0;
    return estimateExecutionTime(
      selectedFile?.rows || 1000,
      selectedFile?.columns || 10,
      enabledModels.length,
      workflowSetConfig.cvFolds,
      hasTuning,
      tunableParams.length,
      workflowSetConfig.tuningGridSize,
      estimatedGridSize,
      // F-BL-11: divide the estimate by the resolved parallel-worker count.
      workflowSetConfig.parallelWorkers,
    );
  }, [selectedFile, enabledModels.length, workflowSetConfig.cvFolds, tunableParams.length, workflowSetConfig.tuningGridSize, estimatedGridSize, workflowSetConfig.parallelWorkers]);

  return (
    <fieldset className="w-full min-w-0 space-y-4" data-testid="execution-section">
      {/* Ledger redesign: a fieldset INSIDE the Execute section (no nested Card). */}
      <legend className="text-xs font-semibold uppercase tracking-wider text-[var(--text-muted)] mb-1 flex items-center gap-1.5">
        <Play className="w-3.5 h-3.5" aria-hidden="true" />
        Execution
        {!validation.isValid && (
          <Badge variant="error" size="sm" className="ml-2 normal-case tracking-normal">
            {validation.errors.length} issue{validation.errors.length !== 1 ? 's' : ''}
          </Badge>
        )}
      </legend>
      <div className="space-y-4">
        {/* Collapsible Execution Summary (P2 Item 6 - moved from separate panel) */}
        <div className="border border-[var(--border-secondary)] rounded-lg overflow-hidden">
          <button
            onClick={() => setShowSummary(!showSummary)}
            className="w-full flex items-center justify-between p-3 bg-[var(--bg-tertiary)] hover:bg-[var(--bg-secondary)] transition-colors duration-[var(--motion-fast)] ease-[var(--ease-standard)]"
            aria-expanded={showSummary}
            aria-label={`${showSummary ? 'Hide' : 'Show'} execution summary`}
          >
            <div className="flex items-center gap-2">
              <FileText className="w-4 h-4 text-[var(--text-muted)]" aria-hidden="true" />
              <span className="text-sm font-medium text-[var(--text-primary)]">Execution Summary</span>
            </div>
            <ChevronDown className={`w-4 h-4 text-[var(--text-muted)] transition-transform duration-[var(--motion-base)] ease-[var(--ease-standard)] ${showSummary ? 'rotate-180' : ''}`} aria-hidden="true" />
          </button>
          {showSummary && (
            <div className="p-3 space-y-3 bg-[var(--bg-primary)]">
              {/* F-BL-7: auto-fit grid so the 4-up summary degrades to 2-up
                  when the Execution card is squeezed into the 50/50 Show-Code
                  split (pane-width-aware, no viewport-only breakpoint). */}
              <div
                className="grid gap-3"
                style={{ gridTemplateColumns: 'repeat(auto-fit, minmax(120px, 1fr))' }}
              >
                <div className="p-2 rounded-lg bg-[var(--surface-2)] text-center">
                  <p className="text-xl font-bold text-[var(--accent-text)] tabular-nums">{recipes.length}</p>
                  <p className="text-xs text-[var(--muted)]">Recipes</p>
                </div>
                <div className="p-2 rounded-lg bg-[var(--surface-2)] text-center">
                  <p className="text-xl font-bold text-[var(--accent-text)] tabular-nums">{enabledModels.length}</p>
                  <p className="text-xs text-[var(--muted)]">Models</p>
                </div>
                <div className="p-2 rounded-lg bg-[var(--surface-2)] text-center">
                  <p className="text-xl font-bold text-[var(--info-text)] tabular-nums">{totalWorkflows}</p>
                  <p className="text-xs text-[var(--muted)]">Workflows</p>
                </div>
                <div className="p-2 rounded-lg bg-[var(--surface-2)] text-center">
                  <p className="text-xl font-bold text-[var(--warning-text)] tabular-nums">{tunableParams.length}</p>
                  <p className="text-xs text-[var(--muted)]">Tunable</p>
                </div>
              </div>
              {tunableParams.length > 0 && (
                <div className="p-2 rounded-lg bg-[color-mix(in_srgb,var(--warning)_12%,transparent)] border border-[color-mix(in_srgb,var(--warning)_35%,transparent)]">
                  <p className="text-xs font-medium text-[var(--warning-text)]">
                    {/* The fits the run performs; when an enforced Max Grid
                        Size truncates the grid, the size it was cut from. */}
                    Estimated <span className="tabular-nums">{fitInfo.total.toLocaleString()}</span> model fit{fitInfo.total !== 1 ? 's' : ''}
                    {fitInfo.capped && (
                      <> (grid limited from <span className="tabular-nums">{fitInfo.uncapped.toLocaleString()}</span> by Max Grid Size)</>
                    )}
                    {' '}({totalWorkflows} workflow{totalWorkflows !== 1 ? 's' : ''} × {fitInfo.folds} fold{fitInfo.folds !== 1 ? 's' : ''}{fitInfo.groups > 1 ? `, ${fitInfo.groups} groups` : ''})
                  </p>
                </div>
              )}
              {/* I8: Estimated execution time.
                  L-P3-5: hide the static estimate once execution starts (or
                  relabel the saved figure as "Initial estimate"). Phase 3
                  walkthrough saw "Estimated time: ~11s" sitting next to a
                  live "1m 43s / 3m 4s ETA" counter, which misleads the user
                  into thinking the run is stuck. The progress bar + running
                  ETA take over as the single source of truth. */}
              {enabledModels.length > 0 && executionStatus.status === 'idle' && (
                <div
                  className="p-2 rounded-lg bg-[color-mix(in_srgb,var(--info)_12%,transparent)] border border-[color-mix(in_srgb,var(--info)_35%,transparent)] flex items-center justify-between"
                  data-testid="execution-time-estimate"
                >
                  <p className="text-xs font-medium text-[var(--info-text)] tabular-nums">
                    Estimated time: {timeEstimate.label}
                    {/* F-BL-11: surface the worker divisor so the estimate is
                        explainable when n_jobs > 1. */}
                    {workflowSetConfig.parallelWorkers !== 1 && (
                      <span className="text-[var(--muted)] font-normal"> (÷ {resolveEffectiveWorkers(workflowSetConfig.parallelWorkers)} workers)</span>
                    )}
                  </p>
                  {timeEstimate.seconds > 300 && (
                    <span className="text-xs text-[var(--warning-text)]">Consider reducing models or CV folds</span>
                  )}
                </div>
              )}
              {enabledModels.length > 0 && executionStatus.status === 'running' && (
                <div
                  className="p-2 rounded-lg bg-[color-mix(in_srgb,var(--info)_12%,transparent)] border border-[color-mix(in_srgb,var(--info)_35%,transparent)]"
                  data-testid="execution-time-initial-estimate"
                >
                  <p className="text-xs text-[var(--muted)]">
                    Initial estimate: {timeEstimate.label} — see running counter below for actual progress
                  </p>
                </div>
              )}
              <div className="flex flex-wrap gap-1">
                {enabledModels.map(model => (
                  <Badge key={model.id} variant="outline" size="sm">{model.name}</Badge>
                ))}
              </div>
            </div>
          )}
        </div>

        {/* Validation Errors */}
        {!validation.isValid && executionStatus.status === 'idle' && (
          <div className="p-3 rounded-lg bg-[color-mix(in_srgb,var(--destructive)_10%,transparent)] border border-[color-mix(in_srgb,var(--destructive)_30%,transparent)]" id="execution-errors" role="alert">
            <div className="flex items-start gap-2">
              <AlertCircle className="w-4 h-4 text-[var(--destructive)] flex-shrink-0 mt-0.5" />
              <div className="space-y-1">
                <p className="text-sm font-medium text-[var(--destructive-text)]">Cannot start workflow</p>
                <ul className="text-xs text-[var(--destructive-text)] space-y-0.5">
                  {validation.errors.map((error, i) => (
                    <li key={i}>• {error}</li>
                  ))}
                </ul>
              </div>
            </div>
          </div>
        )}

        {/* Validation Warnings */}
        {validation.isValid && validation.warnings.length > 0 && executionStatus.status === 'idle' && (
          <div className="p-3 rounded-lg bg-[color-mix(in_srgb,var(--warning)_10%,transparent)] border border-[color-mix(in_srgb,var(--warning)_30%,transparent)]" role="alert" aria-live="polite">
            <div className="flex items-start gap-2">
              <AlertCircle className="w-4 h-4 text-[var(--warning)] flex-shrink-0 mt-0.5" />
              <div className="space-y-1">
                <p className="text-sm font-medium text-[var(--warning-text)]">Warnings</p>
                <ul className="text-xs text-[var(--warning-text)] space-y-0.5">
                  {validation.warnings.map((warning, i) => (
                    <li key={i}>• {warning}</li>
                  ))}
                </ul>
              </div>
            </div>
          </div>
        )}

        {/* WF-6: Error details when execution fails */}
        {executionStatus.status === 'failed' && executionStatus.errors.length > 0 && (
          <div className="p-3 rounded-lg bg-[color-mix(in_srgb,var(--destructive)_10%,transparent)] border border-[color-mix(in_srgb,var(--destructive)_30%,transparent)]" role="alert">
            <div className="flex items-start gap-2">
              <AlertCircle className="w-4 h-4 text-[var(--destructive)] flex-shrink-0 mt-0.5" />
              <div className="flex-1 min-w-0">
                <p className="text-sm font-medium text-[var(--destructive-text)] mb-1">Execution Failed</p>
                {executionStatus.errors.map((err, i) => (
                  <p key={i} className="text-xs text-[var(--destructive-text)] break-words font-mono whitespace-pre-wrap">{err}</p>
                ))}
              </div>
            </div>
          </div>
        )}

        {/* Logs */}
        {executionStatus.logs.length > 0 && (
          <div className="p-3 rounded-lg bg-[var(--bg-tertiary)] max-h-40 overflow-y-auto" role="log" aria-live="polite" aria-label="Execution logs">
            <div className="space-y-1 font-mono text-xs">
              {executionStatus.logs.map((log, i) => (
                <p key={i} className="text-[var(--text-muted)]">{log}</p>
              ))}
            </div>
          </div>
        )}
      </div>
    </fieldset>
  );
}

// ============================================
// Export Section Component (P2 Item 9 - moved from AdvancedConfigSection)
// ============================================

