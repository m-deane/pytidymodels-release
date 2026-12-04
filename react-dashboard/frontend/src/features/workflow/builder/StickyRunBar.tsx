import { useEffect } from 'react';
import {
  Play,
  AlertCircle,
  AlertTriangle,
  CheckCircle,
  RotateCcw,
  Pause,
  BarChart3,
  ArrowRight,
  } from 'lucide-react';
import { Button } from '../../../components/ui/Button';

import { Badge } from '../../../components/ui/Badge';
import { Spinner } from '../../../components/ui/Spinner';

import { ProgressBar } from '../../../components/ui/ProgressBar';
import { RunLedger } from '../../../components/ui/RunLedger';

import { useWorkflowStore } from '../../../store/workflowStore';

import { useNavigationStore } from '../../../store/navigationStore';

import { useRunExecution } from './runExecution';
import { ExecutePlainSpeak } from './PlainSpeak';
import { ElapsedTime, EstimatedTimeRemaining } from './TimeDisplays';
import { scrollMainToSection } from './sections';
import { sectionForReason } from './sectionForReason';
import { completedLabel, failureLine } from './runFailures';

export function StickyRunBar({ docked = false }: { docked?: boolean } = {}) {
  const {
    executionStatus,
    handleStart,
    handleCancel,
    validation,
    totalWorkflows,
    fitInfo,
    timeEstimate,
    ledgerLevel,
    ledgerBreakdown,
    ledgerNote,
  } = useRunExecution();
  const { resetExecution, setExecutionStatus } = useWorkflowStore();
  const { navigateToModelDetails, navigateToModelComparison } = useNavigationStore();

  // F-BL-14: force the bar to 100% the instant the run is reported completed,
  // regardless of the last scaled fit value (~62%). This closes the freeze
  // window between the service resolving and the post-fetch ticks landing.
  useEffect(() => {
    if (executionStatus.status === 'completed' && executionStatus.progress < 100) {
      setExecutionStatus({ progress: 100 });
    }
  }, [executionStatus.status, executionStatus.progress, setExecutionStatus]);

  const isIdle = executionStatus.status === 'idle';
  const isRunning = executionStatus.status === 'running';
  const isCompleted = executionStatus.status === 'completed';
  // Workflows that failed in a run that otherwise finished: the end state is
  // amber and names each one, so a missing model is never read as a clean run.
  const failures = isCompleted ? executionStatus.failures ?? [] : [];
  const hasFailures = failures.length > 0;

  // R-6: first blocking reason surfaced inline on the disabled Start button.
  const blockingReason = !validation.isValid
    ? validation.errors[0]
    : totalWorkflows === 0
      ? 'Enable at least one model and recipe'
      : undefined;
  const isDisabled = !validation.isValid || totalWorkflows === 0;

  return (
    // Non-docked: the bar pins to the bottom of the config pane via sticky
    // `.run-bar` (index.css). Padding includes the safe-area inset so the
    // Start control sits above the home indicator. It does not also stick
    // under the floating header — that header is the top of the same scroller.
    // Docked (B6): rendered inline at the TOP of the WorkflowSet & Execution
    // panel — drop the sticky `.run-bar` chrome and its edge-bleed, add a
    // bottom rule so it reads as a distinct run zone above the config it
    // triggers. EITHER way `run-action-anchor` is kept so the run controls
    // stay above the M3 run-config dim scrim at full contrast (z-6).
    <div
      className={
        docked
          ? 'run-action-anchor pb-4 mb-2 border-b border-[var(--border-secondary)]'
          : 'run-bar run-action-anchor'
      }
      role="region"
      aria-label="Run workflow"
    >
      {/* IDLE: the mechanically-derived "Will do" line + compact RunLedger sit
          above the dominant Start CTA. Both are computed (no hardcoded numbers)
          and only render before a run. The compact ledger variant keeps the dock
          to a single tight row pairing. */}
      {isIdle && (
        <div className="space-y-1.5 mb-2">
          <div data-testid="will-do-line">
            <ExecutePlainSpeak />
          </div>
          {totalWorkflows > 0 && (
            <RunLedger
              fits={fitInfo.total}
              timeLabel={timeEstimate.label}
              level={ledgerLevel}
              breakdown={ledgerBreakdown}
              note={ledgerNote}
              variant="compact"
            />
          )}
        </div>
      )}

      {/* RUNNING / terminal: live progress with elapsed + ETA + percentage. */}
      {!isIdle && (
        <div className="space-y-1.5 mb-2">
          <div className="flex items-center justify-between text-sm gap-3">
            <span className="text-[var(--text-secondary)] truncate">
              {isRunning
                ? executionStatus.currentWorkflow || 'Training in progress'
                : isCompleted
                  ? completedLabel(failures.length)
                  : executionStatus.status === 'failed'
                    ? 'Failed'
                    : 'Cancelled'}
            </span>
            <div className="flex items-center gap-3 flex-shrink-0">
              {executionStatus.startTime && (
                <ElapsedTime
                  startTime={new Date(executionStatus.startTime)}
                  endTime={executionStatus.endTime ? new Date(executionStatus.endTime) : undefined}
                  running={isRunning}
                />
              )}
              {isRunning && executionStatus.startTime && executionStatus.progress > 5 && (
                <EstimatedTimeRemaining
                  startTime={new Date(executionStatus.startTime)}
                  progress={executionStatus.progress}
                />
              )}
              <span className="text-[var(--text-muted)] tabular-nums">{Math.round(executionStatus.progress)}%</span>
            </div>
          </div>
          {/* a11y: expose the run progress as a labelled progressbar with live
              value so screen readers can announce it (the shared <ProgressBar>
              renders the visual fill only). */}
          <div
            role="progressbar"
            aria-label="Workflow execution progress"
            aria-valuenow={Math.round(executionStatus.progress)}
            aria-valuemin={0}
            aria-valuemax={100}
          >
            <ProgressBar
              value={executionStatus.progress}
              size="md"
              animated={isRunning}
              variant={hasFailures ? 'warning' : 'default'}
            />
          </div>
          {hasFailures && (
            <div
              role="alert"
              data-testid="run-failures"
              className="rounded-md border border-[color-mix(in_srgb,var(--warning)_30%,transparent)] bg-[color-mix(in_srgb,var(--warning)_10%,transparent)] px-3 py-2 text-sm text-[var(--text-primary)]"
            >
              <p className="font-medium">
                {failures.length === 1
                  ? '1 workflow failed and is not in the results.'
                  : `${failures.length} workflows failed and are not in the results.`}
              </p>
              <ul className="mt-1 list-disc pl-4 text-xs text-[var(--text-secondary)]">
                {failures.map((failure, index) => (
                  <li key={`${failure.wflowId}-${index}`}>{failureLine(failure)}</li>
                ))}
              </ul>
              <button
                type="button"
                onClick={() => scrollMainToSection('model')}
                className="shell-hit mt-1 inline-flex items-center text-xs text-[var(--accent-text)] hover:underline"
              >
                Review models →
              </button>
            </div>
          )}
        </div>
      )}

      {/* Action row: the dominant primary slot (left, grows) + secondary controls
          (right). The primary slot REUSES the M3 `.run-action-slot` crossfade —
          Start Workflow ⇄ View Results in the same cell — so the invariant is
          preserved verbatim. Running shows Cancel; terminal states show their
          status badge + Compare / Start over. */}
      <div className="flex flex-wrap items-center gap-x-4 gap-y-2">
        {/* Primary run action: crossfading slot (idle ⇄ completed). */}
        {(isIdle || isCompleted) && (
          <div className="run-action-slot flex-1 min-w-[12rem]">
            <div
              className="run-action-layer w-full"
              data-active={isIdle ? 'true' : undefined}
              aria-hidden={isIdle ? undefined : 'true'}
            >
              <Button
                variant="primary"
                size="lg"
                className="w-full justify-center"
                onClick={handleStart}
                disabled={isDisabled || !isIdle}
                tabIndex={isIdle ? undefined : -1}
                title={blockingReason}
                aria-label="Start workflow execution"
                aria-describedby={!validation.isValid ? "execution-errors" : undefined}
                data-testid="start-workflow"
              >
                <Play className="w-4 h-4 mr-2" />
                Start Workflow
              </Button>
            </div>
            <div
              className="run-action-layer w-full"
              data-active={isCompleted ? 'true' : undefined}
              aria-hidden={isCompleted ? undefined : 'true'}
            >
              <Button
                variant="primary"
                size="lg"
                className="w-full justify-center"
                onClick={() => navigateToModelDetails()}
                tabIndex={isCompleted ? undefined : -1}
                aria-label="View detailed results"
              >
                <BarChart3 className="w-4 h-4 mr-2" />
                View results
              </Button>
            </div>
          </div>
        )}

        {/* Inline blocking-reason note under the disabled Start CTA. */}
        {isIdle && isDisabled && blockingReason && (
          <button
            type="button"
            onClick={() => scrollMainToSection(sectionForReason(blockingReason))}
            data-testid="run-fix-reason"
            className="shell-hit inline-flex items-center basis-full text-left text-xs text-[var(--accent-text)] hover:underline"
          >
            Fix: {blockingReason} →
          </button>
        )}

        {isRunning && (
          <>
            <Button
              variant="outline"
              size="lg"
              onClick={handleCancel}
              aria-label="Cancel workflow execution"
              data-testid="cancel-workflow"
            >
              <Pause className="w-4 h-4 mr-2" />
              Cancel
            </Button>
            <Spinner />
          </>
        )}

        {/* Terminal CTA hierarchy: one dominant "View results" (the crossfade
            slot above), with Compare / Start over demoted to text links. */}
        {(isCompleted || executionStatus.status === 'cancelled' || executionStatus.status === 'failed') && (
          <div className="flex flex-wrap items-center gap-x-4 gap-y-2 ml-auto">
            <Badge
              variant={
                hasFailures
                  ? 'warning'
                  : isCompleted
                    ? 'success'
                    : executionStatus.status === 'cancelled'
                      ? 'warning'
                      : 'error'
              }
              size="sm"
            >
              {hasFailures ? (
                <><AlertTriangle className="w-3 h-3 mr-1" /> {completedLabel(failures.length)}</>
              ) : isCompleted ? (
                <><CheckCircle className="w-3 h-3 mr-1" /> Completed</>
              ) : executionStatus.status === 'cancelled' ? (
                <><Pause className="w-3 h-3 mr-1" /> Cancelled</>
              ) : (
                <><AlertCircle className="w-3 h-3 mr-1" /> Failed</>
              )}
            </Badge>
            {isCompleted && (
              <button
                type="button"
                onClick={navigateToModelComparison}
                className="shell-hit text-sm text-[var(--accent-text)] hover:underline inline-flex items-center gap-1 transition-colors duration-[var(--motion-fast)] ease-[var(--ease-standard)]"
                aria-label="Compare model performance"
              >
                <ArrowRight className="w-3.5 h-3.5" aria-hidden="true" />
                Compare models
              </button>
            )}
            <button
              type="button"
              onClick={resetExecution}
              title="Clears the run state so you can configure and run a new workflow. Your data and config are kept."
              className="shell-hit text-sm text-[var(--muted)] hover:text-[var(--on-surface)] hover:underline inline-flex items-center gap-1 transition-colors duration-[var(--motion-fast)] ease-[var(--ease-standard)]"
              aria-label="Start over — reset workflow run state"
            >
              <RotateCcw className="w-3.5 h-3.5" aria-hidden="true" />
              Start over
            </button>
          </div>
        )}
      </div>
    </div>
  );
}

