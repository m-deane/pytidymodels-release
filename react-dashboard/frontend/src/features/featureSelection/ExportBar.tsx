/**
 * Export the run: CSV of (column, per-method kept flag, n_kept) and the recipe
 * code of every ok method.
 *
 * A per-group run exports three CSVs instead (long: group, method, feature,
 * kept/dropped, score; the group x feature matrix; the cross-group
 * consensus), copies the viewed group's recipe code, and "Apply" applies the
 * features kept in at least k of G groups.
 *
 * "Apply" writes `outcome ~ kept` into the workflow's first recipe. A pooled
 * run applies the columns the consensus table shows (kept by at least the
 * chosen number of methods, a majority unless changed). The button states the
 * count and the rule; a click shows the recipe's formula now and after, and
 * nothing is written until that is confirmed. The replaced formula is kept
 * for Undo. Apply is offered only when the page's dataset is
 * the one loaded on the Data tab and the workflow's outcome, if set, is the
 * page's outcome; otherwise the button is disabled and the reason shown.
 */

import { useState } from 'react';
import { isPerGroupResult } from '../../api/featureSelection';
import { useCrossGroupK, useFeatureSelectionStore, useViewResult } from './featureSelectionStore';
import { resolvedRoles } from '../../store/columnRoles';
import { useWorkflowStore } from '../../store/workflowStore';
import {
  applyBlockReason,
  applyButtonLabel,
  applyFormula,
  planApply,
  plural,
  resolveMinVotes,
  collectRecipeCode,
  crossGroupCsv,
  groupVotesRuleText,
  groupMatrixCsv,
  perGroupLongCsv,
  resultsFileStem,
  resultsToCsv,
  isVotingResult,
} from './helpers';

const BUTTON_CLASS =
  'shell-btn-sm rounded-md border border-[var(--border-primary)] bg-[var(--bg-secondary)] px-3 py-1.5 text-xs font-medium text-[var(--text-primary)] hover:bg-[var(--bg-hover)] disabled:opacity-50';

function downloadText(text: string, name: string): void {
  const blob = new Blob([text], { type: 'text/csv;charset=utf-8' });
  const url = URL.createObjectURL(blob);
  const anchor = document.createElement('a');
  anchor.href = url;
  anchor.download = name;
  document.body.appendChild(anchor);
  anchor.click();
  anchor.remove();
  URL.revokeObjectURL(url);
}

type Feedback = { kind: 'ok' | 'error'; text: string } | null;

export function ExportBar() {
  const rawResult = useFeatureSelectionStore((s) => s.runResult);
  const runResult = useViewResult();
  const fileName = useFeatureSelectionStore((s) => s.fileName);
  const [feedback, setFeedback] = useState<Feedback>(null);
  /** The formula preview is open, waiting for the user to confirm or cancel. */
  const [confirming, setConfirming] = useState(false);
  /** The last Apply: the recipe it wrote, what it wrote and what it replaced. */
  const [undo, setUndo] = useState<{ recipeId: string; previous: string; applied: string } | null>(null);
  const firstRecipe = useWorkflowStore((s) => s.recipes[0]);
  const perGroupResult = isPerGroupResult(rawResult) ? rawResult : null;
  const crossK = useCrossGroupK(perGroupResult);
  const groupMinVotes = useFeatureSelectionStore((s) => s.groupMinVotes);
  const minVotes = useFeatureSelectionStore((s) => s.minVotes);
  const fileId = useFeatureSelectionStore((s) => s.fileId);
  const outcome = useFeatureSelectionStore((s) => s.outcome);
  const workflowConfig = useWorkflowStore((s) => s.dataConfig);
  const workflowFiles = useWorkflowStore((s) => s.files);
  const workflowFileId = workflowConfig.selectedFileId;
  const workflowOutcome = resolvedRoles(workflowConfig).outcomeColumn ?? null;
  const workflowFileName = workflowFiles.find((f) => f.id === workflowFileId)?.name ?? null;
  const applyBlocked = applyBlockReason({
    fileId,
    outcome,
    workflowFileId,
    workflowFileName,
    workflowOutcome,
  });

  const hasOk = runResult?.results.some((r) => r.status === 'ok') ?? false;
  const hasAnyOk = perGroupResult
    ? perGroupResult.groups.some((g) => g.results.some((r) => r.status === 'ok'))
    : hasOk;

  const exportCsv = (build: () => string, suffix: string) => {
    try {
      downloadText(build(), `${resultsFileStem(fileName)}_${suffix}.csv`);
      setFeedback({ kind: 'ok', text: 'CSV downloaded.' });
    } catch (err) {
      setFeedback({ kind: 'error', text: err instanceof Error ? err.message : 'CSV export failed.' });
    }
  };

  const downloadCsv = () => {
    if (!runResult) return;
    exportCsv(() => resultsToCsv(runResult.results, runResult.candidate_columns), 'feature_selection');
  };

  // The pooled rule is the consensus table's: kept by at least this many voting methods.
  const okMethods = runResult?.results.filter(isVotingResult).length ?? 0;
  const votes = resolveMinVotes(minVotes, okMethods);
  const plan = planApply({
    pooled: perGroupResult ? null : runResult,
    perGroup: perGroupResult,
    votes,
    crossK,
    groupMinVotes,
  });
  const newFormula = outcome && plan.kept.length > 0 ? applyFormula(outcome, plan.kept) : null;

  /** Why Apply cannot go ahead right now, or null. Read from the live workflow store. */
  const applyProblem = (): string | null => {
    const state = useWorkflowStore.getState();
    const blocked = applyBlockReason({
      fileId,
      outcome,
      workflowFileId: state.dataConfig.selectedFileId,
      workflowFileName,
      workflowOutcome: resolvedRoles(state.dataConfig).outcomeColumn ?? null,
    });
    if (blocked) return `Refused. ${blocked}`;
    if (!newFormula) {
      return perGroupResult
        ? `No feature is kept by ${groupVotesRuleText(groupMinVotes)} in at least ${plural(crossK, 'group')}.`
        : `No column is kept by at least ${plural(votes, 'method')}.`;
    }
    if (state.recipes.length === 0) return 'Add a recipe in Build & Execute before applying columns.';
    return null;
  };

  // First click: show the formula now and after. Nothing is written yet.
  const openApply = () => {
    const problem = applyProblem();
    if (problem) {
      setConfirming(false);
      setFeedback({ kind: 'error', text: problem });
      return;
    }
    setFeedback(null);
    setConfirming(true);
  };

  const confirmApply = () => {
    setConfirming(false);
    const problem = applyProblem();
    if (problem || !newFormula) {
      setFeedback({ kind: 'error', text: problem ?? 'Nothing to apply.' });
      return;
    }
    const state = useWorkflowStore.getState();
    const recipe = state.recipes[0];
    state.updateRecipe(recipe.id, { formula: newFormula });
    setUndo({ recipeId: recipe.id, previous: recipe.formula, applied: newFormula });
    setFeedback({
      kind: 'ok',
      text: `Applied ${plural(plan.kept.length, 'column')} ${plan.rule} to the first recipe.`,
    });
  };

  const undoApply = () => {
    if (!undo) return;
    const state = useWorkflowStore.getState();
    const recipe = state.recipes.find((r) => r.id === undo.recipeId);
    setUndo(null);
    if (!recipe) {
      setFeedback({ kind: 'error', text: 'That recipe no longer exists, so there is nothing to undo.' });
      return;
    }
    if (recipe.formula !== undo.applied) {
      setFeedback({
        kind: 'error',
        text: 'The recipe formula was edited after Apply, so it was left as it is.',
      });
      return;
    }
    state.updateRecipe(recipe.id, { formula: undo.previous });
    setFeedback({ kind: 'ok', text: 'Restored the previous formula of the first recipe.' });
  };

  const copyCode = async () => {
    if (!runResult) return;
    const code = collectRecipeCode(runResult.results);
    if (!code) {
      setFeedback({ kind: 'error', text: 'No ok method produced recipe code to copy.' });
      return;
    }
    try {
      await navigator.clipboard.writeText(code);
      setFeedback({ kind: 'ok', text: 'Recipe code copied to clipboard.' });
    } catch {
      setFeedback({ kind: 'error', text: 'Clipboard is not available in this browser context.' });
    }
  };

  return (
    <div className="flex flex-wrap items-center gap-3">
      {perGroupResult ? (
        <>
          <button
            type="button"
            onClick={() => exportCsv(() => perGroupLongCsv(perGroupResult), 'feature_selection_by_group')}
            data-testid="fs-export-long-csv"
            className={BUTTON_CLASS}
          >
            Download CSV (long)
          </button>
          <button
            type="button"
            onClick={() => exportCsv(() => groupMatrixCsv(perGroupResult), 'feature_selection_group_matrix')}
            data-testid="fs-export-matrix-csv"
            className={BUTTON_CLASS}
          >
            Matrix CSV
          </button>
          <button
            type="button"
            onClick={() => exportCsv(() => crossGroupCsv(perGroupResult, groupMinVotes), 'feature_selection_cross_group')}
            data-testid="fs-export-cross-csv"
            className={BUTTON_CLASS}
          >
            Cross-group CSV
          </button>
        </>
      ) : (
        <button
          type="button"
          onClick={downloadCsv}
          disabled={!runResult}
          data-testid="fs-export-csv"
          className={BUTTON_CLASS}
        >
          Download CSV
        </button>
      )}
      <button
        type="button"
        onClick={copyCode}
        disabled={!hasOk}
        className={BUTTON_CLASS}
      >
        Copy recipe code
      </button>
      <button
        type="button"
        onClick={openApply}
        disabled={!hasAnyOk || applyBlocked !== null}
        aria-expanded={confirming}
        data-testid="fs-apply"
        aria-describedby={hasAnyOk && applyBlocked ? 'fs-apply-blocked' : undefined}
        className="shell-btn-sm min-h-11 rounded-md border border-[var(--border-primary)] bg-[var(--bg-secondary)] px-3 py-1.5 text-xs font-medium text-[var(--text-primary)] disabled:cursor-not-allowed disabled:opacity-50"
      >
        {applyButtonLabel(hasAnyOk ? plan : null)}
      </button>
      {hasAnyOk && applyBlocked && (
        <span id="fs-apply-blocked" data-testid="fs-apply-blocked" className="basis-full text-xs text-[var(--warning-text)]">
          {applyBlocked}
        </span>
      )}
      {confirming && newFormula && firstRecipe && (
        <div
          role="group"
          aria-label="Confirm the new recipe formula"
          data-testid="fs-apply-confirm"
          className="basis-full space-y-2 rounded-md border border-[var(--border-primary)] bg-[var(--bg-primary)] p-3 text-xs text-[var(--text-secondary)]"
        >
          <p className="text-[var(--text-primary)]">
            This replaces the formula of the first recipe in Build &amp; Execute with the{' '}
            {plural(plan.kept.length, 'column')} {plan.rule}.
          </p>
          <dl className="space-y-1">
            <dt className="uppercase tracking-wide text-[var(--text-muted)]">Formula now</dt>
            <dd data-testid="fs-apply-old-formula" className="font-mono [overflow-wrap:anywhere]">
              {firstRecipe.formula || '(empty)'}
            </dd>
            <dt className="uppercase tracking-wide text-[var(--text-muted)]">Formula after applying</dt>
            <dd data-testid="fs-apply-new-formula" className="font-mono [overflow-wrap:anywhere]">
              {newFormula}
            </dd>
          </dl>
          {firstRecipe.formula === newFormula && (
            <p className="text-[var(--text-muted)]">The first recipe already has this formula.</p>
          )}
          <div className="flex flex-wrap gap-2">
            <button
              type="button"
              onClick={confirmApply}
              disabled={firstRecipe.formula === newFormula}
              data-testid="fs-apply-confirm-button"
              className={BUTTON_CLASS}
            >
              Replace formula
            </button>
            <button type="button" onClick={() => setConfirming(false)} className={BUTTON_CLASS}>
              Cancel
            </button>
          </div>
        </div>
      )}
      {feedback && (
        <span
          role="status"
          className={`text-xs ${feedback.kind === 'ok' ? 'text-[var(--success-text)]' : 'text-[var(--destructive-text)]'}`}
        >
          {feedback.text}
        </span>
      )}
      {undo && (
        <button
          type="button"
          onClick={undoApply}
          data-testid="fs-apply-undo"
          className="text-xs text-[var(--accent-text)] underline hover:no-underline"
        >
          Undo
        </button>
      )}
    </div>
  );
}

export default ExportBar;
