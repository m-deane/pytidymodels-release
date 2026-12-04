/**
 * AIDescriptionStep
 * Form for describing a modeling goal in plain English before AI generation.
 */

import { useState } from 'react';
import { AlertCircle, ChevronDown, ChevronRight, Loader2, Sparkles } from 'lucide-react';
import { generateWizardWorkflows, type WizardGenerateResponse } from '../../api/wizard';
import { useWorkflowStore } from '../../store/workflowStore';

interface AIDescriptionStepProps {
  availableColumns: string[];
  targetColumn: string | null;
  onSubmit: (result: WizardGenerateResponse) => void;
  onLoadingChange: (loading: boolean) => void;
}

export function AIDescriptionStep({
  availableColumns,
  targetColumn,
  onSubmit,
  onLoadingChange,
}: AIDescriptionStepProps) {
  const [description, setDescription] = useState('');
  const [alwaysInclude, setAlwaysInclude] = useState<Set<string>>(new Set());
  const [maxWorkflows, setMaxWorkflows] = useState<number>(3);
  const [isLoading, setIsLoading] = useState(false);
  const [errorMessage, setErrorMessage] = useState<string | null>(null);
  // Secondary inputs (always-include predictors, #variations) collapse under a
  // single "Refine" disclosure so the novice surface is just description + target.
  const [refineOpen, setRefineOpen] = useState(false);

  // F-07: inline outcome-column picker so the guided path runs end-to-end without
  // bouncing to the Data route. dtypes are already known in the store; writing the
  // role re-flows targetColumn (it derives from dataConfig.outcomeColumn upstream).
  const { getAvailableColumns, setColumnRole, setDataConfig, dataConfig } = useWorkflowStore();
  const columnInfo = getAvailableColumns();
  const numericOutcomeOptions = columnInfo.filter(
    (c) => c.dtype !== 'datetime64[ns]' && c.dtype !== 'object' && c.dtype !== 'category'
  );

  const predictorColumns = availableColumns.filter((col) => col !== targetColumn);

  // F-07 fix: "Change" must let the user re-pick a target inline. setColumnRole
  // only ever SETS dataConfig.outcomeColumn (role==='outcome') — it never clears it
  // when a column moves away from outcome. So demoting the role alone leaves
  // outcomeColumn stale, the pill keeps rendering, and "Change" is a no-op. Clear
  // outcomeColumn explicitly so targetColumn (bound to dataConfig.outcomeColumn
  // upstream) reflows to null and the <select> picker re-renders.
  const handleChangeTarget = () => {
    if (targetColumn) setColumnRole(targetColumn, 'predictor');
    setDataConfig({ outcomeColumn: null });
  };

  const handleToggleColumn = (col: string) => {
    setAlwaysInclude((prev) => {
      const next = new Set(prev);
      if (next.has(col)) {
        next.delete(col);
      } else {
        next.add(col);
      }
      return next;
    });
  };

  const handleSelectAll = () => {
    setAlwaysInclude(new Set(predictorColumns));
  };

  const handleClearAll = () => {
    setAlwaysInclude(new Set());
  };

  const handleGenerate = async () => {
    if (!description.trim() || !targetColumn) return;

    setIsLoading(true);
    setErrorMessage(null);
    onLoadingChange(true);

    try {
      const result = await generateWizardWorkflows({
        description: description.trim(),
        target: targetColumn,
        columns: alwaysInclude.size > 0 ? Array.from(alwaysInclude) : availableColumns,
        // The backend prefers time-series models only when a date column is
        // named, and panel-aware steps only when a group column is.
        date_column: dataConfig.dateColumn || null,
        group_column: dataConfig.groupColumn || null,
        max_workflows: maxWorkflows,
      });
      onSubmit(result);
    } catch (err) {
      const message =
        err instanceof Error ? err.message : 'An unexpected error occurred. Please try again.';
      setErrorMessage(message);
    } finally {
      setIsLoading(false);
      onLoadingChange(false);
    }
  };

  const canGenerate = description.trim().length > 0 && targetColumn !== null && !isLoading;

  return (
    <div className="p-6 space-y-6">
      {/* Description textarea */}
      <div>
        <label
          htmlFor="wizard-description"
          className="block text-sm font-medium text-[var(--on-surface)] mb-1.5"
        >
          Describe your goal
          <span className="text-[var(--destructive,#ef4444)] ml-1">*</span>
        </label>
        <textarea
          id="wizard-description"
          value={description}
          onChange={(e) => setDescription(e.target.value)}
          rows={5}
          className="
            w-full rounded-lg border border-[var(--border)]
            bg-[var(--surface-2)] text-[var(--on-surface)]
            p-3 text-sm resize-y
            placeholder:text-[var(--on-surface-muted)]
            focus:outline-none focus:ring-2 focus:ring-[var(--primary)] focus:border-[var(--primary)]
            transition-colors
          "
          placeholder="e.g. Predict monthly energy demand using weather and calendar features. Try XGBoost with lag features and a linear model as baseline. Exclude competitor_price and promo from one iteration."
        />
        <p className="mt-1.5 text-xs text-[var(--on-surface-muted)]">
          Describe in plain English — we'll pick models and preprocessing for you.
        </p>
      </div>

      {/* Target variable — inline picker (F-07) */}
      <div>
        <label
          htmlFor="wizard-outcome"
          className="block text-sm font-medium text-[var(--on-surface)] mb-1.5"
        >
          What do you want to predict?
          <span className="text-[var(--destructive,#ef4444)] ml-1">*</span>
        </label>
        {targetColumn ? (
          <div className="flex items-center gap-2 flex-wrap">
            <span className="inline-flex items-center px-3 py-1 rounded-full text-sm font-medium bg-[var(--primary)] text-[var(--on-primary)]">
              Predicting: {targetColumn}
            </span>
            <button
              type="button"
              onClick={handleChangeTarget}
              className="text-xs text-[var(--on-surface-muted)] hover:text-[var(--on-surface)] hover:underline focus:outline-none"
            >
              Change
            </button>
          </div>
        ) : (
          <>
            <select
              id="wizard-outcome"
              value=""
              onChange={(e) => {
                if (e.target.value) setColumnRole(e.target.value, 'outcome');
              }}
              className="
                w-full rounded-lg border border-[var(--border)]
                bg-[var(--surface-2)] text-[var(--on-surface)]
                px-3 py-2 text-sm
                focus:outline-none focus:ring-2 focus:ring-[var(--primary)] focus:border-[var(--primary)]
                transition-colors
              "
              aria-label="Select target (outcome) column"
            >
              <option value="">Select a target column…</option>
              {numericOutcomeOptions.map((c) => (
                <option key={c.name} value={c.name}>
                  {c.name} ({c.dtype})
                </option>
              ))}
            </select>
            <p className="mt-1.5 flex items-center gap-1.5 text-xs text-[var(--on-surface-muted)]">
              <AlertCircle className="w-3.5 h-3.5 flex-shrink-0" />
              Pick the number column you're forecasting.
            </p>
          </>
        )}
      </div>

      {/* Refine — secondary inputs collapsed so the novice surface stays minimal. */}
      <div>
        <button
          type="button"
          onClick={() => setRefineOpen((o) => !o)}
          aria-expanded={refineOpen}
          className="flex items-center gap-1 text-sm font-medium text-[var(--primary)] hover:underline focus:outline-none focus:ring-2 focus:ring-[var(--primary)] rounded"
        >
          {refineOpen ? (
            <ChevronDown className="w-4 h-4" />
          ) : (
            <ChevronRight className="w-4 h-4" />
          )}
          Refine
        </button>

        {refineOpen && (
          <div className="mt-4 space-y-6">
            {/* Always-on columns */}
            {predictorColumns.length > 0 && (
              <div>
                <div className="flex items-center justify-between mb-1.5">
                  <label className="text-sm font-medium text-[var(--on-surface)]">
                    Always include these predictors{' '}
                    <span className="font-normal text-[var(--on-surface-muted)]">(optional)</span>
                  </label>
            <div className="flex gap-2">
              <button
                type="button"
                onClick={handleSelectAll}
                className="text-xs text-[var(--primary)] hover:underline focus:outline-none"
              >
                Select All
              </button>
              <span className="text-[var(--border-strong)]">|</span>
              <button
                type="button"
                onClick={handleClearAll}
                className="text-xs text-[var(--on-surface-muted)] hover:underline focus:outline-none"
              >
                Clear
              </button>
            </div>
          </div>
          <div
            className="
              max-h-[150px] overflow-y-auto rounded-lg border border-[var(--border)]
              bg-[var(--surface-2)] p-2 space-y-1
            "
          >
            {predictorColumns.map((col) => (
              <label
                key={col}
                className="flex items-center gap-2.5 px-2 py-1 rounded cursor-pointer hover:bg-[var(--state-hover)] transition-colors"
              >
                <input
                  type="checkbox"
                  checked={alwaysInclude.has(col)}
                  onChange={() => handleToggleColumn(col)}
                  className="w-3.5 h-3.5 rounded border-[var(--border)] accent-[var(--primary)] focus:ring-[var(--primary)]"
                />
                <span className="text-sm text-[var(--on-surface)] font-mono">{col}</span>
              </label>
            ))}
          </div>
                {alwaysInclude.size > 0 && (
                  <p className="text-xs text-[var(--on-surface-muted)] mt-1">
                    {alwaysInclude.size} column{alwaysInclude.size !== 1 ? 's' : ''} selected
                  </p>
                )}
              </div>
            )}

            {/* Max workflows selector */}
            <div>
              <label className="block text-sm font-medium text-[var(--on-surface)] mb-2">
                Number of workflow variations
              </label>
              <div className="flex gap-2">
                {[2, 3, 4, 5].map((n) => (
                  <button
                    key={n}
                    type="button"
                    onClick={() => setMaxWorkflows(n)}
                    className={`
                      w-10 h-10 rounded-lg text-sm font-medium border
                      transition-colors duration-[var(--motion-fast)]
                      focus:outline-none focus:ring-2 focus:ring-[var(--primary)] focus:ring-offset-1
                      focus:ring-offset-[var(--surface)]
                      ${
                        maxWorkflows === n
                          ? 'bg-[var(--primary)] text-[var(--on-primary)] border-[var(--primary)] shadow-sm'
                          : 'bg-[var(--surface-2)] text-[var(--on-surface)] border-[var(--border)] hover:border-[var(--border-strong)]'
                      }
                    `}
                  >
                    {n}
                  </button>
                ))}
              </div>
            </div>
          </div>
        )}
      </div>

      {/* Error message */}
      {errorMessage && (
        <div className="flex items-start gap-2 p-3 rounded-lg bg-[color-mix(in_srgb,var(--destructive)_10%,transparent)] border border-[color-mix(in_srgb,var(--destructive)_30%,transparent)] text-[var(--destructive-text)]">
          <AlertCircle className="w-4 h-4 flex-shrink-0 mt-0.5" />
          <p className="text-sm">{errorMessage}</p>
        </div>
      )}

      {/* Generate button */}
      <button
        type="button"
        onClick={handleGenerate}
        disabled={!canGenerate}
        className={`
          w-full flex items-center justify-center gap-2 px-4 py-3 rounded-lg text-sm font-semibold
          transition-colors duration-[var(--motion-base)]
          focus:outline-none focus:ring-2 focus:ring-[var(--primary)] focus:ring-offset-2
          focus:ring-offset-[var(--surface)]
          ${
            canGenerate
              ? 'bg-[var(--primary)] hover:bg-[var(--primary-hover)] text-[var(--on-primary)] shadow-sm cursor-pointer'
              : 'bg-[var(--surface-2)] text-[var(--on-surface-muted)] border border-[var(--border)] cursor-not-allowed'
          }
        `}
      >
        {isLoading ? (
          <>
            <Loader2 className="w-4 h-4 animate-spin" />
            Suggesting setups...
          </>
        ) : (
          <>
            <Sparkles className="w-4 h-4" />
            Suggest setups
          </>
        )}
      </button>

      {!targetColumn && (
        <p className="text-xs text-center text-[var(--on-surface-muted)]">
          Pick what you want to predict above before suggesting setups.
        </p>
      )}
    </div>
  );
}
