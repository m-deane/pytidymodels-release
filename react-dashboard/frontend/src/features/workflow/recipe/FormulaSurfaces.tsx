/**
 * FormulaSurfaces — the shared per-recipe formula-authoring leaves.
 *
 * The classic RecipeManager (UnifiedWorkflowBuilder.tsx) historically defined
 * `FormulaValidationIndicator` and `PredictorPicker` INLINE inside the 6k-line
 * monolith. They are extracted here verbatim so BOTH the classic body AND the
 * new RecipeStudio can render the SAME components against the SAME
 * `updateRecipe({ formula })` write path — there is exactly one predictor /
 * formula authoring surface, shared by reference (no divergence).
 *
 * This mirrors the earlier extraction of `stepHelpers` / `stepPresentation` into
 * this `./recipe/` directory: a shared leaf that the builder and the studio both
 * import, so the studio never has to reach into UnifiedWorkflowBuilder.tsx
 * (which would form an import cycle — the builder consumes these leaves too).
 *
 * Behaviour is unchanged from the inline originals; only the home moved.
 */
import { useMemo, useState } from 'react';
import { AlertCircle, CheckCircle, Search } from 'lucide-react';
import {
  validateFormula,
  type FormulaValidationResult,
} from '../../../utils/formulaValidation';

// ============================================
// I8: Real-time formula validation indicator
// ============================================

export interface FormulaValidationIndicatorProps {
  formula: string;
  availableColumns: Array<{ name: string; dtype: string }>;
  dateColumn: string | null;
  excludedColumns?: string[];
}

export function FormulaValidationIndicator({
  formula,
  availableColumns,
  dateColumn,
  excludedColumns,
}: FormulaValidationIndicatorProps): React.JSX.Element | null {
  const columnNames = useMemo(() => availableColumns.map((c) => c.name), [availableColumns]);

  const validation: FormulaValidationResult = useMemo(
    () => validateFormula(formula, columnNames, dateColumn, excludedColumns),
    [formula, columnNames, dateColumn, excludedColumns],
  );

  // Don't show anything if no formula or no columns loaded
  if (!formula || availableColumns.length === 0) return null;

  return (
    <div className="mt-1 space-y-1">
      {/* Valid / Invalid indicator */}
      <div className="flex items-center gap-1.5">
        {validation.valid ? (
          <>
            <CheckCircle className="w-3.5 h-3.5 text-[var(--success)]" aria-hidden="true" />
            <span className="text-xs text-[var(--success-text)]">
              Valid formula
              {validation.parsed
                ? ` - ${validation.parsed.predictors.length} predictor${validation.parsed.predictors.length !== 1 ? 's' : ''}`
                : ''}
            </span>
          </>
        ) : (
          <>
            <AlertCircle className="w-3.5 h-3.5 text-[var(--destructive)]" aria-hidden="true" />
            <span className="text-xs text-[var(--destructive-text)]">Invalid formula</span>
          </>
        )}
      </div>

      {/* Error messages */}
      {validation.errors.length > 0 && (
        <ul className="text-xs text-[var(--destructive-text)] space-y-0.5 pl-5" role="alert">
          {validation.errors.map((err, i) => (
            <li key={i}>{err}</li>
          ))}
        </ul>
      )}

      {/* Warning messages */}
      {validation.warnings.length > 0 && (
        <ul className="text-xs text-[var(--warning-text)] space-y-0.5 pl-5">
          {validation.warnings.map((warn, i) => (
            <li key={i}>{warn}</li>
          ))}
        </ul>
      )}
    </div>
  );
}

// ============================================
// WF-4: Scalable Predictor Picker
// ============================================

export interface PredictorPickerProps {
  availableColumns: Array<{ name: string; dtype: string }>;
  formula: string;
  outcomeColumn: string | null;
  dateColumn: string | null;
  excludedColumns?: Set<string>;
  onFormulaChange: (formula: string) => void;
}

export function PredictorPicker({
  availableColumns,
  formula,
  outcomeColumn,
  dateColumn,
  excludedColumns,
  onFormulaChange,
}: PredictorPickerProps): React.JSX.Element {
  const [searchTerm, setSearchTerm] = useState('');

  const predictorColumns = availableColumns.filter(
    (col) => col.name !== outcomeColumn && col.name !== dateColumn && !excludedColumns?.has(col.name),
  );

  // Parse formula RHS into a Set of predictor names for reliable matching
  const { isAllPredictors, formulaPredictors } = useMemo(() => {
    const parts = formula.split('~');
    const rhs = (parts[1] || '').trim();
    const isDot = rhs === '.' || rhs === '. ' || rhs.startsWith('. ');
    if (isDot || !rhs) {
      return { isAllPredictors: isDot, formulaPredictors: new Set<string>() };
    }
    const terms = rhs
      .split('+')
      .map((t) => t.trim())
      .filter(Boolean);
    return { isAllPredictors: false, formulaPredictors: new Set(terms) };
  }, [formula]);

  // Group columns by type
  const grouped = useMemo(() => {
    const groups: Record<string, typeof predictorColumns> = {};
    for (const col of predictorColumns) {
      const category =
        col.dtype === 'float64' || col.dtype === 'int64'
          ? 'Numeric'
          : col.dtype === 'datetime64[ns]'
            ? 'DateTime'
            : col.dtype === 'bool'
              ? 'Boolean'
              : 'Categorical';
      if (!groups[category]) groups[category] = [];
      groups[category].push(col);
    }
    return groups;
  }, [predictorColumns]);

  const filtered = useMemo(() => {
    if (!searchTerm) return predictorColumns;
    const term = searchTerm.toLowerCase();
    return predictorColumns.filter((col) => col.name.toLowerCase().includes(term));
  }, [predictorColumns, searchTerm]);

  const isInFormula = (colName: string): boolean =>
    isAllPredictors || formulaPredictors.has(colName);

  const selectedCount = isAllPredictors
    ? predictorColumns.length
    : predictorColumns.filter((c) => formulaPredictors.has(c.name)).length;

  const buildFormula = (predictors: string[]): string => {
    const target = outcomeColumn || 'outcome';
    if (predictors.length === 0) {
      return `${target} ~ .`;
    }
    return `${target} ~ ${predictors.join(' + ')}`;
  };

  const toggleColumn = (colName: string): void => {
    if (isAllPredictors) {
      // Switch from "." to all columns minus the toggled one
      const remaining = predictorColumns.filter((c) => c.name !== colName).map((c) => c.name);
      onFormulaChange(buildFormula(remaining));
    } else if (formulaPredictors.has(colName)) {
      // Remove from formula
      const remaining = [...formulaPredictors].filter((p) => p !== colName);
      if (remaining.length === predictorColumns.length) {
        // All predictors selected → use dot notation
        onFormulaChange(buildFormula([]));
      } else if (remaining.length === 0) {
        // Unchecking the LAST remaining predictor: refuse the toggle rather
        // than silently flipping the formula to "target ~ ." (all
        // predictors) -- that previously re-selected every column the user
        // just deselected, the opposite of what unchecking means. A model
        // needs at least one predictor, so keep it checked instead.
        return;
      } else {
        onFormulaChange(buildFormula(remaining));
      }
    } else {
      // Add to formula
      const updated = [...formulaPredictors, colName];
      if (updated.length === predictorColumns.length) {
        // All selected → use dot notation
        onFormulaChange(buildFormula([]));
      } else {
        onFormulaChange(buildFormula(updated));
      }
    }
  };

  return (
    <div className="mt-2 p-2 rounded border border-[var(--border-secondary)] bg-[var(--bg-primary)]">
      {/* Header with a single canonical Select All control. */}
      <div className="flex items-center justify-between mb-2">
        <p className="text-xs text-[var(--text-muted)]">
          Predictors: {selectedCount}/{predictorColumns.length} selected
        </p>
        <div className="flex gap-2">
          <button
            type="button"
            onClick={() => {
              const target = outcomeColumn || 'outcome';
              onFormulaChange(`${target} ~ .`);
            }}
            className="text-xs text-[var(--accent-text)] hover:underline"
            aria-label="Select all predictors for formula"
          >
            Select All
          </button>
        </div>
      </div>

      {/* Search input */}
      <div className="relative mb-2">
        <Search className="absolute left-2 top-1/2 -translate-y-1/2 w-3.5 h-3.5 text-[var(--text-muted)]" />
        <input
          type="text"
          placeholder="Search columns..."
          value={searchTerm}
          onChange={(e) => setSearchTerm(e.target.value)}
          className="w-full pl-7 pr-2 py-1.5 text-xs rounded bg-[var(--bg-tertiary)] border border-[var(--border-secondary)] text-[var(--text-primary)] placeholder-[var(--text-muted)] focus:border-[var(--primary)] focus:outline-none"
          aria-label="Search predictor columns"
        />
      </div>

      {/* Scrollable checklist grouped by type */}
      <div className="max-h-48 overflow-y-auto space-y-2">
        {searchTerm ? (
          // Flat list when searching
          filtered.map((col) => (
            <label
              key={col.name}
              className="flex items-center gap-2 px-2 py-1 rounded hover:bg-[var(--bg-hover)] cursor-pointer text-xs"
            >
              <input
                type="checkbox"
                checked={isInFormula(col.name)}
                onChange={() => toggleColumn(col.name)}
                className="rounded border-[var(--border-secondary)] accent-[var(--primary)] focus:ring-[var(--ring)]"
              />
              <span className="text-[var(--text-primary)] flex-1">{col.name}</span>
              <span className="text-[var(--text-muted)]">{col.dtype}</span>
            </label>
          ))
        ) : (
          // Grouped by type
          Object.entries(grouped).map(([category, cols]) => (
            <div key={category}>
              <p className="text-xs font-medium text-[var(--text-muted)] uppercase tracking-wider px-2 mb-1">
                {category}
              </p>
              {cols.map((col) => (
                <label
                  key={col.name}
                  className="flex items-center gap-2 px-2 py-1 rounded hover:bg-[var(--bg-hover)] cursor-pointer text-xs"
                >
                  <input
                    type="checkbox"
                    checked={isInFormula(col.name)}
                    onChange={() => toggleColumn(col.name)}
                    className="rounded border-[var(--border-secondary)] accent-[var(--primary)] focus:ring-[var(--ring)]"
                  />
                  <span className="text-[var(--text-primary)] flex-1">{col.name}</span>
                  <span className="text-[var(--text-muted)]">{col.dtype}</span>
                </label>
              ))}
            </div>
          ))
        )}
        {searchTerm && filtered.length === 0 && (
          <p className="text-xs text-[var(--text-muted)] text-center py-2">
            No columns match "{searchTerm}"
          </p>
        )}
      </div>
    </div>
  );
}
