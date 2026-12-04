/**
 * RecipeConfigPanel — the per-recipe configuration surface for Recipe Studio.
 *
 * This is the parity port of the classic "Recipe Configuration" card
 * (UnifiedWorkflowBuilder.tsx, the Recipe Name input + Target selector +
 * PredictorPicker + FormulaValidationIndicator + edit-as-code disclosure). The
 * classic studio had NO formula-authoring UI at all — a Studio user could not
 * set the outcome or predictors. This panel closes that gap.
 *
 * Every write goes through the SAME store paths the classic builder uses, via
 * the shared RecipeStateContext:
 *   - rename → renameRecipe → updateRecipe({ name })
 *   - target → setOutcome → setDataConfig({ outcomeColumn }) + updateRecipe({ formula })
 *   - predictors / edit-as-code → updateFormula → updateRecipe({ formula })
 *
 * DEPENDENCY DIRECTION: reads the shared context + the shared FormulaSurfaces
 * leaves; it must NEVER import from UnifiedWorkflowBuilder.tsx.
 */
import { useMemo, useState } from 'react';
import { ChevronDown, ChevronRight, Code, Edit2 } from 'lucide-react';
import { Card, CardHeader, CardContent } from '../../../components/ui/Card';
import { Input } from '../../../components/ui/Input';
import { Select } from '../../../components/ui/Select';
import { useRecipeStateContext } from './RecipeStateContext';
import { FormulaValidationIndicator, PredictorPicker } from './FormulaSurfaces';

export function RecipeConfigPanel(): React.JSX.Element {
  const {
    selectedRecipe,
    renameRecipe,
    setOutcome,
    updateFormula,
    getAvailableColumns,
    dataConfig,
  } = useRecipeStateContext();

  const [showFormulaCode, setShowFormulaCode] = useState(false);

  const availableColumns = getAvailableColumns();

  // The set of columns excluded from predictor selection (id / group / explicit
  // exclude roles), mirrored from the classic PredictorPicker wiring.
  const excludedColumns = useMemo(
    () =>
      new Set(
        dataConfig.columnRoles
          .filter((r) => r.role === 'exclude' || r.role === 'id' || r.role === 'group')
          .map((r) => r.column),
      ),
    [dataConfig.columnRoles],
  );

  const excludedList = useMemo(() => Array.from(excludedColumns), [excludedColumns]);

  // Target options: numeric/categorical columns (datetime + date column excluded),
  // mirrored verbatim from the classic targetColumnOptions.
  const targetColumnOptions = useMemo(() => {
    const placeholder = { value: '', label: 'Select target variable...' };
    if (availableColumns.length > 0) {
      return [
        placeholder,
        ...availableColumns
          .filter((col) => col.dtype !== 'datetime64[ns]' && col.name !== dataConfig.dateColumn)
          .map((col) => ({ value: col.name, label: `${col.name} (${col.dtype})` })),
      ];
    }
    const seen = new Set<string>();
    const roleColumns = dataConfig.columnRoles
      .map((r) => r.column)
      .filter((name) => {
        if (!name || name === dataConfig.dateColumn || seen.has(name)) return false;
        const role = dataConfig.columnRoles.find((r) => r.column === name)?.role;
        if (role === 'date') return false;
        seen.add(name);
        return true;
      });
    return [placeholder, ...roleColumns.map((name) => ({ value: name, label: name }))];
  }, [availableColumns, dataConfig.columnRoles, dataConfig.dateColumn]);

  if (!selectedRecipe) {
    return (
      <Card>
        <CardHeader>
          <Edit2 className="w-4 h-4" aria-hidden="true" />
          <span>Recipe Configuration</span>
        </CardHeader>
        <CardContent>
          <p
            data-testid="recipe-config-empty"
            className="text-sm text-[var(--text-muted)] py-6 text-center"
          >
            No recipe selected. Add a recipe to configure its outcome and predictors.
          </p>
        </CardContent>
      </Card>
    );
  }

  return (
    <Card>
      <CardHeader>
        <Edit2 className="w-4 h-4" aria-hidden="true" />
        <span>Recipe Configuration</span>
      </CardHeader>
      <CardContent className="space-y-4">
        <div data-testid="recipe-config-panel">
          <label className="text-xs text-[var(--text-muted)] mb-1 block">Recipe Name</label>
          <Input
            value={selectedRecipe.name}
            onChange={(e) => renameRecipe(selectedRecipe.id, e.target.value)}
            aria-label="Recipe name"
            aria-required="true"
            data-testid="recipe-rename-input"
          />
        </div>

        <div>
          {/* Target/Outcome Variable Selector */}
          <label className="text-xs text-[var(--text-muted)] mb-1 block">
            Target Variable (Outcome)
          </label>
          <Select
            value={dataConfig.outcomeColumn || ''}
            onChange={(value) => setOutcome(value)}
            options={targetColumnOptions}
            aria-label="Target variable for prediction"
            aria-required="true"
            data-testid="recipe-outcome-select"
          />
          <p className="text-xs text-[var(--text-muted)] mt-1 mb-3">
            Select the column you want to predict (dependent variable)
          </p>

          {/* Predictors — the visual checklist is the primary affordance; the raw
              formula string is demoted into the "Edit formula as code" disclosure
              below. Both write the SAME selectedRecipe.formula via updateFormula. */}
          <label className="text-xs text-[var(--text-muted)] mb-1 block">Predictors</label>
          {availableColumns.length > 0 ? (
            <PredictorPicker
              availableColumns={availableColumns}
              formula={selectedRecipe.formula}
              outcomeColumn={dataConfig.outcomeColumn}
              dateColumn={dataConfig.dateColumn}
              excludedColumns={excludedColumns}
              onFormulaChange={updateFormula}
            />
          ) : (
            <p className="text-xs text-[var(--text-muted)] py-1">
              Load data to pick predictors — or edit the formula as code below.
            </p>
          )}

          {/* Real-time formula validation against the live formula. */}
          <FormulaValidationIndicator
            formula={selectedRecipe.formula}
            availableColumns={availableColumns}
            dateColumn={dataConfig.dateColumn}
            excludedColumns={excludedList}
          />

          {/* "Edit formula as code" — collapsed power-user escape hatch. Writes
              the same formula via the same updateFormula path the picker uses. */}
          <div className="mt-3">
            <button
              type="button"
              onClick={() => setShowFormulaCode((v) => !v)}
              className="flex items-center gap-1 text-xs text-[var(--text-muted)] hover:text-[var(--text-primary)] focus:outline-none focus:ring-2 focus:ring-[var(--ring)] rounded transition-colors duration-[var(--motion-fast)] ease-[var(--ease-standard)]"
              aria-expanded={showFormulaCode}
              aria-controls="studio-formula-code-editor"
            >
              {showFormulaCode ? (
                <ChevronDown className="w-3.5 h-3.5" aria-hidden="true" />
              ) : (
                <ChevronRight className="w-3.5 h-3.5" aria-hidden="true" />
              )}
              <Code className="w-3.5 h-3.5" aria-hidden="true" />
              Edit formula as code
            </button>
            {showFormulaCode && (
              <div id="studio-formula-code-editor" className="mt-2">
                <Input
                  value={selectedRecipe.formula}
                  onChange={(e) => updateFormula(e.target.value)}
                  placeholder="outcome ~ predictor1 + predictor2"
                  className="font-mono text-sm"
                  aria-label="Model formula"
                  aria-describedby="studio-formula-help"
                />
                <p className="text-xs text-[var(--text-muted)] mt-1" id="studio-formula-help">
                  Use ~ to separate outcome from predictors. Use . for all predictors.
                </p>
              </div>
            )}
          </div>
        </div>
      </CardContent>
    </Card>
  );
}
