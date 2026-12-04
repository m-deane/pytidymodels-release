import { useMemo } from 'react';
import {
  AlertCircle,
  } from 'lucide-react';

import { useWorkflowStore } from '../../../store/workflowStore';

import { checkModelCompatibility, hasDateTypedColumn, type ModelCompatibilityWarning } from '../../../utils/formulaValidation';

export function ModelCompatibilityWarnings() {
  const { models, dataConfig, getSelectedFile } = useWorkflowStore();
  const selectedFile = getSelectedFile();
  const rowCount = selectedFile?.rows || null;

  const fileHasDateColumn = hasDateTypedColumn(selectedFile?.parsedData?.columnInfo);

  const warnings: ModelCompatibilityWarning[] = useMemo(
    () => checkModelCompatibility(models, dataConfig.dateColumn, rowCount, fileHasDateColumn),
    [models, dataConfig.dateColumn, rowCount, fileHasDateColumn]
  );

  if (warnings.length === 0) return null;

  return (
    <div className="space-y-1.5 p-3 rounded-lg bg-[color-mix(in_srgb,var(--warning)_10%,transparent)] border border-[color-mix(in_srgb,var(--warning)_30%,transparent)]" role="alert">
      <p className="text-xs font-medium text-[var(--warning-text)] flex items-center gap-1.5">
        <AlertCircle className="w-3.5 h-3.5" aria-hidden="true" />
        Compatibility Notes
      </p>
      <ul className="space-y-1">
        {warnings.map((w, i) => (
          <li key={i} className={`text-xs ${
            w.type === 'error' ? 'text-[var(--destructive-text)]' :
            w.type === 'warning' ? 'text-[var(--warning-text)]' :
            'text-[var(--text-muted)]'
          }`}>
            {w.message}
          </li>
        ))}
      </ul>
    </div>
  );
}

// Recipe leaves: the leak-safety predicate (isLeakSensitiveStep), the
// LEAK_SENSITIVE/LAG_HINT step sets and the StepColumnSelector live in
// ./recipe/stepHelpers; the collapsed-row summarisers (formatColumnsChip,
// summariseStepParams, leakVerdictFor), the stage-band label (bandLabel), the
// sub-group grouping (groupStepsBySubgroup) and the param-field renderer
// (StepParamField) live in ./recipe/stepPresentation; the PredictorPicker
// (WF-4) lives in ./recipe/FormulaSurfaces. These are consumed by the Recipe
// Studio zones — the classic RecipeManager that also used them has been removed,
