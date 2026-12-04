import { useMemo } from 'react';
import {
  Settings,
  Layers,
  } from 'lucide-react';
import { Input } from '../../../components/ui/Input';
import { Select } from '../../../components/ui/Select';

import { useWorkflowStore } from '../../../store/workflowStore';
import { ResultChangingDefaults } from '../../../components/workflow/ResultChangingDefaults';


// H-P2-8: Fit mode, Combination mode and Group by used to be rebuilt by hand in
// the Execute headline, this panel and the BatchMatrix. These three controls
// are the single implementation; each writes through the same store setter.
const FIT_MODE_OPTIONS = [
  { value: 'standard', label: 'Standard' },
  { value: 'nested', label: 'Nested (per-group models)' },
  { value: 'global', label: 'Global (shared model)' },
];

const PAIRING_OPTIONS = [
  { value: 'cross', label: 'Cross Product (all combinations)' },
  { value: 'individual', label: 'Individual (pair by index)' },
];

export function FitModeControl({ className, 'aria-label': ariaLabel = 'Fit mode' }: { className?: string; 'aria-label'?: string }) {
  const fitMode = useWorkflowStore((s) => s.workflowSetConfig.fitMode);
  const setWorkflowSetConfig = useWorkflowStore((s) => s.setWorkflowSetConfig);
  return (
    <Select
      value={fitMode}
      onChange={(v) => setWorkflowSetConfig({ fitMode: v as 'standard' | 'nested' | 'global' })}
      options={FIT_MODE_OPTIONS}
      aria-label={ariaLabel}
      className={className}
    />
  );
}

export function PairingControl({ className, 'aria-label': ariaLabel = 'WorkflowSet combination mode' }: { className?: string; 'aria-label'?: string }) {
  const mode = useWorkflowStore((s) => s.workflowSetConfig.mode);
  const setWorkflowSetConfig = useWorkflowStore((s) => s.setWorkflowSetConfig);
  return (
    <Select
      value={mode}
      onChange={(v) => setWorkflowSetConfig({ mode: v as 'cross' | 'individual' })}
      options={PAIRING_OPTIONS}
      aria-label={ariaLabel}
      className={className}
    />
  );
}

/**
 * H-P1-26: the one list of columns offered for grouping (categorical, or 2-50
 * unique values) and the one setter. The full panel and the Guided headline
 * both go through `setColumnRole`, which rebuilds `groupColumn` from
 * `columnRoles`; writing `groupColumn` alone was overwritten by the next role
 * change.
 */
function useGroupingOptions(placeholder: string) {
  const getAvailableColumns = useWorkflowStore((s) => s.getAvailableColumns);
  const columns = getAvailableColumns();
  return useMemo(() => {
    const categoricalCols = columns
      .filter((c) => c.dtype === 'object' || c.dtype === 'category' || c.dtype === 'string')
      .map((c) => ({ value: c.name, label: c.name }));
    const otherCols = columns
      .filter((c) => !['object', 'category', 'string'].includes(c.dtype) && c.uniqueCount && c.uniqueCount <= 50 && c.uniqueCount >= 2)
      .map((c) => ({ value: c.name, label: `${c.name} (${c.uniqueCount} groups)` }));
    return [{ value: '', label: placeholder }, ...categoricalCols, ...otherCols];
  }, [columns, placeholder]);
}

export function GroupByControl({ className, placeholder = 'Select grouping column...' }: { className?: string; placeholder?: string }) {
  const groupColumn = useWorkflowStore((s) => s.dataConfig.groupColumn);
  const setColumnRole = useWorkflowStore((s) => s.setColumnRole);
  const options = useGroupingOptions(placeholder);
  return (
    <Select
      value={groupColumn ?? ''}
      onChange={(v) => {
        if (v) setColumnRole(v, 'group');
        else if (groupColumn) setColumnRole(groupColumn, 'predictor');
      }}
      options={options}
      className={className}
      aria-label="Grouping column for nested or global modeling"
      aria-required={true}
    />
  );
}

export function WorkflowSetConfiguration() {
  const { workflowSetConfig, setWorkflowSetConfig, models, getTotalWorkflows, getEstimatedGridSize, dataConfig } = useWorkflowStore();

  // These are available for display/debugging purposes
  const _totalWorkflows = getTotalWorkflows();
  const enabledModels = models.filter(m => m.enabled);
  const _tunableParams = enabledModels.flatMap(m => m.params.filter(p => p.tune));
  const _estimatedGridSize = getEstimatedGridSize();
  void _totalWorkflows; void _tunableParams; void _estimatedGridSize; // Suppress unused warnings

  return (
    <fieldset className="w-full min-w-0 space-y-4" data-testid="workflowset-configuration">
      {/* Ledger redesign: no nested Card — this is a fieldset INSIDE the Execute
          section. The run trigger lives in the persistent bottom run rail
          (<StickyRunBar /> in UnifiedWorkflowBuilder), the single run owner. */}
      <legend className="text-xs font-semibold uppercase tracking-wider text-[var(--text-muted)] mb-1 flex items-center gap-1.5">
        <Settings className="w-3.5 h-3.5" aria-hidden="true" />
        WorkflowSet
      </legend>
      <div className="space-y-4">
          <div>
            <label className="text-xs text-[var(--text-muted)] mb-1 block">Workflow Name</label>
            <Input
              value={workflowSetConfig.name}
              onChange={(e) => setWorkflowSetConfig({ name: e.target.value })}
              placeholder="My Workflow"
            />
          </div>

          <div className="grid grid-cols-2 gap-4">
            <div>
              <label className="text-xs text-[var(--text-muted)] mb-1 block">Combination Mode</label>
              <PairingControl aria-label="Combination mode" />
            </div>

            <div>
              <label className="text-xs text-[var(--text-muted)] mb-1 block">Fit Mode</label>
              <FitModeControl />
            </div>
          </div>

          {/* Grouping Column Selector - prominent when nested/global mode */}
          {workflowSetConfig.fitMode !== 'standard' && (
            <div className={`p-4 rounded-lg border-2 ${dataConfig.groupColumn ? 'bg-[color-mix(in_srgb,var(--success)_10%,transparent)] border-[color-mix(in_srgb,var(--success)_30%,transparent)]' : 'bg-[color-mix(in_srgb,var(--warning)_10%,transparent)] border-[color-mix(in_srgb,var(--warning)_30%,transparent)]'}`}>
              <div className="flex items-center gap-2 mb-2">
                <Layers className={`w-4 h-4 ${dataConfig.groupColumn ? 'text-[var(--success)]' : 'text-[var(--warning)]'}`} />
                <label className={`text-sm font-medium ${dataConfig.groupColumn ? 'text-[var(--success-text)]' : 'text-[var(--warning-text)]'}`}>
                  Grouping Column {!dataConfig.groupColumn && '(Required)'}
                </label>
              </div>
              <GroupByControl className="w-full" />
              <p className="text-xs text-[var(--text-muted)] mt-2">
                {workflowSetConfig.fitMode === 'nested'
                  ? 'Select column to fit separate models per group (e.g., country, store_id)'
                  : 'Select column to include as group indicator in global model'}
              </p>
              {dataConfig.groupColumn && (
                <p className="text-xs text-[var(--success-text)] mt-1">
                  ✓ Will {workflowSetConfig.fitMode === 'nested' ? 'fit separate models for each' : 'use'} "{dataConfig.groupColumn}" group
                </p>
              )}
            </div>
          )}

          <div className="grid grid-cols-2 gap-4">
            <div>
              <label className="text-xs text-[var(--text-muted)] mb-1 block">Parallel Workers (n_jobs)</label>
              <Select
                value={String(workflowSetConfig.parallelWorkers)}
                onChange={(v) => setWorkflowSetConfig({ parallelWorkers: parseInt(v) })}
                options={[
                  { value: '1', label: '1 (Sequential)' },
                  { value: '2', label: '2 cores' },
                  { value: '4', label: '4 cores' },
                  { value: '8', label: '8 cores' },
                  { value: '-2', label: 'All cores - 1' },
                  { value: '-1', label: 'All cores' },
                ]}
                aria-label="Number of parallel workers for model fitting"
              />
              <p className="text-xs text-[var(--text-muted)] mt-1">
                Default is 1 (sequential). -1 uses every core. Several models are fit at
                once. One nested model fans out over groups, and 120 or more groups cap
                that fan-out at 4 workers.
              </p>
            </div>

            <div>
              <label className="text-xs text-[var(--text-muted)] mb-1 block">Random Seed</label>
              <Input
                type="number"
                value={workflowSetConfig.randomSeed}
                onChange={(e) => setWorkflowSetConfig({ randomSeed: parseInt(e.target.value) || 42 })}
                min={0}
                max={99999}
                aria-label="Random seed for reproducibility"
              />
              <p className="text-xs text-[var(--text-muted)] mt-1">
                For reproducible train/test splits and CV folds
              </p>
            </div>
          </div>

          <ResultChangingDefaults />
      </div>

      {/* Execution Summary moved to ExecutionSection (P2 Item 6) */}
    </fieldset>
  );
}

// ============================================
// Execution Section Component
// ============================================

// Validation result type
