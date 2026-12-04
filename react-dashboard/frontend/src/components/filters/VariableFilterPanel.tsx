/**
 * Variable Filter Panel
 * Filter models by which predictor variables they include.
 * Mirrors the Plotly Dash variable_filters.py component.
 *
 * Features:
 * - Extract unique variable names from coefficient data
 * - Include/Exclude variable selection
 * - ANY/ALL/EXACT operator logic
 * - Collapsible panel with variable count badge
 * - Select All / Clear buttons
 * - "Contains" text filter for partial matching
 */

import { useState, useMemo, useCallback } from 'react';
import {
  ChevronDown,
  ChevronRight,
  Variable,
  RotateCcw,
  Check,
  X,
  Search,
} from 'lucide-react';
import { clsx } from 'clsx';
import { Card, CardHeader, CardContent } from '../ui/Card';
import { Button } from '../ui/Button';
import { Badge } from '../ui/Badge';
import { Input } from '../ui/Input';
import type { CoefficientRow } from '../../types/modelResults';

// ============================================
// Types
// ============================================

export type VariableFilterMode = 'ANY' | 'ALL' | 'EXACT';

export interface VariableFilterState {
  selectedVariables: string[];
  excludeVariables: string[];
  filterMode: VariableFilterMode;
  includeContains: string;
  excludeContains: string;
}

export interface VariableFilterPanelProps {
  coefficients: CoefficientRow[];
  onFilterChange: (filteredModelIds: string[]) => void;
  /** External filter state for controlled mode */
  filterState?: VariableFilterState;
  onFilterStateChange?: (state: VariableFilterState) => void;
  /** Model IDs currently visible after all upstream filters (for Summary tab) */
  filteredModelIds?: string[];
}

// ============================================
// Helper Functions
// ============================================

/**
 * Build a map of model_id -> list of variable names from coefficients.
 * Excludes "Intercept" / "(Intercept)" since those are not real predictors.
 */
function buildVariableIndex(coefficients: CoefficientRow[]): {
  variablesByModel: Record<string, string[]>;
  variableCounts: Record<string, number>;
  allVariables: string[];
} {
  const variablesByModel: Record<string, Set<string>> = {};

  coefficients.forEach((coef) => {
    const variable = coef.variable?.trim();
    if (!variable) return;
    // Skip intercept terms
    if (variable === 'Intercept' || variable === '(Intercept)') return;

    if (!variablesByModel[coef.model_id]) {
      variablesByModel[coef.model_id] = new Set();
    }
    variablesByModel[coef.model_id].add(variable);
  });

  // Convert sets to sorted arrays
  const result: Record<string, string[]> = {};
  Object.entries(variablesByModel).forEach(([modelId, vars]) => {
    result[modelId] = [...vars].sort();
  });

  // Count how many models use each variable
  const variableCounts: Record<string, number> = {};
  Object.values(result).forEach((vars) => {
    vars.forEach((v) => {
      variableCounts[v] = (variableCounts[v] || 0) + 1;
    });
  });

  const allVariables = Object.keys(variableCounts).sort();

  return { variablesByModel: result, variableCounts, allVariables };
}

/**
 * Filter model IDs based on variable filter criteria.
 */
function filterModelsByVariables(
  variablesByModel: Record<string, string[]>,
  state: VariableFilterState
): string[] {
  const { selectedVariables, excludeVariables, filterMode, includeContains, excludeContains } = state;

  // Parse comma-separated contains patterns (guard against undefined)
  const includePatterns = (includeContains || '')
    .split(',')
    .map((p) => p.trim().toLowerCase())
    .filter(Boolean);
  const excludePatterns = (excludeContains || '')
    .split(',')
    .map((p) => p.trim().toLowerCase())
    .filter(Boolean);

  return Object.entries(variablesByModel)
    .filter(([, modelVars]) => {
      // Include variable filter
      if (selectedVariables.length > 0) {
        switch (filterMode) {
          case 'ANY':
            // Model must include at least one selected variable
            if (!selectedVariables.some((v) => modelVars.includes(v))) return false;
            break;
          case 'ALL':
            // Model must include all selected variables
            if (!selectedVariables.every((v) => modelVars.includes(v))) return false;
            break;
          case 'EXACT':
            // Model must include exactly the selected variables
            if (modelVars.length !== selectedVariables.length) return false;
            if (!selectedVariables.every((v) => modelVars.includes(v))) return false;
            break;
        }
      }

      // Exclude variable filter
      if (excludeVariables.length > 0) {
        if (excludeVariables.some((v) => modelVars.includes(v))) return false;
      }

      // Include contains filter
      if (includePatterns.length > 0) {
        const hasMatch = includePatterns.some((pattern) =>
          modelVars.some((v) => v.toLowerCase().includes(pattern))
        );
        if (!hasMatch) return false;
      }

      // Exclude contains filter
      if (excludePatterns.length > 0) {
        const hasExcluded = excludePatterns.some((pattern) =>
          modelVars.some((v) => v.toLowerCase().includes(pattern))
        );
        if (hasExcluded) return false;
      }

      return true;
    })
    .map(([modelId]) => modelId);
}

// ============================================
// Variable Checkbox Item
// ============================================

interface VariableItemProps {
  variable: string;
  count: number;
  totalModels: number;
  isSelected: boolean;
  onToggle: (variable: string) => void;
}

function VariableItem({ variable, count, totalModels, isSelected, onToggle }: VariableItemProps) {
  const percentage = totalModels > 0 ? Math.round((count / totalModels) * 100) : 0;

  return (
    <button
      type="button"
      onClick={() => onToggle(variable)}
      className={clsx(
        'w-full flex items-center gap-2 px-3 py-1.5 text-sm text-left rounded transition-colors',
        isSelected
          ? 'bg-[color-mix(in_srgb,var(--accent-text)_10%,transparent)] text-[var(--accent-text)]'
          : 'text-[var(--text-primary)] hover:bg-[var(--bg-tertiary)]'
      )}
    >
      <div
        className={clsx(
          'w-4 h-4 rounded border flex-shrink-0 flex items-center justify-center',
          isSelected
            ? 'bg-[var(--primary)] border-[var(--primary)]'
            : 'border-[var(--border-secondary)]'
        )}
      >
        {isSelected && <Check className="h-3 w-3 text-[var(--on-primary)]" />}
      </div>
      <span className="flex-1 truncate font-mono text-xs">{variable}</span>
      <span className="text-xs text-[var(--text-muted)] flex-shrink-0">
        {count}
        <span className="text-[var(--text-muted)] opacity-60 ml-0.5">({percentage}%)</span>
      </span>
    </button>
  );
}

// ============================================
// Main Component
// ============================================

const DEFAULT_FILTER_STATE: VariableFilterState = {
  selectedVariables: [],
  excludeVariables: [],
  filterMode: 'ANY',
  includeContains: '',
  excludeContains: '',
};

export function VariableFilterPanel({
  coefficients,
  onFilterChange,
  filterState: externalState,
  onFilterStateChange,
  filteredModelIds,
}: VariableFilterPanelProps) {
  const [isExpanded, setIsExpanded] = useState(false);
  const [internalState, setInternalState] = useState<VariableFilterState>(DEFAULT_FILTER_STATE);
  const [searchQuery, setSearchQuery] = useState('');
  const [activeTab, setActiveTab] = useState<'include' | 'exclude' | 'summary'>('include');

  // Use external state if provided, otherwise internal
  const state = externalState || internalState;
  const setState = useCallback(
    (updater: VariableFilterState | ((prev: VariableFilterState) => VariableFilterState)) => {
      const newState = typeof updater === 'function' ? updater(state) : updater;
      if (onFilterStateChange) {
        onFilterStateChange(newState);
      } else {
        setInternalState(newState);
      }
    },
    [state, onFilterStateChange]
  );

  // Build variable index from coefficients
  const { variablesByModel, variableCounts, allVariables } = useMemo(
    () => buildVariableIndex(coefficients),
    [coefficients]
  );

  const totalModels = Object.keys(variablesByModel).length;

  // Filter variables by search query
  const filteredVariables = useMemo(() => {
    if (!searchQuery) return allVariables;
    const q = searchQuery.toLowerCase();
    return allVariables.filter((v) => v.toLowerCase().includes(q));
  }, [allVariables, searchQuery]);

  // Compute variable frequency across filtered models (for Summary tab)
  const summaryData = useMemo(() => {
    const modelIds = filteredModelIds ?? Object.keys(variablesByModel);
    const scopedVarsByModel: Record<string, string[]> = {};
    modelIds.forEach((id) => {
      if (variablesByModel[id]) scopedVarsByModel[id] = variablesByModel[id];
    });
    const scopedCount = Object.keys(scopedVarsByModel).length;

    const counts: Record<string, number> = {};
    Object.values(scopedVarsByModel).forEach((vars) => {
      vars.forEach((v) => { counts[v] = (counts[v] || 0) + 1; });
    });

    const sorted = Object.entries(counts)
      .map(([variable, count]) => ({ variable, count, pct: scopedCount > 0 ? Math.round((count / scopedCount) * 100) : 0 }))
      .sort((a, b) => b.count - a.count || a.variable.localeCompare(b.variable));

    return { rows: sorted, modelCount: scopedCount, uniqueVars: sorted.length };
  }, [variablesByModel, filteredModelIds]);

  // Filter summary rows by search query
  const filteredSummaryRows = useMemo(() => {
    if (!searchQuery) return summaryData.rows;
    const q = searchQuery.toLowerCase();
    return summaryData.rows.filter((r) => r.variable.toLowerCase().includes(q));
  }, [summaryData.rows, searchQuery]);

  // Apply filters and notify parent
  const applyFilter = useCallback(
    (newState: VariableFilterState) => {
      setState(newState);

      // If no filters active, pass all model IDs
      const hasFilters =
        (newState.selectedVariables?.length ?? 0) > 0 ||
        (newState.excludeVariables?.length ?? 0) > 0 ||
        (newState.includeContains ?? '').trim() !== '' ||
        (newState.excludeContains ?? '').trim() !== '';

      if (!hasFilters) {
        onFilterChange(Object.keys(variablesByModel));
        return;
      }

      const filteredIds = filterModelsByVariables(variablesByModel, newState);
      onFilterChange(filteredIds);
    },
    [variablesByModel, onFilterChange, setState]
  );

  // Toggle variable in include list
  const toggleIncludeVariable = useCallback(
    (variable: string) => {
      const newSelected = state.selectedVariables.includes(variable)
        ? state.selectedVariables.filter((v) => v !== variable)
        : [...state.selectedVariables, variable];

      applyFilter({ ...state, selectedVariables: newSelected });
    },
    [state, applyFilter]
  );

  // Toggle variable in exclude list
  const toggleExcludeVariable = useCallback(
    (variable: string) => {
      const newExcluded = state.excludeVariables.includes(variable)
        ? state.excludeVariables.filter((v) => v !== variable)
        : [...state.excludeVariables, variable];

      applyFilter({ ...state, excludeVariables: newExcluded });
    },
    [state, applyFilter]
  );

  // Change filter mode
  const handleModeChange = useCallback(
    (mode: VariableFilterMode) => {
      applyFilter({ ...state, filterMode: mode });
    },
    [state, applyFilter]
  );

  // Handle contains changes
  const handleIncludeContainsChange = useCallback(
    (value: string) => {
      applyFilter({ ...state, includeContains: value });
    },
    [state, applyFilter]
  );

  const handleExcludeContainsChange = useCallback(
    (value: string) => {
      applyFilter({ ...state, excludeContains: value });
    },
    [state, applyFilter]
  );

  // Select all visible variables
  const selectAll = useCallback(() => {
    if (activeTab === 'include') {
      applyFilter({ ...state, selectedVariables: [...filteredVariables] });
    } else {
      applyFilter({ ...state, excludeVariables: [...filteredVariables] });
    }
  }, [state, filteredVariables, activeTab, applyFilter]);

  // Clear current tab selections
  const clearSelection = useCallback(() => {
    if (activeTab === 'include') {
      applyFilter({ ...state, selectedVariables: [] });
    } else {
      applyFilter({ ...state, excludeVariables: [] });
    }
  }, [state, activeTab, applyFilter]);

  // Reset all filters
  const resetAll = useCallback(() => {
    setSearchQuery('');
    applyFilter(DEFAULT_FILTER_STATE);
  }, [applyFilter]);

  // Count matching models with current filters
  const matchingModelCount = useMemo(() => {
    const hasFilters =
      (state.selectedVariables?.length ?? 0) > 0 ||
      (state.excludeVariables?.length ?? 0) > 0 ||
      (state.includeContains ?? '').trim() !== '' ||
      (state.excludeContains ?? '').trim() !== '';

    if (!hasFilters) return totalModels;
    return filterModelsByVariables(variablesByModel, state).length;
  }, [state, variablesByModel, totalModels]);

  // Check if any filters are active
  const hasActiveFilters =
    (state.selectedVariables?.length ?? 0) > 0 ||
    (state.excludeVariables?.length ?? 0) > 0 ||
    (state.includeContains ?? '').trim() !== '' ||
    (state.excludeContains ?? '').trim() !== '';

  const activeFilterCount = state.selectedVariables.length + state.excludeVariables.length;

  if (allVariables.length === 0) {
    return null;
  }

  return (
    <Card>
      <CardHeader
        onClick={() => setIsExpanded(!isExpanded)}
        className="cursor-pointer hover:bg-[var(--bg-tertiary)] transition-colors"
      >
        {isExpanded ? <ChevronDown className="w-4 h-4" /> : <ChevronRight className="w-4 h-4" />}
        <Variable className="w-5 h-5" />
        Variable Filters
        <Badge variant="info" size="sm" className="ml-1">
          {allVariables.length} vars
        </Badge>
        {hasActiveFilters && (
          <Badge variant="warning" size="sm" className="ml-1">
            {activeFilterCount} selected
          </Badge>
        )}
        <div className="ml-auto flex items-center gap-2" onClick={(e) => e.stopPropagation()}>
          <span className="text-xs font-mono">
            <span className="text-[var(--accent-text)] font-semibold">{matchingModelCount}</span>
            <span className="text-[var(--text-muted)]"> / {totalModels} models</span>
          </span>
          {hasActiveFilters && (
            <Button variant="ghost" size="sm" onClick={resetAll}>
              <RotateCcw className="w-3 h-3 mr-1" />
              Reset
            </Button>
          )}
        </div>
      </CardHeader>

      {isExpanded && (
        <CardContent className="space-y-4">
          {/* Filter Mode Selector */}
          <div className="flex items-center gap-3">
            <span className="text-xs font-semibold text-[var(--text-secondary)] uppercase tracking-wider">
              Include Logic:
            </span>
            <div className="flex gap-1">
              {(['ANY', 'ALL', 'EXACT'] as const).map((mode) => (
                <button
                  key={mode}
                  type="button"
                  onClick={() => handleModeChange(mode)}
                  className={clsx(
                    'px-3 py-1 text-xs rounded-md transition-colors border',
                    state.filterMode === mode
                      ? 'bg-[color-mix(in_srgb,var(--accent-text)_20%,transparent)] text-[var(--accent-text)] border-[color-mix(in_srgb,var(--accent-text)_30%,transparent)] font-semibold'
                      : 'bg-[var(--bg-tertiary)] text-[var(--text-muted)] border-transparent hover:text-[var(--text-primary)]'
                  )}
                  title={
                    mode === 'ANY'
                      ? 'Model must include at least one selected variable'
                      : mode === 'ALL'
                      ? 'Model must include all selected variables'
                      : 'Model must include exactly the selected variables (no more, no less)'
                  }
                >
                  {mode}
                </button>
              ))}
            </div>
            <span className="text-xs text-[var(--text-muted)] italic">
              {state.filterMode === 'ANY' && 'at least one selected'}
              {state.filterMode === 'ALL' && 'all selected'}
              {state.filterMode === 'EXACT' && 'exactly these, no more'}
            </span>
          </div>

          {/* Include/Exclude Tabs */}
          <div className="flex items-center gap-1 border-b border-[var(--border-primary)]">
            <button
              type="button"
              onClick={() => setActiveTab('include')}
              className={clsx(
                'px-4 py-2 text-xs font-medium border-b-2 transition-colors -mb-px',
                activeTab === 'include'
                  ? 'border-[var(--accent-text)] text-[var(--accent-text)]'
                  : 'border-transparent text-[var(--text-muted)] hover:text-[var(--text-primary)]'
              )}
            >
              Include
              {state.selectedVariables.length > 0 && (
                <Badge variant="success" size="sm" className="ml-1.5">
                  {state.selectedVariables.length}
                </Badge>
              )}
            </button>
            <button
              type="button"
              onClick={() => setActiveTab('exclude')}
              className={clsx(
                'px-4 py-2 text-xs font-medium border-b-2 transition-colors -mb-px',
                activeTab === 'exclude'
                  ? 'border-[var(--destructive)] text-[var(--destructive-text)]'
                  : 'border-transparent text-[var(--text-muted)] hover:text-[var(--text-primary)]'
              )}
            >
              Exclude
              {state.excludeVariables.length > 0 && (
                <Badge variant="error" size="sm" className="ml-1.5">
                  {state.excludeVariables.length}
                </Badge>
              )}
            </button>
            <button
              type="button"
              onClick={() => setActiveTab('summary')}
              className={clsx(
                'px-4 py-2 text-xs font-medium border-b-2 transition-colors -mb-px',
                activeTab === 'summary'
                  ? 'border-[var(--info)] text-[var(--info-text)]'
                  : 'border-transparent text-[var(--text-muted)] hover:text-[var(--text-primary)]'
              )}
            >
              Summary
              <Badge variant="outline" size="sm" className="ml-1.5">
                {summaryData.uniqueVars}
              </Badge>
            </button>
          </div>

          {/* Summary Tab Content */}
          {activeTab === 'summary' ? (
            <>
              {/* Search */}
              <div className="relative">
                <Search className="absolute left-2.5 top-1/2 -translate-y-1/2 w-3.5 h-3.5 text-[var(--text-muted)]" />
                <Input
                  type="text"
                  value={searchQuery}
                  onChange={(e) => setSearchQuery(e.target.value)}
                  placeholder="Search variables..."
                  className="pl-8 text-xs"
                />
                {searchQuery && (
                  <button
                    type="button"
                    onClick={() => setSearchQuery('')}
                    className="absolute right-2 top-1/2 -translate-y-1/2 text-[var(--text-muted)] hover:text-[var(--text-primary)]"
                    aria-label="Clear search"
                  >
                    <X className="w-3.5 h-3.5" />
                  </button>
                )}
              </div>

              <div className="text-xs text-[var(--info-text)] font-medium">
                {summaryData.uniqueVars} unique variable{summaryData.uniqueVars !== 1 ? 's' : ''}{' '}
                <span className="text-[var(--text-muted)] font-normal">
                  found across {summaryData.modelCount} filtered model{summaryData.modelCount !== 1 ? 's' : ''}
                </span>
              </div>

              {/* Variable frequency table */}
              <div className="max-h-80 overflow-y-auto border border-[var(--border-secondary)] rounded-md">
                {filteredSummaryRows.length === 0 ? (
                  <div className="flex items-center justify-center h-20 text-[var(--text-muted)] text-xs">
                    No variables match search
                  </div>
                ) : (
                  filteredSummaryRows.map((row) => (
                    <div
                      key={row.variable}
                      className="flex items-center gap-2 px-3 py-1.5 text-sm hover:bg-[var(--bg-tertiary)] transition-colors"
                    >
                      <span className="flex-1 truncate font-mono text-xs text-[var(--text-primary)]">
                        {row.variable}
                      </span>
                      {/* Bar indicator */}
                      <div className="w-24 h-1.5 rounded-full bg-[var(--bg-tertiary)] overflow-hidden flex-shrink-0">
                        <div
                          className="h-full rounded-full bg-[color-mix(in_srgb,var(--info)_60%,transparent)]"
                          style={{ width: `${row.pct}%` }}
                        />
                      </div>
                      <span className="text-xs text-[var(--text-muted)] flex-shrink-0 w-16 text-right font-mono">
                        {row.count} <span className="opacity-60">({row.pct}%)</span>
                      </span>
                    </div>
                  ))
                )}
              </div>

              {/* Footer */}
              <div className="flex items-center justify-end text-xs">
                <span className="text-[var(--text-muted)] uppercase tracking-wider">Across: </span>
                <span className="font-semibold font-mono text-[var(--info-text)] ml-1">{summaryData.modelCount}</span>
                <span className="text-[var(--text-muted)] ml-1">
                  of {totalModels} models
                </span>
              </div>
            </>
          ) : (
            <>
              {/* Search and Actions */}
              <div className="flex items-center gap-2">
                <div className="relative flex-1">
                  <Search className="absolute left-2.5 top-1/2 -translate-y-1/2 w-3.5 h-3.5 text-[var(--text-muted)]" />
                  <Input
                    type="text"
                    value={searchQuery}
                    onChange={(e) => setSearchQuery(e.target.value)}
                    placeholder="Search variables..."
                    className="pl-8 text-xs"
                  />
                  {searchQuery && (
                    <button
                      type="button"
                      onClick={() => setSearchQuery('')}
                      className="absolute right-2 top-1/2 -translate-y-1/2 text-[var(--text-muted)] hover:text-[var(--text-primary)]"
                      aria-label="Clear search"
                    >
                      <X className="w-3.5 h-3.5" />
                    </button>
                  )}
                </div>
                <Button variant="ghost" size="sm" onClick={selectAll}>
                  Select All
                </Button>
                <Button variant="ghost" size="sm" onClick={clearSelection}>
                  Clear
                </Button>
              </div>

              {/* Contains Filters */}
              <div className="grid grid-cols-2 gap-3">
                <div>
                  <label className="block text-xs text-[var(--text-muted)] mb-1">Include Contains:</label>
                  <Input
                    type="text"
                    value={state.includeContains ?? ''}
                    onChange={(e) => handleIncludeContainsChange(e.target.value)}
                    placeholder="e.g., brent, dubai"
                    className="text-xs"
                  />
                  <p className="text-xs text-[var(--text-muted)] mt-0.5">Comma-separated patterns</p>
                </div>
                <div>
                  <label className="block text-xs text-[var(--text-muted)] mb-1">Exclude Contains:</label>
                  <Input
                    type="text"
                    value={state.excludeContains ?? ''}
                    onChange={(e) => handleExcludeContainsChange(e.target.value)}
                    placeholder="e.g., lag_, diff_"
                    className="text-xs"
                  />
                  <p className="text-xs text-[var(--text-muted)] mt-0.5">Comma-separated patterns</p>
                </div>
              </div>

              {/* Variable List */}
              <div className="max-h-64 overflow-y-auto border border-[var(--border-secondary)] rounded-md">
                {filteredVariables.length === 0 ? (
                  <div className="flex items-center justify-center h-20 text-[var(--text-muted)] text-xs">
                    No variables match search
                  </div>
                ) : (
                  filteredVariables.map((variable) => (
                    <VariableItem
                      key={variable}
                      variable={variable}
                      count={variableCounts[variable] || 0}
                      totalModels={totalModels}
                      isSelected={
                        activeTab === 'include'
                          ? state.selectedVariables.includes(variable)
                          : state.excludeVariables.includes(variable)
                      }
                      onToggle={activeTab === 'include' ? toggleIncludeVariable : toggleExcludeVariable}
                    />
                  ))
                )}
              </div>

              {/* Selected Variables Summary */}
              {(state.selectedVariables.length > 0 || state.excludeVariables.length > 0) && (
                <div className="space-y-2">
                  {state.selectedVariables.length > 0 && (
                    <div>
                      <span className="text-xs text-[var(--accent-text)] font-medium">
                        Include ({state.filterMode}):
                      </span>
                      <div className="flex flex-wrap gap-1 mt-1">
                        {state.selectedVariables.map((v) => (
                          <Badge key={v} variant="success" size="sm" removable onRemove={() => toggleIncludeVariable(v)}>
                            {v}
                          </Badge>
                        ))}
                      </div>
                    </div>
                  )}
                  {state.excludeVariables.length > 0 && (
                    <div>
                      <span className="text-xs text-[var(--destructive-text)] font-medium">Exclude:</span>
                      <div className="flex flex-wrap gap-1 mt-1">
                        {state.excludeVariables.map((v) => (
                          <Badge key={v} variant="error" size="sm" removable onRemove={() => toggleExcludeVariable(v)}>
                            {v}
                          </Badge>
                        ))}
                      </div>
                    </div>
                  )}
                </div>
              )}

              {/* Matching Count */}
              <div className="flex items-center justify-end text-xs">
                <span className="text-[var(--text-muted)] uppercase tracking-wider">Matching: </span>
                <span className="font-semibold font-mono text-[var(--accent-text)] ml-1">{matchingModelCount}</span>
                <span className="text-[var(--text-muted)] ml-1">models</span>
              </div>
            </>
          )}
        </CardContent>
      )}
    </Card>
  );
}
