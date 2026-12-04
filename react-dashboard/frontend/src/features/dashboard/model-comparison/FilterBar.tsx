/**
 * FilterBar - Filter panel for model comparison with multi-select dropdowns.
 * Supports: Workflow, Group, Model, Model Group, Split, Year, Month filters.
 * All filters cascade - selecting one updates available options in others.
 */

import { Filter, RefreshCw, Users } from 'lucide-react';
import { Card, CardHeader, CardContent } from '../../../components/ui/Card';
import { MultiSelect } from '../../../components/ui/MultiSelect';
import { Button } from '../../../components/ui/Button';
import { Badge } from '../../../components/ui/Badge';
import { Switch } from '../../../components/ui/Switch';
import type { ModelFilters } from '../../../types/modelResults';

const MONTH_NAMES = [
  '', 'January', 'February', 'March', 'April', 'May', 'June',
  'July', 'August', 'September', 'October', 'November', 'December',
];

interface FilterBarProps {
  filters: ModelFilters;
  filterOptions: {
    workflows: string[];
    groups: string[];
    models: string[];
    modelTypes: string[];
    modelGroups: string[];
    splits: string[];
    years?: number[];
    months?: number[];
  };
  onFiltersChange: (filters: Partial<ModelFilters>) => void;
  onReset: () => void;
  modelCount: number;
  /** C4: Grouped Analysis toggle */
  groupedAnalysis?: boolean;
  onGroupedAnalysisChange?: (val: boolean) => void;
}

export function FilterBar({ filters, filterOptions, onFiltersChange, onReset, modelCount, groupedAnalysis, onGroupedAnalysisChange }: FilterBarProps) {
  const hasActiveFilters = filters.workflows.length > 0 ||
    filters.groups.length > 0 ||
    filters.models.length > 0 ||
    filters.modelGroups.length > 0 ||
    filters.splits.length > 0 ||
    filters.years.length > 0 ||
    filters.months.length > 0;

  return (
    <Card>
      <CardHeader>
        <Filter className="w-5 h-5" />
        Filters & Options
        {hasActiveFilters && (
          <Badge variant="warning" size="sm" className="ml-2">
            Active
          </Badge>
        )}
        <Badge variant="info" size="sm" className="ml-auto">
          {modelCount} models
        </Badge>
      </CardHeader>
      <CardContent className="space-y-4">
        {/* Row 1: Model-level filters */}
        <div className="grid grid-cols-1 sm:grid-cols-2 md:grid-cols-3 lg:grid-cols-5 gap-4">
          <MultiSelect
            label="Workflow"
            options={filterOptions.workflows.map((w) => ({ value: w, label: w }))}
            value={filters.workflows}
            onChange={(v) => onFiltersChange({ workflows: v })}
            placeholder="All Workflows"
            compact
          />
          <MultiSelect
            label="Group"
            options={filterOptions.groups.map((g) => ({ value: g, label: g }))}
            value={filters.groups}
            onChange={(v) => onFiltersChange({ groups: v })}
            placeholder="All Groups"
            compact
          />
          <MultiSelect
            label="Model"
            options={filterOptions.models.map((m) => ({ value: m, label: m }))}
            value={filters.models}
            onChange={(v) => onFiltersChange({ models: v })}
            placeholder="All Models"
            compact
          />
          <MultiSelect
            label="Model Group"
            options={filterOptions.modelGroups.map((g) => ({ value: g, label: g }))}
            value={filters.modelGroups}
            onChange={(v) => onFiltersChange({ modelGroups: v })}
            placeholder="All Types"
            compact
          />
          <MultiSelect
            label="Split"
            options={filterOptions.splits.map((s) => ({ value: s, label: s }))}
            value={filters.splits}
            onChange={(v) => onFiltersChange({ splits: v })}
            placeholder="All Splits"
            compact
          />
        </div>

        {/* Row 2: Date filters (Year + Month) */}
        {((filterOptions.years && filterOptions.years.length > 0) ||
          (filterOptions.months && filterOptions.months.length > 0)) && (
          <div className="grid grid-cols-2 md:grid-cols-4 gap-4">
            {filterOptions.years && filterOptions.years.length > 0 && (
              <MultiSelect
                label="Year"
                options={filterOptions.years.map((y) => ({ value: String(y), label: String(y) }))}
                value={filters.years.map(String)}
                onChange={(v) => onFiltersChange({ years: v.map(Number) })}
                placeholder="All Years"
                compact
              />
            )}
            {filterOptions.months && filterOptions.months.length > 0 && (
              <MultiSelect
                label="Month"
                options={filterOptions.months.map((m) => ({
                  value: String(m),
                  label: MONTH_NAMES[m] || String(m),
                }))}
                value={filters.months.map(String)}
                onChange={(v) => onFiltersChange({ months: v.map(Number) })}
                placeholder="All Months"
                compact
              />
            )}
          </div>
        )}

        <div className="flex items-center justify-between">
          <Button variant="ghost" size="sm" onClick={onReset}>
            <RefreshCw className="w-4 h-4 mr-2" />
            Reset All Filters
          </Button>
          {/* C4: Grouped Analysis toggle */}
          {onGroupedAnalysisChange && (
            <div className="flex items-center gap-2">
              <Users className="w-4 h-4 text-[var(--text-muted)]" />
              <span className="text-sm text-[var(--text-muted)]">Grouped Analysis</span>
              <Switch checked={groupedAnalysis ?? false} onChange={onGroupedAnalysisChange} size="sm" />
            </div>
          )}
        </div>
      </CardContent>
    </Card>
  );
}
