/**
 * StatisticalTestsPanel - Run and display statistical tests for data exploration.
 * Supports distribution, stationarity, autocorrelation, relationship, and
 * multicollinearity test categories with traffic-light summaries.
 */

import { useState, useCallback } from 'react';
import {
  Activity,
  BarChart3,
  TrendingUp,
  Search,
  Shield,
  ChevronDown,
  ChevronRight,
  Download,
  Loader2,
  Info,
  FlaskConical,
  AlertCircle,
} from 'lucide-react';
import { Card, CardHeader, CardContent } from '../ui/Card';
import { Select } from '../ui/Select';
import { DataTable, type Column } from '../ui/DataTable';
import { Badge } from '../ui/Badge';
import { Button } from '../ui/Button';
import { API_BASE_URL, apiFetch, errorFromResponse } from '../../api/client';
import { toast } from '../ui/toastStore';
import { exportToCSV } from '../../utils/csvExport';

import {
  categoryTileText,
  formatPValue,
  formatStatistic as formatNumber,
  resolveGroupValue,
  stackedGroupsWarning,
  type StatisticalTestsResponse,
  type TestResult,
  type VIFResult,
} from './statisticalTestsHelpers';

export interface StatisticalTestsPanelProps {
  fileId: string;
  numericColumns: Array<{ value: string; label: string }>;
  defaultFeature?: string;
  defaultTarget?: string;
  groupColumn?: string | null;
  availableGroups?: string[];
}

// --- Category config ---

const CATEGORIES = [
  { key: 'distribution' as const, label: 'Distribution', icon: BarChart3, requiresTarget: false },
  { key: 'stationarity' as const, label: 'Stationarity', icon: TrendingUp, requiresTarget: false },
  { key: 'autocorrelation' as const, label: 'Autocorrelation', icon: Activity, requiresTarget: false },
  { key: 'relationship' as const, label: 'Relationship', icon: Search, requiresTarget: true },
  { key: 'multicollinearity' as const, label: 'Multicollinearity', icon: Shield, requiresTarget: false },
] as const;

type CategoryKey = (typeof CATEGORIES)[number]['key'];

const CATEGORY_ICONS: Record<string, typeof Activity> = {
  distribution: BarChart3,
  stationarity: TrendingUp,
  autocorrelation: Activity,
  relationship: Search,
  multicollinearity: Shield,
};

// --- Reference guide content ---

const TEST_REFERENCE: Array<{ test: string; description: string; threshold: string }> = [
  { test: 'Shapiro-Wilk', description: 'Tests whether data follows a normal distribution.', threshold: 'p < 0.05 rejects normality' },
  { test: 'Jarque-Bera', description: 'Tests normality based on skewness and kurtosis.', threshold: 'p < 0.05 rejects normality' },
  { test: "D'Agostino-Pearson", description: 'Omnibus test combining skewness and kurtosis tests.', threshold: 'p < 0.05 rejects normality' },
  { test: 'ADF (Augmented Dickey-Fuller)', description: 'Tests whether a time series has a unit root (non-stationary).', threshold: 'p < 0.05 rejects unit root (stationary)' },
  { test: 'KPSS', description: 'Tests stationarity around a deterministic trend.', threshold: 'p < 0.05 rejects stationarity' },
  { test: 'Ljung-Box', description: 'Tests whether autocorrelations of a time series are zero.', threshold: 'p < 0.05 indicates significant autocorrelation' },
  { test: 'Durbin-Watson', description: 'Tests for first-order autocorrelation in residuals.', threshold: 'Stat near 2 = no autocorrelation; <1.5 or >2.5 = concern' },
  { test: 'Pearson Correlation', description: 'Measures linear relationship between two variables.', threshold: '|r| > 0.7 strong, 0.3-0.7 moderate, <0.3 weak' },
  { test: 'Spearman Correlation', description: 'Measures monotonic relationship using ranks.', threshold: 'Same thresholds as Pearson; p < 0.05 for significance' },
  { test: 'VIF (Variance Inflation Factor)', description: 'Measures multicollinearity between predictors.', threshold: 'VIF > 10 = high collinearity, 5-10 = moderate, <5 = low' },
];

// --- Helpers ---

function colorToBadgeVariant(color: string): 'success' | 'warning' | 'error' | 'outline' {
  if (color === 'green') return 'success';
  if (color === 'yellow') return 'warning';
  if (color === 'red') return 'error';
  return 'outline';
}

function colorToIndicatorClass(color: string): string {
  if (color === 'green') return 'bg-[var(--success)]';
  if (color === 'yellow') return 'bg-[var(--warning)]';
  if (color === 'red') return 'bg-[var(--destructive)]';
  return 'bg-[var(--text-muted)]';
}

// --- Component ---

export function StatisticalTestsPanel({
  fileId,
  numericColumns,
  defaultFeature,
  defaultTarget,
  groupColumn,
  availableGroups = [],
}: StatisticalTestsPanelProps) {
  // Controls state
  const [featureCol, setFeatureCol] = useState(defaultFeature || numericColumns[0]?.value || '');
  const [targetCol, setTargetCol] = useState(defaultTarget || '');
  const [selectedCategories, setSelectedCategories] = useState<Set<CategoryKey>>(
    new Set(['distribution', 'stationarity', 'autocorrelation'])
  );
  // null = not chosen yet: a panel starts on its first group, never on the stack.
  const [groupChoice, setGroupChoice] = useState<string | null>(null);
  const groupVal = resolveGroupValue(groupChoice, groupColumn, availableGroups);
  /** Group and categories the results on screen were run with. */
  const [ranWith, setRanWith] = useState<{ groupVal: string; categories: string[] } | null>(null);

  // Results state
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [results, setResults] = useState<StatisticalTestsResponse | null>(null);

  // VIF state
  const [vifLoading, setVifLoading] = useState(false);
  const [vifResults, setVifResults] = useState<VIFResult[] | null>(null);
  const [vifExpanded, setVifExpanded] = useState(false);

  // Reference guide state
  const [refExpanded, setRefExpanded] = useState(false);

  // Toggle category pills
  const toggleCategory = useCallback((key: CategoryKey) => {
    setSelectedCategories(prev => {
      const next = new Set(prev);
      if (next.has(key)) {
        next.delete(key);
      } else {
        next.add(key);
      }
      return next;
    });
  }, []);

  // Run tests handler
  const handleRunTests = useCallback(async () => {
    if (!fileId || !featureCol) return;

    setLoading(true);
    setError(null);
    setResults(null);

    try {
      const body: Record<string, unknown> = {
        file_id: fileId,
        feature_col: featureCol,
        test_categories: Array.from(selectedCategories),
      };
      if (targetCol) {
        body.target_col = targetCol;
      }
      if (groupColumn && groupVal) {
        body.group_col = groupColumn;
        body.group_val = groupVal;
      }

      const resp = await apiFetch(`${API_BASE_URL}/data/statistical-tests`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(body),
      });

      if (!resp.ok) {
        throw await errorFromResponse(resp, { fallback: `Statistical tests failed (${resp.status})` });
      }

      const data: StatisticalTestsResponse = await resp.json();
      setResults(data);
      setRanWith({ groupVal, categories: Array.from(selectedCategories) });
    } catch (err) {
      const msg = err instanceof Error ? err.message : 'Statistical tests failed';
      setError(msg);
      toast.error('Statistical Tests Failed', msg);
    } finally {
      setLoading(false);
    }
  }, [fileId, featureCol, targetCol, selectedCategories, groupColumn, groupVal]);

  // Calculate VIF for all features
  const handleCalculateVIF = useCallback(async () => {
    if (!fileId) return;

    setVifLoading(true);

    try {
      const body: Record<string, unknown> = {
        file_id: fileId,
        feature_col: featureCol,
        test_categories: [],
        calculate_all_vif: true,
      };
      if (groupColumn && groupVal) {
        body.group_col = groupColumn;
        body.group_val = groupVal;
      }

      const resp = await apiFetch(`${API_BASE_URL}/data/statistical-tests`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(body),
      });

      if (!resp.ok) {
        throw await errorFromResponse(resp, { fallback: `VIF calculation failed (${resp.status})` });
      }

      const data: StatisticalTestsResponse = await resp.json();
      setVifResults(data.vif_all ?? null);
    } catch (err) {
      const msg = err instanceof Error ? err.message : 'VIF calculation failed';
      toast.error('VIF Calculation Failed', msg);
    } finally {
      setVifLoading(false);
    }
  }, [fileId, featureCol, groupColumn, groupVal]);

  // Export results as CSV
  const handleExportCSV = useCallback(() => {
    if (!results?.results.length) return;

    const exportData = results.results.map(r => ({
      Category: r.category,
      Test: r.test,
      Statistic: r.statistic !== null ? r.statistic : '',
      'P-Value': r.p_value !== null ? r.p_value : '',
      Result: r.color === 'green' ? 'Pass' : r.color === 'red' ? 'Fail' : r.color === 'yellow' ? 'Warning' : 'N/A',
      Interpretation: r.interpretation,
    }));

    exportToCSV(exportData, `statistical_tests_${featureCol}`);
  }, [results, featureCol]);

  // DataTable columns for results
  const resultColumns: Column<TestResult>[] = [
    {
      key: 'category',
      header: 'Category',
      sortable: true,
      render: (val) => {
        const cat = String(val);
        const Icon = CATEGORY_ICONS[cat] || Activity;
        return (
          <span className="flex items-center gap-1.5 capitalize">
            <Icon className="w-3.5 h-3.5 text-[var(--text-muted)]" />
            {cat}
          </span>
        );
      },
    },
    { key: 'test', header: 'Test', sortable: true },
    {
      key: 'statistic',
      header: 'Statistic',
      sortable: true,
      align: 'right',
      render: (val) => <span className="font-mono text-xs">{formatNumber(val as number | null)}</span>,
    },
    {
      key: 'p_value',
      header: 'P-Value',
      sortable: true,
      align: 'right',
      render: (val) => {
        const pVal = val as number | null;
        return <span className="font-mono text-xs">{formatPValue(pVal)}</span>;
      },
    },
    {
      key: 'color',
      header: 'Result',
      sortable: true,
      align: 'center',
      render: (val) => {
        const color = String(val);
        const label = color === 'green' ? 'Pass' : color === 'red' ? 'Fail' : color === 'yellow' ? 'Warning' : 'N/A';
        return <Badge variant={colorToBadgeVariant(color)} size="sm">{label}</Badge>;
      },
    },
    {
      key: 'interpretation',
      header: 'Interpretation',
      render: (val) => <span className="text-xs text-[var(--text-secondary)]">{String(val)}</span>,
    },
  ];

  // VIF table columns
  const vifColumns: Column<VIFResult>[] = [
    { key: 'feature', header: 'Feature', sortable: true },
    {
      key: 'vif',
      header: 'VIF',
      sortable: true,
      align: 'right',
      render: (val) => <span className="font-mono text-xs">{formatNumber(val as number | null)}</span>,
    },
    {
      key: 'interpretation',
      header: 'Interpretation',
      render: (val) => <span className="text-xs text-[var(--text-secondary)]">{String(val)}</span>,
    },
    {
      key: 'color',
      header: 'Status',
      align: 'center',
      render: (val) => {
        const color = String(val);
        const label = color === 'green' ? 'OK' : color === 'red' ? 'High' : color === 'yellow' ? 'Moderate' : 'N/A';
        return <Badge variant={colorToBadgeVariant(color)} size="sm">{label}</Badge>;
      },
    },
  ];

  // Warn for the selection about to run and for stacked results still on screen.
  const nGroups = availableGroups.length;
  const stackedWarning =
    stackedGroupsWarning({ groupColumn, nGroups, groupVal, categories: selectedCategories }) ??
    (results && ranWith
      ? stackedGroupsWarning({ groupColumn, nGroups, groupVal: ranWith.groupVal, categories: ranWith.categories })
      : null);

  return (
    <Card>
      <CardHeader>
        <div className="flex items-center gap-2 flex-1">
          <FlaskConical className="w-5 h-5" />
          Statistical Tests
          {groupVal && (
            <Badge variant="info" size="sm">Group: {groupVal}</Badge>
          )}
        </div>
      </CardHeader>
      <CardContent>
        <div className="space-y-5">
          {/* Section 1: Controls */}
          <div className="flex flex-wrap items-end gap-3">
            <div className="min-w-[160px]">
              <label className="text-xs text-[var(--text-muted)] mb-1 block">Feature</label>
              <Select
                value={featureCol}
                onChange={(v) => setFeatureCol(v)}
                options={numericColumns}
              />
            </div>
            <div className="min-w-[160px]">
              <label className="text-xs text-[var(--text-muted)] mb-1 block">Target (optional)</label>
              <Select
                value={targetCol}
                onChange={(v) => setTargetCol(v)}
                options={[
                  { value: '', label: 'None' },
                  ...numericColumns.filter(c => c.value !== featureCol),
                ]}
              />
            </div>

            {/* Category pills */}
            <div className="flex-1 min-w-[200px]">
              <label className="text-xs text-[var(--text-muted)] mb-1 block">Test Categories</label>
              <div className="flex flex-wrap gap-1.5">
                {CATEGORIES.map(cat => {
                  const active = selectedCategories.has(cat.key);
                  const disabled = cat.requiresTarget && !targetCol;
                  return (
                    <button
                      key={cat.key}
                      onClick={() => !disabled && toggleCategory(cat.key)}
                      disabled={disabled}
                      className={`
                        px-2.5 py-1 text-xs rounded-full font-medium transition-colors
                        ${active
                          ? 'bg-[color-mix(in_srgb,var(--accent-text)_20%,transparent)] text-[var(--accent-text)] border border-[color-mix(in_srgb,var(--accent-text)_30%,transparent)]'
                          : 'bg-[var(--bg-tertiary)] text-[var(--text-muted)] border border-[var(--border-secondary)]'
                        }
                        ${disabled
                          ? 'opacity-40 cursor-not-allowed'
                          : 'hover:border-[color-mix(in_srgb,var(--accent-text)_40%,transparent)] cursor-pointer'
                        }
                      `}
                      title={disabled ? 'Select a target column to enable' : ''}
                    >
                      {cat.label}
                    </button>
                  );
                })}
              </div>
            </div>

            {/* Group selector */}
            {groupColumn && availableGroups.length > 0 && (
              <div className="min-w-[140px]">
                <label className="text-xs text-[var(--text-muted)] mb-1 block">Group</label>
                <Select
                  value={groupVal}
                  aria-label="Group"
                  onChange={(v) => setGroupChoice(v)}
                  options={[
                    { value: '', label: 'All groups stacked' },
                    ...availableGroups.map(g => ({ value: g, label: g })),
                  ]}
                />
              </div>
            )}

            <Button
              variant="primary"
              size="sm"
              onClick={handleRunTests}
              disabled={loading || !featureCol || selectedCategories.size === 0}
            >
              {loading ? (
                <>
                  <Loader2 className="w-4 h-4 mr-1 animate-spin" />
                  Running...
                </>
              ) : (
                'Run Tests'
              )}
            </Button>
          </div>

          {/* Error */}
          {error && (
            <div className="flex items-center gap-2 px-3 py-2 rounded-lg bg-[color-mix(in_srgb,var(--destructive)_10%,transparent)] border border-[color-mix(in_srgb,var(--destructive)_30%,transparent)]">
              <AlertCircle className="w-4 h-4 text-[var(--destructive)] shrink-0" />
              <span className="text-sm text-[var(--destructive-text)]">{error}</span>
            </div>
          )}

          {stackedWarning && (
            <div
              role="status"
              data-testid="stat-tests-stacked-warning"
              className="flex items-start gap-2 px-3 py-2 rounded-lg bg-[color-mix(in_srgb,var(--warning)_10%,transparent)] border border-[color-mix(in_srgb,var(--warning)_30%,transparent)]"
            >
              <AlertCircle className="w-4 h-4 mt-0.5 text-[var(--warning)] shrink-0" />
              <span className="text-sm text-[var(--warning-text)]">{stackedWarning}</span>
            </div>
          )}

          {/* Section 2: Traffic light summary */}
          {results?.summary && results.summary.length > 0 && (
            <div className="grid grid-cols-2 sm:grid-cols-3 md:grid-cols-5 gap-3">
              {results.summary.map(cat => {
                const Icon = CATEGORY_ICONS[cat.category] || Activity;
                return (
                  <div
                    key={cat.category}
                    data-testid={`stat-tests-tile-${cat.category}`}
                    className="flex items-center gap-3 px-3 py-2.5 rounded-lg border border-[var(--border-secondary)] bg-[var(--bg-tertiary)]"
                  >
                    <Icon className="w-4 h-4 text-[var(--text-muted)] shrink-0" />
                    <div className="flex-1 min-w-0">
                      <div className="text-xs font-medium text-[var(--text-primary)] capitalize truncate">
                        {cat.category}
                      </div>
                      <div className="text-xs text-[var(--text-muted)]">
                        {categoryTileText(cat)}
                      </div>
                    </div>
                    <span className={`w-3 h-3 rounded-full shrink-0 ${colorToIndicatorClass(cat.color)}`} />
                  </div>
                );
              })}
            </div>
          )}

          {/* Section 3: Results table */}
          {results?.results && results.results.length > 0 && (
            <div className="space-y-2">
              <div className="flex items-center justify-between">
                <span className="text-xs text-[var(--text-muted)]">
                  {results.results.length} test{results.results.length !== 1 ? 's' : ''} completed
                </span>
                <Button variant="ghost" size="sm" onClick={handleExportCSV}>
                  <Download className="w-3.5 h-3.5 mr-1" />
                  Export CSV
                </Button>
              </div>
              <DataTable
                columns={resultColumns}
                data={results.results}
                keyField={(row, idx) => `${row.category}-${row.test}-${idx}`}
                compact
                maxHeight="400px"
                stickyHeader
              />
            </div>
          )}

          {/* Section 4: VIF All Features (collapsible) */}
          <div className="border border-[var(--border-secondary)] rounded-lg overflow-hidden">
            <button
              onClick={() => setVifExpanded(!vifExpanded)}
              className="w-full flex items-center gap-2 px-3 py-2 text-sm font-medium text-[var(--text-primary)] bg-[var(--bg-tertiary)] hover:bg-[var(--bg-tertiary)]/80 transition-colors"
            >
              {vifExpanded ? (
                <ChevronDown className="w-4 h-4 text-[var(--text-muted)]" />
              ) : (
                <ChevronRight className="w-4 h-4 text-[var(--text-muted)]" />
              )}
              <Shield className="w-4 h-4 text-[var(--text-muted)]" />
              VIF All Features
            </button>
            {vifExpanded && (
              <div className="p-3 space-y-3 border-t border-[var(--border-secondary)]">
                <Button
                  variant="secondary"
                  size="sm"
                  onClick={handleCalculateVIF}
                  disabled={vifLoading}
                >
                  {vifLoading ? (
                    <>
                      <Loader2 className="w-4 h-4 mr-1 animate-spin" />
                      Calculating...
                    </>
                  ) : (
                    'Calculate VIF for All Features'
                  )}
                </Button>
                {vifResults && vifResults.length > 0 && (
                  <DataTable
                    columns={vifColumns}
                    data={[...vifResults].sort((a, b) => (b.vif ?? 0) - (a.vif ?? 0))}
                    keyField={(row, idx) => `${row.feature}-${idx}`}
                    compact
                    maxHeight="300px"
                    stickyHeader
                  />
                )}
                {vifResults && vifResults.length === 0 && (
                  <p className="text-xs text-[var(--text-muted)]">No numeric features available for VIF calculation.</p>
                )}
              </div>
            )}
          </div>

          {/* Section 5: Test Reference Guide (collapsible) */}
          <div className="border border-[var(--border-secondary)] rounded-lg overflow-hidden">
            <button
              onClick={() => setRefExpanded(!refExpanded)}
              className="w-full flex items-center gap-2 px-3 py-2 text-sm font-medium text-[var(--text-primary)] bg-[var(--bg-tertiary)] hover:bg-[var(--bg-tertiary)]/80 transition-colors"
            >
              {refExpanded ? (
                <ChevronDown className="w-4 h-4 text-[var(--text-muted)]" />
              ) : (
                <ChevronRight className="w-4 h-4 text-[var(--text-muted)]" />
              )}
              <Info className="w-4 h-4 text-[var(--text-muted)]" />
              Test Reference Guide
            </button>
            {refExpanded && (
              <div className="border-t border-[var(--border-secondary)]">
                <table className="w-full text-xs">
                  <thead>
                    <tr className="border-b border-[var(--border-secondary)]">
                      <th className="text-left px-3 py-2 text-[var(--text-muted)] font-medium">Test</th>
                      <th className="text-left px-3 py-2 text-[var(--text-muted)] font-medium">Description</th>
                      <th className="text-left px-3 py-2 text-[var(--text-muted)] font-medium">Threshold</th>
                    </tr>
                  </thead>
                  <tbody>
                    {TEST_REFERENCE.map((ref, idx) => (
                      <tr
                        key={ref.test}
                        className={idx % 2 === 0 ? 'bg-[var(--bg-secondary)]' : 'bg-[var(--bg-tertiary)]/50'}
                      >
                        <td className="px-3 py-1.5 font-medium text-[var(--text-primary)] whitespace-nowrap">{ref.test}</td>
                        <td className="px-3 py-1.5 text-[var(--text-secondary)]">{ref.description}</td>
                        <td className="px-3 py-1.5 text-[var(--text-muted)] font-mono">{ref.threshold}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}
          </div>
        </div>
      </CardContent>
    </Card>
  );
}
