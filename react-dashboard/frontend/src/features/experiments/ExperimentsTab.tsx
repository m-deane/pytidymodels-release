/**
 * Experiments tab: the run history.
 *
 * A table of past runs read from the dashboard's own stored results (no
 * tracking service), one page at a time. Runs can be searched, filtered by
 * status and fit mode, sorted by a column, named, and two of them compared
 * side by side. "Reopen" loads a run's results the way a just-finished run
 * does, puts its dataset on the Data tab and opens Model Comparison;
 * "Load settings" puts the run's settings back into the builder.
 */

import { useCallback, useEffect, useState } from 'react';
import {
  AlertCircle,
  ArrowDown,
  ArrowUp,
  ArrowUpDown,
  Check,
  FlaskConical,
  FolderOpen,
  GitCompare,
  Loader2,
  Pencil,
  RefreshCw,
  Search,
  Settings2,
  X,
} from 'lucide-react';

import {
  listRuns,
  MAX_RUN_NAME,
  renameRun,
  RUNS_PAGE_SIZE,
  type RunListResponse,
  type RunSortKey,
  type RunSummary,
} from '../../api/experiments';
import { EmptyState } from '../../components/common/EmptyState';
import { GO_TO_BUILD_LABEL, goToBuild } from '../../components/common/noRunActions';
import { Badge } from '../../components/ui/Badge';
import { Button } from '../../components/ui/Button';
import { Card, CardContent, CardHeader } from '../../components/ui/Card';
import { toast } from '../../components/ui/toastStore';
import { useNavigationStore } from '../../store/navigationStore';
import { useResultsStore } from '../../store/resultsStore';
import { useRunIdentityStore } from '../../store/runIdentityStore';
import { formatMetric } from '../../utils/numberFormat';
import { rememberRun, reopenRun, runLabel } from './reopenRun';
import { runLoadFailureReason } from '../../services/runResultNotice';
import {
  ariaSort,
  COMPARE_COUNT,
  countText,
  DEFAULT_SORT,
  FIT_MODE_FILTERS,
  nextSort,
  reopenDatasetMessage,
  settingsNotice,
  setupText,
  STATUS_FILTERS,
  toggleCompared,
  type RunSort,
} from './experimentsHelpers';
import { RunComparePanel } from './RunComparePanel';
import { fetchRunConfig, loadRunSettings, restoreRunDataset } from './runSettings';

const STATUS_BADGE: Record<string, { label: string; variant: 'success' | 'warning' | 'error' | 'secondary' }> = {
  completed: { label: 'Completed', variant: 'success' },
  completed_with_errors: { label: 'Completed with errors', variant: 'warning' },
  failed: { label: 'Failed', variant: 'error' },
  cancelled: { label: 'Cancelled', variant: 'secondary' },
};

/** How long typing in the search field waits before the list is asked for. */
const SEARCH_DELAY_MS = 300;

function formatWhen(iso: string): string {
  const when = new Date(iso);
  return Number.isNaN(when.getTime()) ? iso : when.toLocaleString();
}

function dataFileText(run: RunSummary): string {
  return run.data_file_name ?? run.data_file_id ?? 'Not recorded';
}

function metricValueText(run: RunSummary): string {
  if (run.primary_value === null) return 'No score';
  return formatMetric(run.primary_value, { metric: run.primary_metric, fallback: 'No score' });
}

/** What the score is: which rows it was computed on, and for which model. */
function metricValueTitle(run: RunSummary): string | undefined {
  if (run.primary_value === null) {
    return `This run has no holdout or cross-validation ${run.primary_metric.toUpperCase()} score.`;
  }
  const rows = run.primary_split === 'cv' ? 'cross-validation' : 'holdout (test)';
  const scope = run.primary_scope === 'mean_of_groups' ? ', mean over its groups' : '';
  return `Best model${run.best_model ? ` (${run.best_model})` : ''} on ${rows} rows${scope}.`;
}

/** Label shown before a cell's value when the table is stacked at phone width. */
function CellLabel({ children }: { children: string }) {
  return (
    <span className="mr-2 text-xs font-medium uppercase tracking-wider text-[var(--text-muted)] sm:hidden">
      {children}
    </span>
  );
}

const CELL = 'block px-3 py-1 align-top sm:table-cell sm:py-2';
const CONTROL =
  'form-control rounded-[var(--radius-md)] border border-[var(--border)] bg-[var(--surface)] px-2.5 py-1.5 text-sm text-[var(--text-primary)] focus:outline-none focus:ring-2 focus:ring-[var(--ring)]';

/** A column header that sorts the list; a second click reverses the order. */
function SortHeader({
  label,
  sortKey,
  sort,
  onSort,
}: {
  label: string;
  sortKey: RunSortKey;
  sort: RunSort;
  onSort: (key: RunSortKey) => void;
}) {
  const state = ariaSort(sort, sortKey);
  const Icon = state === 'ascending' ? ArrowUp : state === 'descending' ? ArrowDown : ArrowUpDown;
  return (
    <th scope="col" className="px-3 py-2 font-medium" aria-sort={state}>
      <button
        type="button"
        onClick={() => onSort(sortKey)}
        className="inline-flex items-center gap-1 uppercase tracking-wider hover:text-[var(--text-primary)] focus:outline-none focus-visible:ring-2 focus-visible:ring-[var(--ring)]"
        title={`Sort by ${label.toLowerCase()}`}
      >
        {label}
        <Icon className={`h-3 w-3 ${state === 'none' ? 'opacity-50' : ''}`} aria-hidden="true" />
      </button>
    </th>
  );
}

/** The run's name, with an edit-in-place field. An empty name clears it. */
function RunName({ run, onRenamed }: { run: RunSummary; onRenamed: (name: string | null) => void }) {
  const [editing, setEditing] = useState(false);
  const [draft, setDraft] = useState(run.name ?? '');
  const [saving, setSaving] = useState(false);
  const when = formatWhen(run.ran_at);

  const save = async () => {
    setSaving(true);
    try {
      const stored = await renameRun(run.job_id, draft);
      onRenamed(stored);
      setEditing(false);
    } catch (err) {
      toast.error('The name was not saved', err instanceof Error ? err.message : 'Try again.');
    } finally {
      setSaving(false);
    }
  };

  if (!editing) {
    return (
      <span className="inline-flex max-w-full items-center gap-1">
        <span
          className={`min-w-0 break-words ${run.name ? 'font-medium' : 'text-[var(--text-muted)]'}`}
          data-testid="experiments-name"
        >
          {run.name ?? 'Unnamed'}
        </span>
        <button
          type="button"
          onClick={() => {
            setDraft(run.name ?? '');
            setEditing(true);
          }}
          className="shell-hit rounded p-1 text-[var(--text-muted)] hover:text-[var(--text-primary)] focus:outline-none focus-visible:ring-2 focus-visible:ring-[var(--ring)]"
          aria-label={`${run.name ? 'Rename' : 'Name'} run of ${when}`}
          title={run.name ? 'Rename this run' : 'Name this run'}
        >
          <Pencil className="h-3.5 w-3.5" aria-hidden="true" />
        </button>
      </span>
    );
  }

  return (
    <form
      className="flex flex-wrap items-center gap-1"
      onSubmit={(event) => {
        event.preventDefault();
        void save();
      }}
    >
      <input
        autoFocus
        value={draft}
        maxLength={MAX_RUN_NAME}
        onChange={(event) => setDraft(event.target.value)}
        onKeyDown={(event) => {
          if (event.key === 'Escape') setEditing(false);
        }}
        aria-label={`Name for run of ${when}`}
        placeholder="Run name"
        className={`${CONTROL} w-44 max-w-full`}
        disabled={saving}
      />
      <Button type="submit" variant="outline" size="sm" disabled={saving} aria-label="Save the name">
        {saving ? <Loader2 className="h-4 w-4 animate-spin" /> : <Check className="h-4 w-4" />}
      </Button>
      <Button type="button" variant="ghost" size="sm" onClick={() => setEditing(false)} disabled={saving} aria-label="Cancel renaming">
        <X className="h-4 w-4" />
      </Button>
    </form>
  );
}

export function ExperimentsTab() {
  const [page, setPage] = useState<RunListResponse | null>(null);
  const [offset, setOffset] = useState(0);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [reopening, setReopening] = useState<string | null>(null);
  const [reloadNonce, setReloadNonce] = useState(0);
  const [searchText, setSearchText] = useState('');
  const [query, setQuery] = useState('');
  const [status, setStatus] = useState('');
  const [fitMode, setFitMode] = useState('');
  const [sort, setSort] = useState<RunSort>(DEFAULT_SORT);
  const [compared, setCompared] = useState<RunSummary[]>([]);
  const [showCompare, setShowCompare] = useState(false);
  const [confirmSettings, setConfirmSettings] = useState<string | null>(null);
  const [loadingSettings, setLoadingSettings] = useState<string | null>(null);
  const activeJobId = useResultsStore((s) => {
    const active = s.results.find((r) => r.id === s.activeResultId);
    return active ? active.jobId ?? active.id : null;
  });

  // The list is asked for a moment after the last keystroke, from its start.
  useEffect(() => {
    const timer = setTimeout(() => {
      setQuery(searchText.trim());
      setOffset(0);
    }, SEARCH_DELAY_MS);
    return () => clearTimeout(timer);
  }, [searchText]);

  useEffect(() => {
    let cancelled = false;
    setLoading(true);
    setError(null);
    listRuns({ limit: RUNS_PAGE_SIZE, offset, q: query, status, fitMode, sort: sort.key, order: sort.order })
      .then((response) => {
        if (cancelled) return;
        setPage(response);
        response.runs.forEach(rememberRun);
      })
      .catch((err: unknown) => {
        if (!cancelled) setError(err instanceof Error ? err.message : 'Could not load the run history.');
      })
      .finally(() => {
        if (!cancelled) setLoading(false);
      });
    return () => {
      cancelled = true;
    };
  }, [offset, reloadNonce, query, status, fitMode, sort]);

  const refresh = useCallback(() => setReloadNonce((n) => n + 1), []);
  const filtered = Boolean(query || status || fitMode);

  const handleSort = (key: RunSortKey) => {
    setSort((current) => nextSort(current, key));
    setOffset(0);
  };

  const clearFilters = () => {
    setSearchText('');
    setQuery('');
    setStatus('');
    setFitMode('');
    setOffset(0);
  };

  const handleRenamed = (jobId: string, name: string | null) => {
    useRunIdentityStore.getState().setName(jobId, name);
    setPage((current) =>
      current ? { ...current, runs: current.runs.map((r) => (r.job_id === jobId ? { ...r, name } : r)) } : current,
    );
    setCompared((current) => current.map((r) => (r.job_id === jobId ? { ...r, name } : r)));
  };

  const handleReopen = async (run: RunSummary) => {
    setReopening(run.job_id);
    try {
      const result = await reopenRun(run);
      // The run's dataset goes back on the Data tab, so Explore and the
      // builder show the data these results came from.
      let datasetNote: string | null = null;
      try {
        const config = await fetchRunConfig(run.job_id);
        datasetNote = reopenDatasetMessage(await restoreRunDataset(config), config.data_file_name);
      } catch {
        datasetNote = 'Its dataset could not be put back on the Data tab; the results are loaded.';
      }
      toast.success(
        'Run reopened',
        [`Loaded ${result.modelStats.length} model(s) from "${result.name}".`, datasetNote].filter(Boolean).join(' '),
      );
      useNavigationStore.getState().navigateToDashboard('comparison');
    } catch (err) {
      // Name the run, say why, and offer the same load again.
      toast.error(`Could not reopen "${runLabel(run)}"`, runLoadFailureReason(err), {
        label: 'Retry',
        onClick: () => {
          void handleReopen(run);
        },
      });
    } finally {
      setReopening(null);
    }
  };

  const handleLoadSettings = async (run: RunSummary) => {
    setConfirmSettings(null);
    setLoadingSettings(run.job_id);
    try {
      const notice = settingsNotice(await loadRunSettings(run.job_id), run.data_file_name);
      if (notice.kind === 'error') toast.error(notice.title, notice.detail);
      else if (notice.kind === 'info') toast.info(notice.title, notice.detail);
      else {
        toast.success(notice.title, notice.detail);
        useNavigationStore.getState().navigateToWorkflow('build');
      }
    } catch (err) {
      toast.error('Settings not loaded', err instanceof Error ? err.message : 'Try again.');
    } finally {
      setLoadingSettings(null);
    }
  };

  if (loading && !page) {
    return (
      <Card>
        <CardContent className="py-12">
          <div className="flex flex-col items-center justify-center gap-3" role="status">
            <Loader2 className="h-8 w-8 animate-spin text-[var(--accent-text)]" aria-hidden="true" />
            <p className="text-sm text-[var(--text-muted)]">Loading run history...</p>
          </div>
        </CardContent>
      </Card>
    );
  }

  if (error && !page) {
    return (
      <Card>
        <CardContent className="py-12">
          <div className="flex flex-col items-center justify-center gap-3 text-center" role="alert">
            <AlertCircle className="h-8 w-8 text-[var(--destructive)]" aria-hidden="true" />
            <p className="text-sm text-[var(--destructive-text)]">{error}</p>
            <Button variant="outline" size="sm" onClick={refresh}>
              <RefreshCw className="mr-1 h-4 w-4" />
              Retry
            </Button>
          </div>
        </CardContent>
      </Card>
    );
  }

  if (!page) return null;

  if (!filtered && (page.stored ?? page.total) === 0) {
    return (
      <Card>
        <CardContent>
          <EmptyState
            title="No Runs Yet"
            description="Run a workflow on the Build & Execute page. Every run that produces results is listed here, newest first, and can be reopened."
            actionLabel={GO_TO_BUILD_LABEL}
            onAction={goToBuild}
            icon={FlaskConical}
          />
        </CardContent>
      </Card>
    );
  }

  const comparePair = compared.length === COMPARE_COUNT ? compared : null;

  return (
    <div className="space-y-4" data-testid="experiments-tab">
      {showCompare && comparePair && (
        <RunComparePanel
          a={comparePair[0]}
          b={comparePair[1]}
          onClose={() => setShowCompare(false)}
          onOpen={(run) => void handleReopen(run)}
        />
      )}
      <Card>
        <CardHeader>
          <div className="flex flex-1 items-center gap-2">
            <FlaskConical className="h-5 w-5" aria-hidden="true" />
            Run history
          </div>
          <Button variant="ghost" size="sm" onClick={refresh} disabled={loading}>
            <RefreshCw className={`mr-1 h-4 w-4 ${loading ? 'animate-spin' : ''}`} />
            Refresh
          </Button>
        </CardHeader>
        <CardContent className="space-y-3">
          <div className="flex flex-wrap items-center gap-2" role="search" aria-label="Find runs">
            <label className="relative min-w-0 flex-1 basis-56">
              <span className="sr-only">Search runs</span>
              <Search
                className="pointer-events-none absolute left-2.5 top-1/2 h-4 w-4 -translate-y-1/2 text-[var(--text-muted)]"
                aria-hidden="true"
              />
              <input
                type="search"
                value={searchText}
                maxLength={100}
                onChange={(event) => setSearchText(event.target.value)}
                placeholder="Search by name, data file, outcome or model"
                className={`${CONTROL} w-full pl-8`}
                data-testid="experiments-search"
              />
            </label>
            <label>
              <span className="sr-only">Status</span>
              <select
                value={status}
                onChange={(event) => {
                  setStatus(event.target.value);
                  setOffset(0);
                }}
                className={CONTROL}
                data-testid="experiments-status"
              >
                {STATUS_FILTERS.map((option) => (
                  <option key={option.value} value={option.value}>
                    {option.label}
                  </option>
                ))}
              </select>
            </label>
            <label>
              <span className="sr-only">Fit mode</span>
              <select
                value={fitMode}
                onChange={(event) => {
                  setFitMode(event.target.value);
                  setOffset(0);
                }}
                className={CONTROL}
                data-testid="experiments-fit-mode"
              >
                {FIT_MODE_FILTERS.map((option) => (
                  <option key={option.value} value={option.value}>
                    {option.label}
                  </option>
                ))}
              </select>
            </label>
            <Button
              variant="outline"
              size="sm"
              onClick={() => setShowCompare(true)}
              disabled={!comparePair}
              title={comparePair ? 'Show the two ticked runs side by side' : 'Tick two runs to compare them'}
              data-testid="experiments-compare"
            >
              <GitCompare className="mr-1 h-4 w-4" />
              Compare selected ({compared.length} of {COMPARE_COUNT})
            </Button>
          </div>
          <p className="text-xs text-[var(--text-muted)]" data-testid="experiments-count" aria-live="polite">
            {countText({
              offset: page.offset,
              limit: page.limit,
              total: page.total,
              stored: page.stored,
              shown: page.runs.length,
              filtered,
              sort,
            })}
            {page.skipped > 0 &&
              ` ${page.skipped} result file${page.skipped === 1 ? '' : 's'}${filtered ? '' : ' on this page'} could not be read and ${page.skipped === 1 ? 'is' : 'are'} not shown.`}
          </p>
          {error && (
            <p className="text-xs text-[var(--destructive-text)]" role="alert">
              {error}
            </p>
          )}
          {page.runs.length === 0 ? (
            <div className="space-y-2">
              <p className="text-sm text-[var(--text-muted)]">
                {filtered ? 'No run matches the search and filters.' : 'No readable run on this page.'}
              </p>
              {filtered && (
                <Button variant="outline" size="sm" onClick={clearFilters}>
                  Clear search and filters
                </Button>
              )}
            </div>
          ) : (
            <table className="block w-full text-sm sm:table" data-testid="experiments-table">
              <caption className="sr-only">Past runs</caption>
              <thead className="hidden sm:table-header-group">
                <tr className="text-left text-xs uppercase tracking-wider text-[var(--text-secondary)]">
                  <th scope="col" className="px-3 py-2 font-medium">
                    <span className="sr-only">Compare</span>
                  </th>
                  <SortHeader label="Name" sortKey="name" sort={sort} onSort={handleSort} />
                  <SortHeader label="When" sortKey="ran_at" sort={sort} onSort={handleSort} />
                  <SortHeader label="Data file" sortKey="data_file" sort={sort} onSort={handleSort} />
                  <SortHeader label="Models" sortKey="n_models" sort={sort} onSort={handleSort} />
                  <th scope="col" className="px-3 py-2 font-medium">Set-up</th>
                  <SortHeader label="Primary metric" sortKey="primary_value" sort={sort} onSort={handleSort} />
                  <SortHeader label="Status" sortKey="status" sort={sort} onSort={handleSort} />
                  <th scope="col" className="px-3 py-2 font-medium">
                    <span className="sr-only">Actions</span>
                  </th>
                </tr>
              </thead>
              <tbody className="block sm:table-row-group">
                {page.runs.map((run) => {
                  const statusBadge = STATUS_BADGE[run.status] ?? { label: run.status, variant: 'secondary' as const };
                  const isActive = activeJobId === run.job_id;
                  const when = formatWhen(run.ran_at);
                  const ticked = compared.some((r) => r.job_id === run.job_id);
                  const busy = reopening !== null || loadingSettings !== null;
                  return (
                    <tr
                      key={run.job_id}
                      data-testid="experiments-row"
                      data-job-id={run.job_id}
                      aria-current={isActive ? 'true' : undefined}
                      className="block border-t border-[var(--border)] py-2 sm:table-row sm:py-0"
                    >
                      <td className={CELL}>
                        <label className="inline-flex items-center gap-2">
                          <input
                            type="checkbox"
                            checked={ticked}
                            onChange={() => setCompared((current) => toggleCompared(current, run))}
                            aria-label={`Compare run of ${when}`}
                            className="h-4 w-4 accent-[var(--primary)]"
                          />
                          <span className="text-xs text-[var(--text-muted)] sm:hidden">Compare</span>
                        </label>
                      </td>
                      <td className={CELL}>
                        <CellLabel>Name</CellLabel>
                        <RunName run={run} onRenamed={(name) => handleRenamed(run.job_id, name)} />
                      </td>
                      <td className={`${CELL} whitespace-nowrap`}>
                        <CellLabel>When</CellLabel>
                        <time dateTime={run.ran_at}>{when}</time>
                        {isActive && (
                          <Badge variant="info" size="sm" className="ml-2">
                            Open
                          </Badge>
                        )}
                      </td>
                      <td className={`${CELL} break-all`}>
                        <CellLabel>Data file</CellLabel>
                        <span
                          className={run.data_file_name || run.data_file_id ? undefined : 'text-[var(--text-muted)]'}
                          title={run.data_file_id ?? 'This run did not record its data file.'}
                        >
                          {dataFileText(run)}
                        </span>
                        {run.outcome && (
                          <span className="block text-xs text-[var(--text-muted)]">Outcome: {run.outcome}</span>
                        )}
                      </td>
                      <td className={`${CELL} break-words`}>
                        <CellLabel>Models</CellLabel>
                        {run.models.length > 0 ? run.models.join(', ') : 'None recorded'}
                        <span className="text-[var(--text-muted)]"> ({run.n_models})</span>
                        {run.best_model && (
                          <span className="block text-xs text-[var(--text-muted)]" data-testid="experiments-best-model">
                            Best: {run.best_model}
                          </span>
                        )}
                      </td>
                      <td className={CELL}>
                        <CellLabel>Set-up</CellLabel>
                        <span data-testid="experiments-setup">{setupText(run)}</span>
                      </td>
                      <td className={`${CELL} whitespace-nowrap`}>
                        <CellLabel>Primary metric</CellLabel>
                        <span title={metricValueTitle(run)}>
                          <span className="font-medium uppercase">{run.primary_metric}</span>{' '}
                          <span className="tabular-nums" data-testid="experiments-metric-value">
                            {metricValueText(run)}
                          </span>
                        </span>
                        {run.primary_metric_source === 'default' && (
                          <span
                            className="ml-1 text-xs text-[var(--text-muted)]"
                            title="This run did not record its primary metric, so its RMSE is shown."
                          >
                            (default)
                          </span>
                        )}
                      </td>
                      <td className={CELL}>
                        <CellLabel>Status</CellLabel>
                        <Badge variant={statusBadge.variant} size="sm">
                          {statusBadge.label}
                        </Badge>
                      </td>
                      <td className={`${CELL} sm:text-right`}>
                        <div className="flex flex-wrap gap-1 sm:justify-end">
                          <Button
                            variant="outline"
                            size="sm"
                            onClick={() => handleReopen(run)}
                            disabled={busy}
                            aria-label={`Reopen run of ${when}`}
                          >
                            {reopening === run.job_id ? (
                              <Loader2 className="mr-1 h-4 w-4 animate-spin" />
                            ) : (
                              <FolderOpen className="mr-1 h-4 w-4" />
                            )}
                            Reopen
                          </Button>
                          {confirmSettings === run.job_id ? (
                            <span className="inline-flex flex-wrap items-center gap-1" role="group" aria-label="Replace the builder's settings?">
                              <span className="text-xs text-[var(--text-secondary)]">Replace the builder's settings?</span>
                              <Button variant="primary" size="sm" onClick={() => handleLoadSettings(run)}>
                                Replace
                              </Button>
                              <Button variant="ghost" size="sm" onClick={() => setConfirmSettings(null)}>
                                Cancel
                              </Button>
                            </span>
                          ) : (
                            <Button
                              variant="ghost"
                              size="sm"
                              onClick={() => setConfirmSettings(run.job_id)}
                              disabled={busy}
                              aria-label={`Load settings of run of ${when} into the builder`}
                              title="Put this run's dataset, roles, recipes, models, split and tuning into the builder"
                            >
                              {loadingSettings === run.job_id ? (
                                <Loader2 className="mr-1 h-4 w-4 animate-spin" />
                              ) : (
                                <Settings2 className="mr-1 h-4 w-4" />
                              )}
                              Load settings
                            </Button>
                          )}
                        </div>
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          )}
          {(page.offset > 0 || page.has_more) && (
            <nav className="flex items-center justify-end gap-2" aria-label="Run history pages">
              <Button
                variant="outline"
                size="sm"
                onClick={() => setOffset(Math.max(0, page.offset - page.limit))}
                disabled={loading || page.offset === 0}
              >
                Previous
              </Button>
              <Button
                variant="outline"
                size="sm"
                onClick={() => setOffset(page.offset + page.limit)}
                disabled={loading || !page.has_more}
              >
                Next
              </Button>
            </nav>
          )}
        </CardContent>
      </Card>
    </div>
  );
}
