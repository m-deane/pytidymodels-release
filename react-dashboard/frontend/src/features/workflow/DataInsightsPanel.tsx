/**
 * Data Insights Panel
 * Lightweight data exploration panel embedded in the Workflow Builder Data tab.
 * Shows group categories, date ranges per group, and date gaps.
 * Distribution and time series charts are available in the Data Exploration tab.
 */

import { useMemo, useCallback } from 'react';
import {
  Users,
  Calendar,
  AlertTriangle,
  Check,
  ArrowRight,
} from 'lucide-react';
import { Card, CardHeader, CardContent } from '../../components/ui/Card';
import { Badge } from '../../components/ui/Badge';
import { Button } from '../../components/ui/Button';
import { useWorkflowStore } from '../../store/workflowStore';
import { useNavigationStore } from '../../store/navigationStore';
import type { ParsedCSV } from '../../utils/csvParser';
// F-BL-1: one shared, mode-based frequency detector (bi-weekly + quarterly
// aware) so the Data-tab gap validation can never disagree with the Build-tab
// split panel. Replaces the local median-only ladder that mislabelled
// bi-weekly as monthly (false gaps) and forced quarterly to yearly.
import { detectFrequency, UNKNOWN_FREQUENCY, type FrequencyResult } from '../../utils/frequencyDetection';
import { formatDateUTC, parseDateUTC } from './dateUtc';
import {
  REPEATED_DATES_ACTION_LABELS,
  type RepeatedDatesAction,
  type RepeatedDatesNotice,
} from './repeatedDates';

interface GroupDateRange {
  group: string;
  count: number;
  minDate: string;
  maxDate: string;
}

interface DateGap {
  group?: string;
  gapStart: string;
  gapEnd: string;
  gapDays: number;
}

interface Props {
  parsedData: ParsedCSV;
  dateColumn: string | null;
  outcomeColumn: string | null;
  groupColumn: string | null;
}

/**
 * Compute group categories with row counts
 */
function computeGroupCategories(
  data: Record<string, unknown>[],
  groupColumn: string
): { name: string; count: number }[] {
  const counts: Record<string, number> = {};
  for (const row of data) {
    const val = row[groupColumn];
    if (val !== null && val !== undefined && val !== '') {
      const key = String(val);
      counts[key] = (counts[key] || 0) + 1;
    }
  }
  return Object.entries(counts)
    .map(([name, count]) => ({ name, count }))
    .sort((a, b) => b.count - a.count);
}

/**
 * Compute min/max date ranges per group
 */
function computeGroupDateRanges(
  data: Record<string, unknown>[],
  dateColumn: string,
  groupColumn: string
): GroupDateRange[] {
  const groups: Record<string, { dates: Date[]; count: number }> = {};

  for (const row of data) {
    const groupVal = row[groupColumn];
    const dateVal = row[dateColumn];
    if (
      groupVal !== null &&
      groupVal !== undefined &&
      dateVal !== null &&
      dateVal !== undefined
    ) {
      const key = String(groupVal);
      if (!groups[key]) groups[key] = { dates: [], count: 0 };
      groups[key].count++;
      const d = parseDateUTC(String(dateVal));
      if (!isNaN(d.getTime())) {
        groups[key].dates.push(d);
      }
    }
  }

  return Object.entries(groups)
    .map(([group, info]) => {
      if (info.dates.length === 0) {
        return { group, count: info.count, minDate: '-', maxDate: '-' };
      }
      info.dates.sort((a, b) => a.getTime() - b.getTime());
      return {
        group,
        count: info.count,
        minDate: formatDateUTC(info.dates[0]),
        maxDate: formatDateUTC(info.dates[info.dates.length - 1]),
      };
    })
    .sort((a, b) => a.group.localeCompare(b.group));
}

/**
 * Standalone Date Range Banner — rendered at the top of the Data tab.
 */
export function DateRangeBanner({
  parsedData,
  dateColumn,
}: {
  parsedData: ParsedCSV;
  dateColumn: string | null;
}) {
  const overallDateRange = useMemo(() => {
    if (!dateColumn) return null;
    if (parsedData.dateRanges && parsedData.dateRanges[dateColumn]) {
      return parsedData.dateRanges[dateColumn];
    }
    return computeOverallDateRange(parsedData.data, dateColumn);
  }, [parsedData.data, parsedData.dateRanges, dateColumn]);

  if (!overallDateRange) return null;

  return (
    <div className="flex items-center gap-3 px-4 py-2.5 rounded-lg bg-[color-mix(in_srgb,var(--info)_10%,transparent)] border border-[color-mix(in_srgb,var(--info)_30%,transparent)]">
      <Calendar className="w-4 h-4 text-[var(--info)]" />
      <span className="text-sm text-[var(--text-primary)] font-medium">
        Date Range:
      </span>
      <span className="text-sm text-[var(--info-text)] font-mono">
        {overallDateRange.minDate}
      </span>
      <span className="text-xs text-[var(--text-muted)]">to</span>
      <span className="text-sm text-[var(--info-text)] font-mono">
        {overallDateRange.maxDate}
      </span>
      {(() => {
        const start = new Date(overallDateRange.minDate);
        const end = new Date(overallDateRange.maxDate);
        const diffDays = Math.round(
          (end.getTime() - start.getTime()) / (1000 * 60 * 60 * 24)
        );
        const years = Math.floor(diffDays / 365);
        const months = Math.floor((diffDays % 365) / 30);
        const parts: string[] = [];
        if (years > 0) parts.push(`${years}y`);
        if (months > 0) parts.push(`${months}m`);
        if (parts.length === 0) parts.push(`${diffDays}d`);
        return (
          <Badge variant="outline" size="sm">
            {parts.join(' ')} span
          </Badge>
        );
      })()}
    </div>
  );
}

/**
 * Standalone notice for observation dates that sit on more than one row,
 * rendered with the validation results at the top of the Data tab. Each action
 * moves to the control that can resolve it.
 */
export function RepeatedDatesWarning({
  notice,
  onAction,
}: {
  notice: RepeatedDatesNotice;
  onAction: (action: RepeatedDatesAction) => void;
}) {
  return (
    <div
      role="alert"
      data-testid="repeated-dates-warning"
      className="flex items-start gap-2.5 px-4 py-3 rounded-lg border border-[color-mix(in_srgb,var(--warning)_30%,transparent)] bg-[color-mix(in_srgb,var(--warning)_10%,transparent)]"
    >
      <AlertTriangle className="w-4 h-4 text-[var(--warning)] shrink-0 mt-0.5" aria-hidden="true" />
      <div className="flex-1 min-w-0">
        <p className="text-sm font-medium text-[var(--text-primary)]">{notice.message}</p>
        {notice.detail && (
          <p className="text-xs text-[var(--text-muted)] mt-1">{notice.detail}</p>
        )}
        {notice.actions.length > 0 && (
          <div className="mt-2 flex flex-wrap gap-2">
            {notice.actions.map((action) => (
              <Button key={action} variant="secondary" size="sm" onClick={() => onAction(action)}>
                {REPEATED_DATES_ACTION_LABELS[action]}
              </Button>
            ))}
          </div>
        )}
      </div>
    </div>
  );
}

/**
 * Standalone Group Categories card — rendered at the top of the Data tab below DateRangeBanner.
 */
export function GroupCategoriesBanner({
  parsedData,
  groupColumn,
}: {
  parsedData: ParsedCSV;
  groupColumn: string | null;
}) {
  const { dataConfig, toggleGroupExclusion } = useWorkflowStore();
  const excludedGroups = dataConfig.excludedGroups;

  const groupCategories = useMemo(() => {
    if (!groupColumn) return [];
    if (parsedData.groupStats && parsedData.groupStats[groupColumn]) {
      return parsedData.groupStats[groupColumn]
        .map(g => ({ name: g.group, count: g.count }))
        .sort((a, b) => b.count - a.count);
    }
    return computeGroupCategories(parsedData.data, groupColumn);
  }, [parsedData.data, parsedData.groupStats, groupColumn]);

  const handleToggle = useCallback((name: string) => {
    toggleGroupExclusion(name);
  }, [toggleGroupExclusion]);

  const includedCount = groupCategories.filter(g => !excludedGroups.includes(g.name)).length;

  if (!groupColumn || groupCategories.length === 0) return null;

  return (
    <Card>
      <CardHeader>
        <Users className="w-4 h-4 text-[var(--info)]" />
        <span>Group Categories</span>
        <Badge variant="info" size="sm" className="ml-auto">
          {includedCount}/{groupCategories.length} selected
        </Badge>
      </CardHeader>
      <CardContent>
        {excludedGroups.length > 0 && (
          <div className="mb-3 px-3 py-2 rounded-lg bg-[color-mix(in_srgb,var(--warning)_10%,transparent)] border border-[color-mix(in_srgb,var(--warning)_30%,transparent)]">
            <p className="text-xs text-[var(--warning-text)]">
              {excludedGroups.length} group{excludedGroups.length !== 1 ? 's' : ''} excluded from modeling.
              Unchecked groups will be dropped before workflow execution.
            </p>
          </div>
        )}
        <div className="grid grid-cols-2 sm:grid-cols-3 md:grid-cols-4 lg:grid-cols-5 gap-2">
          {groupCategories.map((g) => {
            const isExcluded = excludedGroups.includes(g.name);
            return (
              <button
                key={g.name}
                onClick={() => handleToggle(g.name)}
                className={`flex items-center gap-2 px-2.5 py-1.5 rounded-md border transition-colors text-left ${
                  isExcluded
                    ? 'bg-[var(--bg-secondary)] border-[var(--border-secondary)] opacity-50'
                    : 'bg-[var(--bg-tertiary)] border-[color-mix(in_srgb,var(--primary)_30%,transparent)] hover:border-[color-mix(in_srgb,var(--primary)_50%,transparent)]'
                }`}
                title={isExcluded ? `Click to include ${g.name}` : `Click to exclude ${g.name}`}
              >
                <div className={`w-4 h-4 rounded border flex items-center justify-center flex-shrink-0 ${
                  isExcluded
                    ? 'border-[var(--border-secondary)]'
                    : 'bg-[var(--primary)] border-[var(--primary)]'
                }`}>
                  {!isExcluded && <Check className="w-3 h-3 text-[var(--on-primary)]" />}
                </div>
                <span className={`text-xs truncate font-medium ${
                  isExcluded ? 'text-[var(--text-muted)] line-through' : 'text-[var(--text-primary)]'
                }`}>
                  {g.name}
                </span>
                <span className="text-xs text-[var(--text-muted)] tabular-nums shrink-0 ml-auto">
                  {g.count.toLocaleString()}
                </span>
              </button>
            );
          })}
        </div>
      </CardContent>
    </Card>
  );
}

/**
 * Compute overall min/max date range
 */
function computeOverallDateRange(
  data: Record<string, unknown>[],
  dateColumn: string
): { minDate: string; maxDate: string } | null {
  const dates: Date[] = [];
  for (const row of data) {
    const dateVal = row[dateColumn];
    if (dateVal !== null && dateVal !== undefined) {
      const d = parseDateUTC(String(dateVal));
      if (!isNaN(d.getTime())) dates.push(d);
    }
  }
  if (dates.length === 0) return null;
  dates.sort((a, b) => a.getTime() - b.getTime());
  return {
    minDate: formatDateUTC(dates[0]),
    maxDate: formatDateUTC(dates[dates.length - 1]),
  };
}

/**
 * Check whether the date column is globally sorted in ascending order.
 * For grouped datasets this checks the column across all groups combined
 * (i.e. the raw row order in the file), because that is what the backend
 * requires — rows must be globally sorted by date.
 *
 * Returns true when the column IS sorted (no warning needed).
 */
function isDateColumnSorted(
  data: Record<string, unknown>[],
  dateColumn: string
): boolean {
  let prev: number | null = null;
  for (const row of data) {
    const dateVal = row[dateColumn];
    if (dateVal == null) continue;
    const d = parseDateUTC(String(dateVal));
    if (isNaN(d.getTime())) continue;
    const ms = d.getTime();
    if (prev !== null && ms < prev) return false;
    prev = ms;
  }
  return true;
}

/**
 * Detect gaps in date sequences, respecting the auto-detected frequency.
 * Monthly data will not flag gaps between month-end dates, weekly data
 * will not flag gaps between week-end dates, etc.
 */
function detectDateGaps(
  data: Record<string, unknown>[],
  dateColumn: string,
  groupColumn: string | null,
  maxGapsPerGroup: number = 5
): { gaps: DateGap[]; frequency: FrequencyResult } {
  const gaps: DateGap[] = [];

  // First, collect all dates to detect overall frequency
  const allDates: Date[] = [];
  for (const row of data) {
    const dateVal = row[dateColumn];
    if (dateVal != null) {
      const d = parseDateUTC(String(dateVal));
      if (!isNaN(d.getTime())) allDates.push(d);
    }
  }

  // F-BL-1: shared mode-based detector carries its own gap threshold per
  // frequency, so bi-weekly (14d) and quarterly (91d) no longer produce false
  // gaps / miss real ones.
  const frequency = detectFrequency(allDates);
  const threshold = frequency.gapThreshold;
  const isUnknown = frequency.rawFrequency === 'unknown';

  const detectForDates = (dates: Date[], groupName?: string) => {
    if (dates.length < 3) return;
    dates.sort((a, b) => a.getTime() - b.getTime());

    let gapCount = 0;
    for (let i = 1; i < dates.length && gapCount < maxGapsPerGroup; i++) {
      const diffMs = dates[i].getTime() - dates[i - 1].getTime();
      const diffDays = Math.round(diffMs / (1000 * 60 * 60 * 24));

      // For unknown frequency, fall back to 2x median approach
      let effectiveThreshold = threshold;
      if (isUnknown) {
        const intervals: number[] = [];
        for (let j = 1; j < dates.length; j++) {
          const d = Math.round((dates[j].getTime() - dates[j - 1].getTime()) / (1000 * 60 * 60 * 24));
          if (d > 0) intervals.push(d);
        }
        intervals.sort((a, b) => a - b);
        const median = intervals[Math.floor(intervals.length / 2)] || 1;
        effectiveThreshold = Math.max(median * 2, 2);
      }

      if (diffDays > effectiveThreshold) {
        gaps.push({
          group: groupName,
          gapStart: formatDateUTC(dates[i - 1]),
          gapEnd: formatDateUTC(dates[i]),
          gapDays: diffDays,
        });
        gapCount++;
      }
    }
  };

  if (groupColumn) {
    const byGroup: Record<string, Date[]> = {};
    for (const row of data) {
      const groupVal = row[groupColumn];
      const dateVal = row[dateColumn];
      if (groupVal != null && dateVal != null) {
        const key = String(groupVal);
        if (!byGroup[key]) byGroup[key] = [];
        const d = parseDateUTC(String(dateVal));
        if (!isNaN(d.getTime())) byGroup[key].push(d);
      }
    }
    for (const [group, dates] of Object.entries(byGroup)) {
      detectForDates(dates, group);
    }
  } else {
    detectForDates([...allDates]);
  }

  return { gaps, frequency };
}

export function DataInsightsPanel({
  parsedData,
  dateColumn,
  outcomeColumn,
  groupColumn,
}: Props) {
  // Group categories — prefer backend full-dataset stats over preview-only computation
  const groupCategories = useMemo(() => {
    if (!groupColumn) return [];
    if (parsedData.groupStats && parsedData.groupStats[groupColumn]) {
      return parsedData.groupStats[groupColumn]
        .map(g => ({ name: g.group, count: g.count }))
        .sort((a, b) => b.count - a.count);
    }
    return computeGroupCategories(parsedData.data, groupColumn);
  }, [parsedData.data, parsedData.groupStats, groupColumn]);

  // Overall date range — prefer full-scan dateRanges over preview-only computation
  const overallDateRange = useMemo(() => {
    if (!dateColumn) return null;
    if (parsedData.dateRanges && parsedData.dateRanges[dateColumn]) {
      return parsedData.dateRanges[dateColumn];
    }
    return computeOverallDateRange(parsedData.data, dateColumn);
  }, [parsedData.data, parsedData.dateRanges, dateColumn]);

  // Per-group date ranges — prefer backend full-dataset stats over preview-only computation
  const groupDateRanges = useMemo(() => {
    if (!dateColumn || !groupColumn) return [];
    if (parsedData.groupStats && parsedData.groupStats[groupColumn]) {
      return parsedData.groupStats[groupColumn].map(g => ({
        group: g.group,
        count: g.count,
        minDate: g.minDate || '-',
        maxDate: g.maxDate || '-',
      }));
    }
    return computeGroupDateRanges(parsedData.data, dateColumn, groupColumn);
  }, [parsedData.data, parsedData.groupStats, dateColumn, groupColumn]);

  // Date gaps (frequency-aware)
  const { gaps: dateGaps, frequency: detectedFrequency } = useMemo(() => {
    if (!dateColumn) return { gaps: [] as DateGap[], frequency: UNKNOWN_FREQUENCY };
    return detectDateGaps(parsedData.data, dateColumn, groupColumn);
  }, [parsedData.data, dateColumn, groupColumn]);
  // Human-readable frequency label for the gap warning (e.g. "bi-weekly").
  const freqIsKnown = detectedFrequency.rawFrequency !== 'unknown';
  const freqLabel = detectedFrequency.rawFrequency.replace(/-/g, ' ');

  // Global sort-order check — only relevant when a group column is present,
  // because single-series data is typically already sorted by date.
  const isGloballyUnsorted = useMemo(() => {
    if (!dateColumn || !groupColumn) return false;
    return !isDateColumnSorted(parsedData.data, dateColumn);
  }, [parsedData.data, dateColumn, groupColumn]);

  // Check if there's anything to show
  const hasDateInfo = dateColumn != null;
  const hasGroupInfo = groupColumn != null && groupCategories.length > 0;

  if (!hasDateInfo && !hasGroupInfo) {
    return null;
  }

  // Suppress unused variable warning - outcomeColumn is part of Props interface
  void outcomeColumn;

  return (
    <div className="space-y-4">
      {/* F2: one severity-ordered data-health strip (danger → warning → ok) so a
          false/low-severity signal never shares visual weight with a real
          blocker. Each chip links the detail below. */}
      <div className="flex flex-wrap items-center gap-2" aria-label="Data health summary">
        {isGloballyUnsorted ? (
          <span className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-md text-xs font-medium bg-[color-mix(in_srgb,var(--destructive)_14%,transparent)] text-[var(--destructive-text)] border border-[color-mix(in_srgb,var(--destructive)_35%,transparent)]">
            <AlertTriangle className="w-3.5 h-3.5" aria-hidden="true" />
            Date column not globally sorted
          </span>
        ) : dateColumn ? (
          <span className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-md text-xs font-medium bg-[var(--surface-2)] text-[var(--muted)]">
            <Check className="w-3.5 h-3.5" aria-hidden="true" />
            Sort: OK
          </span>
        ) : null}
        {dateGaps.length > 0 ? (
          <span className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-md text-xs font-medium bg-[color-mix(in_srgb,var(--warning)_14%,transparent)] text-[var(--warning-text)] border border-[color-mix(in_srgb,var(--warning)_35%,transparent)]">
            <AlertTriangle className="w-3.5 h-3.5" aria-hidden="true" />
            {dateGaps.length} {freqIsKnown ? `${freqLabel} ` : ''}gap{dateGaps.length !== 1 ? 's' : ''}
          </span>
        ) : dateColumn ? (
          <span className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-md text-xs font-medium bg-[var(--surface-2)] text-[var(--muted)]">
            <Check className="w-3.5 h-3.5" aria-hidden="true" />
            No gaps
          </span>
        ) : null}
        {freqIsKnown && (
          <span className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-md text-xs font-medium bg-[var(--surface-2)] text-[var(--muted)]">
            {freqLabel} frequency
          </span>
        )}
        {hasGroupInfo && (
          <span className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-md text-xs font-medium bg-[var(--surface-2)] text-[var(--muted)]">
            <Users className="w-3.5 h-3.5" aria-hidden="true" />
            {groupCategories.length} groups
          </span>
        )}
      </div>

      {/* Global sort-order warning — shown when group column is present but rows are
          interleaved by country/group rather than sorted globally by date */}
      {isGloballyUnsorted && (
        <div className="flex items-start gap-3 px-4 py-3 rounded-lg bg-[color-mix(in_srgb,var(--warning)_10%,transparent)] border border-[color-mix(in_srgb,var(--warning)_30%,transparent)]" role="alert">
          <AlertTriangle className="w-4 h-4 text-[var(--warning)] mt-0.5 shrink-0" />
          <div className="text-sm text-[var(--warning-text)] space-y-1">
            <p className="font-medium">Date column is not globally sorted</p>
            <p className="text-[var(--warning-text)]">
              Rows from different groups are interleaved rather than sorted by date. Sort by date before running a
              workflow, or use <span className="font-medium text-[var(--warning-text)]">Nested Fit</span> mode which handles
              per-group sorting automatically.
            </p>
          </div>
        </div>
      )}

      {/* Per-Group Date Ranges */}
      {groupDateRanges.length > 0 && (
        <Card>
          <CardHeader>
            <Calendar className="w-4 h-4 text-[var(--info)]" />
            <span>Date Ranges by Group</span>
          </CardHeader>
          <CardContent>
            <div className="overflow-x-auto max-h-[250px]">
              <table className="w-full text-sm">
                <thead className="sticky top-0 bg-[var(--bg-secondary)]">
                  <tr className="text-left text-[var(--text-muted)] border-b border-[var(--border-primary)]">
                    <th className="py-1.5 px-2">Group</th>
                    <th className="py-1.5 px-2 text-right">Rows</th>
                    <th className="py-1.5 px-2">Min Date</th>
                    <th className="py-1.5 px-2">Max Date</th>
                    <th className="py-1.5 px-2 text-right">Coverage</th>
                  </tr>
                </thead>
                <tbody>
                  {groupDateRanges.map((g) => {
                    const coverageDays =
                      g.minDate !== '-' && g.maxDate !== '-'
                        ? Math.round(
                            (new Date(g.maxDate).getTime() -
                              new Date(g.minDate).getTime()) /
                              (1000 * 60 * 60 * 24)
                          )
                        : 0;
                    // Highlight groups with different coverage vs the max
                    const maxCoverage =
                      overallDateRange
                        ? Math.round(
                            (new Date(overallDateRange.maxDate).getTime() -
                              new Date(overallDateRange.minDate).getTime()) /
                              (1000 * 60 * 60 * 24)
                          )
                        : coverageDays;
                    const isShort =
                      maxCoverage > 0 && coverageDays < maxCoverage * 0.8;
                    return (
                      <tr
                        key={g.group}
                        className="border-b border-[var(--border-secondary)]"
                      >
                        <td className="py-1.5 px-2 font-medium text-[var(--text-primary)]">
                          {g.group}
                        </td>
                        <td className="py-1.5 px-2 text-right text-[var(--text-secondary)] tabular-nums">
                          {g.count.toLocaleString()}
                        </td>
                        <td className="py-1.5 px-2 text-[var(--text-secondary)] font-mono text-xs">
                          {g.minDate}
                        </td>
                        <td className="py-1.5 px-2 text-[var(--text-secondary)] font-mono text-xs">
                          {g.maxDate}
                        </td>
                        <td className="py-1.5 px-2 text-right">
                          {coverageDays > 0 ? (
                            <span
                              className={
                                isShort
                                  ? 'text-[var(--warning-text)]'
                                  : 'text-[var(--text-secondary)]'
                              }
                            >
                              {coverageDays}d
                              {isShort && (
                                <AlertTriangle className="w-3 h-3 inline ml-1 text-[var(--warning)]" />
                              )}
                            </span>
                          ) : (
                            <span className="text-[var(--text-muted)]">-</span>
                          )}
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          </CardContent>
        </Card>
      )}

      {/* Date Gaps */}
      {dateGaps.length > 0 && (
        <Card>
          <CardHeader>
            <AlertTriangle className="w-4 h-4 text-[var(--warning)]" />
            <span>Date Gaps Detected</span>
            <div className="ml-auto flex items-center gap-2">
              {freqIsKnown && (
                <Badge variant="outline" size="sm">
                  {freqLabel} frequency
                </Badge>
              )}
              <Badge variant="warning" size="sm">
                {dateGaps.length} gap{dateGaps.length !== 1 ? 's' : ''}
              </Badge>
            </div>
          </CardHeader>
          <CardContent>
            <p className="text-xs text-[var(--text-muted)] mb-3">
              {freqIsKnown
                ? `Detected ${freqLabel} frequency. Gaps shown are intervals that exceed the expected ${freqLabel} spacing.`
                : 'Gaps larger than 2x the typical observation interval. These may indicate missing data that could affect model training.'}
            </p>
            <div className="overflow-x-auto max-h-[200px]">
              <table className="w-full text-sm">
                <thead className="sticky top-0 bg-[var(--bg-secondary)]">
                  <tr className="text-left text-[var(--text-muted)] border-b border-[var(--border-primary)]">
                    {groupColumn && <th className="py-1.5 px-2">Group</th>}
                    <th className="py-1.5 px-2">Gap Start</th>
                    <th className="py-1.5 px-2">Gap End</th>
                    <th className="py-1.5 px-2 text-right">Gap Size</th>
                  </tr>
                </thead>
                <tbody>
                  {dateGaps.slice(0, 20).map((gap, idx) => (
                    <tr
                      key={idx}
                      className="border-b border-[var(--border-secondary)]"
                    >
                      {groupColumn && (
                        <td className="py-1.5 px-2 text-[var(--text-primary)] font-medium">
                          {gap.group || '-'}
                        </td>
                      )}
                      <td className="py-1.5 px-2 text-[var(--text-secondary)] font-mono text-xs">
                        {gap.gapStart}
                      </td>
                      <td className="py-1.5 px-2 text-[var(--text-secondary)] font-mono text-xs">
                        {gap.gapEnd}
                      </td>
                      <td className="py-1.5 px-2 text-right text-[var(--warning-text)] tabular-nums">
                        {gap.gapDays} days
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
              {dateGaps.length > 20 && (
                <p className="text-xs text-[var(--text-muted)] mt-2 px-2">
                  Showing first 20 of {dateGaps.length} gaps.
                </p>
              )}
            </div>
          </CardContent>
        </Card>
      )}
      {/* Cross-navigation to full EDA */}
      {/* F-BL-2: the EDA hand-off is the intended next action — promote it from a
          text link to a primary Button so it reads as such (charts now live in
          the dedicated Data Exploration tab). */}
      <div className="px-1 pt-1">
        <Button
          variant="primary"
          size="sm"
          onClick={() => useNavigationStore.getState().setMainSection('exploration')}
          aria-label="Open the Data Exploration section to explore this data in detail"
        >
          Explore this data in detail (EDA)
          <ArrowRight className="w-4 h-4 ml-2" aria-hidden="true" />
        </Button>
      </div>
    </div>
  );
}
