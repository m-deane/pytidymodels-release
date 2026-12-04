/**
 * Train/Test Split Panel — P1-4 + P1-7
 *
 * P1-4: Two plain-language choice tiles ("Quick check" / "Walk-forward
 *       validation") replace the CV Preset selector as the opening control.
 *       CV Slice Preview is promoted to Tier 1 (visible when walk-forward is
 *       selected). All 7 CV presets + Initial/Assessment/Skip fields are kept
 *       inside a "Customise" disclosure — ZERO-LOSS. The 4 inert HelpCircle
 *       icons are wired to real HelpTooltip content. A frequency→test-window
 *       annotation ("≈ N months of test data") is derived from detected cadence.
 *
 * P1-7: Dead-end "No date column" and grouped-data messages are turned into
 *       action buttons that navigate: "No date column" → Data tab (via
 *       setWorkflowTab); grouped-data note → scrolls to the Tuning section
 *       (via scrollMainToSection). A "folds" disambiguation tooltip
 *       distinguishes this panel's CV slices from Tuning's cvFolds.
 *
 * All original controls remain fully reachable. No control is removed.
 * Tokens only — no raw Tailwind hues.
 */

import { useState, useEffect, useMemo } from 'react';
import { AnimatePresence, motion } from 'framer-motion';
import {
  Users,
  Zap,
  ChevronDown,
  AlertTriangle,
  CheckCircle2,
  CalendarClock,
  Layers,
  Shuffle,
  Clock,
} from 'lucide-react';
import { Input } from '../ui/Input';
import { Select } from '../ui/Select';
import { Switch } from '../ui/Switch';
import { Badge } from '../ui/Badge';
import { HelpTooltip } from '../ui/Tooltip';
import { Button } from '../ui/Button';
import { GuidedEmptyState } from '../ui/GuidedEmptyState';
import {
  useWorkflowStore,
  type TimeSeriesSplitConfig,
} from '../../store/workflowStore';
import { useNavigationStore } from '../../store/navigationStore';
import {
  CV_PRESETS,
  STANDARD_CV,
  GROUPED_CV,
  ADVANCED_TIME_SERIES_CV,
  type CVParam,
} from '../../data/cvDefinitions';
import {
  detectFrequency as detectFrequencyShared,
  type FrequencyResult,
} from '../../utils/frequencyDetection';
import { countGroups, deriveTestWindowLabel } from './testWindowLabel';
import {
  computeCvPreflight,
  extractColumnDates,
} from '../../utils/cvPreflight';
import { scrollMainToSection } from '../../features/workflow/builder/sections';

// ---------------------------------------------------------------------------
// Constants
// ---------------------------------------------------------------------------

const WINDOW_UNITS = [
  { value: 'days', label: 'Days' },
  { value: 'weeks', label: 'Weeks' },
  { value: 'months', label: 'Months' },
  { value: 'years', label: 'Years' },
  { value: 'rows', label: 'Rows (data points)' },
];

const INLINE_UNITS = [
  { value: 'days', label: 'days' },
  { value: 'weeks', label: 'weeks' },
  { value: 'months', label: 'months' },
  { value: 'years', label: 'years' },
  { value: 'rows', label: 'rows' },
];

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

// F-BL-1 / F-BL-3: thin wrapper that maps 'unknown' → undefined.
function detectFrequency(dates: Date[]): FrequencyResult | undefined {
  const result = detectFrequencyShared(dates);
  return result.rawFrequency === 'unknown' ? undefined : result;
}

// ---------------------------------------------------------------------------
// P2-5 — Harvested resampling methods (retired CV-strategy selector)
//
// The standalone CV-strategy selector component is retired. Its two methods
// that the time-series-first Split panel did not already express — Standard
// K-Fold (random vfold) and Grouped K-Fold — are folded into the panel's
// deepest tier here. Each entry reuses the shared cvDefinitions catalog so
// labels/params/help stay single-sourced.
// ---------------------------------------------------------------------------

const STANDARD_KFOLD = STANDARD_CV.find((m) => m.id === 'vfold_cv')!;
const GROUPED_KFOLD = GROUPED_CV.find((m) => m.id === 'group_vfold_cv')!;

// The selectable resampling methods exposed in the deepest CV tier.
// 'walk_forward' is the panel's native rolling/expanding origin CV (configured
// by the Initial/Assessment/Skip/Slices controls above); the other two are the
// harvested methods (Standard K-Fold + Grouped K-Fold).
const ADVANCED_SPLIT_ICONS: Record<string, typeof Clock> = {
  purged_cv: Layers,
  combinatorial_purged_cv: Shuffle,
  walk_forward_cv: Zap,
  sliding_index: Clock,
  sliding_period: CalendarClock,
};

const RESAMPLING_METHODS = [
  {
    id: 'walk_forward',
    name: 'Walk-forward (time series)',
    description:
      'Rolling/expanding origin CV configured by the Initial/Assessment/Skip/Slices controls above.',
    icon: Clock,
    def: null as typeof STANDARD_KFOLD | null,
  },
  {
    id: STANDARD_KFOLD.id,
    name: STANDARD_KFOLD.name,
    description: STANDARD_KFOLD.description,
    icon: Shuffle,
    def: STANDARD_KFOLD,
  },
  {
    id: GROUPED_KFOLD.id,
    name: GROUPED_KFOLD.name,
    description: GROUPED_KFOLD.description,
    icon: Users,
    def: GROUPED_KFOLD,
  },
  // Report 08 row 8: the py_rsample splits that were unreachable from the UI.
  // They respect time order, so — unlike the K-Fold peers — they stay selectable
  // while walk-forward validation is on.
  ...ADVANCED_TIME_SERIES_CV.map((def) => ({
    id: def.id,
    name: def.name,
    description: def.description,
    icon: ADVANCED_SPLIT_ICONS[def.id] ?? Clock,
    def: def as typeof STANDARD_KFOLD | null,
  })),
] as const;

/** Methods that ignore time order; locked while walk-forward validation is on. */
const KFOLD_METHOD_IDS: ReadonlySet<string> = new Set([STANDARD_KFOLD.id, GROUPED_KFOLD.id]);
const ADVANCED_METHOD_IDS: ReadonlySet<string> = new Set(ADVANCED_TIME_SERIES_CV.map((d) => d.id));

// H-P1-31: the private scroll helper (120px offset, documentElement fallback) is
// gone; builder/sections.tsx owns the one that clears the chrome plus the band
// and resolves the hub's scroll root.

// ---------------------------------------------------------------------------
// FieldGroup — layout-redesign 2026-08. Every field cluster is a <fieldset>
// with a visible <legend> in the codebase's small-caps section-label idiom.
// The legend is the ONLY uppercase label level inside the panel so the
// hierarchy reads legend → field label → helper text.
// ---------------------------------------------------------------------------

interface FieldGroupProps {
  legend: string;
  children: React.ReactNode;
  testId?: string;
}

function FieldGroup({ legend, children, testId }: FieldGroupProps) {
  return (
    <fieldset className="min-w-0 space-y-4" data-testid={testId}>
      <legend className="text-xs font-semibold uppercase tracking-wider text-[var(--text-muted)]">
        {legend}
      </legend>
      {children}
    </fieldset>
  );
}

// ---------------------------------------------------------------------------
// Component
// ---------------------------------------------------------------------------

export function TrainTestSplitPanel() {
  const {
    timeSeriesSplitConfig,
    setTimeSeriesSplitConfig,
    dataConfig,
    getSelectedFile,
    setWorkflowSetConfig,
    cvConfig,
    setCVConfig,
  } = useWorkflowStore();

  const setWorkflowTab = useNavigationStore((s) => s.setWorkflowTab);

  // The "More CV options" disclosure (all 7 presets + resampling method) and
  // the "Window settings" disclosure (unit / initial / assess / skip). Both
  // start closed so the two plain-language choice tiles lead; every field
  // stays one press away.
  const [customiseOpen, setCustomiseOpen] = useState(false);
  const [windowSettingsOpen, setWindowSettingsOpen] = useState(false);
  const [selectedPresetId, setSelectedPresetId] = useState<string>('custom');

  const hasDateColumn = !!dataConfig.dateColumn;
  const hasGroupColumn = !!dataConfig.groupColumn;
  const selectedFile = getSelectedFile();
  // NOTE: `timeSeriesSplitConfig.cvDetailCollapsed` is intentionally retained in
  // the store (codeLedgerParser.ts / codeLedgerPyParser.ts depend on it). The
  // redesign removed the nested "CV Configuration Details" disclosure that read
  // it (its only content was a duplicate CV Slice Preview — see R4/R5), so the
  // field is no longer read here. Do not delete it from the store.

  // Auto-detect frequency
  const parsedRows = selectedFile?.parsedData?.data;
  const detectedFrequency = useMemo(() => {
    if (!hasDateColumn || !parsedRows) return undefined;
    const dateColumnName = dataConfig.dateColumn;
    const dates = parsedRows
      .map((row) => {
        const val = row[dateColumnName as string];
        if (!val) return null;
        const parsed = new Date(val as string);
        return isNaN(parsed.getTime()) ? null : parsed;
      })
      .filter((d): d is Date => d !== null);
    return detectFrequency(dates);
  }, [hasDateColumn, parsedRows, dataConfig.dateColumn]);

  const detectedUnit = detectedFrequency?.unit;

  // P1-4: derive "≈ N months of test data" annotation
  const testWindowLabel = useMemo(
    () =>
      deriveTestWindowLabel(
        detectedFrequency,
        timeSeriesSplitConfig.trainTestSplit,
        selectedFile?.rows ?? selectedFile?.parsedData?.data?.length,
        {
          groupCount: countGroups(selectedFile?.parsedData, dataConfig.groupColumn),
          randomSplit: timeSeriesSplitConfig.splitType === 'random',
        },
      ),
    [
      detectedFrequency,
      timeSeriesSplitConfig.trainTestSplit,
      timeSeriesSplitConfig.splitType,
      selectedFile,
      dataConfig.groupColumn,
    ],
  );

  // H6: inline CV preflight
  const cvPreflight = useMemo(() => {
    if (!timeSeriesSplitConfig.cvEnabled || !selectedFile?.parsedData?.data) return null;
    const rows = selectedFile.parsedData.data as Array<Record<string, unknown>>;
    const dates = extractColumnDates(rows, dataConfig.dateColumn);
    const nRows = selectedFile.rows ?? rows.length;
    return computeCvPreflight(timeSeriesSplitConfig, nRows, dates);
  }, [timeSeriesSplitConfig, selectedFile, dataConfig.dateColumn]);

  // P2-5: which resampling method is active in the deepest tier.
  // 'walk_forward' is the panel's native time-series CV; the other two are the
  // harvested K-Fold methods, persisted via the store's cvConfig.method.
  const resamplingMethod =
    cvConfig?.method &&
    (KFOLD_METHOD_IDS.has(cvConfig.method) || ADVANCED_METHOD_IDS.has(cvConfig.method))
      ? cvConfig.method
      : 'walk_forward';
  const resamplingDef =
    RESAMPLING_METHODS.find((m) => m.id === resamplingMethod)?.def ?? null;

  // Columns available for the Grouped K-Fold group selector.
  const availableColumns = useMemo<string[]>(() => {
    const cols = selectedFile?.parsedData?.columnInfo;
    if (cols && cols.length > 0) return cols.map((c) => c.name);
    const first = selectedFile?.parsedData?.data?.[0];
    return first ? Object.keys(first) : [];
  }, [selectedFile]);

  const selectResamplingMethod = (methodId: string) => {
    if (methodId === 'walk_forward') {
      // Restore the panel's native time-series resampling.
      setCVConfig({ method: 'time_series_cv', params: {} });
      return;
    }
    const def = RESAMPLING_METHODS.find((m) => m.id === methodId)?.def;
    if (!def) return;
    const defaultParams: Record<string, unknown> = {};
    def.params.forEach((p) => {
      defaultParams[p.name] = p.default;
    });
    // Pre-fill the group column for the grouped method when one is known.
    if (methodId === GROUPED_KFOLD.id && dataConfig.groupColumn) {
      defaultParams.group = dataConfig.groupColumn;
    }
    setCVConfig({ method: methodId, params: defaultParams });
  };

  const updateResamplingParam = (name: string, value: unknown) => {
    setCVConfig({
      method: resamplingMethod,
      params: { ...(cvConfig?.params ?? {}), [name]: value },
    });
  };

  // P2-5: render a single param input for a harvested resampling method
  // (mirrors the retired selector's param renderer; tokens only, no raw hues).
  const renderResamplingParam = (param: CVParam) => {
    const value = cvConfig?.params?.[param.name] ?? param.default;

    if (param.name === 'group' && param.type === 'select') {
      return (
        <Select
          value={value as string}
          onChange={(val) => updateResamplingParam(param.name, val)}
          options={[
            { value: '', label: 'Select column...' },
            ...availableColumns.map((col) => ({ value: col, label: col })),
          ]}
          aria-label={param.label}
        />
      );
    }

    switch (param.type) {
      case 'number':
        return (
          <Input
            type="number"
            value={value as number}
            onChange={(e) => updateResamplingParam(param.name, Number(e.target.value))}
            min={param.min}
            max={param.max}
            className="w-full"
            aria-label={param.label}
          />
        );
      case 'boolean':
        return (
          <Switch
            checked={value as boolean}
            onChange={(checked) => updateResamplingParam(param.name, checked)}
            size="sm"
            aria-label={param.label}
          />
        );
      case 'select':
        return (
          <Select
            value={value as string}
            onChange={(val) => updateResamplingParam(param.name, val)}
            options={param.options || []}
            aria-label={param.label}
          />
        );
      default:
        return null;
    }
  };

  // Sync auto-detected unit into config
  useEffect(() => {
    if (detectedFrequency && detectedFrequency.unit !== timeSeriesSplitConfig.autoDetectedUnit) {
      setTimeSeriesSplitConfig({
        autoDetectedUnit: detectedFrequency.unit,
        detectedFrequencyLabel: detectedFrequency.label,
      });
    }
  }, [detectedFrequency, timeSeriesSplitConfig.autoDetectedUnit, setTimeSeriesSplitConfig]);

  const handleApplyDetectedUnit = () => {
    if (!detectedUnit) return;
    const rawFreq = detectedFrequency?.rawFrequency;
    const defaults: Record<string, { initial: number; assess: number; skip: number }> = {
      daily: { initial: 365, assess: 30, skip: 7 },
      'business-daily': { initial: 252, assess: 21, skip: 5 },
      weekly: { initial: 52, assess: 4, skip: 1 },
      'bi-weekly': { initial: 26, assess: 2, skip: 1 },
      monthly: { initial: 12, assess: 3, skip: 1 },
      quarterly: { initial: 8, assess: 2, skip: 0 },
      yearly: { initial: 5, assess: 1, skip: 0 },
    };
    const config = defaults[rawFreq || 'monthly'] || defaults.monthly;
    setTimeSeriesSplitConfig({
      windowUnit: detectedUnit,
      initialUnit: detectedUnit,
      assessUnit: detectedUnit,
      skipUnit: detectedUnit,
      initial: config.initial,
      assess: config.assess,
      skip: config.skip,
      frequencyOverride: false,
    });
  };

  const handleUnitOverride = (value: string) => {
    setTimeSeriesSplitConfig({
      windowUnit: value as TimeSeriesSplitConfig['windowUnit'],
      frequencyOverride: true,
    });
  };

  // Derive split mode for the choice tiles
  const isWalkForward = timeSeriesSplitConfig.cvEnabled;

  // Explicit-date gating + completeness.
  //
  // The "Use Explicit Dates" toggle is only meaningful when the selected date
  // column actually parses into Date objects — otherwise the backend cannot
  // honour the boundaries. We reuse the same `extractColumnDates` parser the
  // run-time pre-flight uses so the gate matches what the executor will see.
  const dateColumnParseable = useMemo(() => {
    if (!hasDateColumn) return false;
    const rows = selectedFile?.parsedData?.data as
      | Array<Record<string, unknown>>
      | undefined;
    return extractColumnDates(rows, dataConfig.dateColumn).length >= 2;
  }, [hasDateColumn, selectedFile, dataConfig.dateColumn]);

  const useExplicitDates = !!timeSeriesSplitConfig.useExplicitDates;
  // Explicit dates only take effect on a chronological split with a parseable
  // date column. When that holds AND all four boundaries are filled, the split
  // is driven by the dates and the proportion slider is overridden.
  const explicitDatesAvailable =
    timeSeriesSplitConfig.splitType === 'time' && dateColumnParseable;
  const explicitDatesComplete =
    !!timeSeriesSplitConfig.trainStartDate &&
    !!timeSeriesSplitConfig.trainEndDate &&
    !!timeSeriesSplitConfig.testStartDate &&
    !!timeSeriesSplitConfig.testEndDate;
  const explicitDatesActive =
    useExplicitDates && explicitDatesAvailable && explicitDatesComplete;

  // R5: the live CV Slice Preview, rendered inline immediately below the
  // tiles. Read-only — bound to `slices` + `cumulative`, no store writes.
  const cvSlicePreview = (
    <div className="p-4 rounded-lg bg-[var(--surface-2)] space-y-2">
      <div className="flex items-center gap-2">
        <p className="text-xs text-[var(--muted)] font-medium flex-1">
          CV Slice Preview
        </p>
        {/* P1-7: folds disambiguation tooltip */}
        <HelpTooltip
          content='These "folds" are the time-series CV slices in this panel. They are different from Tuning cv folds, which repeat the slice loop for each hyperparameter candidate.'
          position="top"
          variant="info"
        />
      </div>
      {/* Slice bars */}
      <div className="space-y-1" aria-label="CV slice preview">
        {Array.from({ length: Math.min(timeSeriesSplitConfig.slices, 5) }).map(
          (_, i) => (
            <div key={i} className="flex items-center gap-2 h-6">
              <span className="w-12 text-xs text-[var(--muted)] num tabular-nums">
                Fold {i + 1}
              </span>
              <div className="flex-1 flex gap-1 h-4" role="img" aria-label={`Fold ${i + 1}: train and assess bars`}>
                <div
                  className="bg-[color-mix(in_srgb,var(--primary)_40%,transparent)] rounded-sm"
                  style={{
                    width: timeSeriesSplitConfig.cumulative
                      ? `${Math.min(30 + i * 15, 80)}%`
                      : '40%',
                  }}
                  title="Training"
                />
                <div
                  className="bg-[color-mix(in_srgb,var(--series-5)_40%,transparent)] rounded-sm"
                  style={{ width: '20%' }}
                  title="Assessment"
                />
              </div>
              <span className="text-xs text-[var(--accent-text)]">Train</span>
              <span className="text-xs text-[var(--series-5)]">Test</span>
            </div>
          ),
        )}
        {timeSeriesSplitConfig.slices > 5 && (
          <p className="text-xs text-[var(--muted)] text-center">
            ... and <span className="num tabular-nums">{timeSeriesSplitConfig.slices - 5}</span> more folds
          </p>
        )}
      </div>
      {/* Shared legend */}
      <div className="flex items-center gap-4 mt-1">
        <span className="flex items-center gap-1.5 text-xs text-[var(--muted)]">
          <span className="inline-block w-3 h-2 rounded-sm bg-[color-mix(in_srgb,var(--primary)_40%,transparent)]" aria-hidden="true" />
          Training
        </span>
        <span className="flex items-center gap-1.5 text-xs text-[var(--muted)]">
          <span className="inline-block w-3 h-2 rounded-sm bg-[color-mix(in_srgb,var(--series-5)_40%,transparent)]" aria-hidden="true" />
          Assessment
        </span>
      </div>
    </div>
  );

  // R7: one-line, read-only active-config summary (no new state).
  const splitDriverLabel = explicitDatesActive
    ? 'explicit dates'
    : `proportion ${Math.round(timeSeriesSplitConfig.trainTestSplit * 100)}%`;
  const modeLabel = isWalkForward
    ? `Walk-forward · ${timeSeriesSplitConfig.slices} folds`
    : 'Quick check (single split)';

  // Shared disclosure chevron (CV options + Window settings hatches).
  const disclosureChevron = (open: boolean) => (
    <ChevronDown
      className={[
        'w-4 h-4 text-[var(--muted)] transition-transform',
        open ? 'rotate-180' : '',
      ].join(' ')}
      aria-hidden="true"
      style={{ transitionDuration: 'var(--motion-base)', transitionTimingFunction: 'var(--ease-standard)' }}
    />
  );

  return (
    // Ledger redesign (2026-08): no inner Card/title — the host section already
    // carries the "Split & cross-validation" header. Mode badges stay, as a
    // compact strip.
    <div data-testid="train-test-split-panel">
      {(hasGroupColumn || hasDateColumn) && (
        <div className="mb-3 flex items-center gap-2">
          {hasGroupColumn && (
            <Badge variant="info" size="sm">
              <Users className="w-3 h-3 mr-1" />
              Grouped
            </Badge>
          )}
          {hasDateColumn && (
            <Badge variant="success" size="sm">
              Time Series Mode
            </Badge>
          )}
        </div>
      )}

      <div>
       {/* Layout-redesign 2026-08: NO inner max-h / overflow-y-auto anywhere in
           this panel — the page is the only scroller. */}
       <div className="space-y-6">

        {/* ================================================================== */}
        {/* (A) Gating: no-date empty state + walk-forward-no-date alert.       */}
        {/*     These gate everything below and stay at the very top.          */}
        {/* ================================================================== */}

        {/* P1-7 / DASH-NODATE: "No date column" — allow switching to Quick check
            (single hold-out) here because the walk-forward tiles below are
            date-gated and would otherwise leave cvEnabled:true with no control. */}
        {!hasDateColumn && (
          <div className="space-y-3">
            <GuidedEmptyState
              message="No date column selected. Walk-forward validation requires a date column; tabular workflows can use a single hold-out split."
              actions={[
                {
                  label: 'Go to Data tab',
                  variant: 'primary',
                  onClick: () => setWorkflowTab('data'),
                },
                {
                  label: 'Use Quick check (single split)',
                  variant: 'outline',
                  onClick: () =>
                    setTimeSeriesSplitConfig({ cvEnabled: false, splitType: 'random' }),
                },
              ]}
            />
            <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
              <button
                type="button"
                onClick={() =>
                  setTimeSeriesSplitConfig({ cvEnabled: false, splitType: 'random' })
                }
                aria-pressed={!isWalkForward}
                data-testid="quick-check-no-date"
                className={[
                  'flex flex-col gap-1.5 p-4 rounded-xl border text-left transition-colors',
                  'focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[var(--ring)]',
                  !isWalkForward
                    ? 'bg-[color-mix(in_srgb,var(--primary)_15%,transparent)] border-[color-mix(in_srgb,var(--primary)_40%,transparent)]'
                    : 'bg-[var(--surface)] border-[var(--border)] hover:border-[var(--border-strong)]',
                ].join(' ')}
              >
                <div className="flex items-center gap-2">
                  <CheckCircle2
                    className={[
                      'w-4 h-4 flex-shrink-0',
                      !isWalkForward ? 'text-[var(--accent-text)]' : 'text-[var(--muted)]',
                    ].join(' ')}
                    aria-hidden="true"
                  />
                  <span
                    className={[
                      'text-sm font-medium',
                      !isWalkForward ? 'text-[var(--accent-text)]' : 'text-[var(--on-surface)]',
                    ].join(' ')}
                  >
                    Quick check
                  </span>
                </div>
                <p className="text-xs text-[var(--muted)] leading-snug pl-6">
                  Single hold-out only — works without a date column.
                </p>
              </button>
            </div>
          </div>
        )}

        {/* Walk-forward requested without a usable date column. The CV controls
            below are gated on `hasDateColumn`, so a persisted `cvEnabled` would
            otherwise have NO visible feedback — surface a clear preflight here
            instead of silently downgrading to a random k-fold at run time. */}
        {timeSeriesSplitConfig.cvEnabled && !dateColumnParseable && (
          <div
            role="alert"
            data-testid="walk-forward-no-date-column"
            className="flex items-start gap-2 p-3 rounded-lg border text-sm bg-[color-mix(in_srgb,var(--destructive)_10%,transparent)] border-[color-mix(in_srgb,var(--destructive)_30%,transparent)] text-[var(--destructive-text)]"
          >
            <AlertTriangle className="w-4 h-4 flex-shrink-0 mt-0.5" aria-hidden="true" />
            <p>
              {hasDateColumn
                ? 'Walk-forward validation needs a parseable date column, but the selected date column could not be parsed as dates. Pick a parseable date column or switch to a single split.'
                : 'Walk-forward validation needs a date column. Select one in the Data tab or switch to a single split.'}
            </p>
          </div>
        )}

        {/* ================================================================== */}
        {/* Cluster 1 — How to split (R1 + R2 + R3: the PRIMARY single split). */}
        {/*   headline: the proportion / explicit-dates segmented control       */}
        {/*   then: order, train % (or override badge), date boundaries, note.  */}
        {/* ================================================================== */}
        <FieldGroup legend="How to split" testId="split-cluster-how">
          {/* R3: plain-language subtitle. */}
          <p className="text-xs text-[var(--muted)]">
            How your data is divided into training and test sets.
          </p>

          {/* R2: one segmented control unifying the split driver. Bound to the
              EXISTING `useExplicitDates` boolean — only the active method's
              inputs render below. */}
          <div className="space-y-2">
            <label className="text-xs text-[var(--muted)] font-medium block">
              How to split your data
            </label>
            <div
              className="inline-flex rounded-lg border border-[var(--border)] p-0.5 bg-[var(--surface-2)]"
              role="radiogroup"
              aria-label="How to split your data"
            >
              <button
                type="button"
                role="radio"
                aria-checked={!useExplicitDates}
                onClick={() => setTimeSeriesSplitConfig({ useExplicitDates: false })}
                className={[
                  'px-3 py-1.5 text-xs font-medium rounded-md transition-colors',
                  'focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[var(--ring)]',
                  !useExplicitDates
                    ? 'bg-[var(--surface)] text-[var(--on-surface)] shadow-sm'
                    : 'text-[var(--muted)] hover:text-[var(--on-surface)]',
                ].join(' ')}
              >
                By proportion
              </button>
              <button
                type="button"
                role="radio"
                aria-checked={useExplicitDates}
                onClick={() => setTimeSeriesSplitConfig({ useExplicitDates: true })}
                disabled={!dateColumnParseable}
                aria-label="Use explicit date boundaries for the train/test split"
                className={[
                  'px-3 py-1.5 text-xs font-medium rounded-md transition-colors',
                  'focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[var(--ring)]',
                  'disabled:opacity-50 disabled:cursor-not-allowed',
                  useExplicitDates
                    ? 'bg-[var(--surface)] text-[var(--on-surface)] shadow-sm'
                    : 'text-[var(--muted)] hover:text-[var(--on-surface)]',
                ].join(' ')}
              >
                By explicit dates
              </button>
            </div>
            {!dateColumnParseable && hasDateColumn && (
              <p
                className="text-xs text-[var(--warning-text)]"
                data-testid="explicit-dates-unparseable"
              >
                The selected date column could not be parsed as dates — pick a
                parseable date column to set explicit boundaries.
              </p>
            )}
          </div>

          {/* R2: demoted secondary "Order" row (chronological / random). */}
          <div className="max-w-xs">
            <label className="text-xs text-[var(--muted)] mb-1 block">Order</label>
            <Select
              value={timeSeriesSplitConfig.splitType}
              onChange={(value) =>
                setTimeSeriesSplitConfig({ splitType: value as 'time' | 'random' })
              }
              options={[
                { value: 'time', label: 'Chronological (Time-based)' },
                { value: 'random', label: 'Random Shuffle' },
              ]}
              aria-label="Train/test split type"
            />
          </div>

          {/* R2: "By proportion" inputs — hidden entirely when explicit dates
              are the active driver. The `Train set percentage` input keeps its
              aria-label + `disabled={explicitDatesActive}` (still rendered while
              the toggle is on but boundaries incomplete, so the test can assert
              it is disabled). */}
          {!explicitDatesActive && (
            <div className="flex items-center gap-3 flex-wrap">
              <label className="text-xs text-[var(--muted)] font-medium whitespace-nowrap">
                Train proportion
              </label>
              <div className="flex items-center gap-2">
                <Input
                  type="number"
                  value={timeSeriesSplitConfig.trainTestSplit * 100}
                  onChange={(e) =>
                    setTimeSeriesSplitConfig({
                      trainTestSplit: parseFloat(e.target.value) / 100,
                    })
                  }
                  min={50}
                  max={95}
                  step={5}
                  className={explicitDatesActive ? 'w-20 opacity-50' : 'w-20'}
                  disabled={explicitDatesActive}
                  aria-label="Train set percentage"
                />
                <span className="text-sm text-[var(--muted)]">%</span>
                <span className="text-xs text-[var(--muted)] num tabular-nums">
                  (Test: {Math.round((1 - timeSeriesSplitConfig.trainTestSplit) * 100)}%)
                </span>
              </div>
              {/* P1-4: frequency-derived test-window annotation. */}
              {testWindowLabel && (
                <span className="text-xs text-[var(--accent-text)] num tabular-nums">
                  {testWindowLabel}
                </span>
              )}
            </div>
          )}

          {/* When explicit dates are the active driver, surface the override
              badge + a still-disabled proportion input so the relationship is
              visible (and the test can assert the disabled input is present). */}
          {explicitDatesActive && (
            <div className="flex items-center gap-3 flex-wrap">
              <label className="text-xs text-[var(--muted)] font-medium whitespace-nowrap">
                Train proportion
              </label>
              <Input
                type="number"
                value={timeSeriesSplitConfig.trainTestSplit * 100}
                onChange={(e) =>
                  setTimeSeriesSplitConfig({
                    trainTestSplit: parseFloat(e.target.value) / 100,
                  })
                }
                min={50}
                max={95}
                step={5}
                className="w-20 opacity-50"
                disabled
                aria-label="Train set percentage"
              />
              <span className="text-sm text-[var(--muted)]">%</span>
              <span data-testid="proportion-overridden-badge">
                <Badge variant="info" size="sm">
                  <CalendarClock className="w-3 h-3 mr-1" aria-hidden="true" />
                  Overridden by explicit dates
                </Badge>
              </span>
            </div>
          )}

          {/* R2: "By explicit dates" four-date grid — rendered inline when the
              segment is selected (the proportion row is hidden above). */}
          {useExplicitDates && hasDateColumn && (
            <div className="space-y-4 p-4 rounded-lg bg-[var(--surface-2)]">
              <p className="text-xs text-[var(--muted)] font-medium">
                Explicit Date Boundaries
              </p>
              <div className="grid grid-cols-2 gap-4">
                <div>
                  <label className="text-xs text-[var(--muted)] mb-1 block">Train Start Date</label>
                  <Input
                    type="date"
                    value={timeSeriesSplitConfig.trainStartDate || ''}
                    onChange={(e) =>
                      setTimeSeriesSplitConfig({ trainStartDate: e.target.value || undefined })
                    }
                    className="w-full"
                    aria-label="Training set start date"
                  />
                </div>
                <div>
                  <label className="text-xs text-[var(--muted)] mb-1 block">Train End Date</label>
                  <Input
                    type="date"
                    value={timeSeriesSplitConfig.trainEndDate || ''}
                    onChange={(e) =>
                      setTimeSeriesSplitConfig({ trainEndDate: e.target.value || undefined })
                    }
                    className="w-full"
                    aria-label="Training set end date"
                  />
                </div>
                <div>
                  <label className="text-xs text-[var(--muted)] mb-1 block">Test Start Date</label>
                  <Input
                    type="date"
                    value={timeSeriesSplitConfig.testStartDate || ''}
                    onChange={(e) =>
                      setTimeSeriesSplitConfig({ testStartDate: e.target.value || undefined })
                    }
                    className="w-full"
                    aria-label="Test set start date"
                  />
                </div>
                <div>
                  <label className="text-xs text-[var(--muted)] mb-1 block">Test End Date</label>
                  <Input
                    type="date"
                    value={timeSeriesSplitConfig.testEndDate || ''}
                    onChange={(e) =>
                      setTimeSeriesSplitConfig({ testEndDate: e.target.value || undefined })
                    }
                    className="w-full"
                    aria-label="Test set end date"
                  />
                </div>
              </div>
              <p className="text-xs text-[var(--warning-text)]">
                Note: Train end date and test start date can overlap or have a gap depending on
                your validation strategy.
              </p>
              {/* Required-field validation + confirmation. All four boundaries
                  must be filled or the run is blocked (validateWorkflowConfig). */}
              {!explicitDatesComplete ? (
                <div
                  role="alert"
                  data-testid="explicit-dates-incomplete"
                  className="flex items-start gap-2 p-2 rounded-lg border bg-[color-mix(in_srgb,var(--destructive)_10%,transparent)] border-[color-mix(in_srgb,var(--destructive)_30%,transparent)] text-[var(--destructive-text)]"
                >
                  <AlertTriangle className="w-4 h-4 flex-shrink-0 mt-0.5" aria-hidden="true" />
                  <p className="text-xs">
                    All four dates (train start/end, test start/end) are required
                    when explicit dates are enabled. The run is blocked until they
                    are filled.
                  </p>
                </div>
              ) : (
                <div
                  data-testid="explicit-dates-configured"
                  className="flex items-center gap-2 text-xs text-[var(--accent-text)]"
                >
                  <CheckCircle2 className="w-4 h-4 flex-shrink-0" aria-hidden="true" />
                  Dates configured — the proportion slider is overridden by these
                  boundaries.
                </div>
              )}
            </div>
          )}

          {timeSeriesSplitConfig.splitType === 'time' && (
            <div className="p-3 rounded-lg bg-[color-mix(in_srgb,var(--primary)_10%,transparent)] border border-[color-mix(in_srgb,var(--primary)_30%,transparent)]">
              <p className="text-xs text-[var(--accent-text)]">
                Chronological split preserves temporal order — earlier data for training, later
                data for testing.
                {hasGroupColumn && ' Each group is split independently.'}
              </p>
            </div>
          )}
        </FieldGroup>

        {/* ================================================================== */}
        {/* Clusters 2 + 3 — Cross-validation / Training window.               */}
        {/*   A single stack; the live CV Slice Preview sits inline inside the */}
        {/*   Cross-validation cluster.                                        */}
        {/* ================================================================== */}
        {hasDateColumn && (
          <div className="space-y-6">
            <div className="space-y-6">

              {/* ---------------------------------------------------------- */}
              {/* Cluster 2 — Cross-validation                                */}
              {/*   headline: Quick check / Walk-forward tiles (CV on/off)    */}
              {/*   then: include CV metrics, slices, preflight, preview      */}
              {/*   (stacked), "More CV options" (preset + resampling).       */}
              {/* ---------------------------------------------------------- */}
              <FieldGroup legend="Cross-validation" testId="split-cluster-cv">
                <div className="grid grid-cols-2 gap-3">
                  {/* Tile: Quick check */}
                  <button
                    type="button"
                    onClick={() => setTimeSeriesSplitConfig({ cvEnabled: false })}
                    aria-pressed={!isWalkForward}
                    className={[
                      'flex flex-col gap-1.5 p-4 rounded-xl border text-left transition-colors',
                      'focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[var(--ring)]',
                      !isWalkForward
                        ? 'bg-[color-mix(in_srgb,var(--primary)_15%,transparent)] border-[color-mix(in_srgb,var(--primary)_40%,transparent)]'
                        : 'bg-[var(--surface)] border-[var(--border)] hover:border-[var(--border-strong)]',
                    ].join(' ')}
                  >
                    <div className="flex items-center gap-2">
                      <CheckCircle2
                        className={[
                          'w-4 h-4 flex-shrink-0',
                          !isWalkForward
                            ? 'text-[var(--accent-text)]'
                            : 'text-[var(--muted)]',
                        ].join(' ')}
                        aria-hidden="true"
                      />
                      <span
                        className={[
                          'text-sm font-medium',
                          !isWalkForward
                            ? 'text-[var(--accent-text)]'
                            : 'text-[var(--on-surface)]',
                        ].join(' ')}
                      >
                        Quick check
                      </span>
                    </div>
                    <p className="text-xs text-[var(--muted)] leading-snug pl-6">
                      Single hold-out only — fastest path to baseline metrics.
                    </p>
                  </button>

                  {/* Tile: Walk-forward validation */}
                  <button
                    type="button"
                    onClick={() => setTimeSeriesSplitConfig({ cvEnabled: true })}
                    aria-pressed={isWalkForward}
                    className={[
                      'flex flex-col gap-1.5 p-4 rounded-xl border text-left transition-colors',
                      'focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[var(--ring)]',
                      isWalkForward
                        ? 'bg-[color-mix(in_srgb,var(--primary)_15%,transparent)] border-[color-mix(in_srgb,var(--primary)_40%,transparent)]'
                        : 'bg-[var(--surface)] border-[var(--border)] hover:border-[var(--border-strong)]',
                    ].join(' ')}
                  >
                    <div className="flex items-center gap-2">
                      <CalendarClock
                        className={[
                          'w-4 h-4 flex-shrink-0',
                          isWalkForward
                            ? 'text-[var(--accent-text)]'
                            : 'text-[var(--muted)]',
                        ].join(' ')}
                        aria-hidden="true"
                      />
                      <span
                        className={[
                          'text-sm font-medium',
                          isWalkForward
                            ? 'text-[var(--accent-text)]'
                            : 'text-[var(--on-surface)]',
                        ].join(' ')}
                      >
                        Walk-forward validation
                      </span>
                    </div>
                    <p className="text-xs text-[var(--muted)] leading-snug pl-6">
                      Adds rolling time-series folds that test forecasting forward in time.
                    </p>
                  </button>
                </div>

                {/* "Quick check" mode: brief note that no CV is run */}
                {!isWalkForward && (
                  <div className="p-3 rounded-lg bg-[var(--surface-2)] border border-[var(--border)]">
                    <p className="text-xs text-[var(--muted)]">
                      Using a single hold-out split. Switch to Walk-forward validation above to enable
                      rolling CV and measure how well the model forecasts forward in time.
                    </p>
                  </div>
                )}

                {/* R4: Number of Slices — always visible in walk-forward mode. */}
                {isWalkForward && (
                  <div>
                    <label className="text-xs text-[var(--muted)] mb-1 flex items-center gap-1">
                      Number of Slices
                      <HelpTooltip
                        content="How many rolling CV folds to create. More slices give a better estimate of forecast error across different time periods but multiply run time. Not the same as Tuning cv folds."
                        position="top"
                        variant="help"
                      />
                    </label>
                    <Input
                      type="number"
                      value={timeSeriesSplitConfig.slices}
                      onChange={(e) =>
                        setTimeSeriesSplitConfig({
                          slices: parseInt(e.target.value) || 2,
                        })
                      }
                      min={2}
                      max={20}
                      className="w-32"
                      aria-label="Number of cross-validation slices"
                    />
                    <p className="text-xs text-[var(--muted)] mt-1">
                      Number of walk-forward validation folds. Tuning CV
                      folds are set separately in the Tuning tab.
                    </p>
                  </div>
                )}

                {/* H6: inline CV row-requirement pre-flight */}
                {isWalkForward && timeSeriesSplitConfig.cvEnabled && cvPreflight?.message && (
                  <div
                    role="alert"
                    data-testid="cv-preflight-message"
                    className={[
                      'flex items-start gap-2 p-3 rounded-lg border text-sm',
                      cvPreflight.ok
                        ? 'bg-[color-mix(in_srgb,var(--warning)_10%,transparent)] border-[color-mix(in_srgb,var(--warning)_30%,transparent)] text-[var(--warning-text)]'
                        : 'bg-[color-mix(in_srgb,var(--destructive)_10%,transparent)] border-[color-mix(in_srgb,var(--destructive)_30%,transparent)] text-[var(--destructive-text)]',
                    ].join(' ')}
                  >
                    <AlertTriangle className="w-4 h-4 flex-shrink-0 mt-0.5" aria-hidden="true" />
                    <p>{cvPreflight.message}</p>
                  </div>
                )}

                {/* R5: the preview renders inline here. */}
                {isWalkForward && cvSlicePreview}

                {/* ------------------------------------------------------ */}
                {/* R4: "More CV options" disclosure — preset + resampling  */}
                {/* method. Closed by default (see customiseOpen).          */}
                {/* ------------------------------------------------------ */}
                {isWalkForward && (
                  <div className="space-y-2">
                    <button
                      onClick={() => setCustomiseOpen((o) => !o)}
                      className="w-full flex items-center justify-between p-2 rounded-lg bg-[var(--surface-2)] hover:bg-[var(--state-hover)] transition-colors"
                      aria-expanded={customiseOpen}
                      aria-label={`${customiseOpen ? 'Hide' : 'Show'} more CV options`}
                    >
                      <span className="text-xs text-[var(--muted)] font-medium">
                        More CV options
                      </span>
                      {disclosureChevron(customiseOpen)}
                    </button>

                    <AnimatePresence initial={false}>
                      {customiseOpen && (
                        <motion.div
                          key="customise"
                          initial={{ height: 0, opacity: 0 }}
                          animate={{ height: 'auto', opacity: 1 }}
                          exit={{ height: 0, opacity: 0 }}
                          transition={{
                            duration: 0.2,
                            ease: [0.2, 0, 0, 1], // --ease-standard
                          }}
                          className="overflow-hidden"
                        >
                          <div className="space-y-4 pt-2">

                            {/* CV Preset Selector (all 7 presets — ZERO-LOSS) */}
                            <div className="space-y-2">
                              <label className="text-xs text-[var(--muted)] font-medium">
                                CV Preset
                              </label>
                              <Select
                                value={selectedPresetId}
                                onChange={(value) => {
                                  setSelectedPresetId(value);
                                  if (value === 'custom') return;
                                  const preset = CV_PRESETS.find((p) => p.id === value);
                                  if (!preset) return;
                                  setWorkflowSetConfig(
                                    preset.workflowSetOverrides as Record<string, unknown>,
                                  );
                                  setTimeSeriesSplitConfig(
                                    preset.timeSeriesSplitOverrides as Partial<TimeSeriesSplitConfig>,
                                  );
                                  setCVConfig({
                                    method: preset.cvMethod,
                                    params: preset.cvParams,
                                  });
                                }}
                                options={[
                                  { value: 'custom', label: 'Custom' },
                                  ...CV_PRESETS.map((p) => ({ value: p.id, label: p.name })),
                                ]}
                                aria-label="Select a cross-validation preset"
                              />
                              {selectedPresetId !== 'custom' &&
                                (() => {
                                  const preset = CV_PRESETS.find((p) => p.id === selectedPresetId);
                                  if (!preset) return null;
                                  return (
                                    <div className="px-3 py-2 rounded-lg bg-[color-mix(in_srgb,var(--primary)_10%,transparent)] border border-[color-mix(in_srgb,var(--primary)_30%,transparent)]">
                                      <p className="text-xs text-[var(--accent-text)]">
                                        {preset.description}
                                      </p>
                                      <p className="text-xs text-[var(--muted)] mt-1">
                                        Best for: {preset.bestFor.join(', ')}
                                      </p>
                                    </div>
                                  );
                                })()}
                            </div>

                            {/* ------------------------------------------ */}
                            {/* R6: Resampling method — mode-locked to      */}
                            {/* walk-forward. The K-Fold options render as */}
                            {/* disabled affordances (a user can't          */}
                            {/* contradict the Walk-forward tile above).    */}
                            {/* ------------------------------------------ */}
                            <div className="space-y-2 pt-2 border-t border-[var(--border)]">
                              <div className="flex items-center gap-2">
                                <Layers className="w-4 h-4 text-[var(--accent-text)]" aria-hidden="true" />
                                <label className="text-xs text-[var(--muted)] font-medium">
                                  Resampling method
                                </label>
                                <HelpTooltip
                                  content="Time-ordered methods (walk-forward, purged, combinatorial purged, sliding) stay selectable while Walk-forward validation is active. Standard / Grouped K-Fold are disabled because shuffling rows would contradict your selected mode."
                                  position="top"
                                  variant="info"
                                />
                              </div>
                              <div className="grid grid-cols-1 sm:grid-cols-3 gap-2" role="radiogroup" aria-label="Resampling method">
                                {RESAMPLING_METHODS.map((method) => {
                                  const Icon = method.icon;
                                  const isActive = resamplingMethod === method.id;
                                  // R6: while walk-forward mode is active, only the
                                  // walk_forward entry is interactive; the K-Fold
                                  // peers are disabled affordances.
                                  const isLocked = KFOLD_METHOD_IDS.has(method.id);
                                  return (
                                    <button
                                      key={method.id}
                                      type="button"
                                      role="radio"
                                      aria-checked={isActive}
                                      aria-disabled={isLocked}
                                      disabled={isLocked}
                                      onClick={() => {
                                        if (isLocked) return; // K-Fold ids are no-ops while walk-forward
                                        selectResamplingMethod(method.id);
                                      }}
                                      className={[
                                        'flex flex-col gap-1 p-3 rounded-lg border text-left transition-colors',
                                        'focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[var(--ring)]',
                                        isLocked
                                          ? 'opacity-50 cursor-not-allowed bg-[var(--surface)] border-[var(--border)]'
                                          : isActive
                                          ? 'bg-[color-mix(in_srgb,var(--primary)_10%,transparent)] border-[color-mix(in_srgb,var(--primary)_30%,transparent)]'
                                          : 'bg-[var(--surface)] border-[var(--border)] hover:border-[var(--border-strong)]',
                                      ].join(' ')}
                                    >
                                      <div className="flex items-center gap-2">
                                        <Icon
                                          className={[
                                            'w-4 h-4 flex-shrink-0',
                                            isActive && !isLocked ? 'text-[var(--accent-text)]' : 'text-[var(--muted)]',
                                          ].join(' ')}
                                          aria-hidden="true"
                                        />
                                        <span
                                          className={[
                                            'text-xs font-medium',
                                            isActive && !isLocked ? 'text-[var(--accent-text)]' : 'text-[var(--on-surface)]',
                                          ].join(' ')}
                                        >
                                          {method.name}
                                        </span>
                                      </div>
                                      <p className="text-xs text-[var(--muted)] leading-snug">
                                        {method.description}
                                      </p>
                                    </button>
                                  );
                                })}
                              </div>

                              {/* Harvested-method params (Standard / Grouped K-Fold) —
                                  only relevant when one of those methods is selectable,
                                  which never happens while walk-forward is locked, so
                                  this stays guarded but inert in this mode. */}
                              {resamplingDef && resamplingDef.params.length > 0 && (
                                <div className="grid grid-cols-1 sm:grid-cols-2 gap-3 pt-2">
                                  {resamplingDef.params.map((param) => (
                                    <div key={param.name} className="space-y-1">
                                      <div className="flex items-center gap-1">
                                        <label className="text-xs text-[var(--muted)]">{param.label}</label>
                                        {param.description && (
                                          <HelpTooltip content={param.description} position="top" variant="help" />
                                        )}
                                      </div>
                                      {renderResamplingParam(param)}
                                    </div>
                                  ))}
                                </div>
                              )}
                            </div>
                          </div>
                        </motion.div>
                      )}
                    </AnimatePresence>
                  </div>
                )}
              </FieldGroup>

              {/* ---------------------------------------------------------- */}
              {/* Cluster 3 — Training window (walk-forward only)             */}
              {/*   headline: expanding / rolling window type                 */}
              {/*   then: detected frequency (apply / use rows), "Window      */}
              {/*   settings" disclosure (unit + initial / assess / skip).    */}
              {/* ---------------------------------------------------------- */}
              {isWalkForward && (
                <FieldGroup legend="Training window" testId="split-cluster-window">
                  {/* R4: Window Type — headline control. */}
                  <div className="flex items-center justify-between p-3 rounded-lg bg-[var(--surface-2)]">
                    <div>
                      <p className="text-sm text-[var(--on-surface)]">Window Type</p>
                      <p className="text-xs text-[var(--muted)]">
                        {timeSeriesSplitConfig.cumulative
                          ? 'Expanding window (cumulative training data)'
                          : 'Rolling window (fixed-size training window)'}
                      </p>
                    </div>
                    <div className="flex items-center gap-2">
                      <span className="text-xs text-[var(--muted)]">Rolling</span>
                      <Switch
                        checked={timeSeriesSplitConfig.cumulative}
                        onChange={(checked) =>
                          setTimeSeriesSplitConfig({ cumulative: checked })
                        }
                        aria-label="Window type: expanding or rolling"
                      />
                      <span className="text-xs text-[var(--muted)]">Expanding</span>
                    </div>
                  </div>

                  {/* Detected frequency display */}
                  {detectedFrequency && (
                    <div className="p-3 rounded-lg bg-[var(--surface-2)] border border-[var(--border)]">
                      <div className="flex items-center justify-between">
                        <div className="flex items-center gap-2">
                          <Zap className="w-4 h-4 text-[var(--accent-text)]" aria-hidden="true" />
                          <div>
                            <p className="text-xs text-[var(--muted)]">Detected Data Frequency</p>
                            <p className="text-sm font-medium text-[var(--accent-text)]">
                              {detectedFrequency.label}
                            </p>
                          </div>
                        </div>
                        <div className="flex items-center gap-2">
                          {detectedUnit && detectedUnit !== timeSeriesSplitConfig.windowUnit && (
                            <button
                              onClick={handleApplyDetectedUnit}
                              className="flex items-center gap-1 px-3 py-1.5 text-xs rounded-lg bg-[color-mix(in_srgb,var(--primary)_15%,transparent)] text-[var(--accent-text)] hover:bg-[color-mix(in_srgb,var(--primary)_25%,transparent)] transition-colors"
                              aria-label={`Apply detected frequency: ${detectedFrequency.label}`}
                            >
                              <Zap className="w-3 h-3" aria-hidden="true" />
                              Apply
                            </button>
                          )}
                          {timeSeriesSplitConfig.windowUnit !== 'rows' && (
                            <button
                              onClick={() => handleUnitOverride('rows')}
                              className="flex items-center gap-1 px-3 py-1.5 text-xs rounded-lg bg-[var(--surface-2)] text-[var(--on-surface-muted)] hover:bg-[var(--state-hover)] transition-colors"
                              aria-label="Use row counts instead of calendar units"
                            >
                              Use rows instead
                            </button>
                          )}
                          {timeSeriesSplitConfig.frequencyOverride && (
                            <span className="text-xs text-[var(--warning-text)]">Overridden by user</span>
                          )}
                        </div>
                      </div>
                    </div>
                  )}

                  {/* ------------------------------------------------------ */}
                  {/* "Window settings" disclosure — window unit + initial /  */}
                  {/* assess / skip. Closed by default, like "More CV options" */}
                  {/* (see windowSettingsOpen).                                */}
                  {/* ------------------------------------------------------ */}
                  <div className="space-y-2">
                    <button
                      onClick={() => setWindowSettingsOpen((o) => !o)}
                      className="w-full flex items-center justify-between p-2 rounded-lg bg-[var(--surface-2)] hover:bg-[var(--state-hover)] transition-colors"
                      aria-expanded={windowSettingsOpen}
                      aria-label={`${windowSettingsOpen ? 'Hide' : 'Show'} window settings`}
                    >
                      <span className="text-xs text-[var(--muted)] font-medium">
                        Window settings
                      </span>
                      {disclosureChevron(windowSettingsOpen)}
                    </button>

                    <AnimatePresence initial={false}>
                      {windowSettingsOpen && (
                        <motion.div
                          key="window-settings"
                          initial={{ height: 0, opacity: 0 }}
                          animate={{ height: 'auto', opacity: 1 }}
                          exit={{ height: 0, opacity: 0 }}
                          transition={{
                            duration: 0.2,
                            ease: [0.2, 0, 0, 1], // --ease-standard
                          }}
                          className="overflow-hidden"
                        >
                          <div className="space-y-4 pt-2">
                            {/* Window Unit Selection */}
                            <div className="flex items-center gap-3">
                              <div className="flex-1">
                                <label className="text-xs text-[var(--muted)] mb-1 block">
                                  Window Unit
                                </label>
                                <Select
                                  value={timeSeriesSplitConfig.windowUnit}
                                  onChange={handleUnitOverride}
                                  options={WINDOW_UNITS}
                                  aria-label="Time window unit for cross-validation"
                                />
                              </div>
                            </div>

                            {/* Initial / Assessment / Skip */}
                            <div className="grid grid-cols-2 gap-4">
                              <div>
                                <label className="text-xs text-[var(--muted)] mb-1 flex items-center gap-1">
                                  Initial Training Window
                                  <HelpTooltip
                                    content="How much historical data each fold starts with for training. Larger values give the model more context but reduce the number of achievable folds."
                                    position="top"
                                    variant="help"
                                  />
                                </label>
                                <div className="flex items-center gap-2">
                                  <Input
                                    type="number"
                                    value={timeSeriesSplitConfig.initial}
                                    onChange={(e) =>
                                      setTimeSeriesSplitConfig({
                                        initial: parseInt(e.target.value) || 1,
                                      })
                                    }
                                    min={1}
                                    max={9999}
                                    className="flex-1"
                                    aria-label="Initial training window value"
                                  />
                                  <Select
                                    value={
                                      timeSeriesSplitConfig.initialUnit ||
                                      timeSeriesSplitConfig.windowUnit
                                    }
                                    onChange={(value) =>
                                      setTimeSeriesSplitConfig({
                                        initialUnit: value as TimeSeriesSplitConfig['windowUnit'],
                                      })
                                    }
                                    options={INLINE_UNITS}
                                    className="w-24 shrink-0"
                                    aria-label="Initial training window unit"
                                  />
                                </div>
                              </div>

                              <div>
                                <label className="text-xs text-[var(--muted)] mb-1 flex items-center gap-1">
                                  Assessment Window
                                  <HelpTooltip
                                    content="How far ahead each fold tests the model. This is the forecast horizon used for evaluation — match it to the horizon you care about in production."
                                    position="top"
                                    variant="help"
                                  />
                                </label>
                                <div className="flex items-center gap-2">
                                  <Input
                                    type="number"
                                    value={timeSeriesSplitConfig.assess}
                                    onChange={(e) =>
                                      setTimeSeriesSplitConfig({
                                        assess: parseInt(e.target.value) || 1,
                                      })
                                    }
                                    min={1}
                                    max={9999}
                                    className="flex-1"
                                    aria-label="Assessment window value"
                                  />
                                  <Select
                                    value={
                                      timeSeriesSplitConfig.assessUnit ||
                                      timeSeriesSplitConfig.windowUnit
                                    }
                                    onChange={(value) =>
                                      setTimeSeriesSplitConfig({
                                        assessUnit: value as TimeSeriesSplitConfig['windowUnit'],
                                      })
                                    }
                                    options={INLINE_UNITS}
                                    className="w-24 shrink-0"
                                    aria-label="Assessment window unit"
                                  />
                                </div>
                              </div>

                              <div>
                                <label className="text-xs text-[var(--muted)] mb-1 flex items-center gap-1">
                                  Skip (Gap Between Folds)
                                  <HelpTooltip
                                    content="A gap between the end of one fold's training window and the start of the next. Use this to avoid overlapping test periods or to mimic a real-time deployment lag."
                                    position="top"
                                    variant="help"
                                  />
                                </label>
                                <div className="flex items-center gap-2">
                                  <Input
                                    type="number"
                                    value={timeSeriesSplitConfig.skip}
                                    onChange={(e) =>
                                      setTimeSeriesSplitConfig({
                                        skip: parseInt(e.target.value) || 0,
                                      })
                                    }
                                    min={0}
                                    max={9999}
                                    className="flex-1"
                                    aria-label="Gap between folds value"
                                  />
                                  <Select
                                    value={
                                      timeSeriesSplitConfig.skipUnit ||
                                      timeSeriesSplitConfig.windowUnit
                                    }
                                    onChange={(value) =>
                                      setTimeSeriesSplitConfig({
                                        skipUnit: value as TimeSeriesSplitConfig['windowUnit'],
                                      })
                                    }
                                    options={INLINE_UNITS}
                                    className="w-24 shrink-0"
                                    aria-label="Skip unit"
                                  />
                                </div>
                              </div>
                            </div>
                          </div>
                        </motion.div>
                      )}
                    </AnimatePresence>
                  </div>
                </FieldGroup>
              )}
            </div>

          </div>
        )}

        {/* ================================================================== */}
        {/* (E) R7: grouped-data notice + tuning-CV bridge footer.             */}
        {/* ================================================================== */}
        {hasGroupColumn && (
          <div className="p-3 rounded-lg bg-[color-mix(in_srgb,var(--info)_10%,transparent)] border border-[color-mix(in_srgb,var(--info)_30%,transparent)]">
            <div className="flex items-start gap-2">
              <Users className="w-4 h-4 text-[var(--info)] mt-0.5 flex-shrink-0" />
              <div className="flex-1 min-w-0">
                <p className="text-sm font-medium text-[var(--info-text)]">Grouped Data Detected</p>
                <p className="text-xs text-[var(--info-text)] opacity-80 mt-1">
                  Group column: <span className="font-mono">{dataConfig.groupColumn}</span>.
                  Train/test split and CV run within each group to prevent leakage.
                  Choose <span className="font-medium">Nested</span> (one model per group)
                  or <span className="font-medium">Global</span> (one shared model) fit mode
                  in the Execute section.
                </p>
                <div className="mt-2">
                  <Button
                    variant="outline"
                    size="sm"
                    onClick={() => scrollMainToSection('execute')}
                    aria-label="Go to the Execute section to choose Nested or Global fit mode"
                  >
                    Configure fit mode
                  </Button>
                </div>
              </div>
            </div>
          </div>
        )}

        {/* R7: read-only active-config summary + tuning-CV bridge. */}
        <div className="pt-4 border-t border-[var(--border)] space-y-2">
          <p className="text-xs text-[var(--muted)] num tabular-nums">
            {modeLabel}
            <span className="mx-1.5 opacity-50">·</span>
            split by {splitDriverLabel}
            {detectedFrequency && (
              <>
                <span className="mx-1.5 opacity-50">·</span>
                {detectedFrequency.label}
              </>
            )}
          </p>
          <div className="flex items-center justify-between gap-3 flex-wrap">
            <p className="text-xs text-[var(--muted)]">
              Tuning cross-validation folds are configured in the Tuning tab.
            </p>
            <Button
              variant="outline"
              size="sm"
              onClick={() => scrollMainToSection('tuning')}
              aria-label="Go to the Tuning tab to configure tuning cross-validation folds"
            >
              Go to Tuning
            </Button>
          </div>
        </div>

       </div>
      </div>
    </div>
  );
}
