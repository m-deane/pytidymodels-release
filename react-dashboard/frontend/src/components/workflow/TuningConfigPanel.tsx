/**
 * Tuning Configuration Panel
 * Dedicated panel for hyperparameter tuning configuration
 * BE4: Improved estimated fits calculation
 * BE5: Parallel processing controls for tuning
 * BE6: Enforce max grid size via random sampling
 *
 * P1-3: GuidedEmptyState when tuning off or no tunable params.
 * P1-5: 3-tier effort selector (Fast/Balanced/Thorough) as primary control;
 *        "All 7 methods ▸" disclosure preserves zero-loss access to every method;
 *        GA collapsed to 2 defaults + "Fine-tune GA parameters ▸" disclosure.
 * P1-7: "Mark params to tune in the Model panel" cross-panel link (scrolls to
 *        #section-model); "folds" disambiguation tooltip.
 * RunLedger: mounted directly below the method/effort selector.
 *
 * The search budget and the fit limits (Max Model Fits, Max Grid Size) are not
 * here: they live in the Execute section's always-shown budget block
 * (features/workflow/builder/BudgetSafeguards). This panel keeps a one-line
 * pointer to it. Each method's rarely-changed knobs sit behind that method's
 * own "Fine-tune …" disclosure, closed by default.
 */

import { useMemo, useState } from 'react';
import {
  Sliders,
  Zap,
  Shuffle,
  TrendingUp,
  AlertTriangle,
  XCircle,
  Dna,
  Repeat,
  ChevronDown,
  ChevronRight,
  ArrowUpRight,
} from 'lucide-react';
import { Input } from '../ui/Input';
import { Select } from '../ui/Select';
import { Badge } from '../ui/Badge';
import { Switch } from '../ui/Switch';
import { HelpTooltip } from '../ui/Tooltip';
import { GuidedEmptyState } from '../ui/GuidedEmptyState';
import { RunLedger } from '../ui/RunLedger';
import type { RunLedgerLevel } from '../ui/RunLedger';
import { useWorkflowStore } from '../../store/workflowStore';
import { TUNING_METHOD_DEFS, type TuningMethodId } from '../../data/tuningMethods';
import { estimateExecutionTime } from '../../utils/formulaValidation';

/* -------------------------------------------------------------------------- */
/* TUNING_METHODS — zero-loss list, never trimmed.                            */
/* F-31: no per-method hues.                                                  */
/* -------------------------------------------------------------------------- */

const TUNING_METHOD_ICONS: Record<TuningMethodId, typeof Sliders> = {
  grid: Sliders,
  random: Shuffle,
  bayes: Zap,
  race_anova: TrendingUp,
  race_win_loss: TrendingUp,
  sim_anneal: Zap,
  genetic: Dna,
  fit_resamples: Repeat,
};

const TUNING_METHODS = TUNING_METHOD_DEFS.map((method) => ({
  ...method,
  icon: TUNING_METHOD_ICONS[method.value],
}));

type TuningMethodValue = (typeof TUNING_METHODS)[number]['value'];

/* -------------------------------------------------------------------------- */
/* P1-5: Search-effort tiers                                                  */
/* Each tier maps to a specific method + budget so the user's choice has a    */
/* concrete, deterministic meaning. Values are the same store fields.         */
/* -------------------------------------------------------------------------- */

interface EffortTier {
  id: 'fast' | 'balanced' | 'thorough';
  label: string;
  description: string;
  /** Method that this tier activates when selected. */
  method: TuningMethodValue;
  /** tuningGridSize / tuningMaxIterations budget. */
  budget: number;
}

const EFFORT_TIERS: EffortTier[] = [
  {
    id: 'fast',
    label: 'Fast',
    description: 'Random search · 5 samples · quick iteration',
    method: 'random',
    budget: 5,
  },
  {
    id: 'balanced',
    label: 'Balanced',
    description: 'Bayesian optimisation · 25 iterations · good accuracy/speed trade-off',
    method: 'bayes',
    budget: 25,
  },
  {
    id: 'thorough',
    label: 'Thorough',
    description: 'Grid search · 10 levels · exhaustive, best results',
    method: 'grid',
    budget: 10,
  },
];

/** Derive which effort tier is active given the current store state. */
function deriveActiveTier(
  method: string,
  budget: number,
): EffortTier['id'] | null {
  for (const tier of EFFORT_TIERS) {
    if (tier.method === method && tier.budget === budget) return tier.id;
  }
  return null; // custom / "all 7" selection
}

/* -------------------------------------------------------------------------- */
/* P1-7: navigate to Model panel anchor                                       */
/* -------------------------------------------------------------------------- */

function scrollToSection(id: string) {
  const el = document.getElementById(id);
  if (el) {
    el.scrollIntoView({ behavior: 'smooth', block: 'start' });
  }
}

/* -------------------------------------------------------------------------- */
/* Sub-component: DisclosureSection                                           */
/* Generic "▸ label" expand/collapse using CSS height transition.             */
/* -------------------------------------------------------------------------- */

interface DisclosureSectionProps {
  label: string;
  defaultOpen?: boolean;
  children: React.ReactNode;
}

function DisclosureSection({ label, defaultOpen = false, children }: DisclosureSectionProps) {
  const [open, setOpen] = useState(defaultOpen);
  return (
    <div>
      <button
        type="button"
        onClick={() => setOpen((o) => !o)}
        className="flex items-center gap-1.5 text-xs font-medium text-[var(--accent-text)] hover:text-[var(--primary-hover)] transition-colors duration-[var(--motion-fast)] py-1"
        aria-expanded={open}
      >
        {open ? (
          <ChevronDown className="w-3.5 h-3.5" aria-hidden="true" />
        ) : (
          <ChevronRight className="w-3.5 h-3.5" aria-hidden="true" />
        )}
        {label}
      </button>
      {open && (
        <div className="mt-2">
          {children}
        </div>
      )}
    </div>
  );
}

/* -------------------------------------------------------------------------- */
/* Sub-component: FieldGroup                                                  */
/* Layout-redesign 2026-08: every field cluster is a <fieldset> with a        */
/* visible <legend> in the codebase's small-caps section-label idiom. The    */
/* legend is the ONLY uppercase label level inside the panel so the          */
/* hierarchy reads legend → field label → helper text.                       */
/* -------------------------------------------------------------------------- */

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

/* -------------------------------------------------------------------------- */
/* Main component                                                              */
/* -------------------------------------------------------------------------- */

/** Optional knob input: empty = unset (library default), otherwise a finite number. */
function parseOptionalNumber(raw: string, integer: boolean): number | undefined {
  if (raw.trim() === '') return undefined;
  const n = integer ? parseInt(raw, 10) : parseFloat(raw);
  return Number.isFinite(n) ? n : undefined;
}

export function TuningConfigPanel() {
  const {
    workflowSetConfig,
    setWorkflowSetConfig,
    models,
    updateModelParam,
    getEstimatedGridSize,
    getCappedFitInfo,
    recipes,
    getSelectedFile,
  } = useWorkflowStore();

  const [showBreakdown, setShowBreakdown] = useState(false);
  /* Local UI state placeholder reserved for future controlled open/close. */

  const enabledModels = models.filter((m) => m.enabled);
  const enabledRecipes = recipes.filter((r) => r.steps.length > 0 || r.formula);
  const nRecipes = Math.max(enabledRecipes.length, 1);
  const tunableParams = enabledModels.flatMap((m) => m.params.filter((p) => p.tune));
  const hasTunableParams = tunableParams.length > 0;
  const estimatedGridSize = getEstimatedGridSize();

  /* Tuning is enabled if method is not 'none' */
  const tuningEnabled = workflowSetConfig.tuningMethod !== 'none';

  /* P1-5: active effort tier (null = custom / expert choice) */
  const activeTier = tuningEnabled
    ? deriveActiveTier(
        workflowSetConfig.tuningMethod,
        workflowSetConfig.tuningMethod === 'bayes' || workflowSetConfig.tuningMethod === 'genetic'
          ? (workflowSetConfig.tuningMaxIterations ?? 25)
          : workflowSetConfig.tuningGridSize,
      )
    : null;

  /* RunLedger: derive level from fit count */
  const fitInfo = getCappedFitInfo();
  const ledgerLevel: RunLedgerLevel =
    fitInfo.total > 500 ? 'high' : fitInfo.total > 100 ? 'warn' : 'ok';

  const selectedFile = getSelectedFile();
  const timeEstimate = useMemo(() => {
    const hasTuning = hasTunableParams;
    return estimateExecutionTime(
      selectedFile?.rows ?? 1000,
      selectedFile?.columns ?? 10,
      enabledModels.length,
      workflowSetConfig.cvFolds,
      hasTuning,
      tunableParams.length,
      workflowSetConfig.tuningGridSize,
      estimatedGridSize,
      workflowSetConfig.parallelWorkers,
    );
  }, [
    selectedFile,
    enabledModels.length,
    workflowSetConfig.cvFolds,
    tunableParams.length,
    workflowSetConfig.tuningGridSize,
    estimatedGridSize,
    workflowSetConfig.parallelWorkers,
    hasTunableParams,
  ]);

  /* BE4: Per-model breakdown for tooltip */
  const fitsBreakdown = useMemo(() => {
    const { tuningMethod, tuningGridSize, cvFolds, maxGridSize, enforceMaxGridSize, tuningMaxIterations } =
      workflowSetConfig;
    const breakdown: Array<{
      modelName: string;
      rawGrid: number;
      effectiveGrid: number;
      paramCount: number;
      fits: number;
    }> = [];

    for (const model of enabledModels) {
      const modelTunableParams = model.params.filter((p) => p.tune);
      const paramCount = modelTunableParams.length;
      let rawGrid: number;
      let effectiveGrid: number;

      if (tuningMethod === 'bayes') {
        rawGrid = tuningMaxIterations ?? 50;
        effectiveGrid = rawGrid;
      } else if (paramCount > 0) {
        rawGrid = Math.pow(tuningGridSize, paramCount);
        effectiveGrid = enforceMaxGridSize && rawGrid > maxGridSize ? maxGridSize : rawGrid;
      } else {
        rawGrid = 1;
        effectiveGrid = 1;
      }

      const fits = effectiveGrid * nRecipes * cvFolds;
      breakdown.push({ modelName: model.name, rawGrid, effectiveGrid, paramCount, fits });
    }

    return breakdown;
  }, [enabledModels, workflowSetConfig, nRecipes]);

  /* BE4: Human-readable estimation description */
  const estimationDescription = useMemo(() => {
    const { tuningMethod, cvFolds } = workflowSetConfig;
    if (tuningMethod === 'none') return 'No hyperparameter tuning — evaluating at default values';
    if (tuningMethod === 'bayes') {
      return `${enabledModels.length} model${enabledModels.length !== 1 ? 's' : ''} × ${workflowSetConfig.tuningMaxIterations ?? 50} max iterations × ${cvFolds} CV folds × ${nRecipes} recipe${nRecipes !== 1 ? 's' : ''}`;
    }
    if (tuningMethod === 'race_anova' || tuningMethod === 'race_win_loss') {
      const fullGrid = estimatedGridSize;
      const typical = Math.round(fullGrid * 0.4);
      return `Up to ${fullGrid.toLocaleString()} fits, typically ~${typical.toLocaleString()} (racing eliminates ~60% early)`;
    }
    if (tuningMethod === 'sim_anneal') {
      return `${enabledModels.length} model${enabledModels.length !== 1 ? 's' : ''} × up to ${workflowSetConfig.tuningGridSize} iterations × ${cvFolds} CV folds`;
    }
    if (tuningMethod === 'random') {
      return `${enabledModels.length} model${enabledModels.length !== 1 ? 's' : ''} × ${workflowSetConfig.tuningGridSize} random samples × ${cvFolds} CV folds × ${nRecipes} recipe${nRecipes !== 1 ? 's' : ''}`;
    }
    return `${enabledModels.length} model${enabledModels.length !== 1 ? 's' : ''} × grid combos × ${cvFolds} CV folds × ${nRecipes} recipe${nRecipes !== 1 ? 's' : ''}`;
  }, [workflowSetConfig, enabledModels.length, estimatedGridSize, nRecipes]);

  /* Handler to disable all tunable parameters */
  const handleDisableAllTuning = () => {
    models.forEach((model) => {
      model.params.forEach((param) => {
        if (param.tune) updateModelParam(model.id, param.name, { tune: false });
      });
    });
  };

  /* P1-5: apply an effort tier — sets both method + budget in one call */
  const applyEffortTier = (tier: EffortTier) => {
    if (tier.method === 'bayes' || tier.method === 'genetic') {
      setWorkflowSetConfig({ tuningMethod: tier.method, tuningMaxIterations: tier.budget });
    } else {
      setWorkflowSetConfig({ tuningMethod: tier.method, tuningGridSize: tier.budget });
    }
    /* No-op: DisclosureSection manages its own open state. */
  };

  /* Selecting a method from the "All 7" panel switches to custom mode */
  const selectExpertMethod = (value: string) => {
    setWorkflowSetConfig({ tuningMethod: value as TuningMethodValue | 'none' });
  };

  /* Ledger breakdown string (compact) */
  const ledgerBreakdown = tuningEnabled
    ? `${workflowSetConfig.tuningMethod} · ${nRecipes}r × ${enabledModels.length}m × ${fitInfo.folds} fold${fitInfo.folds !== 1 ? 's' : ''}${fitInfo.groups > 1 ? ` · ${fitInfo.groups} groups` : ''}`
    : undefined;

  /* The live fit preview: the RunLedger (under the method selector) and the
     BE4 estimation summary (at the foot of the panel). */
  const runLedgerEl = (
    <RunLedger
      fits={fitInfo.total}
      timeLabel={timeEstimate.label}
      level={ledgerLevel}
      breakdown={ledgerBreakdown}
      variant="full"
    />
  );

  const estimationSummaryEl = (
    <div
      className={[
        'p-4 rounded-lg border bg-[var(--surface)]',
        estimatedGridSize > 1000
          ? 'border-[var(--destructive)]'
          : estimatedGridSize > 100
          ? 'border-[var(--warning)]'
          : 'border-[var(--success)]',
      ].join(' ')}
    >
      <div className="flex items-start gap-3">
        {estimatedGridSize > 1000 ? (
          <AlertTriangle className="w-5 h-5 text-[var(--destructive)] flex-shrink-0" />
        ) : estimatedGridSize > 100 ? (
          <AlertTriangle className="w-5 h-5 text-[var(--warning)] flex-shrink-0" />
        ) : (
          <Zap className="w-5 h-5 text-[var(--success)] flex-shrink-0" />
        )}
        <div className="flex-1">
          <div className="flex items-center gap-2">
            <p
              className={[
                'text-sm font-medium tabular-nums',
                estimatedGridSize > 1000
                  ? 'text-[var(--destructive-text)]'
                  : estimatedGridSize > 100
                  ? 'text-[var(--warning-text)]'
                  : 'text-[var(--success-text)]',
              ].join(' ')}
            >
              Estimated {estimatedGridSize.toLocaleString()} model fits
            </p>
            {tuningEnabled && enabledModels.length > 0 && (
              <button
                onClick={() => setShowBreakdown(!showBreakdown)}
                className="text-xs text-[var(--on-surface-muted)] hover:text-[var(--on-surface)] transition-colors underline"
                aria-label={showBreakdown ? 'Hide fits breakdown' : 'Show fits breakdown'}
              >
                {showBreakdown ? 'hide detail' : 'show detail'}
              </button>
            )}
          </div>
          <p className="text-xs text-[var(--on-surface-muted)] mt-1">
            {estimationDescription}
          </p>

          {/* BE4: Per-model breakdown */}
          {showBreakdown && fitsBreakdown.length > 0 && (
            <div className="mt-2 space-y-1 p-2 rounded bg-[var(--surface-2)]">
              <p className="text-xs text-[var(--on-surface-muted)] font-medium">
                Per-model breakdown:
              </p>
              {fitsBreakdown.map((b, i) => (
                <div
                  key={i}
                  className="text-xs text-[var(--on-surface-muted)] flex justify-between tabular-nums"
                >
                  <span>
                    {b.modelName} ({b.paramCount} params)
                  </span>
                  <span>
                    {b.rawGrid !== b.effectiveGrid ? (
                      <>
                        <s>{b.rawGrid.toLocaleString()}</s>{' '}
                        {b.effectiveGrid.toLocaleString()}
                      </>
                    ) : (
                      b.effectiveGrid.toLocaleString()
                    )}{' '}
                    × {nRecipes}r × {workflowSetConfig.cvFolds}cv ={' '}
                    {b.fits.toLocaleString()}
                  </span>
                </div>
              ))}
              <div className="text-xs text-[var(--on-surface)] font-medium flex justify-between pt-1 border-t border-[var(--border)] tabular-nums">
                <span>Total</span>
                <span>{estimatedGridSize.toLocaleString()} fits</span>
              </div>
            </div>
          )}

          {estimatedGridSize > 1000 && (
            <p className="text-xs text-[var(--destructive-text)] mt-2">
              Warning: This may take a very long time. Consider reducing grid size or using
              Bayesian/Racing methods.
            </p>
          )}
        </div>
      </div>
    </div>
  );

  /* ------------------------------------------------------------------------ */
  /* "<Method> settings" cluster — the knobs of the CURRENTLY SELECTED method */
  /* only. Methods without method-specific knobs (grid / random / bayes /     */
  /* fit_resamples) return null and the cluster is not rendered at all; the   */
  /* non-selected methods' knobs are never in the DOM (not merely hidden).   */
  /* ------------------------------------------------------------------------ */
  const selectedMethodLabel =
    TUNING_METHODS.find((m) => m.value === workflowSetConfig.tuningMethod)?.label ??
    workflowSetConfig.tuningMethod;

  const methodSettingsEl = (() => {
    switch (workflowSetConfig.tuningMethod) {
      /* Racing (ANOVA) */
      case 'race_anova':
        return (
          <>
            <div className="grid grid-cols-2 gap-4">
              <div>
                <div className="flex items-center gap-1 mb-1">
                  <label className="text-xs text-[var(--on-surface-muted)]">Burn-in Candidates</label>
                  <HelpTooltip content="Number of initial resamples evaluated before elimination starts. Higher values give more stable eliminations." />
                </div>
                <Input
                  type="number"
                  value={workflowSetConfig.raceBurnIn}
                  onChange={(e) => setWorkflowSetConfig({ raceBurnIn: parseInt(e.target.value) || 4 })}
                  min={1}
                  max={20}
                  aria-label="Burn-in candidates for ANOVA racing"
                />
              </div>
              <div>
                <div className="flex items-center gap-1 mb-1">
                  <label className="text-xs text-[var(--on-surface-muted)]">Confidence Level</label>
                  <HelpTooltip content="Significance level for the ANOVA statistical test. Lower values (e.g. 0.01) are more conservative, eliminating fewer candidates." />
                </div>
                <Input
                  type="number"
                  value={workflowSetConfig.raceConfidence}
                  onChange={(e) =>
                    setWorkflowSetConfig({ raceConfidence: parseFloat(e.target.value) || 0.05 })
                  }
                  min={0.01}
                  max={0.2}
                  step={0.01}
                  aria-label="Confidence level for ANOVA racing"
                />
              </div>
            </div>
            {workflowSetConfig.raceBurnIn >= workflowSetConfig.cvFolds && (
              <div className="p-2 rounded bg-[var(--surface)] border border-[var(--warning)] flex items-start gap-2">
                <AlertTriangle className="w-4 h-4 text-[var(--warning)] flex-shrink-0 mt-0.5" />
                <p className="text-xs text-[var(--warning-text)] tabular-nums">
                  Burn-in ({workflowSetConfig.raceBurnIn}) must be less than CV folds (
                  {workflowSetConfig.cvFolds}). It will be auto-adjusted to{' '}
                  {Math.max(1, workflowSetConfig.cvFolds - 1)}.
                </p>
              </div>
            )}
          </>
        );

      /* Racing (Win/Loss) */
      case 'race_win_loss':
        return (
          <>
            <div className="grid grid-cols-2 gap-4">
              <div>
                <div className="flex items-center gap-1 mb-1">
                  <label className="text-xs text-[var(--on-surface-muted)]">Burn-in Candidates</label>
                  <HelpTooltip content="Number of initial resamples evaluated before elimination starts. Higher values give more stable eliminations." />
                </div>
                <Input
                  type="number"
                  value={workflowSetConfig.raceBurnIn}
                  onChange={(e) => setWorkflowSetConfig({ raceBurnIn: parseInt(e.target.value) || 4 })}
                  min={1}
                  max={20}
                  aria-label="Burn-in candidates for win/loss racing"
                />
              </div>
              <div>
                <div className="flex items-center gap-1 mb-1">
                  <label className="text-xs text-[var(--on-surface-muted)]">Significance Level (alpha)</label>
                  <HelpTooltip content="Win/loss racing eliminates a candidate when a one-sided binomial test on its win/loss record against the current best gives p below this level. Lower values eliminate fewer candidates (more conservative); higher values prune harder." />
                </div>
                <Input
                  type="number"
                  value={workflowSetConfig.raceMinMargin}
                  onChange={(e) =>
                    setWorkflowSetConfig({ raceMinMargin: parseFloat(e.target.value) || 0.05 })
                  }
                  min={0.01}
                  max={0.5}
                  step={0.01}
                  aria-label="Significance level (alpha) for win/loss racing"
                />
              </div>
            </div>
            {workflowSetConfig.raceBurnIn >= workflowSetConfig.cvFolds && (
              <div className="p-2 rounded bg-[var(--surface)] border border-[var(--warning)] flex items-start gap-2">
                <AlertTriangle className="w-4 h-4 text-[var(--warning)] flex-shrink-0 mt-0.5" />
                <p className="text-xs text-[var(--warning-text)] tabular-nums">
                  Burn-in ({workflowSetConfig.raceBurnIn}) must be less than CV folds (
                  {workflowSetConfig.cvFolds}). It will be auto-adjusted to{' '}
                  {Math.max(1, workflowSetConfig.cvFolds - 1)}.
                </p>
              </div>
            )}
          </>
        );

      /* Simulated Annealing */
      case 'sim_anneal':
        return (
          <>
          <div className="grid grid-cols-2 gap-4">
            <div>
              <div className="flex items-center gap-1 mb-1">
                <label className="text-xs text-[var(--on-surface-muted)]">Cooling Factor</label>
                <HelpTooltip content="Rate of temperature decrease per iteration. Lower values cool faster (more exploitation), higher values cool slower (more exploration)." />
              </div>
              <Input
                type="number"
                value={workflowSetConfig.simAnnealCooling}
                onChange={(e) =>
                  setWorkflowSetConfig({ simAnnealCooling: parseFloat(e.target.value) || 0.9 })
                }
                min={0.1}
                max={0.99}
                step={0.01}
                aria-label="Cooling factor for simulated annealing"
              />
            </div>
            <div className="flex items-center justify-between p-2 rounded-lg bg-[var(--surface-2)]">
              <div className="flex items-center gap-1">
                <label className="text-xs text-[var(--on-surface-muted)]">Enable Restart</label>
                <HelpTooltip content="Restart from best configuration after consecutive iterations without improvement." />
              </div>
              <Switch
                checked={workflowSetConfig.simAnnealRestart}
                onChange={(checked) => setWorkflowSetConfig({ simAnnealRestart: checked })}
                size="sm"
                aria-label="Enable restart for simulated annealing"
              />
            </div>
          </div>
          <DisclosureSection label="Fine-tune annealing ▸">
            <div className="grid grid-cols-2 gap-4 pt-1" data-testid="sim-anneal-expert-knobs">
                <div>
                  <div className="flex items-center gap-1 mb-1">
                    <label className="text-xs text-[var(--on-surface-muted)]">Restart After (iterations)</label>
                    <HelpTooltip content="Restart from the best configuration after this many iterations without improvement. Blank keeps the Enable Restart default (10 when on, never when off)." />
                  </div>
                  <Input
                    type="number"
                    className="tabular-nums"
                    value={workflowSetConfig.simAnnealRestartAfter ?? ''}
                    placeholder="10"
                    onChange={(e) =>
                      setWorkflowSetConfig({ simAnnealRestartAfter: parseOptionalNumber(e.target.value, true) })
                    }
                    min={1}
                    step={1}
                    aria-label="Restart after N iterations for simulated annealing"
                  />
                </div>
                <div>
                  <div className="flex items-center gap-1 mb-1">
                    <label className="text-xs text-[var(--on-surface-muted)]">Initial Temperature</label>
                    <HelpTooltip content="Starting temperature; must be above 0. Blank uses the library default (1.0)." />
                  </div>
                  <Input
                    type="number"
                    className="tabular-nums"
                    value={workflowSetConfig.simAnnealInitialTemp ?? ''}
                    placeholder="1.0"
                    onChange={(e) =>
                      setWorkflowSetConfig({ simAnnealInitialTemp: parseOptionalNumber(e.target.value, false) })
                    }
                    min={0.01}
                    step={0.1}
                    aria-label="Initial temperature for simulated annealing"
                  />
                </div>
                <div>
                  <div className="flex items-center gap-1 mb-1">
                    <label className="text-xs text-[var(--on-surface-muted)]">Cooling Schedule</label>
                    <HelpTooltip content="Shape of the temperature decay. Blank uses the library default (exponential)." />
                  </div>
                  <Select
                    value={workflowSetConfig.simAnnealCoolingSchedule ?? ''}
                    onChange={(value) =>
                      setWorkflowSetConfig({ simAnnealCoolingSchedule: (value || undefined) as typeof workflowSetConfig.simAnnealCoolingSchedule })
                    }
                    options={[
                      { value: '', label: 'Library default' },
                      { value: 'exponential', label: 'Exponential' },
                      { value: 'linear', label: 'Linear' },
                      { value: 'logarithmic', label: 'Logarithmic' }
                    ]}
                    aria-label="Cooling schedule for simulated annealing"
                  />
                </div>
            </div>
          </DisclosureSection>
          </>
        );

      /* P1-5: Genetic Algorithm — 2 primary defaults + disclosure */
      case 'genetic':
        return (
          <>
            {/* 2 primary defaults always visible */}
            <div className="grid grid-cols-2 gap-4">
              <div>
                <div className="flex items-center gap-1 mb-1">
                  <label className="text-xs text-[var(--on-surface-muted)]">Population Size</label>
                  <HelpTooltip content="Number of candidate configurations per generation. Larger populations explore more but are slower." />
                </div>
                <Input
                  type="number"
                  className="tabular-nums"
                  value={workflowSetConfig.geneticPopulationSize}
                  onChange={(e) =>
                    setWorkflowSetConfig({ geneticPopulationSize: parseInt(e.target.value) || 50 })
                  }
                  min={4}
                  max={200}
                  aria-label="Population size for genetic algorithm"
                />
              </div>
              <div>
                <div className="flex items-center gap-1 mb-1">
                  <label className="text-xs text-[var(--on-surface-muted)]">Max Generations</label>
                  <HelpTooltip content="Maximum number of generations to run before stopping. More generations improve results but take longer." />
                </div>
                <Input
                  type="number"
                  className="tabular-nums"
                  value={workflowSetConfig.tuningMaxIterations ?? 25}
                  onChange={(e) =>
                    setWorkflowSetConfig({ tuningMaxIterations: parseInt(e.target.value) || 25 })
                  }
                  min={1}
                  max={200}
                  aria-label="Maximum generations for genetic algorithm"
                />
              </div>
            </div>

            {/* Large GA search guardrail */}
            {(workflowSetConfig.geneticPopulationSize *
              (workflowSetConfig.tuningMaxIterations ?? 25)) > 500 && (
              <div className="p-3 rounded-lg bg-[var(--surface)] border border-[var(--warning)] flex items-start gap-2">
                <AlertTriangle className="w-4 h-4 text-[var(--warning)] flex-shrink-0 mt-0.5" />
                <div>
                  <p className="text-sm font-medium text-[var(--warning-text)] tabular-nums">
                    Large GA search: pop_size x n_generations ={' '}
                    {(
                      workflowSetConfig.geneticPopulationSize *
                      (workflowSetConfig.tuningMaxIterations ?? 25)
                    ).toLocaleString()}{' '}
                    evaluations (&gt; 500)
                  </p>
                  <p className="text-xs text-[var(--on-surface-muted)] mt-1">
                    Consider enabling the Raw Evaluator (below) for simple formulas, or reduce
                    population / generations. Each evaluation also multiplies by CV folds.
                  </p>
                </div>
              </div>
            )}

            {/* P1-5: "Fine-tune GA parameters" disclosure — population and
                generations lead; every other GA knob is one press away. */}
            <DisclosureSection label="Fine-tune GA parameters ▸">
              <div className="space-y-4 pt-1">
                <div className="grid grid-cols-2 gap-4">
                  <div>
                    <div className="flex items-center gap-1 mb-1">
                      <label className="text-xs text-[var(--on-surface-muted)]">Elite Count</label>
                      <HelpTooltip content="Number of best individuals carried forward unchanged to next generation. Ensures best solutions are preserved." />
                    </div>
                    <Input
                      type="number"
                      className="tabular-nums"
                      value={workflowSetConfig.geneticEliteCount}
                      onChange={(e) =>
                        setWorkflowSetConfig({ geneticEliteCount: parseInt(e.target.value) || 2 })
                      }
                      min={1}
                      max={10}
                      aria-label="Elite count for genetic algorithm"
                    />
                  </div>
                  <div>
                    <div className="flex items-center gap-1 mb-1">
                      <label className="text-xs text-[var(--on-surface-muted)]">Crossover Rate</label>
                      <HelpTooltip content="Probability of combining two parents to create offspring. Higher values increase genetic mixing." />
                    </div>
                    <Input
                      type="number"
                      className="tabular-nums"
                      value={workflowSetConfig.geneticCrossoverRate}
                      onChange={(e) =>
                        setWorkflowSetConfig({
                          geneticCrossoverRate: parseFloat(e.target.value) || 0.8,
                        })
                      }
                      min={0}
                      max={1}
                      step={0.05}
                      aria-label="Crossover rate for genetic algorithm"
                    />
                  </div>
                </div>
                <div className="grid grid-cols-2 gap-4">
                  <div>
                    <div className="flex items-center gap-1 mb-1">
                      <label className="text-xs text-[var(--on-surface-muted)]">Mutation Rate</label>
                      <HelpTooltip content="Probability of random perturbation per parameter. Higher values increase exploration but reduce convergence." />
                    </div>
                    <Input
                      type="number"
                      className="tabular-nums"
                      value={workflowSetConfig.geneticMutationRate}
                      onChange={(e) =>
                        setWorkflowSetConfig({
                          geneticMutationRate: parseFloat(e.target.value) || 0.1,
                        })
                      }
                      min={0}
                      max={1}
                      step={0.05}
                      aria-label="Mutation rate for genetic algorithm"
                    />
                  </div>
                  <div>
                    <div className="flex items-center gap-1 mb-1">
                      <label className="text-xs text-[var(--on-surface-muted)]">Selection Method</label>
                      <HelpTooltip content="How parents are chosen for reproduction. Tournament is most common and robust." />
                    </div>
                    <Select
                      value={workflowSetConfig.geneticSelection}
                      onChange={(value) => setWorkflowSetConfig({ geneticSelection: value })}
                      options={[
                        { value: 'tournament', label: 'Tournament' },
                        { value: 'roulette', label: 'Roulette Wheel' },
                        { value: 'rank', label: 'Rank-based' },
                      ]}
                      aria-label="Selection method for genetic algorithm"
                    />
                  </div>
                </div>
                <div>
                  <div className="flex items-center gap-1 mb-1">
                    <label className="text-xs text-[var(--on-surface-muted)]">
                      Crossover Method
                    </label>
                    <HelpTooltip content="How parent genes are combined. Uniform mixes freely, single-point swaps segments, blend interpolates (BLX-α)." />
                  </div>
                  <Select
                    value={workflowSetConfig.geneticCrossover}
                    onChange={(value) => setWorkflowSetConfig({ geneticCrossover: value })}
                    options={[
                      { value: 'uniform', label: 'Uniform' },
                      { value: 'single_point', label: 'Single Point' },
                      { value: 'blend', label: 'Blend (BLX-α)' },
                    ]}
                    aria-label="Crossover method for genetic algorithm"
                  />
                </div>

                <div className="grid grid-cols-2 gap-4" data-testid="genetic-expert-knobs">
                <div>
                  <div className="flex items-center gap-1 mb-1">
                    <label className="text-xs text-[var(--on-surface-muted)]">Stop After No Improvement</label>
                    <HelpTooltip content="Stop after this many generations without a better result. Blank uses the library default (10)." />
                  </div>
                  <Input
                    type="number"
                    className="tabular-nums"
                    value={workflowSetConfig.geneticNoImprove ?? ''}
                    placeholder="10"
                    onChange={(e) =>
                      setWorkflowSetConfig({ geneticNoImprove: parseOptionalNumber(e.target.value, true) })
                    }
                    min={1}
                    step={1}
                    aria-label="No-improvement limit for genetic algorithm"
                  />
                </div>
                <div>
                  <div className="flex items-center gap-1 mb-1">
                    <label className="text-xs text-[var(--on-surface-muted)]">Tournament Size</label>
                    <HelpTooltip content="Individuals competing in each tournament selection. Blank uses the library default (3)." />
                  </div>
                  <Input
                    type="number"
                    className="tabular-nums"
                    value={workflowSetConfig.geneticTournamentSize ?? ''}
                    placeholder="3"
                    onChange={(e) =>
                      setWorkflowSetConfig({ geneticTournamentSize: parseOptionalNumber(e.target.value, true) })
                    }
                    min={1}
                    step={1}
                    aria-label="Tournament size for genetic algorithm"
                  />
                </div>
                <div>
                  <div className="flex items-center gap-1 mb-1">
                    <label className="text-xs text-[var(--on-surface-muted)]">Blend Alpha</label>
                    <HelpTooltip content="Width parameter of BLX-alpha crossover (used when Crossover Method is Blend); 0 or above. Blank uses the library default (0.5)." />
                  </div>
                  <Input
                    type="number"
                    className="tabular-nums"
                    value={workflowSetConfig.geneticBlendAlpha ?? ''}
                    placeholder="0.5"
                    onChange={(e) =>
                      setWorkflowSetConfig({ geneticBlendAlpha: parseOptionalNumber(e.target.value, false) })
                    }
                    min={0}
                    step={0.05}
                    aria-label="Blend alpha for genetic algorithm"
                  />
                </div>
                <div>
                  <div className="flex items-center gap-1 mb-1">
                    <label className="text-xs text-[var(--on-surface-muted)]">Mutation Scale</label>
                    <HelpTooltip content="Std dev of the Gaussian mutation as a fraction of the 0-1 range; must be above 0. Blank uses the library default (0.2)." />
                  </div>
                  <Input
                    type="number"
                    className="tabular-nums"
                    value={workflowSetConfig.geneticMutationScale ?? ''}
                    placeholder="0.2"
                    onChange={(e) =>
                      setWorkflowSetConfig({ geneticMutationScale: parseOptionalNumber(e.target.value, false) })
                    }
                    min={0.01}
                    step={0.05}
                    aria-label="Mutation scale for genetic algorithm"
                  />
                </div>
                </div>
                {/* Enh 3: Raw Evaluator toggle */}
                <div className="flex items-center justify-between p-2 rounded-lg bg-[var(--surface-2)]">
                  <div className="flex items-center gap-1">
                    <label className="text-xs text-[var(--on-surface-muted)]">
                      Raw Evaluator (fast path)
                    </label>
                    <HelpTooltip content="Bypass mold/forge for simple formulas. Emits use_raw_evaluator=True on tune_genetic — ~7× speed-up when the formula is 'y ~ x1 + x2 + ...' with no recipe steps. Silently ignored by the backend when the formula is not trivially evaluable." />
                  </div>
                  <Switch
                    checked={workflowSetConfig.useRawEvaluator}
                    onChange={(checked) => setWorkflowSetConfig({ useRawEvaluator: checked })}
                    size="sm"
                    aria-label="Enable raw evaluator fast path for genetic tuning"
                  />
                </div>
              </div>
            </DisclosureSection>
          </>
        );

      default:
        return null;
    }
  })();

  /* Bayesian optimization has no method-specific cluster; its fine-tuning
     knobs get their own fieldset, shown whenever the method is selected, with
     the knobs behind a disclosure. */
  const bayesExpertEl =
    workflowSetConfig.tuningMethod === 'bayes' ? (
      <DisclosureSection label="Fine-tune Bayesian search ▸">
      <div className="grid grid-cols-2 gap-4 pt-1" data-testid="bayes-expert-knobs">
                <div>
                  <div className="flex items-center gap-1 mb-1">
                    <label className="text-xs text-[var(--on-surface-muted)]">Initial Samples</label>
                    <HelpTooltip content="Random configurations evaluated before the surrogate model starts guiding the search. Blank uses the library default (5)." />
                  </div>
                  <Input
                    type="number"
                    className="tabular-nums"
                    value={workflowSetConfig.bayesNInitial ?? ''}
                    placeholder="5"
                    onChange={(e) =>
                      setWorkflowSetConfig({ bayesNInitial: parseOptionalNumber(e.target.value, true) })
                    }
                    min={1}
                    step={1}
                    aria-label="Initial random samples for Bayesian optimization"
                  />
                </div>
                <div>
                  <div className="flex items-center gap-1 mb-1">
                    <label className="text-xs text-[var(--on-surface-muted)]">Acquisition Function</label>
                    <HelpTooltip content="How the next candidate is chosen. EI = expected improvement, PI = probability of improvement, UCB = upper confidence bound. Blank uses the library default (EI)." />
                  </div>
                  <Select
                    value={workflowSetConfig.bayesAcquisition ?? ''}
                    onChange={(value) =>
                      setWorkflowSetConfig({ bayesAcquisition: (value || undefined) as typeof workflowSetConfig.bayesAcquisition })
                    }
                    options={[
                      { value: '', label: 'Library default' },
                      { value: 'ei', label: 'Expected improvement' },
                      { value: 'pi', label: 'Probability of improvement' },
                      { value: 'ucb', label: 'Upper confidence bound' }
                    ]}
                    aria-label="Acquisition function for Bayesian optimization"
                  />
                </div>
                <div>
                  <div className="flex items-center gap-1 mb-1">
                    <label className="text-xs text-[var(--on-surface-muted)]">Kappa (UCB)</label>
                    <HelpTooltip content="Exploration weight for the UCB acquisition function; must be above 0. Blank uses the library default (2.576)." />
                  </div>
                  <Input
                    type="number"
                    className="tabular-nums"
                    value={workflowSetConfig.bayesKappa ?? ''}
                    placeholder="2.576"
                    onChange={(e) =>
                      setWorkflowSetConfig({ bayesKappa: parseOptionalNumber(e.target.value, false) })
                    }
                    min={0.01}
                    step={0.1}
                    aria-label="Kappa for Bayesian optimization UCB acquisition"
                  />
                </div>
                <div>
                  <div className="flex items-center gap-1 mb-1">
                    <label className="text-xs text-[var(--on-surface-muted)]">Xi (EI / PI)</label>
                    <HelpTooltip content="Exploration offset for EI and PI acquisition; 0 or above. Blank uses the library default (0.01)." />
                  </div>
                  <Input
                    type="number"
                    className="tabular-nums"
                    value={workflowSetConfig.bayesXi ?? ''}
                    placeholder="0.01"
                    onChange={(e) =>
                      setWorkflowSetConfig({ bayesXi: parseOptionalNumber(e.target.value, false) })
                    }
                    min={0}
                    step={0.01}
                    aria-label="Xi for Bayesian optimization EI and PI acquisition"
                  />
                </div>
                <div>
                  <div className="flex items-center gap-1 mb-1">
                    <label className="text-xs text-[var(--on-surface-muted)]">Stop After No Improvement</label>
                    <HelpTooltip content="Stop after this many iterations without a better result. Blank uses the library default (10)." />
                  </div>
                  <Input
                    type="number"
                    className="tabular-nums"
                    value={workflowSetConfig.bayesNoImprove ?? ''}
                    placeholder="10"
                    onChange={(e) =>
                      setWorkflowSetConfig({ bayesNoImprove: parseOptionalNumber(e.target.value, true) })
                    }
                    min={1}
                    step={1}
                    aria-label="No-improvement limit for Bayesian optimization"
                  />
                </div>
          </div>
      </DisclosureSection>
    ) : null;

  /* The active tuning UI (method clusters + live preview) only renders when
     tuning is ON and at least one parameter is marked to tune. */
  const showActiveTuning = tuningEnabled && hasTunableParams;

  return (
    // Ledger redesign (2026-08): no inner Card/title — the host section already
    // carries the "Hyperparameter tuning" header + tunable badge.
    <div data-testid="tuning-config-panel">
       <div>
        {/* One stack. NO inner max-h / overflow-y-auto — the page is the only
            scroller. */}
        <div className="space-y-6">
         <div className="space-y-6">

          {/* ============================================================ */}
          {/* Cluster 1 — Method                                           */}
          {/*   headline: master enable toggle (first in DOM order)        */}
          {/*   then: effort tier, method picker, ledger (stacked), links, */}
          {/*   parameters to tune, primary metric + tuning CV folds.      */}
          {/* ============================================================ */}
          <FieldGroup legend="Method" testId="tuning-cluster-method">
            {/* Master Tuning Toggle — headline control */}
            <div className="flex items-center justify-between p-3 rounded-lg bg-[var(--surface-2)] border border-[var(--border)]">
              <div>
                <p className="text-sm font-medium text-[var(--on-surface)]">Enable Auto-optimise</p>
                <p className="text-xs text-[var(--on-surface-muted)]">
                  {tuningEnabled
                    ? 'Searching for optimal parameter values'
                    : 'Models run with sensible defaults (faster)'}
                </p>
              </div>
              <Switch
                checked={tuningEnabled}
                onChange={(enabled) => {
                  setWorkflowSetConfig({ tuningMethod: enabled ? 'bayes' : 'none' });
                  if (enabled) {
                    /* Default to Balanced tier when turning on */
                    setWorkflowSetConfig({
                      tuningMethod: 'bayes',
                      tuningMaxIterations: 25,
                    });
                  }
                }}
                aria-label="Enable hyperparameter tuning"
              />
            </div>

            {/* P1-3: Guided empty state when tuning is OFF */}
            {!tuningEnabled && (
              <GuidedEmptyState
                message="Models run with sensible defaults. Want to auto-optimise?"
                actions={[
                  {
                    label: 'Turn on tuning',
                    variant: 'outline',
                    onClick: () => {
                      setWorkflowSetConfig({ tuningMethod: 'bayes', tuningMaxIterations: 25 });
                    },
                  },
                ]}
              />
            )}

            {/* P1-3: Guided empty state when tuning is ON but no tunable params
                P1-7: "Mark params" cross-panel link */}
            {tuningEnabled && !hasTunableParams && (
              <GuidedEmptyState
                icon={<Sliders className="w-4 h-4" />}
                message="No parameters are marked to tune."
                actions={[
                  {
                    label: 'Mark params to tune in the Model panel',
                    variant: 'outline',
                    onClick: () => scrollToSection('section-model'),
                  },
                ]}
              />
            )}

            {showActiveTuning && (
              <>
                {/* P1-5: Effort tier selector — PRIMARY search control */}
                <div className="space-y-3">
                  <label className="text-xs text-[var(--on-surface-muted)] font-medium">
                    Search Effort
                  </label>
                  <div
                    className="flex gap-2"
                    role="radiogroup"
                    aria-label="Search effort level"
                  >
                    {EFFORT_TIERS.map((tier) => {
                      const isActive = activeTier === tier.id;
                      return (
                        <button
                          key={tier.id}
                          type="button"
                          role="radio"
                          aria-checked={isActive}
                          onClick={() => applyEffortTier(tier)}
                          className={[
                            'flex-1 flex flex-col gap-0.5 px-3 py-2.5 rounded-lg text-left',
                            'border-2 transition-colors duration-[var(--motion-fast)]',
                            isActive
                              ? 'bg-[color-mix(in_srgb,var(--primary)_15%,transparent)] border-[var(--primary)] text-[var(--accent-text)]'
                              : 'bg-[var(--surface-2)] border-transparent text-[var(--on-surface-muted)] hover:border-[var(--border-strong)]',
                          ].join(' ')}
                        >
                          <span className={`text-sm font-semibold ${isActive ? 'text-[var(--accent-text)]' : 'text-[var(--on-surface)]'}`}>
                            {tier.label}
                          </span>
                          <span className="text-xs leading-tight">
                            {tier.description}
                          </span>
                        </button>
                      );
                    })}
                  </div>

                  {/* P1-5: "All N methods" disclosure — every method stays one
                      press away. */}
                  <DisclosureSection label={`All ${TUNING_METHODS.length} methods ▸`}>
                    <div
                      className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-2 pt-1"
                      role="radiogroup"
                      aria-label="Hyperparameter tuning method"
                    >
                      {TUNING_METHODS.map((method) => {
                        const Icon = method.icon;
                        const isSelected = workflowSetConfig.tuningMethod === method.value;
                        return (
                          <button
                            key={method.value}
                            type="button"
                            role="radio"
                            aria-checked={isSelected}
                            aria-label={`${method.label}: ${method.description}`}
                            onClick={() => selectExpertMethod(method.value)}
                            className={[
                              'flex items-start gap-3 p-3 rounded-lg text-left',
                              'border-2 transition-colors duration-[var(--motion-fast)]',
                              isSelected
                                ? 'bg-[color-mix(in_srgb,var(--primary)_15%,transparent)] border-[var(--primary)]'
                                : 'bg-[var(--surface-2)] border-transparent hover:border-[var(--border)]',
                            ].join(' ')}
                          >
                            <Icon
                              className={`w-5 h-5 mt-0.5 ${isSelected ? 'text-[var(--accent-text)]' : 'text-[var(--on-surface-muted)]'}`}
                            />
                            <div className="flex-1 min-w-0">
                              <p className={`text-sm font-medium ${isSelected ? 'text-[var(--accent-text)]' : 'text-[var(--on-surface)]'}`}>
                                {method.label}
                              </p>
                              <p className="text-xs text-[var(--on-surface-muted)] line-clamp-2">
                                {method.description}
                              </p>
                            </div>
                          </button>
                        );
                      })}
                    </div>
                  </DisclosureSection>
                </div>

                {/* RunLedger — directly below method/effort selector (CT-4). */}
                {runLedgerEl}

                {/* P1-7: Cross-panel link to Model panel */}
                <div className="flex items-center gap-2 flex-wrap">
                  <button
                    type="button"
                    onClick={() => scrollToSection('section-model')}
                    className="inline-flex items-center gap-1 text-xs text-[var(--accent-text)] hover:text-[var(--primary-hover)] transition-colors duration-[var(--motion-fast)]"
                    aria-label="Navigate to Model panel to mark parameters to tune"
                  >
                    <ArrowUpRight className="w-3.5 h-3.5" aria-hidden="true" />
                    Mark params to tune in the Model panel
                  </button>
                  {hasTunableParams && (
                    <>
                      <span className="text-[var(--text-faint)] text-xs" aria-hidden="true">·</span>
                      <button
                        onClick={handleDisableAllTuning}
                        className="inline-flex items-center gap-1 text-xs text-[var(--destructive-text)] hover:opacity-80 transition-colors duration-[var(--motion-fast)]"
                        aria-label="Disable all tunable parameters"
                      >
                        <XCircle className="w-3.5 h-3.5" aria-hidden="true" />
                        Disable all
                      </button>
                    </>
                  )}
                </div>

                {/* Tunable Parameters Summary */}
                <div className="space-y-2">
                  <p className="text-xs text-[var(--on-surface-muted)] font-medium">
                    Parameters to Tune
                  </p>
                  <div className="flex flex-wrap gap-2">
                    {enabledModels.map((model) => {
                      const modelTunableParams = model.params.filter((p) => p.tune);
                      if (modelTunableParams.length === 0) return null;
                      return (
                        <div
                          key={model.id}
                          className="px-3 py-2 rounded-lg bg-[var(--surface-2)] border border-[var(--border)]"
                        >
                          <p className="text-sm font-medium text-[var(--on-surface)]">{model.name}</p>
                          <div className="flex flex-wrap gap-1 mt-1">
                            {modelTunableParams.map((p) => (
                              <Badge key={p.name} variant="outline" size="sm" className="tabular-nums">
                                {p.name}: [{p.tuneRange?.[0]} – {p.tuneRange?.[1]}]
                                {p.tuneScale === 'log' && ' (log)'}
                              </Badge>
                            ))}
                          </div>
                        </div>
                      );
                    })}
                  </div>
                </div>

                {/* Primary metric + Tuning CV folds (D, 2026-06-27).
                    cvFolds is the hyperparameter-tuning resampling fold count —
                    independent of the walk-forward validation slices in the
                    Split panel. Bound to workflowSetConfig.cvFolds so
                    getCappedFitInfo, the fits ledger and the models × folds
                    math stay in sync. */}
                <div className="grid grid-cols-2 gap-4">
                  <div>
                    <label className="text-xs text-[var(--on-surface-muted)] mb-1 block">
                      Primary Metric
                    </label>
                    <Select
                      value={workflowSetConfig.primaryMetric}
                      onChange={(value) => {
                        const metrics = workflowSetConfig.metrics.includes(value)
                          ? workflowSetConfig.metrics
                          : [...workflowSetConfig.metrics, value];
                        setWorkflowSetConfig({ primaryMetric: value, metrics });
                      }}
                      options={[
                        { value: 'rmse', label: 'RMSE (Root Mean Squared Error)' },
                        { value: 'mse', label: 'MSE (Mean Squared Error)' },
                        { value: 'mae', label: 'MAE (Mean Absolute Error)' },
                        { value: 'mape', label: 'MAPE (Mean Absolute Percentage Error)' },
                        { value: 'smape', label: 'SMAPE (Symmetric MAPE)' },
                        { value: 'gini', label: 'Gini (Normalized ranking coefficient)' },
                        { value: 'rse', label: 'RSE (Relative Squared Error)' },
                        { value: 'rsq', label: 'R-squared' },
                        { value: 'rsq_adj', label: 'Adjusted R-squared' },
                        { value: 'wape', label: 'WAPE (Weighted Absolute Percentage Error)' },
                        { value: 'mase', label: 'MASE (Mean Absolute Scaled Error)' },
                        { value: 'rmsse', label: 'RMSSE (Root Mean Squared Scaled Error)' },
                        { value: 'mda', label: 'MDA (Mean Directional Accuracy)' },
                        { value: 'crps', label: 'CRPS (Continuous Ranked Probability Score)' },
                        { value: 'pinball_loss', label: 'Pinball Loss (Quantile Regression)' },
                        { value: 'interval_coverage', label: 'Interval Coverage (needs interval-capable model)' },
                        { value: 'winkler_score', label: 'Winkler Score (needs interval-capable model)' },
                      ]}
                      aria-label="Primary metric for model selection"
                    />
                  </div>
                  <div>
                    <div className="flex items-center gap-1 mb-1">
                      <label
                        htmlFor="tuning-cv-folds"
                        className="text-xs text-[var(--on-surface-muted)]"
                      >
                        Tuning Cross-Validation Folds
                      </label>
                      <HelpTooltip content="Number of resampling folds used to evaluate each hyperparameter candidate during tuning. This is separate from the walk-forward validation slices configured in the Split panel — it controls only how the tuning search scores candidates." />
                    </div>
                    <Input
                      id="tuning-cv-folds"
                      type="number"
                      className="tabular-nums"
                      value={workflowSetConfig.cvFolds}
                      onChange={(e) =>
                        setWorkflowSetConfig({ cvFolds: parseInt(e.target.value) || 5 })
                      }
                      min={2}
                      max={20}
                      aria-label="Tuning cross-validation folds"
                    />
                    <p className="text-xs text-[var(--on-surface-muted)] mt-1">
                      Resampling folds for hyperparameter tuning (separate from validation slices).
                    </p>
                  </div>
                </div>
              </>
            )}
          </FieldGroup>

          {showActiveTuning && (
            <>
              {/* The search budget and the fit limits are set in the Execute
                  section, where they are shown whether or not tuning is on. */}
              <p className="text-xs text-[var(--on-surface-muted)]" data-testid="tuning-budget-pointer">
                The search budget and the fit limits (Max Model Fits, Max Grid Size) are set in the{' '}
                <button
                  type="button"
                  onClick={() => scrollToSection('section-execute')}
                  className="font-medium text-[var(--accent-text)] underline-offset-2 hover:underline focus:outline-none focus-visible:ring-2 focus-visible:ring-[var(--ring)] rounded"
                >
                  Execute section
                </button>
                , under its budget and safeguards block.
              </p>

              {/* ========================================================== */}
              {/* Cluster 2 — "<Method> settings"                            */}
              {/*   ONLY the selected method's knobs; absent for methods     */}
              {/*   without method-specific knobs.                           */}
              {/* ========================================================== */}
              {methodSettingsEl && (
                <FieldGroup
                  legend={`${selectedMethodLabel} settings`}
                  testId="tuning-cluster-method-settings"
                >
                  {methodSettingsEl}
                </FieldGroup>
              )}

              {bayesExpertEl && (
                <FieldGroup legend="Bayesian optimization settings" testId="tuning-cluster-bayes-expert">
                  {bayesExpertEl}
                </FieldGroup>
              )}

              {/* BE4: Estimation Summary. */}
              {estimationSummaryEl}
            </>
          )}
         </div>

        </div>
       </div>
    </div>
  );
}
