/**
 * Advanced Configuration Section
 * Combines all advanced workflow configuration options
 */

import { useState, useMemo } from 'react';
import { Settings, BarChart3, Layers, Info, Terminal } from 'lucide-react';
import { clsx } from 'clsx';
import { Badge } from '../ui/Badge';
import { Switch } from '../ui/Switch';
import { HelpTooltip } from '../ui/Tooltip';
import { PanelTier } from '../ui/PanelTier';
import { useWorkflowStore } from '../../store/workflowStore';
import { MetricPicker } from './MetricPicker';
// C2: ConformalConfigPanel is a sub-block of this section, behind the
// "Prediction intervals" disclosure and wired to the store conformalConfig.
// (CV settings live in TuningConfigPanel.)
// CodeExport and ResultExport moved to ExportSection (P2 Item 9)
import { ConformalConfigPanel } from './ConformalConfig';

export function AdvancedConfigSection() {
  // The section opens straight onto its tabs (the Execute section's own
  // "Metrics, fitting & execution options" button is the one disclosure in
  // front of them). The 'conformal' tab member is retained in the union; the
  // conformal sub-block is the one local disclosure, "Prediction intervals".
  const [activeTab, setActiveTab] = useState<'metrics' | 'conformal' | 'fitting' | 'execution'>('metrics');

  const {
    workflowSetConfig,
    setWorkflowSetConfig,
    // C2: conformal prediction config — wired to the ConformalConfigPanel
    // sub-block. No new store field; reuses conformalConfig.
    conformalConfig,
    setConformalConfig,
    metricWeights,
    setMetricWeights,
    recipes,
  } = useWorkflowStore();

  // Detect supervised selection steps across all recipes.
  // Must include both the legacy `step_select_*` aliases AND the canonical
  // library names the UI now emits (step_boruta / step_rfe / step_pvalue /
  // step_vip / step_vif), otherwise the leakage-warning banner never fires
  // for the common case (H-P4-4).
  const hasSupervisedSelectionStep = useMemo(() => {
    const supervisedTypes = new Set([
      // Legacy aliases (old recipeSteps.ts names)
      'step_select_shap', 'step_select_permutation', 'step_select_boruta',
      'step_select_consensus_boruta', 'step_select_rfe', 'step_select_anova',
      'step_select_rf_importance', 'step_select_mutual_info', 'step_select_screening',
      'step_select_monotonic', 'step_select_genetic_algorithm', 'step_select_ensemble',
      'step_select_aggregator',
      // Canonical library names (current recipeSteps.ts + UI emission)
      'step_boruta', 'step_rfe', 'step_pvalue', 'step_vip', 'step_vif',
      // Filter-family supervised FS
      'step_filter_anova', 'step_filter_chisq', 'step_filter_mutual_info',
      'step_filter_rf_importance', 'step_filter_roc_auc',
      'step_select_corr', 'step_select_pcmci', 'step_select_varlingam',
      'step_select_corr_cluster', 'step_select_ts_cv',
      'step_mrmr', 'step_h_stat',
    ]);
    return recipes.some(recipe =>
      recipe.steps.some(step => step.enabled !== false && supervisedTypes.has(step.type))
    );
  }, [recipes]);

  // Show fitting tab when in nested or global mode
  const showFittingTab = workflowSetConfig.fitMode === 'nested' || workflowSetConfig.fitMode === 'global';

  // CV tab removed - CV settings now in TuningConfigPanel
  // F-BL-8: Uncertainty (conformal) tab removed for now — re-add the
  // { id: 'conformal', label: 'Uncertainty', icon: Shield, ... } entry here to
  // restore it.
  const tabs = [
    { id: 'metrics', label: 'Metrics', icon: BarChart3, badge: workflowSetConfig.metrics.length },
    ...(showFittingTab ? [{ id: 'fitting', label: 'Fitting Options', icon: Layers, badge: null }] : []),
    { id: 'execution', label: 'Execution', icon: Terminal, badge: null },
  ];

  // C2 (T1 invariant): conformal intervals are result-affecting state, so their
  // resolved status stays visible in the summary line — "Intervals: off" or
  // "Intervals: 95% conformal". `enabled` defaults OFF (store default).
  const intervalsSummary = conformalConfig.enabled
    ? `Intervals: ${((1 - conformalConfig.alpha) * 100).toFixed(0)}% conformal`
    : 'Intervals: off';

  // One-line summary of what is configured here.
  const advancedSummary = `${workflowSetConfig.metrics.length} metric${workflowSetConfig.metrics.length !== 1 ? 's' : ''} · primary ${workflowSetConfig.primaryMetric}${showFittingTab ? ` · ${workflowSetConfig.fitMode} fit` : ''} · ${intervalsSummary}`;

  // The full tabbed advanced UI.
  const advancedControls = (
    <div className="space-y-4">
      {/* Tab Navigation */}
          <div className="flex gap-2 overflow-x-auto pb-2" role="tablist" aria-label="Advanced configuration tabs">
            {tabs.map((tab) => {
              const Icon = tab.icon;
              const isActive = activeTab === tab.id;
              return (
                <button
                  key={tab.id}
                  onClick={() => setActiveTab(tab.id as typeof activeTab)}
                  className={clsx(
                    'flex items-center gap-2 px-4 py-2 rounded-lg text-sm whitespace-nowrap transition-colors',
                    isActive
                      ? 'bg-[color-mix(in_srgb,var(--primary)_15%,transparent)] text-[var(--accent-text)] border border-[color-mix(in_srgb,var(--primary)_30%,transparent)]'
                      : 'bg-[var(--bg-tertiary)] text-[var(--text-muted)] hover:text-[var(--text-secondary)]'
                  )}
                  role="tab"
                  aria-selected={isActive}
                  aria-label={`${tab.label} configuration`}
                  aria-controls={`${tab.id}-panel`}
                >
                  <Icon className="w-4 h-4" aria-hidden="true" />
                  {tab.label}
                  {tab.badge && (
                    <Badge variant={isActive ? 'success' : 'outline'} size="sm">
                      <span className="num">{tab.badge}</span>
                    </Badge>
                  )}
                </button>
              );
            })}
          </div>

          {/* Tab Content */}
          <div className="space-y-4">
            {activeTab === 'metrics' && (
              <div role="tabpanel" id="metrics-panel" aria-labelledby="metrics-tab">
                <MetricPicker
                  selectedMetrics={workflowSetConfig.metrics}
                  onChange={(metrics) => setWorkflowSetConfig({ metrics })}
                  primaryMetric={workflowSetConfig.primaryMetric}
                  onPrimaryChange={(primaryMetric) => setWorkflowSetConfig({ primaryMetric })}
                  mode="both"
                  showWeights={true}
                  weights={metricWeights}
                  onWeightsChange={setMetricWeights}
                />
              </div>
            )}

            {/* F-BL-8: Uncertainty (conformal) tabpanel removed for now. The
                ConformalConfigPanel + conformalConfig store wiring remain in
                the codebase so restoring this is a one-line revert. */}

            {activeTab === 'fitting' && showFittingTab && (
              <div role="tabpanel" id="fitting-panel" aria-labelledby="fitting-tab" className="space-y-5">
                {/* F-BL-9: group the dense fitting options into Correctness vs
                    Performance, and lead with a single recommendation line so
                    the leakage-sensitive case is unmissable. */}
                <div className="flex items-start gap-2 p-3 rounded-lg bg-[color-mix(in_srgb,var(--info)_10%,transparent)] border border-[color-mix(in_srgb,var(--info)_30%,transparent)]">
                  <Info className="w-4 h-4 text-[var(--info)] flex-shrink-0 mt-0.5" aria-hidden="true" />
                  <p className="text-xs text-[var(--on-surface-muted)]">
                    Recommended for your data:{' '}
                    {hasSupervisedSelectionStep
                      ? 'your recipe has supervised selection steps — keep Per-group prep ON to avoid data leakage.'
                      : 'Per-group prep stays on by default. Turn it off in the WorkflowSet panel only when one shared prep is acceptable.'}
                  </p>
                </div>

                {/* Correctness group */}
                <div className="space-y-3">
                  <p className="text-xs font-semibold uppercase tracking-wider text-[var(--muted)]">Correctness</p>
                <p className="text-xs text-[var(--text-muted)]">
                  Per-group prep, minimum group size, and pooled fallback are in the
                  WorkflowSet panel, next to Fit Mode. They keep the library defaults
                  (prep on, fallback off, minimum 30).
                </p>
                {hasSupervisedSelectionStep && !workflowSetConfig.perGroupPrep && (
                  <div className="flex items-start gap-2 p-2 rounded bg-[color-mix(in_srgb,var(--warning)_10%,transparent)] border border-[color-mix(in_srgb,var(--warning)_25%,transparent)]">
                    <Info className="w-4 h-4 text-[var(--warning)] flex-shrink-0 mt-0.5" />
                    <p className="text-xs text-[var(--warning-text)]">
                      Supervised selection steps detected. Per-group prep is off, so other groups&apos; rows can enter this group&apos;s recipe.
                    </p>
                  </div>
                )}
                </div>{/* end Correctness group */}

                {/* Performance group */}
                <div className="space-y-3">
                  <p className="text-xs font-semibold uppercase tracking-wider text-[var(--muted)]">Performance</p>
                {/* pre_prep_recipes toggle */}
                <div className="p-4 rounded-lg bg-[var(--bg-secondary)] border border-[var(--border-primary)] space-y-3">
                  <div className="flex items-center justify-between">
                    <div className="flex items-center gap-2">
                      <label className="text-sm font-medium text-[var(--text-primary)]">
                        Pre-prepare recipes before CV folds
                      </label>
                      <HelpTooltip content="Disable for small CV folds where per-fold prep is needed. Improves performance when enabled." />
                    </div>
                    <Switch
                      checked={workflowSetConfig.prePrepRecipes}
                      onChange={(checked) => setWorkflowSetConfig({ prePrepRecipes: checked })}
                      size="sm"
                      aria-label="Pre-prepare recipes before CV folds (pre_prep_recipes)"
                    />
                  </div>
                  <p className="text-xs text-[var(--text-muted)]">
                    pre_prep_recipes: {workflowSetConfig.mode === 'cross'
                      ? 'Default OFF for WorkflowSet nested mode (prep per fold)'
                      : 'Default ON for single Workflow nested mode (prep once)'}
                  </p>
                </div>

                {/* BE9: flatten_folds toggle (Performance) */}
                <div className="p-4 rounded-lg bg-[var(--bg-secondary)] border border-[var(--border-primary)] space-y-3">
                  <div className="flex items-center justify-between">
                    <div className="flex items-center gap-2">
                      <label className="text-sm font-medium text-[var(--text-primary)]">
                        Flatten folds for parallel CV
                      </label>
                      <HelpTooltip content="When enabled, parallelizes across (workflow x group x fold) instead of (workflow x group). Creates more parallel tasks for better CPU utilization during nested resamples." />
                    </div>
                    <Switch
                      checked={workflowSetConfig.flattenFolds}
                      onChange={(checked) => setWorkflowSetConfig({ flattenFolds: checked })}
                      size="sm"
                      aria-label="Flatten folds for parallel nested CV (flatten_folds)"
                    />
                  </div>
                  <p className="text-xs text-[var(--text-muted)]">
                    flatten_folds: parallelize across individual CV folds for better CPU utilization
                  </p>
                </div>
                </div>{/* end Performance group */}
              </div>
            )}

            {/* BE9: Execution options tab - always visible */}
            {activeTab === 'execution' && (
              <div role="tabpanel" id="execution-panel" aria-labelledby="execution-tab" className="space-y-4">
                {/* verbose toggle */}
                <div className="p-4 rounded-lg bg-[var(--bg-secondary)] border border-[var(--border-primary)] space-y-3">
                  <div className="flex items-center justify-between">
                    <div className="flex items-center gap-2">
                      <label className="text-sm font-medium text-[var(--text-primary)]">
                        Verbose logging
                      </label>
                      <HelpTooltip content="When enabled, the backend prints detailed progress messages during model fitting (workflow names, data shapes, group counts). Disable for faster, quieter runs." />
                    </div>
                    <Switch
                      checked={workflowSetConfig.verbose}
                      onChange={(checked) => setWorkflowSetConfig({ verbose: checked })}
                      size="sm"
                      aria-label="Enable verbose logging"
                    />
                  </div>
                  <p className="text-xs text-[var(--text-muted)]">
                    verbose: display detailed progress messages during fitting
                  </p>
                </div>

                {/* suppress_warnings toggle */}
                <div className="p-4 rounded-lg bg-[var(--bg-secondary)] border border-[var(--border-primary)] space-y-3">
                  <div className="flex items-center justify-between">
                    <div className="flex items-center gap-2">
                      <label className="text-sm font-medium text-[var(--text-primary)]">
                        Suppress warnings
                      </label>
                      <HelpTooltip content="When enabled, fitting warnings (convergence issues, numerical issues) are suppressed. Fitting errors are still captured. Useful for large model comparison runs." />
                    </div>
                    <Switch
                      checked={workflowSetConfig.suppressWarnings}
                      onChange={(checked) => setWorkflowSetConfig({ suppressWarnings: checked })}
                      size="sm"
                      aria-label="Suppress fitting warnings"
                    />
                  </div>
                  <p className="text-xs text-[var(--text-muted)]">
                    suppress_warnings: hide convergence and numerical warnings for clean output
                  </p>
                </div>

                {/* show_progress toggle */}
                <div className="p-4 rounded-lg bg-[var(--bg-secondary)] border border-[var(--border-primary)] space-y-3">
                  <div className="flex items-center justify-between">
                    <div className="flex items-center gap-2">
                      <label className="text-sm font-medium text-[var(--text-primary)]">
                        Show progress bar
                      </label>
                      <HelpTooltip content="When enabled, displays a progress bar instead of verbose text output. Takes precedence over verbose logging when both are enabled." />
                    </div>
                    <Switch
                      checked={workflowSetConfig.showProgress}
                      onChange={(checked) => setWorkflowSetConfig({ showProgress: checked })}
                      size="sm"
                      aria-label="Show progress bar instead of verbose text"
                    />
                  </div>
                  <p className="text-xs text-[var(--text-muted)]">
                    show_progress: progress bar instead of verbose text (takes precedence over verbose)
                  </p>
                </div>
              </div>
            )}

            {/* Export tab moved to ExportSection after ExecutionSection (P2 Item 9) */}
          </div>
    </div>
  );

  // C2: conformal prediction sub-block — behind the "Prediction intervals"
  // disclosure. Default OFF (store default). Wired to the store conformalConfig
  // via setConformalConfig (no new store field). Result-affecting state is
  // summarised in `advancedSummary` so it stays visible (T1 invariant) even
  // when this sub-block is collapsed.
  const conformalControls = (
    <div className="space-y-3">
      <div className="flex items-center gap-2">
        <p className="text-xs font-semibold uppercase tracking-wider text-[var(--muted)]">
          Prediction Intervals
        </p>
        <HelpTooltip content="Conformal prediction adds distribution-free uncertainty intervals around forecasts with finite-sample coverage guarantees. Off by default." />
      </div>
      <ConformalConfigPanel
        config={conformalConfig}
        onChange={(next) => setConformalConfig(next)}
      />
    </div>
  );

  return (
    <div className="space-y-4">
      {/* Section Header. */}
      <div className="flex items-center gap-3">
        <Settings className="w-5 h-5 text-[var(--text-muted)]" aria-hidden="true" />
        <h3 className="text-lg font-semibold text-[var(--text-primary)]">Advanced Configuration</h3>
      </div>

      <p className="num text-sm text-[var(--on-surface-muted)]">{advancedSummary}</p>

      {/* The tabs are always in view. The conformal sub-block is the only
          local disclosure, behind "Prediction intervals ▸". */}
      <PanelTier
        decision={advancedControls}
        advanced={conformalControls}
        advancedHatchLabel="Prediction intervals ▸"
      />
    </div>
  );
}

// ============================================
// Tuning Method Selector (for fit_resamples)
// ============================================
export function TuningMethodSelector() {
  const { workflowSetConfig, setWorkflowSetConfig } = useWorkflowStore();

  const methods = [
    { id: 'none', name: 'Evaluate Only', description: 'No tuning, just cross-validation (fit_resamples)' },
    { id: 'grid', name: 'Grid Search', description: 'Exhaustive search over parameter grid' },
    { id: 'bayes', name: 'Bayesian Optimization', description: 'GP-based intelligent search' },
    { id: 'race_anova', name: 'ANOVA Racing', description: 'Eliminate poor configs early' },
    { id: 'race_win_loss', name: 'Win/Loss Racing', description: 'Bradley-Terry elimination' },
    { id: 'sim_anneal', name: 'Simulated Annealing', description: 'Temperature-based optimization' },
  ];

  return (
    <div className="space-y-2">
      <label className="text-sm text-[var(--text-muted)]">Tuning Method</label>
      <div className="grid grid-cols-2 sm:grid-cols-3 gap-2" role="radiogroup" aria-label="Tuning method selection">
        {methods.map((method) => {
          const isSelected = workflowSetConfig.tuningMethod === method.id;
          return (
            <button
              key={method.id}
              onClick={() => setWorkflowSetConfig({ tuningMethod: method.id as typeof workflowSetConfig.tuningMethod })}
              className={clsx(
                'p-3 rounded-lg border text-left transition-colors',
                isSelected
                  ? 'bg-[color-mix(in_srgb,var(--primary)_10%,transparent)] border-[color-mix(in_srgb,var(--primary)_30%,transparent)]'
                  : 'bg-[var(--bg-secondary)] border-[var(--border-primary)] hover:border-[var(--border-secondary)]'
              )}
              role="radio"
              aria-checked={isSelected}
              aria-label={`${method.name}: ${method.description}`}
            >
              <div className="font-medium text-sm text-[var(--text-primary)]">{method.name}</div>
              <div className="text-xs text-[var(--text-muted)] mt-0.5">{method.description}</div>
            </button>
          );
        })}
      </div>
    </div>
  );
}
