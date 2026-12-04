/**
 * Unified Workflow Builder — composition root.
 *
 * Ledger redesign (2026-08, see .claude_plans/workflow_builder_redesign_2026-08/):
 * ONE sticky header band (status caption · section spine · tools),
 * a single-row template entry, the Data summary, then five sections that each
 * collapse to a sentence + a headline row of the 1–3 controls that matter,
 * with a local "Customise →" button to the full panel (every control stays
 * reachable; see <PanelTier>). The run trigger lives in ONE persistent
 * bottom run rail (<StickyRunBar />, the single useRunExecution owner).
 *
 * The heavy sub-panels live in ./builder/* — this file only composes them.
 */

import { useState, useEffect, useMemo, useRef, useCallback, lazy, Suspense, type CSSProperties } from 'react';
import { ChefHat, Cpu, Layers, Sliders, Play, Download } from 'lucide-react';
import { clsx } from 'clsx';
import { Button } from '../../components/ui/Button';
import { Input } from '../../components/ui/Input';
import { BudgetSafeguards } from './builder/BudgetSafeguards';
import { Badge } from '../../components/ui/Badge';
import { Modal } from '../../components/ui/Modal';
import { toast } from '../../components/ui/toastStore';
import { useWorkflowStore } from '../../store/workflowStore';
import { BatchMatrix } from '../../components/workflow/BatchMatrix';
import { AdvancedConfigSection } from '../../components/workflow/AdvancedConfigSection';
import { TrainTestSplitPanel } from '../../components/workflow/TrainTestSplitPanel';
import { TuningConfigPanel } from '../../components/workflow/TuningConfigPanel';
import { WorkflowHistoryPanel } from '../../components/workflow/WorkflowHistoryPanel';
import { LiveCodePreview } from '../../components/workflow/LiveCodePreview';
import { useNavigationStore, type BuilderSectionId } from '../../store/navigationStore';
import { saveWorkflowTemplate, getVariableShortlistById } from './templateStore';
import { RecipeStudio } from './recipe/RecipeStudio';
import { VariableShortlistPanel } from './VariableShortlistPanel';
import { formatShortlistLabel } from './variableShortlist';
import type { WizardMode } from '../../components/workflow/WorkflowWizard';
import { WorkflowSetConfiguration } from './builder/WorkflowSetConfiguration';
import { TieredSection } from './builder/TieredSection';
import { TemplateSelector } from './builder/TemplateSelector';
import { type SectionStatus, WORKFLOW_SECTIONS, builderChromeOffset, builderScrollOffset, getMainScroller, scrollMainToSection } from './builder/sections';
import { RecipePlainSpeak } from './builder/PlainSpeak';
import { ModelManager } from './builder/ModelManager';
import { ExportSection } from './builder/ExportSection';
import { ExecutionSection } from './builder/ExecutionSection';
import { DataSummary } from './builder/DataSummary';
import { BuilderHeader } from './builder/BuilderHeader';
import { StickyRunBar } from './builder/StickyRunBar';
import { validateWorkflowConfig } from './builder/runExecution';
import { sectionForReason } from './builder/sectionForReason';
import {
  RecipeHeadline,
  ModelHeadline,
  SplitHeadline,
  TuningHeadline,
  ExecuteHeadline,
} from './builder/SectionHeadlines';

// Back-compat re-exports — tests and siblings import these from this module.
export { RecipeCodeFallback } from './builder/RecipeCodeFallback';
export { StickyRunBar } from './builder/StickyRunBar';

const WorkflowWizard = lazy(() => import('../../components/workflow/WorkflowWizard').then(m => ({ default: m.WorkflowWizard })));

export function UnifiedWorkflowBuilder() {
  // Start on a pending hub handoff, not 'data': the publish effect below writes
  // this to the store on mount, before the handoff is consumed a tick later,
  // so a 'data' default reached the hub pipeline when Back to hub came first.
  const [activeSection, setActiveSection] = useState<string>(
    () => useNavigationStore.getState().pendingBuilderSection ?? 'data',
  );
  const [showSaveWorkflow, setShowSaveWorkflow] = useState(false);
  const [workflowTemplateName, setWorkflowTemplateName] = useState('');
  const [showCode, setShowCode] = useState(false);
  const [codeExpanded, setCodeExpanded] = useState(false);
  const [isWizardOpen, setIsWizardOpen] = useState(false);
  // ST4: which mode the wizard should land on when it next opens. The header's
  // "Setup with AI" opens at 'modeA'; the Recipe studio's "Formula grid" /
  // "Recipe grid" / "Advanced formula" links open at 'modeB'/'modeD'/'modeC'.
  const [initialWizardMode, setInitialWizardMode] = useState<WizardMode>('modeA');
  const openWizard = useCallback((mode: WizardMode = 'modeA') => {
    setInitialWizardMode(mode);
    setIsWizardOpen(true);
  }, []);
  // Cross-tab hand-off: another surface sets `navigationStore.openFormulaGrid`
  // and routes here; we open the wizard at the Formula Grid and consume the
  // flag. Subscribed as an external-system listener (plus one deferred check
  // for a flag that was already set before this component mounted) so no
  // setState runs synchronously inside the effect body.
  const consumeOpenFormulaGrid = useNavigationStore((s) => s.consumeOpenFormulaGrid);
  useEffect(() => {
    const maybeOpen = () => {
      if (!useNavigationStore.getState().openFormulaGrid) return;
      openWizard('modeB');
      consumeOpenFormulaGrid();
    };
    const initial = window.setTimeout(maybeOpen, 0);
    const unsubscribe = useNavigationStore.subscribe(maybeOpen);
    return () => {
      window.clearTimeout(initial);
      unsubscribe();
    };
  }, [openWizard, consumeOpenFormulaGrid]);
  const sectionRefs = useRef<Record<string, HTMLDivElement | null>>({});

  const {
    recipes, models, workflowSetConfig, conformalConfig, timeSeriesSplitConfig,
    resetWorkflowKeepData, getAvailableColumns, getCappedFitInfo, getTotalWorkflows, dataConfig,
    executionStatus, workflowHistory, activeShortlistId, getSelectedFile,
  } = useWorkflowStore();
  const availableColumns = getAvailableColumns();
  const hasWorkflowContent = recipes.length > 0 || models.length > 0;

  // Headline-row requests. Bumping a counter opens the Recipe section's
  // controls (PanelTier.revealRequest) and the step library; `recipeRecommend`
  // additionally asks the library for recommendations.
  const [recipeReveal, setRecipeReveal] = useState(0);
  const [recipePalette, setRecipePalette] = useState(0);
  const [recipeRecommend, setRecipeRecommend] = useState(0);
  // H-P1-25: the gallery opens as a sheet; the Model panel stays as it is, so
  // the headline chips (incl. the default model) remain visible.
  const [modelSheet, setModelSheet] = useState(0);
  const openRecipeStudio = useCallback((withPalette: boolean) => {
    setRecipeReveal((n) => n + 1);
    if (withPalette) setRecipePalette((n) => n + 1);
  }, []);
  const openRecommendations = useCallback(() => {
    setRecipeReveal((n) => n + 1);
    setRecipeRecommend((n) => n + 1);
  }, []);
  const openModelGallery = useCallback(() => {
    setModelSheet((n) => n + 1);
  }, []);

  // P1-6: themed Clear-All confirmation instead of a native window.confirm().
  const [showClearAllConfirm, setShowClearAllConfirm] = useState(false);
  const handleClearAll = () => setShowClearAllConfirm(true);
  const confirmClearAll = () => {
    resetWorkflowKeepData();
    setShowClearAllConfirm(false);
    toast.success('Workflow configuration cleared');
  };

  // R-5: tunable count drives the Tuning section's badge + headline.
  const tunableParamsCount = models
    .filter((m) => m.enabled)
    .reduce((n, m) => n + m.params.filter((p) => p.tune).length, 0);

  // Per-section resolved-state summary sentences — the `decision` line of each
  // <TieredSection>, derived purely from store state.
  const enabledModelsForSummary = models.filter((m) => m.enabled);
  const recipeStepNames = recipes.flatMap((r) =>
    r.steps.filter((s) => s.enabled !== false).map((s) => s.name || s.type),
  );
  const recipeStepCount = recipeStepNames.length;
  const activeShortlist = activeShortlistId ? getVariableShortlistById(activeShortlistId) : null;
  const shortlistSummary = activeShortlist ? ` · ${formatShortlistLabel(activeShortlist)}` : '';
  const recipeSummary = (recipeStepCount === 0
    ? 'No preprocessing steps'
    : `${recipeStepCount} step${recipeStepCount !== 1 ? 's' : ''} · ${recipeStepNames.slice(0, 4).join(', ')}${recipeStepCount > 4 ? ` +${recipeStepCount - 4} more` : ''}`) + shortlistSummary;
  const modelSummary = enabledModelsForSummary.length === 0
    ? 'No model selected'
    : enabledModelsForSummary.length === 1
      ? `${enabledModelsForSummary[0].name} (${enabledModelsForSummary[0].engine})`
      : `${enabledModelsForSummary.length} models · ${enabledModelsForSummary.slice(0, 3).map((m) => m.name).join(', ')}${enabledModelsForSummary.length > 3 ? '…' : ''}`;
  const splitPct = Math.round(timeSeriesSplitConfig.trainTestSplit * 100);
  const splitKind = timeSeriesSplitConfig.splitType === 'time' ? 'time split' : 'random split';
  const splitFolds = timeSeriesSplitConfig.slices ?? workflowSetConfig.cvFolds;
  const splitSummary = timeSeriesSplitConfig.useExplicitDates
    ? `Explicit train/test dates${timeSeriesSplitConfig.cvEnabled ? `, CV ${splitFolds}` : ', no CV'}`
    : timeSeriesSplitConfig.cvEnabled
      ? `${splitPct}/${100 - splitPct} ${splitKind}, ${timeSeriesSplitConfig.cumulative ? 'expanding' : 'rolling'} CV · ${splitFolds} slice${splitFolds !== 1 ? 's' : ''}`
      : `${splitPct}/${100 - splitPct} ${splitKind}, single hold-out`;
  const tuningOn = workflowSetConfig.tuningMethod !== 'none' && workflowSetConfig.tuningMethod !== 'fit_resamples';
  const tuningSummary = !tuningOn
    ? 'No tuning — models run with their defaults'
    : tunableParamsCount > 0
      ? `${workflowSetConfig.tuningMethod} · ${tunableParamsCount} tunable${tunableParamsCount !== 1 ? 's' : ''}`
      : `${workflowSetConfig.tuningMethod} · no parameters marked to tune yet`;

  // ST-SPINE: required-state inputs feed the per-section status model and the
  // header's aggregate "Required N/3" caption. Mirrors validateWorkflowConfig.
  const hasOutcome = !!dataConfig.outcomeColumn;
  const hasEnabledModel = models.some((m) => m.enabled);
  const hasValidFormula = recipes.some((r) => !!r.formula && r.formula.includes('~'));
  const RAIL_REQUIREMENTS = [
    { label: 'Outcome target', met: hasOutcome },
    { label: 'At least 1 model', met: hasEnabledModel },
    { label: 'Valid formula', met: hasValidFormula },
  ];
  const railMetCount = RAIL_REQUIREMENTS.filter((r) => r.met).length;
  const hasDataFile = !!dataConfig.selectedFileId;
  const fitInfo = getCappedFitInfo();
  const allRequiredMet = railMetCount === RAIL_REQUIREMENTS.length;
  const dataStatus: SectionStatus = hasOutcome ? 'complete' : hasDataFile ? 'partial' : 'empty';
  const dataSummary = !hasDataFile
    ? 'No dataset loaded'
    : hasOutcome
      ? `Target: ${dataConfig.outcomeColumn}`
      : 'Dataset loaded · pick a target';
  const recipeStatus: SectionStatus = hasValidFormula ? 'complete' : recipeStepCount > 0 ? 'partial' : 'empty';
  const modelStatus: SectionStatus = hasEnabledModel ? 'complete' : 'empty';
  // Readiness tells the truth: reuse the validation the run bar gates Start on
  // (read-only here; StickyRunBar stays the single useRunExecution owner).
  const selectedFileForValidation = getSelectedFile();
  const runValidation = useMemo(
    () =>
      validateWorkflowConfig(
        dataConfig,
        models,
        recipes,
        selectedFileForValidation,
        timeSeriesSplitConfig,
        workflowSetConfig.tuningMethod,
        workflowSetConfig.fitMode,
        dataConfig.groupColumn,
        workflowSetConfig.minGroupSize,
      ),
    [dataConfig, models, recipes, selectedFileForValidation, timeSeriesSplitConfig, workflowSetConfig.tuningMethod, workflowSetConfig.fitMode, workflowSetConfig.minGroupSize],
  );
  const runBlocked = !runValidation.isValid;
  const splitIssue = runValidation.errors.find((e) => sectionForReason(e) === 'split') ?? null;
  const blockedSection = runBlocked ? sectionForReason(runValidation.errors[0]) : null;
  const blockedLabel = blockedSection
    ? (WORKFLOW_SECTIONS.find((s) => s.id === blockedSection)?.label ?? 'Execute')
    : '';
  const splitStatus: SectionStatus = splitIssue ? 'partial' : hasDataFile ? 'complete' : 'empty';
  const tuningStatus: SectionStatus = tunableParamsCount > 0 ? 'complete' : 'empty';
  const executeStatus: SectionStatus = !dataConfig.outcomeColumn ? 'blocked' : allRequiredMet && !runBlocked ? 'complete' : 'partial';
  const SECTION_STATE: Record<string, { status: SectionStatus; summary: string }> = {
    data: { status: dataStatus, summary: dataSummary },
    recipe: { status: recipeStatus, summary: recipeSummary },
    model: { status: modelStatus, summary: modelSummary },
    split: { status: splitStatus, summary: splitSummary },
    tuning: { status: tuningStatus, summary: tuningSummary },
    execute: {
      status: executeStatus,
      summary: executeStatus === 'blocked'
        ? 'Pick a target to run'
        : runBlocked
          ? `Blocked · fix ${blockedLabel}`
          : allRequiredMet
          ? `Ready · ~${fitInfo.total.toLocaleString()} fit${fitInfo.total !== 1 ? 's' : ''}`
          : `${railMetCount}/${RAIL_REQUIREMENTS.length} required set`,
    },
  };

  // F-01: scroll-spy rooted at the real scroll container (Classic <main>, or the
  // hub's data-scroll-root). H-P2-9: the rootMargin depends on the band height,
  // which changes on rotation and when the band wraps, so the observer is
  // re-attached whenever the band resizes.
  const [bandSize, setBandSize] = useState(0);
  // H-P1-16: the section the user CHOSE (pipeline node, stepper pill or hub
  // handoff) is pinned, and the scroll-spy may not override it until the user
  // scrolls by hand. A jump's own smooth scroll and later layout shifts (lazy
  // panels above the target) are not the user moving, so they never repaint
  // the pipeline. Three timing-based guards before this each left a stale
  // stage under load (Execute, Data, Recipe) after Back to hub.
  const pinnedRef = useRef<string | null>(
    useNavigationStore.getState().pendingBuilderSection,
  );
  const jumpTo = useCallback((id: string) => {
    pinnedRef.current = id;
    setActiveSection(id);
    scrollMainToSection(id);
  }, []);
  // Hand scrolling releases the pin: touch, wheel, or a scrolling key.
  // pointerdown covers dragging a desktop scrollbar. A tap on a stepper pill
  // also releases it, but its click re-pins via jumpTo straight after.
  useEffect(() => {
    const scroller = getMainScroller();
    if (!scroller) return;
    const release = () => {
      pinnedRef.current = null;
    };
    const SCROLL_KEYS = new Set(['ArrowUp', 'ArrowDown', 'PageUp', 'PageDown', 'Home', 'End', ' ']);
    const onKey = (e: KeyboardEvent) => {
      if (SCROLL_KEYS.has(e.key)) release();
    };
    scroller.addEventListener('wheel', release, { passive: true });
    scroller.addEventListener('touchstart', release, { passive: true });
    scroller.addEventListener('pointerdown', release, { passive: true });
    scroller.addEventListener('keydown', onKey);
    return () => {
      scroller.removeEventListener('wheel', release);
      scroller.removeEventListener('touchstart', release);
      scroller.removeEventListener('pointerdown', release);
      scroller.removeEventListener('keydown', onKey);
    };
  }, []);
  useEffect(() => {
    const band = document.querySelector('[data-testid="builder-header"]');
    if (!(band instanceof HTMLElement) || typeof ResizeObserver === 'undefined') return;
    const ro = new ResizeObserver(() => setBandSize(Math.round(band.getBoundingClientRect().height)));
    ro.observe(band);
    return () => ro.disconnect();
  }, []);
  useEffect(() => {
    const scroller = getMainScroller();
    if (!scroller || typeof IntersectionObserver === 'undefined') return;
    const visible = new Map<string, number>();
    const observer = new IntersectionObserver(
      (entries) => {
        for (const entry of entries) {
          const id = entry.target.id.replace(/^section-/, '');
          if (entry.isIntersecting) visible.set(id, entry.boundingClientRect.top);
          else visible.delete(id);
        }
        if (visible.size === 0) return;
        const topMost = WORKFLOW_SECTIONS
          .filter((s) => visible.has(s.id))
          .sort((a, b) => (visible.get(a.id)! - visible.get(b.id)!))[0];
        if (!topMost || pinnedRef.current) return;
        setActiveSection(topMost.id);
      },
      { root: scroller, rootMargin: `-${Math.round(builderScrollOffset())}px 0px -55% 0px`, threshold: 0 },
    );
    for (const section of WORKFLOW_SECTIONS) {
      const el = sectionRefs.current[section.id];
      if (el) observer.observe(el);
    }
    return () => observer.disconnect();
    // Re-attach on band resizes (rotation, wrapped tools row).
  }, [bandSize]);

  // H-P1-16: publish the section the builder shows so the hub pipeline can
  // derive its active stage, and consume a pipeline handoff (set before the
  // hub navigated to Build) once the builder is mounted. Deferred one tick so
  // the section nodes exist and no setState runs inside the effect body.
  const setActiveBuilderSection = useNavigationStore((s) => s.setActiveBuilderSection);
  const setPendingBuilderSection = useNavigationStore((s) => s.setPendingBuilderSection);
  useEffect(() => {
    setActiveBuilderSection(activeSection as BuilderSectionId);
  }, [activeSection, setActiveBuilderSection]);
  // No reset on unmount: Back to hub unmounts the builder while the hub's
  // section is still `build`, and a null here made the pipeline fall back to
  // SECTION_TO_ACTIVE_STAGE.build (Execute) — the H-P1-16 bug, visible once
  // #376 let the builder mount. The pipeline reads this only for `build`.
  useEffect(() => {
    const consume = () => {
      const pending = useNavigationStore.getState().pendingBuilderSection;
      if (!pending) return;
      setPendingBuilderSection(null);
      jumpTo(pending);
    };
    const initial = window.setTimeout(consume, 0);
    const unsubscribe = useNavigationStore.subscribe(consume);
    return () => {
      window.clearTimeout(initial);
      unsubscribe();
    };
  }, [setPendingBuilderSection, jumpTo]);

  // H-P1-15: the Code pane is sticky and as tall as the scroller's visible
  // area. 100dvh over-shoots inside the hub (focus bar + surface header), so
  // measure the real scroll root and subtract the chrome it scopes.
  const [paneHeight, setPaneHeight] = useState<number | null>(null);
  useEffect(() => {
    if (!showCode) return;
    const scroller = getMainScroller();
    if (!scroller) return;
    const measure = () => setPaneHeight(Math.max(0, scroller.clientHeight - builderChromeOffset()));
    measure();
    if (typeof ResizeObserver === 'undefined') return;
    const ro = new ResizeObserver(measure);
    ro.observe(scroller);
    return () => ro.disconnect();
  }, [showCode]);

  const isRunning = executionStatus.status === 'running';
  const hasRunActivity = executionStatus.status !== 'idle';

  // Execute decision line. The "Will do" sentence (ExecutePlainSpeak) lives in
  // the persistent run rail, so the section itself carries the WorkflowSet
  // shape instead — never the same sentence twice on one screen.
  const totalWorkflows = getTotalWorkflows();
  const enabledModelCount = enabledModelsForSummary.length;
  const executeSummary = `${totalWorkflows} workflow${totalWorkflows !== 1 ? 's' : ''} (${recipes.length} recipe${recipes.length !== 1 ? 's' : ''} × ${enabledModelCount} model${enabledModelCount !== 1 ? 's' : ''}, ${workflowSetConfig.mode === 'cross' ? 'cross product' : 'paired'}) · ${workflowSetConfig.fitMode} fit${workflowSetConfig.fitMode !== 'standard' && dataConfig.groupColumn ? ` by ${dataConfig.groupColumn}` : ''} · ~${fitInfo.total.toLocaleString()} fit${fitInfo.total !== 1 ? 's' : ''}`;

  return (
    // Code split is orientation, not `lg`. Portrait 12.9 is ~1024px wide, so a
    // width split would crush the builder beside the code pane.
    <div className={showCode ? 'ipad-portrait-stack flex flex-col gap-0 landscape:min-[1024px]:-mx-4 landscape:min-[1024px]:flex-row' : 'space-y-4'}>
      {/* Left pane: workflow config. M3-minimal: while a run is in progress the
          config region is dimmed by a scrim (never the text itself). */}
      <div className={clsx(
        showCode
          ? 'ipad-portrait-full w-full space-y-4 landscape:min-[1024px]:w-1/2 landscape:min-[1024px]:overflow-y-auto landscape:min-[1024px]:px-4'
          : 'space-y-4 w-full',
        'run-config-region',
        isRunning && 'run-config-dimmed',
      )}>
        <BuilderHeader
          activeSection={activeSection}
          sectionState={SECTION_STATE}
          onNavigate={jumpTo}
          executeGateReason={!dataConfig.outcomeColumn ? 'Select an Outcome (target) column first' : undefined}
          requiredMet={railMetCount}
          requiredTotal={RAIL_REQUIREMENTS.length}
          showCode={showCode}
          compact={showCode}
          onToggleCode={() => setShowCode((v) => !v)}
          onOpenWizard={() => openWizard('modeA')}
          canSaveTemplate={hasWorkflowContent}
          onSaveTemplate={() => {
            setWorkflowTemplateName(workflowSetConfig.name || '');
            setShowSaveWorkflow(true);
          }}
          onClearAll={handleClearAll}
        />

        {/* Templates: one row; the gallery opens on demand (TemplateSelector
            owns its Show/Hide state, collapsed by default). */}
        <div id="section-templates">
          <TemplateSelector />
        </div>

        {/* WF-6: Save Workflow as Template — opened from the header ⋯ menu. */}
        {showSaveWorkflow && (
          <div
            className="p-3 rounded-lg border border-[color-mix(in_srgb,var(--primary)_30%,transparent)] bg-[color-mix(in_srgb,var(--primary)_5%,transparent)] space-y-2"
            role="group"
            aria-label="Save workflow as template"
          >
            <label className="text-xs text-[var(--text-muted)] block">Workflow Template Name</label>
            <Input
              value={workflowTemplateName}
              onChange={(e) => setWorkflowTemplateName(e.target.value)}
              placeholder="My Workflow Template"
              className="text-sm"
              aria-label="Name for saved workflow template"
              autoFocus
            />
            <p className="text-xs text-[var(--text-muted)]">
              Saves {recipes.length} recipe{recipes.length !== 1 ? 's' : ''}, {models.length} model{models.length !== 1 ? 's' : ''}, tuning, CV, and conformal settings.
            </p>
            <div className="flex gap-2">
              <Button
                variant="primary"
                size="sm"
                disabled={!workflowTemplateName.trim()}
                onClick={() => {
                  saveWorkflowTemplate(workflowTemplateName.trim(), recipes, models, workflowSetConfig, conformalConfig, timeSeriesSplitConfig);
                  toast.success(`Workflow template saved: ${workflowTemplateName.trim()}`);
                  setShowSaveWorkflow(false);
                  setWorkflowTemplateName('');
                }}
              >
                <Download className="w-4 h-4 mr-1.5" aria-hidden="true" />
                Save
              </Button>
              <Button variant="ghost" size="sm" onClick={() => setShowSaveWorkflow(false)}>
                Cancel
              </Button>
            </div>
          </div>
        )}

        {/* Data Summary */}
        <div id="section-data" ref={(el) => { sectionRefs.current.data = el; }}>
          <DataSummary />
        </div>

        {/* Recipe */}
        <div id="section-recipe" ref={(el) => { sectionRefs.current.recipe = el; }}>
          <TieredSection
            title="Recipe"
            icon={<ChefHat className="w-4 h-4" />}
            badge={<Badge variant="info" size="sm" className="num">{recipes.length} recipe{recipes.length !== 1 ? 's' : ''}</Badge>}
            decision={<RecipePlainSpeak />}
            headline={
              <RecipeHeadline
                onAddStep={() => openRecipeStudio(true)}
                onRecommend={openRecommendations}
                onOpenStep={() => openRecipeStudio(false)}
              />
            }
            revealRequest={recipeReveal}
            controls={
              <div className="space-y-4">
                <VariableShortlistPanel onOpenFormulaGrid={() => openWizard('modeB')} />
                <RecipeStudio onOpenWizard={openWizard} paletteRequest={recipePalette} recommendRequest={recipeRecommend} />
              </div>
            }
            advanced={<BatchMatrix />}
            advancedHatchLabel="Compare preprocessing strategies ▸"
            data-testid="section-recipe-card"
          />
        </div>

        {/* Model */}
        <div id="section-model" ref={(el) => { sectionRefs.current.model = el; }}>
          <TieredSection
            title="Model"
            icon={<Cpu className="w-4 h-4" />}
            badge={<Badge variant="info" size="sm" className="num">{models.filter(m => m.enabled).length} enabled</Badge>}
            decision={<p className="num text-sm text-[var(--on-surface)]">{modelSummary}</p>}
            headline={<ModelHeadline onAddModel={openModelGallery} />}
            controls={<ModelManager sheetRequest={modelSheet} />}
            data-testid="section-model-card"
          />
        </div>

        {/* Split & CV */}
        <div id="section-split" ref={(el) => { sectionRefs.current.split = el; }}>
          <TieredSection
            title="Split & cross-validation"
            icon={<Layers className="w-4 h-4" />}
            badge={
              <Badge variant="default" size="sm" className="num">
                {timeSeriesSplitConfig.cvEnabled ? `CV · ${splitFolds} slices` : `${splitPct}% train`}
              </Badge>
            }
            decision={<p className="num text-sm text-[var(--on-surface)]">{splitSummary}</p>}
            headline={<SplitHeadline cvIssue={splitIssue} />}
            controls={<TrainTestSplitPanel />}
            data-testid="section-split-card"
          />
        </div>

        {/* Tuning */}
        <div id="section-tuning" ref={(el) => { sectionRefs.current.tuning = el; }}>
          <TieredSection
            title="Hyperparameter tuning"
            icon={<Sliders className="w-4 h-4" />}
            badge={
              <Badge variant="default" size="sm" className="num">
                {tuningOn && tunableParamsCount > 0
                  ? `${workflowSetConfig.tuningMethod} · ~${getCappedFitInfo().total.toLocaleString()} fits`
                  : tuningOn ? 'on · no tunables' : 'off'}
              </Badge>
            }
            decision={<p className="num text-sm text-[var(--on-surface)]">{tuningSummary}</p>}
            headline={<TuningHeadline tunableCount={tunableParamsCount} />}
            controls={<TuningConfigPanel />}
            data-testid="section-tuning-card"
          />
        </div>

        {/* Execute. `run-action-anchor` lifts it above the run scrim so progress
            + Cancel stay at full contrast while the rest of the config dims. */}
        <div id="section-execute" className="run-action-anchor" ref={(el) => { sectionRefs.current.execute = el; }}>
          <TieredSection
            title="Execute"
            icon={<Play className="w-4 h-4" />}
            badge={
              <Badge variant={allRequiredMet ? 'success' : 'default'} size="sm" className="num">
                {SECTION_STATE.execute.summary}
              </Badge>
            }
            decision={<p className="num text-sm text-[var(--on-surface)]">{executeSummary}</p>}
            headline={<ExecuteHeadline />}
            always={<BudgetSafeguards />}
            controls={
              <div className="space-y-6">
                <WorkflowSetConfiguration />
                {/* Pre-run: the execution summary + validation cards sit with the
                    rest of the Execute controls. Once a run has started they are
                    promoted OUT of the tier (below) so logs are never inert. */}
                {!hasRunActivity && <ExecutionSection />}
              </div>
            }
            advanced={<AdvancedConfigSection />}
            advancedHatchLabel="Metrics, fitting & execution options ▸"
            data-testid="section-execute-card"
          />
          {hasRunActivity && (
            <div className="mt-4 border border-[var(--border-primary)] rounded-lg p-4 bg-[var(--bg-primary)]">
              <ExecutionSection />
            </div>
          )}
        </div>

        {/* B6: Execution History — hidden until the first run. */}
        {((workflowHistory?.length ?? 0) > 0 || hasRunActivity) && (
          <WorkflowHistoryPanel />
        )}

        {/* BE12: Export — at the very bottom, after execution. */}
        <ExportSection />

        {/* Ledger: the ONE persistent run rail (sticky to the bottom of the
            config pane — `.run-bar` in index.css). Single useRunExecution owner. */}
        <StickyRunBar />
      </div>{/* end left pane */}

      {/* Right pane: Live Code Preview. Portrait stacks it under the builder.
          Landscape keeps the sticky half pane, pinned under the floating header. */}
      {showCode && (
        <div
          style={paneHeight != null ? ({ '--builder-pane-h': `${paneHeight}px` } as CSSProperties) : undefined}
          className="ipad-portrait-full w-full border-t border-[var(--border-primary)] landscape:min-[1024px]:sticky landscape:min-[1024px]:top-[var(--chrome-header)] landscape:min-[1024px]:h-[var(--builder-pane-h,calc(100dvh-var(--chrome-header)))] landscape:min-[1024px]:w-1/2 landscape:min-[1024px]:overflow-y-auto landscape:min-[1024px]:border-l landscape:min-[1024px]:border-t-0">
          <LiveCodePreview
            activeSection={activeSection}
            expanded={codeExpanded}
            onToggleExpand={() => setCodeExpanded(!codeExpanded)}
          />
        </div>
      )}
      <Suspense fallback={null}>
        <WorkflowWizard
          isOpen={isWizardOpen}
          onClose={() => setIsWizardOpen(false)}
          initialMode={initialWizardMode}
          availableColumns={availableColumns.map(c => typeof c === 'string' ? c : c.name)}
          targetColumn={dataConfig.outcomeColumn}
        />
      </Suspense>

      {/* P1-6: themed Clear-All confirmation (was window.confirm). */}
      <Modal
        isOpen={showClearAllConfirm}
        onClose={() => setShowClearAllConfirm(false)}
        title="Clear all configuration?"
        size="sm"
        footer={
          <>
            <Button variant="ghost" size="sm" onClick={() => setShowClearAllConfirm(false)}>
              Cancel
            </Button>
            <Button variant="danger" size="sm" onClick={confirmClearAll}>
              Clear all
            </Button>
          </>
        }
      >
        <p className="text-sm text-[var(--text-secondary)]">
          Clear all workflow configuration? Your uploaded data and column roles will be preserved.
        </p>
      </Modal>
    </div>
  );
}
