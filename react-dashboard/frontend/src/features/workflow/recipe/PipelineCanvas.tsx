/**
 * PipelineCanvas — the always-visible, stage-banded Recipe Pipeline (centre zone
 * of the 3-zone Recipe Studio).
 *
 * This is the ordered step list. It MIRRORS the classic Recipe Pipeline card in
 * UnifiedWorkflowBuilder.tsx (the stage-band + step-card else-branch), with one
 * structural difference: the step editor does NOT expand inline here. Clicking a
 * step's gear (or its text column) SELECTS it via `onSelectStep(step.id)`, and a
 * separate Inspector zone renders the editor. Because nothing expands inline, the
 * list NEVER reflows on selection — a selected card just gets a primary-tinted
 * highlight (the same treatment the classic card used for `isEditing`).
 *
 * Preserved invariants (tests assert these):
 *   - P1-8: the ↑↓ reorder buttons drive the real `reorderStep` store path and
 *     are keyboard-reachable (the canonical a11y reorder; no phantom drag handle).
 *   - ST3: stage bands + the per-step ordering hint are pure presentation.
 *   - QW1: the inline leak-safety column selector stays reachable (without the
 *     gear) for leak-sensitive steps — UNLESS the step is selected, in which case
 *     the Inspector owns the single live Columns selector for it.
 *   - #6: every card shows the compact summary (param summary · cols chip · leak
 *     glyph) — the card is always collapsed now, so it always shows.
 *   - CT-1: plain-language copy.
 *
 * DEPENDENCY DIRECTION: this zone imports the shared recipe state + presentation
 * leaves; it must NEVER import from UnifiedWorkflowBuilder.tsx.
 */
import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  Layers,
  ArrowUp,
  ArrowDown,
  Settings,
  Trash2,
  AlertCircle,
  CheckCircle,
  Bookmark,
  X,
} from 'lucide-react';
import { Card, CardHeader, CardContent } from '../../../components/ui/Card';
import { Badge } from '../../../components/ui/Badge';
import { Button } from '../../../components/ui/Button';
import { Switch } from '../../../components/ui/Switch';
import { QuickDocsModal, DocsTriggerButton } from '../../../components/workflow/QuickDocsModal';
import { getStepDefinition } from '../../../data/recipeSteps';
import { useRecipeStateContext } from './RecipeStateContext';
import { StepColumnSelector } from './stepHelpers';
import { builderScrollOffset, toastWithUndo } from '../builder/sections';
import { useScopedWorkflowStoreApi } from '../../../store/workflowStoreContext';
import {
  formatColumnsChip,
  summariseStepParams,
  leakVerdictFor,
  bandLabel,
} from './stepPresentation';
import { saveStepGroupTemplate } from '../templateStore';
import type { PipelineCanvasProps } from './types';

/** How long a just-added card keeps its ring. */
const REVEAL_RING_MS = 1600;

/**
 * Bring a step card into view inside the builder's scroller. The builder has a
 * sticky header band at the top and a sticky run bar at the bottom, so a plain
 * "nearest" scroll would park the card underneath one of them; the card's
 * scroll margins are set to their measured heights first. No scroll happens
 * when the card is already clear of both.
 */
function revealStepCard(el: HTMLElement): void {
  const runBar = document.querySelector('.run-bar');
  const barPx = runBar instanceof HTMLElement ? runBar.getBoundingClientRect().height : 0;
  el.style.scrollMarginTop = `${Math.round(builderScrollOffset()) + 12}px`;
  el.style.scrollMarginBottom = `${Math.round(barPx) + 12}px`;
  // Instant on purpose: the user has just acted, and the card must be where
  // they look next (this also covers reduced-motion). Optional call: jsdom
  // has no scrollIntoView.
  el.scrollIntoView?.({ block: 'nearest', behavior: 'auto' });
}

function toIdSet(seed: PipelineCanvasProps['initialSelectedStepIds']): Set<string> {
  if (!seed) return new Set<string>();
  return new Set<string>(Array.isArray(seed) ? seed : Array.from(seed));
}

export function PipelineCanvas({
  selectedStepId,
  onSelectStep,
  initialSelectedStepIds,
  onMultiSelectChange,
  revealStepId,
}: PipelineCanvasProps): React.JSX.Element {
  const {
    steps,
    selectedRecipeId,
    pipelinePlan,
    reorderStep,
    removeStep,
    toggleStep,
    updateStep,
    isLeakSensitiveStep,
    getAvailableColumns,
  } = useRecipeStateContext();
  const workflowStore = useScopedWorkflowStoreApi();

  // A step that was just added is scrolled into view and ringed for a moment.
  // The ring is a DOM attribute (styled by the card's data-[just-added]
  // classes), so revealing a card never re-renders the list.
  const cardRefs = useRef<Map<string, HTMLDivElement>>(new Map());
  useEffect(() => {
    if (!revealStepId) return;
    const el = cardRefs.current.get(revealStepId);
    if (!el) return;
    revealStepCard(el);
    el.setAttribute('data-just-added', 'true');
    const timer = window.setTimeout(() => el.removeAttribute('data-just-added'), REVEAL_RING_MS);
    return () => {
      window.clearTimeout(timer);
      el.removeAttribute('data-just-added');
    };
  }, [revealStepId]);

  // Local quick-docs state — the BookOpen trigger on each card opens the same
  // QuickDocsModal the classic RecipeManager uses, scoped to this zone.
  const [quickDocs, setQuickDocs] = useState<{ type: 'model' | 'step'; itemType: string } | null>(
    null,
  );

  // MULTI-SELECT. A set of step ids the user has gathered (shift/cmd-click +
  // checkbox), kept SEPARATE from the single Inspector selection (`selectedStepId`)
  // so opening a step's editor never disturbs a gathered group, and vice versa.
  // The canvas owns this state locally so the shell needs no changes; an optional
  // seed/notify pair lets a future shell lift it.
  const [rawSelectedStepIds, setSelectedStepIds] = useState<Set<string>>(() =>
    toIdSet(initialSelectedStepIds),
  );
  // Anchor for shift-click range selection — the last id the user single-toggled.
  const anchorIdRef = useRef<string | null>(null);

  // Derive the LIVE selection at render time by intersecting the stored set with
  // the current steps. This prunes ids of removed steps WITHOUT a setState-in-
  // effect (the stored set may briefly hold a stale id; reading always filters).
  const liveStepIds = useMemo(() => new Set(steps.map((s) => s.id)), [steps]);
  const selectedStepIds = useMemo(() => {
    if (rawSelectedStepIds.size === 0) return rawSelectedStepIds;
    let allLive = true;
    rawSelectedStepIds.forEach((id) => {
      if (!liveStepIds.has(id)) allLive = false;
    });
    if (allLive) return rawSelectedStepIds;
    const next = new Set<string>();
    rawSelectedStepIds.forEach((id) => {
      if (liveStepIds.has(id)) next.add(id);
    });
    return next;
  }, [rawSelectedStepIds, liveStepIds]);

  // Notify an optional listener whenever the (live) multi-selection changes.
  // This synchronizes React state to an external consumer (the allowed effect
  // shape); it never calls setState.
  useEffect(() => {
    onMultiSelectChange?.(selectedStepIds);
  }, [selectedStepIds, onMultiSelectChange]);

  const stepIndexById = useCallback(
    (id: string) => steps.findIndex((s) => s.id === id),
    [steps],
  );

  // Toggle a single id's membership (cmd/ctrl-click or checkbox), and set it as
  // the new range anchor.
  const toggleMultiSelect = useCallback(
    (id: string) => {
      anchorIdRef.current = id;
      setSelectedStepIds((prev) => {
        const next = new Set(prev);
        if (next.has(id)) next.delete(id);
        else next.add(id);
        return next;
      });
    },
    [],
  );

  // Shift-click: select the contiguous range (by array index) from the anchor to
  // the clicked step, ADDING it to the existing selection.
  const rangeSelectTo = useCallback(
    (id: string) => {
      const toIdx = stepIndexById(id);
      if (toIdx < 0) return;
      const anchorId = anchorIdRef.current;
      const fromIdx = anchorId ? stepIndexById(anchorId) : toIdx;
      const lo = Math.min(fromIdx < 0 ? toIdx : fromIdx, toIdx);
      const hi = Math.max(fromIdx < 0 ? toIdx : fromIdx, toIdx);
      setSelectedStepIds((prev) => {
        const next = new Set(prev);
        for (let i = lo; i <= hi; i++) next.add(steps[i].id);
        return next;
      });
    },
    [stepIndexById, steps],
  );

  const clearMultiSelect = useCallback(() => {
    anchorIdRef.current = null;
    setSelectedStepIds(new Set());
  }, []);

  // Save the gathered steps as a named step group (persisted via the unified
  // template store). Order follows the live recipe order, not click order.
  const handleSaveStepGroup = useCallback(() => {
    if (selectedStepIds.size === 0) return;
    const ordered = steps.filter((s) => selectedStepIds.has(s.id));
    if (ordered.length === 0) return;
    const name = window
      .prompt(`Name this step group (${ordered.length} step${ordered.length === 1 ? '' : 's'})`)
      ?.trim();
    if (!name) return;
    saveStepGroupTemplate(name, ordered);
    clearMultiSelect();
  }, [selectedStepIds, steps, clearMultiSelect]);

  // Unified click handler for a card's text column. Plain click keeps the
  // existing single-select-for-Inspector behaviour (and resets the multi-select
  // anchor to this step). Cmd/Ctrl toggles membership; Shift extends a range.
  const handleCardClick = useCallback(
    (id: string, e: React.MouseEvent) => {
      if (e.shiftKey) {
        e.preventDefault();
        rangeSelectTo(id);
        return;
      }
      if (e.metaKey || e.ctrlKey) {
        e.preventDefault();
        toggleMultiSelect(id);
        return;
      }
      anchorIdRef.current = id;
      onSelectStep(id);
    },
    [onSelectStep, rangeSelectTo, toggleMultiSelect],
  );

  const availableColumns = getAvailableColumns();

  return (
    <div data-testid="recipe-studio-canvas">
      <Card>
        <CardHeader className="flex-wrap gap-y-2">
        <div className="flex flex-auto items-center gap-2 whitespace-nowrap">
          <Layers className="w-5 h-5 shrink-0" />
          <span>Recipe Pipeline</span>
          <Badge variant="info" size="sm">
            {steps.length} {steps.length === 1 ? 'step' : 'steps'}
          </Badge>
        </div>
        {steps.length > 0 && (
          <div className="flex flex-wrap items-center justify-end gap-1">
            {/* Multi-select group action — surfaced only while a selection
                exists. Saves the gathered steps as a reusable, named step group
                via the unified template store. */}
            {selectedStepIds.size > 0 && (
              <div
                className="mr-1 flex items-center gap-1 rounded-md border border-[color-mix(in_srgb,var(--primary)_30%,transparent)] bg-[color-mix(in_srgb,var(--primary)_10%,transparent)] pl-2 pr-1 py-0.5"
                data-testid="step-group-toolbar"
              >
                <span
                  className="num tabular-nums text-xs font-medium text-[var(--accent-text)]"
                  aria-live="polite"
                >
                  {selectedStepIds.size} selected
                </span>
                <Button
                  variant="ghost"
                  size="sm"
                  onClick={handleSaveStepGroup}
                  aria-label={`Save ${selectedStepIds.size} selected steps as a step group`}
                  data-testid="step-group-save"
                >
                  <Bookmark className="w-3.5 h-3.5 mr-1" aria-hidden="true" />
                  Save as step group
                </Button>
                <button
                  type="button"
                  onClick={clearMultiSelect}
                  className="p-1 rounded text-[var(--text-muted)] hover:bg-[var(--bg-hover)] hover:text-[var(--text-secondary)] transition-colors duration-[var(--motion-fast)] ease-[var(--ease-standard)]"
                  aria-label="Clear step selection"
                  data-testid="step-group-clear"
                >
                  <X className="w-3.5 h-3.5" aria-hidden="true" />
                </button>
              </div>
            )}
            <Button
              variant="ghost"
              size="sm"
              onClick={() => steps.forEach((s) => toggleStep(s.id, true))}
              disabled={steps.every((s) => s.enabled)}
              aria-label="Enable all steps"
            >
              Enable All
            </Button>
            <Button
              variant="ghost"
              size="sm"
              onClick={() => steps.forEach((s) => toggleStep(s.id, false))}
              disabled={steps.every((s) => !s.enabled)}
              aria-label="Disable all steps"
            >
              Disable All
            </Button>
          </div>
        )}
      </CardHeader>
      <CardContent>
        {steps.length === 0 ? (
          /* Calm flush-left empty prompt. This zone never reaches into the
             Library — it names the button that opens it. */
          <p className="text-sm text-[var(--text-muted)]">
            No preprocessing steps yet. Press “Add step” to open the step library.
          </p>
        ) : (
          <div className="@container space-y-2">
            {/* ST3: STAGE BANDS. The SAME ordered step array, with a thin hairline
                band header interleaved each time the canonical pipeline stage
                changes. Pure presentation — nothing here mutates order or store. */}
            {pipelinePlan.items.map((item, itemIndex) => {
              if (item.kind === 'band') {
                return (
                  // Composite key: a step group inserted mid-pipeline can re-open
                  // an earlier stage band, so the same bandKey may appear twice in
                  // plan.items — keying by bandKey alone collides. Index makes it
                  // unique (band rows are positionally stable within one render).
                  <div
                    key={`band-${item.bandKey}-${itemIndex}`}
                    data-testid="pipeline-stage-band"
                    data-stage={item.bandKey}
                    className="flex items-center gap-2 pt-3 first:pt-0 select-none"
                  >
                    <span
                      role="heading"
                      aria-level={4}
                      className="text-xs font-medium uppercase tracking-wide text-[var(--text-muted)] whitespace-nowrap"
                    >
                      {bandLabel(item.bandKey)}
                    </span>
                    <span
                      className="num text-xs tabular-nums text-[var(--text-muted)]"
                      aria-label={`${item.count} ${item.count === 1 ? 'step' : 'steps'}`}
                    >
                      {item.count}
                    </span>
                    <span
                      className="flex-1 h-px bg-[var(--border-secondary)]"
                      aria-hidden="true"
                    />
                  </div>
                );
              }

              const index = item.stepIndex;
              const step = steps[index];
              const stepDef = getStepDefinition(step.type);
              // Selection replaces the classic `isEditing`: a selected card gets the
              // primary-tinted highlight, but the editor lives in the Inspector zone
              // so the list never reflows.
              const isSelected = step.id === selectedStepId;
              // Multi-select membership — independent of the Inspector selection.
              const isMultiSelected = selectedStepIds.has(step.id);
              // ST3: out-of-canonical-order hint, computed at the step's real index.
              // Advisory only — it never reorders or blocks.
              const orderingHint = item.orderingHint;
              const outOfStage = orderingHint !== null;

              const paramSummary = summariseStepParams(stepDef, step);
              const colsChip = formatColumnsChip(step.columns);
              const leak = leakVerdictFor(step, stepDef);

              return (
                <div
                  key={step.id}
                  ref={(el) => {
                    if (el) cardRefs.current.set(step.id, el);
                    else cardRefs.current.delete(step.id);
                  }}
                  data-testid="recipe-step-card"
                  data-out-of-stage={outOfStage || undefined}
                  data-multi-selected={isMultiSelected || undefined}
                  className={`
                    flex flex-wrap items-center gap-x-3 gap-y-2 p-3 rounded-lg @md:flex-nowrap @md:items-start transition-colors duration-[var(--motion-fast)] ease-[var(--ease-standard)]
                    data-[just-added=true]:ring-2 data-[just-added=true]:ring-[var(--accent-text)]
                    ${
                      isMultiSelected
                        ? 'ring-2 ring-[color-mix(in_srgb,var(--primary)_45%,transparent)] ring-offset-1 ring-offset-[var(--bg-secondary)]'
                        : ''
                    }
                    ${
                      isSelected
                        ? 'bg-[color-mix(in_srgb,var(--primary)_10%,transparent)] border border-[color-mix(in_srgb,var(--primary)_30%,transparent)]'
                        : isMultiSelected
                          ? 'bg-[color-mix(in_srgb,var(--primary)_6%,var(--bg-tertiary))] border border-[color-mix(in_srgb,var(--primary)_25%,transparent)]'
                          : outOfStage
                            ? `border border-[color-mix(in_srgb,var(--warning)_35%,transparent)] bg-[color-mix(in_srgb,var(--warning)_8%,var(--bg-tertiary))]${step.enabled ? '' : ' opacity-40'}`
                            : step.enabled
                              ? 'bg-[var(--bg-tertiary)]'
                              : 'bg-[var(--bg-tertiary)] opacity-40'
                    }
                  `}
                >
                  {/* Multi-select checkbox — gathers steps into a saveable group
                      WITHOUT touching the Inspector selection. Keyboard-reachable;
                      Shift extends a contiguous range from the last anchor. */}
                  <input
                    type="checkbox"
                    checked={isMultiSelected}
                    onClick={(e) => {
                      // Shift extends a range; a plain toggle otherwise. The
                      // checkbox is its own control — never bubble to the card.
                      e.stopPropagation();
                      if (e.shiftKey) {
                        e.preventDefault();
                        rangeSelectTo(step.id);
                      }
                    }}
                    onChange={(e) => {
                      // onChange fires for keyboard + non-shift mouse; range
                      // extension is handled in onClick (which can read shiftKey).
                      if (!(e.nativeEvent as MouseEvent).shiftKey) {
                        toggleMultiSelect(step.id);
                      }
                    }}
                    className="h-4 w-4 shrink-0 cursor-pointer accent-[var(--primary)] @md:mt-1"
                    aria-label={`${isMultiSelected ? 'Deselect' : 'Select'} ${step.name} for grouping`}
                    data-testid="step-multiselect"
                    data-step-id={step.id}
                  />
                  {/* P1-8: working ↑↓ reorder buttons. They drive the real
                      reorderStep store path, so step order is real and
                      a11y-reachable (no phantom drag handle). */}
                  <div className="flex shrink-0 @md:flex-col @md:mt-0.5" data-testid="recipe-step-reorder">
                    <button
                      type="button"
                      onClick={() => reorderStep(index, index - 1)}
                      disabled={index === 0}
                      className="shell-hit inline-flex items-center justify-center p-0.5 rounded text-[var(--text-muted)] enabled:hover:bg-[var(--bg-hover)] enabled:hover:text-[var(--text-secondary)] disabled:opacity-30 disabled:cursor-not-allowed transition-colors duration-[var(--motion-fast)] ease-[var(--ease-standard)]"
                      aria-label={`Move ${step.name} up`}
                      data-testid="recipe-step-move-up"
                    >
                      <ArrowUp className="w-3.5 h-3.5" aria-hidden="true" />
                    </button>
                    <button
                      type="button"
                      onClick={() => reorderStep(index, index + 1)}
                      disabled={index === steps.length - 1}
                      className="shell-hit inline-flex items-center justify-center p-0.5 rounded text-[var(--text-muted)] enabled:hover:bg-[var(--bg-hover)] enabled:hover:text-[var(--text-secondary)] disabled:opacity-30 disabled:cursor-not-allowed transition-colors duration-[var(--motion-fast)] ease-[var(--ease-standard)]"
                      aria-label={`Move ${step.name} down`}
                      data-testid="recipe-step-move-down"
                    >
                      <ArrowDown className="w-3.5 h-3.5" aria-hidden="true" />
                    </button>
                  </div>
                  <span className="num w-6 h-6 shrink-0 flex items-center justify-center rounded-full bg-[color-mix(in_srgb,var(--primary)_20%,transparent)] text-[var(--accent-text)] text-xs font-medium">
                    {index + 1}
                  </span>
                  {/* The text column doubles as a select affordance for the card:
                      clicking it (outside the reorder/right-control buttons) routes
                      selection to the Inspector. Buttons inside carry their own
                      handlers and are not nested in this clickable region.
                      On a narrow pipeline it takes its own full-width row under
                      the controls, so the name never sits beneath them. */}
                  <div
                    className="order-last basis-full min-w-0 cursor-pointer @md:order-none @md:basis-0 @md:flex-1"
                    onClick={(e) => handleCardClick(step.id, e)}
                  >
                    <div className="flex flex-wrap items-center gap-x-2 gap-y-1">
                      <p className="min-w-0 break-words text-sm font-medium text-[var(--text-primary)]">{step.name}</p>
                      <Badge variant="outline" size="sm">
                        {step.category}
                      </Badge>
                      <DocsTriggerButton
                        type="step"
                        itemType={step.type}
                        itemName={step.name}
                        onOpen={(t, it) => setQuickDocs({ type: t, itemType: it })}
                      />
                    </div>
                    <p className="break-all text-xs text-[var(--text-muted)] font-mono">{step.type}</p>

                    {/* ST3: non-blocking pipeline-stage ordering hint */}
                    {orderingHint && (
                      <p
                        className="mt-1 text-xs text-[var(--warning-text)] flex items-start gap-1"
                        role="note"
                        data-testid="step-ordering-hint"
                        title={orderingHint.message}
                      >
                        <AlertCircle className="w-3 h-3 mt-0.5 flex-shrink-0" aria-hidden="true" />
                        <span>{orderingHint.message}</span>
                      </p>
                    )}

                    {/* #6 (compact): collapsed-row summary — param summary ·
                        read-only cols-chip · leak ✓/⚠ glyph. The card is always
                        collapsed in the studio (the editor lives in the Inspector),
                        so this always renders. All three fragments are read-only. */}
                    <div
                      className="mt-1 flex items-center flex-wrap gap-x-2 gap-y-1 text-xs text-[var(--text-muted)]"
                      data-testid="step-compact-summary"
                    >
                      {paramSummary && (
                        <span
                          className="num tabular-nums truncate max-w-full"
                          title={paramSummary}
                        >
                          {paramSummary}
                        </span>
                      )}
                      {paramSummary && (
                        <span aria-hidden="true" className="text-[var(--border-primary)]">
                          ·
                        </span>
                      )}
                      <span
                        className="inline-flex items-center px-1.5 py-0.5 rounded bg-[var(--bg-primary)] text-xs text-[var(--text-secondary)] whitespace-nowrap"
                        data-testid="step-cols-chip"
                        title={`Columns: ${colsChip}`}
                      >
                        {colsChip}
                      </span>
                      <span
                        className={`inline-flex items-center gap-0.5 ${leak.ok ? 'text-[var(--success-text)]' : 'text-[var(--warning-text)]'}`}
                        data-testid="step-leak-glyph"
                        data-leak-ok={leak.ok}
                        role="img"
                        aria-label={leak.ok ? 'Leak-safe' : 'Leak risk'}
                        title={leak.label}
                      >
                        {leak.ok ? (
                          <CheckCircle className="w-3 h-3" aria-hidden="true" />
                        ) : (
                          <AlertCircle className="w-3 h-3" aria-hidden="true" />
                        )}
                      </span>
                    </div>

                    {/* QW1: un-gated leak-safety. For leak-sensitive steps the
                        Columns selector + leak tooltip stay reachable without the
                        gear so the target-leak / wrong-for-intent choice is visible
                        and fixable. Suppressed while the step is SELECTED — the
                        Inspector's Columns group owns the single live selector then,
                        so there is exactly one live selector per step. */}
                    {stepDef && isLeakSensitiveStep(stepDef) && !isSelected && (
                      <div
                        className={`mt-2 ${!step.enabled ? 'opacity-40 pointer-events-none' : ''}`}
                        data-testid="step-inline-columns"
                        // The selector is its own interactive control — keep its
                        // clicks from bubbling up to the card-select handler.
                        onClick={(e) => e.stopPropagation()}
                      >
                        <StepColumnSelector
                          stepType={step.type}
                          columns={step.columns}
                          availableColumns={availableColumns}
                          inline
                          onColumnsChange={(columns) => updateStep(step.id, { columns })}
                        />
                      </div>
                    )}
                  </div>

                  <div className="ml-auto flex shrink-0 items-center gap-1">
                    <Switch
                      checked={step.enabled}
                      onChange={(checked) => toggleStep(step.id, checked)}
                      size="sm"
                    />
                    <button
                      type="button"
                      onClick={() => onSelectStep(isSelected ? null : step.id)}
                      className={`shell-hit inline-flex items-center justify-center p-1.5 rounded transition-colors duration-[var(--motion-fast)] ease-[var(--ease-standard)] ${isSelected ? 'bg-[color-mix(in_srgb,var(--primary)_20%,transparent)] text-[var(--accent-text)]' : 'hover:bg-[var(--bg-hover)]'}`}
                      aria-label={`${isSelected ? 'Close' : 'Open'} settings for ${step.name}`}
                      aria-expanded={isSelected}
                    >
                      <Settings className="w-4 h-4" />
                    </button>
                    <button
                      type="button"
                      onClick={() => {
                        // H-P1-23: one tap stays one tap; Undo puts the steps back.
                        const snapshot = steps;
                        const recipeId = selectedRecipeId;
                        removeStep(step.id);
                        if (recipeId) {
                          toastWithUndo(`Removed ${step.name}`, () =>
                            workflowStore.getState().updateRecipe(recipeId, { steps: snapshot }),
                          );
                        }
                      }}
                      className="shell-hit inline-flex items-center justify-center p-1.5 rounded hover:bg-[color-mix(in_srgb,var(--destructive)_20%,transparent)] text-[var(--text-muted)] hover:text-[var(--destructive-text)] transition-colors duration-[var(--motion-fast)] ease-[var(--ease-standard)]"
                      aria-label={`Remove ${step.name} step`}
                    >
                      <Trash2 className="w-4 h-4" />
                    </button>
                  </div>
                </div>
              );
            })}
          </div>
        )}
      </CardContent>

        {/* Quick Docs Modal — opened by the BookOpen trigger on each card. */}
        {quickDocs && (
          <QuickDocsModal
            type={quickDocs.type}
            itemType={quickDocs.itemType}
            isOpen={true}
            onClose={() => setQuickDocs(null)}
          />
        )}
      </Card>
    </div>
  );
}
