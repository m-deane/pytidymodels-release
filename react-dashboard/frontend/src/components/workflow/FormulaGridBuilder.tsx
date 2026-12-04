/**
 * FormulaGridBuilder
 * Main container for Mode B (Formula Grid Builder) in the Workflow Setup Wizard.
 *
 * Users define "position slots" — each slot holds one or more alternative variable groups.
 * The builder generates the Cartesian product of all slot options, producing a formula grid
 * that is applied to the workflow store as a WorkflowSet in 'cross' mode.
 *
 * Exports SlotGroup and PositionSlot so child components can import them.
 */

import { useEffect, useMemo, useState } from 'react';
import { Plus, Grid3x3, AlertTriangle, ListChecks } from 'lucide-react';
import { generateFormulas } from '../../api/formula';
import { genId } from '../../utils/genId';
import { SlotEditor } from './SlotEditor';
import { FormulaGridPreview } from './FormulaGridPreview';
import { evaluateGridSizeGuard } from './recipeGridExpand';
import { useWorkflowStore } from '../../store/workflowStore';
import { useNavigationStore } from '../../store/navigationStore';
import {
  deleteVariableShortlist,
  getSavedVariableShortlists,
  getVariableShortlistById,
  type SavedVariableShortlistTemplate,
} from '../../features/workflow/templateStore';
import {
  assessShortlistCompatibility,
  formatShortlistLabel,
  groupShortlistFamilies,
  hydrateSlotsFromShortlist,
  type ShortlistSlotMode,
} from '../../features/workflow/variableShortlist';

// ============================================================
// Exported types (used by SlotEditor and FormulaGridPreview)
// ============================================================

export interface SlotGroup {
  id: string;
  variables: string[];
}

export interface PositionSlot {
  id: string;
  label: string;
  groups: SlotGroup[];
  includeNone: boolean;
}

// ============================================================
// Props
// ============================================================

interface FormulaGridBuilderProps {
  availableColumns: string[];
  targetColumn: string | null;
  onApply: () => void;
}

// ============================================================
// Helper — compute formula count from current slot state
// ============================================================

function computeFormulaCount(slots: PositionSlot[]): number {
  return slots.reduce((product, slot) => {
    const nonEmptyGroups = slot.groups.filter((g) => g.variables.length > 0).length;
    const options = nonEmptyGroups + (slot.includeNone ? 1 : 0);
    // Only multiply if this slot contributes at least one option
    return options > 0 ? product * options : product;
  }, 1);
}

// ============================================================
// Component
// ============================================================

function defaultEmptySlots(): PositionSlot[] {
  return [
    {
      id: genId(),
      label: 'Slot 1',
      groups: [{ id: genId(), variables: [] }],
      includeNone: false,
    },
    {
      id: genId(),
      label: 'Slot 2',
      groups: [{ id: genId(), variables: [] }],
      includeNone: true,
    },
  ];
}

function pendingShortlistHydration(): {
  slots: PositionSlot[];
  alwaysOn: string[];
  shortlistId: string;
  note: string | null;
} | null {
  const id = useNavigationStore.getState().pendingShortlistId;
  if (!id) return null;
  const shortlist = getVariableShortlistById(id);
  if (!shortlist) return null;
  const hydrated = hydrateSlotsFromShortlist(shortlist.variables, 'optional-slots');
  return {
    slots: hydrated.slots,
    alwaysOn: hydrated.alwaysOn,
    shortlistId: shortlist.id,
    note: hydrated.note,
  };
}

export function FormulaGridBuilder({
  availableColumns,
  targetColumn,
  onApply,
}: FormulaGridBuilderProps) {
  // ---- State ----
  const [slots, setSlots] = useState<PositionSlot[]>(
    () => pendingShortlistHydration()?.slots ?? defaultEmptySlots(),
  );

  const [alwaysOn, setAlwaysOn] = useState<string[]>(
    () => pendingShortlistHydration()?.alwaysOn ?? [],
  );
  const [generatedFormulas, setGeneratedFormulas] = useState<string[]>([]);
  const [step, setStep] = useState<'build' | 'preview'>('build');
  const [isGenerating, setIsGenerating] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [gridSizeAcknowledged, setGridSizeAcknowledged] = useState(false);

  const [shortlists, setShortlists] = useState<SavedVariableShortlistTemplate[]>(() =>
    getSavedVariableShortlists(),
  );
  const [selectedShortlistId, setSelectedShortlistId] = useState<string>(
    () => pendingShortlistHydration()?.shortlistId ?? '',
  );
  const [shortlistMode, setShortlistMode] = useState<ShortlistSlotMode>('optional-slots');
  const [shortlistNote, setShortlistNote] = useState<string | null>(
    () => pendingShortlistHydration()?.note ?? null,
  );

  const pendingShortlistId = useNavigationStore((s) => s.pendingShortlistId);
  const clearPendingShortlist = useNavigationStore((s) => s.clearPendingShortlist);

  function applyShortlistToSlots(
    shortlist: SavedVariableShortlistTemplate,
    mode: ShortlistSlotMode,
  ) {
    const hydrated = hydrateSlotsFromShortlist(shortlist.variables, mode);
    setSlots(hydrated.slots);
    setAlwaysOn(hydrated.alwaysOn);
    setShortlistNote(hydrated.note);
    setSelectedShortlistId(shortlist.id);
    setShortlistMode(mode);
    useWorkflowStore.getState().setActiveShortlistId(shortlist.id);
  }

  useEffect(() => {
    if (!pendingShortlistId) return;
    const shortlist = getVariableShortlistById(pendingShortlistId);
    setShortlists(getSavedVariableShortlists());
    if (shortlist) {
      applyShortlistToSlots(shortlist, 'optional-slots');
    }
    clearPendingShortlist();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [pendingShortlistId, clearPendingShortlist]);

  // F-07: inline outcome picker so the grid builder runs end-to-end without
  // leaving for the Data route. dtypes are already in the store.
  const { getAvailableColumns, setColumnRole, models, lastBakeColumns, dataConfig } =
    useWorkflowStore();
  const numericOutcomeOptions = getAvailableColumns().filter(
    (c) => c.dtype !== 'datetime64[ns]' && c.dtype !== 'object' && c.dtype !== 'category'
  );

  // ---- Computed ----

  const formulaCount = computeFormulaCount(slots);
  const loadedShortlist = selectedShortlistId
    ? shortlists.find((s) => s.id === selectedShortlistId) ?? getVariableShortlistById(selectedShortlistId)
    : null;
  const knownColumns = [...availableColumns, ...(lastBakeColumns?.newColumns ?? [])];
  const shortlistCompat = loadedShortlist
    ? assessShortlistCompatibility(loadedShortlist, {
        outcome: targetColumn,
        knownColumns,
        fileId: dataConfig.selectedFileId,
      })
    : null;

  // Large-grid guardrail: same warn + require-acknowledgement pattern as
  // RecipeGridBuilder -- a positional cross-product can explode just as
  // silently here (each slot's extra group multiplies formulaCount, and every
  // formula then fans out across the selected models). Previously this
  // builder had NO guard at all: handleGenerateFormulas posted straight to
  // the backend with no client-side size check or warning of any kind.
  const sizeGuard = useMemo(
    () => evaluateGridSizeGuard(formulaCount, models.length, 'formulas'),
    [formulaCount, models.length],
  );
  const needsSizeAck = sizeGuard.exceedsThreshold && !gridSizeAcknowledged;
  // The hard cap is NOT acknowledgement-gated -- no checkbox can override it;
  // the grid must actually be reduced (see RECIPE_GRID_HARD_CAP).
  const blockedByHardCap = sizeGuard.exceedsHardCap;

  // Editing the grid below the threshold invalidates a stale ack, so a later
  // re-expansion re-prompts.
  useEffect(() => {
    if (!sizeGuard.exceedsThreshold) setGridSizeAcknowledged(false);
  }, [sizeGuard.exceedsThreshold]);

  // Generate is possible if: we have a target column, and at least one slot has a non-empty group
  const canGenerate =
    targetColumn !== null &&
    slots.some((slot) => slot.groups.some((g) => g.variables.length > 0));

  // ---- Slot management ----

  function addSlot() {
    if (slots.length >= 6) return;
    const newSlot: PositionSlot = {
      id: genId(),
      label: `Slot ${slots.length + 1}`,
      groups: [{ id: genId(), variables: [] }],
      includeNone: true,
    };
    setSlots((prev) => [...prev, newSlot]);
  }

  function updateSlot(id: string, updated: PositionSlot) {
    setSlots((prev) => prev.map((s) => (s.id === id ? updated : s)));
  }

  function removeSlot(id: string) {
    if (slots.length <= 1) return;
    setSlots((prev) => prev.filter((s) => s.id !== id));
  }

  // ---- Always-on column toggle ----

  function toggleAlwaysOn(col: string) {
    setAlwaysOn((prev) =>
      prev.includes(col) ? prev.filter((c) => c !== col) : [...prev, col]
    );
  }

  // ---- API call ----

  async function handleGenerateFormulas() {
    if (!targetColumn) return;
    if (blockedByHardCap) return;
    if (needsSizeAck) return; // gated until acknowledged via the warning panel
    setIsGenerating(true);
    setError(null);

    try {
      // Build predictor_positions: position index (1-based) → array of group strings
      const predictor_positions: Record<number, string[]> = {};

      slots.forEach((slot, i) => {
        const groupStrings = slot.groups
          .filter((g) => g.variables.length > 0)
          .map((g) => g.variables.join(' + '));

        if (slot.includeNone) {
          groupStrings.push(''); // empty string = omit this position in some combinations
        }

        if (groupStrings.length > 0) {
          predictor_positions[i + 1] = groupStrings;
        }
      });

      const result = await generateFormulas({
        outcome: targetColumn,
        predictors: alwaysOn,
        mode: 'positional',
        predictor_positions,
      });

      setGeneratedFormulas(result.formulas);
      setStep('preview');
    } catch (err) {
      const message = err instanceof Error ? err.message : 'Failed to generate formulas';
      setError(message);
    } finally {
      setIsGenerating(false);
    }
  }

  // ---- Render: Preview step ----

  if (step === 'preview') {
    return (
      <FormulaGridPreview
        formulas={generatedFormulas}
        target={targetColumn ?? ''}
        onBack={() => setStep('build')}
        onApply={onApply}
      />
    );
  }

  // ---- Render: Build step ----

  return (
    <div className="flex flex-col h-full space-y-4 overflow-hidden">
      {/* ---- Header ---- */}
      <div className="flex items-center justify-between flex-shrink-0">
        <div className="flex items-center gap-2.5">
          <div className="w-8 h-8 rounded-lg bg-[var(--surface-2)] flex items-center justify-center flex-shrink-0">
            <Grid3x3 className="w-4 h-4 text-[var(--on-surface-muted)]" />
          </div>
          <div>
            <h4 className="text-sm font-semibold text-[var(--on-surface)]">
              Formula Grid Builder
            </h4>
            <p className="text-xs text-[var(--on-surface-muted)]">
              Define variable slots to generate formula combinations
            </p>
          </div>
        </div>

        {/* Formula count badge */}
        <span
          className="
            inline-flex items-center px-2.5 py-1 rounded-full text-xs font-semibold tabular-nums
            bg-[var(--surface-2)] text-[var(--on-surface)]
            border border-[var(--border)]
          "
        >
          Will generate {formulaCount} formula{formulaCount !== 1 ? 's' : ''}
        </span>
      </div>

      {/* ---- Inline target picker (F-07) ---- */}
      {!targetColumn && (
        <div className="flex-shrink-0">
          <label
            htmlFor="grid-outcome"
            className="block text-xs font-semibold text-[var(--on-surface-muted)] mb-1.5"
          >
            Target (outcome) column
            <span className="text-[var(--destructive-text)] ml-1">*</span>
          </label>
          <select
            id="grid-outcome"
            value=""
            onChange={(e) => {
              if (e.target.value) setColumnRole(e.target.value, 'outcome');
            }}
            className="
              w-full rounded-lg border border-[var(--border)]
              bg-[var(--surface)] text-[var(--on-surface)]
              px-3 py-2 text-sm
              focus:outline-none focus:ring-2 focus:ring-[var(--primary)] focus:border-[var(--primary)]
              transition-colors
            "
            aria-label="Select target (outcome) column"
          >
            <option value="">Select a target column…</option>
            {numericOutcomeOptions.map((c) => (
              <option key={c.name} value={c.name}>
                {c.name} ({c.dtype})
              </option>
            ))}
          </select>
          <p className="mt-1.5 flex items-center gap-1.5 text-xs text-[var(--on-surface-muted)]">
            <AlertTriangle className="w-3.5 h-3.5 flex-shrink-0" />
            Assign the column to predict — you can change it later on the Data route.
          </p>
        </div>
      )}

      {/* ---- Scrollable body ---- */}
      <div className="flex-1 overflow-y-auto space-y-4 min-h-0">
        {/* Saved variable shortlists (screening → Formula Grid) */}
        <div data-testid="formula-grid-shortlist-loader">
          <div className="mb-1.5 flex items-center gap-1.5">
            <ListChecks className="w-3.5 h-3.5 text-[var(--on-surface-muted)]" />
            <h5 className="text-xs font-semibold text-[var(--on-surface-muted)]">
              Variable shortlist
            </h5>
          </div>
          <p className="text-xs text-[var(--on-surface-muted)] mb-2">
            Load a shortlist saved in Recipe, then expand it into formula
            combinations. Each saved version is a screening stage.
          </p>
          {shortlists.length === 0 ? (
            <p className="text-xs text-[var(--muted)] italic">
              No saved shortlists yet. Save one in the Variable shortlist panel
              in Recipe.
            </p>
          ) : (
            <div className="space-y-2 border border-[var(--border)] rounded-lg p-2 bg-[var(--surface-2)]">
              <label className="block text-xs text-[var(--on-surface-muted)]">
                Saved shortlist
                <select
                  data-testid="formula-grid-shortlist-select"
                  value={selectedShortlistId}
                  onChange={(e) => setSelectedShortlistId(e.target.value)}
                  className="
                    mt-1 w-full rounded-lg border border-[var(--border)]
                    bg-[var(--surface)] text-[var(--on-surface)]
                    px-2 py-1.5 text-xs
                    focus:outline-none focus:ring-2 focus:ring-[var(--primary)]
                  "
                >
                  <option value="">Select a shortlist…</option>
                  {groupShortlistFamilies(shortlists).map((family) => (
                    <optgroup key={family.familyId} label={family.name}>
                      {family.versions.map((s) => (
                        <option key={s.id} value={s.id}>
                          {formatShortlistLabel(s)}
                        </option>
                      ))}
                    </optgroup>
                  ))}
                </select>
              </label>
              <fieldset className="space-y-1">
                <legend className="text-xs font-medium text-[var(--on-surface-muted)]">
                  Expand as
                </legend>
                {(
                  [
                    {
                      value: 'optional-slots' as const,
                      label: 'Each optional (all combinations)',
                    },
                    {
                      value: 'all-together' as const,
                      label: 'All together (one formula)',
                    },
                    {
                      value: 'alternatives' as const,
                      label: 'One at a time (n formulas)',
                    },
                  ] as const
                ).map((opt) => (
                  <label key={opt.value} className="flex items-center gap-1.5 text-xs text-[var(--on-surface)] cursor-pointer">
                    <input
                      type="radio"
                      name="shortlist-mode"
                      value={opt.value}
                      checked={shortlistMode === opt.value}
                      onChange={() => setShortlistMode(opt.value)}
                      className="accent-[var(--primary)]"
                    />
                    {opt.label}
                  </label>
                ))}
              </fieldset>
              <div className="flex items-center gap-2">
                <button
                  type="button"
                  data-testid="formula-grid-load-shortlist"
                  disabled={!selectedShortlistId}
                  onClick={() => {
                    const sl = shortlists.find((s) => s.id === selectedShortlistId);
                    if (sl) applyShortlistToSlots(sl, shortlistMode);
                  }}
                  className="
                    px-3 py-1.5 text-xs font-semibold rounded-lg
                    bg-[var(--primary)] text-[var(--on-primary)]
                    disabled:bg-[var(--surface)] disabled:text-[var(--muted)]
                    disabled:cursor-not-allowed
                  "
                >
                  Load into slots
                </button>
                <button
                  type="button"
                  data-testid="formula-grid-delete-shortlist"
                  disabled={!selectedShortlistId}
                  onClick={() => {
                    if (!selectedShortlistId) return;
                    deleteVariableShortlist(selectedShortlistId);
                    setShortlists(getSavedVariableShortlists());
                    setSelectedShortlistId('');
                    setShortlistNote(null);
                    const active = useWorkflowStore.getState().activeShortlistId;
                    if (active === selectedShortlistId) {
                      useWorkflowStore.getState().setActiveShortlistId(null);
                    }
                  }}
                  className="
                    px-3 py-1.5 text-xs font-medium rounded-lg
                    text-[var(--on-surface-muted)]
                    hover:text-[var(--destructive-text)]
                    disabled:opacity-40 disabled:cursor-not-allowed
                  "
                >
                  Delete
                </button>
              </div>
            </div>
          )}
          {shortlistNote && (
            <p
              data-testid="formula-grid-shortlist-note"
              className="mt-1.5 text-xs text-[var(--accent-text)]"
            >
              {shortlistNote}
            </p>
          )}
          {shortlistCompat &&
            (shortlistCompat.outcomeMismatch ||
              shortlistCompat.fileMismatch ||
              shortlistCompat.unknownVariables.length > 0) && (
              <div
                data-testid="formula-grid-shortlist-mismatch"
                role="status"
                className="mt-1.5 rounded-md border border-[var(--warning)] bg-[color-mix(in_srgb,var(--warning)_12%,transparent)] px-2 py-1.5 text-xs text-[var(--warning-text)] space-y-0.5"
              >
                {shortlistCompat.outcomeMismatch && (
                  <p>
                    Shortlist outcome is <span className="font-mono">{loadedShortlist?.outcome}</span>
                    {targetColumn ? (
                      <>
                        , current is <span className="font-mono">{targetColumn}</span>
                      </>
                    ) : null}
                    .
                  </p>
                )}
                {shortlistCompat.fileMismatch && (
                  <p>This shortlist was saved against a different uploaded file.</p>
                )}
                {shortlistCompat.unknownVariables.length > 0 && (
                  <p>
                    Not in the current columns:{' '}
                    <span className="font-mono">{shortlistCompat.unknownVariables.join(', ')}</span>
                    . Engineered names still work if the recipe creates them at fit time.
                  </p>
                )}
              </div>
            )}
        </div>

        {/* Always-on predictors */}
        <div>
          <div className="mb-1.5">
            <h5 className="text-xs font-semibold text-[var(--on-surface-muted)]">
              Always-on predictors
            </h5>
            <p className="text-xs text-[var(--on-surface-muted)]">
              Included in every formula (independent of slots)
            </p>
          </div>

          {availableColumns.length === 0 ? (
            <p className="text-xs text-[var(--muted)] italic">No columns available</p>
          ) : (
            <div className="max-h-32 overflow-y-auto border border-[var(--border)] rounded-lg p-2 bg-[var(--surface-2)]">
              {availableColumns.map((col) => (
                <label
                  key={col}
                  className="
                    flex items-center gap-1.5 py-0.5 px-1 rounded cursor-pointer
                    hover:bg-[var(--state-hover)] transition-colors
                  "
                >
                  <input
                    type="checkbox"
                    checked={alwaysOn.includes(col)}
                    onChange={() => toggleAlwaysOn(col)}
                    className="w-3 h-3 rounded accent-[var(--primary)] flex-shrink-0"
                  />
                  <span className="font-mono text-xs text-[var(--on-surface-muted)]">{col}</span>
                </label>
              ))}
            </div>
          )}

          {alwaysOn.length > 0 && (
            <p className="text-xs text-[var(--accent-text)] mt-1 tabular-nums">
              {alwaysOn.length} column{alwaysOn.length !== 1 ? 's' : ''} always included:{' '}
              <span className="font-mono">{alwaysOn.join(', ')}</span>
            </p>
          )}
        </div>

        {/* ---- Slots ---- */}
        <div className="space-y-3">
          <h5 className="text-xs font-semibold text-[var(--on-surface-muted)]">
            Position Slots
          </h5>

          {slots.map((slot, idx) => (
            <SlotEditor
              key={slot.id}
              slot={slot}
              slotIndex={idx}
              availableColumns={availableColumns.filter((c) => !alwaysOn.includes(c))}
              onChange={(updated) => updateSlot(slot.id, updated)}
              onDelete={() => removeSlot(slot.id)}
              canDelete={slots.length > 1}
            />
          ))}

          {/* Add slot button */}
          <button
            onClick={addSlot}
            disabled={slots.length >= 6}
            className="
              flex items-center gap-2 w-full px-3 py-2 rounded-lg text-sm
              border-2 border-dashed border-[var(--border)]
              text-[var(--on-surface-muted)]
              hover:border-[var(--border-strong)] hover:bg-[var(--state-hover)]
              disabled:opacity-40 disabled:cursor-not-allowed
              transition-colors
            "
          >
            <Plus className="w-4 h-4" />
            Add Slot
            {slots.length >= 6 && (
              <span className="ml-auto text-xs text-[var(--muted)]">
                (max 6 slots)
              </span>
            )}
          </button>
        </div>
      </div>

      {/* ---- Error ---- */}
      {error && (
        <div className="flex items-start gap-2 p-3 rounded-lg bg-[var(--surface)] border border-[var(--destructive)] flex-shrink-0">
          <AlertTriangle className="w-4 h-4 text-[var(--destructive)] flex-shrink-0 mt-0.5" />
          <p className="text-xs text-[var(--destructive-text)]">{error}</p>
        </div>
      )}

      {/* ---- Footer: Generate button ---- */}
      <div className="pt-3 border-t border-[var(--border)] flex-shrink-0 space-y-2">
        {/* Hard cap: a genuine block, no checkbox can override it. */}
        {blockedByHardCap && (
          <div
            data-testid="formula-grid-hard-cap"
            role="alert"
            className="
              rounded-lg border border-[var(--destructive)]
              bg-[var(--surface-2)] px-3 py-2.5 text-xs text-[var(--on-surface)]
            "
          >
            <div className="flex items-start gap-2">
              <AlertTriangle className="w-4 h-4 flex-shrink-0 text-[var(--destructive)] mt-0.5" />
              <div className="space-y-1.5">
                <p className="font-semibold text-[var(--destructive-text)]">
                  Grid too large to generate.
                </p>
                <ul className="list-disc list-inside text-[var(--on-surface-muted)] space-y-0.5">
                  {sizeGuard.reasons.map((reason) => (
                    <li key={reason}>{reason}</li>
                  ))}
                </ul>
              </div>
            </div>
          </div>
        )}

        {/* Large-grid guardrail: warn + require explicit acknowledgement. */}
        {sizeGuard.exceedsThreshold && !blockedByHardCap && (
          <div
            data-testid="formula-grid-size-warning"
            role="alert"
            className="
              rounded-lg border border-[var(--warning-border,var(--border))]
              bg-[var(--warning-surface,var(--surface-2))] px-3 py-2.5 text-xs
              text-[var(--on-surface)]
            "
          >
            <div className="flex items-start gap-2">
              <AlertTriangle className="w-4 h-4 flex-shrink-0 text-[var(--destructive)] mt-0.5" />
              <div className="space-y-1.5">
                <p className="font-semibold">Large grid — this could take a while.</p>
                <ul className="list-disc list-inside text-[var(--on-surface-muted)] space-y-0.5">
                  {sizeGuard.reasons.map((reason) => (
                    <li key={reason}>{reason}</li>
                  ))}
                </ul>
                <label className="mt-1 flex items-center gap-2 text-[var(--on-surface)] cursor-pointer">
                  <input
                    type="checkbox"
                    data-testid="formula-grid-size-ack"
                    checked={gridSizeAcknowledged}
                    onChange={(e) => setGridSizeAcknowledged(e.target.checked)}
                    className="rounded border-[var(--border)]"
                  />
                  I understand this launches a large run — continue anyway.
                </label>
              </div>
            </div>
          </div>
        )}

        <button
          onClick={handleGenerateFormulas}
          disabled={!canGenerate || isGenerating || needsSizeAck || blockedByHardCap}
          data-testid="formula-grid-generate"
          className="
            w-full px-4 py-2.5 text-sm font-semibold rounded-lg
            bg-[var(--primary)] hover:bg-[var(--primary-hover)] disabled:bg-[var(--surface-2)]
            text-[var(--on-primary)] disabled:text-[var(--muted)]
            transition-colors disabled:cursor-not-allowed
            flex items-center justify-center gap-2
          "
        >
          {isGenerating ? (
            <>
              <span className="w-4 h-4 border-2 border-[var(--on-primary)]/30 border-t-[var(--on-primary)] rounded-full animate-spin" />
              Generating…
            </>
          ) : (
            <>
              Generate Preview →
            </>
          )}
        </button>

        {!canGenerate && !isGenerating ? (
          <p className="text-center text-xs text-[var(--muted)] mt-1.5">
            {!targetColumn
              ? 'Assign a target column first'
              : 'Add at least one variable to a slot group'}
          </p>
        ) : (
          needsSizeAck &&
          !isGenerating && (
            <p className="text-center text-xs text-[var(--muted)] mt-1.5">
              Acknowledge the large-grid warning above to continue.
            </p>
          )
        )}
      </div>
    </div>
  );
}
