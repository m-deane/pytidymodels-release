/**
 * VariableShortlistPanel — edit, version, and track predictor shortlists
 * inside the workflow builder (Recipe section).
 *
 * This panel is where shortlists live: add/remove variables by hand,
 * snapshot a new version for each stage
 * (initial screen → VIF → robustness), and load the active snapshot into
 * Formula Grid.
 */
import { useEffect, useMemo, useState } from 'react';
import { ChevronDown, ChevronUp, ListChecks, Plus, Save, Trash2 } from 'lucide-react';
import { Button } from '../../components/ui/Button';
import { toast } from '../../components/ui/toastStore';
import { useNavigationStore } from '../../store/navigationStore';
import { useWorkflowStore } from '../../store/workflowStore';
import { bakeRecipe, bakeCreatedColumns } from './recipe/recipeBake';
import {
  deleteVariableShortlist,
  deleteVariableShortlistFamily,
  getSavedVariableShortlists,
  getVariableShortlistById,
  saveNextShortlistVersion,
  saveVariableShortlist,
  updateVariableShortlist,
  type SavedVariableShortlistTemplate,
} from './templateStore';
import {
  assessShortlistCompatibility,
  collectShortlistCandidates,
  diffShortlistVariables,
  formatShortlistLabel,
  groupShortlistFamilies,
  sanitizeShortlistVariables,
} from './variableShortlist';

export interface VariableShortlistPanelProps {
  onOpenFormulaGrid?: () => void;
}

function predictorCandidates(): { available: string[]; recipeCreated: string[] } {
  const { getAvailableColumns, dataConfig, lastBakeColumns } = useWorkflowStore.getState();
  return collectShortlistCandidates({
    fileColumns: getAvailableColumns(),
    rolePredictors: dataConfig.columnRoles
      .filter((r) => r.role === 'predictor')
      .map((r) => r.column),
    outcome: dataConfig.outcomeColumn,
    dateColumn: dataConfig.dateColumn,
    groupColumn: dataConfig.groupColumn,
    bakeNewColumns: lastBakeColumns?.newColumns,
  });
}

export function VariableShortlistPanel({ onOpenFormulaGrid }: VariableShortlistPanelProps) {
  const outcome = useWorkflowStore((s) => s.dataConfig.outcomeColumn) ?? 'outcome';
  const fileId = useWorkflowStore((s) => s.dataConfig.selectedFileId);
  const activeShortlistId = useWorkflowStore((s) => s.activeShortlistId);
  const setActiveShortlistId = useWorkflowStore((s) => s.setActiveShortlistId);
  const lastBakeColumns = useWorkflowStore((s) => s.lastBakeColumns);
  const recipes = useWorkflowStore((s) => s.recipes);
  useWorkflowStore((s) => s.dataConfig.columnRoles.length);

  const [shortlists, setShortlists] = useState<SavedVariableShortlistTemplate[]>(() =>
    getSavedVariableShortlists(),
  );
  const families = useMemo(() => groupShortlistFamilies(shortlists), [shortlists]);

  const [draftName, setDraftName] = useState('Screening shortlist');
  const [draftStage, setDraftStage] = useState('');
  const [draftNotes, setDraftNotes] = useState('');
  const [draftVars, setDraftVars] = useState<string[]>([]);
  const [customVar, setCustomVar] = useState('');
  const [editingId, setEditingId] = useState<string | null>(activeShortlistId);
  const [bakeLoading, setBakeLoading] = useState(false);
  // Ledger redesign: the panel is collapsed to its one-line header by default;
  // every control lives behind the Show ▾ / Hide ▴ disclosure.
  const [expanded, setExpanded] = useState(false);

  function refresh() {
    setShortlists(getSavedVariableShortlists());
  }

  function loadIntoDraft(shortlist: SavedVariableShortlistTemplate | null) {
    if (!shortlist) {
      setEditingId(null);
      setDraftName('Screening shortlist');
      setDraftStage('');
      setDraftNotes('');
      setDraftVars([]);
      return;
    }
    setEditingId(shortlist.id);
    setDraftName(shortlist.name);
    setDraftStage(shortlist.stage ?? '');
    setDraftNotes(shortlist.notes ?? '');
    setDraftVars([...shortlist.variables]);
  }

  useEffect(() => {
    if (!activeShortlistId) return;
    const current = getVariableShortlistById(activeShortlistId);
    if (current) loadIntoDraft(current);
    // Only hydrate from the tracked id when it changes (user edits stay local).
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [activeShortlistId]);

  const { available: availableCandidates, recipeCreated } = predictorCandidates();
  const candidateSet = new Set([...availableCandidates, ...recipeCreated]);
  const extraSelected = draftVars.filter((v) => !candidateSet.has(v));
  const picker = [...availableCandidates, ...recipeCreated, ...extraSelected];
  const recipeCreatedSet = new Set(recipeCreated);
  const current = editingId ? shortlists.find((s) => s.id === editingId) ?? null : null;
  const family = current
    ? families.find((f) => f.familyId === current.familyId)
    : null;
  const compatibility = current
    ? assessShortlistCompatibility(current, {
        outcome,
        knownColumns: [...availableCandidates, ...recipeCreated],
        fileId,
      })
    : null;
  const vsCurrent = current
    ? diffShortlistVariables(current.variables, draftVars)
    : { added: draftVars, removed: [] as string[] };
  const dirty =
    !current ||
    draftName.trim() !== current.name ||
    (draftStage.trim() || '') !== (current.stage ?? '') ||
    (draftNotes.trim() || '') !== (current.notes ?? '') ||
    vsCurrent.added.length > 0 ||
    vsCurrent.removed.length > 0;

  function toggleVar(name: string) {
    setDraftVars((prev) =>
      prev.includes(name) ? prev.filter((v) => v !== name) : [...prev, name],
    );
  }

  function addCustom() {
    const next = sanitizeShortlistVariables([customVar]);
    if (next.length === 0) return;
    setDraftVars((prev) => sanitizeShortlistVariables([...prev, ...next]));
    setCustomVar('');
  }

  async function handleDiscoverBakeColumns() {
    const recipe = recipes.find((r) => r.steps.length > 0) ?? recipes[0];
    if (!recipe || !fileId) {
      toast.error('Upload data and add recipe steps before discovering baked columns.');
      return;
    }
    setBakeLoading(true);
    try {
      const result = await bakeRecipe({
        fileId,
        formula: recipe.formula,
        steps: recipe.steps,
        maxRows: 20,
      });
      if (result.status === 'not-deployed') {
        toast.info('Bake preview is not available on this backend.');
        return;
      }
      if (result.status === 'error') {
        toast.error(result.message);
        return;
      }
      const created = bakeCreatedColumns(result.data);
      useWorkflowStore.getState().setLastBakeColumns({
        recipeId: recipe.id,
        recipeName: recipe.name,
        columns: result.data.columns,
        newColumns: created,
        bakedAt: new Date().toISOString(),
        fileId,
      });
      toast.success(
        created.length > 0
          ? `Found ${created.length} recipe-created column${created.length === 1 ? '' : 's'}.`
          : 'Bake finished — no new columns beyond the original inputs.',
      );
    } finally {
      setBakeLoading(false);
    }
  }

  function handleNew() {
    loadIntoDraft(null);
    setActiveShortlistId(null);
  }

  function handleSaveNew() {
    const vars = sanitizeShortlistVariables(draftVars);
    if (vars.length === 0) {
      toast.error('Add at least one variable before saving.');
      return;
    }
    const saved = saveVariableShortlist(
      draftName.trim() || 'Screening shortlist',
      outcome,
      vars,
      fileId ? { fileId } : undefined,
      undefined,
      { stage: draftStage.trim() || undefined, notes: draftNotes.trim() || undefined },
    );
    refresh();
    setEditingId(saved.id);
    setActiveShortlistId(saved.id);
    toast.success(`Saved ${formatShortlistLabel(saved)}.`);
  }

  function handleSaveVersion() {
    if (!current) {
      handleSaveNew();
      return;
    }
    const vars = sanitizeShortlistVariables(draftVars);
    if (vars.length === 0) {
      toast.error('Add at least one variable before saving a version.');
      return;
    }
    const saved = saveNextShortlistVersion(current.id, {
      variables: vars,
      name: draftName.trim() || current.name,
      outcome,
      stage: draftStage.trim() || undefined,
      notes: draftNotes.trim() || undefined,
      source: fileId ? { ...current.source, fileId } : current.source,
    });
    if (!saved) {
      toast.error('Could not save a new version of this shortlist.');
      return;
    }
    refresh();
    setEditingId(saved.id);
    setActiveShortlistId(saved.id);
    toast.success(`Saved ${formatShortlistLabel(saved)}.`);
  }

  function handleUpdateThis() {
    if (!current) {
      handleSaveNew();
      return;
    }
    const vars = sanitizeShortlistVariables(draftVars);
    if (vars.length === 0) {
      toast.error('Add at least one variable before updating.');
      return;
    }
    updateVariableShortlist(current.id, {
      name: draftName.trim() || current.name,
      outcome,
      variables: vars,
      stage: draftStage.trim() || undefined,
      notes: draftNotes.trim() || undefined,
    });
    refresh();
    setActiveShortlistId(current.id);
    toast.success(`Updated ${formatShortlistLabel({ ...current, variables: vars, name: draftName.trim() || current.name, stage: draftStage.trim() })}.`);
  }

  function handleUseInFormulaGrid() {
    const vars = sanitizeShortlistVariables(draftVars);
    if (vars.length === 0) {
      toast.error('Add at least one variable to send to Formula Grid.');
      return;
    }
    let id = editingId;
    if (!id || dirty) {
      if (current) {
        const saved = saveNextShortlistVersion(current.id, {
          variables: vars,
          name: draftName.trim() || current.name,
          outcome,
          stage: draftStage.trim() || undefined,
          notes: draftNotes.trim() || undefined,
          source: fileId ? { ...current.source, fileId } : current.source,
        });
        if (!saved) return;
        id = saved.id;
      } else {
        const saved = saveVariableShortlist(
          draftName.trim() || 'Screening shortlist',
          outcome,
          vars,
          fileId ? { fileId } : undefined,
          undefined,
          { stage: draftStage.trim() || undefined, notes: draftNotes.trim() || undefined },
        );
        id = saved.id;
      }
      refresh();
      setEditingId(id);
    }
    setActiveShortlistId(id);
    useNavigationStore.getState().navigateToFormulaGridWithShortlist(id);
    onOpenFormulaGrid?.();
    toast.success('Loaded shortlist into Formula Grid as optional combinations.');
  }

  function handleSelectVersion(id: string) {
    const next = getVariableShortlistById(id);
    if (!next) return;
    loadIntoDraft(next);
    setActiveShortlistId(next.id);
  }

  return (
    <div
      data-testid="variable-shortlist-panel"
      className="mb-4 rounded-lg border border-[var(--border-primary)] bg-[var(--bg-tertiary)] p-3 space-y-3"
    >
      <div className="flex items-center justify-between gap-2">
        <div className="flex items-center gap-2 min-w-0">
          <ListChecks className="w-4 h-4 text-[var(--accent-text)] flex-shrink-0" />
          <div className="min-w-0">
            <h5 className="text-sm font-semibold text-[var(--text-primary)]">Variable shortlist</h5>
            {expanded && (
              <p className="text-xs text-[var(--text-muted)]">
                Track screening survivors here. Save a new version at each stage instead of overwriting.
              </p>
            )}
          </div>
        </div>
        <div className="flex items-center gap-2 min-w-0">
          {current ? (
            <span
              data-testid="variable-shortlist-active-badge"
              className="text-xs font-medium px-1.5 py-0.5 rounded bg-[var(--surface-2)] text-[var(--accent-text)] border border-[var(--border)] truncate max-w-[14rem]"
              title={formatShortlistLabel(current)}
            >
              Active · {formatShortlistLabel(current)}
            </span>
          ) : (
            <span className="num text-xs text-[var(--text-muted)] truncate">
              {shortlists.length === 0
                ? 'No shortlists yet'
                : `${shortlists.length} saved version${shortlists.length === 1 ? '' : 's'}`}
            </span>
          )}
          <button
            type="button"
            data-testid="variable-shortlist-toggle"
            onClick={() => setExpanded((v) => !v)}
            aria-expanded={expanded}
            aria-controls="variable-shortlist-body"
            className="inline-flex shrink-0 items-center gap-1 rounded px-2 py-1 text-xs font-medium text-[var(--accent-text)] hover:bg-[var(--bg-hover)] focus:outline-none focus-visible:ring-2 focus-visible:ring-[var(--ring)]"
          >
            {expanded ? 'Hide' : 'Show'}
            {expanded ? (
              <ChevronUp className="h-3.5 w-3.5" aria-hidden="true" />
            ) : (
              <ChevronDown className="h-3.5 w-3.5" aria-hidden="true" />
            )}
          </button>
        </div>
      </div>

      {expanded && (
      <div id="variable-shortlist-body" className="space-y-3">

      {families.length > 0 && (
        <div className="grid grid-cols-1 sm:grid-cols-2 gap-2">
          <label className="block text-xs text-[var(--text-muted)]">
            Shortlist
            <select
              data-testid="variable-shortlist-family"
              value={current?.familyId ?? ''}
              onChange={(e) => {
                const fam = families.find((f) => f.familyId === e.target.value);
                if (fam) handleSelectVersion(fam.latest.id);
              }}
              className="mt-1 w-full rounded-md border border-[var(--border-primary)] bg-[var(--bg-primary)] text-[var(--text-primary)] px-2 py-1.5 text-xs"
            >
              <option value="">New shortlist…</option>
              {families.map((f) => (
                <option key={f.familyId} value={f.familyId}>
                  {f.name} ({f.versions.length} version{f.versions.length === 1 ? '' : 's'})
                </option>
              ))}
            </select>
          </label>
          <label className="block text-xs text-[var(--text-muted)]">
            Version
            <select
              data-testid="variable-shortlist-version"
              value={current?.id ?? ''}
              disabled={!family}
              onChange={(e) => handleSelectVersion(e.target.value)}
              className="mt-1 w-full rounded-md border border-[var(--border-primary)] bg-[var(--bg-primary)] text-[var(--text-primary)] px-2 py-1.5 text-xs disabled:opacity-50"
            >
              {!family && <option value="">—</option>}
              {family?.versions.map((v) => (
                <option key={v.id} value={v.id}>
                  {formatShortlistLabel(v)}
                </option>
              ))}
            </select>
          </label>
        </div>
      )}

      <div className="grid grid-cols-1 sm:grid-cols-2 gap-2">
        <label className="block text-xs text-[var(--text-muted)]">
          Name
          <input
            data-testid="variable-shortlist-name"
            value={draftName}
            onChange={(e) => setDraftName(e.target.value)}
            className="mt-1 w-full rounded-md border border-[var(--border-primary)] bg-[var(--bg-primary)] text-[var(--text-primary)] px-2 py-1.5 text-xs"
          />
        </label>
        <label className="block text-xs text-[var(--text-muted)]">
          Stage
          <input
            data-testid="variable-shortlist-stage"
            value={draftStage}
            onChange={(e) => setDraftStage(e.target.value)}
            placeholder="e.g. after VIF, robustness vote"
            className="mt-1 w-full rounded-md border border-[var(--border-primary)] bg-[var(--bg-primary)] text-[var(--text-primary)] px-2 py-1.5 text-xs"
          />
        </label>
      </div>
      <label className="block text-xs text-[var(--text-muted)]">
        Notes
        <input
          data-testid="variable-shortlist-notes"
          value={draftNotes}
          onChange={(e) => setDraftNotes(e.target.value)}
          placeholder="Why this snapshot (optional)"
          className="mt-1 w-full rounded-md border border-[var(--border-primary)] bg-[var(--bg-primary)] text-[var(--text-primary)] px-2 py-1.5 text-xs"
        />
      </label>

      {compatibility &&
        (compatibility.outcomeMismatch ||
          compatibility.fileMismatch ||
          compatibility.unknownVariables.length > 0) && (
          <div
            data-testid="variable-shortlist-mismatch"
            role="status"
            className="rounded-md border border-[var(--warning)] bg-[color-mix(in_srgb,var(--warning)_12%,transparent)] px-2 py-1.5 text-xs text-[var(--text-secondary)] space-y-0.5"
          >
            {compatibility.outcomeMismatch && (
              <p>
                Saved for outcome <span className="font-mono">{current?.outcome}</span>, current is{' '}
                <span className="font-mono">{outcome}</span>.
              </p>
            )}
            {compatibility.fileMismatch && (
              <p>This shortlist was saved against a different uploaded file.</p>
            )}
            {compatibility.unknownVariables.length > 0 && (
              <p>
                Not in the current columns:{' '}
                <span className="font-mono">{compatibility.unknownVariables.join(', ')}</span>
              </p>
            )}
          </div>
        )}

      <div>
        <div className="flex items-center justify-between mb-1.5 gap-2">
          <p className="text-xs font-medium text-[var(--text-secondary)]">
            Variables
            <span className="ml-1 tabular-nums text-[var(--text-muted)]">({draftVars.length})</span>
          </p>
          <div className="flex items-center gap-2">
            <button
              type="button"
              data-testid="variable-shortlist-bake"
              disabled={bakeLoading || !fileId}
              onClick={() => void handleDiscoverBakeColumns()}
              className="text-xs text-[var(--accent-text)] hover:underline disabled:opacity-40 disabled:no-underline"
            >
              {bakeLoading
                ? 'Baking…'
                : lastBakeColumns
                  ? 'Refresh recipe columns'
                  : 'Discover recipe columns'}
            </button>
            {availableCandidates.length > 0 && (
              <button
                type="button"
                className="text-xs text-[var(--accent-text)] hover:underline"
                onClick={() =>
                  setDraftVars(
                    availableCandidates.every((c) => draftVars.includes(c))
                      ? []
                      : sanitizeShortlistVariables([...draftVars, ...availableCandidates]),
                  )
                }
              >
                {availableCandidates.every((c) => draftVars.includes(c))
                  ? 'Clear'
                  : 'Select available'}
              </button>
            )}
          </div>
        </div>
        {lastBakeColumns && lastBakeColumns.newColumns.length > 0 && (
          <p className="text-xs text-[var(--text-muted)] mb-1" data-testid="variable-shortlist-bake-hint">
            Recipe-created from last bake of {lastBakeColumns.recipeName}:{' '}
            {lastBakeColumns.newColumns.join(', ')}
          </p>
        )}
        {picker.length === 0 ? (
          <p className="text-xs text-[var(--text-muted)] italic">
            No predictor columns yet — upload data, bake the recipe, or type an engineered name below.
          </p>
        ) : (
          <div
            data-testid="variable-shortlist-picker"
            className="max-h-36 overflow-y-auto border border-[var(--border-primary)] rounded-md p-2 bg-[var(--bg-primary)] flex flex-wrap gap-1.5"
          >
            {picker.map((col) => {
              const checked = draftVars.includes(col);
              const fromRecipe = recipeCreatedSet.has(col);
              return (
                <label
                  key={col}
                  data-testid={fromRecipe ? 'variable-shortlist-recipe-col' : undefined}
                  className={`
                    inline-flex items-center gap-1 px-1.5 py-0.5 rounded text-xs cursor-pointer
                    ${checked
                      ? 'bg-[color-mix(in_srgb,var(--primary)_15%,transparent)] text-[var(--accent-text)]'
                      : 'text-[var(--text-secondary)] hover:bg-[var(--bg-hover)]'}
                  `}
                >
                  <input
                    type="checkbox"
                    checked={checked}
                    onChange={() => toggleVar(col)}
                    className="w-3 h-3 accent-[var(--primary)]"
                  />
                  <span className="font-mono">{col}</span>
                  {fromRecipe && (
                    <span className="text-xs uppercase tracking-wide text-[var(--accent-text)]">
                      recipe
                    </span>
                  )}
                </label>
              );
            })}
          </div>
        )}
        <div className="mt-1.5 flex gap-1.5">
          <input
            data-testid="variable-shortlist-custom"
            value={customVar}
            onChange={(e) => setCustomVar(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === 'Enter') {
                e.preventDefault();
                addCustom();
              }
            }}
            placeholder="Add engineered column (e.g. sales_lag_1)"
            className="flex-1 rounded-md border border-[var(--border-primary)] bg-[var(--bg-primary)] text-[var(--text-primary)] px-2 py-1 text-xs"
          />
          <Button
            type="button"
            variant="outline"
            size="sm"
            onClick={addCustom}
            data-testid="variable-shortlist-add-custom"
            leftIcon={<Plus className="w-3.5 h-3.5" />}
          >
            Add
          </Button>
        </div>
      </div>

      {family && family.versions.length > 0 && (
        <ol
          data-testid="variable-shortlist-history"
          className="border-t border-[var(--border-primary)] pt-2 space-y-1"
        >
          <li className="text-xs uppercase tracking-wider text-[var(--text-muted)] font-semibold">
            Version history
          </li>
          {family.versions.map((v, idx) => {
            const prev = family.versions[idx + 1];
            const diff = prev ? diffShortlistVariables(prev.variables, v.variables) : null;
            const isActive = v.id === current?.id;
            return (
              <li key={v.id}>
                <button
                  type="button"
                  onClick={() => handleSelectVersion(v.id)}
                  className={`w-full text-left text-xs rounded px-1.5 py-1 ${
                    isActive ? 'bg-[var(--surface-2)] text-[var(--on-surface)]' : 'text-[var(--text-secondary)] hover:bg-[var(--bg-hover)]'
                  }`}
                >
                  <span className="font-medium">{formatShortlistLabel(v)}</span>
                  {diff && (diff.added.length > 0 || diff.removed.length > 0) && (
                    <span className="ml-1 text-[var(--text-muted)]">
                      {diff.added.length > 0 ? `+${diff.added.length}` : ''}
                      {diff.added.length > 0 && diff.removed.length > 0 ? ' / ' : ''}
                      {diff.removed.length > 0 ? `−${diff.removed.length}` : ''}
                    </span>
                  )}
                </button>
              </li>
            );
          })}
        </ol>
      )}

      <div className="flex flex-wrap items-center gap-2 pt-1">
        <Button
          variant="primary"
          size="sm"
          onClick={handleSaveVersion}
          disabled={draftVars.length === 0}
          data-testid="variable-shortlist-save-version"
          leftIcon={<Save className="w-3.5 h-3.5" />}
        >
          {current ? 'Save as new version' : 'Save shortlist'}
        </Button>
        {current && (
          <Button
            variant="outline"
            size="sm"
            onClick={handleUpdateThis}
            disabled={draftVars.length === 0}
            data-testid="variable-shortlist-update"
          >
            Update this version
          </Button>
        )}
        <Button
          variant="outline"
          size="sm"
          onClick={handleUseInFormulaGrid}
          disabled={draftVars.length === 0}
          data-testid="variable-shortlist-send"
        >
          Use in Formula Grid
        </Button>
        <Button variant="ghost" size="sm" onClick={handleNew} data-testid="variable-shortlist-new">
          New
        </Button>
        {current && (
          <button
            type="button"
            data-testid="variable-shortlist-delete-version"
            onClick={() => {
              deleteVariableShortlist(current.id);
              const remaining = getSavedVariableShortlists().filter(
                (s) => s.familyId === current.familyId && s.id !== current.id,
              );
              refresh();
              if (remaining[0]) {
                handleSelectVersion(remaining[0].id);
              } else {
                handleNew();
              }
            }}
            className="ml-auto text-xs text-[var(--text-muted)] hover:text-[var(--destructive-text)] inline-flex items-center gap-1"
          >
            <Trash2 className="w-3 h-3" />
            Delete version
          </button>
        )}
        {family && family.versions.length > 1 && (
          <button
            type="button"
            data-testid="variable-shortlist-delete-family"
            onClick={() => {
              deleteVariableShortlistFamily(family.familyId);
              refresh();
              handleNew();
            }}
            className="text-xs text-[var(--text-muted)] hover:text-[var(--destructive-text)]"
          >
            Delete all versions
          </button>
        )}
      </div>
      </div>
      )}
    </div>
  );
}
