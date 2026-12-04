/**
 * SlotEditor
 * Editable card for a single PositionSlot in the Formula Grid Builder.
 * Manages groups within the slot: each group represents one alternative set of variables
 * that occupies this positional slot in generated formulas.
 */

import { Trash2, Plus, X } from 'lucide-react';
import { genId } from '../../utils/genId';
import type { PositionSlot, SlotGroup } from './FormulaGridBuilder';

interface SlotEditorProps {
  slot: PositionSlot;
  slotIndex: number;
  availableColumns: string[];
  onChange: (updated: PositionSlot) => void;
  onDelete: () => void;
  canDelete: boolean;
}

export function SlotEditor({
  slot,
  slotIndex,
  availableColumns,
  onChange,
  onDelete,
  canDelete,
}: SlotEditorProps) {
  // ------------------------------------------------------------------
  // Helpers
  // ------------------------------------------------------------------

  function updateGroup(groupId: string, variables: string[]) {
    onChange({
      ...slot,
      groups: slot.groups.map((g) => (g.id === groupId ? { ...g, variables } : g)),
    });
  }

  function addGroup() {
    const newGroup: SlotGroup = { id: genId(), variables: [] };
    onChange({ ...slot, groups: [...slot.groups, newGroup] });
  }

  function removeGroup(groupId: string) {
    if (slot.groups.length <= 1) return;
    onChange({ ...slot, groups: slot.groups.filter((g) => g.id !== groupId) });
  }

  function toggleColumnInGroup(groupId: string, col: string) {
    const group = slot.groups.find((g) => g.id === groupId);
    if (!group) return;
    const already = group.variables.includes(col);
    updateGroup(groupId, already ? group.variables.filter((v) => v !== col) : [...group.variables, col]);
  }

  function removeVariable(groupId: string, col: string) {
    const group = slot.groups.find((g) => g.id === groupId);
    if (!group) return;
    updateGroup(groupId, group.variables.filter((v) => v !== col));
  }

  function updateLabel(label: string) {
    onChange({ ...slot, label });
  }

  function toggleIncludeNone() {
    onChange({ ...slot, includeNone: !slot.includeNone });
  }

  // Contribution to formula count for this slot
  const contribution = slot.groups.filter((g) => g.variables.length > 0).length + (slot.includeNone ? 1 : 0);

  // ------------------------------------------------------------------
  // Render
  // ------------------------------------------------------------------

  return (
    <div className="border border-[var(--border)] rounded-lg bg-[var(--surface)] overflow-hidden">
      {/* ---- Header row ---- */}
      <div className="flex items-center gap-2 px-3 py-2 bg-[var(--surface-2)] border-b border-[var(--border)]">
        {/* Slot index badge */}
        <span className="flex-shrink-0 w-6 h-6 rounded-full bg-[var(--primary)] text-[var(--on-primary)] text-xs font-bold flex items-center justify-center tabular-nums">
          {slotIndex + 1}
        </span>

        {/* Editable label */}
        <input
          type="text"
          value={slot.label}
          onChange={(e) => updateLabel(e.target.value)}
          className="
            w-40 text-sm font-medium bg-transparent border-0 border-b border-dashed border-[var(--border-strong)]
            text-[var(--on-surface)] focus:outline-none focus:border-[var(--primary)]
            px-0 py-0.5
          "
          placeholder="Slot label"
        />

        {/* Include-empty toggle */}
        <label className="flex items-center gap-1.5 ml-auto cursor-pointer text-xs text-[var(--on-surface-muted)] select-none">
          <input
            type="checkbox"
            checked={slot.includeNone}
            onChange={toggleIncludeNone}
            className="w-3.5 h-3.5 rounded accent-[var(--primary)]"
            title="When checked, some formula combinations will omit this slot entirely"
          />
          <span>Include empty</span>
        </label>

        {/* Delete slot */}
        <button
          onClick={onDelete}
          disabled={!canDelete}
          title={canDelete ? 'Remove slot' : 'Cannot remove the only slot'}
          className="
            flex-shrink-0 p-1 rounded text-[var(--muted)]
            hover:text-[var(--destructive-text)] hover:bg-[var(--state-hover)]
            disabled:opacity-30 disabled:cursor-not-allowed transition-colors
          "
        >
          <Trash2 className="w-3.5 h-3.5" />
        </button>
      </div>

      {/* Contribution info */}
      <div className="px-3 py-1 text-xs text-[var(--on-surface-muted)] bg-[var(--surface-2)] border-b border-[var(--border)]">
        Contributes{' '}
        <span className="font-semibold text-[var(--accent-text)] tabular-nums">{contribution}</span>{' '}
        option{contribution !== 1 ? 's' : ''} to the formula count
        {slot.includeNone && (
          <span className="ml-1 text-[var(--muted)]">(+1 for &ldquo;empty&rdquo;)</span>
        )}
      </div>

      {/* ---- Groups ---- */}
      <div className="divide-y divide-[var(--border)]">
        {slot.groups.map((group, gIdx) => (
          <GroupRow
            key={group.id}
            group={group}
            groupIndex={gIdx}
            availableColumns={availableColumns}
            canRemove={slot.groups.length > 1}
            onToggleColumn={(col) => toggleColumnInGroup(group.id, col)}
            onRemoveVariable={(col) => removeVariable(group.id, col)}
            onRemoveGroup={() => removeGroup(group.id)}
          />
        ))}
      </div>

      {/* ---- Add group button ---- */}
      <div className="px-3 py-2">
        <button
          onClick={addGroup}
          className="
            flex items-center gap-1.5 text-xs text-[var(--accent-text)]
            hover:text-[var(--primary-hover)] transition-colors
          "
        >
          <Plus className="w-3.5 h-3.5" />
          Add group option
        </button>
      </div>
    </div>
  );
}

// ------------------------------------------------------------------
// GroupRow — sub-component for a single option group within a slot
// ------------------------------------------------------------------

interface GroupRowProps {
  group: SlotGroup;
  groupIndex: number;
  availableColumns: string[];
  canRemove: boolean;
  onToggleColumn: (col: string) => void;
  onRemoveVariable: (col: string) => void;
  onRemoveGroup: () => void;
}

function GroupRow({
  group,
  groupIndex,
  availableColumns,
  canRemove,
  onToggleColumn,
  onRemoveVariable,
  onRemoveGroup,
}: GroupRowProps) {
  return (
    <div className="px-3 py-2 space-y-1.5">
      {/* Group header */}
      <div className="flex items-center justify-between">
        <span className="text-xs font-medium text-[var(--on-surface-muted)]">
          Option {groupIndex + 1}
        </span>
        {canRemove && (
          <button
            onClick={onRemoveGroup}
            className="
              p-0.5 rounded text-[var(--muted)]
              hover:text-[var(--destructive-text)] hover:bg-[var(--state-hover)]
              transition-colors
            "
            title="Remove this option"
          >
            <X className="w-3 h-3" />
          </button>
        )}
      </div>

      {/* Selected variable pills */}
      {group.variables.length > 0 && (
        <div className="flex flex-wrap gap-1">
          {group.variables.map((col) => (
            <span
              key={col}
              className="
                inline-flex items-center gap-1 px-1.5 py-0.5 rounded text-xs
                bg-[var(--surface-2)] text-[var(--on-surface)] border border-[var(--border)]
                font-mono
              "
            >
              {col}
              <button
                onClick={() => onRemoveVariable(col)}
                className="hover:text-[var(--destructive-text)] flex-shrink-0"
                title={`Remove ${col}`}
              >
                <X className="w-2.5 h-2.5" />
              </button>
            </span>
          ))}
        </div>
      )}

      {/* Scrollable column checklist */}
      <div className="max-h-28 overflow-y-auto border border-[var(--border)] rounded p-1.5 bg-[var(--surface-2)]">
        {availableColumns.length === 0 ? (
          <p className="text-xs text-[var(--muted)] italic p-1">No columns available</p>
        ) : (
          availableColumns.map((col) => (
            <label
              key={col}
              className="
                flex items-center gap-1.5 py-0.5 px-1 rounded cursor-pointer
                hover:bg-[var(--state-hover)] transition-colors
              "
            >
              <input
                type="checkbox"
                checked={group.variables.includes(col)}
                onChange={() => onToggleColumn(col)}
                className="w-3 h-3 rounded accent-[var(--primary)] flex-shrink-0"
              />
              <span className="font-mono text-xs text-[var(--on-surface-muted)] truncate">{col}</span>
            </label>
          ))
        )}
      </div>

      {group.variables.length === 0 && (
        <p className="text-xs text-[var(--muted)] italic">
          No variables selected — this option will be skipped
        </p>
      )}
    </div>
  );
}
