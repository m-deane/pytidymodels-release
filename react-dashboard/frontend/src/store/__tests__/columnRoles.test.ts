import { describe, it, expect, beforeEach } from 'vitest';
import { reconcileColumnRoles, resolvedRoles, type ColumnRoleState } from '../columnRoles';
import { useWorkflowStore } from '../workflowStore';

function state(partial: Partial<ColumnRoleState>): ColumnRoleState {
  return {
    columnRoles: [],
    dateColumn: null,
    outcomeColumn: null,
    groupColumn: null,
    ...partial,
  };
}

describe('reconcileColumnRoles', () => {
  it('lets column roles win when they disagree with the scalars', () => {
    const patch = reconcileColumnRoles(
      state({
        columnRoles: [
          { column: 'date', role: 'date' },
          { column: 'y', role: 'outcome' },
        ],
        dateColumn: null,
        outcomeColumn: 'sales',
      })
    );
    expect(patch).toEqual({
      columnRoles: [
        { column: 'date', role: 'date' },
        { column: 'y', role: 'outcome' },
      ],
      dateColumn: 'date',
      outcomeColumn: 'y',
      groupColumn: null,
    });
  });

  it('promotes a scalar when the role list is empty', () => {
    const patch = reconcileColumnRoles(
      state({ dateColumn: 'date', outcomeColumn: 'y' })
    );
    expect(patch?.columnRoles).toEqual([
      { column: 'date', role: 'date' },
      { column: 'y', role: 'outcome' },
    ]);
    expect(patch?.dateColumn).toBe('date');
    expect(patch?.outcomeColumn).toBe('y');
  });

  it('demotes a second exclusive role and is idempotent', () => {
    const first = reconcileColumnRoles(
      state({
        columnRoles: [
          { column: 'date', role: 'date' },
          { column: 'other', role: 'date' },
          { column: 'y', role: 'outcome' },
        ],
        dateColumn: 'other',
        outcomeColumn: 'y',
      })
    );
    expect(first?.columnRoles).toEqual([
      { column: 'date', role: 'date' },
      { column: 'other', role: 'predictor' },
      { column: 'y', role: 'outcome' },
    ]);
    expect(first?.dateColumn).toBe('date');
    const again = reconcileColumnRoles({ ...state({}), ...first });
    expect(again).toBeNull();
  });

  it('returns null when both sides are empty', () => {
    expect(reconcileColumnRoles(state({}))).toBeNull();
  });

  it('resolvedRoles prefers the role list, then the scalar', () => {
    expect(
      resolvedRoles(
        state({
          columnRoles: [{ column: 'date', role: 'date' }],
          dateColumn: 'ignored',
          outcomeColumn: 'y',
        })
      )
    ).toEqual({ dateColumn: 'date', outcomeColumn: 'y', groupColumn: null });
  });
});

describe('workflow store column-role heal', () => {
  beforeEach(() => {
    useWorkflowStore.getState().resetWorkflow();
  });

  it('heals a setDataConfig that writes roles without scalars', () => {
    useWorkflowStore.getState().setDataConfig({
      columnRoles: [
        { column: 'date', role: 'date' },
        { column: 'y', role: 'outcome' },
      ],
      dateColumn: null,
      outcomeColumn: null,
    });
    const config = useWorkflowStore.getState().dataConfig;
    expect(config.dateColumn).toBe('date');
    expect(config.outcomeColumn).toBe('y');
  });

  it('derives scalars from setColumnRole and demotes the previous holder', () => {
    const { setColumnRole } = useWorkflowStore.getState();
    setColumnRole('date', 'date');
    setColumnRole('y', 'outcome');
    setColumnRole('when', 'date');
    const config = useWorkflowStore.getState().dataConfig;
    expect(config.dateColumn).toBe('when');
    expect(config.outcomeColumn).toBe('y');
    expect(config.columnRoles.find((role) => role.column === 'date')?.role).toBe('predictor');
    expect(config.columnRoles.filter((role) => role.role === 'date')).toHaveLength(1);
  });
});
