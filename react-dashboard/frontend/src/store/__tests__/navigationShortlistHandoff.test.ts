/**
 * Navigation store — screening → Formula Grid handoff flags.
 */
import { describe, it, expect, beforeEach } from 'vitest';
import { useNavigationStore } from '../navigationStore';

describe('navigateToFormulaGridWithShortlist', () => {
  beforeEach(() => {
    useNavigationStore.setState({
      mainSection: 'dashboard',
      workflowTab: 'data',
      dashboardTab: 'details',
      pendingShortlistId: null,
      openFormulaGrid: false,
      focusModelId: null,
    });
  });

  it('switches to the workflow builder and stashes the shortlist id', () => {
    useNavigationStore.getState().navigateToFormulaGridWithShortlist('shortlist-1');
    const s = useNavigationStore.getState();
    expect(s.mainSection).toBe('workflow');
    expect(s.workflowTab).toBe('build');
    expect(s.pendingShortlistId).toBe('shortlist-1');
    expect(s.openFormulaGrid).toBe(true);
  });

  it('consumeOpenFormulaGrid and clearPendingShortlist are independent', () => {
    useNavigationStore.getState().navigateToFormulaGridWithShortlist('shortlist-1');
    useNavigationStore.getState().consumeOpenFormulaGrid();
    expect(useNavigationStore.getState().openFormulaGrid).toBe(false);
    expect(useNavigationStore.getState().pendingShortlistId).toBe('shortlist-1');
    useNavigationStore.getState().clearPendingShortlist();
    expect(useNavigationStore.getState().pendingShortlistId).toBeNull();
  });
});
