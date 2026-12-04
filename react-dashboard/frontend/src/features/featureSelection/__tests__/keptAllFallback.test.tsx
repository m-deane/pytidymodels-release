/**
 * A method that falls back to keeping every column (the server sets
 * kept_all_fallback) casts no consensus vote, so the page's counts match the
 * server's consensus; the EDA panel shows the group count and the EDA request
 * names the outcome and date column so VIF leaves them out.
 */

import { describe, it, expect, afterEach, vi } from 'vitest';
import React from 'react';
import { render, screen, cleanup } from '@testing-library/react';
import '@testing-library/jest-dom';
import type { EdaResponse, MethodResult } from '../../../api/featureSelection';

vi.mock('react-plotly.js', () => ({
  __esModule: true,
  default: () => React.createElement('div', { 'data-testid': 'plotly-chart' }),
}));

import { EdaPanel } from '../EdaPanel';
import { useFeatureSelectionStore } from '../featureSelectionStore';
import { buildConsensusRows, isVotingResult } from '../helpers';
import * as client from '../../../api/client';
import { getFeatureSelectionEda } from '../../../api/featureSelection';

function mk(partial: Partial<MethodResult> & Pick<MethodResult, 'step' | 'status'>): MethodResult {
  return {
    error: null,
    kept: [],
    dropped: [],
    scores: {},
    score_label: null,
    elapsed_seconds: 0.1,
    warnings: [],
    code: '',
    ...partial,
  };
}

afterEach(() => {
  cleanup();
  vi.restoreAllMocks();
});

describe('keep-all fallbacks cast no consensus vote', () => {
  const results = [
    mk({ step: 'step_vif', status: 'ok', kept: ['a'], dropped: ['b'] }),
    mk({ step: 'step_pvalue', status: 'ok', kept: ['a', 'b'], kept_all_fallback: true }),
    mk({ step: 'step_rfe', status: 'error' }),
  ];

  it('isVotingResult keeps only ok methods that made a selection', () => {
    expect(results.map(isVotingResult)).toEqual([true, false, false]);
  });

  it('buildConsensusRows counts the voting methods only', () => {
    const rows = buildConsensusRows(results, ['a', 'b']);
    const a = rows.find((r) => r.column === 'a');
    const b = rows.find((r) => r.column === 'b');
    expect(a).toMatchObject({ n_kept: 1, n_methods: 1, kept_by: ['step_vif'] });
    expect(b).toMatchObject({ n_kept: 0, n_methods: 1 });
  });
});

describe('EDA panel and request', () => {
  it('shows the group count the server returns', () => {
    const eda: EdaResponse = { rows: 10, columns: [], correlation: null, vif: null, warnings: [], n_groups: 3 };
    useFeatureSelectionStore.setState({ fileId: 'f1', eda, edaLoading: false, edaError: null } as never);
    render(<EdaPanel />);
    expect(screen.getByTestId('fs-eda-n-groups')).toHaveTextContent('3 groups');
  });

  it('says the correlation heatmap is pooled when the file has two or more groups', () => {
    const correlation = { columns: ['a', 'b'], matrix: [[1, 0.2], [0.2, 1]] };
    const base = { rows: 10, columns: [], vif: null, warnings: [] };
    useFeatureSelectionStore.setState({
      fileId: 'f1',
      eda: { ...base, correlation, n_groups: 3 } as EdaResponse,
      edaLoading: false,
      edaError: null,
    } as never);
    const { unmount } = render(<EdaPanel />);
    expect(screen.getByTestId('fs-eda-corr-pooled')).toHaveTextContent('Pooled across 3 groups');
    unmount();
    useFeatureSelectionStore.setState({ eda: { ...base, correlation, n_groups: 1 } as EdaResponse } as never);
    render(<EdaPanel />);
    expect(screen.queryByTestId('fs-eda-corr-pooled')).toBeNull();
  });

  it('sends the outcome and date column so VIF leaves them out', async () => {
    const spy = vi.spyOn(client, 'fetchApi').mockResolvedValue({} as never);
    await getFeatureSelectionEda('f1', { groupColumn: 'g', outcome: 'y', dateColumn: 'date' });
    const url = String(spy.mock.calls[0][0]);
    expect(url).toContain('group_column=g');
    expect(url).toContain('outcome=y');
    expect(url).toContain('date_column=date');
  });
});
