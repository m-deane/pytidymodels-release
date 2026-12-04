/**
 * U19 — the Signals page starts on the analyst's own tables, offers sample
 * tables to copy, and writes its helper text in a colour that can be read.
 *
 * The tab and the as-of panel are real; the signals API boundary is replaced.
 */
import { describe, it, expect, vi, beforeEach } from 'vitest';
import { cleanup, fireEvent, render, screen, waitFor, within } from '@testing-library/react';
import '@testing-library/jest-dom';
import { readFileSync } from 'fs';
import { join } from 'path';

vi.mock('react-plotly.js', () => ({ default: () => <div data-testid="plotly" /> }));

const getSamples = vi.fn();
const downloadSample = vi.fn();
vi.mock('../../../api/signals', async () => {
  const actual = await vi.importActual<typeof import('../../../api/signals')>('../../../api/signals');
  return {
    ...actual,
    getSignalsSamples: () => getSamples(),
    downloadSignalsSample: (...a: unknown[]) => downloadSample(...a),
    getAsofOptions: () =>
      Promise.resolve({ label: '', generator_available: true, candidates: [], figure_kinds: [], variants: [], assumptions: [], trade_param_keys: [] }),
  };
});

import { SignalsTab } from '../SignalsTab';

const SAMPLES = {
  synthetic: true,
  description: 'Synthetic sample tables (generated, not market data).',
  target: 'gasoil_spread_m2_m3',
  drivers: ['ara_gasoil_stocks_kt', 'oecd_eur_gasoil_diesel_stocks_mb', 'float_storage_eur_diesel_gasoil_mb'],
  product_type: 'spread',
  tables: [
    { key: 'fundamentals', filename: 'signals_sample_fundamentals.csv', columns: ['as_of_date'] },
    { key: 'forwards', filename: 'signals_sample_forwards.csv', columns: ['observation_date'] },
    { key: 'settlements', filename: 'signals_sample_settlements.csv', columns: ['settlement_period'] },
  ],
};

beforeEach(() => {
  cleanup();
  getSamples.mockReset();
  downloadSample.mockReset();
  downloadSample.mockResolvedValue(undefined);
});

describe('Signals first run', () => {
  it('puts the real-data inputs first and the generated-data demo after them, under its own heading', async () => {
    getSamples.mockResolvedValue(SAMPLES);
    render(<SignalsTab />);
    await screen.findByTestId('signals-samples');
    const inputs = screen.getByTestId('signals-inputs');
    const generated = screen.getByTestId('signals-generated');
    expect(inputs.compareDocumentPosition(generated) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy();
    expect(within(generated).getByRole('heading', { name: 'Try it on generated data' })).toBeInTheDocument();
    expect(within(generated).getByTestId('asof-panel')).toBeInTheDocument();
    expect(generated).toHaveTextContent('It does not use the tables above.');
    // The page says what a signal is and which three tables it needs before any control.
    const intro = screen.getByTestId('signals-intro');
    expect(intro).toHaveTextContent('gap between a model\'s fair value');
    expect(intro.compareDocumentPosition(inputs) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy();
  });

  it('offers the three sample tables with the settings to run them with', async () => {
    getSamples.mockResolvedValue(SAMPLES);
    render(<SignalsTab />);
    const block = await screen.findByTestId('signals-samples');
    expect(block).toHaveTextContent('generated, not market data');
    expect(block).toHaveTextContent('gasoil_spread_m2_m3');
    expect(block).toHaveTextContent('ara_gasoil_stocks_kt, oecd_eur_gasoil_diesel_stocks_mb, float_storage_eur_diesel_gasoil_mb');
    expect(block).toHaveTextContent('product type Spread');
    expect(within(block).getByRole('button', { name: /Fundamentals sample/ })).toBeInTheDocument();
    expect(within(block).getByRole('button', { name: /Forward curves sample/ })).toBeInTheDocument();
    fireEvent.click(within(block).getByRole('button', { name: /Settlements sample/ }));
    await waitFor(() => expect(downloadSample).toHaveBeenCalledWith(SAMPLES.tables[2]));
  });

  it('says so in plain words when a sample cannot be downloaded', async () => {
    getSamples.mockResolvedValue(SAMPLES);
    downloadSample.mockRejectedValue(new Error('HTTP 500 /api/signals/samples/forwards'));
    render(<SignalsTab />);
    const block = await screen.findByTestId('signals-samples');
    fireEvent.click(within(block).getByRole('button', { name: /Forward curves sample/ }));
    const alert = await within(block).findByRole('alert');
    expect(alert).toHaveTextContent('The sample table could not be downloaded. Try again in a moment.');
    expect(alert.textContent).not.toMatch(/api|500/);
  });

  it('shows no sample block when the server has none', async () => {
    getSamples.mockRejectedValue(new Error('not found'));
    render(<SignalsTab />);
    await screen.findByTestId('asof-panel');
    await waitFor(() => expect(getSamples).toHaveBeenCalled());
    expect(screen.queryByTestId('signals-samples')).not.toBeInTheDocument();
    expect(screen.getByTestId('signals-inputs')).toBeInTheDocument();
  });
});

// WCAG relative luminance and contrast ratio of two #rrggbb colours.
function luminance(hex: string): number {
  const channel = (i: number) => {
    const c = parseInt(hex.slice(1 + 2 * i, 3 + 2 * i), 16) / 255;
    return c <= 0.03928 ? c / 12.92 : ((c + 0.055) / 1.055) ** 2.4;
  };
  return 0.2126 * channel(0) + 0.7152 * channel(1) + 0.0722 * channel(2);
}
function contrast(a: string, b: string): number {
  const [hi, lo] = [luminance(a), luminance(b)].sort((x, y) => y - x);
  return (hi + 0.05) / (lo + 0.05);
}

describe('Signals helper text contrast', () => {
  const css = readFileSync(join(__dirname, '..', '..', '..', 'index.css'), 'utf-8');
  // The dark block comes first in index.css, the light block second.
  const token = (name: string) =>
    [...css.matchAll(new RegExp(`--${name}:\\s*(#[0-9a-fA-F]{6})`, 'g'))].slice(0, 2).map((m) => m[1]);

  it('uses no decorative-only text colour on the page', async () => {
    getSamples.mockResolvedValue(SAMPLES);
    const { container } = render(<SignalsTab />);
    await screen.findByTestId('signals-samples');
    // Icons may stay decorative; nothing that holds words may.
    expect(container.querySelectorAll('[class*="text-faint"]:not(svg)')).toHaveLength(0);
    for (const file of ['SignalsTab.tsx', 'AsofWorkflowPanel.tsx']) {
      expect(readFileSync(join(__dirname, '..', file), 'utf-8')).not.toContain('--text-faint');
    }
  });

  it('the colour it uses meets 4.5:1 on the page and card backgrounds in both themes, where the old one did not', () => {
    const muted = token('muted');
    const faint = token('text-faint');
    const background = token('background');
    const surface = token('surface');
    expect(muted).toHaveLength(2);
    for (const theme of [0, 1]) {
      expect(contrast(muted[theme], background[theme])).toBeGreaterThanOrEqual(4.5);
      expect(contrast(muted[theme], surface[theme])).toBeGreaterThanOrEqual(4.5);
      expect(contrast(faint[theme], background[theme])).toBeLessThan(4.5);
    }
  });
});
