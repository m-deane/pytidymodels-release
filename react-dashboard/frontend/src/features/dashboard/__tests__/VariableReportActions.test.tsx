import { describe, it, expect, vi, beforeEach, afterEach } from 'vitest';
import { render, screen, waitFor } from '@testing-library/react';
import '@testing-library/jest-dom';
import { VariableReportActions } from '../VariableReportActions';
import { PDF_REPORT_HINT } from '../../../api/variableReport';

function jsonResponse(body: unknown) {
  return { ok: true, json: async () => body };
}

describe('VariableReportActions', () => {
  beforeEach(() => {
    vi.stubGlobal('fetch', vi.fn());
  });

  afterEach(() => {
    vi.unstubAllGlobals();
  });

  it('disables PDF with the report-extra tooltip when WeasyPrint is absent', async () => {
    vi.mocked(fetch).mockResolvedValue(
      jsonResponse({ pdf: false, detail: PDF_REPORT_HINT }) as Response,
    );
    render(
      <VariableReportActions loading={false} disabled={false} onHtml={vi.fn()} onPdf={vi.fn()} />,
    );

    await waitFor(() => {
      expect(screen.getByTestId('variable-report-pdf')).toHaveAttribute('title', PDF_REPORT_HINT);
    });
    expect(screen.getByTestId('variable-report-pdf')).toBeDisabled();
    expect(screen.getByTestId('variable-report-pdf-wrap')).toHaveAttribute('title', PDF_REPORT_HINT);
    expect(screen.getByTestId('variable-report-html')).toBeEnabled();
  });

  it('enables PDF when the capability flag says it is available', async () => {
    vi.mocked(fetch).mockResolvedValue(jsonResponse({ pdf: true, detail: '' }) as Response);
    render(
      <VariableReportActions loading={false} disabled={false} onHtml={vi.fn()} onPdf={vi.fn()} />,
    );
    await waitFor(() => {
      expect(screen.getByTestId('variable-report-pdf')).toBeEnabled();
    });
  });
});
