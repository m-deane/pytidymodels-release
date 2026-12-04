/**
 * HTML and PDF downloads for the one-page variable report.
 * PDF stays disabled, with a tooltip, until the capability endpoint
 * reports that WeasyPrint imported.
 */

import { useEffect, useState } from 'react';
import { Download, Loader2 } from 'lucide-react';
import { Button } from '../../components/ui/Button';
import { API_BASE_URL, apiFetch } from '../../api/client';
import { PDF_REPORT_HINT } from '../../api/variableReport';

interface VariableReportActionsProps {
  loading: boolean;
  disabled: boolean;
  onHtml: () => void;
  onPdf: () => void;
}

export function VariableReportActions({
  loading,
  disabled,
  onHtml,
  onPdf,
}: VariableReportActionsProps) {
  const [capability, setCapability] = useState<{ pdf: boolean; detail: string } | null>(null);

  useEffect(() => {
    let cancelled = false;
    apiFetch(`${API_BASE_URL}/data/variable-report-capabilities`)
      .then((response) => (response.ok ? response.json() : Promise.reject(new Error('capabilities'))))
      .then((body: { pdf?: boolean; detail?: string }) => {
        if (cancelled) return;
        setCapability({
          pdf: Boolean(body.pdf),
          detail: body.detail || PDF_REPORT_HINT,
        });
      })
      .catch(() => {
        if (cancelled) return;
        setCapability({ pdf: false, detail: PDF_REPORT_HINT });
      });
    return () => {
      cancelled = true;
    };
  }, []);

  const pdfAvailable = capability?.pdf ?? false;
  const pdfTitle = pdfAvailable ? 'Download the variable report as PDF' : capability?.detail || PDF_REPORT_HINT;

  return (
    <div className="flex items-center gap-2" data-testid="variable-report-actions">
      <Button
        variant="outline"
        size="sm"
        onClick={onHtml}
        disabled={disabled || loading}
        data-testid="variable-report-html"
      >
        {loading ? <Loader2 className="w-4 h-4 mr-1 animate-spin" /> : <Download className="w-4 h-4 mr-1" />}
        Variable report
      </Button>
      <span title={pdfTitle} data-testid="variable-report-pdf-wrap">
        <Button
          variant="outline"
          size="sm"
          onClick={onPdf}
          disabled={disabled || loading || !pdfAvailable}
          title={pdfTitle}
          data-testid="variable-report-pdf"
        >
          PDF
        </Button>
      </span>
    </div>
  );
}
