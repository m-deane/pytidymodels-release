import { useState, useMemo } from 'react';
import {
  ChevronDown,
  Download,
  } from 'lucide-react';
import { Card, CardHeader, CardContent } from '../../../components/ui/Card';

import { useWorkflowStore } from '../../../store/workflowStore';

import { useResultsStore } from '../../../store/resultsStore';

import { CodeExport } from '../../../components/workflow/CodeExport';

import { ResultExport, type ExportableData } from '../../../components/workflow/ResultExport';

export function ExportSection() {
  const {
    dataConfig,
    recipes,
    models,
    workflowSetConfig,
    conformalConfig,
    timeSeriesSplitConfig,
    modelConfig,
    getSelectedFile,
    executionStatus,
  } = useWorkflowStore();
  const { getActiveResult } = useResultsStore();
  const currentResult = getActiveResult();

  // State for collapsible section.
  // P1-8: auto-expand on run completion WITHOUT a setState-in-effect — the
  // effective open state is DERIVED: when the user has not explicitly toggled
  // (userToggled === null) it follows completion; once they toggle, their
  // choice wins. This keeps the section user-collapsible but opens itself the
  // moment results are ready (no extra click to find the export controls).
  const [userToggled, setUserToggled] = useState<boolean | null>(null);
  const isExpanded = userToggled ?? (executionStatus.status === 'completed');
  const setIsExpanded = (next: boolean) => setUserToggled(next);

  // Prepare export data from current results
  const exportData = useMemo(() => {
    if (!currentResult) return [];

    const exports: ExportableData[] = [];

    if (currentResult.modelStats?.length > 0) {
      exports.push({
        id: 'model-stats',
        name: 'Model Statistics',
        description: 'Aggregated model performance metrics',
        data: currentResult.modelStats as unknown as Record<string, unknown>[],
        rowCount: currentResult.modelStats.length,
      });
    }

    if (currentResult.outputs?.length > 0) {
      exports.push({
        id: 'outputs',
        name: 'Model Outputs',
        description: 'Prediction outputs with actuals and residuals',
        data: currentResult.outputs as unknown as Record<string, unknown>[],
        rowCount: currentResult.outputs.length,
      });
    }

    if (currentResult.coefficients?.length > 0) {
      exports.push({
        id: 'coefficients',
        name: 'Model Coefficients',
        description: 'Model parameters with p-values and VIF',
        data: currentResult.coefficients as unknown as Record<string, unknown>[],
        rowCount: currentResult.coefficients.length,
      });
    }

    return exports;
  }, [currentResult]);

  const hasResults = executionStatus.status === 'completed' && currentResult;

  return (
    <Card>
      <CardHeader>
        <button
          onClick={() => setIsExpanded(!isExpanded)}
          className="flex items-center gap-2 w-full"
          aria-expanded={isExpanded}
          aria-label={`${isExpanded ? 'Collapse' : 'Expand'} export options`}
        >
          <Download className="w-5 h-5" aria-hidden="true" />
          <span className="flex-1 text-left">Export</span>
          <ChevronDown className={`w-4 h-4 transition-transform duration-[var(--motion-base)] ease-[var(--ease-standard)] ${isExpanded ? 'rotate-180' : ''}`} aria-hidden="true" />
        </button>
      </CardHeader>
      {isExpanded && (
        <CardContent className="space-y-4">
          {/* Code Export - Always available */}
          <div className="space-y-2">
            <p className="text-xs text-[var(--text-muted)] font-medium uppercase tracking-wider">Export Code</p>
            <CodeExport
              dataConfig={dataConfig}
              recipes={recipes}
              models={models}
              workflowSetConfig={workflowSetConfig}
              conformalConfig={conformalConfig}
              timeSeriesSplitConfig={timeSeriesSplitConfig}
              modelConfig={modelConfig}
              fileName={getSelectedFile()?.name}
              jobId={currentResult?.jobId}
            />
          </div>

          {/* Result Export - Only when results available */}
          {hasResults ? (
            <div className="space-y-2">
              <p className="text-xs text-[var(--text-muted)] font-medium uppercase tracking-wider">Export Results</p>
              <ResultExport
                exports={exportData}
                workflowName={workflowSetConfig.name}
              />
            </div>
          ) : (
            <div className="p-4 rounded-lg bg-[var(--bg-tertiary)] text-center">
              <Download className="w-8 h-8 mx-auto mb-2 text-[var(--text-muted)] opacity-50" />
              <p className="text-sm text-[var(--text-secondary)]">No results to export</p>
              <p className="text-xs text-[var(--text-muted)] mt-1">
                Run a workflow to export model results
              </p>
            </div>
          )}
        </CardContent>
      )}
    </Card>
  );
}

// ============================================
// Main Component
// ============================================

