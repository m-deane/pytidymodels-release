/**
 * Python Code Export Component
 * Shows the reproducible py-tidymodels script for the workflow configuration.
 * The Python text is the same script the live code preview shows
 * (utils/codeGenerator.generateFullScript), so there is one generator to keep
 * in step with the library.
 */

import { useMemo, useState } from 'react';
import { Copy, Check, Download, ChevronDown, FileCode } from 'lucide-react';
import { fetchApi } from '../../api/client';
import { clsx } from 'clsx';
import { Card, CardHeader, CardContent } from '../ui/Card';
import { Button } from '../ui/Button';
import { Badge } from '../ui/Badge';
import { toast } from '../ui/toastStore';
import type {
  RecipeConfig,
  ModelConfig,
  WorkflowSetConfig,
  DataConfig,
  ConformalConfig,
  TimeSeriesSplitConfig,
} from '../../store/workflowStore';
import { generateFullScript, type ModelSectionConfig } from '../../utils/codeGenerator';

export interface CodeExportProps {
  dataConfig: DataConfig;
  recipes: RecipeConfig[];
  models: ModelConfig[];
  workflowSetConfig: WorkflowSetConfig;
  conformalConfig?: ConformalConfig;
  timeSeriesSplitConfig?: TimeSeriesSplitConfig;
  /** Expected signs and post-processing from the Model section. */
  modelConfig?: ModelSectionConfig;
  /** Name of the loaded data file, used in the script's read_csv line. */
  fileName?: string;
  jobId?: string;
}

type ExportTab = 'python' | 'sql';
type SqlDialect = 'sqlite' | 'ansi' | 'postgres' | 'duckdb';

export function CodeExport({
  dataConfig,
  recipes,
  models,
  workflowSetConfig,
  conformalConfig,
  timeSeriesSplitConfig,
  modelConfig,
  fileName,
  jobId,
}: CodeExportProps) {
  const [isExpanded, setIsExpanded] = useState(false);
  const [copied, setCopied] = useState(false);
  const [tab, setTab] = useState<ExportTab>('python');
  const [dialect, setDialect] = useState<SqlDialect>('sqlite');
  const [sql, setSql] = useState('');
  const [sqlError, setSqlError] = useState('');
  const [sqlLoading, setSqlLoading] = useState(false);

  const code = useMemo(
    () =>
      generateFullScript({
        dataConfig,
        recipes,
        models,
        workflowSetConfig,
        conformalConfig,
        timeSeriesSplitConfig,
        modelConfig,
        fileName,
      }).fullCode,
    [dataConfig, recipes, models, workflowSetConfig, conformalConfig, timeSeriesSplitConfig, modelConfig, fileName],
  );

  const loadSql = async () => {
    if (!jobId) {
      setSqlError('Run a workflow to export SQL for the fitted model.');
      return;
    }
    setSqlLoading(true);
    setSqlError('');
    try {
      const result = await fetchApi<{ sql: string }>('/export/sql', {
        method: 'POST',
        body: JSON.stringify({ job_id: jobId, table: 'scoring', dialect }),
      });
      setSql(result.sql);
    } catch (err) {
      setSql('');
      setSqlError(err instanceof Error ? err.message : 'SQL export failed');
    } finally {
      setSqlLoading(false);
    }
  };

  const shown = tab === 'python' ? code : sql;

  const copyToClipboard = async () => {
    try {
      await navigator.clipboard.writeText(shown);
      setCopied(true);
      toast.success('Copied!', 'Code copied to clipboard');
      setTimeout(() => setCopied(false), 2000);
    } catch {
      toast.error('Failed to copy', 'Please copy manually');
    }
  };

  const downloadShown = () => {
    const isSql = tab === 'sql';
    if (isSql && !sql) {
      setSqlError('Load SQL before downloading.');
      return;
    }
    const base = workflowSetConfig.name.replace(/\s+/g, '_').toLowerCase();
    const blob = new Blob([isSql ? sql : code], { type: 'text/plain' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = isSql ? `${base}_scoring.sql` : `${base}_workflow.py`;
    document.body.appendChild(a);
    a.click();
    document.body.removeChild(a);
    URL.revokeObjectURL(url);
    toast.success('Downloaded!', isSql ? 'SQL file saved' : 'Python file saved');
  };

  return (
    <Card>
      <CardHeader
        onClick={() => setIsExpanded(!isExpanded)}
        className="cursor-pointer hover:bg-[var(--bg-tertiary)] transition-colors"
      >
        <div className="flex items-center gap-2 flex-1">
          <FileCode className="w-4 h-4" />
          <span>Export code</span>
          <Badge variant="outline" size="sm">
            py-tidymodels
          </Badge>
        </div>
        <ChevronDown
          className={clsx('w-4 h-4 transition-transform', isExpanded && 'rotate-180')}
        />
      </CardHeader>

      {isExpanded && (
        <CardContent className="space-y-4">
          <div className="flex gap-2" role="tablist" aria-label="Export format">
            <Button
              onClick={() => setTab('python')}
              variant={tab === 'python' ? 'primary' : 'secondary'}
              size="sm"
              role="tab"
              aria-selected={tab === 'python'}
            >
              Python
            </Button>
            <Button
              onClick={() => setTab('sql')}
              variant={tab === 'sql' ? 'primary' : 'secondary'}
              size="sm"
              role="tab"
              aria-selected={tab === 'sql'}
            >
              SQL
            </Button>
          </div>
          {tab === 'sql' && (
            <p className="text-xs text-[var(--text-muted)]" data-testid="sql-support">
              Scores linear_reg, gaussian, binomial, and poisson glm, and decision_tree.
              Steps: step_normalize, step_center, step_scale, step_impute_mean,
              step_impute_median, step_impute_mode, step_dummy, step_log, step_sqrt,
              step_poly, step_interact, step_other, and arithmetic step_mutate.
            </p>
          )}
          {tab === 'sql' && (
            <div className="flex gap-2 items-center">
              <label className="text-xs text-[var(--text-muted)]" htmlFor="sql-dialect">
                Dialect
              </label>
              <select
                id="sql-dialect"
                className="text-sm rounded border border-[var(--border-primary)] bg-[var(--bg-primary)] px-2 py-1"
                value={dialect}
                onChange={(event) => {
                  const next = event.target.value;
                  if (next === 'sqlite' || next === 'ansi' || next === 'postgres' || next === 'duckdb') {
                    setDialect(next);
                  }
                }}
              >
                <option value="sqlite">sqlite</option>
                <option value="ansi">ansi</option>
                <option value="postgres">postgres</option>
                <option value="duckdb">duckdb</option>
              </select>
              <Button onClick={loadSql} variant="secondary" size="sm" disabled={sqlLoading}>
                {sqlLoading ? 'Loading…' : 'Load SQL'}
              </Button>
            </div>
          )}
          {/* Action Buttons */}
          <div className="flex gap-2">
            <Button onClick={copyToClipboard} variant="secondary" size="sm">
              {copied ? <Check className="w-4 h-4 mr-1" /> : <Copy className="w-4 h-4 mr-1" />}
              {copied ? 'Copied!' : 'Copy Code'}
            </Button>
            <Button
              onClick={downloadShown}
              variant="secondary"
              size="sm"
              disabled={tab === 'sql' && !sql}
              aria-label={tab === 'sql' ? 'Download SQL' : 'Download Python script'}
            >
              <Download className="w-4 h-4 mr-1" />
              {tab === 'sql' ? 'Download .sql' : 'Download .py'}
            </Button>
          </div>

          {/* Code Preview */}
          <div className="relative">
            <pre className="p-4 rounded-lg bg-[var(--bg-primary)] text-[var(--text-primary)] border border-[var(--border-primary)] text-sm overflow-x-auto max-h-96 overflow-y-auto">
              <code>{shown || (tab === 'sql' ? 'Load SQL after a completed run.' : '')}</code>
            </pre>
          </div>

          {/* Info */}
          {sqlError && tab === 'sql' && (
            <p className="text-xs text-[var(--error-text)]" role="alert">{sqlError}</p>
          )}
          <div className="text-xs text-[var(--text-muted)]">
            This code is ready to run with py-tidymodels. Make sure to install required packages:
            <code className="ml-1 px-1 py-0.5 rounded bg-[var(--bg-tertiary)]">
              pip install py-tidymodels
            </code>
          </div>
        </CardContent>
      )}
    </Card>
  );
}
