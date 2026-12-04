/**
 * Workflow History Panel
 * Displays record of configured and executed workflows
 */

import { History, Clock, CheckCircle, XCircle, AlertTriangle, Trash2, ChevronDown, ChevronRight, Trophy } from 'lucide-react';
import { Card, CardHeader, CardContent } from '../ui/Card';
import { Badge } from '../ui/Badge';
import { Button } from '../ui/Button';
import { useWorkflowStore } from '../../store/workflowStore';
import { toastWithUndo } from '../../features/workflow/builder/sections';
import { useState } from 'react';

/** "1 run", "2 runs": a count with its noun in the right number. */
function countLabel(n: number, noun: string): string {
  return `${n} ${noun}${n === 1 ? '' : 's'}`;
}

function formatDuration(ms: number): string {
  if (ms < 1000) return `${ms}ms`;
  if (ms < 60000) return `${(ms / 1000).toFixed(1)}s`;
  const minutes = Math.floor(ms / 60000);
  const seconds = ((ms % 60000) / 1000).toFixed(0);
  return `${minutes}m ${seconds}s`;
}

function formatTimestamp(date: Date): string {
  return new Intl.DateTimeFormat('en-US', {
    month: 'short',
    day: 'numeric',
    hour: '2-digit',
    minute: '2-digit',
  }).format(date);
}

export function WorkflowHistoryPanel() {
  const { workflowHistory, clearWorkflowHistory, setWorkflowHistory } = useWorkflowStore();

  // Clearing removes every entry in one press, so it carries an Undo that puts
  // the same entries back (like removing a recipe or a step).
  const handleClear = () => {
    const snapshot = workflowHistory;
    clearWorkflowHistory();
    toastWithUndo('Execution history cleared', () => setWorkflowHistory(snapshot));
  };
  const [expandedId, setExpandedId] = useState<string | null>(null);

  const toggleExpand = (id: string) => {
    setExpandedId(expandedId === id ? null : id);
  };

  return (
    <Card>
      <CardHeader>
        <History className="w-5 h-5" />
        Execution History
        {workflowHistory.length > 0 && (
          <Badge variant="default" size="sm" className="ml-auto">
            {countLabel(workflowHistory.length, 'run')}
          </Badge>
        )}
        {workflowHistory.length > 0 && (
          <Button
            variant="ghost"
            size="sm"
            onClick={handleClear}
            className="ml-2 text-[var(--text-muted)] hover:text-[var(--error-text)]"
            title="Clear history"
            aria-label="Clear history"
          >
            <Trash2 className="w-4 h-4" aria-hidden="true" />
          </Button>
        )}
      </CardHeader>
      <CardContent>
        {workflowHistory.length === 0 ? (
          <div className="p-6 rounded-lg bg-[var(--bg-tertiary)] text-center">
            <History className="w-12 h-12 mx-auto mb-3 text-[var(--text-muted)] opacity-50" />
            <p className="text-sm text-[var(--text-secondary)]">No workflow executions yet</p>
            <p className="text-xs text-[var(--text-muted)] mt-1">
              Configure and run a workflow to see execution history
            </p>
          </div>
        ) : (
          <div className="space-y-2 max-h-[400px] overflow-y-auto pr-2">
            {workflowHistory.map((entry) => {
              const isExpanded = expandedId === entry.id;
              return (
                <div
                  key={entry.id}
                  className="rounded-lg bg-[var(--bg-tertiary)] border border-[var(--border-secondary)] overflow-hidden"
                >
                  <button
                    onClick={() => toggleExpand(entry.id)}
                    className="w-full p-3 flex items-center gap-3 hover:bg-[var(--bg-secondary)] transition-colors"
                  >
                    {isExpanded ? (
                      <ChevronDown className="w-4 h-4 text-[var(--text-muted)]" />
                    ) : (
                      <ChevronRight className="w-4 h-4 text-[var(--text-muted)]" />
                    )}

                    {entry.status === 'completed' && entry.workflowErrors?.length ? (
                      <AlertTriangle className="w-5 h-5 text-[var(--warning)] flex-shrink-0" />
                    ) : entry.status === 'completed' ? (
                      <CheckCircle className="w-5 h-5 text-[var(--success)] flex-shrink-0" />
                    ) : entry.status === 'failed' ? (
                      <XCircle className="w-5 h-5 text-[var(--destructive)] flex-shrink-0" />
                    ) : (
                      <XCircle className="w-5 h-5 text-[var(--warning)] flex-shrink-0" />
                    )}

                    <div className="flex-1 min-w-0 text-left">
                      <p className="text-sm font-medium text-[var(--text-primary)] truncate">
                        {entry.name}
                      </p>
                      <div className="flex items-center gap-2 text-xs text-[var(--text-muted)]">
                        <span className="num">{formatTimestamp(new Date(entry.timestamp))}</span>
                        <span>•</span>
                        <span className="flex items-center gap-1">
                          <Clock className="w-3 h-3" />
                          <span className="num">{formatDuration(entry.duration)}</span>
                        </span>
                      </div>
                    </div>

                    <div className="flex items-center gap-2">
                      <Badge variant="outline" size="sm">
                        {countLabel(entry.numWorkflows, 'workflow')}
                      </Badge>
                      <Badge variant="outline" size="sm">
                        {countLabel(entry.numModels, 'model')}
                      </Badge>
                    </div>
                  </button>

                  {isExpanded && (
                    <div className="px-4 pb-4 border-t border-[var(--border-secondary)] pt-3 space-y-3">
                      {/* Tuning Method */}
                      <div className="flex items-center gap-2">
                        <span className="text-xs text-[var(--text-muted)] w-20">Tuning:</span>
                        <Badge
                          variant={entry.tuningMethod === 'none' ? 'default' : 'warning'}
                          size="sm"
                        >
                          {entry.tuningMethod === 'none' ? 'Evaluate Only' : entry.tuningMethod}
                        </Badge>
                      </div>

                      {entry.shortlistLabel && (
                        <div className="flex items-start gap-2" data-testid="workflow-history-shortlist">
                          <span className="text-xs text-[var(--text-muted)] w-20">Shortlist:</span>
                          <span className="text-xs text-[var(--text-secondary)]">{entry.shortlistLabel}</span>
                        </div>
                      )}

                      {/* Recipes */}
                      <div className="flex items-start gap-2">
                        <span className="text-xs text-[var(--text-muted)] w-20">Recipes:</span>
                        <div className="flex flex-wrap gap-1">
                          {entry.recipes.map((recipe) => (
                            <Badge key={recipe} variant="outline" size="sm">
                              {recipe}
                            </Badge>
                          ))}
                        </div>
                      </div>

                      {/* Models */}
                      <div className="flex items-start gap-2">
                        <span className="text-xs text-[var(--text-muted)] w-20">Models:</span>
                        <div className="flex flex-wrap gap-1">
                          {entry.models.map((model) => (
                            <Badge key={model} variant="outline" size="sm">
                              {model}
                            </Badge>
                          ))}
                        </div>
                      </div>

                      {/* Best Model Result */}
                      {entry.bestModel && entry.bestMetric && (
                        <div className="mt-3 p-2 rounded-lg bg-[color-mix(in_srgb,var(--success)_10%,transparent)] border border-[color-mix(in_srgb,var(--success)_30%,transparent)] flex items-center gap-2">
                          <Trophy className="w-4 h-4 text-[var(--success)]" />
                          <span className="text-sm text-[var(--success-text)] font-medium">
                            Best: {entry.bestModel}
                          </span>
                          <span className="text-xs text-[var(--text-muted)]">
                            ({entry.bestMetric.name}: <span className="num">{entry.bestMetric.value.toFixed(4)}</span>)
                          </span>
                        </div>
                      )}

                      {/* Per-workflow errors (partial failures) */}
                      {entry.workflowErrors && entry.workflowErrors.length > 0 && (
                        <div className="mt-3 p-3 rounded-lg bg-[color-mix(in_srgb,var(--warning)_10%,transparent)] border border-[color-mix(in_srgb,var(--warning)_30%,transparent)]">
                          <div className="flex items-start gap-2">
                            <AlertTriangle className="w-4 h-4 text-[var(--warning)] flex-shrink-0 mt-0.5" />
                            <div className="flex-1 min-w-0">
                              <p className="text-xs font-medium text-[var(--warning-text)] mb-2">
                                {(() => {
                                  const warnings = entry.workflowErrors.filter((e) => e.kind === 'warning').length;
                                  const failures = entry.workflowErrors.length - warnings;
                                  const bits = [
                                    failures > 0 ? `${failures} failed` : '',
                                    warnings > 0 ? `${warnings} warning${warnings === 1 ? '' : 's'}` : '',
                                  ].filter(Boolean);
                                  return bits.join(', ');
                                })()}
                              </p>
                              <div className="space-y-1.5">
                                {entry.workflowErrors.map((err, i) => (
                                  <div key={i} className="text-xs">
                                    <span className="font-medium text-[var(--warning-text)]">{err.wflow_id}</span>
                                    <p className="text-[var(--warning-text)] font-mono break-words mt-0.5">{err.error}</p>
                                  </div>
                                ))}
                              </div>
                            </div>
                          </div>
                        </div>
                      )}

                      {/* WF-6: Error details for fully failed workflows */}
                      {entry.status === 'failed' && entry.errorMessage && (
                        <div className="mt-3 p-3 rounded-lg bg-[color-mix(in_srgb,var(--destructive)_10%,transparent)] border border-[color-mix(in_srgb,var(--destructive)_30%,transparent)]">
                          <div className="flex items-start gap-2">
                            <XCircle className="w-4 h-4 text-[var(--destructive)] flex-shrink-0 mt-0.5" />
                            <div className="flex-1 min-w-0">
                              <p className="text-xs font-medium text-[var(--destructive-text)] mb-1">Error Details</p>
                              <p className="text-xs text-[var(--destructive-text)] break-words font-mono whitespace-pre-wrap">
                                {entry.errorMessage}
                              </p>
                            </div>
                          </div>
                        </div>
                      )}
                      {entry.status === 'failed' && !entry.errorMessage && !entry.workflowErrors?.length && (
                        <div className="mt-3 p-2 rounded-lg bg-[color-mix(in_srgb,var(--destructive)_10%,transparent)] border border-[color-mix(in_srgb,var(--destructive)_30%,transparent)] flex items-center gap-2">
                          <XCircle className="w-4 h-4 text-[var(--destructive)]" />
                          <span className="text-xs text-[var(--destructive-text)]">No error details available</span>
                        </div>
                      )}
                    </div>
                  )}
                </div>
              );
            })}
          </div>
        )}
      </CardContent>
    </Card>
  );
}
