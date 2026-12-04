/**
 * Saved Models Panel
 * Lists saved models with metadata, provides Load and Delete actions.
 */

import { useState, useEffect, useCallback } from 'react';
import { Save, Upload, Trash2, RefreshCw, Clock, BarChart3, AlertCircle } from 'lucide-react';
import { Card, CardHeader, CardContent } from '../ui/Card';
import { Button } from '../ui/Button';
import { Badge } from '../ui/Badge';
import { toast } from '../ui/toastStore';
import { fetchApi } from '../../api/client';
import { useResultsStore } from '../../store/resultsStore';

/** Metadata for a saved model from the backend. */
export interface SavedModelMetadata {
  id: string;
  name: string;
  model_type: string;
  engine: string;
  formula: string;
  training_date: string;
  metrics: Record<string, number>;
  config: Record<string, unknown>;
  file_size_bytes: number;
}

export function SavedModelsPanel() {
  const [savedModels, setSavedModels] = useState<SavedModelMetadata[]>([]);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [deleteConfirmId, setDeleteConfirmId] = useState<string | null>(null);
  const [loadingModelId, setLoadingModelId] = useState<string | null>(null);

  const importResultFromJSON = useResultsStore(s => s.importResultFromJSON);

  const fetchSavedModels = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const data = await fetchApi<SavedModelMetadata[]>('/models/saved');
      setSavedModels(data);
    } catch (err) {
      const msg = err instanceof Error ? err.message : 'Failed to load saved models';
      setError(msg);
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    fetchSavedModels();
  }, [fetchSavedModels]);

  const handleLoad = async (modelId: string) => {
    setLoadingModelId(modelId);
    try {
      const result = await fetchApi<{ status: string; results: unknown }>('/models/load', {
        method: 'POST',
        body: JSON.stringify({ model_id: modelId }),
      });
      if (result.results) {
        const imported = importResultFromJSON(result.results);
        if (imported) {
          toast.success('Model Loaded', `Model "${modelId}" loaded into results.`);
        } else {
          toast.warning('Model Loaded', `Model "${modelId}" loaded but could not parse results.`);
        }
      } else {
        toast.success('Model Loaded', `Model "${modelId}" loaded successfully.`);
      }
    } catch (err) {
      const msg = err instanceof Error ? err.message : 'Failed to load model';
      toast.error('Load Failed', msg);
    } finally {
      setLoadingModelId(null);
    }
  };

  const handleDelete = async (modelId: string) => {
    try {
      await fetchApi(`/models/saved/${modelId}`, { method: 'DELETE' });
      setSavedModels(prev => prev.filter(m => m.id !== modelId));
      toast.success('Model Deleted', `Model "${modelId}" removed.`);
    } catch (err) {
      const msg = err instanceof Error ? err.message : 'Failed to delete model';
      toast.error('Delete Failed', msg);
    } finally {
      setDeleteConfirmId(null);
    }
  };

  const formatFileSize = (bytes: number): string => {
    if (bytes < 1024) return `${bytes} B`;
    if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
    return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
  };

  const formatDate = (dateStr: string): string => {
    try {
      return new Date(dateStr).toLocaleString();
    } catch {
      return dateStr;
    }
  };

  return (
    <Card>
      <CardHeader>
        <div className="flex items-center justify-between w-full">
          <div className="flex items-center gap-2">
            <Save className="w-4 h-4 text-[var(--accent-text)]" />
            <span className="font-semibold">Saved Models</span>
            <Badge variant="default">{savedModels.length}</Badge>
          </div>
          <Button variant="ghost" size="sm" onClick={fetchSavedModels} disabled={loading}>
            <RefreshCw className={`w-4 h-4 ${loading ? 'animate-spin' : ''}`} />
          </Button>
        </div>
      </CardHeader>
      <CardContent>
        {error && (
          <div className="flex items-center gap-2 text-[var(--warning-text)] text-sm mb-4">
            <AlertCircle className="w-4 h-4 flex-shrink-0" />
            <span>{error}</span>
          </div>
        )}

        {!loading && savedModels.length === 0 && !error && (
          <div className="flex flex-col items-center justify-center py-8 text-[var(--text-muted)]">
            <Save className="w-8 h-8 mb-3 opacity-50" />
            <p className="text-sm">No saved models yet</p>
            <p className="text-xs mt-1">Save a model from the Model Details view to see it here.</p>
          </div>
        )}

        {loading && savedModels.length === 0 && (
          <div className="flex items-center justify-center py-8 text-[var(--text-muted)]">
            <RefreshCw className="w-5 h-5 animate-spin mr-2" />
            <span className="text-sm">Loading saved models...</span>
          </div>
        )}

        <div className="space-y-3">
          {savedModels.map(model => (
            <div
              key={model.id}
              className="p-3 rounded-lg bg-[var(--bg-tertiary)] border border-[var(--border-primary)] hover:border-[color-mix(in_srgb,var(--accent-text)_30%,transparent)] transition-colors"
            >
              <div className="flex items-start justify-between gap-3">
                <div className="min-w-0 flex-1">
                  <div className="flex items-center gap-2 mb-1">
                    <span className="font-medium text-sm truncate">{model.name}</span>
                    <Badge variant="default">{model.model_type}</Badge>
                  </div>
                  <div className="flex flex-wrap gap-x-4 gap-y-1 text-xs text-[var(--text-muted)]">
                    <span className="flex items-center gap-1">
                      <Clock className="w-3 h-3" />
                      {formatDate(model.training_date)}
                    </span>
                    <span>{model.engine}</span>
                    <span>{formatFileSize(model.file_size_bytes)}</span>
                  </div>
                  {model.metrics && Object.keys(model.metrics).length > 0 && (
                    <div className="flex flex-wrap gap-2 mt-2">
                      {Object.entries(model.metrics).slice(0, 4).map(([key, value]) => (
                        <span key={key} className="flex items-center gap-1 text-xs">
                          <BarChart3 className="w-3 h-3 text-[var(--accent-text)]" />
                          <span className="text-[var(--text-muted)]">{key}:</span>
                          <span className="font-mono">{typeof value === 'number' ? value.toFixed(3) : value}</span>
                        </span>
                      ))}
                    </div>
                  )}
                </div>
                <div className="flex gap-1.5 flex-shrink-0">
                  <Button
                    variant="outline"
                    size="sm"
                    onClick={() => handleLoad(model.id)}
                    disabled={loadingModelId === model.id}
                    title="Load this model into results"
                  >
                    {loadingModelId === model.id ? (
                      <RefreshCw className="w-3.5 h-3.5 animate-spin" />
                    ) : (
                      <Upload className="w-3.5 h-3.5" />
                    )}
                  </Button>
                  {deleteConfirmId === model.id ? (
                    <div className="flex gap-1">
                      <Button
                        variant="outline"
                        size="sm"
                        onClick={() => handleDelete(model.id)}
                        className="text-[var(--destructive-text)] border-[color-mix(in_srgb,var(--destructive)_30%,transparent)] hover:bg-[color-mix(in_srgb,var(--destructive)_10%,transparent)]"
                        title="Confirm delete"
                      >
                        Yes
                      </Button>
                      <Button
                        variant="ghost"
                        size="sm"
                        onClick={() => setDeleteConfirmId(null)}
                        title="Cancel"
                      >
                        No
                      </Button>
                    </div>
                  ) : (
                    <Button
                      variant="ghost"
                      size="sm"
                      onClick={() => setDeleteConfirmId(model.id)}
                      title="Delete saved model"
                    >
                      <Trash2 className="w-3.5 h-3.5 text-[var(--text-muted)] hover:text-[var(--destructive)]" />
                    </Button>
                  )}
                </div>
              </div>
            </div>
          ))}
        </div>
      </CardContent>
    </Card>
  );
}
