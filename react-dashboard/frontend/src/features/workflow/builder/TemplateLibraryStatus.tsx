import { useEffect, useState } from 'react';
import { materializeLibraryTemplate, type MaterializeResponse } from '../../../api/templates';

const LIBRARY_IDS: Record<string, string> = {
  'core-tabular': 'core_tabular',
  'hybrid-ts': 'hybrid_ts',
};

/**
 * Shows what workflowset_from_template built in this environment.
 * Applying a template still uses the static studio config.
 */
export function TemplateLibraryStatus({
  templateId,
  dateColumn,
}: {
  templateId: string;
  dateColumn: string | null;
}) {
  const libraryId = LIBRARY_IDS[templateId] ?? null;
  const [status, setStatus] = useState<MaterializeResponse | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    if (!libraryId) return undefined;
    let cancelled = false;
    materializeLibraryTemplate({
      template_id: libraryId,
      formula: 'y ~ .',
      date_col: libraryId === 'hybrid_ts' ? dateColumn || undefined : undefined,
    })
      .then((result) => {
        if (cancelled) return;
        setStatus(result);
        setError(null);
      })
      .catch((err: unknown) => {
        if (cancelled) return;
        setStatus(null);
        setError(err instanceof Error ? err.message : 'Library template unavailable');
      });
    return () => {
      cancelled = true;
    };
  }, [libraryId, dateColumn]);

  if (!libraryId) return null;
  const current = status && status.template_id === libraryId ? status : null;
  if (error && !current) {
    return (
      <p className="text-xs text-[var(--warning-text)]" data-testid="template-library-status" role="status">
        {error}
      </p>
    );
  }
  if (!current) {
    return (
      <p className="text-xs text-[var(--text-muted)]" data-testid="template-library-status" role="status">
        Checking the library template…
      </p>
    );
  }
  const modelNames = current.models.map((model) =>
    model.engine ? `${model.model_type}/${model.engine}` : model.model_type,
  );
  return (
    <p className="text-xs text-[var(--text-secondary)]" data-testid="template-library-status" role="status">
      Library: {modelNames.join(', ')}
      {current.steps.length > 0 ? ` · ${current.steps.join(', ')}` : ''}
      {current.skipped.length > 0 ? ` · skipped ${current.skipped.join('; ')}` : ''}
    </p>
  );
}
