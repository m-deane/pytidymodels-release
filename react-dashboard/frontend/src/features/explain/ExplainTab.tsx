/**
 * Explain tab: why a fitted model predicts what it does.
 *
 * Three views, moved here from Model Details: SHAP (summary, temporal,
 * interactions), Relationships (PDP / ICE / ALE) and the Story panel. All
 * three explain the model and group chosen in "Selected Model": a Story is
 * written for that one model, never for the run's models together.
 */

import { lazy, Suspense, useEffect, useId } from 'react';
import { BarChart3, BookOpen, GitBranch, Lightbulb, Loader2, type LucideIcon } from 'lucide-react';

import { NoRunEmptyState } from '../../components/common/NoRunEmptyState';
import { SectionSkeleton } from '../../components/common/SectionSkeleton';
import { Card, CardContent } from '../../components/ui/Card';
import { Select } from '../../components/ui/Select';
import {
  useModelSelectionStore,
  viewFor,
  writeSelectionToUrl,
} from '../../store/modelSelectionStore';
import { useResultsStore } from '../../store/resultsStore';
import { RunIssuesBanner } from '../dashboard/RunIssuesBanner';
import { RelationshipsView } from './RelationshipsView';
import { ShapView } from './ShapView';
import { useExplainModel } from './useExplainModel';

const StoryTab = lazy(() => import('../story/StoryTab'));

export type ExplainView = 'shap' | 'relationships' | 'story';

const VIEW_IDS: readonly ExplainView[] = ['shap', 'relationships', 'story'];

const VIEWS: ReadonlyArray<{ id: ExplainView; label: string; icon: LucideIcon }> = [
  { id: 'shap', label: 'SHAP', icon: BarChart3 },
  { id: 'relationships', label: 'Relationships', icon: GitBranch },
  { id: 'story', label: 'Story', icon: BookOpen },
];

export function ExplainTab() {
  const modelSelectId = useId();
  const { getActiveResult, hydrated } = useResultsStore();
  const activeResult = getActiveResult() ?? null;
  // The view last shown here (or named by the link the page was opened with).
  const view = useModelSelectionStore((s) => viewFor(s, 'explain', VIEW_IDS, 'shap'));
  const setView = (next: ExplainView) => useModelSelectionStore.getState().setView('explain', next);
  const model = useExplainModel(activeResult);

  // Mirror model, group and view in the query string so a reload or a copied
  // link opens the same explanation; leaving the tab removes them.
  useEffect(() => {
    if (model.selectedKey) writeSelectionToUrl({ modelKey: model.selectedKey, view }, 'explain');
  }, [model.selectedKey, view]);
  useEffect(() => () => writeSelectionToUrl(null), []);

  const hasRun =
    !!activeResult && (activeResult.outputs.length > 0 || activeResult.modelStats.length > 0);

  if (!hasRun) {
    if (!hydrated) {
      return <SectionSkeleton variant="explain" label="Loading previous results" />;
    }
    return (
      <NoRunEmptyState
        shows="This tab shows SHAP values, PDP / ICE / ALE curves and a written story of the fitted models."
        icon={Lightbulb}
      />
    );
  }

  return (
    <div className="space-y-6" data-testid="explain-tab">
      <RunIssuesBanner result={activeResult} />

      <div className="flex flex-wrap items-end gap-4">
        <div className="min-w-0 flex-1 basis-[200px] sm:basis-[300px]">
          <label
            htmlFor={modelSelectId}
            className="block text-xs font-medium text-[var(--text-muted)] mb-1"
          >
            Selected Model
          </label>
          <Select
            id={modelSelectId}
            aria-label="Selected Model"
            options={model.options}
            value={model.selectedKey}
            onChange={(value) => model.setSelectedKey(value ?? '')}
          />
        </div>
        <div className="flex flex-wrap gap-1.5" role="group" aria-label="Explanation views">
          {VIEWS.map((entry) => {
            const isActive = view === entry.id;
            return (
              <button
                key={entry.id}
                type="button"
                onClick={() => setView(entry.id)}
                aria-current={isActive ? 'true' : undefined}
                className={`flex items-center gap-1.5 px-2.5 py-1.5 rounded-md text-xs sm:text-sm font-medium transition-colors border-l-2 focus:outline-none focus-visible:ring-2 focus-visible:ring-[var(--ring)] ${
                  isActive
                    ? 'bg-[var(--surface-2)] text-[var(--accent-text)] border-[var(--primary)]'
                    : 'bg-[var(--surface-2)] text-[var(--on-surface-muted)] hover:text-[var(--on-surface)] border-transparent'
                }`}
              >
                <entry.icon className="w-4 h-4 flex-shrink-0" aria-hidden="true" />
                <span className="whitespace-nowrap">{entry.label}</span>
              </button>
            );
          })}
        </div>
      </div>

      <Card>
        <CardContent>
          <ShapView
            active={view === 'shap'}
            activeResult={activeResult}
            modelId={model.modelId}
            group={model.group}
            coefficients={model.coefficients}
          />
          <RelationshipsView
            active={view === 'relationships'}
            activeResult={activeResult}
            modelId={model.modelId}
            group={model.group}
            coefficients={model.coefficients}
            fitKind={model.fitKind}
            formula={model.formula}
          />
          {view === 'story' && (
            <Suspense
              fallback={
                <div className="flex items-center justify-center py-12">
                  <Loader2 className="w-6 h-6 animate-spin text-[var(--accent-text)]" />
                </div>
              }
            >
              <StoryTab modelId={model.modelId} group={model.group} />
            </Suspense>
          )}
        </CardContent>
      </Card>
    </div>
  );
}
