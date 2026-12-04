/**
 * Whether the builder still holds the settings of the open run.
 *
 * 'draft' means the builder was changed (or belongs to another dataset) since
 * the open run was submitted, so builder-derived displays describe a draft and
 * not the results on screen. The open run's settings are looked up once when
 * the dashboard does not hold them yet (a run restored after a reload).
 */

import { useEffect, useMemo } from 'react';

import { serverBacked, useResultsStore } from '../../store/resultsStore';
import { claimRunLookup, useRunIdentityStore } from '../../store/runIdentityStore';
import { useWorkflowStore } from '../../store/workflowStore';
import { builderVersusRun, type BuilderVersusRun } from './builderState';
import { fetchRunConfig } from './runSettings';

export function useBuilderVersusRun(): BuilderVersusRun {
  const jobId = useResultsStore((s) => {
    const active = s.results.find((r) => r.id === s.activeResultId);
    return active && serverBacked(active) ? active.jobId ?? null : null;
  });
  const settings = useRunIdentityStore((s) => (jobId ? s.settings[jobId] : undefined));
  const dataConfig = useWorkflowStore((s) => s.dataConfig);
  const recipes = useWorkflowStore((s) => s.recipes);
  const models = useWorkflowStore((s) => s.models);
  const workflowSetConfig = useWorkflowStore((s) => s.workflowSetConfig);
  const cvConfig = useWorkflowStore((s) => s.cvConfig);
  const timeSeriesSplitConfig = useWorkflowStore((s) => s.timeSeriesSplitConfig);

  useEffect(() => {
    if (!jobId || settings || !claimRunLookup('settings', jobId)) return;
    fetchRunConfig(jobId).catch(() => {
      // Unknown settings: nothing is claimed about the builder.
    });
  }, [jobId, settings]);

  return useMemo(
    () =>
      builderVersusRun(
        { dataConfig, recipes, models, workflowSetConfig, cvConfig, timeSeriesSplitConfig },
        settings,
      ),
    [dataConfig, recipes, models, workflowSetConfig, cvConfig, timeSeriesSplitConfig, settings],
  );
}
