/**
 * A run's settings: what the builder held when the run was submitted, putting
 * the run's dataset back on the Data tab, and loading the settings back into
 * the builder.
 *
 * A run submitted from the builder carries a snapshot of the builder's state
 * (`builder_state`), stored with its results. Runs saved before that carry
 * none, so only their dataset can be restored.
 */

import { getRunConfig, type RunConfigResponse } from '../../api/experiments';
import { useRunIdentityStore } from '../../store/runIdentityStore';
import { useWorkflowStore } from '../../store/workflowStore';
import { BUILDER_STATE_KEYS, usableBuilderState } from './builderState';

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value);
}

/** Record what a run was submitted with, for the label and the comparison above. */
export function rememberRunConfig(config: RunConfigResponse): void {
  useRunIdentityStore.getState().setSettings(config.job_id, {
    dataFileId: config.data_file_id,
    builderState: config.builder_state,
  });
}

/** A run's stored settings, fetched once and remembered. */
export async function fetchRunConfig(jobId: string): Promise<RunConfigResponse> {
  const config = await getRunConfig(jobId);
  rememberRunConfig(config);
  return config;
}

export type DatasetRestore =
  /** The run's dataset already was the Data tab's dataset. */
  | 'already_selected'
  /** The run's dataset is now the Data tab's dataset; the builder was reset for it. */
  | 'selected'
  /** The run did not record its data file. */
  | 'not_recorded'
  /** The server no longer has the run's data file. */
  | 'not_available';

function roleColumns(config: Record<string, unknown> | null): Array<['outcome' | 'date' | 'group', string]> {
  const roles = config && isRecord(config.column_roles) ? config.column_roles : null;
  if (!roles) return [];
  const pairs: Array<['outcome' | 'date' | 'group', unknown]> = [
    ['outcome', roles.target],
    ['date', roles.date],
    ['group', roles.group],
  ];
  return pairs.filter((pair): pair is ['outcome' | 'date' | 'group', string] => typeof pair[1] === 'string' && pair[1] !== '');
}

/**
 * Make the run's dataset the Data tab's dataset. Switching dataset resets the
 * builder exactly as loading a dataset on the Data tab does; the outcome, date
 * and group columns are then set from the run when it stored them.
 */
export async function restoreRunDataset(config: RunConfigResponse): Promise<DatasetRestore> {
  const fileId = config.data_file_id;
  if (!fileId) return 'not_recorded';
  const workflow = useWorkflowStore.getState();
  const selected = workflow.dataConfig.selectedFileId === fileId;
  if (selected && workflow.getSelectedFile()?.parsedData) return 'already_selected';
  if (!config.data_file_available) return 'not_available';

  if (!workflow.files.some((file) => file.id === fileId)) {
    workflow.addFile({
      id: fileId,
      name: config.data_file_name ?? fileId,
      size: 0,
      rows: 0,
      columns: 0,
      status: 'processing',
      uploadedAt: new Date(),
    });
  }
  if (!selected) {
    workflow.resetWorkflowForNewData(true);
    useWorkflowStore.getState().setDataConfig({ selectedFileId: fileId });
  }
  await useWorkflowStore.getState().rehydrateDataset();

  const loaded = useWorkflowStore.getState();
  const parsed = loaded.files.find((file) => file.id === fileId)?.parsedData;
  if (loaded.dataConfig.selectedFileId !== fileId || !parsed) return 'not_available';
  if (!selected) {
    for (const [role, column] of roleColumns(config.config)) {
      if (parsed.columns.includes(column)) useWorkflowStore.getState().setColumnRole(column, role);
    }
  }
  return selected ? 'already_selected' : 'selected';
}

export type SettingsRestore =
  /** The builder now holds the run's settings. */
  | { outcome: 'loaded'; dataset: DatasetRestore }
  /** The run stored no settings (an older run); only its dataset was restored. */
  | { outcome: 'dataset_only'; dataset: DatasetRestore }
  /** The run's dataset could not be put back, so the builder was left as it was. */
  | { outcome: 'no_dataset'; dataset: DatasetRestore };

/**
 * Put a run's settings into the builder: its dataset, then every builder
 * slice the run stored. The run's results are not touched. Settings are only
 * loaded onto the run's own dataset: without it the builder is left alone,
 * because recipes and roles naming another file's columns could not run.
 */
export async function loadRunSettings(jobId: string): Promise<SettingsRestore> {
  const config = await fetchRunConfig(jobId);
  const dataset = await restoreRunDataset(config);
  if (dataset !== 'selected' && dataset !== 'already_selected') return { outcome: 'no_dataset', dataset };
  const usable = usableBuilderState(config.builder_state);
  if (Object.keys(usable).length === 0) return { outcome: 'dataset_only', dataset };

  useWorkflowStore.setState((state) => {
    const next: Record<string, unknown> = {};
    for (const key of BUILDER_STATE_KEYS) {
      const value = usable[key];
      if (value === undefined) continue;
      next[key] = Array.isArray(value)
        ? value
        : { ...(state[key] as unknown as Record<string, unknown>), ...(value as Record<string, unknown>) };
    }
    if (isRecord(next.dataConfig)) {
      next.dataConfig = { ...next.dataConfig, selectedFileId: config.data_file_id };
    }
    return next;
  });
  // The store's own setters give restored recipes and models unique ids.
  const restored = useWorkflowStore.getState();
  restored.setRecipes(restored.recipes);
  restored.setModels(useWorkflowStore.getState().models);
  return { outcome: 'loaded', dataset };
}
