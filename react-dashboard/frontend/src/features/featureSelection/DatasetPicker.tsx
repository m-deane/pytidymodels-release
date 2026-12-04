/**
 * Dataset source and column roles (outcome, date, group).
 *
 * The picker offers what the Data tab offers: the dataset loaded there, the
 * session's uploads, the bundled examples and the saved datasets, plus an
 * upload. Choosing one sets this page's dataset only; the workflow's dataset
 * is read, never written.
 */

import { useEffect, useMemo, useState } from 'react';
import type { ChangeEvent } from 'react';
import { listSavedDatasets, loadSavedDataset, saveDataset, type SavedDataset } from '../../api/datasets';
import { uploadFeatureSelectionFile } from '../../api/featureSelection';
import { resolvedRoles } from '../../store/columnRoles';
import { useWorkflowStore } from '../../store/workflowStore';
import { fetchExampleListing, loadExampleDataset, type ExampleDataset } from '../workflow/exampleDatasets';
import { useFeatureSelectionStore } from './featureSelectionStore';
import { PerGroupControls } from './PerGroupControls';
import {
  buildDatasetSources,
  dateOptions,
  filterDatasetSources,
  findDatasetSource,
  groupOptions,
  outcomeOptions,
  type DatasetSourceOption,
} from './helpers';

/** Picker entries above which the list gets a filter box. */
const FILTER_FROM = 12;

const SELECT_CLASS =
  'form-hit w-full rounded-md border border-[var(--border-primary)] bg-[var(--bg-primary)] px-2 py-1.5 text-sm text-[var(--text-primary)] focus:outline-none focus:ring-2 focus:ring-[var(--ring)] disabled:opacity-50';

const LABEL_CLASS = 'block text-xs font-medium uppercase tracking-wide text-[var(--text-muted)] mb-1';

export function DatasetPicker() {
  const fileId = useFeatureSelectionStore((s) => s.fileId);
  const fileName = useFeatureSelectionStore((s) => s.fileName);
  const sourceKey = useFeatureSelectionStore((s) => s.sourceKey);
  const pageUploads = useFeatureSelectionStore((s) => s.pageUploads);
  const eda = useFeatureSelectionStore((s) => s.eda);
  const edaLoading = useFeatureSelectionStore((s) => s.edaLoading);
  const outcome = useFeatureSelectionStore((s) => s.outcome);
  const dateColumn = useFeatureSelectionStore((s) => s.dateColumn);
  const groupColumn = useFeatureSelectionStore((s) => s.groupColumn);
  const setDataset = useFeatureSelectionStore((s) => s.setDataset);
  const addPageUpload = useFeatureSelectionStore((s) => s.addPageUpload);
  const markPageUploadSaved = useFeatureSelectionStore((s) => s.markPageUploadSaved);
  const setOutcome = useFeatureSelectionStore((s) => s.setOutcome);
  const setDateColumn = useFeatureSelectionStore((s) => s.setDateColumn);
  const setGroupColumn = useFeatureSelectionStore((s) => s.setGroupColumn);

  // The Data tab's datasets and roles: read only.
  const workflowFiles = useWorkflowStore((s) => s.files);
  const workflowConfig = useWorkflowStore((s) => s.dataConfig);

  const [saved, setSaved] = useState<SavedDataset[]>([]);
  const [savedError, setSavedError] = useState<string | null>(null);
  const [examples, setExamples] = useState<ExampleDataset[]>([]);
  const [examplesError, setExamplesError] = useState<string | null>(null);
  const [uploading, setUploading] = useState(false);
  const [uploadError, setUploadError] = useState<string | null>(null);
  // Off by default: an upload here is for this session unless the user asks to keep it.
  const [saveUpload, setSaveUpload] = useState(false);
  const [savingUpload, setSavingUpload] = useState(false);
  const [saveUploadError, setSaveUploadError] = useState<string | null>(null);
  const [sourceError, setSourceError] = useState<string | null>(null);
  // The entry being loaded: the picker shows it at once, not only once it is active.
  const [loadingKey, setLoadingKey] = useState<string | null>(null);
  const [filter, setFilter] = useState('');

  useEffect(() => {
    let cancelled = false;
    listSavedDatasets()
      .then((rows) => {
        if (!cancelled) setSaved(rows);
      })
      .catch((err: unknown) => {
        if (!cancelled) setSavedError(err instanceof Error ? err.message : 'Could not list saved datasets');
      });
    fetchExampleListing()
      .then((rows) => {
        if (cancelled) return;
        if (rows) setExamples(rows);
        else setExamplesError('Could not list the example datasets');
      })
      .catch((err: unknown) => {
        if (!cancelled) setExamplesError(err instanceof Error ? err.message : 'Could not list the example datasets');
      });
    return () => {
      cancelled = true;
    };
  }, []);

  const sources = useMemo(() => {
    const roles = resolvedRoles(workflowConfig);
    return buildDatasetSources({
      files: workflowFiles,
      selectedFileId: workflowConfig.selectedFileId,
      workflowRoles: { outcome: roles.outcomeColumn, date: roles.dateColumn, group: roles.groupColumn },
      pageUploads,
      examples,
      saved,
    });
  }, [workflowFiles, workflowConfig, pageUploads, examples, saved]);

  // First visit with no dataset of its own: start from the Data tab's dataset.
  const workflowSource = sources.workflow;
  useEffect(() => {
    const state = useFeatureSelectionStore.getState();
    if (state.defaultSourceTried) return;
    state.markDefaultSourceTried();
    if (state.fileId || !workflowSource?.fileId) return;
    setDataset({
      fileId: workflowSource.fileId,
      fileName: workflowSource.name,
      sourceKey: workflowSource.key,
      roles: workflowSource.roles,
    });
  }, [workflowSource, setDataset]);

  const handleUpload = async (event: ChangeEvent<HTMLInputElement>) => {
    const file = event.target.files?.[0];
    event.target.value = '';
    if (!file) return;
    setUploading(true);
    setUploadError(null);
    setSourceError(null);
    try {
      const result = await uploadFeatureSelectionFile(file, { save: saveUpload });
      addPageUpload({
        id: result.file_id,
        name: file.name,
        rows: result.rows ?? null,
        saved: result.saved ?? saveUpload,
      });
      setDataset({ fileId: result.file_id, fileName: file.name, sourceKey: `upload:${result.file_id}` });
    } catch (err) {
      setUploadError(err instanceof Error ? err.message : 'Upload failed');
    } finally {
      setUploading(false);
    }
  };

  // The active dataset when it is one of this page's session-only uploads.
  const unsavedUpload = pageUploads.find((u) => u.id === fileId && u.saved === false) ?? null;

  const saveActiveUpload = async () => {
    if (!unsavedUpload) return;
    setSavingUpload(true);
    setSaveUploadError(null);
    try {
      await saveDataset(unsavedUpload.id, unsavedUpload.name);
      markPageUploadSaved(unsavedUpload.id);
      setSaved(await listSavedDatasets());
    } catch (err) {
      setSaveUploadError(err instanceof Error ? err.message : 'Could not save the dataset');
    } finally {
      setSavingUpload(false);
    }
  };

  const chooseSource = async (option: DatasetSourceOption) => {
    setSourceError(null);
    setLoadingKey(option.key);
    try {
      let chosenId = option.fileId ?? null;
      if (option.kind === 'saved' && option.fileId) {
        chosenId = (await loadSavedDataset(option.fileId)).file_id;
      } else if (option.kind === 'example' && option.exampleName) {
        chosenId = (await loadExampleDataset(option.exampleName)).file_id;
      }
      if (!chosenId) throw new Error('This dataset has no file on the server');
      setDataset({ fileId: chosenId, fileName: option.name, sourceKey: option.key, roles: option.roles });
    } catch (err) {
      setSourceError(err instanceof Error ? err.message : 'Could not load the dataset');
    } finally {
      setLoadingKey((current) => (current === option.key ? null : current));
    }
  };

  const handleSourceChoice = (event: ChangeEvent<HTMLSelectElement>) => {
    const option = findDatasetSource(sources, event.target.value);
    if (option) void chooseSource(option);
  };

  const sourceCount =
    (sources.workflow ? 1 : 0) + sources.uploads.length + sources.examples.length + sources.saved.length;
  // Shows the entry being loaded, else the active dataset's entry while the
  // list still holds it. When the Data tab has moved on to another dataset,
  // the page's dataset is found among the session's uploads instead.
  const active = sourceKey ? findDatasetSource(sources, sourceKey) : undefined;
  const activeHolds = active && (active.fileId === undefined || active.kind === 'saved' || active.fileId === fileId);
  const activeKey = activeHolds ? active.key : (sources.uploads.find((o) => o.fileId === fileId)?.key ?? '');
  const shownKey = loadingKey ?? activeKey;
  const listed = filterDatasetSources(sources, filter, shownKey);
  const listedCount =
    (listed.workflow ? 1 : 0) + listed.uploads.length + listed.examples.length + listed.saved.length;
  const outcomes = outcomeOptions(eda);
  const dates = dateOptions(eda);
  const groups = groupOptions(eda);
  const columnsReady = Boolean(eda) && !edaLoading;

  return (
    <div className="space-y-5">
      <section className="space-y-3">
        <h3 className="text-sm font-semibold text-[var(--text-primary)]">1. Dataset</h3>
        <div>
          <label className={LABEL_CLASS} htmlFor="fs-saved">
            Choose a dataset
          </label>
          {sourceCount > FILTER_FROM && (
            <input
              type="search"
              data-testid="fs-source-filter"
              aria-label="Filter datasets"
              placeholder={`Filter ${sourceCount} datasets...`}
              value={filter}
              onChange={(e) => setFilter(e.target.value)}
              className={`${SELECT_CLASS} mb-2`}
            />
          )}
          <select
            id="fs-saved"
            data-testid="fs-source-select"
            className={SELECT_CLASS}
            value={shownKey}
            onChange={handleSourceChoice}
            disabled={sourceCount === 0}
          >
            <option value="">
              {sourceCount === 0
                ? 'No datasets yet'
                : filter && listedCount === (listed.workflow ? 1 : 0)
                  ? 'No dataset matches the filter'
                  : 'Choose a dataset...'}
            </option>
            {sources.workflow && (
              <optgroup label="Data tab">
                <option value={sources.workflow.key}>{sources.workflow.label}</option>
              </optgroup>
            )}
            {listed.uploads.length > 0 && (
              <optgroup label="Uploaded this session">
                {listed.uploads.map((o) => (
                  <option key={o.key} value={o.key}>
                    {o.label}
                  </option>
                ))}
              </optgroup>
            )}
            {listed.examples.length > 0 && (
              <optgroup label="Example datasets">
                {listed.examples.map((o) => (
                  <option key={o.key} value={o.key}>
                    {o.label}
                  </option>
                ))}
              </optgroup>
            )}
            {listed.saved.length > 0 && (
              <optgroup label="Saved datasets">
                {listed.saved.map((o) => (
                  <option key={o.key} value={o.key}>
                    {o.label}
                  </option>
                ))}
              </optgroup>
            )}
          </select>
          {examplesError && <p className="mt-1 text-xs text-[var(--destructive-text)]">{examplesError}</p>}
          {savedError && <p className="mt-1 text-xs text-[var(--destructive-text)]">{savedError}</p>}
          {sourceError && <p className="mt-1 text-xs text-[var(--destructive-text)]">{sourceError}</p>}
        </div>
        <div>
          <label className={LABEL_CLASS} htmlFor="fs-upload">
            Or upload CSV or Parquet
          </label>
          <input
            id="fs-upload"
            type="file"
            accept=".csv,.parquet,.pq,text/csv"
            disabled={uploading}
            onChange={handleUpload}
            className="form-hit block w-full text-sm text-[var(--text-secondary)] file:mr-3 file:rounded-md file:border-0 file:bg-[var(--bg-tertiary)] file:px-3 file:py-1.5 file:text-sm file:text-[var(--text-primary)]"
          />
          <label className="mt-2 flex items-center gap-2 text-xs text-[var(--text-secondary)]">
            <input
              type="checkbox"
              data-testid="fs-upload-save"
              checked={saveUpload}
              disabled={uploading}
              onChange={(e) => setSaveUpload(e.target.checked)}
              className="h-4 w-4"
            />
            Also save to my datasets
          </label>
          <p className="mt-1 text-xs text-[var(--text-muted)]" data-testid="fs-upload-save-note">
            {saveUpload
              ? 'The upload is added to Saved datasets here and on the Data tab.'
              : 'Unticked, the upload is for this session only and is not added to Saved datasets.'}
          </p>
          {uploading && <p className="mt-1 text-xs text-[var(--text-muted)]">Uploading...</p>}
          {uploadError && <p className="mt-1 text-xs text-[var(--destructive-text)]">{uploadError}</p>}
        </div>
        {fileId && (
          <p className="text-xs text-[var(--text-muted)]">
            Active: <span className="font-medium text-[var(--text-secondary)]">{fileName ?? fileId}</span>
          </p>
        )}
        {unsavedUpload && (
          <div className="flex flex-wrap items-center gap-2 text-xs text-[var(--text-muted)]" data-testid="fs-unsaved-upload">
            <span>This upload is for this session only.</span>
            <button
              type="button"
              data-testid="fs-save-upload"
              onClick={() => void saveActiveUpload()}
              disabled={savingUpload}
              className="rounded-md border border-[var(--border-primary)] px-2 py-1 text-xs text-[var(--text-primary)] hover:bg-[var(--bg-tertiary)] disabled:opacity-50"
            >
              {savingUpload ? 'Saving...' : 'Save to my datasets'}
            </button>
            {saveUploadError && <span className="text-[var(--destructive-text)]">{saveUploadError}</span>}
          </div>
        )}
      </section>

      <section className="space-y-3">
        <h3 className="text-sm font-semibold text-[var(--text-primary)]">2. Column roles</h3>
        {!fileId && (
          <p className="text-xs text-[var(--text-muted)]">Load a dataset to choose columns.</p>
        )}
        {fileId && edaLoading && (
          <p className="text-xs text-[var(--text-muted)]">Profiling columns...</p>
        )}
        {fileId && !edaLoading && !eda && (
          <p className="text-xs text-[var(--destructive-text)]">Column profile unavailable; see the EDA panel.</p>
        )}
        {columnsReady && eda && (
          <>
            <div>
              <label className={LABEL_CLASS} htmlFor="fs-outcome">
                Outcome (numeric)
              </label>
              <select
                id="fs-outcome"
                data-testid="fs-outcome-select"
                className={SELECT_CLASS}
                value={outcome ?? ''}
                onChange={(e) => setOutcome(e.target.value || null)}
              >
                <option value="">Choose an outcome...</option>
                {outcomes.map((c) => (
                  <option key={c} value={c}>
                    {c}
                  </option>
                ))}
              </select>
              {outcomes.length === 0 && (
                <p className="mt-1 text-xs text-[var(--warning-text)]">No numeric columns found.</p>
              )}
            </div>
            <div>
              <label className={LABEL_CLASS} htmlFor="fs-date">
                Date column (optional, auto-excluded from predictors)
              </label>
              <select
                id="fs-date"
                className={SELECT_CLASS}
                value={dateColumn ?? ''}
                onChange={(e) => setDateColumn(e.target.value || null)}
              >
                <option value="">None</option>
                {dates.map((c) => (
                  <option key={c} value={c}>
                    {c}
                  </option>
                ))}
              </select>
            </div>
            <div>
              <label className={LABEL_CLASS} htmlFor="fs-group">
                Group column (optional, panel data)
              </label>
              <select
                id="fs-group"
                className={SELECT_CLASS}
                value={groupColumn ?? ''}
                onChange={(e) => setGroupColumn(e.target.value || null)}
              >
                <option value="">None</option>
                {groups.map((c) => (
                  <option key={c} value={c}>
                    {c}
                  </option>
                ))}
              </select>
            </div>
            <PerGroupControls />
          </>
        )}
      </section>
    </div>
  );
}

export default DatasetPicker;
