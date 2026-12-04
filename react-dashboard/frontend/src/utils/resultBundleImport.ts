/**
 * R-L05: ingest `save_result_bundle` CSVs (outputs / coefficients / stats)
 * alongside the existing JSON results export.
 */
import { apiClient } from '../services/apiClient';
import type { WorkflowResult } from '../types/modelResults';
import { parseCsvToRecords } from './parseCsvToRecords';

export type ResultImportSource = 'json' | 'csv-bundle';

export type ImportResultFromJSON = (
  json: unknown,
  options?: { jobId?: string; name?: string }
) => WorkflowResult | null;

export type CsvBundleRole = 'outputs' | 'coefficients' | 'stats';

export function roleFromCsvName(name: string): CsvBundleRole | null {
  const n = name.toLowerCase();
  if (n.includes('output')) return 'outputs';
  if (n.includes('coef')) return 'coefficients';
  if (n.includes('stat')) return 'stats';
  return null;
}

export function roleFromHeaders(headers: string[]): CsvBundleRole | null {
  const h = new Set(headers.map((x) => x.toLowerCase()));
  if (h.has('actuals') || h.has('fitted') || h.has('forecast') || h.has('.pred')) {
    return 'outputs';
  }
  if (h.has('metric') && (h.has('value') || h.has('mean'))) {
    return 'stats';
  }
  if (h.has('variable') || h.has('term') || h.has('coefficient') || h.has('estimate')) {
    return 'coefficients';
  }
  return null;
}

export function classifyImportFiles(files: File[]): { json: File[]; csv: File[] } {
  const json: File[] = [];
  const csv: File[] = [];
  for (const file of files) {
    const name = file.name.toLowerCase();
    if (name.endsWith('.json') || file.type === 'application/json') {
      json.push(file);
    } else if (name.endsWith('.csv') || file.type === 'text/csv') {
      csv.push(file);
    }
  }
  return { json, csv };
}

function readFileText(file: File): Promise<string> {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(String(reader.result ?? ''));
    reader.onerror = () => reject(new Error(`Failed to read ${file.name}`));
    reader.readAsText(file);
  });
}

async function parseCsvFile(file: File): Promise<{
  role: CsvBundleRole | null;
  records: Array<Record<string, unknown>>;
}> {
  const text = await readFileText(file);
  const records = parseCsvToRecords(text);
  const headers = records[0] ? Object.keys(records[0]) : [];
  const role = roleFromCsvName(file.name) ?? roleFromHeaders(headers);
  return { role, records };
}

export async function importResultFiles(
  files: File[],
  importResultFromJSON: ImportResultFromJSON,
  sanitizeJson?: (raw: string) => string
): Promise<{ result: WorkflowResult; source: ResultImportSource } | null> {
  const { json, csv } = classifyImportFiles(files);
  if (json.length > 0) {
    const raw = await readFileText(json[0]);
    const cleaned = sanitizeJson ? sanitizeJson(raw) : raw;
    const parsed: unknown = JSON.parse(cleaned);
    const result = importResultFromJSON(parsed);
    return result ? { result, source: 'json' } : null;
  }

  if (csv.length === 0) {
    throw new Error('Choose a results JSON export or outputs/coefficients/stats CSVs.');
  }

  const frames: Partial<Record<CsvBundleRole, Array<Record<string, unknown>>>> = {};
  for (const file of csv) {
    const { role, records } = await parseCsvFile(file);
    if (!role) {
      throw new Error(
        `Could not classify "${file.name}". Name it outputs.csv, coefficients.csv, or stats.csv.`
      );
    }
    frames[role] = records;
  }

  if (!frames.outputs || frames.outputs.length === 0) {
    throw new Error('A result bundle needs outputs.csv (the observation-level frame).');
  }

  const outputs = frames.outputs;
  const coefficients = frames.coefficients || [];
  const stats = frames.stats || [];
  const jobId = `bundle-${Date.now()}`;
  const payload = {
    outputs,
    coefficients,
    stats,
    metadata: { workflowName: 'Result bundle' },
  };

  let posted = false;
  try {
    const available = await apiClient.isBackendAvailable();
    if (available) {
      await apiClient.importResultBundle({
        job_id: jobId,
        outputs,
        coefficients,
        stats,
      });
      posted = true;
    }
  } catch {
    posted = false;
  }

  const result = posted
    ? importResultFromJSON(payload, { jobId, name: 'Result bundle' })
    : importResultFromJSON(payload);
  return result ? { result, source: 'csv-bundle' } : null;
}

export type ResultImportCallbacks = {
  importResultFromJSON: ImportResultFromJSON;
  sanitizeJson?: (raw: string) => string;
  onSuccess?: (result: WorkflowResult, source: ResultImportSource) => void;
  onError?: (title: string, detail: string) => void;
};

/** Shared file-picker used by App, Orbital HUD, and the command palette. */
export function openResultImportPicker(cb: ResultImportCallbacks): void {
  const input = document.createElement('input');
  input.type = 'file';
  input.accept = '.json,.csv,application/json,text/csv';
  input.multiple = true;
  input.onchange = async (event) => {
    const files = Array.from((event.target as HTMLInputElement).files ?? []);
    if (files.length === 0) return;
    try {
      const imported = await importResultFiles(files, cb.importResultFromJSON, cb.sanitizeJson);
      if (imported) {
        cb.onSuccess?.(imported.result, imported.source);
      } else {
        cb.onError?.(
          'Import failed',
          "The file doesn't appear to be a valid results export. Try a dashboard JSON export or save_result_bundle CSVs."
        );
      }
    } catch (err) {
      const detail =
        err instanceof SyntaxError
          ? 'Invalid JSON file'
          : err instanceof Error
            ? err.message
            : 'Could not import files';
      cb.onError?.('Import failed', detail);
    }
  };
  input.click();
}
