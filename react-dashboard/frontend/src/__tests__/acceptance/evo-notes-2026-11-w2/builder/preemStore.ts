/**
 * Seeds the workflow store with the repo's real `_md/__data/preem.csv`
 * (56 monthly rows: date, seven crack-spread predictors, `target`, `totaltar`).
 * The file is read from disk and parsed by the app's own CSV parser, so the
 * builder components render against the same columns a user would upload.
 */
import { readFileSync } from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { parseCSV } from '../../../../utils/csvParser';
import { useWorkflowStore } from '../../../../store/workflowStore';

const HERE = path.dirname(fileURLToPath(import.meta.url));
export const PREEM_CSV = path.resolve(HERE, '../../../../../../../_md/__data/preem.csv');

export const PREEM_OUTCOME = 'target';
export const PREEM_DATE = 'date';
/** Two of the file's predictor columns, used where a test needs to name one. */
export const PREEM_PREDICTORS = ['new_sweet_sr_margin', 'mean_nwe_lsfo_crack_trade_month'];

/** Reset the store, load preem.csv as the selected file and assign its roles. */
export function seedPreemStore(): void {
  // The file starts with a UTF-8 byte-order mark; drop it before parsing.
  const raw = readFileSync(PREEM_CSV, 'utf8');
  const text = raw.charCodeAt(0) === 0xfeff ? raw.slice(1) : raw;
  const parsed = parseCSV(text, 1000);
  const store = useWorkflowStore.getState();
  store.resetWorkflow();
  store.addFile({
    id: 'preem-file',
    name: 'preem.csv',
    size: text.length,
    rows: parsed.rowCount,
    columns: parsed.columns.length,
    status: 'ready',
    parsedData: parsed,
    uploadedAt: new Date(),
  });
  store.setDataConfig({ selectedFileId: 'preem-file' });
  store.setColumnRole(PREEM_DATE, 'date');
  store.setColumnRole(PREEM_OUTCOME, 'outcome');
}
