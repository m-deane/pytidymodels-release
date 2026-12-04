/**
 * TemplateTransfer: the "Export templates" and "Import templates" controls
 * shared by the template managers and the Recipes page.
 *
 * Export downloads the user's saved templates of the given kinds as one JSON
 * file. Import reads a file the user picks, validates it (see
 * templateTransfer.ts) and adds every template in it, whatever its kind; a
 * malformed file is refused with the reason and changes nothing.
 *
 * `variant="menu"` renders two `role="menuitem"` rows for a template menu.
 * `variant="rows"` renders the same two rows as plain buttons, for a menu
 * whose menu items are only the templates themselves. `variant="buttons"`
 * renders two buttons and the result line beside them.
 */
import { useRef, useState } from 'react';
import { Download, Upload } from 'lucide-react';
import { toast } from '../../components/ui/toastStore';
import {
  MAX_TEMPLATES_FILE_BYTES,
  TRANSFER_KINDS,
  buildTemplatesFile,
  describeImport,
  importTemplates,
  parseTemplatesFile,
  templatesFileName,
  type TransferKind,
} from './templateTransfer';

export interface TemplateTransferProps {
  /** Kinds written by Export. Import always takes every kind in the file. */
  kinds?: readonly TransferKind[];
  variant?: 'menu' | 'rows' | 'buttons';
  /** Called after templates were added, so the host can refresh its list. */
  onImported?: () => void;
}

type Result = { ok: boolean; text: string } | null;

function readFileText(file: File): Promise<string> {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(String(reader.result ?? ''));
    reader.onerror = () => reject(reader.error ?? new Error('The file could not be read.'));
    reader.readAsText(file);
  });
}

const MENU_ROW =
  'flex w-full items-center gap-1.5 rounded px-2 py-1.5 text-left text-xs text-[var(--text-secondary)] hover:bg-[var(--bg-hover)] focus:outline-none focus-visible:ring-2 focus-visible:ring-[var(--ring)]';
const BUTTON =
  'shell-hit inline-flex items-center gap-1.5 rounded-md border border-[var(--border-primary)] bg-[var(--bg-primary)] px-2.5 py-1.5 text-xs font-medium text-[var(--text-primary)] hover:bg-[var(--bg-hover)] focus:outline-none focus-visible:ring-2 focus-visible:ring-[var(--ring)]';

export function TemplateTransfer({
  kinds = TRANSFER_KINDS,
  variant = 'menu',
  onImported,
}: TemplateTransferProps): React.JSX.Element {
  const inputRef = useRef<HTMLInputElement>(null);
  const [result, setResult] = useState<Result>(null);

  const report = (next: { ok: boolean; text: string }): void => {
    setResult(next);
    if (next.ok) toast.success(next.text);
    else toast.error(next.text);
  };

  const onExport = (): void => {
    const file = buildTemplatesFile(kinds);
    if (file.templates.length === 0) {
      report({ ok: false, text: 'There are no saved templates to export yet.' });
      return;
    }
    const blob = new Blob([JSON.stringify(file, null, 2)], { type: 'application/json' });
    const url = URL.createObjectURL(blob);
    const anchor = document.createElement('a');
    anchor.href = url;
    anchor.download = templatesFileName();
    document.body.appendChild(anchor);
    anchor.click();
    anchor.remove();
    URL.revokeObjectURL(url);
    report({
      ok: true,
      text: `Exported ${file.templates.length} ${file.templates.length === 1 ? 'template' : 'templates'}.`,
    });
  };

  const onFile = async (event: React.ChangeEvent<HTMLInputElement>): Promise<void> => {
    const file = event.target.files?.[0];
    // Clear the input so picking the same file again fires a change.
    event.target.value = '';
    if (!file) return;
    if (file.size > MAX_TEMPLATES_FILE_BYTES) {
      report({ ok: false, text: 'This file was not imported. It is larger than 5 MB.' });
      return;
    }
    let text: string;
    try {
      text = await readFileText(file);
    } catch {
      report({ ok: false, text: 'This file was not imported. It could not be read.' });
      return;
    }
    const parsed = parseTemplatesFile(text);
    if (!parsed.ok) {
      report({ ok: false, text: parsed.error });
      return;
    }
    const summary = importTemplates(parsed.templates);
    report({ ok: true, text: describeImport(summary) });
    onImported?.();
  };

  const inMenu = variant !== 'buttons';
  const itemRole = variant === 'menu' ? 'menuitem' : undefined;
  const rowClass = inMenu ? MENU_ROW : BUTTON;
  return (
    <div
      role={inMenu ? 'none' : undefined}
      data-testid="template-transfer"
      className={
        inMenu
          ? 'mt-1 border-t border-[var(--border-secondary)] pt-1'
          : 'flex flex-wrap items-center gap-2'
      }
    >
      <button
        type="button"
        role={itemRole}
        data-testid="templates-export"
        onClick={onExport}
        className={rowClass}
      >
        <Download className="h-3.5 w-3.5 shrink-0" aria-hidden="true" />
        Export templates
      </button>
      <button
        type="button"
        role={itemRole}
        data-testid="templates-import"
        onClick={() => inputRef.current?.click()}
        className={rowClass}
      >
        <Upload className="h-3.5 w-3.5 shrink-0" aria-hidden="true" />
        Import templates
      </button>
      <input
        ref={inputRef}
        type="file"
        accept="application/json,.json"
        data-testid="templates-import-input"
        aria-label="Templates file to import"
        tabIndex={-1}
        onChange={(e) => void onFile(e)}
        className="sr-only"
      />
      {!inMenu && (
        <p
          role="status"
          data-testid="templates-transfer-result"
          className={
            result && !result.ok
              ? 'min-w-0 basis-full text-xs text-[var(--destructive-text)]'
              : 'min-w-0 basis-full text-xs text-[var(--text-muted)]'
          }
        >
          {result?.text ?? ''}
        </p>
      )}
    </div>
  );
}
