/**
 * Live Code Preview Component
 *
 * Shows generated py-tidymodels Python code that updates reactively
 * as the user configures their workflow. Provides section navigation,
 * syntax highlighting, copy/download, and active-section highlighting.
 */

import { useMemo, useRef, useCallback, useState, useEffect } from 'react';
import { Copy, Check, Download, Code, ChevronRight, Maximize2, Minimize2, FileText, Pencil, AlertTriangle, Braces } from 'lucide-react';
import { clsx } from 'clsx';
import { useWorkflowStore } from '../../store/workflowStore';
import { generateFullScript, type CodeSection, type GeneratedScript } from '../../utils/codeGenerator';
import { toast } from '../ui/toastStore';
import { serializeConfig, parseConfigBlock } from './codeLedgerParser';
import { generateLedgerScript, parseGeneratedCode } from './codeLedgerPyParser';

// ============================================
// Syntax Highlighting (CSS-based, no deps)
// ============================================

const PY_KEYWORDS = new Set([
  'import', 'from', 'as', 'def', 'class', 'return', 'if', 'else', 'elif',
  'for', 'while', 'in', 'not', 'and', 'or', 'is', 'with', 'try', 'except',
  'finally', 'raise', 'pass', 'break', 'continue', 'yield', 'lambda', 'del',
  'global', 'nonlocal', 'assert',
]);

const PY_BUILTINS = new Set([
  'True', 'False', 'None', 'print', 'len', 'range', 'type', 'str', 'int',
  'float', 'list', 'dict', 'set', 'tuple', 'bool',
]);

/**
 * Tokenise a line of Python into spans with CSS classes.
 * This is intentionally simple and fast -- not a full parser.
 */
function highlightLine(line: string): string {
  // Handle full-line comments
  const trimmed = line.trimStart();
  if (trimmed.startsWith('#')) {
    const indent = line.length - trimmed.length;
    return ' '.repeat(indent) + `<span class="py-comment">${escapeHtml(trimmed)}</span>`;
  }

  let result = '';
  let i = 0;

  while (i < line.length) {
    // String literals (single or double quote, including triple quotes)
    if (line[i] === '"' || line[i] === "'") {
      const quote = line[i];
      const isTriple = line.slice(i, i + 3) === quote.repeat(3);
      const end = isTriple ? quote.repeat(3) : quote;
      const startIdx = i;
      i += isTriple ? 3 : 1;

      while (i < line.length) {
        if (line[i] === '\\') { i += 2; continue; }
        if (line.slice(i, i + end.length) === end) { i += end.length; break; }
        i++;
      }

      result += `<span class="py-string">${escapeHtml(line.slice(startIdx, i))}</span>`;
      continue;
    }

    // Inline comment
    if (line[i] === '#') {
      result += `<span class="py-comment">${escapeHtml(line.slice(i))}</span>`;
      break;
    }

    // Numbers
    if (/\d/.test(line[i]) && (i === 0 || /[\s=,([{+\-*/:]/.test(line[i - 1]))) {
      let numStr = '';
      while (i < line.length && /[\d.eE_]/.test(line[i])) {
        numStr += line[i];
        i++;
      }
      result += `<span class="py-number">${escapeHtml(numStr)}</span>`;
      continue;
    }

    // Words (identifiers / keywords)
    if (/[a-zA-Z_]/.test(line[i])) {
      let word = '';
      while (i < line.length && /[a-zA-Z0-9_]/.test(line[i])) {
        word += line[i];
        i++;
      }

      if (PY_KEYWORDS.has(word)) {
        result += `<span class="py-keyword">${escapeHtml(word)}</span>`;
      } else if (PY_BUILTINS.has(word)) {
        result += `<span class="py-builtin">${escapeHtml(word)}</span>`;
      } else if (i < line.length && line[i] === '(') {
        result += `<span class="py-function">${escapeHtml(word)}</span>`;
      } else {
        result += escapeHtml(word);
      }
      continue;
    }

    // Decorators / operators
    if (line[i] === '@') {
      let dec = '@';
      i++;
      while (i < line.length && /[a-zA-Z0-9_.]/.test(line[i])) {
        dec += line[i];
        i++;
      }
      result += `<span class="py-decorator">${escapeHtml(dec)}</span>`;
      continue;
    }

    result += escapeHtml(line[i]);
    i++;
  }

  return result;
}

function escapeHtml(s: string): string {
  return s
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;');
}

// ============================================
// Props
// ============================================

export interface LiveCodePreviewProps {
  /** Which workflow builder section is currently active (for highlight). */
  activeSection?: string;
  /** Whether to show the full-page expanded view. */
  expanded?: boolean;
  /** Toggle expanded view. */
  onToggleExpand?: () => void;
}

// Map workflow builder section IDs to code section IDs
const SECTION_MAP: Record<string, string> = {
  data: 'data',
  recipe: 'recipe',
  model: 'model',
  split: 'split',
  tuning: 'tuning',
  execute: 'execution',
};

// ============================================
// Component
// ============================================

export function LiveCodePreview({
  activeSection,
  expanded = false,
  onToggleExpand,
}: LiveCodePreviewProps) {
  const {
    dataConfig,
    recipes,
    models,
    workflowSetConfig,
    conformalConfig,
    timeSeriesSplitConfig,
    getSelectedFile,
    // Two-way Apply writes ONLY through these existing setters (no new path).
    setRecipes,
    setModels,
    setWorkflowSetConfig,
    setConformalConfig,
    setTimeSeriesSplitConfig,
    setDataConfig,
    modelConfig,
  } = useWorkflowStore();

  const selectedFile = getSelectedFile();
  const [copiedSection, setCopiedSection] = useState<string | null>(null);
  const [copiedAll, setCopiedAll] = useState(false);
  // P2-7: Raw view is an EXPORT-ONLY read-only mirror of the generated script.
  // It is NOT a two-way editor — there is no code→config parser (deferred).
  const [rawOpen, setRawOpen] = useState(false);
  // P2-7 (two-way / R6): "Edit as config" mode shows the round-trippable fenced
  // JSON config block. Apply runs it through `parseConfigBlock` and, ONLY on a
  // valid parse, writes through the existing store setters. A reject never
  // mutates anything.
  const [editOpen, setEditOpen] = useState(false);
  // C1 (R6 / CT-1): "Edit as Python" mode — the TRUE two-way path. It shows the
  // canonical, round-trippable generated py-tidymodels Python (fenced ledger)
  // and Apply runs it through `parseGeneratedCode`. On {ok:true} it writes
  // through the SAME existing store setters as the JSON path (no second write
  // path); on {ok:false} it rejects whole (never partial, never eval).
  const [editPyOpen, setEditPyOpen] = useState(false);
  const sectionRefs = useRef<Record<string, HTMLDivElement | null>>({});

  // The SINGLE write path shared by BOTH editing modes (JSON config block and
  // the TRUE two-way Python ledger). It only ever runs on a {ok:true} parse and
  // writes through the EXISTING store setters — there is no second write path.
  const writeLedgerConfig = useCallback(
    (c: import('./codeLedgerParser').LedgerConfig) => {
      setRecipes(c.recipes);
      setModels(c.models);
      setWorkflowSetConfig(c.workflowSetConfig);
      setConformalConfig(c.conformalConfig);
      setTimeSeriesSplitConfig(c.timeSeriesSplitConfig);
      // setDataConfig is a shallow merge, so spread the existing nanHandling
      // (which carries data-derived STATS the ledger never serializes) and
      // overlay only the two editable nanHandling fields. This preserves the
      // stats while still going through the ONE existing setter (no new path).
      setDataConfig({
        ...c.dataConfig,
        nanHandling: {
          ...dataConfig.nanHandling,
          enabled: c.dataConfig.nanHandling.enabled,
          strategy: c.dataConfig.nanHandling.strategy,
        },
      });
    },
    [
      dataConfig.nanHandling,
      setRecipes,
      setModels,
      setWorkflowSetConfig,
      setConformalConfig,
      setTimeSeriesSplitConfig,
      setDataConfig,
    ]
  );

  // JSON config-block edit path. Parse the fenced JSON, and ONLY on {ok:true}
  // write through writeLedgerConfig. A reject never mutates anything.
  const applyLedgerConfig = useCallback(
    (text: string): { ok: boolean; error?: string; line?: number } => {
      const res = parseConfigBlock(text);
      if (!res.ok) return { ok: false, error: res.error, line: res.line };
      writeLedgerConfig(res.config);
      return { ok: true };
    },
    [writeLedgerConfig]
  );

  // C1 (R6 / CT-1) TRUE two-way path. Parse the generated Python ledger via the
  // reject-never-partial, no-eval recognizer, and ONLY on {ok:true} write
  // through the SAME writeLedgerConfig setter path. A reject never mutates.
  const applyPythonLedger = useCallback(
    (text: string): { ok: boolean; error?: string; line?: number } => {
      const res = parseGeneratedCode(text);
      if (!res.ok) return { ok: false, error: res.error, line: res.line };
      writeLedgerConfig(res.config);
      return { ok: true };
    },
    [writeLedgerConfig]
  );

  // Generate the script reactively
  const generated: GeneratedScript = useMemo(
    () =>
      generateFullScript({
        dataConfig,
        recipes,
        models,
        workflowSetConfig,
        conformalConfig,
        timeSeriesSplitConfig,
        modelConfig,
        fileName: selectedFile?.name,
      }),
    [dataConfig, recipes, models, workflowSetConfig, conformalConfig, timeSeriesSplitConfig, modelConfig, selectedFile?.name]
  );

  // P2-7 two-way: the round-trippable fenced config block (current store state).
  // Reused as the seed text for "Edit as config".
  const configBlock = useMemo(
    () =>
      serializeConfig({
        recipes,
        models,
        workflowSetConfig,
        conformalConfig,
        timeSeriesSplitConfig,
        dataConfig,
      }),
    [recipes, models, workflowSetConfig, conformalConfig, timeSeriesSplitConfig, dataConfig]
  );

  // C1 TRUE two-way: the canonical, round-trippable Python ledger (current store
  // state). Reused as the seed text for "Edit as Python". This is a SEPARATE,
  // lossless emitter from the display-oriented generated script (which is
  // intentionally lossy and stays the read-only sectioned preview + Raw export).
  // generateLedgerScript emits a lossless projection and THROWS when a value
  // isn't round-trippable (or a store sub-config is absent, e.g. a partial /
  // not-yet-initialised store). Guard the eager render: null means
  // "Edit-as-Python is unavailable for this config" — the user falls back to
  // the JSON config block. (This useMemo runs on every render even though the
  // value is only consumed in Edit-Py mode, so it must never throw.)
  const pythonLedger = useMemo<string | null>(
    () => {
      try {
        return generateLedgerScript({
          recipes,
          models,
          workflowSetConfig,
          conformalConfig,
          timeSeriesSplitConfig,
          dataConfig,
        });
      } catch {
        return null;
      }
    },
    [recipes, models, workflowSetConfig, conformalConfig, timeSeriesSplitConfig, dataConfig]
  );

  // Determine which code section is "active" based on the builder section
  const activeCodeSection = activeSection ? SECTION_MAP[activeSection] : undefined;

  // Scroll to the active section when it changes
  useEffect(() => {
    if (!activeCodeSection) return;
    const el = sectionRefs.current[activeCodeSection];
    if (el) {
      el.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
    }
  }, [activeCodeSection]);

  // P2-7: ⌥R (Alt+R) toggles the export-only Raw view.
  useEffect(() => {
    const handler = (e: KeyboardEvent) => {
      if (e.altKey && (e.key === 'r' || e.key === 'R' || e.code === 'KeyR')) {
        e.preventDefault();
        setRawOpen((o) => !o);
        setEditOpen(false);
        setEditPyOpen(false);
      }
    };
    window.addEventListener('keydown', handler);
    return () => window.removeEventListener('keydown', handler);
  }, []);

  // Copy section or full code
  const copyCode = useCallback(async (code: string, sectionId?: string) => {
    try {
      await navigator.clipboard.writeText(code);
      if (sectionId) {
        setCopiedSection(sectionId);
        setTimeout(() => setCopiedSection(null), 2000);
      } else {
        setCopiedAll(true);
        setTimeout(() => setCopiedAll(false), 2000);
      }
      toast.success('Copied to clipboard');
    } catch {
      toast.error('Failed to copy');
    }
  }, []);

  // Download as .py
  const downloadScript = useCallback(() => {
    const blob = new Blob([generated.fullCode], { type: 'text/x-python' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `${workflowSetConfig.name.replace(/\s+/g, '_').toLowerCase()}_workflow.py`;
    document.body.appendChild(a);
    a.click();
    document.body.removeChild(a);
    URL.revokeObjectURL(url);
    toast.success('Downloaded .py file');
  }, [generated.fullCode, workflowSetConfig.name]);

  const visibleSections = generated.sections.filter(s => s.code.trim());

  return (
    <div className={clsx(
      'flex flex-col h-full bg-[var(--bg-primary)] border-l border-[var(--border-primary)]',
      expanded && 'fixed inset-0 z-[var(--z-modal)]'
    )}>
      {/* Header */}
      <div className="flex items-center justify-between px-3 py-2 border-b border-[var(--border-primary)] bg-[var(--bg-secondary)]">
        <div className="flex items-center gap-2">
          <Code className="w-4 h-4 text-[var(--accent-text)]" />
          <span className="text-sm font-medium text-[var(--text-primary)]">Live Code Preview</span>
        </div>
        <div className="flex items-center gap-1">
          {/* C1 (R6 / CT-1) TRUE two-way: Edit as Python — parse the generated
              py-tidymodels Python back into the builder config. */}
          <button
            onClick={() => {
              setEditPyOpen((o) => !o);
              setEditOpen(false);
              setRawOpen(false);
            }}
            className={clsx(
              'flex items-center gap-1 px-1.5 py-1 rounded text-xs font-medium transition-colors',
              editPyOpen
                ? 'bg-[var(--primary)] text-[var(--on-primary)]'
                : 'text-[var(--text-muted)] hover:bg-[var(--bg-tertiary)] hover:text-[var(--text-primary)]'
            )}
            title="Edit as Python — apply changes back to the builder by parsing the generated code (validated round-trip)"
            aria-label="Toggle editable Python mode"
            aria-pressed={editPyOpen}
          >
            <Code className="w-3.5 h-3.5" />
            <span>Edit Py</span>
          </button>
          {/* P2-7 two-way: Edit as config — reveal the editable fenced config block */}
          <button
            onClick={() => {
              setEditOpen((o) => !o);
              setEditPyOpen(false);
              setRawOpen(false);
            }}
            className={clsx(
              'flex items-center gap-1 px-1.5 py-1 rounded text-xs font-medium transition-colors',
              editOpen
                ? 'bg-[var(--primary)] text-[var(--on-primary)]'
                : 'text-[var(--text-muted)] hover:bg-[var(--bg-tertiary)] hover:text-[var(--text-primary)]'
            )}
            title="Edit as config — apply changes back to the builder (validated round-trip)"
            aria-label="Toggle editable config mode"
            aria-pressed={editOpen}
          >
            <Braces className="w-3.5 h-3.5" />
            <span>Edit JSON</span>
          </button>
          {/* P2-7: Raw ⌥R — reveal the export-only raw view */}
          <button
            onClick={() => {
              setRawOpen((o) => !o);
              setEditOpen(false);
              setEditPyOpen(false);
            }}
            className={clsx(
              'flex items-center gap-1 px-1.5 py-1 rounded text-xs font-medium transition-colors',
              rawOpen
                ? 'bg-[var(--primary)] text-[var(--on-primary)]'
                : 'text-[var(--text-muted)] hover:bg-[var(--bg-tertiary)] hover:text-[var(--text-primary)]'
            )}
            title="Show raw export view (Alt+R) — read-only, not synced"
            aria-label="Toggle raw export-only code view"
            aria-pressed={rawOpen}
          >
            <FileText className="w-3.5 h-3.5" />
            <span>Raw</span>
            <kbd className="font-mono opacity-70">⌥R</kbd>
          </button>
          <button
            onClick={() => copyCode(generated.fullCode)}
            className="p-1.5 rounded hover:bg-[var(--bg-tertiary)] text-[var(--text-muted)] hover:text-[var(--text-primary)] transition-colors"
            title="Copy full script"
            aria-label="Copy full script to clipboard"
          >
            {copiedAll ? <Check className="w-3.5 h-3.5 text-[var(--accent-text)]" /> : <Copy className="w-3.5 h-3.5" />}
          </button>
          <button
            onClick={downloadScript}
            className="p-1.5 rounded hover:bg-[var(--bg-tertiary)] text-[var(--text-muted)] hover:text-[var(--text-primary)] transition-colors"
            title="Download as .py"
            aria-label="Download Python script"
          >
            <Download className="w-3.5 h-3.5" />
          </button>
          {onToggleExpand && (
            <button
              onClick={onToggleExpand}
              className="p-1.5 rounded hover:bg-[var(--bg-tertiary)] text-[var(--text-muted)] hover:text-[var(--text-primary)] transition-colors"
              title={expanded ? 'Minimize' : 'Maximize'}
              aria-label={expanded ? 'Exit full screen code view' : 'Full screen code view'}
            >
              {expanded ? <Minimize2 className="w-3.5 h-3.5" /> : <Maximize2 className="w-3.5 h-3.5" />}
            </button>
          )}
        </div>
      </div>

      {/* C1 Edit-as-Python OR P2-7 Edit-as-config OR Raw export-only OR the
          normal sectioned ledger. The two edit modes are mutually exclusive
          (the toolbar buttons clear each other), so order does not matter. */}
      {editPyOpen ? (
        <EditConfigView
          seed={pythonLedger ?? ''}
          onApply={applyPythonLedger}
          onClose={() => setEditPyOpen(false)}
          variant="python"
        />
      ) : editOpen ? (
        <EditConfigView
          seed={configBlock}
          onApply={applyLedgerConfig}
          onClose={() => setEditOpen(false)}
          variant="json"
        />
      ) : rawOpen ? (
        <RawExportView
          code={generated.fullCode}
          onCopy={() => copyCode(generated.fullCode)}
          onClose={() => setRawOpen(false)}
        />
      ) : (
        <>
          {/* Section Navigation */}
          <div className="flex gap-1 px-3 py-1.5 border-b border-[var(--border-primary)] bg-[var(--bg-secondary)] overflow-x-auto">
            {visibleSections.map((section) => (
              <button
                key={section.sectionId}
                onClick={() => {
                  const el = sectionRefs.current[section.sectionId];
                  if (el) el.scrollIntoView({ behavior: 'smooth', block: 'start' });
                }}
                className={clsx(
                  'px-2 py-0.5 rounded text-xs font-medium whitespace-nowrap transition-colors',
                  activeCodeSection === section.sectionId
                    ? 'bg-[var(--primary)] text-[var(--on-primary)]'
                    : 'bg-[var(--bg-tertiary)] text-[var(--text-muted)] hover:text-[var(--text-primary)] hover:bg-[var(--bg-hover)]'
                )}
                aria-current={activeCodeSection === section.sectionId ? 'true' : undefined}
                aria-label={`Navigate to ${section.title} section`}
              >
                {section.title}
              </button>
            ))}
          </div>

          {/* Code Body */}
          <div className="flex-1 overflow-y-auto font-mono text-xs leading-relaxed">
            {visibleSections.map((section) => (
              <CodeBlock
                key={section.sectionId}
                section={section}
                isActive={activeCodeSection === section.sectionId}
                isCopied={copiedSection === section.sectionId}
                onCopy={() => copyCode(section.code, section.sectionId)}
                ref={(el) => { sectionRefs.current[section.sectionId] = el; }}
              />
            ))}
          </div>
        </>
      )}
    </div>
  );
}

// ============================================
// Raw Export-Only View (P2-7)
//
// Read-only mirror of the generated script for hand-export. There is NO
// code→config parser — edits here do NOT flow back to the builder config.
// The banner makes the one-way ("export only") contract explicit.
// ============================================

function RawExportView({
  code,
  onCopy,
  onClose,
}: {
  code: string;
  onCopy: () => void;
  onClose: () => void;
}) {
  return (
    <div className="flex flex-col flex-1 min-h-0">
      {/* "Not synced — export only" banner */}
      <div
        role="note"
        className="flex items-start gap-2 px-3 py-2 border-b border-[color-mix(in_srgb,var(--warning)_30%,transparent)] bg-[color-mix(in_srgb,var(--warning)_10%,transparent)]"
      >
        <FileText className="w-3.5 h-3.5 text-[var(--warning)] mt-0.5 flex-shrink-0" aria-hidden="true" />
        <div className="flex-1 min-w-0">
          <p className="text-xs font-medium text-[var(--warning-text)]">Not synced — export only</p>
          <p className="text-xs text-[var(--text-muted)] leading-snug mt-0.5">
            This is a read-only copy of the generated script for hand-editing and export.
            Changes here are <span className="font-medium">not</span> applied back to your
            workflow configuration.
          </p>
        </div>
        <div className="flex items-center gap-1 flex-shrink-0">
          <button
            onClick={onCopy}
            className="px-2 py-0.5 rounded text-xs font-medium text-[var(--text-muted)] hover:bg-[var(--bg-tertiary)] hover:text-[var(--text-primary)] transition-colors"
            aria-label="Copy raw script to clipboard"
          >
            Copy
          </button>
          <button
            onClick={onClose}
            className="px-2 py-0.5 rounded text-xs font-medium text-[var(--text-muted)] hover:bg-[var(--bg-tertiary)] hover:text-[var(--text-primary)] transition-colors"
            aria-label="Close raw export view"
          >
            Done
          </button>
        </div>
      </div>

      {/* Read-only raw code */}
      <textarea
        readOnly
        value={code}
        spellCheck={false}
        autoCapitalize="none"
        autoCorrect="off"
        aria-label="Raw generated Python script (read-only, export only)"
        className="flex-1 w-full resize-none bg-[var(--bg-primary)] text-[var(--text-primary)] font-mono text-xs leading-relaxed p-3 outline-none focus-visible:ring-2 focus-visible:ring-[var(--ring)]"
      />
    </div>
  );
}

// ============================================
// Edit-as-Config View (P2-7 two-way / R6 / CT-1)
//
// Shows the round-trippable fenced JSON config block in an editable textarea.
// Apply → parseConfigBlock → on {ok:true} write through the EXISTING store
// setters; on {ok:false} show the inline error (+ offending line) and DO NOT
// mutate. There is NO arbitrary-Python parsing and NO second write path.
// ============================================

function EditConfigView({
  seed,
  onApply,
  onClose,
  variant = 'json',
}: {
  /** The current config block (re-seeds the editor each time it's reopened). */
  seed: string;
  /** Parse + apply through existing setters; returns the parse result. */
  onApply: (text: string) => { ok: boolean; error?: string; line?: number };
  onClose: () => void;
  /** 'json' = fenced JSON config block; 'python' = generated Python ledger. */
  variant?: 'json' | 'python';
}) {
  const isPython = variant === 'python';
  const title = isPython ? 'Edit Python (two-way)' : 'Edit config (two-way)';
  const noun = isPython ? 'generated Python' : 'config block';
  const [draft, setDraft] = useState(seed);
  const [error, setError] = useState<{ message: string; line?: number } | null>(null);
  const [dirty, setDirty] = useState(false);
  // Track the seed the current draft was synced from, so we can re-seed when the
  // builder changes the underlying config WHILE the user hasn't started editing.
  const [seedSync, setSeedSync] = useState(seed);

  // React-recommended "adjust state during render" pattern (NOT an effect):
  // when the seed changes and the editor is clean, adopt the new seed so the
  // editor stays a live mirror until the user takes over.
  if (seed !== seedSync) {
    setSeedSync(seed);
    if (!dirty) {
      setDraft(seed);
      setError(null);
    }
  }

  const handleApply = useCallback(() => {
    const res = onApply(draft);
    if (res.ok) {
      setError(null);
      setDirty(false);
      toast.success('Config applied');
    } else {
      // REJECT, never partial-apply — store is untouched.
      setError({ message: res.error ?? 'Invalid config block.', line: res.line });
      toast.error('Config not applied — fix the error and retry');
    }
  }, [draft, onApply]);

  const handleRevert = useCallback(() => {
    setDraft(seed);
    setError(null);
    setDirty(false);
  }, [seed]);

  return (
    <div className="flex flex-col flex-1 min-h-0">
      {/* Explainer banner — round-trip + reject-not-partial contract */}
      <div
        role="note"
        className="flex items-start gap-2 px-3 py-2 border-b border-[var(--border)] bg-[var(--surface-2)]"
      >
        <Pencil className="w-3.5 h-3.5 text-[var(--accent-text)] mt-0.5 flex-shrink-0" aria-hidden="true" />
        <div className="flex-1 min-w-0">
          <p className="text-xs font-medium text-[var(--text-primary)]">{title}</p>
          <p className="text-xs text-[var(--text-muted)] leading-snug mt-0.5">
            Edit the {noun} below and press <span className="font-medium">Apply</span> to
            update the builder. Changes are validated first — if anything is invalid the config is
            rejected whole (never partially applied) and your builder stays as-is.
          </p>
        </div>
        <div className="flex items-center gap-1 flex-shrink-0">
          <button
            onClick={handleApply}
            disabled={!dirty}
            className={clsx(
              'px-2 py-0.5 rounded text-xs font-medium transition-colors',
              dirty
                ? 'bg-[var(--primary)] text-[var(--on-primary)] hover:bg-[var(--state-hover)]'
                : 'bg-[var(--surface)] text-[var(--text-muted)] cursor-not-allowed'
            )}
            aria-label="Apply config changes to the builder"
          >
            Apply
          </button>
          <button
            onClick={handleRevert}
            disabled={!dirty}
            className={clsx(
              'px-2 py-0.5 rounded text-xs font-medium transition-colors',
              dirty
                ? 'text-[var(--text-muted)] hover:bg-[var(--surface)] hover:text-[var(--text-primary)]'
                : 'text-[var(--text-muted)]/50 cursor-not-allowed'
            )}
            aria-label="Revert config edits"
          >
            Revert
          </button>
          <button
            onClick={onClose}
            className="px-2 py-0.5 rounded text-xs font-medium text-[var(--text-muted)] hover:bg-[var(--surface)] hover:text-[var(--text-primary)] transition-colors"
            aria-label="Close config editor"
          >
            Done
          </button>
        </div>
      </div>

      {/* Inline error — shows the offending line when the parser reports one */}
      {error && (
        <div
          role="alert"
          className="flex items-start gap-2 px-3 py-2 border-b border-[color-mix(in_srgb,var(--error)_30%,transparent)] bg-[color-mix(in_srgb,var(--error)_10%,transparent)]"
        >
          <AlertTriangle className="w-3.5 h-3.5 text-[var(--error)] mt-0.5 flex-shrink-0" aria-hidden="true" />
          <div className="flex-1 min-w-0">
            <p className="text-xs font-medium text-[var(--error-text)]">
              Config rejected{error.line !== undefined ? <> — line <span className="num">{error.line}</span></> : null}
            </p>
            <p className="text-xs text-[var(--text-muted)] leading-snug mt-0.5 break-words">
              {error.message}
            </p>
          </div>
        </div>
      )}

      {/* Editable config block */}
      <textarea
        value={draft}
        spellCheck={false}
        autoCapitalize="none"
        autoCorrect="off"
        onChange={(e) => {
          setDraft(e.target.value);
          setDirty(true);
          if (error) setError(null);
        }}
        aria-label={isPython ? 'Editable py-tidymodels Python ledger' : 'Editable py-tidymodels config block'}
        aria-invalid={error ? 'true' : undefined}
        className="flex-1 w-full resize-none bg-[var(--surface)] text-[var(--text-primary)] font-mono text-xs leading-relaxed p-3 outline-none focus-visible:ring-2 focus-visible:ring-[var(--ring)]"
      />
    </div>
  );
}

// ============================================
// Code Block Sub-Component
// ============================================

import { forwardRef } from 'react';

interface CodeBlockProps {
  section: CodeSection;
  isActive: boolean;
  isCopied: boolean;
  onCopy: () => void;
}

const CodeBlock = forwardRef<HTMLDivElement, CodeBlockProps>(
  function CodeBlock({ section, isActive, isCopied, onCopy }, ref) {
    const highlighted = useMemo(() => {
      return section.code
        .split('\n')
        .map((line) => highlightLine(line))
        .join('\n');
    }, [section.code]);

    return (
      <div
        ref={ref}
        className={clsx(
          'relative group border-b border-[var(--border-primary)] transition-colors',
          isActive &&
            'bg-[color-mix(in_srgb,var(--primary)_6%,transparent)] border-l-2 border-l-[var(--primary)]'
        )}
        style={{ transitionDuration: 'var(--motion-base)', transitionTimingFunction: 'var(--ease-standard)' }}
      >
        {/* Section Header */}
        <div className="sticky top-0 z-10 flex items-center justify-between px-3 py-1 bg-[var(--bg-tertiary)]/90 backdrop-blur-sm">
          <div className="flex items-center gap-1.5">
            <ChevronRight className="w-3 h-3 text-[var(--text-muted)]" />
            <span className="text-xs font-medium text-[var(--text-muted)] uppercase tracking-wider">
              {section.title}
            </span>
          </div>
          <button
            onClick={onCopy}
            className="shell-hit inline-flex items-center justify-center p-1 rounded hover:bg-[var(--bg-hover)] text-[var(--text-muted)] transition-opacity [@media(hover:hover)]:opacity-0 [@media(hover:hover)]:group-hover:opacity-100 focus-visible:opacity-100"
            title={`Copy ${section.title} code`}
            aria-label={`Copy ${section.title} code to clipboard`}
          >
            {isCopied ? (
              <Check className="w-3 h-3 text-[var(--accent-text)]" />
            ) : (
              <Copy className="w-3 h-3" />
            )}
          </button>
        </div>

        {/* Code with line numbers */}
        <div className="flex">
          <LineNumbers count={section.code.split('\n').length} />
          <pre className="flex-1 py-1 pr-3 overflow-x-auto">
            <code
              className="text-[var(--text-primary)]"
              dangerouslySetInnerHTML={{ __html: highlighted }}
            />
          </pre>
        </div>
      </div>
    );
  }
);

// ============================================
// Line Numbers
// ============================================

function LineNumbers({ count }: { count: number }) {
  return (
    <div
      className="select-none text-right pr-2 pl-3 py-1 text-[var(--text-muted)]/40 border-r border-[var(--border-primary)]"
      aria-hidden="true"
    >
      {Array.from({ length: count }, (_, i) => (
        <div key={i}>{i + 1}</div>
      ))}
    </div>
  );
}

// ============================================
// Syntax Highlighting Styles (injected once)
// ============================================

const STYLE_ID = 'py-syntax-highlight-styles';

if (typeof document !== 'undefined' && !document.getElementById(STYLE_ID)) {
  const style = document.createElement('style');
  style.id = STYLE_ID;
  style.textContent = `
    .py-keyword { color: #c792ea; font-weight: 600; }
    .py-builtin { color: #82aaff; }
    .py-string { color: #c3e88d; }
    .py-comment { color: #546e7a; font-style: italic; }
    .py-number { color: #f78c6c; }
    .py-function { color: #82aaff; }
    .py-decorator { color: #ffcb6b; }

    /* Light theme overrides */
    [data-theme="light"] .py-keyword { color: #7c3aed; font-weight: 600; }
    [data-theme="light"] .py-builtin { color: #2563eb; }
    [data-theme="light"] .py-string { color: #16a34a; }
    [data-theme="light"] .py-comment { color: #9ca3af; font-style: italic; }
    [data-theme="light"] .py-number { color: #ea580c; }
    [data-theme="light"] .py-function { color: #2563eb; }
    [data-theme="light"] .py-decorator { color: #d97706; }
  `;
  document.head.appendChild(style);
}
