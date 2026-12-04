/**
 * FormulaBuilder - Visual formula generation and selection
 *
 * Provides controls for outcome/predictor selection, generation mode,
 * and options like interactions and polynomials. Displays generated
 * formulas with select/deselect for workflow integration.
 */

import { useState, useEffect, useCallback, useRef } from 'react';
import {
  Variable,
  Loader2,
  AlertCircle,
  ChevronDown,
  ChevronUp,
  Check,
  X as _X,
  Sparkles,
  FileText,
} from 'lucide-react';
import { Card } from '../ui/Card';
import { generateFormulas, getFormulaTemplates } from '../../api/formula';
import type { FormulaGenerateResult, FormulaTemplate } from '../../types';

type GenerationMode = 'combination' | 'positional' | 'leave_out';

interface FormulaBuilderProps {
  columns: string[];
  onFormulasSelected: (formulas: string[]) => void;
}

export default function FormulaBuilder({ columns, onFormulasSelected }: FormulaBuilderProps) {
  // Core state
  const [outcome, setOutcome] = useState('');
  const [selectedPredictors, setSelectedPredictors] = useState<string[]>([]);
  const [mode, setMode] = useState<GenerationMode>('combination');

  // Options
  const [showOptions, setShowOptions] = useState(false);
  // H-P0-9: Templates popover state (tap to open; outside pointerdown / Escape close).
  const [templatesOpen, setTemplatesOpen] = useState(false);
  const templatesRef = useRef<HTMLDivElement | null>(null);
  useEffect(() => {
    if (!templatesOpen) return;
    const onDown = (e: PointerEvent) => {
      if (templatesRef.current && !templatesRef.current.contains(e.target as Node)) setTemplatesOpen(false);
    };
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') setTemplatesOpen(false);
    };
    document.addEventListener('pointerdown', onDown);
    document.addEventListener('keydown', onKey);
    return () => {
      document.removeEventListener('pointerdown', onDown);
      document.removeEventListener('keydown', onKey);
    };
  }, [templatesOpen]);
  const [includeInteractions, setIncludeInteractions] = useState(false);
  const [minPredictors, setMinPredictors] = useState(1);
  const [maxPredictors, setMaxPredictors] = useState<number | undefined>(undefined);

  // Results
  const [result, setResult] = useState<FormulaGenerateResult | null>(null);
  const [selectedFormulas, setSelectedFormulas] = useState<Set<string>>(new Set());
  const [templates, setTemplates] = useState<FormulaTemplate[]>([]);

  // UI state
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  // Available predictors (exclude outcome)
  const availablePredictors = columns.filter((c) => c !== outcome);

  // Load templates on mount
  useEffect(() => {
    getFormulaTemplates()
      .then(setTemplates)
      .catch(() => {
        setTemplates([
          { name: 'All Predictors', formula: 'y ~ .', description: 'Use all available columns' },
          { name: 'Simple Additive', formula: 'y ~ x1 + x2', description: 'Two-predictor model' },
        ]);
      });
  }, []);

  // Auto-select first column as outcome when columns load
  useEffect(() => {
    if (columns.length > 0 && !outcome) {
      setOutcome(columns[0]);
    }
  }, [columns, outcome]);

  // Clear selected predictors when outcome changes
  useEffect(() => {
    setSelectedPredictors((prev) => prev.filter((p) => p !== outcome));
  }, [outcome]);

  const togglePredictor = useCallback((col: string) => {
    setSelectedPredictors((prev) =>
      prev.includes(col) ? prev.filter((p) => p !== col) : [...prev, col]
    );
  }, []);

  const selectAllPredictors = useCallback(() => {
    setSelectedPredictors(availablePredictors);
  }, [availablePredictors]);

  const clearPredictors = useCallback(() => {
    setSelectedPredictors([]);
  }, []);

  const handleGenerate = useCallback(async () => {
    if (!outcome) {
      setError('Please select an outcome variable');
      return;
    }
    if (selectedPredictors.length === 0) {
      setError('Please select at least one predictor');
      return;
    }

    setLoading(true);
    setError(null);

    try {
      const generateResult = await generateFormulas({
        outcome,
        predictors: selectedPredictors,
        mode,
        min_predictors: minPredictors,
        max_predictors: maxPredictors,
        include_interactions: includeInteractions,
      });
      setResult(generateResult);
      // Auto-select all generated formulas
      setSelectedFormulas(new Set(generateResult.formulas));
    } catch (err) {
      const message = err instanceof Error ? err.message : 'Failed to generate formulas';
      setError(message);
      setResult(null);
    } finally {
      setLoading(false);
    }
  }, [
    outcome,
    selectedPredictors,
    mode,
    minPredictors,
    maxPredictors,
    includeInteractions,
  ]);

  const toggleFormula = useCallback((formula: string) => {
    setSelectedFormulas((prev) => {
      const next = new Set(prev);
      if (next.has(formula)) {
        next.delete(formula);
      } else {
        next.add(formula);
      }
      return next;
    });
  }, []);

  const selectAllFormulas = useCallback(() => {
    if (result) {
      setSelectedFormulas(new Set(result.formulas));
    }
  }, [result]);

  const clearFormulas = useCallback(() => {
    setSelectedFormulas(new Set());
  }, []);

  const handleUseSelected = useCallback(() => {
    onFormulasSelected(Array.from(selectedFormulas));
  }, [selectedFormulas, onFormulasSelected]);

  const handleUseTemplate = useCallback(
    (template: FormulaTemplate) => {
      // Replace placeholder outcome with actual outcome
      const formula = outcome
        ? template.formula.replace(/^y(?=\s*~)/, outcome)
        : template.formula;
      onFormulasSelected([formula]);
    },
    [outcome, onFormulasSelected]
  );

  const modeDescriptions: Record<GenerationMode, string> = {
    combination: 'Generate all subsets of selected predictors',
    leave_out: 'Systematically leave out each predictor',
    positional: 'Cartesian product from position-mapped candidates',
  };

  return (
    <Card title="Formula Builder" className="w-full">
      <div className="space-y-4">
        {/* Outcome Variable */}
        <div className="flex flex-col gap-1">
          <label
            htmlFor="formula-outcome"
            className="text-xs font-medium text-[var(--on-surface-muted)]"
          >
            Outcome Variable
          </label>
          <select
            id="formula-outcome"
            value={outcome}
            onChange={(e) => setOutcome(e.target.value)}
            className="w-full max-w-xs rounded-md border border-[var(--border)] bg-[var(--surface)] px-3 py-1.5 text-sm text-[var(--on-surface)] focus:outline-none focus:ring-2 focus:ring-[var(--primary)]"
          >
            <option value="">Select outcome...</option>
            {columns.map((col) => (
              <option key={col} value={col}>
                {col}
              </option>
            ))}
          </select>
        </div>

        {/* Predictor Selection */}
        <div className="flex flex-col gap-1">
          <div className="flex items-center justify-between">
            <label className="text-xs font-medium text-[var(--on-surface-muted)] tabular-nums">
              Predictors ({selectedPredictors.length}/{availablePredictors.length})
            </label>
            <div className="flex gap-2">
              <button
                onClick={selectAllPredictors}
                className="text-xs text-[var(--accent-text)] hover:text-[var(--primary-hover)] transition-colors"
              >
                Select All
              </button>
              <button
                onClick={clearPredictors}
                className="text-xs text-[var(--on-surface-muted)] hover:text-[var(--on-surface)] transition-colors"
              >
                Clear
              </button>
            </div>
          </div>
          <div className="flex flex-wrap gap-1.5 rounded-md border border-[var(--border)] bg-[var(--surface-2)] p-2 max-h-32 overflow-y-auto">
            {availablePredictors.length === 0 ? (
              <span className="text-xs text-[var(--on-surface-muted)] italic">
                Select an outcome variable first
              </span>
            ) : (
              availablePredictors.map((col) => {
                const isSelected = selectedPredictors.includes(col);
                return (
                  <button
                    key={col}
                    onClick={() => togglePredictor(col)}
                    className={`inline-flex items-center gap-1 rounded px-2 py-0.5 text-xs font-medium transition-colors ${
                      isSelected
                        ? 'bg-[var(--primary)] text-[var(--on-primary)] border border-[var(--primary)]'
                        : 'bg-[var(--surface)] text-[var(--on-surface-muted)] border border-[var(--border)] hover:border-[var(--border-strong)]'
                    }`}
                  >
                    {isSelected && <Check className="h-3 w-3" />}
                    {col}
                  </button>
                );
              })
            )}
          </div>
        </div>

        {/* Mode Selector */}
        <div className="flex flex-col gap-1">
          <label className="text-xs font-medium text-[var(--on-surface-muted)]">Generation Mode</label>
          <div className="flex gap-2">
            {(['combination', 'leave_out'] as const).map((m) => (
              <button
                key={m}
                onClick={() => setMode(m)}
                className={`rounded-md px-3 py-1.5 text-xs font-medium transition-colors ${
                  mode === m
                    ? 'bg-[var(--primary)] text-[var(--on-primary)]'
                    : 'bg-[var(--surface-2)] text-[var(--on-surface-muted)] border border-[var(--border)] hover:border-[var(--border-strong)]'
                }`}
              >
                {m === 'combination' ? 'All Combinations' : m === 'leave_out' ? 'Leave-One-Out' : m}
              </button>
            ))}
          </div>
          <p className="text-xs text-[var(--on-surface-muted)]">{modeDescriptions[mode]}</p>
        </div>

        {/* Advanced Options */}
        <div>
          <button
            onClick={() => setShowOptions(!showOptions)}
            className="flex items-center gap-1 text-xs font-medium text-[var(--on-surface-muted)] hover:text-[var(--on-surface)] transition-colors"
          >
            {showOptions ? <ChevronUp className="h-3.5 w-3.5" /> : <ChevronDown className="h-3.5 w-3.5" />}
            Advanced Options
          </button>

          {showOptions && (
            <div className="mt-2 grid grid-cols-2 gap-3 rounded-md border border-[var(--border)] bg-[var(--surface-2)] p-3">
              {/* Include Interactions */}
              <label className="flex items-center gap-2 text-xs text-[var(--on-surface-muted)] cursor-pointer">
                <input
                  type="checkbox"
                  checked={includeInteractions}
                  onChange={(e) => setIncludeInteractions(e.target.checked)}
                  className="rounded border-[var(--border)] text-[var(--primary)] focus:ring-[var(--primary)]"
                />
                Include Interactions
              </label>

              {/* Min Predictors */}
              <div className="flex flex-col gap-1">
                <label className="text-xs text-[var(--on-surface-muted)]">Min Predictors</label>
                <input
                  type="number"
                  min={1}
                  max={selectedPredictors.length || 1}
                  value={minPredictors}
                  onChange={(e) => setMinPredictors(Math.max(1, parseInt(e.target.value) || 1))}
                  className="rounded-md border border-[var(--border)] bg-[var(--surface)] px-2 py-1 text-xs text-[var(--on-surface)] w-20 tabular-nums"
                />
              </div>

              {/* Max Predictors */}
              <div className="flex flex-col gap-1 col-span-2">
                <label className="text-xs text-[var(--on-surface-muted)]">
                  Max Predictors (blank = no limit)
                </label>
                <input
                  type="number"
                  min={minPredictors}
                  max={selectedPredictors.length || undefined}
                  value={maxPredictors ?? ''}
                  onChange={(e) => {
                    const val = parseInt(e.target.value);
                    setMaxPredictors(isNaN(val) ? undefined : Math.max(minPredictors, val));
                  }}
                  placeholder="No limit"
                  className="rounded-md border border-[var(--border)] bg-[var(--surface)] px-2 py-1 text-xs text-[var(--on-surface)] w-32 tabular-nums"
                />
              </div>
            </div>
          )}
        </div>

        {/* Generate Button */}
        <div className="flex items-center gap-3">
          <button
            onClick={handleGenerate}
            disabled={loading || !outcome || selectedPredictors.length === 0}
            className="flex items-center gap-2 rounded-md bg-[var(--primary)] px-4 py-1.5 text-sm font-medium text-[var(--on-primary)] hover:bg-[var(--primary-hover)] disabled:opacity-50 disabled:cursor-not-allowed transition-colors"
          >
            {loading ? (
              <Loader2 className="h-4 w-4 animate-spin" />
            ) : (
              <Sparkles className="h-4 w-4" />
            )}
            {loading ? 'Generating...' : 'Generate Formulas'}
          </button>

          {/* Template button */}
          {templates.length > 0 && (
            // H-P0-9: state-driven popover. Touch has no hover, so it opens on
            // tap (aria-expanded) and closes on an outside pointerdown or Escape.
            // Hover still opens it as an extra under (hover: hover) via CSS.
            <div className="relative group" ref={templatesRef}>
              <button
                type="button"
                onClick={() => setTemplatesOpen((v) => !v)}
                aria-expanded={templatesOpen}
                aria-haspopup="true"
                aria-controls="formula-templates-menu"
                className="shell-hit flex items-center gap-1 rounded-md border border-[var(--border)] px-3 py-1.5 text-xs text-[var(--on-surface-muted)] hover:text-[var(--on-surface)] transition-colors"
              >
                <FileText className="h-3.5 w-3.5" />
                Templates
              </button>
              <div
                id="formula-templates-menu"
                className={`absolute left-0 top-full mt-1 z-10 w-64 max-h-80 overflow-y-auto overscroll-contain rounded-md border border-[var(--border)] bg-[var(--surface)] shadow-lg ${templatesOpen ? 'block' : 'hidden [@media(hover:hover)]:group-hover:block'}`}
              >
                {templates.map((tmpl) => (
                  <button
                    key={tmpl.name}
                    onClick={() => { handleUseTemplate(tmpl); setTemplatesOpen(false); }}
                    className="block w-full text-left px-3 py-2 text-xs hover:bg-[var(--state-hover)] transition-colors border-b border-[var(--border)] last:border-b-0"
                  >
                    <span className="font-medium text-[var(--on-surface)]">{tmpl.name}</span>
                    <span className="block text-[var(--on-surface-muted)] mt-0.5">
                      <code className="text-[var(--accent-text)]">{tmpl.formula}</code>
                      {' - '}
                      {tmpl.description}
                    </span>
                  </button>
                ))}
              </div>
            </div>
          )}
        </div>

        {/* Error display */}
        {error && (
          <div className="flex items-center gap-2 rounded-md border border-[var(--destructive)] bg-[var(--surface)] px-3 py-2 text-sm text-[var(--destructive-text)]">
            <AlertCircle className="h-4 w-4 flex-shrink-0" />
            <span>{error}</span>
          </div>
        )}

        {/* Results */}
        {result && (
          <div className="space-y-3">
            {/* Summary */}
            <div className="flex items-center justify-between">
              <span className="text-xs text-[var(--on-surface-muted)] tabular-nums">
                {result.count} formulas generated
                {selectedFormulas.size > 0 && ` (${selectedFormulas.size} selected)`}
              </span>
              <div className="flex gap-2">
                <button
                  onClick={selectAllFormulas}
                  className="text-xs text-[var(--accent-text)] hover:text-[var(--primary-hover)] transition-colors"
                >
                  Select All
                </button>
                <button
                  onClick={clearFormulas}
                  className="text-xs text-[var(--on-surface-muted)] hover:text-[var(--on-surface)] transition-colors"
                >
                  Clear
                </button>
              </div>
            </div>

            {/* Formula list */}
            <div className="rounded-md border border-[var(--border)] bg-[var(--surface-2)] max-h-48 overflow-y-auto divide-y divide-[var(--border)]">
              {result.formulas.map((formula) => {
                const isSelected = selectedFormulas.has(formula);
                return (
                  <button
                    key={formula}
                    onClick={() => toggleFormula(formula)}
                    className={`flex items-center gap-2 w-full text-left px-3 py-1.5 text-xs transition-colors ${
                      isSelected
                        ? 'bg-[var(--state-hover)] text-[var(--accent-text)]'
                        : 'text-[var(--on-surface-muted)] hover:bg-[var(--state-hover)]'
                    }`}
                  >
                    <span
                      className={`flex-shrink-0 h-4 w-4 rounded border flex items-center justify-center ${
                        isSelected
                          ? 'bg-[var(--primary)] border-[var(--primary)]'
                          : 'border-[var(--border)]'
                      }`}
                    >
                      {isSelected && <Check className="h-3 w-3 text-[var(--on-primary)]" />}
                    </span>
                    <code className="font-mono">{formula}</code>
                  </button>
                );
              })}
            </div>

            {/* Use Selected button */}
            <button
              onClick={handleUseSelected}
              disabled={selectedFormulas.size === 0}
              className="flex items-center gap-2 rounded-md bg-[var(--primary)] px-4 py-1.5 text-sm font-medium text-[var(--on-primary)] hover:bg-[var(--primary-hover)] disabled:opacity-50 disabled:cursor-not-allowed transition-colors"
            >
              <Variable className="h-4 w-4" />
              Use Selected ({selectedFormulas.size})
            </button>
          </div>
        )}

        {/* Empty state */}
        {!result && !loading && !error && (
          <div className="flex flex-col items-center justify-center py-8 text-center text-[var(--on-surface-muted)]">
            <Variable className="h-10 w-10 mb-3 opacity-40" />
            <p className="text-sm">
              Select an outcome variable and predictors, then click Generate Formulas.
            </p>
          </div>
        )}
      </div>
    </Card>
  );
}
