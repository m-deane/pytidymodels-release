/**
 * WorkflowWizard
 * Slide-out drawer panel that guides users through workflow setup.
 * Supports Mode A (AI description) and Mode B (Formula Grid Builder).
 */

import { useState } from 'react';
import { AnimatePresence, motion, useDragControls } from 'framer-motion';
import { sheetSpring, FLICK_VELOCITY_PX } from '../../motion/springs';
import { X, ArrowLeft, Sparkles } from 'lucide-react';
import { WizardModeSelector } from './WizardModeSelector';
import { AIDescriptionStep } from './AIDescriptionStep';
import { AIResultsPreview } from './AIResultsPreview';
import { FormulaGridBuilder } from './FormulaGridBuilder';
import { hasUserBuiltRecipes } from './FormulaGridPreview';
import { RecipeGridBuilder } from './RecipeGridBuilder';
import FormulaBuilder from './FormulaBuilder';
import { useDialogA11y } from '../../hooks/useDialogA11y';
import { genId } from '../../utils/genId';
import { useWorkflowStore } from '../../store/workflowStore';
import type { WizardGenerateResponse } from '../../api/wizard';

export type WizardMode = 'select' | 'modeA' | 'modeB' | 'modeC' | 'modeD';

interface WorkflowWizardProps {
  isOpen: boolean;
  onClose: () => void;
  availableColumns: string[];
  targetColumn: string | null;
  /**
   * ST4: the mode the wizard should open at. Defaults to 'modeA' (the AI
   * describe form) so the top-bar "Setup with AI" entry is unchanged
   * (backward-compatible). The Recipe panel passes 'modeB' (Formula Grid) /
   * 'modeC' (Advanced Formula) to land users directly on the builder they
   * asked for, without the 3-way selector or the AI-form footer hop.
   */
  initialMode?: WizardMode;
}

type ModeAStep = 'describe' | 'loading' | 'preview';

export function WorkflowWizard({
  isOpen,
  onClose,
  availableColumns,
  targetColumn,
  initialMode = 'modeA',
}: WorkflowWizardProps) {
  // A-3 / ST4: open directly on the requested mode (default 'modeA', the AI
  // "Describe with AI" step for non-technical users). The 3-way jargon gate
  // (WizardModeSelector) is skipped; Formula Grid / Advanced builder are
  // reachable both from a low-emphasis footer on the AI form AND directly from
  // the Recipe panel via `initialMode`.
  const [wizardMode, setWizardMode] = useState<WizardMode>(initialMode);
  const [modeAStep, setModeAStep] = useState<ModeAStep>('describe');
  const [generatedResult, setGeneratedResult] = useState<WizardGenerateResponse | null>(null);
  // Tracks whether the Recipe Grid Builder (mode D) has in-progress edits, so
  // Back/Close (which unmount it) can confirm before silently discarding a
  // grid the user spent time building — mirrors the QW3 confirm-before-
  // overwrite pattern already used for the recipes/models replace paths below.
  const [modeDDirty, setModeDDirty] = useState(false);
  // isGenerating tracks spinner state passed from AIDescriptionStep
  const [, setIsGenerating] = useState(false);

  const { recipes, models, setRecipes, setModels, setWorkflowSetConfig, dataConfig } =
    useWorkflowStore();

  // ST4: when the parent re-opens the drawer at a different builder, land on
  // it. We track the last `initialMode` and re-sync during render when it
  // changes (the React-sanctioned "adjust state on prop change" pattern — no
  // setState-in-effect, no cascading render). `handleClose` already snaps the
  // mode back to `initialMode` on close, so same-mode re-opens are covered too.
  // The default ('modeA') keeps the top-bar "Setup with AI" entry unchanged.
  const [prevInitialMode, setPrevInitialMode] = useState<WizardMode>(initialMode);
  if (initialMode !== prevInitialMode) {
    setPrevInitialMode(initialMode);
    setWizardMode(initialMode);
    setModeAStep('describe');
  }

  const handleClose = () => {
    if (wizardMode === 'modeD' && modeDDirty) {
      const proceed = window.confirm(
        'You have an in-progress recipe grid that hasn\'t been applied yet. Close without applying?'
      );
      if (!proceed) return;
    }
    onClose();
    // Reset state on close so it starts fresh next time. Snap back to the mode
    // this instance was opened at (ST4: default 'modeA', the AI form).
    setTimeout(() => {
      setWizardMode(initialMode);
      setModeAStep('describe');
      setGeneratedResult(null);
      setIsGenerating(false);
      setModeDDirty(false);
    }, 300);
  };

  // Accessible-dialog behaviour: focus trap + restore + Escape, mirroring
  // GettingStartedWizard (F-06). The hook owns the panel ref.
  const dragControls = useDragControls();
  const { dialogRef } = useDialogA11y<HTMLDivElement>({
    isOpen,
    onClose: handleClose,
  });

  // A successful apply is an intentional save, not a discard -- clear the
  // dirty flag immediately rather than waiting for the next modeD mount's
  // effect to self-heal it (onApply calls onClose directly, bypassing
  // handleClose's reset block).
  const handleModeDApply = () => {
    setModeDDirty(false);
    onClose();
  };

  const handleModeSelect = (mode: 'modeA' | 'modeB' | 'modeC' | 'modeD') => {
    setWizardMode(mode);
  };

  const handleBack = () => {
    if (wizardMode === 'modeA' && modeAStep === 'preview') {
      setModeAStep('describe');
      return;
    }
    if (wizardMode === 'modeD' && modeDDirty) {
      const proceed = window.confirm(
        'You have an in-progress recipe grid that hasn\'t been applied yet. Go back without applying?'
      );
      if (!proceed) return;
    }
    // A-3: from the demoted Grid / Advanced builders, return to the AI form
    // (the new entry point), not the removed 3-way selector.
    setWizardMode('modeA');
    setModeAStep('describe');
    setModeDDirty(false);
  };

  // F-14 + F-26: apply formulas generated by the power-user FormulaBuilder
  // (leave-one-out / interactions / polynomials) to the store as one recipe
  // per formula. Replace-vs-append is explicit and confirmed before discarding
  // a non-empty manual config.
  const handleFormulaBuilderApply = (formulas: string[]) => {
    if (formulas.length === 0) return;
    // QW3: this path REPLACES the entire recipes array. Confirm before discarding
    // a user-built step pipeline (any recipe with steps, or more than the seed
    // recipe) or existing models. Seed-only / empty config applies silently.
    const wouldDiscardWork = hasUserBuiltRecipes(recipes) || models.length > 0;
    if (wouldDiscardWork) {
      const proceed = window.confirm(
        'This will replace your current recipe(s) and any steps you have added. Continue?'
      );
      if (!proceed) return;
    }

    const outcome = dataConfig.outcomeColumn ?? 'outcome';
    const newRecipes = formulas.map((formula, i) => {
      // Rewrite the placeholder LHS to the assigned outcome so the recipe is runnable.
      const runnable = formula.replace(/^\S+\s*~/, `${outcome} ~`);
      const rhs = runnable.split(' ~ ')[1]?.substring(0, 30) ?? runnable.substring(0, 30);
      return {
        id: genId(),
        name: `Formula ${i + 1}: ${rhs}`,
        formula: runnable,
        steps: [],
      };
    });

    setRecipes(newRecipes);
    // Leave models untouched if any exist; otherwise let the build page surface
    // the model picker. Use individual mode so each formula is a distinct workflow.
    setWorkflowSetConfig({ mode: 'individual' });
    if (models.length === 0) {
      setModels([]);
    }
    onClose();
  };

  const handleAISubmit = (result: WizardGenerateResponse) => {
    setGeneratedResult(result);
    setModeAStep('preview');
  };

  const handleLoadingChange = (loading: boolean) => {
    setIsGenerating(loading);
    if (loading) {
      setModeAStep('loading');
    }
    // On loading=false: modeAStep is set to 'preview' by handleAISubmit (success)
    // or stays at 'loading' / is left to the child on error. We do NOT reset here
    // because handleAISubmit may have already advanced the step to 'preview' in the
    // same event tick and a reset would clobber it (stale closure).
  };

  const headerTitle = (): string => {
    if (wizardMode === 'select') return 'Workflow Setup Wizard';
    if (wizardMode === 'modeA') {
      if (modeAStep === 'preview') return 'Review suggested setups';
      return 'Describe your goal';
    }
    if (wizardMode === 'modeB') return 'Formula Grid Builder';
    if (wizardMode === 'modeC') return 'Advanced Formula Builder';
    if (wizardMode === 'modeD') return 'Recipe Grid Builder';
    return 'Workflow Setup Wizard';
  };

  // A-3: the AI describe form is the entry — nothing to go back to from there.
  // Back appears on the preview step and on the demoted Grid / Advanced builders.
  const showBackButton = !(wizardMode === 'modeA' && modeAStep !== 'preview');

  return (
    <AnimatePresence>
      {isOpen && (
        <>
          {/* Backdrop */}
          <motion.div
            key="wizard-backdrop"
            initial={{ opacity: 0 }}
            animate={{ opacity: 1 }}
            exit={{ opacity: 0 }}
            transition={{ duration: 0.2 }}
            className="fixed inset-0 bg-black/40 dark:bg-black/60 z-40"
            onClick={handleClose}
            aria-hidden="true"
          />

          {/* Panel */}
          <motion.div
            key="wizard-panel"
            ref={dialogRef}
            tabIndex={-1}
            initial={{ x: '100%' }}
            animate={{ x: 0 }}
            exit={{ x: '100%' }}
            // H-P1-32: a physics spring (interruptible) instead of a fixed tween,
            // plus a drag-to-dismiss grabbed from the header.
            transition={sheetSpring}
            drag="x"
            dragListener={false}
            dragControls={dragControls}
            dragConstraints={{ left: 0, right: 0 }}
            dragElastic={{ left: 0, right: 0.6 }}
            onDragEnd={(_, info) => {
              if (info.offset.x > 120 || info.velocity.x > FLICK_VELOCITY_PX) handleClose();
            }}
            className="
              fixed right-0 top-0 h-full w-full sm:w-[600px] max-w-full
              bg-[var(--surface)] shadow-2xl z-[var(--z-drawer)]
              flex flex-col overflow-x-hidden focus:outline-none
            "
            role="dialog"
            aria-modal="true"
            aria-label="Workflow Setup Wizard"
          >
            {/* Header */}
            <div
              onPointerDown={(e) => dragControls.start(e)}
              style={{ touchAction: 'pan-y' }}
              className="flex items-center justify-between gap-2 px-6 py-4 border-b border-[var(--border)] flex-shrink-0"
            >
              <div className="flex items-center gap-2 min-w-0">
                {showBackButton && (
                  <button
                    type="button"
                    onClick={handleBack}
                    className="
                      flex items-center gap-1 text-sm text-[var(--on-surface-muted)]
                      hover:text-[var(--on-surface)]
                      focus:outline-none focus:ring-2 focus:ring-[var(--primary)] rounded
                      transition-colors mr-1 flex-shrink-0 shell-hit
                    "
                    aria-label="Go back"
                  >
                    <ArrowLeft className="w-4 h-4" />
                    <span>Back</span>
                  </button>
                )}
                <div className="flex items-center gap-2 min-w-0">
                  <Sparkles className="w-5 h-5 text-[var(--primary)] flex-shrink-0" />
                  <h2 className="text-base font-semibold text-[var(--on-surface)] truncate">
                    {headerTitle()}
                  </h2>
                </div>
              </div>

              <button
                type="button"
                onClick={handleClose}
                className="
                  shell-hit inline-flex items-center justify-center p-1.5 rounded-lg text-[var(--on-surface-muted)] flex-shrink-0
                  hover:bg-[var(--surface-2)] hover:text-[var(--on-surface)]
                  focus:outline-none focus:ring-2 focus:ring-[var(--primary)]
                  transition-colors
                "
                aria-label="Close wizard"
              >
                <X className="w-5 h-5" />
              </button>
            </div>

            {/* Body */}
            <div className="flex-1 overflow-y-auto">
              {wizardMode === 'select' && (
                <WizardModeSelector onSelect={handleModeSelect} />
              )}

              {wizardMode === 'modeA' && modeAStep !== 'preview' && (
                <>
                  <AIDescriptionStep
                    availableColumns={availableColumns}
                    targetColumn={targetColumn}
                    onSubmit={handleAISubmit}
                    onLoadingChange={handleLoadingChange}
                  />
                  {/* A-3: demoted power-user modes — low-emphasis footer links. */}
                  <div className="px-6 pb-6 -mt-2">
                    <p className="text-xs text-[var(--on-surface-muted)]">
                      Other ways to build:{' '}
                      <button
                        type="button"
                        onClick={() => handleModeSelect('modeB')}
                        className="text-[var(--on-surface-muted)] underline-offset-2 hover:text-[var(--on-surface)] hover:underline focus:outline-none focus:ring-2 focus:ring-[var(--primary)] rounded"
                      >
                        Formula grid
                      </button>
                      {' · '}
                      <button
                        type="button"
                        onClick={() => handleModeSelect('modeD')}
                        className="text-[var(--on-surface-muted)] underline-offset-2 hover:text-[var(--on-surface)] hover:underline focus:outline-none focus:ring-2 focus:ring-[var(--primary)] rounded"
                      >
                        Recipe grid
                      </button>
                      {' · '}
                      <button
                        type="button"
                        onClick={() => handleModeSelect('modeC')}
                        className="text-[var(--on-surface-muted)] underline-offset-2 hover:text-[var(--on-surface)] hover:underline focus:outline-none focus:ring-2 focus:ring-[var(--primary)] rounded"
                      >
                        Advanced formula builder
                      </button>
                    </p>
                  </div>
                </>
              )}

              {wizardMode === 'modeA' && modeAStep === 'preview' && generatedResult && (
                <AIResultsPreview
                  result={generatedResult}
                  onApply={handleClose}
                  onBack={() => {
                    setModeAStep('describe');
                  }}
                />
              )}

              {wizardMode === 'modeB' && (
                <div className="p-6 flex flex-col h-full">
                  <FormulaGridBuilder
                    availableColumns={availableColumns}
                    targetColumn={targetColumn}
                    onApply={onClose}
                  />
                </div>
              )}

              {wizardMode === 'modeD' && (
                <div className="p-6 flex flex-col h-full">
                  <RecipeGridBuilder
                    availableColumns={availableColumns}
                    targetColumn={targetColumn ?? dataConfig.outcomeColumn ?? null}
                    onApply={handleModeDApply}
                    onDirtyChange={setModeDDirty}
                  />
                </div>
              )}

              {wizardMode === 'modeC' && (
                <div className="p-6">
                  <FormulaBuilder
                    columns={availableColumns}
                    onFormulasSelected={handleFormulaBuilderApply}
                  />
                </div>
              )}
            </div>
          </motion.div>
        </>
      )}
    </AnimatePresence>
  );
}
