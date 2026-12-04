/**
 * Getting Started Wizard
 * Step-by-step onboarding for new users
 */

import { useEffect, useRef, useState } from 'react';
import { createPortal } from 'react-dom';
import { clsx } from 'clsx';
import { motion, AnimatePresence } from 'framer-motion';
import { sheetSpring } from '../../motion/springs';
import {
  X,
  ChevronLeft,
  ChevronRight,
  Rocket,
  Upload,
  Wand2,
  Layers,
  Play,
  BarChart3,
  Check,
  HelpCircle,
  Keyboard,
} from 'lucide-react';
import { useOnboardingStore, WIZARD_STEPS } from '../../store/onboardingStore';
import { useNavigationStore } from '../../store/navigationStore';
import { getMainScroller } from '../../features/workflow/builder/sections';
import { Button } from './Button';
import { useDialogA11y } from '../../hooks/useDialogA11y';
import { OnboardingProgress } from '../common/OnboardingProgress';
import {
  loadWizardCounts,
  wizardStepDescription,
  wizardTuningFeature,
  type WizardCounts,
} from './wizardCopy';

const STEP_ICONS = [Rocket, Upload, Wand2, Layers, Play, BarChart3];

/**
 * F-32 (review 2026-06-14): re-anchor the wizard to the real two-route
 * Data → Build flow instead of only reciting feature counts. Each step that
 * maps to a live destination carries a deep link that navigates the workflow
 * (via the navigation store) and scrolls the real scroll container
 * (`#main-content`) to the matching builder section anchor, then closes the
 * wizard so the user lands directly on the control the step described.
 *
 * Indices align with WIZARD_STEPS: 0 welcome, 1 data, 2 recipe, 3 models,
 * 4 execute, 5 results. `label` is the CTA; `tab` is the workflow route;
 * `anchorId` (when present) is an existing builder section id on the Build
 * route. `null` entries (welcome/results) have no in-flow destination.
 */
type WizardDeepLink = { label: string; tab: 'data' | 'build'; anchorId?: string };

const STEP_DEEP_LINKS: (WizardDeepLink | null)[] = [
  null,
  { label: 'Go to Data upload', tab: 'data' },
  { label: 'Open the Recipe builder', tab: 'build', anchorId: 'section-recipe' },
  { label: 'Open Model selection', tab: 'build', anchorId: 'section-model' },
  { label: 'Go to Execute', tab: 'build', anchorId: 'section-execute' },
  null,
];

/**
 * Scroll the real workflow scroll container to a builder section anchor. The
 * builder renders inside `<main id="main-content" class="overflow-y-auto">` —
 * that element, not `window`, is the scroll root, so we offset against it.
 * Deferred a frame so the Build route has mounted before we measure.
 */
function scrollToBuilderSection(anchorId: string) {
  requestAnimationFrame(() => {
    const scroller = getMainScroller();
    const target = document.getElementById(anchorId);
    if (!scroller || !target) return;
    const top =
      target.getBoundingClientRect().top -
      scroller.getBoundingClientRect().top +
      scroller.scrollTop -
      16;
    scroller.scrollTo({ top, behavior: 'smooth' });
  });
}

// Stands in for the welcome step's tuning line, which quotes the live number of
// tuning methods (see wizardCopy.ts).
const TUNING_FEATURE = Symbol('tuning-feature');

const STEP_DETAILS: { features: (string | typeof TUNING_FEATURE)[]; tip: string }[] = [
  {
    features: [
      'Unified interface for the models registered in the dashboard catalog',
      'Recipe steps from the installed py_recipes catalog',
      TUNING_FEATURE,
      'Real-time cross-validation progress',
      'Export Python code for reproducibility',
    ],
    tip: 'You will work across two routes — Data (upload + assign roles) then Build & Execute (recipe, models, run). Use the buttons below to jump straight to each step; click "Help" in the header anytime to reopen this guide.',
  },
  {
    features: [
      'Drag & drop CSV files or click to browse',
      'Auto-detection of date and numeric columns',
      'Preview your data before proceeding',
      'Assign column roles (target, predictor, group)',
      'Support for panel/grouped time series',
    ],
    tip: 'Start on the Data route: upload a CSV, then assign your target column — that one assignment unlocks the rest of the guided Build flow.',
  },
  {
    features: [
      'Lag features for time series dependencies',
      'Date feature extraction (month, quarter, etc.)',
      'Normalization and scaling transforms',
      'Missing value imputation strategies',
      'Polynomial and interaction terms',
    ],
    tip: 'Start simple - you can always add more preprocessing steps later.',
  },
  {
    features: [
      'ARIMA, Prophet and exponential smoothing for time series',
      'XGBoost, LightGBM, Random Forest for ML',
      'Linear regression with regularization',
      'Hybrid models combining both approaches',
      'Custom hyperparameter ranges for tuning',
    ],
    tip: 'Enable "Tune" on parameters to let the system find optimal values.',
  },
  {
    features: [
      'Time series cross-validation strategies',
      'Grid search, Bayesian, or Racing tuning',
      'Real-time progress with WebSocket updates',
      'Export Python code for any workflow',
      'Conformal prediction intervals',
    ],
    tip: 'Use "Evaluate Only" mode first to quickly test your workflow setup.',
  },
  {
    features: [
      'Interactive time series forecasts',
      'Model comparison tables with rankings',
      'Residual diagnostics and statistics',
      'Export results to CSV for further analysis',
      'Filter and slice by multiple dimensions',
    ],
    tip: 'Switch to "Dashboard" view for comprehensive model analysis.',
  },
];

export function GettingStartedWizard() {
  const { showWizard, currentStep, closeWizard, nextStep, prevStep, setStep } =
    useOnboardingStore();
  const setMainSection = useNavigationStore((s) => s.setMainSection);
  const setWorkflowTab = useNavigationStore((s) => s.setWorkflowTab);

  // Accessible-dialog behaviour: focus trap + restore + Escape (roadmap Phase 4 #6).
  const { dialogRef } = useDialogA11y<HTMLDivElement>({
    isOpen: showWizard,
    onClose: closeWizard,
  });

  // F-32: navigate the workflow to the destination the current step describes,
  // scroll to the matching builder section, and close the wizard.
  const handleDeepLink = (link: WizardDeepLink) => {
    setMainSection('workflow');
    setWorkflowTab(link.tab);
    if (link.anchorId) {
      scrollToBuilderSection(link.anchorId);
    }
    closeWizard();
  };

  // Catalogue sizes quoted in the copy, read from the catalogues themselves the
  // first time the wizard opens.
  const [counts, setCounts] = useState<WizardCounts | null>(null);
  useEffect(() => {
    if (!showWizard || counts) return;
    let cancelled = false;
    loadWizardCounts()
      .then((loaded) => {
        if (!cancelled) setCounts(loaded);
      })
      .catch(() => {
        // The sentences read correctly without a number.
      });
    return () => {
      cancelled = true;
    };
  }, [showWizard, counts]);

  // Note: do NOT early-return when !showWizard. AnimatePresence below must
  // remain mounted to properly run exit animations and unmount the backdrop.
  // Returning null here previously caused the backdrop to be orphaned in the
  // DOM (modal z-index, pointer-events: auto), blocking all subsequent clicks.

  // Guard against an out-of-bounds currentStep value from the store.
  const safeStep = Math.min(currentStep, WIZARD_STEPS.length - 1);

  const step = WIZARD_STEPS[safeStep];
  const details = STEP_DETAILS[safeStep];
  const Icon = STEP_ICONS[safeStep];
  const deepLink = STEP_DEEP_LINKS[safeStep];
  const isFirstStep = currentStep === 0;
  const isLastStep = currentStep === WIZARD_STEPS.length - 1;

  // Portalled to <body>: the Spatial Hub mounts the guide inside its HUD, whose
  // isolated stacking context put the hub's top bar over the guide's close button.
  return createPortal(
    <AnimatePresence>
      {showWizard && (
        <>
          {/* Backdrop */}
          <motion.div
            initial={{ opacity: 0 }}
            animate={{ opacity: 1 }}
            exit={{ opacity: 0 }}
            transition={sheetSpring}
            className="fixed inset-0 z-[var(--z-modal)] bg-[var(--scrim)] backdrop-blur-sm"
            onClick={closeWizard}
            aria-hidden="true"
          />

          {/* Modal.
              H5 (ultra review 2026-06-10, 04 U1): the panel is height-capped
              (max-h) with the step content scrolling INTERNALLY. Previously
              the panel could overflow the viewport, so the outer fixed
              container scrolled — pressing "Skip Tour"/X focused the button
              on mousedown, the browser scrolled the focused button into view
              (panel jumped ~16px), and mouseup landed on the footer div:
              no click event ever reached the button, making the full-screen
              wizard undismissable by real pointer input. With the chrome
              (progress bar, close X, footer) outside the scroll region,
              focus can never move the buttons mid-click. */}
          <div className="fixed inset-0 z-[var(--z-modal)] overflow-y-auto">
            <div className="overlay-safe-pad flex min-h-full items-center justify-center">
              <motion.div
                ref={dialogRef}
                role="dialog"
                aria-modal="true"
                aria-labelledby="wizard-title"
                tabIndex={-1}
                initial={{ opacity: 0, scale: 0.96, y: 0 }}
                animate={{ opacity: 1, scale: 1, y: 0 }}
                exit={{ opacity: 0, scale: 0.96, y: 0 }}
                transition={sheetSpring}
                className="glass-modal relative flex max-h-[calc(100dvh-2rem)] w-full max-w-[40rem] flex-col overflow-hidden rounded-[var(--radius-sheet,20px)] focus:outline-none"
              >
                {/* Progress Bar */}
                <div className="h-1 flex-shrink-0 bg-[var(--bg-tertiary)]">
                  <motion.div
                    className="h-full bg-[var(--primary)]"
                    initial={{ width: 0 }}
                    animate={{
                      width: `${((currentStep + 1) / WIZARD_STEPS.length) * 100}%`,
                    }}
                    transition={{ duration: 0.3 }}
                  />
                </div>

                {/* Close Button.
                    H5: anchored via a wrapper DIV (not on the button itself)
                    so no button-level CSS — e.g. the global
                    `button:focus-visible { position: relative }` a11y rule —
                    can ever pull it back into the flex flow and reflow the
                    panel while it holds focus. */}
                <div className="absolute top-4 right-4 z-10">
                  <button
                    onClick={closeWizard}
                    className="shell-hit inline-flex items-center justify-center p-2 rounded-lg text-[var(--text-muted)] hover:text-[var(--text-primary)] hover:bg-[var(--bg-tertiary)] transition-colors"
                    aria-label="Close getting started guide"
                  >
                    <X className="w-5 h-5" />
                  </button>
                </div>

                {/* Content — the ONLY scrollable region (see H5 note above) */}
                {/* Phone width: the 44px close button sits over the right end
                    of the 44px step-dot row, so the content starts below it. */}
                <div className="flex-1 overflow-y-auto p-8 max-sm:pt-16">
                  {/* Step Indicator Dots */}
                  <div className="flex justify-center mb-6">
                    {WIZARD_STEPS.map((wizardStep, index) => {
                      const status = index === currentStep
                        ? 'current'
                        : index < currentStep
                        ? 'completed'
                        : 'upcoming';
                      return (
                        <button
                          key={index}
                          onClick={() => setStep(index)}
                          // H5: these dots live in the scrollable content
                          // region — prevent focus-on-mousedown so the
                          // browser's scroll-into-view can't move the dot
                          // out from under the pointer before mouseup
                          // (keyboard Tab focus is unaffected).
                          onMouseDown={(e) => e.preventDefault()}
                          // H-P1-40: the button is the 44pt hit area; the dot is an
                          // inner span, so the glyph stays 10px.
                          className="shell-hit group inline-flex items-center justify-center"
                          aria-label={`Step ${index + 1}: ${wizardStep.title} (${status})`}
                          aria-current={index === currentStep ? 'step' : undefined}
                        >
                          <span
                            aria-hidden="true"
                            className={clsx(
                              'block h-2.5 rounded-full transition-colors duration-300',
                              index === currentStep
                                ? 'w-8 bg-[var(--primary)]'
                                : index < currentStep
                                ? 'w-2.5 bg-[color-mix(in_srgb,var(--primary)_50%,transparent)] group-hover:bg-[color-mix(in_srgb,var(--primary)_70%,transparent)]'
                                : 'w-2.5 bg-[var(--border-primary)] group-hover:bg-[var(--border-secondary)]'
                            )}
                          />
                        </button>
                      );
                    })}
                  </div>

                  {/* Step Content */}
                  <AnimatePresence mode="wait">
                    <motion.div
                      key={currentStep}
                      initial={{ opacity: 0 }}
                      animate={{ opacity: 1 }}
                      exit={{ opacity: 0 }}
                      transition={sheetSpring}
                      className="text-center"
                    >
                      {/* Icon */}
                      <div className="flex justify-center mb-6">
                        <div
                          className={clsx(
                            'w-20 h-20 rounded-2xl flex items-center justify-center',
                            'bg-[var(--bg-tertiary)]',
                            'border border-[var(--border-primary)]'
                          )}
                        >
                          <Icon className="w-10 h-10 text-[var(--accent-text)]" />
                        </div>
                      </div>

                      {/* Title */}
                      <h2
                        id="wizard-title"
                        className="text-2xl font-bold text-[var(--text-primary)] mb-3"
                      >
                        {step.title}
                      </h2>

                      {/* Description */}
                      <p className="text-[var(--text-secondary)] mb-8 max-w-md mx-auto">
                        {wizardStepDescription(step, counts)}
                      </p>

                      {/* Features List */}
                      <div className="bg-[var(--bg-tertiary)] rounded-lg p-6 text-left mb-6">
                        <ul className="space-y-3">
                          {details.features.map((feature, index) => (
                            <li key={index} className="flex items-start gap-3">
                              <Check className="w-5 h-5 text-[var(--success)] flex-shrink-0 mt-0.5" />
                              <span className="text-sm text-[var(--text-secondary)]">
                                {feature === TUNING_FEATURE ? wizardTuningFeature(counts) : feature}
                              </span>
                            </li>
                          ))}
                        </ul>
                      </div>

                      {/* Tip */}
                      <div className="flex items-start gap-3 p-4 rounded-lg bg-[color-mix(in_srgb,var(--warning)_10%,transparent)] border border-[color-mix(in_srgb,var(--warning)_20%,transparent)] text-left">
                        <HelpCircle className="w-5 h-5 text-[var(--warning)] flex-shrink-0 mt-0.5" />
                        <p className="text-sm text-[var(--warning-text)]">{details.tip}</p>
                      </div>

                      {/* F-32: deep-link straight into the live Data → Build
                          flow for steps that map to a real destination. */}
                      {deepLink && (
                        <div className="mt-6 flex justify-center">
                          <Button
                            variant="outline"
                            size="sm"
                            onClick={() => handleDeepLink(deepLink)}
                          >
                            {deepLink.label}
                            <ChevronRight className="w-4 h-4 ml-1" />
                          </Button>
                        </div>
                      )}
                    </motion.div>
                  </AnimatePresence>
                </div>

                {/* Footer — non-scrolling chrome (see H5 note above) */}
                <div className="shell-toolbar flex flex-shrink-0 items-center justify-between px-8 py-4 border-t border-[var(--border-primary)] bg-[var(--bg-tertiary)]">
                  {/* Skip Button */}
                  <Button
                    variant="ghost"
                    size="sm"
                    onClick={closeWizard}
                    className="text-[var(--text-muted)]"
                  >
                    Skip Tour
                  </Button>

                  {/* Navigation */}
                  <div className="flex items-center gap-3">
                    {!isFirstStep && (
                      <Button variant="outline" size="sm" onClick={prevStep}>
                        <ChevronLeft className="w-4 h-4 mr-1" />
                        Previous
                      </Button>
                    )}

                    {isLastStep ? (
                      <Button variant="primary" size="sm" onClick={closeWizard}>
                        Get Started
                        <Rocket className="w-4 h-4 ml-1" />
                      </Button>
                    ) : (
                      <Button variant="primary" size="sm" onClick={nextStep}>
                        Next
                        <ChevronRight className="w-4 h-4 ml-1" />
                      </Button>
                    )}
                  </div>
                </div>
              </motion.div>
            </div>
          </div>
        </>
      )}
    </AnimatePresence>,
    document.body,
  );
}

/**
 * Help menu. Opens the getting-started guide, opens the keyboard shortcuts
 * panel (H-P2-15: Classic had no touch route to it), and carries the setup
 * meter that the header hides in portrait (H-P1-43), so the meter stays
 * reachable at every width.
 */
export function HelpButton() {
  const { openWizard } = useOnboardingStore();
  const [open, setOpen] = useState(false);
  const rootRef = useRef<HTMLDivElement>(null);
  const triggerRef = useRef<HTMLButtonElement>(null);

  useEffect(() => {
    if (!open) return;
    const onPointer = (event: PointerEvent) => {
      if (rootRef.current && !rootRef.current.contains(event.target as Node)) setOpen(false);
    };
    const onKey = (event: KeyboardEvent) => {
      if (event.key === 'Escape') {
        setOpen(false);
        triggerRef.current?.focus();
      }
    };
    document.addEventListener('pointerdown', onPointer);
    document.addEventListener('keydown', onKey);
    return () => {
      document.removeEventListener('pointerdown', onPointer);
      document.removeEventListener('keydown', onKey);
    };
  }, [open]);

  const itemClass =
    'shell-hit flex w-full items-center gap-2.5 rounded-[var(--radius-md)] px-2 py-1.5 text-left text-[length:var(--text-sm)] text-[var(--on-surface-muted)] transition-colors hover:bg-[var(--surface-2)] hover:text-[var(--on-surface)] focus:outline-none focus-visible:ring-2 focus-visible:ring-[var(--ring)]';

  return (
    <div ref={rootRef} className="relative">
      <button
        ref={triggerRef}
        type="button"
        onClick={() => setOpen((v) => !v)}
        className="shell-hit inline-flex items-center gap-2 px-3 py-1.5 rounded-md bg-[var(--bg-tertiary)] hover:bg-[var(--bg-secondary)] border border-[var(--border-primary)] text-sm font-medium text-[var(--text-primary)] transition-colors"
        aria-label="Help"
        aria-haspopup="menu"
        aria-expanded={open}
      >
        <HelpCircle className="w-4 h-4" />
        <span className="hidden sm:inline">Help</span>
      </button>

      {open && (
        <div
          role="menu"
          aria-label="Help"
          className="popover-from-trigger absolute right-0 z-[var(--z-popover,50)] mt-1 w-64 rounded-[var(--radius-lg)] border border-[var(--border)] bg-[var(--surface)] p-1 shadow-[var(--shadow-lg)]"
        >
          <button
            type="button"
            role="menuitem"
            className={itemClass}
            onClick={() => {
              setOpen(false);
              openWizard();
            }}
          >
            <Rocket className="h-4 w-4" aria-hidden="true" />
            Getting started guide
          </button>
          <button
            type="button"
            role="menuitem"
            className={itemClass}
            onClick={() => {
              setOpen(false);
              // KeyboardShortcutsPanel owns a global Shift+? toggle; dispatch the
              // same event the Spatial Hub's shortcuts button uses.
              window.dispatchEvent(
                new KeyboardEvent('keydown', { key: '?', shiftKey: true, bubbles: true }),
              );
            }}
          >
            <Keyboard className="h-4 w-4" aria-hidden="true" />
            Keyboard shortcuts
          </button>
          <div role="separator" className="my-1 h-px bg-[var(--border)]" />
          <div className="px-2 py-1.5">
            <p className="mb-1 text-[length:var(--text-xs)] font-medium uppercase tracking-wide text-[var(--muted)]">
              Setup progress
            </p>
            <OnboardingProgress compact />
          </div>
        </div>
      )}
    </div>
  );
}
