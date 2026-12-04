/**
 * WizardModeSelector
 * Dense control for choosing a setup path: AI Description, Formula Grid Builder,
 * or the Advanced Formula Builder (leave-one-out / interactions / polynomials).
 *
 * F-28: institutional dense list (no consumer-SaaS icon-in-tile feature cards,
 * no gradient/glow). F-31: theme tokens only.
 */

import { Sparkles, LayoutGrid, FunctionSquare } from 'lucide-react';
import type { ComponentType } from 'react';

type WizardMode = 'modeA' | 'modeB' | 'modeC';

interface WizardModeSelectorProps {
  onSelect: (mode: WizardMode) => void;
}

interface ModeRow {
  mode: WizardMode;
  icon: ComponentType<{ className?: string }>;
  title: string;
  badge: string;
  description: string;
}

const MODES: ModeRow[] = [
  {
    mode: 'modeA',
    icon: Sparkles,
    title: 'Describe with AI',
    badge: 'Powered by Claude',
    description:
      'Describe your goal in plain English. Returns 2–5 ready-to-run configurations with appropriate models and preprocessing.',
  },
  {
    mode: 'modeB',
    icon: LayoutGrid,
    title: 'Formula Grid Builder',
    badge: 'Cartesian product',
    description:
      'Define variable slots (x1, x2, x3…) with alternative groups. Generates all formula combinations as a WorkflowSet grid.',
  },
  {
    mode: 'modeC',
    icon: FunctionSquare,
    title: 'Advanced Formula Builder',
    badge: 'Power user',
    description:
      'Leave-one-out, interaction, and polynomial term generation with explicit predictor selection and degree control.',
  },
];

export function WizardModeSelector({ onSelect }: WizardModeSelectorProps) {
  return (
    <div className="p-6 space-y-4">
      <div>
        <h3 className="text-base font-semibold text-[var(--on-surface)]">
          How would you like to set up your workflow?
        </h3>
        <p className="text-sm text-[var(--on-surface-muted)] mt-1">
          Choose a method to configure your models and preprocessing pipeline.
        </p>
      </div>

      <div className="flex flex-col divide-y divide-[var(--border)] rounded-lg border border-[var(--border)] overflow-hidden">
        {MODES.map(({ mode, icon: Icon, title, badge, description }) => (
          <button
            key={mode}
            type="button"
            onClick={() => onSelect(mode)}
            className="
              group flex items-start gap-3 px-4 py-3.5 text-left bg-[var(--surface)]
              hover:bg-[var(--surface-2)]
              focus:outline-none focus:ring-2 focus:ring-inset focus:ring-[var(--primary)]
              transition-colors duration-[var(--motion-fast)]
            "
          >
            <Icon className="w-4 h-4 mt-0.5 flex-shrink-0 text-[var(--on-surface-muted)] group-hover:text-[var(--primary)] transition-colors" />
            <div className="flex-1 min-w-0">
              <div className="flex items-center gap-2 flex-wrap">
                <span className="text-sm font-semibold text-[var(--on-surface)]">{title}</span>
                <span className="inline-flex items-center px-1.5 py-0.5 rounded text-xs font-medium uppercase tracking-wide text-[var(--on-surface-muted)] border border-[var(--border)]">
                  {badge}
                </span>
              </div>
              <p className="text-xs text-[var(--on-surface-muted)] leading-relaxed mt-0.5">
                {description}
              </p>
            </div>
          </button>
        ))}
      </div>
    </div>
  );
}
