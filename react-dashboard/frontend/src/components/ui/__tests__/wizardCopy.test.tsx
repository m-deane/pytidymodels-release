/**
 * The getting-started wizard quotes how many recipe steps, models and tuning
 * methods there are. Those numbers come from the catalogues the builder
 * renders, and the copy names no deprecated model.
 */

import { describe, it, expect, beforeEach, vi } from 'vitest';
import { render, screen, act } from '@testing-library/react';
import '@testing-library/jest-dom';

vi.mock('framer-motion', () => ({
  motion: {
    div: ({ children, ...props }: Record<string, unknown> & { children?: React.ReactNode }) => {
      const dom = Object.fromEntries(
        Object.entries(props).filter(
          ([k]) => !['initial', 'animate', 'exit', 'transition'].includes(k),
        ),
      );
      return <div {...dom}>{children}</div>;
    },
  },
  AnimatePresence: ({ children }: { children: React.ReactNode }) => <>{children}</>,
}));

import { GettingStartedWizard } from '../GettingStartedWizard';
import { loadWizardCounts, wizardStepDescription, wizardTuningFeature } from '../wizardCopy';
import { useOnboardingStore, WIZARD_STEPS } from '../../../store/onboardingStore';
import { ALL_STEPS } from '../../../data/recipeSteps';
import { SELECTABLE_MODELS, ALL_MODELS } from '../../../data/modelDefinitions';
import { TUNING_METHOD_DEFS } from '../../../data/tuningMethods';

const stepById = (id: string) => WIZARD_STEPS.find((s) => s.id === id)!;

describe('wizard copy', () => {
  it('reads its counts from the step, model and tuning catalogues', async () => {
    const counts = await loadWizardCounts();
    expect(counts.steps).toBe(ALL_STEPS.length);
    expect(counts.models).toBe(SELECTABLE_MODELS.length);
    expect(counts.tuningMethods).toBe(
      TUNING_METHOD_DEFS.filter((m) => m.value !== 'fit_resamples').length,
    );
    // Deprecated models are in the catalogue but are not offered.
    expect(counts.models).toBeLessThan(ALL_MODELS.length);
  });

  it('puts the live counts in the recipe, model and tuning sentences', async () => {
    const counts = await loadWizardCounts();
    expect(wizardStepDescription(stepById('recipe'), counts)).toContain(
      `${ALL_STEPS.length} preprocessing steps`,
    );
    expect(wizardStepDescription(stepById('models'), counts)).toContain(
      `${SELECTABLE_MODELS.length} model types`,
    );
    expect(wizardTuningFeature(counts)).toBe(
      `${counts.tuningMethods} hyperparameter tuning methods`,
    );
  });

  it('states no number before the catalogues have loaded', () => {
    for (const step of WIZARD_STEPS) {
      expect(wizardStepDescription(step, null)).not.toMatch(/\d/);
    }
    expect(wizardTuningFeature(null)).not.toMatch(/\d/);
  });
});

describe('GettingStartedWizard copy', () => {
  beforeEach(() => {
    act(() => {
      useOnboardingStore.setState({ showWizard: true, currentStep: 0 });
    });
  });

  async function openStep(id: string) {
    act(() => {
      useOnboardingStore.setState({ currentStep: WIZARD_STEPS.findIndex((s) => s.id === id) });
    });
    render(<GettingStartedWizard />);
    return screen.getByRole('dialog');
  }

  it('shows the Step Library count on the recipe step', async () => {
    const dialog = await openStep('recipe');
    expect(
      await screen.findByText(new RegExp(`with ${ALL_STEPS.length} preprocessing steps`)),
    ).toBeInTheDocument();
    expect(dialog).not.toHaveTextContent('119 preprocessing steps');
  });

  it('shows the gallery count on the models step and does not recommend SARIMAX', async () => {
    const dialog = await openStep('models');
    expect(
      await screen.findByText(new RegExp(`Choose from ${SELECTABLE_MODELS.length} model types`)),
    ).toBeInTheDocument();
    expect(dialog).not.toHaveTextContent(/SARIMAX/i);
    expect(dialog).not.toHaveTextContent('36 model types');
  });

  it('shows the number of tuning methods the Tuning section lists', async () => {
    const dialog = await openStep('welcome');
    const expected = TUNING_METHOD_DEFS.filter((m) => m.value !== 'fit_resamples').length;
    expect(
      await screen.findByText(`${expected} hyperparameter tuning methods`),
    ).toBeInTheDocument();
    if (expected !== 6) expect(dialog).not.toHaveTextContent('6 hyperparameter tuning methods');
  });
});
