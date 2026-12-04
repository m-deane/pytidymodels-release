/**
 * Tests for onboardingStore - onboarding wizard, milestones, and tooltip tracking.
 */

import { describe, it, expect, beforeEach } from 'vitest';
import { useOnboardingStore, WIZARD_STEPS } from '../onboardingStore';

// Reset the store before each test
beforeEach(() => {
  useOnboardingStore.setState({
    hasSeenWizard: false,
    showWizard: false,
    currentStep: 0,
    completedMilestones: [],
    dismissedTooltips: [],
  });
});

describe('onboardingStore', () => {
  describe('wizard state', () => {
    it('should have correct initial state', () => {
      const state = useOnboardingStore.getState();
      expect(state.hasSeenWizard).toBe(false);
      expect(state.showWizard).toBe(false);
      expect(state.currentStep).toBe(0);
    });

    it('should open the wizard', () => {
      useOnboardingStore.getState().openWizard();
      const state = useOnboardingStore.getState();
      expect(state.showWizard).toBe(true);
      expect(state.currentStep).toBe(0);
    });

    it('should close the wizard and mark as seen', () => {
      useOnboardingStore.getState().openWizard();
      useOnboardingStore.getState().closeWizard();
      const state = useOnboardingStore.getState();
      expect(state.showWizard).toBe(false);
      expect(state.hasSeenWizard).toBe(true);
    });

    it('should navigate steps forward and backward', () => {
      useOnboardingStore.getState().openWizard();
      useOnboardingStore.getState().nextStep();
      expect(useOnboardingStore.getState().currentStep).toBe(1);

      useOnboardingStore.getState().nextStep();
      expect(useOnboardingStore.getState().currentStep).toBe(2);

      useOnboardingStore.getState().prevStep();
      expect(useOnboardingStore.getState().currentStep).toBe(1);
    });

    it('should not go below step 0', () => {
      useOnboardingStore.getState().prevStep();
      expect(useOnboardingStore.getState().currentStep).toBe(0);
    });

    it('should not exceed max steps', () => {
      const maxStep = WIZARD_STEPS.length - 1;
      useOnboardingStore.getState().setStep(maxStep);
      useOnboardingStore.getState().nextStep();
      expect(useOnboardingStore.getState().currentStep).toBe(maxStep);
    });

    it('should jump to a specific step', () => {
      useOnboardingStore.getState().setStep(3);
      expect(useOnboardingStore.getState().currentStep).toBe(3);
    });

    it('should reset the wizard', () => {
      useOnboardingStore.getState().openWizard();
      useOnboardingStore.getState().closeWizard();
      useOnboardingStore.getState().setStep(3);

      useOnboardingStore.getState().resetWizard();
      const state = useOnboardingStore.getState();
      expect(state.hasSeenWizard).toBe(false);
      expect(state.currentStep).toBe(0);
    });
  });

  describe('milestone tracking', () => {
    it('should start with no milestones', () => {
      const state = useOnboardingStore.getState();
      expect(state.completedMilestones).toEqual([]);
      expect(state.getProgressPercent()).toBe(0);
    });

    it('should complete a milestone', () => {
      useOnboardingStore.getState().completeMilestone('data_uploaded');
      const state = useOnboardingStore.getState();
      expect(state.completedMilestones).toContain('data_uploaded');
    });

    it('should not duplicate milestones', () => {
      useOnboardingStore.getState().completeMilestone('data_uploaded');
      useOnboardingStore.getState().completeMilestone('data_uploaded');
      const state = useOnboardingStore.getState();
      expect(state.completedMilestones.filter(m => m === 'data_uploaded')).toHaveLength(1);
    });

    it('should calculate progress percentage', () => {
      // 0 of 5 = 0%
      expect(useOnboardingStore.getState().getProgressPercent()).toBe(0);

      // 1 of 5 = 20%
      useOnboardingStore.getState().completeMilestone('data_uploaded');
      expect(useOnboardingStore.getState().getProgressPercent()).toBe(20);

      // 2 of 5 = 40%
      useOnboardingStore.getState().completeMilestone('recipe_configured');
      expect(useOnboardingStore.getState().getProgressPercent()).toBe(40);

      // 3 of 5 = 60%
      useOnboardingStore.getState().completeMilestone('model_selected');
      expect(useOnboardingStore.getState().getProgressPercent()).toBe(60);

      // 4 of 5 = 80%
      useOnboardingStore.getState().completeMilestone('workflow_executed');
      expect(useOnboardingStore.getState().getProgressPercent()).toBe(80);

      // 5 of 5 = 100%
      useOnboardingStore.getState().completeMilestone('results_viewed');
      expect(useOnboardingStore.getState().getProgressPercent()).toBe(100);
    });

    it('should reset milestones', () => {
      useOnboardingStore.getState().completeMilestone('data_uploaded');
      useOnboardingStore.getState().completeMilestone('recipe_configured');
      useOnboardingStore.getState().resetMilestones();

      const state = useOnboardingStore.getState();
      expect(state.completedMilestones).toEqual([]);
      expect(state.getProgressPercent()).toBe(0);
    });
  });

  describe('tooltip dismissals', () => {
    it('should start with no dismissed tooltips', () => {
      expect(useOnboardingStore.getState().dismissedTooltips).toEqual([]);
    });

    it('should dismiss a tooltip', () => {
      useOnboardingStore.getState().dismissTooltip('upload-area');
      expect(useOnboardingStore.getState().dismissedTooltips).toContain('upload-area');
    });

    it('should not duplicate dismissed tooltips', () => {
      useOnboardingStore.getState().dismissTooltip('upload-area');
      useOnboardingStore.getState().dismissTooltip('upload-area');
      const tooltips = useOnboardingStore.getState().dismissedTooltips;
      expect(tooltips.filter(t => t === 'upload-area')).toHaveLength(1);
    });

    it('should reset tooltips', () => {
      useOnboardingStore.getState().dismissTooltip('upload-area');
      useOnboardingStore.getState().dismissTooltip('recipe-builder');
      useOnboardingStore.getState().resetTooltips();
      expect(useOnboardingStore.getState().dismissedTooltips).toEqual([]);
    });
  });

  describe('WIZARD_STEPS', () => {
    it('should have 6 steps', () => {
      expect(WIZARD_STEPS).toHaveLength(6);
    });

    it('should have required fields on each step', () => {
      for (const step of WIZARD_STEPS) {
        expect(step.id).toBeDefined();
        expect(step.title).toBeDefined();
        expect(step.description).toBeDefined();
      }
    });
  });
});
